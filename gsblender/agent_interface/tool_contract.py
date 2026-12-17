"""The machine-consumable tool contract (M2).

``TOOL_SPECS`` in :mod:`gsblender.agent_interface.python_sdk` started life as a
human-readable table: tool name, plan id, layer, group, a one-line description
and a ``mutates`` flag on *some* entries.  Downstream consumers (harness,
benchmark) therefore had to reflect Python signatures themselves or keep private
name-alias tables, and the safety layer had to guess side effects it could not
read from the catalogue.

This module turns that table into a contract an external agent can act on
without importing GSBlender internals:

* :func:`schema_for` produces a real JSON Schema for a tool's parameters,
  including ``default``, ``enum`` and array item types;
* :func:`contract_entry` merges the catalogue row with parameter schema,
  aliases, side-effect flags, risk and stage;
* :func:`contract` returns the whole thing, and :func:`contract_document`
  renders the JSON that harnesses pin in CI;
* :func:`resolve` maps what an agent *said* to the tool GSBlender calls.

Nothing here changes what a tool does — it only describes tools accurately.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import types
import typing
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

__all__ = [
    "ALIASES",
    "CONTRACT_SCHEMA_VERSION",
    "COST_LEVELS",
    "DESTRUCTIVE_TOOLS",
    "EFFECTS",
    "ENUM_SOURCES",
    "EXTERNAL_EFFECTS",
    "MUTATES_OVERRIDES",
    "PARAM_OVERRIDES",
    "PRECONDITIONS",
    "RISK_LEVELS",
    "SAFETY_PROFILES",
    "SCENE_POSE_TOOLS",
    "SESSION_EFFECTS",
    "STAGES",
    "contract",
    "contract_document",
    "contract_entry",
    "contract_hash",
    "recommended_tools",
    "resolve",
    "schema_for",
    "tool_aliases",
]

#: Version of the exported JSON *shape* (``contract.json``).  Independent of
#: the package release so a harness can pin the document across releases.
CONTRACT_SCHEMA_VERSION = "1.0"

#: How much a call is expected to cost, for a planner that has a budget.
COST_LEVELS = ("cheap", "medium", "expensive")

#: Name prefixes that mean "this renders, decomposes or writes a lot".
_EXPENSIVE_PREFIXES = (
    "render_", "evaluate_", "compare_", "decompose_", "generate_", "reconstruct_",
    "export_", "import_", "build_", "bake_", "optimize_", "repair_", "remesh_",
    "trace_", "estimate_", "analyze_", "segment_",
)

#: Risk buckets, cheapest to most dangerous.
RISK_LEVELS = ("read", "edit", "destructive", "external")

#: Which layer a call changes.  ``mutates`` says "something changed"; this says
#: *what* changed, which is what a verifier needs before it can decide whether
#: an asset version had to advance.
EFFECTS = ("read", "session", "external", "asset")

#: How a call may touch regions the task protects.  ``scene_pose`` is a
#: presentation edit (explode/animation) and is allowed to move protected
#: rows; ``asset_edit`` may not.
SAFETY_PROFILES = ("readonly", "asset_edit", "scene_pose", "io", "delivery")

#: Tools that change the asset but do not advance ``session.version``: they
#: touch cameras, lights, protection, selection or approval state.
SESSION_EFFECTS = frozenset({
    "set_active_object",
    "set_active_camera",
    "set_camera_pose",
    "orbit_camera",
    "zoom_camera",
    "focus_object",
    "focus_region",
    "set_camera_fov",
    "save_camera_pose",
    "set_environment",
    "rotate_environment",
    "set_environment_intensity",
    "set_direct_light",
    "set_light_direction",
    "set_light_temperature",
    "create_test_lighting",
    "set_render_quality",
    "set_sampling",
    "set_iteration_limit",
    "set_operation_budget",
    "reset_operation_budget",
    "set_protected_regions",
    "set_operation_constraints",
    "request_action_approval",
    "create_checkpoint",
    "snapshot_version",
    "select_all_gaussians",
    "select_gaussian_by_id",
    "select_gaussians_by_bounds",
    "select_gaussians_by_position",
    "select_gaussians_by_normal",
    "select_gaussians_by_opacity",
    "select_gaussians_by_scale",
    "select_visible_gaussians",
    "select_by_screen_mask",
    "select_by_polygon",
    "select_by_brush",
    "select_by_region_id",
    "select_by_region_name",
    "select_by_image_embedding",
    "select_by_text_prompt",
    "select_by_reference_image",
})

#: Presentation edits: the rows move, but the *content* is unchanged.  A task
#: that protects a region from material/geometry edits still allows an exploded
#: view or an animation to pose it.
SCENE_POSE_TOOLS = frozenset({
    "build_exploded_view",
    "transform_component",
    "build_animation",
    "render_animation_frames",
})

#: State a tool needs before its first useful call.  Values name a predicate;
#: ``auto_run`` means the SDK may satisfy it itself with an idempotent build
#: instead of refusing.
PRECONDITIONS: Dict[str, Tuple[Dict[str, Any], ...]] = {
    "segment_material_regions": (
        {"state": "components", "next_tool": "decompose_components", "auto_run": True,
         "hint": "run decompose_components first"},
    ),
    "verify_material_fit": (
        {"state": "components", "next_tool": "decompose_components", "auto_run": True,
         "hint": "run decompose_components first"},
    ),
    "apply_material_spec": (
        {"state": "components", "next_tool": "decompose_components", "auto_run": True,
         "hint": "run decompose_components first"},
    ),
    "build_material_library": (
        {"state": "components", "next_tool": "decompose_components", "auto_run": True,
         "hint": "run decompose_components first"},
    ),
    "export_hierarchy": (
        {"state": "components", "next_tool": "decompose_components", "auto_run": True,
         "hint": "run decompose_components first"},
    ),
    "build_surface_graph": (
        {"state": "components", "next_tool": "decompose_components", "auto_run": True,
         "hint": "run decompose_components first"},
    ),
    "validate_export": (
        {"state": "export_path", "next_tool": "export_platform_package", "auto_run": False,
         "hint": "pass path= or package= (the export to validate)"},
    ),
    "publish_deliverable": (
        {"state": "payload", "next_tool": None, "auto_run": False,
         "hint": "pass payload= or path= (the deliverable to register)"},
    ),
    "transform_component": (
        {"state": "components", "next_tool": "decompose_components", "auto_run": True,
         "hint": "run decompose_components first"},
    ),
    "build_animation": (
        {"state": "components", "next_tool": "decompose_components", "auto_run": True,
         "hint": "run decompose_components first"},
    ),
    "build_exploded_view": (
        {"state": "components", "next_tool": "decompose_components", "auto_run": True,
         "hint": "run decompose_components first"},
    ),
}

#: Parameters whose valid values live in session state, not in a fixed schema.
#: A consumer should call the named tool once and pass one of its values.
ENUM_SOURCES: Dict[str, str] = {
    "camera_id": "list_cameras",
    "preset": "list_scene_presets",
    "presets": "list_scene_presets",
    "shot": "list_studio_shots",
    "platform": "list_export_platforms",
    "platforms": "list_export_platforms",
    "region": "list_regions",
    "region_id": "list_regions",
    "regions": "list_regions",
}

#: Tools that move the asset through time rather than editing its content.
HISTORY_TOOLS = frozenset({
    "undo_action", "redo_action", "restore_previous", "restore_version",
    "restore_checkpoint", "rollback_iteration", "create_checkpoint",
    "snapshot_version", "diff_versions", "compare_checkpoints",
    "compare_asset_versions", "compare_material_versions",
    "export_operation_log", "get_operation_history", "get_operation_detail",
})

#: The lifecycle an agent walks: look, decide, change, judge, undo, hand over.
STAGES = ("inspect", "plan", "edit", "evaluate", "history", "deliver")

# --------------------------------------------------------------------- params
#: Parameter names whose type is unambiguous, in priority order.  These cover
#: the vast majority of the catalogue: ``object_id`` alone appears on 234 tools.
#: Entries may be a type or a ``(type, extra-schema)`` pair where the JSON
#: Schema needs more than ``type`` (enums, array items, numeric bounds).
PARAM_TYPES: Dict[str, Any] = {
    # identifiers / names
    "object_id": (str, {"description": "Object handle. Defaults to the active object."}),
    "region_id": (str, {"description": "Region handle, e.g. 'region:handle' or 'handle'."}),
    "camera_id": (str, {"description": "Camera handle. Defaults to the active camera."}),
    "graph_id": str,
    "light_id": str,
    "checkpoint": str,
    "checkpoint_a": str,
    "checkpoint_b": str,
    "a": str,
    "b": str,
    "name": (str, {"description": "A name the caller chooses (version, deliverable, tag)."}),
    "target": str,
    "path": (str, {"description": "Filesystem path."}),
    "format": str,
    "preset": str,
    "compare": str,
    "mode": str,
    "strategy": str,
    "axis": str,
    "space": str,
    "channel": str,
    "classes": (list, {"items": {"type": "string"}}),
    "regions": (list, {"items": {"type": "string"}}),
    "cameras": (list, {"items": {"type": "string"}}),
    "actions": (list, {"items": {"type": "string"}}),
    "objects": (list, {"items": {"type": "string"}}),
    "tags": (list, {"items": {"type": "string"}}),
    "mask": (list, {"items": {"type": "boolean"}, "description": "Per-gaussian boolean mask."}),
    "indices": (list, {"items": {"type": "integer"}, "description": "Gaussian row indices."}),
    "keyframes": list,
    "polygon": list,
    "data": dict,
    "metadata": dict,
    "args": (dict, {"description": "Tool arguments, when the tool wraps another call."}),
    "options": dict,
    "params": dict,
    "changes": dict,
    "values": dict,
    # numbers
    "metallic": (float, {"minimum": 0.0, "maximum": 1.0}),
    "roughness": (float, {"minimum": 0.0, "maximum": 1.0}),
    "opacity": (float, {"minimum": 0.0, "maximum": 1.0}),
    "strength": float,
    "amount": float,
    "scale": float,
    "spacing": float,
    "threshold": (float, {"minimum": 0.0, "maximum": 1.0}),
    "tolerance": float,
    "radius": (float, {"exclusiveMinimum": 0.0}),
    "keep": (float, {"minimum": 0.0, "maximum": 1.0}),
    "copies": (int, {"minimum": 1}),
    "limit": (int, {"minimum": 1}),
    "num_views": (int, {"minimum": 1}),
    "iterations": (int, {"minimum": 0}),
    "steps": (int, {"minimum": 0}),
    "seed": int,
    "iteration": int,
    "width": (int, {"minimum": 1}),
    "height": (int, {"minimum": 1}),
    "resolution": (int, {"minimum": 1, "description": "Square render size in pixels."}),
    "frame": int,
    "level": int,
    "depth": int,
    "low": float,
    "high": float,
    "pivot": (list, {"items": {"type": "number"}, "minItems": 3, "maxItems": 3}),
    "position": (list, {"items": {"type": "number"}}),
    "rotation": (list, {"items": {"type": "number"}}),
    "location": (list, {"items": {"type": "number"}}),
    # booleans
    "add": (bool, {"description": "Add to the current selection instead of replacing it."}),
    "verify_render": bool,
    "apply": bool,
    "selected": bool,
    "component": bool,
    "auto_ground": bool,
    "protect_all": bool,
    "protect_preserve": bool,
    "include_read_only": bool,
    "approve": bool,
    "dry_run": (bool, {"description": "Report what would happen without committing."}),
    "with_preview": bool,
    "save": bool,
    # ---------------------------------------------------- second-tier names
    # Versions / records compared by diff and history tools.
    "before": (str, {"description": "Earlier version, checkpoint or record id."}),
    "after": (str, {"description": "Later version, checkpoint or record id."}),
    "action": (str, {"description": "Action id or action name to act on."}),
    "embedder": (str, {"description": "Embedding model id."}),
    "reference": (str, {"description": "Reference image path or object."}),
    "components": (list, {"items": {"type": "string"}}),
    "index": int,
    "image_a": (str, {"description": "First image path."}),
    "image_b": (str, {"description": "Second image path."}),
    "lighting": str,
    "fov_x_deg": (float, {"exclusiveMinimum": 0.0, "exclusiveMaximum": 180.0}),
    "k": (int, {"minimum": 1}),
    "field": str,
    "views": (list, {"items": {"type": "string"}}),
    "samples": (int, {"minimum": 1}),
    "required": (list, {"items": {"type": "string"}}),
    "names": (list, {"items": {"type": "string"}}),
    "direction": (list, {"items": {"type": "number"}, "minItems": 3, "maxItems": 3}),
    "albedo": (list, {"items": {"type": "number"}, "minItems": 3, "maxItems": 3}),
    "delta": (list, {"items": {"type": "number"}}),
    "min_size": (int, {"minimum": 0}),
    "protect": (list, {"items": {"type": "string"}}),
    "elevations": (list, {"items": {"type": "number"}}),
    "channels": (list, {"items": {"type": "string"}}),
    "intensity": float,
    "point": (list, {"items": {"type": "number"}}),
    "max_steps": (int, {"minimum": 1}),
    "source": str,
    "camera": (dict, {"description": "Inline camera definition (position/target/up)."}),
    "bins": (int, {"minimum": 1}),
    "center": (list, {"items": {"type": "number"}}),
    "max_angle_deg": (float, {"minimum": 0.0}),
    "prompt": (str, {"description": "Natural-language prompt."}),
    "new_name": str,
    "material": (dict, {"description": "Material parameter mapping."}),
    "write_regions": bool,
    "smooth": float,
    "spec": dict,
    "relative": bool,
    "normals": (list, {"items": {"type": "number"}}),
    "translation": (list, {"items": {"type": "number"}, "minItems": 3, "maxItems": 3}),
    "rotation_deg": (list, {"items": {"type": "number"}}),
    "verify": bool,
    "hdri": str,
    "presets": (list, {"items": {"type": "string"}}),
    # ------------------------------------------------------ long-tail names
    "brdf": str,
    "checks": (list, {"items": {"type": "string"}}),
    "representation": str,
    "node_type": str,
    "node": str,
    "symptom": str,
    "query": (str, {"description": "Query string or natural-language selector."}),
    "bbox": (list, {"items": {"type": "number"}}),
    "candidates": (list, {"items": {"type": "string"}}),
    "reason": str,
    "reset": bool,
    "frames": (int, {"minimum": 1}),
    "animation": bool,
    "max_distance": (float, {"minimum": 0.0}),
    "action_id": str,
    "budget": (int, {"minimum": 0}),
    "up": (list, {"items": {"type": "number"}, "minItems": 3, "maxItems": 3}),
    "delta_azimuth": float,
    "delta_elevation": float,
    "factor": float,
    "azimuth_range": (list, {"items": {"type": "number"}}),
    "elevation": float,
    "distance": float,
    "max_views": (int, {"minimum": 1}),
    "initial_views": (int, {"minimum": 1}),
    "target_coverage": (float, {"minimum": 0.0, "maximum": 1.0}),
    "ids": (list, {"items": {"type": "string"}}),
    "min_corner": (list, {"items": {"type": "number"}}),
    "max_corner": (list, {"items": {"type": "number"}}),
    "min_scale": float,
    "loops": (int, {"minimum": 0}),
    "messages": (list, {"items": {"type": "object"}}),
    "context": dict,
    "parent": str,
    "child": str,
    "host": str,
    "url": str,
    "timeout": (float, {"minimum": 0.0}),
    "tile": (int, {"minimum": 1}),
    "overlap": (float, {"minimum": 0.0}),
    "layer": str,
    "region": str,
    "object": str,
    "pairs": list,
    "pixels": list,
    "image": str,
    "images": (list, {"items": {"type": "string"}}),
    "opacity_threshold": (float, {"minimum": 0.0, "maximum": 1.0}),
    "max_count": (int, {"minimum": 0}),
    "min_count": (int, {"minimum": 0}),
    "confidence": (float, {"minimum": 0.0, "maximum": 1.0}),
    "label": str,
    "labels": (list, {"items": {"type": "string"}}),
    "value": (float, {"description": "Numeric value, type depends on the tool."}),
    "props": dict,
    "properties": dict,
    "settings": dict,
    "tokens": (int, {"minimum": 0}),
    "top_k": (int, {"minimum": 1}),
    "angle_deg": float,
    "azimuth": float,
    "quality": str,
    "backend": str,
    "device": str,
    "handle": str,
    "kind": str,
    "unit": str,
    "space_id": str,
    "version": str,
    "version_a": str,
    "version_b": str,
    # Remaining common shapes; anything still untyped is tool-specific and is
    # left as "any" on purpose rather than guessed.
    "scale_factor": float,
    "match": bool,
    "spatial": bool,
    "symmetry": bool,
    "families": (list, {"items": {"type": "string"}}),
    "render": bool,
    "note": str,
    "loop": bool,
    "tracks": list,
    "explode": float,
    "offsets": (list, {"items": {"type": "number"}}),
    "min_points": (int, {"minimum": 0}),
    "diagnosis": dict,
    "extra": dict,
    "remaining": (list, {"items": {"type": "string"}}),
    "repairs": (list, {"items": {"type": "string"}}),
    "normal_cos": (float, {"minimum": -1.0, "maximum": 1.0}),
    "tang_cos": (float, {"minimum": -1.0, "maximum": 1.0}),
    "rebuild": bool,
    "use_visibility": bool,
}

#: Per-tool parameter overrides where the generic table is wrong or too coarse.
PARAM_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "set_metallic": {"metallic": (float, {"minimum": 0.0, "maximum": 1.0, "description": "Target metallic value."})},
    "set_roughness": {"roughness": (float, {"minimum": 0.0, "maximum": 1.0})},
    "reduce_gaussian_count": {"keep": (float, {"minimum": 0.0, "maximum": 1.0, "exclusiveMinimum": 0.0})},
    "create_region": {
        "kind": (str, {"enum": ["material", "geometry", "semantic", "component", "custom"]}),
        "description": (str, {"description": "Free-text description stored with the region."}),
        "parent": (str, {"description": "Parent region id, for nested regions."}),
        "camera_id": (str, {"description": "Camera the polygon was drawn in."}),
    },
    "classify_scan_artifacts": {
        "classes": (list, {"items": {"type": "string", "enum": ["outliers", "ghosts", "normal_flips"]}}),
    },
    "repair_scan_artifacts": {
        "classes": (list, {"items": {"type": "string", "enum": ["outliers", "ghosts", "normal_flips"]}}),
    },
}

#: Return-type hints, for consumers that want to know the shape before calling.
_RETURNS = "dict (JSON safe)"

# -------------------------------------------------------------------- effects
#: Tools that change the asset but used to be classified ``read_only`` because
#: the catalogue row had no ``mutates`` flag.  ``restore_checkpoint`` and
#: ``rollback_iteration`` were already rescued by the safety layer's
#: ``DESTRUCTIVE_TOOLS`` set; the ones listed here were not rescued at all.
#:
#: ``undo``/``redo``/``restore_previous`` replay a stored action against the
#: asset (``history/actions.py:_apply``), and the quality tools rewrite or
#: delete gaussians (``quality/engine.py``), so a read-only task must not be
#: allowed to call any of them.
MUTATES_OVERRIDES: Tuple[str, ...] = (
    "undo_action",
    "redo_action",
    "restore_previous",
    "fill_missing_regions",
    "reduce_gaussian_count",
    "repair_scan_artifacts",
    "reset_operation_budget",
    "reconstruct_material",
    "reconstruct_region_material",
    "accept_result",
    "reject_result",
    "apply_material_graph",
    "bake_material_graph",
    "set_active_object",
    "set_active_camera",
    "create_region",
    "update_region",
    "rename_region",
    "delete_region",
    "merge_regions",
    "split_region",
    "tag_region",
    "protect_region",
    "unprotect_region",
)

#: Tools whose effect is on the world outside the session (files on disk and
#: the like), so ``mutates`` alone would understate them.
EXTERNAL_EFFECTS: Tuple[str, ...] = (
    "export_gaussian_asset",
    "export_material_metadata",
    "export_operation_log",
    "export_region_annotations",
    "generate_asset_change_report",
    "generate_diagnostic_report",
    "import_gaussian_asset",
    "load_asset",
    "save_region_annotations",
    "save_camera_pose",
    "publish_deliverable",
    "finish_task",
    "build_report",
    "build_material_library",
    "compose_product_scene",
    "render_rgb",
    "render_orbit",
    "render_current_scene",
    "render_png",
    "render_exr",
)

#: Tools whose call can destroy information; they need an approval token.
DESTRUCTIVE_TOOLS: Tuple[str, ...] = (
    "delete_gaussians",
    "delete_protected_region",
    "delete_region",
    "reconstruct_material",
    "reconstruct_region_material",
    "repair_gaussians",
    "restore_checkpoint",
    "rollback_iteration",
    "stop_task",
)

# --------------------------------------------------------------------- aliases
#: What downstream agents say -> what GSBlender calls it.  Sourced from the
#: names the Benchmark and Harness side had already been mapping by hand, plus
#: the obvious shortenings.  ``resolve`` is the only place that reads this.
ALIASES: Dict[str, str] = {
    # Benchmark tool names observed in the integration run
    "describe_asset": "get_scene_info",
    "get_stats": "get_scene_info",
    "get_scene_stats": "get_scene_info",
    "render_view": "render_rgb",
    "commit_edit": "create_checkpoint",
    "checkpoint": "create_checkpoint",
    "rollback": "restore_previous",
    "set_color": "set_albedo",
    "set_base_color": "set_albedo",
    "get_base_color": "get_albedo",
    "delete_points": "delete_gaussians",
    "delete": "delete_gaussians",
    "count_points": "get_object_info",
    "list_objects": "list_objects",
    "save": "export_gaussian_asset",
    "load": "import_gaussian_asset",
    "undo": "undo_action",
    "redo": "redo_action",
    "select_region": "select_by_region_id",
    "select_by_name": "select_by_region_id",
    "deselect": "select_by_region_id",
    "evaluate": "evaluate_material_consistency",
}


# ----------------------------------------------------------------- the schema
def _annotation_to_schema(ann: Any) -> Optional[Dict[str, Any]]:
    """Translate a Python annotation into a JSON Schema fragment."""
    if ann in (inspect.Parameter.empty, Any):
        return None
    if ann is bool:
        return {"type": "boolean"}
    if ann is int:
        return {"type": "integer"}
    if ann is float:
        return {"type": "number"}
    if ann is str:
        return {"type": "string"}
    if ann is dict:
        return {"type": "object"}
    if ann in (list, tuple, set):
        return {"type": "array"}

    origin = typing.get_origin(ann)
    args = typing.get_args(ann)

    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _annotation_to_schema(non_none[0])
        return {"anyOf": [s for s in (_annotation_to_schema(a) for a in non_none) if s]}

    if origin is typing.Literal:
        values = list(args)
        schema: Dict[str, Any] = {"enum": values}
        kinds = {type(v) for v in values}
        if len(kinds) == 1:
            schema["type"] = {bool: "boolean", int: "integer", float: "number", str: "string"}[
                next(iter(kinds))
            ]
        return schema

    if origin in (list, tuple, set, Sequence, Iterable):
        item = _annotation_to_schema(args[0]) if args else None
        return {"type": "array", **({"items": item} if item else {})}

    if origin is dict:
        return {"type": "object"}

    if isinstance(ann, str):  # from __future__ import annotations leftovers
        simple = {
            "str": "string", "int": "integer", "float": "number", "bool": "boolean",
            "dict": "object", "list": "array", "tuple": "array",
        }
        return {"type": simple[ann]} if ann in simple else None

    return None


def _declared_schema(tool: str, param: str) -> Optional[Dict[str, Any]]:
    """The hand-written schema for one parameter, if any."""
    override = PARAM_OVERRIDES.get(tool, {}).get(param)
    if override is not None:
        kind, extra = override if isinstance(override, tuple) else (override, {})
        schema = _annotation_to_schema(kind) or {}
        return {**schema, **extra}
    declared = PARAM_TYPES.get(param)
    if declared is None:
        return None
    kind, extra = declared if isinstance(declared, tuple) else (declared, {})
    schema = _annotation_to_schema(kind) or {}
    return {**schema, **extra}


def _described(param: str) -> str:
    return param.replace("_", " ")


def schema_for(fn: Callable, tool: Optional[str] = None) -> Dict[str, Any]:
    """Build a JSON Schema for a tool's keyword arguments.

    Annotations win when present; otherwise the declared parameter table fills
    in the type.  Parameters that are neither annotated nor declared stay
    ``{}`` (any value) rather than being guessed as strings — a wrong type is
    worse than no type, because a consumer will trust it.
    """
    props: Dict[str, Any] = {}
    required: List[str] = []

    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):  # pragma: no cover - builtins without sigs
        return {"type": "object", "properties": {}, "required": []}

    for name, p in signature.parameters.items():
        if name in ("self", "cls"):
            continue
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            # ``**kw`` on a few tools is a compatibility hatch, not an API.
            continue
        schema = _annotation_to_schema(p.annotation) or _declared_schema(tool or "", name) or {}
        schema = dict(schema)
        schema.setdefault("description", _described(name))
        if p.default is not inspect.Parameter.empty and p.default is not None:
            if isinstance(p.default, (str, int, float, bool)):
                schema.setdefault("default", p.default)
        elif p.default is None:
            schema.setdefault("nullable", True)
        if p.default is inspect.Parameter.empty:
            required.append(name)
        props[name] = schema

    return {"type": "object", "properties": props, "required": required}


# ------------------------------------------------------------------- contract
def _risk(tool: str, mutates: bool) -> str:
    if tool in EXTERNAL_EFFECTS:
        return "external"
    if tool in DESTRUCTIVE_TOOLS:
        return "destructive"
    return "edit" if mutates else "read"


def _effect(tool: str, mutates: bool, destructive: bool) -> str:
    """Which layer the call changes.

    ``session`` wins over the name-prefix rules because a camera save is not a
    file export even though it starts with ``save_``.  External output tools do
    not advance the asset version; an agent verifier must not require one.
    """
    if tool in SESSION_EFFECTS:
        return "session"
    if tool in EXTERNAL_EFFECTS or tool.startswith(
            ("render_", "export_", "publish_", "finish_", "load_", "import_", "save_")):
        return "external"
    if mutates or destructive:
        return "asset"
    return "read"


def _cost_for(tool: str, effect: str) -> str:
    """Coarse planner budget hint; deliberately not a benchmark."""
    if tool.startswith(_EXPENSIVE_PREFIXES):
        return "expensive"
    if effect == "read":
        return "cheap"
    if effect == "session":
        return "cheap"
    return "medium"


def _safety_profile(tool: str, effect: str) -> str:
    if tool in SCENE_POSE_TOOLS:
        return "scene_pose"
    if effect == "external":
        if tool in ("publish_deliverable", "finish_task", "build_report", "render_deliverable",
                    "render_rgb_deliverable", "deliverable_checklist"):
            return "delivery"
        return "io"
    if effect == "asset":
        return "asset_edit"
    return "readonly"


def _preconditions_for(tool: str) -> List[Dict[str, Any]]:
    return [dict(item) for item in PRECONDITIONS.get(tool, ())]


def _enums_for(tool: str, params: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Static enums and state-backed enum sources for the tool's parameters."""
    enums: Dict[str, Any] = {}
    sources: Dict[str, str] = {}
    for name, prop in params.items():
        if "enum" in prop:
            enums[name] = list(prop["enum"])
        source = ENUM_SOURCES.get(name)
        if source is not None:
            sources[name] = source
    return enums, sources


def _aliases_for(tool: str) -> List[str]:
    return sorted(name for name, target in ALIASES.items() if target == tool and name != tool)


def contract_entry(name: str, spec: Dict[str, Any], fn: Optional[Callable] = None) -> Dict[str, Any]:
    """One catalogue row, made self-describing enough to be called from outside."""
    mutates = bool(spec.get("mutates")) or name in MUTATES_OVERRIDES
    destructive = name in DESTRUCTIVE_TOOLS
    # A destructive tool by definition writes: restoring a checkpoint or rolling
    # back an iteration replaces asset state.  The catalogue had some of these
    # without a ``mutates`` flag, which made them look read-only to callers.
    mutates = mutates or destructive
    parameters = schema_for(fn, name) if fn is not None else {"type": "object", "properties": {}, "required": []}
    effect = _effect(name, mutates, destructive)
    enums, enum_sources = _enums_for(name, parameters.get("properties") or {})
    description = spec.get("description", "")
    if destructive and "approval" not in description.lower():
        description = (description.rstrip(". ") + ". Requires request_action_approval("
                       "approve=True) first.").strip()
    entry: Dict[str, Any] = {
        "name": name,
        "id": spec.get("id"),  # the catalogue's historical key for plan_id
        "plan_id": spec.get("id"),
        "layer": spec.get("layer"),
        "group": spec.get("group"),
        "stage": spec.get("stage") or _stage_for(spec.get("group"), name, mutates, destructive),
        "description": description,
        "mutates": mutates,
        "destructive": destructive,
        "external": name in EXTERNAL_EFFECTS,
        "effect": effect,
        "safety_profile": _safety_profile(name, effect),
        "cost": _cost_for(name, effect),
        "risk": _risk(name, mutates),
        "requires_approval": destructive,
        "approval": {"required": destructive, "action": name if destructive else None},
        "preconditions": _preconditions_for(name),
        "enums": enums,
        "enum_sources": enum_sources,
        "parameters": parameters,
        "output_schema": {"type": "object", "description": _RETURNS,
                          "additionalProperties": True},
        "aliases": _aliases_for(name),
        "requires": spec.get("requires"),
        "returns": _RETURNS,
    }
    if fn is not None:
        sig = str(inspect.signature(fn)).replace("(self, ", "(").replace("(self)", "()")
        entry["signature"] = sig
    return entry


_STAGE_BY_GROUP = {
    # observe: read the asset without changing it
    "scene": "inspect",
    "perception": "inspect",
    "query": "inspect",
    "read": "inspect",
    "gaussian": "inspect",
    "camera": "inspect",
    "identity": "inspect",
    "compute": "inspect",
    "control": "inspect",
    # author: change the asset
    "edit": "edit",
    "material": "edit",
    "geometry": "edit",
    # choosing what to work on does not change the asset
    "selection": "inspect",
    "select": "inspect",
    "region": "edit",
    "regions": "edit",
    "visual": "inspect",
    "semantic": "inspect",
    "light": "edit",
    "lighting": "edit",
    "relight": "edit",
    "component": "edit",
    "reconstruct": "edit",
    "irgs": "edit",
    "2dgs": "edit",
    "graph": "edit",
    "advanced": "edit",
    "attributes": "edit",
    "fusion": "edit",
    "text": "edit",
    "normals": "edit",
    "brdf": "edit",
    "procedural": "edit",
    "bake": "edit",
    "convert": "edit",
    "optimize": "edit",
    "repair": "edit",
    "scan": "edit",
    "scope": "edit",
    "coupling": "edit",
    "reference": "edit",
    # history: move the asset through time
    "checkpoint": "history",
    "history": "history",
    "version": "history",
    # evaluate: measure quality
    "evaluate": "evaluate",
    "quality": "evaluate",
    "validate": "evaluate",
    "verify": "evaluate",
    "diagnose": "evaluate",
    "report": "evaluate",
    "ranking": "evaluate",
    "uncertainty": "evaluate",
    "image": "evaluate",
    "audit": "evaluate",
    # deliver: get the result out
    "deliver": "deliver",
    "delivery": "deliver",
    "export": "deliver",
    "import": "deliver",
    "render": "deliver",
    "views": "deliver",
    "animation": "deliver",
    "pipeline": "deliver",
    # plan: decide what to do next
    "planning": "plan",
    "plan": "plan",
    "preview": "plan",
    "approval": "plan",
}


def _stage_for(group: Optional[str], name: str, mutates: bool, destructive: bool) -> str:
    """Where a tool sits in the agent's loop.

    The group is a coarse label and mixes reads with writes (``region`` holds
    both ``list_regions`` and ``create_region``), so the order matters:

    1. anything that moves the asset through time is ``history`` (a destructive
       ``delete_gaussians`` is an ``edit``, not history — it cannot be undone by
       going back);
    2. groups that are their own phase — delivery, judging, planning — keep that
       phase whether or not they mutate (``render_rgb`` delivers, ``evaluate_albedo``
       judges, neither edits);
    3. everything else is ``edit`` when it mutates and ``inspect`` when it does not.
    """
    if name in HISTORY_TOOLS:
        return "history"
    group = str(group)
    if group in ("deliver", "delivery", "export", "import", "render", "views",
                 "animation", "pipeline"):
        return "deliver"
    if group in ("evaluate", "quality", "validate", "verify", "audit", "report",
                 "diagnose", "image", "ranking", "uncertainty"):
        return "evaluate"
    if group in ("planning", "plan", "preview"):
        return "plan"
    return "edit" if mutates else "inspect"


def contract(entries: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """The full contract keyed by canonical tool name."""
    if entries is None:
        from gsblender.agent_interface.python_sdk import TOOL_SPECS

        entries = TOOL_SPECS
    from gsblender.agent_interface.python_sdk import GSBlender

    return {
        name: contract_entry(name, spec, getattr(GSBlender, name, None))
        for name, spec in entries.items()
    }


def tool_aliases() -> Dict[str, str]:
    """Alias -> canonical, with the canonical names echoed back to themselves."""
    out = {name: name for name in contract()}
    out.update({alias: target for alias, target in ALIASES.items() if target in out})
    return out


def resolve(name: str) -> str:
    """Canonical tool name for whatever the caller said.

    Raises :class:`KeyError` for unknown tools so the caller sees the typo
    instead of a silent ``None``.
    """
    table = tool_aliases()
    try:
        return table[name]
    except KeyError:
        close = [c for c in table if c.lower() == name.lower()]
        if close:
            return table[close[0]]
        raise


# ------------------------------------------------------------ recommendations
#: Small, task-shaped starting sets.  The catalogue has 300+ tools; an agent
#: that has to choose from all of them spends its budget on discovery.
RECOMMENDED: Dict[str, Tuple[str, ...]] = {
    "inspect": ("get_scene_info", "get_object_info", "get_object_bounds", "list_regions"),
    "select": ("select_by_region_id", "select_all_gaussians", "get_selected_objects", "list_regions"),
    "material": (
        "get_material",
        "set_albedo",
        "set_metallic",
        "set_roughness",
        "evaluate_material_consistency",
    ),
    "render": ("render_rgb", "render_current_scene", "generate_orbit_views", "set_camera_pose"),
    "history": ("snapshot_version", "restore_version", "diff_versions", "undo_action"),
    "deliver": (
        "publish_deliverable",
        "deliverable_checklist",
        "finish_task",
        "render_deliverable",
        "generate_asset_change_report",
        "export_gaussian_asset",
    ),
}


def recommended_tools(task_type: str) -> List[Dict[str, Any]]:
    """The contract entries for a task type's starter set."""
    table = contract()
    names = RECOMMENDED.get(task_type)
    if names is None:
        known = ", ".join(sorted(RECOMMENDED))
        raise KeyError(f"unknown task type {task_type!r}; known: {known}")
    return [table[n] for n in names if n in table]


def contract_hash(document: Dict[str, Any]) -> str:
    """Stable SHA-256 of a contract document (the hash field itself excluded).

    Keys are sorted and separators are compact, so the digest does not depend
    on dict insertion order or on how the JSON file was pretty-printed.  The
    package version is excluded: the contract describes the tool surface, not
    this particular release.
    """
    payload = {k: v for k, v in document.items() if k not in ("contract_hash", "package_version")}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def contract_document(entries: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The whole contract as JSON a harness can pin in its own CI."""
    from gsblender._version import CONTRACT_VERSION, DATA_FORMAT_VERSION

    table = contract(entries)
    document: Dict[str, Any] = {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "data_format_version": DATA_FORMAT_VERSION,
        "tool_count": len(table),
        "aliases": {k: v for k, v in ALIASES.items() if v in table},
        "risk_levels": list(RISK_LEVELS),
        "effects": list(EFFECTS),
        "safety_profiles": list(SAFETY_PROFILES),
        "cost_levels": list(COST_LEVELS),
        "preconditions": {k: [dict(p) for p in v] for k, v in PRECONDITIONS.items() if k in table},
        "enum_sources": {k: v for k, v in ENUM_SOURCES.items() if v in table},
        "recommended": {k: list(v) for k, v in RECOMMENDED.items()},
        "tools": table,
    }
    document["contract_hash"] = contract_hash(document)
    return document
