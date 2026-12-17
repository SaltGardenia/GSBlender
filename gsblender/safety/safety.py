"""Action safety for autonomous agents (plan 2, #4 · SF-01 .. SF-07).

The dangerous failure mode is not an action that errors — it is an action that
succeeds while touching the wrong gaussians.  The safety layer therefore

* classifies every tool (read-only / reversible / destructive / external),
* predicts, *before* running anything, which gaussians a call would touch and
  how far the change reaches (``preview_action`` / ``estimate_action_impact``),
* refuses calls that leave their declared scope (``validate_action_scope``),
* keeps protected regions immutable and parameter ranges enforced
  (``set_protected_regions`` / ``set_operation_constraints``),
* gates destructive calls behind an explicit approval token
  (``request_action_approval``),
* and re-checks post-conditions on the committed state (``verify_postconditions``).

All of it is advisory by default: ``set_operation_constraints(strict=True)``
turns violations into errors so a long-running agent cannot drift.
"""

from __future__ import annotations

import inspect
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.results import GSBlenderError, ValidationError

READ_ONLY = "read_only"
REVERSIBLE = "reversible"
DESTRUCTIVE = "destructive"
EXTERNAL = "external"

#: tools that remove or rebuild data, by design
DESTRUCTIVE_TOOLS = {
    "delete_gaussians", "delete_region", "repair_gaussians", "reconstruct_material",
    "reconstruct_region_material", "restore_checkpoint", "rollback_iteration", "stop_task",
    "delete_protected_region",
}
#: tools that touch the file system / another application / a network service
EXTERNAL_TOOLS = {
    "load_asset", "save_asset", "import_gaussian_asset", "export_gaussian_asset",
    "export_material_metadata", "export_region_annotations", "export_operation_log",
    "generate_asset_change_report", "generate_diagnostic_report", "save_region_annotations",
}


#: actions whose spec the catalogue carries but the safety layer builds itself
EXTRA_ACTIONS: Dict[str, Dict[str, Any]] = {
    "delete_gaussians_scored": {"mutates": True, "layer": "geometry", "group": "edit"},
    "restore_named_version": {"mutates": True, "layer": "engineering", "group": "version"},
    "restore_mirror_fill": {"mutates": True, "layer": "surface", "group": "component"},
    # a rendered / posed frame moves a component, one reversible edit per frame
    "build_animation": {"mutates": True, "layer": "delivery", "group": "animation"},
    "build_exploded_view": {"mutates": True, "layer": "delivery", "group": "animation"},
}

#: What a protected region is protected *against*.  ``all`` is the loud
#: spelling; the default is the asset-edit pair, because a presentation pose is
#: allowed to move protected rows by design (G2.3).
PROTECTED_SCOPES = ("material", "geometry", "pose", "all")
_DEFAULT_SCOPE = ("material", "geometry")

_MATERIAL_PREFIXES = (
    "set_material", "set_albedo", "set_metallic", "set_roughness", "set_brdf",
    "set_emission", "set_texture", "adjust_material", "copy_material",
    "interpolate_material", "normalize_material", "estimate_albedo",
    "estimate_materials", "reconstruct_material", "reconstruct_region_material",
    "apply_material", "bake_material", "assign_material", "segment_material",
    "verify_material", "transfer_material",
)
_GEOMETRY_PREFIXES = (
    "transform_", "translate_", "rotate_", "scale_", "delete_", "filter_",
    "reduce_", "repair_", "smooth_", "remesh_", "deform_", "fill_", "merge_",
    "split_", "subdivide_", "decimate_", "duplicate_", "crop_", "align_",
    "snap_", "clean_", "simplify_", "extrude_", "boolean_",
)


def _normalize_scope(scope) -> List[str]:
    if scope is None:
        return list(_DEFAULT_SCOPE)
    if isinstance(scope, str):
        parts = [p for p in scope.replace("+", ",").replace("|", ",").split(",") if p.strip()]
    else:
        parts = [str(p) for p in scope]
    parts = [p.strip().lower() for p in parts]
    unknown = [p for p in parts if p not in PROTECTED_SCOPES]
    if unknown:
        raise GSBlenderError(
            f"unknown protection scope {unknown}; choose from {list(PROTECTED_SCOPES)}",
            code="bad_argument")
    if "all" in parts:
        return ["all"]
    return list(dict.fromkeys(parts)) or list(_DEFAULT_SCOPE)


def _action_domain(action: str) -> Optional[str]:
    """``material`` / ``geometry`` for known edit tools, else ``None``.

    Unknown tools deliberately return ``None`` so protection stays
    conservative: if we cannot tell what the call edits, it may not slip past a
    scope filter.
    """
    try:
        from gsblender.agent_interface.tool_contract import SCENE_POSE_TOOLS
        from gsblender.agent_interface.python_sdk import TOOL_SPECS
    except Exception:  # pragma: no cover - import guards only
        return None
    if action in SCENE_POSE_TOOLS:
        return "pose"
    spec = TOOL_SPECS.get(action) or {}
    group = (spec.get("group") or "").lower()
    if group in {"material", "brdf", "bake", "procedural", "texture", "relight", "irgs"}:
        return "material"
    if group in {"component", "geometry", "surface", "gaussian", "quality"}:
        return "geometry"
    if group in {"camera", "light", "lighting", "deliver", "scene", "animation"}:
        return None
    if action.startswith(_MATERIAL_PREFIXES):
        return "material"
    if action.startswith(_GEOMETRY_PREFIXES):
        return "geometry"
    return None


class SafetyEngine:
    """SF-01 .. SF-07: preview, scope, protection, constraints, approval, postconditions."""

    def __init__(self, session):
        self.session = session
        self.protected: Dict[str, Dict[str, Any]] = {}
        self.constraints: Dict[str, Any] = {
            "forbidden_tools": set(),
            "max_affected_ratio": None,
            "param_ranges": {},
            "strict": False,
            "require_approval": False,
        }
        #: standing per-object parameter ranges (ME-20): with region, object
        self._param_rules: List[Dict[str, Any]] = []
        self._approvals: Dict[str, Dict[str, Any]] = {}
        # tokens granted but not yet spent, in grant order: execute_action hands
        # one down to the call it wraps, and a direct call claims the oldest one
        # for its own action
        self._approval_order: List[str] = []
        self._pending: Dict[str, Dict[str, Any]] = {}
        #: actions whose outer entry point already spent its approval
        self.approval_actions: set = set()
        #: the spent token ``begin_call`` hands to an engine that edits a
        #: reversible action source of truth itself (the engine re-checks the
        #: rows, and a spent token cannot be checked again)
        self.approval_handoff: Dict[str, str] = {}
        #: running approved calls (nested tools inherit the approval)
        self.running_approved: List[str] = []
        self.approved = False
        self.log: List[Dict[str, Any]] = []

    # ------------------------------------------------------------ plumbing
    def _spec(self, action: str) -> Dict[str, Any]:
        from gsblender.agent_interface.python_sdk import TOOL_SPECS

        spec = EXTRA_ACTIONS.get(action)
        if spec is not None:
            return spec
        surface = getattr(self.session, "surface", None)
        if surface is not None:
            extra = getattr(surface, "component_action", lambda a: None)(action)
            if extra is not None:
                return extra
        if action not in TOOL_SPECS:
            raise GSBlenderError(f"unknown action {action!r}", code="unknown_action")
        return TOOL_SPECS[action]

    def classify(self, action: str) -> str:
        """read_only / reversible / destructive / external for one tool."""
        if action in EXTERNAL_TOOLS:
            return EXTERNAL
        spec = self._spec(action)
        if action in DESTRUCTIVE_TOOLS:
            return DESTRUCTIVE
        if spec.get("mutates"):
            return REVERSIBLE
        return READ_ONLY

    def _resolve_rows(self, args: Dict[str, Any]) -> np.ndarray:
        """Rows an action would touch, from the same arguments it accepts."""
        g = self.session.get(args.get("object_id"))
        idx = args.get("indices")
        region_id = args.get("region_id") or args.get("name") or args.get("region")
        if idx is not None:
            arr = np.asarray(idx)
            if arr.dtype == bool:
                return np.nonzero(arr & ~g.deleted)[0]
            return np.asarray(arr, dtype=np.int64)
        if isinstance(region_id, str) and region_id.startswith("region:"):
            region_id = region_id.split(":", 1)[1]
        if "region_id" not in args and getattr(self.session, "last_material_region", None):
            region_id = region_id or self.session.last_material_region
        if isinstance(region_id, str):
            rs = self.session.regions.get(g.name)
            if rs is not None and rs.exists(region_id):
                return np.nonzero(rs.mask(region_id) & ~g.deleted)[0]
        mask = args.get("mask")
        if mask is not None:
            return np.nonzero(np.asarray(mask, dtype=bool) & ~g.deleted)[0]
        return np.nonzero(self.session.selection.get_selection(g.name))[0]

    def _protected_overlap(self, g, rows: np.ndarray, domain: Optional[str] = None) -> List[str]:
        hits = []
        for name, spec in self.protected.items():
            if spec.get("object_id") not in (None, g.name):
                continue
            scope = spec.get("scope") or list(_DEFAULT_SCOPE)
            if domain in ("material", "geometry") and "all" not in scope and domain not in scope:
                continue
            ids = spec.get("indices", [])
            if len(ids) and len(rows):
                inter = np.intersect1d(rows, np.asarray(ids, dtype=np.int64))
                if len(inter):
                    hits.append(name)
            elif spec.get("whole_object"):
                if len(rows):
                    hits.append(name)
        return hits

    # ------------------------------------------------------------ SF-01
    def preview_action(self, action: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """What a call would touch, without running it."""
        args = dict(args or {})
        kind = self.classify(action)
        if kind == READ_ONLY:
            # a read needs no asset: an agent planning its first move asks what
            # a query would do before anything is loaded.  ``risk`` is part of
            # the contract of this dict: request_action_approval(approve=True)
            # reports it back, and a missing key used to be a KeyError.
            return {"action": action, "kind": kind, "object": None,
                    "state_version": self.session.version,
                    "mutates": False, "affected": 0, "ratio": 0.0,
                    "risk": 0.0, "requires_approval": False,
                    "protected_overlap": [], "protected_violations": []}
        g = self.session.get(args.get("object_id"))
        out: Dict[str, Any] = {"action": action, "kind": kind, "object": g.name,
                               "state_version": self.session.version}
        rows = self._resolve_rows(args)
        affected = int(len(rows))
        # a tool that edits internally (``repair_gaussians``) declares no
        # indices: judge its scope / protection by what it can reach
        scope_rows = rows
        if len(rows) == 0 and not any(k in args for k in ("region_id", "name", "region", "mask")):
            scope_rows = np.nonzero(~g.deleted)[0]
        bbox = None
        if affected:
            p = g.position[rows]
            bbox = [p.min(0).round(6).tolist(), p.max(0).round(6).tolist()]
        out.update({
            "mutates": True,
            "affected": affected,
            "ratio": float(len(scope_rows) / max(int((~g.deleted).sum()), 1)),
            "bounds": bbox,
            "protected_overlap": self._protected_overlap(g, rows, _action_domain(action)),
            "protected_violations": self._protected_overlap(g, scope_rows, _action_domain(action)),
            "reversible": kind == REVERSIBLE,
            "requires_approval": kind == DESTRUCTIVE,
            "missing_arguments": self._missing(action, args),
            "sample": [int(r) for r in rows[:16]],
        })
        self._pending[action] = out
        return out

    def _missing(self, action: str, args: Dict[str, Any]) -> List[str]:
        from gsblender.agent_interface.python_sdk import GSBlender

        fn = getattr(GSBlender, action, None)
        if fn is None:
            return ["unknown action"]
        missing = []
        for name, p in inspect.signature(fn).parameters.items():
            if name == "self" or p.default is not inspect.Parameter.empty:
                continue
            if name not in args:
                missing.append(name)
        return missing

    # ------------------------------------------------------------ SF-02
    def estimate_action_impact(self, action: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """A prediction of how far the change will reach, with a risk score."""
        prev = self.preview_action(action, args)
        args = dict(args or {})
        g = self.session.get(args.get("object_id"))
        hits = self.session.actions.records
        similar = [r for r in hits if r.action == action]
        out = dict(prev)
        out["history"] = {
            "seen": len(similar),
            "mean_affected": float(np.mean([len(r.details.get("indices", [])) for r in similar])) if similar else 0.0,
        }
        # risk: share of the asset touched, protection, irreversibility, scope
        risk = prev["ratio"] * 50.0
        if prev.get("protected_overlap"):
            risk += 30.0
        if prev["kind"] == DESTRUCTIVE:
            risk += 20.0
        if prev["kind"] == EXTERNAL:
            risk += 10.0
        if prev.get("missing_arguments"):
            risk += 25.0
        neighbours = 0
        try:
            gr = self.session.surface._cache.get(self.session.last_graph_key.get(g.name, ""))
            if gr is not None and len(prev.get("sample", [])):
                rows = np.asarray(prev["sample"])
                neighbours = int(sum(len(gr.neighbors(int(r))) for r in rows))
        except Exception:  # graph is optional here
            neighbours = 0
        out["neighbour_exposure"] = neighbours
        out["risk"] = round(min(risk, 100.0), 1)
        out["verdict"] = ("low" if risk < 15 else "medium" if risk < 45 else "high")
        out["recommendation"] = (
            "proceed" if risk < 15 else
            "dry run: validate_action_scope, then execute_action with verify_action" if risk < 45 else
            "checkpoint first, trim the scope, then request_action_approval")
        return out

    # ------------------------------------------------------------ SF-03
    def validate_action_scope(self, action: str, args: Optional[Dict[str, Any]] = None,
                              allowed_region: Optional[str] = None,
                              allowed_indices: Optional[Sequence[int]] = None,
                              raise_on_violation: Optional[bool] = None) -> Dict[str, Any]:
        """Is the action confined to the declared region / index set?"""
        args = dict(args or {})
        prev = self.preview_action(action, args)
        problems: List[str] = []
        rows = self._resolve_rows(args) if prev["mutates"] else np.array([], dtype=np.int64)
        declared: Optional[np.ndarray] = None
        if allowed_region is not None:
            rs = self.session.regions.get(self.session.get(args.get("object_id")).name)
            if rs is None or not rs.exists(allowed_region):
                raise GSBlenderError(f"declared region {allowed_region!r} does not exist", code="not_found")
            declared = np.nonzero(rs.mask(allowed_region))[0]
        if allowed_indices is not None:
            d = np.asarray(allowed_indices, dtype=np.int64)
            declared = d if declared is None else np.intersect1d(declared, d)
        outside = 0
        if declared is not None and len(rows):
            outside = int(len(np.setdiff1d(rows, declared, assume_unique=False)))
            if outside:
                problems.append(f"{outside} gaussians outside the declared scope")
        # the protected rows that are actually in the action's scope: a region
        # holding the object's whole surface would otherwise make every edit
        # of it illegal, and the read-only description is not an edit at all
        if prev.get("protected_violations"):
            problems.append("touches protected region(s): " + ", ".join(prev["protected_violations"]))
        if prev.get("missing_arguments"):
            problems.append("missing arguments: " + ", ".join(prev["missing_arguments"]))
        cap = self.constraints.get("max_affected_ratio")
        if cap is not None and prev["ratio"] > cap:
            problems.append(f"affects {prev['ratio']:.1%}, above the {cap:.0%} cap")
        if action in self.constraints.get("forbidden_tools", set()):
            problems.append("tool is forbidden by the current constraints")
        strict = self.constraints.get("strict") if raise_on_violation is None else raise_on_violation
        out = {"action": action, "valid": not problems, "problems": problems,
               "affected": prev["affected"], "outside_scope": outside, "risk": prev.get("risk")}
        if problems and strict:
            raise ValidationError("; ".join(problems), code="scope_violation")
        return out

    # ------------------------------------------------------------ SF-04
    def set_protected_regions(self, regions: Optional[Sequence[str]] = None, object_id: Optional[str] = None,
                              whole_object: bool = False, reason: str = "",
                              clear: bool = False, scope="material+geometry") -> Dict[str, Any]:
        """Make regions (or a whole object) immutable for mutating actions.

        ``scope`` names what the protection covers: ``material``, ``geometry``,
        ``pose`` or ``all`` (a ``+``/``,`` separated string or a sequence).
        ``scene_pose`` tools (exploded view, animation) are allowed to move
        protected rows by policy; the default therefore protects the two asset
        edit domains only.
        """
        if clear:
            self.protected.clear()
            return {"protected": []}
        scopes = _normalize_scope(scope)
        g = self.session.get(object_id)
        regions = list(regions or [])
        if whole_object:
            self.protected[g.name] = {"object_id": g.name, "whole_object": True,
                                      "reason": reason, "scope": scopes}
        rs = self.session.region_manager.set_for(g.name)
        for name in regions:
            if not rs.exists(name):
                raise GSBlenderError(f"region {name!r} does not exist", code="not_found")
            rows = np.nonzero(rs.mask(name))[0]
            self.protected[name] = {"object_id": g.name, "indices": rows.tolist(),
                                    "reason": reason, "scope": scopes}
        return {"protected": sorted(self.protected),
                "scope": scopes,
                "gaussians": int(sum(len(v.get("indices", [])) for v in self.protected.values()))}

    # ------------------------------------------------------------ SF-05
    def set_operation_constraints(self, forbidden_tools: Optional[Sequence[str]] = None,
                                  max_affected_ratio: Optional[float] = None,
                                  param_ranges: Optional[Dict[str, Sequence[float]]] = None,
                                  strict: Optional[bool] = None,
                                  require_approval: Optional[bool] = None,
                                  reset: bool = False) -> Dict[str, Any]:
        """Declare limits the safety layer enforces on every call.

        ``require_approval`` turns destructive tools into blocked ones: they
        only run with a token from ``request_action_approval(approve=True)``.
        """
        if reset:
            self.constraints = {"forbidden_tools": set(), "max_affected_ratio": None,
                                "param_ranges": {}, "strict": False, "require_approval": False}
            self._param_rules = []
        if require_approval is not None:
            self.constraints["require_approval"] = bool(require_approval)
        if forbidden_tools is not None:
            self.constraints["forbidden_tools"] = set(forbidden_tools)
        if max_affected_ratio is not None:
            if not 0.0 < float(max_affected_ratio) <= 1.0:
                raise ValidationError("max_affected_ratio must be in (0, 1]", code="bad_argument")
            self.constraints["max_affected_ratio"] = float(max_affected_ratio)
        if param_ranges is not None:
            for key, rng in param_ranges.items():
                rng = [float(x) for x in rng]
                if len(rng) != 2 or rng[0] > rng[1]:
                    raise ValidationError(f"range for {key!r} must be [low, high]", code="bad_argument")
                self.constraints["param_ranges"][key] = rng
        if strict is not None:
            self.constraints["strict"] = bool(strict)
        return self.get_constraints()

    def get_constraints(self) -> Dict[str, Any]:
        c = dict(self.constraints)
        c["forbidden_tools"] = sorted(c["forbidden_tools"])
        return c

    def add_param_range(self, object_id: str, field: str, low: float, high: float,
                        region_id: Optional[str] = None) -> Dict[str, Any]:
        """A standing range rule for one object's ``field`` (ME-20).

        ``set_parameter_constraint`` clips what it finds now; the rule is what
        the later edits are judged by.  The range applies to regions that
        overlap the named one (``None`` = the whole object).
        """
        self._param_rules = [r for r in self._param_rules if not (r["object"] == object_id and r["field"] == field)]
        rule = {"object": object_id, "field": field, "low": float(low), "high": float(high),
                "region_id": region_id}
        self._param_rules.append(rule)
        return rule

    def param_rules_for(self, target: Optional[str]) -> List[Dict[str, Any]]:
        """The ranges that cover ``target`` (and every whole-object rule)."""
        return [r for r in self._param_rules if r["object"] in (None, target)]

    def check_parameters(self, args: Dict[str, Any], target: Optional[str] = None,
                         affected: Optional[np.ndarray] = None) -> List[str]:
        """Range check for constrained parameters (roughness, metallic, ...).

        ``args`` is what the edit writes; ``target`` the object and
        ``affected`` its rows.  A rule whose region does not touch those rows
        is not this edit's rule -- the handle may have a glossier range than
        the shell, and an edit on the shell must not be refused for it.
        """
        problems = []
        target = target or getattr(self.session, "active_object", None)
        for key, (lo, hi) in self.constraints.get("param_ranges", {}).items():
            value = args.get(key)
            if value is None:
                continue
            vals = np.asarray(value, dtype=np.float64).reshape(-1)
            if (vals < lo).any() or (vals > hi).any():
                problems.append(f"{key}={vals.tolist()} outside [{lo}, {hi}]")
        for rule in self.param_rules_for(target):
            value = args.get(rule["field"])
            if value is None or rule["field"] in self.constraints.get("param_ranges", {}):
                continue
            if affected is not None and rule["region_id"] is not None:
                g = self.session.get(target)
                rs = self.session.regions.get(g.name)
                if rs is None or not rs.exists(rule["region_id"]):
                    continue
                rows = np.asarray(affected)
                if rows.size and not rs.mask(rule["region_id"])[rows].any():
                    continue
            vals = np.asarray(value, dtype=np.float64).reshape(-1)
            if (vals < rule["low"]).any() or (vals > rule["high"]).any():
                where = f"region {rule['region_id']!r}" if rule["region_id"] else "the object"
                problems.append(f"{rule['field']}={vals.tolist()} outside [{rule['low']}, "
                                f"{rule['high']}] (a range set on {where})")
        return problems

    # ------------------------------------------------------------ SF-06
    def request_action_approval(self, action: str, args: Optional[Dict[str, Any]] = None,
                                reason: str = "", approve: bool = False,
                                token: Optional[str] = None) -> Dict[str, Any]:
        """Request (and, with ``approve=True``, grant) a one-shot approval token."""
        prev = self.estimate_action_impact(action, args) if self.classify(action) != READ_ONLY \
            else self.preview_action(action, args)
        if approve:
            tok = str(uuid.uuid4())[:8]
            self._approvals[tok] = {"action": action, "args": args or {}, "granted_at": time.time(),
                                    "used": False}
            self._approval_order.append(tok)
            return {"action": action, "approved": True, "token": tok, "risk": prev.get("risk", 0.0),
                    "affected": prev.get("affected", 0), "reason": reason,
                    "message": ("run it with execute_action(action, args, approval=token), or call the "
                                "tool directly: its own edit claims this token for its rows")}
        out = {"action": action, "approved": False, "risk": prev.get("risk", 0.0),
               "affected": prev["affected"], "reason": reason,
               "message": "call again with approve=True to grant a token, then pass token= to the action"}
        return out

    def consume_approval(self, token: str, action: str) -> bool:
        rec = self._approvals.get(token)
        if rec is None or rec["used"] or rec["action"] != action:
            return False
        rec["used"] = True
        return True

    def claim_approval(self, action: str, target: Optional[str] = None) -> Optional[str]:
        """The oldest unspent token granted for ``action`` (on ``target``).

        ``request_action_approval(approve=True)`` hands an agent a token; a
        wrapper that does not take a ``token`` argument itself (a one-call tool
        like ``reconstruct_region_material``) still stands on it -- otherwise
        the token the agent was told to obtain would be unusable.
        """
        tok = self.standing_approval(action, target)
        if tok:
            self._approvals[tok]["used"] = True
        return tok

    def has_unspent_approval(self, action: str) -> Optional[str]:
        """The oldest token still granted for ``action``, left unspent."""
        for tok in list(self._approval_order):
            rec = self._approvals.get(tok)
            if rec is None:
                self._approval_order.remove(tok)
            elif not rec["used"] and rec["action"] == action:
                return tok
        return None

    def standing_approval(self, action: str, target: Optional[str] = None) -> Optional[str]:
        """The approval a direct call on ``target`` stands on, if one was granted.

        A grant names the object it was made for: ``repair_gaussians`` approved
        for ``kettle`` is not an approval to repair ``teapot``, even though the
        call looks the same.  A grant with no ``object_id`` (an action in the
        approval catalogue, whose target is the active selection) stands for
        any object.
        """
        for tok in list(self._approval_order):
            rec = self._approvals.get(tok)
            if rec is None or rec["used"]:
                if rec is not None:
                    self._approval_order.remove(tok)
                continue
            if rec["action"] != action:
                continue
            granted = (rec.get("args") or {}).get("object_id")
            if granted is None or granted == target:
                return tok
        return None

    def running_with_approval(self, fn, action: str, args: Dict[str, Any], token: Optional[str]) -> Any:
        """Execute ``fn(**args)`` if a destructive action is approved."""
        kind = self.classify(action)
        if kind == DESTRUCTIVE and not self.consume_approval(token or "", action):
            raise ValidationError(
                f"{action} is destructive; request_action_approval(approve=True) first",
                code="approval_required")
        return fn(**args)

    # ------------------------------------------------------------ SF-07
    def verify_postconditions(self, action: str, after: Optional[Dict[str, Any]] = None,
                              args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Check the committed state against the declared scope / protections."""
        args = dict(args or {})
        rec = self.session.actions.records[-1] if self.session.actions.records else None
        checks: Dict[str, Any] = {}
        ok = True
        if rec is None:
            return {"ok": False, "checks": {"history": "no recorded action"}}
        if after is not None and "action" in after and after["action"] != action:
            checks["last_action"] = f"last recorded action is {after['action']!r}, expected {action!r}"
            ok = False
        # undo must be possible unless the action was read-only
        checks["undoable"] = action in [r.action for r in self.session.actions.undo_stack] or \
            self.classify(action) == READ_ONLY
        ok &= bool(checks["undoable"])
        # protected regions must not appear in what the action changed
        target = self.session.get(args.get("object_id"))
        after_snap = rec.after.get(target.name, {})
        # the action log stores, per field, only the rows it changed: those row
        # positions are exactly what the action wrote
        written: set = set()
        for key in ("indices", "_indices_by_object"):
            idx = rec.details.get(key)
            if isinstance(idx, dict):
                for part in idx.values():
                    written.update(int(r) for r in np.asarray(part).reshape(-1).tolist())
            elif idx is not None:
                written.update(int(r) for r in np.asarray(idx).reshape(-1).tolist())
        if not written:
            # a tool that names its rows by region or selection leaves no
            # ``indices``: the rows it wrote are the ones whose columns moved,
            # read back from the after-snapshot of the target object
            for v in (after_snap or {}).values():
                if isinstance(v, np.ndarray) and v.ndim >= 1:
                    written.update(int(r) for r in np.nonzero(np.asarray(v).reshape(len(v), -1)
                                                             .any(axis=1))[0].tolist())
        action_domain = _action_domain(action)
        for name, spec in self.protected.items():
            # a presentation pose is allowed to move protected rows (G2.3)
            if action_domain == "pose":
                continue
            scope = spec.get("scope") or list(_DEFAULT_SCOPE)
            if action_domain in ("material", "geometry") and "all" not in scope \
                    and action_domain not in scope:
                continue
            rows = set(int(r) for r in spec.get("indices", []))
            if not rows:
                continue
            overlap = len(rows & written)
            checks[f"protected:{name}"] = {"rows": len(rows), "written_rows": len(written)}
            if overlap:
                checks[f"protected:{name}"]["violation"] = overlap
                ok = False
        changed = rec.after.get(self.session.get(args.get("object_id")).name, {})
        touched = sum(len(np.asarray(v)) for v in changed.values() if isinstance(v, np.ndarray))
        checks["changed_fields"] = int(touched)
        if args:
            prev = self.preview_action(action, args)
            problems = []
            if prev.get("protected_overlap"):
                problems.append("touches protected region(s): " + ", ".join(prev["protected_overlap"]))
            checks["scope"] = {"valid": not problems, "problems": problems,
                               "affected": prev.get("affected"), "ratio": prev.get("ratio")}
            ok &= not problems
        else:
            checks["scope"] = {"valid": True, "problems": []}
        out = {"ok": bool(ok), "action": action, "action_id": rec.action_id, "checks": checks}
        self.log.append({"action": action, "ok": out["ok"], "at": time.time()})
        return out

    # ------------------------------------------------------------ agent guard
    def check_free_rules(self, action: str, args: Dict[str, Any],
                         target: Optional[str] = None, *, pose: bool = False) -> Dict[str, Any]:
        """The rules a destructive approval never lifts: protection and scope.

        ``target`` is the object the call resolved; the guard reads the
        arguments as they are plus that object, because a partial dict (no
        object, no region) would otherwise judge the selection instead of what
        the call edits.  ``pose`` marks a presentation edit (exploded view,
        animation): it may move protected rows, but the scope cap still applies.
        """
        if action in self.constraints.get("forbidden_tools", set()):
            raise ValidationError(f"{action} is forbidden by the current constraints", code="forbidden")
        # an edit that names its object keeps it; ``target`` is only the label
        named = args.get("object_id") if isinstance(args.get("object_id"), str) else target
        prev = self.preview_action(action, {"object_id": named, **args})
        if prev.get("protected_violations") and not pose:
            raise ValidationError("touches protected region(s): " + ", ".join(prev["protected_violations"]),
                                  code="protected")
        cap = self.constraints.get("max_affected_ratio")
        if cap is not None and prev["ratio"] > cap:
            raise ValidationError(f"affects {prev['ratio']:.1%}, above the {cap:.0%} cap",
                                  code="scope_violation")
        return prev

    def guard(self, action: str, args: Dict[str, Any], token: Optional[str] = None,
              inherited: bool = False, target: Optional[str] = None, *, pose: bool = False) -> None:
        """Raise before a mutating call that breaks the standing rules.

        * parameter ranges apply to every mutating call,
        * forbidden tools, protected regions and scope caps apply as soon as the
          agent declares them,
        * a destructive tool needs an approval token, and that token is spent by
          the call that uses it (``execute_action(..., approval=token)``).

        ``inherited`` marks an *inner* edit a tool starts itself (say, the rows
        ``repair_gaussians`` deletes, or the estimators ``reconstruct_material``
        chains).  Such an edit inherits the outer approval for the destructive
        check only: protected regions, forbidden tools and scope caps are still
        evaluated for the rows it touches, because the inner edit may widen
        what the outer call does.

        ``pose`` is a presentation edit (exploded view / animation): protected
        regions do not block the move, but the scope cap and every other rule
        still apply.
        """
        problems = self.check_parameters(args, target, np.asarray(args.get("indices")) if args.get("indices") is not None else None)
        if problems:
            raise ValidationError("; ".join(problems), code="param_out_of_range")
        kind = self.classify(action)
        if kind == READ_ONLY:
            return
        if action in self.constraints.get("forbidden_tools", set()):
            raise ValidationError(f"{action} is forbidden by the current constraints", code="forbidden")
        if action in self.approval_actions:
            # the outer entry point already checked this exact call
            self.approval_actions.discard(action)
            self.approved = True
            return
        # (``inherited`` edits go through the same protected / scope checks)
        self.check_free_rules(action, args, target, pose=pose)
        if kind != DESTRUCTIVE:
            return
        # a token that is spent but was not reported as spent (``claim_approval``
        # hands it over already spent) is still this call's own approval: the
        # token is bound to the action and to the call that claims it
        spent_claim = token and (self._approvals.get(token) or {}).get("action") == action
        if inherited or self.consume_approval(token or "", action) or spent_claim:
            # nested inside an approved call, or this call's own token
            self.approved = True
            return
        raise ValidationError(f"{action} is destructive; request_action_approval(approve=True) first",
                              code="approval_required")

    def refuse_without_approval(self, action: str, args: Dict[str, Any],
                                target: Optional[str] = None) -> None:
        """The destructive refusal, after every rule that does not depend on one.

        ``execute_action`` returns one ``ToolResult`` whatever happens, so a
        call with no approval lands here first: a protected-region or scope
        violation is the more specific answer, and a bad parameter or an
        unknown tool is a better one than a missing token.

        "No approval" means none left: a direct call that was granted one
        earlier and already stands on it is not refused -- the edit's own
        guard then keeps it from spending beyond that call.
        """
        if self.standing_approval(action, target):
            return
        problems = self.check_parameters(args, target, np.asarray(args.get("indices")) if args.get("indices") is not None else None)
        if problems:
            raise ValidationError("; ".join(problems), code="param_out_of_range")
        if action in self.constraints.get("forbidden_tools", set()):
            raise ValidationError(f"{action} is forbidden by the current constraints", code="forbidden")
        if "unknown action" not in self._missing(action, args):
            self.check_free_rules(action, args, target)
        raise ValidationError(f"{action} is destructive; request_action_approval(approve=True) first",
                              code="approval_required")

    def is_destructive(self, action: str) -> bool:
        """Whether the destructive refusal (and its approval) applies.

        A plain ``delete_gaussians`` removes rows an agent named one by one and
        needs a token.  ``delete_gaussians_scored`` (GE-22) deletes rows a
        score assigned from an explicit keep fraction — it reports what it
        removed and is one undo away, so it is a reversible edit, not a
        destructive one.
        """
        if action == "delete_gaussians_scored":
            return False
        return self.classify(action) == DESTRUCTIVE

    def begin_call(self, action: str, token: Optional[str]) -> Optional[str]:
        """Outer entry point (execute_action): check that the call *may* proceed.

        Returns the approval actually held for ``action`` (the caller turns it
        into ``session.pending_approval``; the engine's own guard then spends
        it and runs the full protected / scope checks).  ``None`` just means
        "no approval to hand down" -- it is not an error: an ordinary
        non-destructive call, or a destructive call whose inner edit carries
        the token by itself, takes that path.
        """
        if not token:
            return None
        if action in self.approval_actions:
            # an earlier accepted call handed this exact action its token; the
            # engine's own guard spends it on the rows the call really touches
            self.approval_actions.discard(action)
            return self.approval_handoff.get(action) or token
        if self.classify(action) == DESTRUCTIVE:
            rec = self._approvals.get(token)
            if rec is None or rec["used"] or rec["action"] != action:
                raise ValidationError(
                    f"{action} is destructive; request_action_approval(approve=True) first",
                    code="approval_required")
            return token
        # a token issued for this action can also be spent here
        if self.consume_approval(token, action):
            self.approval_actions.add(action)
            self.approval_handoff[action] = token
            return None
        raise ValidationError(
            f"approval token {token!r} does not belong to {action!r}", code="approval_mismatch")

    def audit_log(self, limit: int = 100) -> Dict[str, Any]:
        return {"entries": self.log[-limit:], "count": len(self.log)}
