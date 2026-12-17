"""Session: the single object every API call goes through.

``Session`` owns the gaussian objects, cameras, material regions, the action
history and the renderer backend.  The Python SDK, MCP server and HTTP server
are thin adapters over it, so behaviour is identical however an agent connects.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from gsblender.core.gaussian import GaussianObject
from gsblender.core.results import GSBlenderError, TargetNotFound, ToolResult
from gsblender.history.actions import ActionLog


@dataclass
class SessionConfig:
    workdir: str = "runs"
    background: tuple = (0.0, 0.0, 0.0)
    default_resolution: tuple = (512, 512)
    default_fov: float = 50.0
    renderer: str = "auto"  # auto | raster | blender
    #: number of rendered frames whose screen geometry is cached (lower this
    #: on memory tight machines / large scenes)
    frame_cache: int = 1
    azimuth_offset: float = 0.0  # rotate all loaded assets (importers differ)
    blender_connection: Any = None  # module satisfying the addon bridge interface
    gpu: bool = True


class Session:
    """Holds all state for one agent working on one or more 3DGS assets."""

    def __init__(self, config: Optional[SessionConfig] = None, workdir: Optional[str] = None):
        self.config = config or SessionConfig()
        if workdir:
            self.config.workdir = workdir
        self.session_id = f"s_{uuid.uuid4().hex[:8]}"
        self.objects: Dict[str, GaussianObject] = {}
        self.cameras: Dict[str, Any] = {}
        self.regions: Dict[str, Any] = {}  # gaussian name -> RegionSet
        self.selected: Optional[np.ndarray] = None
        self.active_object: Optional[str] = None
        self.actions = ActionLog(self)
        self.history = self.actions
        self.version = 0
        self.session_dir = Path(self.config.workdir) / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._renderers: Dict[str, Any] = {}
        #: last graph key per object, so region graphs can be looked up again
        self.last_graph_key: Dict[str, str] = {}
        from gsblender.history.control import TaskControl

        self.control = TaskControl(self)
        from gsblender.selection.selection import SelectionEngine

        self.selection = SelectionEngine(self)
        from gsblender.material.materials import MaterialEngine

        self.materials = MaterialEngine(self)
        from gsblender.geometry.geometry_engine import GeometryEngine

        self.geometry = GeometryEngine(self)
        from gsblender.perception.view_generator import ViewGenerator

        self.views = ViewGenerator(self)
        from gsblender.renderer.environment import EnvironmentManager

        self.environment = EnvironmentManager(self)
        from gsblender.renderer.pipeline import RenderPipeline

        self.pipeline = RenderPipeline(self)
        from gsblender.evaluation.diagnostics import Evaluator

        self.evaluator = Evaluator(self)
        from gsblender.core.scene_understanding import SceneUnderstanding

        self.scene = SceneUnderstanding(self, self.config.blender_connection)
        from gsblender.selection.regions import RegionManager

        self.region_manager = RegionManager(self)
        from gsblender.perception.render_aov import PerceptionRenderer

        self.perception = PerceptionRenderer(self)
        from gsblender.identity.identity_engine import IdentityEngine

        self.identity = IdentityEngine(self)
        from gsblender.surface.surface_graph import SurfaceEngine

        self.surface = SurfaceEngine(self)
        from gsblender.diff.asset_diff import DiffEngine

        self.diff = DiffEngine(self)
        from gsblender.safety.safety import SafetyEngine

        self.safety = SafetyEngine(self)
        from gsblender.perception.active_perception import ActivePerception

        self.active = ActivePerception(self)
        from gsblender.grounding.grounding_engine import GroundingEngine

        self.grounding = GroundingEngine(self)
        from gsblender.evaluation.joint_diagnosis import JointDiagnosis

        self.joint = JointDiagnosis(self)
        from gsblender.material.node_graph import MaterialNodeTree

        self.node_tree = MaterialNodeTree(self)
        from gsblender.interop.asset_io import InteropEngine

        self.interop = InteropEngine(self)
        from gsblender.deliverables.engine import DeliverableEngine

        self.deliverables = DeliverableEngine(self)
        from gsblender.quality.engine import ScanQualityEngine

        self.quality = ScanQualityEngine(self)
        from gsblender.material.workflow import MaterialWorkflowEngine

        self.workflow = MaterialWorkflowEngine(self)
        from gsblender.material.workflow import ReferenceMatcher

        self.reference = ReferenceMatcher(self)
        from gsblender.delivery.engine import DeliveryEngine

        self.delivery = DeliveryEngine(self)
        from gsblender.audit.engine import QualityAuditEngine

        self.audit = QualityAuditEngine(self)
        from gsblender.pipeline.orchestrator import Pipeline

        # OR-02; not ``self.pipeline`` -- that is the renderer's pipeline
        self.production = Pipeline(self, None)
        self.write_environment()

    def write_environment(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Record the three versions next to the session artifacts (G0.3).

        A harness reads ``environment.json`` to know what produced a run; the
        package version moves every release while the contract and data-format
        versions only move when a consumer has to notice.
        """
        from gsblender._version import CONTRACT_VERSION, DATA_FORMAT_VERSION, __version__

        payload: Dict[str, Any] = {
            "session_id": self.session_id,
            "workdir": str(self.session_dir),
            "package_version": __version__,
            "contract_version": CONTRACT_VERSION,
            "data_format_version": DATA_FORMAT_VERSION,
        }
        if extra:
            payload.update(extra)
        (self.session_dir / "environment.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return payload

    # ------------------------------------------- shortcuts (SU-01 .. SU-16)
    def get_scene_info(self, *a, **k):
        return self.scene.get_scene_info(*a, **k)

    def list_objects(self, *a, **k):
        return self.scene.list_objects(*a, **k)

    def get_object_info(self, *a, **k):
        return self.scene.get_object_info(*a, **k)

    def get_selected_objects(self, *a, **k):
        return self.scene.get_selected_objects(*a, **k)

    def get_object_hierarchy(self, *a, **k):
        return self.scene.get_object_hierarchy(*a, **k)

    def get_object_bounds(self, *a, **k):
        return self.scene.get_object_bounds(*a, **k)

    def get_object_transform(self, *a, **k):
        return self.scene.get_object_transform(*a, **k)

    def get_scene_lighting(self, *a, **k):
        return self.scene.get_scene_lighting(*a, **k)

    def get_gaussian_count(self, *a, **k):
        return self.scene.get_gaussian_count(*a, **k)

    def get_gaussian_attributes(self, *a, **k):
        return self.scene.get_gaussian_attributes(*a, **k)

    def get_gaussian_statistics(self, *a, **k):
        return self.scene.get_gaussian_statistics(*a, **k)

    def get_sh_attributes(self, *a, **k):
        return self.scene.get_sh_attributes(*a, **k)

    def get_gaussian_distribution(self, *a, **k):
        return self.scene.get_gaussian_distribution(*a, **k)

    def get_gaussian_visibility(self, *a, **k):
        return self.scene.get_gaussian_visibility(*a, **k)

    def get_gaussian_normal(self, *a, **k):
        return self.scene.get_gaussian_normal(*a, **k)

    def get_gaussian_material(self, *a, **k):
        return self.scene.get_gaussian_material(*a, **k)

    # ---------------------------------------------------------------- assets
    def load(self, path: str | Path, name: Optional[str] = None, *, representation: Optional[str] = None) -> GaussianObject:
        path = Path(path)
        if not path.exists():
            raise GSBlenderError(f"asset not found: {path}", code="not_found")
        obj = GaussianObject.load(path, name=name)
        obj.source_path = str(path)
        # provenance an asset carries next to it (save_asset writes it); a
        # re-export by another tool changes the count and the sidecar is ignored
        has_sidecar = obj.apply_sidecar(path)
        if representation:
            obj.representation = representation.upper()
        if name:
            obj.name = name
        if self.config.azimuth_offset:
            from gsblender.core.mathutils import rotation_axis_angle

            R = np.eye(4)
            R[:3, :3] = rotation_axis_angle((0, 0, 1), np.deg2rad(self.config.azimuth_offset))
            obj.apply_transform(R)
        if obj.name in self.objects:
            i = 1
            while f"{obj.name}_{i}" in self.objects:
                i += 1
            obj.name = f"{obj.name}_{i}"
        from gsblender.perception.render_service import get_service

        obj.render_service = get_service(self)
        obj.render_service.set_budget(self.config.frame_cache)
        self.objects[obj.name] = obj
        self.active_object = obj.name
        self.selected = np.ones(obj.count, dtype=bool)
        if has_sidecar:
            self._restore_sidecar_regions(obj)
        return obj

    def _restore_sidecar_regions(self, obj: "GaussianObject") -> None:
        """Re-create the regions recorded next to the asset by ``save_asset``."""
        import json
        from pathlib import Path as _Path

        from gsblender.selection.regions import Region, RegionSet

        sidecar = obj.sidecar_path(obj.source_path)
        regions_file = _Path(str(sidecar).replace(".gsblender.json", ".gsblender.regions.json"))
        if not regions_file.exists():
            return
        try:
            payload = json.loads(regions_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        regions = payload.get("regions") or {}
        if not regions:
            return
        if "regions" in self.__dict__ and isinstance(self.__dict__["regions"].get(obj.name), RegionSet):
            return  # the caller created regions already
        rs = RegionSet(self, obj.name)
        for name, spec in regions.items():
            rows = np.asarray(spec.get("rows", []), dtype=np.int64)
            rows = rows[(rows >= 0) & (rows < int(obj.count))]
            if not rows.size:
                continue
            mask = np.zeros(int(obj.count), dtype=bool)
            mask[rows] = True
            kind = spec.get("kind") or "material"
            rs._space(kind)[name] = Region(
                name=name, kind=kind, parent=spec.get("parent"), mask=mask,
                description=spec.get("description", ""), tags=dict(spec.get("tags") or {}),
                material_target=dict(spec.get("material_target") or {}),
            )
        if rs.material or rs.component:
            self.regions[obj.name] = rs
            obj.metadata["regions_restored_from"] = str(regions_file)

    def get(self, object_id: Optional[str] = None) -> GaussianObject:
        name = object_id or self.active_object
        if name is None or name not in self.objects:
            if not self.objects:
                # the first call of a session: say what to do about it, not
                # which object is missing
                raise TargetNotFound(
                    "no gaussian object in the session; load one with load_asset(path) "
                    "(or import_gaussian_asset) and it becomes the active object",
                    code="not_found")
            if object_id is None:
                raise TargetNotFound(
                    f"no active object (the session holds {sorted(self.objects)!r}); "
                    f"name one with object_id= or call focus_object(name)", code="not_found")
            raise TargetNotFound(f"gaussian object {name!r} not found; the session holds "
                                 f"{sorted(self.objects)!r}", code="not_found")
        return self.objects[name]

    def _bump(self) -> None:
        self.version += 1
        svc = getattr(self, "_render_service", None)
        if svc is not None:
            svc.version = self.version

    # ------------------------------------------------------------- plumbing
    def renderer(self, mode: Optional[str] = None):
        mode = mode or self.config.renderer
        if mode == "auto":
            mode = "blender" if self.config.blender_connection is not None else "raster"
        if mode not in self._renderers:
            if mode == "blender":
                from gsblender.renderer.blender_renderer import BlenderRenderer

                self._renderers[mode] = BlenderRenderer(self)
            else:
                from gsblender.renderer.blender_renderer import RasterRenderer

                self._renderers[mode] = RasterRenderer(self)
        return self._renderers[mode]

    def artifact_dir(self, kind: str = "artifacts") -> Path:
        d = self.session_dir / kind
        d.mkdir(parents=True, exist_ok=True)
        return d

    def result(self, action: str, *, target=None, result=None, artifacts=None, warnings=None,
               verified=None, accepted=None) -> ToolResult:
        return ToolResult(
            success=True, action=action, action_id=None, target=target,
            result=result, artifacts=list(artifacts or []), warnings=list(warnings or []),
            verified=verified, accepted=accepted, state_version=self.version,
        )

