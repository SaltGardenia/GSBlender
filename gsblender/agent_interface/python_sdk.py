"""Python SDK (10.1 / 10.2): one stable, task-oriented surface.

Every tool of the development plan is available as a method, returns a plain
JSON-safe ``dict`` and is listed in :data:`TOOL_SPECS` with its plan ID, the
session it dispatches to and a short task-oriented description.  The MCP
server and the HTTP API are generated from the same table, so all three
interfaces stay identical.

Example::

    sdk = GSBlender()
    sdk.load_asset("kettle.ply", name="Kettle")
    sdk.focus_object("Kettle")
    sdk.create_region("handle", polygon=[[...]])
    sdk.set_material(target="region", region_id="handle", metallic=0.9, roughness=0.25)
    sdk.evaluate_region_quality("handle")

Conventions -- fixed once, shared by every tool, the MCP server, the HTTP API and
the Blender side.  ``sdk.conventions()`` returns the same text as a dict.
"""

from __future__ import annotations

import numpy as np

import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional

from gsblender.core.results import GSBlenderError, ToolResult
from gsblender.core.session import Session, SessionConfig
from gsblender.perception.image_io import ImageIO

#: The platform conventions.  Agent runs on the kettle, mallard and hole-fill
#: experiments each spent time re-deriving these from the code (and got the
#: camera basis and the raster orientation wrong once), so they are stated here
#: rather than only in each docstring.
CONVENTIONS: Dict[str, str] = {
    "units": "metres, radians unless a parameter name ends in _deg",
    "world_frame": "right-handed, Z up; asset axes are whatever the reconstruction used "
                   "(check render_normal / the projected point map before assuming)",
    "camera_basis": "Blender camera: +X right, +Y up, -Z forward. Camera.viewmatrix is "
                    "world-to-camera; core.mathutils.look_at(eye, target) builds the same "
                    "matrix from a camera-to-world pose",
    "projection": "gaussian_raster uses Camera.projection (P[0,0] = near/right, i.e. "
                  "1/tan(fov/2)); Camera.intrinsics is the pixel intrinsics of the same camera",
    "image_rows": "row 0 is the top of the image in every buffer and every file (PNG/EXR); "
                  "rasterize() flips the clip-space buffer once for the caller",
    "colour": "linear RGB in arrays and EXR; PNG artefacts are sRGB-encoded",
    "sh": "sh_dc decodes as rgb = clip(0.2820948 * sh_dc + 0.5); sh_rest is channel-major "
          "(R block, G block, B block)",
    "quaternions": "wxyz, as stored in the PLY rot_0..3 columns; written normalised, read as-is",
    "scale": "GaussianObject.scale is the linear per-axis scale in metres (the PLY stores "
             "log-scale)",
    "exr": "read_exr only reads uncompressed EXR; files written by Blender's default ZIP "
           "codec need Blender (or an EXR reader) to decode",
    "camera_id": "every tool that takes camera_id accepts a name, an id or the Camera object "
                 "from get_camera()",
    "lighting": "pipeline.render / render_current_scene / render_novel_lighting shade with the "
                "environment and direct lights; session.perception.render (and render_rgb) "
                "return the view-shaded SH colour and ignore the lighting state",
    "materials": "albedo / roughness / metallic are physical PBR values; estimate_* are "
                 "heuristics seeded from the view-independent SH colour -- check their output "
                 "before relying on it for other asset types",
    "frames": "camera pose is (position, target, up); set_camera_pose(position=, target=) for "
              "predictable views",
    "coverage": "alpha > 0.02 is the splat footprint, so the pixel size matters: a splat "
                "smaller than a pixel reads as an alpha gap no matter how many there are",
}


class GSBlender:
    """High level Python SDK for one agent session."""

    workdir: str = None  # class level default, precedence: explicit arg > workdir.txt > runs

    def __init__(self, workdir: Optional[str] = None, blender=None, config: Optional[SessionConfig] = None,
                 **config_kw):
        if config is None:
            config = SessionConfig(**config_kw)
        wd = workdir or self.workdir or _default_workdir()
        config.blender_connection = blender if blender is not None else config.blender_connection
        self.session = Session(config, workdir=wd)
        self._cache: Dict[str, Any] = {}

    # ------------------------------------------------------------ lifecycle
    def load_asset(self, path, name: Optional[str] = None, representation: Optional[str] = None) -> Dict[str, Any]:
        g = self.session.load(path, name, representation=representation)
        lo, hi = g.bounds()
        regions = self.list_regions(g.name).get("regions", [])
        return {"object": g.name, "representation": g.representation, "gaussian_count": g.count,
                "bounds": [lo.tolist(), hi.tolist()], "source": str(path),
                "regions": regions, "available_regions": regions}

    def save_asset(self, object_id: Optional[str] = None, path: Optional[str] = None, format: Optional[str] = None,
                   sidecar: bool = True) -> Dict[str, Any]:
        """Write the asset; with ``sidecar`` also its provenance and regions.

        A PLY holds gaussians + material columns only, so the regions and the
        ``metadata`` an agent wrote (``albedo_source``, region structure) would
        be gone after ``load_asset``.  Two JSON files next to it restore them:
        ``<name>.gsblender.json`` (metadata) and ``<name>.gsblender.regions.json``
        (also importable alone with ``import_region_annotations``).
        """
        g = self.session.get(object_id)
        out = Path(path) if path else (self.session.artifact_dir("assets") /
                                       f"{g.name}.{'ply' if format in (None, 'ply') else format}")
        g.save(out)
        result = {"object": g.name, "path": str(out), "gaussian_count": g.count, "sidecar": None, "regions": None}
        if sidecar:
            result["sidecar"] = str(g.save_sidecar(out))
            if g.name in self.session.regions:
                result["regions"] = self.session.interop.save_region_annotations(
                    path=out.with_name(out.stem + ".gsblender.regions.json"), object_id=g.name)["path"]
        return result

    def tool_catalogue(self, group: Optional[str] = None, layer: Optional[str] = None) -> List[Dict[str, Any]]:
        return tool_specs(group, layer)

    def tool_contract(self, name: Optional[str] = None) -> Any:
        """The machine-consumable tool contract (M2).

        With ``name``, one tool's entry; without, the whole contract keyed by
        tool name.  Entries carry parameter JSON Schema, side-effect flags,
        risk, stage and aliases, so a consumer does not have to reflect
        Python signatures or keep its own name-mapping table.
        """
        from gsblender.agent_interface.tool_contract import contract, contract_entry, resolve

        if name is None:
            return contract()
        canonical = resolve(name)
        return contract_entry(canonical, TOOL_SPECS[canonical], getattr(GSBlender, canonical, None))

    @staticmethod
    def resolve_tool(name: str) -> str:
        """Canonical tool name for an alias (``render_view`` -> ``render_rgb``)."""
        from gsblender.agent_interface.tool_contract import resolve

        return resolve(name)

    def health_check(self) -> Dict[str, Any]:
        """What version of what this process is, for a harness to record.

        The three numbers are deliberately separate: ``package_version`` moves
        with every release, ``contract_version`` only when the tool catalogue's
        shape changes in a way consumers must notice, and
        ``data_format_version`` only when asset loading/saving changes.
        """
        from gsblender._version import CONTRACT_VERSION, DATA_FORMAT_VERSION, __version__

        return self.session.write_environment({
            "package_version": __version__,
            "contract_version": CONTRACT_VERSION,
            "data_format_version": DATA_FORMAT_VERSION,
            "tool_count": len(TOOL_SPECS),
            "blender": bool(getattr(self.session, "blender", None)),
            "workdir": str(self.session.session_dir),
        })

    @staticmethod
    def conventions() -> Dict[str, str]:
        """Coordinate, colour, image and lighting conventions shared by every tool."""
        return dict(CONVENTIONS)

    def close(self) -> None:
        """Drop cached/derived arrays and close the session directory."""
        self._cache.clear()
        self.session.selection.reset()

    # ------------------------------------------------- patches for dispatch
    # The methods below are intentionally thin: they keep the SDK readable for
    # humans while TOOL_SPECS drives programmatic discovery.
    def get_scene_info(self): return self.session.get_scene_info()
    def list_objects(self): return self.session.list_objects()
    def get_object_info(self, object_id=None): return self.session.get_object_info(object_id)
    def get_selected_objects(self): return self.session.get_selected_objects()
    def get_object_hierarchy(self): return self.session.get_object_hierarchy()
    def get_object_bounds(self, object_id=None): return self.session.get_object_bounds(object_id)
    def get_object_transform(self, object_id=None): return self.session.get_object_transform(object_id)
    def get_scene_lighting(self): return self.session.get_scene_lighting()

    def get_gaussian_count(self, object_id=None): return self.session.get_gaussian_count(object_id)
    def get_gaussian_attributes(self, object_id=None, names=None): return self.session.get_gaussian_attributes(object_id, names)
    def get_gaussian_statistics(self, object_id=None): return self.session.get_gaussian_statistics(object_id)
    def get_sh_attributes(self, object_id=None): return self.session.get_sh_attributes(object_id)
    def get_gaussian_distribution(self, object_id=None, bins=16): return self.session.get_gaussian_distribution(object_id, bins)
    def get_gaussian_visibility(self, object_id=None, camera_id=None): return self.session.get_gaussian_visibility(object_id, camera_id)
    def get_gaussian_normal(self, object_id=None): return self.session.get_gaussian_normal(object_id)
    def get_gaussian_material(self, object_id=None, region_id=None): return self.session.get_gaussian_material(object_id, region_id)

    def observe_asset(self, object_id=None, include_image=False, resolution=256):
        """SU-17: one read that replaces the four-call opening observation.

        A run used to call ``get_object_info`` + ``get_gaussian_statistics`` +
        ``list_regions`` + ``render_rgb`` before it could plan anything
        (84 of 351 calls in the EXP2 run).  This returns the same facts in one
        envelope; ``include_image`` adds a small JSON-safe RGB preview.
        """
        g = self.session.get(object_id)
        out = {
            "object": g.name,
            "info": self.get_object_info(g.name),
            "statistics": self.get_gaussian_statistics(g.name),
            "regions": self.list_regions(g.name),
            "cameras": self.list_cameras(g.name),
            "lighting": self.get_scene_lighting(),
            "material": self.get_gaussian_material(g.name),
        }
        if include_image:
            out["preview"] = self.render_rgb(
                object_id=g.name, format="array", resolution=resolution
            )
        return out

    # ------------------------------------------------------------------ CO
    def get_camera_info(self, camera_id=None): return self.session.views.cameras.get_camera_info(camera_id)
    def list_cameras(self, object_id=None):
        """CO-29: every camera in the session, so a plan never has to guess a name."""
        return self.session.views.cameras.list_cameras(object_id)
    def list_scene_presets(self):
        """SCN-03: the display rigs ``compose_product_scene`` / ``render_scene_variants`` accept."""
        from gsblender.delivery.engine import SCENE_PRESETS

        return {"presets": sorted(SCENE_PRESETS), "detail": {
            name: {"environment": spec["environment"], "intensity": spec["intensity"],
                   "background": spec["background"]}
            for name, spec in SCENE_PRESETS.items()
        }}
    def list_studio_shots(self):
        """SCN-04: the named shots a product scene can frame."""
        from gsblender.delivery.engine import STUDIO_SHOTS

        return {"shots": sorted(STUDIO_SHOTS),
                "detail": {name: {"azimuth_deg": value[0], "elevation_deg": value[1]}
                           for name, value in STUDIO_SHOTS.items()}}
    def list_export_platforms(self):
        """EX-03: the platform keys ``export_platform_package`` accepts."""
        return {"platforms": ["web", "blender", "offline"]}
    def list_environment_presets(self):
        """CO-30: the lighting presets ``set_environment`` accepts."""
        from gsblender.renderer.environment import PRESETS

        return {"presets": list(PRESETS), "active": self.session.environment.env.name}
    def set_camera_pose(self, position=None, target=None, camera_id=None, fov_x_deg=None, resolution=None, up=None):
        return self.session.views.cameras.set_camera_pose(position, target, up, camera_id, fov_x_deg, resolution)
    def orbit_camera(self, delta_azimuth=0.0, delta_elevation=0.0, pivot=None, camera_id=None, object_id=None):
        return self.session.views.cameras.orbit_camera(delta_azimuth, delta_elevation, pivot, camera_id, object_id)
    def zoom_camera(self, factor, pivot=None, camera_id=None, object_id=None):
        return self.session.views.cameras.zoom_camera(factor, pivot, camera_id, object_id)
    def focus_object(self, object_id=None, camera_id=None, direction=None):
        return self.session.views.cameras.focus_object(object_id, camera_id, direction)
    def focus_region(self, region_id, object_id=None, camera_id=None):
        """CO-06: frame a material region; the report is the camera's description."""
        return self.session.views.cameras.focus_region(region_id, object_id, camera_id).to_dict()
    def set_camera_fov(self, fov_x_deg, camera_id=None): return self.session.views.cameras.set_camera_fov(fov_x_deg, camera_id)
    def save_camera_pose(self, name=None, camera_id=None): return self.session.views.cameras.save_camera_pose(name, camera_id)

    def generate_orbit_views(self, object_id=None, num_views=36, azimuth_range=(0, 360), elevation=10.0,
                             radius=None, resolution=None, fov_x_deg=None):
        cams = self.session.views.cameras.generate_orbit_views(object_id, num_views, azimuth_range, elevation,
                                                               radius, resolution, fov_x_deg)
        return {"cameras": [c.name for c in cams], "num_views": len(cams)}
    def generate_turntable_video(self, **kw):
        out = self.session.views.generate_turntable_video(**kw)
        return out
    def generate_spherical_views(self, object_id=None, num_views=64, radius=None, resolution=None):
        cams = self.session.views.cameras.generate_spherical_views(object_id, num_views, radius, resolution)
        return {"cameras": [c.name for c in cams], "num_views": len(cams)}
    def generate_local_views(self, region_id, object_id=None, num_views=8, distance=None, resolution=None):
        cams = self.session.views.cameras.generate_local_views(region_id, object_id, num_views, distance, resolution=resolution)
        return {"cameras": [c.name for c in cams], "region": region_id}
    def adaptive_view_sampling(self, object_id=None, max_views=24, initial_views=8, target_coverage=0.95):
        return self.session.views.adaptive_view_sampling(object_id, max_views, initial_views, target_coverage)
    def get_view_coverage(self, object_id=None, cameras=None, resolution=None):
        return self.session.views.get_view_coverage(object_id, cameras, resolution)
    def get_view_visibility(self, object_id=None, camera_id=None):
        cams = None
        if camera_id is not None:
            cams = [self.session.views.get_camera(camera_id)]
        return self.session.perception.get_view_visibility(object_id, cams)

    def render_rgb(self, camera_id=None, object_id=None, **kw): return self._channel("rgb", camera_id, object_id, **kw)
    def render_depth(self, camera_id=None, object_id=None, **kw): return self._channel("depth", camera_id, object_id, **kw)
    def render_normal(self, camera_id=None, object_id=None, **kw): return self._channel("normal", camera_id, object_id, **kw)
    def render_alpha(self, camera_id=None, object_id=None, **kw): return self._channel("alpha", camera_id, object_id, **kw)
    def render_albedo(self, camera_id=None, object_id=None, **kw): return self._channel("albedo", camera_id, object_id, **kw)
    def render_roughness(self, camera_id=None, object_id=None, **kw): return self._channel("roughness", camera_id, object_id, **kw)
    def render_metallic(self, camera_id=None, object_id=None, **kw): return self._channel("metallic", camera_id, object_id, **kw)
    def render_gaussian_id(self, camera_id=None, object_id=None, **kw): return self._channel("gaussian_id", camera_id, object_id, **kw)
    def render_region_id(self, camera_id=None, object_id=None, **kw): return self._channel("region_id", camera_id, object_id, **kw)
    def render_visibility(self, camera_id=None, object_id=None, **kw): return self._channel("visibility", camera_id, object_id, **kw)

    def _channel(self, channel: str, camera_id=None, object_id=None, format=None, resolution=None,
                 save_as=None) -> Dict[str, Any]:
        """Render one AOV.

        ``format`` picks what comes back -- ``"png"`` (8-bit, viewable),
        ``"exr"`` (linear HDR) or ``"array"`` (a list, so the result stays
        JSON-encodable) -- and is also the format ``save_as`` is written in.
        Without it the historical behaviour holds: every channel is written as
        its native artifact and the dict carries the file paths.

        ``render_*`` used to hand back only ``files``, which forced every
        consumer (Harness, Benchmark) to decode EXR itself to look at a pixel.
        """
        cam = self.session.views.get_camera(camera_id)
        res = None
        if resolution is not None:
            res = int(resolution[0]) if isinstance(resolution, (list, tuple)) else int(resolution)
        if res:
            # render at the requested size; the session camera is left as it was
            cam = cam.copy()
            cam.width = cam.height = int(res)
        chs = [channel] + (["gaussian_id"] if channel in ("albedo", "roughness", "metallic", "region_id", "normal") else [])
        if format is not None:
            allowed = ("png", "exr", "array")
            if format not in allowed:
                raise GSBlenderError(f"unknown format {format!r}; expected one of {allowed}", code="bad_option")
        obs = self.session.perception.render(cam, object_id, channels=chs, save=False)
        lighting = self.session.get_scene_lighting()
        if format is None:
            self.session.perception.save_observation(obs, prefix=f"{channel}_{cam.name}")
            out = obs.describe()
            out["lighting"] = lighting
            # the same keys as the explicit-format path, so a caller can read
            # ``image_path`` without branching on whether format was passed
            out["image_path"] = (out.get("files") or {}).get(channel)
            out["image_array"] = None
            out["format"] = None
            out["resolution"] = [cam.width, cam.height]
            return out
        out: Dict[str, Any] = obs.describe()
        out["lighting"] = lighting
        img = obs.maps[channel]
        if format == "array":
            # float64 list, not ndarray: the result must survive json.dumps
            out["image_array"] = np.asarray(img, dtype=np.float64).tolist()
            out["image_path"] = None
        else:
            path = Path(save_as) if save_as else self.session.artifact_dir("views") / f"{channel}_{cam.name}.{format}"
            path.parent.mkdir(parents=True, exist_ok=True)
            shown = img
            if format == "png":
                # the same gamma the default path applies, so a PNG here
                # matches the PNG the default path writes
                if channel in ("rgb", "albedo"):
                    shown = np.clip(img, 0, 1) ** (1 / 2.2)
                elif channel == "normal":
                    shown = np.clip(img, 0, 1)
            ImageIO.save(path, shown, kind=channel)
            out["image_path"] = str(path)
            out["image_array"] = None
        out["format"] = format
        out["resolution"] = [cam.width, cam.height]
        return out

    def render_orbit(self, object_id=None, views=4, resolution=256, channel="rgb", format="png",
                     elevation_deg=20.0, radius=None):
        """Render ``views`` evenly spaced turntable frames in one call.

        The comparison view a review or a Benchmark roll-out wants: one call,
        frames that all share a resolution and a lighting setup, and -- with
        ``format`` -- no EXR decoding on the caller's side.
        """
        g = self.session.get(object_id)
        n = max(int(views), 1)
        res = int(resolution)
        cams = self.session.views.cameras.generate_orbit_views(
            object_id=g.name, num_views=n, elevation=elevation_deg,
            radius=radius, resolution=(res, res))
        frames = []
        for cam in cams:
            out = self._channel(channel, cam.name, g.name, format=format, resolution=res)
            out["azimuth_deg"] = float(cam.metadata.get("azimuth", 0.0))
            frames.append(out)
        return {
            "object": g.name,
            "views": n,
            "resolution": [res, res],
            "cameras": [c.name for c in cams],
            "lighting": self.session.get_scene_lighting(),
            "frames": frames,
        }

    def inspect_pixel(self, x: int, y: int, camera_id=None, object_id=None):
        custom = self.session.views.get_camera(camera_id)
        return self.session.perception.gaussian_id_at(x, y, custom, object_id)

    # ------------------------------------------------------------------ GS
    def select_all_gaussians(self, object_id=None): return self.session.selection.select_all_gaussians(object_id)
    def select_gaussian_by_id(self, ids, object_id=None, add=False): return self.session.selection.select_gaussian_by_id(ids, object_id, add)
    def select_gaussians_by_bounds(self, min_corner=None, max_corner=None, center=None, radius=None, object_id=None, add=False):
        return self.session.selection.select_gaussians_by_bounds(
            min_corner, max_corner, object_id=object_id, add=add, center=center, radius=radius)
    def select_gaussians_by_position(self, axis="z", low=None, high=None, object_id=None, add=False):
        return self.session.selection.select_gaussians_by_position(axis, low, high, object_id, add)
    def select_gaussians_by_normal(self, direction=(0, 0, 1), max_angle_deg=30.0, object_id=None, add=False):
        return self.session.selection.select_gaussians_by_normal(direction, max_angle_deg, object_id, add)
    def select_gaussians_by_opacity(self, low=None, high=None, object_id=None, add=False):
        return self.session.selection.select_gaussians_by_opacity(low, high, object_id, add)
    def select_gaussians_by_scale(self, min_scale=None, max_scale=None, axis=None, object_id=None, add=False):
        return self.session.selection.select_gaussians_by_scale(min_scale, max_scale, axis, object_id, add)
    def select_visible_gaussians(self, object_id=None, camera_id=None, add=False):
        return self.session.selection.select_visible_gaussians(object_id, camera_id, add=add)
    def select_by_screen_mask(self, mask, object_id=None, camera_id=None, cameras=None, threshold=0.5, add=False):
        return self.session.selection.select_by_screen_mask(mask, object_id, camera_id, cameras, threshold, add=add)
    def select_by_polygon(self, points, object_id=None, camera_id=None, threshold=0.5, add=False, point_mode="pixel"):
        return self.session.selection.select_by_polygon(points, object_id, camera_id, threshold, add, point_mode)
    def select_by_brush(self, center, radius, object_id=None, camera_id=None, mode="pixel", depth_tolerance=None, add=False):
        return self.session.selection.select_by_brush(center, radius, object_id, camera_id, mode, depth_tolerance, add)
    def select_by_region_id(self, region_id, object_id=None, add=False):
        return self.session.selection.select_by_region_id(region_id, object_id, add)
    def select_by_region_name(self, region_name, object_id=None, add=False):
        """GS-12: the name-first spelling of ``select_by_region_id``.

        A Benchmark asset (and a plan written against one) names its regions
        ``seat``/``leg_fl``; ``region_id`` accepts the name too, but a caller
        that reads ``region_names`` should not have to learn that.
        """
        return self.session.selection.select_by_region_id(region_name, object_id, add)
    def select_by_image_embedding(self, prompt, embedder, object_id=None, camera_id=None, cameras=None, threshold=0.5, add=False):
        return self.session.selection.select_by_image_embedding(prompt, object_id, camera_id, embedder, cameras, threshold, add)
    def select_by_text_prompt(self, prompt, embedder, object_id=None, camera_id=None, cameras=None, threshold=0.5, add=False):
        return self.session.selection.select_by_text_prompt(prompt, object_id, camera_id, embedder, cameras, threshold, add)
    def select_by_reference_image(self, reference, embedder, object_id=None, camera_id=None, cameras=None, threshold=0.5, add=False):
        return self.session.selection.select_by_reference_image(reference, object_id, camera_id, embedder, cameras, threshold, add)

    def create_region(self, region_id, indices=None, mask=None, object_id=None, kind="material", parent=None,
                      description="", polygon=None, camera_id=None, threshold=0.5, **kw) -> Dict[str, Any]:
        """Create a material region from indices/mask/polygon/current selection."""
        if polygon is not None:
            self.session.selection.select_by_polygon(polygon, object_id, camera_id, threshold)
            g = self.session.get(object_id)
            mask = self.session.selection.mask(g.name)
        return self.session.region_manager.create_region(region_id, indices, mask, object_id, kind, parent,
                                                         description, **kw)
    def list_regions(self, object_id=None):
        """GS-26: the regions of ``object_id`` (or of every object), by name.

        ``get_object_info(...)["regions"]`` lists names only and only for one
        object; a plan that just built regions asks what exists and what each
        covers before it edits.
        """
        names = [object_id] if object_id is not None else list(self.session.objects)
        out = {"objects": {}}
        for name in names:
            rs = self.session.regions.get(name)
            if rs is None:
                out["objects"][name] = []
                continue
            g = self.session.get(name)
            regs = []
            for space in (rs.material, rs.component):
                for r in space.values():
                    stats = r.stats(g)
                    regs.append({"name": r.name, "kind": r.kind, "parent": r.parent,
                                 "count": stats["count"], "ratio": stats["ratio"]})
            out["objects"][name] = regs
        if object_id is not None:
            out["object"], out["regions"] = object_id, out["objects"].get(object_id, [])
        return out

    def merge_regions(self, names=None, new_name=None, object_id=None, *, region_ids=None, region_id=None):
        """GS-17: merge regions; ``delete_sources`` is implied.

        ``names`` is the positional list; a planner that reads the catalogue
        tends to write ``region_ids=[...]`` (and, for two regions,
        ``region_id="a"``) -- both are read as the list to merge.
        """
        if names is None:
            names = region_ids if region_ids is not None else region_id
        if names is None:
            raise GSBlenderError("merge_regions needs the regions to merge (names=[...] or region_ids=[...])",
                                 code="bad_argument")
        if isinstance(names, str):
            names = [names]
        names = list(names)
        return self.session.region_manager.merge_regions(names, new_name, True, object_id)
    def split_region(self, name, split_method="connectivity", k=None, num_parts=None, object_id=None):
        """GS-18.  ``num_parts`` / ``k`` set the part count; material and position
        splits default to two, a connectivity split to as many islands as the
        region holds."""
        return self.session.region_manager.split_region(name, split_method, num_parts, k, object_id)
    def auto_regions(self, object_id=None, strategy="connectivity", count=8, prefix="auto", min_points=16, replace=False):
        """GS-18b: regions for an asset that arrived without any.

        ``strategy`` is ``connectivity`` (separate parts), ``position`` (slices
        along the principal axis) or ``color`` (k-means in albedo/roughness/
        metallic space).
        """
        return self.session.region_manager.auto_regions(object_id, strategy, count, prefix, min_points, replace)
    def delete_region(self, region_id, object_id=None): return self.session.region_manager.delete_region(region_id, object_id)
    def rename_region(self, region_id=None, new_name=None, object_id=None, *, old_id=None, new_id=None):
        """GS-20: rename a region.  ``old_id`` / ``new_id`` are the catalogue-style
        spelling of ``region_id`` / ``new_name``."""
        region_id = region_id if region_id is not None else old_id
        new_name = new_name if new_name is not None else new_id
        if region_id is None or new_name is None:
            raise GSBlenderError("rename_region needs region_id/old_id and new_name/new_id", code="bad_argument")
        return self.session.region_manager.rename_region(region_id, new_name, object_id)
    def get_region_info(self, region_id, object_id=None): return self.session.region_manager.get_region_info(region_id, object_id)
    def get_region_statistics(self, region_id, object_id=None): return self.session.region_manager.get_region_statistics(region_id, object_id)
    def get_region_neighbors(self, region_id, object_id=None): return self.session.region_manager.get_region_neighbors(region_id, object_id)
    def get_region_boundary(self, region_id, object_id=None): return self.session.region_manager.get_region_boundary(region_id, object_id)
    def propagate_region_multiview(self, region_id, object_id=None, num_views=12, growth=0.15):
        return self.session.region_manager.propagate_region_multiview(region_id, object_id, num_views, growth)

    # ------------------------------------------------------------------ ME
    def get_material(self, object_id=None, region_id=None): return self.session.materials.get_material(object_id, region_id)
    def get_albedo(self, object_id=None, region_id=None): return self.session.materials.get_albedo(object_id, region_id)
    def get_roughness(self, object_id=None, region_id=None): return self.session.materials.get_roughness(object_id, region_id)
    def get_metallic(self, object_id=None, region_id=None): return self.session.materials.get_metallic(object_id, region_id)
    def get_brdf_type(self): return self.session.materials.get_brdf_type()
    def get_material_distribution(self, object_id=None, region_id=None): return self.session.materials.get_material_distribution(object_id, region_id)
    def get_material_histogram(self, field="roughness", bins=32, object_id=None, region_id=None):
        return self.session.materials.get_material_histogram(field, bins, object_id, region_id)
    def get_material_uncertainty(self, object_id=None, region_id=None):
        """ME-14: confidence statistics; ``available=False`` before any pass wrote one."""
        return self.session.materials.get_material_uncertainty(object_id, region_id)

    def set_albedo(self, albedo, indices=None, object_id=None, region_id=None, scale=1.0, sync_sh=True):
        return self.session.materials.set_albedo(albedo, indices, object_id, region_id, scale, sync_sh)
    def set_roughness(self, roughness, indices=None, object_id=None, region_id=None, scale=1.0):
        return self.session.materials.set_roughness(roughness, indices, object_id, region_id, scale)
    def set_metallic(self, metallic, indices=None, object_id=None, region_id=None, scale=1.0):
        return self.session.materials.set_metallic(metallic, indices, object_id, region_id, scale)
    def set_material(self, target="region", region_id=None, albedo=None, roughness=None, metallic=None,
                     indices=None, object_id=None, albedo_scale=None, roughness_scale=None,
                     metallic_scale=None, sync_sh=True, preserve_boundary=True) -> Dict[str, Any]:
        """ME-12: set a material.  Scalar values or per-channel ``*_scale`` multipliers
        (relative to the reconstructed map, e.g. ``roughness_scale=1.3`` makes the
        whole surface 30 % rougher).  ``sync_sh`` makes the delivery render follow an
        albedo edit; it is on by default."""
        return self.session.materials.set_material(target, region_id, albedo, roughness, metallic,
                                                   indices, object_id,
                                                   albedo_scale=albedo_scale,
                                                   roughness_scale=roughness_scale,
                                                   metallic_scale=metallic_scale,
                                                   sync_sh=sync_sh,
                                                   preserve_boundary=preserve_boundary)
    def set_material_range(self, field, low, high, indices=None, object_id=None, region_id=None, sync_sh=True):
        return self.session.materials.set_material_range(field, low, high, indices, object_id, region_id, sync_sh)
    def adjust_material(self, field="roughness", delta=0.0, scale=1.0, indices=None, object_id=None, region_id=None,
                        sync_sh=True):
        return self.session.materials.adjust_material(field, delta, scale, indices, object_id, region_id, sync_sh)
    def copy_material(self, source_region_id=None, target_region_id=None, object_id=None, source_object_id=None):
        return self.session.materials.copy_material(source_region_id, target_region_id, object_id=object_id, source_object_id=source_object_id)
    def assign_material(self, material, region_id, object_id=None): return self.session.materials.assign_material(material, region_id, object_id)
    def interpolate_material(self, a_region, b_region, t=0.5, object_id=None): return self.session.materials.interpolate_material(a_region, b_region, t, object_id)
    def normalize_material(self, indices=None, object_id=None, region_id=None): return self.session.materials.normalize_material(indices, object_id, region_id)
    def set_material_prior(self, region_id=None, albedo=None, roughness=None, metallic=None, object_id=None, strength=1.0):
        return self.session.materials.set_material_prior(albedo, roughness, metallic, region_id, object_id, strength)
    def set_parameter_constraint(self, field="roughness", low=0.0, high=1.0, region_id=None, object_id=None,
                                 apply=True):
        """ME-20: a standing range for ``field``; ``apply`` also clips the rows now."""
        return self.session.materials.set_parameter_constraint(field, low, high, region_id, object_id, apply)
    def smooth_material(self, region_id=None, object_id=None, strength=0.5, iterations=2, k=8,
                        fields=("albedo", "roughness", "metallic"), max_angle_deg=60.0,
                        include_unobserved_only=False):
        return self.session.materials.smooth_material(
            region_id, object_id, strength, iterations, k,
            max_angle_deg=max_angle_deg, fields=fields, include_unobserved_only=include_unobserved_only)
    def preserve_boundary(self, region_id, object_id=None): return self.session.materials.preserve_boundary(region_id, object_id=object_id)
    def enforce_region_consistency(self, region_id=None, object_id=None): return self.session.materials.enforce_region_consistency(region_id, object_id)
    def detect_material_outliers(self, region_id=None, object_id=None): return self.session.materials.detect_material_outliers(region_id, object_id)
    def restore_material_region(self, region_id, object_id=None): return self.session.materials.restore_material_region(region_id, object_id)
    def compare_material_versions(self, checkpoint_a=None, checkpoint_b=None, object_id=None, region_id=None):
        return self.session.materials.compare_material_versions(checkpoint_a, checkpoint_b, object_id, region_id)

    def classify_material(self, region_id=None, object_id=None): return self.session.materials.classify_material(region_id, object_id)
    # ------------------------------------------------- material workflow (MW)
    def segment_material_regions(self, object_id=None, components=None, threshold=0.22, min_size=48,
                                 write_regions=True):
        """MW-01: split each component into material regions from albedo / roughness / metallic."""
        return self.session.workflow.segment_material_regions(object_id, components=components, threshold=threshold,
                                                              min_size=min_size, write_regions=write_regions)
    def reconstruct_materials(self, object_id=None, components=None, views=None, smooth=True, clip=True):
        """MW-02: estimate, make physical and write one material per region (registered as ``materials``)."""
        return self.session.workflow.reconstruct_materials(object_id, components=components, views=views,
                                                           smooth=smooth, clip=clip)
    def verify_material_fit(self, object_id=None, components=None, before=None, threshold=0.06, target=None,
                            regions=None):
        """MW-03: coherence, physical range and what moved since ``capture_material_state``.

        ``regions`` verifies named material regions directly; omitting it
        keeps the component-segmentation behaviour.
        """
        return self.session.workflow.verify_material_fit(object_id, components=components, before=before,
                                                         threshold=threshold, target=target, regions=regions)
    def capture_material_state(self, object_id=None):
        """MW-03 helper: the material fields before a write, to pass to ``verify_material_fit``."""
        return self.session.workflow.capture_material_state(object_id)
    def apply_material_spec(self, spec, object_id=None, components=None, protect=None, match="class", spatial=0.4):
        """MW-04: write a brand spec (``{black_plastic: {roughness, metallic}}``) onto the regions."""
        return self.session.workflow.apply_material_spec(spec, object_id, components=components, protect=protect,
                                                         match=match, spatial=spatial)
    def build_material_library(self, objects=None, name="material_library", components=None, min_points=48):
        """MW-05: collect the material regions of several assets into one library deliverable."""
        return self.session.workflow.build_material_library(objects, name=name, components=components,
                                                            min_points=min_points)
    def match_reference_appearance(self, reference, object_id=None, camera=None, cameras=None, regions=None,
                                   protect=None, solve=("albedo", "roughness"), steps=6):
        """RF-01: fit the allowed regions' colour / roughness to a reference image (geometry untouched)."""
        return self.session.reference.match_reference_appearance(
            reference, object_id, camera=camera, cameras=cameras, regions=regions, protect=protect,
            solve=solve, steps=steps)
    def diagnose_reflection_anomaly(self, region_id=None, object_id=None, views=None, resolution=384):
        """MW-06: attribute a reflection anomaly to parameters, normals or the lighting."""
        return self.session.workflow.diagnose_reflection_anomaly(region_id, object_id, views=views,
                                                                 resolution=resolution)
    def estimate_albedo(self, region_id=None, object_id=None): return self.session.materials.estimate_albedo(region_id, object_id)
    def estimate_sh_base_colour(self, object_id=None, region_id=None, num_views=12, resolution=256,
                                elevations=None, remove_specular=True, min_confidence=0.0):
        """ME-35: base colour from the SH's multi-view appearance (occlusion aware).

        The pass renders every orbit view, so it runs before ``execute_action``
        opens the edit; the write itself goes through the action log.
        """
        return self.session.materials.estimate_sh_base_colour(
            object_id, region_id, num_views=num_views, resolution=resolution,
            elevations=elevations, remove_specular=remove_specular, min_confidence=min_confidence)
    def estimate_roughness(self, region_id=None, object_id=None): return self.session.materials.estimate_roughness(region_id, object_id)
    def estimate_metallic(self, region_id=None, object_id=None): return self.session.materials.estimate_metallic(region_id, object_id)

    def estimate_materials(self, object_id=None, regions=None, include=("albedo", "roughness", "metallic")):
        """ME-36: estimate several regions in one call.

        The per-region tools are right for a focused edit, but a plan that
        estimates every region spent 16 calls in the EXP2 pump task and hit a
        per-step action cap.  This keeps the same edits and returns one result
        per region, so the caller's step count stays constant.
        """
        g = self.session.get(object_id)
        if regions is None:
            listing = self.list_regions(g.name).get("regions") or []
            regions = [item["name"] for item in listing if item.get("kind") == "material"]
        if not regions:
            regions = [None]
        wanted = tuple(str(item) for item in include)
        out: Dict[str, Any] = {"object": g.name, "regions": {}}
        for region in regions:
            key = str(region) if region is not None else "asset"
            result: Dict[str, Any] = {}
            if "albedo" in wanted:
                result["albedo"] = self.estimate_albedo(region, g.name)
            if "roughness" in wanted:
                result["roughness"] = self.estimate_roughness(region, g.name)
            if "metallic" in wanted:
                result["metallic"] = self.estimate_metallic(region, g.name)
            out["regions"][key] = result
        out["updated_regions"] = len(out["regions"])
        return out

    def set_material_many(self, regions, albedo=None, roughness=None, metallic=None, object_id=None,
                          sync_sh=True, preserve_boundary=True):
        """ME-37: apply one material to several regions in one call.

        Each region is still a separate action-log record (undo stays per
        region), but the caller spends one tool call instead of one per region.
        """
        g = self.session.get(object_id)
        rows = list(regions or [])
        if not rows:
            raise GSBlenderError("set_material_many needs at least one region", code="bad_argument")
        out: Dict[str, Any] = {"object": g.name, "regions": {}, "updated": 0}
        for region in rows:
            result = self.set_material(
                target="region", region_id=str(region), object_id=g.name,
                albedo=albedo, roughness=roughness, metallic=metallic,
                sync_sh=sync_sh, preserve_boundary=preserve_boundary,
            )
            out["regions"][str(region)] = result
            out["updated"] += int(result.get("updated") or 0)
        return out
    def reconstruct_material(self, object_id=None, region_id=None, use_prior=True, iterations=2, smooth=True):
        """ME-31 with its multi-view observation pass prepared up front.

        The pass renders, and a render is not an approval-bearing edit, so it
        runs before ``execute_action`` opens the edit and spends its token.
        Without an approval this returns the approval recipe instead of raising
        while reporting success.
        """
        g = self.session.get(object_id)
        self.session.materials._observations(g)
        return self.session.materials.reconstruct_material(object_id, region_id, use_prior, iterations, smooth)

    def reconstruct_region_material(self, region_id, object_id=None):
        return self.session.materials.reconstruct_region_material(region_id, object_id)
    def fuse_multiview_material(self, object_id=None, region_id=None, num_views=12):
        return self.session.materials.fuse_multiview_material(object_id, region_id, num_views)
    def estimate_material_confidence(self, object_id=None, region_id=None, num_views=12):
        return self.session.materials.estimate_material_confidence(object_id, region_id, num_views)

    # ------------------------------------------------------------------ GE
    def set_position(self, position, indices=None, object_id=None, region_id=None, delta=False):
        return self.session.geometry.set_position(position, indices, object_id, region_id, delta)
    def set_rotation(self, quaternion=None, euler_deg=None, indices=None, object_id=None, region_id=None, delta=False):
        return self.session.geometry.set_rotation(quaternion, euler_deg, indices, object_id, region_id, delta)
    def set_scale(self, scale, indices=None, object_id=None, region_id=None, relative=False):
        return self.session.geometry.set_scale(scale, indices, object_id, region_id, relative)
    def set_opacity(self, opacity, indices=None, object_id=None, region_id=None, relative=False):
        return self.session.geometry.set_opacity(opacity, indices, object_id, region_id, relative)
    def set_normal(self, normals, indices=None, object_id=None, region_id=None):
        return self.session.geometry.set_normal(normals, indices, object_id, region_id)
    def transform_region(self, region_id, translation=None, rotation_deg=None, scale=None, pivot=None, object_id=None):
        return self.session.geometry.transform_region(region_id, translation, rotation_deg, scale, pivot, object_id)
    def delete_gaussians(self, indices=None, object_id=None, region_id=None):
        return self.session.geometry.delete_gaussians(indices, object_id, region_id)
    def duplicate_gaussians(self, indices=None, object_id=None, region_id=None, offset=(0, 0, 0),
                            positions=None, attribute_offsets=None):
        return self.session.geometry.duplicate_gaussians(
            indices, object_id, region_id, offset, positions=positions,
            attribute_offsets=attribute_offsets)
    def filter_gaussians(self, predicate="opacity", low=None, high=None, action="select", object_id=None, region_id=None):
        return self.session.geometry.filter_gaussians(predicate, low, high, action, object_id, region_id)
    def repair_gaussians(self, object_id=None, max_scale_ratio=600.0, min_opacity=0.005, clamp_scales=True):
        return self.session.geometry.repair_gaussians(object_id, max_scale_ratio, min_opacity, clamp_scales)
    def delete_gaussians_scored(self, indices=None, object_id=None, region_id=None, keep_fraction=None, score=None):
        """GE-22: delete rows a score selected (reported, undoable; not the token-guarded GE-07)."""
        return self.session.geometry.delete_gaussians_scored(indices, object_id, region_id, keep_fraction, score)
    def get_disk_normal(self, object_id=None, region_id=None): return self.session.geometry.get_disk_normal(object_id, region_id)
    def set_disk_normal(self, normals, indices=None, object_id=None, region_id=None):
        return self.session.geometry.set_disk_normal(normals, indices, object_id, region_id)
    def get_tangent_frame(self, object_id=None, region_id=None, indices=None):
        return self.session.geometry.get_tangent_frame(object_id, region_id, indices)
    def adjust_disk_scale(self, scale_factor=1.0, indices=None, object_id=None, region_id=None):
        return self.session.geometry.adjust_disk_scale(scale_factor, indices, object_id, region_id)
    def estimate_surface_normal(self, object_id=None, region_id=None, k=12):
        return self.session.geometry.estimate_surface_normal(object_id, region_id, k)
    def detect_surface_inconsistency(self, object_id=None, region_id=None):
        return self.session.geometry.detect_surface_inconsistency(object_id, region_id)
    def repair_surface_orientation(self, object_id=None, region_id=None):
        return self.session.geometry.repair_surface_orientation(object_id, region_id)
    def check_surface_coverage(self, object_id=None, region_id=None): return self.session.geometry.check_surface_coverage(object_id, region_id)
    def fill_surface_holes(self, object_id=None, cameras=None, num_views=24, elevations=None,
                           resolution=768, max_hole_radius=None, exclusion_regions=None,
                           max_added_ratio=0.5, verify=True):
        return self.session.geometry.fill_surface_holes(object_id, cameras, num_views, elevations,
                                                        resolution, max_hole_radius, exclusion_regions,
                                                        max_added_ratio, verify)
    def measure_surface_coverage(self, object_id=None, cameras=None, num_views=24, elevations=None,
                                 resolution=1024, alpha_threshold=0.999, spread=0):
        # Named elevations are how a plan says "front / side / top"; the
        # coverage metric works in degrees.  Accept both instead of letting a
        # string reach float().
        named = {"front": 0.0, "side": 10.0, "back": 15.0, "top": 75.0, "bottom": -60.0}
        if isinstance(elevations, str):
            parts = [p.strip().lower() for p in elevations.replace(";", ",").split(",") if p.strip()]
            unknown = [p for p in parts if p not in named]
            if unknown:
                raise GSBlenderError(
                    f"unknown elevation name(s) {unknown}; use {sorted(named)} or degrees",
                    code="invalid_enum", detail={"allowed": sorted(named)},
                )
            elevations = [named[p] for p in parts]
        elif isinstance(elevations, (list, tuple)) and any(isinstance(e, str) for e in elevations):
            elevations = [named.get(str(e).lower(), e) for e in elevations]
        return self.session.geometry.measure_surface_coverage(object_id, cameras, num_views, elevations,
                                                             resolution, alpha_threshold, spread)
    def validate_material_geometry(self, region_id=None, object_id=None):
        """Geometry/material pre-flight; without ``region_id`` it is the whole object.

        An **empty region** fails with an explanation (``size`` check): a region
        that covers nothing is not ready for material work, and every later
        edit on it would write nothing without saying so.
        """
        return self.session.geometry.validate_material_geometry(region_id, object_id)

    # ------------------------------------------------------------------ PR
    def render_current_scene(self, camera_id=None, object_id=None, channels=("rgb",), save=True):
        return self.session.pipeline.render_current_scene(camera_id, object_id, channels, save=save)
    def render_material_preview(self, object_id=None, region_id=None, camera_id=None):
        return self.session.pipeline.render_material_preview(object_id, region_id, camera_id)
    def render_novel_view(self, camera_id=None, position=None, target=None, object_id=None):
        return self.session.pipeline.render_novel_view(camera_id, position, target, object_id)
    def render_novel_lighting(self, camera_id=None, preset=None, hdri=None, intensity=None, object_id=None,
                              channels=("rgb",), save=True, restore=True):
        return self.session.pipeline.render_novel_lighting(camera_id, preset, hdri, intensity, object_id,
                                                           channels=channels, save=save, restore=restore)
    def render_region_closeup(self, region_id, object_id=None, resolution=(1024, 1024)):
        return self.session.pipeline.render_region_closeup(region_id, object_id, resolution)
    def render_aov(self, camera_id=None, channels=("rgb", "depth", "normal"), object_id=None, physical=False,
                   save=True):
        return self.session.pipeline.render_aov(camera_id, channels, object_id, physical=physical, save=save)
    def set_render_quality(self, level="medium"): return self.session.pipeline.set_render_quality(level)
    def set_sampling(self, samples=1): return self.session.pipeline.set_sampling(samples)
    def get_render_statistics(self): return self.session.pipeline.get_render_statistics()

    def get_environment(self): return self.session.environment.get_environment()
    def set_environment(self, preset=None, hdri=None, intensity=None):
        """PR-11: switch preset or HDRI file.

        A task often writes ``hdri="overcast"`` meaning the procedural
        ``outdoor`` rig, not a file.  Treat a non-file name as a preset instead
        of failing with ``HDRI not found``.
        """
        if isinstance(hdri, str) and hdri and not Path(hdri).expanduser().is_file():
            preset = preset or hdri
            hdri = None
        if isinstance(preset, str):
            preset = {
                "overcast": "outdoor", "hdri_overcast": "outdoor", "showroom": "studio",
                "studio_white": "studio", "studio_dark": "studio", "warm": "studio",
            }.get(preset.lower(), preset)
        return self.session.environment.set_environment(preset, hdri, intensity)
    def rotate_environment(self, degrees): return self.session.environment.rotate_environment(degrees)
    def set_environment_intensity(self, intensity): return self.session.environment.set_environment_intensity(intensity)
    def set_direct_light(self, index=0, strength=None, color=None, temperature=None, position=None, size=None, add=None):
        return self.session.environment.set_direct_light(index, strength, color, temperature, position, size, add)
    def set_light_direction(self, direction, index=0): return self.session.environment.set_light_direction(direction, index)
    def set_light_temperature(self, kelvin, index=0): return self.session.environment.set_light_temperature(kelvin, index)
    def create_test_lighting(self, preset="studio"): return self.session.environment.create_test_lighting(preset)
    def compare_environments(self, presets=("studio", "outdoor", "indoor"), object_id=None, camera_id=None):
        return self.session.environment.compare_environments(presets, object_id, camera_id)

    def _irgs(self):
        from gsblender.renderer.pipeline import get_irgs

        return get_irgs(self.session)

    def initialize_irgs(self, samples=1, brdf="metallic_ggx", device="cpu"):
        return self._irgs().initialize(samples, brdf, device)
    def load_irgs_asset(self, object_id=None): return self._irgs().load_irgs_asset(object_id)
    def set_brdf_parameters(self, brdf=None, **params): return self._irgs().set_brdf_parameters(brdf, **params)
    def trace_gaussian_rays(self, camera_id=None, object_id=None):
        return self._irgs().trace_gaussian_rays(self.session.views.get_camera(camera_id), object_id)
    def query_incident_radiance(self, pixels, camera_id=None, object_id=None):
        return self._irgs().query_incident_radiance(pixels, self.session.views.get_camera(camera_id), object_id)
    def _component_render(self, component: str, camera_id=None, object_id=None, save: bool = True) -> Dict[str, Any]:
        cam = self.session.views.get_camera(camera_id)
        obs = self._irgs().render_component(cam, component, object_id, channels=["rgb"])
        if save:
            self.session.perception.save_observation(obs, prefix=f"{component}_{cam.name}")
        return obs.describe()

    def render_direct_illumination(self, camera_id=None, object_id=None):
        return self._component_render("direct", camera_id, object_id)
    def render_indirect_illumination(self, camera_id=None, object_id=None):
        return self._component_render("indirect", camera_id, object_id)
    def render_specular(self, camera_id=None, object_id=None):
        return self._component_render("specular", camera_id, object_id)
    def render_diffuse(self, camera_id=None, object_id=None):
        return self._component_render("diffuse", camera_id, object_id)
    def render_brdf_components(self, camera_id=None, object_id=None):
        out = {comp: self._component_render(comp, camera_id, object_id) for comp in ("diffuse", "specular", "full")}
        out["brdf"] = self._irgs().brdf.describe()
        # the same footprint every other render_* reports, so a caller can read
        # the components and the frame together
        out["stats"] = dict(out["full"].get("stats") or {})
        out["stats"]["components"] = ["diffuse", "specular", "full"]
        return out
    def render_full_equation(self, camera_id=None, object_id=None):
        return self._component_render("full", camera_id, object_id)

    # ------------------------------------------------------------------ EV
    def calculate_psnr(self, image_a, image_b): return self.session.evaluator.calculate_psnr(image_a, image_b)
    def calculate_ssim(self, image_a, image_b): return self.session.evaluator.calculate_ssim(image_a, image_b)
    def calculate_lpips(self, image_a, image_b): return self.session.evaluator.calculate_lpips(image_a, image_b)
    def calculate_image_error(self, image_a, image_b): return self.session.evaluator.calculate_image_error(image_a, image_b)
    def compare_renderings(self, camera_id=None, image_a=None, image_b=None, object_id=None):
        return self.session.evaluator.compare_renderings(camera_id, image_a, image_b, object_id)
    def detect_render_artifacts(self, image=None, camera_id=None, object_id=None):
        return self.session.evaluator.detect_render_artifacts(image, camera_id, object_id)
    def evaluate_albedo(self, region_id=None, object_id=None): return self.session.evaluator.evaluate_albedo(region_id, object_id)
    def evaluate_roughness(self, region_id=None, object_id=None): return self.session.evaluator.evaluate_roughness(region_id, object_id)
    def evaluate_metallic(self, region_id=None, object_id=None): return self.session.evaluator.evaluate_metallic(region_id, object_id)
    def evaluate_material_consistency(self, region_id=None, object_id=None, field="roughness",
                                      sample_stride=None, full=False):
        return self.session.evaluator.evaluate_material_consistency(
            region_id, object_id, field, sample_stride, full)
    def evaluate_material_boundary(self, region_id, other_region_id=None, object_id=None):
        return self.session.evaluator.evaluate_material_boundary(region_id, other_region_id, object_id)
    def evaluate_material_plausibility(self, region_id=None, object_id=None):
        return self.session.evaluator.evaluate_material_plausibility(region_id, object_id)
    def evaluate_region_quality(self, region_id, object_id=None): return self.session.evaluator.evaluate_region_quality(region_id, object_id)
    def evaluate_material_uncertainty(self, region_id=None, object_id=None):
        return self.session.evaluator.evaluate_material_uncertainty(region_id, object_id)
    def evaluate_novel_lighting(self, reference=None, camera_id=None, preset="outdoor", object_id=None):
        return self.session.evaluator.evaluate_novel_lighting(reference, camera_id, preset, object_id)
    def evaluate_novel_view(self, camera_id=None, reference=None, object_id=None):
        return self.session.evaluator.evaluate_novel_view(camera_id, reference, object_id)
    def evaluate_specular_response(self, object_id=None, camera_id=None):
        return self.session.evaluator.evaluate_specular_response(object_id, camera_id)
    def evaluate_diffuse_response(self, object_id=None, camera_id=None):
        return self.session.evaluator.evaluate_diffuse_response(object_id, camera_id)
    def evaluate_shadow_consistency(self, object_id=None): return self.session.evaluator.evaluate_shadow_consistency(object_id)
    def evaluate_indirect_light(self, object_id=None): return self.session.evaluator.evaluate_indirect_light(object_id)
    def evaluate_physical_validity(self, object_id=None): return self.session.evaluator.evaluate_physical_validity(object_id)
    def generate_diagnostic_report(self, object_id=None, path=None):
        return self.session.evaluator.generate_diagnostic_report(object_id, path)
    def diagnose_scene(self, object_id=None, checks=None): return self.session.evaluator.diagnose_scene(object_id, checks)

    # ------------------------------------------------------------------ HC
    def get_operation_history(self, limit=50, action=None): return self.session.actions.get_operation_history(limit, action)
    def get_operation_detail(self, action_id=None, action=None, index=None):
        return self.session.actions.get_operation_detail(action_id, action=action, index=index)
    def undo_action(self): return self.session.actions.undo_action()
    def redo_action(self): return self.session.actions.redo_action()
    def restore_previous(self): return self.session.actions.restore_previous()
    def rollback_iteration(self, iteration): return self.session.actions.rollback_iteration(iteration)
    def create_checkpoint(self, name=None): return self.session.actions.create_checkpoint(name)
    def restore_checkpoint(self, name): return self.session.actions.restore_checkpoint(name)
    def compare_checkpoints(self, a, b): return self.session.actions.compare_checkpoints(a, b)
    def export_operation_log(self, path=None, full=False):
        """HC-09: JSON of every operation.  The default omits per-row arrays beyond a sample
        (a 100k-row edit made a 28 MB log); ``full=True`` keeps them."""
        return self.session.actions.export_operation_log(path, full=full)

    def get_task_status(self): return self.session.control.get_task_status()
    def pause_task(self): return self.session.control.pause_task()
    def resume_task(self): return self.session.control.resume_task()
    def stop_task(self): return self.session.control.stop_task()
    def set_iteration_limit(self, limit=None): return self.session.control.set_iteration_limit(limit)
    def begin_iteration(self, note=None):
        """HC-21: start a new iteration, so ``rollback_iteration`` and the limit mean something.

        Action records carry the iteration current when they ran, and nothing
        but this call (and the production pipeline) advances it; call it
        between passes of an edit loop.  ``note`` is kept with the iteration.
        """
        self.session.control.begin()
        if note:
            self.session.control.note("iteration", {"note": str(note)})
        return self.session.control.get_task_status()
    def set_operation_budget(self, budget=None): return self.session.control.set_operation_budget(budget)
    def reset_operation_budget(self, budget=None):
        """A fresh allowance for a run: forget the spend, and let a stopped task
        edit again.  ``set_operation_budget`` only sets the total."""
        return self.session.control.reset_budget(budget)
    def verify_action(self, action_id=None, checks=None): return self.session.control.verify_action(action_id, checks)

    def _auto_prepare(self, action: str, args: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Satisfy idempotent preconditions the contract marks ``auto_run``.

        Only ``components`` is auto-filled today: decomposition is
        deterministic and does not edit gaussian rows, so a tool that needs a
        component tree can build it instead of refusing.  Preconditions that
        need an argument (a path, a payload) are never auto-filled.
        """
        from gsblender.agent_interface.tool_contract import PRECONDITIONS

        conditions = PRECONDITIONS.get(action) or ()
        if not any(c.get("auto_run") and c.get("state") == "components" for c in conditions):
            return []
        g = self.session.get(args.get("object_id"))
        if self.list_components(g.name)["components"]:
            return []
        out = self.decompose_components(object_id=g.name)
        return [{"tool": "decompose_components", "object": g.name,
                 "components": int(out.get("components") or len(out.get("parts") or []))}]

    def execute_action(self, action: str, args: Optional[Dict[str, Any]] = None, verify=None,
                       approval: Optional[str] = None) -> ToolResult:
        """HC-17: run a named tool inside a transaction (commit only when ``verify`` passes).

        Mutating calls pass the safety guard first (SF-03 .. SF-06): forbidden
        tools, protected regions, scope caps and, for destructive tools, a
        one-shot approval token (``approval=``).

        The guard runs *inside* the tool, on the rows it actually resolves, so
        an ``approval`` granted here is handed down to it as
        ``session.pending_approval`` (and inherited by the edits the tool starts
        itself).  The public ``GSBlender.<tool>(...)`` methods do not offer an
        approval argument; for a destructive tool this and ``request_action_
        approval`` are the supported path.
        """
        fn = getattr(self, action, None)
        if fn is None or action not in TOOL_SPECS:
            raise GSBlenderError(f"unknown action {action!r}", code="unknown_action")
        args = dict(args or {})
        self._auto_prepare(action, args)
        safety = self.session.safety
        handed = safety.begin_call(action, approval)
        # ``begin_call`` validates and returns the token; keep the raw one for
        # the guard that actually spends it
        handed = handed or approval
        self.session.pending_approval = handed
        self.session.pending_approval_action = action if handed else None
        n_actions = len(self.session.actions.records)
        try:
            result = fn(**args)
            if isinstance(result, ToolResult):
                if verify is not None and callable(verify):
                    checked = bool(verify(result.result, self))
                    result.verified, result.accepted = checked, checked is not False
                    if checked is False:
                        result.warnings.append("verification failed; change rolled back")
                    if checked is False and len(self.session.actions.records) > n_actions:
                        self.session.actions.undo_action()
                return result
        finally:
            self.session.pending_approval = None
            self.session.pending_approval_action = None
        action_id = result.get("action_id") if isinstance(result, dict) else None
        if action_id is None and len(self.session.actions.records) > n_actions:
            action_id = self.session.actions.records[-1].action_id
        checked = None
        if verify is not None and callable(verify):
            checked = bool(verify(result, self))
        if checked is False and len(self.session.actions.records) > n_actions:
            self.session.actions.undo_action()
        tr = ToolResult(success=True, action=action, action_id=action_id,
                        target=args.get("region_id") or args.get("object_id"),
                        result=result, verified=checked, accepted=checked is not False,
                        state_version=self.session.version)
        if checked is False:
            tr.warnings.append("verification failed; change rolled back")
        return tr

    # ---------------------------------------------------------- GPU
    def get_compute_backend(self):
        from gsblender.core import gpu

        return gpu.describe()

    # ------------------------------------------ interoperability (#9)
    def import_gaussian_asset(self, path, name=None, representation=None, apply_spec=True):
        return self.session.interop.import_gaussian_asset(path, name, representation, apply_spec)

    def load_benchmark_npz(self, path, name=None, create_regions=True):
        """IO-09: load a Benchmark ``asset.npz`` as written (``xyz``/``sh`` keys).

        ``*_gt`` arrays stay on disk -- only their names are recorded -- and
        ``region_ids``/``region_names`` become selectable regions.
        """
        return self.session.interop.load_benchmark_npz(path, name, create_regions)

    def export_benchmark_npz(self, path, object_id=None):
        """IO-10: write the Benchmark ``asset.npz`` layout (``xyz``/``sh``/regions)."""
        return self.session.interop.export_benchmark_npz(path, object_id)

    def export_gaussian_asset(self, path=None, object_id=None, format=None, write_spec=True):
        return self.session.interop.export_gaussian_asset(path, object_id, format, write_spec)

    # ------------------------------------------------- deliverables (DL)
    # ------------------------------------------------- scenes, packages, versions, animation
    # ------------------------------------------------- audit and repair planning
    def audit_quality(self, object_id=None, families=None, render=True):
        """QA-01: geometry / structure / material / completeness / lighting findings in one list."""
        return self.session.audit.audit_quality(object_id, families=families, render=render)
    def plan_repairs(self, audit=None, object_id=None, protect=None, max_steps=12):
        """QA-02: a prioritised repair plan that excludes what must not be touched."""
        return self.session.audit.plan_repairs(audit, object_id, protect=protect, max_steps=max_steps)
    def execute_repair_plan(self, plan=None, dry_run=False, max_steps=12):
        """QA-03: run the plan step by step, re-audit, keep ``remaining``."""
        return self.session.audit.execute_repair_plan(plan, dry_run=dry_run, max_steps=max_steps)
    def render_studio_set(self, object_id=None, width=512, height=512, preset="studio_white"):
        """OR-01: front / back / side / detail under the rig plus one relit hero."""
        return self.session.audit.render_studio_set(object_id, width=width, height=height, preset=preset)
    def render_studio_presentation(self, object_id=None, width=512, height=512, preset="studio_white"):
        """OR-01: the same set, as its own action (the pipeline calls it by name)."""
        return self.session.audit.render_studio_presentation(object_id, width=width, height=height, preset=preset)
    def run_production_pipeline(self, object_id=None, max_calls=24, stages=None, repair=True):
        """OR-02: diagnose -> observe -> structure -> material -> verify -> deliver."""
        return self.session.production.run_production_pipeline(object_id, max_calls=max_calls, stages=stages,
                                                              repair=repair)

    def compose_product_scene(self, object_id=None, preset="studio_white", shots=None, width=512, height=512,
                              fov_x_deg=35.0, name="hero"):
        """SC-01: hero / front / back / detail under a named rig, registered as deliverables."""
        return self.session.delivery.compose_product_scene(object_id, preset=preset, shots=shots, width=width,
                                                            height=height, fov_x_deg=fov_x_deg, name=name)
    def render_scene_variants(self, object_id=None, presets=None, shot="hero", width=512, height=512,
                              preset=None):
        """SC-02: the same shot under several rigs; the material must not drift.

        ``preset`` (singular) and lighting names such as ``studio`` /
        ``showroom`` / ``hdri_overcast`` are accepted and mapped to the display
        rigs in ``SCENE_PRESETS``; ``list_scene_presets`` reports the canonical
        names.
        """
        names = list(presets or ([preset] if preset is not None else ["studio_white", "studio_dark", "outdoor"]))
        aliases = {
            "studio": "studio_white", "showroom": "studio_dark", "hdri_overcast": "outdoor",
            "overcast": "outdoor", "white": "studio_white", "dark": "studio_dark",
        }
        names = [aliases.get(str(name).lower(), str(name)) for name in names]
        return self.session.delivery.render_scene_variants(object_id, presets=names, shot=shot,
                                                            width=width, height=height)
    def export_platform_package(self, object_id=None, platforms=None, out_dir=None, name=None):
        """EX-01: web / blender / offline files plus one metadata.json and a manifest."""
        return self.session.delivery.export_platform_package(object_id, platforms=platforms, out_dir=out_dir,
                                                              name=name)
    def validate_export(self, path=None, object_id=None, package=None, tolerance=1e-5):
        """EX-02: read an export back and diff it field by field against the session."""
        return self.session.delivery.validate_export(path, object_id, package=package, tolerance=tolerance)
    def snapshot_version(self, name, object_id=None):
        """VR-01: a named version (fields, regions, materials, hierarchy, cameras)."""
        return self.session.delivery.snapshot_version(name, object_id)
    def diff_versions(self, a=None, b=None, verify_render=False):
        """VR-02: structure and material differences between named versions."""
        return self.session.delivery.diff_versions(a, b, verify_render=verify_render)
    def restore_version(self, name, verify_render=True):
        """VR-03: roll back to a named version and verify; registers ``rollback``."""
        return self.session.delivery.restore_version(name, verify_render=verify_render)
    def build_animation(self, tracks, object_id=None, frames=24, loop=True):
        """AN-01: per-component keyframes about their pivots (``resets`` when looping)."""
        return self.session.delivery.build_animation(tracks, object_id, frames=frames, loop=loop)
    def check_collision(self, animation, object_id=None, samples=8, spacing_factor=0.5):
        """AN-02: sweep the animation and report component intersections."""
        return self.session.delivery.check_collision(animation, object_id, samples=samples,
                                                     spacing_factor=spacing_factor)
    def render_animation_frames(self, animation, object_id=None, frames=None, width=384, height=384, preset=None):
        """AN-03: render sampled frames and register them as ``frames/<i>``."""
        return self.session.delivery.render_animation_frames(animation, object_id, frames=frames, width=width,
                                                              height=height, preset=preset)
    def build_exploded_view(self, object_id=None, explode=0.6, offsets=None, name="exploded"):
        """AN-04: pull components apart, render the exploded and reset views, return the reset animation."""
        return self.session.delivery.build_exploded_view(object_id, explode=explode, offsets=offsets, name=name)

    def publish_deliverable(self, name, payload=None, kind="data", path=None, object_id=None, required=None,
                            required_fields=None):
        """DL-01: register a named result (or a file) of this run.

        ``required_fields`` (alias ``required``) names payload fields, not other
        deliverables; a missing field is refused with ``missing_fields``.
        """
        return self.session.deliverables.publish_deliverable(
            name, payload, kind=kind, path=path, object_id=object_id,
            required=required, required_fields=required_fields,
        )

    def render_deliverable(self, name, camera=None, lighting=None, object_id=None, save_png=True):
        """DL-02: render the view and register the image under ``name``.

        ``lighting`` accepts a preset name, an environment object, or the task
        shape ``{name, preset, ambient, lights}``; only the name/preset is used
        (the renderer builds that rig) instead of passing the dict to
        ``set_environment`` and failing.
        """
        if isinstance(lighting, dict):
            lighting = lighting.get("preset") or lighting.get("name")
        return self.session.deliverables.render_deliverable(name, camera=camera, lighting=lighting,
                                                            object_id=object_id, save_png=save_png)

    def build_report(self, object_id=None, diagnosis=None, repairs=None, remaining=None, extra=None, name="report"):
        """DL-03: assemble diagnosis / repairs / remaining from the session and register it."""
        return self.session.deliverables.build_report(object_id, diagnosis=diagnosis, repairs=repairs,
                                                      remaining=remaining, extra=extra, name=name)

    def deliverable_checklist(self, required=None, object_id=None):
        """DL-04: which required names are registered and what they still miss."""
        return self.session.deliverables.deliverable_checklist(list(required or []), object_id)

    def finish_task(self, deliverables=None, required=None, report=None, object_id=None):
        """DL-05: write every deliverable of the run and report what is missing."""
        return self.session.deliverables.finish_task(deliverables, required=required, report=report,
                                                     object_id=object_id)

    def list_deliverables(self, object_id=None):
        """DL-06: the deliverables registered so far."""
        return self.session.deliverables.list_deliverables(object_id)

    def render_rgb_deliverable(self, name, camera=None, lighting=None, object_id=None):
        """CO-26: ``render_rgb`` with a name — the image is a deliverable."""
        return self.session.deliverables.render_deliverable(name, camera=camera, lighting=lighting,
                                                            object_id=object_id)

    # ------------------------------------------------- scan quality (SC)
    def classify_scan_artifacts(self, object_id=None, outlier_scale=6.0, isolated_spacings=3.0, limit=40):
        """SC-01: outliers, ghosts and normal flips with their evidence."""
        return self.session.quality.classify_scan_artifacts(
            object_id, outlier_scale=outlier_scale, isolated_spacings=isolated_spacings, limit=limit)

    def repair_scan_artifacts(self, object_id=None, classes=None, protect_preserve=True):
        """SC-02: repair the named artefact classes, keep legitimate structure."""
        return self.session.quality.repair_scan_artifacts(object_id, classes=classes,
                                                          protect_preserve=protect_preserve)

    def assess_completeness(self, object_id=None, views=8, resolution=320, symmetry=True):
        """SC-03: observed / repairable / unrecoverable per component."""
        return self.session.quality.assess_completeness(object_id, views=views, resolution=resolution,
                                                        symmetry=symmetry)

    def fill_missing_regions(self, object_id=None, regions=None, copies=1):
        """SC-04: fill repairable components by mirroring observed surface onto the gap."""
        return self.session.quality.fill_missing_regions(object_id, regions=regions, copies=copies)

    def reduce_gaussian_count(self, object_id=None, keep=0.5, protect_all=True):
        """SC-05: keep the splats that matter most, down to ``keep`` of the count."""
        return self.session.quality.reduce_gaussian_count(object_id, keep=keep, protect_all=protect_all)
    def silhouette_iou(self, object_id=None, camera_id=None):
        """RP-06: how much of the frame the object's silhouette lights."""
        cam = self.session.views.get_camera(camera_id)
        return {"iou": self.session.quality.silhouette_iou(object_id, camera=cam)}
    def optimize_asset(self, object_id=None, target_ratio=0.5, min_iou=0.85, min_psnr=20.0, protect_all=True,
                       resolution=256, max_trials=4, apply=False):
        """RP-06: the densest retention that keeps the look (silhouette IoU + PSNR), optionally applied."""
        return self.session.quality.optimize_asset(object_id, target_ratio=target_ratio, min_iou=min_iou,
                                                   min_psnr=min_psnr, protect_all=protect_all,
                                                   resolution=resolution, max_trials=max_trials, apply=apply)

    def convert_gaussian_representation(self, target="2DGS", object_id=None, *, representation=None):
        """3DGS <-> 2DGS. ``target`` is the representation to reach ("2DGS" /
        "3DGS"); a bare object name passed first is read as the object, since
        no representation is named that.  ``representation=`` is the same
        argument under the name the catalogue prints for it."""
        if representation is not None:
            target = representation
        if isinstance(target, str) and target.upper() not in ("3DGS", "2DGS"):
            if object_id is not None:
                raise GSBlenderError(f"target must be 3DGS or 2DGS, not {target!r}",
                                     code="bad_argument")
            object_id, target = target, "2DGS"
        return self.session.interop.convert_gaussian_representation(target, object_id)

    def export_material_metadata(self, path=None, object_id=None):
        return self.session.interop.save_material_metadata(path, object_id)

    def export_region_annotations(self, path=None, object_id=None):
        return self.session.interop.save_region_annotations(path, object_id)

    def import_region_annotations(self, path, object_id=None, rename_existing=False):
        return self.session.interop.import_region_annotations(path, object_id, rename_existing)

    def validate_asset_compatibility(self, spec=None, required=None, object_id=None):
        """IO-06: is this asset loadable by a consumer with ``required`` needs?

        ``spec`` is a spec dict *or* a path to a ``.spec.json``; when it is a
        bare string that is the usual SDK object-name shorthand, it names the
        object to describe rather than a file to read.
        """
        if isinstance(spec, str) and not spec.lower().endswith((".json", ".ply", ".npz", ".splat")) \
                and object_id is None:
            # a file path is a spec path / an asset file, not an object name
            object_id, spec = spec, None
        return self.session.interop.validate_asset_compatibility(spec, required, object_id)

    def describe_asset_file(self, path):
        return self.session.interop.describe_asset_file(path)

    def get_asset_spec(self, object_id=None):
        return self.session.interop.get_asset_spec(object_id)

    # --------------------------------------------- material graph (#8)
    def get_material_node_tree(self, material=None, graph_id=None):
        return self.session.node_tree.get_material_node_tree(material, graph_id)

    def create_material_node(self, node_type, params=None, inputs=None, graph_id=None, name=None):
        return self.session.node_tree.create_material_node(node_type, params, inputs, graph_id, name)

    def connect_material_nodes(self, from_node, to_node, from_socket="Color", to_socket="Base Color",
                               graph_id=None):
        return self.session.node_tree.connect_material_nodes(from_node, to_node, from_socket, to_socket,
                                                             graph_id)

    def modify_shader_parameter(self, parameter, value, node=None, graph_id=None):
        return self.session.node_tree.modify_shader_parameter(parameter, value, node, graph_id)

    def replace_shader_node(self, node, node_type="principled", params=None, graph_id=None):
        return self.session.node_tree.replace_shader_node(node, node_type, params, graph_id)

    def create_procedural_material(self, preset="metal", name=None, graph_id=None):
        return self.session.node_tree.create_procedural_material(preset, name, graph_id)

    def bake_material_to_gaussians(self, graph_id=None, object_id=None, region_id=None):
        return self.session.node_tree.bake_material_to_gaussians(graph_id, object_id, region_id)

    def validate_material_graph(self, graph_id=None):
        return self.session.node_tree.validate_material_graph(graph_id)

    # ------------------------------------------ joint diagnosis (#7)
    def diagnose_material_geometry_coupling(self, object_id=None, region_id=None):
        return self.session.joint.diagnose_material_geometry_coupling(object_id, region_id)

    def diagnose_lighting_material_ambiguity(self, object_id=None, region_id=None):
        return self.session.joint.diagnose_lighting_material_ambiguity(object_id, region_id)

    def diagnose_brdf_inconsistency(self, object_id=None, region_id=None):
        return self.session.joint.diagnose_brdf_inconsistency(object_id, region_id)

    def diagnose_normal_material_conflict(self, object_id=None, region_id=None):
        return self.session.joint.diagnose_normal_material_conflict(object_id, region_id)

    def rank_possible_error_sources(self, symptom, object_id=None, region_id=None):
        return self.session.joint.rank_possible_error_sources(symptom, object_id, region_id)

    def recommend_diagnostic_experiment(self, symptom, object_id=None, region_id=None):
        return self.session.joint.recommend_diagnostic_experiment(symptom, object_id, region_id)

    # ------------------------------------------------ grounding (#6)
    def ground_text_to_region(self, query, object_id=None, create_region=True, embedder=None,
                              camera_id=None, threshold=0.5, name=None):
        """MG-01: text -> region.  A query naming several properties resolves on their intersection."""
        return self.session.grounding.ground_text_to_region(query, object_id, create_region, embedder,
                                                            camera_id, threshold, name)

    def ground_image_to_region(self, reference=None, object_id=None, camera_id=None, embedder=None,
                               region_id=None, name=None, threshold=0.5):
        return self.session.grounding.ground_image_to_region(reference, object_id, camera_id, embedder,
                                                             region_id, name, threshold)

    def ground_point_to_gaussian(self, point, object_id=None, radius=None, name=None, grow=True):
        return self.session.grounding.ground_point_to_gaussian(point, object_id, radius, name, grow)

    def ground_pixel_to_gaussian(self, x, y, object_id=None, camera_id=None, radius=1, name=None):
        return self.session.grounding.ground_pixel_to_gaussian(x, y, object_id, camera_id, radius, name)

    def ground_bbox_to_region(self, bbox, space="world", object_id=None, camera_id=None, mode="inside", name=None):
        return self.session.grounding.ground_bbox_to_region(bbox, space, object_id, camera_id, mode, name)

    def ground_multimodal_query(self, text=None, point=None, pixel=None, bbox=None, bbox_space="world",
                                region_id=None, strip_plane=None, object_id=None, camera_id=None,
                                name=None, combine="intersect", pixel_radius=1):
        return self.session.grounding.ground_multimodal_query(text, point, pixel, bbox, bbox_space,
                                                              region_id, strip_plane, object_id, camera_id,
                                                              name, combine, pixel_radius)

    def resolve_ambiguous_region(self, query, object_id=None, max_candidates=5):
        return self.session.grounding.resolve_ambiguous_region(query, object_id, max_candidates)

    def register_region_alias(self, region_id, alias, object_id=None):
        return self.session.grounding.register_region_alias(region_id, alias, object_id)

    # ---------------------------------------------- active perception (#5)
    def get_observation_uncertainty(self, object_id=None, region_id=None):
        return self.session.active.get_observation_uncertainty(object_id, region_id)

    def find_unobserved_regions(self, object_id=None, cells=6, min_gaussians=24):
        return self.session.active.find_unobserved_regions(object_id, cells, min_gaussians)

    def estimate_view_information_gain(self, position=None, target=None, camera_id=None,
                                       object_id=None, region_id=None, lighting=None):
        return self.session.active.estimate_view_information_gain(position, target, camera_id,
                                                                 object_id, region_id, lighting)

    def suggest_next_best_view(self, object_id=None, region_id=None, candidates=32, top=5,
                               lighting=None, min_gain=1e-4):
        return self.session.active.suggest_next_best_view(object_id, region_id, candidates, top,
                                                         lighting, min_gain)

    def capture_targeted_view(self, position=None, target=None, camera_id=None, object_id=None,
                              resolution=None, lighting=None, name=None):
        return self.session.active.capture_targeted_view(position, target, camera_id, object_id,
                                                         resolution, lighting, name)

    def verify_region_visibility(self, region_id, object_id=None, min_ratio=0.9, min_views=1):
        return self.session.active.verify_region_visibility(region_id, object_id, min_ratio, min_views)

    def plan_observation_sequence(self, object_id=None, region_id=None, views=6, candidates=24,
                                  target_uncertainty=0.05, lightings=None):
        return self.session.active.plan_observation_sequence(object_id, region_id, views, candidates,
                                                             target_uncertainty, lightings)

    # --------------------------------------------------------- safety (#4)
    def preview_action(self, action, args=None):
        return self.session.safety.preview_action(action, args)

    def estimate_action_impact(self, action, args=None):
        return self.session.safety.estimate_action_impact(action, args)

    def validate_action_scope(self, action, args=None, allowed_region=None, allowed_indices=None,
                              raise_on_violation=None):
        return self.session.safety.validate_action_scope(action, args, allowed_region,
                                                        allowed_indices, raise_on_violation)

    def set_protected_regions(self, regions=None, object_id=None, whole_object=False, reason="",
                              clear=False, scope="material+geometry"):
        return self.session.safety.set_protected_regions(regions, object_id, whole_object, reason, clear, scope)

    def set_operation_constraints(self, forbidden_tools=None, max_affected_ratio=None,
                                  param_ranges=None, strict=None, require_approval=None, reset=False):
        return self.session.safety.set_operation_constraints(forbidden_tools, max_affected_ratio,
                                                             param_ranges, strict, require_approval,
                                                             reset)

    def request_action_approval(self, action, args=None, reason="", approve=False, token=None):
        return self.session.safety.request_action_approval(action, args, reason, approve, token)

    def verify_postconditions(self, action, after=None, args=None):
        return self.session.safety.verify_postconditions(action, after, args)

    # ----------------------------------------------------------- diff (#3)
    def diff_gaussian_attributes(self, before=None, after=None, threshold=1e-6, limit=32):
        return self.session.diff.diff_gaussian_attributes(before, after, threshold, limit)

    def diff_geometry(self, before=None, after=None):
        return self.session.diff.diff_geometry(before, after)

    def diff_region_structure(self, before=None, after=None):
        return self.session.diff.diff_region_structure(before, after)

    def diff_material_parameters(self, before=None, after=None, region_id=None):
        return self.session.diff.diff_material_parameters(before, after, region_id)

    def diff_rendering(self, before=None, after=None, camera_id=None, resolution=None):
        return self.session.diff.diff_rendering(before, after, camera_id, resolution)

    def compare_asset_versions(self, before=None, after=None, camera_id=None, include_render=False):
        return self.session.diff.compare_asset_versions(before, after, camera_id, include_render)

    def generate_asset_change_report(self, before=None, after=None, camera_id=None, write=True):
        return self.session.diff.generate_asset_change_report(before, after, camera_id, write)

    # -------------------------------------------------------- surface (#2)
    def build_surface_graph(self, object_id=None, region_id=None, component=None, k=None,
                            tang_cos=0.5, normal_cos=0.5, use_visibility=False, rebuild=False):
        return self.session.surface.build_surface_graph(object_id, region_id, component, k,
                                                        tang_cos, normal_cos, use_visibility, rebuild)

    def get_surface_neighbors(self, indices=None, object_id=None, hops=1, limit=32):
        return self.session.surface.get_surface_neighbors(indices, object_id, hops, limit)

    def get_surface_connectivity(self, object_id=None):
        return self.session.surface.get_surface_connectivity(object_id)

    def detect_surface_components(self, object_id=None, min_size=32, limit=32):
        return self.session.surface.detect_surface_components(object_id, min_size, limit)

    def detect_material_boundaries(self, object_id=None, region_id=None, threshold=0.15, limit=4000):
        return self.session.surface.detect_material_boundaries(object_id, region_id, threshold, limit)

    def trace_surface_path(self, start, end, object_id=None, max_steps=100000):
        return self.session.surface.trace_surface_path(start, end, object_id, max_steps)

    def get_surface_geodesic_distance(self, source=None, object_id=None, max_nodes=200000, *,
                                      point=None, index=None):
        """GB-07: distance from one gaussian across the surface.

        ``source`` is a row or a stable id.  A planner that has a position
        writes ``point=`` (the nearest gaussian is the source) and one that
        counted rows writes ``index=``; both name the same gaussian.
        """
        if source is None and point is not None:
            g = self.session.get(object_id)
            from gsblender.core.pointcloud import knn

            _, nb = knn(np.asarray(g.position, np.float64), np.asarray([point], np.float64), 1)
            source = int(np.asarray(nb).reshape(-1)[0])
        if source is None and index is not None:
            source = int(index)
        if source is None:
            raise GSBlenderError("get_surface_geodesic_distance needs the source gaussian "
                                 "(source=<row or stable id>, index=<row> or point=[x, y, z])",
                                 code="bad_argument")
        return self.session.surface.get_surface_geodesic_distance(source, object_id, max_nodes)

    def detect_surface_gaps(self, object_id=None, radius_factor=2.5, limit=64):
        return self.session.surface.detect_surface_gaps(object_id, radius_factor, limit)

    # ------------------------------------------ components (GB-09 .. GB-17)
    def decompose_components(self, object_id=None, names=None, min_size=96, crease_deg=53.0, texture=True,
                             write_regions=True, extra_seeds=None, scale_mode="auto"):
        """GB-09: split an object into named components from geometry alone."""
        return self.session.surface.decompose_components(
            object_id, names=names, min_size=min_size, crease_deg=crease_deg, texture=texture,
            write_regions=write_regions, extra_seeds=extra_seeds, scale_mode=scale_mode)

    def create_component(self, name, indices=None, object_id=None, pivot=None, axis=None, quarter=None,
                         description="", region_ids=None):
        """GB-10: define a component from a selection, indices or existing regions.

        ``region_ids`` is the shape a plan naturally uses when the asset already
        has a region segmentation ("promote these regions to components").
        """
        if region_ids:
            g = self.session.get(object_id)
            rs = self.session.regions.get(g.name)
            if rs is None:
                raise GSBlenderError(
                    f"object {g.name!r} has no regions to promote",
                    code="missing_precondition",
                    detail={"missing": ["regions"], "next_tool": "auto_regions",
                            "hint": "create regions first or pass indices="},
                )
            mask = np.zeros(g.count, dtype=bool)
            unknown = []
            for rid in region_ids:
                try:
                    mask |= rs.mask(rid)
                except (KeyError, ValueError):
                    unknown.append(str(rid))
            if unknown:
                raise GSBlenderError(
                    f"unknown region(s) {unknown}",
                    code="invalid_region",
                    detail={"unknown": unknown, "known": sorted(rs.material) + sorted(rs.component)},
                )
            extra = np.nonzero(mask)[0]
            indices = extra if indices is None else np.union1d(np.asarray(indices, dtype=np.int64), extra)
        return self.session.surface.create_component(name, indices, object_id, pivot, axis, quarter, description)

    def set_component_hierarchy(self, edges=None, object_id=None, parent=None, children=None):
        """GB-11: parent/child edges, e.g. ``[["seat", "back"], ...]`` (or ``parent=`` + ``children=``)."""
        if edges is None:
            edges = [[parent, c] for c in (children or [])]
        return self.session.surface.set_component_hierarchy(edges, object_id)

    def estimate_component_pivots(self, object_id=None, mode="auto", overrides=None):
        """GB-12: a pivot and a main axis per component."""
        return self.session.surface.estimate_component_pivots(object_id, mode, overrides)

    def detect_assembly_connections(self, object_id=None, max_gap=None, samples=3000, tolerance=None):
        """GB-13: how touching components are attached.

        ``tolerance`` is the word a task uses for ``max_gap``; accept it rather
        than making the caller learn the catalogue's spelling.
        """
        if tolerance is not None and max_gap is None:
            max_gap = tolerance
        return self.session.surface.detect_assembly_connections(object_id, max_gap, samples)

    def plan_disassembly(self, object_id=None, base_hint=None):
        """GB-14: removal order and explode offsets."""
        return self.session.surface.plan_disassembly(object_id, base_hint)

    def transform_component(self, name, translation=None, rotation_deg=None, pivot=None, object_id=None,
                            with_children=True, reset=False):
        """GB-15: rigid transform about a component pivot (children follow)."""
        return self.session.surface.transform_component(name, translation, rotation_deg, pivot, object_id,
                                                        with_children, reset)

    def export_hierarchy(self, object_id=None):
        """GB-16: components, hierarchy, pivots, axes and connections as one dict."""
        return self.session.surface.export_hierarchy(object_id)

    def list_components(self, object_id=None):
        """GB-17: every component with size, bounds, pivot and parent."""
        return self.session.surface.list_components(object_id)

    # ------------------------------------------------------- identity (#1)
    def get_gaussian_identity(self, indices=None, object_id=None):
        return self.session.identity.get_gaussian_identity(indices, object_id)

    def track_gaussian_lineage(self, stable_id, object_id=None, depth=4):
        return self.session.identity.track_gaussian_lineage(stable_id, object_id, depth)

    def match_gaussians(self, source, target=None, max_distance=None, allow_merge=True):
        return self.session.identity.match_gaussians(source, target, max_distance, allow_merge)

    def track_region_lineage(self, region_id, label=None, object_id=None, snapshot=False):
        if snapshot:
            self.session.identity.snapshot_region(region_id, object_id, label)
        return self.session.identity.track_region_lineage(region_id, label, object_id)

    def resolve_stale_selection(self, indices=None, object_id=None, radius=None, position=None):
        return self.session.identity.resolve_stale_selection(indices, object_id, radius, position)

    def get_identity_confidence(self, object_id=None, source=None, max_distance=None):
        return self.session.identity.get_identity_confidence(object_id, source, max_distance)

    def validate_action(self, action: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """HC-16."""
        args = dict(args or {})
        problems = []
        fn = getattr(self, action, None)
        if fn is None or action not in TOOL_SPECS:
            return {"valid": False, "problems": [f"unknown action {action!r}"]}
        spec = TOOL_SPECS[action]
        sig = inspect.signature(fn)
        for pname, param in sig.parameters.items():
            if param.default is inspect.Parameter.empty and pname not in args:
                problems.append(f"missing argument {pname!r}")
        for pname in ("object_id",):
            if args.get(pname) is not None and args[pname] not in self.session.objects:
                problems.append(f"unknown object {args[pname]!r}")
        rid = args.get("region_id")
        if rid is not None:
            ok = any(rid in rs.material or rid in rs.component for rs in self.session.regions.values())
            if not ok:
                problems.append(f"unknown region {rid!r}")
        budget = self.session.control.get_task_status()["budget_left"]
        if budget is not None and budget <= 0:
            problems.append("operation budget exhausted")
        return {"valid": not problems, "problems": problems, "action": action, "plan_id": spec["id"],
                "would_consume": 1, "budget_left": budget}


# ---------------------------------------------------------------- tool table
def _spec(id_: str, layer: str, group: str, dispatch: str, description: str, **extra) -> Dict[str, Any]:
    return {"id": id_, "layer": layer, "group": group, "dispatch": dispatch,
            "description": description, **extra}


TOOL_SPECS: Dict[str, Dict[str, Any]] = {
    # Scene Understanding
    "get_scene_info": _spec("SU-01", "core", "scene", "sdk", "Summarise the loaded scene (objects, regions, lighting state)."),
    "list_objects": _spec("SU-02", "core", "scene", "sdk", "List all objects in the session (and Blender scene if connected)."),
    "get_object_info": _spec("SU-03", "core", "scene", "sdk", "Describe one gaussian asset for an agent (counts, ranges, material status)."),
    "get_selected_objects": _spec("SU-04", "core", "scene", "sdk", "Report the current gaussian selection."),
    "get_object_hierarchy": _spec("SU-05", "core", "scene", "sdk", "Parent/child hierarchy of the scene."),
    "get_object_bounds": _spec("SU-06", "core", "scene", "sdk", "Axis aligned bounds including gaussian extent."),
    "get_object_transform": _spec("SU-07", "core", "scene", "sdk", "Position / rotation / scale of an object."),
    "get_scene_lighting": _spec("SU-08", "core", "scene", "sdk", "Describe environment and direct lights."),
    "get_gaussian_count": _spec("SU-09", "core", "gaussian", "sdk", "Gaussian count (total / active / deleted)."),
    "get_gaussian_attributes": _spec("SU-10", "core", "gaussian", "sdk", "List gaussian attributes with shapes and edit tools."),
    "get_gaussian_statistics": _spec("SU-11", "core", "gaussian", "sdk", "Statistics of position/scale/opacity/material."),
    "get_sh_attributes": _spec("SU-12", "core", "gaussian", "sdk", "Spherical harmonics degree and coefficient stats."),
    "get_gaussian_distribution": _spec("SU-13", "core", "gaussian", "sdk", "Spatial distribution (PCA axes, histograms)."),
    "get_gaussian_visibility": _spec("SU-14", "core", "gaussian", "sdk", "Visibility statistics of gaussians."),
    "get_gaussian_normal": _spec("SU-15", "core", "gaussian", "sdk", "Normals or normal-estimate statistics."),
    "get_gaussian_material": _spec("SU-16", "core", "gaussian", "sdk", "Material parameters of an object or region."),
    # Camera & observation
    "get_camera_info": _spec("CO-01", "perception", "camera", "sdk", "Camera intrinsics and extrinsics."),
    "set_camera_pose": _spec("CO-02", "perception", "camera", "sdk", "Place the camera at a position looking at a target."),
    "orbit_camera": _spec("CO-03", "perception", "camera", "sdk", "Orbit the camera around the object."),
    "zoom_camera": _spec("CO-04", "perception", "camera", "sdk", "Zoom in or out (factor < 1 moves closer)."),
    "focus_object": _spec("CO-05", "perception", "camera", "sdk", "Frame the whole object."),
    "focus_region": _spec("CO-06", "perception", "camera", "sdk", "Frame a material region."),
    "set_camera_fov": _spec("CO-07", "perception", "camera", "sdk", "Change horizontal field of view."),
    "save_camera_pose": _spec("CO-08", "perception", "camera", "sdk", "Save the current pose under a name."),
    "generate_orbit_views": _spec("CO-09", "perception", "views", "sdk", "Generate a ring of orbit cameras."),
    "generate_turntable_video": _spec("CO-10", "perception", "views", "sdk", "Render a continuous turntable (frames + video)."),
    "generate_spherical_views": _spec("CO-11", "perception", "views", "sdk", "Spherical (pole-covering) camera set."),
    "generate_local_views": _spec("CO-12", "perception", "views", "sdk", "Close-up views of a region."),
    "adaptive_view_sampling": _spec("CO-13", "perception", "views", "sdk", "Add views where the surface is unobserved."),
    "get_view_coverage": _spec("CO-14", "perception", "views", "sdk", "Surface coverage of the current camera set."),
    "get_view_visibility": _spec("CO-15", "perception", "views", "sdk", "Per gaussian visibility across views."),
    "render_rgb": _spec(
        "CO-16", "perception", "render", "sdk",
        "Delivery RGB (lit, SH-based) image of the current view; after a material edit this is the "
        "before/after evidence channel. render_material_preview is diagnostic only.",
        params={"camera_id": str, "object_id": str, "format": str, "resolution": int, "save_as": str}),
    "render_orbit": _spec(
        "CO-27", "perception", "render", "sdk",
        "Evenly spaced turntable frames in one call, with pixels or file paths.",
        params={"object_id": str, "views": int, "resolution": int, "channel": str,
                "format": str, "elevation_deg": float, "radius": float}),
    "render_depth": _spec("CO-17", "perception", "render", "sdk", "Depth map of the current view."),
    "render_normal": _spec("CO-18", "perception", "render", "sdk", "Normal map of the current view."),
    "render_alpha": _spec("CO-19", "perception", "render", "sdk", "Alpha (coverage) map."),
    "render_albedo": _spec("CO-20", "perception", "render", "sdk", "Albedo map (view independent)."),
    "render_roughness": _spec("CO-21", "perception", "render", "sdk", "Roughness map."),
    "render_metallic": _spec("CO-22", "perception", "render", "sdk", "Metallic map."),
    "render_gaussian_id": _spec("CO-23", "perception", "render", "sdk", "Integer Gaussian ID map (pixel <-> gaussian)."),
    "render_region_id": _spec("CO-24", "perception", "render", "sdk", "Region ID map."),
    "render_visibility": _spec("CO-25", "perception", "render", "sdk", "Per-pixel visibility map."),
    # Selection
    "select_all_gaussians": _spec("GS-01", "selection", "select", "sdk", "Select all gaussians."),
    "select_gaussian_by_id": _spec("GS-02", "selection", "select", "sdk", "Select gaussians by id."),
    "select_gaussians_by_bounds": _spec("GS-03", "selection", "select", "sdk", "Select by box / sphere."),
    "select_gaussians_by_position": _spec("GS-04", "selection", "select", "sdk", "Select by coordinate range."),
    "select_gaussians_by_normal": _spec("GS-05", "selection", "select", "sdk", "Select by normal direction."),
    "select_gaussians_by_opacity": _spec("GS-06", "selection", "select", "sdk", "Select by opacity."),
    "select_gaussians_by_scale": _spec("GS-07", "selection", "select", "sdk", "Select by scale."),
    "select_visible_gaussians": _spec("GS-08", "selection", "select", "sdk", "Select gaussians visible from a camera."),
    "select_by_screen_mask": _spec("GS-09", "selection", "visual", "sdk", "Select through a 2D mask with multi-view voting."),
    "select_by_polygon": _spec("GS-10", "selection", "visual", "sdk", "Select through a screen polygon."),
    "select_by_brush": _spec("GS-11", "selection", "visual", "sdk", "Brush selection (optional depth tolerance)."),
    "select_by_region_id": _spec("GS-12", "selection", "visual", "sdk", "Select a region's gaussians."),
    "select_by_region_name": _spec("GS-12b", "selection", "visual", "sdk", "Select a region by name."),
    "select_by_image_embedding": _spec("GS-13", "selection", "semantic", "sdk", "Select using an image/text embedding model.", requires="segmentation model"),
    "select_by_text_prompt": _spec("GS-14", "selection", "semantic", "sdk", "Select with a natural language prompt.", requires="text-promptable segmenter"),
    "select_by_reference_image": _spec("GS-15", "selection", "semantic", "sdk", "Select using a reference image.", requires="matching embedder"),
    "create_region": _spec("GS-16", "selection", "region", "sdk", "Create a material/component region from a selection, mask or polygon."),
    "list_regions": _spec("GS-26", "selection", "region", "sdk", "Every region of an object (or of the scene) with what it covers."),
    "merge_regions": _spec("GS-17", "selection", "region", "sdk", "Merge regions."),
    "split_region": _spec("GS-18", "selection", "region", "sdk", "Split a region by connectivity / material / position."),
    "auto_regions": _spec("GS-18b", "selection", "region", "sdk",
                          "Build regions for an asset that has none (connectivity/position/color).", mutates=True),
    "delete_region": _spec("GS-19", "selection", "region", "sdk", "Delete a region definition."),
    "rename_region": _spec("GS-20", "selection", "region", "sdk", "Rename a region."),
    "get_region_info": _spec("GS-21", "selection", "region", "sdk", "Region description and hierarchy."),
    "get_region_statistics": _spec("GS-22", "selection", "region", "sdk", "Region-level gaussian and material statistics."),
    "get_region_neighbors": _spec("GS-23", "selection", "region", "sdk", "Regions touching this region."),
    "get_region_boundary": _spec("GS-24", "selection", "region", "sdk", "Boundary gaussians of a region."),
    "propagate_region_multiview": _spec("GS-25", "selection", "region", "sdk", "Grow a region label across views."),
    # Material
    "get_material": _spec("ME-01", "material", "read", "sdk", "Material of a region."),
    "get_albedo": _spec("ME-02", "material", "read", "sdk", "Albedo of a region."),
    "get_roughness": _spec("ME-03", "material", "read", "sdk", "Roughness of a region."),
    "get_metallic": _spec("ME-04", "material", "read", "sdk", "Metallic of a region."),
    "get_brdf_type": _spec("ME-05", "material", "read", "sdk", "Active BRDF adapter."),
    "get_material_distribution": _spec("ME-06", "material", "read", "sdk", "Material parameter distribution."),
    "get_material_histogram": _spec("ME-07", "material", "read", "sdk", "Histogram of one material parameter."),
    "get_material_uncertainty": _spec("ME-08", "material", "read", "sdk", "Material uncertainty from reconstruction confidence."),
    "set_albedo": _spec("ME-09", "material", "edit", "sdk", "Set base colour of a region / gaussian set.", mutates=True),
    "set_roughness": _spec("ME-10", "material", "edit", "sdk", "Set roughness.", mutates=True),
    "set_metallic": _spec("ME-11", "material", "edit", "sdk", "Set metallic.", mutates=True),
    "set_material": _spec("ME-12", "material", "edit", "sdk",
                          "Set albedo + roughness + metallic in one transaction; albedo follows into SH "
                          "(sync_sh default on), so render_rgb reflects the edit.", mutates=True),
    "set_material_range": _spec("ME-13", "material", "edit", "sdk", "Rescale a parameter into a range.", mutates=True),
    "adjust_material": _spec("ME-14", "material", "edit", "sdk", "Relative adjust (scale + offset).", mutates=True),
    "copy_material": _spec("ME-15", "material", "edit", "sdk", "Copy material between regions.", mutates=True),
    "assign_material": _spec("ME-16", "material", "edit", "sdk", "Assign a material dict to a region.", mutates=True),
    "interpolate_material": _spec("ME-17", "material", "edit", "sdk", "Interpolate two region materials.", mutates=True),
    "normalize_material": _spec("ME-18", "material", "edit", "sdk", "Clamp parameters into physical range.", mutates=True),
    "set_material_prior": _spec("ME-19", "material", "advanced", "sdk", "Store a region material prior.", mutates=True),
    "set_parameter_constraint": _spec("ME-20", "material", "advanced", "sdk", "Constrain a parameter to a range.", mutates=True),
    "smooth_material": _spec("ME-21", "material", "advanced", "sdk", "Surface-aware material smoothing.", mutates=True),
    "preserve_boundary": _spec("ME-22", "material", "advanced", "sdk", "Lock region boundary band.", mutates=True),
    "enforce_region_consistency": _spec("ME-23", "material", "advanced", "sdk", "Pull region parameters to their median.", mutates=True),
    "detect_material_outliers": _spec("ME-24", "material", "advanced", "sdk", "Robust outlier detection.", mutates=False),
    "restore_material_region": _spec("ME-25", "material", "advanced", "sdk", "Restore a region to its pre-edit material.", mutates=True),
    "compare_material_versions": _spec("ME-26", "material", "advanced", "sdk", "Compare material versions / checkpoints."),
    "classify_material": _spec("ME-27", "material", "reconstruct", "sdk", "Classify the material type of a region."),
    "segment_material_regions": _spec("MW-01", "material", "reconstruct", "sdk",
                                      "Split each component into material regions from albedo / roughness / metallic.",
                                      mutates=True),
    "reconstruct_materials": _spec("MW-02", "material", "reconstruct", "sdk",
                                   "Estimate, physicalise and write one material per region.", mutates=True),
    "verify_material_fit": _spec("MW-03", "material", "diagnose", "sdk",
                                 "Coherence, physical range and unchanged rows of a written material set; "
                                 "pass regions=[...] to verify named regions directly."),
    "capture_material_state": _spec("MW-03b", "material", "diagnose", "sdk",
                                    "The material fields before a write, for a later verify."),
    "apply_material_spec": _spec("MW-04", "material", "edit", "sdk",
                                 "Write a named material spec onto the regions by class or nearest value.", mutates=True),
    "build_material_library": _spec("MW-05", "material", "deliver", "sdk",
                                    "Collect the materials of several assets into one library deliverable."),
    "diagnose_reflection_anomaly": _spec("MW-06", "material", "diagnose", "sdk",
                                         "Attribute a reflection anomaly to parameters, normals or lighting."),
    "estimate_albedo": _spec("ME-28", "material", "reconstruct", "sdk", "Estimate albedo (remove specular SH).", mutates=True),
    "estimate_sh_base_colour": _spec("ME-35", "material", "reconstruct", "sdk",
                                     "SH -> base colour from the views that show each splat.", mutates=True),
    "estimate_roughness": _spec("ME-29", "material", "reconstruct", "sdk", "Estimate roughness.", mutates=True),
    "estimate_metallic": _spec("ME-30", "material", "reconstruct", "sdk", "Estimate metallic.", mutates=True),
    "reconstruct_material": _spec("ME-31", "material", "reconstruct", "sdk", "Full material reconstruction.", mutates=True),
    "reconstruct_region_material": _spec("ME-32", "material", "reconstruct", "sdk", "Region material reconstruction incl. unobserved.", mutates=True),
    "fuse_multiview_material": _spec("ME-33", "material", "reconstruct", "sdk", "Multi-view material fusion.", mutates=True),
    "estimate_material_confidence": _spec("ME-34", "material", "reconstruct", "sdk", "Per-gaussian material confidence.", mutates=True),
    # Geometry
    "set_position": _spec("GE-01", "geometry", "edit", "sdk", "Move gaussians.", mutates=True),
    "set_rotation": _spec("GE-02", "geometry", "edit", "sdk", "Rotate gaussians.", mutates=True),
    "set_scale": _spec("GE-03", "geometry", "edit", "sdk", "Rescale gaussians.", mutates=True),
    "set_opacity": _spec("GE-04", "geometry", "edit", "sdk", "Set opacity.", mutates=True),
    "set_normal": _spec("GE-05", "geometry", "edit", "sdk", "Set normals.", mutates=True),
    "transform_region": _spec("GE-06", "geometry", "edit", "sdk", "Rigid transform of a region.", mutates=True),
    "delete_gaussians": _spec("GE-07", "geometry", "edit", "sdk", "Delete gaussians.", mutates=True),
    "duplicate_gaussians": _spec("GE-08", "geometry", "edit", "sdk", "Duplicate gaussians.", mutates=True),
    "filter_gaussians": _spec("GE-09", "geometry", "edit", "sdk", "Rule-based filter (select/delete/hide).", mutates=True),
    "repair_gaussians": _spec("GE-10", "geometry", "edit", "sdk", "Repair degenerate gaussians.", mutates=True),
    "get_disk_normal": _spec("GE-11", "geometry", "2dgs", "sdk", "2DGS disk normals."),
    "set_disk_normal": _spec("GE-12", "geometry", "2dgs", "sdk", "Set 2DGS disk normals.", mutates=True),
    "get_tangent_frame": _spec("GE-13", "geometry", "2dgs", "sdk", "2DGS tangent frame."),
    "adjust_disk_scale": _spec("GE-14", "geometry", "2dgs", "sdk", "Resize disk in-plane axes.", mutates=True),
    "estimate_surface_normal": _spec("GE-15", "geometry", "2dgs", "sdk", "Re-estimate normals by local PCA.", mutates=True),
    "detect_surface_inconsistency": _spec("GE-16", "geometry", "2dgs", "sdk", "Detect inconsistent normals."),
    "repair_surface_orientation": _spec("GE-17", "geometry", "2dgs", "sdk", "Flip wrong-facing normals.", mutates=True),
    "check_surface_coverage": _spec("GE-18", "geometry", "2dgs", "sdk",
                                    "Bounding-box voxel occupancy (volume statistic, not surface closure)."),
    "fill_surface_holes": _spec("GE-21", "geometry", "edit", "sdk",
                                "Complete under-covered surface by appending tangent-plane copies of the "
                                "source splats; real openings are reported, not filled.", mutates=True),
    "measure_surface_coverage": _spec("GE-20", "geometry", "evaluate", "sdk",
                                      "Rendered surface coverage: solid / empty fraction of the silhouette over orbit views."),
    "validate_material_geometry": _spec("GE-19", "geometry", "validate", "sdk", "Pre-flight checks for a region edit."),
    # Rendering
    "render_current_scene": _spec("PR-01", "rendering", "render", "sdk", "Physically shaded render of the current view."),
    "render_material_preview": _spec(
        "PR-02", "rendering", "render", "sdk",
        "Diagnostic albedo/roughness/metallic preview; not delivery RGB (use render_rgb for that)."),
    "render_novel_view": _spec("PR-03", "rendering", "render", "sdk", "Render from a new viewpoint."),
    "render_novel_lighting": _spec("PR-04", "rendering", "render", "sdk", "Render under new lighting."),
    "render_region_closeup": _spec("PR-05", "rendering", "render", "sdk", "High resolution region close-up."),
    "render_aov": _spec("PR-06", "rendering", "render", "sdk", "Render arbitrary AOVs."),
    "set_render_quality": _spec("PR-07", "rendering", "control", "sdk", "Set render quality preset."),
    "set_sampling": _spec("PR-08", "rendering", "control", "sdk", "Set sampling count / quality."),
    "get_render_statistics": _spec("PR-09", "rendering", "control", "sdk", "Renderer statistics."),
    "get_environment": _spec("PR-10", "rendering", "light", "sdk", "Current environment lighting."),
    "set_environment": _spec("PR-11", "rendering", "light", "sdk", "Switch preset or HDRI."),
    "rotate_environment": _spec("PR-12", "rendering", "light", "sdk", "Rotate the environment."),
    "set_environment_intensity": _spec("PR-13", "rendering", "light", "sdk", "Scale environment intensity."),
    "set_direct_light": _spec("PR-14", "rendering", "light", "sdk", "Modify or add a direct light."),
    "set_light_direction": _spec("PR-15", "rendering", "light", "sdk", "Aim a direct light."),
    "set_light_temperature": _spec("PR-16", "rendering", "light", "sdk", "Set light colour temperature."),
    "create_test_lighting": _spec("PR-17", "rendering", "light", "sdk", "Standard test lighting presets."),
    "compare_environments": _spec("PR-18", "rendering", "light", "sdk", "Render the same view under several environments."),
    "initialize_irgs": _spec("PR-19", "rendering", "irgs", "sdk", "Initialise the physical renderer adapter."),
    "load_irgs_asset": _spec("PR-20", "rendering", "irgs", "sdk", "Load a 2DGS asset into the adapter."),
    "set_brdf_parameters": _spec("PR-21", "rendering", "irgs", "sdk", "Select / configure the BRDF adapter."),
    "trace_gaussian_rays": _spec("PR-22", "rendering", "irgs", "sdk", "Gaussian ray tracing of reflection rays."),
    "query_incident_radiance": _spec("PR-23", "rendering", "irgs", "sdk", "Incident radiance at pixels."),
    "render_direct_illumination": _spec("PR-24", "rendering", "irgs", "sdk", "Direct lighting only."),
    "render_indirect_illumination": _spec("PR-25", "rendering", "irgs", "sdk", "Environment lighting only."),
    "render_specular": _spec("PR-26", "rendering", "irgs", "sdk", "Specular component."),
    "render_diffuse": _spec("PR-27", "rendering", "irgs", "sdk", "Diffuse component."),
    "render_brdf_components": _spec("PR-28", "rendering", "irgs", "sdk", "Diffuse + specular + full visualisation."),
    "render_full_equation": _spec("PR-29", "rendering", "irgs", "sdk", "Full rendering-equation result."),
    # Evaluation
    "calculate_psnr": _spec("EV-01", "evaluation", "image", "sdk", "PSNR between two images."),
    "calculate_ssim": _spec("EV-02", "evaluation", "image", "sdk", "SSIM between two images."),
    "calculate_lpips": _spec("EV-03", "evaluation", "image", "sdk", "LPIPS between two images.", requires="torch + lpips"),
    "calculate_image_error": _spec("EV-04", "evaluation", "image", "sdk", "Error map and summaries."),
    "compare_renderings": _spec("EV-05", "evaluation", "image", "sdk", "Compare two renderings."),
    "detect_render_artifacts": _spec("EV-06", "evaluation", "image", "sdk", "Detect fireflies, NaNs, holes."),
    "evaluate_albedo": _spec("EV-07", "evaluation", "material", "sdk", "Albedo accuracy (GT) or consistency."),
    "evaluate_roughness": _spec("EV-08", "evaluation", "material", "sdk", "Roughness accuracy (GT) or distribution."),
    "evaluate_metallic": _spec("EV-09", "evaluation", "material", "sdk", "Metallic accuracy (GT) or distribution."),
    "evaluate_material_consistency": _spec(
        "EV-10", "evaluation", "material", "sdk", "Material smoothness / coherence.",
        params={"region_id": str, "object_id": str, "field": str, "sample_stride": int, "full": bool}),
    "evaluate_material_boundary": _spec("EV-11", "evaluation", "material", "sdk", "Material boundary quality."),
    "evaluate_material_plausibility": _spec("EV-12", "evaluation", "material", "sdk", "Physical plausibility (not accuracy)."),
    "evaluate_region_quality": _spec("EV-13", "evaluation", "material", "sdk", "Combined region report."),
    "evaluate_material_uncertainty": _spec("EV-14", "evaluation", "material", "sdk", "Material uncertainty."),
    "evaluate_novel_lighting": _spec("EV-15", "evaluation", "relight", "sdk", "Relighting evaluation."),
    "evaluate_novel_view": _spec("EV-16", "evaluation", "relight", "sdk", "Novel view evaluation."),
    "evaluate_specular_response": _spec("EV-17", "evaluation", "relight", "sdk", "Specular response check."),
    "evaluate_diffuse_response": _spec("EV-18", "evaluation", "relight", "sdk", "Diffuse response check."),
    "evaluate_shadow_consistency": _spec("EV-19", "evaluation", "relight", "sdk", "Shadow consistency check."),
    "evaluate_indirect_light": _spec("EV-20", "evaluation", "relight", "sdk", "Indirect light check."),
    "evaluate_physical_validity": _spec("EV-21", "evaluation", "relight", "sdk", "Physical validity checks."),
    "generate_diagnostic_report": _spec("EV-22", "evaluation", "report", "sdk", "Write the diagnostic report."),
    "diagnose_scene": _spec("EV-23", "evaluation", "report", "sdk", "Structured scene diagnosis."),
    # Compute backend
    "get_compute_backend": _spec("GPU-01", "interop", "compute", "sdk", "Which device (cupy / torch / numpy) runs the heavy kernels."),
    # Interoperability (plan 2, #9)
    "import_gaussian_asset": _spec("IO-01", "interop", "import", "sdk", "Load PLY / NPZ / SPLAT plus its spec.", mutates=True),
    "export_gaussian_asset": _spec("IO-02", "interop", "export", "sdk", "Write gaussians and the asset spec.", mutates=True),
    "convert_gaussian_representation": _spec("IO-03", "interop", "convert", "sdk", "3DGS <-> 2DGS conversion.", mutates=True),
    "export_material_metadata": _spec("IO-04", "interop", "export", "sdk", "Per-region PBR values and BRDF adapter.", mutates=True),
    "import_region_annotations": _spec("IO-05b", "interop", "import", "sdk",
                                       "Read back region annotations written by export_region_annotations.", mutates=True),
    "export_region_annotations": _spec("IO-05", "interop", "export", "sdk", "Region names, semantics and gaussian ids.", mutates=True),
    "validate_asset_compatibility": _spec("IO-06", "interop", "validate", "sdk", "Can a consumer's requirements load this asset?"),
    "describe_asset_file": _spec("IO-07", "interop", "validate", "sdk", "Inspect a file without loading it."),
    "get_asset_spec": _spec("IO-08", "interop", "validate", "sdk", "The versioned GSAssetSpec of an object."),
    "load_benchmark_npz": _spec("IO-09", "interop", "import", "sdk",
                                "Load a Benchmark asset.npz as written; *_gt stays isolated.", mutates=True),
    # Material graph (plan 2, #8)
    "get_material_node_tree": _spec("NT-01", "material_graph", "read", "sdk", "IR graph of a material (Blender or internal)."),
    "create_material_node": _spec("NT-02", "material_graph", "edit", "sdk", "Add a node to a graph.", mutates=True),
    "connect_material_nodes": _spec("NT-03", "material_graph", "edit", "sdk", "Connect two nodes.", mutates=True),
    "modify_shader_parameter": _spec("NT-04", "material_graph", "edit", "sdk", "Set a BSDF parameter.", mutates=True),
    "replace_shader_node": _spec("NT-05", "material_graph", "edit", "sdk", "Swap a node for another type.", mutates=True),
    "create_procedural_material": _spec("NT-06", "material_graph", "procedural", "sdk", "Standard graph for metal / matte / plastic / ceramic.", mutates=True),
    "bake_material_to_gaussians": _spec("NT-07", "material_graph", "bake", "sdk", "Evaluate the graph into per-gaussian material.", mutates=True),
    "validate_material_graph": _spec("NT-08", "material_graph", "validate", "sdk", "Structural check: outputs, cycles, unsupported nodes."),
    # Joint diagnosis (plan 2, #7)
    "diagnose_material_geometry_coupling": _spec("JD-01", "joint", "coupling", "sdk", "Material and normals disagreeing on a region."),
    "diagnose_lighting_material_ambiguity": _spec("JD-02", "joint", "lighting", "sdk", "Colour that could come from albedo or the light."),
    "diagnose_brdf_inconsistency": _spec("JD-03", "joint", "brdf", "sdk", "Highlights that ignore the light or are missing."),
    "diagnose_normal_material_conflict": _spec("JD-04", "joint", "normals", "sdk", "Normals disagreeing while material agrees."),
    "rank_possible_error_sources": _spec("JD-05", "joint", "ranking", "sdk", "Ranked causes for a described symptom."),
    "recommend_diagnostic_experiment": _spec("JD-06", "joint", "ranking", "sdk", "The next measurement that settles the cause."),
    # Multimodal grounding (plan 2, #6)
    "ground_text_to_region": _spec("MG-01", "grounding", "text", "sdk", "Text description to a gaussian region.", mutates=True),
    "ground_image_to_region": _spec("MG-02", "grounding", "image", "sdk", "Reference image to a gaussian region.", mutates=True),
    "ground_point_to_gaussian": _spec("MG-03", "grounding", "geometry", "sdk", "3D point to the gaussian there and its surface patch.", mutates=True),
    "ground_pixel_to_gaussian": _spec("MG-04", "grounding", "geometry", "sdk", "Pixel to the gaussians under it.", mutates=True),
    "ground_bbox_to_region": _spec("MG-05", "grounding", "geometry", "sdk", "2D or 3D bounding box to a region.", mutates=True),
    "ground_multimodal_query": _spec("MG-06", "grounding", "fusion", "sdk", "Combine text, image, point, pixel and box descriptions.", mutates=True),
    "resolve_ambiguous_region": _spec("MG-07", "grounding", "fusion", "sdk", "Score candidate regions and pick one.", mutates=True),
    "register_region_alias": _spec("MG-08", "grounding", "fusion", "sdk", "Another name for an existing region.", mutates=True),
    # Active perception (plan 2, #5)
    "get_observation_uncertainty": _spec("AP-01", "active", "uncertainty", "sdk", "Per-gaussian uncertainty from what has been observed."),
    "find_unobserved_regions": _spec("AP-02", "active", "uncertainty", "sdk", "Clusters of gaussians no view has seen yet."),
    "estimate_view_information_gain": _spec("AP-03", "active", "planning", "sdk", "Uncertainty a candidate view would remove."),
    "suggest_next_best_view": _spec("AP-04", "active", "planning", "sdk", "Ranked next views to capture."),
    "capture_targeted_view": _spec("AP-05", "active", "planning", "sdk", "Render a targeted view and update observation stats.", mutates=True),
    "verify_region_visibility": _spec("AP-06", "active", "verify", "sdk", "Has a region been seen from enough directions?"),
    "plan_observation_sequence": _spec("AP-07", "active", "planning", "sdk", "A short sequence of views that covers the rest."),
    # Action safety (plan 2, #4)
    "preview_action": _spec("SF-01", "safety", "preview", "sdk", "What a call would touch, without running it."),
    "estimate_action_impact": _spec("SF-02", "safety", "preview", "sdk", "Predicted reach and risk score of a call."),
    "validate_action_scope": _spec("SF-03", "safety", "scope", "sdk", "Is the action confined to the declared scope?"),
    "set_protected_regions": _spec("SF-04", "safety", "scope", "sdk",
                                   "Make regions (or an object) immutable; scope=material|geometry|pose|all. "
                                   "scene_pose tools may still move protected rows.", mutates=True),
    "set_operation_constraints": _spec("SF-05", "safety", "scope", "sdk", "Limits enforced on every mutating call.", mutates=True),
    "request_action_approval": _spec("SF-06", "safety", "approval", "sdk", "Request / grant a one-shot approval token."),
    "verify_postconditions": _spec("SF-07", "safety", "verify", "sdk", "Re-check the committed state after an action."),
    # Asset diff (plan 2, #3)
    "diff_gaussian_attributes": _spec("DF-01", "diff", "attributes", "sdk", "Per-attribute deltas between two versions."),
    "diff_geometry": _spec("DF-02", "diff", "geometry", "sdk", "Movement / deformation between two versions."),
    "diff_region_structure": _spec("DF-03", "diff", "regions", "sdk", "Region set changes: added, removed, resized."),
    "diff_material_parameters": _spec("DF-04", "diff", "material", "sdk", "Per-parameter and per-region material change."),
    "diff_rendering": _spec("DF-05", "diff", "render", "sdk", "PSNR / SSIM / pixel difference of the same view."),
    "compare_asset_versions": _spec("DF-06", "diff", "report", "sdk", "All diffs in one structured answer."),
    "generate_asset_change_report": _spec("DF-07", "diff", "report", "sdk", "Readable change report with numbers."),
    # Surface relationship graph (plan 2, #2)
    "build_surface_graph": _spec("GB-01", "surface", "graph", "sdk", "Build or reuse the surface adjacency graph of an object or region."),
    "get_surface_neighbors": _spec("GB-02", "surface", "graph", "sdk", "Surface neighbours of one or more gaussians."),
    "get_surface_connectivity": _spec("GB-03", "surface", "graph", "sdk", "Degree, density and component count of the surface graph."),
    "detect_surface_components": _spec("GB-04", "surface", "graph", "sdk", "Connected surface components (parts) and debris."),
    "detect_material_boundaries": _spec("GB-05", "surface", "graph", "sdk", "Gaussians whose surface neighbours disagree on material."),
    "trace_surface_path": _spec("GB-06", "surface", "graph", "sdk", "Shortest path between two gaussians along the surface."),
    "get_surface_geodesic_distance": _spec("GB-07", "surface", "graph", "sdk", "Geodesic distance from one gaussian across the surface."),
    "detect_surface_gaps": _spec("GB-08", "surface", "graph", "sdk", "Holes and cracks: isolated or sparse surface neighbourhoods."),
    # Components (decompose, hierarchy, pivots, assembly)
    "decompose_components": _spec("GB-09", "surface", "component", "sdk",
                                  "Split an object into named components from geometry (surface, creases, flat faces)."),
    "create_component": _spec("GB-10", "surface", "component", "sdk", "Define a component from a selection or indices."),
    "set_component_hierarchy": _spec("GB-11", "surface", "component", "sdk", "Parent/child edges between components."),
    "estimate_component_pivots": _spec("GB-12", "surface", "component", "sdk", "A pivot and a main axis per component."),
    "detect_assembly_connections": _spec("GB-13", "surface", "component", "sdk",
                                         "How touching components are attached (thread, screw, slide, press fit, snap)."),
    "plan_disassembly": _spec("GB-14", "surface", "component", "sdk", "Removal order and explode offsets."),
    "transform_component": _spec("GB-15", "surface", "component", "sdk", "Rigid transform about a component pivot; children follow.",
                                 mutates=True),
    "export_hierarchy": _spec("GB-16", "surface", "component", "sdk", "Components, hierarchy, pivots, axes and connections."),
    "list_components": _spec("GB-17", "surface", "component", "sdk", "Every component with size, bounds, pivot and parent."),
    # Deliverables
    "publish_deliverable": _spec("DL-01", "deliverables", "deliver", "sdk", "Register a named result (or file) of this run."),
    "render_deliverable": _spec(
        "DL-02", "deliverables", "deliver", "sdk",
        "Delivery render: camera/lighting/preset are resolved, the image is registered under a name."),
    "build_report": _spec("DL-03", "deliverables", "deliver", "sdk",
                          "Assemble diagnosis / repairs / remaining and register the report."),
    "deliverable_checklist": _spec("DL-04", "deliverables", "deliver", "sdk",
                                   "Which required names are registered and what they still miss."),
    "finish_task": _spec("DL-05", "deliverables", "deliver", "sdk", "Write every deliverable of the run; report what is missing.",
                         default_required=None),
    "list_deliverables": _spec("DL-06", "deliverables", "deliver", "sdk", "The deliverables registered so far."),
    "render_rgb_deliverable": _spec("CO-26", "perception", "render", "sdk", "RGB of the current view, kept as a named deliverable."),
    # Delivery (SCN / EX / VR / AN) and audit (QA / OR)
    "compose_product_scene": _spec("SCN-01", "delivery", "scene", "sdk",
                                   "Frame hero / front / back / detail under a named rig; register them.", mutates=False),
    "render_scene_variants": _spec("SCN-02", "delivery", "scene", "sdk",
                                   "The same shot under several rigs; the material must not drift."),
    "export_platform_package": _spec("EX-01", "delivery", "export", "sdk",
                                     "Web / blender / offline files, metadata.json and a manifest."),
    "validate_export": _spec("EX-02", "delivery", "export", "sdk",
                             "Read an export back and diff it field by field against the session."),
    "snapshot_version": _spec("VR-01", "delivery", "version", "sdk",
                              "A named version: fields, regions, materials, hierarchy, cameras."),
    "diff_versions": _spec("VR-02", "delivery", "version", "sdk",
                           "Structure and material differences between named versions."),
    "restore_version": _spec("VR-03", "delivery", "version", "sdk",
                             "Roll back to a named version, verify it and register ``rollback``.", mutates=True),
    "build_animation": _spec("AN-01", "delivery", "animation", "sdk",
                             "Per-component keyframes about their pivots; ``resets`` when looping."),
    "check_collision": _spec("AN-02", "delivery", "animation", "sdk",
                             "Sweep the animation and report component intersections."),
    "render_animation_frames": _spec("AN-03", "delivery", "animation", "sdk",
                                     "Render sampled frames and register them as ``frames/<i>``.", mutates=True),
    "build_exploded_view": _spec("AN-04", "delivery", "animation", "sdk",
                                 "Pull components apart; exploded and reset views plus a reset animation.", mutates=True),
    "audit_quality": _spec("QA-01", "audit", "audit", "sdk",
                           "Geometry / structure / material / completeness / lighting findings in one list."),
    "plan_repairs": _spec("QA-02", "audit", "plan", "sdk",
                          "A prioritised repair plan that excludes protected regions."),
    "execute_repair_plan": _spec("QA-03", "audit", "repair", "sdk",
                                 "Run the plan step by step, re-audit, report ``remaining``.", mutates=True),
    "render_studio_set": _spec("OR-01", "audit", "render", "sdk",
                               "Front / back / side / detail under the rig plus one relit hero."),
    "render_studio_presentation": _spec("OR-01b", "audit", "render", "sdk",
                                         "Front / back / side / detail plus one relit hero, registered as "
                                         "the studio presentation set."),
    "run_production_pipeline": _spec("OR-02", "pipeline", "pipeline", "sdk",
                                     "Six gated stages (diagnose, observe, structure, material, verify, "
                                     "deliver) under one call budget; a failing gate is retried, then stops "
                                     "the run.", mutates=True),
    "optimize_asset": _spec("RP-06", "quality", "optimize", "sdk",
                            "Search the densest retention that keeps silhouette IoU and PSNR; Pareto points "
                            "and before / after images, optionally applied.", mutates=True),
    "match_reference_appearance": _spec("RF-01", "material", "reference", "sdk",
                                        "Fit the allowed regions' colour / roughness to a reference image "
                                        "from the view it was taken from; geometry untouched.", mutates=True),
    "delete_gaussians_scored": _spec("GE-22", "geometry", "edit", "sdk",
                                     "Delete rows a score selected (reported and undoable, no approval token).",
                                     mutates=True),
    # Scan quality
    "classify_scan_artifacts": _spec("SC-01", "quality", "scan", "sdk",
                                     "Outliers, ghosts and normal flips of a capture, with their evidence."),
    "repair_scan_artifacts": _spec("SC-02", "quality", "scan", "sdk",
                                   "Repair the named artefact classes; legitimate structure is kept."),
    "assess_completeness": _spec("SC-03", "quality", "scan", "sdk",
                                 "Per component: observed, repairable or unrecoverable."),
    "fill_missing_regions": _spec("SC-04", "quality", "scan", "sdk",
                                  "Fill repairable components from what was observed."),
    "reduce_gaussian_count": _spec("SC-05", "quality", "scan", "sdk",
                                   "Lighten an asset to a keep fraction, keeping what matters most."),
    # Identity tracking (plan 2, #1)
    "get_gaussian_identity": _spec("ID-01", "identity", "identity", "sdk", "Stable id, lineage links and state of a few gaussians."),
    "track_gaussian_lineage": _spec("ID-02", "identity", "identity", "sdk", "Walk origin / merge / split links around a gaussian."),
    "match_gaussians": _spec("ID-03", "identity", "identity", "sdk", "Match gaussians between two asset versions (ids, then geometry)."),
    "track_region_lineage": _spec("ID-04", "identity", "identity", "sdk", "Trace a region across edits: survived, died, born, moved.", mutates=True),
    "resolve_stale_selection": _spec("ID-05", "identity", "identity", "sdk", "Repair a selection whose ids no longer exist.", mutates=True),
    "get_identity_confidence": _spec("ID-06", "identity", "identity", "sdk", "How trustworthy the ids are for this asset / match."),
    # History
    "get_operation_history": _spec("HC-01", "history", "history", "sdk", "List recorded operations."),
    "get_operation_detail": _spec("HC-02", "history", "history", "sdk", "Details of one operation."),
    "undo_action": _spec("HC-03", "history", "history", "sdk", "Undo the last action."),
    "restore_previous": _spec("HC-20", "history", "history", "sdk", "Undo a restore_checkpoint: the state it replaced."),
    "redo_action": _spec("HC-04", "history", "history", "sdk", "Redo the last undone action."),
    "rollback_iteration": _spec("HC-05", "history", "history", "sdk", "Rollback to an iteration."),
    "create_checkpoint": _spec("HC-06", "history", "checkpoint", "sdk", "Snapshot the current state."),
    "restore_checkpoint": _spec("HC-07", "history", "checkpoint", "sdk", "Restore a snapshot."),
    "compare_checkpoints": _spec("HC-08", "history", "checkpoint", "sdk", "Diff two snapshots."),
    "export_operation_log": _spec("HC-09", "history", "checkpoint", "sdk", "Export the operation log."),
    "get_task_status": _spec("HC-10", "history", "control", "sdk", "Task status and budget."),
    "pause_task": _spec("HC-11", "history", "control", "sdk", "Pause the task."),
    "resume_task": _spec("HC-12", "history", "control", "sdk", "Resume the task."),
    "stop_task": _spec("HC-13", "history", "control", "sdk", "Stop the task."),
    "set_iteration_limit": _spec("HC-14", "history", "control", "sdk", "Set an iteration limit."),
    "set_operation_budget": _spec("HC-15", "history", "control", "sdk", "Set an operation budget."),
    "validate_action": _spec("HC-16", "history", "control", "sdk", "Dry validation of an action."),
    "execute_action": _spec("HC-17", "history", "control", "sdk", "Run an action transactionally."),
    "verify_action": _spec("HC-18", "history", "control", "sdk", "Verify the last action."),
    "reset_operation_budget": _spec("HC-19", "safety", "control", "sdk", "A fresh operation budget: forget the spend, un-stop the run."),
    "begin_iteration": _spec("HC-21", "history", "control", "sdk", "Start an iteration (rollback_iteration / set_iteration_limit act on it)."),
    # Session lifecycle / discovery / batch conveniences
    "load_asset": _spec("IO-00", "interop", "import", "sdk",
                        "Load PLY / NPZ / SPLAT; the report includes the region inventory.", mutates=True),
    "save_asset": _spec("IO-00b", "interop", "export", "sdk",
                        "Write the asset and its sidecar (metadata + regions)."),
    "export_benchmark_npz": _spec("IO-10", "interop", "export", "sdk",
                                   "Write the Benchmark asset.npz layout (xyz/sh/regions), no GT."),
    "list_cameras": _spec("CO-29", "perception", "camera", "sdk",
                          "Every camera in the session and the active one."),
    "list_environment_presets": _spec("CO-30", "perception", "camera", "sdk",
                                      "Lighting presets set_environment accepts."),
    "list_scene_presets": _spec("SCN-03", "delivery", "scene", "sdk",
                                "Display rigs compose_product_scene / render_scene_variants accept."),
    "list_studio_shots": _spec("SCN-04", "delivery", "scene", "sdk",
                               "Named shots a product scene can frame."),
    "list_export_platforms": _spec("EX-03", "delivery", "export", "sdk",
                                   "Platform keys export_platform_package accepts."),
    "observe_asset": _spec("SU-17", "core", "scene", "sdk",
                           "One opening observation: info, statistics, regions, cameras, lighting, material."),
    "estimate_materials": _spec("ME-36", "material", "reconstruct", "sdk",
                                "Estimate albedo / roughness / metallic for several regions in one call.",
                                mutates=True),
    "set_material_many": _spec("ME-37", "material", "edit", "sdk",
                               "Apply one material to several regions in one call.", mutates=True),
}

TOOL_BY_ID = {v["id"]: k for k, v in TOOL_SPECS.items()}


def _default_workdir() -> str:
    env = Path.cwd() / "workdir.txt"
    if env.exists():
        return env.read_text(encoding="utf-8").strip() or "runs"
    return "runs"


def tool_names(group: Optional[str] = None, layer: Optional[str] = None) -> List[str]:
    return [k for k, v in TOOL_SPECS.items()
            if (group is None or v["group"] == group) and (layer is None or v["layer"] == layer)]


def tool_specs(group: Optional[str] = None, layer: Optional[str] = None) -> List[Dict[str, Any]]:
    """Task-oriented tool catalogue with plan ids and signatures.

    The conventions every tool shares (camera basis, image orientation, colour
    space, lighting paths) are *not* repeated per tool: read
    :data:`CONVENTIONS` / ``GSBlender.conventions()`` once.
    """
    out = []
    for name, spec in TOOL_SPECS.items():
        fn = getattr(GSBlender, name, None)
        sig = str(inspect.signature(fn)) if fn is not None else "()"
        if fn is not None:
            sig = sig.replace("(self, ", "(").replace("(self)", "()")
        if layer and spec["layer"] != layer:
            continue
        if group and spec["group"] != group:
            continue
        out.append({**spec, "name": name, "signature": sig, "returns": "dict (JSON safe)"})
    return out
