"""Renderers, AOVs and the Gaussian ID map (CO-16 ... CO-25, CO-15).

Two backends share one interface (:class:`~gsblender.renderer.blender_renderer.BaseRenderer`):

- :class:`RasterRenderer` — pure numpy splat rasterizer.  Produces RGB from SH,
  plus depth / alpha / normal / albedo / roughness / metallic / gaussian-id /
  region-id / visibility maps from the same geometry, so every map is perfectly
  aligned with the RGB.
- :class:`BlenderRenderer` — renders inside Blender (Cycles / EEVEE) with the
  native importer, reading AOVs written by the material (``BaseColor``,
  ``MetallicRoughness``, ``NormalWorld`` ...) when available.

Channel names (CO-16 ... CO-25):
``rgb depth normal alpha albedo roughness metallic gaussian_id region_id visibility``
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import numpy as np

from gsblender.core.results import Artifact, GSBlenderError
from gsblender.perception.camera import Camera
from gsblender.perception.image_io import ImageIO, normalize_colormap
from gsblender.perception.gaussian_raster import rasterize

AOV_CHANNELS = (
    "rgb", "depth", "normal", "alpha", "albedo", "roughness", "metallic",
    "gaussian_id", "region_id", "visibility",
)


def _percent_color(v: np.ndarray, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    return np.clip((np.asarray(v, dtype=np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


class Observation:
    """Result of rendering one view: numpy maps + saved artifacts."""

    def __init__(self, camera: Camera, maps: Dict[str, np.ndarray], artifacts: List[Artifact], stats: Dict[str, Any]):
        self.camera = camera
        self.maps = maps
        self.artifacts = artifacts
        self.stats = stats

    @property
    def rgb(self) -> np.ndarray:
        return self.maps["rgb"]

    @property
    def gaussian_id(self) -> np.ndarray:
        return self.maps["gaussian_id"]

    def describe(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera.name,
            # every pose value is a plain list: describe() is the JSON face of a
            # render, and a float64 ndarray here made json.dumps of any tool
            # result that embeds a render fail
            "camera_pose": {
                "position": np.asarray(self.camera.position, dtype=np.float64).tolist(),
                "target": np.asarray(self.camera.target, dtype=np.float64).tolist(),
                "viewmatrix": np.asarray(self.camera.viewmatrix, dtype=np.float64).tolist(),
            },
            "resolution": [self.camera.width, self.camera.height],
            "channels": sorted(self.maps),
            "files": {a.kind: a.path for a in self.artifacts},
            "stats": self.stats,
        }


class PerceptionRenderer:
    """Owns rendering + Gaussian ID <-> pixel mapping for one session."""

    def __init__(self, session, backend=None):
        self.session = session
        self.cameras = session.cameras

    # ------------------------------------------------------------ rendering
    def render(self, camera: Camera, object_id: Optional[str] = None,
               channels=("rgb", "depth", "normal", "alpha", "gaussian_id"),
               save: bool = True, prefix: Optional[str] = None,
               background=None, collect_visibility: bool = True,
               radius_sigma: float = 2.5, depth_space: Optional[str] = None) -> Observation:
        g = self.session.get(object_id)
        w, h = int(camera.width), int(camera.height)
        vm, pm = camera.viewmatrix, camera.projection
        unknown = [c for c in channels if c not in AOV_CHANNELS]
        if unknown:
            raise GSBlenderError(f"unknown channels {unknown}", code="bad_channel")
        bg = np.zeros(3) if background is None else np.asarray(background, float)
        t0 = time.time()
        maps: Dict[str, np.ndarray] = {}
        stats: Dict[str, Any] = {"object": g.name, "timings_ms": {}, "representation": g.representation}
        # main pass: RGB from SH + alpha + depth + id
        need_main = any(c in channels for c in ("rgb", "alpha", "depth", "gaussian_id", "visibility", "normal"))
        main = None
        if need_main:
            t = time.time()
            # a caller may set ``g.raster_dc`` for one call: the view-independent
            # colour the frame is drawn with (the region matcher, RF-01, renders
            # regions it recolours -- a 3DGS render otherwise uses the trained SH
            # field, which ignores the per-gaussian albedo an edit writes)
            override = getattr(g, "raster_dc", None)
            main = rasterize(g, vm, pm, w, h, background=bg, radius_sigma=radius_sigma, colors=override)
            stats["timings_ms"]["main"] = round((time.time() - t) * 1000, 1)
        from gsblender.perception.raster_util import to_scalar, to_straight

        if "rgb" in channels:
            maps["rgb"] = to_straight(main, bg=bg).astype(np.float32)
        if "alpha" in channels:
            maps["alpha"] = main.alpha
        if "depth" in channels:
            from gsblender.renderer.pipeline import depth_space as default_space

            space = depth_space or default_space(camera)
            if space not in ("camera", "image"):
                raise GSBlenderError(f"unknown depth space {space!r}", code="bad_option")
            dep = np.asarray(main.depth)
            # the raster's depth is the camera-space distance per pixel; the
            # default delivers it in the image frame, like every other map
            maps["depth"] = dep if space == "image" else dep[::-1, ::-1]
            shown = np.asarray(main.alpha) > 0.05
            stats["depth_range"] = [0.0, 0.0]
            if shown.any():
                d = np.asarray(maps["depth"])[shown]
                stats["depth_range"] = [float(d.min()), float(d.max())]
            stats["depth_space"] = space
        if "gaussian_id" in channels:
            maps["gaussian_id"] = main.gaussian_id
            stats["id_coverage"] = float((main.gaussian_id >= 0).mean())
            stats["distinct_ids"] = int(len(np.unique(main.gaussian_id))) - (1 if (main.gaussian_id < 0).any() else 0)
        if collect_visibility:
            # "seen" means the splat owns at least one pixel, i.e. it is the
            # front-most contributor there; ``visible_counts`` counts every splat
            # whose footprint reaches a pixel, which includes the back side
            ids = np.asarray(main.gaussian_id).reshape(-1)
            ids = ids[ids >= 0]
            seen = np.zeros(g.count, dtype=bool)
            if ids.size:
                seen[np.unique(ids)] = True
            prev = g.metadata.get("visible_counts")
            prev = np.zeros(g.count, np.int64) if prev is None else np.asarray(prev)
            g.metadata["visible_counts"] = prev + seen
            g.metadata["captured_view_count"] = int(g.metadata.get("captured_view_count", 0) + 1)
            views = g.metadata.setdefault("captured_views", [])
            views.append(camera.name)
            per = g.metadata.setdefault("view_visible", [])
            per.append(int((main.visible_counts > 0).sum()))
        if "visibility" in channels:
            # per-pixel accumulated alpha is a direct visibility map
            maps["visibility"] = main.alpha
        mask = main.alpha > 1e-3
        stats["coverage"] = float(mask.mean())
        stats["mean_alpha"] = float(main.alpha[mask].mean()) if mask.any() else 0.0
        # normal: per-gaussian surface normal, splatted
        if "normal" in channels:
            nrm = np.asarray(g.ensure_normal(), dtype=np.float64)
            nch = rasterize(g, vm, pm, w, h, colors=nrm, pass_gaussian_id=False, radius_sigma=radius_sigma)
            # normal is a direction, not a colour: average it in premultiplied
            # space and normalise, then display as encoded RGB
            lin = to_straight(nch, bg=(0.0, 0.0, 0.0))
            norm = np.linalg.norm(lin, axis=2, keepdims=True)
            lin = np.where(mask[..., None], lin / np.maximum(norm, 1e-6), 0.0)
            maps["normal"] = (lin * 0.5 + 0.5 * mask[..., None] + 0.5 * (~mask)[..., None]).astype(np.float32)
            maps["normal_linear"] = lin.astype(np.float32)
        # material passes
        need_mat = [c for c in ("albedo", "roughness", "metallic", "region_id") if c in channels]
        if need_mat:
            t = time.time()
            mat = g.material
            if "albedo" in channels:
                # ``np.asarray`` (not ``.astype``): a float64 copy of the field
                # is not the field, and anything that writes albedo after this
                # pass (the region matcher's solver) sees its arrays replaced
                r = rasterize(g, vm, pm, w, h, colors=np.asarray(mat.albedo, dtype=np.float64),
                              pass_gaussian_id=False, radius_sigma=radius_sigma)
                maps["albedo"] = to_straight(r).astype(np.float32)
            for name, values in (("roughness", mat.roughness), ("metallic", mat.metallic)):
                if name in channels:
                    v = np.asarray(values, dtype=np.float64)
                    r = rasterize(g, vm, pm, w, h, colors=np.repeat(v[:, None], 3, axis=1),
                                  pass_gaussian_id=False, radius_sigma=radius_sigma)
                    m = to_scalar(r)
                    maps[name] = m.astype(np.float32)
                    sel = r.alpha > 1e-3
                    stats[f"{name}_range_visible"] = [float(m[sel].min()), float(m[sel].max())] if sel.any() else []
            if "region_id" in channels:
                maps["region_id"] = self.region_id_map(g, vm, pm, w, h, radius_sigma)
            stats["timings_ms"]["material"] = round((time.time() - t) * 1000, 1)
        stats["timings_ms"]["total"] = round((time.time() - t0) * 1000, 1)
        stats["views_rendered"] = int(g.metadata.get("captured_view_count", 0))
        return Observation(camera, maps, [], stats)

    def region_id_map(self, g, vm, pm, w, h, radius_sigma=2.5) -> np.ndarray:
        """Integer region id per pixel (24-bit RGB packing, 0 = background)."""
        rs = self.session.regions.get(g.name)
        if rs is None:
            return np.zeros((h, w), dtype=np.int32)
        labels = np.clip(rs.gaussian_labels(), 0, 0xFFFFFF)
        col = np.stack([(labels >> 16) & 0xFF, (labels >> 8) & 0xFF, labels & 0xFF], 1) / 255.0
        r = rasterize(g, vm, pm, w, h, colors=col, pass_gaussian_id=False, radius_sigma=radius_sigma)
        covered = r.alpha > 0.5
        straight = np.where(covered[..., None], r.color / np.maximum(r.alpha[..., None], 1e-6), 0.0)
        packed = np.rint(np.clip(straight, 0, 1) * 255.0).astype(np.int64)
        ids = (packed[..., 0] << 16) | (packed[..., 1] << 8) | packed[..., 2]
        return np.where(covered, ids, 0).astype(np.int32)

    # ------------------------------------------------------- CO-16 .. CO-25
    def render_channel(self, channel: str, camera: Optional[Camera] = None,
                       object_id: Optional[str] = None) -> Observation:
        """Render a single AOV (unsaved; call :meth:`save_observation`)."""
        return self.render(camera or self._cam(), object_id, channels=[channel], save=False)

    def _cam(self) -> Camera:
        return self.session.views.get_camera()

    def gaussian_id_at(self, x: int, y: int, camera: Optional[Camera] = None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """Mapping query: which gaussian(s) own pixel (x, y)."""
        cam = camera or self._cam()
        obs = self.render(cam, object_id, channels=["gaussian_id", "rgb", "depth"], save=False, collect_visibility=False)
        idm = obs.gaussian_id
        if not (0 <= y < idm.shape[0] and 0 <= x < idm.shape[1]):
            raise GSBlenderError(f"pixel ({x},{y}) outside {idm.shape}", code="out_of_range")
        gid = int(idm[y, x])
        out = {"pixel": [x, y], "gaussian_id": gid, "camera_id": cam.name}
        if gid >= 0:
            g = self.session.get(object_id)
            out["position"] = g.position[gid]
            out["opacity"] = float(g.opacity[gid])
            out["albedo"] = g.albedo[gid]
            out["depth"] = float(obs.maps["depth"][y, x])
        return out

    def pixels_of_gaussian(self, indices, camera: Optional[Camera] = None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """Inverse mapping: pixels belonging to the given gaussians."""
        cam = camera or self._cam()
        obs = self.render(cam, object_id, channels=["gaussian_id"], save=False, collect_visibility=False)
        idm = obs.gaussian_id
        idx = np.asarray(indices)
        mask = np.isin(idm, idx)
        ys, xs = np.nonzero(mask)
        return {
            "camera_id": cam.name,
            "pixel_count": int(mask.sum()),
            "pixels": np.stack([xs, ys], axis=1) if len(xs) else np.zeros((0, 2), np.int64),
        }

    # ---------------------------------------------------------- CO-15 / 25
    def get_view_visibility(self, object_id: Optional[str] = None, cameras: Optional[List[Camera]] = None,
                            resolution: Optional[tuple] = None) -> Dict[str, Any]:
        g = self.session.get(object_id)
        cams = cameras or list(self.cameras.values())
        if not cams:
            cams = [self._cam()]
        visible = np.zeros(g.count, dtype=np.int64)
        per_view = []
        for cam in cams:
            if resolution:
                cam.width, cam.height = int(resolution[0]), int(resolution[1])
            r = rasterize(g, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height))
            vis = r.visible_counts > 0
            visible += vis
            per_view.append({"camera_id": cam.name, "visible": int(vis.sum()), "coverage": float((r.alpha > 0.05).mean())})
        ratio = visible / max(len(cams), 1)
        g.metadata["visible_counts"] = visible
        g.metadata["captured_view_count"] = len(cams)
        g.metadata["captured_views"] = [c.name for c in cams]
        g.metadata["view_visible"] = [p["visible"] for p in per_view]
        g.metadata["coverage_ratio"] = ratio
        return {
            "object": g.name,
            "views": len(cams),
            "ever_visible": int((visible > 0).sum()),
            "never_visible": int((visible == 0).sum()),
            "mean_visibility_ratio": float(ratio.mean()),
            "per_view": per_view,
            "histogram": np.histogram(ratio, bins=10, range=(0, 1))[0].tolist(),
        }

    # -------------------------------------------------------------- saving
    def save_observation(self, obs: Observation, prefix: Optional[str] = None,
                         formats: Optional[Dict[str, str]] = None) -> List[Artifact]:
        d = self.session.artifact_dir("views")
        stem = f"{prefix or obs.camera.name}"
        art: List[Artifact] = []
        formats = formats or {}
        for ch, arr in obs.maps.items():
            if ch == "normal_linear":
                art.append(Artifact(kind=ch, path=str(ImageIO.save(d / f"{stem}_normal_linear.exr", arr))))
                continue
            fmt = formats.get(ch)
            if fmt is None:
                fmt = "npy" if ch in ("gaussian_id", "region_id") else ("exr" if np.issubdtype(arr.dtype, np.floating) else "png")
            path = d / f"{stem}_{ch}.{fmt}"
            if ch == "rgb":
                ImageIO.save(path, np.clip(arr, 0, 1) ** (1 / 2.2) if fmt != "exr" else arr)
            elif ch in ("albedo",):
                ImageIO.save(path, np.clip(arr, 0, 1) ** (1 / 2.2) if fmt != "exr" else arr)
            elif ch == "normal":
                ImageIO.save(path, np.clip(arr, 0, 1) if fmt != "exr" else arr)
            elif ch in ("gaussian_id", "region_id"):
                if fmt == "npy":
                    np.save(path, arr.astype(np.int64))
                else:
                    ImageIO.save(path, normalize_colormap(arr.astype(float)))
            elif ch in ("roughness", "metallic", "alpha", "visibility"):
                g = arr if fmt == "exr" else np.repeat(arr[..., None], 3, axis=2)
                ImageIO.save(path, np.clip(g, 0, 1))
            elif ch == "depth":
                # metres, not a normalised picture: a depth map is data, and a
                # consumer (back-projection, occlusion) needs the numbers
                ImageIO.save(path, arr.astype(np.float32))
            else:
                ImageIO.save(path, arr)
            art.append(Artifact(kind=ch, path=str(path)))
        meta = {
            "camera_id": obs.camera.name,
            "camera_pose": obs.camera.to_dict(),
            "stats": obs.stats,
            "files": {a.kind: a.path for a in art},
        }
        mp = d / f"{stem}_meta.json"
        mp.write_text(json.dumps(meta, default=str, indent=2), encoding="utf-8")
        art.append(Artifact(kind="meta", path=str(mp)))
        obs.artifacts = art
        return art


def _tile_mean(alpha, px, py, colours):
    """Per-pixel mean of one raster tile's splats (straight colour, (h, w, 3))."""
    if alpha is None or len(alpha) == 0:
        return None
    y0, y1 = int(py.min()), int(py.max()) + 1
    x0, x1 = int(px.min()), int(px.max()) + 1
    h, w = y1 - y0, x1 - x0
    a = np.asarray(alpha, dtype=np.float64)
    c = np.asarray(colours, dtype=np.float64)
    lin = (py - y0).astype(np.int64) * w + (px - x0).astype(np.int64)
    acc = np.zeros((h * w, 3), dtype=np.float64)
    cnt = np.zeros(h * w, dtype=np.float64)
    np.add.at(cnt, lin, a)
    # a flat (h*w, 3) buffer indexed directly: ``np.add.at`` on a column view
    # scatters into the parent's rows, not its entries
    np.add.at(acc, lin, a[:, None] * c)
    return np.where(cnt[:, None] > 1e-12, acc / np.maximum(cnt, 1e-12)[:, None], 0.0).reshape(h, w, 3)


def render_albedo_frame(g, camera, colour: Optional[np.ndarray] = None) -> np.ndarray:
    """The frame the asset's base colour draws under ``camera``, as (h*w, 3).

    Composited here, not read from the delivered map: a finished frame is
    reused for the same camera, so a map cannot be trusted to follow the
    colours it is asked for.  ``colour`` replaces the albedo for this pass
    (the region matcher of RF-01 measures its candidates with it).
    """
    from gsblender.perception.gaussian_raster import rasterize

    cam_w, cam_h = int(camera.width), int(camera.height)
    base = g.albedo if colour is None else colour
    tiles = []

    def reduce(a, px, py, cols):
        tile = _tile_mean(a, px, py, cols)
        if tile is not None:
            tiles.append((tile, int(py.min()), int(px.min())))
        return None

    rasterize(g, camera.viewmatrix, camera.projection, cam_w, cam_h,
              colors=np.array(base, dtype=np.float64, copy=True), reduce=reduce)
    out = np.zeros((cam_h, cam_w, 3), dtype=np.float64)
    for tile, row, col in tiles:
        h, w = tile.shape[:2]
        out[cam_h - row - h:cam_h - row, col:col + w] = tile  # tiles are bottom-up
    return out[::-1].reshape(-1, 3)
