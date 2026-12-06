"""Gaussian selection engine (GS-01 ... GS-15).

A selection is a boolean mask over the gaussians of one object.  The session
keeps one mask per object in :attr:`SelectionEngine.masks`; every editing call
can take an explicit index set or default to the current selection.

The visual selectors follow the plan's multi-view voting rule

    S_i = sum_j w_ij m_ij / (sum_j w_ij + eps)

where ``m_ij`` is 1 when gaussian ``i`` is *covered* by the target mask in view
``j`` and ``w_ij`` is the splat's per-pixel alpha (its projection
contribution).  Gaussian-to-pixel assignment uses the integer Gaussian ID map,
so one gaussian always votes with its own pixel footprint.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.gaussian import GaussianObject
from gsblender.core.mathutils import normalize as _n
from gsblender.core.results import GSBlenderError
from gsblender.perception.camera import Camera
from gsblender.perception.gaussian_raster import rasterize


def _axis_index(axis) -> int:
    """0 / 1 / 2 from ``"x"``, ``"y"``, ``"z"`` (the int itself works too)."""
    if isinstance(axis, (int, np.integer)) and 0 <= int(axis) <= 2:
        return int(axis)
    if isinstance(axis, str) and axis.lower() in ("x", "y", "z"):
        return "xyz".index(axis.lower())
    raise GSBlenderError(f"axis must be 'x', 'y' or 'z' (or 0, 1, 2), got {axis!r}", code="bad_argument")


class SelectionEngine:
    def __init__(self, session):
        self.session = session
        self.masks: Dict[str, np.ndarray] = {}
        self.last_report: Dict[str, Any] = {}
        self._labels: Dict[str, Dict[str, int]] = {}  # object -> name -> label id

    # ------------------------------------------------------------- helpers
    def reset(self) -> None:
        self.masks.clear()

    def mask(self, object_id: Optional[str] = None) -> np.ndarray:
        g = self.session.get(object_id)
        m = self.masks.get(g.name)
        if m is None or len(m) != g.count:
            m = np.ones(g.count, dtype=bool)
            self.masks[g.name] = m
        return m

    def get_selection(self, object_id: Optional[str] = None) -> np.ndarray:
        g = self.session.get(object_id)
        return self.mask(g.name) & ~g.deleted

    def indices(self, object_id: Optional[str] = None, target: Any = None) -> np.ndarray:
        """Resolve a target specification to indices.

        ``target`` may be ``None`` (current selection), a boolean mask, an index
        array/list, a region id (``"region:name"``) or ``"all"``.
        """
        g = self.session.get(object_id)
        if target is None:
            return np.nonzero(self.mask(g.name) & ~g.deleted)[0]
        if isinstance(target, str):
            if target in ("all", "*"):
                return np.nonzero(~g.deleted)[0]
            if target.startswith("region:"):
                return np.nonzero(self.session.regions[g.name].mask(target.split(":", 1)[1]))[0]
            raise GSBlenderError(f"unknown target spec {target!r}", code="bad_target")
        t = np.asarray(target)
        if t.dtype == bool:
            return np.nonzero(t & ~g.deleted)[0]
        return t.astype(np.int64)

    def _set(self, g: GaussianObject, mask: np.ndarray) -> Dict[str, Any]:
        self.masks[g.name] = mask
        self.last_report = {
            "object": g.name,
            "selected": int(mask.sum()),
            "total": g.count,
            "ratio": float(mask.sum() / max(g.count, 1)),
        }
        return dict(self.last_report)

    # ------------------------------------------------------- GS-01 .. GS-08
    def select_all_gaussians(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        g = self.session.get(object_id)
        return self._set(g, np.ones(g.count, dtype=bool))

    def select_gaussian_by_id(self, ids, object_id: Optional[str] = None, add: bool = False) -> Dict[str, Any]:
        g = self.session.get(object_id)
        mask = self.mask(g.name).copy() if add else np.zeros(g.count, dtype=bool)
        idx = np.atleast_1d(np.asarray(ids, dtype=np.int64))
        bad = idx[(idx < 0) | (idx >= g.count)]
        idx = idx[(idx >= 0) & (idx < g.count)]
        mask[idx] = True
        out = self._set(g, mask)
        if len(bad):
            out["ignored_ids"] = bad[:20].tolist()
        return out

    def select_gaussians_by_bounds(self, min_corner=None, max_corner=None,
                                   object_id: Optional[str] = None, add: bool = False,
                                   center=None, radius: Optional[float] = None) -> Dict[str, Any]:
        g = self.session.get(object_id)
        p = g.position
        inside = np.ones(g.count, dtype=bool)
        if min_corner is not None and max_corner is not None:
            lo, hi = np.asarray(min_corner, float), np.asarray(max_corner, float)
            inside = np.all((p >= lo) & (p <= hi), axis=1)
        if center is not None and radius is not None:
            inside &= np.linalg.norm(p - np.asarray(center, float), axis=1) <= radius
        mask = (self.mask(g.name) | inside) if add else inside
        return self._set(g, mask)

    def select_gaussians_by_position(self, axis: str = "z", low: Optional[float] = None, high: Optional[float] = None,
                                     object_id: Optional[str] = None, add: bool = False) -> Dict[str, Any]:
        g = self.session.get(object_id)
        i = _axis_index(axis)
        v = g.position[:, i]
        m = np.ones(g.count, dtype=bool)
        if low is not None:
            m &= v >= low
        if high is not None:
            m &= v <= high
        mask = (self.mask(g.name) | m) if add else m
        return self._set(g, mask)

    def select_gaussians_by_normal(self, direction=(0.0, 0.0, 1.0), max_angle_deg: float = 30.0,
                                   object_id: Optional[str] = None, add: bool = False) -> Dict[str, Any]:
        g = self.session.get(object_id)
        n = g.ensure_normal()
        d = _n(np.asarray(direction, float))
        # an isotropic gaussian has no preferred normal; fall back to the
        # direction from the object centre (outward radial) for thin-axis-less
        # data such as freshly imported PLY assets.
        if g.normal_estimated:
            radial = g.position - g.center()
            lens = np.linalg.norm(radial, axis=1)
            blend = lens > 1e-9
            n = np.where(blend[:, None], radial / np.maximum(lens[:, None], 1e-9), n)
        cos = n @ d
        m = cos >= np.cos(np.deg2rad(max_angle_deg))
        mask = (self.mask(g.name) | m) if add else m
        out = self._set(g, mask)
        out["max_angle_deg"] = max_angle_deg
        return out

    def select_gaussians_by_opacity(self, low: Optional[float] = None, high: Optional[float] = None,
                                    object_id: Optional[str] = None, add: bool = False) -> Dict[str, Any]:
        g = self.session.get(object_id)
        v = g.opacity
        m = np.ones(g.count, dtype=bool)
        if low is not None:
            m &= v >= low
        if high is not None:
            m &= v <= high
        mask = (self.mask(g.name) | m) if add else m
        return self._set(g, mask)

    def select_gaussians_by_scale(self, min_scale: Optional[float] = None, max_scale: Optional[float] = None,
                                  axis: Optional[int] = None, object_id: Optional[str] = None,
                                  add: bool = False) -> Dict[str, Any]:
        g = self.session.get(object_id)
        # ``axis`` is "x" / "y" / "z" like every other tool; 0 / 1 / 2 work too
        v = g.scale[:, _axis_index(axis)] if axis is not None else g.scale.max(axis=1)
        m = np.ones(g.count, dtype=bool)
        if min_scale is not None:
            m &= v >= min_scale
        if max_scale is not None:
            m &= v <= max_scale
        mask = (self.mask(g.name) | m) if add else m
        return self._set(g, mask)

    def select_visible_gaussians(self, object_id: Optional[str] = None, camera_id: Optional[str] = None,
                                 camera: Optional[Camera] = None, threshold: float = 0.01,
                                 add: bool = False) -> Dict[str, Any]:
        g = self.session.get(object_id)
        cam = camera or self.session.views.get_camera(camera_id)
        r = rasterize(g, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height))
        m = r.visible_counts > max(threshold * 100.0, 0.0)
        mask = (self.mask(g.name) | m) if add else m
        out = self._set(g, mask)
        out["camera_id"] = cam.name
        return out

    # ------------------------------------------------------- GS-09 .. GS-12
    def _vote(self, g: GaussianObject, views: List[tuple], masks_2d: List[np.ndarray]) -> Dict[str, np.ndarray]:
        """Multi-view voting: S_i = sum_j w_ij m_ij / sum_j w_ij.

        ``w_ij`` is the splat's own contribution (its per-pixel alpha, taken
        from the ID map) in view j; ``m_ij`` is 1 when that gaussian owns at
        least one pixel inside the 2D mask.
        """
        score = np.zeros(g.count)
        weight = np.zeros(g.count)
        hit_views = np.zeros(g.count)
        seen_views = np.zeros(g.count)
        per_view = []
        for (cam, r), m2d in zip(views, masks_2d):
            h, w = np.asarray(m2d).shape[:2]
            if r.gaussian_id.shape != (h, w):
                r = rasterize(g, cam.viewmatrix, cam.projection, w, h)
            idm = r.gaussian_id
            valid = idm >= 0
            ids = idm[valid]
            wts = r.alpha[valid].astype(np.float64)
            fg = np.asarray(m2d, dtype=bool)[valid]
            s = np.bincount(ids, weights=wts * fg, minlength=g.count)
            t = np.bincount(ids, weights=wts, minlength=g.count)
            score += s
            weight += t
            seen_views += (np.bincount(ids, minlength=g.count) > 0)
            hit_views += (np.bincount(ids, weights=fg.astype(np.float64), minlength=g.count) > 0)
            per_view.append({"camera_id": cam.name, "mask_pixels": int(fg.sum()), "visible_pixels": int(valid.sum())})
        confidence = np.where(weight > 0, score / np.maximum(weight, 1e-6), 0.0)
        return {"confidence": confidence, "observed": weight > 0, "hit_views": hit_views,
                "seen_views": seen_views, "per_view": per_view}

    def _views_for(self, g: GaussianObject, camera_id: Optional[str], extra_cameras: Optional[List[Camera]],
                   resolution: Optional[tuple]) -> List[tuple]:
        cams = list(extra_cameras or [])
        if camera_id is not None or not cams:
            cams.insert(0, self.session.views.get_camera(camera_id))
        views = []
        for cam in cams:
            if resolution:
                cam = cam.copy()
                cam.width, cam.height = int(resolution[0]), int(resolution[1])
            views.append((cam, rasterize(g, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height))))
        return views

    def select_by_screen_mask(self, mask: np.ndarray, object_id: Optional[str] = None,
                              camera_id: Optional[str] = None, cameras: Optional[List[Camera]] = None,
                              threshold: float = 0.5, min_views: int = 1, add: bool = False,
                              resolution: Optional[tuple] = None) -> Dict[str, Any]:
        """GS-09: gaussians covered by a 2D mask (multi-view voting when cameras given)."""
        g = self.session.get(object_id)
        m2d = np.asarray(mask)
        if m2d.ndim == 3:
            m2d = m2d[..., 0]
        views = self._views_for(g, camera_id, cameras, resolution)
        masks = [m2d] * len(views)
        vote = self._vote(g, views, masks)
        sel = (vote["confidence"] >= threshold) & vote["observed"] & (vote["hit_views"] >= max(1, min_views))
        mask_out = (self.mask(g.name) | sel) if add else sel
        out = self._set(g, mask_out)
        out.update({"threshold": threshold, "views": vote["per_view"],
                    "mean_confidence": float(vote["confidence"][sel].mean()) if sel.any() else 0.0})
        return out

    def select_by_polygon(self, points: Sequence[Sequence[float]], object_id: Optional[str] = None,
                          camera_id: Optional[str] = None, threshold: float = 0.5,
                          add: bool = False, point_mode: str = "pixel") -> Dict[str, Any]:
        """GS-10: polygon selection.

        ``point_mode="pixel"``: polygon vertices are pixel coordinates and the
        polygon is rasterized as the 2D mask; ``"screen_ndc"`` takes NDC
        coordinates in [-1, 1].
        """
        g = self.session.get(object_id)
        cam = self.session.views.get_camera(camera_id)
        poly = np.asarray(points, dtype=np.float64)
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
            raise GSBlenderError("polygon needs at least 3 (x, y) points", code="bad_polygon")
        w, h = int(cam.width), int(cam.height)
        if point_mode == "screen_ndc":
            poly = np.stack([(poly[:, 0] * 0.5 + 0.5) * w, (0.5 - poly[:, 1] * 0.5) * h], 1)
        m2d = point_in_polygon(poly, w, h)
        return self.select_by_screen_mask(m2d, g.name, cam.name, threshold=threshold, add=add)

    def select_by_brush(self, center: Sequence[float], radius: float, object_id: Optional[str] = None,
                        camera_id: Optional[str] = None, mode: str = "pixel", depth_tolerance: Optional[float] = None,
                        add: bool = False) -> Dict[str, Any]:
        """GS-11: circular brush stroke.

        With ``depth_tolerance`` the brush only hits pixels within that depth
        range of the brush centre's surface, so brushing a handle does not
        select the body behind it.
        """
        g = self.session.get(object_id)
        cam = self.session.views.get_camera(camera_id)
        w, h = int(cam.width), int(cam.height)
        cx, cy = float(center[0]), float(center[1])
        if mode == "screen_ndc":
            cx, cy = (cx * 0.5 + 0.5) * w, (0.5 - cy * 0.5) * h
        r = float(radius)
        ys, xs = np.mgrid[0:h, 0:w]
        m2d = (xs - cx) ** 2 + (ys - cy) ** 2 <= r * r
        if depth_tolerance is not None:
            obs = rasterize(g, cam.viewmatrix, cam.projection, w, h)
            reflectance = obs.depth[int(np.clip(cy, 0, h - 1)), int(np.clip(cx, 0, w - 1))]
            if reflectance > 0:
                m2d &= np.abs(obs.depth - reflectance) <= depth_tolerance
        return self.select_by_screen_mask(m2d, g.name, cam.name, add=add)

    def select_by_region_id(self, region_id, object_id: Optional[str] = None, add: bool = False) -> Dict[str, Any]:
        """GS-12: select every gaussian carrying a region label."""
        g = self.session.get(object_id)
        rs = self.session.regions.get(g.name)
        if rs is None:
            raise GSBlenderError(f"object {g.name!r} has no regions", code="no_regions")
        sel = rs.mask(region_id)
        mask = (self.mask(g.name) | sel) if add else sel
        out = self._set(g, mask)
        out["region"] = region_id
        out["unobserved_in_region"] = int(rs.unobserved(region_id).sum()) if hasattr(rs, "unobserved") else 0
        return out

    # ------------------------------------------------------- GS-13 .. GS-15
    def select_by_image_embedding(self, prompt, object_id: Optional[str] = None, camera_id: Optional[str] = None,
                                  embedder: Optional[Any] = None, cameras: Optional[List[Camera]] = None,
                                  threshold: float = 0.5, add: bool = False) -> Dict[str, Any]:
        """GS-13: select by an image / text embedding.

        Needs an external segmentation backend (SAM / CLIP / VLM).  Pass an
        ``embedder`` object exposing ``segment(image_rgb, prompt, camera) -> 2D mask``.
        Without one the call fails with a structured error instead of guessing.
        """
        g = self.session.get(object_id)
        cam = self.session.views.get_camera(camera_id)
        if embedder is None or not hasattr(embedder, "segment"):
            raise GSBlenderError(
                "select_by_image_embedding needs a segmentation model; pass embedder=.segment(rgb, prompt, camera=mask) "
                "(e.g. SAM + CLIP) - the toolkit does not ship model weights",
                code="no_embedder",
            )
        obs = self.session.perception.render(cam, g.name, channels=["rgb"], save=False, collect_visibility=False)
        m2d = embedder.segment(obs.maps["rgb"], prompt, camera=cam)
        return self.select_by_screen_mask(np.asarray(m2d), g.name, cam.name, cameras=cameras,
                                          threshold=threshold, add=add)

    def select_by_text_prompt(self, prompt: str, object_id: Optional[str] = None, camera_id: Optional[str] = None,
                              embedder: Optional[Any] = None, cameras: Optional[List[Camera]] = None,
                              threshold: float = 0.5, add: bool = False) -> Dict[str, Any]:
        """GS-14: natural language selection (delegates to a text-promptable segmenter)."""
        if embedder is None or not hasattr(embedder, "segment"):
            raise GSBlenderError(
                "select_by_text_prompt needs a text-promptable segmentation model (e.g. SAM/SAM2 or GroundingDINO); "
                "pass embedder=.segment(rgb, prompt, camera)",
                code="no_embedder",
            )
        return self.select_by_image_embedding((prompt, "text"), object_id, camera_id, embedder,
                                              cameras=cameras, threshold=threshold, add=add)

    def select_by_reference_image(self, reference: np.ndarray, object_id: Optional[str] = None,
                                  camera_id: Optional[str] = None, embedder: Optional[Any] = None,
                                  cameras: Optional[List[Camera]] = None, threshold: float = 0.5,
                                  add: bool = False) -> Dict[str, Any]:
        """GS-15: pick gaussians matching an annotated / cropped reference image."""
        if embedder is None or not hasattr(embedder, "match"):
            raise GSBlenderError(
                "select_by_reference_image needs an embedder with .match(rgb, reference, camera) -> mask",
                code="no_embedder",
            )
        g = self.session.get(object_id)
        cam = self.session.views.get_camera(camera_id)
        obs = self.session.perception.render(cam, g.name, channels=["rgb"], save=False, collect_visibility=False)
        m2d = embedder.match(obs.maps["rgb"], np.asarray(reference), camera=cam)
        return self.select_by_screen_mask(np.asarray(m2d, dtype=bool), g.name, cam.name, cameras=cameras,
                                          threshold=threshold, add=add)

    # ---------------------------------------------------------- multi-view
    def select_multiview_prompt(self, prompt: str, embedder: Any, object_id: Optional[str] = None,
                                cameras: Optional[List[Camera]] = None, num_views: int = 8,
                                threshold: float = 0.5) -> Dict[str, Any]:
        """Convenience: call a 2D segmenter on every view and fuse by voting."""
        g = self.session.get(object_id)
        cams = cameras or self.session.views.cameras.generate_turntable_views(g.name, num_frames=num_views)
        masks = []
        for cam in cams:
            obs = self.session.perception.render(cam, g.name, channels=["rgb"], save=False, collect_visibility=False)
            masks.append(np.asarray(embedder.segment(obs.maps["rgb"], prompt, camera=cam)))
        views = self._views_for(g, cams[0].name, cams[1:], None)
        vote = self._vote(g, views, masks)
        sel = vote["confidence"] >= threshold
        out = self._set(g, sel)
        out["per_view"] = vote["per_view"]
        return out


def point_in_polygon(poly: np.ndarray, w: int, h: int) -> np.ndarray:
    """Rasterize a polygon (pixel coordinates) into a boolean mask."""
    try:
        import cv2  # type: ignore

        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [np.rint(poly).astype(np.int32)], 1)
        return m.astype(bool)
    except ImportError:
        pass
    ys, xs = np.mgrid[0:h, 0:w]
    x, y = xs.ravel().astype(np.float64), ys.ravel().astype(np.float64)
    inside = np.zeros(x.shape, dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        inside ^= cond
        j = i
    return inside.reshape(h, w)
