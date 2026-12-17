"""Active perception: choose the next view instead of taking the next one.

Plan 2, #5 · AP-01 .. AP-07.  A fixed turntable asks "what does the object look
like from here"; active perception asks "which direction would teach me the
most".  Uncertainty is tracked per gaussian from what has actually been
observed and rendered:

* **visibility** — has a captured view ever seen this gaussian,
* **material** — reflectance estimated from a single view is ambiguous; seeing
  a surface from other directions (and under different light) reduces it,
* **geometry** — normals and depth are least certain at silhouettes and in
  unobserved patches,
* **lighting** — a specular highlight visible from one direction only does not
  constrain roughness; the *same* surface under a different light does.

Candidates are scored by the uncertainty mass they would see, how much of it
is new, the fill of the frame, and (optionally) the specular chance of the
lighting change, so the agent gets a ranked shortlist plus a planned sequence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.results import GSBlenderError, pack_array, unpack_array
from gsblender.perception.camera import Camera


def _front_ids(g, cam: Camera, res: int) -> np.ndarray:
    """Gaussian ID of the front-most splat at every pixel (alpha anti-aliasing).

    ``rasterize`` thresholds the depth buffer for the ID pass; a dense surface
    fills every pixel with sub-threshold splats, so the IDs come back empty and
    "observed" would mean "reached the frame".  This runs the same projection
    with a minimal ID threshold so the nearest contributor wins.
    """
    import gsblender.perception.gaussian_raster as gr

    old = gr.ID_MIN_ALPHA
    gr.ID_MIN_ALPHA = 1e-4
    try:
        r = gr.rasterize(g, cam.viewmatrix, cam.projection, res, res, pass_gaussian_id=True)
        return np.asarray(r.gaussian_id).reshape(-1)
    finally:
        gr.ID_MIN_ALPHA = old


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


_UNCERTAINTY_FIELDS = ("rows", "observed", "material", "geometry", "lighting")


def _uncertainty_arrays(report: Dict[str, Any]) -> Dict[str, Any]:
    """The per-gaussian fields of a report as arrays.

    The tool result packs them for JSON; the planners inside this module index
    and weight them, so they read them back here rather than caring which
    transport the report last travelled over.
    """
    out = dict(report)
    for k in _UNCERTAINTY_FIELDS:
        if k in out:
            out[k] = unpack_array(out[k])
    return out


@dataclass
class Uncertainty:
    rows: np.ndarray            # rows with an entry
    material: np.ndarray        # 0..1
    geometry: np.ndarray
    lighting: np.ndarray
    observed: np.ndarray        # bool per row
    generations: int = 0


class ActivePerception:
    """AP-01 .. AP-07: uncertainty, information gain and view planning."""

    def __init__(self, session):
        self.session = session
        self._cache: Dict[str, Uncertainty] = {}

    # ------------------------------------------------------------ plumbing
    def _resolve_rows(self, g, region_id: Optional[str] = None) -> np.ndarray:
        rows = np.nonzero(~g.deleted)[0]
        if region_id is None:
            return rows
        rs = self.session.regions.get(g.name)
        if rs is None or not rs.exists(region_id):
            raise GSBlenderError(f"region {region_id!r} does not exist", code="not_found")
        return np.nonzero(rs.mask(region_id) & ~g.deleted)[0]

    def _observed_rows(self, g) -> np.ndarray:
        counts = g.metadata.get("visible_counts")
        if counts is None or len(counts) != g.count:
            return np.zeros(g.count, dtype=bool)
        return np.asarray(counts) > 0

    # ------------------------------------------------------------ AP-01
    def get_observation_uncertainty(self, object_id: Optional[str] = None,
                                    region_id: Optional[str] = None) -> Dict[str, Any]:
        """Per-gaussian uncertainty from observation counts and view geometry."""
        g = self.session.get(object_id)
        rows = self._resolve_rows(g, region_id)
        counts = g.metadata.get("visible_counts")
        views = int(g.metadata.get("captured_view_count", 0))
        seen = np.zeros(g.count, dtype=np.int64)
        if counts is not None and len(counts) == g.count:
            seen = np.asarray(counts, dtype=np.int64)
        # a surface seen from few directions is material-ambiguous; geometry is
        # most uncertain where it is not seen or seen only once
        mat = 1.0 / (1.0 + seen[rows].astype(np.float64))
        geo = np.where(seen[rows] == 0, 1.0, 1.0 / (1.0 + 0.5 * seen[rows]))
        # lighting: specular response needs at least two looking directions
        light = np.where(seen[rows] < 2, 1.0, 0.0) if views else np.ones(len(rows))
        run = Uncertainty(rows=rows, material=mat, geometry=geo, lighting=light,
                          observed=seen[rows] > 0, generations=views)
        self._cache[g.name] = run
        return {
            "object": g.name,
            "region": region_id,
            "gaussians": int(len(rows)),
            "views": views,
            "observed_ratio": float((seen[rows] > 0).mean()) if len(rows) else 0.0,
            "seen_once_ratio": float((seen[rows] == 1).mean()) if len(rows) else 0.0,
            "material_uncertainty": float(mat.mean()) if len(rows) else 0.0,
            "geometry_uncertainty": float(geo.mean()) if len(rows) else 0.0,
            "lighting_uncertainty": float(light.mean()) if len(rows) else 0.0,
            "combined": float(np.mean(0.5 * mat + 0.3 * geo + 0.2 * light)) if len(rows) else 0.0,
            # per-gaussian fields: packed, not listed, so the result still
            # survives a JSON log without a megabyte of decimal text
            "rows": pack_array(rows),
            "observed": pack_array(seen[rows] > 0),
            "material": pack_array(mat),
            "geometry": pack_array(geo),
            "lighting": pack_array(light),
        }

    # ------------------------------------------------------------ AP-02
    def find_unobserved_regions(self, object_id: Optional[str] = None, cells: int = 6,
                                min_gaussians: int = 24) -> Dict[str, Any]:
        """Clusters of gaussians no captured view has seen yet."""
        g = self.session.get(object_id)
        seen = self._observed_rows(g)
        missing_rows = np.nonzero(~seen & ~g.deleted)[0]
        out: Dict[str, Any] = {"object": g.name, "unobserved": int(len(missing_rows)),
                               "ratio": float(len(missing_rows) / max(int((~g.deleted).sum()), 1)),
                               "regions": []}
        if len(missing_rows) == 0:
            return out
        pos = g.position[missing_rows]
        lo, hi = pos.min(0), pos.max(0)
        n = max(1, int(cells))
        idx = np.floor((pos - lo) / np.maximum(hi - lo, 1e-9) * n).astype(int)
        idx = np.clip(idx, 0, n - 1)
        key = (idx[:, 0] * n + idx[:, 1]) * n + idx[:, 2]
        order = np.argsort(key)
        keys = key[order]
        splits = np.nonzero(np.diff(keys))[0] + 1
        for group in np.split(order, splits):
            if len(group) < min_gaussians:
                continue
            pts = pos[group]
            out["regions"].append({
                "gaussians": int(len(group)),
                "centroid": pts.mean(0).round(5).tolist(),
                "bounds": [pts.min(0).round(5).tolist(), pts.max(0).round(5).tolist()],
                "sample": [int(missing_rows[i]) for i in group[:8]],
            })
        out["regions"].sort(key=lambda r: -r["gaussians"])
        return out

    # ------------------------------------------------------------ camera pool
    def _candidate_cameras(self, g, num: int, lighting: Optional[Sequence[str]]) -> List[Camera]:
        cams = []
        center = g.center()
        radius = g.radius()
        golden = math.pi * (3 - math.sqrt(5))
        for i in range(num):
            z = 1 - 2 * (i + 0.5) / num
            r = math.sqrt(max(0.0, 1 - z * z))
            theta = golden * i
            direction = np.array([r * math.cos(theta), r * math.sin(theta), z])
            cam = Camera(name=f"probe_{i:03d}", width=128, height=128, fov_x_deg=self.session.config.default_fov)
            cam.position = [float(v) for v in center + direction * radius * 2.6]
            cam.target = [float(v) for v in center]
            cams.append(cam)
        return cams

    def _seen_by(self, g, cam: Camera, rows: np.ndarray, res: int = 96) -> np.ndarray:
        """Gaussians that reach the frame *and* own at least one pixel.

        ``visible_counts`` counts splats whose footprint lands on a pixel, which
        for a closed surface includes the back side; the ID buffer says which
        splat actually won a pixel, which is what "observed" means here.
        """
        from gsblender.perception.gaussian_raster import rasterize

        if len(rows) == 0:
            return np.zeros(0, dtype=bool)
        sub = g.subset(rows)
        # back faces reach pixels too (their splats are dense); the front-most
        # writer of a pixel is what the camera would actually observe, which is
        # the depth buffer, not the ID buffer
        r = rasterize(sub, cam.viewmatrix, cam.projection, res, res)
        depth = np.asarray(r.visible_counts).copy()
        del depth
        # per-gaussian minimum depth: any gaussian with a pixel whose depth it
        # owns is observed
        ids = _front_ids(sub, cam, res)
        seen = np.zeros(len(rows), dtype=bool)
        ids = ids[ids >= 0]
        if ids.size:
            seen[np.unique(ids)] = True
        return seen

    # ------------------------------------------------------------ AP-03
    def estimate_view_information_gain(self, position=None, target=None, camera_id: Optional[str] = None,
                                       object_id: Optional[str] = None, region_id: Optional[str] = None,
                                       lighting: Optional[str] = None) -> Dict[str, Any]:
        """How much uncertainty one candidate view would remove."""
        g = self.session.get(object_id)
        unc = _uncertainty_arrays(self.get_observation_uncertainty(g.name, region_id))
        rows = unc["rows"]
        if camera_id is not None:
            cam = self.session.views.get_camera(camera_id)
        else:
            if position is None or target is None:
                raise GSBlenderError("give either camera_id or position + target", code="bad_argument")
            cam = Camera(name="candidate", width=128, height=128, fov_x_deg=self.session.config.default_fov)
            cam.position = [float(v) for v in position]
            cam.target = [float(v) for v in target]
        weight = 0.5 * unc["material"] + 0.3 * unc["geometry"] + 0.2 * unc["lighting"]
        vis = self._seen_by(g, cam, rows)
        seen_before = unc["observed"]
        new = vis & ~seen_before
        again = vis & seen_before
        removed = float(weight[new].sum() + 0.35 * weight[again].sum())
        total = float(weight.sum()) or 1.0
        # fill: prefer views that do not waste resolution on empty background
        fill = float(vis.mean()) if len(vis) else 0.0
        gain = (removed / total) * (0.5 + 0.5 * fill)
        return {
            "camera": cam.name,
            "position": [float(v) for v in cam.position],
            "target": [float(v) for v in cam.target],
            "visible": int(vis.sum()),
            "new": int(new.sum()),
            "revisits": int(again.sum()),
            "fill": round(fill, 4),
            "lighting": lighting,
            "gain": round(gain, 5),
        }

    # ------------------------------------------------------------ AP-04
    def suggest_next_best_view(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                               candidates: int = 32, top: int = 5,
                               lighting: Optional[str] = None, min_gain: float = 1e-4) -> Dict[str, Any]:
        """Rank candidate cameras by information gain and name the best one."""
        g = self.session.get(object_id)
        pool = self._candidate_cameras(g, candidates, [lighting] if lighting else None)
        scored = []
        for cam in pool:
            self.session.cameras[cam.name] = cam          # cache for capture
            scored.append(self.estimate_view_information_gain(
                camera_id=cam.name, object_id=g.name, region_id=region_id, lighting=lighting))
        scored.sort(key=lambda r: -r["gain"])
        best = scored[0] if scored else None
        return {
            "object": g.name,
            "region": region_id,
            "candidates": len(scored),
            "best": best,
            "ranking": scored[:top],
            "worth_capturing": bool(best and best["gain"] > min_gain),
        }

    # ------------------------------------------------------------ AP-05
    def capture_targeted_view(self, position=None, target=None, camera_id: Optional[str] = None,
                              object_id: Optional[str] = None, resolution: Optional[Sequence[int]] = None,
                              lighting: Optional[str] = None, name: Optional[str] = None) -> Dict[str, Any]:
        """Render one targeted view and update the observation statistics."""
        g = self.session.get(object_id)
        if camera_id is not None:
            cam = self.session.views.get_camera(camera_id)
        else:
            if position is None or target is None:
                raise GSBlenderError("give either camera_id or position + target", code="bad_argument")
            cam = Camera(name=name or f"targeted_{len(self.session.cameras) + 1:03d}",
                         width=128, height=128, fov_x_deg=self.session.config.default_fov)
            cam.position = [float(v) for v in position]
            cam.target = [float(v) for v in target]
        if resolution is not None:
            cam.width, cam.height = int(resolution[0]), int(resolution[1])
        if name is not None:
            cam.name = name
        self.session.cameras[cam.name] = cam
        prev_light = None
        if lighting is not None:
            prev_light = self.session.environment.describe().get("environment")
            self.session.environment.set_environment(preset=lighting)
        try:
            obs = self.session.perception.render(cam, g.name, channels=("rgb", "alpha"), save=True,
                                                collect_visibility=True)
        finally:
            if prev_light is not None:
                self.session.environment.set_environment(preset=prev_light)
        counts = g.metadata.get("visible_counts")
        seen = int((np.asarray(counts) > 0).sum()) if counts is not None else 0
        self._cache.pop(g.name, None)
        return {
            "object": g.name,
            "camera": cam.name,
            "position": [float(v) for v in cam.position],
            "target": [float(v) for v in cam.target],
            "resolution": [int(cam.width), int(cam.height)],
            "lighting": lighting,
            "visible_now": int(np.sum(np.asarray(g.metadata.get("visible_counts", 0)) > 0)),
            "observed_gaussians": seen,
            "total_views": int(g.metadata.get("captured_view_count", 0)),
            "images": obs.describe().get("files", {}),
        }

    # ------------------------------------------------------------ AP-06
    def verify_region_visibility(self, region_id: str, object_id: Optional[str] = None,
                                 min_ratio: float = 0.9, min_views: int = 1) -> Dict[str, Any]:
        """Has this region actually been seen, from enough directions?"""
        g = self.session.get(object_id)
        rs = self.session.region_manager.set_for(g.name)
        mask = rs.mask(region_id) & ~g.deleted
        counts = g.metadata.get("visible_counts")
        if counts is None or len(counts) != g.count:
            counts = np.zeros(g.count, dtype=np.int64)
        counts = np.asarray(counts)
        n = int(mask.sum())
        if n == 0:
            raise GSBlenderError(f"region {region_id!r} is empty", code="empty_region")
        seen = counts[mask] > 0
        enough = counts[mask] >= min_views
        ratio = float(seen.mean())
        return {
            "object": g.name,
            "region": region_id,
            "gaussians": n,
            "visible_ratio": ratio,
            "visible_with_views": float(enough.mean()),
            "min_views": int(min_views),
            "mean_views": float(counts[mask].mean()),
            "sufficient": bool(ratio >= min_ratio and float(enough.mean()) >= min_ratio),
            "unseen_sample": [int(r) for r in np.nonzero(mask & (counts == 0))[0][:32]],
            "revisit_budget": int(np.sum(mask & (counts > 0) & (counts < min_views))),
        }

    # ------------------------------------------------------------ AP-07
    def plan_observation_sequence(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                                  views: int = 6, candidates: int = 24,
                                  target_uncertainty: float = 0.05,
                                  lightings: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Plan the next few views: each step is scored against the plan so far."""
        g = self.session.get(object_id)
        base = _uncertainty_arrays(self.get_observation_uncertainty(g.name, region_id))
        weight = 0.5 * base["material"] + 0.3 * base["geometry"] + 0.2 * base["lighting"]
        rows = base["rows"]
        uncovered = ~base["observed"]
        pool = self._candidate_cameras(g, candidates, lightings)
        seq = []
        lightings = list(lightings or [None])
        for step in range(max(0, int(views))):
            best = None
            for cam in pool:
                vis = self._seen_by(g, cam, rows)
                new = vis & uncovered
                score = float(weight[new].sum()) + 0.35 * float(weight[vis & ~new].sum())
                fill = float(vis.mean())
                score *= 0.5 + 0.5 * fill
                if best is None or score > best[0]:
                    best = (score, cam, vis)
            if best is None:
                break
            score, cam, vis = best
            uncovered = uncovered & ~vis
            total = float(weight.sum()) or 1.0
            light = lightings[step % len(lightings)]
            seq.append({
                "step": step + 1,
                "camera": cam.name,
                "position": [float(v) for v in cam.position],
                "target": [float(v) for v in cam.target],
                "lighting": light,
                "new_coverage": int((vis & ~base["observed"]).sum()),
                "remaining_unobserved": int(uncovered.sum()),
                "expected_coverage": round(1.0 - uncovered.sum() / max(len(rows), 1), 4),
                "gain": round(score / total, 5),
            })
            if uncovered.sum() == 0:
                break
        return {
            "object": g.name,
            "region": region_id,
            "views": len(seq),
            "start_uncertainty": round(base["combined"], 5),
            "target_uncertainty": target_uncertainty,
            "planned": seq,
            "reached_target": bool(len(seq) and (1.0 - seq[-1]["expected_coverage"]) <= target_uncertainty),
        }
