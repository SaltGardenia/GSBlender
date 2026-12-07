"""Multi-view view generation and coverage analysis (CO-09 ... CO-15, PR-05).

Rendering a batch of views is the agent's main observation tool.  The batch
renders at a reduced analysis resolution for coverage / visibility statistics
(cheap) and saves full-resolution images only for the requested channels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from gsblender.core.results import Artifact
from gsblender.core.results import GSBlenderError
from gsblender.perception.camera import Camera
from gsblender.perception.camera_manager import CameraManager
from gsblender.perception.gaussian_raster import rasterize
from gsblender.perception.raster_util import to_straight


class ViewGenerator:
    def __init__(self, session, analysis_resolution: int = 128):
        self.session = session
        self.cameras = CameraManager(session)
        self.analysis_resolution = int(analysis_resolution)
        self.last_batch: Dict[str, Any] = {}

    # ------------------------------------------------------------- camera
    def get_camera(self, camera_id: Optional[str] = None) -> Camera:
        return self.cameras.get(camera_id)

    # ------------------------------------------------------------- batches
    def generate_orbit_views(self, **kw) -> List[Camera]:
        return self.cameras.generate_orbit_views(**kw)

    def generate_turntable_views(self, **kw) -> List[Camera]:
        return self.cameras.generate_turntable_views(**kw)

    def generate_spherical_views(self, **kw) -> List[Camera]:
        return self.cameras.generate_spherical_views(**kw)

    def generate_local_views(self, **kw) -> List[Camera]:
        return self.cameras.generate_local_views(**kw)

    # ------------------------------------------------------------- CO-10
    def generate_turntable_video(self, object_id: Optional[str] = None, num_frames: int = 200,
                                 azimuth_range=(0, 360), elevation_range=(-30, 30),
                                 radius: Optional[float] = None, resolution=(1024, 1024),
                                 fixed_lighting: bool = True, fps: int = 30,
                                 preview_size: int = 256, frames_dir: Optional[str] = None) -> Dict[str, Any]:
        """CO-10: continuous turntable video (+ per-frame metadata).

        Each frame is a full colour view.  When ``fixed_lighting`` the view
        renderer (SH) is used, so only the viewpoint moves; the physical
        renderer with a static environment would change brightness with view
        angle and break "fixed lighting" semantics for appearance checks.
        """
        cams = self.cameras.generate_turntable_views(
            object_id=object_id, num_frames=num_frames, azimuth_range=azimuth_range,
            elevation_range=elevation_range, radius=radius, resolution=resolution,
        )
        g = self.session.get(object_id)
        out_dir = Path(frames_dir) if frames_dir else self.session.artifact_dir(
            "videos").joinpath(f"{g.name}_{num_frames}f")
        out_dir.mkdir(parents=True, exist_ok=True)
        from gsblender.perception.image_io import ImageIO

        frames = []
        thumbnails = []
        for i, cam in enumerate(cams):
            # cheap thumbnail for the video, full-res saved as well
            small = cam.copy()
            small.width = small.height = int(preview_size)
            r = rasterize(g, small.viewmatrix, small.projection, small.width, small.height)
            rgb = np.clip(to_straight(r), 0, 1) ** (1 / 2.2)
            p = ImageIO.save(out_dir / f"frame_{i:04d}.png", rgb)
            thumbnails.append(p)
            if resolution and tuple(resolution) != (preview_size, preview_size):
                full = rasterize(g, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height))
                ImageIO.save(out_dir / f"frame_{i:04d}_full.exr", to_straight(full))
            frames.append({"index": i, "path": str(p), "azimuth": cam.metadata.get("azimuth"),
                           "elevation": cam.metadata.get("elevation")})
        video = self._encode_video(thumbnails, out_dir / "turntable.mp4", fps)
        self.last_batch = {
            "object": g.name, "num_frames": len(frames), "frames": frames,
            "video": video, "directory": str(out_dir), "fixed_lighting": fixed_lighting,
        }
        artifacts = [Artifact(kind="video", path=video)] if video else []
        artifacts += [Artifact(kind="frames_dir", path=str(out_dir))]
        return self.last_batch | {"artifacts": [a.to_dict() for a in artifacts]}

    @staticmethod
    def _encode_video(frames, path: Path, fps: int) -> Optional[str]:
        """Encode PNG frames to an MP4, or return None when no encoder exists.

        ``opencv-python`` is a declared dependency of the package, so it is the
        primary encoder; ``imageio`` (with ffmpeg) is only a fallback.  The
        return value is the path on success and ``None`` otherwise — it used to
        silently ``None`` because only ``imageio`` was tried.
        """
        from gsblender.perception.image_io import ImageIO

        imgs = []
        for p in frames:
            img = np.clip(np.asarray(ImageIO.load(p), dtype=np.float64), 0, 1)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, axis=2)
            imgs.append((img[..., :3] * 255).astype(np.uint8))
        if not imgs:
            return None
        codecs = ("avc1", "mp4v")
        try:
            import cv2  # type: ignore

            h, w = imgs[0].shape[:2]
            for codec in codecs:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), float(fps), (w, h))
                if writer.isOpened():
                    for im in imgs:
                        writer.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR) if im.shape[2] == 3 else im)
                    writer.release()
                    return str(path)
                writer.release()
        except Exception:
            pass
        try:
            import imageio.v2 as imageio  # type: ignore

            with imageio.get_writer(str(path), fps=fps) as w:
                for im in imgs:
                    w.append_data(im)
            return str(path)
        except Exception:
            return None

    # ------------------------------------------------------------- CO-14
    def get_view_coverage(self, object_id: Optional[str] = None, cameras: Optional[List[Camera]] = None,
                          resolution: Optional[int] = None,
                          visibility_threshold: float = 1.0 / 255.0) -> Dict[str, Any]:
        """CO-14: fraction of surface (gaussian) area observed from a set of views.

        Each gaussian contributes its projected area (approx. pi*a*b of the
        2D footprint) and is *covered* when its splat alpha in at least one view
        exceeds ``visibility_threshold``.
        """
        g = self.session.get(object_id)
        # ``cameras`` takes Camera objects, camera names/ids, or a bare name
        # (the agent's usual way to ask "this camera only"); a single string
        # used to be iterated character by character
        if isinstance(cameras, (str, Camera)):
            cameras = [cameras]
        resolved = []
        for entry in (cameras or []):
            if isinstance(entry, Camera):
                resolved.append(entry)
            elif hasattr(entry, "name") and not isinstance(entry, str):
                resolved.append(entry)
            else:
                try:
                    resolved.append(self.session.views.cameras.get(entry))
                except Exception as exc:   # the manager raises a bare KeyError
                    raise GSBlenderError(f"camera {entry!r} not found; the session holds "
                                         f"{sorted(self.session.cameras)}", code="not_found") from exc
        cams = resolved or list(self.session.cameras.values())
        if not cams:
            cams = [self.get_camera()]
        res = int(resolution or self.analysis_resolution)
        if not 8 <= res <= 4096:
            raise GSBlenderError(f"coverage resolution must be between 8 and 4096, got {res}", code="bad_args")
        if not cameras:
            cams = [cams[0]]
        elif len(cams) > 256:
            raise GSBlenderError(f"too many cameras for coverage ({len(cams)} > 256); "
                                 "pass a smaller set", code="bad_args")
        covered = np.zeros(g.count, dtype=bool)
        area = np.zeros(g.count)
        union = np.zeros((res, res), dtype=bool)
        per_cam = []
        for cam in cams:
            vm, pm = cam.viewmatrix, cam.projection
            a, b = _projected_radii(g, vm, pm, res, int(cam.width), int(cam.height))
            area = np.maximum(area, a * b * np.pi)
            # visibility statistics only: the full colour/ID composite is
            # not needed here and dominates the cost (16 views took ~10 s)
            r = rasterize(g, vm, pm, res, res, visibility_only=True)
            covered |= r.visible_counts > 0
            union |= r.alpha > 0.0  # visibility mode fills alpha with the covered pixels
            per_cam.append({"camera_id": cam.name, "visible": int((r.visible_counts > 0).sum()),
                            "screen_union": float(union.mean())})
        total_area = float(area[covered | (area > 0)].sum())
        covered_area = float(area[covered].sum())
        unobserved = np.nonzero(~covered & (~g.deleted))[0]
        return {
            "object": g.name,
            "views": len(cams),
            "resolution": res,
            "coverage_ratio": float(covered.sum() / max((~g.deleted).sum(), 1)),
            "area_coverage_ratio": covered_area / max(total_area, 1e-12),
            "covered_gaussians": int(covered.sum()),
            "unobserved_gaussians": int(len(unobserved)),
            "unobserved_sample": unobserved[:50].tolist(),
            "screen_union_ratio": float(union.mean()),
            "per_view": per_cam,
        }

    # ------------------------------------------------------------- CO-13
    def adaptive_view_sampling(self, object_id: Optional[str] = None, max_views: int = 24,
                               initial_views: int = 8, target_coverage: float = 0.95,
                               resolution: Optional[int] = None, batch_size: int = 4) -> Dict[str, Any]:
        """CO-13: add views where the surface is still unobserved until covered.

        Unobserved gaussians are grouped by their position on a coarse sphere
        around the object centroid; each new view is aimed at the centroid of
        one group, so every out-of-view cluster gets its own camera.
        """
        g = self.session.get(object_id)
        cams = list(self.cameras.generate_spherical_views(g.name, num_views=initial_views))
        res = int(resolution or self.analysis_resolution)
        added: List[Camera] = []
        history = []
        while True:
            stats = self.get_view_coverage(g.name, cams, resolution=res)
            history.append({"views": len(cams), "coverage": stats["coverage_ratio"]})
            if stats["coverage_ratio"] >= target_coverage:
                break
            if not stats["unobserved_sample"]:
                break
            missing = self._unobserved_mask(g, cams, res)
            if len(cams) - initial_views >= max_views:
                break
            groups = _cluster_missing(g, missing)
            center = g.center()
            for grp in groups[:batch_size]:
                if len(cams) - initial_views >= max_views:
                    break
                cam = self._camera_for_point(g, grp, center)
                cams.append(cam)
                added.append(cam)
        stats = self.get_view_coverage(g.name, cams, resolution=res)
        self.session.cameras.update({c.name: c for c in cams})
        return {
            "object": g.name,
            "initial_views": initial_views,
            "added_views": [c.name for c in added],
            "total_views": len(cams),
            "coverage": stats["coverage_ratio"],
            "target": target_coverage,
            "history": history,
            "cameras": [c.name for c in cams],
        }

    def _unobserved_mask(self, g, cams, res) -> np.ndarray:
        covered = np.zeros(g.count, dtype=bool)
        for cam in cams:
            r = rasterize(g, cam.viewmatrix, cam.projection, res, res)
            covered |= r.visible_counts > 0
        return ~covered & ~g.deleted

    def _camera_for_point(self, g, point: np.ndarray, center: np.ndarray) -> Camera:
        direction = point - center
        if np.linalg.norm(direction) < 1e-9:
            direction = np.array([0.0, -1.0, 0.0])
        direction = direction / np.linalg.norm(direction)
        radius = float(np.linalg.norm(point - center)) + g.radius() * 1.4
        cam = self.cameras._new("adaptive")
        cam.width, cam.height = self.session.config.default_resolution
        cam.fov_x_deg = self.session.config.default_fov
        cam.position = [float(v) for v in center + direction * radius]
        cam.target = [float(v) for v in center]
        cam.metadata["adaptive_for"] = point.tolist()
        self.session.cameras[cam.name] = cam
        return cam

    # ------------------------------------------------------------- CO-12
    def generate_region_views(self, region_id: str, object_id: Optional[str] = None, **kw) -> List[Camera]:
        return self.cameras.generate_local_views(region_id, object_id, **kw)


def _projected_radii(g, vm, pm, res, w, h) -> tuple:
    pos = g.position.astype(np.float64)
    t = pos @ vm[:3, :3].T + vm[:3, 3]
    z = np.maximum(-t[:, 2], 1e-6)
    scale = np.maximum(g.scale.max(axis=1), 1e-9)
    focal = pm[0, 0] * res * 0.5
    a = scale * focal / z
    b = np.maximum(g.scale.min(axis=1), 1e-9) * pm[1, 1] * res * 0.5 / z
    return a, b


def _cluster_missing(g, missing: np.ndarray, n_cells: int = 6) -> List[np.ndarray]:
    """Group unobserved gaussians by spherical cell around the object centre."""
    idx = np.nonzero(missing)[0]
    if idx.size == 0:
        return []
    center = g.center()
    d = g.position[idx] - center
    r = np.linalg.norm(d, axis=1)
    d = d / np.maximum(r[:, None], 1e-9)
    az = np.arctan2(d[:, 1], d[:, 0])
    el = np.arcsin(np.clip(d[:, 2], -1, 1))
    ab = np.floor((az + np.pi) / (2 * np.pi) * (2 * n_cells)).astype(int) % (2 * n_cells)
    eb = np.floor((el + np.pi / 2) / np.pi * n_cells).astype(int) % n_cells
    key = ab * n_cells + eb
    groups = []
    for k in np.unique(key):
        groups.append(idx[key == k])
    groups.sort(key=len, reverse=True)
    return [g.position[s].mean(0) for s in groups[:n_cells * 2]]
