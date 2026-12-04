"""Background render worker.

The plan asks for Blender to keep only scene management and the render calls
while expensive work runs in workers.  :class:`RenderWorker` runs batch jobs
(turntables, coverage sweeps, relighting comparisons) in a separate process
via :mod:`multiprocessing` so the main process (or Blender) stays responsive and
GPU / memory use stays bounded by one job at a time.

Jobs are plain callables pickled by reference: use module-level functions such
as :func:`render_views_job`, never lambdas.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence



@dataclass
class RenderJob:
    name: str
    asset: str
    frames: List[Dict[str, Any]] = field(default_factory=list)  # [{azimuth, elevation, radius}]
    resolution: Sequence[int] = (256, 256)
    fov_x_deg: float = 50.0
    out_dir: str = "runs/worker"


def render_views_job(asset: str, frames: List[Dict[str, Any]], resolution=(256, 256),
                     fov_x_deg: float = 50.0, out_dir: str = "runs/worker") -> Dict[str, Any]:
    """Render a list of (azimuth, elevation, radius) frames — picklable."""
    import json
    from pathlib import Path

    import numpy as np

    from gsblender.core.gaussian import GaussianObject
    from gsblender.perception.camera import Camera
    from gsblender.perception.gaussian_raster import rasterize
    from gsblender.perception.image_io import ImageIO
    from gsblender.perception.raster_util import to_straight

    g = GaussianObject.from_ply(asset)
    center = g.center()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for i, fr in enumerate(frames):
        cam = Camera(name=f"worker_{i:04d}", width=int(resolution[0]), height=int(resolution[1]),
                     fov_x_deg=fov_x_deg)
        cam.place_spherical(fr["azimuth"], fr["elevation"], fr.get("radius", g.radius() * 3.0), pivot=center)
        ch = rasterize(g, cam.viewmatrix, cam.projection, cam.width, cam.height)
        rgb = np.clip(to_straight(ch), 0, 1) ** (1 / 2.2)
        p = ImageIO.save(out / f"frame_{i:04d}.png", rgb)
        files.append(str(p))
    (out / "manifest.json").write_text(json.dumps({"asset": asset, "frames": files}, indent=2), encoding="utf-8")
    return {"frames": len(files), "files": files, "out_dir": str(out)}


class RenderWorker:
    """Submit :func:`render_views_job` style work to a pool of one process."""

    def __init__(self, max_workers: int = 1, start_method: str = "spawn"):
        self.pool = mp.get_context(start_method).Pool(max_workers)

    def submit(self, job: RenderJob) -> "Any":
        return self.pool.apply_async(
            render_views_job,
            args=(job.asset, job.frames, tuple(job.resolution), job.fov_x_deg, job.out_dir),
        )

    def run(self, job: RenderJob, timeout: Optional[float] = None) -> Dict[str, Any]:
        return self.submit(job).get(timeout=timeout)

    def close(self) -> None:
        self.pool.close()
        self.pool.join()
