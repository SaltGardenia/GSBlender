"""Shared, bounded render service.

Rendering an observation is the most frequent operation an agent performs, so
it is cached instead of recomputed: the splat geometry (projection, screen
covariance, screen extents) only depends on (gaussians, camera, resolution)
and is reused by every pass / view of the same frame and across AOV requests.

The cache is keyed by `Session.state_version`, which every mutating action
bumps, so edits are never masked by a stale projection.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Dict, Tuple

import numpy as np


class RenderService:
    def __init__(self, session, max_frames: int = 3):
        self.session = session
        self.version = session.version
        self.max_frames = int(max_frames or 0)
        self._frames: "OrderedDict[Tuple, Dict[str, Any]]" = OrderedDict()
        self._observation_cache: "OrderedDict[Tuple, Any]" = OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------- helpers
    def geometry(self, g, viewmatrix, projmatrix, width: int, height: int,
                 radius_sigma: float) -> Dict[str, Any]:
        """Return the cached screen-space geometry for one frame."""
        key = (g.name, g.count, self.version, tuple(np.round(np.asarray(viewmatrix), 5).ravel().tolist()),
               tuple(np.round(np.asarray(projmatrix), 5).ravel().tolist()), width, height, radius_sigma)
        with self._lock:
            hit = self._frames.get(key)
            if hit is not None:
                self._frames.move_to_end(key)
                return hit
        from gsblender.perception.gaussian_raster import compute_screen_geometry

        geo = compute_screen_geometry(g, viewmatrix, projmatrix, width, height,
                                      radius_sigma=radius_sigma)
        with self._lock:
            self._frames[key] = geo
            while len(self._frames) > self.max_frames:
                self._frames.popitem(last=False)
        return geo

    def camera_key(self, cam) -> Tuple:
        return tuple(round(float(v), 6) for v in cam.position) + tuple(round(float(v), 6) for v in cam.target) \
            + (round(float(cam.fov_x_deg), 4), int(cam.width), int(cam.height))

    def cached_observation(self, key: Tuple):
        with self._lock:
            obs = self._observation_cache.get(key)
            if obs is not None:
                self._observation_cache.move_to_end(key)
            return obs

    def store_observation(self, key: Tuple, obs) -> None:
        with self._lock:
            self._observation_cache[key] = obs
            while len(self._observation_cache) > 8:
                self._observation_cache.popitem(last=False)

    def set_budget(self, max_frames: int) -> None:
        """Cap the number of cached frames (0 disables the cache)."""
        self.max_frames = int(max_frames)
        while len(self._frames) > self.max_frames:
            self._frames.popitem(last=False)

    def invalidate(self) -> None:
        with self._lock:
            self._frames.clear()
            self._observation_cache.clear()
        from gsblender.perception import gaussian_raster

        gaussian_raster.clear_layer_caches()


def get_service(session) -> RenderService:
    svc = getattr(session, "_render_service", None)
    if svc is None:
        svc = RenderService(session)
        session._render_service = svc
    return svc
