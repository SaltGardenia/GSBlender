"""Shared render service: observation cache and per-frame escape hatches.

Only finished observations (the composed image of a frame) are cached.  The
screen-space geometry is recomputed per pass: it looks like a pure function of
(gaussians, camera, resolution), but the renderer's tile loop mutates state
while it uses it (the per-pixel owner of each splat), so reusing it across
passes is not safe.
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
        self._lock = threading.Lock()

    # ------------------------------------------------------------- helpers
    def geometry(self, g, viewmatrix, projmatrix, width: int, height: int,
                 radius_sigma: float) -> Dict[str, Any]:
        """Screen-space geometry of one frame.

        Always computed.  It is not a pure function of the scene: the renderer's
        tile loop also writes which splat owns each pixel, and a splat spanning
        a tile border is written by every tile it touches.  Only a pass that
        visits every tile can leave the correct owner behind, so a cached
        geometry handed to a later, differently tiled pass produced depth and
        id maps whose pixels belonged to whichever frame ran last.
        """
        from gsblender.perception.gaussian_raster import compute_screen_geometry

        return compute_screen_geometry(g, viewmatrix, projmatrix, width, height,
                                       radius_sigma=radius_sigma)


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
        """Kept for ``SessionConfig.frame_cache``: frames are no longer cached."""
        self.max_frames = int(max_frames)

    def invalidate(self) -> None:
        with self._lock:
            self._observation_cache.clear()
        from gsblender.perception import gaussian_raster

        gaussian_raster.clear_layer_caches()


def get_service(session) -> RenderService:
    svc = getattr(session, "_render_service", None)
    if svc is None:
        svc = RenderService(session)
        session._render_service = svc
    return svc
