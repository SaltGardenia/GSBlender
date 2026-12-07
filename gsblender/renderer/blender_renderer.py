"""Renderer backends (PR-01 ... PR-09).

:class:`RasterRenderer` is always available: it splats the gaussians itself,
honours the material parameters and the environment lighting, and produces
every AOV the physical pipeline needs.

:class:`BlenderRenderer` drives a Blender session (native importer + Cycles /
EEVEE).  It is used when ``SessionConfig.renderer == "blender"`` and a Blender
connection is configured; its outputs are read back through Render Result or
the AOV outputs of the imported material.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from gsblender.perception.camera import Camera
from gsblender.perception.render_aov import Observation, PerceptionRenderer


class BaseRenderer:
    name = "base"

    def __init__(self, session):
        self.session = session

    def render(self, camera: Camera, object_id: Optional[str] = None, channels=None, **kw) -> Observation:  # pragma: no cover
        raise NotImplementedError

    def set_quality(self, level: str) -> Dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def set_samples(self, samples: int) -> Dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def statistics(self) -> Dict[str, Any]:  # pragma: no cover
        raise NotImplementedError


class RasterRenderer(BaseRenderer):
    """Numpy splat renderer with physical shading (see renderer.pipeline)."""

    name = "raster"

    def __init__(self, session):
        super().__init__(session)
        self.perception = PerceptionRenderer(session)
        self.quality = "medium"
        self.samples = 1
        self.last_stats: Dict[str, Any] = {}
        #: physical shading is applied when this is on (render_current_scene,
        #: PR-01..PR-06); data-space passes use ``shading="view"``.
        self.shading = "physical"

    def render(self, camera, object_id=None, channels=None, shading: Optional[str] = None, **kw) -> Observation:
        if shading is None:
            shading = self.shading
        if shading == "view":
            channels = channels or ("rgb", "depth", "normal", "alpha", "gaussian_id")
            obs = self.perception.render(camera, object_id, channels=channels, save=kw.pop("save", False), **kw)
            self.last_stats = obs.stats
            return obs
        from gsblender.renderer.pipeline import render_physical

        obs = render_physical(self.session, camera, object_id, channels=channels, **kw)
        self.last_stats = obs.stats
        return obs

    def set_quality(self, level: str) -> Dict[str, Any]:
        """PR-07: ``draft`` / ``medium`` / ``high`` -- gaussian density and splat size."""
        from gsblender.renderer.pipeline import QUALITY_LEVELS

        name = str(level).lower()
        if name not in QUALITY_LEVELS:
            from gsblender.core.results import GSBlenderError

            raise GSBlenderError(f"unknown quality {level!r}; choose from {sorted(QUALITY_LEVELS)}",
                                 code="bad_argument")
        self.quality = name
        return {"renderer": self.name, "quality": name, "density": QUALITY_LEVELS[name]}

    def set_samples(self, samples: int) -> Dict[str, Any]:
        """PR-08: environment sampling directions per shaded pixel (used by ``render_physical``)."""
        n = int(samples)
        if n < 1:
            from gsblender.core.results import GSBlenderError

            raise GSBlenderError(f"samples must be >= 1, got {samples}", code="bad_argument")
        self.samples = n
        return {"renderer": self.name, "samples": self.samples}

    def statistics(self) -> Dict[str, Any]:
        from gsblender.renderer.pipeline import QUALITY_LEVELS

        return {"renderer": self.name, "quality": self.quality,
                "density": QUALITY_LEVELS.get(self.quality, 1.0), "samples": self.samples,
                "last_render": self.last_stats}


class BlenderRenderer(BaseRenderer):
    """Blender-backed renderer (Cycles / EEVEE) for the physical evaluation path."""

    name = "blender"

    def __init__(self, session):
        super().__init__(session)
        self.bridge = session.config.blender_connection
        self.samples = 64

    def render(self, camera, object_id=None, channels=None, **kw) -> Observation:
        if self.bridge is None:
            raise RuntimeError("BlenderRenderer requires SessionConfig.blender_connection")
        return self.bridge.render_gaussian(self.session.get(object_id), camera,
                                           channels=channels or ("rgb",), samples=self.samples, **kw)

    def set_samples(self, samples: int) -> Dict[str, Any]:
        self.samples = int(samples)
        return {"renderer": self.name, "samples": self.samples}

    def set_quality(self, level: str) -> Dict[str, Any]:
        mapping = {"draft": 16, "medium": 64, "high": 256}
        self.samples = mapping.get(level, self.samples)
        return {"renderer": self.name, "quality": level, "samples": self.samples}

    def statistics(self) -> Dict[str, Any]:
        return {"renderer": self.name, "samples": self.samples}
