"""Inference worker interface for material priors / segmentation models.

The toolkit never imports model code into the session process: heavy models
(DiffusionRenderer, SAM/SAM2, VLMs) run behind :class:`InferenceBackend`.
Provide an implementation and the material-reconstruction and semantic
selection tools can call it; without one those tools fail with a structured
error instead of guessing.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol


class SegmentationBackend(Protocol):
    """2D segmenter used by GS-13 / GS-14 / GS-15."""

    def segment(self, image_rgb, prompt, camera=None):  # -> bool mask HxW
        ...

    def match(self, image_rgb, reference, camera=None):  # -> bool mask HxW
        ...


class MaterialPriorBackend(Protocol):
    """Material prior used by ME-31 (e.g. a DiffusionRenderer adapter)."""

    def predict(self, views: Dict[str, Any], indices) -> Dict[str, Any]:
        """Return {'albedo': (N,3), 'roughness': (N,), 'metallic': (N,), 'confidence': (N,)}."""
        ...


def run_in_worker(fn, *args, timeout: Optional[float] = None, **kwargs):
    """Run ``fn`` in a subprocess; useful for GPU models (one job at a time)."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        return pool.apply_async(fn, args, kwargs).get(timeout=timeout)
