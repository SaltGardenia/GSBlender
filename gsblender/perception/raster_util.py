"""Helpers to consume the rasterizer's premultiplied output.

:func:`~gsblender.perception.gaussian_raster.rasterize` returns *premultiplied*
linear colour (``sum(a_i * c_i)``) plus the union alpha, which makes tiles and
passes independent.  These helpers convert that into the straight, background
composited images the rest of the toolkit (and the agent) expects.
"""

from __future__ import annotations

import numpy as np


def to_straight(channel, bg=(0.0, 0.0, 0.0), min_alpha: float = 1e-6) -> np.ndarray:
    """Premultiplied + alpha -> composited straight colour (shape HxWx3)."""
    a = np.clip(np.asarray(channel.alpha, dtype=np.float64), 0.0, 1.0)
    prem = np.asarray(channel.color, dtype=np.float64)
    bg_arr = np.asarray(bg, dtype=np.float64).reshape(1, 1, -1)
    if prem.ndim == 3:
        straight = np.where(a[..., None] > min_alpha, prem / np.maximum(a[..., None], min_alpha), 0.0)
        return straight + (1.0 - a[..., None]) * bg_arr
    straight = np.where(a > min_alpha, prem / np.maximum(a, min_alpha), 0.0)
    return straight + (1.0 - a) * bg_arr[..., 0]


def to_scalar(channel, default: float = 0.0) -> np.ndarray:
    """Premultiplied scalar channel -> un-premultiplied scalar map (HxW)."""
    a = np.clip(np.asarray(channel.alpha, dtype=np.float64), 0.0, 1.0)
    prem = np.asarray(channel.color, dtype=np.float64)
    if prem.ndim == 3:
        prem = prem[..., 0]
    out = np.where(a > 1e-6, prem / np.maximum(a, 1e-6), default)
    return out
