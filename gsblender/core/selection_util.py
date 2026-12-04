"""Gaussian selection helpers shared by several modules."""

from __future__ import annotations

import numpy as np


def boundary_band(g, mask: np.ndarray, erode: int = 1, k: int = 8) -> np.ndarray:
    """Gaussians of ``mask`` within ``erode`` graph hops of a non-member.

    Used by ``preserve_boundary`` (ME-22) and the geometry/material validation
    checks: those gaussians are frozen so edits do not bleed across a seam.
    """
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return np.zeros_like(mask)
    from gsblender.core.pointcloud import knn

    member = np.zeros(g.count, dtype=bool)
    member[idx] = True
    nb, _ = knn(g.position, g.position[idx], k)
    touches_outside = np.any((nb >= 0) & ~member[np.maximum(nb, 0)], axis=1)
    band = idx[touches_outside]
    for _ in range(max(0, int(erode) - 1)):
        nb2, _ = knn(g.position, g.position[band], k)
        band = np.unique(np.concatenate([band, nb2[nb2 >= 0]]))
        band = band[member[band]]
    out = np.zeros(g.count, dtype=bool)
    out[band] = True
    return out
