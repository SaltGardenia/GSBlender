"""Deterministic subsampling helpers."""

from __future__ import annotations

import numpy as np


def sample_indices(n: int, k: int, seed: int = 0, weights=None) -> np.ndarray:
    """Evenly spread (optional importance) indices without replacement."""
    n = int(n)
    k = int(min(max(k, 0), n))
    if k >= n:
        return np.arange(n)
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if weights is None:
        return np.sort(rng.choice(n, k, replace=False))
    w = np.asarray(weights, dtype=np.float64)
    w = np.clip(w, 0, None) + 1e-12
    p = w / w.sum()
    return np.sort(rng.choice(n, k, replace=False, p=p))


def surface_sample(points: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Grid-based thinning that keeps spatial coverage (voxel down-sample index)."""
    p = np.asarray(points, dtype=np.float64)
    n = len(p)
    if k >= n or n == 0:
        return np.arange(n)
    lo, hi = p.min(0), p.max(0)
    extent = float((hi - lo).max())
    voxel = extent / max(1.0, k ** (1.0 / 3.0))
    key = np.floor((p - lo) / max(voxel, 1e-9)).astype(np.int64)
    lin = (key[:, 0] * 100003 + key[:, 1]) * 100003 + key[:, 2]
    _, idx = np.unique(lin, return_index=True)
    if len(idx) > k:
        idx = np.sort(idx)[sample_indices(len(idx), k, seed)]
    return np.sort(idx)
