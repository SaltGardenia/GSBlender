"""Optional GPU backend for the heavy array work.

The toolkit is numpy-first, but a few operations dominate large scenes:

* k-nearest neighbours over 100k+ gaussians (surface graph, identity match),
* local PCA normals (one 3x3 eigendecomposition per gaussian),
* the splatting inner loop of the rasteriser.

This module puts a single, small backend in front of them:

``BACKEND_NAME``      "cupy" | "torch" | "numpy"
``as_array`` / ``to_numpy``   move data to the device and back
``has_gpu``           whether a device is available *and* the session allows it

The choice comes from ``SessionConfig.gpu`` (``True`` = use a GPU when one is
importable, ``False`` = never) plus the ``GSBLENDER_GPU`` environment variable
(``0`` forces CPU).  Nothing here is required: every caller keeps an exact
numpy path, and an exception on the device falls back to it instead of failing
the tool.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

_ENV = os.environ.get("GSBLENDER_GPU", "").strip().lower()
_ENV_OFF = _ENV in ("0", "false", "off", "cpu")
_ENV_DEVICE = _ENV not in ("", "0", "false", "off", "cpu", "1", "true", "on", "auto")
_DEVICE_PREF = _ENV if _ENV_DEVICE else None

_backend: Optional[str] = None
_xp: Optional[Any] = None            # cupy or torch (numpy-like surface for the used subset)
_torch = None


def _bootstrap_import_path() -> None:
    """Blender's own Python has no site-packages next to it; a device build
    can live in an isolated directory that this module adds on demand."""
    import sys
    from pathlib import Path

    cand = os.environ.get("GSBLENDER_GPU_LIB")
    if not cand:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        cand = str(Path(base) / "GSBlender" / "blender-py")
    if cand and Path(cand).is_dir() and cand not in sys.path:
        sys.path.append(cand)


def _init() -> None:
    global _backend, _xp, _torch
    if _backend is not None:
        return
    if _ENV_OFF:
        _backend, _xp = "numpy", None
        return
    _bootstrap_import_path()
    try:  # cupy exposes a numpy-compatible API and is the cleanest fit
        import cupy as cp  # type: ignore

        if cp.cuda.runtime.getDeviceCount() > 0:
            _backend, _xp = "cupy", cp
            return
    except Exception:
        pass
    try:  # torch (CUDA build) is the common fallback on Windows
        import torch  # type: ignore

        if torch.cuda.is_available():
            _backend, _xp, _torch = "torch", torch, torch
            return
    except Exception:
        pass
    _backend, _xp = "numpy", None


def backend_name() -> str:
    _init()
    return _backend


def has_gpu(gpu: bool = True) -> bool:
    if not gpu:
        return False
    _init()
    return _backend in ("cupy", "torch")


def _torch_device() -> str:
    if _DEVICE_PREF and _DEVICE_PREF.startswith("cuda"):
        return _DEVICE_PREF
    return "cuda"


def as_array(a, dtype=None):
    """Move a numpy array to the device (or return it unchanged on CPU)."""
    _init()
    if _xp is None:
        return np.asarray(a, dtype=dtype)
    if _backend == "cupy":
        arr = _xp.asarray(a, dtype=dtype)
        return arr
    return _torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=_torch_device())


def to_numpy(a) -> np.ndarray:
    """Bring a device array back to numpy (a numpy input passes through)."""
    if isinstance(a, np.ndarray):
        return a
    if _backend == "cupy":
        return _xp.asnumpy(a)
    if _backend == "torch" and _torch is not None:
        return a.detach().cpu().numpy()
    return np.asarray(a)


def detach(a):
    """Numpy view of a device array (a host->device sync happens here)."""
    return to_numpy(a)


# --------------------------------------------------------------- kernels
_POINT_CACHE = {}


def _device_points(points: np.ndarray):
    """Device copy of a point set, keyed by (id, nbytes, first/last sample)."""
    key = (id(points), points.nbytes, points.ctypes.data,
           float(points[0, 0]) if len(points) else 0.0,
           float(points[-1, -1]) if len(points) else 0.0)
    hit = _POINT_CACHE.get(key)
    if hit is not None:
        return hit
    if _backend == "cupy":
        arr = _xp.asarray(points)
    else:
        arr = _torch.as_tensor(points, dtype=_torch.float64, device=_torch_device())
    if len(_POINT_CACHE) > 2:
        _POINT_CACHE.clear()
    _POINT_CACHE[key] = arr
    return arr


def knn_to_device(points: np.ndarray, queries: np.ndarray, kk: int):
    """Exact KNN whose result stays on the device (small enriched outputs)."""
    if not has_gpu():
        return None
    p_np = np.asarray(points, dtype=np.float64)
    q_np = np.asarray(queries, dtype=np.float64).reshape(-1, 3)
    n_out = len(q_np)
    if n_out * kk * 8 > 3e9:          # keep the enriched arrays on the host
        return None
    if _backend == "cupy":
        p = _device_points(p_np)
        p_sq = (p * p).sum(1)
        idx = _xp.empty((n_out, kk), dtype=_xp.int64)
        dist = _xp.empty((n_out, kk), dtype=_xp.float64)
        block = max(1, int(6e7 // max(len(p), 1)))
        for s in range(0, n_out, block):
            q = _xp.asarray(q_np[s: s + block])
            d2 = _xp.maximum(p_sq[None, :] - 2.0 * q @ p.T + (q * q).sum(1)[:, None], 0.0)
            part_i = _xp.argpartition(d2, kk - 1, axis=1)[:, :kk]
            part_d = _xp.take_along_axis(d2, part_i, axis=1)
            order = _xp.argsort(part_d, axis=1)
            idx[s: s + block] = _xp.take_along_axis(part_i, order, axis=1)
            dist[s: s + block] = _xp.sqrt(_xp.take_along_axis(part_d, order, axis=1))
        return idx, dist
    dev = _torch_device()
    p = _device_points(p_np)
    p_sq = (p * p).sum(1)
    idx = _torch.empty((n_out, kk), dtype=_torch.int64, device=dev)
    dist = _torch.empty((n_out, kk), dtype=_torch.float64, device=dev)
    block = max(1, int(6e7 // max(len(p), 1)))
    for s in range(0, n_out, block):
        q = _torch.as_tensor(q_np[s: s + block], dtype=_torch.float64, device=dev)
        d2 = p_sq[None, :] - 2.0 * q @ p.T + (q * q).sum(1)[:, None]
        part_d, part_i = _torch.topk(d2, kk, dim=1, largest=False)
        idx[s: s + block] = part_i
        dist[s: s + block] = part_d.clamp(min=0.0).sqrt()
    return idx, dist


def pca_normals_dev(pos: np.ndarray, idx):
    """PCA normals for every row whose (N, k) neighbour index is on the device."""
    if not has_gpu() or idx is None:
        return None
    p_np = np.asarray(pos, dtype=np.float64)
    if _backend == "cupy":
        if isinstance(idx, np.ndarray):
            idx = _xp.asarray(idx)
        p = _xp.asarray(p_np)
        nb = p[idx]                                  # gather on the device
        q = nb - nb.mean(axis=1, keepdims=True)
        cov = _xp.einsum("mki,mkj->mij", q, q)
        _, vecs = _xp.linalg.eigh(cov)
        return vecs[:, :, 0]
    dev = _torch_device()
    if not _torch.is_tensor(idx):
        idx = _torch.as_tensor(idx, device=dev)
    p = _device_points(p_np)
    n = p.shape[0]
    out = _torch.empty((n, 3), dtype=_torch.float64, device=dev)
    # batched cuSOLVER rejects some matrices; 4096-row batches are both fast
    # and well inside the workspace limits
    step = 4096
    for s in range(0, n, step):
        nb = p[idx[s: s + step]]
        q = nb - nb.mean(dim=1, keepdim=True)
        cov = _torch.einsum("mki,mkj->mij", q, q)
        _, vecs = _torch.linalg.eigh(cov)
        out[s: s + step] = vecs[:, :, 0]
    return out


def components(n: int, src: np.ndarray, dst: np.ndarray):
    """Connected components of an undirected edge list (vectorised union-find).

    The hooking phase runs on the device with minimum-propagation; the tiny
    remaining label space is finished on the host.
    """
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    if len(src) == 0:
        return np.arange(n)
    if has_gpu():
        try:
            if _backend == "cupy":
                s = _xp.asarray(src)
                t = _xp.asarray(dst)
                lab = _xp.arange(n)
                while True:
                    old = lab
                    m = _xp.minimum(lab[s], lab[t])
                    lab = lab.copy()
                    _xp.minimum.at(lab, s, m)
                    _xp.minimum.at(lab, t, m)
                    if bool((lab == old).all()):
                        break
                # pointer jumping: each node adopts the label of its parent
                while True:
                    old = lab
                    lab = lab[lab]
                    if bool((lab == old).all()):
                        break
                return to_numpy(lab)
            dev = _torch_device()
            s = _torch.as_tensor(src, device=dev)
            t = _torch.as_tensor(dst, device=dev)
            lab = _torch.arange(n, device=dev)
            for _ in range(64):
                m = _torch.minimum(lab[s], lab[t])
                nxt = lab.scatter_reduce(0, s, m, reduce="amin", include_self=True)
                nxt = nxt.scatter_reduce(0, t, m, reduce="amin", include_self=True)
                # pointer jumping halves the remaining chain every round
                nxt = nxt[nxt]
                if bool((nxt == lab).all()):
                    return nxt.cpu().numpy()
                lab = nxt
            return lab.cpu().numpy()
        except Exception:
            pass
    parent = np.arange(n, dtype=np.int64)
    while True:
        pu = parent[src]
        pv = parent[dst]
        m = np.minimum(pu, pv)
        changed = (m < pu) | (m < pv)
        parent[src] = np.minimum(parent[src], m)
        parent[dst] = np.minimum(parent[dst], m)
        if not changed.any():
            break
    while True:
        gp = parent[parent]
        if np.array_equal(gp, parent):
            break
        parent = gp
    return parent


def torch_knn(points: np.ndarray, queries: np.ndarray, kk: int, block: int = 2048):
    """Exact KNN on the device by expanding |p - q|^2 = |p|^2 - 2 p.q + |q|^2.

    The expansion avoids the [B, N, 3] difference tensor: the device only sees
    a [B, N] distance block, B*N*8 bytes per chunk, so 100k-point queries fit a
    laptop GPU.  Returns ``(idx, dist)`` in numpy or ``None`` when there is no
    device.
    """
    if not has_gpu():
        return None
    p_np = np.asarray(points, dtype=np.float64)
    q_np = np.asarray(queries, dtype=np.float64).reshape(-1, 3)
    n_out = len(q_np)
    out_i = np.empty((n_out, kk), np.int64)
    out_d = np.empty((n_out, kk), np.float64)
    if _backend == "cupy":
        p = _xp.asarray(p_np)
        p_sq = (p * p).sum(1)
        for s in range(0, n_out, block):
            q = _xp.asarray(q_np[s: s + block])
            d2 = p_sq[None, :] - 2.0 * q @ p.T + (q * q).sum(1)[:, None]
            # the expanded form cancels to ~1e-8 near zero and can go negative:
            # clamp before the square root, never inside the ranking
            d2 = _xp.maximum(d2, 0.0)
            part_i = _xp.argpartition(d2, kk - 1, axis=1)[:, :kk]
            part_d = _xp.take_along_axis(d2, part_i, axis=1)
            order = _xp.argsort(part_d, axis=1)
            out_i[s: s + block] = _xp.asnumpy(_xp.take_along_axis(part_i, order, axis=1))
            out_d[s: s + block] = _xp.asnumpy(_xp.take_along_axis(part_d, order, axis=1))
    else:
        dev = _torch_device()
        p = _torch.as_tensor(p_np, dtype=_torch.float64, device=dev)
        p_sq = (p * p).sum(1)
        for s in range(0, n_out, block):
            q = _torch.as_tensor(q_np[s: s + block], dtype=_torch.float64, device=dev)
            d2 = p_sq[None, :] - 2.0 * q @ p.T + (q * q).sum(1)[:, None]
            part_d, part_i = _torch.topk(d2, kk, dim=1, largest=False)
            # rank on the raw (possibly slightly negative) value, clamp afterwards
            part_d = part_d.clamp(min=0.0)
            out_i[s: s + block] = part_i.cpu().numpy()
            out_d[s: s + block] = part_d.cpu().numpy()
    out_d = np.sqrt(np.maximum(out_d, 0.0))
    # exact KNN is sorted by distance; the top-k above is sorted by d^2, which
    # is monotonic but the callers expect ascending distances
    order = np.argsort(out_d, axis=1)
    return np.take_along_axis(out_i, order, axis=1), np.take_along_axis(out_d, order, axis=1)


def knn(points: np.ndarray, queries: np.ndarray, k: int, gpu: bool = True):
    """Exact k-nearest neighbours on the device; numpy/scipy when no GPU."""
    points = np.asarray(points, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64).reshape(-1, 3)
    n = len(points)
    kk = int(min(max(k, 1), max(n, 1)))
    if n == 0 or len(queries) == 0:
        return np.full((len(queries), kk), -1, np.int64), np.full((len(queries), kk), np.inf)
    if has_gpu(gpu):
        try:
            q_all = torch_knn(points, queries, kk)
            if q_all is not None:
                return q_all
        except Exception:  # device out of memory / driver issue: exact CPU path
            pass
    return _cpu_knn(points, queries, kk)


def _cpu_knn(points: np.ndarray, queries: np.ndarray, kk: int):
    try:
        from scipy.spatial import cKDTree

        dist, idx = cKDTree(points).query(queries, k=kk)
        return np.asarray(idx, np.int64).reshape(len(queries), kk), np.asarray(dist, np.float64).reshape(len(queries), kk)
    except (ImportError, TypeError):
        pass
    out_i = np.empty((len(queries), kk), np.int64)
    out_d = np.empty((len(queries), kk), np.float64)
    chunk = max(1, 2_000_000 // max(len(points), 1))
    for s in range(0, len(queries), chunk):
        q = queries[s: s + chunk]
        d = np.sqrt(((q[:, None, :] - points[None, :, :]) ** 2).sum(-1))
        order = np.argpartition(d, min(kk - 1, d.shape[1] - 1), axis=1)[:, :kk]
        dd = np.take_along_axis(d, order, axis=1)
        sort = np.argsort(dd, axis=1)
        out_i[s: s + len(q)] = np.take_along_axis(order, sort, axis=1)
        out_d[s: s + len(q)] = np.take_along_axis(dd, sort, axis=1)
    return out_i, out_d


def pca_normals_chunk(pos_block: np.ndarray, nb_block: np.ndarray):
    """Thinnest principal axis of each (k, 3) neighbourhood, on the device."""
    if has_gpu():
        try:
            if _backend == "cupy":
                nb = _xp.asarray(nb_block)
                q = nb - nb.mean(axis=1, keepdims=True)
                cov = _xp.einsum("mki,mkj->mij", q, q)
                evals, evecs = _xp.linalg.eigh(cov)
                return to_numpy(evecs[:, :, 0])
            nb = _torch.as_tensor(nb_block, dtype=_torch.float64, device=_torch_device())
            q = nb - nb.mean(dim=1, keepdim=True)
            cov = _torch.einsum("mki,mkj->mij", q, q)
            _, evecs = _torch.linalg.eigh(cov)
            return to_numpy(evecs[:, :, 0])
        except Exception:
            pass
    q = nb_block - nb_block.mean(axis=1, keepdims=True)
    cov = np.einsum("mki,mkj->mij", q, q)
    _, vecs = np.linalg.eigh(cov)
    return vecs[:, :, 0]


def splat_accumulate_tile(alpha: np.ndarray, px: np.ndarray, py: np.ndarray, colors: np.ndarray,
                          width: int, height: int):
    """Per-tile premultiplied colour + alpha for one raster tile.

    ``px``/``py`` are absolute pixel coordinates; the result covers only the
    tile's bounding rows/columns.  Returns ``(color[h, w, 3], alpha[h, w])`` in
    numpy, or ``None`` without a device.
    """
    if not has_gpu() or len(alpha) == 0:
        return None
    y0, y1 = int(py.min()), int(py.max()) + 1
    x0, x1 = int(px.min()), int(px.max()) + 1
    h, w = y1 - y0, x1 - x0
    if h * w * len(alpha) > 4e7:          # guard against absurd tiles only
        return None
    try:
        x = px - x0
        y = py - y0
        lin = y.astype(np.int64) * w + x.astype(np.int64)
        if _backend == "cupy":
            a = _xp.asarray(alpha)
            c = _xp.asarray(colors)
            colbuf = _xp.zeros((h * w, 3), dtype=_xp.float64)
            a_img = _xp.zeros(h * w, dtype=_xp.float64)
            _xp.add.at(a_img, _xp.asarray(lin), a)
            for k in range(3):
                _xp.add.at(colbuf[:, k], _xp.asarray(lin), a * c[:, k])
            return to_numpy(colbuf).reshape(h, w, 3), to_numpy(a_img).reshape(h, w)
        dev = _torch_device()
        a = _torch.as_tensor(alpha, dtype=_torch.float64, device=dev)
        c = _torch.as_tensor(colors, dtype=_torch.float64, device=dev)
        idx = _torch.as_tensor(lin, device=dev)
        a_img = _torch.zeros(h * w, dtype=_torch.float64, device=dev).index_add(0, idx, a)
        cols = [_torch.zeros(h * w, dtype=_torch.float64, device=dev).index_add(0, idx, a * c[:, k])
                for k in range(3)]
        col_t = _torch.stack(cols, dim=1)
        return to_numpy(col_t).reshape(h, w, 3), to_numpy(a_img).reshape(h, w)
    except Exception:
        return None


def splat_accumulate(alpha: np.ndarray, src: np.ndarray, px: np.ndarray, py: np.ndarray,
                     col: np.ndarray, width: int, height: int, gpu: bool = True):
    """Premultiplied colour + alpha accumulation (`np.add.at`) on the device.

    Returns ``(colbuf, alpha_img, counts)`` in numpy.  The scattered adds are
    the inner loop of the rasteriser; on the device they are one fused call per
    splat chunk instead of a Python-level ``np.add.at``.
    """
    n = len(alpha)
    if not has_gpu(gpu):
        return None
    try:
        if _backend == "cupy":
            a = _xp.asarray(alpha)
            s = _xp.asarray(src)
            i = py * width + px
            lin = i.astype(_xp.int64)
            colbuf = _xp.zeros(width * height * 3, dtype=_xp.float64)
            a_img = _xp.zeros(width * height, dtype=_xp.float64)
            cnt = _xp.zeros(n, dtype=_xp.int64)
            _xp.add.at(cnt, s, 1)
            _xp.add.at(a_img, lin, a)
            for c in range(3):
                _xp.add.at(colbuf, lin * 3 + c, a * _xp.asarray(col)[s, c])
            return (to_numpy(colbuf).reshape(height, width, 3), to_numpy(a_img).reshape(height, width),
                    to_numpy(cnt))
        a = _torch.as_tensor(alpha, dtype=_torch.float64, device=_torch_device())
        s = _torch.as_tensor(src, dtype=_torch.int64, device=_torch_device())
        lin = (_torch.as_tensor(py, dtype=_torch.int64, device=_torch_device()) * width
               + _torch.as_tensor(px, dtype=_torch.int64, device=_torch_device()))
        col_t = _torch.as_tensor(col, dtype=_torch.float64, device=_torch_device())
        colbuf = _torch.zeros(width * height * 3, dtype=_torch.float64, device=_torch_device())
        a_img = _torch.zeros(width * height, dtype=_torch.float64, device=_torch_device())
        cnt = _torch.zeros(n, dtype=_torch.int64, device=_torch_device())
        cnt.index_add_(0, s, _torch.ones_like(s))
        a_img.index_add_(0, lin, a)
        for c in range(3):
            colbuf.index_add_(0, lin * 3 + c, a * col_t[s, c])
        return (to_numpy(colbuf).reshape(height, width, 3), to_numpy(a_img).reshape(height, width),
                to_numpy(cnt))
    except Exception:
        return None


def describe() -> dict:
    _init()
    out = {"backend": _backend, "available": _backend != "numpy"}
    if _backend == "cupy":
        try:
            out["device"] = _xp.cuda.runtime.getDeviceProperties(0)["name"].decode()
            free, total = _xp.cuda.runtime.memGetInfo()
            out["memory_mb"] = [round(free / 2**20), round(total / 2**20)]
        except Exception:
            pass
    elif _backend == "torch" and _torch is not None:
        out["device"] = _torch.cuda.get_device_name(0)
        free, total = _torch.cuda.mem_get_info()
        out["memory_mb"] = [round(free / 2**20), round(total / 2**20)]
    return out
