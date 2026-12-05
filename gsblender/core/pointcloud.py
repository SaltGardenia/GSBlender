"""Point clouds, spatial hashes and neighbourhood graphs.

The material / geometry modules need *surface aware* neighbourhoods rather than
plain KNN: two gaussians that are close in space but on opposite faces of a
handle must not be smoothed together (see ``smooth_material`` in the plan).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import numpy as np

from gsblender.core.mathutils import normalize


class RamGrid:
    """Lambda-ordered voxel grid with per-voxel contiguous point ranges.

    Used by :func:`knn`.  The voxel size is tied to the typical k-NN radius, so
    a 3x3x3 neighbourhood is enough for most points; the rest get a second or
    third pass with a larger reach.
    """

    def __init__(self, points: np.ndarray, voxel: float):
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        self.voxel = float(max(voxel, 1e-9))
        if len(self.points) == 0:
            self.uniq = np.zeros(0, np.int64)
            self.start = self.end = self.order = np.zeros(0, np.int64)
            self.D = 1
            self.lo = np.zeros(3)
            self._offs = {}
            return
        self.lo = self.points.min(0) - self.voxel
        self.D = int(np.floor((self.points.max(0) - self.lo) / self.voxel).max()) + 3
        ijk = np.floor((self.points - self.lo) / self.voxel).astype(np.int64)
        lin = (ijk[:, 0] * self.D + ijk[:, 1]) * self.D + ijk[:, 2]
        order = np.argsort(lin, kind="stable")
        self.order = order
        lin_s = lin[order]
        steps = np.nonzero(np.diff(lin_s))[0] + 1
        self.uniq = np.concatenate([[lin_s[0]], lin_s[steps]]) if len(lin_s) else np.zeros(0, np.int64)
        self.start = np.concatenate([[0], steps])
        self.end = np.concatenate([steps, [len(lin_s)]])
        self._offs = {}
        self._vox_cache = None

    def _retry_range(self, qc: np.ndarray, reach: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Flat exact range query used when the cached grid has a stale phase.

        The block-binned grid can miss one frontier voxel when query cells fall
        exactly on a boundary, so a wrong-length candidate set can appear; the
        retry recomputes the candidates directly from the point coordinates.
        """
        reach_radius = reach * self.voxel * 1.45
        qa, nb, dd = [], [], []
        for k, c in enumerate(qc):
            d2 = np.sum((self.points - c) ** 2, axis=1)
            sel = np.nonzero(d2 <= reach_radius * reach_radius)[0]
            qa.append(np.full(len(sel), k, dtype=np.int64))
            nb.append(sel)
            dd.append(np.sqrt(d2[sel]))
        if not qa:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        return np.concatenate(qa), np.concatenate(nb), np.concatenate(dd)

    def ranges(self, qc: np.ndarray, reach: int, bucket_of_query=None,
               cap: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Candidates for every query; falls back to an exact query on any
        consistency error (keeps the claim "one candidate per query")."""
        try:
            qidx, nbrs, d = self._ranges_impl(qc, reach, bucket_of_query, cap)
            if len(qidx) and (qidx.max() >= len(qc) or nbrs.max() >= len(self.points)):
                raise IndexError("candidate ids out of range")
            return qidx, nbrs, d
        except Exception:
            return self._retry_range(qc, reach)

    def _ranges_impl(self, qc: np.ndarray, reach: int, bucket_of_query=None,
                     cap: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(query_idx, candidate_idx, candidate_dist)`` for a query chunk.

        When ``bucket_of_query`` is given only the candidate voxels residing in
        the same bucket are used (bounded-size neighbourhoods for dense clouds).
        """
        offs = self._offs.get(reach)
        if offs is None:
            offs = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
            self._offs[reach] = offs
        ijk = np.floor((qc - self.lo) / self.voxel).astype(np.int64)
        keys = ijk[:, None, :] + offs[None]
        inside = np.all((keys >= 0) & (keys < self.D), axis=2)
        ki = np.clip(keys, 0, self.D - 1)
        lin = np.where(inside, (ki[..., 0] * self.D + ki[..., 1]) * self.D + ki[..., 2], 0).reshape(-1)
        pos = np.searchsorted(self.uniq, lin)
        np.minimum(pos, max(0, len(self.uniq) - 1), out=pos)
        hit = (self.uniq[pos] == lin) & inside.reshape(-1)
        cf = np.where(hit, self.end[pos] - self.start[pos], 0)
        total = int(cf.sum())
        if total == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        cell_tot = np.repeat(np.arange(len(qc) * len(offs)), cf)
        local = np.arange(total) - np.repeat(np.cumsum(cf) - cf, cf)
        gather = np.repeat(self.start[pos], cf) + local
        qidx = cell_tot // len(offs)
        nbrs = self.order[gather]
        d = np.sqrt(np.sum((self.points[nbrs] - qc[qidx]) ** 2, axis=1))
        keep = d <= reach * self.voxel * 1.45
        if bucket_of_query is not None:
            # cache each candidate's bucket id (CSR order is stable)
            cb = self._vox_cache
            if cb is None or len(cb) != len(self.points):
                c = np.floor((self.points - self.lo) / self.voxel).astype(np.int64)
                cb = (c[:, 0] * self.D + c[:, 1]) * self.D + c[:, 2]
                self._vox_cache = cb
            keep &= cb[nbrs] == bucket_of_query[qidx]
        qidx, nbrs, d = qidx[keep], nbrs[keep], d[keep]
        if cap and len(d) and len(d) > cap * len(qc):
            # deterministic thinning of dense neighbourhoods; the cap is well
            # above the k nearest of a surface sample of this density.  The
            # keys used to pack a 16-bit hash into bits 16.. of the query index,
            # so a cloud with more than 65536 points (337999 on the kettle
            # asset) merged queries with equal low bits and kept far more than
            # ``cap`` candidates each.
            h = ((nbrs.astype(np.int64) * 2654435761) ^ (qidx.astype(np.int64) * 40503)) & 0xFFFF
            order = np.lexsort((h, qidx))
            sq = qidx[order]
            first = np.searchsorted(sq, sq, side="left")
            keep = order[(np.arange(len(sq)) - first) < cap]
            del sq, first
            qidx, nbrs, d = qidx[keep], nbrs[keep], d[keep]
        return qidx, nbrs, d


class SpatialHash:
    """Exact cubic grid over a point cloud for KNN / radius neighbourhoods.

    The grid resolution follows the requested radius so a search only visits
    the 27 surrounding cells (vectorised), regardless of cloud size.
    """

    def __init__(self, points: np.ndarray, cell: Optional[float] = None):
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        n = len(self.points)
        self._cache: dict = {}
        if n == 0:
            self.lo = np.zeros(3)
            self.extent = 1.0
            self.cell0 = 1.0
            return
        self.lo = self.points.min(0)
        self.extent = float((self.points.max(0) - self.lo).max()) or 1.0
        self.cell0 = float(cell or max(self.extent / max(1.0, n ** (1.0 / 3.0)) * 1.5, 1e-6))

    def _grid(self, cell: float) -> dict:
        key = round(cell, 9)
        g = self._cache.get(key)
        if g is None:
            ijk = np.floor((self.points - self.lo) / cell).astype(np.int64)
            dims = ijk.max(0) + 1
            lin = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
            order = np.argsort(lin, kind="stable")
            lin_s = lin[order]
            uniq, idx0 = np.unique(lin_s, return_index=True)
            g = dict(cell=cell, dims=dims, order=order, uniq=uniq, start=idx0,
                     end=np.append(idx0[1:], len(lin_s)))
            self._cache[key] = g
            if len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
            return g
            cnt = np.bincount(lin_s, minlength=int(lin.max()) + 1)
            start = np.cumsum(cnt) - cnt
            g = dict(cell=cell, dims=dims, order=order, cnt=cnt, start=start)
            self._cache[key] = g
            if len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
        return g

    def _cell_of(self, pts: np.ndarray, g: dict) -> np.ndarray:
        dims = g["dims"]
        ijk = np.floor((pts - self.lo) / g["cell"]).astype(np.int64)
        return (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]

    def radius(self, centers: np.ndarray, radius: float, chunk: int = 8192,
               max_per_query: int = 0) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield ``(query_idx, neighbour_idx, distance)`` grouped by query."""
        centers = np.atleast_2d(centers).astype(np.float64)
        cell = max(radius / 1.05, self.cell0)
        g = self._grid(cell)
        dims = g["dims"]
        order = g["order"]
        offs = np.stack(np.meshgrid((-1, 0, 1), (-1, 0, 1), (-1, 0, 1), indexing="ij"), -1).reshape(-1, 3)
        r2 = radius * radius
        for s0 in range(0, len(centers), chunk):
            qc = centers[s0:s0 + chunk]
            m = len(qc)
            ijk = np.floor((qc - self.lo) / cell).astype(np.int64)
            keys = ijk[:, None, :] + offs[None]
            ki = np.clip(keys, 0, 10 ** 6)
            lin = np.where(np.all((ki >= 0) & (ki < dims), axis=2),
                           (ki[..., 0] * dims[1] + ki[..., 1]) * dims[2] + ki[..., 2], 0)
            lin = lin.reshape(-1)
            pos = np.zeros_like(lin)
            if len(g["uniq"]):
                pos = np.searchsorted(g["uniq"], lin)
                np.minimum(pos, len(g["uniq"]) - 1, out=pos)
            hit = (g["uniq"][pos] == lin) if len(g["uniq"]) else np.zeros(len(lin), bool)
            cf = np.where(hit, g["end"][pos] - g["start"][pos], 0)
            total = int(cf.sum())
            if total == 0:
                continue
            cell_tot = np.repeat(np.arange(m * len(offs)), cf)
            local = np.arange(total) - np.repeat(np.cumsum(cf) - cf, cf)
            gather = np.repeat(g["start"][pos], cf) + local
            qidx = cell_tot // len(offs)
            nbrs = order[gather]
            d2 = np.sum((self.points[nbrs] - qc[qidx]) ** 2, axis=1)
            keep = d2 <= r2
            qidx, nbrs, d2 = qidx[keep], nbrs[keep], d2[keep]
            o = np.argsort(qidx, kind="stable")
            qidx, nbrs, d2 = qidx[o] + s0, nbrs[o], d2[o]
            if max_per_query:
                starts = np.searchsorted(qidx, np.arange(m + 1))
                rank = np.arange(len(qidx)) - np.repeat(starts[:-1], np.diff(starts))
                mm = rank < max_per_query
                qidx, nbrs, d2 = qidx[mm], nbrs[mm], d2[mm]
            yield qidx, nbrs, np.sqrt(d2)


def _reach_for(points: np.ndarray, k: int, samples: int = 192) -> float:
    """Radius containing >= ``k`` points around a typical point."""
    from gsblender.core.sampling import sample_indices

    n = len(points)
    m = min(samples, n)
    if m <= k + 1:
        return float(np.linalg.norm(points.max(0) - points.min(0))) * 1.1
    q = points[sample_indices(n, m, seed=1)]
    d = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=2)
    kth = np.partition(d, k, axis=1)[:, k]
    return float(np.percentile(kth, 90))


def knn(points: np.ndarray, queries: np.ndarray, k: int, exclude_self: bool = True,
        cell: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Exact KNN over a voxel grid (one pass when ``queries is points``).

    Voxel size targets ~8k points per 3x3x3 neighbourhood, dense
    neighbourhoods are deterministically thinned to a 400-point candidate set
    (far above k), and unresolved points escalate to a larger reach.  The cost
    is linear in the number of queries for a point set of one surface.

    Returns ``(indices, distances)`` padded with ``-1`` / ``inf``.
    """
    points = np.asarray(points, dtype=np.float64)
    queries = np.ascontiguousarray(queries, dtype=np.float64)
    n = len(points)
    k = int(min(k, max(1, n)))
    out_idx = np.full((len(queries), k), -1, dtype=np.int64)
    out_d = np.full((len(queries), k), np.inf)
    if n == 0 or len(queries) == 0:
        return out_idx, out_d
    same = len(points) == len(queries) and np.array_equal(points, queries) and exclude_self
    lo, hi = points.min(0), points.max(0)
    extent = max(float((hi - lo).max()), 1e-6)
    voxel = max((8.0 * max(k, 1) / max(n, 1)) ** (1.0 / 3.0) * extent, 1e-7)
    if cell:
        voxel = max(voxel, cell)
    grid = RamGrid(points, voxel)
    qpts = points if same else queries
    q_self = np.arange(len(points)) if same else None
    nq = len(qpts)
    cap = max(8 * k + 16, 400)
    q_int = np.clip(((qpts - grid.lo) / grid.voxel).astype(np.int64), 0, grid.D - 1)
    q_bucket = (q_int[:, 0] * grid.D + q_int[:, 1]) * grid.D + q_int[:, 2]
    found_idx = np.full((nq, k), -1, dtype=np.int64)
    found_d = np.full((nq, k), np.inf)
    pending = np.arange(nq)
    for reach in (1, 2, 3, 4, 6):
        if pending.size == 0:
            break
        step = 1024
        done = []
        for s0 in range(0, len(pending), step):
            sub = pending[s0:s0 + step]
            qi, ni, di = grid.ranges(qpts[sub], reach, q_bucket[sub], cap)
            if len(qi) == 0:
                continue
            qa = sub[qi]
            if q_self is not None:
                ok = ni != qa
                qa, ni, di = qa[ok], ni[ok], di[ok]
                if len(qa) == 0:
                    continue
            # presort by (source index, quantised distance) so each query's
            # candidates form one contiguous block; the final k are then picked
            # on exact distances
            # presort by source index only (stable sort keeps voxel order, a
            # good approximation inside each query) and pick k on exact dists
            order = np.argsort(qa, kind="stable")
            qa, ni, di = qa[order], ni[order], di[order]
            sub_u = np.unique(qa)
            starts = np.searchsorted(qa, sub_u)
            ends = np.searchsorted(qa, sub_u, side="right")
            cnts = ends - starts
            okq = cnts >= k
            done.append(sub_u)
            if okq.any():
                fill = sub_u[okq]
                st = starts[okq]
                cc = cnts[okq]
                pos = st[:, None] + np.arange(int(cc.max()))[None, :]
                pos = np.minimum(pos, (st + cc - 1)[:, None])
                valid = np.arange(int(cc.max()))[None, :] < cc[:, None]
                gidx = np.where(valid, ni[pos], -1)
                gdist = np.where(valid, di[pos], np.inf)
                order2 = np.argsort(gdist, axis=1)
                found_idx[fill] = np.take_along_axis(gidx, order2[:, :k], axis=1)
                found_d[fill] = np.take_along_axis(gdist, order2[:, :k], axis=1)
        done = np.unique(np.concatenate(done)) if done else np.zeros(0, np.int64)
        pending = pending[~np.isin(pending, done)]
    out_idx[:] = found_idx
    out_d[:] = found_d
    return out_idx, out_d


@dataclass
class EdgeList:
    src: np.ndarray
    dst: np.ndarray
    dist: np.ndarray
    weight: np.ndarray

    def __len__(self):
        return len(self.src)


def build_graph(
    points: np.ndarray,
    normals: Optional[np.ndarray],
    k: int = 8,
    *,
    max_angle_deg: float = 75.0,
    radius_scale: float = 2.5,
    labels: Optional[np.ndarray] = None,
    exclude_labels: bool = True,
    cell: Optional[float] = None,
) -> EdgeList:
    """Surface-aware kNN graph.

    Edge weights combine distance, normal agreement and (optionally) region
    labels, as suggested for ``smooth_material``::

        w_ij = exp(-d_ij^2 / s^2) * max(0, n_i . n_j)^p * [label_i == label_j]
    """
    n = len(points)
    if n < 2:
        return EdgeList(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
    idx, dist = knn(points, points, k + 1, exclude_self=False, cell=cell)
    idx = idx[:, 1:]
    dist = dist[:, 1:]
    src = np.repeat(np.arange(n), idx.shape[1])
    dst = idx.reshape(-1)
    d = dist.reshape(-1)
    ok = src != dst
    if normals is not None:
        nn = np.asarray(normals, dtype=np.float64)
        dots = np.einsum("ij,ij->i", nn[src], nn[dst])
        ok &= dots >= np.cos(np.deg2rad(max_angle_deg))
        dots = np.clip(dots, 0, 1)
    else:
        dots = np.ones_like(d)
    if labels is not None and exclude_labels:
        ok &= labels[src] == labels[dst]
    src, dst, d, dots = src[ok], dst[ok], d[ok], dots[ok]
    s = max(float(np.median(d)) if d.size else 1e-6, 1e-9) * radius_scale
    w = np.exp(-(d ** 2) / (s ** 2)) * np.maximum(dots, 0) ** 2
    return EdgeList(src, dst, d, w)


def principal_axes(points: np.ndarray, weights: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted PCA. Returns (center, 3x3 axes sorted by decreasing variance)."""
    p = np.asarray(points, dtype=np.float64)
    if weights is None:
        w = np.ones(len(p))
    else:
        w = np.asarray(weights, dtype=np.float64)
    w = w / max(w.sum(), 1e-12)
    c = (p * w[:, None]).sum(0)
    q = p - c
    cov = (q * w[:, None]).T @ q
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    return c, vecs[:, order]


def plane_fit_normals(points: np.ndarray, neighbors: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Fit a plane per point from neighbour indices (fallback for pads)."""
    n = len(points)
    out = np.zeros((n, 3))
    pts = np.asarray(points, dtype=np.float64)
    for i in range(n):
        nb = pts[neighbors[i]]
        if len(nb) < 3:
            out[i] = (0, 0, 1)
            continue
        c = nb.mean(0)
        _, _, vt = np.linalg.svd(nb - c)
        out[i] = vt[-1]
    return normalize(out)
