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
    """Voxel grid with per-voxel contiguous point ranges.

    Used by :func:`knn`; the cell size is chosen by the caller.  Keys are
    int64 (``D**3`` passes 2**31 for a fine grid) and indices are clamped into
    the keyed range, so no cell can wrap into another.
    """

    def __init__(self, points: np.ndarray, voxel: float):
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        self.voxel = float(max(voxel, 1e-9))
        self._offs = {}
        if len(self.points) == 0:
            self.uniq = np.zeros(0, np.int64)
            self.start = self.end = self.order = np.zeros(0, np.int64)
            self.D = 1
            self.lo = np.zeros(3)
            return
        # one cell of border on every side, so a query on a point always has
        # its own cell strictly inside the keyed range
        self.lo = self.points.min(0) - self.voxel
        self.D = int(np.floor((self.points.max(0) - self.lo) / self.voxel).max()) + 3
        self._index_()

    def _index_(self) -> None:
        n = len(self.points)
        max_side = 1 << 20
        if self.D > max_side:
            # a cell requested by the caller can be finer than a 64-bit key
            # allows; keep the key space valid at the cost of a coarser cell
            self.voxel = max(float((self.points.max(0) - self.points.min(0)).max()) / (max_side - 8), self.voxel)
            self.lo = self.points.min(0) - self.voxel
            self.D = int(np.floor((self.points.max(0) - self.lo) / self.voxel).max()) + 3
        ijk = np.clip(np.floor((self.points - self.lo) / self.voxel).astype(np.int64), 0, self.D - 1)
        lin = (ijk[:, 0] * np.int64(self.D) + ijk[:, 1]) * np.int64(self.D) + ijk[:, 2]
        order = np.argsort(lin, kind="stable")
        lin_s = lin[order]
        steps = np.nonzero(np.diff(lin_s))[0] + 1
        self.order = order
        self.uniq = np.concatenate([[lin_s[0]], lin_s[steps]]) if n else np.zeros(0, np.int64)
        self.start = np.concatenate([[0], steps])
        self.end = np.concatenate([steps, [n]])

    def cell_of(self, pts: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((pts - self.lo) / self.voxel).astype(np.int64), 0, self.D - 1)

    def neighborhood(self, qc: np.ndarray, reach: int):
        """Every point of the (2r+1)^3 voxel cube around each query.

        Returns ``(starts, counts, columns, dist)``: query ``qi`` owns
        ``columns[starts[qi]:starts[qi] + counts[qi]]`` with distances
        ``dist`` (world units).  Empty cubes get a zero-length block.
        """
        offs = self._offs.get(reach)
        if offs is None:
            offs = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
            self._offs[reach] = offs
        nq = len(qc)
        noff = len(offs)
        icl = self.cell_of(qc)
        keys = np.clip(icl[:, None, :] + offs[None], 0, self.D - 1).reshape(-1, 3)
        lin = (keys[:, 0] * np.int64(self.D) + keys[:, 1]) * np.int64(self.D) + keys[:, 2]
        pos = np.searchsorted(self.uniq, lin)
        np.minimum(pos, max(len(self.uniq) - 1, 0), out=pos)
        cf = np.where(self.uniq[pos] == lin, self.end[pos] - self.start[pos], 0)
        total = int(cf.sum())
        counts = np.zeros(nq, dtype=np.int64)
        if total == 0:
            return np.zeros(nq, dtype=np.int64), counts, np.zeros(0, np.int64), np.zeros(0)
        cell_tot = np.repeat(np.arange(nq * noff), cf)
        local = np.arange(total) - np.repeat(np.cumsum(cf) - cf, cf)
        qidx = cell_tot // noff
        cols = self.order[np.repeat(self.start[pos], cf) + local]
        d = self.points[cols] - qc[qidx]
        dist2 = np.maximum((d * d).sum(axis=1), 0.0)
        # A point exactly on the face between two cells of the cube is
        # answered twice (once per cell); the two copies are at the same
        # (zero) distance, so one suffices.  Keying the de-duplication on
        # (query, point) avoids a sort and keeps the blocks per query.
        if len(qidx) > nq:
            _, first = np.unique(qidx * (len(self.points) + 1) + cols, return_index=True)
            keep = np.sort(first)
            qidx, cols, dist2 = qidx[keep], cols[keep], dist2[keep]
        counts = np.bincount(qidx, minlength=nq).astype(np.int64)
        starts = np.zeros(nq, dtype=np.int64)
        np.cumsum(counts[:-1], out=starts[1:])
        return starts, counts, cols, np.sqrt(dist2)

    def ranges(self, qc: np.ndarray, reach: int, bucket_of_query=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Flat ``(query_idx, candidate, distance)`` for every query.

        ``bucket_of_query`` is accepted for older callers; the cube is what
        bounds a neighbourhood, not a key that could collide.
        """
        starts, counts, cols, d = self.neighborhood(qc, reach)
        return np.repeat(np.arange(len(qc)), counts), cols, d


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
    """Radius containing >= ``k`` points around a typical point.

    The ``k`` neighbours are found *within the sample*, which is a random
    subset of the cloud; the k-th sample distance is therefore the k-th
    neighbour of a cloud ``n/m`` times sparser than the real one.  Radius grows
    with the cube root of volume in 3D, so it is scaled back by ``(m/n) ** (1/3)``.

    Without that correction the estimate is high by that factor: a 5040-point
    chair got a reach of 0.246 against a true k-NN radius of 0.034.  Everything
    downstream is sized from this number, and an oversized cell meant every
    query's nearest-neighbour search proved nothing (the k-th neighbour was
    always farther than the cell wall), so it fell through to a 9x9x9 cube for
    98% of points.
    """
    from gsblender.core.sampling import sample_indices

    n = len(points)
    m = min(samples, n)
    if m <= k + 1:
        return float(np.linalg.norm(points.max(0) - points.min(0))) * 1.1
    q = points[sample_indices(n, m, seed=1)]
    d = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)  # a sample point is not its own neighbour
    # the k-th true neighbour (0-based k-1); the old `partition(d, k)[:, k]`
    # took the (k+1)-th, which double-counted the self distance and made
    # every caller's radius ~2x too large
    kth = np.partition(d, k - 1, axis=1)[:, k - 1]
    return float(np.percentile(kth, 90)) * (m / n) ** (1.0 / 3.0)


def _knn_exact(points: np.ndarray, queries: np.ndarray, k: int,
               exclude_self: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Reference answer: distance to every point, sorted, in query batches."""
    n = len(points)
    if n == 0:
        return np.full((len(queries), 0), -1, np.int64), np.full((len(queries), 0), np.inf)
    k = int(min(k, n))
    idx = np.full((len(queries), k), -1, np.int64)
    dist = np.full((len(queries), k), np.inf)
    same = exclude_self and len(points) == len(queries) and np.array_equal(points, queries)
    for s0 in range(0, len(queries), 256):
        q = queries[s0:s0 + 256]
        # direct differences: the |a|^2 - 2ab + |b|^2 expansion leaves ~1e-7
        # of residue on identical coordinates, which is visible at zero
        dv = q[:, None, :] - points[None, :, :]
        d2 = np.maximum((dv * dv).sum(axis=2), 0.0)
        if same:
            d2[np.arange(len(q)), np.arange(s0, s0 + len(q))] = np.inf
        order = np.argsort(d2, axis=1)[:, :k]
        idx[s0:s0 + len(q)] = order
        dist[s0:s0 + len(q)] = np.sqrt(np.take_along_axis(d2, order, axis=1))
    return idx, dist


# points a query's own cell should hold, so the nearest-neighbour proof can
# succeed without widening to the 27-cell pass (see ``knn``)
TARGET_CELL_POINTS = 48.0


def knn(points: np.ndarray, queries: np.ndarray, k: int, exclude_self: bool = True,
        cell: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Exact KNN: the returned neighbours are the true k nearest points.

    A voxel grid proposes candidates; a proposal is **proved** when the k-th
    candidate is nearer than any point the searched cube cannot contain (the
    distance to the cube's wall).  Unproved queries widen the cube (5, 7, 9
    voxels across) and, failing that, are answered by a full scan, so the
    result is exact whatever the cloud looks like.  Dense neighbourhoods are
    never thinned -- thinning was what let a candidate hide the true
    neighbour.

    The cell is tied to the k-NN radius (``_reach_for``): a cell about the
    size of that radius keeps the 3x3x3 cube small and the wall test high
    enough to prove most queries in one pass.

    Returns ``(indices, distances)`` padded with ``-1`` / ``inf``.
    """
    points = np.asarray(points, dtype=np.float64)
    queries = np.ascontiguousarray(queries, dtype=np.float64)
    n = len(points)
    if n == 0 or len(queries) == 0:
        return np.full((len(queries), 0), -1, np.int64), np.full((len(queries), 0), np.inf)
    k = int(min(k, max(1, n)))
    if n <= 2048:
        return _knn_exact(points, queries, k, exclude_self)
    same = len(points) == len(queries) and np.array_equal(points, queries) and exclude_self
    qpts = points if same else queries
    nq = len(qpts)

    if cell:
        voxel = float(cell)
    else:
        # the cell is tied to the k-NN radius, but a cube of 27 such cells
        # holds a few dozen points per query -- on a *surface* a 0.7-radius
        # cell would hold ~5000, because the shell of a thin cloud is filled
        # by the cells above and below it.  Measure the cube and shrink the
        # cell while it holds far more than a few dozen points; the proof
        # below still handles every query a small cell cannot prove cheaply.
        voxel = _reach_for(points, k)
        q = qpts[np.linspace(0, nq - 1, min(nq, 256)).astype(np.int64)]
        # Aim the cell at the k-NN radius: a cube of 27 such cells then holds a
        # few dozen points, few enough for the proof in the own-cell pass to
        # succeed.  Each probe is a full neighbourhood pass over the sample, so
        # the density is measured once and turned into the target cell in a
        # single step (density is per volume: count scales as cell^3) instead of
        # walking the cube root down over many rounds.
        probe = RamGrid(points, voxel)
        n_cand = float(probe.neighborhood(q, 1)[1].mean())
        if n_cand > TARGET_CELL_POINTS:
            voxel *= (TARGET_CELL_POINTS / n_cand) ** (1.0 / 3.0)
            # one correction: the cloud thins out in sparse regions, and a cell
            # that is too small sends the proof to a 27-cell neighbourhood
            probe = RamGrid(points, voxel)
            n_cand = float(probe.neighborhood(q, 1)[1].mean())
            if n_cand > 2 * TARGET_CELL_POINTS:
                voxel *= (2 * TARGET_CELL_POINTS / n_cand) ** (1.0 / 3.0)
    grid = RamGrid(points, voxel)
    gi = (qpts - grid.lo) / grid.voxel
    cell_idx = grid.cell_of(qpts)
    # distance from the query to the wall of its own cell; zero on the data's
    # bounding box, where nothing lies beyond
    inb = np.all((cell_idx >= 1) & (cell_idx <= grid.D - 2), axis=1)
    room = np.where(inb, np.minimum(gi - cell_idx, cell_idx + 1 - gi).min(axis=1), 0.0) * grid.voxel

    def _pairs(fill, starts, counts, cols, dist):
        """Rows (into ``fill``), distances and candidates of every pair."""
        rows = np.repeat(np.arange(len(fill)), counts)
        pos = np.repeat(starts, counts) + (np.arange(len(rows))
                                           - np.repeat(np.cumsum(counts) - counts, counts))
        dists = dist[pos]
        cands = cols[pos]
        if same:
            # point i is its own neighbour with distance zero: drop it, so the
            # k-th lookup is over the k neighbours it would have replaced
            dists = np.where(cands == fill[rows], np.inf, dists)
        return rows, dists, cands

    def _kth(fill, starts, counts, cols, dist):
        """The k-th smallest distance of every block (inf below k)."""
        out = np.full(len(fill), np.inf)
        rows, dists, _ = _pairs(fill, starts, counts, cols, dist)
        if len(rows) == 0:
            return out
        srt = np.lexsort((dists, rows))
        rr, dd = rows[srt], dists[srt]
        rank = np.arange(len(rr)) - np.searchsorted(rr, rr, side="left")
        hit = rank == k - 1
        out[rr[hit]] = dd[hit]
        return out

    def _answer(fill, starts, counts, cols, dist):
        """Write the k nearest of each query's block into ``found_*``."""
        rows, dists, cands = _pairs(fill, starts, counts, cols, dist)
        idx = np.full((len(fill), k), -1, np.int64)
        dst = np.full((len(fill), k), np.inf)
        if len(rows):
            srt = np.lexsort((dists, rows))
            rr = rows[srt]
            rank = np.arange(len(rr)) - np.searchsorted(rr, rr, side="left")
            keep = rank < k
            idx[rr[keep], rank[keep]] = cands[srt[keep]]
            dst[rr[keep], rank[keep]] = dists[srt[keep]]
        found_idx[fill] = idx
        found_d[fill] = dst

    found_idx = np.full((nq, k), -1, dtype=np.int64)
    found_d = np.full((nq, k), np.inf)
    pending = np.arange(nq)
    for reach in (1, 2, 3, 4):
        if pending.size == 0:
            break
        # the nearest point the searched cube cannot hold
        bla = gi[pending] - (cell_idx[pending] - reach)
        bhi = (cell_idx[pending] + reach + 1) - gi[pending]
        bound = np.minimum(bla, bhi).min(axis=1) * grid.voxel
        rest = []
        for s0 in range(0, len(pending), 2048):
            sub = pending[s0:s0 + 2048]
            starts, counts, cols, dist = grid.neighborhood(qpts[sub], reach)
            kth = _kth(sub, starts, counts, cols, dist)
            ok = (counts >= k) & (kth <= bound[s0:s0 + len(sub)])
            if reach == 1:
                # own cell only: a query on the cell wall has the next cell's
                # points as near as its own, so it waits for the 27-cell pass
                ok = ok & (room[sub] > 1e-6)
            if ok.any():
                _answer(sub[ok], starts[ok], counts[ok], cols, dist)
            rest.append(sub[~ok])
        pending = np.unique(np.concatenate(rest)) if rest else np.zeros(0, np.int64)
    if len(pending):
        for s0 in range(0, len(pending), 512):
            sub = pending[s0:s0 + 512]
            idx_e, d_e = _knn_exact(points, qpts[sub], k, exclude_self)
            found_idx[sub] = idx_e
            found_d[sub] = d_e
    # ``(indices, distances)``, like ``_knn_exact`` and every caller's ``nb, nd``
    return found_idx, found_d.astype(np.float64)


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
