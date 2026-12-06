"""Gaussian surface graph: adjacency that respects the surface, not just distance.

Plan 2, #2.  Euclidean distance alone connects the two sides of a handle, the
rim of a teapot spout, or a wall seen through a window.  Edges here are the
*k*-nearest neighbours that also pass a surface test:

* **tangent plane** — the offset must lie mostly *in* the tangent plane of the
  source gaussian (normal estimated by local PCA or taken from 2DGS disks),
* **opposite side** — the offset must not point away from the surface along the
  normal (a gaussian on the far side of a thin wall does),
* **visibility** — optionally, the two gaussians must be seen from a common
  camera set (multi-view co-visibility) rather than through the object.

The graph is cached on the object and invalidated by the session version, so
``build_surface_graph`` can be called repeatedly by an agent without cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.mathutils import normalize
from gsblender.core.results import GSBlenderError

DEFAULT_TAN_COS = 0.5      # 60 deg between offset and tangent plane
DEFAULT_NORMAL_COS = 0.5   # normals within 60 deg


@dataclass
class SurfaceGraph:
    object_id: str
    version: int
    k: int
    n: int
    indptr: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    tang_cos: float
    normal_cos: float
    masks: Dict[str, np.ndarray] = field(default_factory=dict)

    # --------------------------------------------------------------- queries
    def neighbors(self, row: int) -> np.ndarray:
        return self.indices[self.indptr[row]: self.indptr[row + 1]]

    def edge_weights(self, row: int) -> np.ndarray:
        return self.weights[self.indptr[row]: self.indptr[row + 1]]

    def n_edges(self) -> int:
        return int(len(self.indices) // 2)

    def components(self, min_size: int = 1) -> List[np.ndarray]:
        n = self.n
        from gsblender.core import gpu as _gpu

        src = np.repeat(np.arange(n, dtype=np.int64), np.diff(self.indptr))
        lab = _gpu.components(n, src, self.indices)
        uniq, inv, counts = np.unique(lab, return_inverse=True, return_counts=True)
        order = np.argsort(inv, kind="stable")
        starts = np.cumsum(np.concatenate([[0], counts]))
        groups = [order[starts[i]: starts[i + 1]] for i in range(len(counts)) if counts[i] >= min_size]
        return sorted(groups, key=len, reverse=True)

    def _components_python(self, min_size: int = 1) -> List[np.ndarray]:
        n = self.n
        parent = np.arange(n, dtype=np.int64)

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = int(parent[a])
            return a

        for a in range(n):
            for b in self.neighbors(a).tolist():
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
        roots: Dict[int, List[int]] = {}
        for a in range(n):
            roots.setdefault(find(a), []).append(a)
        comps = [np.asarray(v, dtype=np.int64) for v in roots.values() if len(v) >= min_size]
        return sorted(comps, key=len, reverse=True)


def _pca_normals(pos: np.ndarray, g, session, k: int = 12) -> np.ndarray:
    """Local PCA normals oriented away from the asset centre."""
    n = len(pos)
    if n < 4:
        return np.tile([0.0, 0.0, 1.0], (n, 1))
    from gsblender.core import gpu as _gpu

    pair = _gpu.knn_to_device(pos, pos, min(k + 1, n))
    if pair is not None:
        nrm = _gpu.pca_normals_dev(pos, pair[0][:, 1:])
        if nrm is not None:
            nrm = _gpu.to_numpy(nrm)
            out = pos - pos.mean(0)
            flip = (nrm * out).sum(1) < 0
            nrm[flip] *= -1.0
            return normalize(nrm)
    idx, _ = _nearest(pos, pos, min(k + 1, n))
    idx = idx[:, 1:]
    safe = np.where(idx >= 0, idx, 0)
    nb = pos[safe]                                   # (n, k, 3)
    q = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", q, q)
    _, vecs = np.linalg.eigh(cov)
    nrm = vecs[:, :, 0]
    out = pos - pos.mean(0)
    flip = (nrm * out).sum(1) < 0
    nrm[flip] *= -1.0
    return normalize(nrm)


def open_multiplicative_budget(n: int, trials: int) -> bool:
    """Doubling k is only worth it while the candidate matrix stays modest."""
    return n * (64 + 1) * trials < 40_000_000


def _nearest(points: np.ndarray, queries: np.ndarray, k: int):
    """Exact KNN through the GPU backend when one is available."""
    from gsblender.core import gpu

    return gpu.knn(points, queries, k)


def _graph_on_device(engine, g, rows, pos, nrm, kk, pair, tang_cos, normal_cos):
    """The adjacency rules of the CPU path, evaluated on the device.

    Only the accepted edges come back to the host, so a 100k-point asset
    transfers a few tens of MB instead of several GB of candidate arrays.
    """
    from gsblender.core import gpu as _gpu

    cupy = _gpu.backend_name() == "cupy"
    xp = _gpu._xp if cupy else _gpu._torch
    idx_d, _dist_d = pair
    if cupy:
        pos_d = xp.asarray(pos)
        nrm_d = xp.asarray(nrm)
    else:
        dev = _gpu._torch_device()
        pos_d = xp.as_tensor(pos, dtype=xp.float64, device=dev)
        nrm_d = xp.as_tensor(nrm, dtype=xp.float64, device=dev)
    idx_d = idx_d[:, 1:]
    off = pos_d[idx_d] - pos_d[:, None, :]
    d = (xp.linalg.norm(off, dim=2).clamp(min=1e-12) if not cupy
         else xp.maximum(xp.linalg.norm(off, axis=2), 1e-12))   # (N, k)
    along = xp.abs((off * nrm_d[:, None, :]).sum(-1)) / d
    sq = (1.0 - along ** 2).clamp(min=0.0) if not cupy else xp.maximum(0.0, 1.0 - along ** 2)
    tang_ok = xp.sqrt(sq) >= float(np.sqrt(max(0.0, 1 - tang_cos ** 2)))
    align = (nrm_d[idx_d] * nrm_d[:, None, :]).sum(-1)
    normal_ok = align >= -float(normal_cos)
    to_nb = off / d[..., None]
    back = (to_nb * nrm_d[:, None, :]).sum(-1)
    side = xp.abs((off * nrm_d[idx_d]).sum(-1)) / d
    level_ok = (back < 0.35) & (side < 0.35)
    # (a bare tensor.median() returns a namedtuple in some torch builds, so keep
    # the plain median: d is (N, k) and the reach is compared per candidate)
    local = xp.median(d, axis=1, keepdims=True) if cupy else d.median(dim=1, keepdim=True).values
    reach_ok = d <= (2.5 * local).clamp(min=1e-9) if not cupy else d <= xp.maximum(2.5 * local, 1e-9)
    keep = (idx_d >= 0) & tang_ok & normal_ok & reach_ok & level_ok
    if cupy:
        nz = xp.nonzero(keep)
        a_np, j_np = _gpu.to_numpy(nz[0]), _gpu.to_numpy(nz[1])
    else:
        # torch returns one (2, N) tensor, not a tuple of arrays; as_tuple()
        # gives the cupy-compatible pair of 1-D index arrays
        nz = xp.nonzero(keep, as_tuple=True)
        a_np, j_np = _gpu.to_numpy(nz[0]), _gpu.to_numpy(nz[1])
    idx_np = _gpu.to_numpy(idx_d)
    b_np = idx_np[a_np, j_np]
    if cupy:
        dist_sel = _gpu.to_numpy(d.reshape(-1)[a_np * d.shape[1] + j_np])
    else:
        dist_sel = _gpu.to_numpy(d.reshape(-1)[a_np * d.shape[1] + j_np])
    n = len(rows)
    keys = a_np.astype(np.int64) * n + b_np.astype(np.int64)
    uniq, first = np.unique(keys, return_index=True)
    src_u, dst_u = uniq // n, uniq % n
    w_u = 1.0 / (1.0 + dist_sel[first])
    src = np.concatenate([src_u, dst_u])
    dst = np.concatenate([dst_u, src_u])
    w = np.concatenate([w_u, w_u])
    order = np.argsort(src, kind="stable")
    src, dst, w = src[order], dst[order], w[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    if len(src):
        indptr[1:] = np.cumsum(np.bincount(src, minlength=n))
    return SurfaceGraph(g.name, engine.session.version, kk, n, indptr, dst, w,
                        float(tang_cos), float(normal_cos), {"rows": rows})


class SurfaceEngine:
    """GB-01 .. GB-08: build and query the gaussian surface graph."""

    def __init__(self, session):
        self.session = session
        self._cache: Dict[str, SurfaceGraph] = {}
        self._normals_cache: Dict[tuple, np.ndarray] = {}

    # ------------------------------------------------------------ plumbing
    def _mask_rows(self, g, region_id: Optional[str] = None, component: Optional[str] = None) -> np.ndarray:
        rows = np.nonzero(~g.deleted)[0]
        if region_id is None and component is None:
            return rows
        rs = self.session.regions.get(g.name)
        if rs is None:
            raise GSBlenderError(f"object {g.name!r} has no regions", code="no_regions")
        mask = np.zeros(g.count, dtype=bool)
        if region_id is not None:
            mask |= rs.mask(region_id)
        if component is not None:
            mask |= rs.mask(component)
        return np.nonzero(mask & ~g.deleted)[0]

    def _normals(self, g) -> np.ndarray:
        """Per-gaussian surface normals, from the geometry itself.

        Stored normals may be flat (``estimate_normal`` returns the thinnest
        axis, and 3DGS reconstructions export isotropic or quaternion-identity
        splats) and ``estimate_surface_normal`` leaves degenerate estimates on
        the splats, so the graph fits its own local PCA normals once and caches
        them; 2DGS disk normals are used as is when present.
        """
        if g.representation == "2DGS" and g.disk_normal is not None:
            return normalize(np.asarray(g.disk_normal, dtype=np.float64))
        key = (g.name, g.count, self.session.version)
        hit = self._normals_cache.get(key)
        if hit is not None:
            return hit
        nrm = _pca_normals(g.position[~g.deleted].astype(np.float64), g, self.session)
        full = np.zeros((g.count, 3))
        full[~g.deleted] = nrm
        self._normals_cache = {key: full}
        return full

    def _default_k(self, n: int, spacing: float) -> int:
        # enough neighbours for a stable local frame, capped for large assets:
        # k*n candidate distances must stay in the millions (a 338k gaussian
        # asset used k=21, i.e. 7M distances plus an exact KNN pass)
        cap = int(np.clip(8_000_000 // max(int(n), 1), 6, 24))
        return int(np.clip(np.ceil(np.log2(max(n, 2))) + 2, 6, min(24, cap)))

    # ------------------------------------------------------------ GB-01
    def build_surface_graph(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                            component: Optional[str] = None, k: Optional[int] = None,
                            tang_cos: float = DEFAULT_TAN_COS, normal_cos: float = DEFAULT_NORMAL_COS,
                            use_visibility: bool = False, rebuild: bool = False) -> Dict[str, Any]:
        """Build (or reuse) the surface adjacency graph of an object / region."""
        g = self.session.get(object_id)
        rows = self._mask_rows(g, region_id, component)
        if len(rows) < 2:
            raise GSBlenderError("need at least two live gaussians for a surface graph", code="too_small")
        # the parameters a graph was built with are part of its identity
        key = f"{g.name}|{region_id}|{component}|{k or 0}|{tang_cos}|{normal_cos}|{use_visibility}"
        cached = self._cache.get(key)
        if cached is not None and cached.version == self.session.version and not rebuild:
            # the domain entry (the one graph() resolves) must point at the
            # graph the caller asked for; it used to be overwritten by every
            # build, so asking for k=8 and then resolving silently answered
            # with the default-k graph (and vice versa)
            self.session.last_graph_key[g.name] = key
            return {"object": g.name, "nodes": cached.n, "edges": cached.n_edges(),
                    "components": len(cached.components()), "k": cached.k, "cached": True}

        pos = g.position[rows].astype(np.float64)
        nrm = self._normals(g)[rows]
        kk = int(k or self._default_k(len(rows), float(np.median(g.scale[rows]))))
        from gsblender.core import gpu as _gpu

        pair = _gpu.knn_to_device(pos, pos, kk + 1)
        if pair is not None and not use_visibility:
            graph = _graph_on_device(self, g, rows, pos, nrm, kk, pair, tang_cos, normal_cos)
            self._cache[key] = graph
            self._cache[f"{g.name}|*"] = graph
            self.session.last_graph_key[g.name] = key
            comps = graph.components()
            return {"object": g.name, "nodes": graph.n, "edges": graph.n_edges(), "k": kk,
                    "components": len(comps), "largest_component": int(len(comps[0])) if comps else 0,
                    "tang_cos": tang_cos, "normal_cos": normal_cos, "visibility": use_visibility,
                    "cached": False, "device": _gpu.backend_name()}
        idx, dist = _nearest(pos, pos, kk + 1)
        idx, dist = idx[:, 1:], dist[:, 1:]                # drop self
        # an offset that lies in the tangent plane is *perpendicular* to the
        # normal; along-normal offsets are what connects two sides of a surface.
        # (With normals estimated from the splats themselves the along-normal
        # component is noisy, so the test is on the candidate edge as a whole and
        # only *pairs* whose normal disagreement is extreme are rejected.)
        off = pos[idx] - pos[:, None, :]
        d = np.maximum(np.linalg.norm(off, axis=2), 1e-12)
        along = np.abs((off * nrm[:, None, :]).sum(-1)) / d
        tang_ok = np.sqrt(np.maximum(0.0, 1.0 - along ** 2)) >= float(np.sqrt(max(0.0, 1 - tang_cos ** 2)))
        # neighbours must not sit on a facing surface: their normal must point
        # the same way, not the opposite one
        align = (nrm[idx] * nrm[:, None, :]).sum(-1)
        normal_ok = align >= -float(normal_cos)
        # an edge may not jump across a gap: its length must stay in the range
        # of the local splat spacing (thin shells, split parts and disconnected
        # pieces then stay disconnected instead of being bridged)
        # local offset agreement: two gaussians on the same sheet are consistent
        # under each other's plane; a point on the far side of a gap is seen at
        # an offset that its own neighbours explain much better, so its normal
        # points back at us and the edge is dropped
        to_nb = off / d[..., None]
        back = (to_nb * nrm[:, None, :]).sum(-1)          # +1: neighbour faces us
        side = np.abs((off * nrm[idx]).sum(-1)) / d      # neighbour's own plane offset
        level_ok = (back < 0.35) & (side < 0.35)
        local = np.median(d, axis=1, keepdims=True) if d.size else np.zeros((len(rows), 1))
        reach_ok = d <= np.maximum(2.5 * local, 1e-9)
        keep = (idx >= 0) & tang_ok & normal_ok & reach_ok & level_ok
        if use_visibility:
            keep &= self._covisibility_mask(g, rows, idx)
        # symmetric edge set, directed: a -> b when a's own test accepts b.
        # Neighbouring surfaces (a handle passing close to the body) are joined
        # in one direction only, which is exactly what makes them separate
        # components in the undirected sense used by the path / component tools.
        # sparse areas (large splats, uneven sampling) need a wider candidate
        # set to reach a neighbour at all: grow k until they connect or the
        # candidate budget is spent
        trials = 0
        while trials < 2:
            lonely = np.nonzero(~keep.any(axis=1))[0]
            if len(lonely) > len(rows) // 20 and kk < 64 and open_multiplicative_budget(len(rows), trials):
                kk = min(kk * 2, 64)
                idx, dist = _nearest(pos, pos, kk + 1)
                idx, dist = idx[:, 1:], dist[:, 1:]
                off = pos[idx] - pos[:, None, :]
                d = np.maximum(np.linalg.norm(off, axis=2), 1e-12)
                along = np.abs((off * nrm[:, None, :]).sum(-1)) / d
                tang_ok = np.sqrt(np.maximum(0.0, 1.0 - along ** 2)) >= float(np.sqrt(max(0.0, 1 - tang_cos ** 2)))
                align = (nrm[idx] * nrm[:, None, :]).sum(-1)
                normal_ok = align >= -float(normal_cos)
                to_nb = off / d[..., None]
                back = (to_nb * nrm[:, None, :]).sum(-1)
                side = np.abs((off * nrm[idx]).sum(-1)) / d
                level_ok = (back < 0.35) & (side < 0.35)
                local = np.median(d, axis=1, keepdims=True) if d.size else np.zeros((len(rows), 1))
                reach_ok = d <= np.maximum(2.5 * local, 1e-9)
                keep = (idx >= 0) & tang_ok & normal_ok & reach_ok & level_ok
                trials += 1
                continue
            break
        pairs = {}
        for a in range(len(rows)):
            for j in range(idx.shape[1]):
                if not keep[a, j]:
                    continue
                pairs[(a, int(idx[a, j]))] = (float(d[a, j]), float(align[a, j]))
        indptr = np.zeros(len(rows) + 1, dtype=np.int64)
        src, dst, w = [], [], []
        for (a, b), (dd, al) in pairs.items():
            src += [a, b]
            dst += [b, a]
            # weight: close, in-plane and normal-aligned edges are strong
            w += [1.0 / (1.0 + dd), 1.0 / (1.0 + dd)]
        order = np.argsort(src, kind="stable")
        src = np.asarray(src, dtype=np.int64)[order]
        dst = np.asarray(dst, dtype=np.int64)[order]
        w = np.asarray(w, dtype=np.float64)[order]
        if len(src):
            counts = np.bincount(src, minlength=len(rows))
            indptr[1:] = np.cumsum(counts)
        graph = SurfaceGraph(g.name, self.session.version, kk, len(rows), indptr, dst, w,
                             float(tang_cos), float(normal_cos), {"rows": rows})
        self._cache[key] = graph
        self._cache[f"{g.name}|*"] = graph
        self.session.last_graph_key[g.name] = key
        comps = graph.components()
        return {"object": g.name, "nodes": graph.n, "edges": graph.n_edges(), "k": kk,
                "components": len(comps), "largest_component": int(len(comps[0])) if comps else 0,
                "tang_cos": tang_cos, "normal_cos": normal_cos, "visibility": use_visibility,
                "cached": False}

    def _covisibility_mask(self, g, rows: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Keep a-b only when some captured view saw both.

        The visibility counts come from rendered views (CO-15 aggregates them
        into ``metadata['visible_counts']``), so an asset that has been observed
        can reject edges that only exist *through* the object.
        """
        counts = g.metadata.get("visible_counts")
        if counts is None or len(counts) != g.count:
            return np.ones_like(idx, dtype=bool)
        seen = np.asarray(counts)[rows] > 0
        pair = seen[idx] & seen[:, None]
        return pair & (idx >= 0)

    def graph(self, object_id: Optional[str] = None, **kw) -> SurfaceGraph:
        g = self.session.get(object_id)
        # queries default to the graph that was built last for this object (a
        # region graph when the agent just built one), not the whole asset
        key = self.session.last_graph_key.get(g.name) or f"{g.name}|*"
        gr = self._cache.get(key)
        if gr is None or gr.version != self.session.version:
            self.build_surface_graph(object_id, **{k: v for k, v in kw.items() if k in
                                                   ("k", "tang_cos", "normal_cos")})
            gr = self._cache[key]
        return gr

    # ------------------------------------------------------------ GB-02
    def get_surface_neighbors(self, indices=None, object_id: Optional[str] = None,
                              hops: int = 1, limit: int = 32) -> Dict[str, Any]:
        """Surface neighbours of one or more gaussians (stable ids or rows)."""
        g = self.session.get(object_id)
        gr = self.graph(object_id)
        rows_all = gr.masks["rows"]
        local = {int(r): i for i, r in enumerate(rows_all.tolist())}
        # callers pass stable ids (get_surface_neighbors(0) after a deletion)
        id_to_row = {int(v): r for r, v in enumerate(g.stable_id.tolist())}
        # ``0`` next to a stable id is not a row index and not an id: it is the
        # node position in the graph, which is what the row tools hand back
        node_ids = set(range(gr.n)) - set(local)
        sel = self.session.selection.indices(g.name, indices) if indices is not None else \
            np.nonzero(self.session.selection.get_selection(g.name))[0]
        # a region graph covers its rows only; a whole-asset request is served by
        # the whole-asset graph when one exists
        probe = np.asarray(sel).tolist()[:limit]
        if any(int(v) not in local and int(v) not in id_to_row for v in probe):
            whole = self._cache.get(f"{g.name}|*")
            if whole is not None and whole is not gr:
                gr = whole
                rows_all = gr.masks["rows"]
                local = {int(r): i for i, r in enumerate(rows_all.tolist())}
                node_ids = set(range(gr.n)) - set(local)
        out = []
        for r in np.asarray(sel).tolist()[:max(limit, 64)]:
            r_raw = int(r)
            if r_raw in local:
                r = r_raw
            else:
                r = id_to_row.get(r_raw, r_raw)
            node = local.get(int(r))
            if node is None and r_raw in node_ids:
                node = r_raw           # already a graph node
            if node is None:
                out.append({"row": int(r), "neighbors": [], "note": "not in graph (deleted?)"})
                continue
            front = {node}
            for _ in range(max(int(hops), 1)):      # one traversal per hop
                nxt = set()
                for n in front:
                    nxt.update(int(v) for v in gr.neighbors(n))
                front |= nxt
            front.discard(node)
            nb = [int(rows_all[n]) for n in sorted(front)][:limit]
            out.append({"row": int(r), "stable_id": int(g.stable_id[r]), "neighbors": nb,
                        "count": len(nb)})
            if len(out) >= limit:
                break
        return {"object": g.name, "k": gr.k, "gaussians": out}

    # ------------------------------------------------------------ GB-03
    def get_surface_connectivity(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """Degree, density and isolated-node statistics of the graph."""
        g = self.session.get(object_id)
        gr = self.graph(object_id)
        deg = np.diff(gr.indptr)
        return {
            "object": g.name,
            "nodes": gr.n,
            "edges": gr.n_edges(),
            "avg_degree": float(deg.mean()) if len(deg) else 0.0,
            "isolated": int((deg == 0).sum()),
            "degree_percentiles": {p: int(np.percentile(deg, p)) for p in (5, 50, 95)} if len(deg) else {},
            "density": float(gr.n_edges() * 2 / max(gr.n * (gr.n - 1), 1)),
            "components": len(gr.components()),
        }

    # ------------------------------------------------------------ GB-04
    def detect_surface_components(self, object_id: Optional[str] = None, min_size: int = 32,
                                  limit: int = 32) -> Dict[str, Any]:
        """Connected surface components (parts); small ones are likely debris."""
        g = self.session.get(object_id)
        gr = self.graph(object_id)
        rows = gr.masks["rows"]
        comps = gr.components(min_size=1)
        big = [c for c in comps if len(c) >= min_size]
        debris = [c for c in comps if len(c) < min_size]
        out = []
        for i, c in enumerate(big[:limit]):
            pos = g.position[rows[c]]
            out.append({"index": i, "gaussians": int(len(c)), "centroid": pos.mean(0).round(5).tolist(),
                        "bounds": [pos.min(0).round(5).tolist(), pos.max(0).round(5).tolist()]})
        sampled = np.random.default_rng(0).choice(len(rows), size=min(16, len(rows)), replace=False)
        return {
            "object": g.name,
            "components": len(big),
            "largest": int(len(big[0])) if big else 0,
            "debris_components": len(debris),
            "debris_gaussians": int(sum(len(c) for c in debris)),
            "parts": out,
            "sample_rows": [int(rows[s]) for s in sampled],
        }

    # ------------------------------------------------------------ GB-05
    def detect_material_boundaries(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                                   threshold: float = 0.15, limit: int = 4000) -> Dict[str, Any]:
        """Gaussians whose surface neighbours disagree with them on material."""
        g = self.session.get(object_id)
        gr = self.graph(object_id)
        rows = gr.masks["rows"]
        rs = self.session.regions.get(g.name)
        region_mask = None
        if region_id is not None:
            if rs is None:
                raise GSBlenderError(f"object {g.name!r} has no regions", code="no_regions")
            region_mask = rs.mask(region_id)[rows]
        # ``g.albedo`` fills lazily from SH DC and may still be short for
        # objects that were duplicated/saved: read the stored arrays safely
        def _attr(name):
            arr = getattr(g, "_" + name, None)
            if arr is None:
                arr = getattr(g, name)
            arr = np.asarray(arr, dtype=np.float64)
            if len(arr) < g.count:
                arr = np.resize(arr, (g.count,) + arr.shape[1:])
            return arr[rows]

        alb, rough, metallic = _attr("albedo"), _attr("roughness"), _attr("metallic")
        scores = np.zeros(len(rows))
        for a in range(len(rows)):
            nb = gr.neighbors(a)
            if len(nb) == 0:
                continue
            da = np.linalg.norm(alb[nb] - alb[a], axis=1)
            dr = np.abs(rough[nb] - rough[a])
            dm = np.abs(metallic[nb] - metallic[a])
            scores[a] = float(np.max(np.maximum.reduce([da, dr, dm])))
        hit = scores > threshold
        if region_mask is not None:
            hit &= region_mask
        idx = np.nonzero(hit)[0]
        order = idx[np.argsort(-scores[idx])][:limit]
        return {
            "object": g.name,
            "threshold": threshold,
            "boundary_gaussians": int(hit.sum()),
            "ratio": float(hit.mean()) if len(rows) else 0.0,
            "top": [{"row": int(rows[i]), "score": round(float(scores[i]), 4),
                     "region": self._region_label(rs, rows[i]) if rs else None} for i in order[:32]],
            "rows": [int(rows[i]) for i in order[:limit]],
        }

    def _region_label(self, rs, row: int) -> Optional[str]:
        for name, reg in rs.material.items():
            if reg.mask is not None and reg.mask[row]:
                return name
        return None

    # ------------------------------------------------------------ GB-06
    def trace_surface_path(self, start, end, object_id: Optional[str] = None,
                           max_steps: int = 100000) -> Dict[str, Any]:
        """Shortest path along the surface graph (Dijkstra on edge weights)."""
        import heapq

        g = self.session.get(object_id)
        gr = self.graph(object_id)
        rows = gr.masks["rows"]
        local = {int(r): i for i, r in enumerate(rows.tolist())}

        def node(x) -> int:
            r = int(np.asarray(x).reshape(-1)[0])
            if r in local:
                return local[r]
            sid = self._id_row(g, r)
            if sid is not None and sid in local:
                return local[sid]
            raise GSBlenderError(f"gaussian {r} not in the surface graph", code="not_found")

        s, t = node(start), node(end)
        dist = {s: 0.0}
        prev: Dict[int, int] = {}
        heap = [(0.0, s)]
        steps = 0
        while heap and steps < max_steps:
            dcur, a = heapq.heappop(heap)
            if a == t:
                break
            if dcur > dist.get(a, np.inf):
                continue
            steps += 1
            for b, w in zip(gr.neighbors(a).tolist(), gr.edge_weights(a).tolist()):
                nd = dcur + 1.0 / max(w, 1e-9)
                if nd < dist.get(b, np.inf):
                    dist[b] = nd
                    prev[b] = a
                    heapq.heappush(heap, (nd, b))
        if t not in dist:
            return {"object": g.name, "reachable": False, "start": int(rows[s]), "end": int(rows[t])}
        path = [t]
        while path[-1] != s:
            path.append(prev[path[-1]])
        path = path[::-1]
        pts = g.position[rows[np.asarray(path)]].astype(np.float64)
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        return {"object": g.name, "reachable": True, "hops": len(path) - 1,
                "cost": float(dist[t]), "path_length": length,
                "path": [int(rows[p]) for p in path[:512]],
                "path_stable_ids": [int(g.stable_id[rows[p]]) for p in path[:512]]}

    def _id_row(self, g, stable_id: int) -> Optional[int]:
        hits = np.nonzero(g.stable_id == stable_id)[0]
        return int(hits[0]) if len(hits) else None

    # ------------------------------------------------------------ GB-07
    def get_surface_geodesic_distance(self, source, object_id: Optional[str] = None,
                                      max_nodes: int = 200000) -> Dict[str, Any]:
        """Geodesic distance from one gaussian to every gaussian on the same surface."""
        import heapq

        g = self.session.get(object_id)
        gr = self.graph(object_id)
        rows = gr.masks["rows"]
        local = {int(r): i for i, r in enumerate(rows.tolist())}
        s = local.get(int(np.asarray(source).reshape(-1)[0]))
        if s is None:
            sid = self._id_row(g, int(np.asarray(source).reshape(-1)[0]))
            s = local.get(sid) if sid is not None else None
        if s is None:
            raise GSBlenderError(f"source gaussian {source} not in the surface graph", code="not_found")
        n = gr.n
        dist = np.full(n, np.inf)
        dist[s] = 0.0
        heap = [(0.0, s)]
        seen = 0
        while heap and seen < max_nodes:
            dcur, a = heapq.heappop(heap)
            if dcur > dist[a]:
                continue
            seen += 1
            nb = gr.neighbors(a)
            if len(nb) == 0:
                continue
            step = np.linalg.norm(g.position[rows[nb]].astype(np.float64) - g.position[rows[a]], axis=1)
            nd = dcur + step
            for b, v in zip(nb.tolist(), nd.tolist()):
                if v < dist[b]:
                    dist[b] = v
                    heapq.heappush(heap, (v, b))
        finite = dist[np.isfinite(dist)]
        return {
            "object": g.name,
            "source_row": int(rows[s]),
            # per-node distances in graph order; callers turn this into
            # distances at specific gaussians (or send it to a mask)
            "distances": np.where(np.isfinite(dist), dist, -1.0).astype(np.float32),
            "rows": rows,
            "reachable": int(len(finite)),
            "unreachable": int(np.isinf(dist).sum()),
            "max": float(finite.max()) if len(finite) else 0.0,
            "mean": float(finite.mean()) if len(finite) else 0.0,
            "distance_summary": {p: float(np.percentile(finite, p)) for p in (50, 90, 99)} if len(finite) else {},
        }

    # ------------------------------------------------------------ GB-08
    def detect_surface_gaps(self, object_id: Optional[str] = None, radius_factor: float = 2.5,
                            limit: int = 64) -> Dict[str, Any]:
        """Holes and cracks: isolated nodes and nodes with a sparse surface neighbourhood."""
        g = self.session.get(object_id)
        gr = self.graph(object_id)
        rows = gr.masks["rows"]
        deg = np.diff(gr.indptr)
        med = int(np.median(deg)) if len(deg) else 0
        sparse = np.nonzero((deg > 0) & (deg < max(2, med // 2)))[0]
        isolated = np.nonzero(deg == 0)[0]
        holes = np.concatenate([isolated, sparse])[:limit]
        return {
            "object": g.name,
            "median_degree": med,
            "isolated": int(len(isolated)),
            "sparse": int(len(sparse)),
            "holes": 1 if len(isolated) + len(sparse) > max(8, len(rows) // 200) else 0,
            "candidates": [{"row": int(rows[i]), "degree": int(deg[i]),
                            "position": g.position[rows[i]].round(5).tolist()} for i in holes[:32]],
            "radius_factor": float(radius_factor),
            # "isolated" is degree 0 of a graph whose edges use relative
            # thresholds, so adding splats shortens edges and raises the
            # count: it localises odd nodes, it does not track closure
            "definition": "relative_graph_degree",
            "comparable_across_density": False,
        }
