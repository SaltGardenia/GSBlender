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
import itertools
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.mathutils import euler_zyx_deg, normalize, rotation_axis_angle
from gsblender.core.results import GSBlenderError

DEFAULT_TAN_COS = 0.5      # 60 deg between offset and tangent plane
DEFAULT_NORMAL_COS = 0.5   # normals within 60 deg

#: crease threshold: two planar faces whose normals differ by more than this
#: are different surfaces (the edge of a box)
CREASE_COS = 0.6
#: a normal jump across an edge bigger than this is a structural discontinuity
NORMAL_JUMP_COS = 0.45
#: an edge much longer than the local spacing is a justified cut
EDGE_RATIO = 2.6
#: words that do not name a part (``label_texture``)
_STOPWORDS = {
    "the", "a", "an", "of", "and", "with", "to", "in", "on", "for", "by", "at", "from", "into", "over",
    "out", "up", "down", "left", "right", "front", "back", "top", "bottom", "west", "east", "north",
    "south", "upper", "lower", "outer", "inner", "middle", "main", "large", "small", "new", "old",
    "part", "parts", "object", "item", "piece", "side", "area", "section", "group", "set", "sub",
    "next", "this", "that", "these", "those", "there", "here", "its", "their", "our", "your",
    "one", "two", "three", "four", "five", "first", "second", "third", "whole", "entire",
}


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


class _ComponentParts:
    """Component structure of the objects in a session (mixin for ``SurfaceEngine``)."""

    def component_action(self, action: str) -> Optional[Dict[str, Any]]:
        """Safety classification of the component tools.

        ``transform_component`` travels as ``transform_component:<name>`` (one
        component per approval), so the safety layer asks here what an action
        it does not know is: a reversible edit of a component's rows.
        """
        if action == "transform_component" or action.startswith("transform_component:"):
            return {"mutates": True, "layer": "surface", "group": "component"}
        return None

    def _structure(self, name: str) -> Dict[str, Any]:
        return self.session.__dict__.setdefault("component_structure", {}).setdefault(name, {
            "components": {}, "hierarchy": {}, "connections": [], "axes": {}, "tex": {}, "saved_position": {},
        })

    def _write_region(self, g, name: str, rows: np.ndarray, description: str, tags: Dict[str, Any]) -> None:
        mgr = self.session.region_manager
        rs = mgr.set_for(g.name)
        mask = np.zeros(g.count, dtype=bool)
        mask[rows] = True
        if name in rs.component:
            mgr.delete_region(name, g.name)
        mgr.create_region(name, mask=mask, object_id=g.name, kind="component",
                          description=description, tags=dict(tags))

    def decompose_components(self, object_id=None, *, names=None, extra_seeds=None, scale_mode="auto",
                             min_size=96, crease_deg=53.0, texture=True, write_regions=True):
        """GB-09: split an object into named components (see :func:`build_components`)."""
        return build_components(self.session, object_id, names=names, extra_seeds=extra_seeds,
                                scale_mode=scale_mode, min_size=min_size, crease_deg=crease_deg,
                                texture=texture, write_regions=write_regions, engine=self)

    def create_component(self, name, indices=None, object_id=None, pivot=None, axis=None, quarter=None,
                         description=""):
        """GB-10: define a component from a selection / indices."""
        g = self.session.get(object_id)
        idx = np.asarray(self.session.selection.indices(g.name, indices), dtype=np.int64)
        idx = idx[(idx >= 0) & (idx < g.count)]
        if idx.size == 0:
            raise GSBlenderError("a component needs at least one gaussian", code="bad_argument")
        st = self._structure(g.name)
        if name in st["components"]:
            raise GSBlenderError(f"component {name!r} already exists", code="exists")
        self._write_region(g, name, idx, description or f"component {name}", {"component": True})
        piv = estimate_pivot(g.position[idx]) if pivot is None else {"pivot": [float(v) for v in pivot], "rule": "given"}
        ax = estimate_axis(g.position[idx]) if axis is None else {"axis": [float(v) for v in axis]}
        entry = {"indices": idx.tolist(), "description": description, "pivot": piv["pivot"],
                 "pivot_rule": piv["rule"], "axis": ax["axis"], "planarity": round(_planarity(g.position[idx]), 4),
                 "gaussians": int(idx.size)}
        if quarter is not None:
            entry["quarter"] = [float(v) for v in quarter]
        st["components"][name] = entry
        st["axes"][name] = ax["axis"]
        st["tex"].setdefault(name, label_texture([name])["head_of"][name])
        return {"component": name, "gaussians": int(idx.size), "pivot": entry["pivot"], "axis": entry["axis"]}

    def set_component_hierarchy(self, edges, object_id=None):
        """GB-11: parent/child edges in one call, e.g. ``[["seat", "back"], ...]``."""
        g = self.session.get(object_id)
        st = self._structure(g.name)
        if isinstance(edges, dict):
            edges = [[p, c] for p, cs in edges.items() for c in cs]
        added = []
        for edge in edges:
            if len(edge) < 2:
                raise GSBlenderError("each edge is [parent, child]", code="bad_argument")
            parent, child = str(edge[0]), str(edge[1])
            if parent == child:
                raise GSBlenderError(f"component {parent!r} cannot be its own parent", code="bad_argument")
            for nm in (parent, child):
                if nm not in st["components"]:
                    raise GSBlenderError(f"component {nm!r} does not exist (see list_components)", code="not_found")
            added.append((child, parent))
        saved = dict(st["hierarchy"])
        for child, parent in added:
            st["hierarchy"][child] = parent
        for child in st["components"]:
            seen, cur = set(), child
            while cur is not None:
                if cur in seen:
                    st["hierarchy"] = saved
                    raise GSBlenderError(f"hierarchy would contain a cycle through {child!r}", code="bad_argument")
                seen.add(cur)
                cur = st["hierarchy"].get(cur)
        return {"edges": [list(e[:2]) for e in edges],
                "hierarchy": [[p, c] for c, p in st["hierarchy"].items()]}

    def estimate_component_pivots(self, object_id=None, mode="auto", overrides=None):
        """GB-12: a pivot and a main axis per component."""
        g = self.session.get(object_id)
        st = self._structure(g.name)
        if not st["components"]:
            raise GSBlenderError(
                "no components yet; run decompose_components (GB-09) first",
                code="missing_precondition",
                detail={"missing": ["components"], "next_tool": "decompose_components",
                        "hint": "run decompose_components first"},
            )
        overrides = overrides or {}
        out = {}
        for name, entry in st["components"].items():
            idx = np.asarray(entry["indices"], dtype=np.int64)
            p = estimate_pivot(g.position[idx], mode, entry.get("quarter"))
            entry["pivot"], entry["pivot_rule"] = p["pivot"], p["rule"]
            entry["axis"] = estimate_axis(g.position[idx])["axis"]
            if name in overrides:
                ov = overrides[name] if isinstance(overrides[name], dict) else {"pivot": overrides[name]}
                if ov.get("pivot") is not None:
                    entry["pivot"], entry["pivot_rule"] = [float(v) for v in ov["pivot"]], "override"
                if ov.get("axis") is not None:
                    entry["axis"] = [float(v) for v in ov["axis"]]
            st["axes"][name] = entry["axis"]
            out[name] = {"pivot": entry["pivot"], "axis": entry["axis"], "rule": entry.get("pivot_rule")}
        return {"object": g.name, "pivots": {k: v["pivot"] for k, v in out.items()},
                "axes": {k: v["axis"] for k, v in out.items()}, "rules": {k: v["rule"] for k, v in out.items()}}

    def detect_assembly_connections(self, object_id=None, max_gap=None, samples=3000):
        """GB-13: how two touching components are attached (thread, screw, slide...)."""
        g = self.session.get(object_id)
        st = self._structure(g.name)
        if len(st["components"]) < 2:
            raise GSBlenderError("assembly relations need at least two components", code="too_small")
        pos = np.asarray(g.position, dtype=np.float64)
        diag = float(np.linalg.norm(pos.max(0) - pos.min(0)))
        names = list(st["components"])
        gaps = {}
        for a, b in itertools.combinations(names, 2):
            ia = np.asarray(st["components"][a]["indices"])
            ib = np.asarray(st["components"][b]["indices"])
            ia = ia[:: max(1, len(ia) // samples)]
            ib = ib[:: max(1, len(ib) // samples)]
            if ia.size and ib.size:
                gaps[(a, b)] = _min_gap(pos[ia], pos[ib])
        if max_gap is None:
            finite = [v for v in gaps.values() if v < 1e9]
            typical = float(np.quantile(finite, 0.25)) if finite else 0.01 * diag
            max_gap = max(4.0 * typical, 0.006 * diag)
        conns = []
        for (a, b), gap in gaps.items():
            if gap > max_gap:
                continue
            va, vb = _shape_cues(pos, np.asarray(st["components"][a]["indices"]),
                                 np.asarray(st["components"][b]["indices"]))
            info = classify_connection(va, vb, gap=float(gap), diag=diag,
                                       a_inside_b=va["a_inside_b"], b_inside_a=vb["b_inside_a"],
                                       a_elongated=va["elongated"], b_elongated=vb["elongated"],
                                       a_small_contact=va["small_contact"], b_small_contact=vb["small_contact"])
            conns.append({"a": a, "b": b, "type": info["type"], "cues": info["cues"],
                          "gap": round(float(gap), 6)})
        st["connections"] = conns
        return {"object": g.name, "connections": conns, "max_gap": round(float(max_gap), 6),
                "types": sorted({c["type"] for c in conns})}

    def plan_disassembly(self, object_id=None, base_hint=None):
        """GB-14: removal order (a part falls off only after its holder) and explode offsets."""
        g = self.session.get(object_id)
        st = self._structure(g.name)
        if len(st["components"]) < 2:
            raise GSBlenderError("disassembly needs at least two components", code="too_small")
        if not st.get("connections"):
            self.detect_assembly_connections(g.name)
        names = list(st["components"])
        adj = defaultdict(dict)
        for c in st["connections"]:
            adj[c["a"]][c["b"]] = c["type"]
            adj[c["b"]][c["a"]] = c["type"]
        sizes = {n: len(st["components"][n]["indices"]) for n in names}
        base = base_hint if base_hint in sizes else max(sizes, key=sizes.get)
        order = _stable_removal(sorted([n for n in names if n != base], key=lambda n: (sizes[n], n)),
                                names, adj, base) + [base]
        pos = g.position.astype(np.float64)
        centre = pos.mean(0)
        offsets = {}
        for n in names:
            v = pos[np.asarray(st["components"][n]["indices"])].mean(0) - centre
            d = float(np.linalg.norm(v))
            if d < 1e-9:
                offsets[n] = [0.0, 0.0, 0.0]
                continue
            step = 0.35 + 0.5 * min(1.0, sizes[n] / max(sizes[base], 1))
            offsets[n] = [round(float(x), 5) for x in v / d * step * d]
        numbering = {n: i + 1 for i, n in enumerate(order)}
        st["assembly"] = {"order": order, "offsets": offsets, "numbering": numbering, "base": base}
        return {"object": g.name, "disassembly_order": order, "explode_offsets": offsets,
                "numbering": numbering, "base": base}

    def transform_component(self, name, translation=None, rotation_deg=None, pivot=None, object_id=None,
                            with_children=True, reset=False):
        """GB-15: rigid transform about a component's pivot (children follow)."""
        g = self.session.get(object_id)
        st = self._structure(g.name)
        if name not in st["components"]:
            raise GSBlenderError(f"component {name!r} does not exist", code="not_found")
        targets = [name]
        if with_children:
            frontier = [name]
            while frontier:
                nxt = [c for c, p in st["hierarchy"].items() if p in frontier and c not in targets]
                targets.extend(nxt)
                frontier = nxt
        saved = st.setdefault("saved_position", {})
        if reset:
            moved = 0
            for t in targets:
                if t in saved:
                    rows = np.asarray(st["components"][t]["indices"])
                    g.position[rows] = saved.pop(t)
                    moved += int(len(rows))
            return {"component": name, "reset": True, "moved": int(moved), "components": targets}
        for t in targets:
            saved.setdefault(t, g.position[np.asarray(st["components"][t]["indices"])].copy())
        idx = np.concatenate([np.asarray(st["components"][t]["indices"]) for t in targets])
        piv = (np.asarray(pivot, dtype=np.float64) if pivot is not None and np.asarray(pivot).size == 3
               else np.asarray(st["components"][name]["pivot"], dtype=np.float64))

        def fn():
            pos = g.position.astype(np.float64)
            M = np.eye(3)
            if rotation_deg is not None:
                r = np.atleast_1d(np.asarray(rotation_deg, dtype=float)).ravel()
                if r.size == 4:
                    M = rotation_axis_angle(r[:3], np.deg2rad(float(r[3])))
                elif r.size in (1, 3):
                    M = euler_zyx_deg(np.zeros(3) if r.size == 1 else r)
                else:
                    raise GSBlenderError("rotation_deg is [rx, ry, rz], a Z angle, or [ax, ay, az, deg]",
                                         code="bad_args")
            off = np.zeros(3) if translation is None else np.asarray(translation, dtype=float).reshape(3)
            pos[idx] = (pos[idx] - piv) @ M.T + piv + off
            g.position = pos.astype(np.float32)
            if g.normal is not None and rotation_deg is not None:
                g.normal = (np.asarray(g.normal, dtype=np.float64) @ M.T).astype(np.float32)
            return {"component": name, "components": targets, "moved": int(len(idx)),
                    "pivot": [round(float(v), 6) for v in piv], "translation": [float(v) for v in off]}

        out = self.session.geometry._edit("transform_component", f"{g.name}:{name}", idx, fn)
        out["rotated_about_pivot"] = True
        return out

    def export_hierarchy(self, object_id=None):
        """GB-16: components, hierarchy, pivots, axes and connections as one dict."""
        g = self.session.get(object_id)
        st = self._structure(g.name)
        if not st["components"]:
            raise GSBlenderError(
                "no components yet; run decompose_components (GB-09) first",
                code="missing_precondition",
                detail={"missing": ["components"], "next_tool": "decompose_components",
                        "hint": "run decompose_components first"},
            )
        components = {}
        for name, e in st["components"].items():
            idx = np.asarray(e["indices"], dtype=np.int64)
            if not idx.size:
                continue
            components[name] = {"indices_ref": name,
                                "center": [round(float(x), 6) for x in g.position[idx].mean(0)],
                                "pivot": e.get("pivot"), "gaussians": int(idx.size)}
        return {"object": g.name, "components": components,
                "hierarchy": [[p, c] for c, p in st["hierarchy"].items()],
                "pivots": {n: e.get("pivot") for n, e in st["components"].items()},
                "axes": {n: e.get("axis") for n, e in st["components"].items()},
                "connections": st.get("connections") or [], "textures": st.get("tex") or {}}

    def list_components(self, object_id=None):
        """GB-17: every component with size, bounds, pivot and parent."""
        g = self.session.get(object_id)
        st = self._structure(g.name)
        out = []
        for name, e in st["components"].items():
            idx = np.asarray(e["indices"], dtype=np.int64)
            if not idx.size:
                continue
            pos = g.position[idx]
            out.append({"name": name, "gaussians": int(len(idx)),
                        "bounds": [pos.min(0).round(4).tolist(), pos.max(0).round(4).tolist()],
                        "pivot": e.get("pivot"), "axis": e.get("axis"), "planarity": e.get("planarity"),
                        "parent": st["hierarchy"].get(name)})
        out.sort(key=lambda r: -r["gaussians"])
        return {"object": g.name, "components": out}



class SurfaceEngine(_ComponentParts):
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
        stored = getattr(g, "normal", None)
        if stored is not None and stored.shape == (g.count, 3) and np.isfinite(stored).all() \
                and float(np.abs(stored).sum(1).min()) > 1e-6:
            # an estimated field is what the user sees; fitting PCA over it
            # would hide a flipped normal and make every check that reads
            # normals (JD-04, orientation repair) agree with itself only
            return normalize(stored.astype(np.float64))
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


# ---------------------------------------------------------------- labelling --


def label_texture(names: Sequence[str]) -> Dict[str, Any]:
    """Group component names by their head noun.

    ``fence_picket_1`` and ``fence_picket_2`` share a texture; ``fence_rail``
    does not.  The head is the last word that is not a counter or a generic
    stem, and a one-letter stem (``g`` in ``gate_north_1``) is ignored.
    """
    groups: Dict[str, List[str]] = defaultdict(list)
    head_of: Dict[str, str] = {}
    for name in names:
        words = [w for w in re.split(r"[_\-\s]+", str(name).lower()) if w]
        stems = [w for w in words if w not in _STOPWORDS and len(w) > 1]
        while stems and (stems[-1].isdigit() or len(stems[-1]) == 1):
            stems.pop()
        head = stems[-1] if stems else (words[-1] if words else str(name))
        head_of[str(name)] = head
        groups[head].append(str(name))
    return {"textures": dict(groups), "head_of": head_of, "count": len(groups)}


# ------------------------------------------------------------------ HB plan --
# ------------------------------------------------------------------ pivots --


def estimate_pivot(position: np.ndarray, kind: str = "auto", quarter: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """A rotation origin for one component's points.

    ``centroid`` for free parts; ``face_min`` for a part that swings on a hinge
    at its thinnest extreme; ``axis`` for the middle of the cross-section a
    part likely turns around; ``quarter`` for a point at a fraction of the
    bounding box; ``auto`` picks ``face_min`` for thin parts and ``centroid``
    otherwise.
    """
    xyz = np.asarray(position, dtype=np.float64).reshape(-1, 3)
    if len(xyz) == 0:
        return {"pivot": [0.0, 0.0, 0.0], "rule": "empty"}
    c = xyz.mean(0)
    lo, hi = xyz.min(0), xyz.max(0)
    ext = hi - lo
    rule = kind
    if kind == "auto":
        thin = float(ext.min())
        rule = "face_min" if thin <= 0.25 * float(max(ext.max(), 1e-9)) else "centroid"
    if rule in ("face_min", "hinge"):
        piv = c.copy()
        ax = int(np.argmin(ext))
        piv[ax] = lo[ax] if xyz[:, ax].mean() >= (lo[ax] + hi[ax]) / 2 else hi[ax]
    elif rule == "axis":
        piv = c.copy()
        horiz = sorted(range(3), key=lambda a: ext[a])
        for a in horiz[:2]:
            piv[a] = (lo[a] + hi[a]) / 2
    elif rule in ("quarter", "pivot") and quarter is not None:
        piv = lo + ext * np.asarray(quarter, dtype=np.float64).reshape(3)
    else:
        piv = c
    return {"pivot": [round(float(v), 6) for v in piv], "rule": rule}


def estimate_axis(position: np.ndarray, mode: str = "auto") -> Dict[str, Any]:
    """The principal axis a component would turn or slide along (unit vector)."""
    xyz = np.asarray(position, dtype=np.float64).reshape(-1, 3)
    if len(xyz) < 3:
        return {"axis": [0.0, 0.0, 1.0], "mode": mode}
    c = xyz - xyz.mean(0)
    w, v = np.linalg.eigh(c.T @ c)
    order = np.argsort(w)[::-1]
    pick = v[:, order[0] if mode != "vertical" else (order[1] if abs(v[2, order[1]]) < 0.7 else order[0])]
    pick = pick / max(np.linalg.norm(pick), 1e-12)
    if pick[np.argmax(np.abs(pick))] < 0:
        pick = -pick
    return {"axis": [round(float(x), 6) for x in pick], "mode": mode,
            "spread": [round(float(x), 6) for x in (w[order] / max(w.sum(), 1e-12))]}


# --------------------------------------------------------------- connections --


def classify_connection(a: Dict[str, Any], b: Dict[str, Any], *, gap: float, diag: float,
                        a_inside_b: bool = False, b_inside_a: bool = False,
                        a_elongated: bool = False, b_elongated: bool = False,
                        a_small_contact: bool = False, b_small_contact: bool = False) -> Dict[str, Any]:
    """Name how two touching components are attached, with the cues that led there.

    Most specific signal first: a body inside another is a press fit; a small
    rounded part on a face is a screw; two elongated parts held apart by a
    narrow gap are a thread; an elongated part resting on a face slides; thin
    parts in near contact snap; anything else is contact.
    """
    if a_inside_b or b_inside_a:
        return {"type": "press_fit", "cues": ["one component is enclosed by the other"]}
    if a_small_contact != b_small_contact:
        return {"type": "screw", "cues": ["small rounded component sits on the other's face"]}
    if a_elongated and b_elongated and gap > 0.015 * max(diag, 1e-9):
        return {"type": "thread", "cues": ["two elongated parts held apart by a narrow gap"]}
    if a_elongated or b_elongated:
        return {"type": "slide", "cues": ["elongated part rests on a face"]}
    if gap < 0.004 * max(diag, 1e-9):
        return {"type": "snap", "cues": ["thin parts in near contact"]}
    return {"type": "contact", "cues": ["touching surfaces"]}


def _unique_name(base: str, taken: set) -> str:
    name = base
    i = 2
    while name in taken:
        name = f"{base}_{i}"
        i += 1
    taken.add(name)
    return name


# ------------------------------------------------------------- algorithms --


def _planarity(xyz: np.ndarray) -> float:
    if len(xyz) < 4:
        return 0.0
    c = xyz - xyz.mean(0)
    w = np.sort(np.maximum(np.linalg.eigvalsh(c.T @ c / max(len(xyz) - 1, 1)), 0))
    return float(w[0] / max(w.sum(), 1e-12))


def _min_gap(a: np.ndarray, b: np.ndarray) -> float:
    try:
        from scipy.spatial import cKDTree

        d, _ = cKDTree(b).query(a, k=1)
        return float(np.min(d))
    except ImportError:  # pragma: no cover - scipy is a declared dependency
        return float(np.min(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1), axis=1)))


def _extents(xyz: np.ndarray) -> np.ndarray:
    return xyz.max(0) - xyz.min(0) if len(xyz) else np.zeros(3)


def _shape_cues(pos: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Shape cues between two touching components (used to name a connection)."""
    pa, pb = pos[ia], pos[ib]
    ea, eb = _extents(pa), _extents(pb)
    diag = float(np.linalg.norm(pos.max(0) - pos.min(0)))

    def elongated(e: np.ndarray) -> bool:
        s = np.sort(e)
        return bool(s[1] > 0 and s[2] / s[1] >= 3.2 and s[2] < 0.6 * diag)

    def inside(outer: np.ndarray, inner: np.ndarray) -> bool:
        lo, hi = outer.min(0), outer.max(0)
        pi = inner[:: max(1, len(inner) // 500)]
        return bool(np.mean(np.all((pi >= lo - 1e-6) & (pi <= hi + 1e-6), axis=1)) > 0.9)

    def small_round(e: np.ndarray) -> bool:
        s = np.sort(e)
        return bool(s[0] > 0 and s[2] / s[0] <= 3.0 and np.linalg.norm(e) <= 0.12 * diag)

    return ({"elongated": elongated(ea), "a_inside_b": inside(pb, pa), "small_contact": small_round(ea)},
            {"elongated": elongated(eb), "b_inside_a": inside(pa, pb), "small_contact": small_round(eb)})


def _connected(adj: Dict[str, Dict[str, str]], nodes: set, start: str) -> bool:
    seen = {start}
    stack = [start]
    while stack:
        v = stack.pop()
        for w in adj.get(v, {}):
            if w in nodes and w not in seen:
                seen.add(w)
                stack.append(w)
    return nodes <= seen


def _stable_removal(order: List[str], names: List[str], adj: Dict[str, Dict[str, str]], base: str) -> List[str]:
    """Never remove the last holder of something that stays: a part that is the
    only route from a remaining part to the base would fall off."""
    remaining = set(names) - {base}
    result: List[str] = []
    pending = list(order)
    while pending:
        pick = None
        for cand in pending:
            if _connected(adj, (remaining - {cand}) | {base}, base):
                pick = cand
                break
        if pick is None:  # every candidate disconnects the rest: take the smallest
            pick = pending[0]
        pending.remove(pick)
        remaining.discard(pick)
        result.append(pick)
    return result


def _dilate(labels: np.ndarray, present: np.ndarray, shape: Tuple[int, int, int]) -> np.ndarray:
    """Fill every empty cell from its assigned neighbours (up to three rounds)."""
    lab = labels.reshape(shape).copy()
    filled = present.reshape(shape).copy()
    steps = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
             (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0))
    for _ in range(3):
        changed = False
        for d in steps:
            # keep = destination cells whose source (offset by -d) is filled;
            # only the overlapping region is written (a slice of length 0 in
            # one case, len-d in the other)
            keep = np.zeros_like(filled)
            src_sl = [slice(None)] * 3
            dst_sl = [slice(None)] * 3
            for ax, dd in enumerate(d):
                if dd > 0:
                    dst_sl[ax] = slice(0, shape[ax] - dd)
                    src_sl[ax] = slice(dd, None)
                elif dd < 0:
                    dst_sl[ax] = slice(-dd, None)
                    src_sl[ax] = slice(0, shape[ax] + dd)
            keep = filled[tuple(src_sl)] & (lab[tuple(dst_sl)] < 0)
            if keep.any():
                nl = lab[tuple(dst_sl)]
                nl[keep] = lab[tuple(src_sl)][keep]
                lab[tuple(dst_sl)] = nl
                filled[tuple(dst_sl)] |= keep
                changed = True
        if not changed:
            break
    return lab.reshape(-1)


def _surface_edges(session, g) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Surface-graph edges of the object as (a, b, length) arrays, one per pair."""
    eng = session.surface
    eng.build_surface_graph(g.name)
    gr = eng.graph(g.name)
    rows = gr.masks.get("rows")
    src = np.repeat(np.arange(gr.n, dtype=np.int64), np.diff(gr.indptr))
    dst = gr.indices.astype(np.int64)
    a = np.minimum(src, dst)
    b = np.maximum(src, dst)
    keep = a != b
    a, b = a[keep], b[keep]
    key = a * gr.n + b
    _, first = np.unique(key, return_index=True)
    a, b = a[first], b[first]
    pos = np.asarray(g.position, dtype=np.float64)
    ga = np.asarray(rows[a], dtype=np.int64) if rows is not None else a
    gb = np.asarray(rows[b], dtype=np.int64) if rows is not None else b
    return ga, gb, np.linalg.norm(pos[ga] - pos[gb], axis=1)


def _voxel_normals(pos: np.ndarray, spacing: float,
                   alive: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """Voxel normal field: each cell's smallest-variance eigenvector, signed
    from the cell centroid so a surface has one normal on both sides of a
    crease (a box corner gets two faces instead of one flipped normal)."""
    lo = pos.min(0)
    cell = np.floor((pos - lo) / max(spacing, 1e-9)).astype(np.int64)
    if alive is not None:
        # empty cells only cost a little: the moments are computed for every
        # cell in one vectorised pass, so 150k points over ~1e7 cells is fine
        cell = cell.copy()
        cell[~alive] = cell.max(0) + 1
    cell -= cell.min(0)
    shape = tuple(int(v) for v in (cell.max(0) + 1))
    ncell = int(np.prod(shape))  # every cell exists in the flat index, empty ones included
    lin = (cell[:, 0] * shape[1] + cell[:, 1]) * shape[2] + cell[:, 2]
    cnt = np.bincount(lin, minlength=ncell).astype(np.float64)
    s = np.stack([np.bincount(lin, weights=pos[:, k], minlength=ncell) for k in range(3)], 1)
    q = np.zeros((ncell, 3, 3))
    for k in range(3):
        for j in range(k, 3):
            q[:, k, j] = q[:, j, k] = np.bincount(lin, weights=pos[:, k] * pos[:, j], minlength=ncell)
    mean = s / np.maximum(cnt, 1)[:, None]
    cov = q / np.maximum(cnt, 1)[:, None, None] - mean[:, :, None] * mean[:, None, :]
    _w, vec = np.linalg.eigh(cov)
    normal = vec[:, :, 0]
    normal[np.sum(normal * (mean - lo), axis=1) < 0] *= -1
    normal[cnt < 3] = 0.0
    return lin, normal, cnt, shape


def _vote(fields: np.ndarray) -> np.ndarray:
    """Neighbourhood vote on the first axis of ``fields`` (one field per cell).

    ``fields[0]`` is the value voted on; the candidate cells are those whose
    own support (``fields[2]``) is above a threshold and whose neighbourhood
    has enough points.  The vote weights each neighbour by its point count and
    is restricted to the support mask, so empty space does not vote.
    """
    from scipy import ndimage

    support = (fields[..., 2] > 0) & (fields[..., 0] > 0)
    weight = np.where(support, fields[..., 2], 0.0) * np.where(support, fields[..., 0], 0.0)
    total = ndimage.uniform_filter(weight.astype(np.float64), size=7, mode="constant") * 343.0
    return total


def _viewer_sides(normal: np.ndarray, cnt: np.ndarray, shape: Tuple[int, int, int], radius: int = 3) -> np.ndarray:
    """Vote on each cell's normal sign from its neighbourhood.

    ``normal`` holds a normal per cell (the sparse ones are zero).  The
    neighbourhood agreement is computed with separable box sums — one per
    normal component — so the vote costs O(cells) instead of one pass per
    neighbour: an occupied cell of a closed surface agrees with most of its
    neighbours (normals point outward), a double layer agrees 50/50 and the
    surrounding surface decides which side walks toward the viewer.
    """
    from scipy import ndimage

    shape = tuple(int(v) for v in shape)
    nrm = normal.reshape(shape + (3,))
    occ = (cnt.reshape(shape) > 0).astype(np.float64)
    vote = np.zeros(shape)
    window = 2 * radius + 1
    for k in range(3):
        comp = nrm[..., k] * occ
        box = ndimage.uniform_filter(comp, size=window, mode="constant") * window ** 3
        vote += nrm[..., k] * box
    out = normal.copy()
    out[vote.reshape(-1) < 0] *= -1
    return out


def build_components(session, object_id: Optional[str], *, names: Optional[Dict[str, Any]] = None,
                     extra_seeds: Optional[Sequence[Any]] = None, scale_mode: str = "auto",
                     min_size: int = 96, crease_deg: float = 53.0, texture: bool = True,
                     write_regions: bool = True, engine: Any = None) -> Dict[str, Any]:
    """Split one object into named components (HB-01); see the module docstring."""
    from gsblender.core import gpu

    g = session.get(object_id)
    pos = np.asarray(g.position, dtype=np.float64)
    n = int(g.count)
    live = ~np.asarray(g.deleted, dtype=bool) if g.deleted is not None else np.ones(n, bool)
    if int(live.sum()) < 16:
        raise GSBlenderError("too few live gaussians to decompose", code="too_small")
    live_idx = np.flatnonzero(live)
    diag = float(np.linalg.norm(pos[live_idx].max(0) - pos[live_idx].min(0)))
    kq = min(8, live_idx.size)
    _d, nn = gpu.knn(pos[live_idx], pos[live_idx], kq)
    spacing = float(np.median(nn[:, 1:])) if nn.shape[1] > 1 else 0.01 * diag
    footprint = float(np.percentile(np.max(g.scale[live_idx], 1), 90)) if g.scale is not None else spacing / 3
    crease_cos = float(np.cos(np.deg2rad(crease_deg)))

    a, b, elen = _surface_edges(session, g)
    keep = live[a] & live[b]
    a, b, elen = a[keep], b[keep], elen[keep]

    srt = np.sort(np.max(g.scale[live_idx], 1))
    cell_size = max(2.6 * float(np.median(srt)), 2.5 * spacing, 1e-9)
    lin, normal, cnt, shape = _voxel_normals(pos, cell_size, alive=live)
    side = _viewer_sides(normal, cnt, shape, radius=3)
    na = side[lin[a]]
    nb = side[lin[b]]
    dots = np.sum(na * nb, axis=1)
    off = pos[b] - pos[a]
    dlen = np.maximum(elen, 1e-12)
    # a neighbour's normal must not be the opposite side of the same sheet
    along_a = np.abs(np.sum(off * na, 1)) / dlen
    along_b = np.abs(np.sum(off * nb, 1)) / dlen
    opposite = dots < -NORMAL_JUMP_COS           # the two sides of one board
    # a crease is a short edge between two planar faces; a long edge between
    # two noisy cells is a gap in the capture, not a corner
    crease = (dots < crease_cos) & (elen < 2.0 * spacing)
    jump = elen > EDGE_RATIO * spacing
    cut = opposite | crease | jump
    link = ~cut

    # 1. what the surviving edges already separate (a gap, a fence post)
    src = np.concatenate([a[link], b[link]])
    dst = np.concatenate([b[link], a[link]])
    base = np.asarray(gpu.components(n, src, dst), dtype=np.int64)

    # 2. a component holding two dominant normal directions is two faces (a
    #    board's two sides at a fence post, a lid and its rim): split it on the
    #    side of its dominant axis.  Voxel cells do not help here — a splat
    #    footprint is larger than the board.
    live_rows = np.flatnonzero(live)
    pn = _point_normals(pos, live_rows, spacing)
    face = _face_labels(base, pn, live_rows)
    pieces = _merge_small(face, live, min_size)

    # 3. pieces grow into the ungrown cells as before, and every gaussian
    #    takes the piece of its cell
    owned = np.bincount(pieces[pieces >= 0])
    label_of_cell = np.full(int(np.prod(shape)), -1, np.int64)
    for c in np.flatnonzero(owned):
        rows = live_idx[pieces[live_idx] == c]
        if not rows.size:
            continue
        cells, counts = np.unique(lin[rows], return_counts=True)
        cur = label_of_cell[cells]
        cur_n = np.where(cur >= 0, owned[np.maximum(cur, 0)], 0)
        take = (cur < 0) | (counts > cur_n)
        label_of_cell[cells[take]] = c
    grown = _dilate(label_of_cell, label_of_cell >= 0, shape)
    at_cell = grown[lin[live_idx]]
    patch_of = np.full(n, -1, np.int64)
    # a gaussian keeps its piece when its cell agrees with it as much as the
    # cell's winner does; the cell only decides for ungrown points
    patch_of[live_idx] = np.where(at_cell >= 0, at_cell, pieces[live_idx])
    stray = live & (patch_of < 0)
    patch_of[stray] = pieces[stray]
    patch_of = _fill_from_neighbours(patch_of, pos, live)
    patch_of[live_idx] = _smooth_against_cells(patch_of[live_idx], lin[live_idx], label_of_cell, live_idx)
    # pieces the cell labels never reached (very sparse parts) keep their own
    # surface-connected piece when it is large enough
    rest = np.asarray(gpu.components(n, np.concatenate([a, b]), np.concatenate([b, a])), dtype=np.int64)
    orphan = live & (patch_of < 0)
    if orphan.any():
        next_id = int(patch_of[patch_of >= 0].max(initial=-1)) + 1
        for oid in np.unique(rest[orphan]):
            rows = np.flatnonzero(orphan & (rest == oid))
            if rows.size >= min_size:
                patch_of[rows] = next_id
                next_id += 1
            else:
                near = patch_of[np.flatnonzero(rest == oid)]
                near = near[near >= 0]
                patch_of[rows] = int(np.bincount(near).argmax()) if near.size else -1
    # small patches (a few splats at the edge of a surface) merge into the
    # nearest patch that is large enough to stand for a part
    counts = np.bincount(patch_of[live & (patch_of >= 0)])
    ids = [int(c) for c in np.flatnonzero(counts) if c >= 0]
    big = {c: pos[patch_of == c].mean(0) for c in ids if counts[c] >= min_size}
    if big:
        big_ids = np.array(sorted(big))
        big_centres = np.stack([big[k] for k in big_ids])
        for c in ids:
            if c in big:
                continue
            cen = pos[patch_of == c].mean(0)
            tgt = int(big_ids[int(np.argmin(np.linalg.norm(big_centres - cen, axis=1)))])
            patch_of[patch_of == c] = tgt
    final_ids = sorted({int(c) for c in np.unique(patch_of[live]) if c >= 0},
                       key=lambda c: -int((patch_of == c).sum()))
    # names: part_i by size, then the requested leaves win the patch their
    # points fall in
    name_map: Dict[int, str] = {}
    used: set = set()
    tex_groups = {c: _texture_key(pos[patch_of == c]) for c in final_ids}
    texture_of: Dict[str, str] = {}
    for c in final_ids:
        name_map[c] = _unique_name(f"{tex_groups[c]}_{len(name_map) + 1}", used)
    if names:
        span = float(np.linalg.norm(pos[live].max(0) - pos[live].min(0))) if live.any() else 1.0
        for leaf, spec in names.items():
            target = spec.get("points") if isinstance(spec, dict) else spec
            target = np.asarray(target, dtype=np.float64).reshape(-1, 3)
            radius = float(spec.get("radius", 0.02 * span)) if isinstance(spec, dict) else 0.02 * span
            best, best_score = None, 0.0
            for c in final_ids:
                rows = np.flatnonzero(patch_of == c)
                near = _count_near(pos[rows], target, radius)
                score = near / max(len(rows), 1)
                covered = near / max(len(_target_resample(target, radius)), 1)
                score = max(score, covered)
                if score > best_score:
                    best, best_score = c, score
            if best is not None and best_score >= 0.3:
                old = name_map[best]
                name_map[best] = _unique_name(str(leaf), used - {old})
                used.add(old)
    st = engine._structure(g.name) if engine is not None else {}
    for old in [k for k, v in st.get("components", {}).items() if v.get("auto")]:
        st["components"].pop(old, None)
        # a component that is still a child keeps its edge: a later
        # ``set_component_hierarchy`` must not find an edge to a deleted parent
        st["hierarchy"].pop(old, None)
        for child, parent in list(st["hierarchy"].items()):
            if parent == old:
                st["hierarchy"].pop(child, None)
    if "connections" in st:
        st["connections"] = []
    parts = []
    for c in final_ids:
        rows = np.flatnonzero(patch_of == c)
        if rows.size < 2:
            continue
        nm = name_map[c]
        p = pos[rows]
        piv = estimate_pivot(p)
        ax = estimate_axis(p)
        plan = round(_planarity(p), 4)
        texture_of[nm] = str(tex_groups.get(c, "part"))
        if "components" in st:
            st["components"][nm] = {"indices": rows.tolist(), "pivot": piv["pivot"], "pivot_rule": piv["rule"],
                                    "axis": ax["axis"], "planarity": plan, "gaussians": int(rows.size), "auto": True}
            st["axes"][nm] = ax["axis"]
        parts.append({"name": nm, "gaussians": int(rows.size),
                      "bounds": [p.min(0).round(4).tolist(), p.max(0).round(4).tolist()],
                      "pivot": piv["pivot"], "axis": ax["axis"], "planarity": plan})
        if write_regions and engine is not None:
            try:
                engine._write_region(g, nm, rows, f"component {nm}", {"component": True, "auto": True})
            except GSBlenderError:
                pass
    if texture and "tex" in st:
        st["tex"].update(texture_of)
    groups: Dict[str, List[str]] = defaultdict(list)
    for nm, head in texture_of.items():
        groups[head].append(nm)
    covered = int(sum(p["gaussians"] for p in parts))
    return {
        "object": g.name,
        "components": len(parts),
        "parts": parts,
        "covered_fraction": round(covered / max(int(live.sum()), 1), 4),
        "textures": dict(groups) if texture else None,
        "basis": {
            "spacing": round(spacing, 6), "footprint": round(footprint, 6), "cell": round(cell_size, 6),
            "edges": int(len(a)), "mean_normal_agreement": round(float(np.mean(dots)) if len(dots) else 1.0, 4),
            "cuts": {"opposite": int(opposite.sum()), "crease": int(crease.sum()), "jump": int(jump.sum())},
            "crease_deg": float(crease_deg), "min_size": int(min_size),
        },
    }


def _count_near(points: np.ndarray, target: np.ndarray, radius: float = 0.02) -> int:
    try:
        from scipy.spatial import cKDTree

        d, _ = cKDTree(target).query(points, k=1)
        return int(np.sum(d <= radius))
    except ImportError:  # pragma: no cover
        return 0


def _min_cells(owned: np.ndarray) -> int:
    """A part owns at least 0.25% of the occupied cells (and never fewer than 3)."""
    total = float(np.sum(owned))
    return max(3, int(0.0025 * total))


def _nearest_label(patch_of: np.ndarray, pos: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Give every row without a label the label of the nearest labelled row."""
    todo = np.flatnonzero(live & (patch_of < 0))
    if not todo.size:
        return patch_of
    done = np.flatnonzero(patch_of >= 0)
    if not done.size:
        return patch_of
    try:
        from scipy.spatial import cKDTree

        _d, nn = cKDTree(pos[done]).query(pos[todo], k=1)
    except ImportError:  # pragma: no cover
        nn = np.argmin(np.linalg.norm(pos[todo][:, None, :] - pos[done][None, :, :], axis=2), axis=1)
    out = patch_of.copy()
    out[todo] = patch_of[done[nn]]
    return out


def _point_normals(pos: np.ndarray, idx: np.ndarray, spacing: float, k: int = 10) -> np.ndarray:
    """Per-point normals from a local PCA, oriented away from the neighbourhood
    centroid (a surface point sits on the outer side of its neighbourhood)."""
    from gsblender.core import gpu

    pts = pos[idx]
    kk = min(k + 1, len(pts))
    _d, nn = gpu.knn(pts, pts, kk)
    nb = pts[np.asarray(nn, dtype=np.int64)]
    c = nb.mean(1)
    q = nb - c[:, None, :]
    cov = np.einsum("mki,mkj->mij", q, q) / max(kk, 1)
    _w, vec = np.linalg.eigh(cov)
    nrm = vec[:, :, 0]
    flip = np.sum(nrm * (pts - c), axis=1) < 0
    nrm[flip] *= -1
    return nrm


def _face_labels(base: np.ndarray, pn: np.ndarray, live_rows: np.ndarray) -> np.ndarray:
    """Split a connected piece into flat faces where its normals point two ways.

    ``pn`` holds one normal per *live* row; ``base`` is indexed by row.  A
    piece's normals are the rows of ``pn``; a dominant axis ``d`` (largest
    eigenvalue of the mean outer product) separates the points on one side of
    the surface from the points on the other.  A piece with no such split (a
    sphere, a closed shell) stays whole.
    """
    out = base.copy()
    lab_rows = base >= 0
    nxt = int(base.max(initial=-1)) + 1
    pn_row = np.full((len(base), 3), 0.0)
    pn_row[live_rows] = pn
    for comp in np.unique(base[lab_rows]):
        rows = np.flatnonzero(base == comp)
        if rows.size < 16:
            continue
        nrm = pn_row[rows]
        M = np.einsum("ki,kj->ij", nrm, nrm) / len(nrm)
        w, v = np.linalg.eigh(M)
        axis = v[:, -1]
        side = np.sum(nrm * axis, axis=1)
        weak = np.abs(side) < 0.55
        if weak.mean() < 0.06:
            continue
        out[rows[side >= 0]] = nxt
        nxt += 1
    return out


def _merge_small(lab: np.ndarray, live: np.ndarray, min_size: int) -> np.ndarray:
    """Unlabel pieces that cover fewer than ``min_size`` live rows; they join a
    neighbour in ``_fill_from_neighbours``."""
    out = lab.copy()
    counts = np.bincount(out[live & (out >= 0)])
    big = {int(c): None for c in np.flatnonzero(counts >= min_size)}
    if not big:
        return out
    for c in np.flatnonzero(counts):
        if c in big:
            continue
        if True:
            out[out == c] = -1
    return out


def _fill_from_neighbours(patch_of: np.ndarray, pos: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Give every row without a label the label of the nearest labelled row."""
    todo = np.flatnonzero(live & (patch_of < 0))
    if not todo.size:
        return patch_of
    done = np.flatnonzero(patch_of >= 0)
    if not done.size:
        return patch_of
    try:
        from scipy.spatial import cKDTree

        _d, nn = cKDTree(pos[done]).query(pos[todo], k=1)
    except ImportError:  # pragma: no cover
        nn = np.argmin(np.linalg.norm(pos[todo][:, None, :] - pos[done][None, :, :], axis=2), axis=1)
    out = patch_of.copy()
    out[todo] = patch_of[done[nn]]
    return out




def _smooth_against_cells(patch: np.ndarray, cells: np.ndarray, label_of_cell: np.ndarray,
                          idx: np.ndarray) -> np.ndarray:
    """Let a cell override a point only where the cell is certain: its winning
    piece holds at least half of the cell's points.  A gaussian of a thin board
    shares a cell with its other side; there the point keeps its own piece."""
    if len(patch) == 0:
        return patch
    ncell = len(label_of_cell)
    win = label_of_cell[cells]
    agree = np.zeros(ncell)
    tot = np.zeros(ncell)
    np.add.at(tot, cells, 1.0)
    np.add.at(agree, cells, (win == patch) & (win >= 0))
    sure = (win >= 0) & (agree[cells] >= 0.5 * np.maximum(tot[cells], 1))
    out = patch.copy()
    out[sure] = win[sure]
    return out


def _texture_key(xyz: np.ndarray) -> str:
    """A readable hanging-on name for a part from its shape: how flat it is and
    how it leans.  ``flat`` boards, ``plate`` for a thin slab, ``pillar`` for a
    vertical bar, ``slab`` for a squat lump, ``blob`` for the rest — parts that
    look alike share the word, so their texture group is the same."""
    if len(xyz) < 4:
        return "part"
    c = xyz - xyz.mean(0)
    w, v = np.linalg.eigh(c.T @ c / max(len(xyz) - 1, 1))
    order = np.argsort(w)[::-1]
    w = np.maximum(w[order], 1e-12)
    thin = w[2] / max(w[1], 1e-12)
    flat = w[1] / max(w[0], 1e-12)
    up = abs(float(v[:, order[0]][2]))
    if thin > 0.4:
        return "blob"
    if flat < 0.25 and up < 0.5:
        return "flat"
    if flat < 0.3:
        return "pillar"
    return "slab"


def _target_resample(target: np.ndarray, radius: float, limit: int = 4000) -> np.ndarray:
    """The seed points the covered fraction is measured against (resampled so a
    dense one-part cloud does not outvote a sparse one)."""
    if len(target) <= limit:
        return target
    step = max(1, len(target) // limit)
    return target[::step]
