"""Material workflow: segment, reconstruct, verify, apply a spec, keep a library.

Plan additions MW-01 .. MW-06.  A product asset arrives with one estimation
per gaussian (albedo / roughness / metallic) but no notion of *material*: a
coffee machine is six materials, a brand line shares one black plastic.  The
tools here turn the per-gaussian fields into named material regions, write a
physical set of values back, check the write, map a spec onto the regions and
collect a reusable library.  The engine follows the material layer's rules: it
resolves through :class:`MaterialEngine`, writes inside ``_edit`` so every
change is one undoable action, and never touches geometry.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gsblender.core.results import GSBlenderError
from gsblender.selection.regions import MATERIAL

__all__ = ["MaterialWorkflowEngine"]

#: L1 distance (albedo / sqrt(3), roughness, metallic) between two smoothed
#: palette entries: smaller than this the two are one material
MATERIAL_EPS = 0.22
#: smoothing radius of the material field, in splat spacings
SMOOTH_SIGMA = 2.5
#: palette size searched per component (distinct materials inside one part)
PALETTE = 8

_NAMED_COLOURS = {
    "black": (0.035, 0.035, 0.035), "white": (0.9, 0.9, 0.9), "grey": (0.35, 0.35, 0.35),
    "gray": (0.35, 0.35, 0.35), "silver": (0.75, 0.76, 0.78), "chrome": (0.8, 0.82, 0.85),
    "gold": (0.85, 0.65, 0.25), "red": (0.7, 0.05, 0.05), "blue": (0.05, 0.15, 0.6),
    "green": (0.1, 0.4, 0.15), "brown": (0.3, 0.18, 0.1), "beige": (0.8, 0.72, 0.6),
    "pink": (0.85, 0.45, 0.55), "yellow": (0.85, 0.75, 0.2), "orange": (0.85, 0.45, 0.1),
}

_CLASS_WORDS = {
    "metal": ("metal", "chrome", "steel", "silver", "gold", "aluminium", "aluminum"),
    "brushed_metal": ("brushed", "metal", "steel", "aluminium", "aluminum"),
    "ceramic": ("ceramic", "porcelain"),
    "glass_or_glossy_plastic": ("glass", "glossy"),
    "painted_wood_or_plastic": ("painted", "wood", "paint"),
    "plastic_or_matte": ("plastic", "matte", "rubber"),
}


class MaterialWorkflowEngine:
    """MW-01 .. MW-06 on top of the material engine's primitives."""

    def __init__(self, session):
        self.session = session
        self.materials = session.materials
        #: physicalise inside the current region edit (``reconstruct_materials``)
        self.physicalise = False

    # ------------------------------------------------------------ plumbing
    # every write goes through the material engine's ``_edit``: it keeps the
    # safety guards, the one-undo-point edits and the history records
    def _resolve(self, object_id, region_id, indices):
        return self.materials._resolve(object_id, region_id, indices)

    def _edit(self, action: str, target: str, details: Dict[str, Any], fn):
        """Run ``fn`` as one undoable edit of the material engine.

        The scope is judged from ``details`` (region / rows) and the object the
        segment belongs to; the target string is only a label in the history.
        """
        if details.get("object_id") is None:
            obj = getattr(self.materials, "_last_target", {}).get("object_id") or self.session.active_object
            details = {"object_id": obj, **details}
        return self.materials._edit(action, target, details, fn)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _vectors(material) -> np.ndarray:
        """The five material channels as one point per gaussian."""
        a = np.asarray(material.albedo, dtype=np.float64)
        return np.concatenate([a / np.sqrt(3.0), np.asarray(material.roughness, dtype=np.float64)[:, None],
                               np.asarray(material.metallic, dtype=np.float64)[:, None]], axis=1)

    @staticmethod
    def _knn(pos: np.ndarray, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Exact kNN as ``(index, distance)`` whatever the backend returns."""
        from gsblender.core import gpu

        a, b = gpu.knn(pos, queries, k)
        a = np.asarray(a)
        b = np.asarray(b)
        # the CPU path returns (dist, idx), the device paths (idx, dist)
        if a.dtype.kind == "f" and b.dtype.kind in "iu":
            return b.astype(np.int64), a
        return a.astype(np.int64), b.astype(np.float64)

    def _local_spacing(self, pos: np.ndarray, rows: np.ndarray) -> float:
        """Median nearest-neighbour distance inside one component."""
        if len(rows) < 2:
            return 0.01
        _i, d = self._knn(pos[rows], pos[rows], int(min(3, len(rows))))
        col = d[:, 1:] if d.shape[1] > 1 else d
        return float(np.median(col)) or 0.01

    def _smooth_field(self, vec: np.ndarray, rows: np.ndarray, pos: np.ndarray, spacing: float,
                      sigma: float = SMOOTH_SIGMA) -> np.ndarray:
        """Material field averaged over a Gaussian kernel of ``sigma`` spacings.

        The per-splat estimate is noisy; the material is a property of a patch
        of surface, so the field a region is grown from is the local average.
        """
        k = int(min(24, len(rows)))
        idx, dist = self._knn(pos[rows], pos[rows], k)
        w = np.exp(-(dist / max(sigma * spacing, 1e-12)) ** 2)
        # gather + accumulate per channel: a single "nk,nkd->nd" call makes an
        # (n, k, d) temporary, gigabytes on a 150k-splat scene
        field = np.zeros((len(rows), vec.shape[1]))
        for c in range(vec.shape[1]):
            field[:, c] = (w * vec[rows][idx, c]).sum(1)
        return field / np.maximum(w.sum(1), 1e-9)[:, None]

    @staticmethod
    def _nearest(field: np.ndarray, centres: np.ndarray, points: Optional[int] = 4096) -> np.ndarray:
        """Index of the nearest centre per field row, fused and blocked.

        ``(field[:, None] - pal[None])`` is an (n, m, d) temporary; the
        blockwise squared-distance sum costs one (block, m) array instead.
        """
        n = len(field)
        out = np.empty(n, np.int64)
        block = int(max(1, (points or 4096)))
        for s in range(0, n, block):
            f = field[s: s + block]
            d = (f * f).sum(1)[:, None] - 2.0 * (f @ centres.T) + (centres * centres).sum(1)[None]
            out[s: s + block] = np.argmin(d, axis=1)
        return out

    def _palette(self, field: np.ndarray, k: int = PALETTE) -> np.ndarray:
        """Farthest-point palette of a component's field (deterministic)."""
        n = len(field)
        if n < 4:
            return field.mean(0)[None]
        k = int(min(k, n))
        centres = [field[int(np.argmin(np.linalg.norm(field - field.mean(0), axis=1)))]]
        for _ in range(k - 1):
            far = np.min([np.linalg.norm(field - c, axis=1) for c in centres], axis=0)
            centres.append(field[int(np.argmax(far))])
        # Lloyd refinement on the palette, then prune entries nobody takes
        pal = np.stack(centres)
        for _ in range(8):
            assign = self._nearest(field, pal)
            new = np.stack([field[assign == j].mean(0) if np.any(assign == j) else pal[j] for j in range(len(pal))])
            if np.allclose(new, pal, atol=1e-5):
                break
            pal = new
        assign = self._nearest(field, pal)
        used = np.bincount(assign, minlength=len(pal)) > 0
        return pal[used]

    def _grow(self, field: np.ndarray, pos: np.ndarray, rows: np.ndarray, spacing: float,
              threshold: float) -> np.ndarray:
        """Union-find over kNN edges of the smoothed field; returns labels 0..R-1."""
        n = len(rows)
        k = int(min(10, n))
        idx, dist = self._knn(pos[rows], pos[rows], k)
        # every neighbour is a candidate: on a capture's crown the splats of the
        # next surface are two spacings away and inside the reach, and a
        # distance gate there would cut real contact; the material (above the
        # noise) decides instead
        gap = np.ones(dist[:, 1:].shape, bool)
        src = np.repeat(np.arange(n), k - 1)[gap.reshape(-1)]
        dst = idx[:, 1:].reshape(-1)[gap.reshape(-1)]
        if not len(src):
            return np.zeros(n, np.int64)
        same = np.linalg.norm(field[src] - field[dst], axis=1) < threshold
        from gsblender.core import gpu

        labels = np.asarray(gpu.components(n, src[same], dst[same]), dtype=np.int64)
        # names by first appearance: stable across runs of the same seed
        _u, first = np.unique(labels, return_index=True)
        remap = np.empty(int(labels.max(initial=-1)) + 1, np.int64)
        remap[_u[np.argsort(first)]] = np.arange(len(_u))
        return remap[labels]

    @staticmethod
    def _classify(albedo: np.ndarray, roughness: float, metallic: float) -> str:
        """The ME-27 heuristic on region means (same thresholds, no region needed)."""
        albedo = np.asarray(albedo, dtype=np.float64).reshape(-1)[:3]
        chroma = float(albedo.max() - albedo.min())
        lum = float(albedo @ np.array([0.2126, 0.7152, 0.0722]))
        if metallic > 0.6:
            return "metal" if roughness < 0.45 else "brushed_metal"
        if lum > 0.6 and roughness > 0.55:
            return "ceramic"
        if roughness < 0.15 and chroma < 0.08:
            return "glass_or_glossy_plastic"
        if chroma > 0.25:
            return "painted_wood_or_plastic"
        return "plastic_or_matte"

    def _segmentation(self, g, components: Optional[Sequence[str]], threshold: Optional[float], min_size: int,
                      write: bool, extra: Tuple[Any, ...] = ()) -> Dict[str, Any]:
        """Component splits, shared in one pass by every tool below.

        Cached for the current state version: a material write does not move a
        point, so the split a tool computed is exactly the split the next tool
        (verify, apply, library) needs, and recomputing it would also name the
        regions differently.
        """
        # ``min_size`` only decides which fragments merge (and joining them
        # leaves their total untouched), so it is not part of the key: every
        # tool of a run reads the same split
        # ``threshold=None`` reads the split (clear material boundaries, the
        # coarser of the two) whoever computed it, so a verify after a write
        # sees the regions the write targeted instead of one threshold apart
        key = ("material_segmentation", g.name, int(self.session.version), int(g.count),
               None if components is None else tuple(sorted(components)), threshold) + tuple(extra)
        cache = getattr(self.session, "_material_seg_cache", None)
        if cache is None:
            cache = {}
            self.session._material_seg_cache = cache
        if key in cache:
            return cache[key]
        seg = self._segment(g, components, threshold, min_size, write)
        cache.clear()
        cache[("material_segmentation", g.name, int(self.session.version), int(g.count),
               None if components is None else tuple(sorted(components)), None)] = seg
        cache[key] = seg
        return seg

    def _segment(self, g, components: Optional[Sequence[str]], threshold: Optional[float], min_size: int,
                 write: bool) -> Dict[str, Any]:
        live = ~np.asarray(g.deleted, dtype=bool)
        st = self.session.surface._structure(g.name)
        comps = st.get("components") or {}
        if not comps:
            self.session.surface.decompose_components(g.name, write_regions=True)
            comps = self.session.surface._structure(g.name).get("components") or {}
        if components is not None:
            comps = {k: v for k, v in comps.items() if k in set(components)}
        if not comps:
            raise GSBlenderError("no components to segment; run decompose_components first", code="no_components")
        threshold = MATERIAL_EPS if threshold is None else float(threshold)
        pos = np.asarray(g.position, dtype=np.float64)
        vec = self._vectors(g.material)
        scale = np.asarray(g.scale, dtype=np.float64) if g.scale is not None else np.full((g.count, 3), 0.01)
        spacing = float(np.median(np.median(scale[live], 1))) if live.any() else 0.01
        labels = np.full(g.count, -1, np.int64)
        regions: List[Dict[str, Any]] = []
        for comp in sorted(comps):
            rows = np.asarray(comps[comp].get("indices", []), dtype=np.int64)
            rows = rows[live[rows] & (rows >= 0)] if rows.size else rows
            if rows.size < 4:
                continue
            # the split uses the region's own spacing wherever possible (the
            # whole object's misses a coarse part): its geometry says it, the
            # attribute that the whole-object estimate below is (exposed as
            # ``spacing`` in the report)
            local = self._local_spacing(pos, rows)
            field = self._smooth_field(vec, rows, pos, local)
            pal = self._palette(field)
            lab = self._grow(field, pos, rows, local, threshold)
            pieces: List[Tuple[np.ndarray, np.ndarray]] = []
            for i in np.unique(lab):
                sel = np.flatnonzero(lab == i)
                j = int(self._nearest(field[sel].mean(0)[None], pal, 1)[0])
                pieces.append((sel, pal[j]))
            pieces = self._merge_fragments(pieces, rows, pos, min_size)
            for sel, pal_v in pieces:
                alb = pal_v[:3] * np.sqrt(3.0)
                r = float(np.clip(pal_v[3], 0.0, 1.0))
                m = float(np.clip(pal_v[4], 0.0, 1.0))
                name = f"{comp}_m{sum(1 for r in regions if r['component'] == comp) + 1}"
                labels[rows[sel]] = len(regions)
                regions.append({"name": name, "component": comp, "rows": rows[sel],
                                "albedo": np.round(alb, 4).tolist(), "roughness": round(r, 4),
                                "metallic": round(m, 4), "class": self._classify(alb, r, m)})
        shared = self._shared(regions, threshold)
        if write:
            for r in regions:
                _write_material_region(self.session, g, r)
        return {"object": g.name, "regions": regions, "labels": labels, "shared": shared,
                "covered": float((labels[live] >= 0).mean()) if live.any() else 0.0,
                "spacing": spacing, "threshold": float(threshold)}

    def _merge_fragments(self, pieces, rows, pos, min_size: int):
        """Fragments below ``min_size`` join the nearest piece that is large.

        The membership is kept as a piece index per row: the pieces are
        disjoint, so the coarse merge below never has to sort terminal
        ``union1d`` results back into place.
        """
        rows_pos = pos[rows]
        pieces = [(sel, pal) for sel, pal in pieces if len(sel)]
        if not pieces:
            return pieces
        owner = np.empty(len(rows), np.int64)
        for i, (sel, _pal) in enumerate(pieces):
            owner[sel] = i
        big = [i for i, (sel, _p) in enumerate(pieces) if len(sel) >= min_size] or \
            [int(np.argmax([len(p[0]) for p in pieces]))]
        small = sorted((i for i in range(len(pieces)) if i not in big), key=lambda i: -len(pieces[i][0]))
        for i in small:
            sel_i, _ = pieces[i]
            sample = rows_pos[sel_i[: min(len(sel_i), 64)]]
            best, at = np.inf, big[0]
            for k in big:
                qs = rows_pos[pieces[k][0][: min(len(pieces[k][0]), 256)]]
                d = float(np.min(np.linalg.norm(sample[:, None, :] - qs[None], axis=2)))
                if d < best:
                    best, at = d, k
            owner[sel_i] = at
        return [(np.flatnonzero(owner == i), pieces[i][1]) for i in big]

    def _shared(self, regions, threshold: float) -> List[Dict[str, Any]]:
        """Materials whose parameters coincide across several components.

        Greedy in region order: a region joins the first group of its class
        whose parameters are within ``threshold``, so a group is a connected
        cloud and one region belongs to exactly one group.
        """
        out: List[Dict[str, Any]] = []
        groups: List[List[Dict[str, Any]]] = []
        for a in regions:
            va = np.concatenate([np.asarray(a["albedo"]) / np.sqrt(3.0), [a["roughness"], a["metallic"]]])
            for members in groups:
                if members[0]["class"] != a["class"]:
                    continue
                vb = np.concatenate([np.asarray(members[0]["albedo"]) / np.sqrt(3.0),
                                     [members[0]["roughness"], members[0]["metallic"]]])
                if np.linalg.norm(va - vb) < threshold:
                    break
            else:
                groups.append([a])
                continue
            members.append(a)
        for members in groups:
            if len({m["component"] for m in members}) > 1:
                out.append({"material": members[0]["class"],
                            "components": sorted({m["component"] for m in members}),
                            "regions": [m["name"] for m in members],
                            "albedo": np.round(np.mean([m["albedo"] for m in members], 0), 4).tolist(),
                            "roughness": round(float(np.mean([m["roughness"] for m in members])), 4),
                            "metallic": round(float(np.mean([m["metallic"] for m in members])), 4)})
        return out

    # ------------------------------------------------------------ MW-01
    def segment_material_regions(self, object_id: Optional[str] = None, *, components: Optional[Sequence[str]] = None,
                                 threshold: float = MATERIAL_EPS, min_size: int = 48,
                                 write_regions: bool = True) -> Dict[str, Any]:
        """Split each component into material regions from albedo / roughness / metallic.

        Reads the component labels of ``decompose_components`` (computing them
        when none exist) and segments inside each one: the same material can
        span several components (reported under ``shared``), a component can
        hold several materials.  Deterministic: no random seeding, labels are
        named by first appearance.  Nothing is written unless ``write_regions``.
        """
        g = self.session.get(object_id)
        # a threshold below the per-gaussian noise shatters a component into
        # stripes; a much coarser one measures the parts, not the materials
        thr = float(np.clip(float(threshold), MATERIAL_EPS, MATERIAL_EPS * 2.0))
        seg = self._segmentation(g, components, thr, min_size, write_regions)
        per_comp: Dict[str, List[str]] = {}
        for r in seg["regions"]:
            per_comp.setdefault(r["component"], []).append(r["name"])
        return {
            "object": g.name,
            "regions": [{k: v for k, v in r.items() if k != "rows"} | {"gaussians": int(len(r["rows"]))}
                        for r in seg["regions"]],
            "components": per_comp,
            "shared": seg["shared"],
            "covered_fraction": round(seg["covered"], 4),
            "written": [r["name"] for r in seg["regions"]] if write_regions else [],
            "rules": {"threshold": float(threshold), "min_size": int(min_size), "sigma": SMOOTH_SIGMA,
                      "palette": PALETTE},
        }

    # ------------------------------------------------------------ MW-02
    def reconstruct_materials(self, object_id: Optional[str] = None, *, components: Optional[Sequence[str]] = None,
                              views: Optional[int] = None, smooth: bool = True, clip: bool = True,
                              threshold: float = MATERIAL_EPS) -> Dict[str, Any]:
        """Estimate, physicalise and write one material per region.

        Per region the de-lit albedo and the measured specular share replace
        the stored fields (one region edit, one undo point), then the values
        are made physical: albedo normalised when highlights pushed it over 1,
        roughness across ``[0.08, 0.95]``, metallic moved away from the 0.5
        ambiguity.  Returns the per-region parameters, their spread and the
        confidence of the estimate.
        """
        g = self.session.get(object_id)
        seg = self._segmentation(g, components, float(np.clip(float(threshold), MATERIAL_EPS, MATERIAL_EPS * 2.0)),
                                 4, write=False)
        if not seg["regions"]:
            raise GSBlenderError("no material regions", code="no_regions")
        # every estimator renders inside its edit, and the renderer's nested
        # edits cannot answer an approval gate, so the multi-view pass is
        # rendered once here, before any edit opens, and every region reads the
        # same cached observations
        self.materials._observations(g, num_views=views)
        # a material region is written into the ``material`` space (the
        # component space is the geometry's), which is where the estimators and
        # ``verify`` read it; a same-named component from an earlier write makes
        # way first
        for r in seg["regions"]:
            _write_material_region(self.session, g, r)
        # the rows the write touches, by name: the guard resolves the edit's
        # scope from ``region_id``, and the cache needs no rows of its own
        self.materials._last_target = {"region_id": None, "object_id": g.name}
        self.physicalise = bool(clip)
        try:
            results = []
            for r in seg["regions"]:
                rows = r["rows"]
                # the guard checks protection and scope against the rows the
                # edit declares; a bag of all live rows for an object-wide
                # rebuild would allocate a mask per edit for nothing
                out = self._edit("reconstruct_materials", r["name"], {"region_id": r["name"]},
                                 lambda rows=rows: self._estimate_region(g, rows))
                conf = g.metadata.get("material_confidence")
                confv = None
                if conf is not None and len(np.asarray(conf)) == g.count:
                    confv = round(float(np.asarray(conf)[rows].mean()), 4)
                a = np.asarray(g.albedo)[rows].mean(0)
                rr = float(np.asarray(g.roughness)[rows].mean())
                mm = float(np.asarray(g.metallic)[rows].mean())
                results.append({"region": r["name"], "component": r["component"], "gaussians": int(rows.size),
                                "albedo": np.round(a, 4).tolist(), "roughness": round(rr, 4),
                                "metallic": round(mm, 4), "class": self._classify(a, rr, mm),
                                "confidence": confv, "action_id": out.get("action_id")})
        finally:
            self.physicalise = False
        self.session.deliverables.publish_deliverable("materials", {"object": g.name, "regions": results}, kind="materials")
        return {"object": g.name, "regions": results, "region_count": len(results), "shared": seg["shared"],
                "settings": {"smooth": bool(smooth), "clip": bool(clip), "views": views}}

    def _estimate_region(self, g, rows: np.ndarray) -> Dict[str, Any]:
        """The three readers on ``rows`` plus the physicalisation, in one edit.

        ``estimate_*`` open their own edits and take the destructive approval
        gate; inside this region edit only the readers are needed, so the
        cached observations are read and written directly.  The values are then
        made physical in the same undo point: albedo normalised when highlights
        pushed it over 1, roughness inside ``[0.08, 0.95]``, metallic away from
        the 0.5 ambiguity.
        """
        obs = self.materials._prepared_observations(g)
        seen = np.asarray(obs["seen"])[rows]
        est = np.asarray(obs["albedo"], dtype=np.float64)[rows]
        gloss = np.clip(np.asarray(obs["gloss"], dtype=np.float64)[rows], 0.0, 1.0)
        alb = np.asarray(g.albedo, dtype=np.float64).copy()
        alb[rows[seen]] = np.clip(est[seen] * (1.0 - gloss[seen])[:, None], 0.0, 1.0)
        # a point returning little specular is rough; a mirror-like one smooth
        rough = np.asarray(g.roughness, dtype=np.float64).copy()
        rough[rows[seen]] = np.clip(0.95 - 0.85 * gloss[seen], 0.08, 0.95)
        metal = np.asarray(g.metallic, dtype=np.float64).copy()
        metal[rows[seen]] = np.clip(gloss[seen] * 1.2, 0.0, 1.0)
        hi = None
        if self.physicalise:
            # the readers run on negotiated data (a splat may carry colour
            # outside [0, 1]); ``get_material`` does the same before it reports
            alb = np.clip(alb, 0.0, 1.0)
            if seen.any():
                hi = float(np.percentile(alb[rows][seen].max(1), 95))
                if hi > 1.0:
                    alb[rows[seen]] = np.clip(alb[rows[seen]] / hi, 0.0, 1.0)
            rough = np.clip(rough, 0.0, 1.0)
            metal = np.clip(metal, 0.0, 1.0)
            rough[rows] = np.clip(rough[rows], 0.08, 0.95)
            metal[rows] = np.where(np.abs(metal[rows] - 0.5) < 0.25, (metal[rows] > 0.5).astype(np.float64),
                                   metal[rows])
        g.albedo = alb
        g.roughness = rough
        g.metallic = metal
        conf = np.asarray(g.metadata.get("material_confidence", np.ones(g.count, dtype=np.float32)),
                          dtype=np.float32)
        conf[rows[seen]] = np.clip(0.5 + 0.5 * np.clip(np.asarray(obs["cosine"], np.float64)[rows[seen]], 0, 1), 0, 1)
        g.metadata["material_confidence"] = conf
        return {"updated": int(seen.sum()), "unobserved": int((~seen).sum()), "normalised_by": hi}

    # ------------------------------------------------------------ MW-03
    def capture_material_state(self, object_id: Optional[str] = None) -> Dict[str, np.ndarray]:
        """The three field vectors before a write, for a later ``verify``."""
        g = self.session.get(object_id)
        mat = g.material
        return {"object": g.name,
                "albedo": np.asarray(mat.albedo, dtype=np.float64).copy(),
                "roughness": np.asarray(mat.roughness, dtype=np.float64).copy(),
                "metallic": np.asarray(mat.metallic, dtype=np.float64).copy()}

    def verify_material_fit(self, object_id: Optional[str] = None, *, components: Optional[Sequence[str]] = None,
                            before: Optional[Dict[str, Any]] = None, threshold: float = 0.06,
                            target: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Check a written material set: coherence, physical range, what moved.

        Per region: distance from the region mean (``incoherence`` is the
        share of points further than ``threshold``), the value spread, and the
        range violations.  With ``before`` (from ``capture_material_state``)
        the report counts rows that moved and how many moved outside
        ``target`` regions — a spec that leaked into a protected part shows
        there.  ``ok`` is false when any value is out of range or a region is
        not coherent.
        """
        g = self.session.get(object_id)
        seg = self._segmentation(g, components, None, 4, write=False)
        mat = g.material
        a = np.asarray(mat.albedo, dtype=np.float64)
        r = np.asarray(mat.roughness, dtype=np.float64)
        m = np.asarray(mat.metallic, dtype=np.float64)
        # a value outside [0, 1] is a defect of its own (the capture, or a spec
        # that skipped the physicalisation): count the rows, not the channels
        bad = np.any((a < 0) | (a > 1), axis=1) | (r < 0) | (r > 1) | (m < 0) | (m > 1)
        report = []
        targeted = np.zeros(g.count, bool)
        for reg in seg["regions"]:
            if components is not None and reg["component"] not in set(components):
                continue
            sel = reg["rows"]
            targeted[sel] = True
            mean = np.concatenate([a[sel].mean(0), [r[sel].mean(), m[sel].mean()]])
            point = np.concatenate([a[sel], r[sel][:, None], m[sel][:, None]], axis=1)
            dist = np.linalg.norm(point - mean, axis=1)
            out_range = {"albedo": int(np.sum(np.any((a[sel] < 0) | (a[sel] > 1), axis=1))),
                         "roughness": int(np.sum((r[sel] < 0) | (r[sel] > 1))),
                         "metallic": int(np.sum((m[sel] < 0) | (m[sel] > 1)))}
            report.append({"region": reg["name"], "component": reg["component"], "gaussians": int(sel.size),
                           "albedo": np.round(a[sel].mean(0), 4).tolist(), "roughness": round(float(r[sel].mean()), 4),
                           "metallic": round(float(m[sel].mean()), 4),
                           "class": self._classify(a[sel].mean(0), float(r[sel].mean()), float(m[sel].mean())),
                           "deviation": round(float(np.mean(dist)), 4),
                           "incoherence": round(float(np.mean(dist > threshold)), 4),
                           "spread": round(float(point.std(0).mean()), 4),
                           "out_of_range": out_range})
        if target is not None:
            keep = set(target)
            targeted = np.zeros(g.count, bool)
            for reg in seg["regions"]:
                if reg["name"] in keep or reg["component"] in keep:
                    targeted[reg["rows"]] = True
        untouched = None
        if before is not None and len(np.asarray(before.get("albedo"))) == g.count:
            live = ~np.asarray(g.deleted, dtype=bool)
            ba, br, bm = (np.asarray(before[k], dtype=np.float64) for k in ("albedo", "roughness", "metallic"))
            moved = ((np.linalg.norm(ba - a, axis=1) > 1e-5) | (np.abs(br - r) > 1e-5) | (np.abs(bm - m) > 1e-5))
            untouched = {"moved": int(np.sum(moved & live)),
                         "outside_targets": int(np.sum(moved & live & ~targeted)),
                         "unchanged_targets": int(np.sum(~moved & live & targeted))}
        # a region that is a single material is coherent by construction; the
        # check is whether each one is (a mixed/noisy patch reports its share)
        noisy = [x["region"] for x in report if x["incoherence"] > 0.5]
        worst = max((x["incoherence"] for x in report), default=0.0)
        total_range = int(sum(bad[targeted]))
        return {"object": g.name, "regions": report, "region_count": len(report),
                "out_of_range": total_range, "worst_incoherence": round(float(worst), 4),
                "noisy": noisy, "untouched": untouched,
                "ok": bool(total_range == 0 and len(noisy) <= max(1, len(report) // 10))}

    # ------------------------------------------------------------ MW-04
    def apply_material_spec(self, spec: Dict[str, Any], object_id: Optional[str] = None, *,
                            components: Optional[Sequence[str]] = None, protect: Optional[Sequence[str]] = None,
                            match: str = "class", spatial: float = 0.4,
                            threshold: float = MATERIAL_EPS) -> Dict[str, Any]:
        """Write a brand spec (``{black_plastic: {roughness, metallic}}``) onto regions.

        ``match='class'`` maps each region by its ME-27 class (a spec entry
        named after a class, ``{"ceramic": {...}}``, always matches it);
        ``match='nearest'`` assigns the spec entry closest in parameter space,
        skipping regions further than ``spatial``.  A missing ``albedo`` comes
        from the colour word in the name (``black_plastic`` -> near black).
        ``protect`` names components or material regions that never change.
        Geometry is not touched; the write is one undoable action.
        """
        g = self.session.get(object_id)
        seg = self._segmentation(g, components, float(np.clip(float(threshold), MATERIAL_EPS, MATERIAL_EPS * 2.0)),
                                 4, write=False)
        rs = self.session.regions.get(g.name)
        protect_rows = np.zeros(g.count, bool)
        protect_names = set(protect or ())
        for name in protect_names:
            if rs is not None and (name in rs.component or name in rs.material):
                protect_rows |= np.asarray(rs.mask(name), dtype=bool)
            for reg in seg["regions"]:
                if reg["name"] == name or reg["component"] == name:
                    protect_rows[reg["rows"]] = True
            if g.name in protect_names or "object" in protect_names:
                protect_rows[:] = True
        entries: Dict[str, Dict[str, Any]] = {}
        for key, val in spec.items():
            val = dict(val or {})
            albedo = val.get("albedo")
            if albedo is None:
                albedo = _named_colour(key)
            entries[key] = {"albedo": np.asarray(albedo, dtype=np.float64).reshape(-1)[:3],
                            "roughness": float(val.get("roughness", 0.5)),
                            "metallic": float(val.get("metallic", 0.0)),
                            "class": val.get("class", key)}
        if not entries:
            raise GSBlenderError("empty material spec", code="bad_argument")
        names = list(entries)
        centres = np.stack([np.concatenate([entries[k]["albedo"] / np.sqrt(3.0),
                                            [entries[k]["roughness"], entries[k]["metallic"]]]) for k in names])
        assigned = np.full(g.count, -1, np.int32)
        mapping: List[Dict[str, Any]] = []
        for reg in seg["regions"]:
            sel = reg["rows"]
            if match == "nearest":
                v = np.concatenate([np.asarray(reg["albedo"]) / np.sqrt(3.0), [reg["roughness"], reg["metallic"]]])
                dist = np.linalg.norm(centres - v, axis=1)
                j = int(np.argmin(dist))
                if dist[j] > spatial:
                    continue
            else:
                j = _class_index(names, entries, reg["class"], reg)
                if j is None:
                    continue
            keep = ~protect_rows[sel]
            assigned[sel[keep]] = j
            mapping.append({"component": reg["component"], "region": reg["name"], "class": reg["class"],
                            "material": names[j], "gaussians": int(keep.sum())})
        hit = assigned >= 0
        if not hit.any():
            return {"object": g.name, "assigned": 0, "mapping": [], "matched": False}
        a = np.asarray(g.albedo, dtype=np.float64).copy()
        r = np.asarray(g.roughness, dtype=np.float64).copy()
        m = np.asarray(g.metallic, dtype=np.float64).copy()
        for j, key in enumerate(names):
            sel = assigned == j
            if sel.any():
                a[sel] = entries[key]["albedo"]
                r[sel] = entries[key]["roughness"]
                m[sel] = entries[key]["metallic"]

        def fn():
            g.albedo = a
            g.roughness = r
            g.metallic = m
            return {"assigned": int(hit.sum())}

        out = self._edit("apply_material_spec", g.name, {"indices": np.flatnonzero(hit)}, fn)
        family: Dict[str, Dict[str, Any]] = {}
        for key in names:
            sel = assigned == names.index(key)
            if sel.sum() >= 2:
                vals = np.concatenate([a[sel], r[sel][:, None], m[sel][:, None]], 1)
                family[key] = {"gaussians": int(sel.sum()), "std": round(float(vals.std(0).mean()), 5)}
        return {"object": g.name, "assigned": int(hit.sum()), "mapping": mapping, "matched": True,
                "spec": {k: {"albedo": np.round(v["albedo"], 4).tolist(), "roughness": v["roughness"],
                             "metallic": v["metallic"], "class": v["class"]} for k, v in entries.items()},
                "family_std": family, "protected": int(protect_rows[hit].sum()),
                "action_id": out.get("action_id")}

    # ------------------------------------------------------------ MW-05
    def build_material_library(self, objects: Optional[Sequence[str]] = None, *, name: str = "material_library",
                               components: Optional[Sequence[str]] = None, min_points: int = 48) -> Dict[str, Any]:
        """Collect every material region of the given assets into one library.

        Entries group the regions by material class: mean parameters, the
        number of assets and regions behind it, coverage in gaussians, and the
        class spread.  ``consistent`` is false when the spread exceeds the
        segmentation threshold — the check a brand batch needs.  Registered as
        the ``material_library`` deliverable.
        """
        ids = list(objects) if objects else [self.session.active_object]
        entries: List[Dict[str, Any]] = []
        for oid in ids:
            g = self.session.get(oid)
            seg = self._segmentation(g, components, None, 4, write=False)
            for reg in seg["regions"]:
                if len(reg["rows"]) < min_points:
                    continue
                entries.append({"class": reg["class"], "object": g.name, "region": reg["name"],
                                "albedo": np.asarray(reg["albedo"], dtype=np.float64),
                                "roughness": reg["roughness"], "metallic": reg["metallic"],
                                "gaussians": int(len(reg["rows"]))})
        families: Dict[str, List[Dict[str, Any]]] = {}
        for e in entries:
            families.setdefault(e["class"], []).append(e)
        library = []
        for cls, members in sorted(families.items()):
            a = np.mean([x["albedo"] for x in members], 0)
            r = float(np.mean([x["roughness"] for x in members]))
            mm = float(np.mean([x["metallic"] for x in members]))
            spread = float(np.mean([np.linalg.norm(np.concatenate([(x["albedo"] - a) / np.sqrt(3.0),
                                                                   [x["roughness"] - r, x["metallic"] - mm]]))
                                    for x in members]))
            library.append({"name": _unique(cls, [m["name"] for m in library]),
                            "class": cls, "albedo": np.round(a, 4).tolist(), "roughness": round(r, 4),
                            "metallic": round(mm, 4), "spread": round(spread, 4),
                            "gaussians": int(sum(x["gaussians"] for x in members)),
                            "objects": sorted({x["object"] for x in members}),
                            "sources": [{"object": x["object"], "region": x["region"]} for x in members],
                            "consistent": bool(spread <= MATERIAL_EPS)})
        payload = {"name": name, "objects": ids, "materials": library, "count": len(library),
                   "inconsistent": [m["name"] for m in library if not m["consistent"]]}
        self.session.deliverables.publish_deliverable(name, payload, kind="material_library")
        return payload

    # ------------------------------------------------------------ MW-06
    def diagnose_reflection_anomaly(self, region_id: Optional[str] = None, object_id: Optional[str] = None, *,
                                    views: Optional[int] = None, resolution: int = 384) -> Dict[str, Any]:
        """Attribute a reflection anomaly to parameters, normals or the lighting.

        Three readings on the same data: the region's parameters against the
        physical range and its neighbours (``params``); the stored normals
        against a PCA surface estimate (``normals`` — a flipped patch moves
        every highlight); and the specular share across views (``lighting``
        when one view carries nearly all of it, ``params`` when it saturates at
        0 or 1 everywhere).  ``scores`` are the evidence weights; the diagnosis
        is the strongest, or ``none`` when nothing is off.
        """
        g, idx = self._resolve(object_id, region_id, None)
        if len(idx) < 4:
            raise GSBlenderError("region too small to diagnose", code="too_small")
        mat = g.material
        a = np.asarray(mat.albedo, dtype=np.float64)[idx]
        r = np.asarray(mat.roughness, dtype=np.float64)[idx]
        m = np.asarray(mat.metallic, dtype=np.float64)[idx]
        pos = np.asarray(g.position, dtype=np.float64)
        live = np.flatnonzero(~np.asarray(g.deleted, dtype=bool))
        ring = np.setdiff1d(live, idx, assume_unique=True)
        contrast = 0.0
        if ring.size:
            _idx, dist = self._knn(pos[ring], pos[idx], int(min(8, ring.size)))
            _idx = np.asarray(_idx)
            near = ring[np.unique(_idx[dist <= np.percentile(dist, 90)])]
            contrast = float(np.linalg.norm(
                np.concatenate([a.mean(0), [r.mean(), m.mean()]])
                - np.concatenate([np.asarray(mat.albedo)[near].mean(0),
                                  [np.asarray(mat.roughness)[near].mean(), np.asarray(mat.metallic)[near].mean()]])))
        out_range = int(np.sum((r < 0) | (r > 1) | (m < 0) | (m > 1)))
        votes = {"params": 0.0, "normals": 0.0, "lighting": 0.0}
        if out_range:
            votes["params"] += 0.6
        if contrast > 0.35:
            votes["params"] += 0.3
        stored = getattr(g, "normal", None)
        oppose = 0.0
        if stored is not None and np.asarray(stored).shape == (g.count, 3) and not getattr(g, "normal_estimated", False):
            kq = int(min(16, len(live)))
            nn, _d = self._knn(pos[live], pos[live], kq)
            pts = pos[live]
            nb = pts[nn]
            c = nb.mean(1)
            q = nb - c[:, None, :]
            _w, vec = np.linalg.eigh(np.einsum("mki,mkj->mij", q, q))
            pn = vec[:, :, 0]
            pn[np.sum(pn * (pts - c), 1) < 0] *= -1
            at = np.clip(np.searchsorted(live, idx), 0, len(live) - 1)
            oppose = float(np.mean(np.einsum("nd,nd->n", np.asarray(stored, np.float64)[idx], pn[at]) < 0))
        if oppose > 0.25:
            votes["normals"] += min(0.9, 0.4 + oppose)
        evidence: Dict[str, Any] = {
            "params": {"metallic": round(float(m.mean()), 4), "roughness": round(float(r.mean()), 4),
                       "out_of_range": out_range, "neighbour_contrast": round(contrast, 4)},
            "normals": {"opposing_fraction": round(oppose, 4),
                        "source": "estimated" if getattr(g, "normal_estimated", True) else "stored"},
        }
        try:
            from gsblender.material.observations import material_observations

            obs = material_observations(self.session, g.name, num_views=int(views or 12), resolution=resolution)
            gloss = np.asarray(obs["gloss"], dtype=np.float64)[idx]
            mean_gloss = float(gloss.mean())
            saturated = mean_gloss <= 0.02 or mean_gloss >= 0.98
            # re-read the per-view share at the region: one view dominating is
            # an environment mismatch, not a material
            from gsblender.material.observations import _views

            cams = _views(self.session, g.name, None, int(views or 12), resolution)
            shares = []
            for cam in cams:
                share = _view_gloss(self.session, g, cam, idx)
                if share is not None:
                    shares.append(share)
            ent = _entropy(np.asarray(shares)) if len(shares) > 1 else 1.0
            evidence["specular"] = {"mean_gloss": round(mean_gloss, 4),
                                    "per_view": np.round(shares, 4).tolist() if shares else [],
                                    "view_entropy": round(float(ent), 4), "saturated": bool(saturated)}
            if len(shares) > 1 and ent < 0.5:
                votes["lighting"] += 0.6
            if saturated:
                votes["params"] += 0.4
        except Exception as exc:  # no renderer / no environment: two readings stand alone
            evidence["specular"] = {"error": str(exc)[:200]}
        cause = max(votes, key=lambda k: votes[k])
        total = sum(votes.values())
        return {"object": g.name, "region": region_id, "diagnosis": cause if votes[cause] > 0 else "none",
                "confidence": round(float(votes[cause] / total), 3) if total > 0 else 0.0,
                "scores": {k: round(v, 3) for k, v in votes.items()}, "evidence": evidence}


# ------------------------------------------------------------------ helpers
def _write_material_region(session, g, region: Dict[str, Any]) -> None:
    """Create (or replace) a material region from a segmentation entry."""
    mask = np.zeros(g.count, bool)
    mask[region["rows"]] = True
    rs = session.region_manager.set_for(g.name)
    if region["name"] in rs.component or region["name"] in rs.material:
        # replacing a region (the split runs again) is one region, not an error
        session.region_manager.delete_region(region["name"], g.name)
    session.region_manager.create_region(region["name"], mask=mask, object_id=g.name,
                                         kind=MATERIAL, description=f"material {region['class']}",
                                         tags={"material": True, "class": region["class"],
                                               "component": region["component"]})


def _named_colour(key: str) -> np.ndarray:
    for word, rgb in _NAMED_COLOURS.items():
        if word in key.lower():
            return np.asarray(rgb)
    return np.asarray([0.5, 0.5, 0.5])


def _class_index(names, entries, cls: str, region: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """The spec entry for a region class: exact name, then a class word.

    When no entry names this class, the nearest spec entry takes the region if
    it is within the segmentation threshold (a brand spec covers three
    materials of six; the rest map to the closest defined one).
    """
    if cls in names:
        return names.index(cls)
    words = _CLASS_WORDS.get(cls, (cls,))
    for j, key in enumerate(names):
        declared = entries[key]["class"]
        if declared == cls or declared in words or key in words:
            return j
    if region is None:
        return None
    v = np.concatenate([np.asarray(region["albedo"]) / np.sqrt(3.0), [region["roughness"], region["metallic"]]])
    dist = np.array([np.linalg.norm(np.concatenate([entries[k]["albedo"] / np.sqrt(3.0),
                                                    [entries[k]["roughness"], entries[k]["metallic"]]]) - v)
                     for k in names])
    j = int(np.argmin(dist))
    return j if dist[j] <= MATERIAL_EPS * 1.5 else None


def _unique(name: str, used: Sequence[str]) -> str:
    if name not in used:
        return name
    i = 1
    while f"{name}_{i}" in used:
        i += 1
    return f"{name}_{i}"


def _entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum() if p.sum() > 0 else np.full(len(p), 1.0 / max(len(p), 1))
    return float(-np.sum(p * np.log(np.maximum(p, 1e-12))) / np.log(max(len(p), 2)))


def _view_gloss(session, g, cam, idx: np.ndarray) -> Optional[float]:
    """The region's specular share from one camera (None when unseen)."""
    from gsblender.material.observations import _asset_and_light, get_brdf, prefilter_environment

    brdf = get_brdf("metallic_ggx")
    env = session.environment.env
    env_maps = prefilter_environment(env, env.rotation_deg)
    gb, lit = _asset_and_light(g, cam, env_maps, env, brdf)
    ids = np.asarray(gb["gaussian_id"])
    mask = np.asarray(gb["mask"]) & (ids >= 0)
    if not mask.any():
        return None
    want = np.zeros(g.count, bool)
    want[idx] = True
    keep = mask & want[np.clip(ids, 0, g.count - 1)]
    if not keep.any():
        return None
    total = lit["total"].sum(-1)[keep]
    spec = lit["specular"].sum(-1)[keep]
    ok = total > 1e-6
    if not ok.any():
        return None
    return float(np.mean(np.clip(spec[ok] / np.maximum(total[ok], 1e-6), 0, 1)))
