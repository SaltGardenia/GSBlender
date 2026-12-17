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

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import hashlib

import numpy as np

from gsblender.core.results import GSBlenderError, pack_array, unpack_array
from gsblender.history.actions import OpRecord
from gsblender.selection.regions import MATERIAL

__all__ = ["MaterialWorkflowEngine", "ReferenceMatcher"]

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

#: RF-01: how heavily a recolour is held to the frame it started from.  The
#: pixels a protected row paints and the pixels the moved regions' splats touch
#: must not drift; the rest of the frame carries no weight (a bare gain fit
#: tints the whole scene with the brightest region's colour)
DRIFT_WEIGHT = 1.0
#: a per-region colour gain below this (in log space) is noise
GAIN_TOLERANCE = 1e-3

def _unpack_material_state(before: Optional[Dict[str, Any]]) -> Optional[Dict[str, np.ndarray]]:
    """Read a snapshot from ``capture_material_state``.

    Accepts the packed form (``{shape, base64}``) and, for a caller that kept
    one from an earlier version, the raw arrays or plain nested lists.
    """
    if not isinstance(before, dict) or "albedo" not in before:
        return None
    out: Dict[str, np.ndarray] = {}
    for k in ("albedo", "roughness", "metallic"):
        v = before.get(k)
        if v is None:
            return None
        out[k] = unpack_array(v).astype(np.float64)
    return out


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
            raise GSBlenderError(
                "no components to segment; run decompose_components first",
                code="missing_precondition",
                detail={"missing": ["components"], "next_tool": "decompose_components",
                        "hint": "run decompose_components first"},
            )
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
    def capture_material_state(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """The three field vectors before a write, for a later ``verify``.

        The snapshot is per-gaussian, so it cannot travel as nested lists in a
        log or across a JSON transport.  Each field is packed as a base64
        ``<f8`` block instead: JSON-safe, exact (``verify_material_fit``
        diffs it row by row), and about a quarter the size of the equivalent
        list of floats.  ``digest`` is there for humans and for a cheap
        equality check; ``shape`` is kept so the block can be reshaped back.
        """
        g = self.session.get(object_id)
        mat = g.material
        fields = {
            "albedo": np.asarray(mat.albedo, dtype=np.float64),
            "roughness": np.asarray(mat.roughness, dtype=np.float64),
            "metallic": np.asarray(mat.metallic, dtype=np.float64),
        }
        out: Dict[str, Any] = {"object": g.name,
                               "gaussian_count": int(len(fields["roughness"]))}
        for k, v in fields.items():
            out[k] = pack_array(v)
        out["digest"] = hashlib.sha256(
            "".join(v["base64"] for k, v in out.items() if isinstance(v, dict)).encode()
        ).hexdigest()[:16]
        return out

    def _segmentation_from_regions(self, g, regions: Sequence[str]) -> Dict[str, Any]:
        """Use named material regions as the verification segmentation.

        A task names its regions (``seat``, ``shell``); forcing it through a
        fresh geometric split would verify regions it never asked about.
        """
        rs = self.session.regions.get(g.name)
        if rs is None:
            raise GSBlenderError(
                f"object {g.name!r} has no regions", code="missing_precondition",
                detail={"missing": ["regions"], "next_tool": "create_region",
                        "hint": "create or load the regions to verify"})
        live = ~np.asarray(g.deleted, dtype=bool)
        out = []
        for name in regions:
            if not rs.exists(name):
                available = sorted(rs.material)
                raise GSBlenderError(
                    f"region {name!r} does not exist; available: {available}",
                    code="not_found", detail={"available": available})
            rows = np.nonzero(np.asarray(rs.mask(name), dtype=bool) & live)[0]
            out.append({"name": str(name), "component": str(name), "rows": rows})
        return {"regions": out}

    def verify_material_fit(self, object_id: Optional[str] = None, *, components: Optional[Sequence[str]] = None,
                            regions: Optional[Sequence[str]] = None,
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
        if regions is not None:
            seg = self._segmentation_from_regions(g, regions)
        else:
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
        snap = _unpack_material_state(before)
        if snap is not None and len(snap["albedo"]) == g.count:
            live = ~np.asarray(g.deleted, dtype=bool)
            ba, br, bm = (snap[k] for k in ("albedo", "roughness", "metallic"))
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


# ---------------------------------------------------------------- RF-01
class ReferenceMatcher:
    """Fit material values so a render matches a reference image (plan RF-01).

    A reference is a photo or a benchmark target: one image *and the camera it
    was taken from*.  ``match_reference_appearance`` finds that camera, splits
    the asset into material regions, and solves the colour (and optionally the
    roughness) of the regions the caller allows, leaving everything else --
    geometry, the protected parts, the rows the view does not see -- alone.

    A 3DGS render is shaded from the trained SH field, which a material edit
    does not move, so the solve measures its own frames: each candidate
    splats its albedo, composited per tile by this caller (the delivered
    map also survives in the shared frame cache, so it cannot be trusted to
    follow the candidate).  The ownership map says which region paints each
    foreground pixel, and each region takes a damped step toward the
    reference's colour there; every write is one undoable material edit
    (``set_albedo``), and the report gives the frame PSNR and each region's
    colour gain residual.
    """

    def __init__(self, session):
        self.session = session
        self.materials = session.materials
        # a matcher with its own workflow: the session's workflow remembers the
        # last edited region between calls, and the solve writes through it
        self.workflow = MaterialWorkflowEngine(session)

    def _segmentation(self, *args, **kwargs):
        return self.workflow._segmentation(*args, **kwargs)

    # ------------------------------------------------------------ inputs
    @staticmethod
    def load_reference(reference) -> np.ndarray:
        path = None
        raw = None
        if isinstance(reference, (str, Path)):
            path = Path(reference)
            if path.suffix.lower() == ".npz":
                with np.load(path) as z:
                    for key in ("image", "rgb", "reference", "ref"):
                        if key in z.files:
                            raw = z[key]
                            break
                    if raw is None and z.files:
                        raw = z[z.files[0]]
            elif path.suffix.lower() in (".ply", ".npz", ".splat", ".json") and path.exists():
                # another asset is a reference only as the image it renders
                # from the camera that faces it; anything else read it as raw
                # bytes ("unsupported image format .ply")
                raise GSBlenderError(
                    f"{path.name!r} is an asset, not a reference image: render it "
                    "(render_rgb / render_rgb_deliverable) and pass that image",
                    code="bad_argument")
            else:
                from gsblender.perception.image_io import ImageIO

                raw = ImageIO.load(path)
        else:
            raw = reference
        if raw is None:
            raise GSBlenderError(f"no image in reference {reference!r}", code="bad_argument")
        img = np.asarray(raw, dtype=np.float64)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        if img.shape[-1] > 3:
            img = img[..., :3]
        if float(img.max(initial=0.0)) > 1.5:  # 8-bit input
            img = img / 255.0
        if img.ndim != 3 or img.shape[-1] != 3:
            raise GSBlenderError(f"reference must be an RGB image, got shape {img.shape}", code="bad_argument")
        return img

    @staticmethod
    def _rgb(img: np.ndarray) -> np.ndarray:
        img = np.asarray(img, dtype=np.float64)
        if img.ndim == 2:
            return np.repeat(img[..., None], 3, axis=2)
        return img[..., :3]

    def _fit_camera(self, g, reference: np.ndarray, cameras) -> Tuple[Any, List[Dict[str, Any]]]:
        """The camera whose silhouette agrees with the reference's foreground."""
        from gsblender.perception.render_aov import render_albedo_frame

        ref = self._rgb(reference)
        ref_fg = ref.max(-1) > 0.02
        scored: List[Dict[str, Any]] = []
        best, best_iou = None, -1.0
        for cam in cameras or ():
            if tuple(int(v) for v in ref_fg.shape) != (int(cam.height), int(cam.width)):
                cam.width, cam.height = int(ref.shape[1]), int(ref.shape[0])
            shot = render_albedo_frame(g, cam)
            fg = shot.reshape(int(cam.height), int(cam.width), 3).max(-1) > 0.02
            inter = float(np.sum(fg & ref_fg))
            union = float(np.sum(fg | ref_fg))
            iou = inter / union if union else 0.0
            scored.append({"camera": cam.name, "silhouette_iou": round(iou, 4)})
            if iou > best_iou:
                best, best_iou = cam, iou
        return best, scored

    # -------------------------------------------------------------- solve
    def match_reference_appearance(self, reference, object_id: Optional[str] = None, *,
                                   camera=None, cameras=None, regions=None, protect=None,
                                   solve: Sequence[str] = ("albedo", "roughness"),
                                   steps: int = 6, damping: float = 0.7,
                                   verify: bool = True) -> Dict[str, Any]:
        """Solve the allowed regions' appearance against a reference image.

        ``reference`` is an image (path, array) or an ``.npz`` holding one;
        ``camera`` the viewpoint it was taken from, or ``cameras`` a set to
        search over (the silhouette IoU picks one).  ``regions`` are the
        material regions allowed to change (default: every material region);
        ``protect`` regions (and components) never change; rows the chosen view
        does not see are left alone.  See the class docstring for what each
        frame measures.
        """
        from gsblender.perception.gaussian_raster import rasterize
        from gsblender.perception.render_aov import render_albedo_frame

        g = self.session.get(object_id)
        if camera is None:
            # an image line for the object's centre: a reference taken from
            # another orbit is only usable through a camera that faces it
            from gsblender.perception.camera import Camera

            camera = Camera(name="reference_view", width=512, height=512, fov_x_deg=40)
            camera.frame_bounds(g.bounds())
        ref = self._rgb(self.load_reference(reference))
        cams = list(cameras) if cameras else ([camera] if camera is not None else
                                              [self.session.views.get_camera(None)])
        cam, scored = self._fit_camera(g, ref, cams)
        if cam is None:
            raise GSBlenderError("no camera produced a render", code="bad_argument")
        fg = ref.max(-1) > 0.02
        pixel_fg = fg.reshape(-1)
        obs = self.session.perception.render(cam, g.name, channels=("rgb",), save=False)
        img0 = np.asarray(obs.maps["rgb"], dtype=np.float64).reshape(-1, 3)
        # The map must come from a full pass: the renderer's owner map is left
        # behind by the last tile-resolved pass, and under a reduction that is
        # an empty picture.  What counts as seen is still the delivered map's
        # ownership -- a foreground pixel is an owning splat, not a covered one.
        target_ids = rasterize(g, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height),
                               pass_gaussian_id=True)
        ids0 = np.asarray(target_ids.gaussian_id).reshape(-1)
        seen_rows = np.unique(ids0[pixel_fg])
        seen_rows = seen_rows[(seen_rows >= 0) & (seen_rows < g.count)]
        seen = np.zeros(g.count, bool)
        seen[seen_rows] = True
        seg = self._segmentation(g, None, MATERIAL_EPS, 4, write=False)
        protect_rows = np.zeros(g.count, bool)
        allowed = {r["name"] for r in seg["regions"]} if regions is None else set(regions)
        rs = self.session.regions.get(g.name)
        for name in protect or ():
            if rs is not None and (name in rs.component or name in rs.material):
                protect_rows |= np.asarray(rs.mask(name), dtype=bool)
            for r in seg["regions"]:
                if r["name"] == name or r["component"] == name:
                    protect_rows[r["rows"]] = True
        rows_by_name = {r["name"]: r["rows"] for r in seg["regions"]}
        alb = np.asarray(g.albedo, dtype=np.float64).copy()
        rough = np.asarray(g.roughness, dtype=np.float64).copy()
        changes: List[Dict[str, Any]] = []
        written = 0

        # What the reference asks of the rendered pixels, blurred over its own
        # foreground only: a background pixel has no colour to average in, and a
        # box blur of the whole image drags the edge colours toward black --
        # every region would then be asked to darken by a quarter.
        def smooth(img: np.ndarray, radius: int = 3) -> np.ndarray:
            mask = (img.max(-1) > 0.02).astype(np.float64)
            pad = lambda a: np.pad(a, ((radius, radius), (radius, radius), (0, 0)), mode="edge")  # noqa: E731
            acc = np.zeros_like(img)
            wsum = np.zeros(img.shape[:2] + (1,))
            padded, pmask = pad(img * mask[..., None]), pad(mask[..., None])
            for dy in range(2 * radius + 1):
                for dx in range(2 * radius + 1):
                    acc += padded[dy:dy + img.shape[0], dx:dx + img.shape[1]]
                    wsum += pmask[dy:dy + img.shape[0], dx:dx + img.shape[1]]
            return np.where(wsum > 0, acc / np.maximum(wsum, 1e-9), img)

        ref2 = smooth(ref).reshape(-1, 3)
        target = ref2[pixel_fg]

        # The frame the solve measures is composited here from the candidate it
        # carries -- see ``render_albedo_frame``.
        cam_w, cam_h = int(cam.width), int(cam.height)

        def frame(base: Optional[np.ndarray] = None) -> np.ndarray:
            if base is None:
                base = np.asarray(g.albedo, dtype=np.float64)
            return render_albedo_frame(g, cam, np.array(base, dtype=np.float64, copy=True))

        def err(shot: np.ndarray, mask=None, want=None) -> float:
            if mask is None:
                mask = pixel_fg
            a = shot[mask]
            b = target if want is None else want
            return float(np.mean((a - b) ** 2)) if a.size else 0.0

        # the pixels protected rows paint (their footprint, not only the
        # pixels they own): a recoloured region's cut-out edge shows them, and
        # their colour is the one thing the reference must not move
        cover = rasterize(g, cam.viewmatrix, cam.projection, cam_w, cam_h,
                          colors=np.repeat(protect_rows.astype(np.float64)[:, None], 3, axis=1),
                          pass_gaussian_id=False)
        trace_mask = (np.asarray(cover.color).reshape(-1, 3).max(1) > 1e-3) & pixel_fg

        # region masks on the frame, from the ownership map: a region needs
        # enough pixels of its own for its gain to mean anything
        region_mask: Dict[str, np.ndarray] = {}
        for r in seg["regions"]:
            if r["name"] not in allowed:
                continue
            editable = r["rows"][seen[r["rows"]] & ~protect_rows[r["rows"]]]
            if editable.size == 0:
                continue
            mask = np.isin(ids0, editable) & pixel_fg
            if mask.sum() >= 8:
                region_mask[r["name"]] = mask
        touched = np.zeros(g.count, bool)
        # the pixels the moved regions' splats touch: not to drift
        touch = rasterize(g, cam.viewmatrix, cam.projection, cam_w, cam_h,
                          colors=np.repeat(np.isin(np.arange(g.count), np.concatenate(
                              [rows_by_name[n] for n in region_mask])).astype(np.float64)[:, None], 3, axis=1),
                          pass_gaussian_id=False)
        touch = np.asarray(touch.color).reshape(-1, 3).max(1) > 1e-3
        touch &= pixel_fg

        ref_flat = ref2

        def region_gains(shot: np.ndarray) -> np.ndarray:
            """Per region, the colour gain log(reference / rendered) on its pixels."""
            out = []
            for mask in region_mask.values():
                got = np.maximum(shot[mask].mean(0), 1e-3)
                want = np.maximum(ref_flat[mask].mean(0), 1e-3)
                out.append(np.log(want / got))
            return np.array(out) if out else np.zeros((0, 3))

        def objective(shot: np.ndarray) -> float:
            # the gain fits the reference's colours (in log space); what a
            # protected row paints must keep the colour it showed -- the level
            # the part started with -- and the rest of the frame must not drift
            gains = region_gains(shot)
            if not gains.size:
                return 0.0
            # a region within a rounding step of its reference asks for nothing:
            # committing that (then rejecting it) marked every allowed row as
            # changed on a reference that needed no work at all
            gains = np.where(np.abs(gains) <= GAIN_TOLERANCE, 0.0, gains)
            guard = float(np.mean((shot[trace_mask] - framed0[trace_mask]) ** 2)) if trace_mask.any() else 0.0
            drift = float(np.mean((shot[touch] - framed0[touch]) ** 2)) if touch.any() else 0.0
            return float(np.mean(gains ** 2) + DRIFT_WEIGHT * (guard + drift))

        start_albedo = alb.copy()
        start_rough = rough.copy()
        framed0 = frame()
        # the identity step is the anchor: a candidate must beat the asset as
        # it stands, never merely out-drift the last rejection (one global
        # "best" let a rejected step lower the bar, and a run that only ever
        # failed wrote nothing while three pixels' worth of rows got rewritten)
        identity = objective(framed0)

        def improvement(e: float) -> float:
            return identity - e

        best = identity - 1.0  # one accepted step at least
        if float(np.mean(region_gains(framed0) ** 2)) <= 1e-9:
            # the reference already matches every region: there is nothing to solve
            return self._reference_payload(g, cam, scored, seg, allowed, changes, protect_rows, seen, written,
                                           framed0, framed0, ref, region_mask, ref_flat, gains_static=True,
                                           protect=protect, touched_mask=touched)
        fold_from = len(self.session.actions.undo_stack)
        steps_committed: List[str] = []

        def write(name: str, field: str = "albedo") -> int:
            """Write the allowed rows of one region from ``alb`` / ``rough``.

            One undoable material edit; returns the rows written, or 0 when the
            edit was refused (a guard, a budget, a cancellation).
            """
            nonlocal written
            r = rows_by_name.get(name)
            if r is None:
                return 0
            hit = r[seen[r] & ~protect_rows[r]]
            if hit.size == 0:
                return 0

            def fn():
                # the material fields are whole arrays: a candidate written over
                # them is trimmed to the object's rows first
                # (``alb`` is the whole asset; the candidate is kept exactly in
                # step with its dtype so writing it back is never a no-change)
                shape = (g.count, 3)
                if field == "albedo":
                    g.albedo = np.clip(np.asarray(alb).reshape(shape), 0.0, 1.0).astype(np.float32)
                else:
                    g.roughness = np.clip(np.asarray(rough).reshape(-1)[:g.count], 0.0, 1.0).astype(np.float32)
                return {"updated": int(hit.size)}

            try:
                out = self.materials._edit("set_albedo", g.name,
                                           {"indices": hit, "object_id": g.name, "region_id": name}, fn)
            except GSBlenderError:
                return 0
            if out.get("status") in ("cancelled", "blocked") or out.get("blocked"):
                return 0
            steps_committed.append(out.get("action_id"))
            touched[hit] = True
            written += int(hit.size)
            return int(hit.size)

        def fold() -> None:
            """Fold the solve's per-step records into one undoable action.

            The steps are applied to the asset already; their records leave the
            undo stack and one record that carries the whole fields replaces them
            (the rows belong to no named region, so undo restores them whole).
            """
            nonlocal written
            ids = {i for i in steps_committed if i}
            if not ids or not written:
                return
            steps_committed.clear()
            log = self.session.actions
            log.undo_stack[:] = [r for r in log.undo_stack if r.action_id not in ids]
            rows = np.flatnonzero(touched)
            if rows.size == 0:
                return
            before = {g.name: {"albedo": np.array(start_albedo), "roughness": np.array(start_rough)}}
            after = {g.name: {"albedo": np.array(g.albedo), "roughness": np.array(g.roughness)}}
            rec = OpRecord(action_id=log.new_id(), iteration=self.session.control.iteration,
                           action="match_reference", target=g.name,
                           details={"indices": rows, "folded_steps": len(ids), "_whole_fields": True,
                                    "_indices_by_object": {g.name: None}},
                           before=before, after=after, indices=rows)
            log.records.append(rec)
            log.undo_stack.append(rec)
            written = int(rows.size)

        for _ in range(max(1, int(steps))):
            moved = False
            for name, mask in region_mask.items():
                rows = rows_by_name[name]
                editable = rows[seen[rows] & ~protect_rows[rows]]
                if editable.size == 0:
                    continue
                if "albedo" in solve:
                    shot = frame(alb)
                    got = shot[mask].mean(0)
                    want = ref2[mask].mean(0)
                    # in log space, a damped fraction of the gain (a widening
                    # additive floor was what pulled a region to one colour)
                    ratio = np.exp(damping * np.log(np.clip(want / np.maximum(got, 1e-3), 0.25, 4.0)))

                    prev = alb[editable].copy()
                    nxt = np.clip(prev * ratio, 0.0, 1.0)
                    # a gain that rounds to nothing is no request
                    if float(np.abs(nxt - prev).max(initial=0.0)) <= GAIN_TOLERANCE:
                        continue
                    alb[editable] = nxt
                    if write(name) == 0:
                        alb[editable] = prev
                        continue
                    e = improvement(objective(frame(alb)))
                    if e > best + 1e-9:
                        best, moved = e, True
                    else:
                        alb[editable] = prev
                        write(name)
                if "roughness" in solve:
                    for d in (0.2, -0.2):
                        prev = rough[editable].copy()
                        rough[editable] = np.clip(prev + d, 0.08, 0.95)
                        if write(name, "roughness") == 0:
                            rough[editable] = prev
                            continue
                        e = improvement(objective(frame(alb)))
                        if e > best + 1e-9:
                            best, moved = e, True
                            break
                        rough[editable] = prev
                        write(name, "roughness")
            if not moved:
                break
        # only the solve's own records are folded: anything before it keeps its undo
        del fold_from
        fold()
        return self._reference_payload(g, cam, scored, seg, allowed, changes, protect_rows, seen, written,
                                       framed0, frame(alb), ref, region_mask, ref_flat, protect=protect,
                                       touched_mask=touched)

    def _reference_payload(self, g, cam, scored, seg, allowed, changes, protect_rows, seen, written,
                           framed0, framed1, ref, region_mask, ref_flat, *, protect,
                           gains_static: bool = False, touched_mask=None):
        """The RF-01 report: similarity before / after, per-region change, images."""
        pixel_fg = (ref.max(-1) > 0.02).reshape(-1)

        def gain_errors(shot: np.ndarray) -> np.ndarray:
            # the same measure the solver follows: the reference as the solve
            # reads it (the smooth), or a move the solve accepted would count as
            # a regression here
            out = []
            for mask in region_mask.values():
                got = np.maximum(shot[mask].mean(0), 1e-3)
                want = np.maximum(ref_flat[mask].mean(0), 1e-3)
                out.append(np.abs(np.log(want / got)))
            return np.array(out) if out else np.zeros((0, 3))

        def gain_psnr(a: np.ndarray) -> float:
            if a.size == 0:
                return 0.0
            return float(10 * np.log10(1.0 / max(float(np.mean(a ** 2)), 1e-12)))

        def mse(a, b):
            return float(np.mean((a[pixel_fg] - b[pixel_fg]) ** 2))

        def psnr(a, b):
            m = mse(a, b)
            return 99.0 if m <= 1e-12 else float(10 * np.log10(1.0 / m))

        gains_before = gain_errors(framed0)
        gains_after = gain_errors(framed1)
        for r in seg["regions"]:
            if r["name"] not in allowed:
                continue
            rows = r["rows"]
            editable = rows[seen[rows] & ~protect_rows[rows]]
            if editable.size == 0:
                continue
            changes.append({"region": r["name"], "component": r["component"],
                            "delta_albedo": round(float(np.linalg.norm(
                                np.asarray(g.albedo)[rows].mean(0) - np.asarray(r["albedo"]))), 4),
                            "delta_roughness": round(float(np.asarray(g.roughness)[rows].mean() - r["roughness"]), 4),
                            "pixels": int(region_mask.get(r["name"], np.zeros(1, bool)).sum()),
                            # rows the solve moved, not the rows it could move
                            "changed_rows": int(editable[touched_mask[editable]].size) if touched_mask is not None else 0})
        before_obs = self.session.perception.render(cam, g.name, channels=("rgb", "gaussian_id"), save=False)
        after_obs = self.session.perception.render(cam, g.name, channels=("rgb", "gaussian_id"), save=False)
        for target_obs, shot in ((before_obs, framed0), (after_obs, framed1)):
            target_obs.maps["rgb"] = shot.reshape(cam.height, cam.width, 3).astype(np.float32)
        before = self.session.perception.save_observation(before_obs, prefix="reference_before")
        after = self.session.perception.save_observation(after_obs, prefix="reference_after")
        payload = {"object": g.name, "camera": cam.name, "camera_iou": scored,
                   "similarity": {"psnr_before": round(psnr(framed0, ref.reshape(-1, 3)), 3),
                                  "psnr_after": round(psnr(framed1, ref.reshape(-1, 3)), 3),
                                  "mse_before": round(mse(framed0, ref.reshape(-1, 3)), 6),
                                  "mse_after": round(mse(framed1, ref.reshape(-1, 3)), 6),
                                  "improved": bool(gains_after.size and not gains_static and
                                                   float(np.mean(gains_after ** 2)) < float(np.mean(gains_before ** 2)) - 1e-9),
                                  "gain_error_before": round(float(gains_before.mean()) if gains_before.size else 0.0, 4),
                                  "gain_error_after": round(float(gains_after.mean()) if gains_after.size else 0.0, 4),
                                  "gain_psnr_before": round(gain_psnr(gains_before), 3),
                                  "gain_psnr_after": round(gain_psnr(gains_after), 3)},
                   "regions": sorted(changes, key=lambda c: -c["pixels"]),
                   "protected_rows": int(protect_rows.sum()),
                   "unseen_rows": int((~seen).sum()),
                   "changed_rows": int(written),
                   "protected": sorted(set(protect or ())),
                   "images": {"before": _first_rgb(before), "after": _first_rgb(after)}}
        self.session.deliverables.publish_deliverable("reference_match", payload, kind="reference")
        return payload


def _first_rgb(artifacts) -> Optional[str]:
    for a in artifacts or ():
        kind = a.get("kind") if isinstance(a, dict) else getattr(a, "kind", None)
        path = a.get("path") if isinstance(a, dict) else getattr(a, "path", None)
        if kind == "rgb" and path:
            return path
    return None


def _tile_mean(alpha, px, py, colours):
    """Per-pixel mean of one raster tile's splats (straight colour, (h, w, 3))."""
    if alpha is None or len(alpha) == 0:
        return None
    y0, y1 = int(py.min()), int(py.max()) + 1
    x0, x1 = int(px.min()), int(px.max()) + 1
    h, w = y1 - y0, x1 - x0
    a = np.asarray(alpha, dtype=np.float64)
    c = np.asarray(colours, dtype=np.float64)
    lin = (py - y0).astype(np.int64) * w + (px - x0).astype(np.int64)
    acc = np.zeros((h * w, 3), dtype=np.float64)
    cnt = np.zeros(h * w, dtype=np.float64)
    np.add.at(cnt, lin, a)
    # the (h*w, 3) buffer is indexed directly: ``np.add.at`` on a *column*
    # view (``acc[:, k]``) scatters into the parent's rows, not its entries,
    # which mixed every channel into the others
    np.add.at(acc, lin, a[:, None] * c)
    return np.where(cnt[:, None] > 1e-12, acc / np.maximum(cnt, 1e-12)[:, None], 0.0).reshape(h, w, 3)


def _candidate_frame(g, cam, colour: np.ndarray) -> np.ndarray:
    """The frame a candidate colour draws under ``cam`` (RF-01), as pixels (h*w, 3)."""
    from gsblender.perception.render_aov import render_albedo_frame

    return render_albedo_frame(g, cam, colour)
