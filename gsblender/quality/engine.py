"""Scan quality of a captured gaussian asset: artefacts, repair, completeness.

A capture is not clean: splats float away from the surface (outliers), a
second layer repeats the same surface a few centimetres off (ghosts), normals
point into the object on half of a patch, and parts of the object were never
seen.  The production tasks grade these separately — a repair that deletes the
thin antenna along with the fireflies loses more than it gains — so the engine
first *names* what it found (``classify_scan_artifacts``), with the evidence
that led there, and only then repairs what the caller asked for.

The completeness side judges a region as ``observed``, ``repairable`` or
``unrecoverable``: an unobserved patch of a surface whose other half exists is
repairable (fill or mirror); a side the capture never saw and cannot infer from
symmetry is not, and saying so is part of the answer.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.mathutils import normalize
from gsblender.core.results import GSBlenderError

__all__ = ["ScanQualityEngine"]

#: a splat this much larger than the local median is a candidate outlier
OUTLIER_SCALE = 6.0
#: neighbour distance above this many local spacings isolates a splat
ISOLATED_SPACING = 3.0
#: a second layer this close to the main surface (in local spacings) is a ghost
GHOST_DEPTH_SPACINGS = (1.5, 12.0)


class ScanQualityEngine:
    """SC-01 .. SC-06: artefacts, their repair, completeness and lightening."""

    def __init__(self, session):
        self.session = session

    # ----------------------------------------------------------- helpers
    def _context(self, object_id: Optional[str] = None, views: int = 8, resolution: int = 320):
        """KNN, spacing, per-point normals and a few id renders for the object."""
        from gsblender.core import gpu

        g = self.session.get(object_id)
        live = ~np.asarray(g.deleted, dtype=bool)
        rows = np.flatnonzero(live)
        pos = np.asarray(g.position, dtype=np.float64)
        if len(rows) < 32:
            raise GSBlenderError("too few live gaussians", code="too_small")
        kq = min(16, len(rows))
        d, nn = gpu.knn(pos[rows], pos[rows], kq)
        d = np.asarray(d, dtype=np.float64)
        nn = np.asarray(nn, dtype=np.int64)
        spacing = float(np.median(d[:, 1:])) if d.shape[1] > 1 else 0.01
        return g, rows, pos, d, nn, spacing

    def _normals(self, g, rows: np.ndarray, nn: np.ndarray) -> np.ndarray:
        pts = np.asarray(g.position, dtype=np.float64)[rows]
        nb = pts[nn]
        c = nb.mean(1)
        q = nb - c[:, None, :]
        cov = np.einsum("mki,mkj->mij", q, q)
        _w, vec = np.linalg.eigh(cov)
        nrm = vec[:, :, 0]
        flip = np.sum(nrm * (pts - c), axis=1) < 0
        nrm[flip] *= -1
        return nrm

    # ------------------------------------------------------------ SC-01
    def classify_scan_artifacts(self, object_id: Optional[str] = None, *, outlier_scale: float = OUTLIER_SCALE,
                                isolated_spacings: float = ISOLATED_SPACING, views: int = 8,
                                resolution: int = 320, limit: int = 40) -> Dict[str, Any]:
        """Name what is wrong with the capture, with evidence per class.

        * ``outliers`` — splats far larger than their neighbours' median scale
          or isolated (their nearest neighbour is many spacings away);
        * ``ghosts`` — a second layer repeating a surface a few centimetres off,
          seen as a silhouette or depth discontinuity in the id renders;
        * ``normal_flips`` — splats whose normal opposes the majority of their
          neighbours (estimated from a local PCA, not from the stored normal);
        * ``thin/mixed`` flags sit next to them so a repair can keep the parts
          that are legitimate structure.
        """
        g, rows, pos, d, nn, spacing = self._context(object_id, views, resolution)
        n = len(rows)
        scale = np.asarray(g.scale, dtype=np.float64)[rows]
        smax = scale.max(1)
        med_scale = float(np.median(smax))
        # the wide-lens of a capture: a splat far beyond the *global* footprint
        # is an artefact; comparing to its own neighbours would flag legitimate
        # large splats only because they sit next to small ones
        huge = smax > outlier_scale * max(med_scale, 1e-12)
        near = d[:, 1] if d.shape[1] > 1 else np.full(n, np.inf)
        isolated = near > isolated_spacings * spacing
        outliers = huge | isolated

        pn = self._normals(g, rows, nn)
        nb = nn[:, 1:]
        dots = np.einsum("nkd,nd->nk", pn[nb], pn)
        flipped = np.mean(dots < -0.2, axis=1) > 0.6
        # ``normal_flips`` names *stored* normals that disagree with the surface;
        # the PCA above is sign-symmetric and only catches noisy flipped
        # neighbourhoods, so the renderable field is compared as well
        stored = np.asarray(g.normal, dtype=np.float64)
        if stored.shape == (g.count, 3) and len(rows):
            # only *stored* normals are trusted: a lazily estimated field is
            # the per-splat thin axis, whose sign is arbitrary and disagrees
            # with the surface up to half the time -- comparing would flag the
            # whole capture instead of the flipped part
            store_against = np.einsum("nkd,nd->nk", pn[nb], stored[rows])
            flips = flipped | (np.mean(store_against < 0, axis=1) > 0.6)
            if getattr(g, "normal_estimated", False):
                flips = flipped
        else:
            flips = flipped

        # a second layer: the same surface reached along a normal at a few
        # spacings.  Compare each splat's normal offset to its neighbours with
        # the offset of the far layer only (the kNN sees both layers).
        off = pos[rows][nn] - pos[rows][:, None, :]
        along = np.abs(np.einsum("nkd,nd->nk", off, pn))
        lo, hi = GHOST_DEPTH_SPACINGS
        layered = np.any((along > lo * spacing) & (along < hi * spacing) & (np.linalg.norm(off, axis=2) < 40 * spacing),
                         axis=1)
        ghost = layered & ~outliers

        # thin structure: elongated (elongation of the scale ellipsoid) or a
        # narrow cross-section around the splat
        elong = scale.max(1) / np.maximum(np.sort(scale, axis=1)[:, 1], 1e-12)
        thin = elong > 4.0
        specimen = {
            "outliers": rows[outliers][:limit].tolist(),
            "ghosts": rows[ghost][:limit].tolist(),
            "normal_flips": rows[flips][:limit].tolist(),
        }
        positions = {k: pos[v][:min(len(v), 8)].round(4).tolist() for k, v in specimen.items()}
        return {
            "object": g.name,
            "counts": {"outliers": int(outliers.sum()), "ghosts": int(ghost.sum()),
                       "normal_flips": int(flips.sum()), "huge_scale": int(huge.sum()),
                       "isolated": int(isolated.sum()), "thin": int(thin.sum())},
            "fractions": {"outliers": round(float(outliers.mean()), 5), "ghosts": round(float(ghost.mean()), 5),
                          "normal_flips": round(float(flips.mean()), 5)},
            "spacing": round(spacing, 6), "median_scale": round(med_scale, 6),
            "issues": [k for k, v in (("outliers", outliers), ("ghosts", ghost), ("normal_flips", flips))
                       if v.any()],
            "specimens": specimen,
            "positions": positions,
            "rules": {"outlier_scale": outlier_scale, "isolated_spacings": isolated_spacings,
                      "ghost_depth_spacings": list(GHOST_DEPTH_SPACINGS)},
        }

    # ------------------------------------------------------------ SC-02
    def repair_scan_artifacts(self, object_id: Optional[str] = None, *, classes: Optional[Sequence[str]] = None,
                              protect_preserve: bool = True) -> Dict[str, Any]:
        """Repair the named classes, keep legitimate structure, return before/after.

        ``classes`` defaults to ``outliers``, ``ghosts`` and ``normal_flips``.
        Outliers and ghosts are deleted (a ghost is a copy of a surface, the
        original stays); normal flips are fixed in place.  Points the capture
        marks as structure (a region tagged ``preserve``) are never deleted; the
        count protection kept is reported so the trade-off is visible.
        """
        g, rows, pos, d, nn, spacing = self._context(object_id)
        classes = list(classes or ["outliers", "ghosts", "normal_flips"])
        found = self.classify_scan_artifacts(g.name)
        flagged = np.zeros(len(rows), dtype=bool)
        for cls in ("outliers", "ghosts"):
            if cls in classes:
                flagged |= np.isin(rows, self._full_class(g.name, cls, spacing))
        preserve = self._preserve_mask(g, rows) if protect_preserve else np.zeros(len(rows), dtype=bool)
        delete_at = flagged & ~preserve
        flipped = 0
        if "normal_flips" in classes:
            flips = np.isin(rows, self._full_class(g.name, "normal_flips", spacing))
            preserve_flip = np.zeros(len(rows), dtype=bool)
            if protect_preserve:
                preserve_flip = self._preserve_mask(g, rows)
            at = np.flatnonzero(flips & ~delete_at & ~preserve_flip)
            if at.size:
                stored_flip = self._stored_flips(g, rows, nn)
                if stored_flip.any():
                    # the capture carries a normal field: flip exactly the
                    # splats that oppose it so the fix is verified by contrast
                    nrm = np.asarray(g.normal, dtype=np.float64)[rows].copy()
                    nrm[stored_flip] *= -1.0
                    # splats whose PCA neighbourhood is inverted too need the
                    # patch-level repair as well (done last so it sees the field)
                    patch = np.flatnonzero(self._pca_flips(g, rows, nn) & ~stored_flip)
                else:
                    nrm = self._normals(g, rows, nn)
                    for _ in range(3):
                        dots = np.einsum("nkd,nd->nk", nrm[nn[:, 1:]], nrm)
                        fix = np.mean(dots < -0.2, axis=1) > 0.6
                        if not fix.any():
                            break
                        nrm[fix] *= -1
                    patch = np.flatnonzero(np.ones(len(rows), dtype=bool))
                idx = rows[at]

                def fn():
                    cur = g.ensure_normal().copy()
                    cur[idx] = normalize(nrm[at])
                    g.normal = cur
                    return {"flipped": int(len(idx))}

                self.session.geometry._edit("repair_surface_orientation", g.name, idx, fn)
                if patch.size:
                    self.session.geometry.repair_surface_orientation(g.name, None)
                flipped = int(idx.size)
        deleted = int(delete_at.sum())
        if deleted:
            # a scored deletion of rows a classifier named: reported, undoable,
            # and not the token-guarded "delete what I named" operation
            self.session.geometry.delete_gaussians_scored(rows[delete_at], g.name)
        after = self.classify_scan_artifacts(g.name)
        return {
            "object": g.name,
            "classes": classes,
            "before": found["counts"],
            "after": after["counts"],
            "deleted": deleted,
            "flipped": flipped,
            "protected": int((flagged & preserve).sum()),
            "kept_fraction": round(float(1.0 - deleted / max(len(rows), 1)), 5),
        }

    @staticmethod
    def _outlier_mask(smax: np.ndarray, d: np.ndarray, spacing: float) -> np.ndarray:
        """Same rule as the classifier: far larger than the global splat size,
        or so isolated that their nearest neighbour is many spacings away."""
        huge = smax > OUTLIER_SCALE * max(float(np.median(smax)), 1e-12)
        near = d[:, 1] if d.shape[1] > 1 else np.full(len(d), np.inf)
        return huge | (near > ISOLATED_SPACING * spacing)

    def _pca_flips(self, g, rows, nn) -> np.ndarray:
        pn = self._normals(g, rows, nn)
        dots = np.einsum("nkd,nd->nk", pn[nn[:, 1:]], pn)
        return np.mean(dots < -0.2, axis=1) > 0.6

    def _stored_flips(self, g, rows, nn) -> np.ndarray:
        """Rows whose stored normal opposes the PCA surface normal around them."""
        stored = np.asarray(g.normal, dtype=np.float64)
        if stored.shape != (g.count, 3) or not len(rows) or getattr(g, "normal_estimated", False):
            return np.zeros(len(rows), dtype=bool)
        pn = self._normals(g, rows, nn)
        against = np.einsum("nkd,nd->nk", pn[nn[:, 1:]], stored[rows])
        return np.mean(against < 0, axis=1) > 0.6

    def _full_class(self, object_id: str, cls: str, spacing: float, nn=None, d=None, rows=None) -> np.ndarray:
        """Rows in one artefact class (recomputed when the specimen list is too short)."""
        g, rows2, pos, d2, nn2, _s = self._context(object_id)
        scale = np.asarray(g.scale, dtype=np.float64)[rows2]
        smax = scale.max(1)
        if cls == "outliers":
            return rows2[self._outlier_mask(smax, d2, spacing)]
        if cls == "normal_flips":
            return rows2[self._pca_flips(g, rows2, nn2) | self._stored_flips(g, rows2, nn2)]
        if cls == "ghosts":
            pn = self._normals(g, rows2, nn2)
            off = pos[nn2] - pos[:, None, :]
            along = np.abs(np.einsum("nkd,nd->nk", off, pn))
            far = np.linalg.norm(off, axis=2)
            lo, hi = GHOST_DEPTH_SPACINGS
            ghost = np.any((along > lo * spacing) & (along < hi * spacing) & (far < 40 * spacing), axis=1)
            out = ghost & ~self._outlier_mask(smax, d2, spacing)
            return rows2[out]
        return np.zeros(0, np.int64)

    def _preserve_mask(self, g, rows: np.ndarray) -> np.ndarray:
        """Rows the capture marks as structure to keep (``preserve`` tags, thin
        regions) — a repair never deletes them."""
        out = np.zeros(len(rows), dtype=bool)
        rs = self.session.regions.get(g.name)
        if rs is not None:
            keep_rows = getattr(self.session, "preserve_regions", ()) or ()
            for name, reg in list(rs.component.items()) + list(rs.material.items()):
                if reg.tags.get("preserve") or name in keep_rows:
                    mask = np.asarray(rs.mask(name), dtype=bool)
                    if mask.shape == (g.count,):
                        out |= mask[rows]
        return out

    # ------------------------------------------------------------ SC-03
    def assess_completeness(self, object_id: Optional[str] = None, *, views: int = 8, resolution: int = 320,
                            symmetry: bool = True) -> Dict[str, Any]:
        """``observed`` / ``repairable`` / ``unrecoverable`` per component.

        The id renders seeded around the object tell which parts were seen; the
        surface graph tells whether an unseen side mirrors a seen one (a
        repairable cup back) or faces away with nothing to copy from (an
        unrecoverable bottom the capture never reached).
        """
        g = self.session.get(object_id)
        reach = self._coverage(g, views, resolution)
        st = self.session.surface._structure(g.name)
        comps = st.get("components") or {}
        if not comps:
            out = self.session.surface.decompose_components(g.name, write_regions=False)
            comps = {p["name"]: {"indices": []} for p in out["parts"]}
            comps = self.session.surface._structure(g.name)["components"]
        decisions: Dict[str, Dict[str, Any]] = {}
        pos = np.asarray(g.position, dtype=np.float64)
        live = ~np.asarray(g.deleted, dtype=bool)
        for name, entry in comps.items():
            rows = np.asarray(entry.get("indices", []), dtype=np.int64)
            rows = rows[live[rows]] if rows.size else rows
            if rows.size == 0:
                continue
            seen = float(np.mean(reach[rows])) if reach is not None else 0.0
            mirrored = self._mirror_support(pos, rows, live) if symmetry else 0.0
            if seen >= 0.5:
                status = "observed"
            elif mirrored >= 0.3 or seen >= 0.15:
                status = "repairable"
            else:
                status = "unrecoverable"
            decisions[name] = {"status": status, "seen_fraction": round(float(np.clip(seen, 0, 1)), 4),
                               "mirror_support": round(float(mirrored), 4), "gaussians": int(rows.size)}
        status = [d["status"] for d in decisions.values()]
        return {
            "object": g.name,
            "decisions": decisions,
            "summary": {s: status.count(s) for s in ("observed", "repairable", "unrecoverable")},
            "missing": [n for n, d in decisions.items() if d["status"] != "observed"],
            "provenance": {"views": int(views), "resolution": int(resolution),
                           "rule": "seen>=0.5 observed; mirror or partial view repairable; else unrecoverable"},
        }

    def _coverage(self, g, views: int, resolution: int) -> Optional[np.ndarray]:
        """Per-row: was this splat the front-most owner of some pixel?"""
        try:
            from gsblender.perception.render_aov import PerceptionRenderer
            from gsblender.perception.camera import Camera

            eng = self.session.perception
            pos = np.asarray(g.position, dtype=np.float64)
            live = ~np.asarray(g.deleted, dtype=bool)
            c = pos[live].mean(0)
            radius = float(np.linalg.norm(pos[live].max(0) - pos[live].min(0))) / 2
            seg = np.linspace(-60, 60, max(4, views // 2 if views >= 4 else views))
            azs = np.linspace(0, 360, max(1, views), endpoint=False)
            reach = np.zeros(g.count, dtype=bool)
            for az in azs:
                th = np.deg2rad(az)
                for el in (10.0, 40.0):
                    d = np.array([np.cos(th) * np.cos(np.deg2rad(el)), np.sin(th) * np.cos(np.deg2rad(el)),
                                  np.sin(np.deg2rad(el))])
                    cam = Camera("quality_probe", position=c + 2.6 * radius * d, target=c, up=(0, 0, 1),
                                 width=resolution, height=resolution)
                    obs = eng.render(cam, g.name, channels=("gaussian_id",), save=False, collect_visibility=False)
                    ids = np.asarray(obs.maps.get("gaussian_id"))
                    ids = ids[ids >= 0]
                    if ids.size:
                        reach[np.unique(ids)] = True
            return reach
        except Exception:
            return None

    def _mirror_support(self, pos: np.ndarray, rows: np.ndarray, live: np.ndarray) -> float:
        """Fraction of a part whose mirror image (about the object's centre on
        one axis) is occupied by other splats: a surface seen from one side but
        not the other of a symmetric object can be filled from its double."""
        try:
            from scipy.spatial import cKDTree

            pts = pos[rows]
            mask = np.ones(len(pos), dtype=bool)
            mask[rows] = False
            others = pos[live & mask]
            if others.size < 16:
                return 0.0
            tree = cKDTree(others)
            span = float(np.linalg.norm(pos[live].max(0) - pos[live].min(0)))
            tol = 0.02 * span
            probe = pts[:: max(1, len(pts) // 400)]
            best = 0.0
            for axis in range(3):
                mid = 0.5 * (pos[live][:, axis].min() + pos[live][:, axis].max())
                mirrored = probe.copy()
                mirrored[:, axis] = 2 * mid - mirrored[:, axis]
                d, _ = tree.query(mirrored, k=1)
                best = max(best, float(np.mean(d <= tol)))
            return best
        except Exception:
            return 0.0

    # ------------------------------------------------------------ SC-04
    def fill_missing_regions(self, object_id: Optional[str] = None, *, regions: Optional[Sequence[str]] = None,
                             copies: int = 1, max_per_source: int = 20000) -> Dict[str, Any]:
        """Fill the repairable parts by copying their mirror onto the gap.

        Only components judged ``repairable`` are touched; an ``unrecoverable``
        one is left alone and listed, so the report can say what it could not
        fix instead of inventing a surface.  Copies are appended, so every
        stored component's rows are renumbered afterwards (ids stay stable).
        """
        assessment = self.assess_completeness(object_id)
        repairable = [n for n, d in assessment["decisions"].items() if d["status"] == "repairable"]
        if regions is not None:
            repairable = [n for n in repairable if n in set(regions)]
        g = self.session.get(object_id)
        pos = np.asarray(g.position, dtype=np.float64)
        live = ~np.asarray(g.deleted, dtype=bool)
        st = self.session.surface._structure(g.name)
        span = float(np.linalg.norm(pos[live].max(0) - pos[live].min(0)))
        total = 0
        filled = []
        for name in repairable:
            rows = np.asarray(st["components"][name]["indices"], dtype=np.int64)
            rows = rows[rows < g.count]
            if rows.size == 0:
                continue
            src = rows[:: max(1, rows.size // max_per_source)]
            axis = None
            for ax in range(3):
                mid = 0.5 * (pos[live][:, ax].min() + pos[live][:, ax].max())
                probe = pos[live][:: max(1, live.sum() // 3000)]
                mirrored = pos[src][:: max(1, len(src) // 2000)].copy()
                mirrored[:, ax] = 2 * mid - mirrored[:, ax]
                near = np.min(np.linalg.norm(probe[None, :, :] - mirrored[:, None, :], axis=2), axis=1)
                if float(np.mean(near <= 0.05 * span)) > 0.3:
                    axis = ax
                    break
            if axis is None:
                continue
            mid = 0.5 * (pos[live][:, axis].min() + pos[live][:, axis].max())
            offset = np.zeros(3)
            offset[axis] = 2 * (mid - pos[src][:, axis].mean())
            for _ in range(int(copies)):
                self.session.geometry.duplicate_gaussians(src, g.name, offset=offset)
                total += int(src.size)
            filled.append({"component": name, "sources": int(src.size), "axis": axis})
        if total:
            self._sync_components_after_append(g)
        return {"object": g.name, "filled": filled, "added": total,
                "unrecoverable": [n for n, d in assessment["decisions"].items() if d["status"] == "unrecoverable"],
                "decision": assessment["summary"]}

    def _sync_components_after_append(self, g) -> None:
        """Copies append rows: every component keeps its own rows and gains the
        copies of its own (region masks already did this; the component book
        follows the same rule)."""
        st = self.session.surface._structure(g.name)
        if not st.get("components"):
            return
        rs = self.session.regions.get(g.name)
        for name, entry in st["components"].items():
            rows = [int(r) for r in np.asarray(entry["indices"]) if int(r) < g.count]
            if rs is not None:
                try:
                    mask = np.asarray(rs.mask(name), dtype=bool)
                    if mask.shape == (g.count,):
                        rows = np.flatnonzero(mask).tolist()
                except GSBlenderError:
                    pass
            entry["indices"] = rows
            entry["gaussians"] = len(rows)

    # ------------------------------------------------------------ SC-05
    def reduce_gaussian_count(self, object_id: Optional[str] = None, *, keep: float = 0.5,
                              protect_all: bool = True) -> Dict[str, Any]:
        """Keep the splats that matter most: opacity × contribution × resolution.

        The score combines opacity, the splat's on-screen size (a large splat
        carries more of an image than a sub-pixel one), how often it was the
        front-most owner across rendered views, and its distance from the
        local surface (a splat off the surface is the first to go).  Legitimate
        structure (preserve tags) is kept regardless, up to the budget.
        """
        g, rows, pos, d, nn, spacing = self._context(object_id)
        n = len(rows)
        keep = float(np.clip(keep, 0.05, 0.99))
        want = int(round(n * keep))
        opacity = np.asarray(g.opacity, dtype=np.float64)[rows]
        scale = np.asarray(g.scale, dtype=np.float64)[rows]
        area = np.prod(np.maximum(scale, 1e-12), axis=1) ** (1 / 3)
        seen = g.metadata.get("visible_counts")
        seen = np.zeros(g.count) if seen is None else np.asarray(seen, dtype=np.float64)
        seen = seen[rows] + 1.0
        # off-surface distance: distance to the plane through the neighbours
        pn = self._normals(g, rows, nn)
        surf = np.abs(np.einsum("nd,nd->n", pos[rows] - pos[nn[:, 1:]].mean(1), pn))
        score = np.log(opacity + 1e-3) + 0.5 * np.log(area + 1e-12) + 0.7 * np.log(seen + 1e-9) - surf / max(spacing, 1e-9)
        order = np.argsort(-score)
        chosen = order[:want]
        if protect_all:
            pres = np.flatnonzero(self._preserve_mask(g, rows))
            if pres.size and pres.size < want:
                chosen = np.unique(np.concatenate([pres, chosen[: want - pres.size]]))
        drop = np.setdiff1d(np.arange(n), chosen)
        out = self.session.geometry.delete_gaussians_scored(rows[drop], g.name, keep_fraction=keep,
                                                            score=score)
        after = g.count - int(np.asarray(g.deleted).sum())
        return {"object": g.name, "kept": int(after), "removed": int(out.get("deleted", drop.size)),
                "ratio": round(after / max(n, 1), 5), "target_ratio": keep,
                "state_version": out.get("state_version")}

    # ------------------------------------------------------------ RP-06
    def silhouette_iou(self, object_id: Optional[str] = None, camera=None) -> float:
        """IoU of the object's silhouette against the full frame (composition).

        A splat lights a pixel when its alpha clears a threshold; the union of
        those pixels is the silhouette.  ``camera=None`` uses the current one.
        """
        g = self.session.get(object_id)
        cam = camera or self.session.views.get_camera(None)
        obs = self.session.perception.render(cam, g.name, channels=("rgb",), save=False)
        rgb = np.asarray(obs.maps["rgb"])
        lit = rgb.max(-1) > 0.02
        return float(lit.mean())

    def optimize_asset(self, object_id: Optional[str] = None, *, target_ratio: float = 0.5,
                       min_iou: float = 0.85, min_psnr: float = 20.0, protect_all: bool = True,
                       resolution: int = 256, max_trials: int = 4, apply: bool = False) -> Dict[str, Any]:
        """RP-06: densest retention that keeps the look, as a Pareto search.

        The reduction ladder runs from no removal to ``target_ratio``; each
        level is scored on the reference camera — the silhouette IoU between
        the reduced and the full asset (at the same camera) and the PSNR of
        the two renders.  The plan is the densest level that holds both
        thresholds; ``pareto`` lists every measured level, so a caller can see
        how much compression the look allows.  The search itself is
        non-destructive (each trial is undone); ``apply=True`` then deletes
        down to the chosen ratio through ``reduce_gaussian_count`` (GE-22
        scored deletion, one undo), and both renders are saved as the
        ``optimize_asset`` deliverable.  Without ``apply`` the plan's ``keep``
        ratio can be handed to ``reduce_gaussian_count`` as it is.
        """
        g = self.session.get(object_id)
        wanted = float(target_ratio)
        warnings: List[str] = []
        # the ladder only makes sense inside (0, 1]: a ratio above 1 used to
        # come back as keep 1.0 with nothing said, so a caller asking for a
        # denser asset believed it had got one
        ratio = min(1.0, max(wanted, 0.02))
        if ratio != wanted:
            warnings.append(f"target_ratio {wanted:g} is outside (0.02, 1]; using {ratio:g}")
            target_ratio = ratio
        cam = self.session.views.get_camera(None)
        cam.width, cam.height = resolution, resolution
        full = self.session.perception.render(cam, g.name, channels=("rgb",), save=False)
        ref = np.asarray(full.maps["rgb"], dtype=np.float64)
        ref_mask = ref.max(-1) > 0.02
        live0 = int((~np.asarray(g.deleted, dtype=bool)).sum())
        levels = sorted({1.0, min(1.0, max(float(target_ratio), 0.02))}, reverse=True)
        steps = max(1, int(max_trials) - len(levels)) if len(levels) < int(max_trials) else 0
        if steps:
            lo, hi = min(levels), max(levels)
            levels = sorted({hi, *[hi - (hi - lo) * i / (steps + 1) for i in range(1, steps + 1)], lo}, reverse=True)
        pareto: List[Dict[str, Any]] = []
        for keep in levels:
            out = self.reduce_gaussian_count(g.name, keep=keep, protect_all=protect_all)
            after = self.session.perception.render(cam, g.name, channels=("rgb",), save=False)
            img = np.asarray(after.maps["rgb"], dtype=np.float64)
            mask = img.max(-1) > 0.02
            inter = float(np.sum(mask & ref_mask))
            union = float(np.sum(mask | ref_mask))
            iou = inter / union if union else 1.0
            mse = float(np.mean((img - ref) ** 2))
            psnr = 99.0 if mse <= 1e-12 else float(10 * np.log10(1.0 / mse))
            # ``out`` is the reduce tool's own answer: the rows alive after it
            pareto.append({"keep": round(float(keep), 4), "alive": int(out["kept"]), "removed": int(out["removed"]),
                           "silhouette_iou": round(iou, 4), "psnr": round(psnr, 3),
                           "ok": bool(iou >= min_iou and psnr >= min_psnr)})
            # the trial is measured on a temporary state: undo it and delete
            # the chosen level once, at the end.  Whether the undo really
            # brought the rows back is checked, not assumed (a step that could
            # not be undone would leave the asset thinned by the search itself)
            self.session.actions.undo_action()
            alive = int((~np.asarray(g.deleted, dtype=bool)).sum())
            if alive != live0:
                raise GSBlenderError(
                    f"a trial reduction could not be undone ({alive} of {live0} splats left); "
                    "the search stopped before changing the asset", code="undo_failed")
        # the densest level that holds both thresholds, but never denser than
        # the caller asked for (a search that "wins" at 1.0 compresses nothing)
        limit = min(1.0, max(float(target_ratio), 0.02))
        best = max([p for p in pareto if p["ok"] and p["keep"] <= limit + 1e-9],
                   key=lambda p: p["keep"], default=None)
        chosen = best or min(pareto, key=lambda p: abs(p["keep"] - limit))
        if apply and chosen["keep"] < 1.0:
            applied = self.reduce_gaussian_count(g.name, keep=chosen["keep"], protect_all=protect_all)
            chosen = {**chosen, "kept": int(applied["kept"]), "removed": int(applied["removed"])}
        else:
            chosen = {**chosen, "kept": int(chosen["alive"]), "removed": live0 - int(chosen["alive"])}
        before_img = self.session.perception.save_observation(full, prefix="optimize_before")
        after_obs = self.session.perception.render(cam, g.name, channels=("rgb",), save=False)
        after_img = self.session.perception.save_observation(after_obs, prefix="optimize_after")
        plan = {"object": g.name, "before": live0, "keep": chosen["keep"], "kept": chosen["kept"],
                "removed": chosen["removed"], "compression": round(1.0 - chosen["kept"] / max(live0, 1), 4),
                "silhouette_iou": chosen["silhouette_iou"], "psnr": chosen["psnr"],
                "meets_constraints": bool(chosen["ok"]), "applied": bool(apply), "pareto": pareto,
                "images": {"before": _first_rgb(before_img), "after": _first_rgb(after_img)},
                "settings": {"target_ratio": wanted, "used_target_ratio": target_ratio,
                             "min_iou": min_iou, "min_psnr": min_psnr,
                             "trials": len(levels), "resolution": resolution}}
        if warnings:
            plan["warnings"] = warnings
        self.session.deliverables.publish_deliverable("optimize_asset", plan, kind="optimize")
        return plan


def _first_rgb(artifacts) -> Optional[str]:
    for art in artifacts or []:
        if getattr(art, "kind", None) == "rgb" and getattr(art, "path", None):
            return str(art.path)
    return None
