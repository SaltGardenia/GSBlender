"""Multimodal spatial grounding (plan 2, #6 · MG-01 .. MG-07).

Every way an agent can say "this part" ends in the same place: a set of
gaussians with a region id.  Text, a reference image, a 3D point, a pixel, a
2D box on a camera, a 3D box, or any combination — and once a part has a name,
the *other* descriptions of it resolve to the same region instead of
re-segmenting it.

Model-backed descriptions (text, reference images) go through an optional
embedder passed by the caller (``embedder.segment(rgb, prompt, camera)`` /
``embedder.match(rgb, reference, camera)``); without one the toolkit still
answers from what it knows: region names and tags, material statistics and
geometry, and says so in ``method``.
"""

from __future__ import annotations

import re

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.results import GSBlenderError

ALIAS_TAG = "aliases"


class GroundingEngine:
    """MG-01 .. MG-07: turn any description into a gaussian region."""

    def __init__(self, session):
        self.session = session

    # ------------------------------------------------------------ plumbing
    def _region_rows(self, g, region_id: str) -> np.ndarray:
        rs = self.session.region_manager.set_for(g.name)
        if not rs.exists(region_id):
            raise GSBlenderError(f"region {region_id!r} does not exist", code="not_found")
        return np.nonzero(rs.mask(region_id) & ~g.deleted)[0]

    def _alias_store(self) -> Dict[str, Dict[str, List[str]]]:
        return self.session.__dict__.setdefault("_region_aliases", {})

    def _remember(self, object_id: str, region_id: str, alias: str) -> None:
        store = self._alias_store().setdefault(object_id, {})
        names = store.setdefault(region_id, [])
        if alias and alias not in names:
            names.append(alias)

    def _find_alias(self, object_id: str, query: str) -> Optional[str]:
        q = query.strip().lower()
        store = self._alias_store().get(object_id, {})
        for region_id, names in store.items():
            if q == region_id.lower() or q in (n.lower() for n in names):
                return region_id
        return None

    def _make_region(self, g, name: Optional[str], rows: np.ndarray, kind: str = "material",
                     description: str = "") -> str:
        rs = self.session.region_manager.set_for(g.name)
        base = name or f"ground_{len(rs.material) + len(rs.component) + 1:02d}"
        region = base
        i = 2
        while rs.exists(region):
            region = f"{base}_{i}"
            i += 1
        self.session.region_manager.create_region(region, indices=rows.tolist(), kind=kind,
                                                  description=description)
        return region

    def _finish(self, g, rows: np.ndarray, method: str, region_name: Optional[str] = None,
                description: str = "", extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        rows = np.unique(np.asarray(rows, dtype=np.int64))
        rows = rows[(rows >= 0) & (rows < g.count)]
        rows = rows[~g.deleted[rows]] if len(rows) else rows
        region = None
        if region_name is not None:
            region = self._make_region(g, region_name, rows, description=description)
            self._remember(g.name, region, description or region_name)
        mask = np.zeros(g.count, dtype=bool)
        mask[rows] = True
        self.session.selection.masks[g.name] = mask
        out = {
            "object": g.name,
            "method": method,
            "region": region,
            "gaussians": int(len(rows)),
            "ratio": float(len(rows) / max(int((~g.deleted).sum()), 1)),
            "centroid": g.position[rows].mean(0).round(5).tolist() if len(rows) else None,
            "bounds": [g.position[rows].min(0).round(5).tolist(),
                       g.position[rows].max(0).round(5).tolist()] if len(rows) else None,
            "sample": rows[:16].tolist(),
        }
        if len(rows) == 0:
            # an empty grounding is a finding, not a region to build on
            out["empty"] = True
            out["warning"] = (f"{method} grounding selected no gaussians; "
                              "no region contents were written")
        if extra:
            out.update(extra)
        return out

    # ------------------------------------------------------------ MG-01
    def ground_text_to_region(self, query: str, object_id: Optional[str] = None,
                              create_region: bool = True, embedder: Optional[Any] = None,
                              camera_id: Optional[str] = None, threshold: float = 0.5,
                              name: Optional[str] = None) -> Dict[str, Any]:
        """Text -> region.  Named parts resolve to their region; properties are
        matched against region tags and material statistics; a model embedder
        can segment what the text names.

        A query that names several properties resolves on all of them: "metallic
        gold" is the rows that are both metallic and gold, not every metallic
        row.  ``name`` overrides the region name (default: the query).
        """
        g = self.session.get(object_id)
        q = str(query).strip()
        region_name = name if name is not None else q
        known = self._find_alias(g.name, q)
        rs = self.session.region_manager.set_for(g.name)
        if known is None and rs.exists(q):
            known = q
        if known is not None:
            rows = self._region_rows(g, known)
            return self._finish(g, rows, "alias", region_name=region_name if create_region else None,
                                extra={"resolved_region": known, "query": q})

        # property descriptions: metallic / matte / bright / dark / red / ...
        # matched on the words the query is made of, so "the red part of the
        # surface" grounds on "red" and "a round body" (no property word)
        # stays unresolvable
        words = set(re.findall(r"[a-z]+", q.lower()))
        matched = self._property_parts(g, words) if words else {}
        if matched:
            rows = None
            for part in matched.values():
                hit = part["rows"]
                rows = hit if rows is None else np.intersect1d(rows, hit, assume_unique=True)
            out = self._finish(g, rows, "property", region_name=region_name if create_region else None,
                               description=q, extra={"query": q, "matched": {
                                   w: {"property": p["property"], "gaussians": int(len(p["rows"]))}
                                   for w, p in matched.items()}})
            if len(matched) > 1:
                out["intersection"] = True
            return out

        if embedder is not None and hasattr(embedder, "segment"):
            out = self.session.selection.select_by_text_prompt(q, g.name, camera_id, embedder,
                                                              threshold=threshold)
            rows = np.nonzero(self.session.selection.get_selection(g.name))[0]
            return self._finish(g, rows, "embedder", region_name=region_name if create_region else None,
                                description=q, extra={"query": q, "embedder": out.get("selected")})
        raise GSBlenderError(
            f"cannot ground {q!r}: not a known region/alias and not a property the toolkit "
            "can measure here (name a property like 'metallic', 'bright', 'red', "
            "or pass embedder= for a text-promptable segmenter)",
            code="unresolvable",
        )

    def _property_parts(self, g, words: set) -> Dict[str, Dict[str, Any]]:
        """The per-word property matches of a query (empty when no word matches)."""
        parts: Dict[str, Dict[str, Any]] = {}
        for word in sorted(words):
            rows, prop = self._word_rows(g, word)
            if rows is not None:
                parts[word] = {"property": prop, "rows": np.asarray(rows, dtype=np.int64)}
        return parts

    def _word_rows(self, g, word: str):
        """Rows matching one property word, and which property it named."""
        metallic = g.metallic
        rough = g.roughness
        lum = g.albedo @ np.array([0.2126, 0.7152, 0.0722])
        active = ~g.deleted
        lo, hi = np.percentile(metallic[active], [15, 85])
        rlo, rhi = np.percentile(rough[active], [15, 85])
        llo, lhi = np.percentile(lum[active], [15, 85])
        if word in ("metal", "metallic", "shiny", "reflective"):
            return np.nonzero(active & (metallic >= hi))[0], "metallic"
        if word in ("matte", "innocuous", "dull"):
            return np.nonzero(active & (metallic <= lo))[0], "matte"
        if word == "rough":
            return np.nonzero(active & (rough >= rhi))[0], "rough"
        if word in ("smooth", "gloss", "glossy"):
            return np.nonzero(active & (rough <= rlo))[0], "smooth"
        if word in ("dark", "shadow"):
            return np.nonzero(active & (lum <= llo))[0], "dark"
        if word in ("bright", "light", "white"):
            return np.nonzero(active & (lum >= lhi))[0], "bright"
        colour = self._colour_word(word, g.albedo)
        if colour is not None:
            dist = np.linalg.norm(g.albedo - colour, axis=1)
            thr = np.percentile(dist[active], 20)
            return np.nonzero(active & (dist <= thr))[0], "colour"
        return None, None

    def _colour_word(self, word: str, albedo: np.ndarray) -> Optional[np.ndarray]:
        palette = {
            "red": (0.8, 0.15, 0.15),
            "green": (0.2, 0.6, 0.25),
            "blue": (0.2, 0.3, 0.8),
            "yellow": (0.85, 0.8, 0.2),
            "gold": (0.85, 0.68, 0.25),
            "purple": (0.55, 0.3, 0.7),
        }
        return np.asarray(palette[word]) if word in palette else None

    def ground_image_to_region(self, reference: Optional[np.ndarray] = None, object_id: Optional[str] = None,
                               camera_id: Optional[str] = None, embedder: Optional[Any] = None,
                               region_id: Optional[str] = None, name: Optional[str] = None,
                               threshold: float = 0.5) -> Dict[str, Any]:
        """Reference image -> region.

        Without an embedder a bare image is matched by colour (median colour of
        the reference against the albedo); with one the embedder decides the
        mask on the current view.
        """
        g = self.session.get(object_id)
        if embedder is not None and reference is not None and hasattr(embedder, "match"):
            out = self.session.selection.select_by_reference_image(reference, g.name, camera_id,
                                                                  embedder, threshold=threshold)
            rows = np.nonzero(self.session.selection.get_selection(g.name))[0]
            return self._finish(g, rows, "embedder", region_name=name, extra={"embedder": out.get("selected")})
        if region_id is not None:
            rows = self._region_rows(g, region_id)
            return self._finish(g, rows, "reference_region", extra={"source_region": region_id})
        if reference is None:
            raise GSBlenderError("give a reference image, a region id or an embedder", code="bad_argument")
        ref = np.asarray(reference, dtype=np.float64)
        if ref.ndim == 3:
            ref = ref.reshape(-1, ref.shape[-1])
        ref = ref[:, :3]
        target = np.median(ref, axis=0)
        alb = g.albedo
        dist = np.linalg.norm(alb - target, axis=1)
        thr = np.percentile(dist[~g.deleted], 20)
        rows = np.nonzero((~g.deleted) & (dist <= thr))[0]
        return self._finish(g, rows, "colour_match", region_name=name,
                            extra={"reference_colour": target.round(4).tolist()})

    # ------------------------------------------------------------ MG-03
    def ground_point_to_gaussian(self, point: Sequence[float], object_id: Optional[str] = None,
                                 radius: Optional[float] = None, name: Optional[str] = None,
                                 grow: bool = True) -> Dict[str, Any]:
        """3D point -> the gaussian there and a patch around it (surface-grown)."""
        g = self.session.get(object_id)
        p = np.asarray(point, dtype=np.float64).reshape(-1)
        if p.size != 3:
            raise GSBlenderError("point must be three numbers", code="bad_argument")
        d = np.linalg.norm(g.position.astype(np.float64) - p, axis=1)
        d[g.deleted] = np.inf
        nearest = int(np.argmin(d))
        if radius is None:
            radius = float(np.median(g.scale[~g.deleted]) * 4.0) if (~g.deleted).any() else 0.01
        rows = np.nonzero(~g.deleted & (d <= max(radius, float(d[nearest]))))[0]
        method = "sphere"
        if grow and len(rows):
            # grow along the surface: connected from the hit gaussian within the
            # same radius, so a point on the handle does not flood the body
            try:
                gr = self.session.surface.graph(g.name)
                live = gr.masks["rows"]
                local = {int(r): i for i, r in enumerate(live.tolist())}
                if int(nearest) in local:
                    frontier = {local[int(nearest)]}
                    seen = set(frontier)
                    limit = int(len(live))
                    while frontier and len(seen) < limit:
                        nxt = set()
                        for n in frontier:
                            for nb in gr.neighbors(n).tolist():
                                if nb in seen:
                                    continue
                                if d[int(live[nb])] <= radius * 1.5:
                                    nxt.add(int(nb))
                        seen |= nxt
                        frontier = nxt
                    grown = np.array([int(live[i]) for i in seen])
                    if len(grown) > len(rows):
                        rows = grown
                        method = "surface_grown"
            except Exception:  # the graph is optional here
                method = "sphere"
        return self._finish(g, rows, method, region_name=name,
                            extra={"nearest": nearest, "distance": float(d[nearest]), "radius": radius})

    # ------------------------------------------------------------ MG-04
    def ground_pixel_to_gaussian(self, x: int, y: int, object_id: Optional[str] = None,
                                 camera_id: Optional[str] = None, radius: int = 1,
                                 name: Optional[str] = None) -> Dict[str, Any]:
        """Pixel -> the gaussians under that pixel."""
        g = self.session.get(object_id)
        cam = self.session.views.get_camera(camera_id)
        obs = self.session.perception.render(cam, g.name, channels=("gaussian_id", "alpha"), save=False,
                                            collect_visibility=False)
        ids = np.asarray(obs.maps["gaussian_id"])
        h, w = ids.shape[:2]
        x, y = int(x), int(y)
        if not (0 <= x < w and 0 <= y < h):
            raise GSBlenderError(f"pixel ({x}, {y}) is outside the {w}x{h} camera", code="bad_argument")
        r = max(0, int(radius))
        patch = ids[max(0, y - r): y + r + 1, max(0, x - r): x + r + 1].reshape(-1)
        ids_hit = np.unique(patch[patch >= 0])
        if ids_hit.size == 0:
            # where the object is, so the caller can pick a pixel on it or a
            # wider radius instead of guessing again
            ys, xs = np.nonzero(np.asarray(obs.maps["alpha"]) > 0.05)
            where = f"the object covers x {xs.min()}..{xs.max()}, y {ys.min()}..{ys.max()}" \
                if xs.size else "the object is not visible from this camera"
            raise GSBlenderError(f"no gaussian under pixel ({x}, {y}) on camera {cam.name!r}: {where}",
                                 code="not_found")
        return self._finish(g, ids_hit, "pixel", region_name=name,
                            extra={"pixel": [x, y], "camera": cam.name, "gaussian_id": int(ids_hit[0])})

    # ------------------------------------------------------------ MG-05
    def ground_bbox_to_region(self, bbox: Sequence[float], space: str = "world",
                              object_id: Optional[str] = None, camera_id: Optional[str] = None,
                              mode: str = "inside", name: Optional[str] = None) -> Dict[str, Any]:
        """2D box on a camera (``space="camera"``, pixels, row 0 = top) or 3D box -> region."""
        g = self.session.get(object_id)
        b = np.asarray(bbox, dtype=np.float64).reshape(-1)
        if space not in ("world", "camera"):
            raise GSBlenderError(f"unknown bbox space {space!r}; use 'world' or 'camera' (pixels)",
                                 code="bad_argument")
        if space == "world":
            if b.size != 6:
                raise GSBlenderError("world bbox must be [xmin, ymin, zmin, xmax, ymax, zmax]", code="bad_argument")
            lo = np.minimum(b[:3], b[3:])
            hi = np.maximum(b[:3], b[3:])
            p = g.position.astype(np.float64)
            inside = np.all((p >= lo) & (p <= hi), axis=1)
            rows = np.nonzero(inside & ~g.deleted)[0]
            return self._finish(g, rows, "world_box", region_name=name, extra={"bounds": [lo.tolist(), hi.tolist()]})
        if b.size != 4:
            raise GSBlenderError("camera bbox must be [x0, y0, x1, y1] in pixels", code="bad_argument")
        cam = self.session.views.get_camera(camera_id)
        obs = self.session.perception.render(cam, g.name, channels=("gaussian_id",), save=False,
                                            collect_visibility=False)
        ids = np.asarray(obs.maps["gaussian_id"])
        x0, y0, x1, y1 = [int(round(v)) for v in (min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3]))]
        h, w = ids.shape[:2]
        x0 = max(0, min(w - 1, x0)); x1 = max(0, min(w - 1, x1))
        y0 = max(0, min(h - 1, y0)); y1 = max(0, min(h - 1, y1))
        patch = ids[y0:y1 + 1, x0:x1 + 1].reshape(-1)
        ids_hit = np.unique(patch[patch >= 0])
        if ids_hit.size == 0:
            raise GSBlenderError(
                f"no gaussian in box {[x0, y0, x1, y1]} on camera {cam.name!r}; camera boxes are "
                f"image pixels (row 0 is the top), the image is {w}x{h}", code="not_found")
        return self._finish(g, ids_hit, "camera_box", region_name=name,
                            extra={"camera": cam.name, "bbox": [x0, y0, x1, y1], "mode": mode})

    # ------------------------------------------------------------ MG-06
    def ground_multimodal_query(self, text: Optional[str] = None, point: Optional[Sequence[float]] = None,
                                pixel: Optional[Sequence[int]] = None, bbox: Optional[Sequence[float]] = None,
                                bbox_space: str = "world", region_id: Optional[str] = None,
                                strip_plane: Optional[Sequence[float]] = None,
                                object_id: Optional[str] = None, camera_id: Optional[str] = None,
                                name: Optional[str] = None, combine: str = "intersect",
                                pixel_radius: int = 1) -> Dict[str, Any]:
        """Combine several descriptions into one region.

        ``combine="intersect"`` keeps gaussians every description agrees on,
        ``"union"`` keeps the union, ``"difference"`` removes the later ones
        from the first (e.g. "metallic handle, not the lid").
        ``strip_plane`` = [nx, ny, nz, d] keeps ``n.p < d`` after everything else.
        """
        g = self.session.get(object_id)
        parts: List[Dict[str, Any]] = []
        sets: List[np.ndarray] = []
        # a 2-D box is in image pixels; "pixel" / "screen" are the names an
        # agent reaches for
        space = "camera" if bbox_space in ("pixel", "screen") else bbox_space
        for kind, value, kwargs in (
            ("text", text, {"embedder": None}),
            ("point", point, {"grow": True}),
            ("pixel", pixel, {}),   # same radius semantics as MG-04 (pixel_radius)
            ("bbox", bbox, {"space": space}),
            ("region", region_id, {}),
        ):
            if value is None:
                continue
            if kind == "text":
                out = self.ground_text_to_region(value, g.name, create_region=False)
            elif kind == "point":
                out = self.ground_point_to_gaussian(value, g.name, grow=True)
            elif kind == "pixel":
                out = self.ground_pixel_to_gaussian(int(value[0]), int(value[1]), g.name, camera_id,
                                                    radius=int(pixel_radius))
            elif kind == "bbox":
                out = self.ground_bbox_to_region(value, space, g.name, camera_id)
            else:
                out = self.ground_text_to_region(value, g.name, create_region=False)
            # every grounding call also writes its set to the selection
            sets.append(np.nonzero(self.session.selection.get_selection(g.name))[0])
            parts.append({k: out[k] for k in ("method", "gaussians", "ratio")})
        if not sets:
            raise GSBlenderError("give at least one description", code="bad_argument")
        base = sets[0]
        for s in sets[1:]:
            if combine == "union":
                base = np.union1d(base, s)
            elif combine == "difference":
                base = np.setdiff1d(base, s)
            else:
                base = np.intersect1d(base, s)
        if strip_plane is not None:
            n = np.asarray(strip_plane, dtype=np.float64).reshape(-1)
            if n.size != 4:
                raise GSBlenderError("strip_plane must be [nx, ny, nz, d]", code="bad_argument")
            keep = g.position[base].astype(np.float64) @ n[:3] < n[3]
            base = base[keep]
        out = self._finish(g, base, f"multimodal:{combine}", region_name=name,
                           extra={"parts": parts, "combine": combine})
        if combine == "intersect" and len(parts) > 1 and len(base) == 0:
            # an empty intersection usually means one description matched
            # nothing or two matched disjoint sets: name the part counts so
            # the caller can see which (an empty region is never what was meant)
            out["warning"] = ("the descriptions do not intersect; part counts: "
                              + ", ".join(f"{p['method']}={p['gaussians']}" for p in parts))
        return out

    # ------------------------------------------------------------ MG-07
    def resolve_ambiguous_region(self, query: str, object_id: Optional[str] = None,
                                 max_candidates: int = 5) -> Dict[str, Any]:
        """Several candidate regions for one description, scored, with a pick."""
        g = self.session.get(object_id)
        rs = self.session.region_manager.set_for(g.name)
        q = query.strip().lower()
        candidates = []
        for region_id in list(rs.material) + list(rs.component):
            reg = rs.get(region_id)
            score = 0.0
            if q == region_id.lower():
                score = 1.0
            elif q in region_id.lower():
                # "handle" names both handle and handle_2; a query that merely
                # contains a region name says nothing about this region
                score = 0.6 + 0.2 * (len(q) / max(len(region_id), 1))
            elif any(q in a.lower() for a in self._alias_store().get(g.name, {}).get(region_id, [])):
                score = 0.9
            elif q and any(q in str(t).lower() for t in reg.tags.values()):
                score = 0.5
            if score > 0:
                rows = self._region_rows(g, region_id)
                candidates.append({"region": region_id, "score": score, "gaussians": int(len(rows)),
                                   "kind": reg.kind})
        candidates.sort(key=lambda c: -c["score"])
        candidates = candidates[:max_candidates]
        best = candidates[0] if candidates else None
        # several regions that are all plausible for the same words: the exact
        # name still wins, but the agent is told it has to choose otherwise
        ambiguous = bool(best and len(candidates) > 1 and
                         (candidates[1]["score"] >= 0.5 or candidates[0]["score"] < 1.0))
        out = {"object": g.name, "query": query, "candidates": candidates,
               "best": best["region"] if best else None, "ambiguous": ambiguous,
               "resolution": ("none" if best is None else
                              "unique" if not ambiguous else "ask" )}
        if best is not None:
            out["selected"] = self._finish(g, self._region_rows(g, best["region"]), "resolved",
                                           extra={"resolved_region": best["region"]})
        return out

    # ------------------------------------------------------------ aliases
    def register_region_alias(self, region_id: str, alias: str, object_id: Optional[str] = None) -> Dict[str, Any]:
        """Several descriptions for one region: store another name for it."""
        g = self.session.get(object_id)
        self._region_rows(g, region_id)          # validates the region
        self._remember(g.name, region_id, alias)
        return {"region": region_id, "aliases": self._alias_store()[g.name][region_id]}
