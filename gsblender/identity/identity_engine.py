"""Gaussian identity tracking across edits (plan 2, #1 · ID-01 .. ID-07).

Row ids stop meaning anything as soon as an asset is edited: deletion hides
rows, compaction renumbers them, duplication appends, merges absorb rows and a
densification step reinitialises whole neighbourhoods.  The toolkit therefore
keeps a stable identity per gaussian (``GaussianObject.stable_id``) and a
lineage table (``origin`` / ``merged_into`` / ``split_from``) that every
structural edit updates (see :mod:`gsblender.core.identity`).

The tools in this module answer the questions an agent actually asks after an
edit — "is my region still my region?", "which gaussians are new?", "which
ones died?" — and repair selections that point at stale rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.gaussian import GaussianObject
from gsblender.core.identity import (
    LINEAGE_KINDS,
    EMPTY,
    ensure_ids,
    ensure_lineage,
    select_rows,
)
from gsblender.core.results import GSBlenderError

ORIGIN = LINEAGE_KINDS.index("origin")
MERGED_INTO = LINEAGE_KINDS.index("merged_into")
SPLIT_FROM = LINEAGE_KINDS.index("split_from")


def lineage_array(obj) -> np.ndarray:
    """(N, 3) lineage table regardless of how the object was created."""
    return ensure_lineage(obj)


@dataclass
class RegionSnapshot:
    """What a region looked like at one moment (ids + positions)."""

    name: str
    kind: str
    object_id: str
    ids: np.ndarray
    positions: np.ndarray
    version: int
    labels: Dict[str, Any]


def _nearest(points: np.ndarray, queries: np.ndarray, k: int = 1):
    """Exact nearest neighbours for small identity queries.

    ``gsblender.core.pointcloud.knn`` is tuned for whole-asset neighbourhoods
    and thins dense voxels; identity repair asks a handful of questions and
    needs a plain, exact answer, so it uses a KD tree when scipy is present.
    """
    points = np.asarray(points, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64).reshape(-1, 3)
    k = int(min(max(k, 1), max(len(points), 1)))
    if len(points) == 0 or len(queries) == 0:
        return np.full((len(queries), k), -1, np.int64), np.full((len(queries), k), np.inf)
    try:
        from scipy.spatial import cKDTree

        dist, idx = cKDTree(points).query(queries, k=k)
    except ImportError:  # pragma: no cover - scipy is a dev/eval extra
        dist = np.sqrt(((queries[:, None, :] - points[None, :, :]) ** 2).sum(-1))
        idx = np.argsort(dist, axis=1)[:, :k]
        dist = np.take_along_axis(dist, idx, axis=1)
    dist = np.asarray(dist, dtype=np.float64).reshape(len(queries), k)
    idx = np.asarray(idx, dtype=np.int64).reshape(len(queries), k)
    return idx, dist


class IdentityEngine:
    """ID-01 .. ID-07: stable identities, lineage and staleness repair."""

    def __init__(self, session):
        self.session = session

    # ------------------------------------------------------------ helpers
    def _snapshot(self, ids: np.ndarray, positions: np.ndarray) -> Dict[str, Any]:
        return {"ids": np.array(ids, dtype=np.int64), "positions": np.array(positions, dtype=np.float64)}

    def _hash(self, pos: np.ndarray) -> np.ndarray:
        """Deterministic 63-bit fingerprint per position (for exact re-matching)."""
        q = np.round(np.asarray(pos, dtype=np.float64) * 1e4).astype(np.int64)
        h = (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791)
        return h & np.int64(0x7FFFFFFFFFFFFFFF)

    def _id_lookup(self, obj) -> Dict[int, int]:
        return {int(v): i for i, v in enumerate(ensure_ids(obj).tolist())}

    # ------------------------------------------------------------ ID-01
    def get_gaussian_identity(self, indices=None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """Stable id, lineage links and current state of a few gaussians."""
        g = self.session.get(object_id)
        rows = select_rows(g, indices)[:64]
        ids = ensure_ids(g)
        lin = lineage_array(g)
        out = []
        for r in rows.tolist():
            out.append({
                "row": int(r),
                "stable_id": int(ids[r]),
                "origin": None if int(lin[r, ORIGIN]) < 0 else int(lin[r, ORIGIN]),
                "merged_into": None if int(lin[r, MERGED_INTO]) < 0 else int(lin[r, MERGED_INTO]),
                "split_from": None if int(lin[r, SPLIT_FROM]) < 0 else int(lin[r, SPLIT_FROM]),
                "deleted": bool(g.deleted[r]),
                "position": g.position[r].tolist(),
                "scale": g.scale[r].tolist(),
                "opacity": float(g.opacity[r]),
                "albedo": g.albedo[r].tolist(),
                "roughness": float(g.roughness[r]),
                "metallic": float(g.metallic[r]),
            })
        return {"object": g.name, "count": int(len(rows)), "gaussians": out,
                "id_range": [int(ids.min()), int(ids.max())] if ids.size else None,
                "id_persistent": bool(g.metadata.get("id_persistent", False))}

    # ------------------------------------------------------------ ID-02
    def track_gaussian_lineage(self, stable_id: int, object_id: Optional[str] = None,
                               depth: int = 4) -> Dict[str, Any]:
        """Walk origin / merge / split links around one gaussian.

        ``stable_id`` may name a live gaussian or one that compaction removed;
        dead ids are answered from the object's lineage records.
        """
        g = self.session.get(object_id)
        ids = ensure_ids(g)
        lin = lineage_array(g)
        lookup = self._id_lookup(g)
        root = int(stable_id)
        live = root in lookup
        merged_from_all = g.extra_properties.get("merged_from", {}) or {}
        duplicated_from = g.extra_properties.get("duplicated_from", {}) or {}
        dead = dict(getattr(g, "dead_id_parents", {}) or {})

        def node(v: int) -> Dict[str, Any]:
            r = lookup.get(v)
            if r is None:
                return {"stable_id": v, "row": None, "alive": False,
                        "merged_into": dead.get(v), "position": self._remembered(g, v)}
            return {
                "stable_id": int(v),
                "row": int(r),
                "alive": not bool(g.deleted[r]),
                "position": [round(float(x), 6) for x in g.position[r]],
                "origin": None if int(lin[r, ORIGIN]) < 0 else int(lin[r, ORIGIN]),
                "merged_into": None if int(lin[r, MERGED_INTO]) < 0 else int(lin[r, MERGED_INTO]),
                "split_from": None if int(lin[r, SPLIT_FROM]) < 0 else int(lin[r, SPLIT_FROM]),
            }

        if not live and root not in dead:
            raise GSBlenderError(f"stable id {stable_id} is unknown in {g.name!r}", code="not_found")

        ancestors: List[Dict[str, Any]] = []
        seen = {root}
        cur = root
        for _ in range(max(0, depth)):
            n = node(cur)
            parent = n.get("origin")
            if parent is None or parent in seen:
                if not n.get("alive") and n.get("merged_into") is not None and n["merged_into"] not in seen:
                    # a merged-away gaussian continues as its survivor
                    seen.add(n["merged_into"])
                    ancestors.append(node(n["merged_into"]))
                    cur = int(n["merged_into"])
                    continue
                break
            seen.add(parent)
            ancestors.append(node(parent))
            cur = parent

        children = [node(int(v)) for v in ids.tolist()
                    if int(lin[lookup[int(v)], ORIGIN]) in seen]
        children += [node(int(v)) for v in duplicated_from.keys()
                     if int(duplicated_from[v]) in seen and int(v) in lookup]
        kind = ("merged" if root in merged_from_all or (live and int(lin[lookup[root], ORIGIN]) >= 0)
                else "split" if live and int(lin[lookup[root], SPLIT_FROM]) >= 0
                else "dead" if not live else "original")
        return {
            "object": g.name,
            "root": node(root),
            "ancestors": ancestors,
            "descendants": children[:64],
            "merged_from": list(merged_from_all.get(root, [])),
            "kind": kind,
        }

    # ------------------------------------------------------------ ID-03
    def match_gaussians(self, source, target=None, max_distance: Optional[float] = None,
                        allow_merge: bool = True) -> Dict[str, Any]:
        """Match two versions of an asset: stable ids first, then geometry.

        ``source`` / ``target`` are session object names or asset paths
        (``.ply`` / ``.npz``); a path is loaded into the session if needed.
        Geometry matching queries both ways, so splits (1 -> N) and merges
        (N -> 1) both resolve; ``pairs`` always point source -> target.
        """
        gs = self._resolve_object(source)
        if target is None:
            raise GSBlenderError("match_gaussians needs a target version", code="bad_argument")
        gt = self._resolve_object(target)
        if gt is gs:
            raise GSBlenderError("source and target are the same object", code="bad_argument")
        ids_s, ids_t = ensure_ids(gs), ensure_ids(gt)
        lin_t = lineage_array(gt)
        live_s = np.nonzero(~gs.deleted)[0]
        live_t = np.nonzero(~gt.deleted)[0]
        radius = max(float(np.linalg.norm(gt.bounds()[1] - gt.bounds()[0])) * 0.5, 1e-6)
        limit = float(max_distance if max_distance is not None else radius * 0.02)

        pos_t = {int(v): i for i, v in enumerate(ids_t.tolist())}
        matched = []
        used_t = set()
        for rs in live_s.tolist():
            rt = pos_t.get(int(ids_s[rs]))
            if rt is not None and rt not in used_t and not gt.deleted[rt]:
                used_t.add(rt)
                matched.append((rs, rt, 1.0, "stable_id"))

        taken = {m[0] for m in matched}
        open_s = np.array([r for r in live_s.tolist() if r not in taken], dtype=np.int64)
        open_t = np.array([r for r in live_t.tolist() if r not in used_t], dtype=np.int64)
        if open_s.size and open_t.size:
            idx_t, dist_s = _nearest(gt.position[open_t],
                                gs.position[open_s].astype(np.float64), k=1)
            for k, rs in enumerate(open_s.tolist()):
                if int(idx_t[k, 0]) < 0 or float(dist_s[k, 0]) > limit:
                    continue
                rt = open_t[int(idx_t[k, 0])]
                conf = float(np.clip(1.0 - float(dist_s[k, 0]) / limit, 0.0, 0.999))
                matched.append((rs, rt, conf, "geometry"))
                used_t.add(rt)

        # a source row whose target row was absorbed by a merge resolves to the
        # survivor, so merges are visible in the report instead of as "missing"
        greedy = [m for m in matched if m[3] == "geometry"]
        if allow_merge:
            survivors = {m[1] for m in matched}
            for rs, rt, conf, _ in greedy:
                prev = int(lin_t[rt, MERGED_INTO])
                hops = 0
                while prev >= 0 and hops < 8:
                    r_surv = pos_t.get(prev)
                    if r_surv is not None and r_surv not in survivors:
                        matched.append((rs, r_surv, conf * 0.9, "merged_target"))
                        break
                    prev = int(lin_t[r_surv, MERGED_INTO]) if r_surv is not None else -1
                    hops += 1

        by_method: Dict[str, int] = {}
        for m in matched:
            by_method[m[3]] = by_method.get(m[3], 0) + 1
        matched_src = {m[0] for m in matched}
        matched_tgt = {m[1] for m in matched}
        unmatched_s = [int(r) for r in live_s.tolist() if r not in matched_src]
        unmatched_t = [int(r) for r in live_t.tolist() if r not in matched_tgt]
        conf = float(np.mean([m[2] for m in matched])) if matched else 0.0
        return {
            "source": gs.name,
            "target": gt.name,
            "matched": len(matched),
            "by_method": by_method,
            "by_stable_id": by_method.get("stable_id", 0),
            "by_geometry": by_method.get("geometry", 0),
            "unmatched_source": len(unmatched_s),
            "unmatched_target": len(unmatched_t),
            "coverage": len(matched_src) / max(len(live_s), 1),
            "confidence": conf,
            "max_distance": limit,
            "pairs": [{"source_row": int(a), "source_id": int(ids_s[a]), "target_row": int(b),
                       "target_id": int(ids_t[b]), "confidence": round(float(c), 4), "method": mth}
                      for a, b, c, mth in matched[:200]],
            "unmatched_source_ids": [int(ids_s[r]) for r in unmatched_s[:64]],
            "unmatched_target_ids": [int(ids_t[r]) for r in unmatched_t[:64]],
        }

    def _resolve_object(self, obj_or_path) -> GaussianObject:
        if isinstance(obj_or_path, GaussianObject):
            return obj_or_path
        if obj_or_path is None:
            return self.session.get()
        name = str(obj_or_path)
        if name in self.session.objects:
            return self.session.objects[name]
        from pathlib import Path

        if Path(name).exists():
            return self.session.load(name, name=Path(name).stem)
        raise GSBlenderError(f"object or asset {name!r} not found", code="not_found")

    # ------------------------------------------------------------ ID-04
    def snapshot_region(self, region_id: str, object_id: Optional[str] = None,
                        label: Optional[str] = None) -> Dict[str, Any]:
        """Record a region's identity now, so ID-04 can trace it after edits."""
        g = self.session.get(object_id)
        rs = self.session.region_manager.set_for(g.name)
        reg = rs.get(region_id)
        rows = np.nonzero(rs.mask(region_id) & ~g.deleted)[0]
        ids = ensure_ids(g)[rows]
        key = label or region_id
        store = self.session.__dict__.setdefault("_region_history", {})
        store.setdefault(key, []).append(RegionSnapshot(
            name=region_id, kind=reg.kind, object_id=g.name, ids=np.array(ids),
            positions=g.position[rows].astype(np.float64).copy(), version=self.session.version,
            labels={"kind": reg.kind, "description": reg.description, "tags": dict(reg.tags)},
        ))
        return {"region": region_id, "label": key, "object": g.name, "gaussians": int(len(rows)),
                "state_version": self.session.version}

    def track_region_lineage(self, region_id: str, label: Optional[str] = None,
                             object_id: Optional[str] = None) -> Dict[str, Any]:
        """Compare a region with its snapshot: survived / died / born / moved."""
        g = self.session.get(object_id)
        store = self.session.__dict__.setdefault("_region_history", {})
        key = label or region_id
        snaps = store.get(key)
        if not snaps:
            raise GSBlenderError(f"no snapshot for region {key!r}; ID-04 snapshots on first call",
                                 code="not_found")
        snap = snaps[-1]
        if self._region_ids_mismatch(g):
            self._remap_regions(g)
        rs = self.session.region_manager.set_for(g.name)
        ids_now = ensure_ids(g)
        if rs.exists(region_id):
            current_rows = np.nonzero(rs.mask(region_id))[0]
            cur_ids = set(ids_now[current_rows].tolist())
        else:
            # split / rename / delete removed the name: the snapshot's
            # gaussians (matched by stable id) are still in the object, spread
            # over the regions that took them.  Counting them as "died" told an
            # agent to re-segment when all it needed was the new names.
            cur_ids = set(int(v) for v in snap.ids.tolist()) & set(ids_now.tolist())
            current_rows = np.nonzero(np.isin(ids_now, list(cur_ids)))[0]
        old_ids = set(int(v) for v in snap.ids.tolist())
        survived = old_ids & cur_ids
        dead = old_ids - cur_ids
        born = cur_ids - old_ids
        successors = self._successors(g, old_ids, region_id) if not rs.exists(region_id) else []
        moved = 0
        if survived:
            lookup = self._id_lookup(g)
            order = sorted(survived)
            rows_now = np.array([lookup[i] for i in order])
            rows_before = np.array([int(np.nonzero(snap.ids == i)[0][0]) for i in order])
            d = np.linalg.norm(g.position[rows_now].astype(np.float64) - snap.positions[rows_before], axis=1)
            moved = int((d > 1e-5).sum())
        drift = float(len(dead) / max(len(old_ids), 1))
        if not rs.exists(region_id):
            if successors:
                recommendation = (f"region {region_id!r} no longer exists; its gaussians are in "
                                  f"{[d['name'] for d in successors][:4]}")
            else:
                recommendation = (f"region {region_id!r} no longer exists; its gaussians are now in "
                                  f"no other region")
        else:
            recommendation = ("stable" if drift < 0.05 else
                              "refresh mask" if drift < 0.3 else "re-segment region")
        return {
            "region": region_id,
            "label": key,
            "object": g.name,
            "snapshot_version": snap.version,
            "current_version": self.session.version,
            "count_before": len(old_ids),
            "count_after": len(cur_ids),
            "survived": len(survived),
            "died": len(dead),
            "born": len(born),
            "moved": moved,
            "overlap": float(len(survived) / max(len(old_ids | cur_ids), 1)),
            "drift": drift,
            "recommendation": recommendation,
            "successors": successors,
            "living_ids": sorted(survived)[:64],
            "dead_ids": sorted(dead)[:64],
        }

    def _successors(self, g, old_ids, region_id: str, limit: int = 8) -> List[Dict[str, Any]]:
        """Regions other than ``region_id`` that hold the snapshot's gaussians now.

        A split turns ``top`` into ``top.1`` / ``top.2`` (``shares`` each); a
        rename leaves every gaussian under the new name.
        """
        rs = self.session.regions.get(g.name)
        if rs is None:
            return []
        ids_now = ensure_ids(g)
        out = []
        for space in (rs.material, rs.component):
            for r in space.values():
                if r.name == region_id or r.mask is None or len(r.mask) != g.count:
                    continue
                shares = int(len(old_ids & set(ids_now[np.nonzero(rs.mask(r.name))[0]].tolist())))
                if shares:
                    out.append({"name": r.name, "shares": shares})
        out.sort(key=lambda d: -d["shares"])
        return out[:limit]

    def _remembered(self, g, sid: int):
        pos = (getattr(g, "removed_positions", {}) or {}).get(sid)
        return [round(float(x), 6) for x in pos] if pos else None


    # -------------------------------------------------- region row bookkeeping
    def _region_ids_mismatch(self, g) -> bool:
        rs = self.session.regions.get(g.name)
        if rs is None:
            return False
        for reg in list(rs.material.values()) + list(rs.component.values()):
            if reg.mask is not None and len(reg.mask) != g.count:
                return True
        return False

    def _remap_regions(self, g) -> Dict[str, int]:
        """Rebuild region masks from the ids the region was drawn on.

        ``compact()`` renumbers rows; older masks keep their old length and
        would otherwise index shifted gaussians.  Each mask is re-mapped through
        the region's recorded ids (its snapshot) so it keeps describing the
        same surface.
        """
        rs = self.session.regions.get(g.name)
        if rs is None:
            return {}
        lookup = self._id_lookup(g)
        store = self.session.__dict__.setdefault("_region_history", {})
        remapped: Dict[str, int] = {}
        for reg in list(rs.material.values()) + list(rs.component.values()):
            if reg.mask is None or len(reg.mask) == g.count:
                continue
            snap = store.get(reg.name)
            mask = np.zeros(g.count, dtype=bool)
            if snap:
                ids = set(int(v) for v in snap[-1].ids.tolist())
                rows = [r for r in lookup.values() if int(g.stable_id[r]) in ids]
                mask[rows] = True
            remapped[reg.name] = int(mask.sum())
            reg.mask = mask
        return remapped

    # ------------------------------------------------------------ ID-05
    def resolve_stale_selection(self, indices=None, object_id: Optional[str] = None,
                                radius: Optional[float] = None,
                                position: Optional[Sequence[float]] = None) -> Dict[str, Any]:
        """Repair a selection whose rows/ids no longer exist by nearest-geometry matching.

        ``indices`` may contain stable ids, row ids or a boolean mask. Rows that
        do not exist here are matched to the nearest live gaussian within
        ``radius`` (default 2% of the asset radius). ``position`` lets an agent
        repair a single remembered point instead of a list.
        """
        g = self.session.get(object_id)
        if self._region_ids_mismatch(g):
            # rows were renumbered after the regions were drawn: remap them by id
            self._remap_regions(g)
        if position is not None and not np.isfinite(np.asarray(position, dtype=np.float64)).all():
            raise GSBlenderError("position must be three finite numbers", code="bad_argument")
        ids = ensure_ids(g)
        live = np.nonzero(~g.deleted)[0]
        lookup = self._id_lookup(g)

        stale_ids: List[int] = []
        good_rows: List[int] = []
        points: List[np.ndarray] = []
        if position is not None:
            points.append(np.asarray(position, dtype=np.float64).reshape(3))
        else:
            arr = np.asarray(indices if indices is not None else self.session.selection.get_selection(g.name))
            if arr.dtype == bool:
                good_rows = np.nonzero(arr & ~g.deleted)[0].tolist()
            else:
                for v in arr.reshape(-1).tolist():
                    iv = int(v)
                    if iv in lookup and not g.deleted[lookup[iv]]:
                        good_rows.append(lookup[iv])
                    else:
                        stale_ids.append(iv)
            # a stale id still names a remembered position if the row is gone but
            # the asset remembers where it was (duplicated / merged / pruned)
            remembered = getattr(g, "removed_positions", {}) or {}
            for iv in stale_ids:
                if iv in remembered:
                    points.append(np.asarray(remembered[iv], dtype=np.float64))
        if radius is None:
            # default reach: 10% of the asset extent - a remembered point must
            # still find its gaussian after local densification moved it
            radius = max(float(np.linalg.norm(g.bounds()[1] - g.bounds()[0])) * 0.1, 1e-6)

        resolved: List[int] = list(good_rows)
        repaired = 0
        if points:
            query = np.asarray(points, dtype=np.float64).reshape(-1, 3)
            pts = g.position[live]
            idxs, dist = _nearest(pts, query, k=1)
            for k in range(len(query)):
                if int(idxs[k, 0]) >= 0 and float(dist[k, 0]) <= radius:
                    resolved.append(int(live[int(idxs[k, 0])]))
                    repaired += 1

        # also drop rows that were deleted under us
        resolved = sorted(set(int(r) for r in resolved if not g.deleted[int(r)]))
        mask = np.zeros(g.count, dtype=bool)
        mask[resolved] = True
        self.session.selection.masks[g.name] = mask
        out = {
            "object": g.name,
            "requested": int(len(stale_ids) + len(good_rows) + (1 if position is not None else 0)),
            "kept": int(len(good_rows)),
            "stale": int(len(stale_ids)),
            "repaired": repaired,
            "unresolved": max(0, len(stale_ids) - repaired) if position is None else (0 if repaired else 1),
            "selected": int(mask.sum()),
            "radius": float(radius),
            "resolved_ids": [int(ids[r]) for r in resolved[:64]],
        }
        if position is None and stale_ids and not repaired:
            out["warning"] = "no gaussian within radius of the stale ids; geometry may have changed a lot"
        elif points and repaired < len(points):
            out["warning"] = "some remembered positions no longer have a gaussian within the radius"
        return out

    # ------------------------------------------------------------ ID-06
    def get_identity_confidence(self, object_id: Optional[str] = None, source=None,
                                max_distance: Optional[float] = None) -> Dict[str, Any]:
        """How trustworthy ids are for this asset (and after matching to ``source``)."""
        g = self.session.get(object_id)
        sid = ensure_ids(g)
        unique = len(set(sid.tolist())) == len(sid)
        lin = lineage_array(g)
        n_origin = int((lin[:, ORIGIN] >= 0).sum())
        n_merged = int((lin[:, MERGED_INTO] >= 0).sum())
        n_split = int((lin[:, SPLIT_FROM] >= 0).sum())
        structural = n_origin + n_merged + n_split
        # ids are only fully trustworthy when nothing structural happened
        persistence = 1.0 if structural == 0 else max(0.0, 1.0 - structural / max(g.count, 1))
        out = {
            "object": g.name,
            "id_persistent": bool(g.metadata.get("id_persistent", False)),
            "ids_unique": unique,
            "count": int(g.count),
            "structural_events": {"created_from_edit": n_origin, "merged": n_merged, "split": n_split},
            "confidence": float(1.0 if unique and structural == 0 else (0.9 if unique else 0.4) * (0.5 + 0.5 * persistence)),
            "basis": "unique stable ids" if unique else "duplicate ids detected",
        }
        if source is not None:
            m = self.match_gaussians(source, g, max_distance=max_distance)
            out["match_confidence"] = m["confidence"]
            out["match_coverage"] = m["matched"] / max(m["matched"] + m["unmatched_source"], 1)
        return out
