"""Material / component regions (GS-16 ... GS-25).

Two independent label spaces are kept per object, as the plan requires:

- **component** labels (``Component Region``): parts; a part may contain
  several material zones,
- **material** labels (``Material Region``): zones with one material; several
  parts may share one.

Each region carries a boolean mask, a hierarchy (``parent``), a semantic
description (``albedo/roughness/metallic`` targets once edited) and its
material status (``unobserved`` gaussians are gaussians whose label came from
propagation rather than from any observed pixel).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gsblender.core.pointcloud import SpatialHash
from gsblender.core.results import GSBlenderError

MATERIAL = "material"
COMPONENT = "component"


def _fit_mask(mask: np.ndarray, n: int, include_deleted: bool = False, g=None) -> np.ndarray:
    """``mask`` laid over an object's ``n`` rows.

    A mask written for an older layout (a compaction renumbers, a duplication
    appends, a save crops) is laid over the current rows before anything is
    indexed with it; rows that did not exist when the region was defined are
    not in it.  Tombstones are dropped unless ``include_deleted``.
    """
    m = np.asarray(mask)
    if len(m) != n:
        grown = np.zeros(n, dtype=bool)
        grown[:min(n, len(m))] = m[:n]
        m = grown
    if include_deleted or g is None:
        return m
    deleted = getattr(g, "deleted", None)
    if deleted is not None and len(deleted) == n and bool(np.any(deleted)):
        return m & ~np.asarray(deleted)
    return m


@dataclass
class Region:
    name: str
    kind: str = MATERIAL
    parent: Optional[str] = None
    mask: Optional[np.ndarray] = None
    confidence: Optional[np.ndarray] = None
    observed: Optional[np.ndarray] = None
    description: str = ""
    tags: Dict[str, Any] = field(default_factory=dict)
    material_target: Dict[str, Any] = field(default_factory=dict)

    def stats(self, g) -> Dict[str, Any]:
        # one path for every reader: a region cannot be 3000 in one report and
        # 2997 in the next (tombstones are not part of it, rows added after it
        # was defined are not in it)
        m = np.zeros(g.count, dtype=bool) if self.mask is None else _fit_mask(self.mask, g.count, False, g)
        mat = g.material
        out = {
            "name": self.name,
            "kind": self.kind,
            "parent": self.parent,
            "count": int(m.sum()),
            "ratio": float(m.sum() / max(g.count, 1)),
            "description": self.description,
            "tags": self.tags,
            "material_target": self.material_target,
            "bounds": [g.position[m].min(0).tolist(), g.position[m].max(0).tolist()] if m.any() else None,
            "centroid": g.position[m].mean(0).tolist() if m.any() else None,
            "material": {
                "albedo_mean": mat.albedo[m].mean(0).tolist() if m.any() else None,
                "roughness_mean": float(mat.roughness[m].mean()) if m.any() else None,
                "metallic_mean": float(mat.metallic[m].mean()) if m.any() else None,
            },
        }
        if self.observed is not None:
            out["observed_count"] = int((m & self.observed).sum())
        if self.confidence is not None and m.any():
            out["mean_confidence"] = float(self.confidence[m].mean())
        return out


class RegionSet:
    """All regions of one object."""

    def __init__(self, session, object_id: str):
        self.session = session
        self.object_id = object_id
        self.material: Dict[str, Region] = {}
        self.component: Dict[str, Region] = {}

    # ------------------------------------------------------------ plumbing
    @property
    def g(self):
        return self.session.get(self.object_id)

    def _space(self, kind: str) -> Dict[str, Region]:
        if kind in (MATERIAL, COMPONENT):
            return self.material if kind == MATERIAL else self.component
        # to_dict() serialises with the space names; from_dict() feeds them back
        if kind == "material":
            return self.material
        if kind == "component":
            return self.component
        raise GSBlenderError(f"unknown region space {kind!r}", code="bad_kind")

    def get(self, name: str, kind: Optional[str] = None) -> Region:
        if kind:
            sp = self._space(kind)
            if name not in sp:
                raise GSBlenderError(f"region {name!r} not found in {kind} space", code="not_found")
            return sp[name]
        for sp in (self.material, self.component):
            if name in sp:
                return sp[name]
        raise GSBlenderError(f"region {name!r} not found", code="not_found")

    def exists(self, name: str) -> bool:
        return name in self.material or name in self.component

    @property
    def labels(self) -> List[str]:
        return list(self.material) + [f"{k} (component)" for k in self.component]

    def masks(self) -> Dict[str, np.ndarray]:
        return {k: self.mask(k) for k in self.material}

    def copies_appended(self, sources: np.ndarray, new_rows: np.ndarray) -> None:
        """Copies of ``sources`` now live at ``new_rows``: each joins its
        source's regions.

        ``duplicate_gaussians`` grows the object; without this a copy sits
        outside every region, so a region edit or a region read still sees the
        old count.  A copy inherits its source's membership -- the regions
        describe the surface, and the copy is that surface again.
        """
        src = np.asarray(sources, dtype=np.int64)
        dst = np.asarray(new_rows, dtype=np.int64)
        if src.size == 0 or src.size != dst.size:
            return
        n = self.g.count
        for space in (self.material, self.component):
            for r in space.values():
                # the region's own rows, *not* padded to the object's size:
                # the copies were appended above the old row count
                old = (np.zeros(0, dtype=bool) if r.mask is None
                       else np.asarray(r.mask)[:n])
                grown = np.zeros(n, dtype=bool)
                if old.size:
                    grown[:old.size] = old
                keep = dst < n
                grown[dst[keep]] = grown[src[keep]]
                r.mask = grown & ~np.asarray(self.g.deleted)[:n]

    def mask(self, name: str, include_deleted: bool = False) -> np.ndarray:
        """The region's rows; ``delete_gaussians`` rows are not in it (they are
        tombstones kept for ids until a compaction).

        ``include_deleted`` asks for the definition as stored.  Either way the
        stored mask is not rewritten: a read does not change what the region
        is, and a caller that changes rows (a compaction, a save) does not
        change it behind the caller's back.
        """
        r = self.get(name)
        if r.mask is None:
            return np.zeros(self.g.count, dtype=bool)
        return _fit_mask(r.mask, self.g.count, include_deleted, self.g)

    def _mask_of(self, r, n: int) -> np.ndarray:
        """``mask`` for a reader that already holds ``r`` and the row count."""
        if r.mask is None:
            return np.zeros(n, dtype=bool)
        return _fit_mask(r.mask, n)

    def unobserved(self, name: str) -> np.ndarray:
        r = self.get(name)
        m = self.mask(name)
        if r.observed is None:
            return np.zeros_like(m)
        obs = np.asarray(r.observed)
        if len(obs) != len(m):
            grown = np.zeros(len(m), dtype=bool)
            grown[:min(len(m), len(obs))] = obs[:len(m)]
            obs = grown
        return m & ~obs

    def by_id(self) -> Dict[str, int]:
        return {name: i for i, name in enumerate(self.material)}

    def gaussian_labels(self) -> np.ndarray:
        """Integer material label per gaussian (-1 = none, background 0)."""
        lab = np.full(self.g.count, -1, dtype=np.int64)
        for i, (name, r) in enumerate(self.material.items(), start=1):
            if r.mask is not None:
                lab[r.mask & (lab < 0)] = i
        return lab

    def to_dict(self) -> Dict[str, Any]:
        def ser(sp):
            return {k: {"name": r.name, "kind": r.kind, "parent": r.parent, "description": r.description,
                        "tags": r.tags, "material_target": r.material_target,
                        "mask": None if r.mask is None else np.nonzero(r.mask)[0],
                        "confidence": r.confidence, "observed": r.observed}
                    for k, r in sp.items()}

        # the keys are the *serialised* names: the live spaces are addressed with
        # the MATERIAL / COMPONENT constants ("Material Region" / "Component
        # Region"), so they cannot be reused as dict keys here
        return {"object": self.object_id, "material": ser(self.material), "component": ser(self.component)}

    def copy(self) -> "RegionSet":
        """Independent deep copy (masks and arrays copied) for history snapshots."""
        out = RegionSet(self.session, self.object_id)
        for live, copied in ((self.material, out.material), (self.component, out.component)):
            for name, reg in live.items():
                copied[name] = Region(
                    name=reg.name, kind=reg.kind, parent=reg.parent,
                    mask=None if reg.mask is None else reg.mask.copy(),
                    confidence=reg.confidence,
                    observed=None if reg.observed is None else np.array(reg.observed),
                    description=reg.description, tags=dict(reg.tags),
                    material_target=dict(reg.material_target),
                )
        return out

    @classmethod
    def from_dict(cls, session, object_id: str, d: Dict[str, Any]) -> "RegionSet":
        rs = cls(session, object_id)
        for space in ("material", "component"):
            for k, v in d.get(space, {}).items():
                n = session.get(object_id).count
                mask = None
                if v.get("mask") is not None:
                    mask = np.zeros(n, dtype=bool)
                    mask[np.asarray(v["mask"])] = True
                rs._space(space)[k] = Region(
                    name=k, kind=(MATERIAL if space == "material" else COMPONENT),
                    parent=v.get("parent"), mask=mask,
                    confidence=v.get("confidence"), observed=v.get("observed"),
                    description=v.get("description", ""), tags=v.get("tags", {}),
                    material_target=v.get("material_target", {}),
                )
        return rs


class RegionManager:
    # ------------------------------------------------------- region lookup
    def _name_holders(self, name: str) -> List[str]:
        """Objects whose region set holds ``name``."""
        return [oid for oid, rset in self.session.regions.items()
                if isinstance(rset, RegionSet) and rset.exists(name)]

    def resolve_region(self, name: str, object_id: Optional[str] = None) -> str:
        """Which object's region set a bare ``name`` belongs to.

        Region names are per object, and a bare name used to resolve in the
        *active* object's set: renaming "rim" while another asset was active
        edited that other asset's "rim" and then reported the intended name
        as not found.  One holder is the answer; two or more is bad_argument
        naming them; none keeps the object the caller would have used before.
        """
        if object_id is not None:
            return self.session.get(object_id).name
        holders = self._name_holders(name)
        if len(holders) == 1:
            return holders[0]
        if len(holders) > 1:
            raise GSBlenderError(
                f"region {name!r} exists on several objects {sorted(holders)!r}; "
                "name one with object_id=", code="bad_argument")
        return self.session.get().name

    def __init__(self, session):
        self.session = session

    # ------------------------------------------------------------ GS-16
    def _region_snapshot_without(self, name: str) -> Dict[str, "RegionSet"]:
        """Copies of the region sets with ``name`` removed from every space."""
        out = {}
        for oid, rs in self.session.regions.items():
            if not isinstance(rs, RegionSet):
                continue
            clone = rs.copy()
            clone.material.pop(name, None)
            clone.component.pop(name, None)
            out[oid] = clone
        return out

    def _region_snapshot(self, object_id: Optional[str] = None) -> Dict[str, "RegionSet"]:
        """Deep copy of the region sets (masks and arrays copied).

        Used by the action log to remember the region set of a record.  The
        copies are independent: restoring them on undo / redo never touches the
        live sets.  With ``object_id`` only that object's set is copied: an
        operation on one object's regions must not carry the other objects'
        sets into the record, or undoing it would roll their regions back to
        whenever this edit happened.
        """
        items = self.session.regions.items()
        return {
            oid: rs.copy()
            for oid, rs in items
            if isinstance(rs, RegionSet) and (object_id is None or oid == object_id)
        }

    def _record_region_change(self, action: str, target: str, object_id: str,
                              before: Dict[str, "RegionSet"], gaussians: int = 0,
                              details: Optional[Dict[str, Any]] = None) -> None:
        """Put a region-structure change on the action log with undo / redo state.

        Region structure is session state an agent mutates (GS-16 .. GS-25), so
        every operation that adds, removes or renames a region records the
        object's region set before and after: undo restores the previous set,
        redo the new one.  ``before`` is a copy of that object's set only.
        """
        details = dict(details or {})
        details["gaussians"] = int(gaussians)
        # private copies, twice: the action log crops the arrays it is handed to
        # the rows a record changed, and a record's undo state is restored again
        # by a redo, so neither side may share arrays with the live sets
        undo_state = {k: v.copy() for k, v in before.items()}
        redo_state = self._region_snapshot(object_id)
        try:
            self.session.actions.commit(
                action, target, details,
                # "_regions" is the undo state, "_regions_after" the redo state
                {"_regions": undo_state, "_regions_after": redo_state},
            )
        except Exception:  # never let bookkeeping break the edit itself
            pass
        self.session._bump()

    def set_for(self, object_id: Optional[str] = None) -> RegionSet:
        g = self.session.get(object_id)
        existing = self.session.regions.get(g.name)
        # a session without regions holds the *class* on the slot; anything else
        # that is not a live RegionSet means "no regions yet" as well
        if not isinstance(existing, RegionSet) or "RegionSet" in type(existing).__name__ and \
                getattr(existing, "object_id", None) != g.name:
            existing = RegionSet(self.session, g.name)
            self.session.regions[g.name] = existing
        return existing

    def create_region(self, name: str, indices=None, mask=None, object_id: Optional[str] = None,
                      kind: str = MATERIAL, parent: Optional[str] = None, description: str = "",
                      confidence=None, observed=None, tags: Optional[Dict[str, Any]] = None,
                      material_target: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """GS-16: define a region from indices / a mask (or the current selection)."""
        g = self.session.get(object_id)
        rs = self.set_for(g.name)
        if kind not in (MATERIAL, COMPONENT):
            raise GSBlenderError(f"kind must be {MATERIAL!r} or {COMPONENT!r}", code="bad_kind")
        if name in rs.material or name in rs.component:
            raise GSBlenderError(
                f"region {name!r} already exists (GS-20 renames, GS-17 merges)",
                code="region_exists",
                detail={"region": name, "next_tools": ["rename_region", "merge_regions"],
                        "hint": "pick another name or merge into the existing region"},
            )
        if parent is not None and not rs.exists(parent):
            raise GSBlenderError(f"parent region {parent!r} does not exist", code="not_found")
        m = np.zeros(g.count, dtype=bool)
        if mask is not None:
            m = np.asarray(mask, dtype=bool).copy()
        if indices is not None:
            m[np.asarray(indices, dtype=np.int64)] = True
        if mask is None and indices is None:
            m = self.session.selection.get_selection(g.name).copy()
        # snapshot before the insert: the record keeps the pre-insert set for
        # undo, plus the post-insert copy for redo
        regions_before = self._region_snapshot(g.name)
        reg = Region(
            name=name, kind=kind, parent=parent, mask=m, confidence=confidence, observed=observed,
            description=description, tags=dict(tags or {}), material_target=dict(material_target or {}),
        )
        rs._space(kind)[name] = reg
        self._record_region_change("create_region", name, g.name, regions_before, int(m.sum()),
                                   {"region": name, "kind": kind})
        return reg.stats(g)

    # ------------------------------------------------------------ GS-17
    def merge_regions(self, names: Sequence[str], new_name: Optional[str] = None,
                      delete_sources: bool = True, object_id: Optional[str] = None) -> Dict[str, Any]:
        """GS-17: union of several regions."""
        object_id = self.resolve_region(names[0], object_id) if names else object_id
        g = self.session.get(object_id)
        rs = self.set_for(g.name)
        regs = [rs.get(n) for n in names]
        kinds = {r.kind for r in regs}
        if len(kinds) != 1:
            raise GSBlenderError("cannot merge regions of different kinds (component vs material)", code="bad_kind")
        m = np.zeros(g.count, dtype=bool)
        for r in regs:
            m |= rs.mask(r.name)
        name = new_name or "+".join(names)
        regions_before = self._region_snapshot(g.name)
        # the union is a top-level region: keeping the first source's parent
        # made merging "r.1"+"r.2" back into "r" its own parent
        reg = Region(name=name, kind=regs[0].kind, mask=m)
        if delete_sources:
            for r in regs:
                rs._space(r.kind).pop(r.name, None)
        rs._space(reg.kind)[name] = reg
        self._record_region_change("merge_regions", name, g.name, regions_before, int(m.sum()))
        return reg.stats(g)

    # ------------------------------------------------------------ GS-18
    def split_region(self, name: str, split_method: str = "connectivity", num_parts: Optional[int] = None,
                     k: int = 2, object_id: Optional[str] = None) -> Dict[str, Any]:
        """GS-18: split a region by surface connectivity or k-means in material space.

        ``num_parts`` and ``k`` are the same knob; ``2`` is the count a caller
        that names only the region expects.
        """
        object_id = self.resolve_region(name, object_id)
        g = self.session.get(object_id)
        rs = self.set_for(g.name)
        reg = rs.get(name)
        m = rs.mask(name)
        idx = np.nonzero(m)[0]
        if idx.size < 2:
            raise GSBlenderError("region too small to split", code="too_small")
        parts = int(num_parts if num_parts is not None else (2 if k is None else k))
        if split_method == "connectivity":
            parts = _connected_components(g, np.nonzero(m)[0])
            parts = [p for p in parts if len(p) > 0]
        elif split_method == "material":
            parts = _kmeans_parts(g, idx, max(2, parts))
        elif split_method == "position":
            parts = _axis_split(g, idx, max(2, parts))
        else:
            raise GSBlenderError(f"unknown split method {split_method!r}", code="bad_method")
        parts = sorted(parts, key=len, reverse=True)
        regions_before = self._region_snapshot(g.name)
        created = []
        for i, p in enumerate(parts):
            sub = Region(name=f"{name}.{i + 1}", kind=reg.kind, parent=name,
                         mask=np.isin(np.arange(g.count), p), description=reg.description)
            rs._space(reg.kind)[sub.name] = sub
            created.append(sub.name)
        rs._space(reg.kind).pop(name, None)
        self._record_region_change("split_region", name, g.name, regions_before, int(len(idx)),
                                   {"split": name, "created": created})
        return {"split": name, "created": created, "sizes": [int(len(p)) for p in parts]}

    # ------------------------------------------------------------ GS-18b
    def auto_regions(self, object_id: Optional[str] = None, strategy: str = "connectivity",
                     count: int = 8, prefix: str = "auto", min_points: int = 16,
                     replace: bool = False) -> Dict[str, Any]:
        """Create regions for an asset that arrived without any.

        A Benchmark ``asset.npz`` carries ``region_ids``; a PLY or a Blender
        reconstruction usually carries none, and a plan that wants to name
        "the arm" has nothing to select.  Three strategies, all geometry- or
        material-only -- none of them peek at anything but the visible asset:

        ``connectivity`` the spatially separate parts (a chair's legs, arms),
        ``position``     equal slices along the principal axis,
        ``color``        k-means in albedo / roughness / metallic space.
        """
        g = self.session.get(object_id)
        idx = np.arange(g.count)
        if strategy == "connectivity":
            parts = _connected_components(g, idx)
        elif strategy == "position":
            parts = _axis_split(g, idx, max(2, int(count)))
        elif strategy == "color":
            parts = _kmeans_parts(g, idx, max(2, int(count)))
        else:
            raise GSBlenderError(f"unknown strategy {strategy!r} (connectivity, position, color)",
                                 code="bad_method")
        parts = [np.asarray(p, dtype=np.int64) for p in parts]
        parts = [p for p in parts if len(p) >= min_points]
        parts.sort(key=len, reverse=True)
        if count and strategy != "connectivity":
            parts = parts[:int(count)]
        if not parts:
            raise GSBlenderError("no region large enough; lower min_points", code="too_small")

        rs = self.set_for(g.name)
        if replace:
            for name in list(rs._space(MATERIAL)):
                rs._space(MATERIAL).pop(name, None)
        made: List[str] = []
        for i, part in enumerate(parts):
            name = f"{prefix}_{i + 1}"
            while rs.exists(name):
                name += "_"
            rs._space(MATERIAL)[name] = Region(name=name, kind=MATERIAL,
                                               mask=np.isin(idx, part),
                                               description=f"auto region ({strategy})")
            made.append(name)
        self._record_region_change("auto_regions", prefix, g.name, self._region_snapshot(g.name),
                                   int(sum(len(p) for p in parts)),
                                   {"strategy": strategy, "created": made})
        return {"object": g.name, "strategy": strategy, "created": made,
                "sizes": [int(len(p)) for p in parts]}

    # ------------------------------------------------------------ GS-19
    def delete_region(self, name: str, object_id: Optional[str] = None) -> Dict[str, Any]:
        object_id = self.resolve_region(name, object_id)
        g = self.session.get(object_id)
        rs = self.set_for(g.name)
        reg = rs.get(name)
        regions_before = self._region_snapshot(g.name)
        rs._space(reg.kind).pop(name, None)
        self._record_region_change("delete_region", name, g.name, regions_before)
        return {"deleted": name, "remaining": rs.labels}

    # ------------------------------------------------------------ GS-20
    def rename_region(self, name: str, new_name: str, object_id: Optional[str] = None) -> Dict[str, Any]:
        object_id = self.resolve_region(name, object_id)
        g = self.session.get(object_id)
        rs = self.set_for(g.name)
        reg = rs.get(name)
        if rs.exists(new_name):
            raise GSBlenderError(f"region {new_name!r} already exists", code="exists")
        sp = rs._space(reg.kind)
        regions_before = self._region_snapshot(g.name)
        del sp[name]
        reg.name = new_name
        sp[new_name] = reg
        for r in sp.values():
            if r.parent == name:
                r.parent = new_name
        self._record_region_change("rename_region", new_name, g.name, regions_before,
                                   details={"renamed": {"from": name, "to": new_name}})
        return {"renamed": {"from": name, "to": new_name}, "regions": rs.labels}

    # ------------------------------------------------------------ GS-21
    def get_region_info(self, name: str, object_id: Optional[str] = None) -> Dict[str, Any]:
        object_id = self.resolve_region(name, object_id)
        g = self.session.get(object_id)
        rs = self.set_for(g.name)
        reg = rs.get(name)
        info = reg.stats(g)
        info["children"] = [r.name for r in rs.material.values() if r.parent == name] + [
            r.name for r in rs.component.values() if r.parent == name]
        info["siblings"] = [r.name for r in rs.material.values() if r.parent == reg.parent and r.name != name]
        info["gaussian_indices"] = np.nonzero(rs.mask(name))[0][:100].tolist()
        return info

    # ------------------------------------------------------------ GS-22
    def get_region_statistics(self, name: str, object_id: Optional[str] = None) -> Dict[str, Any]:
        object_id = self.resolve_region(name, object_id)
        g = self.session.get(object_id)
        rs = self.set_for(g.name)
        m = rs.mask(name)
        from gsblender.core.scene_understanding import _stats

        mat = g.material
        nrm = g.ensure_normal()
        return {
            "region": name,
            "object": g.name,
            "count": int(m.sum()),
            "position": [_stats(g.position[m, i]) for i in range(3)],
            "scale": [_stats(g.scale[m, i]) for i in range(3)],
            "opacity": _stats(g.opacity[m]),
            "albedo": [_stats(mat.albedo[m, i]) for i in range(3)],
            "roughness": _stats(mat.roughness[m]),
            "metallic": _stats(mat.metallic[m]),
            "normal_mean": nrm[m].mean(0) if m.any() else None,
            "normal_consistency": float(np.linalg.norm(nrm[m].mean(0))) if m.any() else 0.0,
            "sh_degree": int(g.sh_degree),
        }

    # ------------------------------------------------------------ GS-23
    def get_region_neighbors(self, name: str, object_id: Optional[str] = None, radius_scale: float = 2.0,
                             limit: int = 5) -> Dict[str, Any]:
        """GS-23: regions that touch this region in space."""
        object_id = self.resolve_region(name, object_id)
        g = self.session.get(object_id)
        rs = self.set_for(g.name)
        m = rs.mask(name)
        if not m.any():
            return {"region": name, "neighbors": []}
        pts = g.position[m]
        r = max(float(np.median(g.scale[m].max(axis=1))) * radius_scale * 3.0, 1e-3)
        bb1 = np.stack([pts.min(0), pts.max(0)])
        neighbors = []
        for name2, reg2 in rs.material.items():
            if name2 == name or reg2.mask is None:
                continue
            # through the mask helper: a region drawn before the rows were
            # renumbered (delete + compact) keeps its old length
            m2 = rs.mask(name2)
            if not m2.any():
                continue
            p2 = g.position[m2]
            bb2 = np.stack([p2.min(0), p2.max(0)])
            if np.any(bb1[0] - r > bb2[1]) or np.any(bb2[0] - r > bb1[1]):
                continue
            small, big = (pts, p2) if len(pts) <= len(p2) else (p2, pts)
            sh = SpatialHash(big)
            probe = small[:: max(1, len(small) // 2000)]
            hits = sum(len(ni) for _, ni, _ in sh.radius(probe, r))
            if hits:
                neighbors.append({"region": name2, "proximity_hits": int(hits)})
        neighbors.sort(key=lambda d: -d["proximity_hits"])
        return {"region": name, "radius": r, "neighbors": neighbors[:limit]}

    # ------------------------------------------------------------ GS-24
    def get_region_boundary(self, name: str, object_id: Optional[str] = None) -> Dict[str, Any]:
        """GS-24: boundary gaussians (members that have at least one non-member neighbour)."""
        object_id = self.resolve_region(name, object_id)
        g = self.session.get(object_id)
        rs = self.set_for(g.name)
        idx = np.nonzero(rs.mask(name))[0]
        if idx.size == 0:
            return {"region": name, "boundary_count": 0}
        nb, _ = _region_knn(g, idx, k=8)
        is_boundary = np.any(nb >= 0, axis=1)
        boundary = idx[is_boundary]
        return {
            "region": name,
            "boundary_count": int(len(boundary)),
            "boundary_ratio": float(len(boundary) / max(len(idx), 1)),
            "boundary_sample": boundary[:50].tolist(),
            "boundary_centroid": g.position[boundary].mean(0) if len(boundary) else None,
            "mean_boundary_normal": g.ensure_normal()[boundary].mean(0) if len(boundary) else None,
        }

    # ------------------------------------------------------------ GS-25
    def propagate_region_multiview(self, name: str, object_id: Optional[str] = None, num_views: int = 12,
                                   growth: float = 0.15, smooth_iterations: int = 2) -> Dict[str, Any]:
        """GS-25: grow/refine a region label from multi-view renders.

        Pixels covered by the region's current gaussians are rendered from a
        turntable; gaussians that land on those pixels but are not yet labelled
        receive a label with a confidence equal to their splat weight.  A short
        surface-aware diffusion then smooths the label over connected geometry.
        """
        object_id = self.resolve_region(name, object_id)
        g = self.session.get(object_id)
        rs = self.set_for(g.name)
        reg = rs.get(name)
        m = rs.mask(name).copy()
        cam_mgr = self.session.views.cameras
        cams = cam_mgr.generate_turntable_views(g.name, num_frames=num_views)
        from gsblender.perception.gaussian_raster import rasterize

        added = np.zeros(g.count)
        for cam in cams:
            r = rasterize(g, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height))
            idm = r.gaussian_id
            sel = np.isin(idm, np.nonzero(m)[0])
            if not sel.any():
                continue
            # dilate the region footprint by `growth` fraction of the image
            rad = max(1, int(round(growth * min(idm.shape))))
            from gsblender.core.mathutils import box_filter

            grown = box_filter(sel.astype(np.float64), rad) > 0.0
            new_ids = idm[grown & (idm >= 0) & ~m[idm]]
            new_ids = new_ids[new_ids >= 0]
            if len(new_ids):
                np.add.at(added, new_ids, 1)
        new_mask = m.copy()
        cand = (added > 0) & ~m
        if cand.any():
            new_mask[cand] = True
        # surface-aware smoothing of the label set
        from gsblender.core.pointcloud import build_graph

        idx = np.nonzero(new_mask)[0]
        # remove isolated fragments for the final label
        if smooth_iterations and idx.size:
            e = build_graph(g.position[idx], g.ensure_normal()[idx], k=6, max_angle_deg=80)
            deg = np.bincount(e.src, minlength=len(idx))
            keep = deg > 0
            new_mask[idx[~keep]] = False
        conf = np.zeros(g.count)
        conf[new_mask] = 1.0
        conf[cand] = 1.0
        reg.mask = new_mask
        reg.confidence = conf
        reg.observed = m | (added > 0)
        self.session._bump()
        return {
            "region": name,
            "previous_count": int(m.sum()),
            "new_count": int(new_mask.sum()),
            "added": int(new_mask.sum() - m.sum()),
            "views": len(cams),
        }


# ------------------------------------------------------------------ helpers
def _region_knn(g, idx: np.ndarray, k: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """k nearest *outside* gaussians for every index in ``idx`` (cached)."""
    from gsblender.core.pointcloud import knn

    key_id = id(g)
    cache = getattr(_region_knn, "_cache", {})
    cached = cache.get((key_id, g.count))
    if cached is not None and np.array_equal(cached[0], idx):
        return cached[1], cached[2]
    nb, nd = knn(g.position, g.position[idx], k + 1)
    nb = nb[:, 1:]
    nd = nd[:, 1:]
    outside = np.zeros_like(nb, dtype=bool)
    # neighbour is outside if its index is not in idx
    member = np.zeros(g.count, dtype=bool)
    member[idx] = True
    outside = nb >= 0
    outside[outside] = ~member[nb[outside]]
    nb = np.where(outside, nb, -1)
    cache[(key_id, g.count)] = (idx.copy(), nb, nd)
    _region_knn._cache = cache
    return nb, nd


def _connected_components(g, idx: np.ndarray, k: int = 8) -> List[np.ndarray]:
    """Connected pieces of ``idx`` under a geometry-only spatial graph.

    Every member is linked to its ``k`` nearest gaussians of the *whole object*,
    restricted to the selection.  The previous version used ``_region_knn``,
    which returns neighbours *outside* the selection, so no two members were
    ever linked: a 338k-gaussian region took ~145 s and split into one piece
    per gaussian.  The k nearest are computed with a cKDTree over the full
    cloud, which is linear in the number of members rather than in the number
    of candidates.
    """
    from gsblender.core import gpu

    n = len(idx)
    if n == 0:
        return []
    if n == 1:
        return [np.asarray(idx)]
    pos = np.ascontiguousarray(g.position, dtype=np.float64)
    count = len(pos)
    kk = int(min(max(int(k) + 1, 2), count))
    member = np.zeros(count, dtype=bool)
    member[idx] = True
    try:
        from scipy.spatial import cKDTree

        _d, nn = cKDTree(pos).query(pos[idx], k=kk, workers=-1)
    except ImportError:  # pragma: no cover - scipy is a declared dependency
        from gsblender.core.pointcloud import knn

        nn, _d = knn(pos, pos[idx], kk)
    nn = np.asarray(nn, dtype=np.int64).reshape(len(idx), -1)
    rank = -np.ones(count, dtype=np.int64)
    rank[idx] = np.arange(n)
    src = np.repeat(np.arange(n), nn.shape[1])
    dst_global = nn.reshape(-1)
    ok = (dst_global >= 0) & (dst_global != idx[src])
    dst_global = dst_global[ok]
    src = src[ok]
    dst = rank[dst_global]
    on = dst >= 0
    labels = gpu.components(n, src[on], dst[on])
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if labels.size != n:  # defensive: a component pass must label every member
        raise GSBlenderError("connectivity labelling returned the wrong size", code="internal")
    order = np.argsort(labels, kind="stable")
    return [np.asarray(idx[grp]) for grp in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1) if grp.size]


def _kmeans_parts(g, idx: np.ndarray, k: int, iters: int = 12) -> List[np.ndarray]:
    mat = g.material
    feat = np.concatenate([mat.albedo[idx], mat.roughness[idx][:, None], mat.metallic[idx][:, None]], axis=1)
    mu = feat.mean(0)
    sd = feat.std(0)
    # a feature that does not vary is z-scored to zero, not amplified: adding
    # an epsilon to a zero spread turned float noise into every bit of signal
    f = (feat - mu) / np.where(sd > 1e-12, sd, 1.0)
    spread = float(np.sqrt((f ** 2).mean()))
    if len(f) < 2 or not np.isfinite(f).all() or spread < 1e-3:
        # no material signal to cluster on (a uniform region): fall back to
        # position, so a split still yields the parts it was asked for
        return _axis_split(g, idx, k)
    f = f + np.random.default_rng(0).normal(scale=1e-6, size=f.shape)
    rng = np.random.default_rng(0)
    centers = f[rng.choice(len(f), size=min(k, len(f)), replace=False)]
    for _ in range(iters):
        d = ((f[:, None, :] - centers[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for c in range(len(centers)):
            if (lab == c).any():
                centers[c] = f[lab == c].mean(0)
    return [idx[lab == c] for c in range(len(centers)) if (lab == c).any()]


def _axis_split(g, idx: np.ndarray, k: int) -> List[np.ndarray]:
    from gsblender.core.pointcloud import principal_axes

    pts = g.position[idx]
    center, axes = principal_axes(pts)
    proj = (pts - center) @ axes[:, 0]
    qs = np.quantile(proj, np.linspace(0, 1, k + 1))
    parts = []
    for i in range(k):
        lo, hi = qs[i], qs[i + 1]
        sel = (proj >= lo) & (proj <= hi) if i < k - 1 else (proj >= lo)
        parts.append(idx[sel])
    return parts
