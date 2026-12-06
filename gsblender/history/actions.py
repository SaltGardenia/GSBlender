"""Action log, undo / redo and transactional commits (HC-01 ... HC-09).

Every mutating API funnels through :meth:`ActionLog.record`, which

1. snapshots the affected fields *before* the change,
2. lets the caller run the mutation,
3. snapshots after, and
4. keeps before/after images + metrics when the caller provides them.

Undo / redo / rollback therefore operate on exact numpy snapshots (copy on
write), never on re-running the action.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.results import GSBlenderError, to_jsonable

SNAPSHOT_FIELDS = ("position", "rotation", "scale", "opacity", "albedo", "roughness", "metallic", "normal", "sh_dc", "sh_rest")
#: not a gaussian attribute: the soft-delete mask.  Recorded only by edits that
#: change it (``delete_gaussians``, ``filter_gaussians``), so an undo brings the
#: rows back instead of leaving them deleted, without doubling every other
#: record's memory.
SNAPSHOT_DELETED = "_deleted"


def IS_SESSION_KEY(key: str) -> bool:
    """``before`` / ``after`` maps hold gaussians objects plus session-level
    snapshots (``_regions``, ``_regions_after``) keyed with a leading '_'."""
    return key.startswith("_")


def _field(obj, name: str):
    # material fields are *always* per gaussian: never fill them lazily while
    # snapshotting, otherwise a later edit could see a different array length
    if name in ("albedo", "roughness", "metallic"):
        # read through the property: when it is still unset it *is* filled on
        # read (and flagged in ``metadata``), so the snapshot holds the values
        # in force; branching past it snapshotted zeros, and restoring a
        # checkpoint then wiped every material to zero
        return np.array(getattr(obj, name))
    if name == "normal":
        return None if obj.normal is None else np.array(obj.normal)
    if name == "deleted":
        # tombstones are per-row state: delete_gaussians only flips them, and
        # without them in the snapshot undo/redo of a delete was a no-op
        return np.array(obj.deleted)
    if name == "sh_dc":
        return np.array(obj.sh_dc)
    if name == "sh_rest":
        return np.array(obj.sh_rest)
    if name == SNAPSHOT_DELETED:
        return np.array(obj.deleted)
    return np.array(getattr(obj, name))


def _set_field(obj, name: str, value):
    if name == SNAPSHOT_DELETED:
        obj.deleted = np.asarray(value, dtype=bool)
    elif name == "albedo":
        obj.albedo = value
    elif name == "roughness":
        obj.roughness = value
    elif name == "metallic":
        obj.metallic = value
    elif name == "normal":
        # an object that had no normal when it was snapshotted has ``None``
        # in the record: writing ``np.array(None)`` (a 0-d object scalar)
        # turned every later read into ``too many indices for array``
        obj.normal = None if value is None else np.asarray(value)
    elif name == "sh_dc":
        obj.sh_dc = value
    elif name == "sh_rest":
        obj.sh_rest = value
    else:
        setattr(obj, name, value)


@dataclass
class OpRecord:
    action_id: str
    iteration: int
    action: str
    target: str
    details: Dict[str, Any]
    before: Dict[str, Any]
    after: Dict[str, Any]
    indices: Optional[np.ndarray] = None
    render_before: Optional[str] = None
    render_after: Optional[str] = None
    metrics_before: Dict[str, Any] = field(default_factory=dict)
    metrics_after: Dict[str, Any] = field(default_factory=dict)
    accepted: bool = True
    verified: Optional[bool] = None
    timestamp: float = field(default_factory=time.time)

    def summary(self) -> Dict[str, Any]:
        return {
            "action_id": self.action_id,
            "iteration": self.iteration,
            "action": self.action,
            "target": self.target,
            "details": to_jsonable(self.details),
            "accepted": self.accepted,
            "verified": self.verified,
            "render_before": self.render_before,
            "render_after": self.render_after,
            "timestamp": self.timestamp,
        }

    def describe(self, full: bool = False) -> Dict[str, Any]:
        d = self.summary()
        d["before"] = self.before if full else {k: _brief(v) for k, v in self.before.items()}
        d["after"] = self.after if full else {k: _brief(v) for k, v in self.after.items()}
        if self.indices is not None:
            d["indices"] = {"count": int(len(self.indices)), "sample": self.indices[:20]}
        d["metrics_before"] = to_jsonable(self.metrics_before)
        d["metrics_after"] = to_jsonable(self.metrics_after)
        return d


def _brief(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        if v.size <= 8:
            return v.tolist()
        return {"shape": list(v.shape), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
    return to_jsonable(v)


#: per-row arrays that are not edit targets but must travel with the row
#: count: they are keyed by row, so an undo that restores the rows without
#: them leaves the object with arrays of different lengths.  ``stable_id``
#: keeps the rows of a later action addressable; ``_deleted`` is the tombstone
#: mask (restored as a whole, like the other fields), appended by hand because
#: ``getattr(g, "_deleted")`` is always ``None``
ROW_IDENTITY_FIELDS = ("stable_id", "lineage", "_deleted")


def _row_identity_fields(g) -> tuple:
    present = (SNAPSHOT_DELETED,) if SNAPSHOT_DELETED in ROW_IDENTITY_FIELDS else ()
    return tuple(f for f in ROW_IDENTITY_FIELDS if getattr(g, f, None) is not None) + present


def _field_length(g, field: str) -> int:
    if field == SNAPSHOT_DELETED:
        return len(g.deleted)
    if field == "albedo":
        return len(g.albedo)
    if field == "roughness":
        return len(g.roughness)
    if field == "metallic":
        return len(g.metallic)
    value = getattr(g, field)
    return 0 if value is None else len(value)


class Transaction:
    """Context manager: stage mutations, commit or roll back atomically."""

    def __init__(self, session, name: str = "transaction"):
        self.session = session
        self.name = name
        self.snapshots: Dict[str, Dict[str, np.ndarray]] = {}
        self._active = False

    def __enter__(self):
        self._active = True
        for name, g in self.session.objects.items():
            self.snapshots[name] = {f: _field(g, f) for f in SNAPSHOT_FIELDS}
            for f in _row_identity_fields(g):
                self.snapshots[name][f] = _field(g, f)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._active = False
        if exc_type is not None:
            self.rollback()
            return False
        return False

    def rollback(self) -> None:
        for name, snap in self.snapshots.items():
            g = self.session.objects.get(name)
            if g is None:
                continue
            for f, v in snap.items():
                if v is None:
                    continue
                _set_field(g, f, np.array(v))
        self.session.control.note("rolled_back", {"transaction": self.name})


class ActionLog:
    def __init__(self, session):
        self.session = session
        self.records: List[OpRecord] = []
        self.undo_stack: List[OpRecord] = []
        self.redo_stack: List[OpRecord] = []
        self.checkpoints: Dict[str, Dict[str, Any]] = {}
        #: the state the last ``restore_checkpoint`` replaced, while it is
        #: still undoable (``undo_action`` -> ``restore_previous``)
        self.selected: Optional[Dict[str, Any]] = None

    # ----------------------------------------------------------- recording
    def new_id(self) -> str:
        return f"act_{len(self.records) + 1:04d}"

    def snapshot(self, object_ids: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, np.ndarray]]:
        ids = object_ids or list(self.session.objects)

        def snap(g):
            out = {f: _field(g, f) for f in SNAPSHOT_FIELDS}
            for f in _row_identity_fields(g):
                out[f] = _field(g, f)
            return out

        return {i: snap(self.session.objects[i]) for i in ids}

    def record_external(self, action: str, target: str, details: Dict[str, Any]) -> OpRecord:
        """Log an action that changed no gaussian (a deliverable, a note).

        It goes to ``records`` for the history view but not to the undo stack:
        undoing an asset edit must never land on a record with nothing to undo.
        """
        rec = OpRecord(action_id=self.new_id(), iteration=self.session.control.iteration,
                       action=action, target=target, details=details, before={}, after={})
        self.records.append(rec)
        return rec

    def commit(self, action: str, target: str, details: Dict[str, Any],
               before: Dict[str, Dict[str, np.ndarray]], indices: Optional[np.ndarray] = None,
               render_before: Optional[str] = None, render_after: Optional[str] = None,
               metrics_before: Optional[Dict[str, Any]] = None, metrics_after: Optional[Dict[str, Any]] = None,
               verified: Optional[bool] = None) -> OpRecord:
        # only keep the (possibly) changed fields / indices to bound memory
        lengths_before: Dict[str, Dict[str, int]] = {}
        lengths_after: Dict[str, Dict[str, int]] = {}
        before_brief: Dict[str, Any] = {}
        after_brief: Dict[str, Any] = {}
        for oid, snap in before.items():
            if IS_SESSION_KEY(oid):
                continue
            g = self.session.objects[oid]
            bidx = before_brief.setdefault(oid, {})
            aidx = after_brief.setdefault(oid, {})
            for f, v in snap.items():
                cur = _field(g, f)
                if np.array_equal(v, cur):
                    continue
                # a tombstone mask is one bit per row: it is also "len(cur) ==
                # len(v)" on an unthinned asset, and slicing it to the edited
                # rows stored a mask that can never line up again
                if indices is not None and len(indices) and cur is not None and v is not None \
                        and len(cur) == len(v) and f != SNAPSHOT_DELETED:
                    idx = np.asarray(indices)
                    bidx[f] = np.array(v[idx])
                    aidx[f] = np.array(cur[idx])
                elif v is not None and cur is not None and len(v) != len(cur):
                    # the edit changed how many rows there are (an append or a
                    # delete): keep the whole field, before and after, plus the
                    # two lengths -- undo must restore the row count itself
                    bidx[f] = v
                    aidx[f] = cur
                    lengths_before.setdefault(oid, {})[f] = len(v)
                    lengths_after.setdefault(oid, {})[f] = len(cur)
                else:
                    bidx[f] = v
                    aidx[f] = cur
        # record canonical indices per object for undo indexing
        rec_idx = {}
        for oid in before:
            if IS_SESSION_KEY(oid):
                continue
            rec_idx[oid] = None if indices is None else np.asarray(indices)
        rec = OpRecord(
            action_id=self.new_id(),
            iteration=self.session.control.iteration,
            action=action,
            target=target,
            details=details,
            before=before_brief,
            after=after_brief,
            indices=indices,
            render_before=render_before,
            render_after=render_after,
            metrics_before=metrics_before or {},
            metrics_after=metrics_after or {},
            accepted=True,
            verified=verified,
        )
        # region structure travels with the record: a key starting with "_" is
        # a session-level snapshot, not a gaussian object.  ``_regions`` is the
        # state to restore on undo, ``_regions_after`` on redo (optional)
        if "_regions" in before:
            # already a private session-wide copy: {object: RegionSet}
            rec.details["_regions_all"] = before["_regions"]
        if "_regions_after" in before:
            rec.details["_regions_redo"] = before["_regions_after"]
        rec.details["_indices_by_object"] = {k: (None if v is None else v) for k, v in rec_idx.items()}
        if lengths_before:
            rec.details["_lengths_before"] = lengths_before
            rec.details["_lengths_after"] = lengths_after
        # records and undo_stack must hold the *same* object: undoing an action
        # marks it rejected (``accepted = False``) and every reader
        # (get_operation_history, rollback_iteration) looks at ``records``
        self.records.append(rec)
        self.undo_stack.append(rec)
        self.redo_stack.clear()
        self.session._bump()
        self.session.control.note("action", {"action": action, "target": target, "action_id": rec.action_id})
        return rec

    # HC-01
    def get_operation_history(self, limit: int = 50, action: Optional[str] = None) -> Dict[str, Any]:
        recs = [r for r in self.records if action is None or r.action == action]
        return {
            "total": len(self.records),
            "iteration": self.session.control.iteration,
            "state_version": self.session.version,
            "can_undo": len(self.undo_stack),
            "can_redo": len(self.redo_stack),
            "records": [r.summary() for r in recs[-limit:]],
        }

    # HC-02
    def get_operation_detail(self, action_id: Optional[str] = None, *, action: Optional[str] = None,
                             index: Optional[int] = None) -> Dict[str, Any]:
        """One operation by id, by action name (the newest) or by position.

        A planner that kept ``{"action": "set_roughness"}`` from
        ``tool_catalogue()`` or a plan step's name rather than the id got
        ``action None not found``; the name picks the newest record of that
        action, ``index`` counts from the oldest (0-based).
        """
        if action_id is not None:
            for r in self.records:
                if r.action_id == action_id:
                    return r.describe(full=True)
            raise GSBlenderError(f"action {action_id!r} not found", code="not_found")
        if action is not None:
            for r in reversed(self.records):
                if r.action == action:
                    return r.describe(full=True)
            raise GSBlenderError(f"no operation {action!r} in the history; the history holds "
                                 f"{sorted({r.action for r in self.records})!r}", code="not_found")
        if index is not None:
            if not -len(self.records) <= int(index) < len(self.records):
                raise GSBlenderError(f"no operation at index {index}; the history holds "
                                     f"{len(self.records)}", code="not_found")
            return self.records[int(index)].describe(full=True)
        raise GSBlenderError("get_operation_detail needs an action_id, an action name or an index",
                             code="bad_argument")

    # --------------------------------------------------------- application
    def _apply(self, rec: OpRecord, use_before: bool) -> Dict[str, Any]:
        # a record that carries a region state is applied in two passes: the
        # region set first, then the gaussian fields it changed.  An operation
        # that only reordered regions (a rename) changed no field at all, and
        # still has to be undoable.
        out = self._apply_regions(rec, use_before)
        out.update(self._apply_fields(rec, use_before))
        self.session._bump()
        return out

    def _apply_regions(self, rec: OpRecord, use_before: bool) -> Dict[str, Any]:
        # region structure first: a record made by a region operation (GS-16 ..
        # GS-25) carries the region set of the object it changed
        regions = rec.details.get("_regions_redo" if not use_before else "_regions_all",
                                  rec.details.get("_regions_all"))
        if isinstance(regions, dict) and all(hasattr(v, "to_dict") for v in regions.values()):
            # the regions the record names: {object: RegionSet}; restore copies
            # of exactly those, one object at a time.  The record never replaces
            # the whole mapping: a record from an operation on one object's
            # regions must not drop (or roll back) another object's set, and a
            # later apply of the same record restores the same state again.
            from gsblender.selection.regions import RegionSet

            for k, v in regions.items():
                self.session.regions[k] = RegionSet.from_dict(self.session, k, v.to_dict())
            return {"action_id": rec.action_id, "restored": "before" if use_before else "after",
                    "fields": 1, "regions": list(regions)}
        return {"action_id": rec.action_id, "restored": "before" if use_before else "after", "fields": 0}

    def _apply_fields(self, rec: OpRecord, use_before: bool) -> Dict[str, Any]:
        src = rec.before if use_before else rec.after
        want_len = rec.details.get("_lengths_before" if use_before else "_lengths_after", {})
        changed = 0
        for oid, fields in src.items():
            if IS_SESSION_KEY(oid):
                continue
            g = self.session.objects.get(oid)
            if g is None:
                continue
            # tombstones are restored whole, never through the edited-row
            # slice: a mask indexed by rows does not describe a mask
            idx_by_obj = rec.details.get("_indices_by_object", {}).get(oid)
            if rec.details.get("_whole_fields"):
                # the record carries whole fields (they belong to no named
                # region, so undo cannot address its rows): restore them whole
                idx_by_obj = None
            if fields.get(SNAPSHOT_DELETED) is not None:
                idx_by_obj = None
            lengths = want_len.get(oid) or {}
            # a field whose row count changed is restored whole: that is how
            # undoing an append removes the appended rows, and undoing a
            # delete brings them back
            for f, n in lengths.items():
                v = fields.get(f)
                if v is not None and _field_length(g, f) != n:
                    _set_field(g, f, np.array(v))
                    changed += 1
            cur_len = len(_field(g, "opacity"))
            for f, v in fields.items():
                if f in lengths or (IS_SESSION_KEY(f) and f != SNAPSHOT_DELETED):
                    continue
                if v is None:
                    # "the object had none of this field": restore its absence
                    # (an optional normal is ``None`` until something estimates
                    # one; ``np.asarray(None)`` is a 0-d object scalar)
                    if f != SNAPSHOT_DELETED and getattr(g, f, None) is not None:
                        _set_field(g, f, None)
                        changed += 1
                    continue
                v = np.asarray(v)
                if _field_length(g, f) != cur_len:
                    # gaussians were added / removed after this action: the stored
                    # slice no longer lines up with the current ids
                    continue
                cur = _field(g, f)
                sl = np.asarray(idx_by_obj) if idx_by_obj is not None else None
                in_place = sl is not None and sl.size == len(v) and (
                    sl.size == 0 or (int(sl.min()) >= 0 and int(sl.max()) < cur_len))
                if in_place:
                    cur = np.array(cur)
                    cur[sl] = v
                    _set_field(g, f, cur)
                elif sl is None or len(v) == cur_len:
                    _set_field(g, f, np.array(v))
                changed += 1
        return {"action_id": rec.action_id, "restored": "before" if use_before else "after", "fields": changed}

    # HC-03
    def undo_action(self) -> Dict[str, Any]:
        if not self.undo_stack and self.selected:
            return self.restore_previous()
        if not self.undo_stack:
            raise GSBlenderError("nothing to undo", code="empty_history")
        rec = self.undo_stack.pop()
        out = self._apply(rec, use_before=True)
        rec.accepted = False
        self.redo_stack.append(rec)
        self.session.control.note("undo", {"action_id": rec.action_id})
        return out

    # HC-04
    def redo_action(self) -> Dict[str, Any]:
        if not self.redo_stack:
            raise GSBlenderError("nothing to redo", code="empty_redo")
        rec = self.redo_stack.pop()
        out = self._apply(rec, use_before=False)
        rec.accepted = True
        self.undo_stack.append(rec)
        self.session.control.note("redo", {"action_id": rec.action_id})
        return out

    # HC-05
    def rollback_iteration(self, iteration: int) -> Dict[str, Any]:
        """Undo every action recorded after ``iteration``."""
        to_undo = [r for r in self.records if r.iteration > iteration and r in self.undo_stack]
        for _ in to_undo:
            self.undo_action()
        return {"iteration": iteration, "undone": len(to_undo), "state_version": self.session.version}

    # HC-06
    def create_checkpoint(self, name: Optional[str] = None, include_renders: bool = False) -> Dict[str, Any]:
        name = name or f"ckpt_{len(self.checkpoints) + 1:03d}"
        if name in self.checkpoints:
            # a named version is snapshotted again when the work moves on (each
            # revision saved under its own name): the suffix keeps the earlier
            # backup instead of silently rewriting the version a rollback needs
            i = 2
            while f"{name}_{i}" in self.checkpoints:
                i += 1
            name = f"{name}_{i}"
        snap = {}
        for oid, g in self.session.objects.items():
            snap[oid] = {f: _field(g, f) for f in SNAPSHOT_FIELDS}
            snap[oid]["_deleted"] = np.array(g.deleted)
            snap[oid]["_metadata"] = dict(g.metadata)
        snap["_regions"] = {name_: rs.to_dict() for name_, rs in self.session.regions.items()}
        snap["_environment"] = self.session.environment.describe()
        snap["_action_count"] = len(self.records)
        snap["_version"] = self.session.version
        self.checkpoints[name] = snap
        d = self.session.artifact_dir("checkpoints")
        path = d / f"{name}.npz"
        arrays = {}
        for oid, fields in snap.items():
            if oid.startswith("_"):
                continue
            for f, v in fields.items():
                if isinstance(v, np.ndarray):
                    arrays[f"{oid}|{f}"] = v
        np.savez_compressed(path, **arrays)
        meta = d / f"{name}.json"
        meta.write_text(json.dumps({
            "name": name,
            "objects": list(self.session.objects),
            "regions": {k: v for k, v in snap["_regions"].items()},
            "environment": snap["_environment"],
            "version": snap["_version"],
            "action_count": snap["_action_count"],
        }, default=str, indent=2), encoding="utf-8")
        return {"checkpoint": name, "objects": list(self.session.objects), "file": str(path),
                "state_version": self.session.version, "regions": list(snap["_regions"])}

    # HC-07
    def restore_checkpoint(self, name: str) -> Dict[str, Any]:
        if name not in self.checkpoints:
            raise GSBlenderError(f"checkpoint {name!r} not found", code="not_found")
        snap = self.checkpoints[name]
        # the state this restore replaces: the fields as they are now, so
        # ``undo_action`` right after it can put them back
        objs = [oid for oid in snap if not str(oid).startswith("_") and oid in self.session.objects]
        replaced = {"name": name, "index": int(snap.get("_action_count", 0)),
                    "fields": {oid: {f: _field(self.session.objects[oid], f) for f in SNAPSHOT_FIELDS}
                               for oid in objs},
                    "deleted": {oid: np.array(self.session.objects[oid].deleted) for oid in objs},
                    "regions": {k: rs.to_dict() for k, rs in self.session.regions.items()}}
        for oid, fields in snap.items():
            if oid.startswith("_"):
                continue
            g = self.session.objects[oid]
            for f, v in fields.items():
                if f == "_deleted":
                    g.deleted = np.array(v)
                elif f == "_metadata":
                    g.metadata = dict(v)
                elif v is None:
                    _set_field(g, f, None)
                else:
                    _set_field(g, f, np.array(v))
        from gsblender.selection.regions import RegionSet

        self.session.regions = {k: RegionSet.from_dict(self.session, k, v) for k, v in snap["_regions"].items()}
        if hasattr(self.session, "selection"):
            self.session.selection.reset()
        # the actions the checkpoint already covers are no longer undoable: a
        # later undo steps back over this restore instead of replaying one
        undone = sum(1 for rec in self.undo_stack if rec.accepted)
        for rec in self.undo_stack:
            rec.accepted = False
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.selected = replaced
        self.session._bump()
        return {"restored": name, "state_version": self.session.version, "steps_undone": undone}

    def restore_previous(self) -> Dict[str, Any]:
        """The undo of ``restore_checkpoint``: the state the checkpoint replaced.

        That state is the tail of ``records`` (what was accepted after the
        checkpoint count); their ``after`` maps are re-applied from the oldest
        up, then the replaced fields, tombstones and region sets go back.
        """
        sel = self.selected
        if not sel:
            raise GSBlenderError("nothing to undo: no checkpoint was restored", code="empty_history")
        # already undone once (the saved copy of ``records`` matches the live
        # tail): say so instead of reporting a restore that changes nothing
        if sel.get("restored"):
            return {"restored": None, "checkpoint": sel["name"], "state_version": self.session.version,
                    "note": "the undo of this checkpoint restore already ran; nothing changed"}
        for rec in self.records[sel["index"]:]:
            if rec.accepted:
                self._apply(rec, use_before=False)
        for oid, fields in sel["fields"].items():
            g = self.session.objects.get(oid)
            if g is None:
                continue
            for f, v in fields.items():
                # ``None`` is the state (an unevaluated normal), not a "skip"
                _set_field(g, f, None if v is None else np.array(v))
        for oid, deleted in sel["deleted"].items():
            g = self.session.objects.get(oid)
            if g is not None:
                g.deleted = np.array(deleted)
        from gsblender.selection.regions import RegionSet

        self.session.regions = {k: RegionSet.from_dict(self.session, k, v) for k, v in sel["regions"].items()}
        if hasattr(self.session, "selection"):
            self.session.selection.reset()
        # the replaced state has been put back: this is no longer a pending
        # undo step (an ``undo_action`` with nothing else left is empty
        # history), and a second ``restore_previous`` says so instead of
        # re-applying the replaced fields over the user's later work
        sel["restored"] = True
        self.selected = None
        self.session._bump()
        return {"restored": "before", "checkpoint": sel["name"], "state_version": self.session.version}

    # HC-08
    def compare_checkpoints(self, a: str, b: str) -> Dict[str, Any]:
        if a not in self.checkpoints or b not in self.checkpoints:
            raise GSBlenderError("unknown checkpoint", code="not_found")
        ca, cb = self.checkpoints[a], self.checkpoints[b]
        out: Dict[str, Any] = {"a": a, "b": b, "objects": {}}
        for oid in sorted(set(ca) | set(cb)):
            if oid.startswith("_"):
                continue
            fa, fb = ca.get(oid, {}), cb.get(oid, {})
            diffs = {}
            for f in SNAPSHOT_FIELDS:
                va, vb = fa.get(f), fb.get(f)
                if va is None or vb is None:
                    diffs[f] = {"changed": va is not vb}
                    continue
                va, vb = np.asarray(va), np.asarray(vb)
                if va.shape != vb.shape or not np.array_equal(va, vb):
                    diffs[f] = {"changed": True, "mean_abs_diff": float(np.abs(va.astype(float) - vb).mean()),
                                "max_abs_diff": float(np.abs(va.astype(float) - vb).max())}
            out["objects"][oid] = diffs
        out["regions_a"] = list(ca.get("_regions", {}))
        out["regions_b"] = list(cb.get("_regions", {}))
        out["version_a"] = ca.get("_version")
        out["version_b"] = cb.get("_version")
        return out

    # HC-09
    def export_operation_log(self, path: Optional[str] = None, *, full: bool = False) -> str:
        """HC-09: every recorded operation as JSON.

        ``full=False`` (default) leaves out the before/after row arrays beyond
        a short sample: a 100k-row mask used to make a 28 MB log, which is
        neither reviewable nor diffable.  ``full=True`` keeps them.
        """
        d = self.session.artifact_dir("logs")
        p = Path(path) if path else d / f"operation_log_{len(self.records):04d}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "session_id": self.session.session_id,
            "operations": [r.describe(full=full) for r in self.records],
        }, default=str, indent=2), encoding="utf-8")
        return str(p)
