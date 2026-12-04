"""Stable gaussian identity (plan 2, #1).

Row indices are not identities: deletion, compaction, duplication and
reinitialisation all renumber them.  Every :class:`GaussianObject` therefore
carries a parallel ``stable_id`` int64 array.  The columns of the three
lineage arrays follow :data:`LINEAGE_KINDS`:

=================  ===========================================================
kind               meaning for row ``i``
=================  ===========================================================
``origin``         the stable id this row is a descendant of (``-1`` if own)
``merged_into``    set when the row was absorbed by a merge (``-1`` otherwise)
``split_from``     the parent row this row was split out of (``-1`` if own)
=================  ===========================================================

A row created by a merge points ``origin`` at the first parent and stores the
other parents in ``extra_properties['merged_from']``.
"""

from __future__ import annotations

import numpy as np

LINEAGE_KINDS = ("origin", "merged_into", "split_from")
EMPTY = np.int64(-1)


def new_ids(start: int, count: int) -> np.ndarray:
    return np.arange(start, start + count, dtype=np.int64)


def ensure_lineage(obj) -> np.ndarray:
    """(N, 3) int64 lineage table, created lazily for objects loaded from PLY."""
    lin = getattr(obj, "lineage", None)
    if lin is None or len(lin) != obj.count:
        lin = np.full((obj.count, len(LINEAGE_KINDS)), EMPTY, dtype=np.int64)
        obj.lineage = lin
    return lin


def ensure_ids(obj) -> np.ndarray:
    """Stable ids for every row; lazily assigned for assets that lack them."""
    sid = getattr(obj, "stable_id", None)
    if sid is None or len(sid) != obj.count:
        sid = np.arange(obj.count, dtype=np.int64)
        obj.stable_id = sid
    return sid


def next_id(obj) -> int:
    sid = ensure_ids(obj)
    return int(sid.max()) + 1 if sid.size else 0


def select_rows(obj, indices=None) -> np.ndarray:
    """Row indices from stable ids, a boolean mask or plain row indices."""
    if indices is None:
        return np.nonzero(~obj.deleted)[0]
    arr = np.asarray(indices)
    if arr.dtype == bool:
        return np.nonzero(arr)[0]
    if arr.size == 0:
        return arr.astype(np.int64)
    if arr.dtype.kind == "f":
        return arr.astype(np.int64)
    sid = ensure_ids(obj)
    n = len(sid)
    inside = (arr >= 0) & (arr < n)
    if inside.all() and arr.size > 64:
        return arr.astype(np.int64)
    # prefer ids: a stable id is unique, a row index may shadow one
    pos = {}
    for row, sid_value in enumerate(sid.tolist()):
        pos[sid_value] = row
    rows = [pos[int(v)] for v in arr.tolist() if int(v) in pos]
    if rows:
        return np.asarray(rows, dtype=np.int64)
    return arr[inside].astype(np.int64)


def apply_merge(obj, rows, weights=None) -> int:
    """Merge ``rows`` into their first member; returns the surviving row."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size < 2:
        raise ValueError("merge needs at least two gaussians")
    sid = ensure_ids(obj)
    lin = ensure_lineage(obj)
    w = np.ones(len(rows)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 1e-12)
    w = w / w.sum()
    keep = int(rows[0])
    pos = obj.position[rows].astype(np.float64)
    obj.position[keep] = (pos * w[:, None]).sum(0).astype(np.float32)
    obj.scale[keep] = (obj.scale[rows].astype(np.float64) * w[:, None]).sum(0).astype(np.float32)
    obj.opacity[keep] = float(np.clip((obj.opacity[rows].astype(np.float64) * w).sum(), 0, 1))
    for name in ("albedo", "roughness", "metallic"):
        arr = getattr(obj, "_" + name, None)
        if arr is not None:
            arr = np.array(arr)
            arr[keep] = (arr[rows].astype(np.float64) * (w[:, None] if arr.ndim == 2 else w)).sum(0)
            setattr(obj, "_" + name, arr)
    parents = [int(sid[r]) for r in rows]
    lin[keep, LINEAGE_KINDS.index("origin")] = parents[0]
    lin[keep, LINEAGE_KINDS.index("split_from")] = EMPTY
    obj.extra_properties.setdefault("merged_from", {})
    obj.extra_properties["merged_from"][int(sid[keep])] = parents
    for r in rows[1:]:
        lin[r, LINEAGE_KINDS.index("merged_into")] = int(sid[keep])
        obj.deleted[r] = True
    return keep


def register_duplicates(obj, source_rows, new_rows) -> None:
    """Mark appended copies as children of their source rows."""
    sid = ensure_ids(obj)
    lin = ensure_lineage(obj)
    origin = LINEAGE_KINDS.index("origin")
    src_iter = iter(np.asarray(source_rows, dtype=np.int64).tolist())
    fallback = int(np.asarray(source_rows)[0])
    for row in np.asarray(new_rows, dtype=np.int64).tolist():
        parent = next(src_iter, fallback)
        lin[row, origin] = int(sid[parent])
        obj.extra_properties.setdefault("duplicated_from", {})[int(sid[row])] = int(sid[parent])
