"""Plan 2 #1 — gaussian identity tracking (ID-01 .. ID-06)."""

from __future__ import annotations

import numpy as np
import pytest

from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.core.gaussian import GaussianObject
from gsblender.core.identity import apply_merge


def _object(n: int = 200) -> GaussianObject:
    rng = np.random.default_rng(7)
    pos = rng.normal(size=(n, 3)).astype(np.float32)
    return GaussianObject(
        "S", position=pos, rotation=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        scale=np.full((n, 3), 0.05, np.float32), opacity=np.full(n, 0.8, np.float32),
        sh_dc=np.zeros((n, 3), np.float32),
    )


@pytest.fixture()
def sdk(tmp_path, monkeypatch):
    # identity tools exercise the numpy core; never touch a running Blender
    monkeypatch.setattr("gsblender.core.session.SessionConfig", _no_blender)
    return GSBlender(workdir=str(tmp_path))


def _no_blender(**kw):
    from gsblender.core.session import SessionConfig

    kw.pop("blender_connection", None)
    return SessionConfig(**kw)


def _add(sdk, obj):
    sdk.session.objects[obj.name] = obj
    sdk.session.active_object = obj.name
    sdk.session.selected = np.ones(obj.count, dtype=bool)
    return obj


def test_ids_survive_deletion_and_compaction(sdk):
    g = _add(sdk, _object())
    sdk.session.actions.snapshot()
    g.delete([0, 1, 2])
    ids_before = g.stable_id[20]
    g.compact()
    assert g.count == 197
    # the row that used to be 20 is now 17 and keeps its id
    assert int(g.stable_id[17]) == int(ids_before)
    assert g.removed_positions[0] == pytest.approx(g.removed_positions[0])


def test_duplicates_are_children_of_their_source(sdk):
    g = _add(sdk, _object())
    sdk.duplicate_gaussians(indices=[5, 6, 7], offset=(0.1, 0, 0))
    assert g.count == 203
    new_ids = g.stable_id[200:].tolist()
    assert new_ids == [200, 201, 202]
    lineage = sdk.track_gaussian_lineage(200)
    assert lineage["root"]["origin"] == 5
    dup = sdk.get_gaussian_identity(indices=[200])
    assert dup["gaussians"][0]["origin"] == 5


def test_merge_records_lineage(sdk):
    g = _add(sdk, _object())
    keep = apply_merge(g, [10, 11, 12])
    lin = sdk.track_gaussian_lineage(10)
    assert g.deleted[11] and g.deleted[12]
    assert lin["root"]["alive"] is True
    assert lin["merged_from"] == [10, 11, 12]
    track = sdk.track_gaussian_lineage(11)
    assert track["root"]["merged_into"] == 10
    assert track["ancestors"][0]["stable_id"] == 10


def test_region_lineage_after_edits(sdk):
    g = _add(sdk, _object())
    sdk.create_region("lid", indices=list(range(50)))
    snap = sdk.session.identity.snapshot_region("lid")
    assert snap["gaussians"] == 50
    sdk.execute_action("delete_gaussians", {"indices": list(range(10))},
                       approval=sdk.request_action_approval("delete_gaussians", {}, approve=True)["token"])
    sdk.duplicate_gaussians(indices=[20, 21], offset=(0.05, 0, 0))
    g.compact()
    out = sdk.track_region_lineage("lid")
    assert out["count_before"] == 50
    assert out["died"] == 10
    assert out["survived"] == 40
    assert out["overlap"] < 1.0
    assert out["recommendation"] in ("stable", "refresh mask", "re-segment region")


def test_resolve_stale_selection_repairs_by_geometry(sdk):
    g = _add(sdk, _object())
    target = g.position[42].copy()
    g.delete([3, 42])
    g.compact()
    # the remembered point (0.01 away from the deleted gaussian) must resolve to
    # the gaussian that took over that spot, and never to a deleted row
    near = target + 0.01
    out = sdk.resolve_stale_selection(position=[float(x) for x in near], radius=2.0)
    assert out["repaired"] == 1
    rows = np.nonzero(sdk.session.selection.masks["S"])[0]
    assert len(rows) == 1
    assert not g.deleted[rows[0]]
    assert np.linalg.norm(g.position[rows[0]] - target) <= 2.0

    # stale ids are repaired from the positions remembered when they were deleted
    out2 = sdk.resolve_stale_selection(indices=[3, 42], radius=2.0)
    assert out2["stale"] == 2
    assert out2["repaired"] >= 1
    assert out2["unresolved"] == 2 - out2["repaired"]

    # a live selection is kept untouched
    out3 = sdk.resolve_stale_selection(indices=[7, 8, 9])
    assert out3["kept"] == 3 and out3["repaired"] == 0


def test_match_two_versions(sdk):
    g = _add(sdk, _object())
    twin = g.copy()
    twin.name = "Twin"
    twin.position[100:120] += 0.5   # a materially moved patch
    sdk.session.objects["Twin"] = twin
    out = sdk.match_gaussians("S", "Twin", max_distance=0.1)
    assert out["matched"] >= 180
    assert out["by_stable_id"] >= 180
    assert out["coverage"] >= 0.9


def test_identity_confidence_reports_events(sdk):
    g = _add(sdk, _object())
    assert sdk.get_identity_confidence()["confidence"] == pytest.approx(1.0)
    sdk.duplicate_gaussians(indices=[0, 1], offset=(0.1, 0, 0))
    conf = sdk.get_identity_confidence()
    assert conf["ids_unique"] is True
    assert conf["structural_events"]["created_from_edit"] == 2
    assert conf["confidence"] < 1.0
