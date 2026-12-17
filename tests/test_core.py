"""Core data model: PLY IO, attributes, statistics, scene understanding (SU-*)."""

import json

import numpy as np
import pytest

from gsblender.core import ply_io
from gsblender.core.gaussian import GaussianObject
from gsblender.core.results import to_jsonable
from tests.conftest import make_scene


def test_ply_roundtrip(tmp_path):
    g = make_scene(n_shell=200, n_handle=50)
    p = tmp_path / "a.ply"
    g.save(p)
    back = GaussianObject.from_ply(p)
    assert back.count == g.count
    np.testing.assert_allclose(back.position, g.position, atol=1e-5)
    np.testing.assert_allclose(back.scale, g.scale, rtol=1e-4)
    np.testing.assert_allclose(back.opacity, g.opacity, atol=1e-4)
    assert back.sh_degree == 3


def test_ply_is_read_write_stable(tmp_path):
    g = make_scene(n_shell=50, n_handle=10)
    p = tmp_path / "b.ply"
    g.save(p)
    assert ply_io.is_gaussian_ply(p)
    e = ply_io.read_ply(p)["vertex"]
    assert "f_rest_0" in e.data and "rot_3" in e.data


def test_json_safe():
    payload = to_jsonable({"a": np.arange(3), "b": {"c": np.float32(1.5)}})
    assert payload == {"a": [0, 1, 2], "b": {"c": 1.5}}


def test_normals_estimate(asset):
    n = asset.ensure_normal()
    assert n.shape == (asset.count, 3)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)


def test_scene_understanding(sdk):
    info = sdk.get_scene_info()
    assert info["object_count"] == 1
    g = sdk.get_gaussian_count("probe")
    assert g["gaussian_count"] > 0
    attrs = {a["name"] for a in sdk.get_gaussian_attributes("probe")["attributes"]}
    assert {"position", "scale", "albedo", "metallic"} <= attrs
    st = sdk.get_gaussian_statistics("probe")
    assert 0 <= st["opacity"]["mean"] <= 1
    sh = sdk.get_sh_attributes("probe")
    assert sh["degree"] == 3
    dist = sdk.get_gaussian_distribution("probe", bins=8)
    # JSON-safe: a list, not a numpy scalar that leaks into a log
    assert len(dist["axes_extent"]) == 3
    json.dumps(dist)
    nrm = sdk.get_gaussian_normal("probe")
    assert 0 <= nrm["up_ratio"] <= 1
    bounds = sdk.get_object_bounds("probe")
    assert np.all(bounds["max"] > bounds["min"])


def test_selection_basic(sdk):
    r = sdk.select_gaussians_by_position("z", 0.5, None)
    assert 0 < r["selected"] < r["total"]
    r = sdk.select_gaussians_by_opacity(low=0.5)
    assert r["selected"] > 0
    r = sdk.select_gaussians_by_normal(direction=(0, 0, 1), max_angle_deg=20)
    assert r["selected"] > 0
    r = sdk.select_gaussian_by_id([0, 1, 2])
    assert r["selected"] == 3
    r = sdk.select_all_gaussians()
    assert r["selected"] == r["total"]


def test_region_from_selection_and_queries(sdk):
    sdk.select_gaussians_by_position("z", 0.2, None)
    r = sdk.create_region("top")
    assert r["count"] > 0
    info = sdk.get_region_info("top")
    assert info["count"] == r["count"]
    stats = sdk.get_region_statistics("top")
    assert stats["count"] == r["count"]
    neigh = sdk.get_region_neighbors("top")
    assert "neighbors" in neigh
    b = sdk.get_region_boundary("top")
    assert b["boundary_count"] >= 0


def test_material_region_edit_and_undo(sdk):
    sdk.select_gaussians_by_position("z", 0.2, None)
    sdk.create_region("top")
    before = sdk.get_material(region_id="top")
    r = sdk.set_material(target="region", region_id="top", albedo=[0.9, 0.1, 0.1], roughness=0.2, metallic=0.8)
    assert r["updated"] == before["gaussian_count"]
    after = sdk.get_material(region_id="top")
    assert abs(after["roughness"] - 0.2) < 1e-3
    assert abs(after["metallic"] - 0.8) < 1e-3
    sdk.undo_action()
    back = sdk.get_material(region_id="top")
    assert abs(back["roughness"] - before["roughness"]) < 1e-3
    sdk.redo_action()
    assert abs(sdk.get_material(region_id="top")["roughness"] - 0.2) < 1e-3


def test_history_checkpoints(sdk):
    sdk.select_all_gaussians()
    sdk.create_checkpoint("c0")
    sdk.set_roughness(0.1)
    assert sdk.get_material()["roughness"] < 0.2
    sdk.restore_checkpoint("c0")
    assert sdk.get_material()["roughness"] > 0.5
    hist = sdk.get_operation_history()
    assert hist["total"] == 1  # only the roughness edit is recorded


def test_merge_split_regions(sdk):
    sdk.select_gaussians_by_position("z", 0.5, None)
    sdk.create_region("upper")
    sdk.select_gaussians_by_position("z", None, 0.0)
    sdk.create_region("lower")
    m = sdk.merge_regions(["upper", "lower"], new_name="all")
    assert m["count"] > 0
    s = sdk.split_region("all", split_method="material", k=2)
    assert len(s["created"]) >= 1


def test_task_control_budget(sdk):
    sdk.set_operation_budget(2)
    sdk.session.control.spend(2)
    sdk.set_operation_budget(1)
    from gsblender.core.results import OutOfBudget

    with pytest.raises(OutOfBudget):
        sdk.session.control.spend(1)
    sdk.set_operation_budget(None)
    assert sdk.get_task_status()["max_operations"] is None


def test_validate_action(sdk):
    sdk.create_region("r")
    ok = sdk.validate_action("set_roughness", {"roughness": 0.5, "region_id": "r"})
    assert ok["valid"]
    bad = sdk.validate_action("set_roughness", {"roughness": 0.5, "region_id": "nope"})
    assert not bad["valid"]
