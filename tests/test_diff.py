"""Plan 2 #3 — asset diff (DF-01 .. DF-07)."""

from __future__ import annotations

import numpy as np

from conftest import make_scene


def _scene(sdk):
    g = sdk.session.get()
    sdk.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
    sdk.create_region("handle", indices=list(range(6000, 7500)))
    return g


def test_attribute_diff_reports_material_change(sdk):
    g = _scene(sdk)
    sdk.create_checkpoint("before")
    sdk.set_material(region_id="handle", metallic=0.9, roughness=0.2)
    out = sdk.diff_gaussian_attributes("before", g.name)
    assert out["matched"] == g.count
    assert out["attributes"]["metallic"]["changed"] == 1500
    assert out["attributes"]["roughness"]["changed"] == 1500
    assert out["attributes"]["position"]["changed"] == 0
    assert out["appeared"] == 0 and out["disappeared"] == 0


def test_attribute_diff_sees_appeared_and_disappeared(sdk):
    g = _scene(sdk)
    sdk.create_checkpoint("before")
    sdk.duplicate_gaussians(indices=list(range(10)), offset=(0.1, 0, 0))
    sdk.execute_action("delete_gaussians", {"indices": [100, 101]},
                       approval=sdk.request_action_approval("delete_gaussians", {}, approve=True)["token"])
    out = sdk.diff_gaussian_attributes("before", g.name)
    assert out["appeared"] == 10
    assert out["disappeared"] == 2
    # live counts close: 7500 + 10 - 2 = 7508 (rows stay allocated until compaction)
    assert out["count_after"] == out["count_before"] + out["appeared"] - out["disappeared"]
    assert out["rows_after"] == out["rows_before"] + out["appeared"]
    assert out["deleted_rows"] == 2
    assert out["count_after"] == 7508


def test_geometry_diff_recognises_rigid_motion(sdk):
    g = _scene(sdk)
    sdk.create_checkpoint("before")
    sdk.transform_region("handle", translation=(0.2, 0.0, 0.0))
    out = sdk.diff_geometry("before", g.name)
    assert out["kind"] == "rigid"
    assert out["moved"] == 1500
    assert abs(out["rigid_offset"][0] - 0.2) < 1e-3
    assert abs(out["volume_ratio"] - 1.0) < 1e-3


def test_geometry_diff_detects_scaling(sdk):
    g = _scene(sdk)
    sdk.create_checkpoint("before")
    sdk.set_scale(1.5, region_id="handle")
    out = sdk.diff_geometry("before", g.name)
    assert out["volume_ratio"] > 1.5


def test_region_structure_diff(sdk):
    g = _scene(sdk)
    sdk.create_checkpoint("before")
    sdk.create_region("cap", indices=list(range(0, 100)))
    sdk.delete_region("handle")
    out = sdk.diff_region_structure("before", g.name)
    assert "cap" in out["added"]
    assert "handle" in out["removed"]


def test_material_diff_finds_leaks_outside_the_region(sdk):
    g = _scene(sdk)
    sdk.create_checkpoint("before")
    sdk.set_material(region_id="handle", metallic=0.9)
    clean = sdk.diff_material_parameters("before", g.name, region_id="handle")
    assert clean["regions"][0]["outside_region_changes"]["outside"] == 0
    # now touch the shell too: the leak must be visible
    sdk.create_checkpoint("before_leak")
    sdk.set_metallic(0.5, indices=list(range(0, 300)))
    leak = sdk.diff_material_parameters("before_leak", g.name, region_id="handle")
    assert leak["regions"][0]["outside_region_changes"]["outside"] == 300


def test_render_diff_of_identical_versions(sdk):
    g = _scene(sdk)
    out = sdk.diff_rendering(g.name, g.name)
    assert out["psnr"] > 40
    assert out["mean_abs_diff"] < 1e-6


def test_render_diff_after_an_edit(sdk):
    g = _scene(sdk)
    sdk.create_checkpoint("before")
    sdk.set_albedo([1.0, 0.0, 0.0], region_id="handle")
    out = sdk.diff_rendering("before", g.name)
    assert out["mean_abs_diff"] > 0.0
    assert out["psnr"] < 60


def test_compare_versions_and_report(sdk):
    g = _scene(sdk)
    sdk.create_checkpoint("before")
    sdk.set_material(region_id="handle", metallic=0.95, roughness=0.15)
    cmp = sdk.compare_asset_versions("before", g.name, include_render=False)
    assert cmp["summary"]["changed"] is True
    # per-region material changes are in the detailed material diff
    handle = next(r for r in cmp["material"]["regions"] if r["region"] == "handle")
    assert handle["roughness"]["changed"] == 1500
    assert handle["metallic"]["mean_delta"] > 0.5
    rep = sdk.generate_asset_change_report("before", g.name)
    assert "change report" in rep["report"]
    assert rep["path"] is not None
