"""Plan 2 #9 — asset interoperability (IO-01 .. IO-08)."""

from __future__ import annotations

import json

import numpy as np


def _scene(sdk):
    g = sdk.session.get()
    sdk.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
    sdk.create_region("handle", indices=list(range(6000, 7500)))
    sdk.set_material(region_id="handle", metallic=0.9, roughness=0.2)
    return g


def test_asset_spec_describes_the_asset(sdk):
    g = _scene(sdk)
    spec = sdk.get_asset_spec()
    assert spec["format"] == "gsblender/asset-spec/1"
    assert spec["representation"] == "3DGS"
    assert spec["gaussian_count"] == g.count
    assert spec["attributes"]["rotation"]["order"] == "wxyz"
    assert spec["frame"]["units"] == "metre"
    assert "handle" in spec["regions"]
    assert spec["digest"]


def test_export_and_import_ply_roundtrip(sdk, tmp_path):
    g = _scene(sdk)
    path = tmp_path / "asset.ply"
    out = sdk.export_gaussian_asset(str(path))
    assert out["bytes"] > 0
    spec = json.loads(open(out["spec"], encoding="utf-8").read())
    assert spec["gaussian_count"] == g.count
    before = sdk.session.objects[g.name].position.copy()
    loaded = sdk.import_gaussian_asset(str(path), name="back")
    assert loaded["gaussian_count"] == g.count
    back = sdk.session.get("back")
    assert np.allclose(back.position, before, atol=1e-5)


def test_splat_roundtrip(sdk, tmp_path):
    g = _scene(sdk)
    path = tmp_path / "asset.splat"
    out = sdk.export_gaussian_asset(str(path), format="splat")
    assert out["bytes"] == g.count * 56
    info = sdk.describe_asset_file(str(path))
    assert info["gaussian_count"] == g.count
    loaded = sdk.import_gaussian_asset(str(path), name="splat_back")
    back = sdk.session.get("splat_back")
    assert np.allclose(back.position, g.position, atol=1e-5)
    assert np.allclose(back.scale, g.scale, rtol=1e-4)


def test_convert_between_representations(sdk):
    g = _scene(sdk)
    out = sdk.convert_gaussian_representation("2DGS")
    assert out["changed"] is True
    assert g.representation == "2DGS"
    assert g.disk_normal is not None
    thinnest = g.scale.min(1)
    assert thinnest.max() < g.scale.max(1).max() * 0.05
    back = sdk.convert_gaussian_representation("3DGS")
    assert back["changed"] is True
    assert g.representation == "3DGS" and g.disk_normal is None
    spec = sdk.get_asset_spec()
    assert spec["representation"] == "3DGS"


def test_material_and_region_exports(sdk, tmp_path):
    _scene(sdk)
    mat = sdk.export_material_metadata(str(tmp_path / "m.json"))
    data = json.loads(open(mat["path"], encoding="utf-8").read())
    assert "handle" in data["regions"]
    assert data["regions"]["handle"]["metallic_mean"] > 0.5
    reg = sdk.export_region_annotations(str(tmp_path / "r.json"))
    ann = json.loads(open(reg["path"], encoding="utf-8").read())
    assert ann["regions"]["handle"]["gaussian_count"] == 1500
    assert len(ann["regions"]["handle"]["stable_ids"]) == 1500


def test_validate_compatibility(sdk):
    _scene(sdk)
    ok = sdk.validate_asset_compatibility(required={"representation": "3DGS", "sh_degree": 0})
    assert ok["compatible"] is True
    bad = sdk.validate_asset_compatibility(required={"representation": "2DGS"})
    assert bad["compatible"] is False
    sdk.convert_gaussian_representation("2DGS")
    ok2 = sdk.validate_asset_compatibility(required={"representation": "2DGS"})
    assert ok2["compatible"] is True


def test_describe_ply_without_loading(sdk, tmp_path):
    _scene(sdk)
    path = tmp_path / "a.ply"
    sdk.export_gaussian_asset(str(path))
    info = sdk.describe_asset_file(path)
    # a spec written next to the file is the canonical description
    assert info["format"] == "gsblender/asset-spec/1"
    assert info["gaussian_count"] == sdk.session.get().count
    spec = sdk.describe_asset_file(path.with_suffix(".spec.json"))
    assert spec["format"] == "gsblender/asset-spec/1"
