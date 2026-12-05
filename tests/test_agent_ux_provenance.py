"""A saved asset must come back with the regions and provenance it was saved with.

Agent experiments 1-3 all read regions back as ``None`` after ``save_asset`` +
``load_asset`` and had to rebuild their masks from scratch.  The PLY keeps the
gaussians and the material columns; the sidecar keeps the rest.
"""

import json

import numpy as np

from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.core.gaussian import GaussianObject
from gsblender.core.results import GSBlenderError

N = 90


def _sdk_with_regions(tmp_path):
    rng = np.random.default_rng(2)
    g = GaussianObject("kettle", position=rng.normal(0, 0.1, (N, 3)).astype(np.float32),
                       rotation=np.tile([1, 0, 0, 0], (N, 1)).astype(np.float32),
                       scale=np.full((N, 3), 0.01, np.float32), opacity=np.full(N, 0.9, np.float32),
                       sh_dc=np.zeros((N, 3), np.float32), sh_rest=np.zeros((N, 45), np.float32),
                       albedo=np.full((N, 3), 0.5, np.float32),
                       roughness=np.full(N, 0.4, np.float32), metallic=np.zeros(N, np.float32))
    sdk = GSBlender(workdir=str(tmp_path / "run"))
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    sdk.session.selected = np.ones(N, dtype=bool)
    sdk.create_region("top", indices=np.arange(N // 2))
    sdk.create_region("bottom", indices=np.arange(N // 2, N), kind="component", description="base")
    sdk.set_material(target="region", region_id="top", metallic=0.9, roughness=0.15)
    return sdk, g


def test_save_and_load_restores_regions_and_metadata(tmp_path):
    sdk, g = _sdk_with_regions(tmp_path)
    saved = sdk.save_asset(path=tmp_path / "kettle.ply")
    assert saved["sidecar"] and saved["regions"]

    other = GSBlender(workdir=str(tmp_path / "second"))
    loaded = other.load_asset(saved["path"], name="kettle")
    assert loaded["gaussian_count"] == N
    rs = other.session.regions["kettle"]
    assert set(rs.material) == {"top"} and set(rs.component) == {"bottom"}
    assert int(rs.mask("top").sum()) == N // 2
    assert rs.get("bottom").description == "base"
    assert other.session.get("kettle").metadata.get("material_status") == "edited"


def test_sidecar_is_ignored_when_the_asset_was_re_exported(tmp_path):
    sdk, g = _sdk_with_regions(tmp_path)
    saved = sdk.save_asset(path=tmp_path / "kettle.ply")
    # a third-party tool rewrites the PLY with fewer gaussians; the stale
    # sidecar must not be applied
    smaller = GaussianObject("kettle", position=g.position[:10], rotation=g.rotation[:10],
                             scale=g.scale[:10], opacity=g.opacity[:10],
                             sh_dc=g.sh_dc[:10], sh_rest=g.sh_rest[:10])
    smaller.save(tmp_path / "kettle.ply")
    other = GSBlender(workdir=str(tmp_path / "second"))
    other.load_asset(saved["path"], name="kettle")
    assert "regions_restored_from" not in other.session.get("kettle").metadata
    assert other.session.regions.get("kettle") is None


def test_save_without_sidecar_stays_a_plain_ply(tmp_path):
    sdk, _ = _sdk_with_regions(tmp_path)
    saved = sdk.save_asset(path=tmp_path / "plain.ply", sidecar=False)
    assert saved["sidecar"] is None
    assert not (tmp_path / "plain.gsblender.json").exists()


def test_import_region_annotations_restores_names_and_reports_conflicts(tmp_path):
    sdk, _ = _sdk_with_regions(tmp_path)
    export = sdk.export_region_annotations(path=tmp_path / "regions.json")
    assert export["regions"] == 2
    data = json.loads((tmp_path / "regions.json").read_text())
    assert all("rows" in spec for spec in data["regions"].values())

    other = GSBlender(workdir=str(tmp_path / "second"))
    other.session.objects["fresh"] = GaussianObject(
        "fresh", position=sdk.session.get("kettle").position, rotation=sdk.session.get("kettle").rotation,
        scale=sdk.session.get("kettle").scale, opacity=sdk.session.get("kettle").opacity,
        sh_dc=sdk.session.get("kettle").sh_dc, sh_rest=sdk.session.get("kettle").sh_rest)
    other.session.active_object = "fresh"
    out = other.import_region_annotations(str(tmp_path / "regions.json"), object_id="fresh")
    assert sorted(out["restored"]) == ["bottom", "top"]
    again = other.import_region_annotations(str(tmp_path / "regions.json"), object_id="fresh")
    assert sorted(again["conflicts"]) == ["bottom", "top"]
    renamed = other.import_region_annotations(str(tmp_path / "regions.json"), object_id="fresh",
                                              rename_existing=True)
    assert sorted(renamed["restored"]) == ["bottom_2", "top_2"]


def test_import_region_annotations_refuses_a_different_asset(tmp_path):
    sdk, _ = _sdk_with_regions(tmp_path)
    export = sdk.export_region_annotations(path=tmp_path / "regions.json")
    other = GSBlender(workdir=str(tmp_path / "second"))
    g = sdk.session.get("kettle")
    other.session.objects["other"] = GaussianObject(
        "other", position=g.position[:5], rotation=g.rotation[:5], scale=g.scale[:5],
        opacity=g.opacity[:5], sh_dc=g.sh_dc[:5], sh_rest=g.sh_rest[:5])
    other.session.active_object = "other"
    try:
        other.import_region_annotations(export["path"], object_id="other")
    except GSBlenderError as exc:
        assert exc.code == "count_mismatch"
    else:  # pragma: no cover
        raise AssertionError("annotations of a 90-gaussian asset were applied to a 5-gaussian one")
