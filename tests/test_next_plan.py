"""Next-plan acceptance: contract, approval, material -> RGB, pose, assets, batch.

These tests guard the GSBlender-side work in ``NEXT_DEVELOPMENT_PLAN.local.md``;
they are deliberately small and procedurally generated so they run anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gsblender.agent_interface import tool_contract as tc
from gsblender.agent_interface.python_sdk import GSBlender, TOOL_SPECS
from gsblender.core.results import GSBlenderError
from tests.conftest import make_scene


def _new_sdk(tmp_path):
    sdk = GSBlender(workdir=str(tmp_path / "runs"))
    g = make_scene()
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    from gsblender.perception.render_service import get_service

    g.render_service = get_service(sdk.session)
    from tests.conftest import _front_camera

    sdk.session.cameras["cam"] = _front_camera(g)
    return sdk


def _region(sdk, name="top", rows=800):
    sdk.create_region(name, indices=list(range(rows)))
    return name


# ------------------------------------------------------------------ contract
def test_contract_has_effect_preconditions_and_enums():
    table = tc.contract()
    assert all(entry["effect"] in tc.EFFECTS for entry in table.values())
    assert all(entry["cost"] in tc.COST_LEVELS for entry in table.values())
    assert all(entry["output_schema"]["type"] == "object" for entry in table.values())
    assert table["set_material"]["effect"] == "asset"
    assert table["set_material"]["cost"] == "medium"
    assert table["render_rgb"]["cost"] == "expensive"
    assert table["get_scene_info"]["cost"] == "cheap"
    assert table["set_camera_pose"]["effect"] == "session"
    assert table["render_rgb"]["effect"] == "external"
    assert table["publish_deliverable"]["effect"] == "external"
    assert table["estimate_albedo"]["effect"] == "asset"

    assert table["build_exploded_view"]["safety_profile"] == "scene_pose"
    assert table["set_material"]["safety_profile"] == "asset_edit"
    assert table["segment_material_regions"]["preconditions"][0]["next_tool"] == "decompose_components"
    assert table["set_camera_pose"]["enum_sources"]["camera_id"] == "list_cameras"
    assert table["publish_deliverable"]["approval"]["required"] is False
    assert table["repair_gaussians"]["approval"]["required"] is True


def test_contract_document_is_json_safe_and_pins_aliases():
    document = tc.contract_document()
    encoded = json.dumps(document)
    assert json.loads(encoded)["tool_count"] == len(TOOL_SPECS)
    assert document["effects"] == list(tc.EFFECTS)
    assert document["enum_sources"]["camera_id"] == "list_cameras"
    assert "finish_task" in document["recommended"]["deliver"]
    assert document["schema_version"] == tc.CONTRACT_SCHEMA_VERSION
    assert len(document["contract_hash"]) == 64
    assert tc.contract_hash(document) == document["contract_hash"]
    # the hash ignores the version field, so a release bump does not change it
    bumped = dict(document, package_version="999.0.0")
    assert tc.contract_hash(bumped) == document["contract_hash"]


# ------------------------------------------------------------------ approval
def test_read_only_approval_does_not_key_error(sdk):
    out = sdk.request_action_approval("get_scene_info", approve=True)
    assert out["approved"] is True
    assert out["risk"] == 0.0
    assert out["token"]


def test_health_check_writes_environment_json(tmp_path):
    sdk = _new_sdk(tmp_path)
    out = sdk.health_check()
    path = Path(sdk.session.session_dir) / "environment.json"
    assert path.is_file()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    for key in ("package_version", "contract_version", "data_format_version", "tool_count"):
        assert on_disk[key] == out[key]
    assert on_disk["tool_count"] == len(TOOL_SPECS)


# ------------------------------------------------------- material -> RGB
def test_set_material_syncs_sh_and_changes_render(sdk):
    region = _region(sdk)
    g = sdk.session.get()
    before_sh = np.asarray(g.sh_dc, dtype=np.float64).copy()
    before = sdk.render_rgb(object_id=g.name, format="array", resolution=64)["image_array"]

    sdk.set_material(region_id=region, albedo=[0.95, 0.08, 0.06], roughness=0.18, metallic=0.7)
    after_sh = np.asarray(g.sh_dc, dtype=np.float64)
    after = sdk.render_rgb(object_id=g.name, format="array", resolution=64)["image_array"]

    assert np.max(np.abs(after_sh - before_sh)) > 1e-3
    diff = float(np.mean(np.abs(np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64))))
    assert diff > 1e-5, diff


def test_set_albedo_syncs_sh(sdk):
    _region(sdk)
    g = sdk.session.get()
    before = np.asarray(g.sh_dc, dtype=np.float64).copy()
    sdk.set_albedo([0.1, 0.9, 0.2], region_id="top")
    assert np.max(np.abs(np.asarray(g.sh_dc, dtype=np.float64) - before)) > 1e-3


def test_render_result_has_a_uniform_io_shape(sdk):
    out = sdk.render_rgb(format=None, resolution=48)
    for key in ("image_path", "image_array", "format", "resolution", "camera_id", "lighting"):
        assert key in out, key
    assert out["image_path"] and out["image_array"] is None and out["format"] is None
    assert out["resolution"] == [48, 48]


# ------------------------------------------------------- protected pose
def test_exploded_view_may_pose_a_protected_region(sdk):
    _region(sdk, "protected_part", rows=400)
    sdk.set_protected_regions(regions=["protected_part"])
    out = sdk.build_exploded_view(explode=0.15)
    assert out["object"] and out["offsets"]


def test_protection_scope_selects_the_edit_domain(sdk):
    _region(sdk, "top", 300)
    stored = sdk.set_protected_regions(["top"], scope="material")
    assert stored["scope"] == ["material"]
    with pytest.raises(GSBlenderError) as exc:
        sdk.set_material(region_id="top", albedo=[0.5, 0.2, 0.1])
    assert exc.value.code == "protected"

    # geometry-only protection does not block a material write
    sdk.set_protected_regions(["top"], scope="geometry")
    assert sdk.set_material(region_id="top", albedo=[0.5, 0.2, 0.1])["updated"] == 300

    with pytest.raises(GSBlenderError) as exc:
        sdk.set_protected_regions(["top"], scope="paint")
    assert exc.value.code == "bad_argument"


# ------------------------------------------------------- preconditions
def test_missing_components_is_a_structured_precondition(tmp_path):
    sdk = _new_sdk(tmp_path)
    with pytest.raises(GSBlenderError) as exc:
        sdk.export_hierarchy()
    assert exc.value.code == "missing_precondition"
    assert exc.value.detail["next_tool"] == "decompose_components"

    with pytest.raises(GSBlenderError) as exc:
        sdk.validate_export()
    assert exc.value.code == "missing_precondition"
    assert exc.value.detail["missing"] == ["path"]


def test_idempotent_precondition_is_auto_prepared(tmp_path):
    sdk = _new_sdk(tmp_path)
    assert sdk.list_components()["components"] == []
    performed = sdk._auto_prepare("export_hierarchy", {})
    assert performed and performed[0]["tool"] == "decompose_components"
    assert sdk.export_hierarchy()["components"]
    # a precondition that needs an argument is never auto-filled
    assert sdk._auto_prepare("validate_export", {}) == []


# ------------------------------------------------------- assets / regions
def test_load_asset_reports_regions_and_sidecar_roundtrip(tmp_path):
    sdk = _new_sdk(tmp_path)
    _region(sdk, "top", 600)
    path = tmp_path / "probe.npz"
    sdk.save_asset(path=str(path))

    fresh = GSBlender(workdir=str(tmp_path / "fresh"))
    out = fresh.load_asset(str(path))
    assert out["regions"], out
    assert any(item["name"] == "top" for item in out["regions"])


def test_benchmark_npz_roundtrip_keeps_regions_and_drops_gt(tmp_path):
    sdk = _new_sdk(tmp_path)
    _region(sdk, "top", 600)
    path = tmp_path / "benchmark_asset.npz"
    sdk.export_benchmark_npz(str(path))

    with np.load(path) as z:
        assert "xyz" in z.files and "position" in z.files
        assert np.array_equal(z["xyz"], z["position"])
        assert not any(name.endswith("_gt") for name in z.files)
        assert z["sh"].shape[1:] == (1, 3)

    fresh = GSBlender(workdir=str(tmp_path / "fresh"))
    out = fresh.load_benchmark_npz(str(path))
    assert out["gaussian_count"] == 7500
    assert "top" in out["regions"]


def test_exports_create_parent_directories(tmp_path):
    sdk = _new_sdk(tmp_path)
    _region(sdk, "top", 300)
    material = sdk.export_material_metadata(path=str(tmp_path / "deep" / "nested" / "materials.json"))
    annotations = sdk.export_region_annotations(path=str(tmp_path / "deep2" / "regions.json"))
    assert (tmp_path / "deep" / "nested" / "materials.json").is_file()
    assert material["regions"] == 1
    assert (tmp_path / "deep2" / "regions.json").is_file()
    assert annotations["regions"] == 1

    # a relative path is resolved inside the session, never the process CWD
    relative = sdk.export_material_metadata(path="nested/relative.json")
    expected = Path(sdk.session.artifact_dir("exports")) / "nested" / "relative.json"
    assert Path(relative["path"]) == expected
    assert expected.is_file()

    package = sdk.export_platform_package(platforms=["offline"], out_dir="relative_pkg")
    expected_pkg = Path(sdk.session.artifact_dir("packages")) / "relative_pkg"
    assert Path(package["directory"]) == expected_pkg
    assert expected_pkg.is_dir()


def test_benchmark_loader_keeps_real_sh_and_falls_back_when_zero(tmp_path):
    from gsblender.material.materials import rgb_to_sh_dc

    n = 4
    base = dict(
        xyz=np.zeros((n, 3), np.float32), scale=np.ones((n, 3), np.float32) * 0.01,
        rotation=np.tile(np.array([0, 0, 0, 1], np.float32), (n, 1)),
        opacity=np.full(n, 0.9, np.float32), albedo=np.full((n, 3), 0.25, np.float32),
    )
    lit = tmp_path / "lit.npz"
    np.savez(lit, sh=np.full((n, 1, 3), 0.4, np.float32), **base)
    sdk = GSBlender(workdir=str(tmp_path / "lit_runs"))
    sdk.load_benchmark_npz(str(lit))
    assert np.allclose(sdk.session.get().sh_dc, 0.4, atol=1e-6)

    flat = tmp_path / "flat.npz"
    np.savez(flat, sh=np.zeros((n, 1, 3), np.float32), **base)
    sdk2 = GSBlender(workdir=str(tmp_path / "flat_runs"))
    sdk2.load_benchmark_npz(str(flat))
    assert np.allclose(sdk2.session.get().sh_dc, rgb_to_sh_dc(base["albedo"]), atol=1e-6)


# ------------------------------------------------------- discovery / aliases
def test_discovery_tools_expose_state(sdk):
    assert "cam" in sdk.list_cameras()["names"]
    assert "studio_white" in sdk.list_scene_presets()["presets"]
    assert "hero" in sdk.list_studio_shots()["shots"]
    assert "web" in sdk.list_export_platforms()["platforms"]
    assert "studio" in sdk.list_environment_presets()["presets"]


def test_camera_alias_and_scene_alias(sdk):
    out = sdk.set_camera_pose(camera_id="hero")
    assert out["camera_id"] == "cam"
    env = sdk.set_environment(hdri="overcast")
    assert env["preset"] == "outdoor"


def test_create_component_from_regions(sdk):
    _region(sdk, "top", 500)
    out = sdk.create_component("top_component", region_ids=["top"])
    assert out["gaussians"] == 500


# ------------------------------------------------------- observation / batch
def test_observe_asset_returns_one_envelope(sdk):
    out = sdk.observe_asset(include_image=False)
    assert out["object"] == "probe"
    for key in ("info", "statistics", "regions", "cameras", "lighting", "material"):
        assert key in out


def test_set_material_many_applies_to_each_region(sdk):
    _region(sdk, "top", 400)
    sdk.create_region("lower", indices=list(range(1000, 1400)))
    out = sdk.set_material_many(["top", "lower"], albedo=[0.2, 0.3, 0.9], roughness=0.4, metallic=0.1)
    assert out["updated"] == 800, out
    assert set(out["regions"]) == {"top", "lower"}


def test_verify_material_fit_accepts_named_regions(sdk):
    _region(sdk, "top", 300)
    sdk.set_material(region_id="top", albedo=[0.2, 0.3, 0.9], roughness=0.4, metallic=0.1)
    out = sdk.verify_material_fit(regions=["top"])
    assert out["region_count"] == 1
    assert out["regions"][0]["region"] == "top"
    assert out["ok"] is True
    with pytest.raises(GSBlenderError) as exc:
        sdk.verify_material_fit(regions=["missing"])
    assert exc.value.code == "not_found"


# ------------------------------------------------------------- end-to-end
def test_delivery_end_to_end_material_evidence_and_finish(tmp_path):
    sdk = _new_sdk(tmp_path)
    _region(sdk, "top", 500)
    before = sdk.render_rgb(format="array", resolution=48)["image_array"]
    sdk.set_material(region_id="top", albedo=[0.95, 0.1, 0.05], roughness=0.2, metallic=0.8)
    after = sdk.render_rgb(format="array", resolution=48)["image_array"]
    assert np.mean(np.abs(np.asarray(after) - np.asarray(before))) > 1e-5

    sdk.publish_deliverable("materials", {"regions": ["top"]}, required_fields=["regions"])
    sdk.publish_deliverable("report", {"diagnosis": {"issues": []}, "remaining": []},
                            required_fields=["diagnosis", "remaining"])
    sdk.render_deliverable("hero")
    checklist = sdk.deliverable_checklist(["materials", "report", "hero"])
    assert checklist["missing"] == [], checklist
    done = sdk.finish_task(required=["materials", "report", "hero"])
    assert done["complete"] is True, done
    saved = sdk.save_asset(path=str(tmp_path / "final.npz"))
    assert Path(saved["path"]).is_file()
