"""The conventions an agent needs are part of the API, not folklore.

Each agent experiment re-derived the camera basis, the image row order and
which renderer obeys the lighting state, once getting one of them wrong.
"""

import numpy as np
import pytest

from gsblender.agent_interface.python_sdk import CONVENTIONS, GSBlender
from gsblender.core.results import ValidationError


def test_conventions_are_published_and_complete():
    keys = {"units", "world_frame", "camera_basis", "image_rows", "colour", "sh",
            "quaternions", "scale", "exr", "camera_id", "lighting", "materials", "frames", "coverage"}
    assert keys <= set(CONVENTIONS)
    assert GSBlender.conventions() == CONVENTIONS
    assert GSBlender.conventions() is not CONVENTIONS  # callers cannot mutate the table


def test_conventions_reach_the_http_catalogue():
    from gsblender.agent_interface.http_api import GSBlenderHTTP

    api = GSBlenderHTTP()
    code, payload = api.dispatch("GET", "/tools", None)
    assert code == 200
    assert payload["count"] == len(payload["tools"])
    first = payload["tools"][0]
    assert {"name", "signature", "id", "layer"} <= set(first)


# ------------------------------------------------------- wrapper consistency
def test_pixel_grounding_says_where_the_object_is(sdk):
    from gsblender.core.results import GSBlenderError

    with pytest.raises(GSBlenderError) as excinfo:
        sdk.ground_pixel_to_gaussian(1, 1, object_id="probe")
    assert "covers x" in str(excinfo.value)


def test_compatibility_accepts_an_object_name_or_a_spec_path(sdk, tmp_path):
    import json

    out = sdk.validate_asset_compatibility("probe")
    assert out["compatible"] is True and out["representation"] == "3DGS"
    spec = sdk.get_asset_spec("probe")
    path = tmp_path / "probe.spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert sdk.validate_asset_compatibility(str(path))["compatible"] is True


def test_material_geometry_checks_apply_to_the_whole_object_without_a_region(sdk):
    out = sdk.validate_material_geometry(object_id="probe")
    assert out["region"] is None and out["count"] > 0


def test_representation_conversion_reads_an_object_name_as_the_object(sdk):
    out = sdk.convert_gaussian_representation("probe")
    assert out["object"] == "probe" and out["representation"] == "2DGS"


def test_brdf_components_report_the_frames_stats(sdk):
    out = sdk.render_brdf_components()
    assert {"diffuse", "specular", "full", "stats"} <= set(out)
    assert "coverage" in out["stats"]


def test_uncertainty_before_a_pass_is_an_answer_not_an_error(sdk):
    out = sdk.get_material_uncertainty(object_id="probe")
    assert out["available"] is False and out["mean_confidence"] is None
    assert "estimate_material_confidence" in out["message"]


def test_bounds_selection_does_not_mistake_add_for_center(sdk):
    out = sdk.select_gaussians_by_bounds(min_corner=(-2.0, -2.0, -2.0), max_corner=(2.0, 2.0, 2.0))
    assert out["selected"] == out["total"]
    out = sdk.select_gaussians_by_bounds(center=(0.0, 0.0, 0.0), radius=1.0)
    assert 0 < out["selected"] <= out["total"]


def test_a_direct_destructive_call_stands_on_its_token(tmp_path):
    """The public method is a supported path: the granted token runs it, once."""
    sdk, _ = _sdk_destructive(tmp_path)
    _approve_destructive(sdk)
    assert sdk.repair_gaussians(object_id="asset")["remaining"] > 0
    with pytest.raises(ValidationError) as excinfo:
        sdk.repair_gaussians(object_id="asset")
    assert excinfo.value.code == "approval_required"


def test_a_nested_edit_under_an_approval_is_the_edit_it_was_granted(tmp_path):
    """A granted call's nested edits inherit its approval; nothing else does."""
    from gsblender.core.gaussian import GaussianObject

    rng = np.random.default_rng(1)
    n = 300
    pos = rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32)
    other = GaussianObject("other", position=pos + 2.0, rotation=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
                           scale=np.full((n, 3), 0.01, np.float32), opacity=np.full(n, 0.9, np.float32),
                           sh_dc=np.zeros((n, 3), np.float32), sh_rest=np.zeros((n, 45), np.float32))
    sdk, _ = _sdk_destructive(tmp_path)
    sdk.session.objects["other"] = other
    sdk.session.selection.masks["other"] = np.ones(n, dtype=bool)
    _approve_destructive(sdk)
    safety = sdk.session.safety
    # the estimators a reconstruction runs are nested edits of the granted call:
    # their refusal finds the approval that call stands on
    safety.running_approved.append("repair_gaussians")
    try:
        safety.refuse_without_approval("repair_gaussians", {"object_id": "asset"}, "asset")
    finally:
        safety.running_approved.pop()
    # the granted call's own guard still spends the token exactly once
    assert sdk.repair_gaussians(object_id="asset")["remaining"] > 0
    with pytest.raises(ValidationError) as excinfo:
        sdk.repair_gaussians(object_id="asset")
    assert excinfo.value.code == "approval_required"


def _sdk_destructive(tmp_path):
    from gsblender.core.gaussian import GaussianObject

    rng = np.random.default_rng(0)
    n = 400
    pos = rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32)
    g = GaussianObject("asset", position=pos, rotation=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
                       scale=np.full((n, 3), 0.01, np.float32), opacity=np.full(n, 0.9, np.float32),
                       sh_dc=np.zeros((n, 3), np.float32), sh_rest=np.zeros((n, 45), np.float32))
    sdk = GSBlender(workdir=str(tmp_path / "runs"))
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    sdk.session.selection.masks[g.name] = np.ones(n, dtype=bool)
    return sdk, g


def _approve_destructive(sdk):
    return sdk.request_action_approval("repair_gaussians", {"object_id": "asset"}, approve=True)


def test_pixel_bbox_space_is_fixed_before_the_box_is_read(sdk):
    """``bbox_space="pixel"`` is the camera branch in the call, not only in the
    description the result prints."""
    cam = sdk.session.views.get_camera(None)
    box = [0, 0, cam.width - 1, cam.height - 1]
    out = sdk.ground_multimodal_query(bbox=box, bbox_space="pixel", object_id="probe", name="mm")
    assert out["gaussians"] > 0


def test_region_listing_and_keyword_targets(sdk):
    """The wrappers the catalogue prints are callable the way the catalogue
    prints them, and a plan can ask which regions exist."""
    sdk.create_region("all", indices=list(range(0, 3000)), object_id="probe")
    sdk.create_region("tip", indices=list(range(3000, 3600)), object_id="probe")
    listed = sdk.list_regions("probe")
    assert listed["object"] == "probe"
    assert {(r["name"], r["count"]) for r in listed["regions"]} == {("all", 3000), ("tip", 600)}
    assert sdk.list_regions()["objects"]["probe"][0]["name"] in ("all", "tip")
    assert sdk.convert_gaussian_representation(representation="2DGS", object_id="probe")["representation"] == "2DGS"
    empty = sdk.create_region("nothing", indices=[], object_id="probe")
    assert empty["count"] == 0
    check = sdk.validate_material_geometry("nothing", object_id="probe")
    assert check["ok"] is False and "no gaussians" in check["checks"]["size"]["message"]
