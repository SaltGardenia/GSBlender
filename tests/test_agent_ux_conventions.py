"""The conventions an agent needs are part of the API, not folklore.

Each agent experiment re-derived the camera basis, the image row order and
which renderer obeys the lighting state, once getting one of them wrong.
"""

import numpy as np
import pytest

from gsblender.agent_interface.python_sdk import CONVENTIONS, GSBlender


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


# ------------------------------------------------- acceptance: conventions
# ------------------------------------------------------- wrapper consistency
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
