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
W = 512


def _footprint(sdk, level=0.35):
    """The object's pixel box in its active camera."""
    from gsblender.perception.gaussian_raster import rasterize

    cam = sdk.session.views.get_camera(None)
    g = sdk.session.get()
    a = np.asarray(rasterize(g, cam.viewmatrix, cam.projection, cam.width, cam.height).alpha)
    ys, xs = np.nonzero(a > level)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def test_bounds_selection_does_not_mistake_add_for_center(sdk):
    out = sdk.select_gaussians_by_bounds(min_corner=(-0.5, -0.5, -0.5), max_corner=(0.5, 0.5, 0.5))
    assert out["selected"] == out["total"]  # add=False: a centre-less call took everything instead
    out = sdk.select_gaussians_by_bounds(center=(0.0, 0.0, 0.0), radius=1.0)
    assert 0 < out["selected"] <= out["total"]


def test_visible_selection_takes_the_front_surface(sdk):
    """GS-08: the far half paints pixels in its footprint, but every one of
    them is covered by a splat nearer the camera, so it is not seen."""
    out = sdk.select_visible_gaussians(object_id="probe")
    g = sdk.session.get("probe")
    cam = sdk.session.views.get_camera(None)
    axis = np.asarray(cam.position, float) - np.asarray(cam.target, float)
    near = g.position @ (axis / np.linalg.norm(axis)) > 0.5
    mask = sdk.session.selection.mask("probe")
    assert out["ratio"] < 0.7
    assert mask[near].mean() > 5 * mask[~near].mean()
    wide = sdk.select_visible_gaussians(object_id="probe", occluded=True)
    assert wide["ratio"] > out["ratio"]


def test_bbox_space_is_validated_and_pixel_boxes_use_pixels(sdk):
    from gsblender.core.results import GSBlenderError

    with pytest.raises(GSBlenderError) as excinfo:
        sdk.ground_bbox_to_region([0, 0, 10, 10], space="pixel", object_id="probe")
    assert excinfo.value.code == "bad_argument"
    box = _footprint(sdk)
    pixel = sdk.ground_bbox_to_region(box, space="camera", object_id="probe", name="box")
    assert pixel["gaussians"] > 0
    multi = sdk.ground_multimodal_query(bbox=box, bbox_space="pixel", object_id="probe", name="mm")
    assert multi["gaussians"] > 0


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


def test_a_direct_destructive_call_stands_on_its_token(tmp_path):
    """The public method is a supported path: the granted token runs it, once."""
    sdk, _ = _sdk_destructive(tmp_path)
    _approve_destructive(sdk)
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
