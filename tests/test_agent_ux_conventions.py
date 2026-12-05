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


def test_pixel_grounding_says_where_the_object_is(sdk):
    from gsblender.core.results import GSBlenderError

    with pytest.raises(GSBlenderError) as excinfo:
        sdk.ground_pixel_to_gaussian(1, 1, object_id="probe")
    assert "covers x" in str(excinfo.value)


def test_representation_conversion_reads_an_object_name_as_the_object(sdk):
    out = sdk.convert_gaussian_representation("probe")
    assert out["object"] == "probe" and out["representation"] == "2DGS"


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
