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


# ------------------------------------------------- acceptance: conventions
def _footprint(sdk, level=0.35):
    """The object's pixel box in its active camera."""
    from gsblender.perception.gaussian_raster import rasterize

    cam = sdk.session.views.get_camera(None)
    g = sdk.session.get()
    a = np.asarray(rasterize(g, cam.viewmatrix, cam.projection, cam.width, cam.height).alpha)
    ys, xs = np.nonzero(a > level)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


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
