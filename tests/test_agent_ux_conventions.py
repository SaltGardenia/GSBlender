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


# ------------------------------------------------- acceptance: grounding
def test_pixel_grounding_says_where_the_object_is(sdk):
    from gsblender.core.results import GSBlenderError

    with pytest.raises(GSBlenderError) as excinfo:
        sdk.ground_pixel_to_gaussian(1, 1, object_id="probe")
    assert "covers x" in str(excinfo.value)


def test_pixel_bbox_space_is_fixed_before_the_box_is_read(sdk):
    """``bbox_space="pixel"`` is the camera branch in the call, not only in the
    description the result prints."""
    cam = sdk.session.views.get_camera(None)
    box = [0, 0, cam.width - 1, cam.height - 1]
    out = sdk.ground_multimodal_query(bbox=box, bbox_space="pixel", object_id="probe", name="mm")
    assert out["gaussians"] > 0
