"""The conventions an agent needs are part of the API, not folklore.

Each agent experiment re-derived the camera basis, the image row order and
which renderer obeys the lighting state, once getting one of them wrong.
"""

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
