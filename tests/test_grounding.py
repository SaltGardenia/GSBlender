"""Plan 2 #6 — multimodal spatial grounding (MG-01 .. MG-08)."""

from __future__ import annotations

import numpy as np


def _scene(sdk):
    g = sdk.session.get()
    sdk.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
    # a metallic, smooth handle and a matte shell
    sdk.create_region("handle", indices=list(range(6000, 7500)))
    sdk.set_material(region_id="handle", metallic=0.95, roughness=0.1)
    return g


def test_text_resolves_a_known_region(sdk):
    _scene(sdk)
    out = sdk.ground_text_to_region("handle", create_region=False)
    assert out["method"] == "alias"
    assert out["resolved_region"] == "handle"
    assert out["gaussians"] == 1500


def test_text_resolves_a_property(sdk):
    _scene(sdk)
    out = sdk.ground_text_to_region("the shiny metallic part")
    assert out["method"] == "property"
    assert out["gaussians"] > 0
    g = sdk.session.get()
    rows = np.asarray(out["sample"])
    assert g.metallic[rows].mean() > 0.5


def test_text_and_alias_point_to_the_same_region(sdk):
    _scene(sdk)
    sdk.register_region_alias("handle", "the gold handle")
    first = sdk.ground_text_to_region("handle", create_region=False)
    second = sdk.ground_text_to_region("the gold handle", create_region=False)
    assert first["resolved_region"] == second["resolved_region"] == "handle"


def test_text_without_any_match_says_so(sdk):
    _scene(sdk)
    try:
        sdk.ground_text_to_region("a bicycle bell")
    except Exception as exc:
        assert "cannot ground" in str(exc)
    else:  # property words may legitimately match; the message must then be useful
        raise AssertionError("expected an unresolvable error")


def test_point_grounding_grows_over_the_surface(sdk):
    g = _scene(sdk)
    handle_point = g.position[6200].tolist()
    out = sdk.ground_point_to_gaussian(handle_point, radius=0.08)
    assert out["method"] == "surface_grown"
    rows = np.asarray(out["sample"])
    # the patch stays on the handle half of the scene
    assert rows.min() >= 5900


def test_pixel_and_camera_box_agree(sdk):
    g = _scene(sdk)
    cam = sdk.session.views.get_camera()
    cam.width = cam.height = 128
    out = sdk.ground_pixel_to_gaussian(64, 64, camera_id=cam.name)
    assert out["gaussians"] >= 1
    box = sdk.ground_bbox_to_region([0, 0, 127, 127], space="camera", camera_id=cam.name)
    assert box["gaussians"] >= out["gaussians"]
    assert 0 < box["ratio"] < 1


def test_world_box_grounding(sdk):
    g = _scene(sdk)
    lo = g.position[6100] - 0.1
    hi = g.position[6100] + 0.1
    out = sdk.ground_bbox_to_region(np.concatenate([lo, hi]).tolist(), space="world")
    assert out["gaussians"] >= 1
    rows = np.asarray(out["sample"])
    assert np.all(g.position[rows] >= lo.astype(np.float32)) and np.all(g.position[rows] <= hi.astype(np.float32))


def test_multimodal_intersection(sdk):
    _scene(sdk)
    out = sdk.ground_multimodal_query(text="handle", region_id="handle", combine="intersect")
    assert out["gaussians"] == 1500
    union = sdk.ground_multimodal_query(text="handle", region_id="handle", combine="union")
    assert union["gaussians"] == 1500
    diff = sdk.ground_multimodal_query(text="handle", point=sdk.session.get().position[6200].tolist(),
                                       combine="difference")
    assert diff["gaussians"] < 1500


def test_ambiguous_region_resolution(sdk):
    _scene(sdk)
    sdk.create_region("handle_2", indices=list(range(7000, 7100)))
    out = sdk.resolve_ambiguous_region("handle")
    assert out["best"] == "handle"
    assert out["ambiguous"] is True
    assert out["resolution"] == "ask"
    unique = sdk.resolve_ambiguous_region("handle_2")
    assert unique["resolution"] == "unique"
    missing = sdk.resolve_ambiguous_region("nothing_like_this")
    assert missing["best"] is None
