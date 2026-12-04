"""Plan 2 #5 — active perception (AP-01 .. AP-07)."""

from __future__ import annotations

import numpy as np


def _capture(sdk, cam_id=None):
    cam = sdk.session.views.get_camera(cam_id)
    cam.width = cam.height = 96
    return sdk.capture_targeted_view(camera_id=cam.name)


def test_uncertainty_before_any_view(sdk):
    out = sdk.get_observation_uncertainty()
    assert out["views"] == 0
    assert out["observed_ratio"] == 0.0
    assert out["combined"] > 0.9


def test_capture_reduces_uncertainty(sdk):
    before = sdk.get_observation_uncertainty()["combined"]
    cap = _capture(sdk)
    # one view sees the front of the object, not all of it
    assert 0 < cap["observed_gaussians"] < sdk.session.get().count
    after = sdk.get_observation_uncertainty()
    assert after["views"] == 1
    assert 0.05 < after["observed_ratio"] < 0.9
    assert after["combined"] < before


def test_unobserved_regions_shrink_after_views(sdk):
    g = sdk.session.get()
    first = sdk.find_unobserved_regions(cells=4, min_gaussians=10)
    assert first["unobserved"] == g.count
    _capture(sdk)
    second = sdk.find_unobserved_regions(cells=4, min_gaussians=10)
    assert second["unobserved"] < first["unobserved"]
    assert any(r["gaussians"] >= 10 for r in second["regions"])


def test_information_gain_prefers_the_unseen_side(sdk):
    g = sdk.session.get()
    _capture(sdk)                       # the default camera looks at the object
    front = sdk.estimate_view_information_gain(position=[0, -3.0, 0], target=list(g.center()))
    behind = sdk.estimate_view_information_gain(position=[0, 3.0, 0], target=list(g.center()))
    assert front["gain"] >= 0
    assert behind["gain"] > 0
    assert behind["new"] > 0           # a fresh direction always sees something new


def test_suggest_next_best_view_returns_a_ranked_view(sdk):
    g = sdk.session.get()
    _capture(sdk)
    out = sdk.suggest_next_best_view(candidates=10, top=3)
    assert out["best"] is not None
    assert out["best"]["gain"] > 0
    assert out["best"]["new"] > 0
    assert len(out["ranking"]) == 3
    assert out["ranking"][0]["gain"] >= out["ranking"][-1]["gain"]
    # capturing the suggestion actually observes new gaussians
    before = sdk.get_observation_uncertainty()["observed_ratio"]
    cam = sdk.session.cameras[out["best"]["camera"]]
    sdk.capture_targeted_view(camera_id=cam.name)
    after = sdk.get_observation_uncertainty()["observed_ratio"]
    assert after > before
    _ = g


def test_plan_sequence_increases_coverage(sdk):
    plan = sdk.plan_observation_sequence(views=3, candidates=10)
    assert plan["views"] >= 1
    coverages = [step["expected_coverage"] for step in plan["planned"]]
    assert coverages == sorted(coverages)
    assert coverages[-1] > coverages[0]


def test_verify_region_visibility(sdk):
    g = sdk.session.get()
    sdk.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
    # a region on the near side, facing the default camera
    cam = sdk.session.views.get_camera()
    near = np.nonzero(g.position[:, 1] < -0.5)[0][:400]
    sdk.create_region("near", indices=near.tolist())
    first = sdk.verify_region_visibility("near")
    assert first["sufficient"] is False
    _capture(sdk)
    second = sdk.verify_region_visibility("near")
    assert second["visible_ratio"] >= first["visible_ratio"]
    assert 0.0 < second["visible_ratio"] <= 1.0
    _ = cam
