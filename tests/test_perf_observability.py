"""M5: the evaluate/render loop is fast enough to sit in an agent turn, and it
says how fast it was.

Three findings drove these tests.

``knn`` took 1.5 s on a 5040-point chair.  The automatic cell size was derived
from ``_reach_for``, which measured the k-th neighbour *inside a 192-point
sample* and never corrected for the sample being ``n/m`` times sparser, so the
figure came out 7x too large (0.246 against a true 0.034).  Every downstream
buffer was sized from it, and an oversized cell meant the nearest-neighbour
proof never held in the own-cell pass, sending 98% of queries into the 9x9x9
cube.  Nothing about the *answer* was ever wrong -- the exact comparisons below
pin that down, because the whole point of the fix is to make it fast without
making it approximate.

``render_*`` returned only file paths, so a caller wanting a pixel had to
decode an EXR itself; and ``Observation.describe()`` put a float64 ndarray in
``camera_pose.viewmatrix``, so any tool result embedding a render failed
``json.dumps``.  ``evaluate_material_consistency`` rebuilt a k-NN graph over
every gaussian on every call with no way to ask for less, and reported no
timings.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from gsblender.core.pointcloud import _knn_exact, _reach_for, knn


def test_reach_matches_the_real_knn_radius(sdk):
    """The reach must land near the k-th neighbour distance of the full cloud,
    not the sparse sample's."""
    g = sdk.get_object() if hasattr(sdk, "get_object") else next(iter(sdk.session.objects.values()))
    p = np.asarray(g.position, np.float64)
    _, d = knn(p, p, 7, exclude_self=False)
    true_kth = float(np.median(d[:, 6]))
    reach = _reach_for(p, 7)
    # the estimate is a p90 over a sample, so it runs above the median -- but a
    # factor of 2.4 is the anisotropy margin, not the 7x sampling artefact
    assert true_kth * 0.5 < reach < true_kth * 4.0, (reach, true_kth)


def test_knn_still_returns_the_exact_neighbours(sdk):
    """The speed-up must not change a single distance."""
    g = next(iter(sdk.session.objects.values()))
    p = np.asarray(g.position, np.float64)
    q = p[::13]
    auto_idx, auto_d = knn(p, q, 7, exclude_self=False)
    ref_idx, ref_d = _knn_exact(p, q, 7, False)
    assert np.allclose(np.sort(auto_d, 1), np.sort(ref_d, 1), atol=1e-12)
    # and every distance it reported was proved, not guessed
    assert int((auto_idx[:, 1:] < 0).sum()) == 0


def test_knn_is_fast_on_a_surface_cloud(sdk):
    """The 1.5 s case: a cloud that is a thin shell, where a cell sized for a
    volume is far too big for the neighbourhood that matters."""
    g = next(iter(sdk.session.objects.values()))
    p = np.asarray(g.position, np.float64)
    knn(p, p, 7, exclude_self=False)  # warm
    t = time.perf_counter()
    knn(p, p, 7, exclude_self=False)
    assert time.perf_counter() - t < 1.0


def test_material_consistency_samples_by_default_and_reports_timings(sdk):
    g = next(iter(sdk.session.objects.values()))
    out = sdk.evaluate_material_consistency(object_id=g.name)
    assert out["sampled"] is True
    assert out["sample_stride"] == 5
    assert out["n_points"] < out["n_points_total"]
    assert out["timings_ms"]["total"] >= 0.0
    full = sdk.evaluate_material_consistency(object_id=g.name, full=True)
    assert full["sampled"] is False and full["n_points"] == full["n_points_total"]
    # the estimate is in the same place as the whole-region answer
    assert abs(out["mean_gradient"] - full["mean_gradient"]) < 0.05


def test_render_can_return_pixels_or_a_file(sdk):
    g = next(iter(sdk.session.objects.values()))
    arr = sdk.render_rgb(object_id=g.name, format="array", resolution=64)
    assert arr["resolution"] == [64, 64]
    img = np.asarray(arr["image_array"])
    assert img.shape[:2] == (64, 64)
    assert img.ndim == 3 and img.shape[2] == 3
    png = sdk.render_rgb(object_id=g.name, format="png", resolution=64)
    assert png["image_path"].endswith(".png")
    assert png["image_array"] is None
    from pathlib import Path

    assert Path(png["image_path"]).exists()


def test_render_results_survive_json(sdk):
    """A render embedded in a tool result must not break json.dumps."""
    g = next(iter(sdk.session.objects.values()))
    for fmt in (None, "array", "png"):
        out = sdk.render_rgb(object_id=g.name, format=fmt, resolution=32)
        json.dumps(out)  # raises TypeError on the old ndarray viewmatrix
    assert "lighting" in out


def test_render_orbit_is_one_call_for_many_frames(sdk):
    g = next(iter(sdk.session.objects.values()))
    out = sdk.render_orbit(object_id=g.name, views=4, resolution=48, format="array")
    assert out["views"] == 4
    assert len(out["frames"]) == 4
    assert [round(f["azimuth_deg"]) for f in out["frames"]] == [0, 90, 180, 270]
    assert all(f["resolution"] == [48, 48] for f in out["frames"])
    json.dumps(out)


def test_render_format_is_validated(sdk):
    from gsblender.core.results import GSBlenderError

    g = next(iter(sdk.session.objects.values()))
    with pytest.raises(GSBlenderError) as err:
        sdk.render_rgb(object_id=g.name, format="tiff")
    assert err.value.code == "bad_option"


def test_render_orbit_is_in_the_catalogue_and_dispatchable(sdk):
    from gsblender.agent_interface.python_sdk import TOOL_SPECS

    assert "render_orbit" in TOOL_SPECS
    g = next(iter(sdk.session.objects.values()))
    out = sdk.execute_action("render_orbit", {"object_id": g.name, "views": 2,
                                              "resolution": 32, "format": "array"})
    assert out.success
    assert out.result["views"] == 2
    # the whole tool result round-trips as JSON, not just the render payload
    out.to_json()
