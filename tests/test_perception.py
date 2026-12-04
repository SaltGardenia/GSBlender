"""Camera, rendering and Gaussian ID mapping (CO-*)."""

import numpy as np
import pytest

from gsblender.perception.camera import Camera


def test_camera_framing_keeps_object_visible(asset):
    cam = Camera(width=128, height=128, fov_x_deg=50)
    cam.frame_bounds(asset.bounds())
    vm, pm = cam.viewmatrix, cam.projection
    t = asset.position @ vm[:3, :3].T + vm[:3, 3]
    x = pm[0, 0] * t[:, 0] / -t[:, 2]
    y = pm[1, 1] * t[:, 1] / -t[:, 2]
    assert np.abs(y).max() <= 1.0
    assert np.abs(x).max() <= 1.0
    assert (t[:, 2] < 0).all()


def test_camera_controls(asset):
    cam = Camera(position=[0, -4, 0], target=[0, 0, 0])
    cam.orbit(90, 10)
    s = cam.spherical()
    assert abs(s["azimuth"] - 0.0) < 1.0 or abs(abs(s["azimuth"]) - 180) < 1.0
    d0 = cam.distance_to([0, 0, 0])
    cam.zoom(0.5)
    assert cam.distance_to([0, 0, 0]) == pytest.approx(d0 * 0.5, rel=1e-3)
    cam.set_fov(70)
    assert cam.fov_x_deg == 70
    cam.set_pose(position=[1, 1, 1], target=[0, 0, 0])
    assert np.allclose(cam.look_direction(), -np.ones(3) / np.sqrt(3), atol=1e-6)


def test_render_channels_aligned(sdk):
    out = sdk.render_rgb()
    obs = sdk.session.perception.render(sdk.session.views.get_camera(), None,
                                        channels=["rgb", "alpha", "depth", "normal", "albedo", "roughness",
                                                  "metallic", "gaussian_id", "visibility"], save=False)
    shapes = {k: v.shape for k, v in obs.maps.items()}
    for k in ("rgb", "alpha", "depth", "normal", "albedo"):
        assert shapes[k][:2] == (128, 128)
    assert shapes["gaussian_id"] == (128, 128)
    assert obs.maps["alpha"].max() > 0.5
    # depth is only defined where the object is visible
    assert obs.maps["depth"][obs.maps["gaussian_id"] >= 0].mean() > 0
    assert out["files"]["rgb"].endswith(".exr")


def test_gaussian_id_pixel_roundtrip(sdk):
    cam = sdk.session.views.get_camera()
    obs = sdk.session.perception.render(cam, None, channels=["gaussian_id"], save=False, collect_visibility=False)
    idm = obs.maps["gaussian_id"]
    ys, xs = np.nonzero(idm >= 0)
    assert len(xs) > 100
    i = len(xs) // 2
    hit = sdk.inspect_pixel(int(xs[i]), int(ys[i]))
    assert hit["gaussian_id"] == idm[ys[i], xs[i]]
    back = sdk.session.perception.pixels_of_gaussian([hit["gaussian_id"]], cam)
    assert back["pixel_count"] >= 1


def test_view_generation_and_coverage(sdk):
    r = sdk.generate_orbit_views(num_views=6)
    assert r["num_views"] == 6
    cov = sdk.get_view_coverage()
    assert 0.0 <= cov["coverage_ratio"] <= 1.0
    ad = sdk.adaptive_view_sampling(max_views=6, initial_views=3, target_coverage=0.99)
    assert ad["total_views"] >= 3
    vis = sdk.get_view_visibility()
    assert vis["views"] >= 1


def test_visibility_stats(sdk):
    sdk.render_rgb()
    v = sdk.get_gaussian_visibility()
    assert "visible_gaussians" in v


def test_polygon_and_brush_selection(sdk):
    poly = [[20, 20], [100, 20], [100, 100], [20, 100]]
    r = sdk.select_by_polygon(poly, point_mode="pixel")
    assert r["selected"] > 0
    b = sdk.select_by_brush((64, 64), 20, depth_tolerance=0.1)
    assert "selected" in b
