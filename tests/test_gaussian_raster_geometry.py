"""Geometry of the software gaussian rasterizer.

The renderer used to collapse every projected covariance to the 0.3 px
low-pass and then replace it with an isotropic surfel, so the delivered image
read as a point cloud.  These tests pin the two things that make it a gaussian
ellipsoid: pixel-space covariance and front-to-back occlusion.
"""

from __future__ import annotations

import numpy as np
import pytest

from gsblender.core.gaussian import GaussianObject
from gsblender.perception.camera import Camera
from gsblender.perception.gaussian_raster import (
    compute_screen_geometry,
    project_points,
    rasterize,
)


def _gaussian(scale, position=(0.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 0.0), opacity=0.95):
    n = 1
    return GaussianObject(
        "one", representation="3DGS",
        position=np.asarray([position], np.float32),
        rotation=np.asarray([rotation], np.float32),
        scale=np.asarray([scale], np.float32),
        opacity=np.asarray([opacity], np.float32),
        sh_dc=np.zeros((n, 3), np.float32),
        albedo=np.zeros((n, 3), np.float32),
        roughness=np.full(n, 0.5, np.float32),
        metallic=np.zeros(n, np.float32),
    )


def _camera(width=256, height=256):
    return Camera(name="c", position=[0.0, 0.0, 3.0], target=[0.0, 0.0, 0.0],
                  up=[0.0, 1.0, 0.0], width=width, height=height, fov_x_deg=45.0)


def _alpha_bbox(ch):
    ys, xs = np.nonzero(np.asarray(ch.alpha) > 0.05)
    assert xs.size and ys.size
    return int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def test_screen_variance_is_in_pixels():
    """cov2 is NDC²; its pixel scale is (width/2, height/2)."""
    g = _gaussian((0.4, 0.1, 0.05))
    cam = _camera()
    geo = compute_screen_geometry(g, cam.viewmatrix, cam.projection, cam.width, cam.height)
    fx = cam.projection[0, 0]
    depth = 3.0
    expected_sigma_x = fx / depth * 0.4 * (cam.width / 2.0)
    expected_sigma_y = fx / depth * 0.1 * (cam.height / 2.0)
    assert np.isclose(np.sqrt(geo["var_x"][0]), expected_sigma_x, rtol=0.01)
    assert np.isclose(np.sqrt(geo["var_y"][0]), expected_sigma_y, rtol=0.01)
    # the +0.3 px² low-pass is negligible for a real-sized splat
    assert np.sqrt(geo["var_x"][0]) > 10.0 * np.sqrt(0.3)


def test_covariance_keeps_anisotropy_and_resolution_scaling():
    g = _gaussian((0.3, 0.075, 0.03))
    cam = _camera()
    small = rasterize(g, cam.viewmatrix, cam.projection, 128, 128, colors=np.ones((1, 3)))
    large = rasterize(g, cam.viewmatrix, cam.projection, 256, 256, colors=np.ones((1, 3)))
    sw, sh = _alpha_bbox(small)
    lw, lh = _alpha_bbox(large)
    assert sw > sh * 2.5, (sw, sh)
    assert 1.7 < lw / sw < 2.3, (lw, sw)


def test_world_plus_x_lands_right_of_centre():
    g = _gaussian((0.2, 0.2, 0.2), position=(0.5, 0.0, 0.0))
    cam = _camera()
    geo = compute_screen_geometry(g, cam.viewmatrix, cam.projection, 256, 256)
    assert geo["mean"][0, 0] > 128.0
    u, _, _ = project_points(np.array([[0.5, 0.0, 0.0]]), cam.viewmatrix,
                             cam.projection, 256, 256)
    assert u[0] > 128.0
    ch = rasterize(g, cam.viewmatrix, cam.projection, 256, 256, colors=np.ones((1, 3)))
    ys, xs = np.nonzero(np.asarray(ch.alpha) > 0.05)
    assert float(xs.mean()) > 128.0


def test_front_to_back_compositing_occludes_the_far_splat():
    # camera at +Z: z=0 is nearer than z=-1
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]], np.float32)
    g = GaussianObject(
        "layers", position=positions,
        rotation=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)).astype(np.float32),
        scale=np.full((2, 3), 0.2, np.float32),
        opacity=np.ones(2, np.float32), sh_dc=np.zeros((2, 3), np.float32),
        albedo=np.zeros((2, 3), np.float32),
    )
    cam = _camera()
    colours = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])  # near green, far red
    over = rasterize(g, cam.viewmatrix, cam.projection, 256, 256, colors=colours)
    additive = rasterize(g, cam.viewmatrix, cam.projection, 256, 256, colors=colours,
                         composite="additive")
    assert over.color[128, 128, 1] > 0.9
    assert over.color[128, 128, 0] < 0.05
    assert over.alpha[128, 128] > 0.99
    # the historical accumulator mixed both layers into yellow
    assert additive.color[128, 128, 0] > 0.4


def test_covariance_cache_notices_an_axis_permutation():
    g = _gaussian((0.4, 0.1, 0.05))
    before = g.covariance_cached().copy()
    g.scale = np.array([[0.1, 0.4, 0.05]], np.float32)
    after = g.covariance_cached()
    assert not np.allclose(before, after)


def test_edge_on_2dgs_disk_keeps_a_pixel_of_thickness():
    # a 90-degree X rotation turns the thin local Z axis into screen Y
    q = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0], np.float32)
    g = _gaussian((0.3, 0.1, 1e-6), rotation=q)
    g.representation = "2DGS"
    cam = _camera()
    ch = rasterize(g, cam.viewmatrix, cam.projection, 256, 256, colors=np.ones((1, 3)))
    width, height = _alpha_bbox(ch)
    assert width > height * 2.0
    assert height >= 1


@pytest.mark.parametrize("composite", ["over", "additive"])
def test_unknown_composite_is_refused(composite):
    g = _gaussian((0.1, 0.1, 0.1))
    cam = _camera(64, 64)
    with pytest.raises(ValueError):
        rasterize(g, cam.viewmatrix, cam.projection, 64, 64,
                  composite=composite + "-nope")
