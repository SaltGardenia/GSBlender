"""The asset convention every figure relies on, checked from data.

The figures are produced from two kinds of input: renders the tools make as you
run them (their own camera), and scripts in ``tools/blender`` that frame the
asset themselves. The second kind must agree on one fact: which way is up.

For these reconstructions the opening sits at z-min (the body narrows towards
a foot at z-max), so a viewer expects world +Z to point up the page. That has
been re-derived too often by eye; this pins it to the data.

    python -m pytest tests/test_figure_up_axis.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gsblender.core.gaussian import GaussianObject  # noqa: E402
from gsblender.core.mathutils import perspective  # noqa: E402
from gsblender.perception.camera import Camera  # noqa: E402
from gsblender.perception.gaussian_raster import project_points  # noqa: E402


def derived(name: str):
    path = ROOT / "data" / "derived" / f"{name}_gaussians.npz"
    if not path.exists():
        pytest.skip(f"no reconstruction at {path}")
    return path


def camera(up, elevation=12.0, azimuth=-60.0) -> Camera:
    cam = Camera(name="t", width=320, height=320, fov_x_deg=42)
    return cam.place_spherical(azimuth, elevation, 4.0, pivot=[0.0, 0.0, 0.0], up=up)


def rows(cam: Camera, points: np.ndarray) -> np.ndarray:
    _, v, _ = project_points(points, cam.viewmatrix, perspective(cam.fov_x_deg, cam.width, cam.height),
                             cam.width, cam.height)
    return np.asarray(v, dtype=float)


@pytest.mark.parametrize("elevation", [-20.0, -12.0, 0.0, 12.0, 20.0])
def test_the_generator_up_puts_world_plus_z_at_the_top(elevation):
    """UP = (0, 0, -1); a point above the centre must land higher on the page."""
    cam = camera((0.0, 0.0, -1.0), elevation=elevation)
    high, low = rows(cam, np.array([[0.0, 0.0, 0.3], [0.0, 0.0, -0.3]]))
    assert high < low, "world +Z must be the screen-up direction for these figures"


def test_the_opposite_up_is_the_flip_that_kept_happening():
    cam = camera((0.0, 0.0, 1.0))
    high, low = rows(cam, np.array([[0.0, 0.0, 0.3], [0.0, 0.0, -0.3]]))
    assert high > low


def test_project_points_reads_both_projection_conventions_the_same():
    """A full perspective matrix and a bare Camera.projection must agree.

    Two tool scripts built the projection differently and got mirrored pictures;
    ``project_points`` now normalises either input.
    """
    cam = camera((0.0, 0.0, -1.0))
    pts = np.array([[0.2, 0.0, 0.1], [-0.1, 0.2, -0.2], [0.0, -0.2, 0.0]])
    u1, v1, _ = project_points(pts, cam.viewmatrix, cam.projection, cam.width, cam.height)
    u2, v2, _ = project_points(pts, cam.viewmatrix, np.array(cam.projection) * 0.05, cam.width, cam.height)
    assert np.allclose(u1, u2) and np.allclose(v1, v2)


def _end_widths(pts: np.ndarray, axis: int = 2) -> tuple[float, float]:
    lo, hi = np.percentile(pts[:, axis], [2, 98])
    span = max(hi - lo, 1e-9)
    low = pts[(pts[:, axis] - lo) <= 0.10 * span]
    high = pts[(hi - pts[:, axis]) <= 0.10 * span]
    w_low = np.ptp(low[:, 0]) + np.ptp(low[:, 1])
    w_high = np.ptp(high[:, 0]) + np.ptp(high[:, 1])
    return float(w_low), float(w_high)


#: Reconstructions whose wide end is at z-max. The pistol is a genuine shape
#: fact (its broad end is the grip); ``TeaPot ..._TU`` is an export artefact —
#: the z axis was flipped upstream. Eight of the ten open at z-min.
WIDE_END_AT_Z_MAX = ["Pistol_B0B79QPQCB_ElectricGoldSplat", "TeaPot_B0BVCTDQP4_PinkRoses_TU"]


def test_reconstructions_keep_the_opening_at_z_min():
    """The asset-axis contract the scripted figures depend on.

    If a reconstruction ever lands in the inverted group the figures would flip
    silently; this test names it instead.
    """
    files = sorted((ROOT / "data" / "derived").glob("*_gaussians.npz"))
    if not files:
        pytest.skip("no reconstructions exported under data/derived")
    inverted = []
    for path in files:
        pts = np.asarray(np.load(path)["position"], dtype=float)
        w_low, w_high = _end_widths(pts)
        if w_high > w_low:
            inverted.append(path.stem.replace("_gaussians", ""))
    assert inverted in ([], WIDE_END_AT_Z_MAX), (
        "the up-axis convention changed: assets with the wide end at z-max: "
        f"{inverted}"
    )


def test_kettle_reads_like_a_kettle_in_the_toolkit_camera():
    """A lid and a handle on top: the kettle's z-max end is a small cap, not a rim.

    This is the fact the rotating-a-picture fixes were about; it is checked so a
    future flip can be judged against the data instead of against a memory.
    """
    path = derived("kettle")
    table = np.load(path)
    pts = np.asarray(table["position"], dtype=float)
    g = GaussianObject.from_table(table, name="kettle")
    cam = camera((0.0, 0.0, -1.0))
    cam.frame_bounds(g.bounds())
    span = np.ptp(pts[:, 2])
    lid = pts[pts[:, 2] >= pts[:, 2].max() - 0.10 * span]
    ring = pts[pts[:, 2] <= pts[:, 2].min() + 0.10 * span]
    assert np.ptp(lid[:, 0]) < np.ptp(ring[:, 0]), "the lid end is narrower than the rim"
    assert rows(cam, lid).mean() < rows(cam, ring).mean(), "the lid is drawn above the rim"
