"""The figure generator's camera contract, pinned down by tests.

Every flip of the asset figures traced back to an assumption about which way is
"up". The toolkit says:

* ``Camera.viewmatrix`` places the screen-up direction at ``-R[1]`` (``look_at``
  builds ``right = fwd x up``, so the ``up`` you pass is effectively negated);
* ``project_points`` expects a projection matrix whose ``[0, 0]`` is a *pixel*
  scale (the rasteriser's own), and image row ``v`` grows downwards.

So a figure is upright when the world direction that "should point up for a
viewer" is *negated* in ``Camera.up``. For these reconstructions that direction
is world +Z (the opening of every asset in ``data/`` sits at z-min); the figure
generator therefore passes ``UP = (0, 0, -1)``.

    python -m pytest tests/test_figure_up_axis.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "blender"))

from gsblender.core.gaussian import GaussianObject  # noqa: E402
from gsblender.perception.camera import Camera  # noqa: E402
from gsblender.perception.gaussian_raster import project_points  # noqa: E402


def screen_up(cam: Camera) -> np.ndarray:
    """The world vector that appears pointing up the page."""
    return -np.asarray(cam.viewmatrix[:3, :3][1], dtype=float)


def page_rows(cam: Camera, world_points: np.ndarray) -> np.ndarray:
    _, v, _ = project_points(world_points, cam.viewmatrix, cam.projection, cam.width, cam.height)
    return np.asarray(v, dtype=float)


def camera(up, azimuth=-60.0, elevation=12.0) -> Camera:
    cam = Camera(name="t", width=320, height=320, fov_x_deg=42)
    return cam.place_spherical(azimuth, elevation, 4.0, pivot=[0.0, 0.0, 0.0], up=up)


@pytest.mark.parametrize("elevation", [0.0, 12.0, -12.0, 40.0])
def test_camera_up_is_negated_and_that_is_the_screen_up(elevation):
    cam = camera((0.0, 0.0, -1.0), elevation=elevation)
    assert screen_up(cam)[2] > 0.5, "the figure generator's UP must appear pointing up"


def test_world_plus_z_lands_higher_on_the_page_with_the_generator_up():
    cam = camera((0.0, 0.0, -1.0))
    rows = page_rows(cam, np.array([[0.0, 0.0, -0.3], [0.0, 0.0, 0.3]]))
    # smaller row = higher on the page: world +Z (the opening side) is the top
    assert rows[1] < rows[0]


def test_world_plus_z_is_lowest_with_the_opposite_up():
    cam = camera((0.0, 0.0, 1.0))
    rows = page_rows(cam, np.array([[0.0, 0.0, -0.3], [0.0, 0.0, 0.3]]))
    assert rows[1] > rows[0], "this is the convention that turned the figures over"


def test_project_points_accepts_both_projection_conventions():
    """A full perspective matrix and a bare Camera.projection must agree.

    Two tool scripts built the projection one way and the camera exposed it the
    other way; the mirroring came from exactly that. ``project_points`` now
    normalises both, so the result is one answer.
    """
    cam = camera((0.0, 0.0, -1.0))
    pts = np.array([[0.2, 0.0, 0.1], [-0.1, 0.2, -0.2], [0.0, -0.2, 0.0]])
    # a near-scaled matrix (near = 0.05) is what a hand-built tool may pass
    scaled = np.array(cam.projection) * 0.05
    u1, v1, _ = project_points(pts, cam.viewmatrix, cam.projection, cam.width, cam.height)
    u2, v2, _ = project_points(pts, cam.viewmatrix, scaled, cam.width, cam.height)
    assert np.allclose(u1, u2) and np.allclose(v1, v2)


#: Eight of the ten reconstructions have their opening at z-min — the kettle,
#: teapot_purple, teapot_yellow, the figurine, the birdhouse, the decoration, the
#: duck and the fairy. Two were built the other way up. The pistol is a genuine
#: exception: its broad end is the grip, so z-max *is* its top. ``TeaPot ..._TU``
#: is an export artefact, not a shape fact — its z axis was flipped upstream.
KNOWN_INVERTED = ["Pistol_B0B79QPQCB_ElectricGoldSplat", "TeaPot_B0BVCTDQP4_PinkRoses_TU"]


def wide_end(pts: np.ndarray, axis: int = 2) -> str:
    lo, hi = np.percentile(pts[:, axis], [2, 98])
    span = max(hi - lo, 1e-9)
    low = pts[(pts[:, axis] - lo) <= 0.10 * span]
    high = pts[(hi - pts[:, axis]) <= 0.10 * span]
    w_low = np.ptp(low[:, 0]) + np.ptp(low[:, 1])
    w_high = np.ptp(high[:, 0]) + np.ptp(high[:, 1])
    return "low" if w_low > w_high else "high"


def test_reconstructions_keep_the_opening_at_z_min():
    """The asset-axis contract the generator's UP depends on.

    One asset built the other way up is fine; ten disagreeing is not. If a
    reconstruction ever lands in the second group the generator has to know, so
    this test names it rather than letting the figures flip silently.
    """
    derived = ROOT / "data" / "derived"
    files = sorted(derived.glob("*_gaussians.npz"))
    if not files:
        pytest.skip("no reconstructions exported under data/derived")
    inverted = []
    for path in files:
        pts = np.asarray(np.load(path)["position"], dtype=float)
        if wide_end(pts) != "low":
            inverted.append(path.stem.replace("_gaussians", ""))
    assert inverted in ([], KNOWN_INVERTED), (
        "the up-axis convention changed: assets with the wide end at z-max: "
        f"{inverted}"
    )
