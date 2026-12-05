"""How does the toolkit itself place the camera, and is that 'up' our up?

This prints, for the conventions the figure generator has to follow:

1. ``frame_bounds`` / ``focus_object``: the default camera direction;
2. how ``place_spherical`` moves the eye when the elevation changes sign;
3. which way is screen-up for a given ``Camera.up`` (a world vector drawn on
   the page as an arrow from the object centre);
4. the measured end-width ratio of the kettle on each axis.

    python tools/blender/probe_camera_frame.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gsblender.core.gaussian import GaussianObject  # noqa: E402
from gsblender.perception.camera import Camera  # noqa: E402
from gsblender.perception.gaussian_raster import project_points  # noqa: E402


def screen_axis(cam: Camera, world_axis) -> tuple[float, float]:
    """Where a world axis points on the page: (dx, dy) in pixels, y down.

    Same computation as :func:`project_points`, written out here because that
    helper takes the projection's scale in screen pixels (its matrix is scaled by
    ``near``) and a probe should not depend on that detail.
    """
    from gsblender.core.mathutils import perspective

    centre = np.asarray(cam.target, dtype=float)
    a = centre
    b = centre + 0.05 * np.asarray(world_axis, dtype=float)
    focal = perspective(cam.fov_x_deg, cam.width, cam.height)[0, 0]
    vm = cam.viewmatrix

    def px(p):
        t = vm[:3, :3] @ p + vm[:3, 3]
        z = t[2] if abs(t[2]) > 1e-9 else -1e-9  # depth is -z (camera looks down -Z)
        xn, yn = focal * t[0] / z, focal * t[1] / z
        return (xn * 0.5 + 0.5) * cam.width, (0.5 - yn * 0.5) * cam.height

    ua, va = px(a)
    ub, vb = px(b)
    return float(ub - ua), float(vb - va)


def main() -> int:
    g = GaussianObject.from_table(np.load(ROOT / "data" / "derived" / "kettle_gaussians.npz"), name="kettle")
    lo, hi = np.asarray(g.bounds())
    centre = (lo + hi) / 2

    cam = Camera(name="probe", width=400, height=400, fov_x_deg=42)
    cam.frame_bounds(g.bounds())
    print("frame_bounds direction (eye - centre):", (np.asarray(cam.position) - centre).round(3))
    print("frame_bounds up:", cam.up)

    for up in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)):
        for elevation in (20.0, -20.0):
            c = Camera(name="p", width=400, height=400, fov_x_deg=42)
            c.place_spherical(0.0, elevation, 3.0, pivot=list(centre), up=up)
            dx, dy = screen_axis(c, up)
            eye = np.asarray(c.position) - centre
            print(
                f"up={up} elevation={elevation:+.0f}  eye={eye.round(2)}  "
                f"world up on page = ({dx:+.2f}, {dy:+.2f})  -> {'screen-up' if dy < 0 else 'screen-DOWN'}"
            )

    pts = np.asarray(g.position, dtype=float)
    for axis, label in enumerate("xyz"):
        q_lo, q_hi = np.percentile(pts[:, axis], [2, 98])
        span = max(q_hi - q_lo, 1e-9)
        low = pts[(pts[:, axis] - q_lo) <= 0.10 * span]
        high = pts[(q_hi - pts[:, axis]) <= 0.10 * span]
        other = [i for i in (0, 1, 2) if i != axis]
        wl = np.ptp(low[:, other[0]]) + np.ptp(low[:, other[1]])
        wh = np.ptp(high[:, other[0]]) + np.ptp(high[:, other[1]])
        print(f"kettle {label}: end band widths  low={wl:.3f}  high={wh:.3f}  ('{label}-' is the wide end)" if wl > wh
              else f"kettle {label}: end band widths  low={wl:.3f}  high={wh:.3f}  ('{label}+' is the wide end)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
