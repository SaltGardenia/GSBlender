"""Does z-min actually make the kettle stand? Check the up axis by the silhouette.

Counting gaussians near each end of an axis is not enough: the kettle's opening
is a *wide, flat ring* while its foot is a narrow disc, so a measurement at the
very ends can be fooled.  This renders the lowest band and the highest band of
the cloud from below and from above with the toolkit's own camera, and reports
which band is the broad end.  It also checks every reconstruction in data/.

    python tools/blender/inspect_up_axis.py            # all assets, numbers only
    python tools/blender/inspect_up_axis.py --png out.png   # bands for the kettle
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gsblender.perception.gaussian_raster import project_points  # noqa: E402


def positions(asset: str) -> np.ndarray:
    table = np.load(ROOT / "data" / "derived" / f"{asset}_gaussians.npz")
    for key in ("position", "positions", "xyz"):
        if key in table:
            return np.asarray(table[key], dtype=np.float64)
    raise SystemExit(f"{asset}: no position column in {list(table)[:8]}")


def bands(pts: np.ndarray, axis: int, lo_q=2.0, hi_q=98.0, band=0.10):
    lo, hi = np.percentile(pts[:, axis], [lo_q, hi_q])
    span = max(hi - lo, 1e-9)
    low = pts[(pts[:, axis] - lo) <= band * span]
    high = pts[(hi - pts[:, axis]) <= band * span]
    return low, high


def width_ratio(pts: np.ndarray, axis: int) -> float:
    low, high = bands(pts, axis)
    other = [i for i in (0, 1, 2) if i != axis]
    wl = float(np.ptp(low[:, other[0]])) + float(np.ptp(low[:, other[1]]))
    wh = float(np.ptp(high[:, other[0]])) + float(np.ptp(high[:, other[1]]))
    return wl / max(wh, 1e-9)


def render_band(points: np.ndarray, pts_all: np.ndarray, elev_deg: float, size: int = 260) -> np.ndarray:
    """Scatter one band as seen from ``elev_deg`` around the band's own centre.

    Frames the band, not the whole object: the point of the picture is the
    *shape* of that end (a narrow foot disc versus a wide opening ring).
    """
    from PIL import Image, ImageDraw

    centre = (points.min(0) + points.max(0)) * 0.5
    extent = float(np.linalg.norm(points.max(0) - points.min(0))) * 0.5
    el = np.deg2rad(elev_deg)
    eye = centre + 3.0 * extent * np.array([np.cos(el), 0.0, np.sin(el)])
    up = np.array([0.0, 0.0, -1.0]) if abs(elev_deg) < 80 else np.array([0.0, 1.0, 0.0])
    fwd = centre - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up2 = np.cross(right, fwd)
    cam = np.zeros((4, 4))
    cam[:3, 0], cam[:3, 1], cam[:3, 2] = right, up2, -fwd
    cam[:3, 3] = -cam[:3, :3] @ eye
    cam[3, 3] = 1.0
    # the same projection the rasteriser is given, so the picture matches a render
    from gsblender.core.mathutils import perspective

    u, v, depth = project_points(points, cam, perspective(56.0, size, size), size, size)
    img = Image.new("RGB", (size, size), (14, 14, 18))
    dr = ImageDraw.Draw(img)
    keep = np.isfinite(u) & np.isfinite(v) & (depth > 0) & (u >= 0) & (u < size) & (v >= 0) & (v < size)
    for x, y in zip(u[keep], v[keep]):
        dr.ellipse([x - 1.2, y - 1.2, x + 1.2, y + 1.2], fill=(205, 205, 214))
    return np.asarray(img)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="")
    ap.add_argument("--asset", default="kettle")
    args = ap.parse_args()

    assets = sorted(p.stem.replace("_gaussians", "") for p in (ROOT / "data" / "derived").glob("*_gaussians.npz"))
    print(f"{'asset':34s}  {'z-min band / z-max band width':>28s}   verdict")
    problems = []
    for name in assets:
        pts = positions(name)
        ratio = width_ratio(pts, 2)
        ok = ratio > 1.0
        if not ok:
            problems.append(name)
        print(f"{name:34s}  {ratio:28.2f}   {'stands (wide end down)' if ok else 'INVERTED (wide end up)'}")

    if args.png:
        from PIL import Image

        pts = positions(args.asset)
        low, high = bands(pts, 2)
        tiles = [
            render_band(low, pts, -65),   # the foot, seen from below
            render_band(high, pts, 65),   # the opening, seen from above
        ]
        sheet = Image.new("RGB", (2 * tiles[0].shape[1] + 10, tiles[0].shape[0]), (40, 40, 46))
        for i, tile in enumerate(tiles):
            sheet.paste(Image.fromarray(tile), (i * (tile.shape[1] + 10), 0))
        sheet.save(args.png)
        print(f"bands written to {args.png}: left = z-min end, right = z-max end")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
