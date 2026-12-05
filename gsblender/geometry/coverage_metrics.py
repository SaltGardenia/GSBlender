"""Render-based surface coverage (the metric the hole-fill agent had to write).

``check_surface_coverage`` counts occupied voxels and ``detect_surface_gaps``
counts graph nodes, so neither moves when a splat surface is densified: on the
kettle the first stayed at 0.4005 → 0.4034 and the second went *up*, 3 972 →
19 359, while the surface genuinely got more closed.  This module measures what
"closed" means for a splat render: inside the silhouette, how much of the area
reaches full alpha, and how much has no splat footprint at all.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.results import GSBlenderError
from gsblender.perception.gaussian_raster import rasterize

#: alpha below this is "no splat here" (the footprint edge)
FOOTPRINT_ALPHA = 0.02
#: alpha at or above this is "fully covered" for the pixel's own splat scale
SOLID_ALPHA = 0.999


def silhouette_alpha(alpha: np.ndarray, close: int = 5, spread: int = 0) -> np.ndarray:
    """Silhouette mask of a frame: ``alpha > 0.02``, closed against pinholes.

    A sparse sheet renders as a lattice of small splats with gaps between
    them; that lattice *is* the splat surface, and a real hole is a much wider
    opening.  ``spread`` (in pixels) dilates the lattice before closing and
    erodes it after, so gaps narrower than the splat spacing stay inside the
    silhouette while wide openings do not.  The default of 0 keeps the plain
    footprint union (the hole-fill agent's definition).
    """
    from scipy import ndimage

    mask = np.asarray(alpha) > FOOTPRINT_ALPHA
    if not mask.any():
        return mask
    if spread and spread > 0:
        r = int(spread)
        mask = ndimage.binary_dilation(mask, np.ones((2 * r + 1, 2 * r + 1), bool))
        if close and close > 1:
            mask = ndimage.binary_closing(mask, np.ones((int(close), int(close)), bool))
        return ndimage.binary_erosion(mask, np.ones((2 * r + 1, 2 * r + 1), bool))
    if close and close > 1:
        mask = ndimage.binary_closing(mask, np.ones((int(close), int(close)), bool))
    return mask


def frame_coverage(alpha: np.ndarray, close: int = 5) -> Dict[str, float]:
    """Coverage of one frame: solid / empty area fractions inside the silhouette."""
    a = np.asarray(alpha, dtype=np.float64)
    sil = silhouette_alpha(a, close=close)
    n = int(sil.sum())
    if n == 0:
        return {"solid_fraction": 0.0, "empty_fraction": 0.0, "mean_alpha": 0.0, "silhouette_pixels": 0}
    inside = a[sil]
    return {
        "solid_fraction": float((inside >= SOLID_ALPHA - 1e-3).sum() / n),
        "empty_fraction": float((inside <= FOOTPRINT_ALPHA).sum() / n),
        "mean_alpha": float(inside.mean()),
        "silhouette_pixels": n,
    }


def _orbit_cameras(session, object_id: Optional[str], num_views: int, resolution, elevations):
    """A spread of orbit views; the default is the one the hole-fill agent used."""
    views = session.views.cameras
    cams = []
    els = list(elevations) if elevations is not None else [20.0, 50.0, 70.0, 88.0]
    per_ring = max(1, int(round(num_views / len(els)))) if num_views else 6
    for el in els:
        cams.extend(views.generate_orbit_views(object_id, num_views=per_ring, azimuth_range=(0.0, 360.0),
                                               elevation=float(el), resolution=resolution))
    return cams


def measure_surface_coverage(session, cameras: Optional[Sequence] = None, *,
                             object_id: Optional[str] = None,
                             num_views: int = 24,
                             elevations: Optional[Sequence[float]] = None,
                             resolution: int = 1024,
                             alpha_threshold: float = SOLID_ALPHA,
                             close: int = 5, spread: int = 0) -> Dict[str, Any]:
    """Fraction of the silhouette that renders solid, averaged over orbit views.

    ``solid_fraction``   pixels inside the silhouette with alpha >= ``alpha_threshold``
    ``empty_fraction``   pixels inside the silhouette with alpha <= 0.02
    ``mean_alpha``       mean alpha over the silhouette
    per-view numbers are returned too, so a single bad angle is visible.
    """
    g = session.get(object_id)
    if cameras is None:
        cams = _orbit_cameras(session, g.name, num_views, (resolution, resolution), elevations)
    else:
        cams = list(cameras)
    if not cams:
        raise GSBlenderError("no cameras to measure coverage from", code="no_cameras")
    thr = float(np.clip(alpha_threshold, 0.0, 1.0))
    solid_threshold = thr - 1e-3 if thr >= SOLID_ALPHA else thr
    per_view: List[Dict[str, Any]] = []
    for cam in cams:
        ch = rasterize(g, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height))
        a = np.asarray(ch.alpha, dtype=np.float64)
        sil = silhouette_alpha(a, close=close, spread=spread)
        n = int(sil.sum())
        inside = a[sil] if n else np.zeros(0)
        # rasterize carries its buffers in float32: an exactly opaque pixel can
        # come back as 0.99999994, so "solid" is a tolerance, not equality
        solid = float((inside >= solid_threshold).sum() / n) if n else 0.0
        per_view.append({
            "camera_id": cam.name,
            "elevation": float(getattr(cam, "metadata", {}).get("elevation", np.nan)),
            "azimuth": float(getattr(cam, "metadata", {}).get("azimuth", np.nan)),
            "solid_fraction": solid,
            "empty_fraction": float((inside <= FOOTPRINT_ALPHA).sum() / n) if n else 0.0,
            "mean_alpha": float(inside.mean()) if n else 0.0,
            "silhouette_pixels": n,
        })
    mean = lambda key: float(np.mean([v[key] for v in per_view])) if per_view else 0.0
    return {
        "object": g.name,
        "views": len(per_view),
        "resolution": int(resolution),
        "alpha_threshold": thr,
        "solid_fraction": mean("solid_fraction"),
        "empty_fraction": mean("empty_fraction"),
        "mean_alpha": mean("mean_alpha"),
        "silhouette_pixels": int(round(mean("silhouette_pixels"))),
        "per_view": per_view,
        "measures": "surface_area",
        "definition": "alpha >= alpha_threshold inside the closed silhouette (alpha > 0.02)",
        "note": "composited alpha: a pile of translucent splats reads as solid, the way a viewer sees it",
    }
