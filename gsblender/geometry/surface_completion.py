"""Surface completion for splat holes (GE-21).

The hole-fill experiment needed this and had to write it by hand: 24 orbit
views, an alpha / gaussian-id map per view, one copy of the source splat per
under-covered pixel placed in the tangent plane, thinned in 3D, appended
through ``duplicate_gaussians``.  This module is that method as one tool.

What it does *not* do: rebuild the surface, invent colour, or fill a real
opening.  A hole whose equivalent radius exceeds ``max_hole_radius``, or whose
boundary is not one continuous sheet, is reported as an ``opening`` and left
alone (the kettle's handle loop is the reference case).
"""

from __future__ import annotations

import zlib
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.results import GSBlenderError
from gsblender.perception.gaussian_raster import rasterize

#: alpha below this is "no splat" (footprint edge)
FOOTPRINT_ALPHA = 0.02
#: alpha at or above this is a closed pixel
SOLID_ALPHA = 0.999
#: how far a copy may move along the view ray, as a fraction of its thickness
THICKNESS_FRACTION = 0.25
#: tangent offset of a copy, as a fraction of the local splat spacing
OFFSET_FRACTION = 0.5
#: how opaque an under-covered pixel must be before one copy closes it
FILL_ALPHA = 0.9


def _thin_copies(new_positions: np.ndarray, sources: np.ndarray, spacing: float,
                 max_per_source: int = 4) -> np.ndarray:
    """Collapse copies of the same source that land on the same spot.

    Every view proposes a copy for every under-covered pixel it sees, so one
    source is proposed tens of times, and the targets of one source are the
    *same* hole seen from different angles: they overlap heavily.  A copy is
    kept only if the earlier copies of the same source are farther than
    ``cell`` from it, and a source contributes at most ``max_per_source``
    copies -- a splat's own footprint spans a few spacing cells, more than
    that is the same gap again from another angle.
    """
    if len(new_positions) == 0:
        return np.zeros(0, dtype=np.int64)
    cell = max(spacing * 0.35, 1e-9)
    order = np.lexsort((new_positions[:, 2], new_positions[:, 1], new_positions[:, 0], sources))
    src_sorted = sources[order]
    pos_sorted = new_positions[order]
    # one source at a time: candidates are few, so the quadratics stay cheap
    bounds = np.flatnonzero(np.diff(src_sorted)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(src_sorted)]])
    take = []
    for a, b in zip(starts.tolist(), ends.tolist()):
        chosen = np.zeros(0, dtype=np.int64)
        for i in range(a, b):
            if len(chosen) >= max_per_source:
                break
            gap = np.linalg.norm(pos_sorted[chosen] - pos_sorted[i], axis=1) if len(chosen) else np.zeros(0)
            if not len(gap) or gap.min() > cell:
                chosen = np.append(chosen, i)
        take.append(order[chosen])
    return np.sort(np.concatenate(take))


def _knn_spacing(points: np.ndarray, sample: int = 4096) -> float:
    """Distance to the k-th nearest neighbour, k = max(2, n // 1000).

    The nearest neighbour alone is zero wherever copies pile onto the same
    spot (repeated fills, duplicated rows), and a median over those measures
    the duplicates rather than the surface.  Asking for the 0.1 %-th neighbour
    of a large cloud skips the pile: a pile that is a rounding error of the
    cloud does not reach that rank.  On a clean sheet k is 2 and the answer is
    the nearest-neighbour distance again.
    """
    from scipy.spatial import cKDTree

    n = len(points)
    if n < 2:
        return 0.0
    k = int(min(n, max(2, n // 1000)))
    idx = np.arange(n)
    if n > sample:
        idx = np.linspace(0, n - 1, sample).astype(np.int64)
    d, _ = cKDTree(points).query(points[idx], k=k)
    return float(np.median(np.atleast_2d(d)[:, -1]))


def _rotations_from_normal(normals: np.ndarray) -> np.ndarray:
    """wxyz quaternions that map the local +Z of a surfel onto ``normals``."""
    tgt = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    z = np.zeros_like(tgt)
    z[:, 2] = 1.0
    c = np.clip(np.sum(z * tgt, axis=1), -1.0, 1.0)
    axis = np.cross(z, tgt)
    s = np.linalg.norm(axis, axis=1)
    axis = np.where(s[:, None] > 1e-9, axis / np.maximum(s[:, None], 1e-9), np.array([1.0, 0.0, 0.0]))
    angle = np.arccos(c)
    half = angle * 0.5
    sin_half = np.sin(half)
    return np.stack([np.cos(half), axis[:, 0] * sin_half, axis[:, 1] * sin_half, axis[:, 2] * sin_half], axis=1)


def _hole_equivalence(hole: np.ndarray) -> Dict[str, float]:
    """Equivalent radius, eccentricity and fill ratio of a connected hole mask."""
    ys, xs = np.nonzero(hole)
    h, w = hole.shape
    edge = (ys == 0) | (xs == 0) | (ys == h - 1) | (xs == w - 1)
    area = float(len(ys))
    if area == 0:
        return {"area": 0.0, "radius": 0.0, "eccentricity": 0.0, "touches_edge": 0.0}
    if edge.any():
        # part of the hole runs off the image: only the part inside is seen,
        # and the radius is a lower bound (``touches_edge`` says so)
        cx, cy = xs.mean(), ys.mean()
        r = float(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2).max()))
        return {"area": area, "radius": r, "eccentricity": 1.0, "touches_edge": 1.0,
                "radius_is_lower_bound": True}
    # radius of a disk with the same area, plus the second moments for the axis ratio
    r_eq = float(np.sqrt(area / np.pi))
    mx, my = xs.mean(), ys.mean()
    cov = np.cov(np.stack([xs - mx, ys - my])) if area > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    ecc = float(np.sqrt(max(0.0, 1.0 - ev[1] / max(ev[0], 1e-12))))
    return {"area": area, "radius": r_eq, "eccentricity": ecc, "touches_edge": 0.0,
            "radius_is_lower_bound": False}


def _regions(g: np.ndarray) -> np.ndarray:
    """4-connected component labels of a boolean image."""
    from scipy import ndimage

    lab, _ = ndimage.label(g, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool))
    return lab


def _orbit_cameras(session, object_id: str, num_views: int, resolution, elevations) -> List[Any]:
    cams = []
    els = list(elevations) if elevations is not None else [20.0, 50.0, 70.0, 88.0]
    per_ring = max(1, int(round(num_views / len(els))))
    for el in els:
        cams.extend(session.views.cameras.generate_orbit_views(
            object_id, num_views=per_ring, azimuth_range=(0.0, 360.0), elevation=float(el),
            resolution=resolution))
    return cams


def fill_surface_holes(session, *, object_id: Optional[str] = None, cameras=None, num_views: int = 24,
                       elevations: Optional[Sequence[float]] = None, resolution: int = 768,
                       max_hole_radius: Optional[float] = None, exclusion_regions=None,
                       max_added_ratio: float = 0.5, seed: int = 0) -> Dict[str, Any]:
    """Append splats where the rendered surface is under-covered; returns the plan+edit.

    The edit itself (appending) is done by the caller through
    ``GeometryEngine.fill_surface_holes`` (one action, undoable); this function
    only decides *where*.
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree

    g = session.get(object_id)
    n = int(g.count)
    live = np.nonzero(~g.deleted)[0]
    if len(live) < 8:
        raise GSBlenderError("need at least 8 live gaussians to complete a surface", code="too_small")
    p = g.position.astype(np.float64)
    # the local splat spacing, ignoring duplicates: ``duplicate_gaussians`` and
    # repeated fills pile copies onto the same spot, and a median over all
    # points would then measure the duplicates (~0) instead of the surface
    spacing = _knn_spacing(p[live]) or 0.0
    if spacing <= 0:
        raise GSBlenderError("cannot estimate the local splat spacing", code="too_small")
    if max_hole_radius is None:
        max_hole_radius = 2.5 * spacing

    excluded = np.zeros(n, dtype=bool)
    for name in exclusion_regions or []:
        rs = session.regions.get(g.name)
        if rs is None or not rs.exists(name):
            raise GSBlenderError(f"exclusion region {name!r} does not exist", code="not_found")
        excluded |= rs.mask(name)

    cams = list(cameras) if cameras is not None else _orbit_cameras(session, g.name, num_views,
                                                                    (resolution, resolution), elevations)
    if not cams:
        raise GSBlenderError("no cameras: pass cameras= or num_views >= 1", code="no_cameras")

    normals = np.asarray(g.ensure_normal(), dtype=np.float64)
    thick = np.median(g.scale, axis=1).astype(np.float64)
    rng = np.random.default_rng(seed)

    src_rows: List[np.ndarray] = []      # source gaussian per target
    tgt_pos: List[np.ndarray] = []       # world position of the copy
    tgt_nrm: List[np.ndarray] = []       # surface normal for the copy
    holes: List[Dict[str, Any]] = []
    openings: List[Dict[str, Any]] = []

    for cam in cams:
        w, h = int(cam.width), int(cam.height)
        ch = rasterize(g, cam.viewmatrix, cam.projection, w, h)
        alpha = np.asarray(ch.alpha, dtype=np.float64)
        ids = np.asarray(ch.gaussian_id, dtype=np.int64)
        depth = np.asarray(ch.depth, dtype=np.float64)
        footprint = alpha > FOOTPRINT_ALPHA
        if not footprint.any():
            continue
        # close the lattice, not just the pinholes: on a sheet the gaps between
        # splats are real coverage, and the kernel must bridge the local splat
        # spacing or every inter-splat gap becomes a "hole" (on the synthetic
        # sheet that was 15 841 pixels, 51 % of the silhouette, from one disk).
        # The core is half the kernel as well, so the morphological closing is a
        # single separable pass instead of a disk of structuring elements.
        px = _pixels_per_metre(cam, depth[footprint])
        k = _bridge_kernel(spacing * px) if px > 0 else 7
        core = np.zeros((k, k), bool)
        core[(k - 1) // 2, :] = True
        core[:, (k - 1) // 2] = True
        # image border is background: the complement of the footprint dwells
        # there, and padding it as "set" would wrap a thin sheet in a frame two
        # kernels wide, making the empty pixels outside the object "holes"
        silhouette = ndimage.binary_closing(footprint, core, border_value=0)
        lab = _regions(silhouette)
        for comp in range(1, int(lab.max()) + 1):
            sil = lab == comp
            # a hole is *no* splat; a pixel that some splat's inner footprint
            # reaches is painted, however dimly (alpha below ``FILL_ALPHA``
            # there is the alpha normalisation, not an absence)
            hollow = sil & (alpha <= FOOTPRINT_ALPHA)
            if hollow.any():
                # genuinely empty area inside the silhouette: a hole candidate
                for hole in _split_components(hollow):
                    info = _hole_equivalence(hole)
                    # measure where the gap actually is: the depth of the
                    # surface around it, not the median over the silhouette
                    ring = ndimage.binary_dilation(hole, np.ones((5, 5), bool)) & ~hole
                    est = info["radius"] / max(_pixels_per_metre(cam, depth[ring]), 1e-9)
                    info.update({"camera_id": cam.name, "radius_world": float(est)})
                    if not np.isfinite(est) or est > 1e6:
                        continue
                    if info["touches_edge"]:
                        # a fragment cut by the image border is not measured,
                        # and it is not a hole the user can see either
                        info["kind"] = "edge"
                        continue
                    if est > max_hole_radius:
                        info["kind"] = "opening"
                        openings.append(info)
                        continue
                    info["kind"] = "hole"
                    holes.append(info)
            # the pixels that still need a splat: no splat's footprint reaches
            # them (alpha is zero).  A dimmer pixel is *painted* -- composited
            # alpha approaches 1 asymptotically, and topping it up only piles
            # copies on a surface that already renders -- so only a real gap
            # is a target.
            targets = sil & (alpha <= FOOTPRINT_ALPHA)
            if not targets.any():
                continue
            valid = sil & (ids >= 0)
            borrowed = np.zeros_like(ids)
            if valid.any():
                # empty area: borrow the nearest covered splat
                _, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
                borrowed[sil] = ids[iy[sil], ix[sil]]
            ids_use = np.where(targets & (ids < 0), borrowed, ids)
            ys, xs = np.nonzero(targets)
            if len(ys) == 0:
                continue
            # only pixels whose depth is known can be placed on the surface;
            # the sampling resolved them left-to-right (x) and bottom-up (y),
            # so the camera-space depth reads through the turned-over pixel
            zz = depth[h - 1 - ys, w - 1 - xs]
            known = np.isfinite(zz) & (zz > 0)
            ys, xs, zz = ys[known], xs[known], zz[known]
            if len(ys) == 0:
                continue
            src = ids_use[ys, xs]
            ok = (src >= 0) & ~excluded[src] & ~g.deleted[src]
            ys, xs, zz, src = ys[ok], xs[ok], zz[ok], src[ok]
            if len(ys) == 0:
                continue
            # back-project the pixel to the source depth and offset into the
            # tangent plane; the offsets are what the duplicate call writes
            world = _unproject(cam, xs, ys, zz)
            nrm = normals[src]
            t1 = np.cross(nrm, _ray_dir(cam, xs, ys))
            t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
            t2 = np.cross(nrm, t1)
            ang = rng.uniform(0.0, 2.0 * np.pi, len(src))
            in_plane = (OFFSET_FRACTION * spacing) * (np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2)
            along = rng.uniform(-THICKNESS_FRACTION, THICKNESS_FRACTION, len(src))[:, None] * thick[src, None]
            src_rows.append(src)
            tgt_pos.append(world + in_plane + along * nrm)
            tgt_nrm.append(nrm)
    if not src_rows:
        return {"added": 0, "added_rows": [], "holes": holes, "openings": openings,
                "spacing": spacing, "coverage_before": None, "coverage_after": None}
    sources = np.concatenate(src_rows)
    positions = np.concatenate(tgt_pos)
    keep = _thin_copies(positions, sources, spacing)
    sources, positions = sources[keep], positions[keep]
    normals_new = np.concatenate(tgt_nrm)[keep]
    if len(sources) > max_added_ratio * n:
        raise GSBlenderError(
            f"completion would add {len(sources)} splats ({len(sources) / n:.0%} of {n}), above the "
            f"{max_added_ratio:.0%} cap; lower resolution, raise max_hole_radius or pass "
            f"max_added_ratio explicitly", code="scope_violation")
    return {"added": int(len(sources)), "source_rows": sources, "positions": positions,
            "normals": normals_new, "holes": holes, "openings": openings, "spacing": spacing,
            "max_hole_radius": max_hole_radius}


def _bridge_kernel(gap_px: float) -> int:
    """Odd closing kernel that bridges gaps narrower than ``gap_px``.

    A morphological closing fills a gap of up to twice the kernel size, so one
    that bridges ``g`` pixels needs ``g / 2``; a little extra absorbs the raster
    jitter, and the size is capped so a sparse sheet does not close over a real
    opening.
    """
    return int(np.clip(round(gap_px * 0.5) * 2 + 3, 5, 31))


def _split_components(mask: np.ndarray):
    lab = _regions(mask)
    for c in range(1, int(lab.max()) + 1):
        yield lab == c


def _ray_dir(cam, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """World-space direction of the pixel rays (rows normalised)."""
    w, h = int(cam.width), int(cam.height)
    xn = (xs + 0.5) / w * 2 - 1
    yn = 1 - (ys + 0.5) / h * 2
    pm = cam.projection
    vm = cam.viewmatrix
    cam_dir = np.stack([xn / pm[0, 0], yn / pm[1, 1], -np.ones_like(xn)], axis=1)
    R = np.linalg.inv(vm[:3, :3])
    d = cam_dir @ R.T
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def _unproject(cam, xs: np.ndarray, ys: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Pixel ray at the given distance: ``depth`` is the camera-space map."""
    xyz = _ray_dir(cam, xs, ys)
    eye = np.asarray(cam.position, dtype=np.float64)
    dist = np.nan_to_num(depth, nan=0.0, posinf=0.0)
    return eye[None] + xyz * dist[:, None]


def _pixels_per_metre(cam, depth: np.ndarray) -> float:
    """Pixels per metre of lateral extent at the median silhouette depth.

    ``rasterize`` measures depth along the view ray (``-z`` of the camera
    space point, which for a perspective camera is the *z* axis distance), so
    the lateral scale is ``focal / z`` in pixels per metre.
    """
    # the empty pixels (0) are not measured, and would halve the scale
    d = depth[np.isfinite(depth) & (depth > 0)]
    if d.size == 0:
        return 0.0
    z = float(np.median(d))
    return float(cam.projection[0, 0] / max(z, 1e-6))
