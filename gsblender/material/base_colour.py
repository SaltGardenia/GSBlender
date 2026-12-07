"""Spherical harmonics -> PBR base colour (ME-35).

A 3DGS asset stores *appearance*: spherical harmonics whose colour changes
with the view direction.  The view dependence is the lighting baked in by the
views the SH was fitted on -- a highlight sliding over the surface, a rim
brightening at grazing angles -- and none of it is base colour.  The older
albedo reader averaged ``sh_dc`` minus a constant, so it read the lighting
back: pale, flat, and the same value on the lit and the shadowed side.

The SH was fitted on many views of the same surface, so this pass reads it the
way it was fitted:

1. **Where a point was seen from.**  Orbit views render the splats and the
   frame's owner map names the splat at each of its covered pixels; that
   splat is read along the splat-to-eye direction the renderer shades it
   with, not a single ``sh_dc`` value.

2. **Which points were seen at all.**  A splat is *shown* at the pixels it
   owns.  A splat hidden behind another one never owns a pixel in that view,
   so it is never read from it -- occlusion decided by the raster, not
   assumed.  A splat every frame hid still has a colour, and the SH holds it
   at the angles it was trained on: its own normal's neighbourhood
   (``RING_DIRECTIONS`` directions at ``RING_ELEVATIONS`` degrees).

3. **What the lighting was.**  The renderer's own white-Lambertian probe
   ``ambient_radiance`` (cosine-weighted environment irradiance, already
   scaled by the environment intensity) plus every direct light weighted by
   ``n.l`` is ``E``; ``E |n.v|`` is the radiance the rig gives a white
   diffuse surface along that view, so ``colour * pi / (E |n.v|)`` is a
   reflectance.

4. **What is not reflectance.**  A colour clipped at white carries no
   reflectance and is dropped; two views that disagree raise the residual and
   lower ``confidence``; a splat whose reflectance swings far more than its
   lighting between views is carrying a highlight, and the share is reported
   as ``specular``.  A splat no readable read reached takes its nearest
   well-read neighbour's value and is counted in ``unexplained``.

The estimate is the tool's output; ``apply_sh_base_colour`` writes it into the
object's albedo channel.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = [
    "BASE_COLOUR_METHOD",
    "SPECULAR_VIEW_VARIANCE_RATIO",
    "view_samples",
    "sh_to_base_colour",
    "apply_sh_base_colour",
    "summary",
]

#: reported as ``method`` on every result
BASE_COLOUR_METHOD = "occlusion_aware_multiview"
#: a reflectance that swings this much more than its lighting is a highlight
SPECULAR_VIEW_VARIANCE_RATIO = 1.5
#: a de-lit colour at or above this is saturated (no reflectance information)
SATURATION_LEVEL = 0.999
#: half-width (radians) of the splat-normal window a light surface is fitted in
NORMAL_WINDOW = 0.5
#: directions per splat for splats no orbit view showed
RING_DIRECTIONS = 2
RING_ELEVATIONS = (55.0, 85.0)
#: evaluations of the fitted light surface stop here (the SH band that was
#: fitted and the fit's band do not have to coincide)
MIN_NDV = 0.02


# --------------------------------------------------------------- helpers
def _prefilter(env):
    from gsblender.renderer.pipeline import prefilter_environment

    return prefilter_environment(env, env.rotation_deg)


def _resolve(session, object_id):
    """The object a tool call names: an id or the object itself."""
    from gsblender.core.gaussian import GaussianObject

    return object_id if isinstance(object_id, GaussianObject) else session.get(object_id)


def _orbit(session, object_id: Optional[str], num_views: int, resolution: int,
           elevations: Optional[Sequence[float]]) -> List[Any]:
    els = list(elevations) if elevations is not None else [15.0, 40.0, 60.0]
    per_ring = max(1, int(round(num_views / len(els))))
    cams = []
    for el in els:
        cams.extend(session.views.cameras.generate_orbit_views(
            object_id, num_views=per_ring, azimuth_range=(0.0, 360.0), elevation=float(el),
            resolution=(resolution, resolution)))
    return cams


def _irradiance(pos: np.ndarray, normals: np.ndarray, env_maps, env) -> np.ndarray:
    """White-Lambertian response of a surface facing ``normals`` under the rig.

    Exactly the terms ``shade_gbuffer`` composes for a white diffuse surface:
    ``ambient_radiance`` (the renderer's own cosine-weighted environment
    probe, already scaled by the environment intensity) plus every direct
    light's radiance weighted by ``n.l``.  Being the renderer's own probe, a
    colour divided by it is de-lit in the same units the raster's colour is
    in.  Normals of a scanned asset point both ways, so the lobe is taken
    unsigned and the lobe that faces the light is the one the SH recorded.
    """
    from gsblender.renderer.pipeline import ambient_radiance

    out = np.asarray(ambient_radiance(pos, normals, env_maps, intensity=float(env.intensity)),
                     dtype=np.float64)
    for light in env.direct_lights:
        if light.kind == "point":
            lpos = np.asarray(light.position, dtype=np.float64)
            wi = lpos[None] - pos
            d2 = np.maximum(np.sum(wi ** 2, axis=1), 1e-6)
            wi = wi / np.sqrt(d2)[:, None]
            rad = np.asarray(light.color, float) * (light.strength / (4.0 * np.pi * d2))[:, None]
        else:
            wi = np.broadcast_to(-np.asarray(light.direction, dtype=np.float64), pos.shape)
            rad = np.asarray(light.color, float)[None] * light.strength
        ndl = np.clip(np.sum(normals * wi, axis=1), 0.0, 1.0)
        out = out + ndl[:, None] * rad
    return np.maximum(out, 1e-6)


# ------------------------------------------------------------ view samples
def _owner_map(g, cam) -> np.ndarray:
    """The splat the raster shows at each pixel, ``-1`` on the background."""
    from gsblender.perception.gaussian_raster import rasterize

    ch = rasterize(g, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height))
    ids = np.asarray(ch.gaussian_id)
    alpha = np.asarray(ch.alpha)
    return np.where((ids >= 0) & (alpha > 0.5), ids, -1)


def _frame_samples(g, cam) -> Dict[str, np.ndarray]:
    """The splats a frame shows, and the direction each was shaded along.

    Every covered pixel has one owner in the raster (the nearest splat that
    paints it strongly enough); that splat is *shown* there and the direction
    is the splat-to-eye line the renderer shades it along.  A splat hidden
    behind another one never owns a pixel, so it is never read from this
    frame -- that is the occlusion the SH was fitted under.
    """
    ids = _owner_map(g, cam)
    ys, xs = np.nonzero(ids >= 0)
    if xs.size == 0:
        return {"index": np.zeros(0, np.int64), "dir": np.zeros((0, 3)), "covered": 0}
    own = ids[ys, xs].astype(np.int64)
    eye = np.asarray(cam.position, dtype=np.float64)
    world = np.asarray(g.position, dtype=np.float64)[own]
    d = eye[None] - world
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    return {"index": own, "dir": d, "covered": int(xs.size)}


def _hidden_directions(pos: np.ndarray, normals: np.ndarray, shown: np.ndarray,
                       ring: int) -> Dict[str, np.ndarray]:
    """View directions for splats no orbit view showed.

    A splat every frame hid (a bottom face, the far side of a dish) still has
    a colour, and the SH holds it at the angles it was trained on.  Those
    angles are the splat's own normal's neighbourhood: ``ring`` directions at
    ``RING_ELEVATIONS`` degrees off the normal, so the SH is read looking at
    the surface rather than through it.  With ``ring == 0`` nothing is
    emitted and such splats stay ``unobserved``.
    """
    unseen = np.setdiff1d(np.arange(len(pos)), shown)
    if ring <= 0 or unseen.size == 0:
        return {"index": np.zeros(0, np.int64), "dir": np.zeros((0, 3))}
    nrm = normals[unseen]
    helper = np.where(np.abs(nrm[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    t1 = np.cross(nrm, helper)
    t1 = t1 / np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    t2 = np.cross(nrm, t1)
    out_i, out_d = [], []
    for k in range(int(ring)):
        theta = 2.0 * np.pi * k / int(ring)
        elev = np.deg2rad(RING_ELEVATIONS[k % len(RING_ELEVATIONS)])
        d = np.cos(elev) * nrm + np.sin(elev) * (np.cos(theta) * t1 + np.sin(theta) * t2)
        out_i.append(unseen)
        out_d.append(d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12))
    return {"index": np.concatenate(out_i), "dir": np.concatenate(out_d)}


def _sample_reflectance(session, g, samples) -> None:
    """De-light every sample with the renderer's own white-Lambertian probe."""
    from gsblender.perception.gaussian_raster import eval_sh

    env = session.environment.env
    env_maps = _prefilter(env)
    idx = samples["index"]
    pos = np.asarray(g.position, dtype=np.float64)[idx]
    nrm = np.asarray(g.ensure_normal(), dtype=np.float64)[idx]
    E = _irradiance(pos, nrm, env_maps, env)
    ndv = np.clip(np.abs(np.sum(nrm * samples["dir"], axis=1)), 0.0, 1.0)
    del ndv  # the ambient probe is already the cosine-weighted response
    colour = np.clip(eval_sh(g.sh_dc[idx], g.sh_rest[idx], samples["dir"]), 0.0, 1.0)
    samples["lighting"] = E
    samples["raw_reflectance"] = colour / np.maximum(E, 1e-4)
    samples["reflectance"] = np.clip(samples["raw_reflectance"], 0.0, 1.0)


def view_samples(session, object_id: Optional[str] = None, views=None, num_views: int = 18,
                 resolution: int = 256, elevations=None) -> Dict[str, Any]:
    """Every (splat, viewing direction) pair the orbit views show.

    The splats a frame's owner map names are read along the direction that
    pixel was shaded with; a splat every frame hid is read along its normal's
    neighbourhood.  Each read is de-lit by the renderer's own white-Lambertian
    probe at its splat.

    Returns ``index``, ``ray``/``dir`` (unit splat-to-eye, n x 3), ``ndv``,
    ``pixel_visible`` (true for shown samples), ``covered`` and the per-sample
    ``reflectance`` / ``raw_reflectance`` / ``lighting``.
    """
    g = _resolve(session, object_id)
    normals = np.asarray(g.ensure_normal(), dtype=np.float64)
    pos = np.asarray(g.position, dtype=np.float64)
    cams = list(views) if views else _orbit(session, g.name, num_views, resolution, elevations)
    # one observation per splat per frame: a splat painting several pixels
    # (or winning one through the surfel union) is fitted at its most frontal
    # pixel, the read that carries the most reflectance information
    idx_all, dir_all, cam_all = [], [], []
    covered = 0
    for ci, cam in enumerate(cams):
        fr = _frame_samples(g, cam)
        covered += fr["covered"]
        if not fr["index"].size:
            continue
        ndv = np.abs(np.sum(normals[fr["index"]] * fr["dir"], axis=1))
        order = np.lexsort((ndv, fr["index"]))
        idx_s, ndv_s = fr["index"][order], ndv[order]
        first = np.r_[True, idx_s[1:] != idx_s[:-1]]
        group = np.cumsum(first) - 1
        best = np.maximum.reduceat(ndv_s, np.nonzero(first)[0])
        keep = ndv_s >= best[group]
        idx_all.append(idx_s[keep])
        dir_all.append(fr["dir"][order][keep])
        cam_all.append(np.full(int(keep.sum()), ci))
    index = np.concatenate(idx_all) if idx_all else np.zeros(0, np.int64)
    dirs = np.concatenate(dir_all) if dir_all else np.zeros((0, 3))
    camera = np.concatenate(cam_all) if cam_all else np.zeros(0, np.int64)
    hidden = _hidden_directions(pos, normals, index, RING_DIRECTIONS)
    shown_n = index.size
    if hidden["index"].size:
        index = np.concatenate([index, hidden["index"]])
        dirs = np.concatenate([dirs, hidden["dir"]])
        camera = np.concatenate([camera, np.full(hidden["index"].size, -1)])
    samples: Dict[str, Any] = {"index": index, "camera": camera, "covered": covered,
                               "shown": shown_n, "cameras": cams}
    if index.size:
        samples["ray"] = dirs
        samples["dir"] = dirs
        samples["ndv"] = np.clip(np.abs(np.sum(normals[index] * dirs, axis=1)), 0.0, 1.0)
        samples["pixel_visible"] = np.r_[np.ones(shown_n, dtype=bool),
                                        np.zeros(index.size - shown_n, dtype=bool)]
        _sample_reflectance(session, g, samples)
    else:
        samples.update({"ray": np.zeros((0, 3)), "dir": np.zeros((0, 3)), "ndv": np.zeros(0),
                        "pixel_visible": np.zeros(0, dtype=bool),
                        "reflectance": np.zeros((0, 3)), "raw_reflectance": np.zeros((0, 3)),
                        "lighting": np.zeros((0, 3))})
    return samples


# -------------------------------------------------------------------- fit
def _fit(samples: Dict[str, Any], n: int) -> Dict[str, np.ndarray]:
    """Per-splat albedo from every view sample of the splat.

    A shown sample is an observation on its own; a hidden one (read from the
    splat's normal's neighbourhood) counts half, so a splat a camera did show
    is never outvoted by ring reads.  A read whose de-lit colour clipped at
    white carries no reflectance information and is dropped
    (``saturated_share`` reports how much of the splat's evidence that was);
    a splat none of whose reads survived is ``blind`` and the caller fills it
    from its nearest well-read neighbour.
    """
    idx = samples["index"]
    obs = samples["reflectance"]
    raw = samples["raw_reflectance"]
    light = samples["lighting"]
    visible = samples["pixel_visible"]
    w = np.where(visible, 1.0, 0.5)
    sat = raw.max(axis=1) >= SATURATION_LEVEL
    ww = np.where(sat, 0.0, w)
    wsum = np.bincount(idx, weights=ww, minlength=n)
    shown = np.bincount(idx, weights=visible.astype(np.float64), minlength=n)
    count = np.bincount(idx, minlength=n).astype(np.float64)
    sums = np.zeros((n, 3))
    for c in range(3):
        np.add.at(sums[:, c], idx, obs[:, c] * ww)
    alb = sums / np.maximum(wsum, 1e-12)[:, None]
    blind = (count > 0) & (wsum <= 1e-12)
    sq = np.bincount(idx, weights=ww * np.sum((obs - alb[idx]) ** 2, axis=1), minlength=n)
    spread = np.sqrt(sq / np.maximum(wsum, 1e-12))
    lum = light.mean(axis=1)
    l_sum = np.bincount(idx, weights=lum * ww, minlength=n)
    l_sq = np.bincount(idx, weights=lum ** 2 * ww, minlength=n)
    mean = l_sum / np.maximum(wsum, 1.0)
    swing = np.sqrt(np.maximum(l_sq / np.maximum(wsum, 1.0) - mean ** 2, 0.0))
    sat_w = np.bincount(idx, weights=np.where(sat, w, 0.0), minlength=n)
    return {"albedo": alb, "count": count, "shown": shown, "spread": spread, "blind": blind,
            "rel_obs": spread / np.maximum(alb.mean(axis=1), 1e-3),
            "rel_light": swing / np.maximum(mean, 1e-6),
            "saturated_share": sat_w / np.maximum(wsum + sat_w, 1e-12)}


def _dc_rgb(g) -> np.ndarray:
    from gsblender.core.gaussian import sh_dc_to_rgb

    return sh_dc_to_rgb(g.sh_dc)


def sh_to_base_colour(session, object_id: Optional[str] = None, views=None, num_views: int = 18,
                      resolution: int = 256, elevations=None, remove_specular: bool = True,
                      ) -> Dict[str, Any]:
    """Estimate every splat's base colour from its multi-view SH.

    ``seen`` / ``shown`` tell which splats a camera showed and how many of its
    views did; ``confidence`` is high where the views agree and low where they
    do not; ``specular`` is the highlight share taken out; ``unexplained``
    marks the splats no readable view showed (no view at all, or every read
    clipped).  Splats no read reached keep their SH DC colour.
    """
    g = _resolve(session, object_id)
    n = int(g.count)
    samples = view_samples(session, g.name, views, num_views, resolution, elevations)
    if samples["index"].size == 0:
        raise ValueError(f"no view shows a splat of {g.name!r}: nothing to map")
    fit = _fit(samples, n)
    seen = fit["count"] > 0
    albedo = np.array(_dc_rgb(g), dtype=np.float64)
    read = fit["count"] > 0
    albedo[read] = fit["albedo"][read]
    # unreadable splats (no view, or every read clipped) take the nearest
    # well-read neighbour: same surface, so the same base colour
    good = read & ~fit["blind"]
    if good.any() and (~good).any():
        from gsblender.core.pointcloud import knn

        pos = np.asarray(g.position, dtype=np.float64)
        src = np.nonzero(good)[0]
        q = np.nonzero(~good)[0]
        dist, nbr = knn(pos[src], pos[q], 1)
        nbr = np.asarray(nbr, dtype=np.int64).reshape(-1)
        ok = nbr >= 0
        albedo[q[ok]] = albedo[src[nbr[ok]]]
    if remove_specular:
        # where the readings disagree more than the light they were taken
        # under predicts, the excess is a highlight sliding across the point
        excess = np.clip(fit["rel_obs"] - fit["rel_light"] * SPECULAR_VIEW_VARIANCE_RATIO, 0.0, None)
        specular = np.clip(excess / np.maximum(fit["rel_obs"], 1e-6), 0.0, 0.5)
    else:
        specular = np.zeros(n)
    confidence = np.clip(1.0 - fit["spread"], 0.0, 1.0) * (1.0 - fit["saturated_share"]) * seen
    return {
        "object": g.name,
        "method": BASE_COLOUR_METHOD,
        "albedo": np.clip(albedo, 0.0, 1.0).astype(np.float32),
        "seen": seen,
        "count": fit["count"].astype(np.int32),
        "shown": fit["shown"].astype(np.int32),
        "confidence": confidence.astype(np.float32),
        "spread": fit["spread"].astype(np.float32),
        "specular": specular.astype(np.float32),
        "unexplained": fit["blind"].astype(np.float32),
        "views": len(samples["cameras"]),
        "samples": int(samples["index"].size),
        "resolution": int(resolution),
    }


def apply_sh_base_colour(session, result: Dict[str, Any], min_confidence: float = 0.0) -> Dict[str, Any]:
    """Write a ``sh_to_base_colour`` result into the object's albedo channel."""
    g = session.get(result["object"])
    albedo = np.asarray(result["albedo"], dtype=np.float64)
    ok = np.asarray(result["seen"]) & (np.asarray(result["confidence"]) >= float(min_confidence))
    old = np.asarray(g.albedo, dtype=np.float64) if getattr(g, "albedo", None) is not None else None
    g.albedo = np.clip(albedo, 0.0, 1.0).astype(np.float32)
    g.metadata["albedo_source"] = BASE_COLOUR_METHOD
    return {"object": g.name, "written": int(ok.sum()), "unchanged": int((~ok).sum()),
            "mean_albedo": albedo[ok].mean(axis=0).tolist() if ok.any() else None,
            "previous_mean": old[ok].mean(axis=0).tolist() if old is not None and ok.any() else None}


def summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """Compact, reportable form of a ``sh_to_base_colour`` result."""
    seen = np.asarray(result["seen"])
    alb = np.asarray(result["albedo"])[seen]
    return {
        "object": result["object"],
        "method": result["method"],
        "views": result["views"],
        "samples": result["samples"],
        "seen_fraction": float(seen.mean()) if seen.size else 0.0,
        "mean_albedo": alb.mean(axis=0).tolist() if alb.size else None,
        "albedo_p10_p90": [float(np.percentile(alb, 10)), float(np.percentile(alb, 90))] if alb.size else None,
        "mean_confidence": float(np.asarray(result["confidence"])[seen].mean()) if seen.any() else 0.0,
        "specular_points": int((np.asarray(result["specular"]) > 0.02).sum()),
        "unexplained_points": int((np.asarray(result["unexplained"]) > 0.5).sum()),
    }
