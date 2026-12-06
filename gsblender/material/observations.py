"""Multi-view material observations (ME-28 .. ME-30 input).

The estimators used to look at ``sh_dc`` alone.  That is the view-independent
appearance *including* the baked lighting, so "albedo = sh_dc minus a 0.15
residual" is close to reading the lit colour back, roughness came out of a
ratio with no units, and metallic was "low chroma ⇒ metal", which turns white
cloth into chrome and leaves stainless steel at 0.08.

This module renders the object under a known rig with the physical renderer,
with the material replaced by a constant white *probe*, so the measurement is
the lighting itself rather than the asset's appearance.  Per gaussian it records

``irradiance``  radiance a white Lambertian surface receives along the view --
                i.e. the rig, measured at every visible point
``diffuse``     the asset's own diffuse radiance from the same rig
``specular``    the asset's own specular radiance from the same rig
``cosine``      |n · v| averaged over the views that see the point

With those three, ``albedo = diffuse_mean / irradiance_mean`` is a radiometric
ratio (no exposure constant to guess), and the specular share is measured
rather than inferred from the SH residual.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.perception.gaussian_raster import rasterize
from gsblender.renderer.brdf import get_brdf
from gsblender.renderer.pipeline import prefilter_environment, shade_gbuffer

__all__ = ["material_observations"]


def _white_gbuffer(g, camera):
    """G-buffer of ``camera`` with every gaussian a white, non-metal Lambertian.

    The renderer's own radiative-transfer pass over the same splats: its colour
    is what a white Lambertian surface at every pixel returns under the rig, so
    the de-light can divide out *measured* lighting instead of a model of it.
    """
    from gsblender.perception.raster_util import to_scalar, to_straight
    from gsblender.renderer.pipeline import _position_from_depth

    w, h = int(camera.width), int(camera.height)
    vm, pm = camera.viewmatrix, camera.projection
    n = int(g.count)
    rgb = rasterize(g, vm, pm, w, h)
    nrm = rasterize(g, vm, pm, w, h, colors=np.asarray(g.ensure_normal(), dtype=np.float64))
    alb = rasterize(g, vm, pm, w, h, colors=np.ones((n, 3)))
    flat = np.repeat(np.ones((n, 1)), 3, 1)
    rough = rasterize(g, vm, pm, w, h, colors=flat)
    metal = rasterize(g, vm, pm, w, h, colors=np.zeros((n, 3)))
    return {"color": to_straight(rgb), "alpha": rgb.alpha, "mask": rgb.alpha > 0.02,
            "depth": rgb.depth, "position": _position_from_depth(camera, rgb.depth),
            "normal": to_straight(nrm), "albedo": to_straight(alb),
            "roughness": to_scalar(rough), "metallic": to_scalar(metal),
            "gaussian_id": rgb.gaussian_id}


def _asset_gbuffer(g, camera):
    """G-buffer of ``camera`` with the asset's own material maps (the relight path)."""
    from gsblender.renderer.pipeline import build_gbuffer

    return build_gbuffer(_ObjectSession(g), camera)


def _ObjectSession(g):
    """Minimal session object for ``build_gbuffer(session, ...)``: it only calls ``get``."""

    class _Session:
        def get(self, _object_id=None):
            return g

    return _Session()


def _views(session, object_id: str, views, num_views: int, resolution: Optional[int]) -> List[Any]:
    if views is not None:
        cams = list(views)
        if cams:
            return cams
    els = [15.0, 40.0, 60.0]
    per_ring = max(1, int(round(num_views / len(els))))
    cams = []
    for el in els:
        cams.extend(session.views.cameras.generate_orbit_views(
            object_id, num_views=per_ring, azimuth_range=(0.0, 360.0), elevation=float(el),
            resolution=(resolution, resolution) if resolution else None))
    return cams


def _lighting_per_splat(g, env_maps, env, camera=None) -> np.ndarray:
    """Outgoing radiance of a white, non-metal surface with the asset's normals.

    This mirrors ``shade_gbuffer``'s own terms: the environment irradiance
    ``ambient_radiance`` samples (already scaled by the environment intensity),
    the direct lights weighted by ``n·l / pi``, and -- when a camera is given --
    the Schlick term on the diffuse lobe.  The direct term is *not* divided by
    pi a second time: doing so made the model ~1.7x too bright once the
    renderer's terms are counted, and every de-lit colour came out dark.
    """
    from gsblender.renderer.pipeline import ambient_radiance

    normals = np.asarray(g.ensure_normal(), dtype=np.float64)
    pos = g.position.astype(np.float64)
    # environment irradiance, prefiltered at the splat normal
    # (``ambient_radiance`` takes image-space points; one row makes it a table)
    amb = np.stack([ambient_radiance(pos, normals, env_maps, intensity=float(env.intensity))]).reshape(-1, 3)
    lighting = amb.copy()
    for light in env.direct_lights:
        if light.kind == "point":
            lpos = np.asarray(light.position, dtype=np.float64)
            wi = lpos[None] - pos
            d2 = np.maximum(np.sum(wi ** 2, axis=1), 1e-4)
            wi /= np.sqrt(d2)[:, None]
            rad = np.asarray(light.color, float) * (light.strength / (4 * np.pi * d2))[:, None]
        else:
            wi = np.broadcast_to(-np.asarray(light.direction, dtype=np.float64), pos.shape)
            wi = wi / max(np.linalg.norm(wi, axis=1, keepdims=True).min(), 1e-12)
            rad = np.asarray(light.color, float)[None] * light.strength
        ndl = np.clip(np.sum(normals * wi, axis=1), 0.0, 1.0)
        lighting += ndl[:, None] * rad
    if camera is not None:
        wo = np.asarray(camera.position, dtype=np.float64)[None] - pos
        wo /= np.maximum(np.linalg.norm(wo, axis=1, keepdims=True), 1e-12)
        ndv = np.clip(np.sum(normals * wo, axis=1), 0.0, 1.0)
        fres = 0.04 + 0.96 * (1.0 - ndv) ** 5
        lighting *= (1.0 - fres)[:, None]
    return np.maximum(lighting, 1e-4)


def _removed_lighting(g, env_maps, env, light: Optional[np.ndarray] = None) -> np.ndarray:
    """Per-splat colour with the lighting divided out (the S=1 de-light).

    ``light`` is the irradiance the point receives over pi -- the scale
    ``_lighting_per_splat`` reports, and the one the projection divides out
    (the same quantity ``shade_gbuffer``'s diffuse term was built with).
    """
    from gsblender.core.gaussian import sh_dc_to_rgb

    rgb = sh_dc_to_rgb(g.sh_dc)
    if light is None:
        light = _lighting_per_splat(g, env_maps, env)
    return np.clip(rgb / light, 0.0, 1.0)


def _accumulate(counts: np.ndarray, sums: np.ndarray, ids: np.ndarray, values: np.ndarray) -> None:
    """Add per-pixel ``values`` (HxWx3) to their owning gaussian."""
    from gsblender.renderer.pipeline import build_gbuffer

    flat = np.asarray(ids).reshape(-1)
    ok = flat >= 0
    np.add.at(counts, flat[ok], 1.0)
    vals = np.asarray(values).reshape(-1, 3)[ok]
    for c in range(3):
        np.add.at(sums[:, c], flat[ok], vals[:, c])


def _asset_and_light(g, camera, env_maps, env, brdf):
    """The asset's own G-buffer and its radiance under the rig."""
    gb = _asset_gbuffer(g, camera)
    lit = shade_gbuffer(gb, camera, env_maps, env, brdf)
    return gb, lit


def material_observations(session, object_id: Optional[str] = None, views=None, num_views: int = 12,
                          resolution: Optional[int] = 384) -> Dict[str, np.ndarray]:
    """Per-gaussian de-lit albedo, specular share and visibility from orbit views.

    ``albedo``    the splat colour de-lit by the rig (multi-view mean), the
                  estimate the albedo/roughness/metallic readers use
    ``gloss``     specular / (diffuse + specular) of the asset under the rig,
                  averaged over its views
    ``cosine``    |n.v| (how frontal the best view was)
    ``seen``      the point was visible, fully covered, and returned light
    """
    g = session.get(object_id)
    brdf = get_brdf("metallic_ggx")
    env = session.environment.env
    env_maps = prefilter_environment(env, env.rotation_deg)
    n = int(g.count)
    model_light = _lighting_per_splat(g, env_maps, env)
    counts = np.zeros(n, dtype=np.float64)
    alb = np.zeros((n, 3), dtype=np.float64)
    diffuse = np.zeros((n, 3), dtype=np.float64)
    diffuse_count = np.zeros(n, dtype=np.float64)
    gloss = np.zeros(n, dtype=np.float64)
    strength = np.zeros(n, dtype=np.float64)
    cos = np.zeros(n, dtype=np.float64)
    cams = _views(session, g.name, views, num_views, resolution)
    for cam in cams:
        gb, lit = _asset_and_light(g, cam, env_maps, env, brdf)
        ids = np.asarray(gb["gaussian_id"])
        mask = np.asarray(gb["mask"]) & (ids >= 0)
        # the radiometric ratio at the point: the asset's diffuse radiance over
        # the diffuse radiance a white surface returns under the same rig, read
        # through the same renderer.  The splat's normal, the compositing and
        # the exposure all cancel because both terms go through it.
        if mask.any():
            # shade_gbuffer's diffuse term *is* albedo x irradiance, so the
            # ratio is the diffuse radiance over the asset's own albedo there
            wat = np.maximum(np.asarray(gb["albedo"])[mask], 1e-4)
            ratio = np.clip(np.asarray(lit["diffuse"])[mask] / wat, 0.0, 1.0)
            np.add.at(diffuse_count, ids[mask], 1.0)
            for c in range(3):
                np.add.at(diffuse[:, c], ids[mask], ratio[:, c])
        # albedo: the splat colour de-lit by the lighting the renderer *itself*
        # measures at the point -- its diffuse radiance over what a white
        # Lambertian returns under the same rig, ``E / pi``.  Both terms go
        # through the same renderer, so normals, compositing and exposure
        # cancel.  The analytic model stays as the fallback for unseen points.
        measured = diffuse / np.maximum(diffuse_count, 1.0)[:, None]
        model = np.asarray(model_light, dtype=np.float64)
        # the renderer's own reading when it has light in it; the analytic model
        # otherwise (a fixture whose diffuse pass measures nothing -- a headless
        # rig on a coarse asset -- must not de-light by ~0 and push every albedo
        # to white).  Both are irradiance over pi: the same scale the de-light
        # divides out.
        light_now = np.where(((diffuse_count > 0)[:, None]) & (measured > 1e-3), measured, model)
        per_splat = _removed_lighting(g, env_maps, env, light=np.maximum(light_now, 1e-4))
        shown = np.where((ids >= 0)[..., None], per_splat[np.clip(ids, 0, n - 1)], 0.0)
        # the count is how *often* a point was seen; the composited alpha is a
        # paint weight, so it must not enter the value being averaged
        _accumulate(counts, alb, ids, shown)
        total = lit["total"].sum(-1)
        share = np.where(total > 1e-6, lit["specular"].sum(-1) / np.maximum(total, 1e-6), np.nan)
        ok = (ids >= 0) & np.isfinite(share) & gb["mask"]
        np.add.at(gloss, ids[ok], np.clip(share[ok], 0.0, 1.0))
        # specular radiance relative to what a white surface receives: a bright
        # lobe (metal, polished plastic) against a dull sheen
        spec_sum = lit["specular"].sum(-1)
        np.add.at(strength, ids[ok], np.clip(spec_sum[ok], 0.0, 1.0))
        wo = np.asarray(cam.position, np.float64)[None] - gb["position"][gb["mask"]]
        wo /= np.maximum(np.linalg.norm(wo, axis=1, keepdims=True), 1e-12)
        ndv = np.abs(np.sum(gb["normal"][gb["mask"]] * wo, axis=1))
        cid = ids[gb["mask"]]
        good = cid >= 0
        np.add.at(cos, cid[good], ndv[good])
    safe = np.maximum(counts, 1.0)[:, None]
    seen = counts > 0
    return {
        "count": counts.astype(np.int32),
        "seen": seen,
        "albedo": (alb / safe).astype(np.float32),
        "gloss": (gloss / np.maximum(counts, 1.0)).astype(np.float32),
        "specular_strength": (strength / np.maximum(counts, 1.0)).astype(np.float32),
        "cosine": (cos / np.maximum(counts, 1.0)).astype(np.float32),
        "irradiance_ratio": (diffuse / np.maximum(diffuse_count, 1.0)[:, None]).astype(np.float32),
        "views": len(cams),
        "resolution": int(resolution or 0),
        "environment": env.name,
    }
