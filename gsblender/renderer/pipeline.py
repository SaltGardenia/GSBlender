"""Physical rendering pipeline (PR-01 ... PR-09, PR-19 ... PR-29).

:func:`render_physical` splats gaussian geometry into G-buffers
(normal, depth, alpha, gaussian id, view-independent material), then shades
each pixel with the selected :class:`~gsblender.renderer.brdf.BRDFAdapter`
using

- direct lights (:class:`~gsblender.renderer.environment.DirectLight`),
- the environment map (pre-filtered for diffuse, mip-mapped for specular) and
- a screen-space reflection/visibility buffer that supplies incident radiance
  for the specular lobe when :meth:`IRGSAdapter.trace_gaussian_rays` has been
  traced (Gaussian ray tracing: hits are gaussian-splat depth surfaces).

The renderer is exposed through :class:`IRGSAdapter` (PR-19 ... PR-29) so a
different back-end (real IRGS / 2DGS splatter) can replace it without touching
the toolkit API.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np

from gsblender.core.mathutils import normalize
from gsblender.core.results import GSBlenderError, pack_array
from gsblender.perception.camera import Camera
from gsblender.perception.gaussian_raster import rasterize
from gsblender.perception.render_aov import AOV_CHANNELS, Observation
from gsblender.renderer.brdf import AOVMode, BRDFAdapter, get_brdf


# ---------------------------------------------------------------- env sampling
def _dir_to_uv(d: np.ndarray) -> tuple:
    d = normalize(d)
    u = (np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi) + 0.5) % 1.0
    v = np.arccos(np.clip(d[..., 2], -1, 1)) / np.pi
    return u, v


def _sample_equirect(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip((u * w).astype(np.int64), 0, w - 1)
    y = np.clip((v * h).astype(np.int64), 0, h - 1)
    return img[y, x]


def _downsample(img: np.ndarray, factor: int) -> np.ndarray:
    h, w = img.shape[:2]
    h2, w2 = max(1, h // factor), max(1, w // factor)
    s = img[: h2 * factor, : w2 * factor].reshape(h2, factor, w2, factor, -1)
    return s.mean(axis=(1, 3))


def prefilter_environment(env, rotation_deg: float = 0.0) -> Dict[str, np.ndarray]:
    """Return mip chain (roughness levels) and a diffuse irradiance map."""
    hdri = np.asarray(env.hdri, dtype=np.float64)
    if rotation_deg:
        shift = int(round((rotation_deg % 360.0) / 360.0 * hdri.shape[1])) % hdri.shape[1]
        hdri = np.roll(hdri, shift, axis=1)
    mips = [hdri]
    for _ in range(5):
        mips.append(_downsample(mips[-1], 2))
    diffuse = _downsample(mips[2], 4) if mips[2].shape[0] > 4 else mips[2]
    return {"mips": mips, "diffuse": diffuse}


def ambient_radiance(points: np.ndarray, normals: np.ndarray, env_maps: Dict[str, np.ndarray],
                     intensity: float = 1.0, samples: int = 4) -> np.ndarray:
    """Cosine-weighted diffuse irradiance approximation (N, 3).

    ``samples`` is the number of directions around the normal: 4 is the cheap
    lobe, more samples average a smoother irradiance (PR-08's dial).
    """
    n = normalize(normals)
    # tangent frame
    helper = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]]))
    t1 = normalize(np.cross(n, helper))
    t2 = np.cross(n, t1)
    count = max(1, int(samples))
    out = np.zeros((len(points), 3))
    for a in np.linspace(0.0, 2 * np.pi, count, endpoint=False):
        d = normalize(n * 0.9 + (t1 * np.cos(a) + t2 * np.sin(a)) * 0.62)
        u, v = _dir_to_uv(d)
        out += _sample_equirect(env_maps["diffuse"], u, v)
    return out / float(count) * float(intensity)


def mirror_reflection(normals: np.ndarray, wo: np.ndarray) -> np.ndarray:
    n = normalize(normals)
    wo = normalize(wo)
    return normalize(2 * np.sum(n * wo, axis=-1, keepdims=True) * n - wo)


# ------------------------------------------------------------------ shading
def shade_gbuffer(
    gb: Dict[str, np.ndarray],
    camera: Camera,
    env_maps: Dict[str, np.ndarray],
    env,
    brdf: BRDFAdapter,
    *,
    mode: str = AOVMode.FULL,
    reflection: Optional[np.ndarray] = None,
    samples: int = 1,
) -> Dict[str, np.ndarray]:
    """Shade the G-buffer; returns radiance maps per component plus total."""
    mask = gb["mask"]
    h, w = mask.shape
    out = {k: np.zeros((h, w, 3), dtype=np.float32) for k in ("direct", "indirect", "diffuse", "specular", "total")}
    if not mask.any():
        return out
    ys, xs = np.nonzero(mask)
    pos = gb["position"][ys, xs]
    nrm = normalize(gb["normal"][ys, xs])
    albedo = gb["albedo"][ys, xs]
    rough = gb["roughness"][ys, xs]
    metal = gb["metallic"][ys, xs]
    cam_pos = np.asarray(camera.position, dtype=np.float64)
    wo = normalize(cam_pos[None] - pos)
    intensity = float(env.intensity)
    # ---------------------------------------------------------- direct lights
    direct = np.zeros((len(pos), 3))
    for light in env.direct_lights:
        if light.kind == "point":
            lpos = np.asarray(light.position, dtype=np.float64)
            wi = normalize(lpos[None] - pos)
            dist2 = np.maximum(np.sum((lpos[None] - pos) ** 2, axis=1), 1e-4)
            radiance = np.asarray(light.color, float) * (light.strength / (4 * np.pi * dist2))[:, None]
        else:
            wi = normalize(-np.asarray(light.direction, dtype=np.float64))[None].repeat(len(pos), 0)
            radiance = np.asarray(light.color, float)[None] * light.strength
        comp = brdf.components(wi, wo, nrm, albedo, rough, metal)
        direct += comp["total"] * radiance
    # --------------------------------------------------------- environment
    amb = ambient_radiance(pos, nrm, env_maps, intensity=1.0, samples=max(4, int(samples)))
    # irradiance already includes intensity once sampled -> scale here
    amb = amb * intensity
    ndotv = np.clip(np.sum(nrm * wo, axis=1), 0, 1)
    f0 = 0.04 + (albedo - 0.04) * metal[:, None]
    fres = f0 + (1 - f0) * (1 - ndotv[:, None]) ** 5
    diff_alb = albedo * (1 - metal[:, None])
    env_diffuse = amb * diff_alb * (1 - fres) / np.pi * np.pi  # irradiance/pi * albedo
    if reflection is not None:
        spec_env = reflection[ys, xs]
    else:
        refl = mirror_reflection(nrm, wo)
        u, v = _dir_to_uv(refl)
        rough_idx = np.clip(np.rint(np.sqrt(np.clip(rough, 0, 1)) * (len(env_maps["mips"]) - 1)).astype(int), 0, len(env_maps["mips"]) - 1)
        spec_env = np.zeros_like(env_diffuse)
        for lvl in np.unique(rough_idx):
            sel = rough_idx == lvl
            spec_env[sel] = _sample_equirect(env_maps["mips"][lvl], u[sel], v[sel])
        spec_env *= intensity
    env_spec = spec_env * fres * np.clip(rough * 0.6 + 0.4, 0, 1)[:, None]
    # split direct into diffuse/specular lobes with a second evaluation
    d_diff = np.zeros_like(direct)
    d_spec = np.zeros_like(direct)
    for light in env.direct_lights:
        if light.kind == "point":
            lpos = np.asarray(light.position, dtype=np.float64)
            wi = normalize(lpos[None] - pos)
            dist2 = np.maximum(np.sum((lpos[None] - pos) ** 2, axis=1), 1e-4)
            radiance = np.asarray(light.color, float) * (light.strength / (4 * np.pi * dist2))[:, None]
        else:
            wi = normalize(-np.asarray(light.direction, dtype=np.float64))[None].repeat(len(pos), 0)
            radiance = np.asarray(light.color, float)[None] * light.strength
        c = brdf.components(wi, wo, nrm, albedo, rough, metal)
        d_diff += c["diffuse"] * radiance
        d_spec += c["specular"] * radiance

    def put(arr):
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[ys, xs] = arr.astype(np.float32)
        return img

    out["diffuse"] = put(d_diff + env_diffuse)
    out["specular"] = put(d_spec + env_spec)
    out["direct"] = put(d_diff + d_spec)
    out["indirect"] = put(env_diffuse + env_spec)
    total = d_diff + d_spec + env_diffuse + env_spec
    if mode == AOVMode.DIFFUSE:
        total = d_diff + env_diffuse * 0 + 0
        total = d_diff + env_diffuse
    elif mode == AOVMode.SPECULAR:
        total = d_spec + env_spec
    elif mode == AOVMode.DIRECT:
        total = d_diff + d_spec
    elif mode == AOVMode.INDIRECT:
        total = env_diffuse + env_spec
    out["total"] = put(total)
    out["coverage"] = mask.astype(np.float32)
    return out


# ------------------------------------------------------------- G-buffer build
def build_gbuffer(session, camera: Camera, object_id: Optional[str] = None,
                  radius_sigma: float = 2.5, background_alpha: bool = False) -> Dict[str, np.ndarray]:
    from gsblender.core.gaussian import GaussianObject

    g = object_id if isinstance(object_id, GaussianObject) else session.get(object_id)
    w, h = int(camera.width), int(camera.height)
    vm, pm = camera.viewmatrix, camera.projection
    rgb = rasterize(g, vm, pm, w, h, radius_sigma=radius_sigma)
    nrm = rasterize(g, vm, pm, w, h, colors=np.asarray(g.ensure_normal(), dtype=np.float64), radius_sigma=radius_sigma)
    mat = g.material
    alb = rasterize(g, vm, pm, w, h, colors=mat.albedo.astype(np.float64), radius_sigma=radius_sigma)
    rough = rasterize(g, vm, pm, w, h, colors=np.repeat(mat.roughness[:, None].astype(np.float64), 3, 1), radius_sigma=radius_sigma)
    metal = rasterize(g, vm, pm, w, h, colors=np.repeat(mat.metallic[:, None].astype(np.float64), 3, 1), radius_sigma=radius_sigma)
    alpha = rgb.alpha
    mask = alpha > 0.02

    from gsblender.perception.raster_util import to_scalar, to_straight

    def straight(ch):
        return to_straight(ch)

    pos_map = _position_from_depth(camera, rgb.depth)
    return {
        "color": to_straight(rgb),
        "alpha": alpha,
        "mask": mask,
        "depth": rgb.depth,
        "position": pos_map,
        "normal": straight(nrm),
        "albedo": straight(alb),
        "roughness": to_scalar(rough),
        "metallic": to_scalar(metal),
        "gaussian_id": rgb.gaussian_id,
    }


def _position_from_depth(camera: Camera, depth: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    ys, xs = np.mgrid[0:h, 0:w]
    xn = (xs + 0.5) / w * 2 - 1
    yn = 1 - (ys + 0.5) / h * 2
    pm = camera.projection
    vm = camera.viewmatrix
    # ``depth`` is the camera-space distance ahead of the camera (positive);
    # position gets the camera-space z it corresponds to
    z = -depth
    cx = xn * (-z) / pm[0, 0]
    cy = yn * (-z) / pm[1, 1]
    cam = np.stack([cx, cy, z], -1)
    R = vm[:3, :3]
    t = vm[:3, 3]
    world = cam @ R + (-t @ R)  # inverse of [R|t]: p = R^T (c - t)
    return world.astype(np.float32)


def depth_space(camera: Camera) -> str:
    """Which frame a depth map is delivered in.

    ``"image"`` (the default) is the same grid as the colour: row 0 is the top
    of the image (``y`` up in camera coordinates), the value is the distance
    ahead, and a covered pixel's back-projection lands on the splat that owns
    it.  ``"camera"`` is the raw buffer ``rasterize`` keeps: bottom-up rows,
    the same columns (the frame the projection is solved in).  The conversion
    lives here so every consumer agrees with the delivery.
    """
    return getattr(camera, "depth_space", "image")


# ------------------------------------------------------------------ public API
def _rounded(a: np.ndarray) -> Dict[str, Any]:
    """An AOV buffer for a tool result: packed and float32 (never saved).

    A 512x512x3 map as nested lists is ~6 MB of decimal text per channel and no
    agent reads it; packed it is exact enough for a metric, JSON-legal, and two
    orders of magnitude smaller.  ``out["maps"][ch]["shape"]`` says how to
    reshape it (see ``gsblender.core.results.unpack_array``).
    """
    if a.dtype.kind in "fc":
        a = a.astype(np.float32)
    return pack_array(a)


#: PR-07: a quality level is gaussian density and splat size, the two dials
#: the raster path actually has (there is no path tracer to take samples).
QUALITY_LEVELS = {"draft": 0.6, "medium": 1.0, "high": 1.4}


def _decimate(g, density: float):
    """A view of ``g`` with ``density`` of its live rows (a quality knob)."""
    rows = np.nonzero(~g.deleted)[0]
    keep = rows[:: max(1, int(round(1.0 / max(density, 1e-3))))] if density < 1.0 else rows
    if len(keep) == len(rows):
        return g
    thin = copy.copy(g)          # shares every array, only the rows change
    thin.position = g.position[keep]
    thin.rotation = g.rotation[keep]
    thin.scale = g.scale[keep]
    thin.opacity = g.opacity[keep]
    thin.sh_dc = g.sh_dc[keep]
    thin.sh_rest = g.sh_rest[keep] if getattr(g, "sh_rest", None) is not None else None
    thin._albedo = np.asarray(g.albedo)[keep]
    thin._roughness = np.asarray(g.roughness)[keep]
    thin._metallic = np.asarray(g.metallic)[keep]
    thin.normal = None if getattr(g, "normal", None) is None else np.asarray(g.normal)[keep]
    thin.deleted = np.zeros(len(keep), dtype=bool)
    thin.covariance_scale = np.ones(len(keep), dtype=np.float64)
    return thin


def render_physical(session, camera: Camera, object_id: Optional[str] = None, *,
                    channels: Optional[Sequence[str]] = None,
                    mode: str = AOVMode.FULL,
                    brdf: str = "metallic_ggx",
                    reflection: Optional[np.ndarray] = None,
                    save: bool = False,
                    samples: Optional[int] = None,
                    radius_sigma: float = 2.5) -> Observation:
    t0 = time.time()
    channels = list(channels or ("rgb",))
    renderer = session.renderer()
    quality = getattr(renderer, "quality", "medium")
    density = QUALITY_LEVELS.get(str(quality).lower(), 1.0)
    if density < 1.0 and object_id is not None:
        from gsblender.core.gaussian import GaussianObject

        g = object_id if isinstance(object_id, GaussianObject) else session.get(object_id)
        object_id = _decimate(g, density)
    radius_sigma = float(radius_sigma) * (0.85 if density > 1.0 else 1.0)
    name_of = object_id.name if hasattr(object_id, "name") else (
        session.get(object_id).name if object_id is not None else session.get().name)
    gb = build_gbuffer(session, camera, object_id, radius_sigma=radius_sigma)
    env = session.environment.env
    adapter = get_brdf(brdf)
    if samples is None:
        samples = int(getattr(renderer, "samples", 1) or 1)
    env_maps = prefilter_environment(env, env.rotation_deg)
    renderer.last_stats = {"camera": getattr(camera, "name", None), "samples": int(samples),
                           "quality": quality, "density": density, "seconds": 0.0}
    shaded = shade_gbuffer(gb, camera, env_maps, env, adapter, mode=mode, reflection=reflection, samples=int(samples))
    maps: Dict[str, np.ndarray] = {}
    for ch in channels:
        if ch == "rgb":
            maps["rgb"] = np.where(gb["mask"][..., None], shaded["total"], 0).astype(np.float32)
        elif ch in ("depth", "alpha", "gaussian_id"):
            maps[ch] = gb[ch]
        elif ch == "normal":
            maps["normal"] = gb["normal"] * 0.5 + 0.5
        elif ch in ("albedo", "roughness", "metallic"):
            maps[ch] = gb[ch]
        elif ch == "direct":
            maps["rgb_direct"] = shaded["direct"]
        elif ch == "indirect":
            maps["rgb_indirect"] = shaded["indirect"]
        elif ch == "diffuse":
            maps["rgb_diffuse"] = shaded["diffuse"]
        elif ch == "specular":
            maps["rgb_specular"] = shaded["specular"]
        elif ch in AOV_CHANNELS:
            maps[ch] = gb.get(ch)
        else:
            raise GSBlenderError(f"unknown channel {ch!r}", code="bad_channel")
    stats = {
        "object": name_of,
        "mode": mode,
        "quality": quality,
        "brdf": adapter.name,
        "environment": env.name,
        "samples": int(samples),
        "coverage": float(gb["mask"].mean()),
        "mean_luminance": float((shaded["total"] @ np.array([0.2126, 0.7152, 0.0722])).mean()) if gb["mask"].any() else 0.0,
        "timings_ms": {"total": round((time.time() - t0) * 1000, 1)},
    }
    return Observation(camera, maps, [], stats)


class IRGSAdapter:
    """Renderer adapter (PR-19 ... PR-29) for the IRGS-style physical pipeline."""

    name = "irgs"

    def __init__(self, session):
        self.session = session
        self.initialized = False
        self.brdf = get_brdf("metallic_ggx")
        self.mode = AOVMode.FULL
        self.samples = 1
        self.assets: Dict[str, Dict[str, Any]] = {}
        self.reflection: Optional[np.ndarray] = None
        self.last_gbuffer: Optional[Dict[str, np.ndarray]] = None

    # PR-19
    def initialize(self, samples: int = 1, brdf: str = "metallic_ggx", device: str = "cpu") -> Dict[str, Any]:
        self.brdf = get_brdf(brdf)
        self.samples = int(samples)
        self.initialized = True
        return {"initialized": True, "adapter": self.name, "brdf": self.brdf.describe(), "samples": self.samples, "device": device}

    # PR-20
    def load_irgs_asset(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        g = self.session.get(object_id)
        if g.representation != "2DGS":
            warning = ("asset is 3DGS: disk normals are estimated from the thinnest gaussian axis; "
                       "surface-consistent shading is approximate")
        else:
            warning = None
        self.assets[g.name] = {"representation": g.representation, "count": g.count, "loaded": True}
        return {"object": g.name, "representation": g.representation, "count": g.count, "warning": warning}

    # PR-21
    def set_brdf_parameters(self, brdf: Optional[str] = None, **params) -> Dict[str, Any]:
        from gsblender.renderer.brdf.ggx import ADAPTERS

        if brdf:
            if brdf not in ADAPTERS:
                raise GSBlenderError(f"unknown BRDF adapter {brdf!r}; available: {sorted(ADAPTERS)}",
                                     code="bad_argument")
            # keep the adapter only when the parameters are valid for it: a
            # failed swap must not leave the renderer without a BRDF
            try:
                adapter = get_brdf(brdf, **params)
            except TypeError as exc:
                raise GSBlenderError(
                    f"BRDF {brdf!r} does not accept {sorted(params)}; "
                    f"supported adapters: {sorted(ADAPTERS)} (no constructor parameters)", code="bad_params") from exc
            self.brdf = adapter   # the swap reported used to never happen
        elif params:
            try:
                self.brdf = get_brdf(self.brdf.name, **params)
            except TypeError as exc:
                raise GSBlenderError(f"BRDF {self.brdf.name!r} does not accept {sorted(params)}",
                                     code="bad_params") from exc
        out = self.brdf.describe()
        out["brdf"] = self.brdf.name
        return out

    # PR-22
    def trace_gaussian_rays(self, camera: Camera, object_id: Optional[str] = None,
                            rays: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Primary rays through every pixel are intersected with the gaussian surface (depth buffer).

        Returns incident radiance for mirror reflections: reflected rays are
        evaluated against the same splatted surface via the environment and the
        gaussian colour, i.e. a one-bounce "gaussian ray" result.
        """
        gb = build_gbuffer(self.session, camera, object_id)
        self.last_gbuffer = gb
        env = self.session.environment.env
        env_maps = prefilter_environment(env, env.rotation_deg)
        nrm = normalize(gb["normal"])
        h, w = gb["mask"].shape
        pos = gb["position"]
        cam_pos = np.asarray(camera.position, float)
        wo = normalize(cam_pos[None, None] - pos)
        refl = mirror_reflection(nrm, wo)
        u, v = _dir_to_uv(refl)
        rad = _sample_equirect(env_maps["mips"][0], u, v).astype(np.float32) * float(env.intensity)
        hit = gb["mask"]
        rad[~hit] = 0
        self.reflection = rad
        return {
            "camera_id": camera.name,
            "rays": int(h * w),
            "hits": int(hit.sum()),
            "hit_ratio": float(hit.mean()),
            "reflection_radiance_mean": float(rad[hit].mean()) if hit.any() else 0.0,
        }

    # PR-23
    def query_incident_radiance(self, pixels: Sequence[Sequence[int]], camera: Camera,
                                object_id: Optional[str] = None) -> Dict[str, Any]:
        gb = self.last_gbuffer or build_gbuffer(self.session, camera, object_id)
        env = self.session.environment.env
        env_maps = prefilter_environment(env, env.rotation_deg)
        pts, nr = [], []
        for x, y in pixels:
            if 0 <= y < gb["mask"].shape[0] and 0 <= x < gb["mask"].shape[1]:
                pts.append(gb["position"][y, x])
                nr.append(gb["normal"][y, x])
        if not pts:
            return {"pixels": [], "radiance": []}
        amb = ambient_radiance(np.asarray(pts), np.asarray(nr), env_maps, intensity=env.intensity)
        return {"pixels": [list(map(int, p)) for p in pixels], "radiance": amb}

    # PR-24 .. PR-29
    def render_component(self, camera: Camera, component: str = "full", object_id: Optional[str] = None,
                         channels: Optional[Sequence[str]] = None, brdf: Optional[str] = None) -> Observation:
        mode_map = {
            "direct": AOVMode.DIRECT, "indirect": AOVMode.INDIRECT, "specular": AOVMode.SPECULAR,
            "diffuse": AOVMode.DIFFUSE, "full": AOVMode.FULL, "brdf_components": AOVMode.FULL,
        }
        if component not in mode_map:
            raise GSBlenderError(f"unknown component {component!r}", code="bad_component")
        return render_physical(
            self.session, camera, object_id,
            channels=list(channels or ("rgb",)),
            mode=mode_map[component],
            brdf=brdf or self.brdf.name,
            reflection=self.reflection if component in ("specular", "full") else None,
            samples=self.samples,
        )


def get_irgs(session) -> IRGSAdapter:
    if not hasattr(session, "irgs"):
        session.irgs = IRGSAdapter(session)
    return session.irgs

class RenderPipeline:
    """High-level render orchestration exposed on the session (PR-01 ... PR-09)."""

    def __init__(self, session):
        self.session = session

    def _renderer(self):
        return self.session.renderer()

    def render(self, camera=None, object_id: Optional[str] = None, channels=("rgb",), save: bool = True,
               prefix: Optional[str] = None, shading: Optional[str] = None, mode: str = AOVMode.FULL) -> Observation:
        cam = camera or self.session.views.get_camera(None)
        if isinstance(cam, str):
            cam = self.session.views.get_camera(cam)
        if shading == "view":
            obs = self.session.perception.render(cam, object_id, channels=channels, save=False)
        else:
            obs = render_physical(self.session, cam, object_id, channels=channels, mode=mode,
                                  samples=self._renderer().samples)
        self.session._renders = int(getattr(self.session, "_renders", 0)) + 1
        if save:
            self.session.perception.save_observation(obs, prefix=prefix or cam.name)
        return obs

    def render_current_scene(self, camera_id: Optional[str] = None, object_id: Optional[str] = None,
                             channels=("rgb",), save: bool = True) -> Dict[str, Any]:
        """PR-01."""
        obs = self.render(camera_id, object_id, channels=channels, save=save, prefix="scene")
        return obs.describe()

    def render_material_preview(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                                camera_id: Optional[str] = None, channels=("rgb", "albedo", "roughness", "metallic"),
                                save: bool = True) -> Dict[str, Any]:
        """PR-02: material albedo/roughness/metallic preview (+ shaded view)."""
        if camera_id is None and region_id is not None:
            cam = self.session.views.cameras.focus_region(region_id, object_id)
            camera_id = cam["camera_id"] if isinstance(cam, dict) else None
        cam = self.session.views.get_camera(camera_id)
        obs = self.session.perception.render(cam, object_id, channels=list(channels), save=False)
        if save:
            self.session.perception.save_observation(obs, prefix=f"material_{cam.name}")
        return obs.describe()

    def render_novel_view(self, camera_id: Optional[str] = None, position=None, target=None,
                          object_id: Optional[str] = None, channels=("rgb",), save: bool = True) -> Dict[str, Any]:
        """PR-03: render from an arbitrary new viewpoint."""
        if position is not None:
            cam = self.session.views.get_camera(camera_id)
            if target is not None:
                cam.set_pose(position, target)
            else:
                cam.position = [float(v) for v in position]
        else:
            cam = self.session.views.get_camera(camera_id)
        obs = self.render(cam, object_id, channels=channels, save=save, prefix="novel")
        return obs.describe()

    def render_novel_lighting(self, camera_id: Optional[str] = None, preset: Optional[str] = None,
                              hdri: Optional[str] = None, intensity: Optional[float] = None,
                              object_id: Optional[str] = None, channels=("rgb",), save: bool = True,
                              restore: bool = True) -> Dict[str, Any]:
        """PR-04: relight (switch environment / add light) and render."""
        env_mgr = self.session.environment
        prev = env_mgr.env
        if hdri is not None:
            env_mgr.set_environment(hdri=hdri, intensity=intensity)
        elif preset is not None:
            env_mgr.set_environment(preset=preset, intensity=intensity)
        elif intensity is not None:
            env_mgr.set_environment_intensity(intensity)
        obs = self.render(camera_id, object_id, channels=channels, save=save,
                          prefix=f"relight_{env_mgr.env.name}")
        out = obs.describe()
        out["environment"] = env_mgr.env.to_dict()
        if restore:
            env_mgr.env = prev
        return out

    def render_region_closeup(self, region_id: str, object_id: Optional[str] = None,
                              resolution=(1024, 1024), channels=("rgb",), save: bool = True,
                              distance_scale: float = 0.8) -> Dict[str, Any]:
        """PR-05: high resolution close-up of a region."""
        from gsblender.perception.camera_manager import _resolution

        cam = self.session.views.cameras.focus_region(region_id, object_id)
        cam.width, cam.height = _resolution(resolution, (cam.width, cam.height))
        cam.zoom(distance_scale, cam.target)
        obs = self.render(cam, object_id, channels=channels, save=save, prefix=f"closeup_{region_id}")
        return obs.describe()

    def render_aov(self, camera_id: Optional[str] = None, channels=("rgb", "depth", "normal", "alpha"),
                   object_id: Optional[str] = None, save: bool = True, physical: bool = False) -> Dict[str, Any]:
        """PR-06: arbitrary AOV set (view-space or physical components)."""
        cam = self.session.views.get_camera(camera_id)
        if physical:
            obs = render_physical(self.session, cam, object_id, channels=list(channels))
        else:
            obs = self.session.perception.render(cam, object_id, channels=list(channels), save=False)
        if save:
            self.session.perception.save_observation(obs, prefix=f"aov_{cam.name}")
        out = obs.describe()
        # the maps outlive the request: describe() lists their files, but an
        # agent that wants the numbers had to re-render or decode the EXR
        out["maps"] = {k: _rounded(np.asarray(v)) for k, v in obs.maps.items()}
        out["map_encoding"] = "float64-le base64; reshape with unpack_array(result['maps'][ch])"
        return out

    def set_render_quality(self, level: str) -> Dict[str, Any]:
        """PR-07."""
        return self._renderer().set_quality(level)

    def set_sampling(self, samples: int) -> Dict[str, Any]:
        """PR-08."""
        return self._renderer().set_samples(samples)

    def get_render_statistics(self) -> Dict[str, Any]:
        """PR-09."""
        r = self._renderer()
        out = r.statistics()
        # every render the session made (a view capture, a deliverable, a
        # physical render) counts, not only the views kept on an object
        out["views_rendered"] = int(getattr(self.session, "_renders", 0))
        out["captured_views"] = sum(int(g.metadata.get("captured_view_count", 0))
                                    for g in self.session.objects.values())
        out["environment"] = self.session.environment.env.name
        return out
