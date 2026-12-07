"""Environment lighting: HDRI / studio / outdoor presets, direct lights (PR-10 ... PR-18).

The environment is described by an equirectangular radiance map plus an
optional set of analytic lights.  When no HDRI is supplied the preset
generates a small procedural map (a ``studio`` box with emissive strips, an
``outdoor`` sky gradient + sun disc, an ``indoor`` warm-window setup), so the
physical renderer always has a consistent lighting model to evaluate against.

Units: radiance values are linear, relative (lights are roughly "unit-ish
brightness"), enough to compare materials and lighting consistently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.mathutils import normalize

PRESETS = ("studio", "outdoor", "indoor", "directional", "area", "point", "none")


@dataclass
class DirectLight:
    kind: str = "sun"  # sun | area | point
    direction: Sequence[float] = (0.3, -0.6, -0.75)  # direction the light travels (sun/area)
    position: Sequence[float] = (2.0, -2.0, 3.0)
    strength: float = 3.0
    color: Sequence[float] = (1.0, 1.0, 1.0)
    temperature: Optional[float] = None  # Kelvin, overrides color
    size: float = 0.5  # area radius / point radius

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "kind": self.kind,
            "direction": [float(v) for v in self.direction],
            "position": [float(v) for v in self.position],
            "strength": float(self.strength),
            "color": [float(v) for v in self.color],
            "temperature": self.temperature,
            "size": float(self.size),
        }
        if self.temperature:
            d["temperature_color"] = kelvin_to_rgb(self.temperature)
        return d


def kelvin_to_rgb(kelvin: float) -> List[float]:
    """Approximate black-body RGB (Tanner Helland), normalised to max 1."""
    t = float(np.clip(kelvin, 1000.0, 40000.0)) / 100.0
    if t <= 66:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        b = 0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60) ** -0.0755148492)
        b = 255.0
    rgb = np.clip([r, g, b], 0, 255) / 255.0
    return [float(v) for v in (rgb / max(rgb.max(), 1e-6))]


@dataclass
class Environment:
    name: str = "studio"
    preset: str = "studio"
    intensity: float = 1.0
    rotation_deg: float = 0.0
    hdri_path: Optional[str] = None
    hdri: Optional[np.ndarray] = None  # HxWx3 equirect radiance
    direct_lights: List[DirectLight] = field(default_factory=list)
    background_visible: bool = True

    def to_dict(self) -> Dict[str, Any]:
        h, w = (self.hdri.shape[0], self.hdri.shape[1]) if self.hdri is not None else (0, 0)
        return {
            "name": self.name,
            "preset": self.preset,
            "intensity": float(self.intensity),
            "rotation_deg": float(self.rotation_deg),
            "hdri": self.hdri_path,
            "hdri_resolution": [h, w],
            "direct_lights": [l.to_dict() for l in self.direct_lights],
            "background_visible": self.background_visible,
        }


# ------------------------------------------------------------ procedural HDRI
def _equirect_axes(h: int, w: int):
    theta = (np.arange(w) + 0.5) / w * 2 * np.pi  # azimuth
    phi = (np.arange(h) + 0.5) / h * np.pi  # 0 = up, pi = down
    th, ph = np.meshgrid(theta, phi)
    d = np.stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)], -1)
    return d


def procedural_hdri(preset: str, h: int = 64, w: int = 128, seed: int = 0) -> np.ndarray:
    d = _equirect_axes(h, w)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    if preset == "studio":
        img = np.full((h, w, 3), 0.18)
        # soft top softbox
        img += 1.6 * np.clip(z, 0, 1)[..., None] ** 3
        # two vertical strip lights at +-90 deg azimuth
        for az in (0.0, np.pi):
            cx, cy = np.cos(az), np.sin(az)
            strip = np.exp(-((x * cx + y * cy - 0.85) ** 2) / 0.02) * np.clip(z * 0.5 + 0.5, 0, 1)
            img += 3.0 * strip[..., None] * np.array([1.0, 0.98, 0.95])
        # slight floor bounce
        img += 0.08 * np.clip(-z, 0, 1)[..., None]
    elif preset == "outdoor":
        sky = np.stack([0.35 + 0.45 * z, 0.55 + 0.30 * z, 0.85 + 0.10 * z], -1)
        ground = np.stack([0.16 + 0.02 * x, 0.15 + 0.02 * y, 0.12 + 0.0 * z], -1)
        img = np.where((z > 0)[..., None], np.clip(sky, 0, None), ground)
        sun = normalize([0.35, -0.5, 0.75])
        cosang = np.sum(d * sun, -1)
        img += 40.0 * np.clip(cosang, 0, 1)[..., None] ** 400 * np.array([1.0, 0.95, 0.85])
        img += 0.8 * np.clip(cosang, 0, 1)[..., None] ** 8
    elif preset == "indoor":
        img = np.full((h, w, 3), 0.07)
        img += 0.25 * np.clip(z, 0, 1)[..., None]
        # two warm windows
        for az, warm in ((0.9, 1.0), (3.9, 0.9)):
            cx, cy = np.cos(az), np.sin(az)
            win = np.exp(-((x * cx + y * cy - 0.9) ** 2) / 0.01) * np.exp(-((z - 0.1) ** 2) / 0.05)
            img += 2.2 * win[..., None] * np.array([1.0, 0.82 * warm, 0.6 * warm])
        img += 0.4 * np.exp(-(z - 1) ** 2 / 0.05)[..., None]
    elif preset in ("directional", "area", "point", "none"):
        img = np.full((h, w, 3), 0.02)
    else:
        raise ValueError(f"unknown lighting preset {preset!r}; choose from {PRESETS}")
    return img.astype(np.float32)


def default_lights(preset: str) -> List[DirectLight]:
    if preset == "studio":
        return [
            DirectLight("sun", direction=(0.6, -0.3, -0.75), strength=2.0, color=(1.0, 0.98, 0.95)),
            DirectLight("area", direction=(-0.7, -0.6, -0.4), strength=1.2, size=0.8),
        ]
    if preset == "outdoor":
        return [DirectLight("sun", direction=(0.35, -0.5, -0.8), strength=4.5, color=(1.0, 0.96, 0.9))]
    if preset == "indoor":
        return [
            DirectLight("point", position=(1.5, -1.0, 2.2), strength=3.0, temperature=3200),
            DirectLight("point", position=(-1.8, -0.6, 2.0), strength=1.6, temperature=3500),
        ]
    if preset == "directional":
        return [DirectLight("sun", direction=(0.2, -0.4, -0.9), strength=5.0)]
    if preset == "area":
        return [DirectLight("area", direction=(0.0, -0.3, -0.95), strength=4.0, size=1.2)]
    if preset == "point":
        return [DirectLight("point", position=(0.0, -1.5, 2.0), strength=6.0)]
    return []


def make_environment(preset: str = "studio", intensity: float = 1.0,
                     hdri_path: Optional[str] = None, resolution: int = 64) -> Environment:
    env = Environment(name=preset, preset=preset, intensity=float(intensity), hdri_path=hdri_path)
    if hdri_path:
        env.hdri = load_hdri(hdri_path, resolution * 2)
        env.name = Path(hdri_path).stem
        env.preset = "hdri"
        env.direct_lights = []
    else:
        env.hdri = procedural_hdri(preset, resolution, resolution * 2)
        env.direct_lights = default_lights(preset)
    return env


def load_hdri(path: str, width: int = 128) -> np.ndarray:
    """Load an equirect HDRI; supports .exr, .hdr and image files Pillow can read."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"HDRI not found: {path}")
    if p.suffix.lower() == ".exr":
        from gsblender.perception.image_io import read_exr

        img = read_exr(p)
    elif p.suffix.lower() == ".hdr":
        # inside Blender its loader also covers the non-RLE ("flat") .hdr
        # variants this minimal reader does not (read_hdr assumes the header
        # lines start with whitespace and mis-parses several encodings)
        from gsblender.perception.image_io import _read_image_via_blender

        img = _read_image_via_blender(p)
        if img is None:
            img = read_hdr(p)
    else:
        try:
            from PIL import Image  # type: ignore

            img = np.asarray(Image.open(p).convert("RGB")).astype(np.float64) / 255.0
        except ImportError:  # pragma: no cover
            raise RuntimeError("reading this HDRI format requires Pillow")
    return resize_equirect(img.astype(np.float32), width)


def resize_equirect(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    tw = int(width)
    th = int(round(h * tw / w))
    ys = np.linspace(0, h - 1, th).astype(int)
    xs = np.linspace(0, w - 1, tw).astype(int)
    return img[ys][:, xs]


def read_hdr(path: Path) -> np.ndarray:
    """Minimal Radiance .hdr reader (RGBE, new-style RLE)."""
    data = Path(path).read_bytes()
    pos = 0
    while not data[pos:pos + 2] in (b"\n\n", b""):
        nl = data.index(b"\n", pos)
        pos = nl + 1
        if data[pos:pos + 1] == b"\n":
            break
    pos = data.index(b"\n", pos) + 1
    line = data[pos:data.index(b"\n", pos)].split()
    pos = data.index(b"\n", pos) + 1
    if line and line[0] in (b"-Y", b"+Y"):
        line = data[pos:data.index(b"\n", pos)].split()
        pos = data.index(b"\n", pos) + 1
    h, w = int(line[1]), int(line[3])
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    for y in range(h):
        if data[pos:pos + 2] == b"\x02\x02":
            width = (data[pos + 2] << 8) | data[pos + 3]
            pos += 4
            for c in range(4):
                x = 0
                while x < width:
                    count = data[pos]
                    pos += 1
                    if count > 128:
                        val = data[pos]
                        pos += 1
                        rgbe[y, x:x + count - 128, c] = val
                        x += count - 128
                    else:
                        rgbe[y, x:x + count, c] = np.frombuffer(data[pos:pos + count], np.uint8)
                        pos += count
                        x += count
        else:
            rgbe[y] = np.frombuffer(data[pos:pos + w * 4], np.uint8).reshape(w, 4)
            pos += w * 4
    rgb = rgbe[..., :3].astype(np.float32)
    e = np.exp2(rgbe[..., 3].astype(np.float32) - 128.0)
    return rgb * e[..., None]


class EnvironmentManager:
    """Session environment state and CO/PR environment tools."""

    def __init__(self, session):
        self.session = session
        self.env = make_environment("studio", resolution=48)

    # ---------------------------------------------------------------- state
    def describe(self) -> Dict[str, Any]:
        return self.env.to_dict()

    def get_environment(self) -> Dict[str, Any]:
        """PR-10."""
        return self.env.to_dict()

    def set_environment(self, preset: Optional[str] = None, hdri: Optional[str] = None,
                        intensity: Optional[float] = None) -> Dict[str, Any]:
        """PR-11: switch preset or HDRI file."""
        # ``is None``, not ``or``: intensity 0.0 is a blackout, not "unset"
        level = 1.0 if intensity is None else float(intensity)
        if hdri:
            self.env = make_environment("hdri", hdri_path=hdri, intensity=level)
        else:
            if preset is None:
                from gsblender.core.results import GSBlenderError

                raise GSBlenderError(
                    "set_environment needs a preset (get_environment() reports the current one) or hdri=; "
                    f"presets: {PRESETS}", code="bad_argument")
            if preset not in PRESETS:
                from gsblender.core.results import GSBlenderError

                raise GSBlenderError(f"unknown preset {preset!r}; choose from {PRESETS}", code="bad_argument")
            self.env = make_environment(preset, intensity=level)
            self.env.rotation_deg = 0.0
        return self.env.to_dict()

    def rotate_environment(self, degrees: float) -> Dict[str, Any]:
        """PR-12."""
        self.env.rotation_deg = float(degrees) % 360.0
        return self.env.to_dict()

    def set_environment_intensity(self, intensity: float) -> Dict[str, Any]:
        """PR-13."""
        self.env.intensity = float(intensity)
        return self.env.to_dict()

    def set_direct_light(self, index: int = 0, strength: Optional[float] = None,
                         color: Optional[Sequence[float]] = None, temperature: Optional[float] = None,
                         position: Optional[Sequence[float]] = None, size: Optional[float] = None,
                         add: Optional[str] = None) -> Dict[str, Any]:
        """PR-14: modify (or add) a direct light."""
        if add:
            light = DirectLight(kind=add, strength=1.0 if strength is None else float(strength))
            if position:
                light.position = position
                light.direction = [0.0, 0.0, -1.0]
            if color:
                light.color = color
            if temperature is not None:
                light.temperature = float(temperature)
                light.color = kelvin_to_rgb(temperature)
            self.env.direct_lights.append(light)
            return self.env.to_dict()
        if not (0 <= index < len(self.env.direct_lights)):
            raise IndexError(f"light index {index} out of range ({len(self.env.direct_lights)} lights)")
        light = self.env.direct_lights[index]
        if strength is not None:
            light.strength = float(strength)
        if color is not None:
            light.color = [float(c) for c in color]
            light.temperature = None
        if temperature is not None:
            light.temperature = float(temperature)
            light.color = kelvin_to_rgb(temperature)
        if position is not None:
            light.position = [float(v) for v in position]
        if size is not None:
            light.size = float(size)
        return self.env.to_dict()

    def set_light_direction(self, direction: Sequence[float], index: int = 0) -> Dict[str, Any]:
        """PR-15."""
        light = self.env.direct_lights[index]
        light.direction = [float(v) for v in direction]
        return self.env.to_dict()

    def set_light_temperature(self, kelvin: float, index: int = 0) -> Dict[str, Any]:
        """PR-16."""
        light = self.env.direct_lights[index]
        light.temperature = float(kelvin)
        light.color = kelvin_to_rgb(kelvin)
        return self.env.to_dict()

    def create_test_lighting(self, preset: str = "studio") -> Dict[str, Any]:
        """PR-17: standard test lights (studio / outdoor / indoor / directional / area / point)."""
        light_presets = {
            "studio": "studio",
            "outdoor": "outdoor",
            "indoor": "indoor",
            "directional": "directional",
            "area": "area",
            "point": "point",
        }
        if preset not in light_presets:
            raise ValueError(f"unknown test lighting {preset!r}")
        self.env = make_environment(light_presets[preset], intensity=1.0, resolution=48)
        return self.env.to_dict()

    def compare_environments(self, presets: Sequence[str] = ("studio", "outdoor", "indoor"),
                             object_id: Optional[str] = None, camera_id: Optional[str] = None,
                             channels=("rgb",)) -> Dict[str, Any]:
        """PR-18: render the same view under several environments and report differences."""
        from gsblender.renderer.pipeline import render_physical

        # a one-off call passes one preset as a bare string: iterating it
        # rendered preset "s" and failed on "unknown lighting preset 's'"
        if isinstance(presets, str):
            presets = [presets]
        cam = self.session.views.get_camera(camera_id)
        previous = self.env
        results: Dict[str, Any] = {}
        mean_lum = {}
        try:
            for preset in presets:
                self.env = make_environment(preset, resolution=48)
                obs = render_physical(self.session, cam, object_id, channels=list(channels) + ["alpha"], save=False)
                d = self.session.artifact_dir("relighting")
                from gsblender.perception.image_io import ImageIO

                p = ImageIO.save(d / f"env_{preset}_{cam.name}.png", __import__("numpy").clip(obs.maps["rgb"], 0, 1) ** (1 / 2.2))
                lum = float((obs.maps["rgb"] * __import__("numpy").array([0.2126, 0.7152, 0.0722])).mean())
                mean_lum[preset] = lum
                results[preset] = {"image": str(p), "mean_luminance": lum}
        finally:
            self.env = previous
        base = None
        diffs = {}
        for k, v in results.items():
            if base is None:
                base = v["mean_luminance"]
            diffs[k] = abs(v["mean_luminance"] - base) / max(base, 1e-9)
        return {"camera_id": cam.name, "environments": results, "relative_luminance_change": diffs}
