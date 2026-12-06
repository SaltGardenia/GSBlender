"""BRDF adapters (PR-21 ... PR-29).

The BRDF is kept *outside* the gaussian data and outside Blender's shader
nodes: an adapter maps (view direction, normal, light direction, material and
environment) to radiance and can be swapped without touching the toolkit.

Shipped adapter: :class:`MetallicGGX` — a physically based metallic/roughness
workflow (Cook-Torrance microfacet, Smith height-correlated masking, GGX
distribution, Schlick Fresnel with a dielectric F0 of 4 %, energy-conserving
diffuse part).  It is the *reference* for physical evaluation; the Blender
viewport / Cycles renderer is a separate, non ground-truth path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

F0_DIELECTRIC = 0.04


def _dot(a, b):
    return np.sum(np.asarray(a) * np.asarray(b), axis=-1)


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


class BRDFAdapter:
    """Base class: a BRDF maps directions + material to radiance."""

    name = "base"

    def eval(self, wi, wo, normal, albedo, roughness, metallic) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def components(self, wi, wo, normal, albedo, roughness, metallic) -> Dict[str, np.ndarray]:  # pragma: no cover
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:  # pragma: no cover
        raise NotImplementedError


@dataclass
class MetallicGGX(BRDFAdapter):
    """Metallic-roughness GGX BRDF (Disney-like, metallic workflow)."""

    name: str = "metallic_ggx"
    energy_compensation: bool = True
    clamp_roughness: float = 0.02

    # ---------------------------------------------------------------- terms
    def _rough(self, roughness):
        r = np.clip(np.asarray(roughness, dtype=np.float64), self.clamp_roughness, 1.0)
        return r * r  # alpha = r^2 (Disney convention)

    def d_ggx(self, nh, alpha):
        a2 = alpha * alpha
        denom = nh * nh * (a2 - 1.0) + 1.0
        return a2 / (np.pi * np.maximum(denom * denom, 1e-12))

    def g_smith(self, nv, nl, alpha):
        def g1(x):
            a2 = alpha * alpha
            return 2.0 * np.maximum(x, 0.0) / np.maximum(x + np.sqrt(a2 + (1 - a2) * x * x), 1e-9)
        return g1(nv) * g1(nl)

    def fresnel(self, c, f0):
        return f0 + (1.0 - f0) * np.power(1.0 - np.clip(c, 0, 1), 5.0)

    # ------------------------------------------------------------- interface
    def eval(self, wi, wo, normal, albedo, roughness, metallic) -> np.ndarray:
        return self.components(wi, wo, normal, albedo, roughness, metallic)["total"]

    def components(self, wi, wo, normal, albedo, roughness, metallic) -> Dict[str, np.ndarray]:
        wi = normalize(wi)
        wo = normalize(wo)
        n = normalize(normal)
        albedo = np.asarray(albedo, dtype=np.float64).reshape(-1, 3) if np.ndim(albedo) > 1 else np.asarray(albedo, dtype=np.float64)
        m = np.clip(np.asarray(metallic, dtype=np.float64).reshape(-1, 1) if np.ndim(metallic) else np.asarray(metallic, dtype=np.float64), 0, 1)
        r = np.asarray(roughness, dtype=np.float64).reshape(-1, 1) if np.ndim(roughness) else np.asarray(roughness, dtype=np.float64)
        alpha = self._rough(r)
        if alpha.ndim:
            alpha = alpha.reshape(-1, 1)
        nl = np.clip(_dot(n, wi)[..., None], 0, None)
        nv = np.clip(_dot(n, wo)[..., None], 0, None)
        h = normalize(wi + wo)
        nh = np.clip(_dot(n, h)[..., None], 0, None)
        vh = np.clip(_dot(wo, h)[..., None], 0, None)
        f0 = F0_DIELECTRIC + (albedo - F0_DIELECTRIC) * m
        D = self.d_ggx(nh, alpha)
        G = self.g_smith(nv, nl, alpha)
        F = self.fresnel(vh, f0)
        spec_brdf = D * G * F / np.maximum(4.0 * nv * nl, 1e-6)
        spec = spec_brdf * nl
        spec = np.where((nl > 0) & (nv > 0), spec, 0.0)
        diffuse_alb = albedo * (1.0 - m)
        kd = 1.0 - F
        diff = kd * diffuse_alb * nl / np.pi
        diff = np.where(nl > 0, diff, 0.0)
        total = spec + diff
        return {"diffuse": diff, "specular": spec, "total": total, "fresnel": F, "ndotl": nl, "ndotv": nv}

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": "metalness/roughness",
            "distribution": "GGX",
            "geometry": "Smith height-correlated (separable)",
            "fresnel": "Schlick",
            "dielectric_f0": F0_DIELECTRIC,
            "roughness_mapping": "alpha = roughness^2",
            "energy": "diffuse scaled by (1-F)",
        }


class DisneyBRDF(MetallicGGX):
    """Alias kept for adapters that plug a Disney-style lobe set later."""

    # ``MetallicGGX`` is a dataclass whose generated ``__init__`` always
    # assigns ``self.name = "metallic_ggx"`` and whose generated
    # ``__post_init__`` hook is baked into the base's ``__init__``; a plain
    # class attribute or a subclass ``__post_init__`` was shadowed by both,
    # so every adapter reported itself as metallic_ggx
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "disney_like"


class AOVMode:
    """BRDF component AOVs (PR-24 ... PR-28)."""

    DIRECT = "direct"
    INDIRECT = "indirect"
    SPECULAR = "specular"
    DIFFUSE = "diffuse"
    FULL = "full"


ADAPTERS = {"metallic_ggx": MetallicGGX, "disney_like": DisneyBRDF}


def get_brdf(name: str = "metallic_ggx", **kw) -> BRDFAdapter:
    if name not in ADAPTERS:
        raise ValueError(f"unknown BRDF adapter {name!r}; available: {sorted(ADAPTERS)}")
    return ADAPTERS[name](**kw)
