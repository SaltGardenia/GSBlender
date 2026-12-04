"""Shared pytest fixtures built on a tiny procedural gaussian scene.

Fixtures never touch the project assets (``data/``): tests must run anywhere.
The procedural object is a sphere shell plus a small "handle" torus, enough to
exercise selection, regions, materials, history and rendering.
"""

from __future__ import annotations

import numpy as np
import pytest

from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.core.gaussian import GaussianObject


def _sphere(n: int, radius: float, rng) -> np.ndarray:
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d * radius


def _torus(n: int, R: float, r: float, rng, offset=(0, 0, 0)) -> np.ndarray:
    u = rng.uniform(0, 2 * np.pi, n)
    v = rng.uniform(0, 2 * np.pi, n)
    x = (R + r * np.cos(v)) * np.cos(u)
    y = (R + r * np.cos(v)) * np.sin(u)
    z = r * np.sin(v)
    return np.stack([x, y, z], 1) + np.asarray(offset)


def make_scene(seed: int = 0, n_shell: int = 6000, n_handle: int = 1500) -> GaussianObject:
    rng = np.random.default_rng(seed)
    body = _sphere(n_shell, 1.0, rng)
    handle = _torus(n_handle, 1.2, 0.12, rng, offset=(0, 0, 0.4))
    pos = np.concatenate([body, handle]).astype(np.float32)
    n = len(pos)
    rot = np.zeros((n, 4), np.float32)
    rot[:, 3] = 1
    scale = np.full((n, 3), 0.02, np.float32)
    opacity = np.full(n, 0.9, np.float32)
    color = np.full((n, 3), 0.6, np.float32)
    color[n_shell:] = (0.2, 0.55, 0.3)  # handle colour
    dc = np.zeros((n, 3), np.float32)
    rest = np.zeros((n, 45), np.float32)
    g = GaussianObject(
        "probe", position=pos, rotation=rot, scale=scale, opacity=opacity,
        sh_dc=dc, sh_rest=rest, albedo=color,
        roughness=np.full(n, 0.6, np.float32), metallic=np.zeros(n, np.float32),
    )
    g.metadata["handle_range"] = [int(n_shell), int(n)]
    return g


@pytest.fixture()
def asset() -> GaussianObject:
    return make_scene()


@pytest.fixture()
def sdk(tmp_path, monkeypatch) -> GSBlender:
    sdk = GSBlender(workdir=str(tmp_path / "runs"))
    g = make_scene()
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    from gsblender.perception.render_service import get_service

    g.render_service = get_service(sdk.session)
    sdk.session.cameras["cam"] = _front_camera(g)
    return sdk


def _front_camera(g):
    from gsblender.perception.camera import Camera

    cam = Camera(name="cam", width=128, height=128, fov_x_deg=50)
    cam.frame_bounds(g.bounds())
    return cam
