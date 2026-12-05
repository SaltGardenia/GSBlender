"""Small math helpers shared across the toolkit.

Column-vector convention (OpenGL style) is used throughout: ``p' = M @ p``.
Camera matrices produced here can be fed straight to ``gluPerspective``-style
math and to :mod:`gsblender.perception.gaussian_raster`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def normalize(v, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, eps)


def look_at(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    """Camera-to-world pose matrix (camera looks down -Z, Y up — Blender convention).

    The rows are the camera axes expressed in world space, so ``M @ p`` takes a
    camera-space point to world space and the inverse is the world-to-camera
    matrix used for projection (``Camera.viewmatrix`` calls this helper).
    Named for the convention it produces, not for a W2C transform.
    """
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    fwd = normalize(target - eye)
    if abs(float(np.dot(fwd, normalize(up)))) > 0.999:
        up = np.array([0.0, 1.0, 0.0]) if abs(fwd[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
        up = up - fwd * float(np.dot(up, fwd))
    # camera axes (right, up, backward) in the Blender camera basis
    # (right x up = -fwd, i.e. +X right, +Y up, -Z forward).  "fwd x up"
    # is the basis of the original 3DGS CUDA code: feeding it to code written
    # for the Blender convention mirrored every render horizontally (the
    # kettle's spout changed sides, the Cycles and raster images disagreed).
    # The matrix rows are the camera axes expressed in world space.
    right = normalize(np.cross(fwd, up))
    up2 = np.cross(right, fwd)
    R = np.stack([right, up2, -fwd], axis=0)
    R = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    t = -R @ eye
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def perspective(fov_x_deg: float, width: int, height: int, near: float = 0.01, far: float = 100.0) -> np.ndarray:
    """OpenGL-style projection matrix from a *horizontal* field of view."""
    fov_x = np.deg2rad(fov_x_deg)
    focal = 0.5 * width / np.tan(0.5 * fov_x)
    fov_y = 2.0 * np.arctan(0.5 * height / focal)
    top = near * np.tan(0.5 * fov_y)
    right = near * np.tan(0.5 * fov_x)
    P = np.zeros((4, 4))
    P[0, 0] = near / right
    P[1, 1] = near / top
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -2.0 * far * near / (far - near)
    P[3, 2] = -1.0
    return P


def intrinsics(fov_x_deg: float, width: int, height: int) -> np.ndarray:
    focal = 0.5 * width / np.tan(0.5 * np.deg2rad(fov_x_deg))
    return np.array([[focal, 0.0, (width - 1) * 0.5], [0.0, focal, (height - 1) * 0.5], [0.0, 0.0, 1.0]])


def rotation_axis_angle(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    axis = normalize(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle_rad) * K + (1 - np.cos(angle_rad)) * (K @ K)


def rodrigues_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert a rotation quaternion (any sign, wxyz last-free layout) to a matrix.

    ``q`` is interpreted in gsplat/3DGS order ``(x, y, z, w)``.
    """
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def euler_zyx_deg(rot_deg: Sequence[float]) -> np.ndarray:
    """XYZ-euler (degrees, applied Z then Y then X — Blender 'XYZ' mode) to matrix."""
    rx, ry, rz = np.deg2rad(np.asarray(rot_deg, dtype=np.float64))
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def box_filter(img: np.ndarray, radius: int) -> np.ndarray:
    """Separable box filter with edge clamping; works on 2D or HxWxC arrays."""
    radius = int(radius)
    if radius <= 0:
        return img
    out = img.astype(np.float64)
    for axis in (0, 1):
        k = 2 * radius + 1
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius, radius)
        p = np.pad(out, pad, mode="edge")
        c = np.cumsum(p, axis=axis)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
        n = out.shape[axis]
        hi = np.take(c, np.arange(k, k + n), axis=axis)
        lo = np.take(c, np.arange(0, n), axis=axis)
        out = (hi - lo) / k
    return out


def sphere_directions(n: int, jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    """Fibonacci sphere sample of ``n`` unit vectors."""
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    d = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    if jitter:
        rng = np.random.default_rng(seed)
        d = normalize(d + rng.normal(0, jitter, d.shape))
    return d


def fibonacci_sphere_angles(n: int) -> np.ndarray:
    """Return (azimuth, elevation) degrees for ``n`` near-uniform sphere samples."""
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1 - 2 * i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    az = np.rad2deg(phi) % 360.0
    el = np.rad2deg(np.arcsin(z))
    return np.stack([az, el], axis=1)
