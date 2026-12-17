"""Camera model and observation poses (CO-01 ... CO-08).

A :class:`Camera` carries both the *agent facing* description (position, look
at, lens, FOV) and the matrices used by every renderer: ``viewmatrix`` (world ->
camera) and ``projection``.  Blender convention: camera looks down -Z, +Y up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gsblender.core.mathutils import intrinsics, look_at, normalize, perspective


def _fvec(v) -> List[float]:
    """A vector as JSON-safe floats."""
    return [float(x) for x in np.asarray(v, dtype=np.float64).reshape(-1)]


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> quaternion in (x, y, z, w) order."""
    from gsblender.core.gaussian import mat_to_quat_batch

    return mat_to_quat_batch(np.asarray(R, float)[None])[0]


def _euler_from_matrix(R: np.ndarray) -> Tuple[float, float, float]:
    """Extract Blender XYZ-euler degrees from a rotation matrix."""
    sy = -R[2, 0]
    sy = np.clip(sy, -1.0, 1.0)
    ry = np.arcsin(sy)
    if abs(sy) < 0.99999:
        rx = np.arctan2(R[2, 1], R[2, 2])
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:
        rx = np.arctan2(-R[1, 2], R[1, 1])
        rz = 0.0
    return tuple(np.rad2deg([rx, ry, rz]))


@dataclass
class Camera:
    name: str = "camera"
    position: Sequence[float] = (0.0, -3.0, 0.0)
    target: Sequence[float] = (0.0, 0.0, 0.0)
    up: Sequence[float] = (0.0, 0.0, 1.0)
    fov_x_deg: float = 50.0
    width: int = 512
    height: int = 512
    near: float = 0.01
    far: float = 100.0
    saved: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.position = [float(v) for v in self.position]
        self.target = [float(v) for v in self.target]

    # ------------------------------------------------------------- matrices
    @property
    def viewmatrix(self) -> np.ndarray:
        return look_at(self.position, self.target, self.up)

    @property
    def projection(self) -> np.ndarray:
        return perspective(self.fov_x_deg, self.width, self.height, self.near, self.far)

    @property
    def intrinsics(self) -> np.ndarray:
        return intrinsics(self.fov_x_deg, self.width, self.height)

    def rotation_matrix(self) -> np.ndarray:
        return self.viewmatrix[:3, :3].T

    def rotation_euler_deg(self) -> Tuple[float, float, float]:
        return _euler_from_matrix(self.rotation_matrix())

    def fov_y_deg(self) -> float:
        return float(np.rad2deg(2 * np.arctan(0.5 * self.height / (0.5 * self.width / np.tan(np.deg2rad(self.fov_x_deg) * 0.5)))))

    # ------------------------------------------------------------- controls
    def set_pose(self, position=None, target=None, up=None, fov_x_deg=None) -> "Camera":
        if position is not None:
            self.position = [float(v) for v in position]
        if target is not None:
            self.target = [float(v) for v in target]
        if up is not None:
            self.up = [float(v) for v in up]
        if fov_x_deg is not None:
            self.set_fov(fov_x_deg)
        return self

    def set_fov(self, fov_x_deg: float) -> "Camera":
        fov_x_deg = float(np.clip(fov_x_deg, 1.0, 175.0))
        self.fov_x_deg = fov_x_deg
        return self

    def look_direction(self) -> np.ndarray:
        return normalize(np.asarray(self.target, float) - np.asarray(self.position, float))

    def distance_to(self, point) -> float:
        return float(np.linalg.norm(np.asarray(self.position) - np.asarray(point)))

    def spherical(self, pivot=None) -> Dict[str, float]:
        """Azimuth / elevation / radius of the camera around ``pivot``."""
        pivot = np.asarray(self.target if pivot is None else pivot, dtype=np.float64)
        d = np.asarray(self.position, dtype=np.float64) - pivot
        r = float(np.linalg.norm(d))
        el = float(np.rad2deg(np.arcsin(np.clip(d[2] / max(r, 1e-9), -1, 1))))
        az = float(np.rad2deg(np.arctan2(d[1], d[0])))
        return {"azimuth": az, "elevation": el, "radius": r}

    def place_spherical(self, azimuth, elevation, radius, pivot=None, up=(0, 0, 1)):
        pivot = np.asarray(self.target if pivot is None else pivot, dtype=np.float64)
        az = np.deg2rad(azimuth)
        el = np.deg2rad(elevation)
        d = radius * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        self.position = [float(v) for v in pivot + d]
        self.target = [float(v) for v in pivot]
        self.up = list(up)
        return self

    def orbit(self, delta_azimuth=0.0, delta_elevation=0.0, pivot=None, keep_distance=True) -> "Camera":
        s = self.spherical(pivot)
        r = s["radius"] if keep_distance else s["radius"]
        return self.place_spherical(
            s["azimuth"] + delta_azimuth,
            float(np.clip(s["elevation"] + delta_elevation, -89.0, 89.0)),
            r, pivot,
        )

    def zoom(self, factor: float, pivot=None) -> "Camera":
        """``factor`` < 1 moves closer; ``> 1`` moves away."""
        s = self.spherical(pivot)
        return self.place_spherical(s["azimuth"], s["elevation"], max(1e-3, s["radius"] * float(factor)), pivot)

    def frame_bounds(self, bounds, margin: float = 1.25, direction: Optional[Sequence[float]] = None) -> "Camera":
        """CO-05 focus_object: keep orientation if given, set distance so bbox fits."""
        lo, hi = np.asarray(bounds, float)
        center = (lo + hi) * 0.5
        # orient the distance on the bounding *sphere* of the box (half of the
        # box diagonal keeps every corner inside a 50 deg frustum at margin 1)
        half = float(np.linalg.norm(hi - lo)) * 0.5
        radius = half * margin
        fov = np.deg2rad(self.fov_x_deg)
        fovy = np.deg2rad(self.fov_y_deg())
        # bounding *sphere* of the box: every corner is `radius` away from the
        # centre, so distance = radius / sin(half fov) keeps it in frame
        fov = np.deg2rad(self.fov_x_deg)
        fovy = np.deg2rad(self.fov_y_deg())
        # pad by the depth extent so the far side of the sphere also fits
        dist = radius / max(np.sin(min(fov, fovy) * 0.5), 1e-3) * 0.80
        if direction is None:
            direction = normalize(np.asarray(self.position) - center)
            if not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-9:
                direction = np.array([0.0, -1.0, 0.0])
        self.position = [float(v) for v in center + normalize(direction) * dist]
        self.target = [float(v) for v in center]
        self.metadata["framed_radius"] = radius
        return self

    # --------------------------------------------------------------- io
    def to_dict(self) -> Dict[str, Any]:
        """The camera as JSON-safe values.

        Every ``CO-01``-family tool returns this dict, so an ndarray here leaks
        into a dozen results at once.  ``to_jsonable`` would save the
        transport, but a caller that logs ``json.dumps(get_camera_info())``
        itself still needs plain lists.
        """
        vm = np.asarray(self.viewmatrix)
        return {
            "camera_id": self.name,
            "position": _fvec(self.position),
            "target": _fvec(self.target),
            "rotation_euler_deg": _fvec(self.rotation_euler_deg()),
            "up": _fvec(self.up),
            "fov_x_deg": self.fov_x_deg,
            "fov_y_deg": self.fov_y_deg(),
            "resolution": [self.width, self.height],
            "near": self.near,
            "far": self.far,
            "viewmatrix": vm.tolist(),
            "projection": np.asarray(self.projection).tolist(),
            "intrinsics": np.asarray(self.intrinsics).tolist(),
            "spherical": self.spherical(),
            "saved": self.saved,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Camera":
        return cls(
            name=d.get("camera_id", d.get("name", "camera")),
            position=d.get("position", (0, -3, 0)),
            target=d.get("target", (0, 0, 0)),
            up=d.get("up", (0, 0, 1)),
            fov_x_deg=d.get("fov_x_deg", 50.0),
            width=d.get("resolution", [512, 512])[0],
            height=d.get("resolution", [512, 512])[1],
            near=d.get("near", 0.01),
            far=d.get("far", 100.0),
            metadata=d.get("metadata", {}),
        )

    def copy(self) -> "Camera":
        c = Camera.from_dict(self.to_dict())
        c.saved = self.saved
        return c

    def apply_to_blender(self, bpy, camera_name: Optional[str] = None) -> str:
        """Create / update a Blender camera object from this pose."""
        name = camera_name or self.name
        cam_obj = bpy.data.objects.get(name)
        if cam_obj is None or cam_obj.type != "CAMERA":
            data = bpy.data.cameras.new(name)
            cam_obj = bpy.data.objects.new(name, data)
            # link to the scene's root collection by name: Object.users_collection
            # ordering is not guaranteed and liboverrides can hide the object
            root = bpy.context.scene.collection
            if cam_obj.name not in root.objects:
                root.objects.link(cam_obj)
        cam_obj.hide_render = False
        cam_obj.hide_viewport = False
        cam_obj.hide_set(False)
        cam_obj.location = self.position
        # exact basis: Camera.rotation_matrix() is the camera-to-world rotation
        cam_obj.rotation_mode = "QUATERNION"
        q = _mat_to_quat(self.rotation_matrix())
        cam_obj.rotation_quaternion = (q[3], q[0], q[1], q[2])
        cam_obj.rotation_mode = "XYZ"
        cam = cam_obj.data
        cam.lens = float(0.5 * cam.sensor_width / np.tan(np.deg2rad(self.fov_x_deg) * 0.5))
        cam.sensor_fit = "HORIZONTAL"
        cam.clip_start = self.near
        cam.clip_end = self.far
        cam.name = f"{name}_data" if cam.name != name else cam.name
        return name
