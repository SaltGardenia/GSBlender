"""Camera control and view generation (CO-01 ... CO-15)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from gsblender.core.mathutils import fibonacci_sphere_angles
from gsblender.perception.camera import Camera


def _resolution(resolution, default) -> Tuple[int, int]:
    """``(width, height)`` from a ``resolution`` argument.

    Every camera-taking tool documents ``resolution`` as a size; callers write
    it as one number (a square) as often as as ``(w, h)``, and a JSON request
    can carry it as ``"256"`` or ``[256, 256]``.  One number means a square.
    """
    if resolution is None:
        return int(default[0]), int(default[1])
    if isinstance(resolution, str):
        parts = resolution.replace("x", ",").replace(" ", "").split(",")
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
        return int(parts[0]), int(parts[0])
    if np.isscalar(resolution) or isinstance(resolution, (int, float)):
        return int(resolution), int(resolution)
    w, h = resolution
    return int(w), int(h)


class CameraManager:
    def __init__(self, session):
        self.session = session
        self.cameras: Dict[str, Camera] = session.cameras

    # ------------------------------------------------------------- helpers
    #: Names a task/plan uses for "the camera that is already there".
    CURRENT_NAMES = frozenset({"default", "current", "main", "hero", "hero_cam", "camera", "cam"})

    def list_cameras(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """CO-27: every camera in the session, plus the active one."""
        active = next(iter(self.cameras), None)
        return {
            "object": object_id or getattr(self.session, "active_object", None),
            "active": active,
            "cameras": [cam.to_dict() for cam in self.cameras.values()],
            "names": sorted(self.cameras),
        }

    def get(self, camera_id: Optional[str] = None) -> Camera:
        """Resolve a camera by name / id, or pass a :class:`Camera` through.

        The SDK docstrings hand out ``cam = sdk.session.views.get_camera()`` and
        every tool that takes ``camera_id`` accepts that object directly -- a
        ``Camera`` is not hashable, so using it as a dict key failed with
        ``TypeError: unhashable type: 'Camera'``.

        ``default`` / ``current`` / ``hero`` are aliases for the active camera:
        plans and Benchmark tasks use them without knowing the session's
        generated name (``camera_000``).  An unknown name lists what exists.
        """
        if isinstance(camera_id, Camera):
            return camera_id
        if isinstance(camera_id, str) and camera_id.lower() in self.CURRENT_NAMES:
            camera_id = None
        if camera_id is None:
            if not self.cameras:
                frame = self.session.get().bounds()
                cam = Camera(width=self.session.config.default_resolution[0],
                             height=self.session.config.default_resolution[1],
                             fov_x_deg=self.session.config.default_fov)
                cam.frame_bounds(frame)
                cam.name = "camera_000"
                self.cameras[cam.name] = cam
            return next(iter(self.cameras.values()))
        if hasattr(camera_id, "name") and not isinstance(camera_id, str):
            camera_id = camera_id.name
        if camera_id not in self.cameras:
            names = sorted(self.cameras)
            raise KeyError(f"camera {camera_id!r} not found; have {names} (CO-27 lists them, CO-08 saves one)")
        return self.cameras[camera_id]

    def _new(self, prefix: str = "camera") -> Camera:
        i = len(self.cameras)
        name = f"{prefix}_{i:03d}"
        while name in self.cameras:
            i += 1
            name = f"{prefix}_{i:03d}"
        return Camera(name=name)

    def _object_center(self, object_id: Optional[str], region_id: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, float]:
        g = self.session.get(object_id)
        if region_id is not None:
            mask = self.session.regions[g.name].mask(region_id)
            pts = g.position[mask]
            if len(pts) == 0:
                raise KeyError(f"region {region_id!r} is empty")
            lo, hi = pts.min(0), pts.max(0)
            return (lo + hi) * 0.5, np.stack([lo, hi]), float(np.linalg.norm(hi - lo) * 0.5)
        bounds = g.bounds()
        return (bounds[0] + bounds[1]) * 0.5, bounds, g.radius()

    # ------------------------------------------------------------ CO-01..08
    def get_camera_info(self, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """CO-01: intrinsics + extrinsics."""
        cam = self.get(camera_id)
        d = cam.to_dict()
        d["intrinsics"] = cam.intrinsics.tolist()
        d["camera_to_world"] = np.linalg.inv(cam.viewmatrix).tolist()
        return d

    def set_camera_pose(self, position=None, target=None, up=None, camera_id: Optional[str] = None,
                        fov_x_deg: Optional[float] = None, resolution=None) -> Dict[str, Any]:
        """CO-02: place the camera explicitly."""
        cam = self.get(camera_id)
        cam.set_pose(position, target, up, fov_x_deg)
        if resolution:
            cam.width, cam.height = _resolution(resolution, (cam.width, cam.height))
        return cam.to_dict()

    def orbit_camera(self, delta_azimuth: float = 0.0, delta_elevation: float = 0.0,
                     pivot=None, camera_id: Optional[str] = None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """CO-03: orbit around a pivot (defaults to the object centre)."""
        cam = self.get(camera_id)
        if pivot is None:
            center, _, _ = self._object_center(object_id)
            pivot = center
        cam.orbit(delta_azimuth, delta_elevation, pivot)
        return cam.to_dict()

    def zoom_camera(self, factor: float, pivot=None, camera_id: Optional[str] = None,
                    object_id: Optional[str] = None) -> Dict[str, Any]:
        """CO-04: ``factor < 1`` moves closer."""
        cam = self.get(camera_id)
        if pivot is None:
            center, _, _ = self._object_center(object_id)
            pivot = center
        cam.zoom(factor, pivot)
        return cam.to_dict()

    def focus_object(self, object_id: Optional[str] = None, camera_id: Optional[str] = None,
                     direction=None, margin: float = 1.25) -> Dict[str, Any]:
        """CO-05: frame the whole object.

        When no ``camera_id`` is given a camera is created if the session has
        none; ``created`` says whether this call made it, so a later
        ``set_camera_pose(camera_id=...)`` never has to guess.

        Focusing an object also makes it the active one: a later call that
        leaves ``object_id`` out edits the object the agent just looked at,
        not whichever asset was loaded first.
        """
        created = camera_id is None and not self.cameras
        cam = self.get(camera_id)
        center, bounds, _ = self._object_center(object_id)
        cam.frame_bounds(bounds, margin=margin, direction=direction)
        g = self.session.get(object_id)
        self.session.active_object = g.name
        out = cam.to_dict()
        out["object"] = g.name
        out["created"] = created
        return out

    def focus_region(self, region_id: str, object_id: Optional[str] = None,
                     camera_id: Optional[str] = None, distance_scale: float = 0.6):
        """CO-06: frame a material region (worth a close look); returns the camera.

        The camera itself, not its description: callers frame a region and then
        render with it (``to_dict`` is what a report wants).
        """
        cam = self.get(camera_id)
        center, bounds, radius = self._object_center(object_id, region_id)
        # direction from the current camera to the region centre
        direction = np.asarray(cam.position) - center
        if np.linalg.norm(direction) < 1e-9:
            direction = np.array([0.0, -1.0, 0.0])
        cam.frame_bounds(bounds, margin=1.6, direction=direction)
        cam.target = [float(v) for v in center]
        cam.metadata["focused_region"] = region_id
        return cam

    def focus_region_pose(self, region_id: str, object_id: Optional[str] = None,
                          camera_id: Optional[str] = None, distance_scale: float = 0.6) -> Dict[str, Any]:
        """CO-06: frame a material region and describe the camera (a report)."""
        return self.focus_region(region_id, object_id, camera_id, distance_scale).to_dict()

    def set_camera_fov(self, fov_x_deg: float, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """CO-07: change horizontal FOV."""
        cam = self.get(camera_id)
        cam.set_fov(fov_x_deg)
        return cam.to_dict()

    def save_camera_pose(self, name: Optional[str] = None, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """CO-08: persist a named pose for later comparison renders."""
        cam = self.get(camera_id)
        snapshot = cam.copy()
        snapshot.name = name or f"{cam.name}_saved{len(self.cameras):03d}"
        snapshot.saved = True
        self.cameras[snapshot.name] = snapshot
        return snapshot.to_dict()

    # ----------------------------------------------------------- CO-09..13
    def generate_orbit_views(self, object_id: Optional[str] = None, num_views: int = 36,
                             azimuth_range=(0.0, 360.0), elevation: float = 10.0,
                             radius: Optional[float] = None, resolution=None,
                             fov_x_deg: Optional[float] = None, margin: float = 1.35) -> List[Camera]:
        """CO-09: evenly spaced ring of cameras around the object."""
        _, bounds, r = self._object_center(object_id)
        center, _, _ = self._object_center(object_id)
        if radius is None:
            radius = r * margin / np.sin(np.deg2rad(fov_x_deg or self.session.config.default_fov) * 0.5) * 0.5
        cams = []
        az0, az1 = azimuth_range
        azs = np.linspace(az0, az1, num_views, endpoint=abs(az1 - az0) < 360.0 - 1e-6)
        for i, az in enumerate(azs):
            cam = self._new("orbit")
            cam.width, cam.height = _resolution(resolution, self.session.config.default_resolution)
            cam.fov_x_deg = fov_x_deg or self.session.config.default_fov
            cam.place_spherical(az, elevation, radius, pivot=center)
            cam.metadata.update({"orbit_index": i, "azimuth": float(az), "elevation": elevation})
            self.cameras[cam.name] = cam
            cams.append(cam)
        return cams

    def turntable_trajectory(self, num_frames: int = 120, azimuth_range=(0.0, 360.0),
                             elevation_range=(-30.0, 30.0), radius: Optional[float] = None,
                             object_id: Optional[str] = None, elevation_profile: str = "sin") -> List[Tuple[float, float, float]]:
        """Continuous turntable trajectory as (azimuth, elevation, radius) tuples.

        A single horizontal ring cannot see the top, bottom or occluded parts;
        with ``elevation_range`` spanning a range, elevation follows a sinusoid
        at ``num_frames / 2`` frequency so azimuth and elevation sweep jointly.
        """
        _, _, r = self._object_center(object_id)
        radius = radius or (r * 3.0)
        az0, az1 = azimuth_range
        el0, el1 = elevation_range
        t = np.arange(num_frames) / float(max(num_frames - 1, 1))
        az = az0 + (az1 - az0) * t
        if abs(el1 - el0) < 1e-9:
            el = np.full(num_frames, el0)
        elif elevation_profile == "sin":
            el = (el0 + el1) * 0.5 + (el1 - el0) * 0.5 * np.sin(2 * np.pi * t - np.pi / 2)
        elif elevation_profile == "ramp":
            el = np.linspace(el0, el1, num_frames)
        elif elevation_profile == "zigzag":
            tri = 2 * np.abs(2 * (t * 2 % 1) - 1) - 1
            el = (el0 + el1) * 0.5 + (el1 - el0) * 0.5 * tri[:num_frames]
        else:
            raise ValueError(f"unknown elevation profile {elevation_profile!r}")
        return [(float(a), float(e), float(radius)) for a, e in zip(az, el)]

    def generate_turntable_views(self, object_id: Optional[str] = None, num_frames: int = 120,
                                 azimuth_range=(0.0, 360.0), elevation_range=(-30.0, 30.0),
                                 radius: Optional[float] = None, resolution=None,
                                 fov_x_deg: Optional[float] = None, prefix: str = "tt") -> List[Camera]:
        """Cameras for :func:`generate_turntable_video` and 360 coverage."""
        center, _, _ = self._object_center(object_id)
        if radius is None:
            r = self._object_center(object_id)[2]
            fov = np.deg2rad(fov_x_deg or self.session.config.default_fov)
            radius = r / np.sin(fov * 0.5) * 1.15
        traj = self.turntable_trajectory(num_frames, azimuth_range, elevation_range, radius, object_id)
        res = _resolution(resolution, self.session.config.default_resolution)
        cams = []
        for i, (az, el, rad) in enumerate(traj):
            cam = Camera(name=f"{prefix}_{i:04d}", width=res[0], height=res[1],
                         fov_x_deg=fov_x_deg or self.session.config.default_fov)
            cam.place_spherical(az, el, rad, pivot=center)
            cam.metadata.update({"turntable_index": i, "azimuth": az, "elevation": el, "radius": rad})
            self.cameras[cam.name] = cam
            cams.append(cam)
        return cams

    def generate_spherical_views(self, object_id: Optional[str] = None, num_views: int = 64,
                                 radius: Optional[float] = None, resolution=None,
                                 fov_x_deg: Optional[float] = None, prefix: str = "sph") -> List[Camera]:
        """CO-11: Fibonacci-sphere sampling of the viewing directions (covers poles)."""
        center, _, r = self._object_center(object_id)
        fov = np.deg2rad(fov_x_deg or self.session.config.default_fov)
        radius = radius or (r / np.sin(fov * 0.5) * 1.2)
        res = _resolution(resolution, self.session.config.default_resolution)
        cams = []
        for i, (az, el) in enumerate(fibonacci_sphere_angles(num_views)):
            cam = Camera(name=f"{prefix}_{i:03d}", width=res[0], height=res[1],
                         fov_x_deg=fov_x_deg or self.session.config.default_fov)
            # avoid exactly +/-90 deg so the up vector stays defined
            cam.place_spherical(az, float(np.clip(el, -89.5, 89.5)), radius, pivot=center)
            cam.metadata.update({"sphere_index": i, "azimuth": float(az), "elevation": float(el)})
            self.cameras[cam.name] = cam
            cams.append(cam)
        return cams

    def generate_local_views(self, region_id: str, object_id: Optional[str] = None, num_views: int = 8,
                             distance: Optional[float] = None, elevation_span: float = 35.0,
                             resolution=None, fov_x_deg: Optional[float] = None,
                             prefix: str = "loc") -> List[Camera]:
        """CO-12: close-ups of a region from around its normal direction."""
        center, bounds, radius = self._object_center(object_id, region_id)
        g = self.session.get(object_id)
        mask = self.session.regions[g.name].mask(region_id)
        nrm = g.ensure_normal()[mask].mean(0)
        nrm = nrm / max(np.linalg.norm(nrm), 1e-9)
        if np.linalg.norm(nrm) < 0.3:
            nrm = np.array([0.0, -1.0, 0.0])
        distance = distance or max(radius * 2.5, 0.1)
        # build a tangent basis around the region normal
        helper = np.array([0.0, 0.0, 1.0]) if abs(nrm[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(nrm, helper)
        t1 /= max(np.linalg.norm(t1), 1e-9)
        t2 = np.cross(nrm, t1)
        res = _resolution(resolution, self.session.config.default_resolution)
        cams = []
        for i in range(num_views):
            ang = 2 * np.pi * i / num_views
            tilt = np.deg2rad(elevation_span)
            d = nrm * np.cos(tilt) + (t1 * np.cos(ang) + t2 * np.sin(ang)) * np.sin(tilt)
            cam = Camera(name=f"{prefix}_{i:03d}", position=center + d * distance, target=center,
                         width=res[0], height=res[1], fov_x_deg=fov_x_deg or self.session.config.default_fov)
            cam.metadata.update({"region": region_id, "local_index": i})
            self.cameras[cam.name] = cam
            cams.append(cam)
        return cams

    # CO-13 lives in perception/coverage.py because it needs rendered views.
