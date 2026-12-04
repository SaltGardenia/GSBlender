"""Camera, view generation, rendering, AOV and Gaussian ID mapping."""

from gsblender.perception.camera import Camera
from gsblender.perception.camera_manager import CameraManager
from gsblender.perception.gaussian_raster import RenderChannel, eval_sh, project_points, rasterize
from gsblender.perception.render_aov import AOV_CHANNELS, Observation, PerceptionRenderer

__all__ = [
    "Camera", "CameraManager", "RenderChannel", "eval_sh", "project_points", "rasterize",
    "AOV_CHANNELS", "Observation", "PerceptionRenderer",
]
