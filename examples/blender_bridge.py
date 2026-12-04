"""Drive GSBlender from inside Blender (Cycles rendering + scene reads).

    blender -b data/blender/kettle.blend --python examples/blender_bridge.py

The ``scene_bridge`` module exposes Blender scene reads to the Scene
Understanding layer and renders through Cycles; the toolkit itself keeps doing
selection / material / history work on the gaussian data.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)



from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.blender_addon import scene_bridge  # noqa: E402

sdk = GSBlender(workdir="runs/blender_bridge", blender=scene_bridge)
g = scene_bridge.to_gaussian_object(
    scene_bridge.load_gaussians_from_blend(scene_bridge._bpy().data.filepath), name="blend_gaussians")
sdk.session.objects[g.name] = g
sdk.session.active_object = g.name

print("blender scene:", sdk.get_scene_info()["blender_scene"])
print("gaussians:", sdk.get_gaussian_count())
print("bounds:", sdk.get_object_bounds())
sdk.focus_object()
cam = sdk.get_camera_info()
print("cycles render:", scene_bridge.render(dict(viewmatrix=cam["viewmatrix"], fov_x_deg=cam["fov_x_deg"],
                                                 camera_id="ExampleCam"),
                                             "runs/blender_bridge/cycles.png", samples=16))
print("toolkit render:", sdk.render_current_scene()["files"]["rgb"])
