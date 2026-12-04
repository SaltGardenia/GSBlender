"""GSBlender quickstart (standalone, no Blender needed).

    python examples/quickstart.py data/3DGS/kettle_iter30000.ply

Loads a 3DGS / 2DGS asset, inspects it, observes it from a synthetic ring of
views, builds a material region from a screen polygon, edits the material,
renders before/after and writes a diagnostic report under ``runs/``.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


from gsblender.agent_interface.python_sdk import GSBlender  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "data/3DGS/kettle_iter30000.ply"
sdk = GSBlender(workdir="runs/quickstart")
print("loaded:", sdk.load_asset(path, name="object"))
sdk.focus_object()
print("camera:", sdk.get_camera_info()["position"])

# --- observe ---------------------------------------------------------------
print("rgb ->", sdk.render_rgb()["files"]["rgb"])
print("gaussian id ->", sdk.render_gaussian_id()["files"]["gaussian_id"])
print("coverage:", sdk.get_view_coverage()["coverage_ratio"])

# --- select a region from the screen (a polygon around the middle) ---------
cam = sdk.session.views.get_camera()
w, h = cam.width, cam.height
poly = [[w * 0.3, h * 0.1], [w * 0.7, h * 0.1], [w * 0.7, h * 0.6], [w * 0.3, h * 0.6]]
print("region:", sdk.create_region("upper_half", polygon=poly, description="upper half of the object"))

# --- edit material ----------------------------------------------------------
print("material:", sdk.set_material(target="region", region_id="upper_half",
                                     albedo=[0.7, 0.25, 0.12], roughness=0.15, metallic=0.9))
sdk.create_checkpoint("after_edit")
print("render:", sdk.render_current_scene()["files"]["rgb"])
print("region quality:", sdk.evaluate_region_quality("upper_half")["plausibility"])
print("diagnose:", sdk.diagnose_scene()["status"])
print("report:", sdk.generate_diagnostic_report()["report_path"])
