"""Batch verification over every asset in ``data/`` (runs inside Blender).

For each of the 10 reconstruction pairs it

1. opens ``data/blender/<asset>.blend`` and resolves the gaussian table from the
   baked PBR textures (``scene_bridge.load_gaussians_from_blend``),
2. renders the same camera pose in Cycles (through the bridge) and with the
   toolkit rasterizer on the ``.ply`` / ``.npz`` gaussian cloud,
3. compares both images per view (luminance correlation after robust
   alignment of exposure / brightness, plus an alpha silhouette IoU),
4. runs a short API smoke test (regions, material edit + undo, physical render,
   diagnostics) and writes ``report.json`` + per-view contact sheets.

    blender -b --python tools/blender/batch_verify.py -- --out runs/batch --size 256
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402


def _load_npz(path):
    """Load a derived gaussian table (``GaussianObject.from_table``)."""
    from gsblender.core.gaussian import GaussianObject

    z = np.load(path)
    return GaussianObject.from_table(z, name=os.path.basename(path).replace("_gaussians.npz", ""))


def _lum(img):
    return img[..., :3] @ np.array([0.2126, 0.7152, 0.0722])


def compare(ref_rgb, test_rgb, ref_alpha=None):
    """Robust similarity: brightness-normalised luminance correlation + silhouette IoU."""
    a = _lum(ref_rgb)
    b = _lum(test_rgb)
    if ref_alpha is not None:
        ra = ref_alpha > 0.5
    else:
        ra = a > max(0.02, np.percentile(a, 60))
    ta = b > 0.02
    if ra.sum() < 50 or ta.sum() < 50:
        return {"mask_iou": None, "lum_corr": None}
    iou = float((ra & ta).sum() / max((ra | ta).sum(), 1))
    m = ra & ta
    if m.sum() < 50 or np.std(a[m]) < 1e-6 or np.std(b[m]) < 1e-6:
        return {"mask_iou": iou, "lum_corr": None}
    gain = float(np.percentile(a[m], 90) / max(np.percentile(b[m], 90), 1e-6))
    corr = float(np.corrcoef(a[m], b[m] * gain)[0, 1])
    return {"mask_iou": iou, "lum_corr": corr, "gain": gain}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "batch"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--assets", nargs="*", default=None)
    a = ap.parse_args(argv)
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    import bpy  # noqa: E402 (required)

    from gsblender.agent_interface.python_sdk import GSBlender
    from gsblender.blender_addon import scene_bridge as bridge
    from gsblender.perception.image_io import ImageIO
    from gsblender.perception.raster_util import to_straight

    blends = sorted(os.listdir(os.path.join(ROOT, "data", "blender")))
    names = a.assets or [os.path.splitext(f)[0] for f in blends]
    report = {}
    for name in names:
        rec = {"stages": {}, "errors": {}}
        t0 = time.time()
        blend = os.path.join(ROOT, "data", "blender", name + ".blend")
        if not os.path.exists(blend):
            report[name] = {"stages": {}, "errors": {"main": "blend file missing"}}
            print("BATCH", name, "skipped: blend missing", flush=True)
            continue
        npz = os.path.join(ROOT, "data", "derived", name + "_gaussians.npz")
        sdk = GSBlender(workdir=os.path.join(a.out, "sessions", f"{name}_{int(time.time())}"))
        views = []
        try:
            # always load the reconstruction scene so Cycles shows the asset
            try:
                bpy.ops.wm.open_mainfile(filepath=blend)
            except RuntimeError as exc:
                # Blender can abort a file load in background mode (C++ exception);
                # the rest of the pipeline must still be verified
                rec["errors"]["open_blend"] = str(exc)
            have_table = os.path.exists(npz)
            if have_table:
                g = _load_npz(npz)
                from gsblender.perception.render_service import get_service

                sdk.session.objects[g.name] = g
                g.render_service = get_service(sdk.session)
                sdk.session.active_object = g.name
                rec["stages"]["load"] = {"source": "npz", "count": g.count}
            else:
                data = bridge.load_gaussians_from_blend(blend)
                g = bridge.to_gaussian_object(data, name=name + "_blend")
                from gsblender.perception.render_service import get_service

                sdk.session.objects[g.name] = g
                g.render_service = get_service(sdk.session)
                sdk.session.active_object = g.name
                rec["stages"]["load"] = {"source": "blend", "count": g.count}
            # camera poses: front, right, back-left - fitted exactly like the
            # toolkit's ``focus_object`` so both images share the framing
            sdk.focus_object()
            base = sdk.session.views.get_camera()
            base.width = base.height = a.size
            pivot = list(base.target)
            radius = base.spherical()["radius"]
            az0 = base.spherical()["azimuth"]
            cams = []
            for i, daz in enumerate((0.0, 120.0, 240.0)):
                cam = base.copy()
                cam.name = f"orbit_{i + 1:03d}"
                cam.place_spherical(az0 + daz, 10.0, radius, pivot=pivot)
                sdk.session.cameras[cam.name] = cam
                cams.append(cam)
            for i, cam in enumerate(cams):
                png = os.path.abspath(os.path.join(a.out, f"{name}_cycles_{i}.png"))
                bridge.render(dict(position=cam.position, target=cam.target, fov_x_deg=cam.fov_x_deg,
                                   viewmatrix=cam.viewmatrix.tolist(),
                                   camera_id=f"Verify_{i}"), png, samples=a.samples, resolution=(a.size, a.size))
                cyc = np.asarray(ImageIO.load(png))
                from gsblender.perception.gaussian_raster import rasterize

                ch = rasterize(g, cam.viewmatrix, cam.projection, a.size, a.size)
                ours = to_straight(ch)
                ImageIO.save(os.path.join(a.out, f"{name}_raster_{i}.png"), np.clip(ours, 0, 1) ** (1 / 2.2))
                views.append({**compare(cyc, np.clip(ours, 0, 1) ** (1 / 2.2), ref_alpha=ch.alpha),
                              "camera": cam.name})
            rec["stages"]["compare"] = views
            # API smoke
            sdk.focus_object()
            sdk.session.views.get_camera().width = sdk.session.views.get_camera().height = 192
            sdk.create_region("r", indices=np.arange(min(500, g.count)))
            sdk.set_material(target="region", region_id="r", metallic=0.9, roughness=0.2)
            rec["stages"]["material"] = sdk.get_material(region_id="r")
            sdk.undo_action()
            rec["stages"]["undo"] = sdk.get_material(region_id="r")["roughness"]
            rec["stages"]["physical"] = sdk.render_current_scene()["stats"]
            rec["stages"]["diagnose"] = sdk.diagnose_scene()["status"]
        except Exception as exc:
            rec["errors"]["main"] = f"{type(exc).__name__}: {exc}"
            rec["errors"]["traceback"] = traceback.format_exc()[-1500:]
            traceback.print_exc()
        rec["seconds"] = round(time.time() - t0, 1)
        report[name] = rec
        print("BATCH", name, "errors:", list(rec["errors"]), rec.get("stages", {}).get("compare"), flush=True)
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print("BATCH_DONE", os.path.join(a.out, "report.json"), flush=True)


if __name__ == "__main__":
    main()
