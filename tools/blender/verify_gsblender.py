"""GSBlender API and evaluation harness (runs inside Blender).

Usage (background)::

    blender -b data/blender/kettle.blend --python tools/blender/verify_gsblender.py -- \
        --ply data/3DGS/kettle_iter30000.ply --out runs/verify --size 512 --samples 24

Checks, per module of the development plan:

1. bpy scene reads (SU-01 ... SU-08) against the loaded ``.blend``;
2. gaussian reads from an imported PLY (SU-09 ... SU-16) and from the ``.blend``
   reconstruction via :mod:`gsblender.blender_addon.scene_bridge`;
3. Cycles renders through the bridge, on the ``.blend`` reconstruction and on
   the standalone rasterizer from the identical camera pose, so the two image
   spaces can be compared per view;
4. camera / view generation (CO), selection & regions (GS), materials (ME),
   geometry (GE), physical rendering (PR), evaluation (EV), history (HC);
5. writes a JSON report with every metric and a PNG/EXR contact sheet.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402


def _world_matrix(layer):
    vm = np.asarray(layer.viewmatrix, dtype=np.float64).reshape(4, 4)
    inv = np.linalg.inv(vm)
    return ("flip_z", inv @ np.diag([1.0, 1.0, -1.0, 1.0]))


def main():  # noqa: C901 - one linear verification script
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "verify"))
    ap.add_argument("--only", default="bpy_blend,gsblender")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--name", default=None)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    report = {"blender": None, "checks": {}, "errors": {}}

    import bpy  # noqa: E402

    from gsblender.agent_interface.python_sdk import GSBlender  # noqa: E402
    from gsblender.blender_addon import scene_bridge as bridge  # noqa: E402
    from gsblender.perception.image_io import ImageIO  # noqa: E402
    from gsblender.perception.raster_util import to_straight  # noqa: E402

    report["blender"] = bpy.app.version_string
    name = args.name or os.path.splitext(os.path.basename(bpy.data.filepath))[0]
    out = args.out

    # ---------------------------------------------------------------- SU
    sdk = GSBlender(workdir=os.path.join(out, "sessions"), blender=bridge)
    checks = report["checks"]

    def run(key, fn):
        try:
            checks[key] = fn()
        except Exception as exc:
            report["errors"][key] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    run("SU-01_scene_info", lambda: sdk.get_scene_info())
    run("SU-02_list_objects", lambda: sdk.list_objects())
    run("SU-07_transform", lambda: sdk.get_object_transform(name))
    run("SU-08_lighting", lambda: sdk.get_scene_lighting())

    # blender reconstruction -> gaussian table
    run("blend_extract", lambda: {k: (v.shape if isinstance(v, np.ndarray) else None)
                                  for k, v in bridge.load_gaussians_from_blend(bpy.data.filepath).items()})

    for label, ply in (("blend", None), ("ply", args.ply)):
        if ply is None:
            data = bridge.load_gaussians_from_blend(bpy.data.filepath)
            g = bridge.to_gaussian_object(data, name=f"{name}_blend")
            from gsblender.perception.render_service import get_service

            sdk.session.objects[g.name] = g
            g.render_service = get_service(sdk.session)
            sdk.session.active_object = g.name
            gid = g.name
        else:
            gid = sdk.load_asset(ply, name=f"{name}_ply")["object"]
            gid = sdk.session.active_object

        run(f"{label}_SU-09_count", lambda gid=gid: sdk.get_gaussian_count(gid))
        run(f"{label}_SU-10_attributes", lambda gid=gid: sdk.get_gaussian_attributes(gid))
        run(f"{label}_SU-11_statistics", lambda gid=gid: {k: v for k, v in sdk.get_gaussian_statistics(gid).items()
                                                          if k in ("opacity", "roughness", "metallic")})
        run(f"{label}_SU-12_sh", lambda gid=gid: sdk.get_sh_attributes(gid))
        run(f"{label}_SU-13_distribution", lambda gid=gid: {k: v for k, v in sdk.get_gaussian_distribution(gid).items()
                                                            if k in ("centroid", "axes_extent", "planarity")})
        run(f"{label}_SU-15_normal", lambda gid=gid: sdk.get_gaussian_normal(gid))
        run(f"{label}_SU-16_material", lambda gid=gid: sdk.get_gaussian_material(gid, _first_region(sdk)))
        run(f"{label}_CO-05_focus", lambda gid=gid: sdk.focus_object(gid))
        run(f"{label}_CO-01_camera", lambda: sdk.get_camera_info())

        # Cycles through the bridge vs. toolkit raster from the same pose
        cam = sdk.session.views.get_camera()
        cam.width, cam.height = args.size, args.size
        blend_png = os.path.join(out, f"{label}_cycles.png")
        try:
            bridge.render(dict(position=cam.position, target=cam.target, fov_x_deg=cam.fov_x_deg,
                               camera_id="VerifyCam"), blend_png, samples=args.samples,
                          resolution=(args.size, args.size))
            cycles = np.asarray(ImageIO.load(blend_png))
            ours = to_straight(__import__("gsblender.perception.gaussian_raster", fromlist=["rasterize"]).rasterize(
                sdk.session.get(gid), cam.viewmatrix, cam.projection, cam.width, cam.height))
            ours8 = np.clip(ours, 0, 1) ** (1 / 2.2)
            ImageIO.save(os.path.join(out, f"{label}_raster.png"), ours8)
            # compare only where both images show object
            fa = cycles[..., :3] if cycles.ndim == 3 else np.repeat(cycles[..., None], 3, 2)
            lb = _lum(fa)
            la = _lum(ours8[..., :3])
            mask = (lb > 0.03) & (la > 0.03)
            corr = float(np.corrcoef(lb[mask], la[mask])[0, 1]) if mask.sum() > 100 else None
            checks[f"{label}_render_compare"] = {
                "mask_fraction": float(mask.mean()),
                "luminance_corr": corr,
                "mean_lum_cycles": float(lb.mean()),
                "mean_lum_raster": float(la.mean()),
            }
        except Exception as exc:
            report["errors"][f"{label}_render"] = f"{type(exc).__name__}: {exc}"

        if label == "ply":
            run("CO-09_orbit", lambda gid=gid: _views(sdk, gid, "orbit"))
            run("CO-11_spherical", lambda gid=gid: _views(sdk, gid, "spherical"))
            run("CO-14_coverage", lambda gid=gid: sdk.get_view_coverage(gid))
            run("CO-13_adaptive", lambda gid=gid: sdk.adaptive_view_sampling(gid, max_views=8, initial_views=4))
            run("CO-16_rgb", lambda gid=gid: _channels(sdk, gid))
            run("CO-23_gaussian_id", lambda gid=gid: _id_map(sdk, gid))
            run("GS-10_polygon", lambda gid=gid: _polygon_region(sdk, gid))
            run("GS-09_screen_mask", lambda gid=gid: _mask_selection(sdk, gid))
            run("GS-25_propagate", lambda gid=gid: _propagate(sdk, gid))
            run("ME-21_smooth", lambda gid=gid: _material_flow(sdk, gid, out))
            run("GE-15_normal_refit", lambda gid=gid: sdk.estimate_surface_normal(gid, None, k=8))
            run("PR-01_physical", lambda gid=gid: _physical(sdk, gid, out))
            run("PR-04_relight", lambda gid=gid: sdk.render_novel_lighting(camera_id=None, preset="outdoor"))
            run("PR-22_trace", lambda gid=gid: sdk.trace_gaussian_rays())
            run("EV-22_diagnose", lambda gid=gid: sdk.diagnose_scene(gid))
            run("HC-06_checkpoint", lambda: sdk.create_checkpoint("verify"))
            run("HC-03_undo", lambda: sdk.undo_action())
            run("HC-04_redo", lambda: sdk.redo_action())
            run("HC-01_history", lambda: sdk.get_operation_history(limit=5))

    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        from gsblender.core.results import to_jsonable

        json.dump(to_jsonable({"blender": report["blender"], "checks": checks, "errors": report["errors"]}),
                  f, indent=2)
    print("VERIFY_DONE", os.path.join(out, "report.json"), "errors:", list(report["errors"]))


def _lum(img):
    return img[..., :3] @ np.array([0.2126, 0.7152, 0.0722])


def _first_region(sdk):
    for rs in sdk.session.regions.values():
        if rs.material:
            return next(iter(rs.material))
    return None


def _views(sdk, gid, kind):
    if kind == "orbit":
        res = sdk.generate_orbit_views(gid, num_views=6)
    else:
        res = sdk.generate_spherical_views(gid, num_views=8)
    return {"num_views": res["num_views"]}


def _channels(sdk, gid):
    out = {}
    for ch in ("rgb", "depth", "normal", "albedo", "roughness", "metallic", "visibility"):
        out[ch] = sdk._channel(ch, object_id=gid)["files"].get(ch)
    return out


def _id_map(sdk, gid):
    cam = sdk.session.views.get_camera()
    obs = sdk.session.perception.render(cam, gid, channels=["gaussian_id", "alpha"], save=False, collect_visibility=False)
    idm = obs.maps["gaussian_id"]
    ys, xs = np.nonzero(idm >= 0)
    px = (int(xs[len(xs) // 2]), int(ys[len(ys) // 2]))
    hit = sdk.inspect_pixel(px[0], px[1], object_id=gid)
    pix = sdk.session.perception.pixels_of_gaussian([hit["gaussian_id"]], cam, gid)
    return {"distinct_ids": int(len(np.unique(idm[idm >= 0]))), "pixel_query": hit["gaussian_id"],
            "pixels_back": pix["pixel_count"]}


def _polygon_region(sdk, gid):
    cam = sdk.session.views.get_camera()
    w, h = cam.width, cam.height
    poly = [[w * 0.25, h * 0.25], [w * 0.75, h * 0.25], [w * 0.75, h * 0.75], [w * 0.25, h * 0.75]]
    sel = sdk.select_by_polygon(poly, object_id=gid, camera_id=cam.name, point_mode="pixel")
    reg = sdk.create_region("region_poly", object_id=gid, description="polygon selection")
    return {"selected": sel["selected"], "region_count": reg["count"]}


def _mask_selection(sdk, gid):
    cam = sdk.session.views.get_camera()
    obs = sdk.session.perception.render(cam, gid, channels=["alpha"], save=False, collect_visibility=False)
    a = obs.maps["alpha"]
    mask = a > 0.5
    cams = [cam] + list(sdk.session.cameras[c] for c in list(sdk.session.cameras)[:3] if c != cam.name)
    sel = sdk.select_by_screen_mask(mask, object_id=gid, camera_id=cam.name, cameras=cams[1:], threshold=0.6)
    return {"selected": sel["selected"], "views": len(sel["views"])}


def _propagate(sdk, gid):
    sdk.create_region("region_grow", object_id=gid)
    return sdk.propagate_region_multiview("region_grow", object_id=gid, num_views=6)


def _material_flow(sdk, gid, out):
    sdk.create_checkpoint("before_material")
    base = sdk.get_material(object_id=gid)
    sdk.set_material(target="region", region_id=_first_region(sdk), albedo=[0.8, 0.25, 0.1],
                     roughness=0.25, metallic=0.9)
    after = sdk.get_material(object_id=gid, region_id=_first_region(sdk))
    sdk.smooth_material(region_id=_first_region(sdk), iterations=1, strength=0.3)
    sdk.undo_action()
    restored = sdk.get_material(object_id=gid, region_id=_first_region(sdk))
    return {"before": {k: base[k] for k in ("albedo", "roughness", "metallic")},
            "after": {k: after[k] for k in ("albedo", "roughness", "metallic")},
            "restored_roughness": restored["roughness"]}


def _physical(sdk, gid, out):
    cam = sdk.session.views.get_camera()
    obs = sdk.session.pipeline.render(cam, gid, channels=["rgb", "alpha"], save=True)
    from gsblender.perception.image_io import ImageIO

    ImageIO.save(os.path.join(out, "physical.png"), np.clip(obs.maps["rgb"], 0, 1) ** (1 / 2.2))
    return {"stats": obs.stats, "files": [a.path for a in obs.artifacts]}


if __name__ == "__main__":
    main()
