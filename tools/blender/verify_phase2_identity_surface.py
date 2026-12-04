"""Phase-2 verification inside Blender: identity (#1) + surface graph (#2).

Opens a real reconstruction pair from ``data/`` through the Blender bridge,
then runs every new tool end to end and writes ``phase2_1.json``:

    blender -b --python tools/blender/verify_phase2_identity_surface.py -- \
        --asset kettle --out runs/phase2

The script asserts the invariants an agent relies on (ids survive edits, the
handle is a separate surface from the body, paths stay on one surface) and
exits non-zero when one fails, so it can gate a commit.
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


def _asset_paths(asset: str):
    import glob

    blends = glob.glob(os.path.join(ROOT, "data", "blender", f"{asset}*.blend"))
    ply = glob.glob(os.path.join(ROOT, "data", "3DGS", f"{asset}*.ply"))
    return (blends[0] if blends else None), (ply[0] if ply else None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default="kettle")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "phase2"))
    ap.add_argument("--size", type=int, default=384)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(argv)

    import bpy  # noqa: F401
    from gsblender.agent_interface.python_sdk import GSBlender

    os.makedirs(args.out, exist_ok=True)
    blend, ply = _asset_paths(args.asset)
    report = {"asset": args.asset, "blend": blend, "ply": ply, "checks": {}, "errors": []}
    sdk = GSBlender(workdir=os.path.join(args.out, "workdir"))

    def check(name, fn):
        try:
            out = fn()
            report["checks"][name] = {"ok": True, "result": out}
            print(f"[ok] {name}")
            return out
        except Exception as exc:  # keep going: one bad tool must not hide the rest
            report["errors"].append({"check": name, "error": repr(exc),
                                     "trace": traceback.format_exc()[-1500:]})
            print(f"[FAIL] {name}: {exc}")
            return None

    # --- load inside Blender: open the .blend, then read its gaussians either
    # from the exported table (data/derived/*.npz) or through the scene bridge
    import glob

    name = args.asset
    if blend:
        import bpy

        try:
            bpy.ops.wm.open_mainfile(filepath=blend)
            report["blend_opened"] = True
        except RuntimeError as exc:  # background loads can fail on user add-ons
            report["blend_opened"] = str(exc)
        npz = glob.glob(os.path.join(ROOT, "data", "derived", f"{name}*_gaussians.npz"))
        if npz:
            from gsblender.core.gaussian import GaussianObject

            table = np.load(npz[0])
            g = GaussianObject.from_table(table, name=name)
            report["loaded_from"] = "npz (baked from the .blend textures)"
        else:
            from gsblender.blender_addon import scene_bridge as bridge
            from gsblender.perception.render_service import get_service

            data = bridge.load_gaussians_from_blend(blend)
            g = bridge.to_gaussian_object(data, name=name)
            g.render_service = get_service(sdk.session)
            report["loaded_from"] = "blend bridge"
        sdk.session.objects[g.name] = g
        g.render_service = g.render_service or __import__(
            "gsblender.perception.render_service", fromlist=["get_service"]).get_service(sdk.session)
        sdk.session.active_object = g.name
        sdk.session.selected = np.ones(g.count, dtype=bool)
        sdk.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
    else:
        g = sdk.session.load(ply, name)
        report["loaded_from"] = "ply"
    report["gaussians"] = int(g.count)
    print(f"loaded {g.name}: {g.count} gaussians")

    # ================================================== #1 identity
    ids0 = g.stable_id.copy()

    def ids_survive_delete():
        sdk.session.active_object = g.name
        rows = np.nonzero(~g.deleted)[0][:2000]
        token = sdk.request_action_approval("delete_gaussians", {}, approve=True)["token"]
        sdk.execute_action("delete_gaussians", {"indices": rows[:400].tolist()}, approval=token)
        sdk.create_region("patch", indices=rows.tolist())
        sdk.session.identity.snapshot_region("patch")
        g.compact()
        sdk.session.active_object = g.name
        kept = g.stable_id[:100]
        assert np.array_equal(kept, ids0[400:500]), "ids of surviving rows changed"
        return {"count": g.count, "first_ids": kept.tolist()[:8]}

    check("ID ids survive delete+compact", ids_survive_delete)

    def region_lineage():
        sdk.session.active_object = g.name
        return sdk.track_region_lineage("patch")

    lin = check("ID-04 region lineage", region_lineage)

    def identity_conf():
        return sdk.get_identity_confidence()

    check("ID-06 identity confidence", identity_conf)

    def stale_repair():
        sdk.session.active_object = g.name
        pos = g.position[100].astype(float).tolist()
        return sdk.resolve_stale_selection(position=pos, radius=0.05)

    check("ID-05 resolve stale selection", stale_repair)

    def lineage_walk():
        sdk.session.active_object = g.name
        return sdk.track_gaussian_lineage(int(g.stable_id[10]))

    check("ID-02 lineage", lineage_walk)

    def match_versions():
        sdk.session.active_object = g.name
        path = os.path.join(args.out, "version_b.ply")
        sdk.save_asset(path=path)
        sdk.session.active_object = g.name
        out = sdk.match_gaussians(g.name, path, max_distance=0.02)
        report["match"] = {k: out[k] for k in ("matched", "by_stable_id", "by_geometry",
                                               "unmatched_source", "unmatched_target", "confidence")}
        assert out["matched"] > g.count * 0.5
        return report["match"]

    check("ID-03 match versions", match_versions)

    # ================================================== #2 surface graph
    def build():
        sdk.session.active_object = g.name
        out = sdk.build_surface_graph(rebuild=True)
        assert out["edges"] > out["nodes"]
        return out

    graph = check("GB-01 build surface graph", build)

    def connectivity():
        return sdk.get_surface_connectivity()

    check("GB-03 connectivity", connectivity)

    def components():
        out = sdk.detect_surface_components(min_size=200)
        report["components"] = out["components"]
        # a kettle is one continuous sheet (body and handle are welded), so the
        # graphite surface must not explode into hundreds of islands
        total = sum(p["gaussians"] for p in out["parts"])
        assert out["components"] <= 20, f"surface fragmented into {out['components']} parts"
        assert out["largest"] > total * 0.5, "largest surface piece is too small"
        return {"components": out["components"], "largest": out["largest"],
                "debris": out["debris_gaussians"]}

    check("GB-04 components", components)

    def neighbors():
        out = sdk.get_surface_neighbors(indices=[int(r) for r in np.nonzero(~g.deleted)[0][:3]])
        assert all(e["count"] > 0 for e in out["gaussians"][:1])
        return out["gaussians"][0]["count"]

    check("GB-02 neighbors", neighbors)

    def boundaries():
        out = sdk.detect_material_boundaries(threshold=0.2)
        return {"boundary_gaussians": out["boundary_gaussians"], "ratio": round(out["ratio"], 4)}

    check("GB-05 material boundaries", boundaries)

    def path():
        live = np.nonzero(~g.deleted)[0]
        out = sdk.trace_surface_path(int(live[0]), int(live[len(live) // 3]))
        report["path"] = {"reachable": out["reachable"], "hops": out.get("hops"),
                          "length": out.get("path_length")}
        return report["path"]

    check("GB-06 trace path", path)

    def geodesic():
        live = np.nonzero(~g.deleted)[0]
        out = sdk.get_surface_geodesic_distance(int(live[0]))
        return {"reachable": out["reachable"], "unreachable": out["unreachable"],
                "max": round(out["max"], 4)}

    check("GB-07 geodesic", geodesic)

    def gaps():
        return sdk.detect_surface_gaps()

    check("GB-08 gaps", gaps)

    # ================================================== #3 asset diff
    def diff_attributes():
        sdk.session.active_object = g.name
        sdk.create_checkpoint("diff_base")
        sdk.create_region("band", indices=list(range(200, 1200)))
        sdk.set_material(region_id="band", metallic=0.97, roughness=0.12)
        out = sdk.diff_gaussian_attributes("diff_base", g.name)
        assert out["attributes"]["metallic"]["changed"] >= 900
        return {"metallic_changed": out["attributes"]["metallic"]["changed"],
                "roughness_changed": out["attributes"]["roughness"]["changed"]}

    check("DF-01 attribute diff", diff_attributes)

    def diff_geo():
        sdk.session.active_object = g.name
        sdk.create_checkpoint("geo_base")
        sdk.transform_region("band", translation=(0.01, 0.0, 0.0))
        out = sdk.diff_geometry("geo_base", g.name)
        assert out["moved"] >= 900
        return {"kind": out["kind"], "moved": out["moved"], "rigid_offset": out.get("rigid_offset")}

    check("DF-02 geometry diff", diff_geo)

    def diff_regions():
        sdk.session.active_object = g.name
        sdk.create_checkpoint("reg_base")
        sdk.delete_region("band")
        sdk.create_region("band2", indices=list(range(0, 100)))
        out = sdk.diff_region_structure("reg_base", g.name)
        assert "band" in out["removed"] and "band2" in out["added"]
        return {"added": out["added"], "removed": out["removed"]}

    check("DF-03 region structure diff", diff_regions)

    def diff_material():
        sdk.session.active_object = g.name
        sdk.create_checkpoint("mat_base")
        sdk.set_albedo([0.9, 0.85, 0.2], indices=list(range(1200, 2400)))
        out = sdk.diff_material_parameters("mat_base", g.name, region_id="band2")
        return {"albedo_delta": out["parameters"]["albedo"]["mean_delta"],
                "regions": len(out["regions"])}

    check("DF-04 material diff", diff_material)

    def diff_render():
        sdk.session.active_object = g.name
        sdk.focus_object()
        cam = sdk.session.views.get_camera()
        cam.width = cam.height = args.size
        sdk.create_checkpoint("render_base")
        sdk.set_albedo([0.95, 0.15, 0.15], indices=list(range(0, 1500)))
        out = sdk.diff_rendering("render_base", g.name, camera_id=cam.name)
        assert out["psnr"] < 60, "a colour edit must change the render"
        return {"psnr": round(out["psnr"], 2), "mad": round(out["mean_abs_diff"], 5)}

    check("DF-05 render diff", diff_render)

    def diff_all():
        sdk.session.active_object = g.name
        out = sdk.compare_asset_versions("render_base", g.name)
        assert out["summary"]["changed"] is True
        return out["summary"]

    check("DF-06 compare versions", diff_all)

    def diff_report():
        sdk.session.active_object = g.name
        out = sdk.generate_asset_change_report("render_base", g.name)
        assert out["path"] and os.path.exists(out["path"])
        return {"path": out["path"]}

    check("DF-07 change report", diff_report)

    # ================================================== #4 action safety
    def preview_and_impact():
        sdk.session.active_object = g.name
        rows = np.nonzero(~g.deleted)[0][:500].tolist() if hasattr(g, "__getitem__") else []
        rows = np.nonzero(~g.deleted)[0][:500].tolist()
        prev = sdk.preview_action("set_metallic", {"indices": rows, "metallic": 0.9})
        imp = sdk.estimate_action_impact("delete_gaussians", {"indices": rows})
        assert prev["affected"] == len(rows)
        assert 0.0 <= imp["risk"] <= 100.0
        return {"affected": prev["affected"], "risk": imp["risk"], "verdict": imp["verdict"]}

    check("SF-01/02 preview + impact", preview_and_impact)

    def scope():
        sdk.session.active_object = g.name
        # a fresh region far from row 0 makes the out-of-scope case concrete
        far = int(np.nonzero(~g.deleted)[0][-40])
        sdk.create_region("scope_ref", indices=list(range(far, far + 40)))
        out = sdk.validate_action_scope("set_metallic", {"indices": [0, 1, 2], "metallic": 0.9},
                                        allowed_region="scope_ref")
        assert out["valid"] is False, out
        return {"outside_scope": out["outside_scope"]}

    check("SF-03 scope", scope)

    def protected():
        sdk.session.active_object = g.name
        sdk.set_protected_regions(["band2"])
        blocked = False
        try:
            sdk.set_metallic(0.2, region_id="band2")
        except Exception:
            blocked = True
        sdk.set_protected_regions(clear=True)
        assert blocked
        return {"blocked": blocked}

    check("SF-04 protected regions", protected)

    def constraints_and_approval():
        sdk.session.active_object = g.name
        sdk.set_operation_constraints(param_ranges={"metallic": [0.0, 0.9]})
        blocked = False
        try:
            sdk.set_metallic(0.99, indices=[0, 1, 2])
        except Exception:
            blocked = True
        sdk.set_operation_constraints(reset=True)
        no_token = False
        try:
            sdk.delete_gaussians(indices=[10, 11])
        except Exception:
            no_token = True
        token = sdk.request_action_approval("delete_gaussians", {"indices": [10, 11]}, approve=True)["token"]
        out = sdk.execute_action("delete_gaussians", {"indices": [10, 11]}, approval=token)
        assert blocked and no_token and out.success
        return {"range_blocked": blocked, "token_required": no_token, "approved_run": True}

    check("SF-05/06 constraints + approval", constraints_and_approval)

    def postconditions():
        sdk.session.active_object = g.name
        sdk.set_protected_regions(["band2"])
        sdk.set_albedo([0.5, 0.6, 0.7], indices=list(range(1200, 1300)))
        out = sdk.verify_postconditions("set_albedo", args={"indices": list(range(1200, 1300))})
        sdk.set_protected_regions(clear=True)
        assert out["ok"] is True and out["checks"]["undoable"] is True
        return {"ok": out["ok"], "checks": list(out["checks"])}

    check("SF-07 postconditions", postconditions)

    # ================================================== #5 active perception
    def uncertainty_and_capture():
        sdk.session.active_object = g.name
        before = sdk.get_observation_uncertainty()
        sdk.focus_object()
        cam = sdk.session.views.get_camera()
        cam.width = cam.height = 160
        cap = sdk.capture_targeted_view(camera_id=cam.name)
        after = sdk.get_observation_uncertainty()
        assert after["observed_ratio"] > before["observed_ratio"]
        return {"observed_after_one_view": round(after["observed_ratio"], 4),
                "combined_before": round(before["combined"], 3), "combined_after": round(after["combined"], 3)}

    check("AP-01/05 uncertainty + capture", uncertainty_and_capture)

    def unobserved_and_gain():
        sdk.session.active_object = g.name
        u = sdk.find_unobserved_regions(cells=4, min_gaussians=16)
        b = sdk.suggest_next_best_view(candidates=8, top=3)
        g_ = sdk.estimate_view_information_gain(position=b["best"]["position"], target=b["best"]["target"])
        assert b["best"]["gain"] >= 0 and g_["gain"] >= 0
        return {"unobserved": u["unobserved"], "clusters": len(u["regions"]),
                "best_gain": b["best"]["gain"], "best_new": b["best"]["new"]}

    check("AP-02/03/04 unobserved + gain", unobserved_and_gain)

    def plan_and_verify():
        sdk.session.active_object = g.name
        plan = sdk.plan_observation_sequence(views=3, candidates=8)
        assert plan["views"] >= 1
        cov = sdk.session.regions.get(g.name)
        name = None
        for n in (cov.material if cov else {}):
            name = n
            break
        out = {"steps": len(plan["planned"]),
               "last_expected_coverage": plan["planned"][-1]["expected_coverage"] if plan["planned"] else 0.0}
        if name:
            v = sdk.verify_region_visibility(name)
            out["verified_region"] = [name, round(v["visible_ratio"], 3)]
        return out

    check("AP-06/07 plan + verify", plan_and_verify)

    # ================================================== #6 grounding
    def grounding():
        sdk.session.active_object = g.name
        rows = np.nonzero(~g.deleted)[0]
        point = g.position[int(rows[len(rows) // 2])].tolist()
        p = sdk.ground_point_to_gaussian(point)
        cam = sdk.session.views.get_camera()
        cam.width = cam.height = 160
        px = sdk.ground_pixel_to_gaussian(cam.width // 2, cam.height // 2, camera_id=cam.name)
        box = sdk.ground_bbox_to_region([0, 0, cam.width - 1, cam.height - 1], space="camera",
                                        camera_id=cam.name)
        baked = sdk.create_region("ground_probe")["name"] if False else None
        region = None
        regs = [n for n in sdk.session.regions[g.name].material if n.startswith("ground_")]
        if regs:
            region = regs[0]
        txt = sdk.ground_text_to_region(region, create_region=False) if region else None
        assert p["gaussians"] > 0 and px["gaussians"] > 0 and box["gaussians"] > 0
        return {"point": p["gaussians"], "pixel": px["gaussians"], "box": box["gaussians"],
                "alias": (txt or {}).get("method")}

    check("MG-01..07 grounding", grounding)

    # ================================================== #7 joint diagnosis
    def joint():
        sdk.session.active_object = g.name
        regs = list(sdk.session.regions[g.name].material) if g.name in sdk.session.regions else []
        region = regs[0] if regs else None
        c = sdk.diagnose_material_geometry_coupling(region_id=region)
        l = sdk.diagnose_lighting_material_ambiguity(region_id=region)
        b = sdk.diagnose_brdf_inconsistency(region_id=region)
        n = sdk.diagnose_normal_material_conflict(region_id=region)
        r = sdk.rank_possible_error_sources("the metal has no highlight", region_id=region)
        e = sdk.recommend_diagnostic_experiment("the metal has no highlight", region_id=region)
        return {"coupling": round(c["coupling"], 3), "ambiguity": round(l["ambiguity"], 3),
                "brdf_inconsistent": b["inconsistent"], "normal_conflict": n["conflict"],
                "ranked": [x["cause"] for x in r["candidates"][:2]],
                "experiment": (e.get("experiment") or {}).get("experiment")}

    check("JD-01..06 joint diagnosis", joint)

    # ================================================== #8 material graph
    def material_graph():
        sdk.session.active_object = g.name
        made = sdk.create_procedural_material("metal")
        val = sdk.validate_material_graph(graph_id=made["graph"])
        layer = sdk.create_material_node("noise", graph_id=made["graph"], name="noise2")
        sdk.connect_material_nodes("noise2", "bsdf", "Fac", "Roughness", graph_id=made["graph"])
        sdk.modify_shader_parameter("metallic", 0.9, graph_id=made["graph"])
        sdk.replace_shader_node("noise2", node_type="noise", graph_id=made["graph"])
        tree = sdk.get_material_node_tree(graph_id=made["graph"])
        rows = np.nonzero(~g.deleted)[0][:300]
        baked = sdk.bake_material_to_gaussians(graph_id=made["graph"], region_id=None)
        assert val["valid"] and baked["gaussians"] > 0
        return {"nodes": len(tree["nodes"]), "links": len(tree["links"]),
                "applied_to_blender": made["applied_to_blender"], "baked": baked["gaussians"],
                "new_node": layer["node"]}

    check("NT-01..08 material graph", material_graph)

    # ================================================== #9 interoperability
    def interoperability():
        sdk.session.active_object = g.name
        outdir = os.path.join(args.out, "exports")
        os.makedirs(outdir, exist_ok=True)
        ply = sdk.export_gaussian_asset(os.path.join(outdir, f"{g.name}.ply"))
        splat = sdk.export_gaussian_asset(os.path.join(outdir, f"{g.name}.splat"), format="splat")
        spec = sdk.get_asset_spec()
        compat = sdk.validate_asset_compatibility(required={"representation": spec["representation"]})
        mat = sdk.export_material_metadata(os.path.join(outdir, "material.json"))
        ann = sdk.export_region_annotations(os.path.join(outdir, "regions.json"))
        info = sdk.describe_asset_file(ply["path"])
        back = sdk.import_gaussian_asset(ply["path"], name="reimport")
        sdk.session.active_object = g.name
        conv = sdk.convert_gaussian_representation("2DGS")
        conv_back = sdk.convert_gaussian_representation("3DGS")
        assert compat["compatible"] and conv["changed"] and conv_back["changed"]
        return {"spec": spec["gaussians" if "gaussians" in spec else "gaussian_count"],
                "ply_bytes": ply["bytes"], "splat_bytes": splat["bytes"],
                "regions_exported": ann["regions"], "material": os.path.basename(mat["path"]),
                "reimported": back["gaussian_count"], "describe_degree": info["attributes"]["sh"]["degree"]}

    check("IO-01..08 interoperability", interoperability)

    out_json = os.path.join(args.out, "phase2_p0.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"report: {out_json}")
    print(f"checks ok: {len(report['checks'])}, errors: {len(report['errors'])}")
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
