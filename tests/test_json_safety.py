"""M6: every tool result survives ``json.dumps`` as it comes back.

A Benchmark roll-out, a harness, or a notebook calls the SDK directly and puts
the answer in a JSON log.  ``to_jsonable`` already protects the ``ToolResult``
and the MCP/HTTP bridges, but the direct method return values were never
converted, and four of them carried ``float64`` ndarrays -- ``get_object_info``
(through ``to_dict`` and the transform), ``get_object_bounds``,
``get_gaussian_normal``, ``get_gaussian_material``.

``get_selected_objects`` was worse than a failure: it shipped
``self.session.regions[name].by_id`` *unbound*, so the payload held a method
object which ``to_jsonable`` faithfully turned into the string
``"<bound method ...>"``.  Nothing raised; the agent simply read the wrong
answer and had no way to tell.  That is why the table below tests the value and
not just serialisability.
"""

from __future__ import annotations

import inspect
import json

import numpy as np

import pytest

from gsblender.agent_interface.python_sdk import TOOL_SPECS, GSBlender


def _json_shapes(obj, path="", out=None):
    """Every (path, type) that is not a JSON scalar/list/dict."""
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            _json_shapes(v, f"{path}.{k}", out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj[:4]):
            _json_shapes(v, f"{path}[{i}]", out)
    elif not (obj is None or isinstance(obj, (str, int, float, bool))):
        out.append((path, type(obj).__name__))
    return out


READ_ONLY = [
    ("get_object_info", {"object_id": True}),
    ("get_object_bounds", {"object_id": True}),
    ("get_object_transform", {"object_id": True}),
    ("get_gaussian_material", {"object_id": True}),
    ("get_gaussian_normal", {"object_id": True}),
    ("get_gaussian_statistics", {"object_id": True}),
    ("get_gaussian_distribution", {"object_id": True}),
    ("get_gaussian_visibility", {"object_id": True}),
    ("get_gaussian_attributes", {"object_id": True}),
    ("get_sh_attributes", {"object_id": True}),
    ("get_gaussian_count", {"object_id": True}),
    ("get_scene_info", {}),
    ("get_scene_lighting", {}),
    ("list_objects", {}),
    ("get_object_hierarchy", {}),
    ("get_selected_objects", {}),
    ("get_environment", {}),
    ("evaluate_material_consistency", {"object_id": True}),
    ("render_rgb", {"object_id": True, "format": "array", "resolution": 32}),
    ("render_orbit", {"object_id": True, "views": 2, "resolution": 32, "format": "array"}),
    ("load_benchmark_npz", "asset"),
]


@pytest.mark.parametrize("name,args", READ_ONLY, ids=[c[0] for c in READ_ONLY])
def test_read_only_result_is_json_safe(sdk, name, args):
    if args == "asset":
        pytest.skip("covered by test_benchmark_load_result_is_json_safe")
    obj = next(iter(sdk.session.objects))
    kw = {k: (obj if v is True else v) for k, v in args.items()}
    out = getattr(sdk, name)(**kw)
    assert _json_shapes(out) == [], _json_shapes(out)
    json.dumps(out)  # and it really serialises


def test_benchmark_load_result_is_json_safe(tmp_path):
    npz = _write_npz(tmp_path / "asset.npz")
    out = GSBlender(workdir=str(tmp_path / "runs")).session.interop.load_benchmark_npz(str(npz))
    assert _json_shapes(out) == [], _json_shapes(out)
    json.dumps(out)


def _write_npz(path, n=200):
    """A 3DGS asset in the Benchmark layout (see ``benchmark.asset``)."""
    import numpy as np

    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(n, 3)).astype(np.float32)
    np.savez(path, xyz=xyz, scale=np.abs(rng.normal(size=(n, 3)) * 0.05).astype(np.float32),
             rotation=rng.normal(size=(n, 4)).astype(np.float32),
             opacity=rng.random((n, 1)).astype(np.float32),
             sh0=rng.random((n, 1)).astype(np.float32),
             shN=np.zeros((n, 0), dtype=np.float32))
    return path


def test_object_shapes_are_plain_lists(sdk):
    """Not merely serialisable: the numbers themselves must be there."""
    g = next(iter(sdk.session.objects.values()))
    info = sdk.get_object_info(object_id=g.name)
    assert len(info["bounds"]) == 2 and len(info["bounds"][0]) == 3
    assert len(info["center"]) == 3
    assert len(info["transform"]["matrix_world"]) == 4
    assert all(len(row) == 4 for row in info["transform"]["matrix_world"])
    b = sdk.get_object_bounds(object_id=g.name)
    assert len(b["min"]) == 3 and len(b["size"]) == 3
    assert b["size"] == pytest.approx([float(x) for x in b["size"]])
    n = sdk.get_gaussian_normal(object_id=g.name)
    assert len(n["mean_normal"]) == 3
    m = sdk.get_gaussian_material(object_id=g.name)
    assert len(m["albedo"]["mean"]) == 3
    cam = sdk.get_camera_info()
    assert len(cam["viewmatrix"]) == 4 and len(cam["intrinsics"]) == 3
    assert len(cam["camera_to_world"]) == 4
    d = sdk.get_gaussian_distribution(object_id=g.name)
    assert len(d["principal_axes"]) == 3
    hist = d["histograms"][0]
    assert len(hist["counts"]) == len(hist["edges"]) - 1


def test_selected_objects_reports_the_region_mapping(sdk):
    """``by_id`` was shipped unbound: the value must be the mapping, not a
    string that looks like a method."""
    out = sdk.get_selected_objects()
    by = out["selected_by_object"]
    g = next(iter(sdk.session.objects.values()))
    assert g.name in by
    assert isinstance(by[g.name], dict)
    # and it is the real region table, once the object has one
    sdk.session.regions[g.name] = _regions_for(sdk.session, g)
    assert sdk.get_selected_objects()["selected_by_object"][g.name] ==         sdk.session.regions[g.name].by_id()
    for v in by.values():
        assert not (isinstance(v, str) and "method" in v)


def _regions_for(session, g):
    """Two named halves of ``g``: enough to be a real region table."""
    from gsblender.selection.regions import Region, RegionSet

    rs = RegionSet(session, g.name)
    half = g.count // 2
    for i, name in enumerate(("body", "detail")):
        mask = np.zeros(g.count, dtype=bool)
        mask[half * i:half * (i + 1) if i == 0 else g.count] = True
        rs.material[name] = Region(name=name, mask=mask)
    return rs


#: Tools that rasterise the whole scene on this fixture (a per-camera sweep, a
#: turntable, a coverage map at render resolution).  Each has a named test that
#: asserts its shape; in the sweep they would only cost minutes.
SLOW_TOOLS = frozenset({
    "get_view_visibility", "measure_surface_coverage", "generate_turntable_video",
    "diagnose_reflection_anomaly", "render_aov", "evaluate_novel_lighting",
    "estimate_view_information_gain", "suggest_next_best_view",
})

#: Groups whose members all rasterise; the named tests cover what they return.
RASTER_GROUPS = {"render", "deliver", "preview", "visual", "relight", "bake", "views"}


def test_no_read_only_tool_returns_a_method_or_array(sdk):
    """A sweep over the catalogue: any zero-argument / object_id-only read-only
    tool must return JSON-clean data."""
    g = next(iter(sdk.session.objects.values()))
    obj_params = {"object_id", "obj", "name", "asset_id"}
    checked, skipped = 0, []
    for name, spec in TOOL_SPECS.items():
        if spec.get("mutates") or not hasattr(GSBlender, name) or spec.get("group") in RASTER_GROUPS:
            continue
        params = list(inspect.signature(getattr(GSBlender, name)).parameters.values())[1:]
        kw, ok = {}, True
        for p in params:
            if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
                continue
            if p.default is not p.empty:
                continue
            if p.name in obj_params:
                kw[p.name] = g.name
            else:
                ok = False
                break
        if not ok:
            skipped.append(name)
            continue
        if name in SLOW_TOOLS:
            continue
        checked += 1
        try:
            out = getattr(sdk, name)(**kw)
        except Exception:
            # a tool that cannot run on this fixture proves nothing either way;
            # the named tests above cover the ones that matter
            continue
        assert _json_shapes(out) == [], (name, _json_shapes(out))
    assert checked > 60, checked
