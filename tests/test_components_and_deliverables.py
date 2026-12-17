"""Regression tests for the benchmark-oriented tools (GB-09..17, DL-01..06).

The production tasks behind these tools are graded on structure a capture
does not carry, so each test builds a scene whose structure *is* known: three
separated spheres and one flat board.  The board has both sides in one
connected piece with opposite normals — the case that makes a plain connected
component useless.
"""

from __future__ import annotations

import numpy as np
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gsblender.agent_interface.python_sdk import GSBlender  # noqa: E402
from gsblender.core.results import GSBlenderError  # noqa: E402


def _points(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)

    def sphere(n, c, r):
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return c + v * r

    # a flat board: both sides of one sheet, normals pointing opposite ways
    u = rng.uniform(-0.6, 0.6, (3000, 2))
    side = rng.random(3000) > 0.5
    z = np.where(side, 0.01, -0.01)
    board = np.column_stack([u[:, 0], u[:, 1], z]) + np.array([0.0, 3.2, 0.5])
    return np.vstack([sphere(6000, [0, 0, 0], 1.0), sphere(3000, [2.4, 0, 0], 0.7), board]).astype(np.float32)


def _sdk(path: Path) -> GSBlender:
    pos = _points()
    n = len(pos)
    np.savez(
        path,
        position=pos,
        rotation=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        scale=np.full((n, 3), 0.012, np.float32),
        opacity=np.full(n, 0.9, np.float32),
        sh_dc=np.tile(np.array([0.4, 0.4, 0.4], np.float32), (n, 1)),
        sh_rest=np.zeros((n, 0), np.float32),
        name="scene",
        representation="3DGS",
        normal=np.zeros((0, 3), np.float32),
        albedo=np.zeros((0, 3), np.float32),
        roughness=np.zeros(0, np.float32),
        metallic=np.zeros(0, np.float32),
        deleted=np.zeros(n, bool),
        metadata="{}",
    )
    sdk = GSBlender(workdir=str(path.parent / "runs"))
    sdk.load_asset(path, name="scene")
    return sdk


@pytest.fixture()
def sdk(tmp_path):
    return _sdk(tmp_path / "scene.npz")


def test_decompose_finds_surfaces_not_one_shell(sdk):
    out = sdk.decompose_components(min_size=200)
    assert out["components"] >= 3, out["parts"]
    # every gaussian lands somewhere, and the big sphere stays one piece
    assert out["covered_fraction"] > 0.98
    sizes = [p["gaussians"] for p in out["parts"]]
    assert sizes[0] >= 5000
    # the board's two sides are not reported as one face
    assert sum(1 for s in sizes if s > 0) >= 3
    names = [p["name"] for p in out["parts"]]
    assert len(set(names)) == len(names)
    assert out["textures"], "shape groups give shared texture names"
    # the regions exist under the same names
    regions = sdk.list_regions()["objects"]["scene"]
    comp = {r["name"] for r in regions if r["kind"] == "component"}
    assert set(names) <= comp


def test_decompose_is_deterministic(sdk):
    a = sdk.decompose_components(min_size=200)
    b = sdk.decompose_components(min_size=200)
    assert [p["gaussians"] for p in a["parts"]] == [p["gaussians"] for p in b["parts"]]


def test_decompose_names_leaf_points(sdk):
    out = sdk.decompose_components(min_size=200)
    big = out["parts"][0]
    center = sdk.get_object_bounds()["center"] if False else None
    pos = sdk.session.get("scene").position
    idx = np.flatnonzero(np.all(np.abs(pos - np.array([0, 0, 0])) <= 1.1, axis=1))
    points = pos[idx][::50].tolist()
    named = sdk.decompose_components(min_size=200, names={"lamp_base": {"points": points, "radius": 0.02}})
    assert any(p["name"] == "lamp_base" for p in named["parts"]), [p["name"] for p in named["parts"]]
    assert big["gaussians"] > 0


def test_hierarchy_rejects_cycles_and_unknown(sdk):
    out = sdk.decompose_components(min_size=200)
    a, b = out["parts"][0]["name"], out["parts"][1]["name"]
    res = sdk.set_component_hierarchy([[a, b]])
    assert [a, b] in res["hierarchy"]
    with pytest.raises(GSBlenderError) as exc:
        sdk.set_component_hierarchy([[b, a]])
    assert exc.value.code == "bad_argument"
    with pytest.raises(GSBlenderError) as exc:
        sdk.set_component_hierarchy([["nope", b]])
    assert exc.value.code == "not_found"


def test_pivots_axes_and_transform_follow_children(sdk):
    out = sdk.decompose_components(min_size=200)
    a, b = out["parts"][0]["name"], out["parts"][1]["name"]
    sdk.set_component_hierarchy([[a, b]])
    piv = sdk.estimate_component_pivots()
    assert set(piv["pivots"]) >= {a, b}
    assert all(len(v) == 3 for v in piv["pivots"].values())
    before = sdk.session.get("scene").position.copy()
    moved = sdk.transform_component(a, translation=[0.0, 0.2, 0.0])
    after = sdk.session.get("scene").position
    assert moved["moved"] > 0
    # the child moved with the parent
    child_rows = np.asarray(sdk.session.surface._structure("scene")["components"][b]["indices"])
    assert np.allclose(after[child_rows] - before[child_rows], [0.0, 0.2, 0.0], atol=1e-5)
    back = sdk.transform_component(a, reset=True)
    assert back["moved"] > 0
    assert np.allclose(sdk.session.get("scene").position, before, atol=1e-6)


def test_connections_and_disassembly_keep_the_base_last(sdk):
    sdk.decompose_components(min_size=200)
    con = sdk.detect_assembly_connections()
    assert con["connections"], "touching parts have a relation"
    for c in con["connections"]:
        assert c["type"] in ("thread", "screw", "slide", "press_fit", "snap", "pivot", "contact")
        assert c["cues"]
    plan = sdk.plan_disassembly()
    assert plan["disassembly_order"][-1] == plan["base"]
    assert set(plan["explode_offsets"]) == set(plan["numbering"]) == set(plan["disassembly_order"])


def test_export_hierarchy_reads_like_the_plan(sdk):
    sdk.decompose_components(min_size=200)
    exp = sdk.export_hierarchy()
    for name, entry in exp["components"].items():
        assert entry["gaussians"] > 0
        assert len(entry["center"]) == 3
        assert exp["pivots"][name] is not None
    assert exp["textures"]


def test_list_components_sorted(sdk):
    sdk.decompose_components(min_size=200)
    lst = sdk.list_components()["components"]
    assert [c["gaussians"] for c in lst] == sorted((c["gaussians"] for c in lst), reverse=True)


def test_deliverables_checklist_and_finish(sdk):
    sdk.decompose_components(min_size=200)
    exp = sdk.export_hierarchy()
    hero = sdk.render_deliverable("hero")
    assert hero["registered"] and hero["image"]["shape"][-1] == 3
    rep = sdk.build_report()
    assert {"diagnosis", "repairs", "remaining"} <= set(rep["sections"])
    check = sdk.deliverable_checklist(["hero", "report", "components"])
    assert check["missing"] == ["components"]
    done = sdk.finish_task({"components": exp["components"]}, required=["hero", "report", "components"])
    assert done["complete"], done["deliverable_checklist"]
    assert sdk.list_deliverables()["deliverables"]


def test_publish_required_fields_are_checked(sdk):
    with pytest.raises(GSBlenderError) as exc:
        sdk.publish_deliverable("report", {"diagnosis": {"issues": []}}, required=["diagnosis", "remaining"])
    assert exc.value.code == "missing_fields"
    ok = sdk.publish_deliverable("report", {"diagnosis": {"issues": []}, "remaining": [{"note": "none"}]},
                                 required_fields=["diagnosis", "remaining"])
    assert ok["registered"] and ok["required_fields"] == ["diagnosis", "remaining"]


def test_finish_task_reports_missing(sdk):
    sdk.publish_deliverable("hero", {"files": {}})
    done = sdk.finish_task(required=["hero", "detail"])
    assert done["complete"] is False
    assert done["deliverable_checklist"]["missing"] == ["detail"]


def test_catalogue_carries_the_new_tools(sdk):
    names = {t["name"]: t["id"] for t in sdk.tool_catalogue()}
    for tool, plan in (("decompose_components", "GB-09"), ("export_hierarchy", "GB-16"),
                       ("finish_task", "DL-05"), ("render_deliverable", "DL-02")):
        assert names[tool] == plan
