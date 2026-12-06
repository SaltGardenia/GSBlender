"""Quality audit tests (QA-01..03, OR-01): one report, a plan, its execution.

The fixture is a scanned-style object with three planted faults — splats flung
off the body, half the body's stored normals flipped, and a thin bar the
capture only half saw — plus one component marked as structure that must never
be deleted from.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gsblender.agent_interface.python_sdk import GSBlender  # noqa: E402


def _scene(path: Path, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(4000, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    body = v * 1.0
    t = rng.uniform(-0.4, 0.4, (600, 1))
    bar = np.column_stack([np.full(600, 1.35) + rng.normal(0, 0.003, 600), t[:, 0],
                           np.full(600, 0.3) + rng.normal(0, 0.003, 600)])
    pos = np.vstack([body, bar])
    n = len(pos)
    nrm = v.astype(np.float32)
    nrm[n // 2: n] *= -1.0                     # the body's lower half faces inward
    nrm = np.vstack([nrm, np.tile(np.array([1, 0, 0], np.float32), (600, 1))])
    scale = np.full((n, 3), 0.01, np.float32)
    scale[:12] *= 14.0                         # flung splats carry a huge footprint
    pos[:12] += rng.normal(0, 1.8, (12, 3))
    np.savez(
        path,
        position=pos.astype(np.float32),
        rotation=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        scale=scale,
        opacity=np.full(n, 0.9, np.float32),
        sh_dc=np.tile(np.array([0.5, 0.5, 0.5], np.float32), (n, 1)),
        sh_rest=np.zeros((n, 0), np.float32),
        name="scan",
        representation="3DGS",
        normal=nrm,
        albedo=np.zeros((0, 3), np.float32),
        roughness=np.zeros(0, np.float32),
        metallic=np.zeros(0, np.float32),
        deleted=np.zeros(n, bool),
        metadata="{}",
    )
    return pos


@pytest.fixture()
def sdk(tmp_path):
    pos = _scene(tmp_path / "scan.npz")
    s = GSBlender(workdir=str(tmp_path / "runs"))
    s.load_asset(tmp_path / "scan.npz", name="scan")
    s._planted = pos[:12]
    return s


def test_audit_names_every_family_in_one_report(sdk):
    out = sdk.audit_quality()
    kinds = {(i["family"], i["issue"]) for i in out["issues"]}
    assert ("geometry", "outliers") in kinds
    assert ("geometry", "normal_flips") in kinds
    assert out["counts"].get("geometry", 0) >= 2
    assert out["status"] in ("warning", "error")
    assert sdk.deliverable_checklist(["diagnosis"])["missing"] == []
    outliers = [i for i in out["issues"] if i["issue"] == "outliers"][0]
    assert outliers["count"] >= 10 and outliers["repairable"]


def test_plan_orders_the_repairs_and_keeps_report_only_findings(sdk):
    audit = sdk.audit_quality(families=["geometry", "structure"])
    plan = sdk.plan_repairs(audit)
    tools = [s["tool"] for s in plan["plan"]]
    assert "repair_scan_artifacts" in tools
    assert len(tools) == len(set(tools)), "one call per tool"
    assert [s["order"] for s in plan["plan"]] == list(range(1, len(plan["plan"]) + 1))
    assert sdk.deliverable_checklist(["repair_plan"])["missing"] == []


def test_a_protected_component_is_excluded(sdk):
    sdk.decompose_components(min_size=150)
    st = sdk.session.surface._structure("scan")
    comps = st["components"]
    assert comps
    # mark the thin bar (the component away from the body centre) as structure
    far = max(comps, key=lambda k: float(np.linalg.norm(
        np.asarray(comps[k]["pivot"]) - np.asarray(sdk.session.get("scan").position).mean(0))))
    rs = sdk.session.regions.get("scan")
    reg = rs.get(far)
    reg.tags["preserve"] = True
    audit = {"object": "scan", "status": "warning", "issues": [
        {"issue": "ghosts", "family": "geometry", "severity": "high", "count": 10, "reach": 0.1,
         "region": far, "repairable": True, "repair": "repair_scan_artifacts"}]}
    plan = sdk.plan_repairs(audit)
    assert plan["plan"] == []
    assert plan["excluded"] and plan["excluded"][0]["reason"] == "protected"


def test_execute_runs_the_plan_and_reports_remaining(sdk):
    audit = sdk.audit_quality(families=["geometry"])
    plan = sdk.plan_repairs(audit)
    before = sdk.session.get("scan")
    run = sdk.execute_repair_plan(plan, max_steps=1)
    assert run["executed"], run
    first = run["executed"][0]
    assert first["fixed"] > 0, first
    assert isinstance(run["remaining"], list)
    assert sdk.deliverable_checklist(["repair_run"])["missing"] == []
    # what the repair fixed was really fixed: fewer outliers than before
    after = sdk.audit_quality(families=["geometry"])
    out_before = [i["count"] for i in audit["issues"] if i["issue"] == "outliers"]
    out_after = [i["count"] for i in after["issues"] if i["issue"] == "outliers"]
    assert (out_after or [0])[0] < (out_before or [0])[0]
    assert before is not None


def test_dry_run_touches_nothing(sdk):
    plan = sdk.plan_repairs(sdk.audit_quality(families=["geometry"]))
    before = int(np.sum(~np.asarray(sdk.session.get("scan").deleted)))
    run = sdk.execute_repair_plan(plan, dry_run=True)
    assert all(d.get("dry_run") for d in run["executed"])
    assert int(np.sum(~np.asarray(sdk.session.get("scan").deleted))) == before


def test_studio_set_registers_the_presentation(sdk):
    out = sdk.render_studio_set(width=64, height=64)
    assert {"front", "back", "side", "studio_detail", "studio_relit"} <= set(out["images"])
    assert all(v and Path(v).exists() for v in out["images"].values())
    assert sdk.deliverable_checklist(["studio_set"])["missing"] == []
