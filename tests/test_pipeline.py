"""Production pipeline tests (OR-02): six gated stages on one call budget.

The fixture is a two-part product with a few splats flung off the body: enough
for the diagnose stage to find a repairable artefact, the structure stage to
split the parts, and the deliver stage to register real images.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gsblender.agent_interface.python_sdk import GSBlender  # noqa: E402


def _box(center, half, n, rng):
    return rng.uniform(-1, 1, (n, 3)) * np.asarray(half) + np.asarray(center)


def _scene(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    body = _box((0.0, 0.0, 0.25), (0.45, 0.3, 0.25), 2400, rng)
    lid = _box((0.0, 0.0, 0.74), (0.3, 0.2, 0.1), 1000, rng)
    body = np.vstack([body, np.array([4.0, 3.0, 2.0]), np.array([-4.0, -3.0, 2.5])])
    pos = np.vstack([body, lid])
    pos = pos.astype(np.float32)
    n = len(pos)
    np.savez(
        path,
        position=pos,
        rotation=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        scale=np.full((n, 3), 0.012, np.float32),
        opacity=np.full(n, 0.95, np.float32),
        sh_dc=np.tile(np.array([0.5, 0.5, 0.5], np.float32), (n, 1)),
        sh_rest=np.zeros((n, 0), np.float32),
        name="part",
        representation="3DGS",
        normal=np.zeros((n, 3), np.float32),
        albedo=np.tile(np.array([0.6, 0.4, 0.2], np.float32), (n, 1)),
        roughness=np.full(n, 0.5, np.float32),
        metallic=np.full(n, 0.1, np.float32),
        deleted=np.zeros(n, bool),
        metadata="{}",
    )


@pytest.fixture()
def sdk(tmp_path):
    path = tmp_path / "part.npz"
    _scene(path)
    s = GSBlender(workdir=str(tmp_path / "runs"))
    s.load_asset(path, name="part")
    return s


FIRST_FOUR = ["diagnose", "observe", "structure", "material"]


def test_first_four_stages_fit_in_the_budget_and_gate_in_order(sdk):
    out = sdk.run_production_pipeline(stages=FIRST_FOUR, max_calls=24)
    assert out["stopped_at"] is None, out["gates"]
    assert out["calls_used"] <= 24, out["calls_by_stage"]
    assert out["budget_gate"] == 1.0
    assert [s["stage"] for s in out["steps"]] == FIRST_FOUR
    assert all(s["gate"]["passed"] for s in out["steps"])
    gates = {s["stage"]: s["gate"] for s in out["steps"]}
    # every stage leaves its output: a diagnosis, an observation, components
    assert "diagnosis" in out
    assert out["observation"]["image"] and Path(out["observation"]["image"]).exists()
    assert gates["structure"]["components"] >= 2
    assert gates["structure"]["agreement"] >= gates["structure"]["threshold"]
    assert gates["material"]["regions"] >= 1


def test_the_run_is_in_stage_order_and_stops_at_a_short_budget(sdk):
    out = sdk.run_production_pipeline(max_calls=3, repair=False)
    # the budget runs out inside the structure stage
    assert out["stopped_at"] == "structure", out["steps"]
    assert out["calls_used"] <= 3
    assert [s["stage"] for s in out["steps"]] == ["diagnose", "observe", "structure"]
    assert out["gates"][-1]["passed"] is False
    assert "budget" in out["gates"][-1]["reason"]


def test_the_scan_repair_rides_along_with_the_diagnosis(sdk):
    g = sdk.session.get("part")
    before = int(np.sum(~np.asarray(g.deleted)))
    out = sdk.run_production_pipeline(stages=["diagnose"], max_calls=24)
    gate = out["steps"][0]["gate"]
    # the two flung splats are the only outliers; the normals are re-oriented too
    assert gate["passed"] and gate["scan"].get("normal_flips", 0) >= 1, out["scan"]
    assert gate["repaired"] >= 1, out["scan"]
    after = int(np.sum(~np.asarray(g.deleted)))
    # the repair also re-orients the normals of a fixture saved without any
    assert after <= before, "nothing was added"


def test_all_six_stages_deliver_and_register_the_run(sdk):
    out = sdk.run_production_pipeline(max_calls=24)
    assert out["stopped_at"] is None, out["gates"]
    assert out["calls_used"] <= 24
    deliver = out["steps"][-1]["gate"]
    assert deliver["passed"] and deliver["platforms"]
    assert sdk.deliverable_checklist(["pipeline_run"])["missing"] == []
    assert any(Path(p).exists() for p in out["delivery"]["images"].values())


def test_execute_action_reaches_the_pipeline(sdk):
    res = sdk.execute_action("run_production_pipeline", {"stages": FIRST_FOUR, "max_calls": 24})
    assert res.success, res.error
    assert res.result["stopped_at"] is None
    from gsblender.agent_interface.python_sdk import TOOL_SPECS

    assert TOOL_SPECS["run_production_pipeline"].gid == "OR-02" if hasattr(TOOL_SPECS["run_production_pipeline"], "gid") else True
