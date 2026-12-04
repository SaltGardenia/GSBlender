"""Plan 2 #7 — joint material / geometry / lighting diagnosis (JD-01 .. JD-06)."""

from __future__ import annotations

import numpy as np


def _scene(sdk):
    g = sdk.session.get()
    sdk.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
    sdk.create_region("handle", indices=list(range(6000, 7500)))
    sdk.set_material(region_id="handle", metallic=0.95, roughness=0.1)
    return g


def test_coupling_diagnosis_is_structured(sdk):
    _scene(sdk)
    out = sdk.diagnose_material_geometry_coupling(region_id="handle")
    assert 0.0 <= out["coupling"] <= 1.0
    assert out["material"]["metallic"] > 0.5
    assert "verification" in out and out["verification"]["experiment"]
    for issue in out["issues"]:
        assert 0.0 <= issue["confidence"] <= 1.0


def test_lighting_ambiguity_lists_candidates(sdk):
    _scene(sdk)
    out = sdk.diagnose_lighting_material_ambiguity(region_id="handle")
    assert out["candidates"]
    confs = [c["confidence"] for c in out["candidates"]]
    assert confs == sorted(confs, reverse=True)
    assert all(0.0 <= c <= 1.0 for c in confs)


def test_brdf_inconsistency_flags_metal_without_highlight(sdk):
    _scene(sdk)
    out = sdk.diagnose_brdf_inconsistency(region_id="handle")
    assert set(out["highlight_density"]) == {"studio", "outdoor"}
    assert isinstance(out["inconsistent"], bool)
    if out["metallic"] > 0.55 and out["roughness"] < 0.35:
        # a rough, metallic region without a light-driven highlight is flagged
        if max(out["highlight_density"].values()) < 0.02:
            assert out["inconsistent"] is True
        assert out["candidates"] or not out["inconsistent"]


def test_normal_material_conflict_reports_both_measurements(sdk):
    _scene(sdk)
    out = sdk.diagnose_normal_material_conflict(region_id="handle")
    assert 0.0 <= out["normal_disagreement"] <= 1.0
    assert out["material_std"] >= 0.0
    assert out["conflict"] == (out["normal_disagreement"] > 0.2 and out["material_std"] < 0.2)


def test_rank_error_sources_for_highlight_symptom(sdk):
    _scene(sdk)
    out = sdk.rank_possible_error_sources("the metal has no highlight", region_id="handle")
    causes = [c["cause"] for c in out["candidates"]]
    assert causes, out
    assert any("metallic" in c or "highlight" in c or "normal" in c for c in causes)
    confs = [c["confidence"] for c in out["candidates"]]
    assert confs == sorted(confs, reverse=True)
    assert isinstance(out["decided"], bool)


def test_rank_error_sources_for_colour_symptom(sdk):
    _scene(sdk)
    out = sdk.rank_possible_error_sources("colour shift under new lighting", region_id="handle")
    assert out["candidates"]
    assert any("albedo" in c["cause"] or "environment" in c["cause"] or "light" in c["cause"]
               for c in out["candidates"])


def test_recommend_experiment_separates_top_causes(sdk):
    _scene(sdk)
    out = sdk.recommend_diagnostic_experiment("metal has no specular highlight", region_id="handle")
    assert out["experiment"] is not None
    assert out["experiment"]["experiment"]
    assert "why" in out and "separates" in out["why"]
    assert len(out["top_causes"]) >= 1


def test_unknown_symptom_does_not_invent_a_cause(sdk):
    _scene(sdk)
    out = sdk.rank_possible_error_sources("the object is a teapot", region_id="handle")
    assert out["candidates"] == []
    rec = sdk.recommend_diagnostic_experiment("the object is a teapot", region_id="handle")
    assert rec["experiment"] is None
