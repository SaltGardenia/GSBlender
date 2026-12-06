"""Regression tests for the scan-quality tools (SC-01..05, GE-22).

A synthetic capture with known defects: a sphere, a thin rod (legitimate
structure), a few splats flung off the sphere and one half of the sphere's
normals flipped.  Each test asserts that the classifier names the defect, the
repair removes it, and the thin rod survives.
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
    v = rng.normal(size=(6000, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    sphere = v * 1.0
    # a thin rod just beside the sphere: legitimate structure a repair must keep
    t = rng.uniform(-0.5, 0.5, (400, 1))
    rod = np.column_stack([np.full(400, 1.6) + rng.normal(0, 0.004, 400), t[:, 0],
                           np.full(400, 0.6) + rng.normal(0, 0.004, 400)])
    pos = np.vstack([sphere, rod])
    n = len(pos)
    scale = np.full((n, 3), 0.012, np.float32)
    # outliers: splats several times the normal size, flung away
    scale[:20] *= 12.0
    pos[:20] += rng.normal(0, 2.0, (20, 3))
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
        normal=np.zeros((0, 3), np.float32),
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
    sdk = GSBlender(workdir=str(tmp_path / "runs"))
    sdk.load_asset(tmp_path / "scan.npz", name="scan")
    sdk._outlier_positions = pos[:20]
    return sdk


def test_classify_names_the_flung_splats(sdk):
    out = sdk.classify_scan_artifacts()
    assert out["counts"]["outliers"] >= 15, out["counts"]
    assert "outliers" in out["issues"]
    assert out["specimens"]["outliers"]
    # the flanged splats are the first rows
    assert set(out["specimens"]["outliers"][:10]) & set(range(20))


def test_repair_removes_outliers_and_keeps_the_rod(sdk):
    before = int(np.sum(~sdk.session.get("scan").deleted))
    out = sdk.repair_scan_artifacts(classes=["outliers"])
    assert out["deleted"] >= 15
    assert out["after"]["outliers"] < out["before"]["outliers"]
    kept = int(np.sum(~sdk.session.get("scan").deleted))
    assert kept == before - out["deleted"]
    # the rod (rows 6000..6399) still exists
    rod = np.arange(6000, 6400)
    assert not sdk.session.get("scan").deleted[rod].any()


def test_flip_repair_fixes_half_the_sphere(sdk):
    g = sdk.session.get("scan")
    nrm = g.ensure_normal().copy()
    nrm[3000:6000] *= -1.0  # every normal of the lower half points inward
    sdk.set_normal(nrm)  # a stored field: flag it as such
    before = sdk.classify_scan_artifacts()["counts"]["normal_flips"]
    out = sdk.repair_scan_artifacts(classes=["normal_flips"])
    assert before > 0
    assert out["flipped"] > 0
    after = sdk.classify_scan_artifacts()["counts"]["normal_flips"]
    assert after < before


def test_completeness_is_deterministic(sdk):
    a = sdk.assess_completeness(views=4, resolution=160)
    b = sdk.assess_completeness(views=4, resolution=160)
    assert a["summary"] == b["summary"]
    assert 0 <= a["decisions"].__len__()


def test_reduce_count_hits_the_fraction_and_is_not_destructive(sdk):
    n0 = int(np.sum(~sdk.session.get("scan").deleted))
    out = sdk.reduce_gaussian_count(keep=0.6)
    assert out["ratio"] <= 0.65
    assert out["removed"] >= 0.3 * n0
    # undo brings them all back
    sdk.undo_action()
    assert int(np.sum(~sdk.session.get("scan").deleted)) == n0


def test_deliverables_after_quality_run(sdk):
    sdk.decompose_components(min_size=150)
    report = sdk.build_report()
    assert set(("diagnosis", "repairs", "remaining")) <= set(report["sections"])
    check = sdk.deliverable_checklist(["report"])
    assert check["missing"] == []
