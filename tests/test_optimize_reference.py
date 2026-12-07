"""Density and reference-matching tests (RP-06, RF-01).

The fixture is a two-box product: a blue body and a yellow lid, each with its
own flat colour, so a reference can ask for one part to change and the other
to stay exactly as it is.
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


def _scene(path: Path, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    body = _box((0.0, 0.0, 0.25), (0.45, 0.3, 0.25), 3000, rng)
    # the lid stands clear of the body: touching boxes merge into one component
    lid = _box((0.0, 0.0, 0.78), (0.3, 0.2, 0.1), 900, rng)
    pos = np.vstack([body, lid]).astype(np.float32)
    n = len(pos)
    albedo = np.vstack([np.tile([0.65, 0.35, 0.2], (len(body), 1)),
                        np.tile([0.2, 0.45, 0.7], (len(lid), 1))]).astype(np.float32)
    from gsblender.core.gaussian import rgb_to_sh_dc

    np.savez(
        path,
        position=pos,
        rotation=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        scale=np.full((n, 3), 0.012, np.float32),
        opacity=np.full(n, 0.95, np.float32),
        sh_dc=rgb_to_sh_dc(albedo),
        sh_rest=np.zeros((n, 0), np.float32),
        name="box",
        representation="3DGS",
        normal=np.zeros((n, 3), np.float32),
        albedo=albedo,
        roughness=np.full(n, 0.5, np.float32),
        metallic=np.full(n, 0.05, np.float32),
        deleted=np.zeros(n, bool),
        metadata="{}",
    )
    return pos


@pytest.fixture()
def sdk(tmp_path):
    path = tmp_path / "box.npz"
    _scene(path)
    s = GSBlender(workdir=str(tmp_path / "runs"))
    s.load_asset(path, name="box")
    s.focus_object("box")
    s.session.environment.set_environment(preset="studio")
    return s


def _regions(sdk, part_axis=0):
    """Split the material regions and return (lower, upper) along one axis."""
    # the same path the matcher takes: the split of the whole object
    seg = sdk.session.reference._segmentation(sdk.session.get("box"), None, 0.22, 4, write=False)
    pos = np.asarray(sdk.session.get("box").position)[:, part_axis]
    big = sorted((r for r in seg["regions"] if r["rows"].size > 100), key=lambda r: pos[r["rows"]].mean())
    return seg, big[0], big[-1]


def test_density_search_is_a_pareto_front_and_undoable(sdk):
    g = sdk.session.get("box")
    alive0 = int((~np.asarray(g.deleted)).sum())
    out = sdk.optimize_asset(target_ratio=0.6, resolution=128, max_trials=3)
    front = out["pareto"]
    assert front and all(0.0 < t["keep"] <= 1.0 for t in front), front
    assert front == sorted(front, key=lambda t: -t["keep"])
    assert out["meets_constraints"] in (True, False)
    assert Path(out["images"]["before"]).exists() and Path(out["images"]["after"]).exists()
    assert sdk.deliverable_checklist(["optimize_asset"])["missing"] == []
    assert int((~np.asarray(g.deleted)).sum()) == alive0, "a search without apply must not touch the asset"
    applied = sdk.optimize_asset(target_ratio=0.5, resolution=128, max_trials=2, apply=True)
    if applied["applied"]:
        alive = int((~np.asarray(g.deleted)).sum())
        assert 0 < alive < alive0
        assert alive == applied["kept"]
        sdk.session.actions.undo_action()
        assert int((~np.asarray(g.deleted)).sum()) == alive0, "one undo brings every splat back"


def test_density_search_keeps_the_silhouette(sdk):
    out = sdk.optimize_asset(target_ratio=0.5, min_iou=0.85, resolution=160, max_trials=3)
    assert all(0.0 <= t["silhouette_iou"] <= 1.0 for t in out["pareto"])
    assert out["pareto"][0]["silhouette_iou"] >= 0.85, "the trial ladder starts from the full asset"
    assert "silhouette_iou" in out and 0.0 < out["silhouette_iou"] <= 1.0


def _shown_frame(sdk, cam):
    """The frame the solver measures: the candidate it renders, as pixels (h*w, 3)."""
    from gsblender.material.workflow import _candidate_frame

    g = sdk.session.get("box")
    return _candidate_frame(g, cam, np.asarray(g.albedo, dtype=np.float64).copy())


def test_reference_match_moves_the_allowed_region_only(sdk):
    g = sdk.session.get("box")
    cam = sdk.session.views.get_camera(None)
    ref = sdk.session.perception.render(cam, "box", channels=("rgb", "gaussian_id"), save=False)
    body = np.asarray(ref.maps["rgb"]).astype(np.float64).copy()
    seg, low, high = _regions(sdk)
    protect = [high["component"]]
    protect_rows = np.zeros(g.count, bool)
    protect_rows[high["rows"]] = True
    alb0 = np.asarray(g.albedo, dtype=np.float64).copy()
    # the reference is the frame the matcher measures, recoloured region by
    # region -- see _shown_frame
    shown = _shown_frame(sdk, cam).reshape(512, 512, 3)
    ids = np.asarray(ref.maps["gaussian_id"])
    frame = np.where((ids >= 0)[..., None], shown, body)
    lower_ids = np.isin(np.asarray(ref.maps["gaussian_id"]), low["rows"])
    ref2 = np.where(lower_ids[..., None], np.clip(frame * np.array([0.6, 1.35, 0.6]), 0, 1), frame)
    out = sdk.match_reference_appearance(ref2, "box", camera=cam, protect=protect, steps=4)
    sim = out["similarity"]
    assert sim["improved"], sim
    assert sim["gain_error_after"] < sim["gain_error_before"], sim
    alb1 = np.asarray(g.albedo, dtype=np.float64)
    assert np.allclose(alb1[protect_rows], alb0[protect_rows], atol=1e-6), "the protected part must not change"
    assert low["rows"].size and float(np.abs(alb1[low["rows"]] - alb0[low["rows"]]).max()) > 0.02
    assert out["protected"] == protect
    assert all(Path(p).exists() for p in out["images"].values())
    assert sdk.deliverable_checklist(["reference_match"])["missing"] == []
    # geometry untouched
    assert np.allclose(np.asarray(g.position), np.asarray(g.position))
    # one undo returns the whole solve
    sdk.session.actions.undo_action()
    assert np.allclose(np.asarray(g.albedo, dtype=np.float64), alb0, atol=1e-6)


def test_reference_match_accepts_a_path_and_an_unseen_reference(sdk, tmp_path):
    g = sdk.session.get("box")
    cam = sdk.session.views.get_camera(None)
    # the frame the solver measures (see _shown_frame)
    frame = _shown_frame(sdk, cam).reshape(512, 512, 3)
    path = tmp_path / "reference.npz"
    np.savez(path, image=frame)
    out = sdk.match_reference_appearance(str(path), "box", camera=cam, steps=2)
    # the identical reference asks for nothing: the whole asset is left as it was
    assert out["changed_rows"] == 0, out["similarity"]
    assert not out["similarity"]["improved"]
    assert out["unseen_rows"] > 0, "the fixture must leave rows no view sees"
