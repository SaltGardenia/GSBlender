"""Delivery pipeline tests (SC-01/02, EX-01/02, VR-01..03, AN-01..04).

The fixture is two boxes beside each other — a "body" and a "lid" — small
enough that every tool runs in a test but real enough that framing, poses,
exports and versions are exercised on actual renders and files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gsblender.agent_interface.python_sdk import GSBlender  # noqa: E402


def _box(center, half, n, rng):
    p = rng.uniform(-1, 1, (n, 3)) * np.asarray(half)
    return p + np.asarray(center)


def _scene(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    body = _box((0.0, 0.0, 0.25), (0.5, 0.35, 0.25), 2400, rng)
    lid = _box((0.0, 0.0, 0.62), (0.42, 0.3, 0.1), 1000, rng)
    pos = np.vstack([body, lid]).astype(np.float32)
    n = len(pos)
    nrm = np.zeros((n, 3), np.float32)
    np.savez(
        path,
        position=pos,
        rotation=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        scale=np.full((n, 3), 0.012, np.float32),
        opacity=np.full(n, 0.95, np.float32),
        sh_dc=np.tile(np.array([0.5, 0.5, 0.5], np.float32), (n, 1)),
        sh_rest=np.zeros((n, 0), np.float32),
        name="box",
        representation="3DGS",
        normal=nrm,
        albedo=np.tile(np.array([0.6, 0.4, 0.2], np.float32), (n, 1)),
        roughness=np.full(n, 0.5, np.float32),
        metallic=np.full(n, 0.1, np.float32),
        deleted=np.zeros(n, bool),
        metadata="{}",
    )


@pytest.fixture()
def sdk(tmp_path):
    path = tmp_path / "box.npz"
    _scene(path)
    s = GSBlender(workdir=str(tmp_path / "runs"))
    s.load_asset(path, name="box")
    s.session.get("box").metadata["observation_views"] = 2
    return s


def test_product_scene_registers_the_standard_shots(sdk):
    out = sdk.compose_product_scene(width=128, height=128)
    shots = [s["shot"] for s in out["shots"]]
    assert shots == ["hero", "front", "back", "detail"]
    assert all(s["image"] and Path(s["image"]).exists() for s in out["shots"])
    assert out["lighting"]["preset"] == "studio_white"
    missing = sdk.deliverable_checklist(["hero", "front", "back", "detail", "hero_views"])["missing"]
    assert missing == []


def test_scene_variants_change_the_light_not_the_material(sdk):
    out = sdk.render_scene_variants(presets=["studio_white", "studio_dark"], width=96, height=96)
    assert [v["scene"] for v in out["variants"]] == ["studio_white", "studio_dark"]
    assert out["material_drift"] == 0.0
    # the two renders exist and are different files (the rig changed)
    assert all(Path(v["image"]).exists() for v in out["variants"])
    assert out["variants"][0]["image"] != out["variants"][1]["image"]


def test_platform_package_round_trips_through_validation(sdk):
    sdk.decompose_components(min_size=64)
    out = sdk.export_platform_package()
    assert set(out["files"]) == {"web", "blender", "offline"}
    meta = json.loads(Path(out["metadata"]).read_text())
    assert meta["components"], "the metadata must map the components"
    assert meta["units"] == "metres" and meta["up_axis"] == "Y"
    for group in out["files"].values():
        for path in group.values():
            check = sdk.validate_export(path=path)
            assert check["ok"], (path, check["differences"])
    assert sdk.deliverable_checklist(["platform_package"])["missing"] == []


def test_validation_catches_a_wrong_file(sdk):
    out = sdk.export_platform_package(platforms=["offline"])
    path = Path(out["files"]["offline"]["npz"])
    with np.load(path) as raw:
        shrunk = {k: (raw[k][:-5] if raw[k].ndim else raw[k]) for k in raw.files}
    np.savez(out["files"]["offline"]["npz"], **shrunk)
    check = sdk.validate_export(path=str(path))
    assert not check["ok"]
    assert any("gaussian_count" in d for d in check["differences"])


def test_versions_snapshot_diff_and_roll_back(sdk):
    g = sdk.session.get("box")
    metal0 = np.asarray(g.metallic, dtype=np.float64).copy()
    sdk.snapshot_version("v1")
    m = np.asarray(g.metallic, dtype=np.float64)
    m[:200] = 0.95
    g.metallic = m
    sdk.snapshot_version("v2")
    diff = sdk.diff_versions("v1", "v2")
    assert set(diff) >= {"changes", "material_changes", "shared_materials"}
    back = sdk.restore_version("v1")
    assert back["ok"], back
    assert np.allclose(np.asarray(g.metallic, dtype=np.float64), metal0), "the rollback restores the values"
    assert sdk.deliverable_checklist(["versions", "rollback"])["missing"] == []


def test_animation_resets_and_the_geometry_returns(sdk):
    sdk.decompose_components(min_size=64)
    st = sdk.session.surface._structure("box")
    lid = max(st["components"], key=lambda k: (st["components"][k]["pivot"][2], st["components"][k]["gaussians"]))
    anim = sdk.build_animation({lid: {"pitch_deg": 60.0}}, frames=6)
    assert anim["resets"]
    assert anim["tracks"][lid]["poses"][-1]["angle"] == 0.0
    sweep = sdk.check_collision(anim, samples=3)
    assert "collisions" in sweep
    pos0 = np.asarray(sdk.session.get("box").position).copy()
    rendered = sdk.render_animation_frames(anim, frames=[0, 3], width=96, height=96)
    assert rendered["resets"]
    assert np.allclose(pos0, np.asarray(sdk.session.get("box").position)), "frames end on the rest pose"


def test_exploded_view_returns_to_the_assembled_pose(sdk):
    sdk.decompose_components(min_size=64)
    pos0 = np.asarray(sdk.session.get("box").position).copy()
    out = sdk.build_exploded_view(explode=0.8)
    assert out["offsets"] and out["reset_animation"]["resets"]
    assert np.allclose(pos0, np.asarray(sdk.session.get("box").position)), "the reset brings the parts back"
    assert sdk.deliverable_checklist(["exploded"])["missing"] == []
