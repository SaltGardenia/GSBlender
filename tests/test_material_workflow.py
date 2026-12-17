"""Material workflow tests (MW-01 .. MW-06) on a synthetic multi-material object.

The fixture is a cylinder built from four vertical sectors (metal, matte
black, glossy red, rough white) stacked with two horizontal bands (metal cap,
white foot) — two materials in one component and one material in several, which
is exactly the case the workflow tools have to tell apart.  Geometry is checked
to stay untouched: every tool here writes material fields only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from gsblender.core.results import unpack_array
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gsblender.agent_interface.python_sdk import GSBlender  # noqa: E402

SECTORS = 4


def _scene(path: Path, per_face: int = 1400, seed: int = 3) -> None:
    rng = np.random.default_rng(seed)
    pos, alb, rough, metal = [], [], [], []
    mats = [  # albedo, roughness, metallic
        ((0.75, 0.76, 0.78), 0.22, 1.0),      # metal
        ((0.03, 0.03, 0.03), 0.62, 0.0),      # black plastic
        ((0.65, 0.05, 0.05), 0.10, 0.0),      # glossy red
        ((0.85, 0.82, 0.75), 0.85, 0.0),      # rough white
    ]
    for s in range(SECTORS):
        a0, a1 = s * 2 * np.pi / SECTORS + 0.03, (s + 1) * 2 * np.pi / SECTORS - 0.03
        ang = rng.uniform(a0, a1, per_face)
        h = rng.uniform(0.15, 0.85, per_face)
        r = 0.35 + rng.normal(0, 0.0015, per_face)
        pos.append(np.column_stack([r * np.cos(ang), h, r * np.sin(ang)]))
        col, ro, me = mats[s]
        alb.append(np.tile(col, (per_face, 1)) + rng.normal(0, 0.01, (per_face, 3)))
        rough.append(np.full(per_face, ro) + rng.normal(0, 0.005, per_face))
        metal.append(np.full(per_face, me) + rng.normal(0, 0.005, per_face))
    # two horizontal bands across all sectors: metal cap, white foot (shared)
    for y, (col, ro, me) in ((0.90, ((0.7, 0.71, 0.73), 0.3, 1.0)), (0.10, ((0.82, 0.80, 0.74), 0.8, 0.0))):
        ang = rng.uniform(0, 2 * np.pi, per_face)
        h = y + rng.normal(0, 0.01, per_face)
        r = 0.35 + rng.normal(0, 0.0015, per_face)
        pos.append(np.column_stack([r * np.cos(ang), h, r * np.sin(ang)]))
        alb.append(np.tile(col, (per_face, 1)) + rng.normal(0, 0.01, (per_face, 3)))
        rough.append(np.full(per_face, ro) + rng.normal(0, 0.005, per_face))
        metal.append(np.full(per_face, me) + rng.normal(0, 0.005, per_face))
    position = np.vstack(pos).astype(np.float32)
    n = len(position)
    np.savez(
        path,
        position=position,
        rotation=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        scale=np.full((n, 3), 0.004, np.float32),
        opacity=np.full(n, 0.95, np.float32),
        sh_dc=np.tile(np.array([0.5, 0.5, 0.5], np.float32), (n, 1)),
        sh_rest=np.zeros((n, 0), np.float32),
        name="cup",
        representation="3DGS",
        normal=np.zeros((0, 3), np.float32),
        albedo=np.vstack(alb).astype(np.float32),
        roughness=np.concatenate(rough).astype(np.float32),
        metallic=np.concatenate(metal).astype(np.float32),
        deleted=np.zeros(n, bool),
        metadata="{}",
    )


@pytest.fixture(scope="module")
def asset(tmp_path_factory):
    path = tmp_path_factory.mktemp("mw") / "cup.npz"
    _scene(path)
    return path


def _sdk(tmp_path, path):
    sdk = GSBlender(workdir=str(tmp_path / "runs"))
    sdk.load_asset(path, name="cup")
    return sdk


def test_segmentation_finds_the_materials_and_shares_the_bands(asset, tmp_path):
    sdk = _sdk(tmp_path, asset)
    out = sdk.segment_material_regions()
    classes = sorted(r["class"] for r in out["regions"])
    assert "metal" in classes and len([c for c in classes if c != "metal"]) >= 2
    assert out["covered_fraction"] > 0.99
    # the four sectors and the two bands are found as four materials
    assert len(out["regions"]) == 4
    sizes = sorted(r["gaussians"] for r in out["regions"])
    assert sizes[0] > 1000
    # deterministic: the same split twice
    again = sdk.segment_material_regions(components=None)
    assert [(r["name"], r["gaussians"]) for r in again["regions"]] == \
           [(r["name"], r["gaussians"]) for r in out["regions"]]


def test_reconstruct_keeps_geometry_and_writes_physical_values(asset, tmp_path):
    sdk = _sdk(tmp_path, asset)
    g = sdk.session.get("cup")
    pos0 = np.asarray(g.position).copy()
    sdk.session.get("cup").metadata["observation_views"] = 4
    rec = sdk.reconstruct_materials()
    assert rec["region_count"] >= 4
    assert np.array_equal(pos0, np.asarray(g.position)), "geometry must not move"
    alb = np.asarray(g.albedo)
    rough = np.asarray(g.roughness)
    metal = np.asarray(g.metallic)
    assert alb.min() >= 0.0 and alb.max() <= 1.0
    assert rough.min() >= 0.0 and rough.max() <= 1.0
    assert metal.min() >= 0.0 and metal.max() <= 1.0
    # the metal sector stays metallic, the black plastic does not: the
    # estimate reads the region it is given (the measured specular share of
    # an unrendered fixture says little), the stored values say the truth
    metal_rows = metal > 0.9 * max(metal.max(), 1e-6)
    black_rows = (metal < 0.1) & (np.asarray(g.albedo).max(1) < 0.1)
    assert metal_rows.any() and black_rows.any()
    assert rough[black_rows].mean() > rough[metal_rows].mean()


def test_verify_reports_the_state_and_what_moved(asset, tmp_path):
    sdk = _sdk(tmp_path, asset)
    g = sdk.session.get("cup")
    # a splat may carry values outside [0, 1] until a reader negotiates them
    metal = np.asarray(g.metallic, dtype=np.float64)
    bad0 = int(np.sum((metal < 0) | (metal > 1)))
    bad_before = int(np.sum((metal < 0) | (metal > 1)))
    metal[5:9] = 1.7
    g.metallic = metal
    before = sdk.capture_material_state()
    assert unpack_array(before["albedo"]).shape == (sdk.session.get("cup").count, 3)
    out = sdk.verify_material_fit(before=before)
    # every row with a channel outside [0, 1] is reported: the capture's own
    # (its albedo has a few negative channels), plus the injected ones
    def bad_rows():
        a_ = np.asarray(g.albedo, np.float64)
        return int(np.sum(np.any((a_ < 0) | (a_ > 1), 1) | (np.asarray(g.metallic) < 0)
                          | (np.asarray(g.metallic) > 1)))

    assert out["out_of_range"] == bad_rows()
    assert out["out_of_range"] >= bad0
    assert out["untouched"]["moved"] == 0
    assert out["region_count"] > 0


def test_spec_maps_by_class_and_protects(asset, tmp_path):
    sdk = _sdk(tmp_path, asset)
    g = sdk.session.get("cup")
    pos0 = np.asarray(g.position).copy()
    seg = sdk.segment_material_regions()
    metal_regions = [r for r in seg["regions"] if r["class"] in ("metal", "brushed_metal")]
    assert metal_regions, "the fixture has a metal sector"
    protect = [metal_regions[0]["name"]]
    prot_rows = np.zeros(len(pos0), bool)
    rs = sdk.session.regions.get("cup")
    prot_rows |= np.asarray(rs.mask(protect[0]), dtype=bool)
    before = sdk.capture_material_state()
    out = sdk.apply_material_spec({"black_plastic": {"roughness": 0.62, "metallic": 0.0}}, protect=protect)
    assert out["matched"] and out["assigned"] > 0
    assert np.array_equal(pos0, np.asarray(g.position))
    after = sdk.capture_material_state()
    # the protected region did not move; the written rows are exactly the spec
    assert np.allclose(unpack_array(before["roughness"])[prot_rows],
                       unpack_array(after["roughness"])[prot_rows])
    hit = np.zeros_like(prot_rows)
    for reg in out["mapping"]:
        if reg["region"] in list(rs.material) + list(rs.component):
            hit |= np.asarray(rs.mask(reg["region"]), dtype=bool)
    hit &= ~prot_rows
    assert np.allclose(unpack_array(after["roughness"])[hit], 0.62, atol=1e-6)
    assert np.allclose(unpack_array(after["metallic"])[hit], 0.0, atol=1e-6)
    ver = sdk.verify_material_fit(before=before, target=sorted({m["region"] for m in out["mapping"]}))
    assert ver["untouched"] is not None
    assert ver["untouched"]["outside_targets"] == 0, "nothing outside the mapped regions may move"


def test_library_collects_both_objects(asset, tmp_path):
    sdk = _sdk(tmp_path, asset)
    second = tmp_path / "cup2.npz"
    _scene(second, per_face=700, seed=9)
    sdk.load_asset(second, name="cup2")
    lib = sdk.build_material_library(objects=["cup", "cup2"])
    assert lib["count"] >= 3
    metals = [m for m in lib["materials"] if m["class"] in ("metal", "brushed_metal")]
    assert metals and set(metals[0]["objects"]) == {"cup", "cup2"}
    assert sdk.deliverable_checklist(["material_library"])["missing"] == []


def test_reflection_anomaly_blames_the_parameters(asset, tmp_path):
    sdk = _sdk(tmp_path, asset)
    g = sdk.session.get("cup")
    sdk.segment_material_regions()
    rs = sdk.session.regions.get("cup")
    name = list(rs.material)[0]
    # push the metallic of that region out of range: a parameter fault
    idx = np.nonzero(rs.mask(name))[0]
    metal = np.array(g.metallic, dtype=np.float64)
    metal[idx] = 2.5
    g.metallic = metal
    out = sdk.diagnose_reflection_anomaly(region_id=name)
    assert out["evidence"]["params"]["out_of_range"] > 0
    assert out["diagnosis"] == "params"
