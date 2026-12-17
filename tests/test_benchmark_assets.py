"""M4: a Benchmark asset loads as written, and its ground truth never does.

The bug these tests exist for: ``sdk.load_asset("…/prod_chair/asset.npz")``
raised ``KeyError: 'position is not a file in the archive'`` -- the Benchmark
writes ``xyz``/``sh``, this toolkit's table says ``position``/``sh_dc``.  So in
the joint run GSBlender was never actually driving the evaluation.

The second half is the one that decides whether a score means anything: the
asset ships ``albedo_gt``, ``roughness_gt``, ``region_names_gt`` …  If any of
it reaches the agent (a tool output, a region, an exported file), the run is
scored against an answer the agent could read.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from gsblender.agent_interface.python_sdk import GSBlender

ASSET = Path("/Users/icepa/Documents/GitHub/GSBlender-Benchmark/benchmark/datasets/"
             "synthetic/3dgs/prod_chair/asset.npz")
_WINDOWS_ASSET = Path("C:/Users/icepa/Documents/GitHub/GSBlender-Benchmark/benchmark/datasets/"
                      "synthetic/3dgs/prod_chair/asset.npz")
if _WINDOWS_ASSET.exists():
    ASSET = _WINDOWS_ASSET

pytestmark = pytest.mark.skipif(not ASSET.exists(), reason="Benchmark checkout not present")


@pytest.fixture()
def sdk():
    return GSBlender()


@pytest.fixture()
def loaded(sdk):
    return sdk.session.interop.load_benchmark_npz(ASSET)


# ------------------------------------------------------------------ the load
def test_a_benchmark_asset_loads_without_a_converter(loaded):
    assert loaded["format"] == "benchmark_npz"
    assert loaded["gaussian_count"] == 5040


def test_the_regions_the_asset_ships_become_selectable(loaded, sdk):
    """``region_ids``/``region_names`` are the asset's own segmentation, not GT."""
    names = [r["name"] for r in sdk.list_regions()["objects"][loaded["object"]]]
    assert names == ["seat", "back", "arm_l", "arm_r", "leg_fl", "leg_fr", "leg_bl", "leg_br"]
    picked = sdk.select_by_region_name("seat", loaded["object"])
    assert picked["selected"] == 1400 and picked["region"] == "seat"


def test_a_region_can_be_edited_by_name(loaded, sdk):
    """The point of loading the regions: a plan says "the legs", not "rows 3360..4319"."""
    sdk.set_roughness(0.7, region_id="leg_fl", object_id=loaded["object"])
    touched = sdk.get_roughness(object_id=loaded["object"], region_id="leg_fl")
    untouched = sdk.get_roughness(object_id=loaded["object"], region_id="seat")
    assert abs(touched["mean"] - 0.7) < 0.01
    assert abs(untouched["mean"] - 0.68) < 0.01, "a named region must not bleed into its neighbours"


# ------------------------------------------------------------- GT isolation
def test_gt_is_counted_but_neither_loaded_nor_named(loaded, sdk):
    """Not the values, and not the field names either.

    A list of ``albedo_gt / roughness_gt / visible_gt`` in the metadata is a
    hint in itself: it tells a scored agent which properties are measured.  The
    metadata carries a count and a digest, enough to audit isolation without
    telling the agent anything about the rubric.
    """
    g = sdk.session.get(loaded["object"])
    assert g.metadata["gt_isolated"] == loaded["gt_isolated"] == 12
    assert g.metadata["gt_isolation_digest"] == loaded["gt_isolation_digest"]
    assert not isinstance(g.metadata["gt_isolated"], (list, tuple, np.ndarray))
    for value in g.metadata.values():
        assert not isinstance(value, np.ndarray)
        assert "_gt" not in str(value)


def test_no_tool_output_carries_a_gt_value(loaded, sdk):
    """Walk every read tool that describes the object and search for GT arrays."""
    with np.load(ASSET, allow_pickle=False) as z:
        gt = {k: z[k] for k in z.files if k.endswith("_gt")}
    # e.g. albedo_gt row 0 -- if this triple appears anywhere, GT leaked
    sentinel = [round(float(v), 6) for v in np.asarray(gt["albedo_gt"])[0]]

    outputs = [
        sdk.get_scene_info(),
        sdk.get_object_info(loaded["object"]),
        sdk.get_gaussian_material(object_id=loaded["object"]),
        sdk.list_regions(),
        sdk.get_asset_spec(loaded["object"]),
        sdk.session.interop.describe_asset_file(str(ASSET)),
    ]
    blob = json.dumps(outputs, default=str)
    assert "_gt" not in blob, "a tool output names a ground-truth field"
    assert str(sentinel) not in blob


def test_an_export_writes_no_gt(loaded, sdk, tmp_path):
    out = tmp_path / "copy.npz"
    sdk.save_asset(object_id=loaded["object"], path=str(out), sidecar=True)
    with np.load(out, allow_pickle=False) as z:
        assert not [k for k in z.files if k.endswith("_gt")]
    sidecar = out.with_name(out.stem + ".gsblender.json").read_text(encoding="utf-8")
    assert "_gt" not in sidecar


def test_isolation_is_auditable_from_the_file_alone():
    """The digest is stable: a CI run can pin it without naming any GT field."""
    with np.load(ASSET, allow_pickle=False) as z:
        keys = sorted(k for k in z.files if k.endswith("_gt"))
    assert len(keys) == 12
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]


# ------------------------------------------------------- no-region assets (M4.2)
def test_auto_regions_gives_a_regionless_asset_named_regions(sdk):
    """A PLY has no region_ids at all; a plan still needs names to select by."""
    table = {
        "position": np.random.RandomState(0).rand(400, 3).astype(np.float32),
        "albedo": np.random.RandomState(1).rand(400, 3).astype(np.float32),
    }
    path = Path(sdk.session.artifact_dir("assets")) / "plain.npz"
    np.savez(path, **table)
    sdk.session.interop.import_gaussian_asset(path)

    out = sdk.auto_regions(strategy="position", count=4, prefix="part")
    assert len(out["created"]) == 4
    assert sdk.select_by_region_name("part_2")["selected"] > 0


def test_auto_regions_rejects_an_unknown_strategy(loaded, sdk):
    from gsblender.core.results import GSBlenderError

    with pytest.raises(GSBlenderError):
        sdk.auto_regions(strategy="magic")
