"""The SDK wrappers must expose every argument the engines accept.

Each failure below was hit by an agent working through the Python SDK: the
tool catalogue listed the call, the engine took the argument, and the wrapper
raised ``TypeError`` -- so the agent had to drop to ``sdk.session.<engine>``
and leave the documented surface.  See 立项书.md for the experiment record.
"""

import numpy as np
import pytest

from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.core.gaussian import GaussianObject
from gsblender.core.results import GSBlenderError

N = 120


def _sdk(tmp_path):
    rng = np.random.default_rng(1)
    pos = rng.normal(0, 0.1, (N, 3)).astype(np.float32)
    scale = rng.uniform(0.01, 0.02, (N, 3)).astype(np.float32)
    albedo = rng.uniform(0.2, 0.8, (N, 3)).astype(np.float32)
    g = GaussianObject("asset", position=pos, rotation=np.tile([1, 0, 0, 0], (N, 1)).astype(np.float32),
                       scale=scale, opacity=np.full(N, 0.9, np.float32),
                       sh_dc=np.zeros((N, 3), np.float32), sh_rest=np.zeros((N, 45), np.float32),
                       albedo=albedo, roughness=np.full(N, 0.5, np.float32),
                       metallic=np.zeros(N, np.float32))
    sdk = GSBlender(workdir=str(tmp_path / "run"))
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    sdk.session.selected = np.ones(N, dtype=bool)
    sdk.focus_object("asset")
    sdk.session.views.get_camera().width = 96
    sdk.session.views.get_camera().height = 96
    return sdk, g


def test_smooth_material_accepts_fields_and_max_angle(tmp_path):
    sdk, g = _sdk(tmp_path)
    out = sdk.smooth_material(strength=0.5, fields=("roughness",), max_angle_deg=45.0)
    assert out["fields"] == ["roughness"]
    assert set(out["mean_change"]) == {"roughness"}


def test_duplicate_gaussians_places_each_copy(tmp_path):
    sdk, g = _sdk(tmp_path)
    ids = np.arange(5)
    positions = g.position[ids] + np.array([[0.0, 0.0, 0.02 * (i + 1)] for i in range(5)], np.float32)
    out = sdk.duplicate_gaussians(indices=ids, positions=positions)
    assert out["duplicated"] == 5
    first, last = out["row_range"]
    g = sdk.session.get("asset")
    assert np.allclose(g.position[first:last + 1], positions, atol=1e-6)
    # the sources are untouched
    assert np.allclose(g.position[ids], positions - np.array([[0.0, 0.0, 0.02 * (i + 1)] for i in range(5)]))


def test_duplicate_gaussians_offsets_attributes(tmp_path):
    sdk, g = _sdk(tmp_path)
    out = sdk.duplicate_gaussians(indices=np.arange(3), offset=(0, 0, 0.01),
                                  attribute_offsets={"scale": 0.5, "opacity": -0.25})
    first, last = out["row_range"]
    g = sdk.session.get("asset")
    assert np.allclose(g.scale[first:last + 1], g.scale[:3] * 0.5)
    assert np.allclose(g.opacity[first:last + 1], g.opacity[:3] - 0.25)


def test_duplicate_gaussians_rejects_a_mismatched_position_count(tmp_path):
    sdk, _ = _sdk(tmp_path)
    with pytest.raises(GSBlenderError):
        sdk.duplicate_gaussians(indices=np.arange(4), positions=np.zeros((2, 3)))


def test_render_novel_lighting_accepts_save_and_channels(tmp_path):
    sdk, _ = _sdk(tmp_path)
    out = sdk.render_novel_lighting(preset="indoor", channels=("rgb", "alpha"), save=False)
    assert set(out["channels"]) == {"rgb", "alpha"}
    assert out["files"] == {}  # nothing written to disk
    saved = sdk.render_novel_lighting(preset="indoor", save=True)
    assert saved["files"]["rgb"]


def test_render_current_scene_accepts_save(tmp_path):
    sdk, _ = _sdk(tmp_path)
    out = sdk.render_current_scene(save=False)
    assert out["files"] == {}
    assert sdk.render_current_scene()["files"]["rgb"]


def test_render_aov_accepts_save(tmp_path):
    sdk, _ = _sdk(tmp_path)
    out = sdk.render_aov(channels=("rgb",), save=False, physical=True)
    assert out["files"] == {}
    assert sdk.render_aov(channels=("rgb",), physical=True)["files"]["rgb"]
