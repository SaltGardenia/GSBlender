"""A destructive tool must be reachable through the public API, and an approval
must not switch off the standing rules (forbidden tools, scope caps, protected
regions) -- agent-ux follow-up, experiments 1-3."""

import numpy as np
import pytest

from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.core.gaussian import GaussianObject
from gsblender.core.results import ValidationError

N = 400


def _sdk(tmp_path):
    rng = np.random.default_rng(0)
    pos = rng.uniform(-0.5, 0.5, (N, 3)).astype(np.float32)
    scale = np.tile([0.01, 0.01, 0.01], (N, 1)).astype(np.float32)
    g = GaussianObject("asset", position=pos, rotation=np.tile([1, 0, 0, 0], (N, 1)).astype(np.float32),
                       scale=scale, opacity=np.full(N, 0.9, np.float32),
                       sh_dc=np.zeros((N, 3), np.float32), sh_rest=np.zeros((N, 45), np.float32))
    sdk = GSBlender(workdir=str(tmp_path / "run"))
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    sdk.session.selected = np.ones(N, dtype=bool)
    return sdk, g


def _approve(sdk):
    return sdk.request_action_approval("repair_gaussians", {"object_id": "asset"}, approve=True)["token"]


def test_destructive_tool_runs_with_the_approval_from_execute_action(tmp_path):
    sdk, _ = _sdk(tmp_path)
    out = sdk.execute_action("repair_gaussians", {"object_id": "asset"}, approval=_approve(sdk))
    assert out.success
    assert out.result["remaining"] > 0
    assert sdk.session.pending_approval is None


def test_a_spent_token_is_not_accepted_twice(tmp_path):
    sdk, _ = _sdk(tmp_path)
    token = _approve(sdk)
    sdk.execute_action("repair_gaussians", {"object_id": "asset"}, approval=token)
    with pytest.raises(ValidationError):
        sdk.execute_action("repair_gaussians", {"object_id": "asset"}, approval=token)


def test_execute_action_without_approval_is_refused_for_destructive_tools(tmp_path):
    sdk, _ = _sdk(tmp_path)
    with pytest.raises(ValidationError) as excinfo:
        sdk.execute_action("repair_gaussians", {"object_id": "asset"})
    assert excinfo.value.code == "approval_required"


def test_forbidden_tools_still_apply_to_an_approved_tool(tmp_path):
    sdk, _ = _sdk(tmp_path)
    sdk.set_operation_constraints(forbidden_tools=["repair_gaussians"])
    with pytest.raises(ValidationError) as excinfo:
        sdk.execute_action("repair_gaussians", {"object_id": "asset"}, approval=_approve(sdk))
    assert excinfo.value.code == "forbidden"


def test_scope_cap_still_applies_to_an_approved_tool(tmp_path):
    sdk, _ = _sdk(tmp_path)
    sdk.set_operation_constraints(max_affected_ratio=0.01)
    with pytest.raises(ValidationError) as excinfo:
        sdk.execute_action("repair_gaussians", {"object_id": "asset"}, approval=_approve(sdk))
    assert excinfo.value.code == "scope_violation"


def test_protected_regions_still_apply_to_an_approved_tool(tmp_path):
    sdk, _ = _sdk(tmp_path)
    sdk.create_region("all", indices=np.arange(N))
    sdk.set_protected_regions(regions=["all"])
    with pytest.raises(ValidationError) as excinfo:
        sdk.execute_action("repair_gaussians", {"object_id": "asset"}, approval=_approve(sdk))
    assert excinfo.value.code == "protected"


def test_repair_gaussians_keeps_the_surfaces_of_a_2dgs_asset(tmp_path):
    sdk, g = _sdk(tmp_path)
    s = g.scale.copy()
    s[:, :2] = 0.01
    s[:, 2] = 2e-6  # flat disks, ratio 5000 (degenerate by the 3DGS rule)
    g.scale = s
    g.representation = "2DGS"
    before = g.scale.copy()
    out = sdk.execute_action("repair_gaussians", {"object_id": "asset"}, approval=_approve(sdk))
    assert out.result["deleted"] == 0
    assert np.array_equal(g.scale, before)
    assert out.result["issues"]["flat_surfels"] == N


def test_repair_gaussians_clamps_the_longest_axis_of_a_3dgs_ellipsoid(tmp_path):
    sdk, g = _sdk(tmp_path)
    s = g.scale.copy()
    s[:1] = [0.01, 0.01, 5.0]  # one axis has grown a spike
    g.scale = s
    g.representation = "3DGS"
    token = _approve(sdk)
    out = sdk.execute_action("repair_gaussians", {"object_id": "asset", "max_scale_ratio": 100}, approval=token)
    assert out.result["deleted"] == 0
    fixed = g.scale[0]
    assert fixed[2] < 5.0 and np.allclose(fixed[:2], 0.01)
