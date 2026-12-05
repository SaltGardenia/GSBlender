"""A destructive tool must be reachable through the public API, and an approval
must not switch off the standing rules (forbidden tools, scope caps, protected
regions).  Agent experiments 1-3 could only run these tools by writing to
``safety.running_approved`` by hand."""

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


def test_an_approval_for_a_region_judges_the_edits_rows(tmp_path):
    """A grant made with a region-wide argument is judged on what the call
    resolves, not on the selection: a region edit must not be refused for a
    scope the caller never asked for."""
    sdk, _ = _sdk(tmp_path)
    sdk.create_region("half", indices=np.arange(N // 2))
    sdk.session.selection.masks["asset"] = np.ones(N, dtype=bool)
    sdk.request_action_approval("normalize_material", {"object_id": "asset", "region_id": "half"},
                                approve=True)
    preview = sdk.preview_action("normalize_material", {"region_id": "half"})
    assert preview["affected"] == N // 2
    out = sdk.normalize_material(region_id="half", object_id="asset")
    assert out.get("gaussians", N // 2) == N // 2


def test_normalize_judges_the_rows_its_arguments_name(tmp_path):
    """A whole-object pass right after a region edit must not inherit the
    region: the caller's arguments scope what is written, so a 1% cap refuses
    it for its own rows, not for the last edit's."""
    sdk, _ = _sdk(tmp_path)
    sdk.create_region("half", indices=np.arange(N // 2))
    sdk.normalize_material(region_id="half", object_id="asset")
    sdk.set_operation_constraints(max_affected_ratio=0.01)
    with pytest.raises(ValidationError) as excinfo:
        sdk.normalize_material(object_id="asset")
    assert excinfo.value.code == "scope_violation"
    assert sdk.preview_action("normalize_material", {"object_id": "asset"})["affected"] == N


def test_a_grant_names_its_object(tmp_path):
    """An approval for one object is not an approval to edit another one, and
    the object it names still runs on it."""
    other = GaussianObject("other", position=np.zeros((N, 3), np.float32),
                           rotation=np.tile([1, 0, 0, 0], (N, 1)).astype(np.float32),
                           scale=np.full((N, 3), 0.01, np.float32), opacity=np.full(N, 0.9, np.float32),
                           sh_dc=np.zeros((N, 3), np.float32), sh_rest=np.zeros((N, 45), np.float32))
    sdk, _ = _sdk(tmp_path)
    sdk.session.objects[other.name] = other
    _approve(sdk)
    with pytest.raises(ValidationError) as excinfo:
        sdk.repair_gaussians(object_id="other")
    assert excinfo.value.code == "approval_required"
    sdk.repair_gaussians(object_id="asset")
