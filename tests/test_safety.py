"""Plan 2 #4 — action safety (SF-01 .. SF-07)."""

from __future__ import annotations

import numpy as np
import pytest

from gsblender.core.results import ValidationError


def _scene(sdk):
    g = sdk.session.get()
    sdk.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
    sdk.create_region("handle", indices=list(range(6000, 7500)))
    sdk.create_region("shell", indices=list(range(0, 6000)))
    return g


def _token(sdk, action, args):
    return sdk.request_action_approval(action, args, approve=True)["token"]


def test_classification(sdk):
    assert sdk.preview_action("get_scene_info")["kind"] == "read_only"
    assert sdk.preview_action("set_metallic", {"indices": [0]})["kind"] == "reversible"
    assert sdk.preview_action("delete_gaussians", {"indices": [0]})["kind"] == "destructive"
    assert sdk.preview_action("save_asset")["kind"] == "external"


def test_preview_reports_scope_without_mutating(sdk):
    _scene(sdk)
    v0 = sdk.session.version
    prev = sdk.preview_action("set_metallic", {"region_id": "handle", "metallic": 0.9})
    assert prev["affected"] == 1500
    assert abs(prev["ratio"] - 0.2) < 1e-6
    assert prev["reversible"] is True
    assert sdk.session.version == v0          # nothing ran


def test_impact_risk_grows_with_scope(sdk):
    _scene(sdk)
    small = sdk.estimate_action_impact("set_metallic", {"region_id": "handle", "metallic": 0.9})
    whole = sdk.estimate_action_impact("set_metallic", {"indices": list(range(7500)), "metallic": 0.9})
    destroy = sdk.estimate_action_impact("delete_gaussians", {"indices": list(range(7500))})
    assert small["risk"] < whole["risk"]
    assert destroy["risk"] >= whole["risk"]
    assert destroy["verdict"] in ("medium", "high")


def test_scope_validation_flags_out_of_region_edits(sdk):
    _scene(sdk)
    ok = sdk.validate_action_scope("set_metallic", {"region_id": "handle", "metallic": 0.9},
                                   allowed_region="handle")
    assert ok["valid"] is True
    bad = sdk.validate_action_scope("set_metallic", {"indices": [0, 1, 2], "metallic": 0.9},
                                    allowed_region="handle")
    assert bad["valid"] is False
    assert bad["outside_scope"] == 3
    with pytest.raises(ValidationError):
        sdk.validate_action_scope("set_metallic", {"indices": [0], "metallic": 0.9},
                                  allowed_region="handle", raise_on_violation=True)


def test_protected_regions_block_edits(sdk):
    _scene(sdk)
    sdk.set_protected_regions(["handle"], reason="approved geometry")
    with pytest.raises(ValidationError):
        sdk.set_metallic(0.9, region_id="handle")
    # the rest of the asset stays editable
    assert sdk.set_metallic(0.9, region_id="shell")["updated"] == 6000
    prev = sdk.preview_action("set_metallic", {"region_id": "handle", "metallic": 0.1})
    assert prev["protected_overlap"] == ["handle"]
    sdk.set_protected_regions(clear=True)
    assert sdk.set_metallic(0.5, region_id="handle")["updated"] == 1500


def test_parameter_constraints(sdk):
    _scene(sdk)
    sdk.set_operation_constraints(param_ranges={"metallic": [0.0, 0.8]})
    with pytest.raises(ValidationError):
        sdk.set_metallic(0.95, region_id="handle")
    assert sdk.set_metallic(0.5, region_id="handle")["updated"] == 1500
    sdk.set_operation_constraints(reset=True)


def test_affected_ratio_cap_and_forbidden_tools(sdk):
    _scene(sdk)
    sdk.set_operation_constraints(max_affected_ratio=0.25)
    assert sdk.set_metallic(0.5, region_id="handle")["updated"] == 1500
    with pytest.raises(ValidationError):
        sdk.set_metallic(0.5, region_id="shell")
    sdk.set_operation_constraints(reset=True, forbidden_tools=["set_metallic"])
    with pytest.raises(ValidationError):
        sdk.set_metallic(0.5, region_id="handle")
    sdk.set_operation_constraints(reset=True)


def test_destructive_actions_need_an_approval_token(sdk):
    _scene(sdk)
    req = sdk.request_action_approval("delete_gaussians", {"indices": [0, 1]}, reason="prune debris")
    assert req["approved"] is False
    # destructive tools are blocked without a token
    with pytest.raises(ValidationError):
        sdk.delete_gaussians(indices=[0, 1])
    token = _token(sdk, "delete_gaussians", {"indices": [0, 1]})
    out = sdk.execute_action("delete_gaussians", {"indices": [0, 1]}, approval=token)
    assert out.success
    # the token is one-shot
    with pytest.raises(ValidationError):
        sdk.execute_action("delete_gaussians", {"indices": [2, 3]}, approval=token)


def test_nested_destructive_edit_inherits_the_approval(sdk):
    _scene(sdk)
    # GE-10 deletes degenerate rows internally; one approval covers the whole call
    token = _token(sdk, "repair_gaussians", {})
    out = sdk.execute_action("repair_gaussians", {}, approval=token)
    assert out.success
    assert "issues" in out.result


def test_postconditions_check_the_committed_state(sdk):
    _scene(sdk)
    sdk.set_metallic(0.9, region_id="handle")
    out = sdk.verify_postconditions("set_metallic", args={"region_id": "handle", "metallic": 0.9})
    assert out["ok"] is True
    assert out["checks"]["undoable"] is True
    sdk.set_protected_regions(["shell"])
    sdk.set_metallic(0.3, region_id="handle")
    out2 = sdk.verify_postconditions("set_metallic", args={"region_id": "handle"})
    assert out2["ok"] is True          # the protected shell was not written
    assert out2["checks"]["protected:shell"]["rows"] == 6000
    assert out2["checks"]["protected:shell"]["written_rows"] == 1500
    sdk.set_protected_regions(clear=True)
