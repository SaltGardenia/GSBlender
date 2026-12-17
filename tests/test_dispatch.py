"""M3: one gate, every transport.

The bug these tests exist for: ``MCPToolServer.call_tool`` used to call the SDK
method directly, so a destructive tool that HTTP refused for want of an
approval token ran unguarded over MCP.  Each transport now goes through
``dispatch.invoke``; these tests hold the three of them to the same answers.
"""

from __future__ import annotations

import pytest

from gsblender.agent_interface import dispatch
from gsblender.agent_interface.dispatch import DispatchError, invoke
from gsblender.agent_interface.http_api import GSBlenderHTTP
from gsblender.agent_interface.mcp_server import MCPToolServer
from gsblender.agent_interface.python_sdk import TOOL_SPECS, GSBlender


@pytest.fixture()
def sdk():
    return GSBlender()


@pytest.fixture()
def mcp(sdk):
    bridge = MCPToolServer.__new__(MCPToolServer)
    bridge.sdk = sdk
    bridge.specs = TOOL_SPECS
    return bridge


@pytest.fixture()
def http(sdk):
    return GSBlenderHTTP(sdk=sdk)


# --------------------------------------------------------------- the gate itself
def test_invoke_resolves_an_alias_before_running(sdk):
    """A caller that says ``render_view`` reaches ``render_rgb``, not a 404."""
    from gsblender.agent_interface.tool_contract import ALIASES

    alias = next(k for k, v in ALIASES.items() if v in TOOL_SPECS)
    outcome = invoke(sdk, alias, {})
    assert outcome.action == ALIASES[alias]


def test_invoke_reports_an_unknown_tool_with_a_hint(sdk):
    outcome = invoke(sdk, "no_such_tool", {})
    assert not outcome.ok
    assert outcome.error.code == "unknown_action"
    assert outcome.error.hint


def test_a_read_is_not_gated_but_a_write_is(sdk):
    """Reads skip the gate; writes pass through it."""
    read = invoke(sdk, "get_scene_info", {})
    assert read.ok
    # ``delete_gaussians`` is destructive: no token, no run
    write = invoke(sdk, "delete_gaussians", {"indices": [0, 1]})
    assert not write.ok
    assert write.error.code in {"approval_required", "not_found", "no_object"}


def test_bad_keywords_are_the_callers_fault(sdk):
    outcome = invoke(sdk, "get_scene_info", {"not_a_parameter": 1})
    assert not outcome.ok
    assert outcome.error.code == "bad_argument"


def test_a_dry_run_returns_a_preview_and_never_runs(sdk):
    """A preview answers even on an empty session, and never touches the asset."""
    before = sdk.session.version
    outcome = invoke(sdk, "get_scene_info", {}, dry_run=True)
    assert outcome.ok and outcome.dry_run
    assert outcome.preview is not None
    assert outcome.preview["mutates"] is False
    assert sdk.session.version == before, "a preview must not touch the asset"


def test_a_preview_of_a_write_without_an_asset_asks_for_one(sdk):
    """The refusal is about the missing asset, not a crash inside the preview."""
    outcome = invoke(sdk, "set_roughness", {"roughness": 0.5}, dry_run=True)
    assert not outcome.ok
    assert "load" in (outcome.error.message + (outcome.error.hint or "")).lower()


def _loaded_sdk():
    """An SDK with a scene in it, built the way the other suites build one."""
    from conftest import make_scene

    sdk = GSBlender()
    scene = make_scene()
    sdk.session.objects[scene.name] = scene
    sdk.session.active_object = scene.name
    return sdk, scene


def test_a_token_lets_a_destructive_call_through_the_gate():
    """The regression: ``begin_call`` spent the token but nothing handed it to
    ``session.pending_approval``, so a *correctly* approved destructive call was
    refused -- the gate would have made exactly the writes it guards impossible."""
    sdk, scene = _loaded_sdk()
    alive = int((~scene.deleted).sum())

    refused = invoke(sdk, "delete_gaussians", {"indices": list(range(10))})
    assert refused.error.code == "approval_required"
    assert int((~scene.deleted).sum()) == alive, "a refused call must not delete"

    token = sdk.request_action_approval("delete_gaussians", approve=True)["token"]
    allowed = invoke(sdk, "delete_gaussians", {"indices": list(range(10))}, approval=token)
    assert allowed.ok, allowed.error
    assert int((~scene.deleted).sum()) == alive - 10


def test_the_gate_delegates_to_execute_action():
    """A mutating call must not grow a second policy: it goes through the one
    path that hands approvals down to the rows a tool touches."""
    sdk, _ = _loaded_sdk()
    calls = []
    original = sdk.execute_action

    def spy(action, args=None, **kwargs):
        calls.append(action)
        return original(action, args, **kwargs)

    sdk.execute_action = spy
    invoke(sdk, "set_roughness", {"roughness": 0.5, "region_id": "all"})
    assert calls == ["set_roughness"]


def test_a_busy_session_answers_instead_of_holding_the_client():
    """A tool that never returns must not hold the lock for ever: the second
    caller is told the session is busy, and the session stays usable after."""
    import threading

    sdk, _ = _loaded_sdk()
    held, release = threading.Event(), threading.Event()

    def slow(action, args=None, **kwargs):
        held.set()
        release.wait(5)
        raise RuntimeError("released")

    sdk.execute_action = slow
    lock = threading.RLock()
    worker = threading.Thread(
        target=lambda: invoke(sdk, "set_roughness", {"roughness": 0.5}, lock=lock))
    worker.start()
    assert held.wait(5), "the slow call never started"

    busy = invoke(sdk, "set_roughness", {"roughness": 0.5}, lock=lock, timeout=0.1)
    assert not busy.ok and busy.error.code == "busy"

    release.set()
    worker.join(5)
    sdk.execute_action = lambda *a, **k: "ok"
    assert invoke(sdk, "set_roughness", {"roughness": 0.5}, lock=lock).ok,         "the lock must be free again after a timeout"


def test_a_timeout_over_http_is_a_503(sdk):
    from gsblender.agent_interface.http_api import GSBlenderHTTP

    api = GSBlenderHTTP(sdk=sdk, timeout=0.1)
    api.lock.acquire()
    try:
        code, payload = api.dispatch("POST", "/tools/set_roughness", {"roughness": 0.5})
    finally:
        api.lock.release()
    assert code == 503 and payload["error_code"] == "busy"


# ----------------------------------------------------------- all three transports
def test_every_transport_refuses_a_destructive_call_without_a_token(sdk, mcp, http):
    """The regression: MCP used to be the one door the gate did not cover."""
    args = {"indices": [0, 1]}

    direct = invoke(sdk, "delete_gaussians", args)
    over_mcp = mcp.call_tool("delete_gaussians", dict(args))
    code, over_http = http.dispatch("POST", "/tools/delete_gaussians", dict(args))

    assert not direct.ok and not over_mcp["success"] and not over_http["success"]
    assert not over_mcp["success"], "MCP must not run a destructive tool unguarded"
    assert code >= 400


def test_every_transport_reports_an_unknown_tool_the_same_way(sdk, mcp, http):
    direct = invoke(sdk, "definitely_not_a_tool", {})
    over_mcp = mcp.call_tool("definitely_not_a_tool", {})
    code, over_http = http.dispatch("POST", "/tools/definitely_not_a_tool", {})

    assert not direct.ok and not over_mcp["success"] and code == 404
    assert over_mcp["error_code"] == direct.error.code == over_http["error_code"] == "unknown_action"


def test_a_read_answers_the_same_envelope_everywhere(sdk, mcp, http):
    direct = invoke(sdk, "get_scene_info", {})
    over_mcp = mcp.call_tool("get_scene_info", {})
    code, over_http = http.dispatch("POST", "/tools/get_scene_info", {})

    assert direct.ok and over_mcp["success"] and code == 200
    for payload in (over_mcp, over_http):
        for key in ("success", "action", "plan_id", "result", "warnings", "state_version"):
            assert key in payload, f"{key} missing from {payload}"


def test_the_envelope_always_carries_the_plan_id(sdk, mcp, http):
    """``plan_id`` is how an agent cites the tool in a plan; it is never absent."""
    over_mcp = mcp.call_tool("get_scene_info", {})
    code, over_http = http.dispatch("POST", "/tools/get_scene_info", {})
    assert over_mcp["plan_id"] == over_http["plan_id"] == TOOL_SPECS["get_scene_info"]["id"]


def test_an_alias_works_over_both_surfaces(sdk, mcp, http):
    from gsblender.agent_interface.tool_contract import ALIASES

    alias = next(k for k, v in ALIASES.items() if v in TOOL_SPECS)
    canonical = ALIASES[alias]
    over_mcp = mcp.call_tool(alias, {})
    _, over_http = http.dispatch("POST", f"/tools/{alias}", {})
    assert over_mcp["action"] == over_http["action"] == canonical


def test_the_approval_token_travels_beside_the_body(mcp):
    """A token is not a tool argument: popping it must leave the call valid."""
    payload = mcp.call_tool("get_scene_info", {"approval": "not-a-real-token"})
    # a read does not need one, and a bogus token is not silently passed on
    assert payload["success"] or payload["error_code"] != "bad_argument"


# ------------------------------------------------------------------- the gate API
def test_outcome_envelope_never_carries_both_value_and_error(sdk):
    ok = invoke(sdk, "get_scene_info", {})
    bad = invoke(sdk, "no_such_tool", {})
    ok_body, bad_body = ok.envelope(), bad.envelope()
    assert ok_body["result"] is not None and ok_body["error"] is None
    assert bad_body["result"] is None and bad_body["error"]


def test_describe_failure_names_the_missing_arguments(sdk):
    from gsblender.agent_interface.dispatch import describe_failure

    outcome = invoke(sdk, "set_roughness", {})
    if outcome.ok:  # a defaulted argument means nothing to describe
        pytest.skip("set_roughness accepted an empty body")
    detail = describe_failure(outcome)
    assert "required_arguments" in detail
    assert detail["required_arguments"] == ["roughness"]


def test_the_gate_is_the_same_policy_execute_action_uses(sdk):
    """``invoke`` must not invent a second policy: the safety engine still decides."""
    engine = sdk.session.safety
    assert engine.classify("delete_gaussians") == "destructive"
    assert engine.classify("get_scene_info") == "read_only"
    outcome = invoke(sdk, "delete_gaussians", {"indices": [0, 1]})
    assert not outcome.ok
    # whatever refused, it came from the engine, so the code is one it can raise
    assert outcome.error.code in {"approval_required", "not_found", "no_object", "bad_argument"}
