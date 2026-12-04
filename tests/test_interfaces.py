"""Agent interfaces: tool catalogue, MCP bridge, HTTP API, history & control."""

import pytest

from gsblender.agent_interface.http_api import GSBlenderHTTP
from gsblender.agent_interface.mcp_server import MCPToolServer
from gsblender.agent_interface.python_sdk import TOOL_SPECS


def test_catalogue_complete():
    ids = {v["id"] for v in TOOL_SPECS.values()}
    for prefix, n in (("SU", 16), ("CO", 25), ("GS", 25), ("ME", 34), ("GE", 18),
                      ("PR", 29), ("EV", 22), ("HC", 18)):
        present = {i for i in ids if i.startswith(prefix + "-")}
        assert len(present) >= n, (prefix, len(present), n)


def test_mcp_bridge_lists_and_calls(sdk):
    bridge = MCPToolServer.__new__(MCPToolServer)
    bridge.sdk = sdk
    bridge.specs = TOOL_SPECS
    bridge.groups = None
    tools = bridge.list_tools()
    assert len(tools) == len(TOOL_SPECS)
    assert all("inputSchema" in t for t in tools)
    ok = bridge.call_tool("get_gaussian_count", {})
    assert ok["success"] and ok["plan_id"] == "SU-09"
    bad = bridge.call_tool("nope", {})
    assert not bad["success"]


def test_http_api(sdk):
    api = GSBlenderHTTP(sdk=sdk)
    code, payload = api.dispatch("GET", "/health", None)
    assert code == 200 and payload["success"]
    code, payload = api.dispatch("POST", "/tools/get_scene_info", {})
    assert code == 200 and payload["plan_id"] == "SU-01"
    code, payload = api.dispatch("POST", "/tools/unknown_tool", {})
    assert code == 404
    code, payload = api.dispatch("POST", "/python", {"expression": "1+1"})
    assert code == 403  # disabled by default
    api.allow_python = True
    code, payload = api.dispatch("POST", "/python", {"expression": "sdk.get_gaussian_count()['gaussian_count']"})
    assert code == 200 and payload["result"] > 0


def test_execute_action_transaction(sdk):
    sdk.select_all_gaussians()
    r = sdk.execute_action("set_roughness", {"roughness": 0.9})
    assert r.success and r.action_id
    r = sdk.execute_action("set_roughness", {"roughness": 0.1}, verify=lambda res, s: res["roughness"] < 0.05)
    assert r.verified is False and r.accepted is False
    # rolled back to 0.9
    assert sdk.get_material()["roughness"] == pytest.approx(0.9, abs=1e-3)


def test_tool_catalogue_signatures(sdk):
    spec = {t["name"]: t for t in sdk.tool_catalogue()}
    assert "region_id" in spec["set_material"]["signature"]
    assert spec["set_material"]["id"] == "ME-12"
