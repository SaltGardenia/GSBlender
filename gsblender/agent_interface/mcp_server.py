"""GSBlender model context protocol server (10.x, P3).

Exposes the SDK tool catalogue (:data:`gsblender.agent_interface.python_sdk.TOOL_SPECS`)
as MCP tools.  Tool names, signatures and return values are identical to the
Python SDK and the HTTP API, so an agent can switch transport without changing
its prompts.

Run::

    python -m gsblender.agent_interface.mcp_server --asset kettle.ply --transport stdio
    python -m gsblender.agent_interface.mcp_server --transport sse --port 8765

Requires the optional ``mcp`` package (``pip install gsblender[mcp]``).
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any, Callable, Dict, List, Optional

import numpy as np

log = logging.getLogger("gsblender.mcp")


def _jsonable(value: Any) -> Any:
    from gsblender.core.results import to_jsonable

    return to_jsonable(value)


def _default_project_tool(result: Any) -> Any:
    """Collapse image arrays so tool replies stay small enough for agents."""
    if isinstance(result, dict):
        out = {}
        for k, v in result.items():
            if isinstance(v, np.ndarray) and v.ndim >= 2 and max(v.shape[:2]) > 32:
                out[k] = {"type": "image", "shape": list(v.shape), "mean": float(np.nanmean(v))}
            else:
                out[k] = _default_project_tool(v)
        return out
    if isinstance(result, (list, tuple)):
        return [_default_project_tool(v) for v in result]
    if isinstance(result, np.ndarray):
        return {"type": "array", "shape": list(result.shape), "mean": float(np.nanmean(result))}
    return result


def _schema_for(fn: Callable, tool: Optional[str] = None) -> Dict[str, Any]:
    """JSON schema for a tool's input.

    Delegates to the shared contract so MCP, the HTTP API and the Python SDK
    describe the same tool the same way.  The old version of this function
    defaulted every unannotated parameter to ``"string"``, which made MCP
    clients send stringified numbers and arrays.
    """
    from gsblender.agent_interface.tool_contract import schema_for

    return schema_for(fn, tool)


class MCPToolServer:
    """Thin MCP wrapper around :class:`GSBlender`."""

    def __init__(self, asset: Optional[str] = None, workdir: Optional[str] = None,
                 blender: Any = None, groups: Optional[List[str]] = None):
        from gsblender.agent_interface.python_sdk import TOOL_SPECS, GSBlender

        self.sdk = GSBlender(workdir=workdir, blender=blender)
        self.specs = TOOL_SPECS
        if asset:
            self.sdk.load_asset(asset)
            self.sdk.focus_object()
        self.groups = groups

    # ------------------------------------------------------------ listing
    def list_tools(self) -> List[Dict[str, Any]]:
        from gsblender.agent_interface.tool_contract import contract_entry

        tools = []
        for name, spec in self.specs.items():
            if self.groups and spec["group"] not in self.groups:
                continue
            fn = getattr(self.sdk, name)
            entry = contract_entry(name, spec, fn)
            tools.append(
                {
                    "name": name,
                    "description": f"[{spec['id']}] {spec['description']}"
                                   + (f" (requires {spec['requires']})" if spec.get("requires") else ""),
                    "inputSchema": entry["parameters"],
                    "annotations": {
                        "title": spec["id"],
                        "readOnlyHint": not entry["mutates"],
                        "destructiveHint": entry["destructive"],
                        "idempotentHint": not entry["mutates"],
                        "openWorldHint": entry["external"],
                        "risk": entry["risk"],
                        "aliases": entry["aliases"],
                    },
                }
            )
        return tools

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """One tool call, through the same gate every other transport uses.

        ``approval`` travels as its own key rather than as a tool argument: a
        destructive tool needs the token a prior ``request_action_approval``
        returned, and an MCP client that forgets it is told what to do instead
        of being allowed to delete.
        """
        from gsblender.agent_interface.dispatch import invoke

        args = dict(arguments or {})
        approval = args.pop("approval", None)
        try:
            outcome = invoke(self.sdk, name, args, approval=approval)
        except Exception as exc:  # the gate reports, it never crashes the server
            log.exception("tool %s failed in the gate", name)
            return {"success": False, "action": name, "plan_id": None, "result": None,
                    "error": f"{type(exc).__name__}: {exc}"}
        return _default_project_tool(outcome.envelope())


def build_server(asset: Optional[str] = None, workdir: Optional[str] = None,
                 blender: Any = None, groups: Optional[List[str]] = None):
    """Build and return an MCP ``Server`` instance (requires the ``mcp`` package)."""
    try:
        import mcp.server as mcp_server
        import mcp.types as types
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("the MCP server needs the `mcp` package: pip install gsblender[mcp]") from exc

    server_cls = getattr(mcp_server, "Server", None) or getattr(mcp_server.server, "Server")
    bridge = MCPToolServer(asset=asset, workdir=workdir, blender=blender, groups=groups)

    async def _list_tools(*_args, **_kw):
        # handler signature: (ServerRequestContext, params) -> ListToolsResult
        return types.ListToolsResult(tools=[types.Tool(**t) for t in bridge.list_tools()])

    async def _call_tool(_ctx, params, *_a, **_kw):
        # handler signature: (ServerRequestContext, CallToolRequestParams)
        #   -> CallToolResult
        name = getattr(params, "name", None)
        arguments = getattr(params, "arguments", None)
        payload = bridge.call_tool(name, arguments)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
            isError=not payload.get("success", False),
        )

    try:
        # current MCP SDK: handlers are constructor callbacks
        server = server_cls("gsblender", on_list_tools=_list_tools, on_call_tool=_call_tool)
    except TypeError:  # pragma: no cover - older decorator-style SDK
        server = server_cls("gsblender")
        server.list_tools()(_list_tools)
        server.call_tool()(_call_tool)

    return server


def main(argv: Optional[List[str]] = None) -> int:  # pragma: no cover - CLI entry
    parser = argparse.ArgumentParser(description="GSBlender MCP server")
    parser.add_argument("--asset", help="3DGS .ply to load at start-up")
    parser.add_argument("--workdir", help="session output directory")
    parser.add_argument("--transport", default="stdio", choices=["stdio", "sse"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--groups", nargs="*", help="restrict tools to these groups")
    parser.add_argument("--list", action="store_true", help="print the tool list and exit")
    args = parser.parse_args(argv)
    if args.list:
        bridge = MCPToolServer(asset=args.asset, workdir=args.workdir, groups=args.groups)
        print(json.dumps([{"name": t["name"], "description": t["description"]} for t in bridge.list_tools()], indent=2))
        return 0
    import anyio
    import mcp.server.stdio as stdio

    server = build_server(args.asset, args.workdir, groups=args.groups)

    async def _run():
        if args.transport == "stdio":
            async with stdio.stdio_server() as (read, write):
                await server.run(read, write, server.create_initialization_options())
        else:  # pragma: no cover
            from mcp.server.sse import SseServerTransport

            sse = SseServerTransport("/messages/")
            async with sse.connect_sse(None, None, None) as (read, write):
                await server.run(read, write, server.create_initialization_options())

    anyio.run(_run)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
