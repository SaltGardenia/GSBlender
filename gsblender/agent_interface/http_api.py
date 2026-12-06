"""HTTP API (10.x): the same tool catalogue over JSON.

Endpoints
---------

``GET  /health``              liveness + session summary
``GET  /tools``               tool catalogue (id, name, signature, group)
``GET  /tools/{name}``        one tool: signature, required arguments, example body
``POST /tools/{name}``        call a tool with a JSON body of keyword arguments
``POST /tools/{name}/dry_run``  classify + judge the call without running it
``POST /python``             run a short read-only expression (opt-in, disabled
                             unless ``allow_python=True``)

Responses always follow the standard envelope (10.2): ``success``,
``action``, ``result``, ``artifacts``, ``warnings``, ``state_version``.

The server uses only the standard library (``http.server``) so it can run
inside Blender's Python without extra packages.
"""

from __future__ import annotations

import inspect
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

from gsblender.agent_interface.python_sdk import TOOL_SPECS, GSBlender, tool_specs
from gsblender.core.results import to_jsonable

#: Error code -> HTTP status.  Anything unlisted falls through to 422 (the
#: request was understood but the call was refused) or 500 for a plain bug.
_NOT_FOUND_CODES = {"not_found", "no_regions", "no_cameras", "empty_region"}
_BAD_REQUEST_CODES = {"bad_argument", "bad_args", "bad_params", "bad_parameter", "bad_target", "bad_action",
                      "bad_kind", "bad_format", "bad_shape", "bad_ply", "bad_field", "bad_channel",
                      "bad_node_type", "bad_representation", "bad_preset", "bad_predicate", "bad_polygon",
                      "bad_option", "bad_method", "bad_component", "bad_albedo", "bad_sh",
                      "unknown_action", "param_out_of_range", "out_of_range", "too_small", "count_mismatch",
                      "unresolvable"}
# "nothing to undo / redo" is about the session's position, not about a missing resource
_CONFLICT_CODES = {"budget", "iteration_limit", "paused", "stopped", "protected", "inconsistent_state",
                   "empty_history", "empty_redo"}
_FORBIDDEN_CODES = {"approval_required", "approval_mismatch", "forbidden", "scope_violation", "exists"}


def _error_status(exc: BaseException) -> int:
    """Map the SDK's error taxonomy onto HTTP status codes (10.3).

    The body envelope is unchanged; the status only tells an HTTP client
    *what kind* of failure it was, so a misspelled object (404) is not
    reported the same way as a missing approval (403) or a refusal (422).
    """
    code = getattr(exc, "code", None)
    if code in _NOT_FOUND_CODES:
        return 404
    if code in _BAD_REQUEST_CODES:
        return 400
    if code in _FORBIDDEN_CODES:
        return 403
    if code in _CONFLICT_CODES:
        return 409
    if isinstance(exc, (TypeError, ValueError)):
        return 400
    return 500


def _required_arguments(fn) -> list:
    """Names the tool needs but the JSON body did not provide."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return []
    return [n for n, p in params.items()
            if n != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            and p.default is inspect.Parameter.empty]


def _example_arguments(fn) -> dict:
    """A best-effort skeleton of the tool's arguments, for ``GET /tools``."""
    from gsblender.agent_interface.mcp_server import _schema_for

    try:
        schema = _schema_for(fn)
    except (TypeError, ValueError):
        return {}
    out = {}
    for n, prop in schema["properties"].items():
        typ = prop.get("type")
        if typ in ("integer", "number"):
            out[n] = 1 if typ == "integer" else 0.0
        elif typ == "boolean":
            out[n] = False
        elif typ == "array":
            out[n] = []
        elif typ == "object":
            out[n] = {}
        else:
            out[n] = ""
    return out


def _compact(value: Any, max_array: int = 64) -> Any:
    """Shrink large arrays for JSON transport but keep shape and statistics."""
    if isinstance(value, np.ndarray):
        if value.ndim >= 2 and max(value.shape[:2]) > max_array:
            return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype),
                    "mean": float(np.nanmean(value)) if value.size else None}
        return to_jsonable(value)
    if isinstance(value, dict):
        return {k: _compact(v, max_array) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > max_array and all(isinstance(v, (int, float, np.floating)) for v in value[:8]):
            arr = np.asarray(value, dtype=float)
            return {"type": "list", "length": len(value), "min": float(arr.min()), "max": float(arr.max()),
                    "mean": float(arr.mean())}
        return [_compact(v, max_array) for v in value]
    return to_jsonable(value)


class GSBlenderHTTP:
    """Small JSON-RPC-ish HTTP facade over one :class:`GSBlender` SDK instance."""

    def __init__(self, sdk: Optional[GSBlender] = None, workdir: Optional[str] = None,
                 allow_python: bool = False):
        self.sdk = sdk or GSBlender(workdir=workdir)
        self.allow_python = allow_python
        self.lock = threading.Lock()

    # ------------------------------------------------------------- routes
    def dispatch(self, method: str, path: str, body: Optional[Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
        parsed = urlparse(path)
        parts = [p for p in parsed.path.split("/") if p]
        body = body or {}
        if method == "GET" and parts == ["health"]:
            return 200, {"success": True, "session": self.sdk.get_task_status(),
                         "objects": self.sdk.session.list_objects()}
        if method == "GET" and parts == ["tools"]:
            tools = tool_specs()
            for t in tools:
                fn = getattr(self.sdk, t["name"], None)
                t["required_arguments"] = _required_arguments(fn) if fn is not None else []
                t["example"] = _example_arguments(fn) if fn is not None else {}
            return 200, {"success": True, "tools": tools, "count": len(TOOL_SPECS)}
        if method == "GET" and len(parts) == 2 and parts[0] == "tools":
            name = parts[1]
            if name not in TOOL_SPECS:
                return 404, {"success": False, "error": f"unknown tool {name!r}",
                             "hint": "GET /tools lists every tool"}
            fn = getattr(self.sdk, name, None)
            return 200, {"success": True, "tool": {**TOOL_SPECS[name], "name": name,
                                                   "required_arguments": _required_arguments(fn) if fn else [],
                                                   "example": _example_arguments(fn) if fn else {}}}
        if method == "POST" and parts and parts[0] == "tools" and len(parts) in (2, 3):
            name = parts[1]
            if len(parts) == 3 and parts[2] != "dry_run":
                return 400, {"success": False,
                             "error": f"unknown sub-route /tools/{name}/{parts[2]}",
                             "hint": "POST /tools/<name> runs it; POST /tools/<name>/dry_run previews it"}
            if name not in TOOL_SPECS:
                return 404, {"success": False, "error": f"unknown tool {name!r}",
                             "hint": "GET /tools lists every tool with its signature and its example body"}
            fn = getattr(self.sdk, name)
            with self.lock:
                try:
                    if len(parts) == 3:
                        preview = self.sdk.preview_action(name, body)
                        return 200, {"success": True, "action": name, "plan_id": TOOL_SPECS[name]["id"],
                                     "result": _compact(preview), "dry_run": True,
                                     "state_version": self.sdk.session.version}
                    result = fn(**body)
                except Exception as exc:
                    payload = {
                        "success": False, "action": name, "plan_id": TOOL_SPECS[name]["id"],
                        "result": None, "action_id": None, "target": None, "artifacts": [], "warnings": [],
                        "verified": None, "accepted": None,
                        "error": f"{type(exc).__name__}: {exc}",
                        "error_code": getattr(exc, "code", None),
                        "required_arguments": _required_arguments(fn),
                        "example": _example_arguments(fn),
                        "state_version": self.sdk.session.version,
                        "traceback": traceback.format_exc(limit=3)}
                    if payload["error_code"] == "approval_required":
                        payload["hint"] = (
                            "this tool does not take a token itself: call request_action_approval(approve=True), "
                            "then POST /tools/execute_action with {action, args, approval: token}")
                    return _error_status(exc), payload
            action_id = getattr(result, "action_id", None)
            if isinstance(result, dict):
                action_id = result.get("action_id", action_id)
            payload = {"success": True, "action": name, "plan_id": TOOL_SPECS[name]["id"], "action_id": action_id,
                       "result": _compact(result), "artifacts": [], "warnings": [],
                       "state_version": self.sdk.session.version}
            return 200, payload
        if method == "POST" and parts == ["python"]:
            if not self.allow_python:
                return 403, {"success": False, "error": "python execution disabled (start with --allow-python)"}
            expr = body.get("expression", "")
            allowed = {"sdk": self.sdk, "session": self.sdk.session, "np": np}
            with self.lock:
                try:
                    value = eval(expr, {"__builtins__": {}}, allowed)  # noqa: S307 - explicit opt-in
                except Exception as exc:
                    return 400, {"success": False, "error": str(exc)}
            return 200, {"success": True, "result": _compact(value)}
        return 404, {"success": False, "error": f"no route for {method} {path}"}

    # -------------------------------------------------------------- server
    def serve(self, host: str = "127.0.0.1", port: int = 8765, verbose: bool = False) -> ThreadingHTTPServer:
        facade = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code: int, payload: Dict[str, Any]):
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                code, payload = facade.dispatch("GET", self.path, None)
                self._send(code, payload)

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0) or 0)
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except json.JSONDecodeError:
                    self._send(400, {"success": False, "error": "invalid JSON body"})
                    return
                code, payload = facade.dispatch("POST", self.path, body)
                self._send(code, payload)

            def log_message(self, fmt, *args):  # keep the console usable inside Blender
                if verbose:
                    super().log_message(fmt, *args)

        return ThreadingHTTPServer((host, port), Handler)
