"""HTTP API (10.x): the same tool catalogue over JSON.

Endpoints
---------

``GET  /health``              liveness + session summary
``GET  /tools``               tool catalogue (id, name, signature, group)
``POST /tools/{name}``        call a tool with a JSON body of keyword arguments
``POST /python``             run a short read-only expression (opt-in, disabled
                             unless ``allow_python=True``)

Responses always follow the standard envelope (10.2): ``success``,
``action``, ``result``, ``artifacts``, ``warnings``, ``state_version``.

The server uses only the standard library (``http.server``) so it can run
inside Blender's Python without extra packages.
"""

from __future__ import annotations

import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

from gsblender.agent_interface.python_sdk import TOOL_SPECS, GSBlender, tool_specs
from gsblender.core.results import to_jsonable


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
            return 200, {"success": True, "tools": tool_specs(), "count": len(TOOL_SPECS)}
        if method == "POST" and parts and parts[0] == "tools" and len(parts) == 2:
            name = parts[1]
            if name not in TOOL_SPECS:
                return 404, {"success": False, "error": f"unknown tool {name!r}"}
            fn = getattr(self.sdk, name)
            with self.lock:
                try:
                    result = fn(**body)
                except Exception as exc:
                    return 400, {"success": False, "action": name, "error": f"{type(exc).__name__}: {exc}",
                                 "traceback": traceback.format_exc(limit=3)}
            payload = {"success": True, "action": name, "plan_id": TOOL_SPECS[name]["id"],
                       "result": _compact(result), "state_version": self.sdk.session.version}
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
