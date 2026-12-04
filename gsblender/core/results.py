"""Standard return protocol shared by every GSBlender tool.

Every API call — Python SDK, MCP, HTTP — returns a :class:`ToolResult`.  The
plan requires three *independent* verdicts, which are easy to conflate:

- ``success``  — the action executed without error.
- ``verified`` — the outcome passed the checks that ran (``None`` when no check
  was requested).
- ``accepted`` — the change has been committed to the state (transaction
  mechanism, see :mod:`gsblender.history`).

Artifacts are always written as a list of :class:`Artifact` records so an agent
can open the rendered files without guessing paths.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / dataclass values into JSON-safe objects."""
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "to_dict"):
        return to_jsonable(obj.to_dict())
    return repr(obj)


@dataclass
class Artifact:
    """A file produced by a tool (render, map, report, snapshot ...)."""

    kind: str
    path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "path": self.path, "metadata": to_jsonable(self.metadata)}


@dataclass
class ToolResult:
    success: bool = True
    action: Optional[str] = None
    action_id: Optional[str] = None
    target: Optional[str] = None
    result: Any = None
    artifacts: List[Artifact] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    verified: Optional[bool] = None
    accepted: Optional[bool] = None
    state_version: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": bool(self.success),
            "action": self.action,
            "action_id": self.action_id,
            "target": self.target,
            "result": to_jsonable(self.result),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "warnings": list(self.warnings),
            "error": self.error,
            "verified": self.verified,
            "accepted": self.accepted,
            "state_version": self.state_version,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class GSBlenderError(Exception):
    """Base error for all toolkit failures."""

    def __init__(self, message: str, *, code: str = "error", detail: Any = None):
        super().__init__(message)
        self.code = code
        self.detail = detail

    def to_result(self, action: Optional[str] = None) -> ToolResult:
        return ToolResult(
            success=False,
            action=action,
            error=str(self),
            result={"code": self.code, "detail": to_jsonable(self.detail)},
        )


class ValidationError(GSBlenderError):
    """Raised by ``validate_action`` when an operation would be rejected."""


class TargetNotFound(GSBlenderError):
    """A gaussian object / region / camera looked up by id does not exist."""


class OutOfBudget(GSBlenderError):
    """The operation budget or iteration limit configured on the session is hit."""
