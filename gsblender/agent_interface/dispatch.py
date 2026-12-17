"""One way to call a tool, whatever transport you arrived on (M3).

Before this module each transport called the SDK method itself:

* HTTP ran ``fn(**body)`` under a lock and turned the exception into a status
  code;
* MCP ran ``fn(**args)`` with no lock, no gate and no approval path at all;
* ``execute_action`` (HC-17) wrapped a call in a transaction and spent budget,
  but only the audit engine and the orchestrator used it;
* a Python caller just called ``sdk.set_albedo(...)``.

So the same destructive tool needed an approval token over HTTP, did not need
one over MCP, and behaved differently again through the orchestrator.  This
module makes the gate one function, :func:`invoke`, and every transport calls it:

* the name is resolved through the contract (aliases work everywhere);
* the contract decides whether the call mutates, so a read never pays for a lock
  or a gate it does not need;
* mutating calls take the session lock and go through ``safety.guard``, which
  enforces parameter ranges, forbidden tools, protected regions, scope caps and
  the destructive approval;
* ``dry_run`` answers what the call *would* do using the same gate, so a preview
  cannot disagree with the call it previews;
* every outcome comes back as one envelope, so an MCP client and an HTTP client
  see the same shape.

The gate is not a new policy: it is the policy ``execute_action`` already had,
put where every caller passes through it.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional

from gsblender.core.results import to_jsonable

__all__ = ["DispatchError", "Outcome", "invoke", "describe_failure"]


class DispatchError(Exception):
    """A tool call that the gate or the tool itself refused.

    Carries the same fields the envelope reports so a transport can pick a
    status code without re-parsing the message.
    """

    def __init__(self, message: str, code: Optional[str] = None, *, hint: Optional[str] = None,
                 action: Optional[str] = None, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.hint = hint
        self.action = action
        self.status = status

    @classmethod
    def from_exception(cls, exc: BaseException, action: Optional[str] = None) -> "DispatchError":
        code = getattr(exc, "code", None)
        detail = getattr(exc, "hint", None)
        if code is None and isinstance(exc, (TypeError, ValueError)):
            # wrong keywords or a value the tool cannot use are the caller's
            # mistake, not a server fault: the tool exists and would have run
            # with arguments it declares
            code = "bad_argument"
        wrapped = cls(f"{type(exc).__name__}: {exc}", code, hint=detail, action=action)
        wrapped.__cause__ = exc
        return wrapped


class Outcome:
    """The result of one call: the value, or the refusal, never both."""

    def __init__(self, action: str, plan_id: Optional[str], *, value: Any = None,
                 error: Optional[DispatchError] = None, dry_run: bool = False,
                 preview: Optional[Dict[str, Any]] = None, state_version: Optional[int] = None,
                 from_cache: bool = False) -> None:
        self.action = action
        self.plan_id = plan_id
        self.value = value
        self.error = error
        self.dry_run = dry_run
        self.preview = preview
        self.state_version = state_version
        self.from_cache = from_cache

    @property
    def ok(self) -> bool:
        return self.error is None

    def envelope(self, result: Any = None) -> Dict[str, Any]:
        """The JSON envelope every transport serves (10.2)."""
        if self.error is not None:
            payload: Dict[str, Any] = {
                "success": False,
                "action": self.action,
                "plan_id": self.plan_id,
                "result": None,
                "action_id": None,
                "target": None,
                "artifacts": [],
                "warnings": [],
                "verified": None,
                "accepted": None,
                "error": self.error.message,
                "error_code": self.error.code,
                "state_version": self.state_version,
            }
            if self.error.hint:
                payload["hint"] = self.error.hint
            return payload
        value = self.value if result is None else result
        action_id = getattr(value, "action_id", None)
        if isinstance(value, dict):
            action_id = value.get("action_id", action_id)
        payload = {
            "success": True,
            "action": self.action,
            "plan_id": self.plan_id,
            "action_id": action_id,
            "result": to_jsonable(value),
            "artifacts": [],
            "warnings": [],
            "error": None,
            "error_code": None,
            "state_version": self.state_version,
        }
        if self.dry_run:
            payload["dry_run"] = True
        if self.preview is not None and self.dry_run:
            payload["result"] = to_jsonable(self.preview)
        return payload

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "ok" if self.ok else f"error={self.error.code}"
        return f"<Outcome {self.action} {state}>"


def _plan_id(sdk: Any, action: str) -> Optional[str]:
    from gsblender.agent_interface.python_sdk import TOOL_SPECS

    spec = TOOL_SPECS.get(action)
    return None if spec is None else spec.get("id")


def _contract_entry(action: str) -> Dict[str, Any]:
    from gsblender.agent_interface.tool_contract import DESTRUCTIVE_TOOLS, MUTATES_OVERRIDES
    from gsblender.agent_interface.python_sdk import TOOL_SPECS

    spec = TOOL_SPECS.get(action, {})
    destructive = action in DESTRUCTIVE_TOOLS
    mutates = bool(spec.get("mutates")) or action in MUTATES_OVERRIDES or destructive
    return {"mutates": mutates, "destructive": destructive}


def _resolve(name: str) -> str:
    from gsblender.agent_interface.tool_contract import resolve

    return resolve(name)


def invoke(sdk: Any, name: str, args: Optional[Dict[str, Any]] = None, *,
           approval: Optional[str] = None, dry_run: bool = False,
           lock: Optional[threading.RLock] = None,
           timeout: Optional[float] = None) -> Outcome:
    """Call one tool through the gate every transport shares.

    ``approval`` is the token a destructive tool needs; a token never travels in
    the tool's own arguments, so it cannot be confused with one.

    ``timeout`` bounds the wait for the gate's lock, not the tool itself: a tool
    cannot be interrupted mid-write without leaving a half-applied edit, so the
    answer is "busy, try again" rather than a rollback nobody asked for.
    """
    session = getattr(sdk, "session", None)
    state_version = getattr(session, "version", None) if session is not None else None

    # ---- name
    try:
        action = _resolve(name)
    except KeyError:
        return Outcome(name, None, error=DispatchError(f"unknown tool {name!r}", "unknown_action",
                                                       hint="list the catalogue to see the names"),
                       state_version=state_version)
    plan_id = _plan_id(sdk, action)
    if plan_id is None:
        return Outcome(action, None, error=DispatchError(f"unknown tool {name!r}", "unknown_action",
                                                         hint="list the catalogue to see the names"),
                       state_version=state_version)
    fn: Optional[Callable] = getattr(sdk, action, None)
    if not callable(fn):
        return Outcome(action, plan_id, error=DispatchError(f"{action} is in the catalogue but the SDK "
                                                           f"does not expose it", "not_implemented"),
                       state_version=state_version)

    arguments: Dict[str, Any] = dict(args or {})
    entry = _contract_entry(action)

    # ---- the preview opens the same gate, so it cannot disagree with the call
    if dry_run:
        try:
            preview = sdk.preview_action(action, arguments)
        except Exception as exc:  # a preview that fails is still an answer
            return Outcome(action, plan_id, error=DispatchError.from_exception(exc, action),
                           dry_run=True, state_version=state_version)
        return Outcome(action, plan_id, preview=preview, dry_run=True, state_version=state_version)

    # ---- mutating calls are serialised and delegated to the one gate that
    # already knows how to hand an approval down to the rows a tool touches
    # (``execute_action``).  Reads skip it: no lock, no gate, no budget.
    try:
        if entry["mutates"]:
            held = lock or threading.RLock()
            if timeout is None:
                held.acquire()
                acquired = True
            else:
                acquired = held.acquire(timeout=timeout)
            if not acquired:
                return Outcome(action, plan_id, error=DispatchError(
                    f"{action} is still running; the session is busy",
                    "busy", hint="retry, or raise the timeout for a long render"),
                    state_version=state_version)
            try:
                value = sdk.execute_action(action, arguments, approval=approval)
            finally:
                held.release()
        else:
            try:
                prepare = getattr(sdk, "_auto_prepare", None)
                if callable(prepare):
                    prepare(action, arguments)
            except Exception as exc:
                return Outcome(action, plan_id, error=DispatchError.from_exception(exc, action),
                               state_version=state_version)
            value = fn(**arguments)
    except Exception as exc:
        return Outcome(action, plan_id, error=DispatchError.from_exception(exc, action),
                       state_version=state_version)

    return Outcome(action, plan_id, value=value, state_version=state_version)


def describe_failure(outcome: Outcome) -> Dict[str, Any]:
    """What a client needs to fix a refused call: the code, the hint, the body."""
    err = outcome.error
    if err is None:
        return {}
    from gsblender.agent_interface.tool_contract import contract_entry
    from gsblender.agent_interface.python_sdk import TOOL_SPECS, GSBlender

    fn = getattr(GSBlender, outcome.action, None)
    detail: Dict[str, Any] = {}
    if outcome.action in TOOL_SPECS:
        entry = contract_entry(outcome.action, TOOL_SPECS[outcome.action], fn)
        detail["required_arguments"] = entry["parameters"].get("required", [])
        detail["parameters"] = entry["parameters"]
    return detail
