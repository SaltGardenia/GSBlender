"""Task status, budgets and pause / resume / stop (HC-10 ... HC-18).

``validate_action`` / ``execute_action`` / ``verify_action`` give an agent the
three-step contract from the plan: check an action before running it, run it
inside a transaction (commit only if the outcome satisfies its checks),
otherwise roll back automatically.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from gsblender.core.results import GSBlenderError, OutOfBudget, ToolResult, to_jsonable


@dataclass
class TaskControl:
    session: Any
    state: str = "idle"  # idle | running | paused | stopped | finished
    iteration: int = 0
    max_iterations: Optional[int] = None
    max_operations: Optional[int] = None
    operations: int = 0
    started_at: float = field(default_factory=time.time)
    notes: list = field(default_factory=list)
    last_target: Optional[str] = None
    history: list = field(default_factory=list)

    # ---------------------------------------------------------------- HC-10
    def get_task_status(self) -> Dict[str, Any]:
        return {
            "session_id": self.session.session_id,
            "state": self.state,
            "iteration": self.iteration,
            "max_iterations": self.max_iterations,
            "operations": self.operations,
            "max_operations": self.max_operations,
            "budget_left": None if self.max_operations is None else max(0, self.max_operations - self.operations),
            "elapsed_s": round(time.time() - self.started_at, 2),
            "state_version": self.session.version,
            "paused": self.state == "paused",
            "stopped": self.state == "stopped",
            "recent_notes": self.notes[-10:],
        }

    def begin(self) -> None:
        """A new run: the operation budget starts over."""
        self.state = "running"
        self.operations = 0
        self.iteration += 1
        if self.max_iterations is not None and self.iteration > self.max_iterations:
            self.state = "stopped"
            raise OutOfBudget(f"iteration limit {self.max_iterations} reached", code="iteration_limit")

    def note(self, kind: str, data: Dict[str, Any]) -> None:
        self.notes.append({"kind": kind, "iteration": self.iteration, "data": to_jsonable(data)})

    def spend(self, n: int = 1) -> None:
        # a refused edit is not an operation: check first, then count
        if self.max_operations is not None and self.operations + n > self.max_operations:
            self.state = "stopped"
            raise OutOfBudget(f"operation budget {self.max_operations} exhausted "
                              f"({self.operations} done)", code="budget")
        self.operations += n

    def gate_edit(self, action: str, target: Optional[str] = None) -> None:
        """Every *edit* passes here: a stopped / paused task refuses it, and a
        budget is spent (and enforced).

        ``set_operation_budget`` / ``pause_task`` / ``stop_task`` are only an
        agent's promises until an edit is actually stopped by them; the guard
        path (``guard``) checks what may be edited, this one checks whether the
        run may continue at all.  Read-only tools stay available while paused,
        so a paused run can still look at the asset.
        """
        self.check_paused()
        self.spend(1)
        if target is not None:
            self.last_target = target

    def check_paused(self) -> None:
        if self.state == "stopped":
            # a stopped task stays stopped until the agent resumes its budget
            # (set_operation_budget) or starts a new run (begin)
            raise OutOfBudget("task stopped (pause_task / budget); raise the budget "
                              "with set_operation_budget or start a new run", code="stopped")
        if self.state == "paused":
            raise GSBlenderError("task is paused", code="paused")

    # ---------------------------------------------------------- HC-11..HC-15
    def pause_task(self) -> Dict[str, Any]:
        self.state = "paused"
        return self.get_task_status()

    def resume_task(self) -> Dict[str, Any]:
        if self.state == "stopped":
            raise GSBlenderError("cannot resume a stopped task", code="stopped")
        self.state = "running"
        return self.get_task_status()

    def reset_budget(self, budget: Optional[int]) -> Dict[str, Any]:
        """A fresh allowance: the spend so far is forgotten, and a stopped task
        runs again."""
        self.max_operations = None if budget is None else int(budget)
        self.operations = 0
        if self.state == "stopped":
            self.state = "running"
        return self.get_task_status()

    def stop_task(self) -> Dict[str, Any]:
        self.state = "stopped"
        return self.get_task_status()

    def finish(self) -> Dict[str, Any]:
        if self.state not in ("stopped",):
            self.state = "finished"
        return self.get_task_status()

    def set_iteration_limit(self, limit: Optional[int]) -> Dict[str, Any]:
        self.max_iterations = None if limit is None else int(limit)
        return self.get_task_status()

    def set_operation_budget(self, budget: Optional[int]) -> Dict[str, Any]:
        self.max_operations = None if budget is None else int(budget)
        return self.get_task_status()

    # ------------------------------------------------------- HC-16..HC-18
    def _call(self, fn: Callable, *args, **kwargs):
        return fn(*args, **kwargs)

    def validate_action(self, fn: Callable, *args, **kwargs) -> Dict[str, Any]:
        """HC-16: dry validation - checks budget, pause state and required targets."""
        self.check_paused()
        if self.max_operations is not None and self.operations >= self.max_operations:
            raise OutOfBudget("operation budget exhausted", code="budget")
        sig = inspect.signature(fn)
        problems = []
        for name, param in sig.parameters.items():
            if param.default is inspect.Parameter.empty and name in ("region_id", "target") and name not in kwargs:
                if not args:
                    problems.append(f"missing required argument {name!r}")
        object_id = kwargs.get("object_id")
        if object_id is not None and object_id not in self.session.objects:
            problems.append(f"unknown object {object_id!r}")
        return {
            "valid": not problems,
            "problems": problems,
            "action": getattr(fn, "__name__", str(fn)),
            "would_consume": 1,
            "budget_left": None if self.max_operations is None else self.max_operations - self.operations,
        }

    def execute_action(self, fn: Callable, *args, verify: Optional[Callable] = None,
                       commit: bool = True, **kwargs) -> ToolResult:
        """HC-17: run one action inside a transaction, optionally verifying before commit."""
        self.check_paused()
        self.spend(1)
        action = getattr(fn, "__name__", str(fn))
        from gsblender.history.actions import _set_field as set_field

        before = self.session.actions.snapshot()
        try:
            result = fn(*args, **kwargs)
        except Exception:
            for oid, snap in before.items():
                g = self.session.objects.get(oid)
                if g is None:
                    continue
                for f, v in snap.items():
                    if v is not None:
                        set_field(g, f, v.copy())
            raise
        verified = None
        if verify is not None:
            try:
                verified = bool(verify())
            except Exception as exc:
                verified = False
                result.warnings.append(f"verification failed: {exc}")
        if not commit:
            for oid, snap in before.items():
                g = self.session.objects.get(oid)
                for f, v in snap.items():
                    if v is not None:
                        set_field(g, f, v.copy())
            result.accepted = False
        rec = self.session.actions.commit(
            action, result.target or "", {"args": list(kwargs)}, before, verified=verified,
        )
        if not commit:
            self.session.actions.undo_stack.remove(rec) if rec in self.session.actions.undo_stack else None
            rec.accepted = False
        result.action_id = rec.action_id
        result.verified = verified
        result.accepted = commit
        result.state_version = self.session.version
        return result

    def verify_action(self, action_id: Optional[str] = None, checks: Optional[Dict[str, bool]] = None) -> Dict[str, Any]:
        """HC-18: report the verification state of an action."""
        recs = self.session.actions.records
        if not recs:
            raise GSBlenderError("no actions recorded", code="empty_history")
        rec = recs[-1]
        if action_id:
            match = [r for r in recs if r.action_id == action_id]
            if not match:
                raise GSBlenderError(f"action {action_id!r} not found", code="not_found")
            rec = match[0]
        checks = checks or {}
        passed = rec.verified if rec.verified is not None else all(checks.values())
        return {
            # without an id the answer is about the last action; name that one
            # explicitly so "verified" is not read as a verdict on a caller's
            # own, later edit (which has its own action_id)
            "action_id": rec.action_id,
            "action_id_given": bool(action_id),
            "action": rec.action,
            "verified": bool(passed),
            "user_checks": checks,
            "accepted": rec.accepted,
            "metrics_after": to_jsonable(rec.metrics_after),
        }
