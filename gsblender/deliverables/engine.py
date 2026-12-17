"""Deliverables of a production run (DL plan): named results, renders and reports.

A production task does not end with an edit; it ends with a set of named
results a downstream tool checks — components, materials, a report, the hero
render, variant previews.  This engine keeps them per object:

* ``publish_deliverable`` — register structured data under a name (checked
  against the task's requirements when the caller passes them),
* ``render_deliverable`` — render the current view (or the one given) and
  register the image under a name,
* ``build_report`` — assemble ``diagnosis / repairs / remaining`` (plus
  ``components / materials`` when the object has them) from the operation log,
  the last diff and the last diagnosis,
* ``deliverable_checklist`` — what a required set of names still misses,
* ``finish_task`` — write every deliverable at once and return the checklist.

The registry lives on the session so a replayed session sees the same names,
and it survives a save/reload only through the operation log (the values are
what the run computed, not asset state).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.results import GSBlenderError

__all__ = ["DeliverableEngine"]

#: report sections each evaluator family reads; a report without them scores 0
_REPORT_KEYS = ("diagnosis", "repairs", "remaining")


class _Board:
    """The registered deliverables of one object (name -> record)."""

    def __init__(self):
        self.items: Dict[str, Dict[str, Any]] = {}

    def names(self) -> List[str]:
        return sorted(self.items)


class DeliverableEngine:
    """DL-01 .. DL-05: named deliverables of one session."""

    def __init__(self, session):
        self.session = session

    # ------------------------------------------------------------- storage
    def _board(self, object_id: Optional[str] = None) -> _Board:
        g = self.session.get(object_id)
        boards = self.session.__dict__.setdefault("deliverable_boards", {})
        if g.name not in boards:
            boards[g.name] = _Board()
        return boards[g.name]

    def _put(self, name: str, payload: Any, kind: str, board: _Board) -> Dict[str, Any]:
        name = str(name).strip()
        if not name:
            raise GSBlenderError("a deliverable needs a name", code="bad_argument")
        prev = board.items.get(name)
        board.items[name] = {"name": name, "kind": kind, "payload": payload,
                             "replaced": prev is not None}
        # registering a deliverable changes no gaussian: pushing it on the undo
        # stack made the first undo after a tool a no-op (the last edit stayed
        # in place and only the second undo returned the asset), and a pipeline
        # recording a deliverable per stage would bury real edits under them
        self.session.actions.record_external("publish_deliverable", name, {"kind": kind})
        return board.items[name]

    # ------------------------------------------------------------ DL-01
    def publish_deliverable(self, name: str, payload: Any = None, *, kind: str = "data",
                            path: Optional[str] = None, object_id: Optional[str] = None,
                            required: Optional[Sequence[str]] = None,
                            required_fields: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Register structured data (or a file) under ``name``.

        ``required_fields`` lists fields the payload must carry (e.g. a report
        needs ``diagnosis`` and ``remaining``); a missing field is refused here,
        where the agent can still fix it, instead of at scoring time.
        ``required`` is the historical name for the same thing and is kept as an
        alias -- the two are *not* deliverable names.
        """
        board = self._board(object_id)
        fields = list(required_fields if required_fields is not None else (required or ()))
        if path is not None:
            from pathlib import Path

            p = Path(path)
            if not p.exists():
                raise GSBlenderError(f"deliverable file not found: {p}", code="not_found")
            payload = {"path": str(p), "bytes": int(p.stat().st_size)}
            kind = kind if kind != "data" else "file"
        if payload is None:
            raise GSBlenderError("publish_deliverable needs a payload or a path", code="bad_argument")
        if fields:
            value = payload
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    value = {}
            missing = [k for k in fields if not isinstance(value, dict) or k not in value]
            if missing:
                raise GSBlenderError(
                    f"deliverable {name!r} is missing required field(s) {missing}; "
                    f"required_fields={fields}",
                    code="missing_fields",
                )
        rec = self._put(name, payload, kind, board)
        return {"name": name, "kind": kind, "registered": True, "replaced": rec["replaced"],
                "required_fields": fields,
                "objects": sorted(self.session.__dict__.get("deliverable_boards", {}))}

    # ------------------------------------------------------------ DL-02
    def render_deliverable(self, name: str, *, camera: Optional[Dict[str, Any]] = None,
                           lighting: Optional[Dict[str, Any]] = None, object_id: Optional[str] = None,
                           save_png: bool = True) -> Dict[str, Any]:
        """Render the current view (or ``camera``) and register the image under ``name``."""
        # ``camera`` is a registered camera's name/id (a CO-01..CO-08 camera or a
        # probe camera) or a {"position", "target", "up"} pose; anything else is
        # an error, not a silently ignored argument
        cam = None
        if camera is not None:
            if isinstance(camera, dict):
                pos, tgt = camera.get("position"), camera.get("target")
                if pos is None or tgt is None:
                    raise GSBlenderError("camera as a dict needs 'position' and 'target'", code="bad_argument")
                cam = self.session.views.cameras.get()
                cam.set_pose(pos, tgt, camera.get("up"))
            else:
                try:
                    cam = self.session.views.cameras.get(camera)
                except KeyError as exc:
                    names = sorted(self.session.views.cameras.cameras)
                    raise GSBlenderError(f"camera {camera!r} not found; the session holds {names} "
                                         "(CO-27 lists them, CO-08 saves one, or pass a pose dict)",
                                         code="not_found") from exc
        if cam is None:
            cam = self.session.views.get_camera(object_id=object_id) if _accepts_object(self.session.views.get_camera) \
                else self.session.views.get_camera()
        # the environment object itself, not its report: a preset rebuilt from
        # ``describe()`` comes back at the default HDRI resolution (48/96 vs
        # 64/128) and the render would not be the only thing that changed
        before = self.session.environment.env if (
            lighting is not None and hasattr(self.session, "environment")) else None
        board = self._board(object_id)
        try:
            if before is not None:
                self.session.environment.set_environment(lighting)
            obs = self.session.perception.render(cam, object_id, channels=("rgb",), save=False)
            image = None
            if obs is None:
                out = self.perception_render(object_id)
                image = out.get("image")
                obs_info = out.get("files")
            else:
                image = getattr(obs, "rgb", None)
                obs_info = getattr(obs, "files", None)
        finally:
            if before is not None:
                self.session.environment.env = before
        payload: Dict[str, Any] = {"files": obs_info}
        if image is not None:
            img = np.asarray(image, dtype=np.float32)
            payload["stats"] = {"shape": list(img.shape), "mean": round(float(img.mean()), 6),
                                "max": round(float(img.max()), 6)}
            if save_png:
                try:
                    from pathlib import Path

                    from PIL import Image

                    d = Path(self.session.session_dir) / "deliverables"
                    d.mkdir(parents=True, exist_ok=True)
                    p = d / f"{str(name).replace('/', '_')}.png"
                    a = np.clip(img, 0, 1)
                    if a.ndim == 3 and a.shape[-1] in (3, 4) and float(a.max()) <= 1.0:
                        a = (a ** (1 / 2.2) * 255).astype(np.uint8) if float(a.mean()) < 0.05 else (a * 255).astype(np.uint8)
                    Image.fromarray(a.astype(np.uint8)).save(p)
                    payload["path"] = str(p)
                except Exception:  # no image writer: the record still carries the stats
                    pass
        rec = self._put(name, payload, "render", board)
        return {"name": name, "kind": "render", "registered": True, "image": payload.get("stats"),
                "path": payload.get("path"), "files": obs_info, "replaced": rec["replaced"]}

    def perception_render(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """The renderer's RGB through the perception engine (no view generator needed)."""
        obs = self.session.perception.render_channel("rgb", object_id=object_id)
        img = None
        try:
            img = obs.maps["rgb"]
        except (AttributeError, KeyError):
            img = getattr(obs, "rgb", None)
        files = {}
        try:
            for k, v in (obs.files or {}).items():
                files[k] = str(v)
        except AttributeError:
            pass
        return {"image": img, "files": files}

    # ------------------------------------------------------------ DL-03
    def build_report(self, object_id: Optional[str] = None, *, diagnosis: Any = None,
                     repairs: Any = None, remaining: Any = None, extra: Optional[Dict[str, Any]] = None,
                     name: str = "report") -> Dict[str, Any]:
        """Assemble a report from what the session recorded, and register it.

        ``diagnosis`` defaults to the last ``diagnose_scene`` result; ``repairs``
        to the mutating operations in the log; ``remaining`` to the diagnosis
        actions the log has not addressed (by action name), or to an explicit
        statement when nothing is left.  ``extra`` adds sections the report
        expects besides the three (``components``, ``materials`` for a grand
        challenge).
        """
        g = self.session.get(object_id)
        if diagnosis is None:
            diagnosis = self.session.__dict__.get("last_diagnosis")
            if diagnosis is None:
                try:
                    diagnosis = self.session.evaluator.diagnose_scene(g.name)
                except Exception:  # diagnosis needs regions: an empty one is still a section
                    diagnosis = {"issues": [], "status": "unknown"}
        if repairs is None:
            repairs = []
            for rec in self.session.actions.records:
                act = getattr(rec, "action", None) or (rec.get("action") if isinstance(rec, dict) else None)
                if act and act not in ("publish_deliverable",) and self._is_repair(act):
                    entry = {"action": act, "target": getattr(rec, "target", None)}
                    try:
                        entry.update({k: v for k, v in rec.describe(full=False).items()
                                      if k in ("action_id", "count", "state_version")})
                    except Exception:
                        pass
                    repairs.append(entry)
        if remaining is None:
            issues = []
            if isinstance(diagnosis, dict):
                issues = diagnosis.get("issues") or diagnosis.get("problems") or []
            names = {str(i.get("issue") or i.get("kind") or i.get("check")) for i in issues if isinstance(i, dict)}
            done = {str(r.get("action")) for r in repairs} if isinstance(repairs, list) else set()
            left = [n for n in sorted(names) if n and not any(n.replace("_", "") in d.replace("_", "") for d in done)]
            remaining = left if left else [{"note": "nothing left open"}]
        report: Dict[str, Any] = {"object": g.name, "diagnosis": diagnosis, "repairs": repairs,
                                  "remaining": remaining}
        if extra:
            report.update({k: v for k, v in extra.items() if v is not None})
        rec = self._put(name, report, "report", self._board(g.name))
        return {"name": name, "report": report, "sections": sorted(report), "registered": True,
                "replaced": rec["replaced"]}

    def _is_repair(self, action: str) -> bool:
        from gsblender.agent_interface.python_sdk import TOOL_SPECS

        spec = TOOL_SPECS.get(action)
        if spec is None:
            return action in ("transform_component", "filter_gaussians", "repair_gaussians", "fill_surface_holes",
                              "repair_surface_orientation")
        return bool(spec.get("mutates"))

    # ------------------------------------------------------------ DL-04
    def deliverable_checklist(self, required: Sequence[Any], object_id: Optional[str] = None) -> Dict[str, Any]:
        """Which of ``required`` names are on the board, and what a structured
        requirement still misses in them."""
        board = self._board(object_id)
        present, missing, problems = [], [], {}
        for item in required:
            if isinstance(item, str):
                name, fields = item, None
            elif isinstance(item, dict) and item.get("name"):
                name, fields = str(item["name"]), item.get("fields") or None
            else:
                continue
            rec = board.items.get(name)
            if rec is None:
                missing.append(name)
                continue
            present.append(name)
            if fields:
                value = rec["payload"]
                if isinstance(value, str):
                    try:
                        value = json.loads(value)
                    except ValueError:
                        value = {}
                gaps = [f for f in fields if not (isinstance(value, dict) and value.get(f))]
                if gaps:
                    problems[name] = gaps
        total = len(present) + len(missing)
        return {"object": None if object_id is None else self.session.get(object_id).name,
                "required": total, "present": present, "missing": missing, "incomplete": problems,
                "completeness": round(len(present) / total, 4) if total else 1.0,
                "deliverables": board.names()}

    # ------------------------------------------------------------ DL-05
    def finish_task(self, deliverables: Optional[Dict[str, Any]] = None, *, required: Optional[Sequence[Any]] = None,
                    report: Optional[Dict[str, Any]] = None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """Write the deliverables of the run in one call and report what is missing.

        ``deliverables`` maps a name to a value; ``required`` (when given) is
        checked after writing; ``report`` is passed to ``build_report`` when
        the caller did not supply a ``report`` deliverable itself.
        """
        board = self._board(object_id)
        written = []
        for name, value in dict(deliverables or {}).items():
            if value is None:
                continue
            self._put(name, value, "data", board)
            written.append(name)
        if report is not None and "report" not in (deliverables or {}):
            self.build_report(object_id, **dict(report))
            written.append("report")
        if required is None:
            from gsblender.agent_interface.python_sdk import TOOL_SPECS

            required = list(TOOL_SPECS["finish_task"].get("default_required") or [])
        check = self.deliverable_checklist(required or [], object_id)
        return {"action": "finish", "written": written, "deliverable_checklist": check,
                "complete": not check["missing"] and not check["incomplete"]}

    # ------------------------------------------------------------ listing
    def list_deliverables(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        board = self._board(object_id)
        out = []
        for name in board.names():
            rec = board.items[name]
            out.append({"name": name, "kind": rec["kind"], "replaced": rec["replaced"],
                        "summary": _summary(rec["payload"])})
        return {"object": self.session.get(object_id).name, "deliverables": out}


def _summary(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {k: (list(v) if isinstance(v, np.ndarray) else (str(type(v).__name__) if not isinstance(
            v, (str, int, float, bool, type(None), list, dict)) else v)) for k, v in list(payload.items())[:8]}
    if isinstance(payload, np.ndarray):
        return {"array": list(payload.shape)}
    return str(payload)[:200]


def _accepts_object(fn) -> bool:
    import inspect

    try:
        return "object_id" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
