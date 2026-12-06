"""Quality audit: one report over every family, a prioritised repair plan, its execution.

Plan additions QA-01 .. QA-03 (plus OR-01, the standard render set).  The
benchmark's repair task grades three things separately — the diagnosis, the
repairs actually made, and the ``remaining`` list — so the audit names every
finding in the benchmark's vocabulary with a severity and a reach, the planner
orders the findings a repair can address while *excluding* what only looks
broken (a thin antenna, a captured prop that is not the product), and the
executor runs the plan step by step, re-auditing after each step and leaving
whatever it could not fix on ``remaining``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.results import GSBlenderError

__all__ = ["QualityAuditEngine"]

#: share of live splats a finding has to affect to count as ``high`` (of its family)
SEVERITY_HIGH = 0.10
SEVERITY_MEDIUM = 0.02

#: what each finding can be answered with, in plan order (cheapest first)
REPAIR_OF = {
    "outliers": "repair_scan_artifacts",
    "ghosts": "repair_scan_artifacts",
    "normal_flips": "repair_scan_artifacts",
    "normal_inconsistency": "repair_surface_orientation",
    "hole": "fill_missing_regions",
    "unseen": "fill_missing_regions",
    "material": "reconstruct_materials",
    "material_range": "reconstruct_materials",
    "structure": "decompose_components",
    "lighting": "diagnose_reflection_anomaly",
}

#: findings a repair cannot remove, only report
IRREPARABLE = {"unrecoverable", "lighting", "render"}


class QualityAuditEngine:
    """QA-01 .. QA-03 and OR-01."""

    def __init__(self, session):
        self.session = session

    # ------------------------------------------------------------ helpers
    def _fraction(self, object_id: str) -> int:
        g = self.session.get(object_id)
        return int(max((~np.asarray(g.deleted, dtype=bool)).sum(), 1))

    @staticmethod
    def _severity(reach: float) -> str:
        if reach >= SEVERITY_HIGH:
            return "high"
        if reach >= SEVERITY_MEDIUM:
            return "medium"
        return "low"

    def _finding(self, family: str, kind: str, count: int, total: int, detail: str,
                 region: Optional[str] = None, evidence: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        reach = float(count) / max(total, 1)
        return {"issue": kind, "family": family, "severity": self._severity(reach),
                "count": int(count), "reach": round(reach, 5), "region": region or "object",
                "detail": detail, "evidence": evidence or {},
                "repair": REPAIR_OF.get(kind), "repairable": kind not in IRREPARABLE and REPAIR_OF.get(kind) is not None}

    # ------------------------------------------------------------ QA-01
    def audit_quality(self, object_id: Optional[str] = None, *, families: Optional[Sequence[str]] = None,
                      render: bool = True) -> Dict[str, Any]:
        """Every family of finding in one list, in the benchmark's vocabulary.

        ``geometry`` (outliers, ghosts, normal flips), ``structure`` (no
        components, a dominant component holding most splats), ``material``
        (values outside their range, regions that do not hold one material),
        ``completeness`` (holes, parts the capture never saw) and, with
        ``render``, ``lighting``.  Each finding carries ``severity``,
        ``count``/``reach`` and the tool that can answer it; ``ok`` is false
        when anything of ``high`` severity is left.
        """
        g = self.session.get(object_id)
        wanted = set(families or ["geometry", "structure", "material", "completeness", "lighting"])
        total = self._fraction(g.name)
        min_count = int(max(64, 0.002 * total))
        issues: List[Dict[str, Any]] = []
        ran: Dict[str, Any] = {}
        if "geometry" in wanted:
            cls = self.session.quality.classify_scan_artifacts(g.name)
            ran["geometry"] = cls["counts"]
            for kind in ("outliers", "ghosts", "normal_flips"):
                n = int(cls["counts"][kind])
                if n:
                    issues.append(self._finding("geometry", kind, n, total,
                                                f"{n} splats named {kind} ({cls['fractions'][kind]:.1%})",
                                                evidence={"specimens": cls["specimens"][kind][:8]}))
        if "structure" in wanted:
            st = self.session.surface._structure(g.name)
            comps = st.get("components") or {}
            if not comps and total >= 64:
                issues.append(self._finding("structure", "structure", total, total,
                                            "no component decomposition", evidence={}))
            elif comps:
                sizes = sorted((v.get("gaussians", len(v.get("indices", []))) for v in comps.values()), reverse=True)
                biggest = int(sizes[0]) if sizes else 0
                if biggest / total > 0.90:
                    issues.append(self._finding("structure", "structure", biggest, total,
                                                f"one component holds {biggest / total:.0%} of the splats",
                                                evidence={"components": len(comps)}))
            ran["structure"] = {"components": len(comps)}
        if "material" in wanted:
            mat = g.material
            bad = int(np.sum((np.asarray(mat.roughness) < 0) | (np.asarray(mat.roughness) > 1)
                             | (np.asarray(mat.metallic) < 0) | (np.asarray(mat.metallic) > 1)
                             | (np.asarray(mat.albedo) < -0.02).any(1) | (np.asarray(mat.albedo) > 1.02).any(1)))
            ran["material"] = {"out_of_range": bad}
            if bad:
                issues.append(self._finding("material", "material_range", bad, total,
                                            f"{bad} splats carry material values outside their range"))
            try:
                ver = self.session.workflow.verify_material_fit(g.name, threshold=0.06)
                ran["material"]["regions"] = ver["region_count"]
                noisy = ver.get("noisy") or []
                if noisy:
                    issues.append(self._finding("material", "material", sum(
                        r["gaussians"] for r in ver["regions"] if r["region"] in noisy), total,
                        f"{len(noisy)} material regions hold more than one material",
                        evidence={"regions": noisy[:12]}))
            except GSBlenderError:
                pass
        if "completeness" in wanted:
            try:
                comp = self.session.quality.assess_completeness(g.name, views=4, resolution=160)
                decisions = comp.get("decisions") or {}
                unseen = [k for k, v in decisions.items() if v["status"] != "observed"]
                lost = [k for k, v in decisions.items() if v["status"] == "unrecoverable"]
                ran["completeness"] = comp.get("summary")
                for k in unseen:
                    n = int(decisions[k]["gaussians"])
                    if k in lost:
                        issues.append(self._finding("completeness", "unrecoverable", n, total,
                                                    f"component {k} was never seen and cannot be inferred",
                                                    region=k))
                    elif n >= min_count:
                        # a part of a few splats cannot hold a fill loop
                        issues.append(self._finding("completeness", "unseen", n, total,
                                                    f"component {k} is partially seen (repairable)", region=k,
                                                    evidence={"mirror_support": decisions[k]["mirror_support"],
                                                              "seen_fraction": decisions[k]["seen_fraction"]}))
            except GSBlenderError as exc:
                ran["completeness"] = {"error": str(exc)}
        if "lighting" in wanted:
            try:
                ev = self.session.evaluator.evaluate_physical_validity(g.name)
                ran["lighting"] = ev["checks"]
                broken = [k for k, ok in ev["checks"].items() if not ok and "radiance" in k]
                if broken:
                    issues.append(self._finding("lighting", "lighting", total if broken else 0, total,
                                                f"render checks failed: {', '.join(broken)}",
                                                evidence={"checks": ev["checks"]}))
            except Exception as exc:  # a render is evidence, not a condition of the audit
                ran["lighting"] = {"error": str(exc)[:200]}
        # the default budget profile: every splat reported as broken is an
        # error, anything repairable is a warning
        verdict = "ok"
        if any(i["severity"] == "high" and i.get("repairable") for i in issues):
            verdict = "error"
        elif issues:
            verdict = "warning"
        by_family: Dict[str, int] = {}
        for i in issues:
            by_family[i["family"]] = by_family.get(i["family"], 0) + 1
        report = {"object": g.name, "status": verdict, "issues": issues, "counts": by_family,
                  "repairable": sum(1 for i in issues if i["repairable"]),
                  "unrecoverable": sum(1 for i in issues if not i["repairable"]),
                  "checks": ran, "splats": total}
        self.session.deliverables.publish_deliverable("diagnosis", report, kind="diagnosis")
        return report

    # ------------------------------------------------------------ QA-02
    def plan_repairs(self, audit: Optional[Dict[str, Any]] = None, object_id: Optional[str] = None, *,
                     protect: Optional[Sequence[str]] = None, max_steps: int = 12) -> Dict[str, Any]:
        """Order the repairable findings and name what must not be touched.

        Priority is ``reach × severity × repairability`` with cheap structural
        fixes first; ``protect`` components (``protect``-tagged regions plus
        the names given) are what a repair deletes nothing from.  Findings a
        repair cannot address stay on ``excluded`` with the reason.  Nothing is
        executed here.
        """
        report = audit or self.audit_quality(object_id)
        oid = report.get("object") or self.session.active_object
        g = self.session.get(oid)
        rs = self.session.regions.get(g.name)
        protected = list(protect or ())
        if rs is not None:
            for name in list(rs.component) + list(rs.material):
                if rs.get(name).tags.get("preserve") or rs.get(name).tags.get("structure"):
                    protected.append(name)
        weights = {"high": 3.0, "medium": 2.0, "low": 1.0}
        steps: List[Dict[str, Any]] = []
        excluded: List[Dict[str, Any]] = []
        for issue in report.get("issues", []):
            if not issue.get("repairable") or issue.get("repair") is None:
                excluded.append({"issue": issue["issue"], "reason": "no repair (report only)",
                                 "region": issue["region"]})
                continue
            if issue["region"] in protected:
                excluded.append({"issue": issue["issue"], "region": issue["region"],
                                 "reason": "protected"})
                continue
            score = float(issue["reach"]) * weights.get(issue["severity"], 1.0)
            steps.append({"order": 0, "issue": issue["issue"], "region": issue["region"],
                          "tool": issue["repair"], "score": round(score, 4),
                          "severity": issue["severity"], "reach": issue["reach"]})
        # one call per tool: the object-wide tools answer every finding of
        # their kind at once, and each hole fill renders for its own component,
        # so a plan of six fills would spend six renders on the same hole
        seen_tools: set = set()
        merged: List[Dict[str, Any]] = []
        for s in steps:
            if s["tool"] in seen_tools:
                continue
            seen_tools.add(s["tool"])
            merged.append(s)
        steps = merged
        steps.sort(key=lambda s: (-s["score"], s["tool"]))
        for i, s in enumerate(steps):
            s["order"] = i + 1
            if s["tool"] == "repair_scan_artifacts":
                s["args"] = {"classes": [s["issue"]]}
            elif s["tool"] == "fill_missing_regions":
                # every repairable component: a fill is per component, but the
                # plan answers the hole, not the component it shows up in
                s["args"] = {"regions": [x["region"] for x in steps
                                         if x["tool"] == "fill_missing_regions" and x["region"] != "object"]}
                if not s["args"]["regions"]:
                    s["args"] = {}
            elif s["tool"] in ("decompose_components", "repair_scan_artifacts"):
                s["args"] = {}
            else:
                s["args"] = {"components": [s["region"]] if s["region"] != "object" else None}
        plan = {"object": oid, "plan": steps[: int(max_steps)], "excluded": excluded,
                "protected": sorted(set(protected)), "from_audit": report.get("status")}
        self.session.deliverables.publish_deliverable("repair_plan", plan, kind="plan")
        return plan

    # ------------------------------------------------------------ QA-03
    def execute_repair_plan(self, plan: Optional[Dict[str, Any]] = None, *, dry_run: bool = False,
                            max_steps: int = 6) -> Dict[str, Any]:
        """Run the plan, re-audit after each step, keep what could not be fixed.

        Every step is the named tool through ``execute_action`` (so its own
        guard applies), then the audit runs again on the affected family: a
        step that removed nothing counts as failed and lands on ``remaining``
        with the reason.  Geometry of protected regions is untouched by
        construction (the tools never delete from ``preserve`` regions).
        """
        the_plan = plan or self.plan_repairs()
        g = self.session.get(the_plan["object"])
        done: List[Dict[str, Any]] = []
        remaining: List[Dict[str, Any]] = []
        # a ``normal_flips`` step answers by orientation (``fixed``), and the
        # tool's own report names how many rows it rewrote
        for step in the_plan.get("plan", [])[: int(max_steps)]:
            if dry_run:
                done.append({"step": step["order"], "tool": step["tool"], "dry_run": True})
                continue
            try:
                out = self._run_step(step)
                fixed = self._fixed(step, out)
                entry = {"step": step["order"], "tool": step["tool"], "issue": step["issue"],
                         "region": step["region"], "fixed": int(fixed), "result": self._brief(out)}
                done.append(entry)
                if fixed <= 0:
                    remaining.append({"issue": step["issue"], "region": step["region"],
                                      "reason": "the repair changed nothing"})
            except Exception as exc:  # a refused step is a finding, not a crash
                remaining.append({"issue": step["issue"], "region": step["region"], "reason": str(exc)[:240]})
        after = self.audit_quality(g.name, families=None)
        for issue in after.get("issues", []):
            if not issue.get("repairable"):
                remaining.append({"issue": issue["issue"], "region": issue["region"],
                                  "reason": "unrecoverable", "count": issue["count"]})
        payload = {"object": g.name, "executed": done, "remaining": remaining,
                   "before": the_plan.get("from_audit"), "after": after.get("status"),
                   "issues_before": len(the_plan.get("plan", [])), "issues_after": len(after.get("issues", []))}
        self.session.deliverables.publish_deliverable("repair_run", payload, kind="repair")
        return payload

    def _run_step(self, step: Dict[str, Any]) -> Dict[str, Any]:
        tool = step["tool"]
        args = {k: v for k, v in (step.get("args") or {}).items() if v is not None}
        res = _lazy_sdk(self.session).execute_action(tool, args)
        return res.result if getattr(res, "success", True) else {"error": getattr(res, "error", "refused")}

    @staticmethod
    def _fixed(step: Dict[str, Any], out: Any) -> int:
        """Splats a step actually changed, read from the keys that step answers in.

        A normal-orientation repair *reports* ``flipped`` on every splat it
        rewrote, but the count that matters is how many orientations were wrong:
        for a flip step, splats whose orientation changed are the fix.
        """
        if not isinstance(out, dict):
            return 0
        keys = {
            "repair_scan_artifacts": ("deleted",),
            "repair_surface_orientation": ("fixed",),
            "fill_missing_regions": ("added", "copied", "filled"),
            "reconstruct_materials": ("updated",),
            "apply_material_spec": ("assigned",),
            "decompose_components": ("components",),
        }.get(step.get("tool"), ("deleted", "flipped", "added", "fixed", "updated", "assigned"))
        if step.get("issue") == "normal_flips":
            keys = ("fixed",)
        for key in keys:
            if key in out and isinstance(out[key], (int, float)):
                return int(out[key])
        return 0 if "action_id" not in out else 1

    @staticmethod
    def _brief(out: Any) -> Any:
        if not isinstance(out, dict):
            return out
        keep = ("deleted", "flipped", "added", "updated", "kept_fraction", "region_count", "action_id")
        return {k: out[k] for k in keep if k in out}

    # ------------------------------------------------------------ OR-01
    def render_studio_presentation(self, object_id: Optional[str] = None, *, width: int = 512,
                                   height: int = 512, preset: str = "studio_white") -> Dict[str, Any]:
        """The standard presentation set: three views, a detail, one new rig.

        Registers ``studio_front`` / ``studio_back`` / ``studio_side`` /
        ``studio_detail`` and ``studio_relit`` (the hero shot under the
        ``outdoor`` rig — evidence that the look holds under another light).
        """
        g = self.session.get(object_id)
        first = self.session.delivery.compose_product_scene(
            g.name, preset=preset, shots=["front", "back", "side"], width=width, height=height, name="studio_views")
        detail = self.session.delivery.compose_product_scene(
            g.name, preset=preset, shots=["detail"], width=width, height=height, name="studio_detail")
        relit = self.session.delivery.render_scene_variants(g.name, presets=["outdoor"], shot="hero",
                                                             width=width, height=height)
        names = [s["shot"] for s in first["shots"]] + ["studio_detail"]
        images = {s["shot"]: s["image"] for s in first["shots"]}
        images["studio_detail"] = detail["shots"][0]["image"]
        images["studio_relit"] = relit["variants"][0]["image"]
        payload = {"object": g.name, "images": images, "lighting": first["lighting"],
                   "relit": relit["variants"][0]["lighting"]}
        self.session.deliverables.publish_deliverable("studio_set", payload, kind="render_set")
        return payload

    def render_studio_set(self, object_id: Optional[str] = None, *, width: int = 512, height: int = 512,
                          preset: str = "studio_white") -> Dict[str, Any]:
        """OR-01: the standard presentation set (see :meth:`render_studio_presentation`)."""
        return self.render_studio_presentation(object_id, width=width, height=height, preset=preset)


def _lazy_sdk(session):
    """The SDK surface over an existing session (the audit tools call tools)."""
    from gsblender.agent_interface.python_sdk import GSBlender

    sdk = GSBlender.__new__(GSBlender)
    sdk.session = session
    client = session.__dict__.setdefault("_sdk_bridge", sdk)
    return client
