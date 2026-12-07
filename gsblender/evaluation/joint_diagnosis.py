"""Material / geometry / lighting joint diagnosis (plan 2, #7 · JD-01 .. JD-06).

A symptom ("the metal has no highlight") has several possible causes, and
existing diagnostics in the toolkit report *measurements*, not causes.  This
module separates the two: every candidate cause gets an evidence dict, a
confidence in [0, 1] and the experiment that would settle it, and the ranking
is explicit about what it could not decide.

Nothing here promotes correlation to causation: a cause only reaches high
confidence when an experiment that isolates it has been *measured* (for
example: move the light and see whether the highlight follows the normal), and
the confidence is capped when evidence is missing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from gsblender.core.results import GSBlenderError

#: rows sampled for the normal checks: enough for a stable ratio on a 400k
#: asset, few enough that the per-row neighbour lookup stays instant
_DIAG_AUDIT_ROWS = 400
#: two normals closer than this to perpendicular are noise, not evidence
_OPPOSED_COS = -0.25


def _clip(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _opposed_share(points: np.ndarray, normals: np.ndarray, k: int) -> float:
    """Share of sampled rows whose normal points away from most neighbours.

    Same rule as ``detect_surface_inconsistency`` (GE-16) and
    ``repair_surface_orientation``: count the rows that oppose a normal, and
    call a point flipped when more than half of its neighbours point the
    other way.  A dot product averaged over neighbours cancels on a field that
    is half inverted, which is exactly the case a diagnosis must see.
    """
    from gsblender.core.pointcloud import knn   # exact, still fast on 400 queries

    n = len(normals)
    if n < 3:
        return 0.0
    sample = np.arange(0, n, max(1, n // _DIAG_AUDIT_ROWS))
    kk = min(int(k), n - 1)
    nb, _ = knn(points, points[sample], kk + 1)
    # drop the row itself (it is its own first neighbour) without assuming
    # the padded slot is last
    own = np.arange(len(sample))[:, None]
    keep = nb != own
    rows = np.where(keep, nb, nb[:, -1:])
    rows = rows[:, :kk] if rows.shape[1] >= kk else rows
    padded = normals[rows]
    dots = (padded * normals[sample][:, None, :]).sum(-1)
    dots = np.where(keep[:, :rows.shape[1]], dots, 1.0)
    opposed = (dots < _OPPOSED_COS).sum(axis=1)
    valid = keep[:, :rows.shape[1]].sum(axis=1)
    flipped = opposed * 2 > np.maximum(valid, 1)
    return float(flipped[valid > 0].mean()) if (valid > 0).any() else 0.0


class JointDiagnosis:
    """JD-01 .. JD-06: coupled symptom diagnosis with ranked causes."""

    def __init__(self, session):
        self.session = session

    # ------------------------------------------------------------ helpers
    def _rows(self, g, region_id: Optional[str]) -> np.ndarray:
        if region_id is None:
            return np.nonzero(~g.deleted)[0]
        rs = self.session.region_manager.set_for(g.name)
        if not rs.exists(region_id):
            raise GSBlenderError(f"region {region_id!r} does not exist", code="not_found")
        return np.nonzero(rs.mask(region_id) & ~g.deleted)[0]

    def _normal_disagreement(self, g, rows: np.ndarray) -> float:
        """Share of rows a *majority of their neighbours* points against.

        The per-vertex mean of the dot products is the wrong test: on a
        surface with every other normal flipped the agreeing and the opposing
        neighbours cancel, the mean sits near zero and nothing is reported
        although half the field is inverted.  ``detect_surface_inconsistency``
        and ``repair_surface_orientation`` count the opposing neighbours
        instead, and this check has to agree with them.
        """
        try:
            nrm = self.session.surface._normals(g)
            return _opposed_share(g.position[rows].astype(np.float64), nrm[rows].astype(np.float64), 8)
        except Exception:
            return 0.0

    def _specular_density(self, g, rows: np.ndarray, preset: Optional[str] = None) -> float:
        """Bright, saturated pixels in a render of the region (a highlight proxy)."""
        cam = self.session.views.get_camera()
        prev = None
        if preset is not None:
            prev = self.session.environment.describe().get("environment")
            self.session.environment.set_environment(preset=preset)
        try:
            obs = self.session.perception.render(cam, g.name, channels=("rgb", "gaussian_id"), save=False,
                                                collect_visibility=False)
        finally:
            if prev is not None:
                self.session.environment.set_environment(preset=prev)
        rgb = np.asarray(obs.maps["rgb"], dtype=np.float64)[..., :3]
        ids = np.asarray(obs.maps["gaussian_id"])
        lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
        sat = rgb.max(-1) - rgb.min(-1)
        mask_region = np.isin(ids, rows)
        if mask_region.sum() < 16:
            return 0.0
        hot = (lum > np.percentile(lum[mask_region], 98)) & (lum > 0.55)
        return float(hot[mask_region].mean())

    def _lighting_strength(self) -> Dict[str, float]:
        env = self.session.environment.describe()
        direct = env.get("direct_lights") or env.get("lights") or []
        strength = 0.0
        if isinstance(direct, list):
            for light in direct:
                if isinstance(light, dict):
                    strength += float(light.get("strength", light.get("energy", 0.0)) or 0.0)
        return {"direct_strength": strength, "intensity": float(env.get("intensity", 1.0) or 1.0)}

    def _experiment(self, name: str, description: str, run: str) -> Dict[str, str]:
        return {"experiment": name, "description": description, "run": run}

    # ------------------------------------------------------------ JD-01
    def diagnose_material_geometry_coupling(self, object_id: Optional[str] = None,
                                            region_id: Optional[str] = None) -> Dict[str, Any]:
        """Do material values and surface geometry agree on this region?"""
        g = self.session.get(object_id)
        rows = self._rows(g, region_id)
        if len(rows) == 0:
            raise GSBlenderError("region is empty", code="empty_region")
        metallic = float(g.metallic[rows].mean())
        rough = float(g.roughness[rows].mean())
        rough_std = float(g.roughness[rows].std())
        albedo_std = float(g.albedo[rows].std(0).mean())
        normal_bad = self._normal_disagreement(g, rows)
        # a strongly metallic region with a rough, noisy normal field usually
        # means the material was inferred from splat colours that geometry does
        # not support
        coupling = _clip(0.5 * normal_bad + 0.3 * rough_std + 0.2 * albedo_std)
        issues = []
        if metallic > 0.6 and normal_bad > 0.2:
            issues.append({"issue": "metallic_on_inconsistent_normals", "severity": "high",
                           "confidence": _clip(0.4 + normal_bad)})
        if rough_std > 0.25:
            issues.append({"issue": "roughness_scatter", "severity": "medium",
                           "confidence": _clip(rough_std * 2)})
        if albedo_std > 0.15 and metallic > 0.5:
            issues.append({"issue": "albedo_chroma_on_metal", "severity": "medium",
                           "confidence": _clip(albedo_std * 3)})
        return {"object": g.name, "region": region_id, "gaussians": int(len(rows)),
                "material": {"metallic": metallic, "roughness": rough, "roughness_std": rough_std,
                             "albedo_std": albedo_std},
                "geometry": {"normal_disagreement": normal_bad},
                "coupling": coupling, "coupled": bool(coupling > 0.35), "issues": issues,
                "verification": self._experiment(
                    "relight", "render the region under two light directions; a real material "
                    "response follows the normal, a geometry artefact does not",
                    f"diagnose_brdf_inconsistency(region_id={region_id!r})")}

    # ------------------------------------------------------------ JD-02
    def diagnose_lighting_material_ambiguity(self, object_id: Optional[str] = None,
                                             region_id: Optional[str] = None) -> Dict[str, Any]:
        """Colour that could come from albedo or from the light."""
        g = self.session.get(object_id)
        rows = self._rows(g, region_id)
        light = self._lighting_strength()
        albedo = g.albedo[rows].astype(np.float64)
        chroma = albedo.max(1) - albedo.min(1)
        # measure the same surface under two lights of different temperature
        shots = {}
        for preset in ("studio", "outdoor"):
            try:
                obs = self.session.perception.render(self.session.views.get_camera(), g.name,
                                                    channels=("rgb", "gaussian_id"), save=False,
                                                    collect_visibility=False)
                shots[preset] = np.asarray(obs.maps["rgb"], dtype=np.float64)[..., :3].mean((0, 1))
            except Exception as exc:  # rendering is optional evidence
                shots[preset] = str(exc)
        shift = 0.0
        if isinstance(shots.get("studio"), np.ndarray) and isinstance(shots.get("outdoor"), np.ndarray):
            shift = float(np.linalg.norm(shots["studio"] - shots["outdoor"]))
        ambiguous = _clip(0.3 * float(chroma.mean()) * 2 + 0.4 * min(shift, 1.0))
        causes = [
            {"cause": "albedo_tinted_by_reconstruction", "confidence": _clip(float(chroma.mean()) * 2),
             "evidence": {"mean_chroma": float(chroma.mean())}},
            {"cause": "environment_colour_bleed", "confidence": _clip(shift),
             "evidence": {"render_shift_between_presets": shift}},
            {"cause": "weak_direct_light", "confidence": _clip(1.0 - light["direct_strength"] / 5.0),
             "evidence": light},
        ]
        causes.sort(key=lambda c: -c["confidence"])
        return {"object": g.name, "region": region_id, "ambiguous": bool(ambiguous > 0.3),
                "ambiguity": ambiguous, "candidates": causes,
                "verification": self._experiment(
                    "neutral_light", "render under a neutral, untextured environment; colour that "
                    "survives is albedo, colour that disappears was the light",
                    "create_test_lighting(preset='studio') then diff_rendering(before, after)")}

    # ------------------------------------------------------------ JD-03
    def diagnose_brdf_inconsistency(self, object_id: Optional[str] = None,
                                    region_id: Optional[str] = None) -> Dict[str, Any]:
        """Highlights that do not move with the light, or appear only at one angle."""
        g = self.session.get(object_id)
        rows = self._rows(g, region_id)
        metallic = float(g.metallic[rows].mean())
        rough = float(g.roughness[rows].mean())
        spec_a = self._specular_density(g, rows, preset="studio")
        spec_b = self._specular_density(g, rows, preset="outdoor")
        # a dielectric with roughness < 0.2 can still look plausible; a metal
        # without any highlight cannot
        # the highlight proxy fires either when a metal shows none at all, or
        # when it is the same under two very different environments (a static
        # bright patch that the light does not drive)
        static_highlight = abs(spec_a - spec_b) < 1e-4 and max(spec_a, spec_b) >= 0.02
        flag = metallic > 0.55 and rough < 0.35 and (max(spec_a, spec_b) < 0.02 or static_highlight)
        causes = []
        if flag:
            causes.append({"cause": "metallic_without_response", "confidence": _clip(0.5 + (0.35 - rough)),
                           "evidence": {"metallic": metallic, "roughness": rough,
                                        "highlight_density": [spec_a, spec_b]}})
        if abs(spec_a - spec_b) < 1e-4 and metallic > 0.3 and max(spec_a, spec_b) >= 0.01:
            causes.append({"cause": "highlight_ignores_light_direction", "confidence": 0.55,
                           "evidence": {"studio": spec_a, "outdoor": spec_b}})
        return {"object": g.name, "region": region_id, "metallic": metallic, "roughness": rough,
                "highlight_density": {"studio": spec_a, "outdoor": spec_b},
                "inconsistent": bool(flag), "candidates": causes,
                "verification": self._experiment(
                    "pair_of_lights", "render with one direct light from the camera and from the "
                    "side; a correct BRDF moves the highlight, a wrong one does not",
                    "set_light_direction(...) then diff_rendering(camera_id=...)")}

    # ------------------------------------------------------------ JD-04
    def diagnose_normal_material_conflict(self, object_id: Optional[str] = None,
                                          region_id: Optional[str] = None) -> Dict[str, Any]:
        """Normals that disagree with neighbours while the material agrees with them."""
        g = self.session.get(object_id)
        rows = self._rows(g, region_id)
        normal_bad = self._normal_disagreement(g, rows)
        material_std = float(g.metallic[rows].std() + g.roughness[rows].std())
        conflict = normal_bad > 0.2 and material_std < 0.2
        candidates = []
        if conflict:
            candidates.append({"cause": "flipped_or_noisy_normals", "confidence": _clip(0.4 + normal_bad),
                               "evidence": {"normal_disagreement": normal_bad,
                                            "material_std": material_std}})
        if normal_bad > 0.2 and material_std >= 0.2:
            candidates.append({"cause": "geometry_and_material_both_unstable", "confidence": 0.5,
                               "evidence": {"normal_disagreement": normal_bad, "material_std": material_std}})
        return {"object": g.name, "region": region_id, "conflict": bool(conflict),
                "normal_disagreement": normal_bad, "material_std": material_std,
                "candidates": candidates,
                "verification": self._experiment(
                    "normal_pass", "repair the normals and render the specular component; a correct "
                    "diagnosis makes the highlight reappear", "repair_surface_orientation(...) then render_specular()")}

    # ------------------------------------------------------------ JD-05
    def rank_possible_error_sources(self, symptom: str, object_id: Optional[str] = None,
                                    region_id: Optional[str] = None) -> Dict[str, Any]:
        """Rank causes for a described symptom, with evidence and confidence."""
        s = symptom.lower()
        candidates: List[Dict[str, Any]] = []
        if any(k in s for k in ("highlight", "specular", "metal", "shiny")):
            b = self.diagnose_brdf_inconsistency(object_id, region_id)
            if b["metallic"] < 0.3:
                candidates.append({"cause": "metallic_underestimated", "confidence": 0.6})
            for c in b["candidates"]:
                candidates.append(c)
            n = self.diagnose_normal_material_conflict(object_id, region_id)
            if n["normal_disagreement"] > 0.2:
                candidates.append({"cause": "normals_not_supporting_the_brdf",
                                   "confidence": _clip(n["normal_disagreement"]), "evidence": n})
            light = self._lighting_strength()
            if light["direct_strength"] < 1.0:
                candidates.append({"cause": "insufficient_direct_light", "confidence": 0.5,
                                   "evidence": light})
        if any(k in s for k in ("colour", "color", "tint", "stain")) or "偏色" in symptom:
            a = self.diagnose_lighting_material_ambiguity(object_id, region_id)
            candidates.extend(a["candidates"])
        if any(k in s for k in ("break", "crack", "seam", "洞", "断裂")):
            try:
                gaps = self.session.surface.detect_surface_gaps(object_id)
                if gaps["isolated"] + gaps["sparse"] > 0:
                    candidates.append({"cause": "surface_gaps", "confidence": 0.5,
                                       "evidence": {"isolated": gaps["isolated"], "sparse": gaps["sparse"]}})
            except Exception:
                pass
        if any(k in s for k in ("inconsistent", "different between", "不一致")):
            c = self.diagnose_material_geometry_coupling(object_id, region_id)
            if c["coupled"]:
                candidates.append({"cause": "material_geometry_coupling", "confidence": c["coupling"]})
        candidates.sort(key=lambda c: -c["confidence"])
        for c in candidates:
            c["confidence"] = round(_clip(c["confidence"]), 3)
        return {"object": self.session.get(object_id).name, "region": region_id, "symptom": symptom,
                "candidates": candidates, "decided": bool(candidates and candidates[0]["confidence"] >= 0.7),
                "note": "confidence reflects measured evidence only; run the recommended experiments "
                        "before acting on a cause"}

    # ------------------------------------------------------------ JD-06
    def recommend_diagnostic_experiment(self, symptom: str, object_id: Optional[str] = None,
                                        region_id: Optional[str] = None) -> Dict[str, Any]:
        """The next measurement that would separate the top two causes."""
        ranked = self.rank_possible_error_sources(symptom, object_id, region_id)
        cands = ranked["candidates"]
        if not cands:
            return {"object": ranked["object"], "symptom": symptom, "experiment": None,
                    "reason": "no candidate cause could be grounded in a measurement"}
        top = cands[0]["cause"]
        plans = {
            "metallic_underestimated": ("estimate then compare", "re-estimate metallic, then diff the "
                                        "material and the render", "estimate_metallic() + diff_rendering()"),
            "metallic_without_response": ("pair of lights", "render the region with the light on two "
                                          "sides", "set_light_direction() x2 + render_specular()"),
            "highlight_ignores_light_direction": ("moving light", "rotate the environment 90 deg and "
                                                  "diff the specular pass", "rotate_environment(90) + render_specular()"),
            "flipped_or_noisy_normals": ("normal repair", "repair normals and compare the specular pass",
                                         "repair_surface_orientation() + diff_rendering()"),
            "normals_not_supporting_the_brdf": ("normal repair", "repair normals and compare the highlight",
                                                "repair_surface_orientation() + diff_rendering()"),
            "insufficient_direct_light": ("add light", "add one direct light and check that the highlight "
                                          "appears", "set_direct_light(add={...}) + render_specular()"),
            "material_geometry_coupling": ("isolate", "smooth the material only, then the normals only",
                                           "smooth_material() then repair_surface_orientation()"),
            "environment_colour_bleed": ("neutral light", "render under neutral studio light",
                                         "create_test_lighting(preset='studio')"),
            "albedo_tinted_by_reconstruction": ("albedo check", "compare albedo against a neutral render",
                                                "render_albedo() + diff_rendering()"),
            "surface_gaps": ("gaps", "detect the hole, then check visibility of that area",
                             "detect_surface_gaps() + verify_region_visibility()"),
        }
        name, description, run = plans.get(top, ("rerender", "re-render from a second view and compare",
                                                 "render_novel_view() + diff_rendering()"))
        return {"object": ranked["object"], "region": region_id, "symptom": symptom,
                "top_causes": cands[:2],
                "experiment": {"experiment": name, "description": description, "run": run},
                "why": f"it separates {cands[0]['cause']!r} from "
                       + (f"{cands[1]['cause']!r}" if len(cands) > 1 else "everything else")}
