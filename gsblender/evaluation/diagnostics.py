"""Quality evaluation and diagnostics (EV-01 ... EV-22).

Three metric families are kept strictly apart, as the plan requires:

===============  ============================================  ==================
family           what it measures                              needs
===============  ============================================  ==================
appearance       fit between two images                        reference image
material         numeric accuracy of albedo/rough/metal        material GT
physical         plausibility / consistency under relighting   constraints
===============  ============================================  ==================

``evaluate_material_plausibility`` never claims to be a material-accuracy
measure; it reports an explicitly labelled *plausibility* score.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.results import pack_array

from gsblender.core.results import GSBlenderError, to_jsonable
from gsblender.perception.image_io import ImageIO
from gsblender.perception.render_aov import PerceptionRenderer

LUMA = np.array([0.2126, 0.7152, 0.0722])


_IMAGE_SUFFIXES = (".npy", ".exr", ".png", ".jpg", ".jpeg")


def _load_image(img):
    """Accept an array or the path of a saved render (an EXR/PNG/NPY file).

    The render tools return the path of what they saved; a metric that only
    took arrays rejected its own output with a float-conversion error.
    """
    if isinstance(img, (str, Path)):
        p = Path(img)
        if not p.exists():
            raise GSBlenderError(f"image file {str(p)!r} not found", code="not_found")
        if p.suffix.lower() not in _IMAGE_SUFFIXES:
            raise GSBlenderError(f"unsupported image format {p.suffix!r}; use .npy/.exr/.png",
                                 code="bad_argument")
        return ImageIO.load(p)
    return np.asarray(img)


def _rgb(img) -> np.ndarray:
    a = np.asarray(_load_image(img), dtype=np.float64)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    return a[..., :3]


# ------------------------------------------------------------- image metrics
def calculate_psnr(a, b, data_range: Optional[float] = None) -> float:
    a, b = _rgb(a), _rgb(b)
    if a.shape != b.shape:
        raise GSBlenderError(f"shape mismatch {a.shape} vs {b.shape}", code="shape")
    dr = data_range if data_range is not None else 1.0
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10 * math.log10(dr * dr / mse))


def calculate_ssim(a, b, data_range: Optional[float] = None) -> float:
    a, b = _rgb(a), _rgb(b)
    dr = data_range if data_range is not None else 1.0
    try:
        from skimage.metrics import structural_similarity as ssim  # type: ignore

        return float(ssim(a, b, data_range=dr, channel_axis=2))
    except ImportError:
        pass
    # gaussian window SSIM (11x11, sigma 1.5), computed per channel
    from gsblender.core.mathutils import box_filter

    win = 7
    c1, c2 = (0.01 * dr) ** 2, (0.03 * dr) ** 2
    vals = []
    for c in range(3):
        x, y = a[..., c], b[..., c]
        mx, my = box_filter(x, win // 2), box_filter(y, win // 2)
        sxx = box_filter(x * x, win // 2) - mx * mx
        syy = box_filter(y * y, win // 2) - my * my
        sxy = box_filter(x * y, win // 2) - mx * my
        s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
        vals.append(float(s.mean()))
    return float(np.mean(vals))


def calculate_lpips(a, b, net: str = "alex", device: str = "cpu") -> float:
    try:
        import torch  # type: ignore
        import lpips  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise GSBlenderError("LPIPS requires `torch` and `lpips` (optional extra)", code="no_lpips") from exc
    model = lpips.LPIPS(net=net).to(device).eval()
    def prep(x):
        x = np.clip(_rgb(x), 0, 1) * 2 - 1
        return torch.from_numpy(x.transpose(2, 0, 1)[None]).float().to(device)
    with torch.no_grad():
        return float(model(prep(a), prep(b)).item())


def calculate_image_error(a, b) -> Dict[str, Any]:
    """EV-04: per-pixel error map + summaries."""
    a, b = _rgb(a), _rgb(b)
    err = np.abs(a - b)
    return {
        "map": err.mean(axis=2),
        "mae": float(err.mean()),
        "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
        "max": float(err.max()),
        "psnr": calculate_psnr(a, b),
    }


def detect_render_artifacts(img, alpha: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """EV-06: fireflies, NaNs, black holes inside the silhouette, holes in alpha."""
    rgb = _rgb(img)
    lum = rgb @ LUMA
    out = {
        "nan_pixels": int((~np.isfinite(rgb)).any(axis=2).sum()),
        "firefly_pixels": int((lum > 20.0).sum()),
        "negative_pixels": int((rgb < -1e-4).any(axis=2).sum()),
        "clipped_pixels": int((rgb > 0.999).all(axis=2).sum()),
    }
    if alpha is not None:
        mask = alpha > 0.5
        hole = mask & (lum < 1e-4)
        out["black_holes"] = int(hole.sum())
        out["alpha_holes"] = int((np.abs(alpha - 0.5) < 0.02).sum())
        out["coverage"] = float(mask.mean())
    out["issues"] = [k for k, v in out.items() if k != "coverage" and isinstance(v, (int, float)) and v > 0]
    return out


# ------------------------------------------------------------------ evaluator
class Evaluator:
    def __init__(self, session):
        self.session = session
        self.perception = PerceptionRenderer(session)

    # ------------------------------------------------------- EV-01 .. EV-06
    def calculate_psnr(self, image_a, image_b, data_range: Optional[float] = None) -> Dict[str, Any]:
        """EV-01."""
        return {"psnr": calculate_psnr(image_a, image_b, data_range)}

    def calculate_ssim(self, image_a, image_b, data_range: Optional[float] = None) -> Dict[str, Any]:
        """EV-02."""
        return {"ssim": calculate_ssim(image_a, image_b, data_range)}

    def calculate_lpips(self, image_a, image_b, net: str = "alex") -> Dict[str, Any]:
        """EV-03."""
        return {"lpips": calculate_lpips(image_a, image_b, net=net), "net": net}

    def calculate_image_error(self, image_a, image_b, save_map: bool = True) -> Dict[str, Any]:
        """EV-04."""
        e = calculate_image_error(image_a, image_b)
        out = {k: v for k, v in e.items() if k != "map"}
        if save_map:
            from gsblender.perception.image_io import normalize_colormap

            p = self.session.artifact_dir("evaluation") / "error_map.png"
            ImageIO.save(p, normalize_colormap(e["map"]))
            out["error_map"] = str(p)
        return out

    def compare_renderings(self, camera_id: Optional[str] = None, image_a=None, image_b=None,
                           object_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-05: compare two renders (previous view render vs a new one, or two files)."""
        if image_a is None or image_b is None:
            obs = self.perception.render(self.session.views.get_camera(camera_id), object_id,
                                         channels=["rgb", "alpha"], save=False, collect_visibility=False)
            image_b = obs.maps["rgb"]
            prev = getattr(self, "_last_render", None)
            image_a = obs.maps["rgb"] if prev is None else prev
            self._last_render = obs.maps["rgb"]
        return {
            "psnr": calculate_psnr(image_a, image_b),
            "ssim": calculate_ssim(image_a, image_b),
            "mae": float(np.abs(_rgb(image_a) - _rgb(image_b)).mean()),
        }

    def detect_render_artifacts(self, image=None, camera_id: Optional[str] = None,
                                object_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-06."""
        if image is None:
            obs = self.perception.render(self.session.views.get_camera(camera_id), object_id,
                                         channels=["rgb", "alpha"], save=False, collect_visibility=False)
            return detect_render_artifacts(obs.maps["rgb"], obs.maps["alpha"])
        img = _load_image(image)
        alpha = None
        if isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] == 4:
            # a saved RGBA render carries its own silhouette
            img, alpha = img[..., :3], img[..., 3]
        return detect_render_artifacts(img, alpha)

    # ------------------------------------------------------- EV-07 .. EV-14
    def _ground_truth(self, field: str) -> Optional[np.ndarray]:
        for g in self.session.objects.values():
            gt = g.metadata.get("material_ground_truth")
            if gt and field in gt:
                return np.asarray(gt[field])
        return None

    def evaluate_albedo(self, region_id: Optional[str] = None, object_id: Optional[str] = None,
                        ground_truth=None) -> Dict[str, Any]:
        """EV-07: albedo accuracy (needs GT) or internal consistency (no GT)."""
        g, idx = self._resolve(object_id, region_id)
        a = g.albedo[idx]
        gt = ground_truth if ground_truth is not None else self._ground_truth("albedo")
        if gt is not None:
            gt = np.asarray(gt, float)
            err = np.abs(a - gt)
            return {"family": "material_accuracy", "has_ground_truth": True,
                    "mae": float(err.mean()), "rmse": float(np.sqrt((err ** 2).mean())),
                    "max": float(err.max())}
        lum = a @ LUMA
        return {
            "family": "appearance_consistency",
            "has_ground_truth": False,
            "warning": "no albedo ground truth: reporting consistency statistics only",
            "mean": float(lum.mean()), "std": float(lum.std()),
            "chroma": float((a.max(1) - a.min(1)).mean()),
        }

    def evaluate_roughness(self, region_id=None, object_id=None, ground_truth=None) -> Dict[str, Any]:
        """EV-08."""
        g, idx = self._resolve(object_id, region_id)
        r = g.roughness[idx]
        gt = ground_truth if ground_truth is not None else self._ground_truth("roughness")
        if gt is not None:
            gt = np.asarray(gt, float)
            return {"family": "material_accuracy", "has_ground_truth": True,
                    "mae": float(np.abs(r - gt).mean()), "rmse": float(np.sqrt(((r - gt) ** 2).mean()))}
        return {"family": "appearance_consistency", "has_ground_truth": False,
                "warning": "no roughness ground truth: reporting distribution only",
                "mean": float(r.mean()), "std": float(r.std()),
                "low_roughness_ratio": float((r < 0.2).mean()), "high_roughness_ratio": float((r > 0.7).mean())}

    def evaluate_metallic(self, region_id=None, object_id=None, ground_truth=None) -> Dict[str, Any]:
        """EV-09."""
        g, idx = self._resolve(object_id, region_id)
        m = g.metallic[idx]
        gt = ground_truth if ground_truth is not None else self._ground_truth("metallic")
        if gt is not None:
            gt = np.asarray(gt, float)
            return {"family": "material_accuracy", "has_ground_truth": True,
                    "mae": float(np.abs(m - gt).mean()), "rmse": float(np.sqrt(((m - gt) ** 2).mean()))}
        return {"family": "appearance_consistency", "has_ground_truth": False,
                "warning": "no metallic ground truth: reporting distribution only",
                "mean": float(m.mean()), "metallic_ratio": float((m > 0.5).mean())}

    def evaluate_material_consistency(self, region_id: Optional[str] = None, object_id: Optional[str] = None,
                                      field: str = "roughness", sample_stride: Optional[int] = None,
                                      full: bool = False) -> Dict[str, Any]:
        """EV-10: parameter smoothness across the object surface (no GT needed).

        ``sample_stride`` defaults to 5 (~20% of the gaussians), which keeps a
        call cheap on a 262k-point asset; ``sampled``/``n_points`` in the result
        say whether the number came from a strided estimate or the whole region.
        Pass ``full=True`` (or ``sample_stride=1``) when the value matters.
        """
        g = self.session.get(object_id)
        from gsblender.core.pointcloud import build_graph

        idx = self._resolve(g.name, region_id)[1]
        if len(idx) < 2:
            return {"consistency": 1.0, "edges": 0}
        t0 = time.perf_counter()
        n_total = int(len(idx))
        stride = 1 if full else int(sample_stride if sample_stride is not None else 5)
        sampled = stride > 1 and n_total > stride
        if sampled:
            # an even stride, not a random sample: neighbouring points stay
            # neighbours often enough that the gradient is not pure noise
            idx = idx[::stride]
        e = build_graph(g.position[idx], g.ensure_normal()[idx], k=6, max_angle_deg=80)
        v = np.asarray(getattr(g, field), dtype=np.float64)[idx]
        diffs = np.abs(v[e.src] - v[e.dst]) if len(e) else np.zeros(0)
        # normal consistency (cross-view): mean normal length in a region
        nrm = g.ensure_normal()[idx]
        return {
            "family": "physical_consistency",
            "field": field,
            "edges": int(len(e)),
            "mean_gradient": float(diffs.mean()) if len(diffs) else 0.0,
            "p90_gradient": float(np.percentile(diffs, 90)) if len(diffs) else 0.0,
            "normal_coherence": float(np.linalg.norm(nrm.mean(0))),
            "sampled": bool(sampled),
            "sample_stride": int(stride),
            "n_points": int(len(idx)),
            "n_points_total": n_total,
            "timings_ms": {"total": round((time.perf_counter() - t0) * 1000.0, 1)},
        }

    def evaluate_material_boundary(self, region_id: str, other_region_id: Optional[str] = None,
                                   object_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-11: sharpness / leakage of the material boundary between two regions."""
        g = self.session.get(object_id)
        rs = self.session.regions.get(g.name)
        if rs is None:
            raise GSBlenderError("no regions", code="no_regions")
        a = rs.mask(region_id)
        b = rs.mask(other_region_id) if other_region_id else ~a
        from gsblender.core.selection_util import boundary_band
        from gsblender.core.pointcloud import knn

        band = boundary_band(g, a)
        idx = np.nonzero(band)[0]
        if len(idx) == 0:
            return {"family": "physical_consistency", "boundary_gaussians": 0}
        nb, _ = knn(g.position, g.position[idx], 4)
        neighbour_iff = np.zeros(len(idx))
        for k in range(len(idx)):
            v = nb[k][nb[k] >= 0]
            neighbour_iff[k] = np.mean(b[v]) if len(v) else 0.0
        albedo = g.albedo[idx]
        return {
            "family": "physical_consistency",
            "boundary_gaussians": int(len(idx)),
            "crossing_ratio": float(neighbour_iff.mean()),
            "albedo_std_at_boundary": float(albedo.std(0).mean()),
            "roughness_std_at_boundary": float(g.roughness[idx].std()),
            "mixed_ratio": float(((neighbour_iff > 0.1) & (neighbour_iff < 0.9)).mean()),
        }

    def evaluate_material_plausibility(self, region_id: Optional[str] = None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-12: plausibility score (NOT a material-accuracy measure)."""
        g, idx = self._resolve(object_id, region_id)
        a = g.albedo[idx]
        r = g.roughness[idx]
        m = g.metallic[idx]
        if len(idx) == 0:
            return {"family": "physical_plausibility", "score": 0.0}
        lum = a @ LUMA
        # physical ranges
        in_range = ((a >= 0) & (a <= 1)).all() and ((r >= 0) & (r <= 1)).all() and ((m >= 0) & (m <= 1)).all()
        # metal with high roughness should be darker (no perfectly shiny rough metal)
        shiny_metal = float(((m > 0.9) & (r < 0.08) & (lum < 0.05)).mean())
        dark_metal = float(((m > 0.8) & (lum < 0.02)).mean())
        score = 1.0 - min(1.0, 0.5 * shiny_metal + 0.5 * dark_metal)
        return {
            "family": "physical_plausibility",
            "label": "plausibility (heuristic), not material accuracy",
            "has_ground_truth": False,
            "in_valid_range": bool(in_range),
            "unphysical_shiny_metal_ratio": shiny_metal,
            "unphysical_dark_metal_ratio": dark_metal,
            "score": float(score if in_range else 0.0),
        }

    def evaluate_region_quality(self, region_id: str, object_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-13: combined region-level report."""
        g, idx = self._resolve(object_id, region_id)
        return {
            "region": region_id,
            "count": int(len(idx)),
            "appearance": self.evaluate_albedo(region_id, g.name),
            "roughness": self.evaluate_roughness(region_id, g.name),
            "metallic": self.evaluate_metallic(region_id, g.name),
            "consistency": self.evaluate_material_consistency(region_id, g.name),
            "plausibility": self.evaluate_material_plausibility(region_id, g.name),
            "uncertainty": self.evaluate_material_uncertainty(region_id, g.name),
        }

    def evaluate_material_uncertainty(self, region_id=None, object_id=None) -> Dict[str, Any]:
        """EV-14: uncertainty of the current material estimate."""
        g, idx = self._resolve(object_id, region_id)
        conf = g.metadata.get("material_confidence")
        if conf is None:
            return {"family": "physical_consistency", "available": False,
                    "message": "run reconstruct_material / estimate_material_confidence first"}
        c = np.asarray(conf)[idx]
        return {"family": "physical_consistency", "available": True,
                "mean_confidence": float(c.mean()) if len(c) else 0.0,
                "uncertainty": float(1.0 - (c.mean() if len(c) else 0.0)),
                "low_confidence_ratio": float((c < 0.5).mean()) if len(c) else 0.0}

    # ------------------------------------------------------- EV-15 .. EV-22
    def evaluate_novel_lighting(self, reference=None, camera_id: Optional[str] = None,
                                preset: str = "outdoor", object_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-15: relighting evaluation against a reference under the same light."""
        from gsblender.renderer.environment import make_environment
        from gsblender.renderer.pipeline import render_physical

        obj = object_id or self.session.active_object
        cam = self.session.views.get_camera(camera_id)
        prev = self.session.environment.env
        try:
            self.session.environment.env = make_environment(preset, resolution=48)
            obs = render_physical(self.session, cam, obj, channels=["rgb", "alpha"], save=False)
        finally:
            self.session.environment.env = prev
        out = {"object": obj, "lighting": preset, "coverage": float(obs.maps["alpha"].mean())}
        if reference is not None:
            ref = _rgb(reference)
            ours = obs.maps["rgb"]
            if ref.shape != ours.shape:
                out["warning"] = f"reference shape {ref.shape} != render shape {ours.shape}; resized by cropping/padding skipped"
            else:
                out["psnr"] = calculate_psnr(np.clip(ours, 0, 1) ** (1 / 2.2), ref)
                out["ssim"] = calculate_ssim(np.clip(ours, 0, 1) ** (1 / 2.2), ref)
        else:
            out["alpha"] = pack_array(np.clip(obs.maps["alpha"], 0, 1))
            out["family"] = "physical_consistency"
            out["message"] = "no reference image under this lighting; report is internal only"
        return out

    def evaluate_novel_view(self, camera_id: Optional[str] = None, reference=None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-16."""
        obs = self.perception.render(self.session.views.get_camera(camera_id), object_id,
                                     channels=["rgb", "alpha"], save=False, collect_visibility=False)
        if reference is None:
            return {"family": "appearance_consistency", "coverage": float(obs.maps["alpha"].mean()),
                    "message": "no reference image; pass reference= to score novel-view accuracy"}
        ours = np.clip(obs.maps["rgb"], 0, 1) ** (1 / 2.2)
        ref = _rgb(reference)
        return {"family": "appearance_accuracy", "psnr": calculate_psnr(ours, ref),
                "ssim": calculate_ssim(ours, ref), "mae": float(np.abs(ours - ref).mean())}

    def evaluate_specular_response(self, object_id: Optional[str] = None, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-17: is specular response present and consistent with roughness?"""
        from gsblender.renderer.pipeline import IRGSAdapter, render_physical

        obj = object_id or self.session.active_object
        cam = self.session.views.get_camera(camera_id)
        spec = render_physical(self.session, cam, obj, channels=["specular"], mode="specular", save=False)
        g = self.session.get(obj)
        spec_lum = spec.maps["rgb_specular"] @ LUMA
        target = IRGSAdapter(self.session)
        target.trace_gaussian_rays(cam, obj)
        our_response = target.reflection
        corr = 0.0
        if our_response is not None:
            ours = np.clip(our_response[..., 0], 0, 1).ravel()
            ours = ours[: spec_lum.size]
            if np.std(ours) > 1e-9 and np.std(spec_lum.ravel()) > 1e-9:
                corr = float(np.corrcoef(ours, spec_lum.ravel()[: ours.size])[0, 1])
        return {
            "family": "physical_consistency",
            "mean_specular": float(spec_lum.mean()),
            "specular_energy_ratio": float(spec_lum.sum() / max(spec_lum.sum(), 1e-9)),
            "reflection_correlation": corr,
            "mean_roughness": float(g.roughness.mean()),
            "mean_metallic": float(g.metallic.mean()),
        }

    def evaluate_diffuse_response(self, object_id: Optional[str] = None, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-18."""
        from gsblender.renderer.pipeline import render_physical

        obj = object_id or self.session.active_object
        cam = self.session.views.get_camera(camera_id)
        obs = render_physical(self.session, cam, obj, channels=["diffuse"], mode="diffuse", save=False)
        diff = obs.maps["rgb_diffuse"] @ LUMA
        g = self.session.get(obj)
        return {"family": "physical_consistency", "mean_diffuse": float(diff.mean()),
                "nonzero_ratio": float((diff > 1e-4).mean()), "mean_albedo": g.albedo.mean(0).tolist()}

    def evaluate_shadow_consistency(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-19: are the parts facing away from the lights consistently darker?"""
        g = self.session.get(object_id)
        from gsblender.renderer.pipeline import build_gbuffer, render_physical

        cam = self.session.views.get_camera(None)
        obs = render_physical(self.session, cam, g.name, channels=["rgb"], save=False)
        gb = build_gbuffer(self.session, cam, g.name)
        light = self.session.environment.env.direct_lights
        lum = obs.maps["rgb"] @ LUMA
        if not light or not gb["mask"].any():
            return {"family": "physical_consistency", "available": False}
        ld = -np.asarray(light[0].direction, float)
        nrm = gb["normal"][gb["mask"]]
        facing = nrm @ ld
        l = lum[gb["mask"]]
        lit = l[facing > 0.3]
        shaded = l[facing < -0.1]
        ratio = float(shaded.mean() / max(lit.mean(), 1e-9)) if len(shaded) and len(lit) else None
        return {"family": "physical_consistency", "lit_mean": float(lit.mean()) if len(lit) else None,
                "shaded_mean": float(shaded.mean()) if len(shaded) else None,
                "shade_ratio": ratio, "consistent": bool(ratio is not None and ratio < 1.0)}

    def evaluate_indirect_light(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-20."""
        from gsblender.renderer.pipeline import render_physical

        obj = object_id or self.session.active_object
        cam = self.session.views.get_camera(None)
        obs = render_physical(self.session, cam, obj, channels=["indirect"], mode="indirect", save=False)
        ind = obs.maps["rgb_indirect"] @ LUMA
        return {"family": "physical_consistency", "mean_indirect": float(ind.mean()),
                "environment": self.session.environment.env.name}

    def evaluate_physical_validity(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """EV-21: range checks and energy sanity of the material + render."""
        g = self.session.get(object_id)
        obs = self.perception.render(self.session.views.get_camera(None), g.name,
                                     channels=["rgb", "alpha"], save=False, collect_visibility=False)
        a = g.albedo
        r = g.roughness
        m = g.metallic
        checks = {
            "albedo_in_range": bool(((a >= 0) & (a <= 1)).all()),
            "roughness_in_range": bool(((r >= 0.02) & (r <= 1)).all()),
            "metallic_in_range": bool(((m >= 0) & (m <= 1)).all()),
            "no_negative_radiance": bool((obs.maps["rgb"] >= -1e-4).all()),
            "finite_radiance": bool(np.isfinite(obs.maps["rgb"]).all()),
            "fresnel_energy_le_1": bool(((0.04 + (a - 0.04) * m[:, None]) <= 1.0001).all()),
        }
        return {"family": "physical_validity", "object": g.name, "checks": checks, "valid": all(checks.values())}

    def generate_diagnostic_report(self, object_id: Optional[str] = None, path: Optional[str] = None) -> Dict[str, Any]:
        """EV-22: consolidated diagnostic report written as JSON."""
        report = self.diagnose_scene(object_id, checks=[
            "material_consistency", "normal_consistency", "novel_view", "novel_lighting",
            "specular_response", "diffuse_response", "shadow_consistency", "physical_validity",
        ])
        d = self.session.artifact_dir("reports")
        p = Path(path) if path else d / f"diagnostic_{self.session.get(object_id).name}.json"
        p.write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")
        report["report_path"] = str(p)
        return report

    # ------------------------------------------------------------- EV-22
    def diagnose_scene(self, object_id: Optional[str] = None, checks: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Structured diagnosis: issues per region with severity + suggested actions."""
        g = self.session.get(object_id)
        checks = list(checks or ["material_consistency", "normal_consistency", "specular_response"])
        regions = [name for name in (self.session.regions.get(g.name).material if g.name in self.session.regions else {})]
        if not regions:
            regions = [None]
        issues: List[Dict[str, Any]] = []
        ran: Dict[str, Any] = {}
        for region in regions:
            if "material_consistency" in checks:
                c = self.evaluate_material_consistency(region, g.name)
                ran[f"material_consistency:{region}"] = c
                if c.get("mean_gradient", 0) > 0.08:
                    issues.append({"region": region, "issue": "material_gradient", "severity": "medium",
                                   "confidence": float(min(1.0, c["mean_gradient"] / 0.2)),
                                   "detail": c})
            if "normal_consistency" in checks:
                n = self.session.geometry.detect_surface_inconsistency(g.name, region)
                ran[f"normal_consistency:{region}"] = n
                if n.get("ratio", 0) > 0.05:
                    issues.append({"region": region, "issue": "normal_inconsistency", "severity": "high",
                                   "confidence": float(min(1.0, n["ratio"] * 3)),
                                   "detail": {"ratio": n["ratio"], "flipped": n.get("flipped")}})
        if "specular_response" in checks:
            try:
                s = self.evaluate_specular_response(g.name)
                ran["specular_response"] = {k: v for k, v in s.items()}
                if s["mean_metallic"] > 0.6 and s["mean_specular"] < 1e-3:
                    issues.append({"region": "object", "issue": "missing_specular_highlight", "severity": "high",
                                   "confidence": 0.8, "detail": s})
            except Exception as exc:  # rendering can fail on odd assets; report, don't crash
                ran["specular_response"] = {"error": str(exc)}
        if "novel_view" in checks:
            nv = self.evaluate_novel_view(None, None, g.name)
            ran["novel_view"] = {k: v for k, v in nv.items() if k != "alpha"}
            if nv.get("coverage", 1.0) < 0.05:
                issues.append({"region": "object", "issue": "empty_render", "severity": "high", "confidence": 0.95})
        if "novel_lighting" in checks:
            nl = {k: v for k, v in self.evaluate_novel_lighting(None, None, "outdoor", g.name).items() if k != "alpha"}
            ran["novel_lighting"] = nl
        if "diffuse_response" in checks:
            ran["diffuse_response"] = self.evaluate_diffuse_response(g.name)
        if "shadow_consistency" in checks:
            ran["shadow_consistency"] = self.evaluate_shadow_consistency(g.name)
        if "physical_validity" in checks:
            pv = self.evaluate_physical_validity(g.name)
            ran["physical_validity"] = pv
            for k, ok in pv["checks"].items():
                if not ok:
                    issues.append({"region": "object", "issue": f"invalid_{k}", "severity": "high", "confidence": 1.0})
        # region-level material status
        for region in regions:
            if region is None:
                continue
            rs = self.session.regions[g.name]
            stats = rs.get(region).stats(g)
            if stats.get("observed_count") is not None and stats["observed_count"] < stats["count"]:
                issues.append({"region": region, "issue": "partially_observed", "severity": "medium",
                               "confidence": 0.6,
                               "detail": {"observed": stats["observed_count"], "count": stats["count"]}})
        status = "ok"
        if any(i["severity"] == "high" for i in issues):
            status = "error"
        elif issues:
            status = "warning"
        actions = []
        for i in issues:
            if i["issue"] in ("normal_inconsistency", "normal"):
                actions.append(f"repair_surface_orientation(region_id={i['region']!r})")
            elif i["issue"] in ("material_gradient",):
                actions.append(f"smooth_material(region_id={i['region']!r})")
            elif i["issue"] == "partially_observed":
                actions.append(f"propagate_region_multiview(region_id={i['region']!r})")
            elif i["issue"] == "missing_specular_highlight":
                actions.append("reconstruct_material()")
            elif i["issue"] == "empty_render":
                actions.append("focus_object() and re-render")
        return {
            "object": g.name,
            "status": status,
            "issues": issues,
            "suggested_actions": actions,
            "checks_run": checks,
            "evidence": ran,
            "state_version": self.session.version,
        }

    # ------------------------------------------------------------- plumbing
    def _resolve(self, object_id, region_id):
        """``(object, rows)``: the region's rows when one is named, else live
        rows -- or, with no object either, a region's object is looked up."""
        if object_id is None and region_id is not None:
            for oname, rset in self.session.regions.items():
                if rset.exists(region_id):
                    object_id = oname
                    break
        g = self.session.get(object_id)
        if region_id is not None and g.name in self.session.regions:
            rs = self.session.regions[g.name]
            return g, np.nonzero(rs.mask(region_id))[0]
        if region_id is not None:
            raise GSBlenderError(f"region {region_id!r} does not exist on object {g.name!r}", code="not_found")
        return g, np.nonzero(~g.deleted)[0]
