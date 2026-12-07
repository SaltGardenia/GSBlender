"""Physical rendering, BRDF and evaluation (PR-*, EV-*)."""

import numpy as np

from gsblender.evaluation.diagnostics import calculate_image_error, calculate_psnr, calculate_ssim
from gsblender.renderer.brdf import get_brdf
from gsblender.renderer.environment import kelvin_to_rgb, make_environment, procedural_hdri


def test_brdf_energy_and_mask():
    b = get_brdf("metallic_ggx")
    nrm = np.array([[0.0, 0.0, 1.0]] * 3)
    wo = np.array([[0.0, 0.3, 0.95]] * 3)
    wi = np.array([[0.0, -0.3, 0.95], [0.0, 0.3, 0.95], [0.9, 0.0, -0.1]])
    albedo = np.array([[0.6, 0.6, 0.6]] * 3)
    c = b.components(wi, wo, nrm, albedo, 0.3, 0.0)
    assert (c["total"] >= 0).all()
    # grazing (ndotl <= 0) has no contribution
    assert np.allclose(c["total"][2], 0)
    metal = b.components(wi, wo, nrm, albedo, 0.3, 1.0)
    assert metal["diffuse"].sum() < c["diffuse"].sum()


def test_environment_presets():
    for preset in ("studio", "outdoor", "indoor", "directional", "area", "point"):
        env = make_environment(preset, resolution=16)
        assert env.hdri.shape[0] == 16 and env.hdri.shape[2] == 3
    assert kelvin_to_rgb(2700)[0] > kelvin_to_rgb(2700)[2]  # warm
    img = procedural_hdri("outdoor", 8, 16)
    assert img.max() > img.min()


def test_image_metrics():
    a = np.random.default_rng(0).random((32, 32, 3))
    assert calculate_psnr(a, a) > 90
    assert calculate_ssim(a, a) > 0.99
    assert calculate_psnr(a, a * 0) < 10
    err = calculate_image_error(a, a * 0.5)
    assert err["mae"] > 0


def test_physical_render_and_components(sdk):
    out = sdk.render_current_scene()
    assert out["stats"]["brdf"] == "metallic_ggx"
    for comp in ("render_specular", "render_diffuse", "render_direct_illumination", "render_indirect_illumination"):
        r = getattr(sdk, comp)()
        assert "rgb" in r["files"]
    assert sdk.initialize_irgs()["initialized"]
    tr = sdk.trace_gaussian_rays()
    assert tr["hit_ratio"] > 0
    rad = sdk.query_incident_radiance([[64, 64]])
    assert len(rad["radiance"]) == 1


def test_relighting_changes_image(sdk):
    sdk.set_environment("studio")
    a = sdk.render_current_scene()["stats"]["mean_luminance"]
    sdk.set_environment("outdoor")
    b = sdk.render_current_scene()["stats"]["mean_luminance"]
    assert abs(a - b) > 1e-4
    sdk.set_environment_intensity(2.0)
    c = sdk.render_current_scene()["stats"]["mean_luminance"]
    assert c > b
    sdk.rotate_environment(90)
    sdk.set_light_temperature(3000)
    d = sdk.get_environment()
    assert d["direct_lights"][0]["temperature"] == 3000


def test_evaluation_and_diagnostics(sdk):
    sdk.select_gaussians_by_position("z", 0.2, None)
    sdk.create_region("top")
    q = sdk.evaluate_region_quality("top")
    assert q["plausibility"]["has_ground_truth"] is False
    assert "warning" in q["appearance"] or q["appearance"]["family"] == "appearance_consistency"
    r = sdk.diagnose_scene()
    assert r["status"] in ("ok", "warning", "error")
    rep = sdk.generate_diagnostic_report()
    import os

    assert os.path.exists(rep["report_path"])
    pv = sdk.evaluate_physical_validity()
    assert pv["checks"]["roughness_in_range"]
    art = sdk.detect_render_artifacts()
    assert "issues" in art


def test_geometry_tools(sdk):
    sdk.select_gaussians_by_position("z", 0.2, None)
    sdk.create_region("top")
    assert sdk.get_gaussian_normal()["source"] in ("estimated", "stored")
    ok = sdk.detect_surface_inconsistency("probe", "top")
    assert ok["checked"] > 0
    fixed = sdk.repair_surface_orientation("probe", "top")
    assert "fixed" in fixed
    cov = sdk.check_surface_coverage("probe")
    assert cov["occupied_cells"] > 0
    sdk.set_scale(2.0, region_id="top", relative=True)
    sdk.set_opacity(0.5, region_id="top")
    sdk.transform_region("top", translation=[0, 0, 0.01])
    v = sdk.validate_material_geometry("top")
    assert "checks" in v
    d = sdk.duplicate_gaussians(region_id="top")
    assert d["duplicated"] > 0
    rep = sdk.execute_action("repair_gaussians", {},
                             approval=sdk.request_action_approval("repair_gaussians", {}, approve=True)["token"]).result
    assert rep["objects"]


def test_image_metrics_accept_the_paths_the_renderers_save(sdk, tmp_path):
    from gsblender.perception.image_io import ImageIO

    a = np.random.default_rng(1).random((16, 16, 3))
    p = tmp_path / "a.npy"
    q = tmp_path / "b.npy"
    ImageIO.save(p, a)
    ImageIO.save(q, a)
    assert calculate_psnr(str(p), str(q)) > 90
    assert calculate_ssim(str(p), str(q)) > 0.99
    assert calculate_image_error(str(p), str(q))["mae"] == 0
    assert sdk.calculate_psnr(str(p), str(q))["psnr"] > 90
    assert sdk.detect_render_artifacts(image=str(p))["issues"] == []


def test_a_metric_names_a_missing_image_file(tmp_path):
    from gsblender.core.results import GSBlenderError

    import pytest

    with pytest.raises(GSBlenderError) as excinfo:
        calculate_psnr(str(tmp_path / "nope.exr"), str(tmp_path / "nope.exr"))
    assert excinfo.value.code == "not_found"
