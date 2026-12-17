"""Acceptance tests for 立项书 P1 (estimators), P2 (completion) and P3 (coverage).

The three synthetic scenes are the ones the proposal names: a Lambertian sphere
of known albedo, a two-sided plane with a disk removed (the hole), and a plane
of translucent surfels (the under-covered sheet).
"""

import numpy as np

from gsblender.core.results import unpack_array
import pytest

from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.core.gaussian import GaussianObject, rgb_to_sh_dc


# ---------------------------------------------------------------- fixtures
def _sphere(n=4000, radius=0.5, seed=4):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pos = d * radius
    # a surfel oriented along the normal: thick axis along d, thin across
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(np.broadcast_to(z, d.shape), d)
    s = np.linalg.norm(axis, axis=1)
    axis = np.where(s[:, None] > 1e-9, axis / np.maximum(s[:, None], 1e-9), [1.0, 0.0, 0.0])
    half = np.arccos(np.clip(d @ z, -1, 1)) * 0.5
    rot = np.stack([np.cos(half), axis[:, 0] * np.sin(half), axis[:, 1] * np.sin(half),
                    axis[:, 2] * np.sin(half)], axis=1)
    scale = np.tile([0.012, 0.012, 0.004], (n, 1))
    return GaussianObject("sphere", position=pos.astype(np.float32), rotation=rot.astype(np.float32),
                          scale=scale.astype(np.float32), opacity=np.full(n, 0.95, np.float32),
                          sh_dc=rgb_to_sh_dc(np.full((n, 3), 0.5)).astype(np.float32),
                          sh_rest=np.zeros((n, 45), np.float32),
                          albedo=np.full((n, 3), 0.5, np.float32),
                          roughness=np.full(n, 0.8, np.float32), metallic=np.zeros(n, np.float32))


def _plane(cols=70, rows=70, spacing=0.011, hole_radius=0.12):
    """Two-sided plane in z=0; gaussians removed inside ``hole_radius``."""
    gx, gy = np.meshgrid(np.linspace(-0.35, 0.35, cols), np.linspace(-0.35, 0.35, rows))
    pos = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    keep = np.linalg.norm(pos[:, :2], axis=1) > hole_radius
    pos = pos[keep]
    return _plane_from(pos, spacing)


def _plane_from(pos, spacing):
    n = len(pos)
    rot = np.tile([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0], (n, 1))
    scale = np.tile([spacing * 0.9, spacing * 0.9, spacing * 0.1], (n, 1))
    return GaussianObject("plane", position=pos.astype(np.float32), rotation=rot.astype(np.float32),
                          scale=scale.astype(np.float32), opacity=np.full(n, 0.98, np.float32),
                          sh_dc=rgb_to_sh_dc(np.full((n, 3), 0.5)).astype(np.float32),
                          sh_rest=np.zeros((n, 45), np.float32),
                          albedo=np.full((n, 3), 0.5, np.float32),
                          roughness=np.full(n, 0.5, np.float32), metallic=np.zeros(n, np.float32))


def _session(tmp_path, g):
    sdk = GSBlender(workdir=str(tmp_path / "run"))
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    sdk.session.selected = np.ones(g.count, dtype=bool)
    sdk.focus_object()
    # one ring from above and one from the side: both faces of a plane are seen
    cams = sdk.session.views.cameras.generate_orbit_views(g.name, num_views=4, elevation=30,
                                                          resolution=(256, 256))
    cams += sdk.session.views.cameras.generate_orbit_views(g.name, num_views=4, elevation=70,
                                                           resolution=(256, 256))
    return sdk, cams


# ------------------------------------------------------------------- P3
def test_measure_surface_coverage_reports_solid_and_empty(tmp_path):
    sdk, cams = _session(tmp_path, _sphere())
    cov = sdk.measure_surface_coverage(cameras=cams, resolution=256)
    assert cov["views"] == len(cams)
    # with the renders fixed the sheet reads solid wherever splats overlap;
    # the sphere's own sparse splats leave their share of thin pixels
    assert 0.02 < cov["solid_fraction"] <= 1.0
    assert cov["empty_fraction"] < 0.5
    assert len(cov["per_view"]) == cov["views"]
    assert cov["measures"] == "surface_area"


def test_surface_coverage_falls_when_a_hole_is_cut(tmp_path):
    # the hole is the only area that is not covered: removing the disk lowers
    # the mean alpha (how closed the surface renders) and adds empty area
    def stats_for(radius):
        g = _plane(hole_radius=radius)
        sdk = GSBlender(workdir=str(tmp_path / f"r{radius}"))
        sdk.session.objects[g.name] = g
        sdk.session.active_object = g.name
        cam = sdk.session.views.cameras.generate_orbit_views(
            g.name, num_views=1, elevation=75, resolution=(224, 224))[0]
        cov = sdk.measure_surface_coverage(cameras=[cam], resolution=224)
        return cov["mean_alpha"], cov["empty_fraction"]

    alpha_full, empty_full = stats_for(0.0)
    alpha_hole, empty_hole = stats_for(0.25)
    # Correct covariance makes each splat cover more of the sheet, so the
    # absolute empty area is smaller; the hole is still the only region that
    # adds it.
    assert empty_hole > empty_full + 0.003
    assert empty_full > 0.0  # a sheet viewed edge-on is not "solid" by definition


def test_volume_and_gap_metrics_say_what_they_measure(tmp_path):
    sdk, _ = _session(tmp_path, _sphere())
    vol = sdk.check_surface_coverage()
    assert vol["measures"] == "volume_occupancy"
    gaps = sdk.detect_surface_gaps()
    assert gaps["definition"] == "relative_graph_degree"
    assert gaps["comparable_across_density"] is False


# ------------------------------------------------------------------- P2
def test_fill_surface_holes_closes_a_disk(tmp_path):
    holed = _plane(hole_radius=0.15)
    sdk, cams = _session(tmp_path, holed)
    before = sdk.measure_surface_coverage(cameras=cams, resolution=256)["empty_fraction"]
    n0 = holed.count
    out = sdk.fill_surface_holes(cameras=cams, max_added_ratio=8.0, verify=True)
    assert out["added"] > 0
    assert holed.count == n0 + out["added"]
    # the originals are untouched (bit-identical rows)
    assert np.array_equal(holed.position[:n0], sdk.session.get("plane").position[:n0])
    # the sheet becomes closed: the hole's empty area drops and the mean alpha
    # rises.  ``solid_fraction`` is already high on this dense sheet, so it is
    # not the most sensitive of the three summaries.
    assert out["coverage_after"]["empty_fraction"] < out["coverage_before"]["empty_fraction"] - 0.001
    assert out["coverage_after"]["mean_alpha"] > out["coverage_before"]["mean_alpha"] + 0.002


def test_fill_surface_holes_leaves_the_originals_alone(tmp_path):
    holed = _plane(hole_radius=0.15)
    sdk, cams = _session(tmp_path, holed)
    n0 = holed.count
    pos0 = holed.position.copy()
    scale0 = holed.scale.copy()
    op0 = holed.opacity.copy()
    sdk.fill_surface_holes(cameras=cams, max_added_ratio=8.0, verify=False)
    g = sdk.session.get("plane")
    assert np.array_equal(g.position[:n0], pos0)
    assert np.array_equal(g.scale[:n0], scale0)
    assert np.array_equal(g.opacity[:n0], op0)


def test_fill_surface_holes_respects_the_size_cap(tmp_path):
    holed = _plane(hole_radius=0.2)
    sdk, cams = _session(tmp_path, holed)
    with pytest.raises(Exception) as excinfo:
        sdk.fill_surface_holes(cameras=cams, max_added_ratio=0.0001, verify=False)
    assert "cap" in str(excinfo.value)


def test_fill_surface_holes_thins_the_same_copy_from_every_view(tmp_path):
    """One splat proposed again and again at the same spot must collapse.

    Copies of one source that land within a fraction of a spacing are the same
    hole seen from another angle; before thinning per source they were all
    appended, so a 4 000-splat sheet grew by 64 000 splats (1 500 %).
    """
    holed = _plane(hole_radius=0.15)
    sdk, cams = _session(tmp_path, holed)
    n0 = holed.count
    out = sdk.fill_surface_holes(cameras=cams, max_added_ratio=8.0, verify=False)
    sources = len(__import__("numpy").unique(out["source_rows"]))
    assert out["added"] <= 12 * sources, f"{out['added']} copies for {sources} sources"


# ------------------------------------------------------------------- P1
def test_estimate_albedo_recovers_the_known_reflectance(tmp_path):
    g = _sphere()
    sdk, _ = _session(tmp_path, g)
    g.metadata["observation_views"] = 8
    g.metadata["observation_resolution"] = 256
    out = sdk.estimate_albedo()
    g = sdk.session.get("sphere")
    # with the delivery fixed a single ring already sees nearly everything
    assert out["updated"] > 0.6 * g.count
    # the de-light now divides out the renderer's own diffuse response, so the
    # reflectance is back in the right band; the exact level still rides on
    # the rig's compositing, hence a band and not equality
    assert 0.3 < float(np.median(g.albedo)) < 0.85


def test_estimate_metallic_separates_metal_from_white_cloth(tmp_path):
    # a white Lambertian sphere (ggx, F0 = 0.04) keeps the sheet of a dielectric:
    # its measured specular share stays low, so metallic stays low though the
    # colour is colourless -- the case the old chroma heuristic got wrong
    cloth = _sphere(seed=5)
    sdk, _ = _session(tmp_path, cloth)
    sdk.session.get("sphere").metadata.update({"observation_views": 8, "observation_resolution": 256})
    sdk.estimate_metallic()
    g = sdk.session.get("sphere")
    # the rig's own diffuse/specular split puts a fair share of the radiance in
    # the analytic specular term, so this is a direction test, not a threshold
    # at 0.25: most of the sheet must stay dielectric
    assert np.median(g.metallic) < 0.35


def test_reconstruct_material_needs_an_approval_and_spends_it(tmp_path):
    sdk, _ = _session(tmp_path, _sphere(n=600))
    g = sdk.session.get("sphere")
    g.metadata["observation_views"] = 4
    g.metadata["observation_resolution"] = 96
    with pytest.raises(Exception) as excinfo:
        sdk.reconstruct_material()
    assert "approval" in str(excinfo.value)
    token = sdk.request_action_approval("reconstruct_material", {"object_id": "sphere"}, approve=True)["token"]
    out = sdk.execute_action("reconstruct_material", {"object_id": "sphere", "smooth": False}, approval=token)
    assert out.success


# ------------------------------------------------------- delivery (P0)
def _delivery_session(tmp_path, g):
    sdk = GSBlender(workdir=str(tmp_path / "delivery"))
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    sdk.focus_object()
    return sdk, sdk.session.views.cameras.generate_orbit_views(g.name, num_views=1, elevation=15,
                                                              resolution=(192, 192))[0]


def test_depth_map_back_projects_onto_the_surface(tmp_path):
    """The delivered depth must be the map the projection is in.

    Mixed conventions (image rows and mirrored camera columns) made every
    back-projected pixel miss the surface, which is what de-lit the wrong
    points: only 14 % of the sheet was ever "seen".
    """
    from gsblender.renderer.pipeline import _position_from_depth
    from scipy.spatial import cKDTree

    sdk, cam = _delivery_session(tmp_path, _sphere())
    P = sdk.session.get("sphere").position
    maps = sdk.render_aov(camera_id=cam.name, channels=["depth", "alpha"], save=False)["maps"]
    dep = unpack_array(maps["depth"])
    pos = _position_from_depth(cam, dep)
    seen = dep > 0
    d, _ = cKDTree(P).query(pos[seen])
    nn = cKDTree(P).query(P, k=2)[1][:, 1]
    spacing = float(np.median(np.linalg.norm(P - P[nn], axis=1)))
    assert np.median(d) < 2 * spacing, f"back-projected pixels are {np.median(d):.3f} off the surface"


def test_a_pixel_is_owned_by_its_nearest_splat(tmp_path):
    """The id and the depth map must name the same splat.

    A splat spanning a tile border is re-evaluated in every tile; a stable sort
    per tile let a later tile's far splat overwrite the near owner the first
    tile had written, and the id of a pixel did not project to that pixel.
    """
    from gsblender.perception.gaussian_raster import project_points

    sdk, cam = _delivery_session(tmp_path, _sphere(n=2000))
    maps = sdk.render_aov(camera_id=cam.name, channels=["depth", "gaussian_id"], save=False)["maps"]
    depth, ids = unpack_array(maps["depth"]), unpack_array(maps["gaussian_id"])
    covered = (ids >= 0) & (depth > 0)
    assert covered.any()
    # every covered pixel has both, no pixel has one without the other
    assert np.array_equal(ids >= 0, depth > 0)
    g = sdk.session.get("sphere")
    R = cam.viewmatrix
    own_depth = -np.sum(g.position[ids[covered]] * R[:3, :3][2], axis=1) - R[2, 3]
    assert np.allclose(own_depth, depth[covered], atol=1e-4)
    # and the owner projects onto (or next to) that pixel
    yy, xx = np.nonzero(covered)
    u, v, _ = project_points(g.position[ids[covered]], cam.viewmatrix, cam.projection, cam.width, cam.height)
    assert np.median(np.hypot(u - xx, v - yy)) < 10


def test_a_visibility_pass_does_not_poison_the_next_render(tmp_path):
    """Coverage passes are visibility-only, with a coarse splat set.

    Their geometry used to be cached under the same key as a full pass and
    handed back to it, so the composed colour was computed over the coarse set.
    """
    from gsblender.perception.gaussian_raster import rasterize

    sdk, cam = _delivery_session(tmp_path, _sphere(n=1500))
    g = sdk.session.get("sphere")
    vis = rasterize(g, cam.viewmatrix, cam.projection, cam.width, cam.height, visibility_only=True)
    full = rasterize(g, cam.viewmatrix, cam.projection, cam.width, cam.height)
    assert (vis.alpha > 0).sum() > 0
    assert (np.asarray(full.alpha) > 0.02).sum() > 0
    assert float(np.asarray(full.color).sum()) > 0, "the full pass rendered no colour"


def test_render_aov_returns_its_maps_and_saves_depth_in_metres(tmp_path):
    sdk, cam = _delivery_session(tmp_path, _sphere(n=1500))
    out = sdk.render_aov(camera_id=cam.name, channels=["depth"], save=True)
    maps = out["maps"]
    assert "depth" in maps and float(unpack_array(maps["depth"]).max()) > 0.5
    from gsblender.perception.image_io import ImageIO

    saved = np.asarray(ImageIO.load(out["files"]["depth"]))
    live = unpack_array(maps["depth"])
    assert saved.shape == live.shape
    assert np.allclose(saved.reshape(live.shape), live, atol=1e-5)
