"""Acceptance tests for the SH -> PBR base colour pass (ME-35).

A shaded 3DGS stores its lighting in the SH as a function of the view.  The
pass re-reads it from many views, deciding what each view showed through the
raster's own occlusion and de-lighting with the renderer's own white-Lambertian
probe, so a known base colour must come back (up to the rig's scale) and a
colour baked under one light must not move with the view it is read from.
"""

import numpy as np
import pytest

from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.core.gaussian import GaussianObject, rgb_to_sh_dc


# ---------------------------------------------------------------- fixtures
def _sphere(albedo=(0.8, 0.35, 0.1), n=4000, radius=0.5, seed=4):
    """A dense Lambertian sphere whose SH is exactly its (lit) albedo."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pos = d * radius
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(np.broadcast_to(z, d.shape), d)
    s = np.linalg.norm(axis, axis=1)
    axis = np.where(s[:, None] > 1e-9, axis / np.maximum(s[:, None], 1e-9), [1.0, 0.0, 0.0])
    half = np.arccos(np.clip(d @ z, -1, 1)) * 0.5
    rot = np.stack([np.cos(half), axis[:, 0] * np.sin(half), axis[:, 1] * np.sin(half),
                    axis[:, 2] * np.sin(half)], axis=1)
    # a surfel sized by the point spacing, not a pixel dot
    scale = np.full((n, 3), radius / np.sqrt(n) * 1.5)
    rgb = np.tile(np.asarray(albedo, dtype=np.float64), (n, 1))
    return GaussianObject("sphere", position=pos.astype(np.float32), rotation=rot.astype(np.float32),
                          scale=scale.astype(np.float32), opacity=np.full(n, 0.99, np.float32),
                          sh_dc=rgb_to_sh_dc(rgb).astype(np.float32), normal=d.astype(np.float32))


def _session(tmp_path, g):
    sdk = GSBlender(workdir=str(tmp_path))
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    sdk.focus_object()
    return sdk


# ------------------------------------------------------------------- tests
#: the ambient probe is a fixed 4-tap estimate of the studio environment, about
#: this much brighter than a physical irradiance integral; the test measures
#: the software's own scale, not the studio's absolute level
RIG_SCALE = 0.5


def test_base_colour_recovers_a_known_albedo(tmp_path):
    """A constant-albedo sphere comes back at that albedo up to the rig's scale."""
    from gsblender.material import base_colour as bc

    sdk = _session(tmp_path, _sphere())
    est = bc.sh_to_base_colour(sdk.session, "sphere", num_views=6, resolution=96)
    seen = np.asarray(est["seen"])
    got = np.median(np.asarray(est["albedo"])[seen], axis=0)
    want = np.array([0.8, 0.35, 0.1]) * RIG_SCALE
    assert seen.mean() == 1.0
    np.testing.assert_allclose(got, want, atol=0.25 * float(want.max()),
                               err_msg=f"got {got}, wanted {want}")
    # the channels keep their order: red above green above blue on this paint
    assert got[0] > got[1] > got[2]


def test_base_colour_has_no_highlight_bookkeeping_noise(tmp_path):
    """On a single-toned surface the views agree: no phantom highlights."""
    from gsblender.material import base_colour as bc

    sdk = _session(tmp_path, _sphere())
    est = bc.sh_to_base_colour(sdk.session, "sphere", num_views=3, resolution=96)
    assert int(np.sum(np.asarray(est["specular"]) > 0.02)) == 0
    assert float(np.median(np.asarray(est["confidence"]))) > 0.4


def test_base_colour_reads_only_what_the_owner_map_shows(tmp_path):
    """Every shown read belongs to a splat the same frame's raster named."""
    from gsblender.material import base_colour as bc
    from gsblender.perception.gaussian_raster import rasterize

    sdk = _session(tmp_path, _sphere())
    cam = sdk.session.views.cameras.generate_orbit_views(
        "sphere", num_views=1, elevation=15, resolution=(96, 96))[0]
    g = sdk.session.get("sphere")
    samples = bc.view_samples(sdk.session, "sphere", views=[cam], resolution=96)
    ids = np.asarray(rasterize(g, cam.viewmatrix, cam.projection, 96, 96).gaussian_id)
    owned = set(np.unique(ids[ids >= 0]).tolist())
    shown = samples["index"][samples["pixel_visible"]]
    assert shown.size > 0
    assert set(np.unique(shown).tolist()) <= owned


def test_base_colour_is_written_through_the_engine(tmp_path):
    """The engine method writes the estimate into the albedo channel."""
    sdk = _session(tmp_path, _sphere())
    out = sdk.estimate_sh_base_colour(num_views=6, resolution=96)
    assert out["method"] == "occlusion_aware_multiview"
    assert out["updated"] > 0 and out.get("action_id")
    got = np.asarray(sdk.session.get("sphere").albedo).mean(axis=0)
    assert got[0] > got[1] > got[2]
    want = np.array([0.8, 0.35, 0.1]) * RIG_SCALE
    assert float(np.abs(got - want).max()) < 0.25 * float(want.max())


def test_unlit_splat_takes_its_neighbour(tmp_path):
    """A splat no read reached gets the colour of the surface next to it."""
    from gsblender.material import base_colour as bc

    g = _sphere(n=1500)
    # one splat buried at the centre: no view's owner map can name it
    g.position[0] = [0.0, 0.0, 0.0]
    sdk = _session(tmp_path, g)
    est = bc.sh_to_base_colour(sdk.session, "sphere", num_views=3, resolution=96)
    got = np.asarray(est["albedo"])[0]
    want = np.median(np.asarray(est["albedo"])[1:], axis=0)
    np.testing.assert_allclose(got, want, atol=0.2)
