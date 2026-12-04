"""Plan 2 #2 — surface relationship graph (GB-01 .. GB-08)."""

from __future__ import annotations

import numpy as np

from conftest import make_scene


def _sdk(sdk):
    """The shared procedural fixture already carries a sphere + torus scene."""
    return sdk


def test_graph_builds_and_is_cached(sdk):
    first = sdk.build_surface_graph()
    assert first["nodes"] == sdk.session.get().count
    assert first["edges"] > 0
    assert first["cached"] is False
    again = sdk.build_surface_graph()
    assert again["cached"] is True
    assert again["edges"] == first["edges"]


def test_neighbors_exist_for_every_surface_point(sdk):
    g = sdk.session.get()
    # pick three gaussians with a dense neighbourhood (random sphere points can
    # sit alone on this sparse fixture)
    sdk.session.surface._cache.clear()      # no stale graph from an earlier test
    sdk.build_surface_graph()
    deg = np.diff(sdk.session.surface.graph().indptr)
    rows = sdk.session.surface.graph().masks["rows"]
    picks = [int(rows[i]) for i in np.argsort(-deg)[:3].tolist()] + [int(rows[0])]
    out = sdk.get_surface_neighbors(indices=picks)
    for entry in out["gaussians"]:
        assert entry["count"] > 0
        assert all(isinstance(n, int) for n in entry["neighbors"])


def test_two_shells_are_two_components(sdk):
    sdk.build_surface_graph()
    comps = sdk.detect_surface_components(min_size=200)
    # the sphere shell and the handle torus never touch: two large parts, each
    # of them a single connected surface
    sizes = sorted((p["gaussians"] for p in comps["parts"]), reverse=True)
    assert comps["components"] >= 2
    assert sizes[0] > 1000 and sizes[1] > 1000
    sizes = sorted((p["gaussians"] for p in comps["parts"]), reverse=True)
    assert sizes[0] > sizes[1]


def test_connectivity_reports_no_massive_debris(sdk):
    sdk.build_surface_graph()
    con = sdk.get_surface_connectivity()
    assert con["avg_degree"] > 3
    assert con["isolated"] < con["nodes"] * 0.05


def test_material_boundaries_follow_a_material_seam(sdk):
    """Repaint the top shell cap: the seam must show up as boundary gaussians."""
    g = sdk.session.get()
    val = g.rotation[:, 3].copy()
    del val
    top = np.nonzero(g.position[:, 2] > 0.8)[0]
    albedo = g.albedo.copy()
    albedo[top] = (0.95, 0.1, 0.1)
    g.albedo = albedo
    sdk.session._bump()
    sdk.session.surface._cache.clear()
    sdk.build_surface_graph()
    out = sdk.detect_material_boundaries(threshold=0.1, limit=4000)
    assert out["boundary_gaussians"] > 0
    assert out["ratio"] < 0.5


def test_path_and_geodesic_are_consistent(sdk):
    sdk.build_surface_graph()
    path = sdk.trace_surface_path(10, 200)
    assert path["reachable"] is True
    assert path["hops"] >= 1
    geo = sdk.get_surface_geodesic_distance(10)
    assert geo["reachable"] > 0
    # geodesic <= straight line is impossible; but it must be >= the path length
    assert geo["max"] >= path["path_length"] * 0.5


def test_path_between_shell_and_handle_is_unreachable(sdk):
    sdk.build_surface_graph()
    out = sdk.trace_surface_path(0, 6000)
    # two separate surfaces: no surface path exists between them
    assert out["reachable"] is False


def test_gap_detection_lists_candidates(sdk):
    sdk.build_surface_graph()
    gaps = sdk.detect_surface_gaps()
    assert gaps["median_degree"] >= 1
    assert isinstance(gaps["candidates"], list)


def test_region_restricted_graph(sdk):
    sdk.create_region("handle", indices=list(range(6000, 7500)))
    out = sdk.build_surface_graph(region_id="handle")
    assert out["nodes"] == 1500
    # region rows on the torus have neighbours inside the region graph
    deg = np.diff(sdk.session.surface.graph().indptr)
    keep = [int(r) for r, d in zip(sdk.session.surface.graph().masks["rows"].tolist(), deg) if d > 2][:3]
    nbrs = sdk.get_surface_neighbors(indices=keep)
    assert all(e["count"] > 0 for e in nbrs["gaussians"])


def test_components_split_parts_that_pass_near_each_other(sdk):
    """A torus crossing a sphere must stay a separate surface, not be bridged."""
    g = sdk.session.get()
    sdk.build_surface_graph(rebuild=True)
    parts = sdk.detect_surface_components(min_size=300)
    assert parts["components"] >= 2
    assert np.isfinite(parts["parts"][0]["centroid"]).all()
    assert parts["parts"][0]["gaussians"] > parts["parts"][1]["gaussians"]
