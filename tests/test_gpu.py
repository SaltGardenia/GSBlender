"""GPU backend: kernels must agree with the numpy paths exactly."""

from __future__ import annotations

import numpy as np
import pytest

from gsblender.core import gpu


def test_backend_is_reportable():
    info = gpu.describe()
    assert info["backend"] in ("cupy", "torch", "numpy")
    assert isinstance(info["available"], bool)


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e3])
def test_device_knn_matches_scipy(scale):
    from scipy.spatial import cKDTree

    if not gpu.has_gpu():
        pytest.skip("no device")
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(3000, 3)) * scale
    q = pts[:64]
    idx, dist = gpu.knn(pts, q, 20)
    ref_d, ref_i = cKDTree(pts).query(q, k=20)
    assert np.array_equal(idx, ref_i)
    # the expansion |p|^2 - 2pq + |q|^2 leaves ~1e-8 on a zero distance
    assert np.allclose(dist, ref_d, rtol=1e-6, atol=1e-6 * max(scale, 1.0))


def test_cpu_knn_is_exact_without_device(monkeypatch):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(1)
    pts = rng.normal(size=(500, 3))
    idx, dist = gpu.knn(pts, pts[:10], 5, gpu=False)
    ref_d, ref_i = cKDTree(pts).query(pts[:10], k=5)
    assert np.array_equal(idx, ref_i)


def test_components_union_find():
    # 0-1-2 chain, 3-4 pair, 5 isolated
    src = np.array([0, 1, 3])
    dst = np.array([1, 2, 4])
    lab = gpu.components(6, src, dst)
    assert lab[0] == lab[1] == lab[2]
    assert lab[3] == lab[4]
    assert lab[5] not in (lab[0], lab[3])


def test_tile_accumulation_matches_np_add_at():
    rng = np.random.default_rng(2)
    n = 4000
    a = rng.uniform(size=n).astype(np.float32)
    x = rng.integers(0, 64, n)
    y = rng.integers(0, 64, n)
    c = rng.uniform(size=(n, 3)).astype(np.float32)
    out = gpu.splat_accumulate_tile(a, x, y, c, 64, 64)
    ref_c = np.zeros((64, 64, 3))
    ref_a = np.zeros((64, 64))
    np.add.at(ref_a, (y, x), a)
    for k in range(3):
        np.add.at(ref_c[:, :, k], (y, x), a * c[:, k])
    if out is None:
        pytest.skip("no device")
    assert np.allclose(out[1], ref_a)
    assert np.allclose(out[0], ref_c)


def test_surface_graph_uses_the_same_edges_on_device_and_host(monkeypatch):
    from conftest import make_scene
    from gsblender.core.session import Session

    if not gpu.has_gpu():
        pytest.skip("no device")
    s = Session(workdir="runs/_gpu_cmp")
    g = make_scene()
    s.objects[g.name] = g
    s.active_object = g.name
    dev = s.surface.build_surface_graph(rebuild=True)
    monkeypatch.setattr(gpu, "knn_to_device", lambda *a, **k: None)
    s.surface._cache.clear()
    s.surface._normals_cache.clear()
    host = s.surface.build_surface_graph(rebuild=True)
    assert dev["edges"] == host["edges"]
    assert dev["components"] == host["components"]
