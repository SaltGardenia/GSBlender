"""Regression tests for defects found while testing the toolkit on the real assets.

Each test names the failure it guards against, so a change that brings the
defect back fails here with a readable message.
"""

import struct
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]

from gsblender.core import gpu
from gsblender.core.results import GSBlenderError
from gsblender.perception.image_io import read_exr, write_exr


# ---------------------------------------------------------------- connectivity
def _bfs_components(n, src, dst):
    adj = [set() for _ in range(n)]
    for a, b in zip(src.tolist(), dst.tolist()):
        adj[a].add(b)
        adj[b].add(a)
    seen = [-1] * n
    comps = 0
    for start in range(n):
        if seen[start] >= 0:
            continue
        stack = [start]
        seen[start] = comps
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if seen[y] < 0:
                    seen[y] = comps
                    stack.append(y)
        comps += 1
    return seen, comps


def test_components_terminate_on_cyclic_graphs():
    """gpu.components used to loop forever on any graph with a non-tree edge."""
    n = 7
    edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 3), (5, 5)]
    src = np.array([a for a, _ in edges])
    dst = np.array([b for _, b in edges])
    lab = gpu.components(n, src, dst)
    groups = {}
    for i, v in enumerate(lab.tolist()):
        groups.setdefault(v, set()).add(i)
    assert sorted(sorted(g) for g in groups.values()) == [[0, 1, 2], [3, 4], [5], [6]]


def test_components_match_bfs_on_random_graphs():
    rng = np.random.default_rng(1234)
    for _ in range(200):
        n = int(rng.integers(2, 40))
        m = int(rng.integers(0, n * 4))
        src = rng.integers(0, n, m)
        dst = rng.integers(0, n, m)
        seen, comps = _bfs_components(n, src, dst)
        lab = gpu.components(n, src, dst)
        assert len(np.unique(lab)) == comps
        for i in range(n):
            for j in range(i + 1, n):
                assert (lab[i] == lab[j]) == (seen[i] == seen[j])


# --------------------------------------------------------------- EXR container
def test_exr_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    for shape in [(37, 53, 3), (19, 23, 1), (8, 8, 4)]:
        a = rng.random(shape).astype(np.float32)
        p = tmp_path / f"{shape}.exr"
        write_exr(p, a)
        expected = a[:, :, 0] if a.shape[2] == 1 else a
        assert np.array_equal(expected, read_exr(p)), shape


def test_exr_header_is_a_valid_scanline_image(tmp_path):
    """Magic, version, FLOAT channel type, offset table and required attributes."""
    p = tmp_path / "h.exr"
    write_exr(p, np.zeros((4, 3, 3), np.float32))
    raw = p.read_bytes()
    assert struct.unpack("<i", raw[:4])[0] == 20000630
    assert raw[4] == 2                     # version
    assert b"scanlineimage" in raw         # required "type" attribute
    names = []
    pos = 8
    chlist = None
    while True:
        end = raw.index(b"\x00", pos)
        name = raw[pos:end].decode()
        pos = end + 1
        if name == "":
            break
        e2 = raw.index(b"\x00", pos)
        typ = raw[pos:e2].decode()
        pos = e2 + 1
        size = struct.unpack("<I", raw[pos:pos + 4])[0]
        data = raw[pos + 4:pos + 4 + size]
        pos += 4 + size
        names.append(name)
        if name == "channels":
            chlist = data
    assert {"channels", "compression", "dataWindow", "displayWindow", "lineOrder", "type"} <= set(names)
    # every channel entry: name, int32 pixelType
    i = 0
    while chlist[i] != 0:
        e = chlist.index(b"\x00", i)
        pixel_type = struct.unpack("<i", chlist[e + 1:e + 5])[0]
        assert pixel_type == 2, "channels must be FLOAT (2), not HALF (1)"
        i = e + 1 + 16
    # offset table: one uint64 per scanline, first chunk right after it
    offsets = struct.unpack("<4Q", raw[pos:pos + 32])
    assert offsets[0] == pos + 32
    assert struct.unpack("<ii", raw[offsets[0]:offsets[0] + 8])[0] == 0


# ------------------------------------------------------- save / load fidelity
def test_ply_save_restores_material_and_disk_normals(sdk, tmp_path):
    """ME-xx edits used to be lost as soon as the asset was saved to PLY."""
    g = sdk.session.get()
    n = g.count
    g.albedo = np.tile(np.array([[0.9, 0.1, 0.2]], np.float32), (n, 1))
    g.roughness = np.full(n, 0.123, np.float32)
    g.metallic = np.full(n, 0.876, np.float32)
    g.disk_normal = np.tile(np.array([[0.0, 0.0, 1.0]], np.float32), (n, 1))
    path = sdk.save_asset(path=str(tmp_path / "saved.ply"))["path"]

    from gsblender.core.gaussian import GaussianObject

    back = GaussianObject.load(path)
    assert np.allclose(back.albedo, g.albedo, atol=1e-3)
    assert np.allclose(back.roughness, g.roughness, atol=1e-3)
    assert np.allclose(back.metallic, g.metallic, atol=1e-3)
    assert back.disk_normal is not None and np.allclose(back.disk_normal, g.disk_normal)


# ------------------------------------------------------------- no-op tools
def test_set_rotation_quaternion_is_wxyz():
    """set_rotation(quaternion=...) documented wxyz; it used to store xyzw."""
    from gsblender.core.gaussian import GaussianObject, rodrigues_to_mat_batch

    n = 2
    g = GaussianObject("q", position=np.zeros((n, 3), np.float32),
                       rotation=np.tile(np.array([[0, 0, 0, 1]], np.float32), (n, 1)),
                       scale=np.ones((n, 3), np.float32), opacity=np.ones(n, np.float32),
                       sh_dc=np.zeros((n, 3), np.float32), sh_rest=np.zeros((n, 45), np.float32))
    from gsblender.core.session import Session

    s = Session(workdir="/tmp/gsb-test-q")
    s.objects[g.name] = g
    s.active_object = g.name
    s.selected = np.ones(n, dtype=bool)

    # +90 deg about X (the w component is cos(45 deg), not 0 or 1)
    th = 0.5 * np.pi
    s.geometry.set_rotation(quaternion=[np.cos(th / 2), np.sin(th / 2), 0, 0], indices=[0])
    assert np.allclose(g.rotation[0], [np.cos(th / 2), np.sin(th / 2), 0, 0], atol=1e-6)
    R = rodrigues_to_mat_batch(g.rotation[0:1])[0]
    assert np.allclose(R @ np.array([0.0, 1, 0]), [0.0, 0, 1.0], atol=1e-6)

    # the same rotation expressed as XYZ euler must land on the same gaussian
    s.geometry.set_rotation(euler_deg=[90, 0, 0], indices=[1])
    assert np.allclose(rodrigues_to_mat_batch(g.rotation[1:2])[0], R, atol=1e-6)

    # a delta rotation about world Z composes on top of the current one:
    # R_new = R_delta @ R (+90 deg about X, then +90 deg about Z)
    before = rodrigues_to_mat_batch(g.rotation[1:2])[0]
    s.geometry.set_rotation(quaternion=[np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)],
                            indices=[1], delta=True)
    Rd = rodrigues_to_mat_batch(g.rotation[1:2])[0]
    Rz = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert np.allclose(Rd, Rz @ before, atol=1e-6)


def test_quaternion_helpers_roundtrip_and_normals():
    """mat_to_quat_batch must return wxyz; estimate_normal must take a column."""
    from gsblender.core.gaussian import GaussianObject, mat_to_quat_batch, rodrigues_to_mat_batch
    from gsblender.core.mathutils import euler_zyx_deg

    rng = np.random.default_rng(0)
    from gsblender.core.gaussian import matrix_to_quat_wxyz, quat_wxyz_to_matrix

    Rs = np.stack([euler_zyx_deg(rng.uniform(-180, 180, 3)) for _ in range(200)])
    # mat_to_quat_batch pairs with the transposed helper, like scipy
    q = mat_to_quat_batch(Rs)
    assert np.allclose(rodrigues_to_mat_batch(q), Rs, atol=1e-6)
    # the physics-convention helpers round-trip directly
    q = matrix_to_quat_wxyz(Rs)
    assert np.allclose(quat_wxyz_to_matrix(q), Rs, atol=1e-6)

    # a gaussian flattened along local z: R = 180 deg about X sends local z -> -y
    n = 4
    rot = np.tile([0.0, 1.0, 0.0, 0.0], (n, 1))
    g = GaussianObject("n", position=np.zeros((n, 3), np.float32), rotation=rot,
                       scale=np.tile([1.0, 1.0, 0.01], (n, 1)).astype(np.float32),
                       opacity=np.ones(n, np.float32), sh_dc=np.zeros((n, 3), np.float32),
                       sh_rest=np.zeros((n, 45), np.float32))
    assert np.allclose(np.abs(g.estimate_normal()), [0, 0, 1], atol=1e-6)


def test_transform_region_accepts_euler_and_axis_angle(sdk):
    g = sdk.session.get()
    sdk.create_region("whole", indices=list(range(g.count)))
    before = g.position.copy()
    sdk.transform_region("whole", rotation_deg=[0, 0, 90])       # XYZ euler
    assert sdk.session.get().position is not None
    moved = not np.allclose(before, g.position)
    sdk.transform_region("whole", rotation_deg=[0, 0, 1, 90])    # axis + angle
    assert moved
    try:
        sdk.transform_region("whole", rotation_deg=[1, 2])
    except GSBlenderError:
        pass
    else:
        raise AssertionError("a malformed rotation must be rejected")


def test_estimate_albedo_runs(sdk):
    g = sdk.session.get()
    sdk.create_region("all", indices=list(range(g.count)))
    sdk.focus_object()
    out = sdk.estimate_albedo(region_id="all")
    # ME-28 writes only the points its multi-view pass saw; the rest keep their
    # albedo instead of being filled with an unobserved guess
    assert out["updated"] + out["unobserved"] == g.count
    assert out["updated"] > 0
    assert out["method"] == "delit_multiview"


# --------------------------------------------------------------- regions / HC
def test_region_creation_is_undoable(sdk):
    g = sdk.session.get()
    assert sdk.create_region("handle", indices=list(range(6000, 7500)))["count"] == 1500
    labels_before = list(sdk.session.regions["probe"].labels)
    assert "handle" in labels_before
    sdk.undo_action()
    assert "handle" not in sdk.session.regions["probe"].labels
    sdk.redo_action()
    assert "handle" in sdk.session.regions["probe"].labels


def test_material_undo_keeps_regions(sdk):
    g = sdk.session.get()
    sdk.create_region("handle", indices=list(range(6000, 7500)))
    metallic = g.metallic.copy()
    sdk.set_metallic(0.95, region_id="handle")
    sdk.undo_action()
    assert np.allclose(g.metallic, metallic)
    assert "handle" in sdk.session.regions["probe"].labels


def test_too_many_regions_are_set_for_fresh(sdk):
    """A region set that does not belong to the object must never be reused."""
    from gsblender.selection.regions import RegionSet

    sdk.session.regions["probe"] = RegionSet(sdk.session, "some_other_object")
    sdk.create_region("x", indices=[1, 2, 3])
    assert sdk.session.regions["probe"].object_id == "probe"


# --------------------------------------------------------------- camera frame
def test_camera_basis_is_the_blender_one():
    """look_at must give a Blender camera: +X right, +Y up, -Z forward."""
    from gsblender.core.mathutils import look_at, perspective

    eye, target = np.array([0.0, -4, 0]), np.zeros(3)
    up_w = np.array([0.0, 0, 1])
    vm = look_at(eye, target, up_w)
    R = vm[:3, :3]
    fwd = (target - eye) / np.linalg.norm(target - eye)

    # rows are the camera axes in world space; a world vector v seen through
    # the matrix (R @ v) must land on the matching camera axis
    assert np.allclose(R @ fwd, [0, 0, -1], atol=1e-9)        # looks down -Z
    assert np.allclose(R @ up_w, [0, 1, 0], atol=1e-9)        # +Y is up
    assert np.allclose(R @ np.array([1.0, 0, 0]), [1, 0, 0], atol=1e-9)  # +X is right
    assert np.allclose(np.cross(R[0], R[1]), R[2], atol=1e-9)  # right x up = back

    # ... and that is what the projection does: a point to the camera's right
    # and above the target lands right of, and above, the image centre
    f = np.asarray(perspective(60, 100, 100))[0, 0]
    t = R @ (0.3 * R[0] + 0.3 * R[1]) + vm[:3, 3]
    assert t[2] < 0                                            # in front of the camera
    uu = (f * t[0] / -t[2] * 0.5 + 0.5) * 100                   # +x -> right of centre
    vv = (0.5 - f * t[1] / -t[2] * 0.5) * 100                   # +y -> above centre (row < H/2)
    assert uu > 55 and vv < 45


def test_rasterizer_puts_world_up_at_the_top():
    """Image rows must grow downward: higher world z -> smaller row index."""
    import copy

    from gsblender.agent_interface.python_sdk import GSBlender
    from gsblender.perception.gaussian_raster import rasterize

    ply = REPO / "data" / "3DGS" / "kettle_iter30000.ply"
    if not ply.exists():
        pytest.skip("sample asset not available")
    sdk = GSBlender(workdir="/tmp/gsb-test-rows")
    sdk.load_asset(str(ply), name="k")
    sdk.focus_object()
    cam = sdk.session.views.get_camera()
    g = sdk.session.get("k")
    z = g.position[:, 2]

    def rows_of(sel):
        h = copy.copy(g)
        for f in ("position", "rotation", "scale", "opacity", "sh_dc", "sh_rest", "deleted"):
            v = getattr(g, f)
            if v is not None:
                setattr(h, f, v[sel])
        out = rasterize(h, cam.viewmatrix, cam.projection, cam.width, cam.height)
        return np.nonzero((out.alpha > 0.5).any(1))[0]

    top, bottom = rows_of(z > 0.3), rows_of(z < -0.1)
    assert top.size and bottom.size
    assert top.min() < bottom.min()          # world up is near row 0 (the top)
    assert top.mean() < bottom.mean()


# ------------------------------------------------------------ P3 regressions
def test_split_region_connects_members(asset):
    """split_region used to return one piece per gaussian (members were never
    linked: _region_knn only returned neighbours *outside* the selection)."""
    from gsblender.agent_interface.python_sdk import GSBlender

    sdk = GSBlender(workdir="/tmp/gsb-test-split")
    sdk.session.objects["probe"] = asset
    sdk.session.active_object = "probe"
    idx = list(range(asset.count))
    sdk.create_region("all", indices=idx)
    out = sdk.split_region("all")
    # the fixture is a sphere shell plus a separate handle torus: exactly the
    # two parts, 6000 + 1500 gaussians (not 7500 singles)
    assert sorted(out["sizes"], reverse=True) == [6000, 1500]


def test_surface_graph_default_k_does_not_replace_requested_graph(asset):
    """build_surface_graph(..., k=8) then graph() must answer with the k=8
    graph; a later default-k build must point the domain entry at its own."""
    from gsblender.agent_interface.python_sdk import GSBlender

    sdk = GSBlender(workdir="/tmp/gsb-test-graph")
    sdk.session.objects["probe"] = asset
    sdk.session.active_object = "probe"
    sdk.build_surface_graph()                          # default graph
    sdk.build_surface_graph(k=8)                       # explicit request
    assert sdk.session.surface.graph().k == 8
    sdk.build_surface_graph()                          # cached default, must win
    assert sdk.session.surface.graph().k != 8


def test_knn_is_exact_on_a_large_cloud():
    """knn used to thin each neighbourhood to 400 hashed candidates and stop
    at the first pass with k candidates; on a 70k-point cloud that lost true
    neighbours.  It must now return the true k nearest, whatever the size."""
    from gsblender.core import pointcloud

    rng = np.random.default_rng(0)
    pts = rng.normal(size=(70000, 3)) * 3.0
    sel = rng.choice(len(pts), 300, replace=False)
    idx, dist = pointcloud.knn(pts, pts[sel], 8)
    ref, ref_d = pointcloud._knn_exact(pts, pts[sel], 8, exclude_self=False)
    assert np.array_equal(idx, ref)
    assert np.allclose(dist, ref_d, atol=1e-9)


def test_coverage_validates_resolution(asset):
    from gsblender.agent_interface.python_sdk import GSBlender
    from gsblender.core.results import GSBlenderError

    sdk = GSBlender(workdir="/tmp/gsb-test-cov")
    sdk.session.objects["probe"] = asset
    sdk.session.active_object = "probe"
    with pytest.raises(GSBlenderError):
        sdk.get_view_coverage("probe", resolution=4097)


def test_compressed_exr_raises_outside_blender(tmp_path):
    """Compressed EXRs are decoded by Blender's loader when available; the
    built-in reader must refuse them instead of returning garbage."""
    import struct

    from gsblender import perception

    if getattr(perception.image_io, "_read_image_via_blender")(tmp_path / "none.exr") is not None:
        pytest.skip("running inside Blender")
    header = bytearray(struct.pack("<i", 20000630) + b"\x02\x00\x00\x00")

    def attr(name, typ, data):
        header.extend(name.encode() + b"\x00" + typ.encode() + b"\x00")
        header.extend(struct.pack("<I", len(data)) + data)

    attr("channels", "chlist", b"R\x00" + struct.pack("<iB3xii", 2, 0, 1, 1) + b"\x00")
    attr("compression", "compression", bytes([3]))
    attr("dataWindow", "box2i", struct.pack("<iiii", 0, 0, 7, 7))
    attr("displayWindow", "box2i", struct.pack("<iiii", 0, 0, 7, 7))
    attr("lineOrder", "lineOrder", bytes([0]))
    attr("type", "string", b"scanlineimage\x00")
    header += b"\x00"
    p = tmp_path / "zip.exr"
    p.write_bytes(bytes(header) + b"\x00" * 8)
    with pytest.raises(NotImplementedError):
        read_exr(p)


def test_visibility_only_counts_match_the_full_raster():
    """The coverage fast path must not invent or drop visible gaussians on
    the real asset (outside Blender it is a local check on the sample)."""
    from gsblender.agent_interface.python_sdk import GSBlender
    from gsblender.perception.gaussian_raster import rasterize

    ply = REPO / "data" / "3DGS" / "kettle_iter30000.ply"
    if not ply.exists():
        pytest.skip("sample asset not available")
    sdk = GSBlender(workdir="/tmp/gsb-test-vis")
    sdk.load_asset(str(ply), name="k")
    sdk.focus_object()
    cam = sdk.session.views.get_camera()
    g = sdk.session.get("k")
    full = rasterize(g, cam.viewmatrix, cam.projection, 128, 128)
    fast = rasterize(g, cam.viewmatrix, cam.projection, 128, 128, visibility_only=True)
    full_v, fast_v = full.visible_counts > 0, fast.visible_counts > 0
    # everything the full raster sees is seen by the fast path, and it adds
    # only border cases (a few hundred of 338k)
    assert not (full_v & ~fast_v).any()
    assert (fast_v & ~full_v).sum() < 0.01 * g.count


# ---------------------------------------------------- surface orientation repair
def _orientation_scene():
    """Shell with analytic outward normals, of which a patch is flipped."""
    rng = np.random.default_rng(7)
    d = rng.normal(size=(4000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    normals = d.astype(np.float32)
    normals[:1500] *= -1  # two connected flipped caps
    return d.astype(np.float32), normals


def _sdk_for_normals(sdk, pos, normals):
    g = sdk.session.get()
    n = len(pos)
    n_old = g.count
    g.position = pos.copy()
    g.normal = normals.copy()
    for f in ("rotation", "scale", "opacity"):
        setattr(g, f, getattr(g, f)[:min(n, n_old)])
    g.deleted = np.zeros(n, dtype=bool)
    g.selected = np.ones(n, dtype=bool)
    return g


def _smooth_cone(pos, normals, half_angle_deg=55.0):
    """Normals tilted by a *continuous* angle around varying axes.

    Each normal is rotated about an axis perpendicular to it, so the cones of
    neighbouring points overlap: the vectors are coherent.  Averaging them
    still produces short, sign-drifting means (the old check's blind spot).
    """
    rng = np.random.default_rng(3)
    axis = rng.normal(size=(len(pos), 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    perp = np.cross(normals, axis)
    perp /= np.maximum(np.linalg.norm(perp, axis=1, keepdims=True), 1e-6)
    a = np.deg2rad(half_angle_deg) * rng.uniform(0.0, 1.0, len(pos))[:, None]
    out = np.cos(a) * normals + np.sin(a) * perp
    return out.astype(np.float32)


def dots_shape(nb):
    return nb.shape + (3,)


def test_detect_surface_inconsistency_ignores_smooth_cone(sdk):
    """Normals spread over a wide cone used to average to a sign-drifted vector.

    A per-vertex mean reported disagreements on a surface where most
    neighbours actually agree; counting disagreeing *edges* must not.
    """
    pos, nrm = _orientation_scene()
    cone = _smooth_cone(pos, nrm)
    _sdk_for_normals(sdk, pos, cone)
    r = sdk.detect_surface_inconsistency(object_id="probe")
    from gsblender.core.pointcloud import knn

    nb, _ = knn(pos, pos, 8)
    dots = np.einsum("nkd,nkd->nk", cone[np.maximum(nb, 0)], np.broadcast_to(cone[:, None, :], dots_shape(nb)))
    dots = np.where(nb >= 0, dots, 1.0)
    true_majority = float(np.mean((dots < 0).sum(axis=1) * 2 > (nb >= 0).sum(axis=1)))
    assert r["ratio"] == pytest.approx(true_majority), r
    old_rule = float(np.mean(dots.mean(axis=1) < 0))
    assert old_rule > 0.1  # the mean-based rule this replaced was wrong here


def test_repair_surface_orientation_fixes_patches_and_undoes(sdk):
    """The repair used to vote with the point's own normal, so it never settled."""
    pos, nrm = _orientation_scene()
    _sdk_for_normals(sdk, pos, nrm)
    before = sdk.detect_surface_inconsistency(object_id="probe")["ratio"]
    assert before > 0.3
    r = sdk.repair_surface_orientation(object_id="probe")
    assert r["fixed"] > 0
    after = sdk.detect_surface_inconsistency(object_id="probe")["ratio"]
    assert after < 0.01, (before, after)
    sdk.undo_action()
    assert sdk.detect_surface_inconsistency(object_id="probe")["ratio"] == pytest.approx(before)
    sdk.redo_action()
    assert sdk.detect_surface_inconsistency(object_id="probe")["ratio"] < 0.01


def test_normals_repaired_by_region_do_not_depend_on_the_active_object(sdk):
    """``region_id`` alone used to resolve the active object instead of the region's."""
    pos, nrm = _orientation_scene()
    from gsblender.core.gaussian import GaussianObject

    n = len(pos)
    g = GaussianObject(
        "probe", position=pos, rotation=np.tile(np.array([[1.0, 0, 0, 0]], np.float32), (n, 1)),
        scale=np.full((n, 3), 0.02, np.float32), opacity=np.full(n, 0.9, np.float32),
        sh_dc=np.zeros((n, 3), np.float32), sh_rest=np.zeros((n, 45), np.float32),
        albedo=np.full((n, 3), 0.6, np.float32), roughness=np.full(n, 0.6, np.float32),
        metallic=np.zeros(n, np.float32),
    )
    g.normal = nrm
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    sdk.create_region("cap", indices=np.arange(1500), object_id=g.name)
    sdk.session.active_object = None  # the region must name its own object
    # alternate the orientation inside the cap so neighbours disagree; a
    # whole cap flipped as a block is self-consistent and nothing to repair
    nrm_alt = np.asarray(g.normal).copy()
    nrm_alt[::2] *= -1
    g.normal = nrm_alt.astype(np.float32)
    r = sdk.repair_surface_orientation(region_id="cap")
    assert r["fixed"] > 0, r


def test_undo_of_a_region_operation_restores_only_its_object(sdk):
    """Renaming a region is undoable, and the undo never rolls back another
    object's region set: the record names the object it changed."""
    from conftest import make_scene

    sdk.create_region("a", indices=list(range(0, 3000)), object_id="probe")
    sdk.create_region("b", indices=list(range(3000, 6000)), object_id="probe")
    other = make_scene(seed=3)
    other.name = "other"
    sdk.session.objects["other"] = other
    sdk.session.selection.masks["other"] = np.ones(other.count, dtype=bool)
    sdk.create_region("kept", indices=list(range(0, 1000)), object_id="other")
    sdk.rename_region("a", "a1")
    sdk.undo_action()
    live = sdk.session.regions["probe"]
    assert sorted(live.material) == ["a", "b"]
    assert "kept" in sdk.session.regions["other"].material
    sdk.redo_action()
    assert sorted(sdk.session.regions["probe"].material) == ["a1", "b"]
    # a record carries only its own object's set
    rec = [r for r in sdk.session.actions.records if r.action == "rename_region"][-1]
    assert list(rec.details["_regions_all"]) == ["probe"]


def test_split_merge_delete_are_undoable(sdk):
    sdk.create_region("a", indices=list(range(0, 4000)), object_id="probe")
    sdk.select_gaussians_by_bounds(min_corner=(-5.0, -5.0, -0.01), max_corner=(5.0, 5.0, 0.01))
    sdk.split_region("a", "position", num_parts=2)
    assert sorted(sdk.session.regions["probe"].material) == ["a.1", "a.2"]
    sdk.undo_action()
    assert list(sdk.session.regions["probe"].material) == ["a"]
    sdk.merge_regions(["a"], "whole")
    sdk.undo_action()
    assert "a" in sdk.session.regions["probe"].material
    sdk.delete_region("a")
    sdk.undo_action()
    assert "a" in sdk.session.regions["probe"].material
def test_a_parameter_constraint_judges_later_edits(sdk):
    """ME-20 stores a range; the next edit that writes the field is refused
    for it -- on the rows the range covers, not on every row of the object."""
    from gsblender.core.results import ValidationError

    sdk.create_region("all", indices=list(range(0, 6000)), object_id="probe")
    sdk.create_region("handle", indices=list(range(6000, 7500)), object_id="probe")
    sdk.set_parameter_constraint("roughness", 0.2, 0.8, region_id="all", apply=False)
    with pytest.raises(ValidationError) as excinfo:
        sdk.set_roughness(1.4, region_id="all")
    assert excinfo.value.code == "param_out_of_range"
    assert "a range set on" in str(excinfo.value)
    assert sdk.set_roughness(0.5, region_id="all")["roughness"] == pytest.approx(0.5, abs=1e-5)
    # a range on the handle does not judge the shell
    sdk.set_parameter_constraint("metallic", 0.6, 1.0, region_id="handle", apply=False)
    assert sdk.set_metallic(0.1, region_id="all")["metallic"] == pytest.approx(0.1, abs=1e-5)
    with pytest.raises(ValidationError):
        sdk.set_metallic(0.1, region_id="handle")
    sdk.set_operation_constraints(reset=True)


def test_the_http_api_tells_a_client_which_kind_of_failure_it_hit(sdk):
    """A misspelled object name came back as 400, the same status as a malformed
    body, and a wrong argument name as 400 too: an HTTP client could not tell
    "fix your object_id" from "fix your JSON" from "the server broke"."""
    from gsblender.agent_interface.http_api import GSBlenderHTTP
    from gsblender.agent_interface.python_sdk import TOOL_SPECS

    api = GSBlenderHTTP(sdk=sdk)
    code, payload = api.dispatch("POST", "/tools/get_object_info", {"object_id": "nope"})
    assert code == 404 and payload["success"] is False and "not found" in payload["error"]
    assert payload["plan_id"] == TOOL_SPECS["get_object_info"]["id"]  # the catalogue id is kept
    code, payload = api.dispatch("POST", "/tools/set_roughness", {"roughness": "high"})
    assert code == 400 and payload["required_arguments"] == ["roughness"]
    code, payload = api.dispatch("POST", "/tools/create_region", {"object_id": "probe"})
    assert code == 400 and payload["required_arguments"] == ["region_id"]
    assert "region_id" in payload["example"]
    code, payload = api.dispatch("POST", "/tools/nope", {})
    assert code == 404 and "GET /tools" in payload["hint"]
    # the catalogue says up front what a body needs
    code, payload = api.dispatch("GET", "/tools/set_roughness", None)
    assert code == 200 and payload["tool"]["required_arguments"] == ["roughness"]
    code, payload = api.dispatch("GET", "/tools", None)
    assert code == 200 and all("example" in t for t in payload["tools"])
    # a well-formed call still succeeds and reports the same envelope
    code, payload = api.dispatch("POST", "/tools/get_material", {})
    assert code == 200 and payload["success"] and payload["plan_id"] == TOOL_SPECS["get_material"]["id"]
    # a destructive call can be judged before it is run, and the run is skipped
    before = sdk.get_gaussian_count()["gaussian_count"]
    code, payload = api.dispatch("POST", "/tools/delete_gaussians/dry_run", {"indices": [0, 1, 2]})
    assert code == 200 and payload["dry_run"] is True
    assert payload["result"]["requires_approval"] is True and payload["result"]["affected"] == 3
    assert sdk.get_gaussian_count()["gaussian_count"] == before
    code, payload = api.dispatch("POST", "/tools/delete_gaussians/nope", {"indices": [0]})
    assert code == 400 and "dry_run" in payload["hint"]


def test_the_http_api_answers_with_the_same_envelope_when_it_fails(sdk):
    """A failed call answered ``{success: false, error}`` and dropped every other
    envelope key (10.2), so an HTTP client had to branch on the status code to
    know whether ``action_id`` / ``state_version`` existed at all."""
    from gsblender.agent_interface.http_api import GSBlenderHTTP

    api = GSBlenderHTTP(sdk=sdk)
    code, payload = api.dispatch("POST", "/tools/set_roughness", {"roughness": "high"})
    assert code == 400
    assert {"success", "action", "plan_id", "result", "artifacts", "warnings", "state_version",
            "error", "error_code"} <= set(payload)
    assert payload["error_code"] == "bad_argument" or payload["error_code"] is None
    # a missing approval says how to get one
    code, payload = api.dispatch("POST", "/tools/delete_gaussians", {"indices": [0, 1, 2]})
    assert code == 403 and payload["error_code"] == "approval_required"
    assert "request_action_approval" in payload["hint"]
    # a finished redo is a conflict, not a server error
    code, payload = api.dispatch("POST", "/tools/redo_action", {})
    assert code == 409
    # ... and once granted the same tool goes through
    token = sdk.request_action_approval("delete_gaussians", approve=True)["token"]
    code, payload = api.dispatch("POST", "/tools/execute_action",
                                 {"action": "delete_gaussians", "args": {"indices": [0, 1, 2]},
                                  "approval": token})
    assert code == 200 and payload["success"] and payload["result"]["accepted"] is True


def test_region_annotations_explain_what_kind_of_file_they_got(sdk):
    """``import_region_annotations("out.bin")`` answered ``count_mismatch:
    out.bin describes None gaussians`` -- the file was an export of an earlier
    tool in the sweep, not annotations at all."""
    from gsblender.core.results import GSBlenderError

    sdk.create_region("top", indices=list(range(0, 3000)), object_id="probe")
    out = sdk.export_region_annotations("annotations.json")
    assert out["regions"] == 1 and Path(out["path"]).exists()
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.import_region_annotations("missing.json")
    assert excinfo.value.code == "not_found" and "export_region_annotations" in str(excinfo.value)
    junk = Path("notes.bin")
    junk.write_text("not json")
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.import_region_annotations(str(junk))
    assert excinfo.value.code == "bad_format"
    Path("empty.json").write_text("{}")
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.import_region_annotations("empty.json")
    assert excinfo.value.code == "bad_format" and "regions" in str(excinfo.value)
    # the round trip still restores the region
    sdk.delete_region("top", object_id="probe")
    assert sdk.import_region_annotations("annotations.json")["restored"] == ["top"]
    assert sdk.get_region_info("top", object_id="probe")["count"] == 3000
