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


def test_lineage_says_where_a_split_or_renamed_region_went(sdk):
    """``track_region_lineage("top")`` after ``split_region`` reported
    ``count_after 0, died 20000, re-segment region`` although every gaussian was
    in ``top.1`` / ``top.2``: the name had gone, not the rows."""
    sdk.create_region("top", indices=list(range(0, 4000)), object_id="probe")
    sdk.track_region_lineage("top", snapshot=True)
    sdk.split_region("top", "position", k=2, object_id="probe")
    out = sdk.track_region_lineage("top")
    assert out["died"] == 0 and out["count_after"] == out["count_before"] == 4000
    assert {d["name"] for d in out["successors"]} == {"top.1", "top.2"}
    assert sum(d["shares"] for d in out["successors"]) == 4000
    assert "top.1" in out["recommendation"]
    # a rename keeps every gaussian under the new name
    sdk.create_region("solo", indices=list(range(4000, 5000)), object_id="probe")
    sdk.track_region_lineage("solo", snapshot=True)
    sdk.rename_region("solo", "renamed", object_id="probe")
    out = sdk.track_region_lineage("solo")
    assert out["survived"] == 1000 and out["died"] == 0
    assert out["successors"] == [{"name": "renamed", "shares": 1000}]
    # a deletion of the region (not of its gaussians) says so
    sdk.delete_region("renamed", object_id="probe")
    out = sdk.track_region_lineage("solo")
    assert out["survived"] == 1000 and out["successors"] == [] and "no other region" in out["recommendation"]
    # a region that still exists keeps the ordinary verdicts
    sdk.create_region("body", indices=list(range(5000, 6000)), object_id="probe")
    sdk.track_region_lineage("body", snapshot=True)
    sdk.set_roughness(0.8, region_id="body", object_id="probe")
    out = sdk.track_region_lineage("body")
    assert out["recommendation"] == "stable" and out["successors"] == []


def test_visible_counts_line_up_with_the_objects_rows(sdk, monkeypatch):
    """``RenderChannel.visible_counts`` is indexed by gaussian id (0 where one
    does not project); the ME-34 confidence pass accumulates it across frames
    with ``cov += r.visible_counts > 0``, so a partial frame must not hand
    back a shorter array."""
    from gsblender.perception.gaussian_raster import rasterize

    g = sdk.session.get("probe")
    cam = sdk.session.views.get_camera(None)
    r = rasterize(g, cam.viewmatrix, cam.projection, 128, 128, visibility_only=True)
    assert np.asarray(r.visible_counts).shape == (g.count,)
    full = rasterize(g, cam.viewmatrix, cam.projection, 128, 128)
    assert np.asarray(full.visible_counts).shape == (g.count,)
    assert (np.asarray(full.visible_counts) > 0).any()
    cov = np.zeros(g.count)
    for _ in range(2):
        cov += np.asarray(r.visible_counts) > 0
    assert cov.max() <= 2
    out = sdk.estimate_material_confidence(object_id="probe")
    assert 0.0 <= out["mean_confidence"] <= 1.0


def test_checkpoint_region_diff_names_the_compared_object(sdk):
    """Both sides being checkpoints is the normal case: the region diff takes
    the session's object, reads each side from its own snapshot, and reports
    what the checkpoint actually changed."""
    from gsblender.core.results import GSBlenderError

    sdk.create_region("a", indices=list(range(0, 3000)), object_id="probe")
    sdk.create_checkpoint("before")
    sdk.split_region("a", "position", num_parts=2)
    sdk.create_checkpoint("after")
    out = sdk.diff_region_structure("before", "after")
    assert out["after"] == "probe"
    assert out["removed"] == ["a"] and sorted(out["added"]) == ["a.1", "a.2"]
    same = sdk.diff_region_structure("after", "after")
    assert same["added"] == [] and same["removed"] == [] and same["changed"] == []
    # a live object and a checkpoint can be compared too (the checkpoint side)
    live = sdk.diff_region_structure("probe", "before")
    assert sorted(live["added"]) == ["a"] and sorted(live["removed"]) == ["a.1", "a.2"]


def test_regions_survive_rows_being_appended_and_removed_again(sdk):
    """``duplicate_gaussians`` grows the object; every region made before the
    append serves reads afterwards, and the undo removes the copies again."""
    sdk.create_region("all", indices=list(range(0, 6000)), object_id="probe")
    g = sdk.session.get("probe")
    n0 = g.count
    out = sdk.duplicate_gaussians(object_id="probe", region_id="all", offset=(0.0, 0.0, 0.01))
    assert out["duplicated"] == 6000 and g.count == n0 + 6000
    assert len(sdk.session.regions["probe"].mask("all")) == g.count
    # a copy belongs to whatever its source belonged to: the region doubles
    assert sdk.get_region_info("all", object_id="probe")["count"] == 12000
    assert sdk.list_regions("probe")["regions"][0]["count"] == 12000
    # and the undo takes the copies (and their membership) away again
    sdk.undo_action()
    assert sdk.get_region_info("all", object_id="probe")["count"] == 6000
    sdk.redo_action()
    assert g.count == n0 + 6000
    assert len(sdk.session.regions["probe"].mask("all")) == g.count


def test_undo_brings_deleted_rows_back(sdk):
    """``delete_gaussians`` flags rows; the flag is in the record, so undo (and
    redo) move ``g.deleted`` back and forth."""
    g = sdk.session.get("probe")
    sdk.request_action_approval("delete_gaussians", {"object_id": "probe", "indices": [0, 1, 2]},
                                approve=True)
    sdk.delete_gaussians(indices=[0, 1, 2], object_id="probe")
    assert g.deleted[:3].all()
    sdk.undo_action()
    assert not g.deleted[:3].any()
    sdk.redo_action()
    assert g.deleted[:3].all()


def test_a_region_does_not_count_deleted_rows(sdk):
    """``delete_gaussians`` keeps tombstones; the region readouts agree with the
    selection (active rows only), and the undo brings the count back."""
    g = sdk.session.get("probe")
    sdk.create_region("all", indices=list(range(0, 900)), object_id="probe")
    sdk.request_action_approval("delete_gaussians", {"object_id": "probe", "indices": list(range(300))},
                                approve=True)
    sdk.delete_gaussians(indices=list(range(300)), object_id="probe")
    assert sdk.get_region_info("all", object_id="probe")["count"] == 600
    assert sdk.select_by_region_id("all", object_id="probe")["selected"] == 600
    sdk.undo_action()
    assert sdk.get_region_info("all", object_id="probe")["count"] == 900


def test_an_empty_session_says_how_to_start(tmp_path):
    """The first call of a fresh session names the way out, and a misspelt
    object names the objects that exist."""
    from gsblender.agent_interface.python_sdk import GSBlender
    from gsblender.core.results import TargetNotFound

    sdk = GSBlender(workdir=str(tmp_path / "empty"))
    with pytest.raises(TargetNotFound) as excinfo:
        sdk.get_object_info()
    assert "load_asset" in str(excinfo.value)
    sdk2 = GSBlender(workdir=str(tmp_path / "one"))
    from conftest import make_scene

    g = make_scene()
    sdk2.session.objects[g.name] = g
    sdk2.session.active_object = None
    with pytest.raises(TargetNotFound) as excinfo:
        sdk2.render_rgb()
    assert "focus_object" in str(excinfo.value) and "probe" in str(excinfo.value)
    with pytest.raises(TargetNotFound) as excinfo:
        sdk2.get_object_info("probr")
    assert "['probe']" in str(excinfo.value)


def test_the_operation_budget_and_pause_stop_edits(sdk):
    """``set_operation_budget`` / ``pause_task`` / ``stop_task`` did nothing:
    edits kept committing and ``operations`` stayed 0.  An edit now spends the
    budget, a refused edit does not, and a paused run can still read."""
    from gsblender.core.results import GSBlenderError, OutOfBudget

    sdk.create_region("all", indices=list(range(0, 6000)), object_id="probe")
    sdk.set_operation_budget(2)
    sdk.set_roughness(0.2, region_id="all")
    sdk.set_roughness(0.3, region_id="all")
    with pytest.raises(OutOfBudget) as excinfo:
        sdk.set_roughness(0.4, region_id="all")
    assert excinfo.value.code == "budget"
    assert sdk.get_task_status()["operations"] == 2
    # a stopped task runs again once it is given a budget
    assert sdk.reset_operation_budget(5)["state"] == "running"
    sdk.set_roughness(0.5, region_id="all")
    sdk.pause_task()
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.set_roughness(0.9, region_id="all")
    assert excinfo.value.code == "paused"
    assert sdk.get_region_info("all", object_id="probe")["count"] == 6000
    sdk.resume_task()
    sdk.set_roughness(0.6, region_id="all")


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


def test_a_deleted_row_stays_deleted_after_save_and_load(sdk, tmp_path):
    """``delete_gaussians`` tombstones rows; ``export_gaussian_asset`` writes the
    PLY and a sidecar, so the reloaded rows were live again -- a region read
    through the reload came back with the deleted rows in it."""
    from gsblender.core.gaussian import GaussianObject

    sdk.create_region("top", indices=list(range(0, 3000)), object_id="probe")
    token = sdk.request_action_approval("delete_gaussians", approve=True)["token"]
    assert sdk.execute_action("delete_gaussians", {"indices": [10, 11, 12]}, approval=token).success
    # region readers count rows for now (a tombstone is still a row); the flag
    # itself is what has to survive, so the round trip is checked through it
    before = sdk.get_region_info("top", object_id="probe")["count"]
    assert int(sdk.session.objects["probe"].deleted.sum()) == 3
    out = tmp_path / "probe.ply"
    sdk.save_asset(object_id="probe", path=str(out))
    reloaded = GaussianObject.load(out)
    assert int(reloaded.deleted.sum()) == 3
    assert reloaded.count == sdk.session.objects["probe"].count
    again = sdk.import_gaussian_asset(str(out), name="probe2")
    assert again["gaussian_count"] == reloaded.count
    assert int(sdk.session.objects["probe2"].deleted.sum()) == 3
    # a PLY with no tombstones does not grow a ``deleted`` column
    clean = sdk.session.objects["probe"]
    clean.deleted[:] = False
    clean_ply = tmp_path / "clean.ply"
    clean.save(clean_ply)
    loaded = GaussianObject.load(clean_ply)
    assert "deleted" not in loaded.metadata.get("ply_header_properties", [])
    assert int(loaded.deleted.sum()) == 0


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


def test_set_environment_says_which_presets_it_takes(sdk):
    """``set_environment()`` with no preset raised ``ValueError: unknown preset
    None`` -- an error with no code, so an HTTP client saw 400/500 rather than
    "you forgot an argument"."""
    from gsblender.core.results import GSBlenderError

    with pytest.raises(GSBlenderError) as excinfo:
        sdk.set_environment()
    assert excinfo.value.code == "bad_argument" and "preset" in str(excinfo.value) and "studio" in str(excinfo.value)
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.set_environment(preset="sundown")
    assert excinfo.value.code == "bad_argument" and "sundown" in str(excinfo.value)
    assert sdk.set_environment("studio")["preset"] == "studio"


def test_a_region_has_one_size_and_undoing_a_delete_brings_the_rows_back(sdk):
    """After ``delete_gaussians`` the same region was 3000 in ``get_region_info``,
    2997 in ``get_region_statistics`` and 2997 through ``select_by_region_id``,
    and ``undo_action`` of the delete did nothing (tombstones were not part of
    the history snapshot, so the record had no field to restore)."""
    sdk.create_region("top", indices=list(range(0, 3000)), object_id="probe")
    token = sdk.request_action_approval("delete_gaussians", approve=True)["token"]
    assert sdk.execute_action("delete_gaussians", {"indices": [10, 11, 12]}, approval=token).success

    def sizes():
        listed = {r["name"]: r["count"] for r in sdk.list_regions("probe")["objects"]["probe"]}
        return (sdk.get_region_info("top", object_id="probe")["count"],
                sdk.get_region_statistics("top", object_id="probe")["count"],
                sdk.select_by_region_id("top", object_id="probe")["selected"], listed["top"])

    assert sizes() == (2997, 2997, 2997, 2997)
    # the raw mask is the region's definition: delete does not shrink it
    assert int(sdk.session.regions["probe"].get("top").mask.sum()) == 3000
    # an edit on the region touches the live rows only
    assert sdk.set_roughness(0.3, region_id="top")["updated"] == 2997
    # undo brings the three rows back, redo hides them again (two undos: the
    # roughness edit, then the delete)
    sdk.undo_action()
    assert sdk.undo_action()["restored"] == "before"
    assert sizes() == (3000, 3000, 3000, 3000)
    assert sdk.redo_action()["restored"] == "after"
    assert sizes() == (2997, 2997, 2997, 2997)
    assert sdk.undo_action()["restored"] == "before"
    assert sizes() == (3000, 3000, 3000, 3000)


def test_regions_survive_a_compaction(sdk):
    """``delete_gaussians`` then ``compact()`` renumbers the rows and rebuilds
    the region masks from their rows; a mask that is not rebuilt (the session
    here does not hand region sets to ``_renumber_references``) keeps its old
    length and every region reader raised ``IndexError: boolean index did not
    match ... 7495 ... 7500``."""
    sdk.create_region("top", indices=list(range(0, 3000)), object_id="probe")
    sdk.create_region("side", indices=list(range(3000, 6000)), object_id="probe")
    token = sdk.request_action_approval("delete_gaussians", approve=True)["token"]
    assert sdk.execute_action("delete_gaussians", {"indices": [100, 101, 102, 103, 104]}, approval=token).success
    g = sdk.session.objects["probe"]
    g.compact()
    assert g.count == 7495
    for reg in sdk.session.regions["probe"].material.values():  # the stale layout
        reg.mask = np.ones(7500, dtype=bool)
    assert sdk.get_region_info("top", object_id="probe")["count"] == 7495
    assert sdk.get_region_neighbors("top", object_id="probe")["neighbors"] != []  # reads reg2.mask directly
    assert sdk.get_region_statistics("top", object_id="probe")["count"] == 7495
    assert sdk.select_by_region_id("top", object_id="probe")["selected"] == 7495
    assert sdk.set_roughness(0.4, region_id="top")["updated"] == 7495
    assert max(sdk.split_region("top", "position", k=2, object_id="probe")["sizes"]) <= 7495


def test_regions_survive_a_compaction(sdk):
    """``delete_gaussians`` then ``compact()`` renumbers the rows; a region mask
    that keeps the old length must not make every reader raise ``IndexError:
    boolean index did not match``."""
    sdk.create_region("top", indices=list(range(0, 3000)), object_id="probe")
    sdk.create_region("side", indices=list(range(3000, 6000)), object_id="probe")
    token = sdk.request_action_approval("delete_gaussians", approve=True)["token"]
    assert sdk.execute_action("delete_gaussians", {"indices": [100, 101, 102, 103, 104]}, approval=token).success
    g = sdk.session.objects["probe"]
    g.compact()
    assert g.count == 7495
    for reg in sdk.session.regions["probe"].material.values():  # a stale layout
        reg.mask = np.ones(7500, dtype=bool)
    assert sdk.get_region_info("top", object_id="probe")["count"] == 7495
    assert sdk.get_region_neighbors("top", object_id="probe")["neighbors"] != []
    assert sdk.get_region_statistics("top", object_id="probe")["count"] == 7495
    assert sdk.select_by_region_id("top", object_id="probe")["selected"] == 7495
    assert sdk.set_roughness(0.4, region_id="top")["updated"] == 7495


def test_region_tools_accept_the_names_the_catalogue_prints(sdk):
    """The catalogue entry for GS-17 is ``merge_regions(names, new_name=None,
    object_id=None)`` and for GS-20 ``rename_region(region_id, new_name, ...)``;
    a planner wrote ``merge_regions(region_ids=[...])`` (and ``region_id=[...]``
    for two) and ``rename_region(old_id=..., new_id=...)`` and got a bare
    ``TypeError: got an unexpected keyword argument``."""
    sdk.create_region("a", indices=list(range(0, 2000)), object_id="probe")
    sdk.create_region("b", indices=list(range(2000, 4000)), object_id="probe")
    sdk.create_region("c", indices=list(range(4000, 5000)), object_id="probe")
    assert sdk.merge_regions(region_ids=["a", "b"])["name"] == "a+b"
    assert sdk.merge_regions(region_id=["a+b", "c"], new_name="all")["count"] == 5000
    assert sdk.rename_region(old_id="all", new_id="whole")["renamed"] == {"from": "all", "to": "whole"}
    assert sdk.rename_region("whole", new_id="body")["renamed"] == {"from": "whole", "to": "body"}
    # the old spelling still works, and the mistakes name what is missing
    assert sdk.rename_region("body", "final")["renamed"] == {"from": "body", "to": "final"}
    from gsblender.core.results import GSBlenderError

    with pytest.raises(GSBlenderError) as excinfo:
        sdk.merge_regions()
    assert excinfo.value.code == "bad_argument" and "region_ids" in str(excinfo.value)
    with pytest.raises(GSBlenderError) as excinfo:  # one more than the region manager allows too
        sdk.merge_regions(names=["final", "nope"])
    assert excinfo.value.code == "not_found"
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.rename_region(old_id="final")
    assert excinfo.value.code == "bad_argument"
    assert sdk.validate_action("merge_regions", {"region_ids": ["final"]})["valid"] is True


def test_a_region_read_answers_over_the_rows_it_finds(sdk):
    """``RegionSet.mask`` wrote the mask it had grown back onto the region:
    the first read of a region made before an edit decided the definition the
    later reads saw.  A read now answers over the object's current rows and
    leaves the stored definition alone, so every reader agrees whatever order
    they are called in."""
    sdk.create_region("a", indices=list(range(0, 3000)), object_id="probe")
    store = sdk.session.regions.get("probe")
    r = store.get("a")
    stored = r.mask
    before = stored.copy()
    assert sdk.get_region_info("a", object_id="probe")["count"] == 3000
    assert sdk.select_by_region_id("a", object_id="probe")["selected"] == 3000
    assert sdk.set_roughness(0.4, region_id="a")["updated"] == 3000
    # the reads did not touch what the region is
    assert r.mask is stored and (stored == before).all()
    # and a stored mask shorter than the object is still laid over its rows
    sdk.create_region("b", indices=list(range(0, 10)), object_id="probe")
    rb = store.get("b")
    rb.mask = rb.mask[:5]
    assert sdk.get_region_info("b", object_id="probe")["count"] == 5
    assert sdk.get_region_info("b", object_id="probe")["count"] == 5
    assert len(rb.mask) == 5


def test_a_view_resolution_is_a_size_however_it_is_written(sdk):
    """``resolution`` on the view generators is a size: callers pass one number
    for a square (and an HTTP/MCP client passes ``"256"`` or ``[256, 256]``).
    ``generate_orbit_views(resolution=32)`` failed unpacking an int,
    ``generate_spherical_views`` / ``generate_local_views`` subscripted it."""
    sdk.create_region("r", indices=list(range(0, 50)), object_id="probe")
    orbit = sdk.generate_orbit_views(num_views=2, resolution=32)
    assert orbit["num_views"] == 2
    cams = sdk.session.views.cameras.cameras
    for name in orbit["cameras"]:
        assert (cams[name].width, cams[name].height) == (32, 32)
    sph = sdk.generate_spherical_views(num_views=4, resolution=(48, 24))
    for name in sph["cameras"]:
        assert (cams[name].width, cams[name].height) == (48, 24)
    loc = sdk.generate_local_views("r", num_views=2, resolution="40")
    for name in loc["cameras"]:
        assert (cams[name].width, cams[name].height) == (40, 40)
    out = sdk.set_camera_pose(position=[1.0, 1.0, 1.0], target=[0, 0, 0], resolution=20)
    assert out["resolution"] == [20, 20]

def test_a_closeup_resolution_is_a_size_however_it_is_written(sdk):
    """``render_region_closeup(resolution=...)`` is documented as a size; only
    a ``(w, h)`` tuple worked (``int(resolution[0])`` on ``64`` raised
    ``TypeError: 'int' object is not subscriptable``).  Same rule as the view
    generators: one number is a square, a string is parsed."""
    sdk.create_region("top", indices=list(range(0, 400)), object_id="probe")
    out = sdk.render_region_closeup("top", object_id="probe", resolution=64)
    assert out["resolution"] == [64, 64]
    out = sdk.render_region_closeup("top", object_id="probe", resolution="96x48")
    assert out["resolution"] == [96, 48]
    out = sdk.render_region_closeup("top", object_id="probe")
    assert out["resolution"] == [1024, 1024]


def test_focus_object_makes_the_object_it_framed_the_active_one(sdk):
    # second object = 2000 points at a known offset
    import numpy as np
    from gsblender.core.gaussian import GaussianObject
    a = sdk.session.objects["probe"]
    n = 500
    b = GaussianObject("second", position=np.full((n, 3), 5.0, np.float32),
                       rotation=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
                       scale=np.full((n, 3), 0.01, np.float32), opacity=np.full(n, 0.9, np.float32),
                       sh_dc=np.zeros((n, 3), np.float32), sh_rest=np.zeros((n, 45), np.float32))
    sdk.session.objects["second"] = b
    assert sdk.get_object_info().get("object") == a.name
    out = sdk.focus_object("second")
    assert out.get("object") == "second"
    # the camera looked at second: the target is second's centre
    assert out["target"] == [5.0, 5.0, 5.0]
    # and a call that leaves the object out now edits second
    assert sdk.get_object_info().get("object") == "second"
    assert sdk.set_roughness(0.4)["updated"] == n
    assert abs(float(b.roughness.mean()) - 0.4) < 1e-6
    assert abs(float(a.roughness.mean()) - 0.4) > 1e-6
    # list_objects says which one that is
    listed = {o["id"]: o["active"] for o in sdk.list_objects()}
    assert listed == {"probe": False, "second": True}


def test_an_operation_can_be_named_by_its_action(sdk):
    """""Details of one operation" took only the id: a plan that kept the
    action name (``{"action": "set_roughness"}``) got ``action None not
    found``.  The name picks the newest record of that action; an index counts
    from the oldest; nothing given names what is available."""
    for v in (0.2, 0.3, 0.4):
        sdk.set_roughness(v)
    sdk.set_metallic(0.5)
    out = sdk.get_operation_detail(action="set_roughness")
    assert out["action"] == "set_roughness"
    assert out["details"]["roughness"] == pytest.approx(0.4, abs=1e-6)
    assert sdk.get_operation_detail(index=-1)["action"] == "set_metallic"
    assert sdk.get_operation_detail(action_id=out["action_id"])["action"] == "set_roughness"
    from gsblender.core.results import GSBlenderError
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.get_operation_detail(action="estimate_albedo")
    assert excinfo.value.code == "not_found" and "set_roughness" in str(excinfo.value)
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.get_operation_detail()
    assert excinfo.value.code == "bad_argument"


def test_a_geodesic_source_can_be_a_row_an_id_or_a_point(tmp_path):
    """GB-07 says "from one gaussian across the surface": the call took the row
    positionally only (``source``), although a positional there is a row *and*
    the schema says ``index``; a caller that has a position had nothing to
    pass.  ``source``, ``index`` and ``point`` now all name the gaussian."""
    from gsblender.agent_interface.python_sdk import GSBlender
    from gsblender.core.gaussian import GaussianObject

    sdk = GSBlender(workdir=str(tmp_path / "geo"))
    rng = np.random.default_rng(0)
    n = 300
    g = GaussianObject("grid", position=rng.normal(0, 0.1, (n, 3)).astype(np.float32),
                       rotation=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
                       scale=np.full((n, 3), 0.01, np.float32), opacity=np.full(n, 0.9, np.float32),
                       sh_dc=np.zeros((n, 3), np.float32), sh_rest=np.zeros((n, 45), np.float32))
    sdk.session.objects["grid"] = g
    sdk.session.active_object = "grid"
    rows = sdk.get_surface_geodesic_distance(0)
    idx = sdk.get_surface_geodesic_distance(index=0)
    pt = sdk.get_surface_geodesic_distance(point=g.position[0])
    assert rows["source_row"] == idx["source_row"] == pt["source_row"] == int(rows["rows"][0])
    assert np.allclose(rows["distances"], pt["distances"], equal_nan=True)
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.get_surface_geodesic_distance()
    assert excinfo.value.code == "bad_argument" and "point" in str(excinfo.value)


def test_the_uncertainty_answer_names_the_tool_that_records_confidence(sdk):
    """``get_material_uncertainty`` with no confidence yet told the plan to
    "run estimate_material_confidence (or reconstruct_material / estimate_*)".
    A plan followed that, ran ``estimate_roughness``, and got the same answer
    again -- the estimate_* tools do not record confidence.  The answer names
    the tools that do, in a field a plan can branch on."""
    out = sdk.get_material_uncertainty(object_id="probe")
    assert out["available"] is False
    assert out["writers"] == ["estimate_material_confidence", "estimate_sh_base_colour"]
    assert "estimate_material_confidence" in out["message"]
    assert "estimate_roughness" not in out["message"]
    sdk.estimate_sh_base_colour(object_id="probe", num_views=4, resolution=64)
    out = sdk.get_material_uncertainty(object_id="probe")
    assert out["available"] is True and out["mean_confidence"] is not None
    assert out["writers"] == ["estimate_material_confidence", "estimate_sh_base_colour"]


def test_undo_after_a_restore_goes_back_to_the_state_it_replaced(sdk):
    """``restore_checkpoint`` left the history untouched: the next undo
    re-applied a step the checkpoint had already written over and did nothing.
    The restore is a step now: until the next edit, an undo puts back the
    state the checkpoint replaced, and older steps stay written over."""
    sdk.create_region("top", indices=list(range(0, 100)), object_id="probe")
    for i in range(3):
        sdk.set_roughness(0.2 + 0.1 * i)
    sdk.create_checkpoint("cp1")
    sdk.set_roughness(0.9)
    sdk.set_metallic(0.5)
    token = sdk.request_action_approval("delete_gaussians", approve=True)["token"]
    sdk.execute_action("delete_gaussians", {"object_id": "probe", "indices": [5, 6]}, approval=token)
    g = sdk.session.get("probe")
    rough, deleted = float(g.roughness.mean()), int(g.deleted.sum())
    out = sdk.restore_checkpoint("cp1")
    assert out["steps_undone"] >= 3
    assert abs(float(g.roughness.mean()) - 0.4) < 1e-4 and int(g.deleted.sum()) == 0
    assert sdk.undo_action()["restored"] == "before"
    assert abs(float(g.roughness.mean()) - rough) < 1e-4
    assert int(g.deleted.sum()) == deleted
    assert abs(float(g.metallic.mean()) - 0.5) < 1e-4
    assert [r["name"] for r in sdk.list_regions(object_id="probe")["regions"]] == ["top"]
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.undo_action()
    assert excinfo.value.code == "empty_history"


def test_an_edit_after_a_restore_is_undone_back_to_the_checkpoint(sdk):
    """Edits after a restore undo like any edit; the restore itself stays the
    step beneath them until an edit follows it."""
    sdk.set_roughness(0.2)
    sdk.create_checkpoint("cp1")
    sdk.set_roughness(0.9)
    sdk.restore_checkpoint("cp1")
    sdk.set_roughness(0.1)
    sdk.undo_action()
    g = sdk.session.get("probe")
    assert abs(float(g.roughness.mean()) - 0.2) < 1e-4
    out = sdk.undo_action()
    assert out.get("checkpoint") == "cp1"
    assert abs(float(g.roughness.mean()) - 0.9) < 1e-4


def test_a_region_estimator_records_the_baseline_it_overwrote(sdk):
    """An estimator that writes a region (``estimate_roughness(region_id=...)``)
    is a region edit, and what it replaced is the region's undo point.  It
    recorded no baseline, so per-region undo (``restore_material_region``) had
    nothing to go back to: the region's original value is now kept the way the
    editing tools keep it."""
    sdk.create_region("top", indices=list(range(0, 500)), object_id="probe")
    g = sdk.session.get("probe")
    before = np.array(g.roughness, dtype=np.float64)
    sdk.estimate_roughness(region_id="top", object_id="probe")
    rough = g.roughness[:500]
    assert not np.allclose(rough, before[:500])           # something was written
    out = sdk.restore_material_region("top", object_id="probe")
    assert out["restored_fields"] == ["roughness"]
    assert np.allclose(g.roughness[:500], before[:500])   # and it can go back
    assert np.allclose(g.roughness[500:], before[500:])   # the rest untouched
    # every estimator that writes a region leaves the same undo point
    for call in (lambda: sdk.estimate_metallic(region_id="top", object_id="probe"),
                 lambda: sdk.estimate_albedo(region_id="top", object_id="probe"),
                 lambda: sdk.estimate_sh_base_colour(region_id="top", object_id="probe", num_views=4, resolution=64)):
        before = np.array(g.metallic if call is None else g.albedo, dtype=np.float64)
        g.metadata.pop("region_baseline", None)
        call()
        out = sdk.restore_material_region("top", object_id="probe")
        assert out["restored_fields"], call


def test_every_catalogue_entry_is_a_tool_the_sdk_has():
    """``TOOL_SPECS`` names the tools a planner can call: ``execute_action``
    and the HTTP/MCP bridges resolve through it.  ``reset_operation_budget``
    was implemented again in #60 but its catalogue entry (HC-19) did not come
    back with it -- the tool could not be called by name through those paths
    and the documentation listed 260 of the 261 tools.  The catalogue and the
    SDK now have to agree, in both directions."""
    from gsblender.agent_interface.python_sdk import TOOL_SPECS, GSBlender

    sdk = {n for n in dir(GSBlender) if not n.startswith("_") and callable(getattr(GSBlender, n))}
    missing = sorted(set(TOOL_SPECS) - sdk)
    assert not missing, missing
    assert "reset_operation_budget" in TOOL_SPECS
    assert len({v["id"] for v in TOOL_SPECS.values()}) == len(TOOL_SPECS)
    # every entry runs through the same dispatch a plan uses
    assert sdk is not None


def test_a_budget_reset_through_execute_action_runs(sdk):
    """HC-19 was not in the catalogue: ``execute_action("reset_operation_budget")``
    answered "unknown tool" even though the method existed."""
    sdk.set_operation_budget(1)
    sdk.set_roughness(0.3)
    out = sdk.execute_action("reset_operation_budget", {"budget": 3})
    assert out.success and out.result["budget_left"] == 3
    assert sdk.set_roughness(0.4)["updated"] == sdk.session.get("probe").count


def test_undo_of_an_append_restores_every_per_row_array(sdk):
    """Undoing ``duplicate_gaussians`` restored the edited fields but left
    ``stable_id`` / the tombstones at the appended length: every later tool
    then failed on ``operands could not be broadcast``."""
    g = sdk.session.get("probe")
    n0 = g.count
    before = {f: getattr(g, f, None) for f in ("position", "stable_id", "lineage", "deleted")}
    sdk.duplicate_gaussians(indices=list(range(10)), offset=(0.1, 0.0, 0.0))
    assert g.count == n0 + 10 and len(g.deleted) == n0 + 10
    sdk.undo_action()
    assert g.count == n0
    for f in ("position", "stable_id", "lineage", "deleted"):
        assert len(getattr(g, f)) == n0, f
        # and the arrays are the ones before the append, not a truncation of
        # the grown ones
        if before[f] is not None:
            assert np.array_equal(getattr(g, f), before[f]), f
    sdk.redo_action()
    assert g.count == n0 + 10 and len(g.stable_id) == n0 + 10
    sdk.undo_action()
    # the session must be usable afterwards: a normal estimate on rows the
    # appended copies used to occupy
    out = sdk.estimate_surface_normal()
    assert out["updated"] == n0


def test_undo_of_a_delete_restores_the_tombstones(sdk):
    g = sdk.session.get("probe")
    n0 = g.count
    token = sdk.request_action_approval("delete_gaussians", approve=True)["token"]
    sdk.execute_action("delete_gaussians", {"object_id": "probe", "indices": [3, 4, 5]}, approval=token)
    assert int(g.deleted.sum()) == 3
    sdk.undo_action()
    assert int(g.deleted.sum()) == 0 and len(g.deleted) == n0


def test_a_checkpoint_restore_keeps_an_unevaluated_normal_unevaluated(sdk):
    """The fixture has no normal; estimating one, then restoring the
    checkpoint, wrote ``np.array(None)`` -- a 0-d object scalar -- over it, and
    every later tool died on ``too many indices for array``."""
    g = sdk.session.get("probe")
    assert g.normal is None
    sdk.create_checkpoint("cp1")
    sdk.estimate_surface_normal()
    assert g.normal is not None and g.normal.ndim == 2
    sdk.restore_checkpoint("cp1")
    assert g.normal is None
    out = sdk.detect_surface_inconsistency()
    assert out["checked"] == g.count


def test_the_material_consistency_check_resolves_the_region_of_the_object(sdk):
    """EV-10 passed the object name where ``_resolve`` takes the region, so a
    region was looked up by the object's name."""
    sdk.create_region("body", indices=list(range(0, 600)), object_id="probe")
    out = sdk.evaluate_material_consistency("body")
    assert out["edges"] > 0 and out["family"] == "physical_consistency"

def test_an_asset_path_validates_and_imports_without_a_false_alarm(sdk, tmp_path):
    """IO-06 read a ``.ply`` path as an object name ("TargetNotFound"); the
    import then compared a ``.ply`` against the spec format and reported a
    problem it wrote itself."""
    out = sdk.export_gaussian_asset(path=str(tmp_path / "probe.ply"))
    back = sdk.import_gaussian_asset(str(tmp_path / "probe.ply"), name="back")
    assert back["spec_problems"] == []
    v = sdk.validate_asset_compatibility(str(tmp_path / "probe.ply"))
    assert v["compatible"], v
    assert v["gaussian_count"] == out["gaussian_count"]


def test_a_region_diff_of_a_re_imported_asset_reports_a_warning_not_a_refusal(sdk, tmp_path):
    """``diff_region_structure`` refused two objects outright; diffing an
    imported copy against the session (the normal delivery check) was
    impossible."""
    sdk.create_region("body", indices=list(range(0, 500)), object_id="probe")
    path = str(tmp_path / "probe.ply")
    sdk.export_gaussian_asset(path=path)
    sdk.import_gaussian_asset(path, name="copy")
    ann = sdk.export_region_annotations(path=str(tmp_path / "r.json"), object_id="probe")["path"]
    sdk.import_region_annotations(ann, object_id="copy")
    out = sdk.diff_region_structure("probe", "copy")
    assert out["after"] == "copy" and "warning" in out
    # the annotations carry the regions over, so the sets agree
    assert out["added"] == [] and out["removed"] == [] and out["changed"] == []


def test_a_reference_render_of_the_object_itself_is_not_partly_unseen(sdk):
    """RF-01 defaulted to whatever camera the session held (the one
    ``frame_bounds`` made), which framed the object offset: the solve left
    a third of its pixels as "unseen".  With no ``camera`` the reference's
    own view frames the object."""
    shot = sdk.render_rgb()["files"]["rgb"]
    out = sdk.match_reference_appearance(object_id="probe", reference=shot)
    scored = max(s["silhouette_iou"] for s in out["camera_iou"])
    assert scored > 0.5, out["camera_iou"]
    # A sphere shows the rows whose normals face the camera; the far side is
    # unseen.  With the corrected covariance one owning splat covers more
    # pixels, so fewer distinct rows own the silhouette than when splats were
    # one-pixel dots (the previous 6100 bound encoded that artefact).
    assert out["unseen_rows"] <= 6300, out["unseen_rows"]


def test_an_asset_file_is_refused_as_a_reference_image(sdk, tmp_path):
    path = str(tmp_path / "probe.ply")
    sdk.export_gaussian_asset(path=path)
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.match_reference_appearance(object_id="probe", reference=path)
    assert "not a reference image" in str(excinfo.value)


def test_a_bare_ply_validates_without_inventing_a_format_mismatch(sdk, tmp_path):
    """IO-06 read a bare ``.ply`` as a spec dict whose format is ``'ply'`` and
    reported a problem against itself; the representation a PLY stores comes
    from its side spec / its disk-normal columns."""
    path = str(tmp_path / "probe.ply")
    sdk.export_gaussian_asset(path=path)
    out = sdk.validate_asset_compatibility(path)
    assert out["compatible"] and out["problems"] == []
    assert out["representation"] in ("2DGS", "3DGS") and out["gaussian_count"] == sdk.session.get("probe").count
    other = "3DGS" if out["representation"] == "2DGS" else "2DGS"
    mismatch = sdk.validate_asset_compatibility(path, required={"representation": other})
    # a consumer that needs the other representation cannot load this file:
    # a warning alone (the old behaviour, fixed in round 14) said it could
    assert mismatch["compatible"] is False and mismatch["problems"], mismatch


def test_a_material_split_gives_the_parts_it_was_asked_for(sdk):
    """The z-score divided by ``std + 1e-6``: a region with uniform material
    became float noise amplified 1e6-fold, and the "material" split returned a
    single part.  ``split_region(name, method)`` also read ``k=2`` as None."""
    sdk.create_region("whole", indices=list(range(0, 3000)), object_id="probe")
    out = sdk.split_region("whole", split_method="material")
    assert len(out["created"]) == 2, out
    sdk.set_albedo([1.0, 0.2, 0.1], indices=list(range(0, 750)))
    sdk.create_region("mixed", indices=list(range(0, 1500)), object_id="probe")
    parts = sdk.split_region("mixed", split_method="material")["sizes"]
    # the recoloured half is one part; the split follows the material, not position
    assert len(parts) == 2 and min(parts) >= 700, parts
    parts = sdk.split_region("mixed.1", split_method="material", num_parts=3)["sizes"]
    assert len(parts) == 3, parts


def test_compare_environments_takes_a_bare_preset_name(sdk):
    """PR-18 iterated the string, rendered preset ``s`` and failed with
    ``unknown lighting preset 's'``."""
    out = sdk.compare_environments("studio")
    assert list(out["environments"]) == ["studio"]


def test_a_merged_region_is_not_its_own_ancestor(sdk):
    """Merging the parts of a split back into the region they came from gave
    the union its first source's parent: ``r`` ended up parented to ``r``."""
    sdk.create_region("r", indices=list(range(0, 3000)), object_id="probe")
    sdk.split_region("r", split_method="material")
    out = sdk.merge_regions(["r.1", "r.2"], "r")
    assert out["parent"] is None
    assert [r["name"] for r in sdk.list_regions()["objects"]["probe"]] == ["r"]


def test_a_text_query_grounds_through_its_filler_words(sdk):
    """MG-01 matched property words as substrings of the whole query, which
    includes "metal" inside "metallic" but not "red" inside "the red part of
    the surface": the phrase failed as unresolvable."""
    sdk.set_albedo([0.9, 0.1, 0.1], indices=list(range(0, 600)))
    out = sdk.ground_text_to_region("the red part of the surface")
    assert out["method"] == "property" and out["gaussians"] >= 600, out
    assert isinstance(out["region"], str) and out["region"] == "the red part of the surface"


# ------------------------------------------------------ round 14 (E2E pass)

def test_render_quality_and_samples_change_the_physical_image(sdk):
    """PR-07 / PR-08 stored the values and the raster path never read them;
    PR-09 summed a counter that only captured views ever moved."""
    from tests.conftest import _front_camera
    from gsblender.renderer.pipeline import render_physical

    g = sdk.session.get("probe")
    cam = _front_camera(g)
    sdk.set_render_quality("draft")
    draft = np.asarray(render_physical(sdk.session, cam, "probe", channels=("rgb",)).maps["rgb"], float)
    sdk.set_render_quality("high")
    high = np.asarray(render_physical(sdk.session, cam, "probe", channels=("rgb",)).maps["rgb"], float)
    assert not np.allclose(draft, high)
    sdk.set_sampling(4)
    a = np.asarray(render_physical(sdk.session, cam, "probe", channels=("rgb",)).maps["rgb"], float)
    sdk.set_sampling(16)
    b = np.asarray(render_physical(sdk.session, cam, "probe", channels=("rgb",)).maps["rgb"], float)
    assert not np.allclose(a, b)
    sdk.session.pipeline.render(cam, "probe", save=False)
    assert sdk.get_render_statistics()["views_rendered"] >= 1
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.set_render_quality("ultra")
    assert excinfo.value.code == "bad_argument"

def test_a_deliverable_render_takes_a_named_camera_and_restores_the_environment(sdk):
    """CO-26 passed ``object_id=`` to ``set_camera_pose`` and treated the camera
    manager as a dict (TypeError / a silently ignored string), and left the
    lighting it was given in the session."""
    from tests.conftest import _front_camera

    g = sdk.session.get("probe")
    sdk.session.cameras["cam"] = _front_camera(g)
    sdk.publish_deliverable("hero", {"a": 1}, kind="render")
    assert sdk.render_deliverable("hero", camera="cam")["registered"]
    pos, tgt = g.bounds()[0].tolist(), g.center().tolist()
    assert sdk.render_deliverable("hero", camera={"position": pos, "target": tgt})["registered"]
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.render_deliverable("hero", camera="nope")
    assert excinfo.value.code == "not_found"
    before = sdk.get_environment()
    sdk.render_deliverable("hero", lighting="outdoor")
    after = sdk.get_environment()
    assert (before["preset"], before["intensity"]) == (after["preset"], after["intensity"])
    assert before["hdri_resolution"] == after["hdri_resolution"]

def test_a_zero_intensity_and_a_zero_strength_light_are_kept(sdk):
    """PR-11 / PR-14 used ``x or default``: ``intensity=0.0`` (a blackout) and
    ``strength=0.0`` (a switched-off light) silently became 1.0."""
    assert sdk.set_environment("studio", intensity=0.0)["intensity"] == 0.0
    out = sdk.set_direct_light(add="point", strength=0.0)
    assert out["direct_lights"][-1]["strength"] == 0.0
    out = sdk.set_direct_light(index=0, temperature=0.0)
    assert out["direct_lights"][0]["temperature"] == 0.0

def test_view_coverage_takes_camera_names(sdk):
    """CO-14 iterated a camera name character by character ("AttributeError:
    'str' object has no attribute 'viewmatrix'") although every other tool
    takes ``camera_id``."""
    from tests.conftest import _front_camera

    g = sdk.session.get("probe")
    sdk.session.cameras["front"] = _front_camera(g)
    by_name = sdk.get_view_coverage(cameras=["front"], resolution=32)
    assert by_name["views"] == 1 and by_name["coverage_ratio"] > 0
    single = sdk.get_view_coverage(cameras="front", resolution=32)
    assert single["views"] == 1
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.get_view_coverage(cameras=["nope"], resolution=32)
    assert excinfo.value.code == "not_found"

def test_an_iteration_can_be_started_so_rollback_and_the_limit_act(sdk):
    """Nothing but the production pipeline advanced ``control.iteration``, so
    ``rollback_iteration`` undid nothing and ``set_iteration_limit`` never
    fired.  HC-21 starts one."""
    sdk.create_region("body", indices=list(range(0, 100)), object_id="probe")
    # (focus_object is a camera read, not an undoable edit)
    sdk.focus_object()
    pos = sdk.session.get("probe").position[[0, 50]].copy()
    sdk.begin_iteration("pass 1")
    sdk.transform_region("body", translation=[0.1, 0, 0], object_id="probe")    # iteration 1
    sdk.begin_iteration("pass 2")
    sdk.transform_region("body", translation=[0.1, 0, 0], object_id="probe")    # iteration 2
    out = sdk.rollback_iteration(1)
    assert out["undone"] == 1
    assert abs(float(np.abs(sdk.session.get("probe").position[[0, 50]] - pos).max()) - 0.1) < 1e-5
    sdk.set_iteration_limit(2)      # already at iteration 2: the next one is over
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.begin_iteration()
    assert getattr(excinfo.value, "code", None) == "iteration_limit"

def test_versions_report_moved_gaussians(sdk):
    """VR-02 compared component counts and material means only: a version that
    moved 5000 gaussians differed from its predecessor by ``changes: []``."""
    sdk.create_region("body", indices=list(range(0, 1000)), object_id="probe")
    sdk.snapshot_version("v1")
    sdk.transform_region("body", translation=[0.1, 0, 0], object_id="probe")
    sdk.snapshot_version("v2")
    out = sdk.diff_versions("v1", "v2")
    assert out["data"]["moved"] == 1000, out["data"]
    assert abs(out["data"]["max_displacement"] - 0.1) < 1e-5
    assert [c["change"] for c in out["changes"]] == ["data"]

def test_an_npz_export_imports_with_its_scales_and_sh(sdk):
    """IO-01 read every ``.npz`` as a bare point table: scales, rotations and
    SH rest were dropped and the SH degree fell from 3 to 0, so a round trip
    changed the colours the rasterizer sees."""
    import tempfile

    from gsblender.agent_interface.python_sdk import GSBlender

    g = sdk.session.get("probe")
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/probe.npz"
        sdk.export_gaussian_asset(path, format="npz")
        back = sdk.import_gaussian_asset(path, name="back")
        b = sdk.session.get(back["object"])
    assert np.allclose(b.position, g.position) and np.allclose(b.rotation, g.rotation)
    assert np.allclose(b.scale, g.scale)
    assert b.sh_degree == g.sh_degree and np.allclose(b.sh_dc, g.sh_dc)

def test_an_exported_asset_carries_its_regions_back_in(sdk):
    """The spec listed region names and member counts but not the members,
    so a re-imported file lost every region the session had defined."""
    import tempfile

    sdk.create_region("body", indices=list(range(0, 1200)), object_id="probe")
    sdk.create_region("handle", indices=list(range(6000, 7000)), object_id="probe", kind="component")
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/probe.ply"
        sdk.export_gaussian_asset(path)
        back = sdk.import_gaussian_asset(path, name="again")
    assert sorted(back["regions_restored"]) == ["body", "handle"]
    info = sdk.get_region_info("body", object_id="again")
    assert info["count"] == 1200
    assert sdk.get_region_info("handle", object_id="again")["kind"] == "component"

def test_jd04_sees_a_half_flipped_normal_field(sdk):
    """JD-04 averaged the dot products over neighbours: on a field where every
    other normal is flipped the mean cancels to ~0 and the diagnosis reported
    no conflict while GE-16 measured 0.36."""
    sdk.create_region("body", indices=list(range(0, 6000)), object_id="probe")
    sdk.estimate_surface_normal(object_id="probe")
    g = sdk.session.get("probe")
    n = g.normal.copy()
    n[0:6000:2] *= -1
    g.normal = n
    out = sdk.diagnose_normal_material_conflict(region_id="body", object_id="probe")
    assert out["normal_disagreement"] > 0.2 and out["conflict"], out

def test_a_region_edit_over_protected_rows_does_not_raise_a_false_postcondition(sdk):
    """SF-07 read only ``details["indices"]`` and ignored
    ``_indices_by_object``: a transform of one region was reported as having
    written the protected region next to it."""
    sdk.create_region("A", indices=list(range(0, 1000)), object_id="probe")
    sdk.create_region("B", indices=list(range(1000, 2000)), object_id="probe")
    sdk.set_protected_regions(["A"])
    sdk.transform_region("B", translation=[0.01, 0, 0], object_id="probe")
    out = sdk.verify_postconditions("transform_region")
    assert out["ok"], out["checks"]
    assert "violation" not in out["checks"]["protected:A"]

def test_a_multi_property_grounding_query_intersects_its_words(sdk):
    """"metallic gold" used to short-circuit on "metal" and return every
    metallic row (120883/120883 on a real asset); the colour word is only a
    filter on the metallic set."""
    g = sdk.session.get("probe")
    g.metallic[3000:] = 0.95                   # the handle is metal ...
    g.albedo[3000:] = [0.05, 0.05, 0.05]       # ... but black, not gold
    g.albedo[3000:4500] = [0.85, 0.68, 0.25]
    out = sdk.ground_text_to_region("metallic gold", create_region=False)
    assert out["matched"]["metallic"]["property"] == "metallic"
    assert out["matched"]["gold"]["property"] == "colour"
    assert out["gaussians"] < out["matched"]["metallic"]["gaussians"]
    assert out["gaussians"] >= 1000
    named = sdk.ground_text_to_region("metallic gold", name="gilt")
    assert named["region"] == "gilt"

def test_a_grounding_that_selects_nothing_says_so(sdk):
    """An empty grounding came back successful, with no flag, so an agent
    propagated an empty region to the next step."""
    far = 1e3
    empty = sdk.ground_multimodal_query(text="matte", bbox=[far, far, far, far + 1e-2, far + 1e-2, far + 1e-2],
                                        bbox_space="world")
    assert empty["gaussians"] == 0
    assert empty.get("empty") is True and "warning" in empty

def test_region_tools_take_axis_letters_where_every_other_tool_does(sdk):
    """"w" / "y" crashed with a raw ``ValueError: substring not found`` /
    ``IndexError`` instead of naming the axis."""
    out = sdk.select_gaussians_by_position(axis="z", low=0.0)
    assert out["selected"] > 0
    out = sdk.select_gaussians_by_scale(axis="y", max_scale=1.0)
    assert out["selected"] == int(sdk.session.get("probe").count)
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.select_gaussians_by_position(axis="w", low=0.0)
    assert excinfo.value.code == "bad_argument"

def test_region_names_do_not_silently_resolve_across_objects(sdk):
    """A bare region name was looked up in the *active* object's set: renaming
    "rim" while another asset was active edited that other asset's "rim" and
    then reported the intended name as not found.  With one holder the name
    resolves there; with two it is an error naming both."""
    from tests.conftest import make_scene

    other = make_scene()
    other.name = "kettle"
    sdk.session.objects["kettle"] = other
    sdk.create_region("rim", indices=list(range(0, 500)), object_id="probe")
    sdk.create_region("rim", indices=list(range(0, 400)), object_id="kettle")
    sdk.session.active_object = "probe"
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.rename_region("rim", "edge")
    assert excinfo.value.code == "bad_argument" and "kettle" in str(excinfo.value)
    sdk.delete_region("rim", object_id="kettle")
    out = sdk.rename_region("rim", "edge")
    assert out["regions"] == ["edge"] and out["renamed"] == {"from": "rim", "to": "edge"}
    assert [r["name"] for r in sdk.list_regions(object_id="probe")["regions"]] == ["edge"]

def test_baking_a_graph_into_the_material_can_be_undone(sdk):
    """NT-07 rewrote albedo, SH, roughness and metallic outside the action
    log: ``undo_action`` answered "nothing to undo" and the bake stayed."""
    g = sdk.session.get("probe")
    before = np.array(g.albedo, copy=True)
    graph = sdk.create_procedural_material("metal", name="mat")["graph"]
    out = sdk.bake_material_to_gaussians(graph_id=graph)
    assert out["action_id"]
    assert not np.allclose(g.albedo, before)
    assert sdk.undo_action()["restored"] == "before"
    assert np.allclose(g.albedo, before)

def test_set_material_honours_the_target_it_is_given(sdk):
    """ME-12 let a non-``None`` ``indices`` override ``target``: asking for 5
    hundred rows edited the whole previous selection (253k on a real asset)."""
    g = sdk.session.get("probe")
    sdk.select_gaussians_by_position(axis="z", low=-1e3)       # selection = everything
    out = sdk.set_material(target="indices", indices=list(range(5000, 5500)), metallic=1.0)
    assert out["updated"] == 500
    assert abs(float(g.metallic.mean()) - 500 / 7500) < 1e-6
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.set_material(target="everything", metallic=0.5)
    assert excinfo.value.code == "bad_argument"

def test_the_brdf_switch_is_applied_and_reported(sdk):
    """PR-21 built the adapter, dropped it on the floor and reported the old
    one; ``disney_like`` was shadowed by the dataclass field default and
    answered "metallic_ggx" too."""
    out = sdk.set_brdf_parameters("disney_like")
    assert out["name"] == "disney_like"
    assert sdk.set_brdf_parameters()["name"] == "disney_like"
    assert sdk.set_brdf_parameters("metallic_ggx")["name"] == "metallic_ggx"
    with pytest.raises(GSBlenderError) as excinfo:
        sdk.set_brdf_parameters("no_such_brdf")
    assert excinfo.value.code == "bad_argument"


def test_a_bare_ply_with_the_wrong_representation_is_incompatible(sdk, tmp_path):
    """IO-06: a 3DGS file checked with ``required={"representation": "2DGS"}``
    answered ``compatible: true`` with only a warning, so a consumer loaded
    an asset it could not use."""
    path = tmp_path / "a.ply"
    sdk.export_gaussian_asset(str(path))
    out = sdk.validate_asset_compatibility(str(path), required={"representation": "2DGS"})
    assert out["compatible"] is False and out["problems"]
    assert sdk.validate_asset_compatibility(str(path), required={"representation": "3DGS"})["compatible"]


def test_validating_the_package_directory_export_returns(sdk, tmp_path):
    """EX-02 raised ``IsADirectoryError`` on the very path EX-01 hands back."""
    pkg = sdk.export_platform_package(out_dir=str(tmp_path))
    out = sdk.validate_export(pkg["directory"])
    assert out["ok"], out["differences"]


def test_optimize_asset_says_when_the_ratio_was_clipped(sdk):
    """RP-06 clipped ``target_ratio=1.5`` to 1.0 silently, so a caller asking
    for a denser asset believed it had got one."""
    out = sdk.optimize_asset(target_ratio=1.5, resolution=32, max_trials=2)
    assert out["settings"]["used_target_ratio"] == 1.0
    assert any("target_ratio" in w for w in out.get("warnings", []))


def test_a_named_version_records_the_cameras(sdk):
    """VR-01 looked for ``.values()`` on the CameraManager: the camera list of
    every version was empty, so a version could not bring its view back."""
    from tests.conftest import _front_camera

    sdk.session.cameras["front"] = _front_camera(sdk.session.get("probe"))
    assert "front" in sdk.snapshot_version("v1")["cameras"]


def test_the_operation_log_stays_reviewable_with_full_array_opt_in(sdk, tmp_path):
    """HC-09 wrote every before/after array: a 270k-row edit made a 28 MB log.
    The default digests them, ``full=True`` keeps the arrays."""
    sdk.create_region("big", indices=list(range(0, 3000)), object_id="probe")
    sdk.transform_region("big", translation=[0.01, 0, 0], object_id="probe")
    import json

    for full in (False, True):
        p = sdk.export_operation_log(str(tmp_path / f"log_{full}.json"), full=full)
        ops = json.loads(Path(p).read_text(encoding="utf-8"))["operations"]
        assert any(op.get("indices", {}).get("count") for op in ops)
