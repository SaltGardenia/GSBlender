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
    out = sdk.estimate_albedo(region_id="all")
    assert out["updated"] == g.count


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
