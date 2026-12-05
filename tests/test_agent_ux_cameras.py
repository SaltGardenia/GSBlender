"""Camera handles, the created flag, and repair_gaussians on 2DGS assets.

Agent experiments 2 and 3 both passed a ``Camera`` object where a ``camera_id``
was expected (the SDK docstring invites it) and hit
``TypeError: unhashable type: 'Camera'``; ``focus_object`` did not say whether it
had created the camera, so the following ``set_camera_pose`` failed with a
``KeyError``; and ``repair_gaussians`` rewrote legitimate 2DGS surfels as
"degenerate" and clamped the short axis of 3DGS ellipsoids.
"""

import numpy as np

from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.core.gaussian import GaussianObject

N = 150


def _sdk(tmp_path):
    rng = np.random.default_rng(3)
    g = GaussianObject("asset", position=rng.normal(0, 0.2, (N, 3)).astype(np.float32),
                       rotation=np.tile([1, 0, 0, 0], (N, 1)).astype(np.float32),
                       scale=np.tile([0.02, 0.01, 0.005], (N, 1)).astype(np.float32),
                       opacity=np.full(N, 0.9, np.float32),
                       sh_dc=np.zeros((N, 3), np.float32), sh_rest=np.zeros((N, 45), np.float32),
                       albedo=np.full((N, 3), 0.5, np.float32),
                       roughness=np.full(N, 0.4, np.float32), metallic=np.zeros(N, np.float32))
    sdk = GSBlender(workdir=str(tmp_path / "run"))
    sdk.session.objects[g.name] = g
    sdk.session.active_object = g.name
    sdk.session.selected = np.ones(N, dtype=bool)
    return sdk, g


def _approve(sdk, action="repair_gaussians"):
    return sdk.request_action_approval(action, {"object_id": "asset"}, approve=True)["token"]


def test_tools_accept_a_camera_object(tmp_path):
    sdk, _ = _sdk(tmp_path)
    sdk.focus_object("asset")
    cam = sdk.session.views.get_camera()
    cam.width = cam.height = 64
    hit = sdk.inspect_pixel(cam.width // 2, cam.height // 2, camera_id=cam)
    assert hit["camera_id"] == cam.name
    assert "gaussian_id" in hit
    # and by name, as before
    assert sdk.inspect_pixel(2, 2, camera_id=cam.name)["camera_id"] == cam.name


def test_focus_object_reports_whether_it_created_the_camera(tmp_path):
    sdk, _ = _sdk(tmp_path)
    first = sdk.focus_object("asset")
    assert first["created"] is True
    second = sdk.focus_object("asset")
    assert second["created"] is False
    # the camera exists, so the pose can be set afterwards
    pose = sdk.set_camera_pose(position=[0, -1, 0], target=[0, 0, 0])
    assert pose["camera_id"] == first["camera_id"]


def test_focus_object_with_an_explicit_camera_id_never_creates(tmp_path):
    sdk, _ = _sdk(tmp_path)
    sdk.focus_object("asset")
    name = next(iter(sdk.session.cameras))
    out = sdk.focus_object("asset", camera_id=name)
    assert out["created"] is False and out["camera_id"] == name


def test_repair_gaussians_leaves_2dgs_disks_alone(tmp_path):
    sdk, g = _sdk(tmp_path)
    g.representation = "2DGS"
    s = np.tile([0.02, 0.02, 2e-6], (N, 1)).astype(np.float32)  # ratio 10 000
    g.scale = s
    before = g.scale.copy()
    out = sdk.execute_action("repair_gaussians", {"object_id": "asset"}, approval=_approve(sdk))
    assert out.result["issues"]["flat_surfels"] == N
    assert out.result["issues"]["degenerate"] == 0
    assert out.result["deleted"] == 0
    assert np.array_equal(g.scale, before)


def test_repair_gaussians_clamps_the_longest_axis(tmp_path):
    sdk, g = _sdk(tmp_path)
    g.representation = "3DGS"
    s = np.tile([0.01, 0.01, 0.01], (N, 1)).astype(np.float32)
    # a few spiked splats: far above max_scale_ratio * the median (the
    # default 600; a single splat only reaches 500 with this median)
    s[:10] = [0.01, 0.01, 50.0]
    g.scale = s
    out = sdk.execute_action("repair_gaussians", {"object_id": "asset"}, approval=_approve(sdk))
    assert out.result["issues"]["degenerate"] == 10
    assert np.all(g.scale[:10, 2] < 50.0)
    assert np.allclose(g.scale[:10, :2], 0.01)
    # the other splats are untouched
    assert np.allclose(g.scale[10:], 0.01)
