from __future__ import annotations

import mujoco
import numpy as np
import pytest

from pickplace.ik import DifferentialIK, top_down_rotation
from pickplace.perception import OverheadCamera, backproject, project
from pickplace.scene import CUBE_COLORS, CUBE_HALF_SIZE, HOME_QPOS, reset_episode
from pickplace.task import TaskConfig


@pytest.fixture(scope="module")
def camera(model):
    cam = OverheadCamera(model)
    yield cam
    cam.close()


def _scene(model, handles, seed: int) -> mujoco.MjData:
    """Randomized scene with the arm parked in the observation pose."""
    data = mujoco.MjData(model)
    reset_episode(model, data, handles, np.random.default_rng(seed))
    q_obs = DifferentialIK(model, handles).solve(np.array(TaskConfig().observe_tcp), top_down_rotation(0.0), HOME_QPOS)
    data.qpos[handles.arm_qpos_adr] = q_obs.qpos
    mujoco.mj_forward(model, data)
    return data


def test_project_backproject_roundtrip(model, handles, camera):
    data = _scene(model, handles, 0)
    cam_pos, cam_mat = camera.extrinsics(data)
    point = np.array([0.47, 0.12, 0.03])
    u, v = project(point, camera.intrinsics, cam_pos, cam_mat)
    depth = -(cam_mat.T @ (point - cam_pos))[2]
    assert np.allclose(backproject(u, v, depth, camera.intrinsics, cam_pos, cam_mat), point, atol=1e-9)


def test_backprojection_of_rendered_depth_recovers_cube_top(model, handles, camera):
    """Look up the rendered depth at the pixel of a cube's top centre and lift it back to 3-D."""
    data = _scene(model, handles, 1)
    _, depth = camera.render(data)
    cam_pos, cam_mat = camera.extrinsics(data)
    for color in CUBE_COLORS:
        top = data.xpos[handles.cube_bodies[color]] + [0.0, 0.0, CUBE_HALF_SIZE]
        u, v = np.round(project(top, camera.intrinsics, cam_pos, cam_mat)).astype(int)
        recovered = backproject(u, v, depth[v, u], camera.intrinsics, cam_pos, cam_mat)
        assert np.linalg.norm(recovered - top) < 3e-3, color  # within a pixel footprint


def test_detector_localizes_all_cubes(model, handles, camera):
    for seed in range(3):
        data = _scene(model, handles, seed)
        detections = camera.detect(data, CUBE_COLORS)
        assert set(detections) == set(CUBE_COLORS)
        for color, det in detections.items():
            body = handles.cube_bodies[color]
            assert np.linalg.norm(det.position - data.xpos[body]) < 3e-3
            quat = data.xquat[body]
            true_yaw = 2 * np.arctan2(quat[3], quat[0])
            yaw_err = (det.yaw - true_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4  # 90 deg symmetry
            assert abs(yaw_err) < np.deg2rad(4)
