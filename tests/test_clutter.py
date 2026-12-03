"""Fast tests for the cluttered-bin extension: depth perception, grasp detection, recovery logic."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from pickplace.bin_scene import (
    BIN_CENTER,
    BIN_FLOOR_Z,
    BinHandles,
    EpisodeConfig,
    FailureInjection,
    ObjectSpec,
    build_bin_model,
    in_bin,
    in_tote,
    sample_objects,
    settle_pile,
)
from pickplace.bin_task import BinPickingTask, BinTaskConfig, DepthCamera
from pickplace.grasping import bin_has_objects, cell_of, detect_grasps, naive_grasp
from pickplace.soft_grasp import payload_grip_force

BOX = ObjectSpec("obj0", "brick", "box", (0.045, 0.022, 0.02), 0.08, 0.8, (0.8, 0.2, 0.2, 1.0))
GLASS = ObjectSpec("obj1", "can", "cylinder", (0.028, 0.04), 0.1, 0.8, (0.75, 0.88, 0.95, 0.28), transparent=True)


def _scene(objects: list[ObjectSpec], seed: int = 0, poses: list[tuple[float, float, float]] | None = None):
    model = build_bin_model(objects)
    handles = BinHandles.from_model(model, objects)
    data = mujoco.MjData(model)
    camera = DepthCamera(model, np.random.default_rng(seed))
    task = BinPickingTask(model, data, handles, camera, BinTaskConfig(), rng=np.random.default_rng(seed))
    settle_pile(model, data, handles, objects, np.random.default_rng(seed), task.q_observe, settle_time=0.8)
    if poses is not None:  # place objects explicitly (x, y, yaw) and let them settle
        for k, (x, y, yaw) in enumerate(poses):
            adr = handles.object_qpos_adr[k]
            z = objects[k].size[-1] + BIN_FLOOR_Z + 0.002
            data.qpos[adr : adr + 7] = [x, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        data.qvel[:] = 0
        for _ in range(200):
            mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return model, data, handles, camera, task


def test_height_map_recovers_box_top_and_floor():
    model, data, handles, camera, _ = _scene([BOX], poses=[(0.45, 0.05, 0.3)])
    hmap = camera.height_map(data)
    camera.close()
    top = data.xpos[handles.object_bodies[0]][2] + BOX.size[2]
    i, j = cell_of(data.xpos[handles.object_bodies[0]][:2])
    assert abs(hmap.heights[i, j] - top) < 0.004
    fi, fj = cell_of(BIN_CENTER + np.array([0.1, -0.12]))
    assert abs(hmap.heights[fi, fj] - BIN_FLOOR_Z) < 0.004
    assert not hmap.holes.any()


def test_antipodal_grasp_closes_across_the_short_side_of_a_box():
    yaw_box = 0.3
    model, data, handles, camera, _ = _scene([BOX], poses=[(0.45, 0.05, yaw_box)])
    grasps = detect_grasps(camera.height_map(data), np.random.default_rng(0))
    camera.close()
    assert grasps
    g = grasps[0]
    centre = data.xpos[handles.object_bodies[0]]
    assert np.linalg.norm(g.position[:2] - centre[:2]) < 0.012
    # Short side of the box is along the box's local y axis: closing direction = yaw_box + 90 deg.
    err = (g.yaw - (yaw_box + np.pi / 2) + np.pi / 2) % np.pi - np.pi / 2
    assert abs(err) < np.deg2rad(16)
    assert abs(g.width - 2 * BOX.size[1]) < 0.012  # conservative: cell size + occlusion fill
    assert g.position[2] < centre[2] + BOX.size[2]  # below the top surface


def test_transparent_object_is_a_depth_hole_and_gets_a_hole_grasp():
    model, data, handles, camera, _ = _scene([BOX, GLASS], poses=[(0.40, 0.0, 0.0), (0.56, 0.12, 0.0)])
    hmap = camera.height_map(data)
    camera.close()
    glass_xy = data.xpos[handles.object_bodies[1]][:2]
    i, j = cell_of(glass_xy)
    # The glass is invisible to the height map (see-through / dropped pixels) ...
    assert hmap.heights[i, j] < BIN_FLOOR_Z + 0.01
    assert hmap.holes[i - 3 : i + 4, j - 3 : j + 4].any()
    # ... the baseline view ignores it, the hole-aware detector proposes a grasp on it.
    blind = detect_grasps(hmap, np.random.default_rng(0), use_holes=False)
    aware = detect_grasps(hmap, np.random.default_rng(0), use_holes=True)
    assert not any(np.linalg.norm(g.position[:2] - glass_xy) < 0.03 for g in blind)
    hole = [g for g in aware if g.from_hole]
    assert hole and np.linalg.norm(hole[0].position[:2] - glass_xy) < 0.015


def test_naive_grasp_targets_highest_point_and_empty_bin_is_detected():
    model, data, handles, camera, _ = _scene([BOX], poses=[(0.5, 0.1, 0.0)])
    g = naive_grasp(camera.height_map(data))
    assert g is not None and np.linalg.norm(g.position[:2] - data.xpos[handles.object_bodies[0]][:2]) < 0.015
    # Move the box out of the bin: the bin must be reported empty.
    adr = handles.object_qpos_adr[0]
    data.qpos[adr : adr + 3] = [0.42, -0.32, 0.03]
    mujoco.mj_forward(model, data)
    hmap = camera.height_map(data)
    camera.close()
    assert not bin_has_objects(hmap) and naive_grasp(hmap) is None


def test_failure_injection_is_reproducible_and_marks_objects():
    cfg = EpisodeConfig(injection=FailureInjection(n_slippery=2, n_transparent=1))
    a = sample_objects(np.random.default_rng(5), cfg)
    b = sample_objects(np.random.default_rng(5), cfg)
    assert a == b and 8 <= len(a) <= 15
    assert sum(o.slippery for o in a) == 2 and sum(o.transparent for o in a) == 1
    assert all(o.friction == pytest.approx(0.12) for o in a if o.slippery)


def test_recovery_task_picks_a_single_object_into_the_tote():
    model, data, handles, camera, task = _scene([BOX], poses=[(0.47, 0.06, 0.4)])
    task.cfg = BinTaskConfig(max_attempts=3)
    log = task.run()
    camera.close()
    assert log.attempts and log.attempts[0].outcome == "success"
    pos = data.xpos[handles.object_bodies[0]]
    assert in_tote(pos) and not in_bin(pos)
    assert log.stop_reason == "bin reported empty"


def test_payload_grip_force():
    # 40 g, mu = 1, safety 6 -> 6 * 0.04 * 9.81 N on the tendon.
    assert payload_grip_force(0.04, 1.0) == pytest.approx(6 * 0.04 * 9.81)
    assert payload_grip_force(0.04, 0.5, safety=1.0) == pytest.approx(0.04 * 9.81 / 0.5)
