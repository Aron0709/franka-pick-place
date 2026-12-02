from __future__ import annotations

import mujoco
import numpy as np

from pickplace.perception import OverheadCamera
from pickplace.scene import CUBE_HALF_SIZE, TARGET_HALF_SIZE, TARGET_PAD_TOP, reset_episode
from pickplace.task import Phase, PickPlaceTask


def test_end_to_end_picks_and_places_one_cube(model, handles):
    data = mujoco.MjData(model)
    reset_episode(model, data, handles, np.random.default_rng(7))
    camera = OverheadCamera(model)
    lifted_z: list[float] = []

    def on_phase(phase: Phase, color: str, d: mujoco.MjData) -> None:
        if phase is Phase.MOVE:  # LIFT has just finished
            lifted_z.append(float(d.xpos[handles.cube_bodies[color]][2]))

    task = PickPlaceTask(model, data, handles, camera, on_phase=on_phase)
    log = task.run(colors=("red",))
    camera.close()

    cube = log.cubes["red"]
    assert cube.detected and cube.grasped and cube.placed
    assert lifted_z and lifted_z[0] > 0.08
    final = data.xpos[handles.cube_bodies["red"]]
    assert np.all(np.abs(final[:2] - handles.target_xy) < TARGET_HALF_SIZE)
    assert abs(final[2] - (TARGET_PAD_TOP + CUBE_HALF_SIZE)) < 0.005
