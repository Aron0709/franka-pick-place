"""Pick-and-place task logic as an explicit state machine.

For every cube the robot cycles through::

    DETECT -> APPROACH -> DESCEND -> GRASP -> LIFT -> MOVE -> PLACE -> RELEASE -> RETREAT

and stacks the cubes on the target pad. All planning inputs come from the
overhead RGB-D camera (:mod:`pickplace.perception`) and from the robot's own
proprioception (finger opening after closing, to detect an empty grasp). The
simulator's ground-truth cube poses are never read here; evaluation code can
observe each phase through the ``on_phase`` hook instead.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import mujoco
import numpy as np

from pickplace.controller import GRIPPER_CLOSED, GRIPPER_OPEN, ArmController
from pickplace.ik import DifferentialIK, top_down_rotation
from pickplace.perception import Detection, OverheadCamera
from pickplace.scene import (
    CUBE_COLORS,
    CUBE_HALF_SIZE,
    HOME_QPOS,
    TARGET_HALF_SIZE,
    TARGET_PAD_TOP,
    SceneHandles,
)


class Phase(Enum):
    DETECT = "detect"
    APPROACH = "approach"
    DESCEND = "descend"
    GRASP = "grasp"
    LIFT = "lift"
    MOVE = "move"
    PLACE = "place"
    RELEASE = "release"
    RETREAT = "retreat"


@dataclass(frozen=True)
class TaskConfig:
    """Tunable task parameters (metres / seconds)."""

    observe_tcp: tuple[float, float, float] = (0.1, 0.0, 0.42)  # arm out of the camera's view
    approach_height: float = 0.10  # pre-grasp TCP height above the cube centre
    grasp_depth: float = 0.0  # TCP offset from the cube centre when closing
    transit_clearance: float = 0.08  # carried cube bottom clears the stack by this much
    place_clearance: float = 0.004  # release gap above the stack top
    min_grasp_width: float = 0.03  # finger opening below this after closing = empty grasp
    max_attempts: int = 2  # grasp attempts per cube
    cartesian_speed: float = 0.5  # m/s, sets move durations
    min_move_time: float = 0.5
    observe_move_time: float = 1.2
    grasp_time: float = 0.5
    release_time: float = 0.35
    settle_time: float = 0.15


@dataclass
class CubeLog:
    color: str
    detected: bool = False
    detection: Detection | None = None
    attempts: int = 0
    grasped: bool = False  # proprioceptive grasp check passed
    placed: bool = False  # robot completed the place motion
    stack_level: int | None = None
    start_time: float = 0.0
    end_time: float = 0.0

    @property
    def cycle_time(self) -> float:
        return self.end_time - self.start_time


@dataclass
class EpisodeLog:
    cubes: dict[str, CubeLog] = field(default_factory=dict)
    duration: float = 0.0


PhaseHook = Callable[[Phase, str, mujoco.MjData], None]


class PickPlaceTask:
    """Detect, pick and stack every cube on the target pad."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        handles: SceneHandles,
        camera: OverheadCamera,
        config: TaskConfig = TaskConfig(),
        on_phase: PhaseHook | None = None,
    ):
        self.model = model
        self.data = data
        self.h = handles
        self.camera = camera
        self.cfg = config
        self.on_phase = on_phase
        self.ik = DifferentialIK(model, handles)
        self.arm = ArmController(model, data, handles, self.ik)
        self.q_observe = self.ik.solve(np.array(config.observe_tcp), top_down_rotation(0.0), HOME_QPOS).qpos
        # The target pad is a fixed, known part of the work cell (not a perceived object).
        self.target_xy = handles.target_xy
        self.stack_height = 0

    # ------------------------------------------------------------------ helpers
    def _enter(self, phase: Phase, color: str) -> None:
        if self.on_phase is not None:
            self.on_phase(phase, color, self.data)

    def _move(self, pos: np.ndarray, yaw: float) -> None:
        p0, _ = self.arm.commanded_pose()
        duration = max(self.cfg.min_move_time, float(np.linalg.norm(pos - p0)) / self.cfg.cartesian_speed)
        self.arm.move_to(pos, top_down_rotation(yaw), duration)

    def _in_target_zone(self, xy: np.ndarray) -> bool:
        return bool(np.all(np.abs(xy - self.target_xy) < TARGET_HALF_SIZE + CUBE_HALF_SIZE))

    def _detect(self, remaining: list[str]) -> dict[str, Detection]:
        self.arm.move_joints(self.q_observe, self.cfg.observe_move_time)
        self.arm.step(self.cfg.settle_time)
        detections = self.camera.detect(self.data, tuple(remaining))
        # Cubes already sitting on the pad are done; never re-pick them.
        return {c: d for c, d in detections.items() if not self._in_target_zone(d.position[:2])}

    def _stack_top(self) -> float:
        return TARGET_PAD_TOP + 2 * CUBE_HALF_SIZE * self.stack_height

    def _transit_z(self) -> float:
        """TCP height that keeps a carried cube above the stack and other cubes."""
        return self._stack_top() + self.cfg.transit_clearance + CUBE_HALF_SIZE

    # --------------------------------------------------------------- main loop
    def run(self, colors: tuple[str, ...] = CUBE_COLORS) -> EpisodeLog:
        """Pick and stack the cubes of the given colours, in order."""
        log = EpisodeLog(cubes={c: CubeLog(c) for c in colors})
        t0 = self.data.time
        remaining = list(colors)
        while remaining:
            color = remaining[0]
            cube = log.cubes[color]
            cube.start_time = self.data.time
            self._pick_and_place(cube, remaining)
            cube.end_time = self.data.time
            remaining.remove(color)
        self.arm.move_joints(self.q_observe, self.cfg.observe_move_time)
        log.duration = self.data.time - t0
        return log

    def _pick_and_place(self, cube: CubeLog, remaining: list[str]) -> None:
        cfg = self.cfg
        color = cube.color
        while cube.attempts < cfg.max_attempts and not cube.grasped:
            # DETECT: observe the table from a pose that keeps the arm out of view.
            self._enter(Phase.DETECT, color)
            detection = self._detect(remaining).get(color)
            if detection is None:
                return
            cube.detected, cube.detection = True, detection
            cube.attempts += 1
            target, yaw = detection.position, detection.yaw

            self._enter(Phase.APPROACH, color)
            self.arm.set_gripper(GRIPPER_OPEN, 0.0)
            self._move(target + [0.0, 0.0, cfg.approach_height], yaw)

            self._enter(Phase.DESCEND, color)
            self._move(target + [0.0, 0.0, cfg.grasp_depth], yaw)
            self.arm.step(cfg.settle_time)

            self._enter(Phase.GRASP, color)
            self.arm.set_gripper(GRIPPER_CLOSED, cfg.grasp_time)
            cube.grasped = self.arm.finger_opening() > cfg.min_grasp_width

            self._enter(Phase.LIFT, color)
            lift = target.copy()
            lift[2] = self._transit_z()
            self._move(lift, yaw)
            # Re-check after lifting: a cube that slipped out lets the fingers close.
            cube.grasped = cube.grasped and self.arm.finger_opening() > cfg.min_grasp_width
            if not cube.grasped:
                self.arm.set_gripper(GRIPPER_OPEN, cfg.release_time)

        if not cube.grasped:
            return

        self._enter(Phase.MOVE, color)
        place = np.array([*self.target_xy, self._transit_z()])
        self._move(place, 0.0)

        self._enter(Phase.PLACE, color)
        place[2] = self._stack_top() + CUBE_HALF_SIZE + cfg.place_clearance
        self._move(place, 0.0)

        self._enter(Phase.RELEASE, color)
        self.arm.set_gripper(GRIPPER_OPEN, cfg.release_time)
        cube.placed = True
        cube.stack_level = self.stack_height
        self.stack_height += 1

        self._enter(Phase.RETREAT, color)
        place[2] += cfg.approach_height
        self._move(place, 0.0)
