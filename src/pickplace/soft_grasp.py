"""Grasping a deformable object with force-limited closing.

A sponge-like block (MuJoCo ``flexcomp``, trilinear FEM, Young's modulus 5-30 kPa)
lies in the bin. It is located with the same depth-only grasp detector as the rigid
objects, then grasped in one of two ways:

* ``position`` -- the original pipeline: the gripper is a stiff position servo that
  is commanded fully closed (Menagerie force range, 100 N on the finger tendon).
  On a soft object this keeps squeezing until the servo saturates.
* ``force_limited`` -- the tendon force is capped at a grasp force computed from the
  expected payload (``mass * g / (2 * mu)`` times a safety factor), the way a Franka
  Hand ``grasp(width, speed, force)`` call works. The fingers stop when the contact
  force reaches the limit instead of when they reach their target.

* ``vision`` -- the grasp comes from OWLv2 + SAM masks (:mod:`pickplace.vision`) and the
  force limit from the detector's label: the payload-based limit if it calls the object
  "a sponge", otherwise the rigid-object limit of the bin task (24 N).

If the force-limited grasp loses the sponge on the way up (finger opening collapses), the
robot re-observes and re-grasps once with twice the force limit.

Scored (ground truth, evaluation only): the sponge's compression across the grasp
axis while held, the peak finger contact force, and whether it was lifted.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from pickplace.bin_scene import BinHandles
from pickplace.bin_task import BinPickingTask, BinTaskConfig, DepthCamera
from pickplace.grasping import GraspParams, build_height_map, detect_grasps
from pickplace.scene import ASSETS_DIR, apply_robot_tweaks
from pickplace.vision import Segmenter, detect_grasps_vision

SOFT_SCENE_XML = ASSETS_DIR / "soft_scene.xml"
SPONGE_MASS = 0.04  # kg (flexcomp mass)
SPONGE_FRICTION = 1.0


def build_soft_model(young: float = 6e3) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(SOFT_SCENE_XML))
    spec.flexes[0].young = young
    # Flex elasticity is not integrated implicitly by MuJoCo 4.x; Menagerie's Panda sets
    # implicitfast, so this scene switches to semi-implicit Euler.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    apply_robot_tweaks(spec)
    return spec.compile()


def shift_sponge(model: mujoco.MjModel, data: mujoco.MjData, dxy: tuple[float, float]) -> None:
    """Translate the sponge: its trilinear nodes are bodies with x/y/z slide joints."""
    for j in range(model.njnt):
        if model.body(model.jnt_bodyid[j]).name.startswith("sponge"):
            axis = model.jnt_axis[j]
            data.qpos[model.jnt_qposadr[j]] += float(axis[0] * dxy[0] + axis[1] * dxy[1])


def payload_grip_force(mass: float, mu: float, safety: float = 6.0) -> float:
    """Tendon force so that two friction contacts hold ``mass`` with a safety factor.

    Each finger receives half the tendon force as normal force, so holding needs
    ``2 * mu * F/2 >= m g``, i.e. ``F >= m g / mu``.
    """
    return safety * mass * 9.81 / mu


@dataclass
class SoftTrial:
    method: str
    young: float
    lifted: bool
    compression: float  # 1 - (held width / rest width) along the grasp axis
    peak_force: float  # N, max total finger contact force while held
    grip_force_limit: float  # final tendon force limit (after any escalation)
    attempts: int = 1
    label: str = ""  # vision: detector label of the grasped object


def run_soft_trial(
    method: str, young: float, seed: int = 0, safety: float = 6.0, segmenter: Segmenter | None = None
) -> SoftTrial:
    rng = np.random.default_rng(seed)
    model = build_soft_model(young)
    data = mujoco.MjData(model)
    handles = BinHandles.from_model(model, [])
    camera = DepthCamera(model, rng)
    task = BinPickingTask(model, data, handles, camera, BinTaskConfig(), rng=rng)
    mujoco.mj_resetData(model, data)
    data.qpos[handles.robot.arm_qpos_adr] = task.q_observe
    data.ctrl[handles.robot.arm_actuators] = task.q_observe
    task.arm.q_cmd = task.q_observe.copy()
    for i in (1, 2):
        data.qpos[model.joint(f"finger_joint{i}").qposadr[0]] = 0.04
    task.set_opening(0.08)
    shift_sponge(model, data, (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)))
    mujoco.mj_forward(model, data)
    task.arm.step(0.6)  # let the sponge settle

    label = ""
    if method == "position":
        limit = 100.0  # Menagerie's actuator force range; servo commanded fully closed
    elif method == "vision":
        if segmenter is None:
            raise ValueError("method 'vision' needs a segmenter")
        dets = segmenter.detect(camera.render_rgb(data))
        in_view = sorted(dets, key=lambda d: -d.score)
        label = in_view[0].label if in_view else ""
        soft = label == "a sponge"
        limit = payload_grip_force(SPONGE_MASS, SPONGE_FRICTION, safety) if soft else BinTaskConfig().grip_force
    else:
        limit = payload_grip_force(SPONGE_MASS, SPONGE_FRICTION, safety)
    attempts = 0
    lifted, held_width, rest_width, peak = False, 0.0, 1.0, 0.0
    while attempts < (1 if method == "position" else 2):
        attempts += 1
        if attempts > 1:
            # Recovery: the sponge slipped out (detected from the finger opening collapsing),
            # so open, re-observe and re-grasp with twice the force limit.
            task.set_opening(0.08)
            task.arm.step(0.3)
            task.arm.move_joints(task.q_observe, 1.0)
            task.arm.step(0.3)
            limit *= 2.0
        params = GraspParams(depths=(0.02,))
        if method == "vision" and segmenter is not None:
            cam_pos, cam_mat = camera.extrinsics(data)
            depth = camera.render_depth(data)
            hmap = build_height_map(depth, camera.intrinsics, cam_pos, cam_mat)
            dets = segmenter.detect(camera.render_rgb(data))
            grasps = detect_grasps_vision(hmap, depth, dets, camera.intrinsics, cam_pos, cam_mat, rng, params)
        else:
            grasps = detect_grasps(camera.height_map(data), rng, params)
        if not grasps:
            break
        g = grasps[0]
        u = np.array([np.cos(g.yaw), np.sin(g.yaw), 0.0])
        rest_width = float(np.ptp(data.flexvert_xpos.reshape(-1, 3) @ u))
        task.set_grip_force(limit)
        task.set_opening(g.opening)
        task._move(g.position + np.array([0.0, 0.0, 0.1]), g.yaw)
        task._move(g.position, g.yaw, speed=0.2)
        data.ctrl[handles.robot.gripper_actuator] = 0.0
        for _ in range(60):  # 0.6 s closing
            task.arm.step(0.01)
            peak = max(peak, sum(task.finger_forces()))
        lift = g.position.copy()
        lift[2] = 0.2
        task._move(lift, g.yaw, speed=0.2)
        task.arm.step(0.3)
        held_width = task.finger_opening()
        peak = max(peak, sum(task.finger_forces()))
        lifted = bool(data.flexvert_xpos.reshape(-1, 3)[:, 2].min() > 0.06)  # ground truth (scoring)
        # Robot-side check (decides the retry): fingers still apart = sponge still between them.
        if held_width > 0.01:
            break
    camera.close()
    compression = 1.0 - held_width / rest_width if lifted else float("nan")
    return SoftTrial(method, young, lifted, compression, peak, limit, attempts, label)
