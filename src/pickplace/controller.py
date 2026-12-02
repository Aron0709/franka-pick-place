"""Trajectory generation and joint-position control.

Motions are planned in Cartesian space with a minimum-jerk time scaling::

    s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5,      tau = t / T in [0, 1]

which has zero velocity *and* acceleration at both ends (no jerky starts/stops
that would fling a grasped cube). Position is interpolated linearly in s and
orientation by a geodesic (slerp) in s. At every control tick the Cartesian set
point is converted to joints with warm-started DLS IK and sent to the Panda's
position actuators (``actuator1..7``); the gripper tendon actuator
(``actuator8``) takes 0 (closed) .. 255 (open).
"""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np

from pickplace.ik import DifferentialIK
from pickplace.scene import SceneHandles

GRIPPER_OPEN = 255.0
GRIPPER_CLOSED = 0.0

StepCallback = Callable[[mujoco.MjModel, mujoco.MjData], None]


def min_jerk(tau: float) -> float:
    """Minimum-jerk time scaling s(tau) for tau in [0, 1]."""
    tau = min(max(tau, 0.0), 1.0)
    return tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)


def _mat_to_quat(rot: np.ndarray) -> np.ndarray:
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return quat


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def slerp_rotation(r0: np.ndarray, r1: np.ndarray, s: float) -> np.ndarray:
    """Geodesic interpolation between rotation matrices (s = 0 -> r0, s = 1 -> r1)."""
    q0 = _mat_to_quat(r0)
    q_rel = np.empty(4)
    q0_inv = np.empty(4)
    mujoco.mju_negQuat(q0_inv, q0)
    mujoco.mju_mulQuat(q_rel, q0_inv, _mat_to_quat(r1))
    vel = np.empty(3)
    mujoco.mju_quat2Vel(vel, q_rel, 1.0)  # body-frame rotation vector from r0 to r1
    q = q0.copy()
    mujoco.mju_quatIntegrate(q, vel, s)
    return _quat_to_mat(q)


class ArmController:
    """Drives the simulated Panda along smooth Cartesian trajectories.

    The controller tracks a *commanded* joint vector ``q_cmd`` (the IK solution
    of the current set point) rather than the measured joints, so IK is always
    warm-started from a consistent kinematic solution.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        handles: SceneHandles,
        ik: DifferentialIK,
        control_dt: float = 0.01,
    ):
        self.model = model
        self.data = data
        self.h = handles
        self.ik = ik
        self.substeps = max(1, round(control_dt / model.opt.timestep))
        self.q_cmd = data.qpos[handles.arm_qpos_adr].copy()
        self.callbacks: list[StepCallback] = []
        self.max_ik_error = 0.0  # worst IK position residual seen during tracking (m)

    # ------------------------------------------------------------------ low level
    def _command(self, q: np.ndarray) -> None:
        self.q_cmd = q
        self.data.ctrl[self.h.arm_actuators] = q

    def step(self, duration: float) -> None:
        """Advance the simulation, holding the current commands."""
        n_ticks = max(1, round(duration / (self.substeps * self.model.opt.timestep)))
        for _ in range(n_ticks):
            self._tick()

    def _tick(self) -> None:
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        for cb in self.callbacks:
            cb(self.model, self.data)

    # ----------------------------------------------------------------- set points
    def commanded_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.ik.forward(self.q_cmd)

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Measured TCP pose from the simulator."""
        sid = self.h.tcp_site
        return self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy()

    def move_to(self, pos: np.ndarray, rot: np.ndarray, duration: float) -> None:
        """Minimum-jerk Cartesian move of the TCP to (pos, rot)."""
        p0, r0 = self.commanded_pose()
        tick = self.substeps * self.model.opt.timestep
        n_ticks = max(1, round(duration / tick))
        for k in range(1, n_ticks + 1):
            s = min_jerk(k / n_ticks)
            p = p0 + s * (np.asarray(pos) - p0)
            r = slerp_rotation(r0, rot, s)
            result = self.ik.solve(p, r, self.q_cmd, max_iters=20)
            self.max_ik_error = max(self.max_ik_error, result.pos_error)
            self._command(result.qpos)
            self._tick()

    def move_joints(self, q_target: np.ndarray, duration: float) -> None:
        """Minimum-jerk joint-space move (used for large repositioning motions)."""
        q0 = self.q_cmd.copy()
        tick = self.substeps * self.model.opt.timestep
        n_ticks = max(1, round(duration / tick))
        for k in range(1, n_ticks + 1):
            self._command(q0 + min_jerk(k / n_ticks) * (q_target - q0))
            self._tick()

    def set_gripper(self, value: float, duration: float) -> None:
        """Command the gripper (0 = closed, 255 = open) and wait ``duration`` seconds."""
        self.data.ctrl[self.h.gripper_actuator] = value
        self.step(duration)

    def finger_opening(self) -> float:
        """Current distance between the fingers (m)."""
        return float(sum(self.data.qpos[self.model.joint(f"finger_joint{i}").qposadr[0]] for i in (1, 2)))
