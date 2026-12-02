"""Damped-least-squares differential inverse kinematics for the Panda TCP site.

Each iteration linearises the forward kinematics around the current guess::

    e   = [p* - p ; log(R* R^T)]                 6-D pose error (world frame)
    J   = [J_pos ; J_rot]                        6x7 site Jacobian (mj_jacSite)
    dq  = J^T (J J^T + lambda^2 I)^-1 e  +  (I - J^+ J) k_null (q_rest - q)

The damping term keeps the step bounded near singularities, and the null-space
term pulls the redundant 7th DoF towards a comfortable rest posture (elbow up,
wrist centred) without disturbing the task. Joints are clipped to the model's
limits after every step.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from pickplace.scene import HOME_QPOS, SceneHandles

# Gripper pointing straight down with fingers closing along world x: the TCP
# orientation of the Menagerie "home" keyframe.
R_TOP_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def top_down_rotation(yaw: float) -> np.ndarray:
    """TCP orientation pointing down, rotated by ``yaw`` about world z."""
    return rot_z(yaw) @ R_TOP_DOWN


def orientation_error(r_target: np.ndarray, r_current: np.ndarray) -> np.ndarray:
    """Axis-angle vector of r_target @ r_current^T (world frame)."""
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, (r_target @ r_current.T).flatten())
    err = np.empty(3)
    mujoco.mju_quat2Vel(err, quat, 1.0)
    return err


@dataclass
class IKResult:
    qpos: np.ndarray
    pos_error: float  # m
    rot_error: float  # rad
    iterations: int

    def converged(self, pos_tol: float = 1e-3, rot_tol: float = 1e-2) -> bool:
        return self.pos_error < pos_tol and self.rot_error < rot_tol


class DifferentialIK:
    """DLS IK solver operating on a private MjData so the simulation is never touched."""

    def __init__(
        self,
        model: mujoco.MjModel,
        handles: SceneHandles,
        damping: float = 0.05,
        null_gain: float = 0.1,
        max_step: float = 0.2,
        q_rest: np.ndarray = HOME_QPOS,
    ):
        self.model = model
        self.h = handles
        self.damping = damping
        self.null_gain = null_gain
        self.max_step = max_step
        self.q_rest = np.asarray(q_rest, dtype=float)
        self._data = mujoco.MjData(model)
        jnt_ids = [model.joint(f"joint{i}").id for i in range(1, 8)]
        self.lower = model.jnt_range[jnt_ids, 0].copy()
        self.upper = model.jnt_range[jnt_ids, 1].copy()
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TCP position and rotation matrix for arm configuration ``q``."""
        d = self._data
        d.qpos[self.h.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        return d.site_xpos[self.h.tcp_site].copy(), d.site_xmat[self.h.tcp_site].reshape(3, 3).copy()

    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        max_iters: int = 100,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
    ) -> IKResult:
        q = np.clip(np.asarray(q_init, dtype=float).copy(), self.lower, self.upper)
        dofs = self.h.arm_dof_adr
        lam2 = self.damping**2
        for it in range(1, max_iters + 1):
            pos, rot = self.forward(q)
            e_pos = target_pos - pos
            e_rot = orientation_error(target_rot, rot)
            if np.linalg.norm(e_pos) < pos_tol and np.linalg.norm(e_rot) < rot_tol:
                return IKResult(q, float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot)), it - 1)
            mujoco.mj_jacSite(self.model, self._data, self._jacp, self._jacr, self.h.tcp_site)
            jac = np.vstack([self._jacp[:, dofs], self._jacr[:, dofs]])
            err = np.concatenate([e_pos, e_rot])
            jjt = jac @ jac.T + lam2 * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, err)
            # Null-space posture regulation.
            j_pinv = jac.T @ np.linalg.inv(jac @ jac.T + 1e-6 * np.eye(6))
            dq += (np.eye(7) - j_pinv @ jac) @ (self.null_gain * (self.q_rest - q))
            step = np.max(np.abs(dq))
            if step > self.max_step:
                dq *= self.max_step / step
            q = np.clip(q + dq, self.lower, self.upper)
        pos, rot = self.forward(q)
        return IKResult(
            q,
            float(np.linalg.norm(target_pos - pos)),
            float(np.linalg.norm(orientation_error(target_rot, rot))),
            max_iters,
        )
