"""Bin clearing with failure detection and recovery.

One *attempt* is::

    OBSERVE -> (choose grasp) -> APPROACH -> DESCEND -> CLOSE -> VERIFY -> LIFT -> TRANSFER -> RELEASE

Two methods share this loop and differ only in the flags of :class:`BinTaskConfig`:

* **baseline** -- the original pipeline's behaviour transplanted to a bin: a naive
  grasp on the highest point (:func:`pickplace.grasping.naive_grasp`), full opening,
  no collision check, no grasp verification and no slip monitoring. It re-observes
  before every attempt (as the original pipeline did) but never *knows* that an
  attempt failed, so it has no reason to change anything.
* **recovery** -- depth-based antipodal grasps with collision checking
  (:func:`pickplace.grasping.detect_grasps`), a guarded descent, grasp verification
  from finger opening + fingertip contact forces, slip monitoring during lift and
  transfer, and failure-specific recovery: re-perceive, block the failed spot for a
  few observations (collision / empty grasp), or re-grasp the same spot with a
  firmer, deeper grasp and a slower lift (slip), in the spirit of RecoveryChaining
  (each failure mode is routed to a recovery primitive that returns the robot to a
  state from which the nominal skill can be retried).

Robot-side signals only: depth image, joint positions and fingertip contact forces
(a tactile-pad stand-in). Ground truth is touched only by the optional
:class:`FailureInjector` (the environment) and by scoring hooks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import mujoco
import numpy as np
from numpy.typing import NDArray

from pickplace.bin_scene import BIN_CENTER, BIN_FLOOR_Z, TOTE_CENTER, TRANSPARENT_GROUP, BinHandles, FailureInjection
from pickplace.controller import ArmController, min_jerk, slerp_rotation
from pickplace.grasping import (
    Grasp,
    GraspParams,
    HeightMap,
    bin_has_objects,
    bin_interior_mask,
    build_height_map,
    cell_of,
    detect_grasps,
    naive_grasp,
    xy_of,
)
from pickplace.ik import DifferentialIK, top_down_rotation
from pickplace.perception import CameraIntrinsics
from pickplace.scene import HOME_QPOS
from pickplace.vision import Detection, Segmenter, detect_grasps_vision

FloatArray = NDArray[np.float64]

GRIPPER_KP = 3000.0  # N/m on the finger tendon; the grip force is set by the force limit
GRIPPER_KD = 40.0


class DepthCamera:
    """Overhead depth sensor with a transparent-object model.

    Pixels that see a transparent geom (geom group 4) are corrupted the way
    structured-light / ToF sensors fail on glass: ``dropout`` of them return no depth
    (0) and the rest return the depth of whatever is *behind* the object.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        rng: np.random.Generator,
        camera: str = "overhead",
        width: int = 640,
        height: int = 480,
        dropout: float = 0.7,
        noise_std: float = 0.001,
    ):
        self.model = model
        self.rng = rng
        self.cam_id = model.camera(camera).id
        self.intrinsics = CameraIntrinsics.from_model(model, self.cam_id, width, height)
        self.dropout = dropout
        self.noise_std = noise_std
        self._renderer = mujoco.Renderer(model, height=height, width=width)
        self._has_transparent = bool(np.any(model.geom_group == TRANSPARENT_GROUP))
        self._opt_all = mujoco.MjvOption()
        self._opt_all.geomgroup[TRANSPARENT_GROUP] = 1
        self._opt_see = mujoco.MjvOption()
        self._opt_see.geomgroup[TRANSPARENT_GROUP] = 0

    def close(self) -> None:
        self._renderer.close()

    def extrinsics(self, data: mujoco.MjData) -> tuple[FloatArray, FloatArray]:
        return data.cam_xpos[self.cam_id].copy(), data.cam_xmat[self.cam_id].reshape(3, 3).copy()

    def _depth(self, data: mujoco.MjData, opt: mujoco.MjvOption) -> NDArray[np.float32]:
        self._renderer.update_scene(data, camera=self.cam_id, scene_option=opt)
        self._renderer.enable_depth_rendering()
        depth = self._renderer.render().astype(np.float32)
        self._renderer.disable_depth_rendering()
        return depth

    def render_depth(self, data: mujoco.MjData) -> NDArray[np.float32]:
        depth = self._depth(data, self._opt_all)
        if self._has_transparent:
            behind = self._depth(data, self._opt_see)
            glass = behind - depth > 0.003
            drop = glass & (self.rng.random(depth.shape) < self.dropout)
            depth = np.where(glass, behind, depth)
            depth[drop] = 0.0
        if self.noise_std > 0:
            noise = self.rng.normal(0.0, self.noise_std, depth.shape).astype(np.float32)
            depth = np.where(depth > 0, depth + noise, depth)
        return depth.astype(np.float32)

    def render_rgb(self, data: mujoco.MjData) -> NDArray[np.uint8]:
        self._renderer.update_scene(data, camera=self.cam_id, scene_option=self._opt_all)
        return np.asarray(self._renderer.render().copy(), dtype=np.uint8)

    def height_map(self, data: mujoco.MjData) -> HeightMap:
        cam_pos, cam_mat = self.extrinsics(data)
        return build_height_map(self.render_depth(data), self.intrinsics, cam_pos, cam_mat)


@dataclass(frozen=True)
class BinTaskConfig:
    method: str = "recovery"  # "baseline" | "recovery"
    observe_tcp: tuple[float, float, float] = (0.1, 0.0, 0.42)
    approach_height: float = 0.12
    transit_z: float = 0.26
    release_z: float = 0.13
    cartesian_speed: float = 0.6
    min_move_time: float = 0.4
    observe_move_time: float = 1.0
    grasp_time: float = 0.45
    release_time: float = 0.35
    settle_time: float = 0.1
    grip_force: float = 24.0  # N on the finger tendon (each finger gets half)
    firm_grip_force: float = 100.0
    slow_lift_speed: float = 0.15
    max_attempts: int = 40
    max_sim_time: float = 300.0
    descent_contact_limit: float = 12.0  # N: robot pushing on something during the descent
    contact_accept_band: float = 0.015  # m: contact this close above the grasp height is accepted
    min_finger_force: float = 0.8  # N per finger to call a grasp "held"
    slip_drop: float = 0.006  # m of finger closing after the grasp = slipping object
    slip_ticks: int = 4  # consecutive 10 ms control ticks a slip signal must persist
    block_radius: float = 0.025
    block_observations: int = 2
    max_stirs: int = 6
    use_holes: bool = True  # treat invalid-depth blobs as objects (transparent handling)
    # "depth": height-map segmentation only. "vision": OWLv2 + SAM masks lifted with depth, plus
    # depth segments / holes no mask covers. "vision_only": masks only (no depth fallback).
    perception: str = "depth"

    @property
    def is_baseline(self) -> bool:
        return self.method == "baseline"


@dataclass
class AttemptRecord:
    index: int
    grasp: Grasp
    start_time: float
    end_time: float = 0.0
    outcome: str = "unknown"  # robot's belief: success | collision | empty | slip | drop_transit | released
    escalated: bool = False
    verify: tuple[float, float, float] = (0.0, 0.0, 0.0)  # finger opening, left / right finger force
    injected: list[str] = field(default_factory=list)


@dataclass
class BinEpisodeLog:
    attempts: list[AttemptRecord] = field(default_factory=list)
    duration: float = 0.0
    stop_reason: str = ""


EventHook = Callable[[str, AttemptRecord, mujoco.MjData], None]


class FailureInjector:
    """Environment-side failure injection (uses ground truth; never visible to the robot).

    Randomness is keyed by ``(seed, attempt index)`` so the baseline and the improved
    method receive the same perturbation sequence.
    """

    def __init__(self, model: mujoco.MjModel, handles: BinHandles, cfg: FailureInjection, seed: int):
        self.model = model
        self.h = handles
        self.cfg = cfg
        self.seed = seed

    def _rng(self, attempt: int, salt: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, attempt, salt])

    def grasp_offset(self, attempt: int) -> FloatArray | None:
        rng = self._rng(attempt, 1)
        if rng.random() >= self.cfg.off_center_prob:
            return None
        ang = rng.uniform(-np.pi, np.pi)
        return self.cfg.off_center_dist * np.array([np.cos(ang), np.sin(ang)])

    def maybe_knock(self, attempt: int, grasp_xy: FloatArray, data: mujoco.MjData) -> bool:
        rng = self._rng(attempt, 2)
        if rng.random() >= self.cfg.knock_prob:
            return False
        xy = data.xpos[self.h.object_bodies, :2]
        k = int(np.argmin(np.linalg.norm(xy - grasp_xy, axis=1)))
        dof = self.model.body_dofadr[self.h.object_bodies[k]]
        ang = rng.uniform(-np.pi, np.pi)
        data.qvel[dof : dof + 3] = [0.4 * np.cos(ang), 0.4 * np.sin(ang), 0.1]
        data.qvel[dof + 3 : dof + 6] = [6.0 * -np.sin(ang), 6.0 * np.cos(ang), 0.0]
        return True


class BinPickingTask:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        handles: BinHandles,
        camera: DepthCamera,
        config: BinTaskConfig = BinTaskConfig(),
        rng: np.random.Generator | None = None,
        injector: FailureInjector | None = None,
        on_event: EventHook | None = None,
        segmenter: Segmenter | None = None,
    ):
        self.model = model
        self.data = data
        self.h = handles
        self.camera = camera
        self.cfg = config
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.injector = injector
        self.on_event = on_event
        self.ik = DifferentialIK(model, handles.robot)
        self.arm = ArmController(model, data, handles.robot, self.ik)
        self.q_observe = self.ik.solve(np.array(config.observe_tcp), top_down_rotation(0.0), HOME_QPOS).qpos
        self._grip = handles.robot.gripper_actuator
        self.blocked: list[tuple[FloatArray, int]] = []  # (xy, observations left)
        self.slip_spots: list[FloatArray] = []
        self.fail_spots: list[FloatArray] = []
        self.stirs = 0
        self.n_released = 0
        self.last_height_map: HeightMap | None = None
        self.segmenter = segmenter
        if config.perception != "depth" and segmenter is None:
            raise ValueError(f"perception={config.perception!r} needs a segmenter")
        self.last_depth: NDArray[np.float32] | None = None
        self.last_detections: list[Detection] = []
        self.set_grip_force(config.grip_force)

    # ------------------------------------------------------------- gripper / sensing
    def set_grip_force(self, force: float) -> None:
        """Force-limited gripper: a stiff position servo whose tendon force is capped."""
        m, a = self.model, self._grip
        m.actuator_gainprm[a, 0] = GRIPPER_KP * 0.04 / 255.0
        m.actuator_biasprm[a, 1] = -GRIPPER_KP
        m.actuator_biasprm[a, 2] = -GRIPPER_KD
        m.actuator_forcerange[a] = [-force, force]
        m.actuator_forcelimited[a] = 1

    def set_opening(self, opening: float) -> None:
        self.data.ctrl[self._grip] = float(np.clip(opening / 0.08, 0.0, 1.0) * 255.0)

    def finger_opening(self) -> float:
        return self.arm.finger_opening()

    def finger_forces(self) -> tuple[float, float]:
        """Total normal contact force on the left / right finger from non-robot geoms."""
        left = right = 0.0
        f6 = np.zeros(6)
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for g, other in ((g1, g2), (g2, g1)):
                if other in self.h.robot_geoms:
                    continue
                if g in self.h.left_pad_geoms:
                    mujoco.mj_contactForce(self.model, d, i, f6)
                    left += abs(f6[0])
                elif g in self.h.right_pad_geoms:
                    mujoco.mj_contactForce(self.model, d, i, f6)
                    right += abs(f6[0])
        return left, right

    def robot_contact_force(self) -> float:
        """Max normal force between any robot geom and the environment (collision probe)."""
        f6 = np.zeros(6)
        worst = 0.0
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            r1, r2 = int(c.geom1) in self.h.robot_geoms, int(c.geom2) in self.h.robot_geoms
            if r1 != r2:
                mujoco.mj_contactForce(self.model, d, i, f6)
                worst = max(worst, abs(f6[0]))
        return worst

    # ------------------------------------------------------------------- motions
    def _emit(self, name: str, rec: AttemptRecord) -> None:
        if self.on_event is not None:
            self.on_event(name, rec, self.data)

    def _move(
        self,
        pos: FloatArray,
        yaw: float,
        speed: float | None = None,
        monitor: Callable[[], bool] | None = None,
    ) -> bool:
        """Min-jerk Cartesian move; returns False if ``monitor`` aborted it."""
        p0, r0 = self.arm.commanded_pose()
        v = speed if speed is not None else self.cfg.cartesian_speed
        duration = max(self.cfg.min_move_time, float(np.linalg.norm(pos - p0)) / v)
        tick = self.arm.substeps * self.model.opt.timestep
        n_ticks = max(1, round(duration / tick))
        rot = top_down_rotation(yaw)
        for k in range(1, n_ticks + 1):
            s = min_jerk(k / n_ticks)
            p = p0 + s * (np.asarray(pos) - p0)
            self.arm._command(self.ik.solve(p, slerp_rotation(r0, rot, s), self.arm.q_cmd, max_iters=20).qpos)
            self.arm._tick()
            if monitor is not None and monitor():
                return False
        return True

    def _observe(self) -> HeightMap:
        self.arm.move_joints(self.q_observe, self.cfg.observe_move_time)
        self.arm.step(self.cfg.settle_time)
        cam_pos, cam_mat = self.camera.extrinsics(self.data)
        depth = self.camera.render_depth(self.data)
        hmap = build_height_map(depth, self.camera.intrinsics, cam_pos, cam_mat)
        self.last_height_map = hmap
        self.last_depth = depth
        if self.segmenter is not None and self.cfg.perception != "depth":
            self.last_detections = self.segmenter.detect(self.camera.render_rgb(self.data))
        return hmap

    def detect(self, hmap: HeightMap, params: GraspParams, blocked: list[tuple[FloatArray, float]]) -> list[Grasp]:
        if self.cfg.perception == "depth" or self.last_depth is None:
            return detect_grasps(hmap, self.rng, params, use_holes=self.cfg.use_holes, blocked=blocked)
        cam_pos, cam_mat = self.camera.extrinsics(self.data)
        return detect_grasps_vision(
            hmap,
            self.last_depth,
            self.last_detections,
            self.camera.intrinsics,
            cam_pos,
            cam_mat,
            self.rng,
            params,
            fallback=self.cfg.perception == "vision",
            blocked=blocked,
        )

    def choose_grasp(self, hmap: HeightMap) -> Grasp | None:
        """Baseline: naive grasp. Recovery: strict -> relaxed -> naive fallback chain."""
        if self.cfg.is_baseline:
            return naive_grasp(hmap)
        blocked = [(xy, self.cfg.block_radius) for xy, _ in self.blocked]
        for params in (GraspParams(), GraspParams(min_clearance=-0.015, split_at_edges=True)):
            grasps = self.detect(hmap, params, blocked)
            if grasps:
                return grasps[0]
        if self.blocked and self.stirs < self.cfg.max_stirs:
            # Every remaining grasp failed recently: rearrange the pile, then forget the blocks.
            self._stir(self.blocked[-1][0], hmap)
            self.blocked.clear()
            return self.choose_grasp(self._observe())
        if self.blocked:
            return None  # every feasible grasp keeps failing and the stir budget is spent: give up
        if bin_has_objects(hmap) and self.stirs < self.cfg.max_stirs:
            # Objects remain but none is graspable (packed / leaning on a wall): stir and look again.
            i, j = np.unravel_index(
                int(np.argmax(np.where(bin_interior_mask(hmap.shape), hmap.heights, -1.0))), hmap.shape
            )
            self._stir(xy_of(float(i), float(j)), hmap)
            return self.choose_grasp(self._observe())
        return None

    def _stir(self, xy: FloatArray, hmap: HeightMap) -> None:
        """Recovery primitive: sweep the closed gripper through a stuck spot towards the bin centre."""
        self.stirs += 1
        cfg = self.cfg
        d = np.asarray(xy, dtype=np.float64) - BIN_CENTER
        d = d / max(float(np.linalg.norm(d)), 1e-6)
        yaw = float(np.arctan2(d[1], d[0]) + np.pi / 2)  # sweep with the flat side of the fingers
        start = np.asarray(xy, dtype=np.float64) - 0.01 * d  # start just inside, sweep inwards
        i, j = cell_of(np.asarray(xy, dtype=np.float64))
        z_top = float(hmap.heights[max(i - 5, 0) : i + 6, max(j - 5, 0) : j + 6].max())
        z = max(BIN_FLOOR_Z + 0.03, z_top - 0.015)
        self.set_grip_force(cfg.grip_force)
        self.data.ctrl[self._grip] = 0.0
        self._move(np.array([start[0], start[1], z + cfg.approach_height]), yaw)

        def guard() -> bool:
            return self.robot_contact_force() > 2 * cfg.descent_contact_limit

        self._move(np.array([start[0], start[1], z]), yaw, speed=0.2, monitor=guard)
        end = start - 0.1 * d
        self._move(np.array([end[0], end[1], z]), yaw, speed=0.15, monitor=lambda: self.robot_contact_force() > 60.0)
        self._move(np.array([end[0], end[1], z + cfg.approach_height]), yaw)
        self.set_opening(0.08)

    # ------------------------------------------------------------------ main loop
    def run(self) -> BinEpisodeLog:
        log = BinEpisodeLog()
        t0 = self.data.time
        empty_streak = 0
        while len(log.attempts) < self.cfg.max_attempts:
            if self.data.time - t0 > self.cfg.max_sim_time:
                log.stop_reason = "time budget"
                break
            hmap = self._observe()
            self.blocked = [(xy, n - 1) for xy, n in self.blocked if n > 1]
            grasp = self.choose_grasp(hmap)
            if grasp is None:
                empty_streak += 1
                if empty_streak >= 2 or self.cfg.is_baseline:
                    log.stop_reason = "bin reported empty"
                    break
                continue
            empty_streak = 0
            rec = AttemptRecord(len(log.attempts), grasp, self.data.time)
            log.attempts.append(rec)
            self._emit("grasp_chosen", rec)
            self._attempt(rec)
            rec.end_time = self.data.time
            self._emit("attempt_end", rec)
        else:
            log.stop_reason = "attempt budget"
        self.arm.move_joints(self.q_observe, self.cfg.observe_move_time)
        log.duration = self.data.time - t0
        return log

    def _attempt(self, rec: AttemptRecord) -> None:
        cfg, g = self.cfg, rec.grasp
        smart = not cfg.is_baseline
        target = g.position.copy()
        if self.injector is not None:
            off = self.injector.grasp_offset(rec.index)
            if off is not None:
                target[:2] += off
                rec.injected.append("off_center")

        escalate = smart and any(np.linalg.norm(target[:2] - s) < 0.04 for s in self.slip_spots)
        rec.escalated = escalate
        if escalate:
            target[2] = max(target[2] - 0.008, 0.021)
        self.set_grip_force(cfg.firm_grip_force if escalate else cfg.grip_force)
        self.set_opening(g.opening)

        above = target + np.array([0.0, 0.0, cfg.approach_height])
        self._move(above, g.yaw)

        knocked = False

        def descend_monitor() -> bool:
            nonlocal knocked
            tcp_z = self.data.site_xpos[self.h.robot.tcp_site][2]
            if self.injector is not None and not knocked and tcp_z < target[2] + 0.04:
                knocked = True
                if self.injector.maybe_knock(rec.index, target[:2], self.data):
                    rec.injected.append("knocked")
            return smart and self.robot_contact_force() > cfg.descent_contact_limit

        if not self._move(target, g.yaw, speed=0.25, monitor=descend_monitor):
            # Guarded move: contact close to the grasp height is fine (e.g. fingertips touching
            # the floor or brushing a neighbour) -- grasp from here. Earlier contact = collision.
            tcp_z = float(self.data.site_xpos[self.h.robot.tcp_site][2])
            if tcp_z > target[2] + cfg.contact_accept_band:
                rec.outcome = "collision"
                self._back_off(target, g.yaw)
                self._block(g.position[:2])
                return
            self._move(np.array([target[0], target[1], tcp_z + 0.003]), g.yaw, speed=0.1)
        self.arm.step(cfg.settle_time)

        self.data.ctrl[self._grip] = 0.0
        self.arm.step(cfg.grasp_time)
        width0 = self.finger_opening()
        if smart:
            fl, fr = self.finger_forces()
            rec.verify = (width0, fl, fr)
            if width0 < 0.004 or min(fl, fr) < cfg.min_finger_force:
                rec.outcome = "empty"
                self._back_off(target, g.yaw)
                self._block(g.position[:2], short=True)
                return

        bad_ticks = 0

        def holding_monitor() -> bool:
            nonlocal bad_ticks
            if not smart:
                return False
            fl, fr = self.finger_forces()
            bad = self.finger_opening() < width0 - cfg.slip_drop or fl + fr < cfg.min_finger_force
            bad_ticks = bad_ticks + 1 if bad else 0
            if bad_ticks >= cfg.slip_ticks:
                self._emit("slip_detected", rec)
                return True
            return False

        lift = target.copy()
        lift[2] = cfg.transit_z
        if not self._move(lift, g.yaw, speed=cfg.slow_lift_speed if escalate else None, monitor=holding_monitor):
            rec.outcome = "slip"
            if escalate:
                self._block(g.position[:2])  # a firm grasp slipped here too: try elsewhere first
            self.slip_spots.append(target[:2].copy())
            self.set_opening(0.08)
            self.arm.step(cfg.release_time)
            self._move(lift, g.yaw)
            return
        # Spread the drops over the tote so the delivered objects do not pile up and spill.
        slot = self.n_released % 6
        drop_xy = TOTE_CENTER + np.array([-0.09 + 0.09 * (slot % 3), -0.03 + 0.06 * (slot // 3)])
        drop = np.array([drop_xy[0], drop_xy[1], cfg.transit_z])
        if not self._move(drop, 0.0, monitor=holding_monitor):
            rec.outcome = "drop_transit"
            self.set_opening(0.08)
            return
        drop[2] = cfg.release_z
        if not self._move(drop, 0.0, monitor=holding_monitor):
            rec.outcome = "drop_transit"
            self.set_opening(0.08)
            return
        self.set_opening(0.08)
        self.arm.step(cfg.release_time)
        self.n_released += 1
        rec.outcome = "success" if smart else "released"
        drop[2] = cfg.transit_z
        self._move(drop, 0.0)

    def _block(self, xy: FloatArray, short: bool = False) -> None:
        """Block a failed grasp spot; repeated failures at the same spot block it for longer."""
        xy = np.asarray(xy, dtype=np.float64).copy()
        n_fail = 1 + sum(1 for p in self.fail_spots if np.linalg.norm(p - xy) < self.cfg.block_radius)
        self.fail_spots.append(xy)
        n_obs = (1 if short else self.cfg.block_observations) * n_fail
        self.blocked.append((xy, n_obs))

    def _back_off(self, target: FloatArray, yaw: float) -> None:
        self.set_opening(0.08)
        self.arm.step(self.cfg.release_time)
        self._move(target + np.array([0.0, 0.0, self.cfg.approach_height]), yaw)
