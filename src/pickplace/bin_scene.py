"""Cluttered-bin scene: procedurally generated object piles in a source bin.

``assets/bin_scene.xml`` holds the static cell (Panda, table, bin, drop tote,
cameras). :func:`build_bin_model` adds a random set of 8-15 free objects through
:class:`mujoco.MjSpec` -- boxes, cylinders, spheres and capsules sized like common
YCB items (cracker/sugar boxes, cans, balls, markers) -- and
:func:`settle_pile` drops them into the bin so they come to rest in a pile with
real occlusions. Failure-injection knobs (low-friction / heavy items, transparent
items) are part of the object specs so that a baseline and an improved pipeline
see exactly the same scene for a given seed.

Ground truth (object poses) is exposed here for *scoring and failure injection
only*; the picking pipeline never reads it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
from numpy.typing import NDArray

from pickplace.scene import ARM_JOINTS, ASSETS_DIR, GRIPPER_ACTUATOR, TCP_SITE, SceneHandles, apply_robot_tweaks

BIN_SCENE_XML = ASSETS_DIR / "bin_scene.xml"

BIN_CENTER = np.array([0.49, 0.08], dtype=np.float64)
BIN_INNER_HALF = np.array([0.17, 0.20], dtype=np.float64)  # inner half extents (x, y)
BIN_FLOOR_Z = 0.005  # top of the bin's floor plate
BIN_WALL_TOP = 0.05
TOTE_CENTER = np.array([0.42, -0.32], dtype=np.float64)
TOTE_HALF = np.array([0.152, 0.072], dtype=np.float64)
TRANSPARENT_GROUP = 4  # geom group of transparent objects (off by default in MjvOption; see DepthCamera)

FloatArray = NDArray[np.float64]

# name -> (geom type, nominal half-size(s), mass range kg). Sizes are perturbed +-10 %.
OBJECT_LIBRARY: dict[str, tuple[str, tuple[float, ...], tuple[float, float]]] = {
    "cracker_box": ("box", (0.052, 0.028, 0.02), (0.10, 0.20)),
    "sugar_box": ("box", (0.045, 0.025, 0.018), (0.08, 0.15)),
    "block": ("box", (0.022, 0.022, 0.022), (0.04, 0.10)),
    "brick": ("box", (0.04, 0.02, 0.015), (0.05, 0.12)),
    "can": ("cylinder", (0.028, 0.04), (0.10, 0.25)),
    "small_can": ("cylinder", (0.022, 0.03), (0.05, 0.12)),
    "ball": ("sphere", (0.028,), (0.04, 0.10)),
    "marker": ("capsule", (0.012, 0.045), (0.02, 0.05)),
}
PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.85, 0.15, 0.1),
    (0.1, 0.65, 0.2),
    (0.15, 0.3, 0.85),
    (0.9, 0.75, 0.1),
    (0.85, 0.45, 0.1),
    (0.6, 0.2, 0.7),
    (0.1, 0.7, 0.7),
    (0.9, 0.9, 0.85),
)


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    kind: str  # library key
    geom_type: str  # box | cylinder | sphere | capsule
    size: tuple[float, ...]
    mass: float
    friction: float
    rgba: tuple[float, float, float, float]
    transparent: bool = False
    slippery: bool = False  # failure injection: low friction and heavy


@dataclass(frozen=True)
class FailureInjection:
    """Per-episode failure-injection settings (applied identically to every method)."""

    n_slippery: int = 0  # objects with friction 0.12 and mass 0.30-0.40 kg
    n_transparent: int = 0  # glass-like objects: invalid / see-through depth pixels
    off_center_prob: float = 0.0  # per attempt: executed grasp offset by `off_center_dist`
    off_center_dist: float = 0.02
    knock_prob: float = 0.0  # per attempt: target object is shoved during the descent


@dataclass(frozen=True)
class EpisodeConfig:
    n_objects: tuple[int, int] = (8, 15)  # inclusive range
    injection: FailureInjection = field(default_factory=FailureInjection)


def sample_objects(rng: np.random.Generator, cfg: EpisodeConfig) -> list[ObjectSpec]:
    n = int(rng.integers(cfg.n_objects[0], cfg.n_objects[1] + 1))
    kinds = list(OBJECT_LIBRARY)
    inj = cfg.injection
    order = rng.permutation(n)
    slippery = set(order[: inj.n_slippery].tolist())
    transparent = set(order[inj.n_slippery : inj.n_slippery + inj.n_transparent].tolist())
    objs: list[ObjectSpec] = []
    for i in range(n):
        if i in transparent:
            kind = "can"  # glass jar / bottle
        else:
            kind = kinds[int(rng.integers(len(kinds)))]
        geom_type, size0, mass_range = OBJECT_LIBRARY[kind]
        size = tuple(float(s * rng.uniform(0.9, 1.1)) for s in size0)
        mass = float(rng.uniform(*mass_range))
        friction = float(rng.uniform(0.6, 1.0))
        color = PALETTE[int(rng.integers(len(PALETTE)))]
        rgba = (*color, 1.0)
        if i in slippery:
            friction, mass = 0.12, float(rng.uniform(0.30, 0.40))
        if i in transparent:
            rgba = (0.75, 0.88, 0.95, 0.28)
        objs.append(ObjectSpec(f"obj{i}", kind, geom_type, size, mass, friction, rgba, i in transparent, i in slippery))
    return objs


_GEOM_TYPES = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
}


def build_bin_model(objects: list[ObjectSpec]) -> mujoco.MjModel:
    """Compile the bin scene with the given objects (one free body + geom each)."""
    spec = mujoco.MjSpec.from_file(str(BIN_SCENE_XML))
    apply_robot_tweaks(spec)
    for k, obj in enumerate(objects):
        body = spec.worldbody.add_body(name=obj.name, pos=[2.0 + 0.2 * k, 2.0, 0.1])
        body.add_freejoint(name=obj.name)
        size = list(obj.size) + [0.0] * (3 - len(obj.size))
        body.add_geom(
            name=obj.name,
            type=_GEOM_TYPES[obj.geom_type],
            size=size,
            mass=obj.mass,
            friction=[obj.friction, 0.01, 0.002],
            condim=6,  # with rolling friction: real balls and cans do not roll forever
            priority=1,
            solref=[0.005, 1.0],
            rgba=list(obj.rgba),
            group=TRANSPARENT_GROUP if obj.transparent else 0,
        )
    return spec.compile()


@dataclass(frozen=True)
class BinHandles:
    """Ids for the bin scene. ``robot`` is compatible with the arm controller / IK."""

    robot: SceneHandles
    object_bodies: NDArray[np.int64]
    object_geoms: NDArray[np.int64]
    object_qpos_adr: NDArray[np.int64]
    robot_geoms: frozenset[int]
    left_pad_geoms: frozenset[int]
    right_pad_geoms: frozenset[int]

    @classmethod
    def from_model(cls, model: mujoco.MjModel, objects: list[ObjectSpec]) -> BinHandles:
        joints = [model.joint(name) for name in ARM_JOINTS]
        robot = SceneHandles(
            arm_qpos_adr=np.array([j.qposadr[0] for j in joints]),
            arm_dof_adr=np.array([j.dofadr[0] for j in joints]),
            arm_actuators=np.array([model.actuator(f"actuator{i}").id for i in range(1, 8)]),
            gripper_actuator=model.actuator(GRIPPER_ACTUATOR).id,
            tcp_site=model.site(TCP_SITE).id,
            cube_bodies={},
            cube_qpos_adr={},
            target_xy=TOTE_CENTER.copy(),
        )
        robot_root = model.body("link0").id
        robot_geoms = frozenset(g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == robot_root)

        def pads(body: str) -> frozenset[int]:
            b = model.body(body).id
            # All colliding geoms of the finger body (fingertip pads + finger mesh).
            return frozenset(
                g
                for g in range(model.ngeom)
                if model.geom_bodyid[g] == b and (model.geom_contype[g] or model.geom_conaffinity[g])
            )

        return cls(
            robot=robot,
            object_bodies=np.array([model.body(o.name).id for o in objects], dtype=np.int64),
            object_geoms=np.array([model.geom(o.name).id for o in objects], dtype=np.int64),
            object_qpos_adr=np.array([model.joint(o.name).qposadr[0] for o in objects], dtype=np.int64),
            robot_geoms=robot_geoms,
            left_pad_geoms=pads("left_finger"),
            right_pad_geoms=pads("right_finger"),
        )


def _random_quat(rng: np.random.Generator, geom_type: str) -> FloatArray:
    """Random resting-ish orientation: random yaw, and a random face/axis up."""
    yaw = rng.uniform(-np.pi, np.pi)
    q_yaw = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    if geom_type in ("cylinder", "capsule") and rng.random() < 0.6:
        q_tilt = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])  # lying on its side
    elif geom_type == "box" and rng.random() < 0.3:
        q_tilt = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])
    else:
        q_tilt = np.array([1.0, 0.0, 0.0, 0.0])
    q = np.empty(4)
    mujoco.mju_mulQuat(q, q_yaw, q_tilt)
    return q


def settle_pile(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: BinHandles,
    objects: list[ObjectSpec],
    rng: np.random.Generator,
    q_arm: FloatArray,
    settle_time: float = 1.6,
) -> None:
    """Reset, park the arm at ``q_arm`` and drop the objects into the bin from above."""
    mujoco.mj_resetData(model, data)
    data.qpos[handles.robot.arm_qpos_adr] = q_arm
    data.ctrl[handles.robot.arm_actuators] = q_arm
    for i in (1, 2):
        data.qpos[model.joint(f"finger_joint{i}").qposadr[0]] = 0.04
    data.ctrl[handles.robot.gripper_actuator] = 255.0
    spawn_half = BIN_INNER_HALF - np.array([0.04, 0.04])
    for k, obj in enumerate(objects):
        adr = handles.object_qpos_adr[k]
        xy = BIN_CENTER + rng.uniform(-spawn_half, spawn_half)
        data.qpos[adr : adr + 3] = [xy[0], xy[1], 0.06 + 0.045 * k]
        data.qpos[adr + 3 : adr + 7] = _random_quat(rng, obj.geom_type)
    mujoco.mj_forward(model, data)
    for _ in range(round(settle_time / model.opt.timestep)):
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def in_bin(xyz: FloatArray) -> bool:
    return bool(np.all(np.abs(xyz[:2] - BIN_CENTER) < BIN_INNER_HALF + 0.005) and xyz[2] < 0.2)


def in_tote(xyz: FloatArray) -> bool:
    return bool(np.all(np.abs(xyz[:2] - TOTE_CENTER) < TOTE_HALF + 0.01) and xyz[2] < 0.15)
