"""Scene loading and episode randomization.

The MJCF in ``assets/pick_place_scene.xml`` includes the unmodified MuJoCo Menagerie
Panda. At load time we use :class:`mujoco.MjSpec` to add a tool-centre-point (TCP)
site between the fingertip pads, so the vendored robot files stay untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
SCENE_XML = ASSETS_DIR / "pick_place_scene.xml"

CUBE_COLORS: tuple[str, ...] = ("red", "green", "blue", "yellow")
CUBE_HALF_SIZE = 0.02  # m
TCP_SITE = "tcp"
TCP_OFFSET_FROM_HAND = 0.105  # m along the hand z axis: centre of the fingertip pads
ARM_JOINTS: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
GRIPPER_ACTUATOR = "actuator8"
GRIPPER_KP = 1000.0  # N/m on the finger tendon (Menagerie default: 100)
GRIPPER_KD = 10.0  # N s/m (Menagerie default: 10)
GRIPPER_MAX_TENDON = 0.04  # m, tendon length at ctrl = 255 (fully open)
ROBOT_BODIES: tuple[str, ...] = (
    *(f"link{i}" for i in range(1, 8)),
    "hand",
    "left_finger",
    "right_finger",
)
HOME_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

# Cube spawn region (table frame == world frame, table top at z = 0).
SPAWN_X = (0.38, 0.62)
SPAWN_Y = (-0.12, 0.28)
SPAWN_MIN_SEPARATION = 0.09  # m between cube centres
TARGET_BODY = "target_zone"
TARGET_HALF_SIZE = 0.06  # half-width of the target pad
TARGET_PAD_TOP = 0.004  # z of the pad's top surface


@dataclass(frozen=True)
class SceneHandles:
    """Frequently used ids resolved once from the compiled model."""

    arm_qpos_adr: np.ndarray
    arm_dof_adr: np.ndarray
    arm_actuators: np.ndarray
    gripper_actuator: int
    tcp_site: int
    cube_bodies: dict[str, int]
    cube_qpos_adr: dict[str, int]
    target_xy: np.ndarray

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> SceneHandles:
        joints = [model.joint(name) for name in ARM_JOINTS]
        return cls(
            arm_qpos_adr=np.array([j.qposadr[0] for j in joints]),
            arm_dof_adr=np.array([j.dofadr[0] for j in joints]),
            arm_actuators=np.array([model.actuator(f"actuator{i}").id for i in range(1, 8)]),
            gripper_actuator=model.actuator(GRIPPER_ACTUATOR).id,
            tcp_site=model.site(TCP_SITE).id,
            cube_bodies={c: model.body(f"cube_{c}").id for c in CUBE_COLORS},
            cube_qpos_adr={c: model.joint(f"cube_{c}").qposadr[0] for c in CUBE_COLORS},
            target_xy=model.body(TARGET_BODY).pos[:2].copy(),
        )


def load_model(xml_path: Path = SCENE_XML) -> mujoco.MjModel:
    """Compile the scene with three load-time tweaks to the vendored Panda.

    1. A TCP site between the fingertip pads (IK target).
    2. Gravity compensation (``gravcomp=1`` on every robot body). The real Panda
       compensates gravity in its low-level controller; without it the stiff-but-
       finite position servos sag by ~5 mm at the TCP.
    3. A stiffer gripper servo. Menagerie's ``actuator8`` is a position servo with
       kp = 100 N/m on the finger tendon, so closing fully on a 4 cm cube squeezes
       with only ~2 N -- not enough to lift cubes heavier than ~0.1 kg. We raise kp
       (keeping the 0..255 ctrl -> 0..4 cm mapping) to get a ~20 N grasp, still well
       below the real Franka Hand's 70 N continuous force.
    """
    spec = mujoco.MjSpec.from_file(str(xml_path))
    apply_robot_tweaks(spec)
    return spec.compile()


def apply_robot_tweaks(spec: mujoco.MjSpec) -> None:
    """Apply the TCP site, gravity compensation and gripper gain (see :func:`load_model`) to a spec."""
    for name in ROBOT_BODIES:
        spec.body(name).gravcomp = 1.0
    gripper = spec.actuator(GRIPPER_ACTUATOR)
    gripper.gainprm[0] = GRIPPER_KP * GRIPPER_MAX_TENDON / 255.0
    gripper.biasprm[1] = -GRIPPER_KP
    gripper.biasprm[2] = -GRIPPER_KD
    spec.body("hand").add_site(
        name=TCP_SITE,
        pos=[0.0, 0.0, TCP_OFFSET_FROM_HAND],
        size=[0.004, 0.004, 0.004],
        rgba=[1.0, 0.0, 1.0, 0.0],  # invisible in renders; toggle alpha for debugging
    )


def sample_cube_poses(rng: np.random.Generator) -> dict[str, tuple[np.ndarray, float]]:
    """Sample non-overlapping cube positions (xy) and yaws inside the spawn region."""
    poses: dict[str, tuple[np.ndarray, float]] = {}
    while len(poses) < len(CUBE_COLORS):
        xy = np.array([rng.uniform(*SPAWN_X), rng.uniform(*SPAWN_Y)])
        if all(np.linalg.norm(xy - p) >= SPAWN_MIN_SEPARATION for p, _ in poses.values()):
            poses[CUBE_COLORS[len(poses)]] = (xy, float(rng.uniform(-np.pi, np.pi)))
    return poses


def reset_episode(model: mujoco.MjModel, data: mujoco.MjData, handles: SceneHandles, rng: np.random.Generator) -> None:
    """Put the arm at home with an open gripper and scatter the cubes randomly."""
    mujoco.mj_resetData(model, data)
    data.qpos[handles.arm_qpos_adr] = HOME_QPOS
    data.ctrl[handles.arm_actuators] = HOME_QPOS
    finger_adr = [model.joint(f"finger_joint{i}").qposadr[0] for i in (1, 2)]
    data.qpos[finger_adr] = 0.04
    data.ctrl[handles.gripper_actuator] = 255.0
    for color, (xy, yaw) in sample_cube_poses(rng).items():
        adr = handles.cube_qpos_adr[color]
        data.qpos[adr : adr + 3] = [xy[0], xy[1], CUBE_HALF_SIZE]
        data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)


@dataclass(frozen=True)
class RandomizationRanges:
    """Per-episode ranges for the "stress test" evaluation (uniform sampling)."""

    cube_mass: tuple[float, float] = (0.02, 0.25)  # kg (nominal 0.05)
    cube_friction: tuple[float, float] = (0.5, 1.2)  # sliding coefficient (nominal 1.0)
    light_scale: tuple[float, float] = (0.6, 1.3)  # multiplier on every light's diffuse colour


class DomainRandomizer:
    """Perturbs cube dynamics and scene lighting in place on a model.

    Nominal values are captured at construction so each episode samples around the
    original model rather than drifting.
    """

    def __init__(
        self, model: mujoco.MjModel, handles: SceneHandles, ranges: RandomizationRanges = RandomizationRanges()
    ):
        self.model = model
        self.ranges = ranges
        self.bodies = np.array(list(handles.cube_bodies.values()))
        self.geoms = np.array([model.geom(f"cube_{c}").id for c in handles.cube_bodies])
        self.mass0 = model.body_mass[self.bodies].copy()
        self.inertia0 = model.body_inertia[self.bodies].copy()
        self.friction0 = model.geom_friction[self.geoms].copy()
        self.light0 = model.light_diffuse.copy()
        self.headlight0 = model.vis.headlight.diffuse.copy()

    def apply(self, rng: np.random.Generator) -> None:
        r, n = self.ranges, len(self.bodies)
        mass = rng.uniform(*r.cube_mass, size=n)
        self.model.body_mass[self.bodies] = mass
        self.model.body_inertia[self.bodies] = self.inertia0 * (mass / self.mass0)[:, None]
        self.model.geom_friction[self.geoms, 0] = rng.uniform(*r.cube_friction, size=n)
        scale = rng.uniform(*r.light_scale)
        self.model.light_diffuse[:] = self.light0 * scale
        self.model.vis.headlight.diffuse[:] = self.headlight0 * scale
        # Recompute mass-dependent constants (e.g. dof_invweight0 used by the contact
        # solver); skipping this made heavy cubes blow up the simulation.
        mujoco.mj_setConst(self.model, mujoco.MjData(self.model))
