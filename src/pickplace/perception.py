"""RGB-D perception: colour segmentation + pinhole back-projection.

Everything the planner knows about the cubes comes from here. The overhead camera
is rendered with :class:`mujoco.Renderer` (RGB and metric depth); cubes are
segmented in HSV space with OpenCV, and every pixel of a cube's mask is lifted to
world coordinates using intrinsics derived from ``cam_fovy`` and extrinsics from
``cam_xpos`` / ``cam_xmat``.

Camera model (MuJoCo / OpenGL convention): the camera looks along its local -z
axis, +x points right in the image and +y points up. For pixel (u, v) (column,
row, origin top-left) with metric depth d along the optical axis::

    f   = (H / 2) / tan(fovy / 2)                    # square pixels
    p_c = [ (u + 0.5 - W/2) * d / f,
           -(v + 0.5 - H/2) * d / f,
           -d ]
    p_w = cam_xpos + cam_xmat @ p_c
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

from pickplace.scene import CUBE_HALF_SIZE

# OpenCV HSV ranges (H in [0, 180)). Red wraps around 0, hence two bands.
HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 120, 60), (8, 255, 255)), ((172, 120, 60), (180, 255, 255))],
    "yellow": [((22, 120, 80), (35, 255, 255))],
    "green": [((45, 120, 50), (80, 255, 255))],
    "blue": [((110, 150, 50), (130, 255, 255))],
}
MIN_BLOB_PIXELS = 30
# Cubes on the table have their top face at ~4 cm; the robot's own (bluish/greenish)
# parts are far higher, so a height gate rejects them.
MAX_TOP_HEIGHT = 0.20


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_model(cls, model: mujoco.MjModel, cam_id: int, width: int, height: int) -> "CameraIntrinsics":
        f = 0.5 * height / np.tan(np.deg2rad(model.cam_fovy[cam_id]) / 2.0)
        return cls(width, height, f, f, width / 2.0, height / 2.0)

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Detection:
    """A cube estimate in world coordinates."""

    color: str
    position: np.ndarray  # cube centre (x, y, z) in metres
    yaw: float  # rotation about world z, wrapped to [-pi/4, pi/4)
    pixel_count: int


def backproject(
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    intr: CameraIntrinsics,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
) -> np.ndarray:
    """Lift pixel coordinates with metric depth to world points, shape (N, 3)."""
    x = (np.asarray(u, dtype=float) + 0.5 - intr.cx) * depth / intr.fx
    y = -(np.asarray(v, dtype=float) + 0.5 - intr.cy) * depth / intr.fy
    p_cam = np.stack([x, y, -np.asarray(depth, dtype=float)], axis=-1)
    return cam_pos + p_cam @ cam_mat.T


def project(point: np.ndarray, intr: CameraIntrinsics, cam_pos: np.ndarray, cam_mat: np.ndarray) -> np.ndarray:
    """Project a world point to (u, v) pixel coordinates (inverse of :func:`backproject`)."""
    p_cam = cam_mat.T @ (np.asarray(point) - cam_pos)
    d = -p_cam[2]
    return np.array([intr.cx + p_cam[0] * intr.fx / d - 0.5, intr.cy - p_cam[1] * intr.fy / d - 0.5])


def segment(rgb: np.ndarray, color: str) -> np.ndarray:
    """Binary mask (uint8, 0/255) of pixels matching ``color``."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for lo, hi in HSV_RANGES[color]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


@dataclass
class SensorNoise:
    """Additive Gaussian noise applied to rendered images (a crude real-sensor stand-in)."""

    rng: np.random.Generator
    rgb_std: float = 6.0  # intensity levels (0..255)
    depth_std: float = 0.002  # m, per pixel

    def apply(self, rgb: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        noisy_rgb = np.clip(rgb + self.rng.normal(0.0, self.rgb_std, rgb.shape), 0, 255).astype(np.uint8)
        noisy_depth = (depth + self.rng.normal(0.0, self.depth_std, depth.shape)).astype(np.float32)
        return noisy_rgb, noisy_depth


class OverheadCamera:
    """Renders the fixed overhead RGB-D camera and detects coloured cubes."""

    def __init__(
        self,
        model: mujoco.MjModel,
        camera: str = "overhead",
        width: int = 640,
        height: int = 480,
        noise: SensorNoise | None = None,
    ):
        self.model = model
        self.noise = noise
        self.cam_id = model.camera(camera).id
        self.intrinsics = CameraIntrinsics.from_model(model, self.cam_id, width, height)
        self._renderer = mujoco.Renderer(model, height=height, width=width)

    def close(self) -> None:
        self._renderer.close()

    def render(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Return (rgb uint8 HxWx3, depth float32 HxW in metres)."""
        self._renderer.update_scene(data, camera=self.cam_id)
        rgb = self._renderer.render().copy()
        self._renderer.enable_depth_rendering()
        depth = self._renderer.render().copy()
        self._renderer.disable_depth_rendering()
        if self.noise is not None:
            rgb, depth = self.noise.apply(rgb, depth)
        return rgb, depth

    def extrinsics(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        return data.cam_xpos[self.cam_id].copy(), data.cam_xmat[self.cam_id].reshape(3, 3).copy()

    def detect(self, data: mujoco.MjData, colors: tuple[str, ...]) -> dict[str, Detection]:
        """Detect each requested cube colour; missing colours are omitted from the result."""
        rgb, depth = self.render(data)
        return self.detect_in_images(rgb, depth, data, colors)

    def detect_in_images(
        self, rgb: np.ndarray, depth: np.ndarray, data: mujoco.MjData, colors: tuple[str, ...]
    ) -> dict[str, Detection]:
        cam_pos, cam_mat = self.extrinsics(data)
        detections: dict[str, Detection] = {}
        for color in colors:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(segment(rgb, color))
            best: Detection | None = None
            for label in range(1, n):
                if stats[label, cv2.CC_STAT_AREA] < MIN_BLOB_PIXELS:
                    continue
                v, u = np.nonzero(labels == label)
                pts = backproject(u, v, depth[v, u], self.intrinsics, cam_pos, cam_mat)
                top_z = float(np.median(pts[:, 2]))
                if top_z > MAX_TOP_HEIGHT:
                    continue  # part of the robot, not a cube
                # Only top-face pixels are used for x/y: side faces seen in perspective
                # would bias the centroid away from the optical axis.
                top = pts[np.abs(pts[:, 2] - top_z) < 0.006]
                centre = np.array([*top[:, :2].mean(axis=0), top_z - CUBE_HALF_SIZE])
                (_, _), (_, _), angle = cv2.minAreaRect((1000.0 * top[:, :2]).astype(np.float32))  # mm
                yaw = (np.deg2rad(angle) + np.pi / 4) % (np.pi / 2) - np.pi / 4
                if best is None or len(top) > best.pixel_count:
                    best = Detection(color, centre, float(yaw), len(top))
            if best is not None:
                detections[color] = best
        return detections
