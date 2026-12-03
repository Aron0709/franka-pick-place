"""Run one pick-and-place episode and record it, or watch it live.

Headless (default): renders the angled "showcase" camera to ``media/demo.mp4`` and
``media/demo.gif``, plus ``media/perception.png`` showing what the overhead RGB-D
camera sees and what the detector extracted.

    python scripts/demo.py --seed 3

Interactive viewer (macOS requires the ``mjpython`` launcher shipped with mujoco):

    mjpython scripts/demo.py --viewer        # macOS
    python   scripts/demo.py --viewer        # Linux / Windows
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, cast

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from pickplace.perception import OverheadCamera, backproject, project
from pickplace.scene import CUBE_COLORS, CUBE_HALF_SIZE, SceneHandles, load_model, reset_episode
from pickplace.task import Phase, PickPlaceTask

MEDIA_DIR = Path(__file__).resolve().parents[1] / "media"
LABEL_RGB = {"red": (230, 60, 60), "green": (60, 200, 80), "blue": (80, 120, 255), "yellow": (240, 210, 40)}


class Recorder:
    """Step callback that grabs showcase-camera frames at a fixed video rate."""

    def __init__(self, model: mujoco.MjModel, fps: int, width: int, height: int):
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.period = 1.0 / fps
        self.next_time = 0.0
        self.frames: list[np.ndarray] = []
        self.label = ""

    def set_phase(self, phase: Phase, color: str, data: mujoco.MjData) -> None:
        self.label = f"{phase.name}  [{color}]"

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if data.time + 1e-9 < self.next_time:
            return
        self.next_time += self.period
        self.renderer.update_scene(data, camera="showcase")
        frame = self.renderer.render().copy()
        h = frame.shape[0]
        cv2.putText(frame, self.label, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, h / 700, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, self.label, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, h / 700, (255, 255, 255), 2, cv2.LINE_AA)
        self.frames.append(frame)


def perception_figure(camera: OverheadCamera, data: mujoco.MjData) -> np.ndarray:
    """Overhead RGB with detections drawn, side by side with the height map from depth."""
    rgb, depth = camera.render(data)
    detections = camera.detect_in_images(rgb, depth, data, CUBE_COLORS)
    cam_pos, cam_mat = camera.extrinsics(data)
    vis = rgb.copy()
    for det in detections.values():
        c, s = np.cos(det.yaw), np.sin(det.yaw)
        top = det.position + [0.0, 0.0, CUBE_HALF_SIZE]
        corners = [
            top + CUBE_HALF_SIZE * np.array([c * a - s * b, s * a + c * b, 0.0])
            for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
        pts = np.array([project(p, camera.intrinsics, cam_pos, cam_mat) for p in corners], dtype=np.int32)
        cv2.polylines(vis, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)
        u, v = project(top, camera.intrinsics, cam_pos, cam_mat).astype(int)
        cv2.drawMarker(vis, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 12, 2)
        text = f"({det.position[0]:.3f}, {det.position[1]:.3f}) m  {np.rad2deg(det.yaw):+.0f} deg"
        cv2.putText(vis, text, (u + 18, v + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, text, (u + 18, v + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, LABEL_RGB[det.color], 1, cv2.LINE_AA)
    # Height map: every depth pixel back-projected to world z, coloured 0..10 cm.
    v, u = np.indices(depth.shape)
    height = backproject(u.ravel(), v.ravel(), depth.ravel(), camera.intrinsics, cam_pos, cam_mat)[:, 2]
    height_u8 = (255 * np.clip(height.reshape(depth.shape) / 0.1, 0, 1)).astype(np.uint8)
    height_vis = cv2.cvtColor(cv2.applyColorMap(height_u8, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    cv2.putText(
        height_vis,
        "height from depth (0-10 cm)",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return np.hstack([vis, height_vis])


def run_headless(seed: int, fps: int, gif_width: int) -> None:
    model = load_model()
    data = mujoco.MjData(model)
    handles = SceneHandles.from_model(model)
    reset_episode(model, data, handles, np.random.default_rng(seed))
    camera = OverheadCamera(model)
    recorder = Recorder(model, fps=fps, width=960, height=720)
    task = PickPlaceTask(model, data, handles, camera, on_phase=recorder.set_phase)
    task.arm.callbacks.append(recorder)

    MEDIA_DIR.mkdir(exist_ok=True)
    task.arm.move_joints(task.q_observe, task.cfg.observe_move_time)
    imageio.imwrite(MEDIA_DIR / "perception.png", perception_figure(camera, data))
    log = task.run()
    recorder.label = "DONE"
    task.arm.step(1.0)
    print(
        f"episode finished in {log.duration:.1f} s sim time; stacked: "
        f"{[c for c, cube in log.cubes.items() if cube.placed]}"
    )

    frames = recorder.frames
    imageio.mimwrite(MEDIA_DIR / "demo.mp4", cast(Any, frames), fps=fps, quality=8, macro_block_size=8)
    # GIF: half frame rate, downscaled, 2x playback speed to keep it short and small.
    h, w = frames[0].shape[:2]
    gif_size = (gif_width, round(h * gif_width / w))
    gif_frames = [cv2.resize(f, gif_size, interpolation=cv2.INTER_AREA) for f in frames[::4]]
    imageio.mimwrite(MEDIA_DIR / "demo.gif", cast(Any, gif_frames), duration=1000 * 4 / fps / 2, loop=0)
    imageio.imwrite(MEDIA_DIR / "frame.png", frames[len(frames) // 3])
    for name in ("demo.mp4", "demo.gif", "perception.png", "frame.png"):
        print(f"wrote {MEDIA_DIR / name} ({(MEDIA_DIR / name).stat().st_size / 1e6:.2f} MB)")
    camera.close()
    recorder.renderer.close()


def run_viewer(seed: int) -> None:
    import mujoco.viewer

    model = load_model()
    data = mujoco.MjData(model)
    handles = SceneHandles.from_model(model)
    reset_episode(model, data, handles, np.random.default_rng(seed))
    camera = OverheadCamera(model)
    task = PickPlaceTask(model, data, handles, camera)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        wall_start, sim_start = time.perf_counter(), data.time

        def sync(_: mujoco.MjModel, d: mujoco.MjData) -> None:
            if not viewer.is_running():
                raise SystemExit
            viewer.sync()
            lag = (d.time - sim_start) - (time.perf_counter() - wall_start)
            if lag > 0:
                time.sleep(lag)  # run at real time

        task.arm.callbacks.append(sync)
        task.run()
        while viewer.is_running():
            task.arm.step(0.05)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--gif-width", type=int, default=480)
    args = parser.parse_args()
    if args.viewer:
        run_viewer(args.seed)
    else:
        run_headless(args.seed, args.fps, args.gif_width)


if __name__ == "__main__":
    main()
