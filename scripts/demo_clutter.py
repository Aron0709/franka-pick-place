"""Before/after GIFs and a perception figure for the cluttered-bin extension.

    python scripts/demo_clutter.py --what clutter       # media/clutter_before_after.gif
    python scripts/demo_clutter.py --what transparent   # media/transparent_before_after.gif
    python scripts/demo_clutter.py --what soft          # media/soft_before_after.gif
    python scripts/demo_clutter.py --what perception    # media/clutter_perception.png
    python scripts/demo_clutter.py --what vision        # media/vision_perception.png (OWLv2 + SAM)

Each GIF runs the baseline (left) and the recovery pipeline (right) on the same seed:
same pile, same injected failures. The "in tote" counter in the label is ground truth,
shown for the viewer only.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from numpy.typing import NDArray

from pickplace.bin_scene import (
    TRANSPARENT_GROUP,
    BinHandles,
    EpisodeConfig,
    build_bin_model,
    in_tote,
    sample_objects,
    settle_pile,
)
from pickplace.bin_task import AttemptRecord, BinPickingTask, BinTaskConfig, DepthCamera, FailureInjector
from pickplace.grasping import CELL, MAP_LO, detect_grasps, naive_grasp
from pickplace.soft_grasp import SPONGE_FRICTION, SPONGE_MASS, build_soft_model, payload_grip_force, shift_sponge

MEDIA_DIR = Path(__file__).resolve().parents[1] / "media"
Frame = NDArray[np.uint8]


def _label(frame: Frame, lines: list[str]) -> Frame:
    out = frame.copy()
    for k, text in enumerate(lines):
        y = 22 + 20 * k
        cv2.putText(out, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


class Recorder:
    def __init__(self, model: mujoco.MjModel, cam: str, size: tuple[int, int], every: int):
        self.renderer = mujoco.Renderer(model, height=size[1], width=size[0])
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[TRANSPARENT_GROUP] = 1
        self.cam = cam
        self.every = every
        self.ticks = 0
        self.frames: list[Frame] = []
        self.lines: Callable[[], list[str]] = list

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.ticks += 1
        if self.ticks % self.every == 0:
            self.renderer.update_scene(data, camera=self.cam, scene_option=self.opt)
            self.frames.append(_label(self.renderer.render().copy(), self.lines()))


def record_bin(seed: int, condition: str, method: str, max_attempts: int, size: tuple[int, int]) -> list[Frame]:
    import evaluate_clutter as ev  # scripts/ is on sys.path when run as a script

    inj = ev.CONDITIONS[condition]
    rng = np.random.default_rng(seed)
    objects = sample_objects(rng, EpisodeConfig(injection=inj))
    model = build_bin_model(objects)
    handles = BinHandles.from_model(model, objects)
    data = mujoco.MjData(model)
    camera = DepthCamera(model, np.random.default_rng([seed, 7]))
    cfg = BinTaskConfig(method=method, max_attempts=max_attempts)
    state = {"attempt": 0, "last": "-"}

    def on_event(name: str, rec: AttemptRecord, d: mujoco.MjData) -> None:
        if name == "grasp_chosen":
            state["attempt"] = rec.index + 1
        elif name == "attempt_end":
            inj_txt = f" [{', '.join(rec.injected)}]" if rec.injected else ""
            state["last"] = rec.outcome + inj_txt

    task = BinPickingTask(
        model,
        data,
        handles,
        camera,
        cfg,
        rng=np.random.default_rng([seed, 3]),
        injector=FailureInjector(model, handles, inj, seed),
        on_event=on_event,
    )
    settle_pile(model, data, handles, objects, rng, task.q_observe)
    rec = Recorder(model, "showcase", size, every=25)
    title = "BASELINE: naive grasp, no checks" if method == "baseline" else "RECOVERY: antipodal + verify + re-grasp"

    def lines() -> list[str]:
        tote = sum(in_tote(data.xpos[b]) for b in handles.object_bodies)
        return [title, f"attempt {state['attempt']}  in tote {tote}/{len(objects)}", f"last: {state['last']}"]

    rec.lines = lines
    task.arm.callbacks.append(rec)
    task.run()
    for _ in range(10):
        rec(model, data)
    camera.close()
    return rec.frames


def side_by_side(left: list[Frame], right: list[Frame], stride: int) -> list[Frame]:
    n = max(len(left), len(right))
    left = left + [left[-1]] * (n - len(left))
    right = right + [right[-1]] * (n - len(right))
    gap = np.full((left[0].shape[0], 4, 3), 255, np.uint8)
    return [np.hstack([a, gap, b]) for a, b in zip(left, right, strict=True)][::stride]


def save_gif(frames: list[Frame], name: str, fps: float) -> None:
    path = MEDIA_DIR / name
    imageio.mimwrite(path, cast(Any, frames), duration=1000.0 / fps, loop=0)
    print(f"wrote {path} ({len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB)")


def perception_figure(seed: int, condition: str) -> None:
    import evaluate_clutter as ev

    inj = ev.CONDITIONS[condition]
    rng = np.random.default_rng(seed)
    objects = sample_objects(rng, EpisodeConfig(injection=inj))
    model = build_bin_model(objects)
    handles = BinHandles.from_model(model, objects)
    data = mujoco.MjData(model)
    camera = DepthCamera(model, np.random.default_rng([seed, 7]))
    task = BinPickingTask(model, data, handles, camera, BinTaskConfig())
    settle_pile(model, data, handles, objects, rng, task.q_observe)
    rgb = camera.render_rgb(data)
    depth = camera.render_depth(data)
    cam_pos, cam_mat = camera.extrinsics(data)
    from pickplace.grasping import build_height_map

    hmap = build_height_map(depth, camera.intrinsics, cam_pos, cam_mat)
    camera.close()
    # Crop everything to the bin region of the image.
    d_vis = np.clip((depth - 0.8) / 0.12, 0, 1)
    d_vis = (255 * (1 - d_vis)).astype(np.uint8)
    d_rgb = np.asarray(cv2.applyColorMap(d_vis, cv2.COLORMAP_VIRIDIS)[:, :, ::-1], dtype=np.uint8).copy()
    d_rgb[depth <= 0] = (255, 0, 255)  # invalid pixels (transparent object) in magenta

    # Height map with grasps: transpose so that it has the same orientation as the image.
    h = np.clip(hmap.heights / 0.1, 0, 1)
    hm_img = cv2.applyColorMap((255 * h).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, :, ::-1]
    hm_img = np.ascontiguousarray(np.flipud(np.transpose(hm_img, (1, 0, 2))))
    scale = 3
    hm_img = cv2.resize(hm_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    hm_img[np.flipud(hmap.holes.T).repeat(scale, 0).repeat(scale, 1)] = (255, 0, 255)

    def to_px(xy: NDArray[np.float64]) -> tuple[int, int]:
        ij = (xy - MAP_LO) / CELL
        return int(ij[0] * scale), int((hmap.shape[1] - ij[1]) * scale)

    for g, color in [(gr, (255, 255, 255)) for gr in detect_grasps(hmap, np.random.default_rng(0))[:6]] + [
        (naive_grasp(hmap), (255, 80, 80))
    ]:
        if g is None:
            continue
        u = np.array([np.cos(g.yaw), np.sin(g.yaw)]) * g.opening / 2
        p0, p1 = to_px(g.position[:2] - u), to_px(g.position[:2] + u)
        cv2.line(hm_img, p0, p1, color, 2, cv2.LINE_AA)
        for p in (p0, p1):
            cv2.circle(hm_img, p, 4, color, -1, cv2.LINE_AA)
    target_h = 360

    def fit(img: Frame) -> Frame:
        size = (round(img.shape[1] * target_h / img.shape[0]), target_h)
        return np.asarray(cv2.resize(img, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)

    panels = [
        _label(fit(rgb[0:480, 120:520]), ["overhead RGB (not used)"]),
        _label(fit(d_rgb[0:480, 120:520]), ["depth (magenta = no return)"]),
        _label(fit(np.asarray(hm_img, dtype=np.uint8)), ["height map + grasps", "white: antipodal, red: naive"]),
    ]
    gap = np.full((target_h, 6, 3), 255, np.uint8)
    fig = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    path = MEDIA_DIR / "clutter_perception.png"
    imageio.imwrite(path, fig)
    print(f"wrote {path}")


def record_soft(method: str, young: float, seed: int, size: tuple[int, int]) -> list[Frame]:
    model = build_soft_model(young)
    data = mujoco.MjData(model)
    handles = BinHandles.from_model(model, [])
    rng = np.random.default_rng(seed)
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
    task.arm.step(0.6)
    g = detect_grasps(camera.height_map(data), rng)[0]
    camera.close()
    limit = 100.0 if method == "position" else payload_grip_force(SPONGE_MASS, SPONGE_FRICTION)
    rec = Recorder(model, "showcase", size, every=3)
    title = "position-controlled closing" if method == "position" else "force-limited closing"
    rec.lines = lambda: [
        title,
        f"finger contact force {sum(task.finger_forces()):5.1f} N",
        f"tendon force limit {limit:.1f} N",
    ]
    task.arm.callbacks.append(rec)
    # Zoomed camera on the sponge: re-aim the showcase camera.
    model.cam_pos[model.camera("showcase").id] = [g.position[0] + 0.32, g.position[1] + 0.18, 0.22]
    model.body_pos[model.body("showcase_target").id] = [g.position[0], g.position[1], 0.05]
    task.set_grip_force(limit)
    task.set_opening(g.opening)
    task._move(g.position + np.array([0.0, 0.0, 0.1]), g.yaw)
    task._move(g.position, g.yaw, speed=0.2)
    data.ctrl[handles.robot.gripper_actuator] = 0.0
    task.arm.step(0.6)
    lift = g.position.copy()
    lift[2] = 0.16
    task._move(lift, g.yaw, speed=0.2)
    task.arm.step(0.5)
    return rec.frames


def vision_figure(seed: int, condition: str = "transparent") -> None:
    """OWLv2 boxes + SAM masks, the depth image, and the mask-based grasps on the height map."""
    import evaluate_clutter as ev

    from pickplace.grasping import build_height_map
    from pickplace.vision import OwlSamSegmenter, detect_grasps_vision, mask_regions

    inj = ev.CONDITIONS[condition]
    rng = np.random.default_rng(seed)
    objects = sample_objects(rng, EpisodeConfig(injection=inj))
    model = build_bin_model(objects)
    handles = BinHandles.from_model(model, objects)
    data = mujoco.MjData(model)
    camera = DepthCamera(model, np.random.default_rng([seed, 7]))
    task = BinPickingTask(model, data, handles, camera, BinTaskConfig())
    settle_pile(model, data, handles, objects, rng, task.q_observe)
    rgb = camera.render_rgb(data)
    depth = camera.render_depth(data)
    cam_pos, cam_mat = camera.extrinsics(data)
    camera_intr = camera.intrinsics
    camera.close()
    hmap = build_height_map(depth, camera_intr, cam_pos, cam_mat)
    dets = OwlSamSegmenter().detect(rgb)
    regions = mask_regions(dets, depth, camera_intr, cam_pos, cam_mat, hmap.shape)
    grasps = detect_grasps_vision(hmap, depth, dets, camera_intr, cam_pos, cam_mat, np.random.default_rng(0))

    # Panel 1: RGB with SAM masks and OWLv2 boxes / labels.
    vis = rgb.copy()
    colors = np.random.default_rng(1).integers(60, 255, (max(1, len(dets)), 3))
    invisible = {id(r.detection) for r in regions if r.depth_invisible}
    for k, det in enumerate(dets):
        c = (255, 0, 255) if id(det) in invisible else tuple(int(x) for x in colors[k])
        vis[det.mask] = (0.45 * vis[det.mask] + 0.55 * np.array(c)).astype(np.uint8)
    up = 2
    vis = cv2.resize(vis, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    for det in dets:
        b = (det.box * up).astype(int)
        cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (255, 255, 255), 1)
        name = det.label.removeprefix("a ").removeprefix("an ").replace("transparent ", "")
        cv2.putText(vis, f"{name} {det.score:.2f}", (b[0] + 2, b[1] + 12), 0, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

    d_vis = (255 * (1 - np.clip((depth - 0.8) / 0.12, 0, 1))).astype(np.uint8)
    d_rgb = np.asarray(cv2.applyColorMap(d_vis, cv2.COLORMAP_VIRIDIS)[:, :, ::-1], dtype=np.uint8).copy()
    d_rgb[depth <= 0] = (255, 0, 255)

    h = np.clip(hmap.heights / 0.1, 0, 1)
    hm_img = cv2.applyColorMap((255 * h).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, :, ::-1]
    hm_img = np.ascontiguousarray(np.flipud(np.transpose(hm_img, (1, 0, 2))))
    scale = 3
    hm_img = cv2.resize(hm_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for r in regions:
        m = np.flipud(r.cells.T).repeat(scale, 0).repeat(scale, 1).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = (255, 0, 255) if r.depth_invisible else (230, 230, 230)
        cv2.drawContours(hm_img, contours, -1, color, 2 if r.depth_invisible else 1)

    def to_px(xy: NDArray[np.float64]) -> tuple[int, int]:
        ij = (xy - MAP_LO) / CELL
        return int(ij[0] * scale), int((hmap.shape[1] - ij[1]) * scale)

    for g in grasps[:8]:
        color = (255, 0, 255) if g.from_hole else (255, 255, 255)
        u = np.array([np.cos(g.yaw), np.sin(g.yaw)]) * g.opening / 2
        p0, p1 = to_px(g.position[:2] - u), to_px(g.position[:2] + u)
        cv2.line(hm_img, p0, p1, color, 2, cv2.LINE_AA)
        for p in (p0, p1):
            cv2.circle(hm_img, p, 4, color, -1, cv2.LINE_AA)
    target_h = 400

    def fit(img: Frame) -> Frame:
        size = (round(img.shape[1] * target_h / img.shape[0]), target_h)
        return np.asarray(cv2.resize(img, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)

    panels = [
        _label(fit(vis[0 : 330 * up, 170 * up : 450 * up]), ["OWLv2 boxes + SAM masks", "magenta: no depth"]),
        _label(fit(d_rgb[0:330, 170:450]), ["depth (magenta = no return)"]),
        _label(fit(np.asarray(hm_img, dtype=np.uint8)), ["masks on height map + grasps"]),
    ]
    gap = np.full((target_h, 6, 3), 255, np.uint8)
    fig = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    path = MEDIA_DIR / "vision_perception.png"
    imageio.imwrite(path, fig)
    print(f"wrote {path}")


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=("clutter", "transparent", "soft", "perception", "vision"), required=True)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--max-attempts", type=int, default=16)
    args = ap.parse_args()
    MEDIA_DIR.mkdir(exist_ok=True)
    size = (336, 252)
    if args.what in ("clutter", "transparent"):
        condition = "failures" if args.what == "clutter" else "transparent"
        left = record_bin(args.seed, condition, "baseline", args.max_attempts, size)
        right = record_bin(args.seed, condition, "recovery", args.max_attempts, size)
        save_gif(side_by_side(left, right, stride=2), f"{args.what}_before_after.gif", fps=10)
    elif args.what == "soft":
        left = record_soft("position", 1e4, args.seed, size)
        right = record_soft("force_limited", 1e4, args.seed, size)
        save_gif(side_by_side(left, right, stride=2), "soft_before_after.gif", fps=12)
    elif args.what == "vision":
        vision_figure(args.seed)
    else:
        perception_figure(args.seed, "transparent")


if __name__ == "__main__":
    main()
