"""Mask-based grasping, tested with simulator masks (no network, no model download).

The pretrained OWLv2 + SAM segmenter is only exercised when ``PICKPLACE_VISION_TESTS=1``
and the weights are already in the local Hugging Face cache.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np
import pytest

from pickplace.bin_scene import BIN_FLOOR_Z, BinHandles, ObjectSpec, build_bin_model, settle_pile
from pickplace.bin_task import BinPickingTask, BinTaskConfig, DepthCamera
from pickplace.grasping import build_height_map, cell_of, detect_grasps
from pickplace.vision import Detection, SimSegmenter, detect_grasps_vision, mask_regions, nms

BOX_A = ObjectSpec("obj0", "brick", "box", (0.04, 0.02, 0.02), 0.08, 0.8, (0.8, 0.2, 0.2, 1.0))
BOX_B = ObjectSpec("obj1", "brick", "box", (0.04, 0.02, 0.02), 0.08, 0.8, (0.2, 0.3, 0.8, 1.0))
GLASS = ObjectSpec("obj2", "can", "cylinder", (0.028, 0.04), 0.1, 0.8, (0.75, 0.88, 0.95, 0.28), transparent=True)


def _scene(objects: list[ObjectSpec], poses: list[tuple[float, float, float]], dropout: float = 0.7):
    model = build_bin_model(objects)
    handles = BinHandles.from_model(model, objects)
    data = mujoco.MjData(model)
    camera = DepthCamera(model, np.random.default_rng(0), dropout=dropout)
    task = BinPickingTask(model, data, handles, camera, BinTaskConfig(), rng=np.random.default_rng(0))
    settle_pile(model, data, handles, objects, np.random.default_rng(0), task.q_observe, settle_time=0.4)
    for k, (x, y, yaw) in enumerate(poses):
        adr = handles.object_qpos_adr[k]
        z = objects[k].size[-1] + BIN_FLOOR_Z + 0.002
        data.qpos[adr : adr + 7] = [x, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qvel[:] = 0
    for _ in range(200):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    seg = SimSegmenter(model, data, "overhead", {int(g): "an object" for g in handles.object_geoms})
    return model, data, handles, camera, seg


def _observe(camera: DepthCamera, data: mujoco.MjData, seg: SimSegmenter):
    cam_pos, cam_mat = camera.extrinsics(data)
    depth = camera.render_depth(data)
    hmap = build_height_map(depth, camera.intrinsics, cam_pos, cam_mat)
    return hmap, depth, seg.detect(camera.render_rgb(data)), cam_pos, cam_mat


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    keep = nms(boxes, np.array([0.5, 0.9, 0.3]), iou=0.3)
    assert keep == [1, 2]


def test_masks_split_touching_boxes_of_equal_height():
    # Two identical boxes end to end: one depth segment (one grasp, near the seam), but two
    # masks -> one grasp per box.
    model, data, handles, camera, seg = _scene([BOX_A, BOX_B], [(0.43, 0.06, 0.0), (0.511, 0.06, 0.0)])
    hmap, depth, dets, cam_pos, cam_mat = _observe(camera, data, seg)
    grasps = detect_grasps_vision(hmap, depth, dets, camera.intrinsics, cam_pos, cam_mat, np.random.default_rng(0))
    depth_only = detect_grasps(hmap, np.random.default_rng(0))
    camera.close()
    seg.close()
    centres = [data.xpos[b][:2] for b in handles.object_bodies]
    for c in centres:
        assert any(np.linalg.norm(g.position[:2] - c) < 0.025 for g in grasps)
    assert len(depth_only) < len(grasps)


def test_transparent_mask_is_depth_invisible_and_gets_a_footprint_grasp():
    # Low dropout: most glass pixels see through to the floor, so the depth-only hole blob is too
    # small to count; the mask still sees the jar.
    model, data, handles, camera, seg = _scene([BOX_A, GLASS], [(0.40, 0.0, 0.0), (0.56, 0.12, 0.0)], dropout=0.15)
    hmap, depth, dets, cam_pos, cam_mat = _observe(camera, data, seg)
    regions = mask_regions(dets, depth, camera.intrinsics, cam_pos, cam_mat, hmap.shape)
    glass_xy = data.xpos[handles.object_bodies[1]][:2]
    invisible = [r for r in regions if r.depth_invisible]
    assert len(invisible) == 1
    i, j = cell_of(glass_xy)
    assert invisible[0].cells[i, j]
    depth_only = detect_grasps(hmap, np.random.default_rng(0))
    assert not any(g.from_hole for g in depth_only)
    grasps = detect_grasps_vision(hmap, depth, dets, camera.intrinsics, cam_pos, cam_mat, np.random.default_rng(0))
    camera.close()
    seg.close()
    hole = [g for g in grasps if g.from_hole]
    assert hole and np.linalg.norm(hole[0].position[:2] - glass_xy) < 0.015
    assert abs(hole[0].width - 2 * GLASS.size[0]) < 0.012  # footprint from the whole mask


def test_masks_outside_the_bin_are_ignored():
    model, data, handles, camera, seg = _scene([BOX_A], [(0.47, 0.06, 0.0)])
    hmap, depth, dets, cam_pos, cam_mat = _observe(camera, data, seg)
    camera.close()
    seg.close()
    h, w = depth.shape
    fake = np.zeros((h, w), dtype=bool)
    fake[h - 40 : h - 10, 10:40] = True  # table / tote corner of the image
    dets = dets + [Detection(np.array([10.0, h - 40.0, 40.0, h - 10.0]), 0.9, "a box", fake)]
    regions = mask_regions(dets, depth, camera.intrinsics, cam_pos, cam_mat, hmap.shape)
    assert len(regions) == 1


@pytest.mark.skipif(os.environ.get("PICKPLACE_VISION_TESTS") != "1", reason="downloads / runs pretrained models")
def test_pretrained_segmenter_finds_objects():  # pragma: no cover - opt-in
    from pickplace.vision import OwlSamSegmenter

    model, data, handles, camera, seg = _scene([BOX_A, BOX_B], [(0.42, 0.0, 0.0), (0.56, 0.15, 0.5)])
    rgb = camera.render_rgb(data)
    camera.close()
    seg.close()
    dets = OwlSamSegmenter().detect(rgb)
    assert len(dets) >= 2 and all(d.mask.any() for d in dets)
