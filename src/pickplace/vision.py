"""Pretrained open-vocabulary perception: OWLv2 boxes -> SAM masks -> depth-based grasps.

The depth-only detector (:mod:`pickplace.grasping`) segments the height map at depth
edges. That has two blind spots: objects that touch at the same height merge into one
segment, and objects the depth sensor cannot see (glass) only show up as a hole when
enough of their pixels drop out. This module adds an RGB channel with pretrained models:

1. **Detection.** OWLv2 (``google/owlv2-base-patch16-ensemble``, Apache-2.0) scores
   every image patch against a list of text queries ("a box", "a can", "a glass jar",
   ...). Boxes above a low threshold are kept after non-maximum suppression.
2. **Segmentation.** SlimSAM (``nielsr/slimsam-77-uniform``, a 77 %-pruned SAM ViT-B,
   Apache-2.0; ~38 MB) turns each box into a pixel mask. The image embedding is
   computed once per frame and shared by all boxes.
3. **Masks -> height map.** Each mask is lifted to the world with the depth image.
   If most of a mask has *no* depth, or its depth lies on the bin floor although the
   camera sees an object there, the object is *depth-invisible* (transparent): its
   footprint is taken from the mask itself (all its pixels' rays intersected with a
   plane above the floor), it becomes a tall obstacle, and it gets a footprint grasp.
   Otherwise the mask's cells form one object region, and the same antipodal sampler
   and collision checks as the depth-only pipeline pick the grasp
   (:func:`pickplace.grasping.best_region_grasp`).
4. **Fallback.** Depth segments and invalid-depth blobs that no mask covers are still
   used (``fallback=True``), so a missed detection does not hide an object.

Neither model is a dependency of the package: install the ``vision`` extra
(``pip install -e ".[vision]"``). Weights are downloaded to the Hugging Face cache
(``~/.cache/huggingface``), never into the repository. The tests use
:class:`SimSegmenter`, which reads MuJoCo's segmentation buffer instead of running a
network, so CI never downloads a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import mujoco
import numpy as np
from numpy.typing import NDArray

from pickplace.bin_scene import BIN_FLOOR_Z
from pickplace.grasping import (
    CELL,
    HOLE_PLANE_HEIGHT,
    MAP_LO,
    OBJECT_MIN_HEIGHT,
    BoolArray,
    FloatArray,
    Grasp,
    GraspParams,
    HeightMap,
    best_region_grasp,
    bin_interior_mask,
    filter_blocked,
    height_gradient,
    hole_grasp,
    mark_obstacle,
    prepare_map,
    segment_objects,
)
from pickplace.perception import CameraIntrinsics, backproject

DETECTOR_ID = "google/owlv2-base-patch16-ensemble"
SEGMENTER_ID = "nielsr/slimsam-77-uniform"
DEFAULT_QUERIES: tuple[str, ...] = (
    "a box",
    "a can",
    "a ball",
    "a marker pen",
    "a toy block",
    "a transparent glass jar",
    "a sponge",
    "an object",
)
SOFT_LABELS = frozenset({"a sponge"})
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_SAM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_SAM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Detection:
    box: FloatArray  # x0, y0, x1, y1 in pixels
    score: float
    label: str
    mask: BoolArray  # (H, W) pixel mask


class Segmenter(Protocol):
    def detect(self, rgb: NDArray[np.uint8]) -> list[Detection]: ...


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def nms(boxes: FloatArray, scores: FloatArray, iou: float) -> list[int]:
    """Greedy non-maximum suppression; returns kept indices, best first."""
    order = list(np.argsort(-scores))
    keep: list[int] = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order:
        i = order.pop(0)
        keep.append(int(i))
        rest = np.array(order, dtype=int)
        if len(rest) == 0:
            break
        x0 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y0 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x1 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y1 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        ratio = inter / (area[i] + area[rest] - inter + 1e-9)
        order = [int(r) for r, o in zip(rest, ratio, strict=True) if o < iou]
    return keep


class OwlSamSegmenter:
    """OWLv2 open-vocabulary boxes + SlimSAM box-prompted masks (lazy, cached weights)."""

    def __init__(
        self,
        queries: tuple[str, ...] = DEFAULT_QUERIES,
        device: str | None = None,
        threshold: float = 0.1,
        nms_iou: float = 0.3,
        max_box_frac: float = 0.05,
    ):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor, SamModel

        self.torch = torch
        self.device = device or default_device()
        self.queries = queries
        self.threshold = threshold
        self.nms_iou = nms_iou
        self.max_box_frac = max_box_frac
        proc = Owlv2Processor.from_pretrained(DETECTOR_ID)
        owl: Any = Owlv2ForObjectDetection.from_pretrained(DETECTOR_ID)
        self.owl = owl.to(self.device).eval()
        tok = proc.tokenizer(list(queries), padding="max_length", max_length=16, return_tensors="pt")
        self.input_ids = tok["input_ids"].to(self.device)
        self.attention_mask = tok["attention_mask"].to(self.device)
        sam: Any = SamModel.from_pretrained(SEGMENTER_ID)
        self.sam = sam.to(self.device).eval()
        self.owl_size = 960
        self.sam_size = 1024

    def _tensor(self, x: NDArray[np.float32]) -> Any:
        return self.torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None])).to(self.device)

    def boxes(self, rgb: NDArray[np.uint8]) -> tuple[FloatArray, FloatArray, NDArray[np.int64]]:
        """OWLv2 boxes (pixels), scores and query indices after thresholding and NMS."""
        h, w, _ = rgb.shape
        side = max(h, w)
        pad = np.full((side, side, 3), 0.5, np.float32)  # OWLv2 pads to a square with grey
        pad[:h, :w] = rgb.astype(np.float32) / 255.0
        x = cv2.resize(pad, (self.owl_size, self.owl_size), interpolation=cv2.INTER_LINEAR)
        x = (x - _CLIP_MEAN) / _CLIP_STD
        with self.torch.no_grad():
            out = self.owl(input_ids=self.input_ids, attention_mask=self.attention_mask, pixel_values=self._tensor(x))
        probs = self.torch.sigmoid(out.logits[0].float()).cpu().numpy()
        cxcywh = out.pred_boxes[0].float().cpu().numpy() * side
        scores, labels = probs.max(-1), probs.argmax(-1)
        keep = scores > self.threshold
        b = cxcywh[keep]
        boxes = np.stack(
            [b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1
        )
        boxes = np.clip(boxes, 0, [w, h, w, h])
        scores, labels = scores[keep], labels[keep]
        # Drop boxes covering a large part of the image (the bin, the tote, "an object" = everything).
        small = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) < self.max_box_frac * h * w
        boxes, scores, labels = boxes[small], scores[small], labels[small]
        idx = nms(boxes, scores, self.nms_iou) if len(scores) else []
        return boxes[idx].astype(np.float64), scores[idx].astype(np.float64), labels[idx].astype(np.int64)

    def masks(self, rgb: NDArray[np.uint8], boxes: FloatArray) -> BoolArray:
        """SAM masks (n, H, W) for the given boxes, one shared image embedding."""
        h, w, _ = rgb.shape
        if len(boxes) == 0:
            return np.zeros((0, h, w), dtype=bool)
        scale = self.sam_size / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        x = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - _SAM_MEAN) / _SAM_STD
        pad = np.zeros((self.sam_size, self.sam_size, 3), np.float32)
        pad[:nh, :nw] = x
        torch = self.torch
        with torch.no_grad():
            emb = self.sam.get_image_embeddings(self._tensor(pad))
            tb = torch.tensor(boxes[None] * scale, dtype=torch.float32, device=self.device)
            out = self.sam(image_embeddings=emb, input_boxes=tb, multimask_output=False)
            low = out.pred_masks[0, :, 0].float()  # (n, 256, 256)
            up = torch.nn.functional.interpolate(
                low[:, None], (self.sam_size, self.sam_size), mode="bilinear", align_corners=False
            )
            up = up[:, :, :nh, :nw]
            full = torch.nn.functional.interpolate(up, (h, w), mode="bilinear", align_corners=False)
            return np.asarray((full[:, 0] > 0).cpu().numpy())

    def detect(self, rgb: NDArray[np.uint8]) -> list[Detection]:
        boxes, scores, labels = self.boxes(rgb)
        masks = self.masks(rgb, boxes)
        return [
            Detection(boxes[k], float(scores[k]), self.queries[int(labels[k])], masks[k]) for k in range(len(scores))
        ]


class SimSegmenter:
    """Oracle masks from MuJoCo's segmentation buffer (tests and upper-bound ablation).

    It "detects" every visible object geom; ``labels`` maps geom id -> label.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera: str,
        geoms: dict[int, str],
        width: int = 640,
        height: int = 480,
        min_pixels: int = 30,
    ):
        self.data = data
        self.cam_id = model.camera(camera).id
        self.geoms = geoms
        self.min_pixels = min_pixels
        self._renderer = mujoco.Renderer(model, height=height, width=width)
        self._opt = mujoco.MjvOption()
        self._opt.geomgroup[:] = 1

    def close(self) -> None:
        self._renderer.close()

    def detect(self, rgb: NDArray[np.uint8]) -> list[Detection]:
        r = self._renderer
        r.update_scene(self.data, camera=self.cam_id, scene_option=self._opt)
        r.enable_segmentation_rendering()
        seg = r.render()
        r.disable_segmentation_rendering()
        ids = seg[..., 0]
        objtype = seg[..., 1]
        out: list[Detection] = []
        for g, label in self.geoms.items():
            m = (ids == g) & (objtype == int(mujoco.mjtObj.mjOBJ_GEOM))
            if m.sum() < self.min_pixels:
                continue
            v, u = np.nonzero(m)
            box = np.array([u.min(), v.min(), u.max() + 1, v.max() + 1], dtype=np.float64)
            out.append(Detection(box, 1.0, label, m))
        return out


@dataclass
class MaskRegion:
    detection: Detection
    cells: BoolArray  # map cells covered by the object
    depth_invisible: bool  # transparent: the mask has (almost) no depth of its own
    missing_frac: float


def _plane_cells(
    u: NDArray[np.intp], v: NDArray[np.intp], intr: CameraIntrinsics, cam_pos: FloatArray, cam_mat: FloatArray
) -> FloatArray:
    """World xy where pixel rays cross the plane HOLE_PLANE_HEIGHT above the bin floor."""
    uu, vv = u.astype(np.float64), v.astype(np.float64)
    ray_c = np.stack([(uu + 0.5 - intr.cx) / intr.fx, -(vv + 0.5 - intr.cy) / intr.fy, -np.ones_like(uu)], -1)
    ray_w = ray_c @ cam_mat.T
    t = (BIN_FLOOR_Z + HOLE_PLANE_HEIGHT - cam_pos[2]) / ray_w[:, 2]
    return np.asarray(cam_pos[None, :2] + t[:, None] * ray_w[:, :2])


def _rasterize(xy: FloatArray, shape: tuple[int, int]) -> BoolArray:
    out = np.zeros(shape, dtype=bool)
    ij = np.floor((xy - MAP_LO) / CELL).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[1])
    out[ij[ok, 0], ij[ok, 1]] = True
    closed = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return np.asarray(closed > 0)


def mask_regions(
    detections: list[Detection],
    depth: NDArray[np.float32],
    intr: CameraIntrinsics,
    cam_pos: FloatArray,
    cam_mat: FloatArray,
    shape: tuple[int, int],
    invisible_frac: float = 0.5,
    max_extent: float = 0.15,
) -> list[MaskRegion]:
    """Lift pixel masks into map cells; flag depth-invisible (transparent) objects."""
    interior = bin_interior_mask(shape)
    regions: list[MaskRegion] = []
    for det in detections:
        v, u = np.nonzero(det.mask)
        if len(u) < 20:
            continue
        d = depth[v, u].astype(np.float64)
        valid = np.isfinite(d) & (d > 0.05)
        pts = backproject(u[valid], v[valid], d[valid], intr, cam_pos, cam_mat)
        low = pts[:, 2] < BIN_FLOOR_Z + OBJECT_MIN_HEIGHT
        missing = float((np.sum(~valid) + np.sum(low)) / len(u))
        if missing > invisible_frac:
            # The camera sees an object but the depth sensor sees the floor (or nothing):
            # take the footprint from the mask's rays, not from the (see-through) depth.
            cells = _rasterize(_plane_cells(u, v, intr, cam_pos, cam_mat), shape)
            invisible = True
        else:
            cells = _rasterize(pts[~low, :2], shape)
            invisible = False
        n = int(cells.sum())
        if n == 0 or np.mean(interior[cells]) < 0.5:
            continue  # not in the bin (tote, table, robot)
        ii, jj = np.nonzero(cells)
        if max(np.ptp(ii), np.ptp(jj)) * CELL > max_extent:
            continue  # bigger than any graspable object: a merged or background mask
        regions.append(MaskRegion(det, cells & interior, invisible, missing))
    return regions


def detect_grasps_vision(
    hmap: HeightMap,
    depth: NDArray[np.float32],
    detections: list[Detection],
    intr: CameraIntrinsics,
    cam_pos: FloatArray,
    cam_mat: FloatArray,
    rng: np.random.Generator,
    params: GraspParams | None = None,
    fallback: bool = True,
    blocked: list[tuple[FloatArray, float]] | None = None,
    stats: dict[str, int] | None = None,
) -> list[Grasp]:
    """Grasps from mask regions (plus uncovered depth segments / holes if ``fallback``)."""
    params = params if params is not None else GraspParams()
    hm, hole_labels, hole_cells = prepare_map(hmap, use_holes=fallback)
    regions = mask_regions(detections, depth, intr, cam_pos, cam_mat, hmap.shape)
    # Depth-invisible objects are obstacles for every other grasp.
    glass = np.zeros(hmap.shape, dtype=bool)
    for r in regions:
        if r.depth_invisible:
            glass |= mark_obstacle(hm, r.cells)
    grad = height_gradient(hm)
    covered = glass.copy()
    grasps: list[Grasp] = []
    # Opaque objects, larger regions first so overlapping masks of parts are skipped.
    opaque = sorted((r for r in regions if not r.depth_invisible), key=lambda r: -int(r.cells.sum()))
    for k, r in enumerate(opaque):
        cells = r.cells & ~glass & (hm > BIN_FLOOR_Z + OBJECT_MIN_HEIGHT)
        ii, jj = np.nonzero(cells)
        if len(ii) < params.min_segment_cells or np.mean(covered[ii, jj]) > 0.7:
            continue
        covered |= cells
        g = best_region_grasp(hm, grad, ii, jj, rng, params, k, stats)
        if g is not None:
            g.details["mask_score"] = r.detection.score
            g.details["soft"] = float(r.detection.label in SOFT_LABELS)
            grasps.append(g)
    for r in regions:
        if r.depth_invisible:
            # The mask gives the complete footprint (the dropout blob of the depth-only pipeline
            # does not), so the fingers can pre-shape to its width instead of the full stroke.
            ii, jj = np.nonzero(r.cells)
            pts = (np.stack([ii, jj], -1) * CELL * 1000).astype(np.float32)
            width = min(cv2.minAreaRect(pts)[1]) / 1000.0
            g = hole_grasp(hm, r.cells, opening=width + 0.025)
            if g is not None:
                grasps.append(g)
    if fallback:
        # Missed detections: depth segments and hole blobs that no mask covers.
        grown = cv2.dilate(covered.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        n, labels = segment_objects(HeightMap(hm, hmap.observed, hmap.holes))
        for k in range(1, n):
            ii, jj = np.nonzero(labels == k)
            if len(ii) < params.min_segment_cells or np.mean(grown[ii, jj]) > 0.5:
                continue
            if np.mean(hole_cells[ii, jj]) > 0.5:
                continue  # invalid-depth obstacle, handled below
            g = best_region_grasp(hm, grad, ii, jj, rng, params, 1000 + k, stats)
            if g is not None:
                grasps.append(g)
        for m in hole_labels:
            if np.mean(grown[m]) < 0.3:
                g = hole_grasp(hm, m)
                if g is not None:
                    grasps.append(g)
    return filter_blocked(grasps, blocked)
