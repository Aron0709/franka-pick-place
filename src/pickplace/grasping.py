"""Depth-only grasp detection for cluttered bins.

Pipeline (no colour, no object models):

1. **Height map.** Every pixel of the overhead depth image is back-projected to the
   world (:func:`pickplace.perception.backproject`) and rasterized into a 3 mm grid
   over the bin, keeping the highest point per cell. Empty cells are filled
   conservatively (grey dilation = the max of their neighbours).
2. **Invalid depth.** Transparent objects return no depth (0) or see-through depth.
   Invalid pixels are located by intersecting their viewing rays with the *known*
   bin floor plane, giving a per-cell "hole" mask. The baseline simply ignores such
   pixels; the improved detector treats a hole blob inside the bin -- where the
   matte bin floor always returns depth -- as an unknown object: it becomes a tall
   obstacle for collision checking and gets its own grasp from its footprint.
3. **Segmentation** by depth edges: object cells (above the floor) split wherever the
   local height step exceeds 6 mm.
4. **Top-down antipodal sampling.** For each segment, candidate centres x 12 yaws:
   a height profile along the closing direction gives the object span at the grasp
   height, the grasp is re-centred on that span, and the two contact edges' surface
   normals (height-map gradients) are scored for antipodality. Finger columns at the
   pre-shaped opening, the sweep region between finger and object, and the hand's
   footprint are collision-checked against the height map.

:func:`naive_grasp` is the baseline: highest point, ``minAreaRect`` yaw across the top
region, fixed depth, full opening and no collision check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from pickplace.bin_scene import BIN_CENTER, BIN_FLOOR_Z, BIN_INNER_HALF, BIN_WALL_TOP
from pickplace.perception import CameraIntrinsics, backproject

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

CELL = 0.003  # m
MAP_LO = np.array([0.20, -0.25], dtype=np.float64)  # x, y of the map origin (bin +- hand clearance)
MAP_HI = np.array([0.80, 0.41], dtype=np.float64)
MAX_OPENING = 0.08  # Franka Hand stroke
# Finger geometry, measured from the Menagerie collision meshes (relative to the TCP, see README):
# the fingertip reaches 7.3 mm below the TCP and is ~1 cm thick up to 1 cm above it; higher up
# the finger flares to ~2.6 cm. Margins of 1-2 mm are added.
FINGER_THICK = 0.012  # fingertip thickness along the closing direction (+ margin)
FINGER_UPPER_THICK = 0.028  # finger thickness above FINGER_UPPER_Z
FINGER_UPPER_Z = 0.01  # height above the TCP where the finger flares
FINGER_HALF_WIDTH = 0.012  # finger half-width across the closing direction
FINGER_BELOW_TCP = 0.009  # fingertip bottom below the TCP (pad centre)
HAND_ABOVE_TCP = 0.039  # hand housing bottom above the TCP (measured from the collision mesh)
HAND_HALF = (0.104, 0.024)  # hand footprint half extents (closing dir, across), + margin
OBJECT_MIN_HEIGHT = 0.006  # above the bin floor
EDGE_STEP = 0.006  # height step that splits segments
HOLE_OBSTACLE_HEIGHT = 0.10  # unknown-height (invalid depth) cells are treated as this tall
HOLE_PLANE_HEIGHT = 0.035  # invalid-depth rays are intersected with a plane this far above the bin floor


@dataclass
class HeightMap:
    heights: FloatArray  # (nx, ny) max height per cell, filled
    observed: BoolArray  # cell had at least one valid depth return
    holes: BoolArray  # cells hit by invalid-depth rays (projected onto the bin floor)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.heights.shape[0]), int(self.heights.shape[1]))


def cell_of(xy: FloatArray) -> tuple[int, int]:
    ij = np.floor((np.asarray(xy, dtype=np.float64) - MAP_LO) / CELL).astype(int)
    return int(ij[0]), int(ij[1])


def xy_of(i: float, j: float) -> FloatArray:
    return MAP_LO + (np.array([i, j], dtype=np.float64) + 0.5) * CELL


def bin_interior_mask(shape: tuple[int, int], margin: float = 0.008) -> BoolArray:
    ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    x = MAP_LO[0] + (ii + 0.5) * CELL
    y = MAP_LO[1] + (jj + 0.5) * CELL
    half = BIN_INNER_HALF - margin
    return np.asarray((np.abs(x - BIN_CENTER[0]) < half[0]) & (np.abs(y - BIN_CENTER[1]) < half[1]))


def build_height_map(
    depth: NDArray[np.float32],
    intr: CameraIntrinsics,
    cam_pos: FloatArray,
    cam_mat: FloatArray,
) -> HeightMap:
    """Rasterize a depth image into a world-frame height map (see module docstring)."""
    nx, ny = (np.ceil((MAP_HI - MAP_LO) / CELL)).astype(int)
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    u, v = u.ravel(), v.ravel()
    d = depth.ravel().astype(np.float64)
    valid = np.isfinite(d) & (d > 0.05)

    pts = backproject(u[valid], v[valid], d[valid], intr, cam_pos, cam_mat)
    ij = np.floor((pts[:, :2] - MAP_LO) / CELL).astype(int)
    keep = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)
    flat = ij[keep, 0] * ny + ij[keep, 1]
    heights = np.full(nx * ny, -np.inf)
    np.maximum.at(heights, flat, pts[keep, 2])
    heights = heights.reshape(nx, ny)
    observed = np.isfinite(heights)

    # Invalid pixels: intersect the viewing ray with the known bin-floor plane.
    holes = np.zeros(nx * ny, dtype=bool)
    if np.any(~valid):
        uu, vv = u[~valid].astype(np.float64), v[~valid].astype(np.float64)
        ray_c = np.stack([(uu + 0.5 - intr.cx) / intr.fx, -(vv + 0.5 - intr.cy) / intr.fy, -np.ones_like(uu)], -1)
        ray_w = ray_c @ cam_mat.T
        t = (BIN_FLOOR_Z + HOLE_PLANE_HEIGHT - cam_pos[2]) / ray_w[:, 2]
        hit = cam_pos[None, :2] + t[:, None] * ray_w[:, :2]
        hij = np.floor((hit - MAP_LO) / CELL).astype(int)
        ok = (hij[:, 0] >= 0) & (hij[:, 0] < nx) & (hij[:, 1] >= 0) & (hij[:, 1] < ny)
        holes[hij[ok, 0] * ny + hij[ok, 1]] = True
    holes2 = holes.reshape(nx, ny) & ~observed

    # Fill unobserved cells with the max of their neighbours (conservative), then the floor.
    filled = np.where(observed, heights, -1.0).astype(np.float32)
    for _ in range(4):
        dil = cv2.dilate(filled, np.ones((3, 3), np.uint8))
        filled = np.where(filled < -0.5, dil, filled)
    filled = np.where(filled < -0.5, BIN_FLOOR_Z, filled)
    return HeightMap(filled.astype(np.float64), observed, holes2)


@dataclass(frozen=True)
class Grasp:
    position: FloatArray  # TCP position (x, y, z) at closing
    yaw: float  # closing direction = (cos yaw, sin yaw)
    opening: float  # pre-shape finger opening (m)
    width: float  # estimated object width along the closing direction (m)
    score: float
    segment: int = -1
    from_hole: bool = False  # grasp on an invalid-depth (transparent) region
    details: dict[str, float] = field(default_factory=dict)


def _sample(hm: FloatArray, xy: FloatArray) -> FloatArray:
    """Height at world points (nearest cell); outside the map -> floor."""
    ij = np.floor((xy - MAP_LO) / CELL).astype(int)
    nx, ny = hm.shape
    ok = (ij[..., 0] >= 0) & (ij[..., 0] < nx) & (ij[..., 1] >= 0) & (ij[..., 1] < ny)
    out = np.full(xy.shape[:-1], BIN_FLOOR_Z)
    out[ok] = hm[ij[ok][:, 0], ij[ok][:, 1]]
    return out


def _rect_max(hm: FloatArray, center: FloatArray, u: FloatArray, s_rng: tuple[float, float], t_half: float) -> float:
    """Max height over a rectangle: s along u, t across (both relative to centre)."""
    if s_rng[1] <= s_rng[0]:
        return -np.inf
    s = np.arange(s_rng[0], s_rng[1] + 1e-9, CELL * 0.8)
    t = np.arange(-t_half, t_half + 1e-9, CELL * 0.8)
    vdir = np.array([-u[1], u[0]])
    pts = center + s[:, None, None] * u + t[None, :, None] * vdir
    return float(np.max(_sample(hm, pts)))


def segment_objects(hmap: HeightMap) -> tuple[int, NDArray[np.int32]]:
    """Connected object regions split at depth edges. Returns (n_labels, label image)."""
    hm = hmap.heights.astype(np.float32)
    gx = cv2.Sobel(hm, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(hm, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    edge = np.hypot(gx, gy) > EDGE_STEP
    obj = (hm > BIN_FLOOR_Z + OBJECT_MIN_HEIGHT) & bin_interior_mask(hmap.shape) & ~edge
    n, labels = cv2.connectedComponents(obj.astype(np.uint8), connectivity=4)
    return int(n), labels.astype(np.int32)


@dataclass(frozen=True)
class GraspParams:
    depths: tuple[float, ...] = (0.008, 0.014, -1.0)  # TCP below the top; -1 = mid-height
    n_yaws: int = 16
    samples_per_segment: int = 8
    min_segment_cells: int = 25
    min_clearance: float = 0.002  # fingertip clearance over neighbours (m); relaxed if nothing is found
    split_at_edges: bool = False  # relaxed mode: end the object span at depth edges
    max_width: float = 0.072


def _reject(stats: dict[str, int] | None, reason: str) -> Grasp | None:
    if stats is not None:
        stats[reason] = stats.get(reason, 0) + 1
    return None


def evaluate_grasp(
    hm: FloatArray,
    grad: tuple[FloatArray, FloatArray],
    center: FloatArray,
    yaw: float,
    depth: float,
    max_width: float = 0.072,
    ignore: BoolArray | None = None,
    stats: dict[str, int] | None = None,
    min_clearance: float = 0.002,
    split_at_edges: bool = False,
) -> Grasp | None:
    """Check and score one top-down grasp; ``None`` if infeasible (too wide / collision)."""
    u = np.array([np.cos(yaw), np.sin(yaw)])
    z_top = float(np.median(_sample(hm, center + CELL * np.mgrid[-1:2, -1:2].reshape(2, -1).T)))
    s = np.arange(-0.075, 0.0751, CELL * 0.8)
    t = np.array([-0.006, 0.0, 0.006])
    vdir = np.array([-u[1], u[0]])
    prof = np.max(_sample(hm, center + s[:, None, None] * u + t[None, :, None] * vdir), axis=1)
    if depth < 0:
        # Mid-height grasp: halfway between the top and the lowest support next to the object.
        # Round objects (balls, lying cans) are widest there, so the pads close antipodally.
        support = float(np.min(prof))
        depth = max(0.5 * (z_top - support), 0.008)
    z_g = max(z_top - depth, BIN_FLOOR_Z + FINGER_BELOW_TCP + 0.004)
    inside_level = z_g - FINGER_BELOW_TCP - 0.002  # anything near the fingertips counts as in-hand
    mid_k = len(s) // 2
    if prof[mid_k] < inside_level:
        return _reject(stats, "no_object")
    # In "split" mode a downward depth step also ends the span: the neighbour beyond it is lower
    # and gets pushed aside by the finger (allowed by a negative ``min_clearance``).
    step = EDGE_STEP + 0.002 if split_at_edges else np.inf
    k_lo = mid_k
    while k_lo > 0 and prof[k_lo - 1] >= inside_level and prof[k_lo] - prof[k_lo - 1] < step:
        k_lo -= 1
    k_hi = mid_k
    while k_hi < len(s) - 1 and prof[k_hi + 1] >= inside_level and prof[k_hi] - prof[k_hi + 1] < step:
        k_hi += 1
    if k_lo == 0 or k_hi == len(s) - 1:
        return _reject(stats, "too_wide")  # span runs off the profile: too wide
    s_lo, s_hi = s[k_lo], s[k_hi]
    width = float(s_hi - s_lo + CELL)
    if width > max_width or width < 0.008:
        return _reject(stats, "width")
    # Pad-level span: the object's cross-section at the TCP height must be about as wide
    # as at the fingertips, i.e. the contact walls are near-vertical (antipodal along u).
    # A ball grasped near its top fails this: the fingertips would push down on its bulge.
    pad = prof[k_lo : k_hi + 1] >= z_g + 0.004  # upper half of the finger pad
    if not np.any(pad):
        return _reject(stats, "not_antipodal")
    k_pad = np.nonzero(pad)[0]
    width_pad = float(s[k_lo + k_pad[-1]] - s[k_lo + k_pad[0]] + CELL)
    if width_pad < width - 0.005:
        return _reject(stats, "not_antipodal")
    mid = 0.5 * (s_lo + s_hi)
    c = center + mid * u  # re-centre the grasp on the object span
    # Re-centre across the closing axis too (middle of the object's extent along the fingers),
    # unless the object is longer than the profile (then the sampled point is kept).
    prof_v = np.max(_sample(hm, c + s[:, None, None] * vdir + t[None, :, None] * u), axis=1)
    if prof_v[mid_k] >= inside_level:
        a, b = mid_k, mid_k
        while a > 0 and prof_v[a - 1] >= inside_level:
            a -= 1
        while b < len(s) - 1 and prof_v[b + 1] >= inside_level:
            b += 1
        if a > 0 and b < len(s) - 1:
            c = c + 0.5 * (s[a] + s[b]) * vdir
    opening = min(MAX_OPENING, width + 0.03)
    finger_bottom = z_g - FINGER_BELOW_TCP

    # Collision checks: finger columns + sweep corridor, then the hand housing.
    clear = np.inf
    for sign in (-1.0, 1.0):
        # Fingertip column (and the sweep corridor to the object) ...
        lo, hi = (width / 2 + CELL, opening / 2 + FINGER_THICK)
        rng = (lo, hi) if sign > 0 else (-hi, -lo)
        clear = min(clear, finger_bottom - _rect_max(hm, c, u, rng, FINGER_HALF_WIDTH))
        # ... and the flared upper finger.
        lo, hi = (opening / 2 + FINGER_THICK, opening / 2 + FINGER_UPPER_THICK)
        rng = (lo, hi) if sign > 0 else (-hi, -lo)
        clear = min(clear, z_g + FINGER_UPPER_Z - _rect_max(hm, c, u, rng, FINGER_HALF_WIDTH))
    if clear < min_clearance:
        return _reject(stats, "finger_collision")
    hand_top = _rect_max(hm, c, u, (-HAND_HALF[0], HAND_HALF[0]), HAND_HALF[1])
    if hand_top > z_g + HAND_ABOVE_TCP - 0.004:  # never relaxed: the hand is rigid and heavy
        return _reject(stats, "hand_collision")
    if ignore is not None:
        ci, cj = cell_of(c)
        if 0 <= ci < ignore.shape[0] and 0 <= cj < ignore.shape[1] and ignore[ci, cj]:
            return None

    # Antipodal quality: surface normals at both contact edges aligned with the closing axis.
    gx, gy = grad
    align = []
    for se, sgn in ((s_lo - CELL, -1.0), (s_hi + CELL, 1.0)):
        p = c + (se - mid) * u
        i, j = cell_of(p)
        i = min(max(i, 0), gx.shape[0] - 1)
        j = min(max(j, 0), gx.shape[1] - 1)
        g = np.array([gx[i, j], gy[i, j]])
        n = np.linalg.norm(g)
        # Height decreases outward, so the gradient points inward (-sgn * u).
        align.append(0.0 if n < 1e-6 else max(0.0, float(-sgn * (g @ u)) / n))
    antipodal = float(np.mean(align))
    antipodal = 0.5 * antipodal + 0.5 * width_pad / width
    score = 1.0 * antipodal + 4.0 * (z_top - BIN_FLOOR_Z) + 0.3 * (1 - width / max_width) + 5.0 * min(clear, 0.02)
    return Grasp(
        position=np.array([c[0], c[1], z_g]),
        yaw=float((yaw + np.pi / 2) % np.pi - np.pi / 2),
        opening=float(opening),
        width=width,
        score=float(score),
        details={"antipodal": antipodal, "z_top": z_top, "clearance": float(clear)},
    )


def prepare_map(hmap: HeightMap, use_holes: bool = True) -> tuple[FloatArray, list[BoolArray], BoolArray]:
    """Planning map: walls as obstacles and (optionally) invalid-depth blobs as tall obstacles.

    Returns ``(heights, hole_blobs, hole_cells)``.
    """
    hm = hmap.heights.copy()
    interior = bin_interior_mask(hmap.shape)
    # Known cell geometry: everything outside the bin's inner walls is an obstacle at least as
    # tall as the wall. (Without this an object touching a wall merged with the wall into one
    # "graspable" span and a finger was planned outside the bin, on the other side of the wall.)
    outside = ~bin_interior_mask(hmap.shape, margin=0.0)
    hm[outside] = np.maximum(hm[outside], BIN_WALL_TOP)
    hole_labels: list[BoolArray] = []
    hole_cells = np.zeros(hmap.shape, dtype=bool)
    if use_holes:
        holes = hmap.holes & interior
        holes = cv2.morphologyEx(holes.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        holes = cv2.morphologyEx(holes.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        n_h, lab_h = cv2.connectedComponents(holes.astype(np.uint8))
        for k in range(1, n_h):
            m = lab_h == k
            if m.sum() >= 60:  # >= ~5 cm^2
                hole_labels.append(m)
                hole_cells |= mark_obstacle(hm, m)
    return hm, hole_labels, hole_cells


def mark_obstacle(hm: FloatArray, mask: BoolArray) -> BoolArray:
    """Unknown height (invalid depth): treat the grown footprint as an obstacle as tall as the bin wall."""
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    hm[grown] = np.maximum(hm[grown], HOLE_OBSTACLE_HEIGHT)
    return np.asarray(grown)


def height_gradient(hm: FloatArray) -> tuple[FloatArray, FloatArray]:
    hm32 = hm.astype(np.float32)
    return (
        (cv2.Sobel(hm32, cv2.CV_32F, 1, 0, ksize=3) / (8 * CELL)).astype(np.float64),
        (cv2.Sobel(hm32, cv2.CV_32F, 0, 1, ksize=3) / (8 * CELL)).astype(np.float64),
    )


def best_region_grasp(
    hm: FloatArray,
    grad: tuple[FloatArray, FloatArray],
    ii: NDArray[np.intp],
    jj: NDArray[np.intp],
    rng: np.random.Generator,
    params: GraspParams,
    segment: int = -1,
    stats: dict[str, int] | None = None,
) -> Grasp | None:
    """Best antipodal grasp on one object region (cells ``ii, jj`` of the map)."""
    yaws = np.linspace(-np.pi / 2, np.pi / 2, params.n_yaws, endpoint=False)
    # Candidate centres: the region's top (centroid + samples) and a few random cells.
    zs = hm[ii, jj]
    top = zs >= zs.max() - 0.01
    ti, tj = ii[top], jj[top]
    cells = [(float(ii.mean()), float(jj.mean())), (float(ti.mean()), float(tj.mean()))]
    pick = rng.choice(len(ti), size=min(params.samples_per_segment, len(ti)), replace=False)
    cells += [(float(ti[p]), float(tj[p])) for p in pick]
    pick = rng.choice(len(ii), size=min(params.samples_per_segment // 2, len(ii)), replace=False)
    cells += [(float(ii[p]), float(jj[p])) for p in pick]
    top_centroid = xy_of(float(ti.mean()), float(tj.mean()))
    best: Grasp | None = None
    for ci, cj in cells:
        center = xy_of(ci, cj)
        for yaw in yaws:
            for depth in params.depths:
                g = evaluate_grasp(
                    hm,
                    grad,
                    center,
                    float(yaw),
                    depth,
                    params.max_width,
                    stats=stats,
                    min_clearance=params.min_clearance,
                    split_at_edges=params.split_at_edges,
                )
                if g is None:
                    continue
                # Deeper = more contact area; far from the top region's centroid = more torque.
                off_centre = float(np.linalg.norm(g.position[:2] - top_centroid))
                score = g.score + 8.0 * (g.details["z_top"] - g.position[2]) - 8.0 * off_centre
                if best is None or score > best.score:
                    best = Grasp(g.position, g.yaw, g.opening, g.width, score, segment, False, g.details)
    return best


def filter_blocked(grasps: list[Grasp], blocked: list[tuple[FloatArray, float]] | None) -> list[Grasp]:
    if blocked:
        grasps = [g for g in grasps if all(np.linalg.norm(g.position[:2] - p) > r for p, r in blocked)]
    return sorted(grasps, key=lambda g: -g.score)


def detect_grasps(
    hmap: HeightMap,
    rng: np.random.Generator,
    params: GraspParams = GraspParams(),
    use_holes: bool = True,
    blocked: list[tuple[FloatArray, float]] | None = None,
    stats: dict[str, int] | None = None,
) -> list[Grasp]:
    """Antipodal top-down grasps sorted best-first (see module docstring)."""
    hm, hole_labels, hole_cells = prepare_map(hmap, use_holes)
    grad = height_gradient(hm)
    n, labels = segment_objects(HeightMap(hm, hmap.observed, hmap.holes))
    grasps: list[Grasp] = []
    for k in range(1, n):
        ii, jj = np.nonzero(labels == k)
        if len(ii) < params.min_segment_cells:
            continue
        if np.mean(hole_cells[ii, jj]) > 0.5:
            continue  # invalid-depth obstacle, handled by hole_grasp below
        best = best_region_grasp(hm, grad, ii, jj, rng, params, k, stats)
        if best is not None:
            grasps.append(best)

    for m in hole_labels:
        g = hole_grasp(hm, m)
        if g is not None:
            grasps.append(g)
    return filter_blocked(grasps, blocked)


def hole_grasp(hm: FloatArray, mask: BoolArray, opening: float | None = None) -> Grasp | None:
    """Grasp an invalid-depth blob: footprint from the hole mask, low fixed grasp height.

    ``opening`` defaults to the full stroke: a dropout blob is an incomplete footprint, so
    its width is a lower bound. A caller with a complete footprint can pre-shape tighter.
    """
    ii, jj = np.nonzero(mask)
    pts = (np.stack([MAP_LO[0] + (ii + 0.5) * CELL, MAP_LO[1] + (jj + 0.5) * CELL], -1) * 1000).astype(np.float32)
    (cx, cy), (w0, h0), ang = cv2.minAreaRect(pts)
    center = np.array([cx, cy]) / 1000.0
    w0, h0 = w0 / 1000.0, h0 / 1000.0
    # Close across the shorter side of the footprint.
    yaw = np.deg2rad(ang) if w0 <= h0 else np.deg2rad(ang) + np.pi / 2
    width = min(w0, h0)
    if width > 0.075:
        return None
    # Height is unknown. A compact (round/square) footprint is most likely an upright item,
    # so grasp it higher to keep the hand housing above its rim; an elongated one lies flat.
    upright = max(w0, h0) < 1.3 * min(w0, h0)
    z_g = BIN_FLOOR_Z + (0.05 if upright else 0.03)
    u = np.array([np.cos(yaw), np.sin(yaw)])
    opening = MAX_OPENING if opening is None else min(MAX_OPENING, max(opening, width + 0.01))
    # The hole's own cells are ignored in the finger check: they are the object being grasped.
    hm2 = hm.copy()
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hm2[grown] = BIN_FLOOR_Z
    finger_bottom = z_g - FINGER_BELOW_TCP
    clear = min(
        finger_bottom - _rect_max(hm2, center, u, (width / 2 + 0.004, opening / 2 + FINGER_THICK), FINGER_HALF_WIDTH),
        finger_bottom - _rect_max(hm2, center, u, (-opening / 2 - FINGER_THICK, -width / 2 - 0.004), FINGER_HALF_WIDTH),
    )
    if clear < 0.0:
        return None
    return Grasp(
        position=np.array([center[0], center[1], z_g]),
        yaw=float((yaw + np.pi / 2) % np.pi - np.pi / 2),
        opening=opening,
        width=float(width),
        score=0.2,
        from_hole=True,
        details={"clearance": float(clear)},
    )


def bin_has_objects(hmap: HeightMap, min_cells: int = 40) -> bool:
    """Anything above the bin floor (valid depth or an invalid-depth blob) inside the bin?"""
    interior = bin_interior_mask(hmap.shape)
    occupied = (hmap.heights > BIN_FLOOR_Z + OBJECT_MIN_HEIGHT) & interior
    return int(occupied.sum()) >= min_cells


def naive_grasp(hmap: HeightMap, depth: float = 0.02) -> Grasp | None:
    """Baseline: grasp the highest point, yaw across the short side of its top region."""
    hm = hmap.heights
    interior = bin_interior_mask(hmap.shape)
    masked = np.where(interior, hm, -np.inf)
    i, j = np.unravel_index(int(np.argmax(masked)), hm.shape)
    z_top = float(hm[i, j])
    if z_top < BIN_FLOOR_Z + OBJECT_MIN_HEIGHT:
        return None
    region = ((masked > z_top - 0.012) & interior).astype(np.uint8)
    _, lab = cv2.connectedComponents(region)
    ii, jj = np.nonzero(lab == lab[i, j])
    pts = (np.stack([MAP_LO[0] + (ii + 0.5) * CELL, MAP_LO[1] + (jj + 0.5) * CELL], -1) * 1000).astype(np.float32)
    (cx, cy), (w0, h0), ang = cv2.minAreaRect(pts)
    yaw = np.deg2rad(ang) if w0 <= h0 else np.deg2rad(ang) + np.pi / 2
    z_g = max(z_top - depth, BIN_FLOOR_Z + FINGER_BELOW_TCP + 0.004)
    return Grasp(
        position=np.array([cx / 1000.0, cy / 1000.0, z_g]),
        yaw=float((yaw + np.pi / 2) % np.pi - np.pi / 2),
        opening=MAX_OPENING,
        width=float(min(w0, h0) / 1000.0),
        score=z_top,
    )
