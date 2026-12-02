"""Headless Monte-Carlo evaluation of the pick-and-place pipeline.

Runs N seeded episodes with randomized cube poses and reports pick / place / stack
success, cycle time and perception error. Ground-truth cube poses are read here
*only* to score the episode; the task itself never sees them.

    python scripts/evaluate.py --trials 100               # nominal conditions
    python scripts/evaluate.py --trials 100 --randomize   # domain-randomized stress test
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from pickplace.perception import OverheadCamera, SensorNoise
from pickplace.scene import (
    CUBE_COLORS,
    CUBE_HALF_SIZE,
    TARGET_HALF_SIZE,
    TARGET_PAD_TOP,
    DomainRandomizer,
    SceneHandles,
    load_model,
    reset_episode,
)
from pickplace.task import EpisodeLog, Phase, PickPlaceTask

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
LIFT_SUCCESS_Z = 0.08  # cube centre height that counts as "picked" at the end of LIFT
STACK_TOLERANCE = 0.01  # |z - expected level height| for a cube to count as stacked


@dataclass
class GroundTruthObserver:
    """Snapshots ground-truth cube state at chosen phases of the task."""

    handles: SceneHandles
    detection_gt: dict[str, list[np.ndarray]] = field(default_factory=dict)
    lifted: dict[str, bool] = field(default_factory=dict)
    _last: tuple[Phase, str] | None = None

    def __call__(self, phase: Phase, color: str, data: mujoco.MjData) -> None:
        # Score the previous phase now that it has finished.
        if self._last is not None and self._last[0] is Phase.LIFT:
            lift_color = self._last[1]
            z = data.xpos[self.handles.cube_bodies[lift_color]][2]
            self.lifted[lift_color] = self.lifted.get(lift_color, False) or bool(z > LIFT_SUCCESS_Z)
        if phase is Phase.APPROACH:  # detection for this attempt has just been made
            self.detection_gt.setdefault(color, []).append(data.xpos[self.handles.cube_bodies[color]].copy())
        self._last = (phase, color)


def score_episode(
    log: EpisodeLog, obs: GroundTruthObserver, data: mujoco.MjData, handles: SceneHandles, target_xy: np.ndarray
) -> dict:
    """Per-cube outcomes and failure modes for one finished episode."""
    cubes = []
    for color in CUBE_COLORS:
        c = log.cubes[color]
        pos = data.xpos[handles.cube_bodies[color]]
        in_zone = bool(np.all(np.abs(pos[:2] - target_xy) <= TARGET_HALF_SIZE))
        picked = obs.lifted.get(color, False)
        stacked = False
        if c.stack_level is not None:
            expected_z = TARGET_PAD_TOP + CUBE_HALF_SIZE * (2 * c.stack_level + 1)
            stacked = in_zone and bool(abs(pos[2] - expected_z) < STACK_TOLERANCE)
        if not c.detected:
            failure = "not_detected"
        elif not picked:
            failure = "grasp_failed"
        elif not c.placed:
            failure = "dropped_in_transit"
        elif not in_zone:
            failure = "placed_outside_zone"
        else:
            failure = None
        err_mm = None
        if c.detection is not None and color in obs.detection_gt:
            err_mm = float(np.linalg.norm(c.detection.position - obs.detection_gt[color][-1]) * 1000)
        cubes.append(
            {
                "color": color,
                "picked": picked,
                "placed_in_zone": in_zone,
                "stacked": stacked,
                "attempts": c.attempts,
                "cycle_time_s": c.cycle_time,
                "perception_error_mm": err_mm,
                "failure": failure,
            }
        )
    return {"cubes": cubes, "episode_time_s": log.duration}


def run_episode(
    model: mujoco.MjModel,
    camera: OverheadCamera,
    handles: SceneHandles,
    seed: int,
    randomizer: DomainRandomizer | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    if randomizer is not None:
        randomizer.apply(rng)
        camera.noise = SensorNoise(np.random.default_rng([seed, 1]))
    data = mujoco.MjData(model)
    reset_episode(model, data, handles, rng)
    obs = GroundTruthObserver(handles)
    task = PickPlaceTask(model, data, handles, camera, on_phase=obs)
    log = task.run()
    obs(Phase.DETECT, "", data)  # flush scoring of the final phase
    result = score_episode(log, obs, data, handles, handles.target_xy)
    result["seed"] = seed
    # MuJoCo silently resets the state when it diverges; surface that instead of hiding it.
    result["sim_diverged"] = bool(data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0)
    return result


def summarize(episodes: list[dict]) -> dict:
    cubes = [c for ep in episodes for c in ep["cubes"]]
    n = len(cubes)
    errors = [c["perception_error_mm"] for c in cubes if c["perception_error_mm"] is not None]
    failures = Counter(c["failure"] for c in cubes if c["failure"])
    return {
        "episodes": len(episodes),
        "cubes": n,
        "pick_success_rate": sum(c["picked"] for c in cubes) / n,
        "first_attempt_pick_rate": sum(c["picked"] and c["attempts"] == 1 for c in cubes) / n,
        "place_success_rate": sum(c["placed_in_zone"] for c in cubes) / n,
        "stack_success_rate": sum(c["stacked"] for c in cubes) / n,
        "full_tower_rate": sum(all(c["stacked"] for c in ep["cubes"]) for ep in episodes) / len(episodes),
        "mean_cycle_time_per_cube_s": float(np.mean([c["cycle_time_s"] for c in cubes])),
        "mean_episode_time_s": float(np.mean([ep["episode_time_s"] for ep in episodes])),
        "perception_error_mm": {
            "mean": float(np.mean(errors)),
            "median": float(np.median(errors)),
            "max": float(np.max(errors)),
        },
        "failure_modes": dict(failures),
        "sim_diverged_episodes": sum(ep["sim_diverged"] for ep in episodes),
    }


def markdown_table(s: dict) -> str:
    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    rows = [
        ("Episodes x cubes", f"{s['episodes']} x {len(CUBE_COLORS)} = {s['cubes']}"),
        ("Pick success (≤2 attempts)", pct(s["pick_success_rate"])),
        ("Pick success (first attempt)", pct(s["first_attempt_pick_rate"])),
        ("Place success (in target zone)", pct(s["place_success_rate"])),
        ("Stack success (at correct level)", pct(s["stack_success_rate"])),
        ("Full 4-cube tower", pct(s["full_tower_rate"])),
        ("Mean cycle time / cube (sim)", f"{s['mean_cycle_time_per_cube_s']:.2f} s"),
        (
            "Perception error mean / median / max",
            "{mean:.2f} / {median:.2f} / {max:.2f} mm".format(**s["perception_error_mm"]),
        ),
        ("Episodes with simulator divergence", str(s["sim_diverged_episodes"])),
        (
            "Failure modes",
            ", ".join(f"{k}: {v}" for k, v in sorted(s["failure_modes"].items())) or "none",
        ),
    ]
    lines = ["| Metric | Value |", "|---|---|", *(f"| {k} | {v} |" for k, v in rows)]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0, help="seed of the first episode")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--randomize",
        action="store_true",
        help="stress test: randomize cube mass/friction and lighting, add RGB-D sensor noise",
    )
    args = parser.parse_args()

    model = load_model()
    handles = SceneHandles.from_model(model)
    camera = OverheadCamera(model)
    randomizer = DomainRandomizer(model, handles) if args.randomize else None
    stem = "metrics_randomized" if args.randomize else "metrics"
    episodes = []
    t0 = time.time()
    for i in range(args.trials):
        ep = run_episode(model, camera, handles, args.seed + i, randomizer)
        episodes.append(ep)
        fails = [c["failure"] for c in ep["cubes"] if c["failure"]]
        print(f"episode {i + 1:3d}/{args.trials} seed={ep['seed']:4d} failures={fails or '-'}", flush=True)
    camera.close()

    summary = summarize(episodes)
    summary["wall_time_s"] = time.time() - t0
    summary["randomized"] = args.randomize
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{stem}.json").write_text(json.dumps({"summary": summary, "episodes": episodes}, indent=2))
    table = markdown_table(summary)
    (args.out / f"{stem}.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
