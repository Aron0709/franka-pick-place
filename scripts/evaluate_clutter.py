"""Monte-Carlo evaluation of cluttered-bin clearing (baseline vs. recovery pipeline).

Each seed generates a pile of 8-15 objects in the bin; the same seed gives the same
pile, the same failure injections (keyed by attempt index) and the same sensor
noise for every method. Ground truth is read *only* here, to score:

* bin cleared        -- every object that started in the bin ended up out of it
* picks per attempt  -- objects delivered to the tote / grasp attempts
* recovery rate      -- of the objects involved in a failed attempt, the fraction
                        that were delivered to the tote later in the episode
* time per pick      -- simulated episode time / objects delivered

    python scripts/evaluate_clutter.py --condition clutter --method baseline --seeds 0 20
    python scripts/evaluate_clutter.py --condition failures --method recovery --seeds 0 20
    python scripts/evaluate_clutter.py --summarize        # results/clutter/*.json -> results/clutter.md

Pretrained-vision methods (need ``pip install -e ".[vision]"``; weights go to the Hugging Face cache):

    python scripts/evaluate_clutter.py --condition transparent --method vision --seeds 0 20
    python scripts/evaluate_clutter.py --condition transparent --method vision_oracle   # simulator masks
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np

from pickplace.bin_scene import (
    BinHandles,
    EpisodeConfig,
    FailureInjection,
    build_bin_model,
    in_bin,
    in_tote,
    sample_objects,
    settle_pile,
)
from pickplace.bin_task import AttemptRecord, BinPickingTask, BinTaskConfig, DepthCamera, FailureInjector
from pickplace.vision import Segmenter, SimSegmenter

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "clutter"

CONDITIONS: dict[str, FailureInjection] = {
    "clutter": FailureInjection(),
    "failures": FailureInjection(n_slippery=2, off_center_prob=0.3, knock_prob=0.15),
    "transparent": FailureInjection(n_transparent=1),
}
METHODS: dict[str, BinTaskConfig] = {
    "baseline": BinTaskConfig(method="baseline"),
    "recovery": BinTaskConfig(method="recovery"),
    "recovery_no_holes": BinTaskConfig(method="recovery", use_holes=False),
    # OWLv2 + SlimSAM masks lifted with depth (+ depth segments / holes that no mask covers).
    "vision": BinTaskConfig(method="recovery", perception="vision"),
    # Masks only: no depth-edge segments and no invalid-depth blobs.
    "vision_only": BinTaskConfig(method="recovery", perception="vision_only"),
    # Upper bound: perfect masks from MuJoCo's segmentation buffer instead of the networks.
    "vision_oracle": BinTaskConfig(method="recovery", perception="vision"),
}
_SEGMENTER: Segmenter | None = None


def pretrained_segmenter() -> Segmenter:
    """Load OWLv2 + SlimSAM once per process (lazy import: torch is an optional dependency)."""
    global _SEGMENTER
    if _SEGMENTER is None:
        from pickplace.vision import OwlSamSegmenter

        _SEGMENTER = OwlSamSegmenter()
    return _SEGMENTER


@dataclass
class EpisodeResult:
    seed: int
    n_objects: int
    n_in_bin_start: int
    n_cleared: int
    n_in_tote: int
    cleared: bool
    attempts: int
    picks: int
    sim_time: float
    wall_time: float
    stop_reason: str
    failed_attempts: int
    failed_objects: int
    recovered_objects: int
    outcomes: dict[str, int] = field(default_factory=dict)
    injected: dict[str, int] = field(default_factory=dict)
    slip_detections: int = 0
    slip_true: int = 0  # slip detections where the object really was no longer held
    transparent_total: int = 0
    transparent_cleared: int = 0
    transparent_hits: int = 0  # attempts that shoved the transparent object without picking it
    diverged: bool = False


def run_episode(seed: int, condition: str, method: str) -> EpisodeResult:
    inj = CONDITIONS[condition]
    rng = np.random.default_rng(seed)
    objects = sample_objects(rng, EpisodeConfig(injection=inj))
    model = build_bin_model(objects)
    handles = BinHandles.from_model(model, objects)
    data = mujoco.MjData(model)
    camera = DepthCamera(model, np.random.default_rng([seed, 7]))
    injector = FailureInjector(model, handles, inj, seed)
    cfg = METHODS[method]
    bodies = handles.object_bodies

    def pos(k: int) -> np.ndarray:
        return data.xpos[bodies[k]].copy()

    state: dict[str, object] = {"tote": 0, "target": -1, "slips": 0, "slip_true": 0, "glass_hits": 0}
    failed_targets: set[int] = set()
    failed_attempts = 0
    glass = [k for k, o in enumerate(objects) if o.transparent]
    glass_pos0: dict[int, np.ndarray] = {}

    def on_event(name: str, rec: AttemptRecord, d: mujoco.MjData) -> None:
        nonlocal failed_attempts
        if name == "grasp_chosen":
            xy = rec.grasp.position[:2]
            near = [k for k in range(len(objects)) if in_bin(pos(k)) and np.linalg.norm(pos(k)[:2] - xy) < 0.05]
            # Target = the top-most object near the grasp point.
            state["target"] = max(near, key=lambda k: pos(k)[2]) if near else -1
            state["tote"] = sum(in_tote(pos(k)) for k in range(len(objects)))
            for k in glass:
                glass_pos0[k] = pos(k)
        elif name == "slip_detected":
            state["slips"] = int(state["slips"]) + 1  # type: ignore[call-overload]
            tcp = d.site_xpos[handles.robot.tcp_site]
            t = int(state["target"])  # type: ignore[call-overload]
            if t < 0 or np.linalg.norm(pos(t) - tcp) > 0.04:
                state["slip_true"] = int(state["slip_true"]) + 1  # type: ignore[call-overload]
        elif name == "attempt_end":
            n_tote = sum(in_tote(pos(k)) for k in range(len(objects)))
            if n_tote <= int(state["tote"]):  # type: ignore[call-overload]
                failed_attempts += 1
                if int(state["target"]) >= 0:  # type: ignore[call-overload]
                    failed_targets.add(int(state["target"]))  # type: ignore[call-overload]
            for k in glass:
                moved = np.linalg.norm(pos(k)[:2] - glass_pos0[k][:2]) > 0.01
                if moved and not in_tote(pos(k)):
                    state["glass_hits"] = int(state["glass_hits"]) + 1  # type: ignore[call-overload]

    segmenter: Segmenter | None = None
    sim_seg: SimSegmenter | None = None
    if method == "vision_oracle":
        sim_seg = SimSegmenter(model, data, "overhead", {int(g): "an object" for g in handles.object_geoms})
        segmenter = sim_seg
    elif cfg.perception != "depth":
        segmenter = pretrained_segmenter()
    task = BinPickingTask(
        model,
        data,
        handles,
        camera,
        cfg,
        rng=np.random.default_rng([seed, 3]),
        injector=injector,
        on_event=on_event,
        segmenter=segmenter,
    )
    settle_pile(model, data, handles, objects, rng, task.q_observe)
    start_in_bin = [k for k in range(len(objects)) if in_bin(pos(k))]

    warn0 = int(data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
    t0 = time.time()
    log = task.run()
    wall = time.time() - t0
    camera.close()
    if sim_seg is not None:
        sim_seg.close()

    cleared = [k for k in start_in_bin if not in_bin(pos(k))]
    tote = [k for k in range(len(objects)) if in_tote(pos(k))]
    outcomes: dict[str, int] = {}
    injected: dict[str, int] = {}
    for a in log.attempts:
        outcomes[a.outcome] = outcomes.get(a.outcome, 0) + 1
        for i in a.injected:
            injected[i] = injected.get(i, 0) + 1
    return EpisodeResult(
        seed=seed,
        n_objects=len(objects),
        n_in_bin_start=len(start_in_bin),
        n_cleared=len(cleared),
        n_in_tote=len(tote),
        cleared=len(cleared) == len(start_in_bin),
        attempts=len(log.attempts),
        picks=len(tote),
        sim_time=float(log.duration),
        wall_time=wall,
        stop_reason=log.stop_reason,
        failed_attempts=failed_attempts,
        failed_objects=len(failed_targets),
        recovered_objects=sum(1 for k in failed_targets if in_tote(pos(k))),
        outcomes=outcomes,
        injected=injected,
        slip_detections=int(state["slips"]),  # type: ignore[call-overload]
        slip_true=int(state["slip_true"]),  # type: ignore[call-overload]
        transparent_total=sum(1 for k in glass if k in start_in_bin),
        transparent_cleared=sum(1 for k in glass if k in start_in_bin and not in_bin(pos(k))),
        transparent_hits=int(state["glass_hits"]),  # type: ignore[call-overload]
        diverged=int(data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number) > warn0,
    )


def summarize(results: list[dict]) -> dict[str, float]:
    n = len(results)
    picks = sum(r["picks"] for r in results)
    attempts = sum(r["attempts"] for r in results)
    failed_obj = sum(r["failed_objects"] for r in results)
    glass = sum(r["transparent_total"] for r in results)
    return {
        "episodes": n,
        "objects": sum(r["n_in_bin_start"] for r in results),
        "clear_rate": sum(r["cleared"] for r in results) / n,
        "objects_cleared": sum(r["n_cleared"] for r in results) / max(1, sum(r["n_in_bin_start"] for r in results)),
        "picks_per_attempt": picks / max(1, attempts),
        "attempts": attempts,
        "recovery_rate": sum(r["recovered_objects"] for r in results) / failed_obj if failed_obj else float("nan"),
        "failed_objects": failed_obj,
        "time_per_pick": sum(r["sim_time"] for r in results) / max(1, picks),
        "transparent_cleared": sum(r["transparent_cleared"] for r in results) / glass if glass else float("nan"),
        "transparent_hits": sum(r["transparent_hits"] for r in results) / n,
        "diverged": sum(r["diverged"] for r in results),
        "wall_per_episode": sum(r["wall_time"] for r in results) / n,
    }


def write_summary() -> None:
    rows = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        blob = json.loads(path.read_text())
        rows.append((blob["condition"], blob["method"], summarize(blob["episodes"]), blob["episodes"]))
    lines = [
        "# Cluttered-bin evaluation",
        "",
        "Generated by `scripts/evaluate_clutter.py --summarize` from the JSON files in `results/clutter/`.",
        "",
        "| Condition | Method | Episodes | Objects | Bin cleared | Objects cleared | Picks / attempt "
        "| Recovery rate (objects) | Sim time / pick | Transparent cleared |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def pct(x: float) -> str:
        return "n/a" if x != x else f"{100 * x:.1f}%"

    for cond, method, s, _ in rows:
        lines.append(
            f"| {cond} | {method} | {s['episodes']} | {s['objects']} | {pct(s['clear_rate'])} "
            f"| {pct(s['objects_cleared'])} | {s['picks_per_attempt']:.2f} ({s['attempts']} att.) "
            f"| {pct(s['recovery_rate'])} ({s['failed_objects']}) | {s['time_per_pick']:.1f} s "
            f"| {pct(s['transparent_cleared'])} |"
        )
    lines += ["", "Robot-side attempt outcomes (what the robot believed happened):", ""]
    for cond, method, _, eps in rows:
        tot: dict[str, int] = {}
        inj: dict[str, int] = {}
        for r in eps:
            for k, v in r["outcomes"].items():
                tot[k] = tot.get(k, 0) + v
            for k, v in r["injected"].items():
                inj[k] = inj.get(k, 0) + v
        slips = sum(r["slip_detections"] for r in eps)
        slip_true = sum(r["slip_true"] for r in eps)
        lines.append(
            f"- **{cond} / {method}**: outcomes {dict(sorted(tot.items()))}; injected {dict(sorted(inj.items()))}; "
            f"slip detections {slips} (object really lost: {slip_true}); "
            f"transparent object shoved without being picked: {sum(r['transparent_hits'] for r in eps)} times; "
            f"diverged episodes {sum(r['diverged'] for r in eps)}"
        )
    (RESULTS_DIR.parent / "clutter.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", choices=sorted(CONDITIONS), default="clutter")
    ap.add_argument("--method", choices=sorted(METHODS), default="recovery")
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 20), metavar=("START", "STOP"))
    ap.add_argument("--max-attempts", type=int, default=None)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        write_summary()
        return
    if args.max_attempts is not None:
        METHODS[args.method] = replace(METHODS[args.method], max_attempts=args.max_attempts)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.condition}_{args.method}.json"
    blob = json.loads(out.read_text()) if out.exists() else {"condition": args.condition, "method": args.method}
    episodes = {r["seed"]: r for r in blob.get("episodes", [])}
    for seed in range(*args.seeds):
        r = run_episode(seed, args.condition, args.method)
        episodes[seed] = asdict(r)
        print(
            f"[{args.condition}/{args.method}] seed {seed}: cleared {r.n_cleared}/{r.n_in_bin_start} "
            f"picks {r.picks}/{r.attempts} att, failed obj {r.failed_objects} -> recovered {r.recovered_objects}, "
            f"sim {r.sim_time:.0f}s wall {r.wall_time:.0f}s ({r.stop_reason})",
            flush=True,
        )
        blob["episodes"] = [episodes[k] for k in sorted(episodes)]
        out.write_text(json.dumps(blob, indent=1))


if __name__ == "__main__":
    main()
