#!/usr/bin/env python3
"""Prequential demand and training readings of flagship runs, from their step logs and in-loop evaluations.

  estimate_prequential_demand.py --run base=<run_dir> [--run half=<run_dir> ...] \
      --first-pass-steps <N> --output <receipt.json>

Each `<run_dir>` holds a run's `step_logs/`, `milestones/` and, for peak memory, `live/` (a compact copy of those
directories is enough). `--first-pass-steps` is the number of optimizer steps in which the sampler repeats no
sequence; steps after it are repeated exposure and enter no prequential sum.

Several runs of one architecture at different sizes on the same data order (same index, sampler seed and documents
per step, checked) are also compared at matched steps and at equal GPU-hours, with the gain per doubling of the
parameter count and its extrapolation above the largest run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402
from src.infosd.core.notation import load_infosd_json  # noqa: E402
from src.infosd.panmodal_arena.prequential_demand import (  # noqa: E402
    estimate_prequential_demand,
    monitored_slope_noise,
    read_step_log,
    training_readings,
)

READOUT_SCHEMA = "panmodal_flagship_prequential_readout"
# Header fields that fix the data order; the last four depend on the sampler (stratified, or budgeted by `epoch_plan`)
SAME_DATA_ORDER_KEYS = (
    "index_sha256", "sampler_seed", "global_batch_items", "n_seq_per_global_batch", "n_3d_per_global_batch",
    "steps_per_sampler_epoch", "max_per_family_per_epoch", "dark_keep_fraction", "epoch_plan",
)
COMPARED_LEVELS = ("online_level_bits_per_coded_token", "L_H", "L_F")
EXTRAPOLATED_SIZE_FACTORS = (1.5, 2.0)


def read_run(run_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    run_ids = sorted({p.name.split(".from_step_")[0] for p in (run_dir / "step_logs").glob("*.from_step_*.jsonl")})
    if len(run_ids) != 1:
        raise SystemExit(f"{run_dir}/step_logs must hold the segments of exactly one run, found {run_ids}")
    run_id = run_ids[0]
    log = read_step_log(run_dir / "step_logs", run_id)
    milestones = [
        load_infosd_json(p, include_legacy_aliases=False)["milestone"]
        for p in sorted((run_dir / "milestones").glob(f"{run_id}_step_*.json"))
    ]
    milestones = [m for m in milestones if int(m["global_step"]) <= log.n_steps]
    doc = {
        "prequential_demand": estimate_prequential_demand(
            log, milestones, first_pass_steps=args.first_pass_steps, window_steps=args.window_steps,
            reference_window_steps=args.reference_window_steps, grid_every_steps=args.grid_every_steps,
        ),
        "training": training_readings(
            log, milestones, level_window_steps=args.reference_window_steps, grid_every_steps=args.grid_every_steps
        ),
        "segments": [
            {k: h[k] for k in ("start_global_step", "world_size", "git_commit", "peak_lr", *SAME_DATA_ORDER_KEYS) if k in h}
            for h in log.headers
        ],
        "steps_logged": log.n_steps,
        "evaluations": len(milestones),
        "mean_eval_wall_sec": float(np.mean([m["eval_wall_sec"] for m in milestones])) if milestones else None,
    }
    past_skip = [m for m in milestones if int(m["realized_tokens_seen"]) >= args.slope_noise_skip_tokens]
    doc["monitored_slope_noise"] = (
        monitored_slope_noise(milestones, slope_windows=args.slope_windows, skip_tokens=args.slope_noise_skip_tokens)
        if len(past_skip) >= 4
        else None
    )
    live = run_dir / "live" / f"{run_id}.live.json"
    if live.is_file():
        hb = json.loads(live.read_text(encoding="utf-8"))
        doc["rank0_cuda_max_allocated_gib"] = hb.get("rank0_cuda_max_allocated_gib")
        doc["rank0_cuda_max_reserved_gib"] = hb.get("rank0_cuda_max_reserved_gib")
    return doc


def _interpolate(points: list[dict[str, Any]], x_key: str, y_key: str, x: float) -> float | None:
    have = [(float(p[x_key]), float(p[y_key])) for p in points if y_key in p]
    if len(have) < 2 or not (have[0][0] <= x <= have[-1][0]):
        return None
    return float(np.interp(x, [h[0] for h in have], [h[1] for h in have]))


def _size_trend(levels_by_size: dict[str, float], p_total: dict[str, int]) -> dict[str, Any] | None:
    """Gain per doubling of `P_total` between neighbouring sizes and its extrapolation above the largest run."""
    names = sorted(levels_by_size, key=lambda n: p_total[n])
    if len(names) < 3:
        return None
    gains = [
        (levels_by_size[a] - levels_by_size[b]) / float(np.log2(p_total[b] / p_total[a]))
        for a, b in zip(names[:-1], names[1:])
    ]
    largest, last, shrink = levels_by_size[names[-1]], gains[-1], gains[-1] / gains[-2] if gains[-2] > 0 else None
    return {
        "sizes_by_P_total": names,
        "gain_bits_per_doubling": gains,
        "extrapolation": "not measured: no run above the largest size exists",
        "level_if_last_gain_persists": {
            str(f): largest - last * float(np.log2(f)) for f in EXTRAPOLATED_SIZE_FACTORS
        },
        "level_if_gain_keeps_shrinking": (
            None if shrink is None or not (0.0 < shrink < 1.0)
            else {str(f): largest - last * shrink * float(np.log2(f)) for f in EXTRAPOLATED_SIZE_FACTORS}
        ),
    }


def compare_sizes(runs: dict[str, dict[str, Any]], n_compute_marks: int) -> dict[str, Any]:
    names = list(runs)
    first_segments = {n: runs[n]["segments"][0] for n in names}
    for key in SAME_DATA_ORDER_KEYS:
        if len({json.dumps(first_segments[n].get(key), sort_keys=True) for n in names}) != 1:
            raise SystemExit(f"runs differ in {key}: not the same data order, no matched comparison")
    p_total = {n: int(runs[n]["prequential_demand"]["parameter_counts"]["P_total"]) for n in names}
    curves = {n: {p["global_step"]: p for p in runs[n]["training"]["curve"]} for n in names}
    demand = {n: {p["global_step"]: p for p in runs[n]["prequential_demand"]["curve"]} for n in names}

    matched: list[dict[str, Any]] = []
    for g in sorted(set.intersection(*(set(curves[n]) for n in names))):
        if len({curves[n][g]["realized_tokens_seen"] for n in names}) != 1:
            raise SystemExit(f"runs realized different token counts at step {g}: not the same data order")
        row: dict[str, Any] = {
            "global_step": g,
            "realized_tokens_seen": curves[names[0]][g]["realized_tokens_seen"],
            "repeated_exposure": g > runs[names[0]]["prequential_demand"]["first_pass_steps"],
            "runs": {},
        }
        for n in names:
            d = demand[n].get(g, {})
            ref = str(runs[n]["prequential_demand"]["reference_window_steps"])
            row["runs"][n] = {
                "gpu_hours": curves[n][g]["gpu_hours"],
                **{k: curves[n][g][k] for k in COMPARED_LEVELS if k in curves[n][g]},
                **({"K_hat_bits": d["K_hat_bits"][ref]} if ref in d.get("K_hat_bits", {}) else {}),
                **{k: v for k, v in d.items() if k.startswith(("K_hat_over_", "K_hat_bits_at_level_"))},
            }
        row["size_trend"] = {
            k: _size_trend({n: row["runs"][n][k] for n in names}, p_total)
            for k in COMPARED_LEVELS if all(k in row["runs"][n] for n in names)
        }
        matched.append(row)

    reach = min(runs[n]["training"]["curve"][-1]["gpu_hours"] for n in names)
    equal_compute: list[dict[str, Any]] = []
    for h in np.linspace(reach / n_compute_marks, reach, n_compute_marks).tolist():
        row = {"gpu_hours": h, "runs": {}}
        for n in names:
            pts = runs[n]["training"]["curve"]
            row["runs"][n] = {
                "realized_tokens_seen": _interpolate(pts, "gpu_hours", "realized_tokens_seen", h),
                **{k: _interpolate(pts, "gpu_hours", k, h) for k in COMPARED_LEVELS},
            }
        row["lowest"] = {
            k: min(names, key=lambda n: row["runs"][n][k])
            for k in COMPARED_LEVELS if all(row["runs"][n][k] is not None for n in names)
        }
        row["size_trend"] = {
            k: _size_trend({n: row["runs"][n][k] for n in names}, p_total) for k in row["lowest"]
        }
        equal_compute.append(row)
    return {"P_total": p_total, "matched_steps": matched, "equal_gpu_hours": equal_compute}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR")
    p.add_argument("--first-pass-steps", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--window-steps", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    p.add_argument("--reference-window-steps", type=int, default=256)
    p.add_argument("--grid-every-steps", type=int, default=250)
    p.add_argument("--slope-windows", type=int, nargs="+", default=[6, 24])
    p.add_argument("--slope-noise-skip-tokens", type=int, default=0,
                   help="Leave evaluations before this many realized tokens (the warmup) out of the slope noise")
    p.add_argument("--equal-compute-marks", type=int, default=12)
    p.add_argument("--note", action="append", default=[], help="Statement recorded verbatim in the receipt")
    args = p.parse_args(argv)

    runs = {}
    for item in args.run:
        name, _, run_dir = item.partition("=")
        if not name or not run_dir or name in runs:
            raise SystemExit(f"--run takes distinct NAME=RUN_DIR pairs, got {item!r}")
        runs[name] = read_run(Path(run_dir), args)
    receipt = {
        "schema": READOUT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "first_pass_steps": args.first_pass_steps,
        "notes": list(args.note),
        "runs": runs,
        "size_comparison": compare_sizes(runs, args.equal_compute_marks) if len(runs) > 1 else None,
    }
    assert_no_forbidden_infra_strings(receipt, label=READOUT_SCHEMA)
    digest = write_json_with_sha256(args.output, receipt)
    print(json.dumps({"receipt": str(args.output), "sha256": digest, "runs": {n: r["steps_logged"] for n, r in runs.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
