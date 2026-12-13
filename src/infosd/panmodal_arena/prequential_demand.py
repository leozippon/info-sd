"""Prequential estimate of the bits a flagship run has absorbed about its sequence stream, read from its step log.

The flagship trainer writes one record per optimizer step (`step_logs/<run_id>.from_step_<N>.jsonl`, one segment per
process) holding the number of masked amino acids it coded on sequence documents, `n_s`, and their summed code
length in bits, `b_s`. While every sequence is new when it is coded (the first traversal of the sampler pool) that
stream is a prequential code under the masked objective, and the bits absorbed up to step `t` are

    K_hat(t) = sum_{s<=t} b_s - level(t) * sum_{s<=t} n_s

with `level(t)` the current bits per coded token: the mean of the same online curve over a trailing window of
steps, or a held-out in-loop evaluation loss (`L_H`, `L_F`). No fitted or assumed constant enters. Steps after the
first traversal re-expose sequences the model has already coded and are excluded.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

PREQUENTIAL_DEMAND_SCHEMA: str = "panmodal_flagship_prequential_demand"
BLOCK_PREQUENTIAL_DEMAND_SCHEMA: str = "block_prequential_demand"
# Per-step code-length metrics of `compute_arena_training_loss`, summed over micro-batches and ranks
STEP_CODE_KEYS: tuple[str, ...] = (
    "seq_doc_coded_tokens",
    "seq_doc_code_bits",
    "struct_doc_coded_tokens",
    "struct_doc_code_bits",
)
# Header fields that fix the data order and the model, identical in every segment of one run
SEGMENT_INVARIANT_KEYS: tuple[str, ...] = (
    "run_id",
    "config_sha256",
    "index_sha256",
    "parameter_counts",
    "sampler_seed",
    "global_batch_items",
    "n_seq_per_global_batch",
    "n_3d_per_global_batch",
)
FIRST_PASS_PHASE: str = "mlm_15"


def step_log_segment_path(step_log_dir: Path | str, run_id: str, start_global_step: int) -> Path:
    """Segment written by the process that executes the steps after `start_global_step`.

    A relaunch from the same checkpoint rewrites its segment; a segment's records past the next segment's start
    step belong to work that was lost with its process and are superseded by that segment.
    """
    return Path(step_log_dir) / f"{run_id}.from_step_{int(start_global_step):09d}.jsonl"


@dataclass(frozen=True)
class StepLog:
    """Step records of one run joined across segments: one entry per optimizer step, in step order."""

    headers: tuple[dict[str, Any], ...]
    steps: dict[str, np.ndarray]  # record fields plus `world_size` and `segment_start_step` of the executing segment

    @property
    def n_steps(self) -> int:
        return int(self.steps["global_step"].size)


def read_step_log(step_log_dir: Path | str, run_id: str) -> StepLog:
    """Join a run's segments, dropping superseded records, and verify step and token continuity."""
    files = sorted(Path(step_log_dir).glob(f"{run_id}.from_step_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no step log segments for run {run_id!r} under {step_log_dir}")
    segments: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        header = json.loads(lines[0])
        if header.get("record") != "segment_header":
            raise ValueError(f"{path.name} does not start with a segment header")
        records = []
        for i, line in enumerate(lines[1:], start=2):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if i == len(lines):  # a killed process can leave its last record cut
                    break
                raise ValueError(f"{path.name} line {i} is not a step record") from None
        segments.append((header, records))
    segments.sort(key=lambda seg: int(seg[0]["start_global_step"]))
    headers = tuple(h for h, _ in segments)
    for key in SEGMENT_INVARIANT_KEYS:
        if len({json.dumps(h[key], sort_keys=True) for h in headers}) != 1:
            raise ValueError(f"step log segments of {run_id!r} disagree on {key}")

    rows: list[dict[str, Any]] = []
    for i, (header, records) in enumerate(segments):
        start = int(header["start_global_step"])
        end = int(headers[i + 1]["start_global_step"]) if i + 1 < len(segments) else None
        kept = [r for r in records if end is None or int(r["global_step"]) <= end]
        want = list(range(start + 1, start + 1 + len(kept)))
        if [int(r["global_step"]) for r in kept] != want or (end is not None and len(kept) != end - start):
            raise ValueError(f"step log of {run_id!r} is not contiguous in the segment starting at step {start}")
        tokens_before = int(header["start_realized_tokens"])
        for r in kept:
            if int(r["realized_tokens_seen"]) - int(r["step_tokens"]) != tokens_before:
                raise ValueError(f"token accounting of {run_id!r} breaks at step {r['global_step']}")
            tokens_before = int(r["realized_tokens_seen"])
            rows.append({**r, "world_size": int(header["world_size"]), "segment_start_step": start})
    if not rows:
        raise ValueError(f"step log of {run_id!r} holds no step record")
    return StepLog(headers=headers, steps={k: np.asarray([r[k] for r in rows]) for k in rows[0]})


def estimate_prequential_demand(
    log: StepLog,
    milestones: Sequence[Mapping[str, Any]],
    *,
    first_pass_steps: int,
    window_steps: Sequence[int] = (64, 128, 256, 512, 1024),
    reference_window_steps: int = 256,
    grid_every_steps: int = 250,
) -> dict[str, Any]:
    """`K_hat(t)` on a step grid inside the first pass, for each trailing window and for the held-out levels.

    `milestones` are the in-loop evaluation records (canonical keys `L_H`, `L_F`, with `global_step`); a grid step
    that has one also gets the held-out variants. `first_pass_steps` is the number of steps in which no sequence
    repeats, established from the sampler. Per-parameter figures use the reference window.
    """
    windows = sorted({int(w) for w in window_steps})
    if int(reference_window_steps) not in windows:
        raise ValueError(f"reference window {reference_window_steps} is not among the windows {windows}")
    if int(first_pass_steps) < 1 or int(grid_every_steps) < 1:
        raise ValueError("first_pass_steps and grid_every_steps must be positive")
    head = log.headers[0]
    if int(head["start_global_step"]) != 0:
        raise ValueError("the prequential sum needs the step log from step 1")
    usable = min(log.n_steps, int(first_pass_steps))
    if set(log.steps["phase"][:usable].tolist()) != {FIRST_PASS_PHASE}:
        raise ValueError(f"first-pass steps are not all coded under {FIRST_PASS_PHASE}")

    cum_n = np.concatenate([[0.0], np.cumsum(log.steps["seq_doc_coded_tokens"][:usable], dtype=np.float64)])
    cum_b = np.concatenate([[0.0], np.cumsum(log.steps["seq_doc_code_bits"][:usable], dtype=np.float64)])
    counts = {k: int(head["parameter_counts"][k]) for k in ("P_total", "P_trunk", "P_active")}
    by_step = {int(m["global_step"]): m for m in milestones}
    grid = sorted({*range(int(grid_every_steps), usable + 1, int(grid_every_steps)), usable})

    curve: list[dict[str, Any]] = []
    for g in grid:
        point: dict[str, Any] = {
            "global_step": g,
            "realized_tokens_seen": int(log.steps["realized_tokens_seen"][g - 1]),
            "seq_doc_coded_tokens_cum": int(cum_n[g]),
            "mean_bits_per_coded_token": float(cum_b[g] / cum_n[g]),
            "online_level_bits_per_coded_token": {},
            "K_hat_bits": {},
        }
        for w in windows:
            if g >= w:
                level = float((cum_b[g] - cum_b[g - w]) / (cum_n[g] - cum_n[g - w]))
                point["online_level_bits_per_coded_token"][str(w)] = level
                point["K_hat_bits"][str(w)] = float(cum_b[g] - level * cum_n[g])
        k_ref = point["K_hat_bits"].get(str(int(reference_window_steps)))
        if k_ref is not None:
            point["K_hat_over_P_tot_bits_per_param"] = k_ref / counts["P_total"]
            point["K_hat_over_P_core_bits_per_param"] = k_ref / counts["P_trunk"]
            point["K_hat_over_P_active_bits_per_param"] = k_ref / counts["P_active"]
        if g in by_step:
            for tier in ("L_T", "L_H", "L_F"):
                point[tier] = float(by_step[g][tier])
            point["K_hat_bits_at_level_L_H"] = float(cum_b[g] - point["L_H"] * cum_n[g])
            point["K_hat_bits_at_level_L_F"] = float(cum_b[g] - point["L_F"] * cum_n[g])
        curve.append(point)

    return {
        "schema": PREQUENTIAL_DEMAND_SCHEMA,
        "run_id": head["run_id"],
        "arch_family": head["arch_family"],
        "scale_tier": head["scale_tier"],
        "config_sha256": head["config_sha256"],
        "index_sha256": head["index_sha256"],
        "git_commits": sorted({str(h["git_commit"]) for h in log.headers}),
        "parameter_counts": counts,
        "parameter_count_roles": {"P_tot": "P_total", "P_core": "P_trunk", "P_active": "P_active"},
        "coded_stream": "masked amino acids of sequence documents; structure documents excluded",
        "first_pass_steps": int(first_pass_steps),
        "first_pass_steps_logged": usable,
        "first_pass_complete": log.n_steps >= int(first_pass_steps),
        "repeated_exposure_from_step": int(first_pass_steps) + 1,
        "window_steps": windows,
        "reference_window_steps": int(reference_window_steps),
        "curve": curve,
    }


def estimate_block_prequential_demand(
    rung_tokens: Sequence[float],
    rung_levels: Sequence[float],
    *,
    reference_level: float,
) -> dict[str, Any]:
    """Bits absorbed along a data-scaling learning curve: the block-prequential code length above the level reached.

    `rung_levels[k]` is the bits per token that a learner trained on the first `rung_tokens[k]` tokens of a stream
    (increasing) pays on tokens of that stream it has not seen; a learner with no data pays `reference_level`.
    Coding the block `(n_k, n_{k+1}]` with the learner of rung `k` costs `(n_{k+1} - n_k) l_k`, so up to rung `j`

        K_hat(n_j) = sum_{k<j} (n_{k+1} - n_k) (l_k - l_j),    n_0 = 0,  l_0 = reference_level.

    The learner of a rung may train on its prefix for as long as it likes; only the tokens it codes must be unseen,
    so memorizing the prefix earns nothing. No fitted or assumed constant enters. This left sum is a code a decoder
    can run. It charges a whole block at the level of the block's start: for a level falling like `-b ln n` on a
    ladder of ratio 2 it is `2 ln 2 = 1.39` times what the same learner would pay if retrained after every token.
    `K_hat_bits_log_interpolated` estimates the latter by integrating the level interpolated linearly in `ln n`
    between rungs (the first block stays at `reference_level`); an online learner with unlimited updates per token
    approaches it. Both are returned for every rung, which gives `K_hat` against data at a fixed corpus.
    """
    n = np.asarray(rung_tokens, dtype=np.float64)
    level = np.asarray(rung_levels, dtype=np.float64)
    if n.ndim != 1 or n.size < 1 or n.shape != level.shape:
        raise ValueError("rung_tokens and rung_levels must be equal-length, non-empty sequences")
    if not (np.all(np.isfinite(n)) and np.all(np.isfinite(level)) and n[0] > 0.0 and np.all(np.diff(n) > 0.0)):
        raise ValueError("rung_tokens must be positive and increasing, and every level finite")
    block_tokens = np.diff(np.concatenate([[0.0], n]))
    left_bits = np.cumsum(block_tokens * np.concatenate([[float(reference_level)], level[:-1]]))
    low, high = n[:-1], n[1:]
    # Mean of a level linear in ln n over (low, high]: l_low + (l_high - l_low) * weight_of_high
    weight_of_high = (high - (high - low) / np.log(high / low)) / (high - low)
    interpolated_bits = np.cumsum(np.concatenate([
        [block_tokens[0] * float(reference_level)],
        (high - low) * (level[:-1] + (level[1:] - level[:-1]) * weight_of_high),
    ]))
    return {
        "schema": BLOCK_PREQUENTIAL_DEMAND_SCHEMA,
        "reference_level_bits_per_token": float(reference_level),
        "curve": [
            {
                "tokens": float(n[j]),
                "level_bits_per_token": float(level[j]),
                "code_length_bits": float(left_bits[j]),
                "K_hat_bits": float(left_bits[j] - n[j] * level[j]),
                "K_hat_bits_log_interpolated": float(interpolated_bits[j] - n[j] * level[j]),
            }
            for j in range(n.size)
        ],
    }


def training_readings(
    log: StepLog,
    milestones: Sequence[Mapping[str, Any]],
    *,
    level_window_steps: int = 256,
    grid_every_steps: int = 250,
) -> dict[str, Any]:
    """Online and held-out loss against realized tokens and GPU-hours, and throughput per segment, over all steps.

    GPU-hours count the wall time between consecutive step records of a process (in-loop evaluations and checkpoint
    writes included, process start-up excluded) times its world size. The online level is the trailing-window mean
    bits per coded token on sequence documents; it is a first-pass reading only up to the first traversal.
    """
    s = log.steps
    n_steps = log.n_steps
    first_of_segment = np.concatenate([[True], s["segment_start_step"][1:] != s["segment_start_step"][:-1]])
    between_records = np.concatenate([[0.0], np.diff(s["unix_time"])])
    gpu_hours = np.cumsum(np.where(first_of_segment, s["step_wall_sec"], between_records) * s["world_size"]) / 3600.0
    cum_n = np.concatenate([[0.0], np.cumsum(s["seq_doc_coded_tokens"], dtype=np.float64)])
    cum_b = np.concatenate([[0.0], np.cumsum(s["seq_doc_code_bits"], dtype=np.float64)])
    by_step = {int(m["global_step"]): m for m in milestones}
    w = int(level_window_steps)

    curve: list[dict[str, Any]] = []
    for g in sorted({*range(int(grid_every_steps), n_steps + 1, int(grid_every_steps)), n_steps}):
        point: dict[str, Any] = {
            "global_step": g,
            "realized_tokens_seen": int(s["realized_tokens_seen"][g - 1]),
            "gpu_hours": float(gpu_hours[g - 1]),
            "sampler_epoch": int(s["sampler_epoch"][g - 1]),
        }
        if g >= w:
            point["online_level_bits_per_coded_token"] = float((cum_b[g] - cum_b[g - w]) / (cum_n[g] - cum_n[g - w]))
        if g in by_step:
            for key in ("L_T", "L_H", "L_F", "delta_h_global_cal", "delta_h_cluster", "Delta_cal"):
                point[key] = float(by_step[g][key])
        curve.append(point)

    throughput: list[dict[str, Any]] = []
    for start in np.unique(s["segment_start_step"]).tolist():
        seg = s["segment_start_step"] == start
        world = int(s["world_size"][seg][0])
        tokens = float(s["step_tokens"][seg].sum())
        wall = float(np.where(first_of_segment, s["step_wall_sec"], between_records)[seg].sum())
        throughput.append({
            "segment_start_step": int(start),
            "world_size": world,
            "steps": int(seg.sum()),
            "tokens_per_sec_per_gpu_in_steps": tokens / float(s["step_wall_sec"][seg].sum()) / world,
            "tokens_per_sec_per_gpu_wall": tokens / wall / world,
            "mean_step_tokens": tokens / float(seg.sum()),
        })
    return {"level_window_steps": w, "curve": curve, "throughput": throughput}


def monitored_slope_noise(
    milestones: Sequence[Mapping[str, Any]],
    *,
    slope_windows: Sequence[int] = (6, 24),
    skip_tokens: int = 0,
) -> dict[str, Any]:
    """Evaluation-to-evaluation noise of the two monitored gains and the slope error it implies.

    The noise SD of each gain comes from second differences of equally spaced evaluations (`var = 6 sigma^2` for
    independent noise, a smooth trend cancels), over evaluations past `skip_tokens`. A least-squares slope over `W`
    evaluations spaced `dx` apart then has standard error `sigma / (dx * sqrt(W (W^2 - 1) / 12))`; slopes are per
    1e9 realized tokens.
    """
    kept = sorted(
        (m for m in milestones if int(m["realized_tokens_seen"]) >= int(skip_tokens)),
        key=lambda m: int(m["global_step"]),
    )
    if len(kept) < 4:
        raise ValueError(f"slope noise needs at least 4 evaluations past {skip_tokens} tokens, got {len(kept)}")
    x = np.asarray([int(m["realized_tokens_seen"]) for m in kept], dtype=np.float64) / 1e9
    spacing = np.diff(x)
    if not np.allclose(spacing, spacing[0], rtol=0.02):
        raise ValueError("evaluations are not equally spaced in realized tokens")
    dx = float(spacing.mean())
    out: dict[str, Any] = {"n_evaluations": len(kept), "evaluation_spacing_gtokens": dx, "gains": {}}
    for key in ("delta_h_global_cal", "delta_h_cluster"):
        y = np.asarray([float(m[key]) for m in kept], dtype=np.float64)
        sigma = float(np.sqrt(np.mean(np.diff(y, n=2) ** 2) / 6.0))
        out["gains"][key] = {
            "noise_sd_bits_per_res": sigma,
            "slope_se_bits_per_res_per_gtoken": {
                str(int(w)): sigma / (dx * float(np.sqrt(int(w) * (int(w) ** 2 - 1) / 12.0))) for w in slope_windows
            },
        }
    return out


__all__ = [
    "BLOCK_PREQUENTIAL_DEMAND_SCHEMA",
    "FIRST_PASS_PHASE",
    "PREQUENTIAL_DEMAND_SCHEMA",
    "SEGMENT_INVARIANT_KEYS",
    "STEP_CODE_KEYS",
    "StepLog",
    "estimate_block_prequential_demand",
    "estimate_prequential_demand",
    "monitored_slope_noise",
    "read_step_log",
    "step_log_segment_path",
    "training_readings",
]
