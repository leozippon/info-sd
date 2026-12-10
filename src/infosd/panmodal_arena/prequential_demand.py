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
    "steps_per_sampler_epoch",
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
    steps: dict[str, np.ndarray]  # record fields plus `world_size` of the segment that executed the step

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
            rows.append({**r, "world_size": int(header["world_size"])})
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


__all__ = [
    "FIRST_PASS_PHASE",
    "PREQUENTIAL_DEMAND_SCHEMA",
    "SEGMENT_INVARIANT_KEYS",
    "STEP_CODE_KEYS",
    "StepLog",
    "estimate_prequential_demand",
    "read_step_log",
    "step_log_segment_path",
]
