"""Multi-node / multi-GPU Dual-Track Pan-Modal Flagship Trainer (Track A Zero-Leakage & Track B Open-Comparable).

Executes single-shot Eq. (4) pan-modal flagship training across 1..128 DDP GPUs over zero-copy
`DualTrackCorpusIndex` + `IndexedPanModalDataset` + `StratifiedPanModalMegacorpusSampler`:
  - `track = "track_a_zero_leakage"`:
      Trains from step `1` to `plan.total_steps` under hybrid `MuonWithAdamW` + WSD schedule on
      `track_a_zero_leakage_index.json` (`40%` 4-atom 3D + `60%` superfamily-balanced sequences),
      atomically seals immutable `ckpt_wsd_bifurcation_fork.pt` (+ `.sha256` + cursor manifest) at
      `plan.bifurcation_step` (`75%` constant-`peak_lr` plateau, verified `lr_multiplier == 1.0`),
      continues Track A through cooldown to `plan.total_steps`, and writes
      `flagship_track_a_zero_leakage_summary.json` (+ `.sha256`).
  - `track = "track_b_open_comparable"`:
      In `fork_from_track_a_wsd_plateau` mode, SHA-256-verifies and loads `ckpt_wsd_bifurcation_fork.pt`,
      transitions DataLoader deterministically onto `track_b_open_comparable_index.json`, runs
      `plan.track_b_branch_steps` (`plateau_adapt_steps` at `peak_lr` + `cooldown_steps` decay),
      and writes `flagship_track_b_open_comparable_summary.json` (+ `.sha256`).
  - Spot-safe `ckpt_latest.pt` (+ `.sha256`) every `checkpoint_every_steps` (`1000`; `0` leaves the time trigger alone),
    every `checkpoint_interval_sec` (`2100s` / `35 min`), and immediately on `SIGTERM` (`SystemExit(143)`); an in-loop
    evaluation never saves by itself,
    using single-pass streaming SHA-256 write-through (zero secondary disk re-read),
    resuming with zero duplicate steps and monitoring online `Delta_cal <= 0.25 bits/res`.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import contextlib
from dataclasses import dataclass, field, replace as dc_replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import string
import subprocess
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..core.io import write_json_with_sha256
from ..distributed_eval import all_reduce_sum_f64
from ..core.optimizers import set_optimizer_lr
from ..provenance import (
    collect_runtime_provenance,
    extract_recorded_config_sha256,
    verify_run_id_config_integrity,
)
from ..supply_demand.corpus import NaturalBundle, sha256_file
from ..supply_demand.training import (
    DistributedContext,
    compute_peak_lr,
    setup_distributed,
)
from .dual_track_index import (
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_BRANCH_MODES,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    TRACK_B_ID,
    WSD_FORK_CHECKPOINT_FILENAME,
    WSD_FORK_MANIFEST_FILENAME,
    DataStreamCursorState,
    DualTrackCorpusIndex,
    IndexedPanModalDataset,
    Stage3BifurcationPlan,
    Stage3BifurcationSpec,
    build_wsd_bifurcation_plan,
    compute_wsd_token_lr_multiplier,
    load_verified_wsd_bifurcation_fork_checkpoint,
    save_atomic_wsd_bifurcation_fork_checkpoint,
)
from .epoch_shard_plan import EPOCH_BOUNDARY_FILENAME, EPOCH_BOUNDARY_SCHEMA, plan_epoch_shards
from .evaluation import (
    FamilyHomologBank,
    evaluate_natural_panmodal_milestone,
    is_near_identical_homolog_tokens,
)
from .megacorpus import (
    BudgetedEpochPanModalSampler,
    StratifiedPanModalMegacorpusSampler,
    family_str_to_uint32,
    partition_items_into_packed_bins,
    resolve_real_token_global_batch_size,
)
from .milestone_eval import FLAGSHIP_CHECKPOINT_SCHEMA
from .models import PanModalArenaModel, count_arena_parameters
from .prequential_demand import STEP_CODE_KEYS, step_log_segment_path
from .spec import (
    ARENA_OBJECTIVES,
    ONLINE_DELTA_CAL_GUARDRAIL,
    PAD_AA_ID,
    ArenaModelSpec,
    assert_no_forbidden_infra_strings,
)
from .training import (
    _atomic_write_precomputed_sha256_sidecar,
    _is_verified_file_with_sha256,
    atomic_torch_save_streaming_sha256,
    build_arena_optimizer,
    compute_arena_training_loss,
    resolve_step_objective_phase,
)

FLAGSHIP_CONFIG_SCHEMA: str = "panmodal_flagship_config"
# How often a run is saved and reports that it is alive, how many milestone checkpoints it keeps and what it starts
# beside itself change nothing it computes. They stay out of the configuration digest (which covers the objective, the
# data plan, the architecture and the seed), so an operator may retune them between resumes of one run.
OPERATIONAL_CONFIG_FIELDS: tuple[str, ...] = (
    "checkpoint_every_steps",
    "checkpoint_interval_sec",
    "heartbeat_interval_sec",
    "max_retained_milestone_checkpoints",
    "milestone_async_eval_cmd",
)
FLAGSHIP_MILESTONE_ARCHIVE_SCHEMA: str = "flagship_milestone_archive"
FLAGSHIP_TRACK_A_SUMMARY_SCHEMA: str = "flagship_track_a_zero_leakage_summary"
FLAGSHIP_TRACK_B_SUMMARY_SCHEMA: str = "flagship_track_b_open_comparable_summary"

TRACK_A_SUMMARY_FILENAME: str = "flagship_track_a_zero_leakage_summary.json"
TRACK_B_SUMMARY_FILENAME: str = "flagship_track_b_open_comparable_summary.json"
FLAGSHIP_WSD_PLAN_FILENAME: str = "flagship_wsd_plan.json"
FLAGSHIP_LATEST_CHECKPOINT_FILENAME: str = "ckpt_latest.pt"
WSD_OPERATOR_TRIGGER_FILENAME: str = "trigger_wsd_bifurcation.json"
OPERATOR_STOP_FILENAME: str = "stop_and_checkpoint.json"
FLAGSHIP_PREEMPT_EXIT_CODE: int = 143
EPOCH_PLAN_REQUIRED_KEYS: frozenset[str] = frozenset(
    {"staged_tokens", "sequence_token_budgets", "max_per_family", "max_per_source_cluster"}
)


def _format_milestone_token_checkpoint_filename(target_tokens: int) -> str:
    tok = max(1, int(target_tokens))
    if tok >= 1_000_000_000 and (tok % 1_000_000_000) == 0:
        return f"ckpt_tok_{tok // 1_000_000_000:03d}b.pt"
    if tok >= 1_000_000 and (tok % 1_000_000) == 0:
        return f"ckpt_tok_{tok // 1_000_000:04d}m.pt"
    return f"ckpt_tok_{tok:09d}.pt"


def _parse_milestone_token_checkpoint_tokens(ckpt_path: Path) -> int:
    stem = ckpt_path.stem
    if not stem.startswith("ckpt_tok_"):
        return -1
    raw = stem[len("ckpt_tok_") :].strip().lower()
    if raw.endswith("b") and raw[:-1].isdigit():
        return int(raw[:-1]) * 1_000_000_000
    if raw.endswith("m") and raw[:-1].isdigit():
        return int(raw[:-1]) * 1_000_000
    if raw.isdigit():
        return int(raw)
    return -1


def _prune_sparse_milestone_checkpoints(track_checkpoint_dir: Path, max_retained: int) -> list[str]:
    """Enforce `max_retained` cap on `ckpt_tok_*.pt` (+ `.sha256`), preserving oldest..newest evenly and never touching JSONs."""
    cap = int(max_retained)
    if cap <= 0 or not track_checkpoint_dir.is_dir():
        return []
    ordered: list[tuple[int, Path]] = []
    for p in track_checkpoint_dir.glob("ckpt_tok_*.pt"):
        if not p.is_file():
            continue
        tok_val = _parse_milestone_token_checkpoint_tokens(p)
        ordered.append((tok_val if tok_val >= 0 else 0, p))
    ordered.sort(key=lambda item: (item[0], item[1].name))
    while len(ordered) > cap:
        if cap == 1:
            evict_idx = 0
        else:
            evict_idx = min(
                range(1, len(ordered) - 1),
                key=lambda idx: (ordered[idx + 1][0] - ordered[idx - 1][0], idx),
            )
        _, dead_p = ordered.pop(evict_idx)
        dead_p.unlink(missing_ok=True)
        Path(f"{dead_p}.sha256").unlink(missing_ok=True)
    return [p.name for _, p in ordered]


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


MILESTONE_ASYNC_EVAL_PLACEHOLDERS: tuple[str, ...] = (
    "ckpt_path",
    "milestone_stem",
    "output_dir",
    "milestones_dir",
    "run_id",
    "track",
    "realized_tokens",
    "global_step",
)


def validate_flagship_launch_batch_divisibility(
    expected_world_size: int,
    global_batch_items: int,
    *,
    micro_batch_size: int = 1,
    packed: bool = True,
) -> None:
    """Fail fast if `global_batch_items` does not stripe evenly across `expected_world_size` DDP ranks."""
    ws = int(expected_world_size)
    gbi = int(global_batch_items)
    mb = max(1, int(micro_batch_size))
    if ws < 1:
        raise ValueError(f"expected_world_size must be >= 1, got {ws}")
    if gbi < 1:
        raise ValueError(f"global_batch_items must be >= 1, got {gbi}")
    if gbi % ws != 0:
        raise ValueError(
            f"global_batch_items={gbi} does not divide evenly across expected_world_size={ws} ranks "
            f"(remainder={gbi % ws})"
        )
    if not packed and (gbi % (ws * mb) != 0):
        raise ValueError(
            f"Unpacked global_batch_items={gbi} must be divisible by world_size*micro_batch_size={ws * mb}"
        )


def validate_flagship_launch_spec(
    spec_or_path: Path | str | Mapping[str, Any],
    *,
    gpus_per_node: int = 8,
) -> dict[str, int]:
    """Statically validate a flagship launch spec JSON (`nnodes * gpus_per_node` vs `--global-batch-items`)."""
    if isinstance(spec_or_path, (str, Path)):
        spec = json.loads(Path(spec_or_path).read_text(encoding="utf-8"))
    else:
        spec = dict(spec_or_path)
    nnodes = int(spec.get("nnodes", 1))
    gpn = int(gpus_per_node)
    expected_world_size = nnodes * gpn
    trainer_args = [str(a) for a in (spec.get("trainer_args") or [])]

    global_batch_items: int | None = None
    micro_batch_size = 1
    packed = False
    i = 0
    while i < len(trainer_args):
        tok = trainer_args[i]
        if tok == "--global-batch-items" and i + 1 < len(trainer_args):
            global_batch_items = int(trainer_args[i + 1])
            i += 2
            continue
        if tok.startswith("--global-batch-items="):
            global_batch_items = int(tok.split("=", 1)[1])
        elif tok == "--micro-batch-size" and i + 1 < len(trainer_args):
            micro_batch_size = int(trainer_args[i + 1])
            i += 2
            continue
        elif tok.startswith("--micro-batch-size="):
            micro_batch_size = int(tok.split("=", 1)[1])
        elif tok == "--use-sequence-packing":
            packed = True
        i += 1

    if global_batch_items is None:
        raise ValueError("Flagship launch spec trainer_args missing --global-batch-items")
    validate_flagship_launch_batch_divisibility(
        expected_world_size,
        global_batch_items,
        micro_batch_size=micro_batch_size,
        packed=packed,
    )
    return {
        "nnodes": nnodes,
        "gpus_per_node": gpn,
        "expected_world_size": expected_world_size,
        "global_batch_items": global_batch_items,
        "items_per_rank": global_batch_items // expected_world_size,
    }


def validate_milestone_async_eval_cmd(template: str) -> None:
    """Fail fast on a milestone hook template whose `{...}` fields are not exactly the known placeholders."""
    try:
        fields = {f for _, f, _, _ in string.Formatter().parse(str(template)) if f is not None}
    except ValueError as exc:
        raise ValueError(f"Malformed milestone_async_eval_cmd {template!r}: {exc} (write literal braces as {{{{ }}}})") from exc
    unknown = sorted(fields - set(MILESTONE_ASYNC_EVAL_PLACEHOLDERS))
    if unknown:
        raise ValueError(
            f"milestone_async_eval_cmd uses unknown placeholders {unknown}; allowed: {list(MILESTONE_ASYNC_EVAL_PLACEHOLDERS)}"
        )


def open_ended_cooldown_tokens(cooldown_start_realized_tokens: int, cooldown_fraction: float) -> int:
    """Cooldown length fixed when an open-ended plateau triggers, so the cooldown is `cooldown_fraction` of the run.

    A plateau ending at `T` realized tokens followed by `T * f / (1 - f)` cooldown tokens makes the cooldown the
    fraction `f` of the final run (`f = 0.2` gives `0.25 T`).
    """
    frac = float(cooldown_fraction)
    if not 0.0 < frac < 1.0:
        raise ValueError(f"cooldown_fraction must lie in (0, 1), got {cooldown_fraction}")
    return max(1, int(round(int(cooldown_start_realized_tokens) * frac / (1.0 - frac))))


def least_squares_slope(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    """Ordinary least-squares slope of `ys` on `xs` and its standard error (needs >= 3 points with spread in x)."""
    n = len(xs)
    if n != len(ys) or n < 3:
        raise ValueError(f"least_squares_slope needs >= 3 paired points, got {n} and {len(ys)}")
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    sxx = float(((x - x.mean()) ** 2).sum())
    if sxx <= 0.0:
        raise ValueError("least_squares_slope needs spread in xs")
    slope = float(((x - x.mean()) * (y - y.mean())).sum() / sxx)
    resid = y - (y.mean() + slope * (x - x.mean()))
    return slope, math.sqrt(float((resid**2).sum()) / float(n - 2) / sxx)


def _serialize_bifurcation_spec(spec: Stage3BifurcationSpec) -> dict[str, Any]:
    out: dict[str, Any] = {
        "total_tokens": int(spec.total_tokens),
        "global_batch_tokens": int(spec.global_batch_tokens),
        "warmup_fraction": float(spec.warmup_fraction),
        "bifurcation_fraction": float(spec.bifurcation_fraction),
        "cooldown_fraction": float(spec.cooldown_fraction),
        "min_lr_ratio": float(spec.min_lr_ratio),
        "track_b_mode": str(spec.track_b_mode),
        "track_b_branch_tokens_override": (
            None if spec.track_b_branch_tokens_override is None else int(spec.track_b_branch_tokens_override)
        ),
        "global_batch_samples": int(spec.global_batch_samples),
        "seed": int(spec.seed),
        "track_a_index_relpath": str(spec.track_a_index_relpath),
        "track_b_index_relpath": str(spec.track_b_index_relpath),
        "fork_checkpoint_filename": str(spec.fork_checkpoint_filename),
        "open_ended_wsd_plateau": bool(spec.open_ended_wsd_plateau),
        "warmup_tokens_override": (
            None if spec.warmup_tokens_override is None else int(spec.warmup_tokens_override)
        ),
        "cooldown_tokens_override": (
            None if spec.cooldown_tokens_override is None else int(spec.cooldown_tokens_override)
        ),
    }
    return out


def _deserialize_bifurcation_spec(data: Mapping[str, Any]) -> Stage3BifurcationSpec:
    raw_ovr = data.get("track_b_branch_tokens_override")
    raw_wu_ovr = data.get("warmup_tokens_override")
    raw_cd_ovr = data.get("cooldown_tokens_override")
    return Stage3BifurcationSpec(
        total_tokens=int(data["total_tokens"]),
        global_batch_tokens=int(data["global_batch_tokens"]),
        warmup_fraction=float(data.get("warmup_fraction", 0.02)),
        bifurcation_fraction=float(data.get("bifurcation_fraction", 0.75)),
        cooldown_fraction=float(data.get("cooldown_fraction", 0.20)),
        min_lr_ratio=float(data.get("min_lr_ratio", 0.05)),
        track_b_mode=str(data.get("track_b_mode", "fork_from_track_a_wsd_plateau")),
        track_b_branch_tokens_override=None if raw_ovr is None else int(raw_ovr),
        global_batch_samples=int(data.get("global_batch_samples", 256)),
        seed=int(data.get("seed", 20261207)),
        track_a_index_relpath=str(data.get("track_a_index_relpath", TRACK_A_DEFAULT_INDEX_FILENAME)),
        track_b_index_relpath=str(data.get("track_b_index_relpath", TRACK_B_DEFAULT_INDEX_FILENAME)),
        fork_checkpoint_filename=str(data.get("fork_checkpoint_filename", WSD_FORK_CHECKPOINT_FILENAME)),
        open_ended_wsd_plateau=bool(data.get("open_ended_wsd_plateau", False)),
        warmup_tokens_override=None if raw_wu_ovr is None else int(raw_wu_ovr),
        cooldown_tokens_override=None if raw_cd_ovr is None else int(raw_cd_ovr),
    )


@dataclass(frozen=True)
class FlagshipConfig:
    """Portable, host-agnostic configuration contract for Dual-Track Pan-Modal Flagship runs."""

    run_id: str
    track: str
    model_spec: ArenaModelSpec
    bifurcation_spec: Stage3BifurcationSpec
    objective: str = "mlm_15"
    two_stage_mlm_fraction: float = 0.80
    struct_batch_ratio: float = 0.20
    micro_batch_size: int = 4
    use_sequence_packing: bool = True
    pack_max_tokens: int = 4096
    target_global_real_tokens: int | None = None
    global_batch_items: int | None = None
    open_ended_wsd_plateau: bool = False
    optimizer: str = "muon"
    peak_lr_override: float | None = None
    muon_lr: float = 0.02
    weight_decay: float = 0.01
    engram_weight_decay: float = -1.0
    cooldown_schedule: str = "cosine"
    precision: str = "bf16"
    eval_every_steps: int = 1000
    eval_arm_id: str = "M2000"
    eval_batch_size: int = 32
    homolog_mode: str = "auto"
    max_per_family_per_epoch: int = 64
    dark_keep_fraction: float = 0.35
    length_bucket_window: int = 64
    checkpoint_every_steps: int = 1000
    checkpoint_interval_sec: float = 2100.0
    heartbeat_interval_sec: float = 30.0
    milestone_checkpoint_every_tokens: int = 0
    max_retained_milestone_checkpoints: int = 8
    milestone_async_eval_cmd: str = ""
    online_slope_min_tokens: int = 0
    online_slope_threshold: float | None = None
    online_slope_patience: int = 2
    online_slope_window: int = 6
    max_sampler_steps_per_epoch: int | None = None
    epoch_plan: Mapping[str, Any] | None = None
    seed: int = 20261207
    extra_tags: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.run_id or not str(self.run_id).strip():
            raise ValueError("run_id must be non-empty")
        assert_no_forbidden_infra_strings(self.run_id, label="run_id")
        if self.track not in (TRACK_A_ID, TRACK_B_ID):
            raise ValueError(f"track must be {TRACK_A_ID!r} or {TRACK_B_ID!r}, got {self.track!r}")
        if self.objective not in ARENA_OBJECTIVES:
            raise ValueError(f"Unsupported objective {self.objective!r}; expected {ARENA_OBJECTIVES}")
        if not (0.10 <= float(self.two_stage_mlm_fraction) <= 0.95):
            raise ValueError("two_stage_mlm_fraction must lie in [0.10, 0.95]")
        if not (0.0 <= float(self.struct_batch_ratio) <= 1.0):
            raise ValueError(f"struct_batch_ratio must lie in [0.0, 1.0], got {self.struct_batch_ratio}")
        if int(self.micro_batch_size) < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {self.micro_batch_size}")
        if int(self.pack_max_tokens) < 64:
            raise ValueError(f"pack_max_tokens must be >= 64, got {self.pack_max_tokens}")
        if self.target_global_real_tokens is not None and int(self.target_global_real_tokens) <= 0:
            raise ValueError(
                f"target_global_real_tokens must be > 0 when specified, got {self.target_global_real_tokens}"
            )
        if self.global_batch_items is not None:
            if not bool(self.use_sequence_packing):
                raise ValueError("global_batch_items is defined for packed training only")
            if int(self.global_batch_items) < 1:
                raise ValueError(f"global_batch_items must be >= 1 when specified, got {self.global_batch_items}")
        eff_open = bool(self.open_ended_wsd_plateau) or bool(self.bifurcation_spec.open_ended_wsd_plateau)
        if bool(self.open_ended_wsd_plateau) != eff_open:
            object.__setattr__(self, "open_ended_wsd_plateau", eff_open)
        if bool(self.bifurcation_spec.open_ended_wsd_plateau) != eff_open:
            object.__setattr__(
                self,
                "bifurcation_spec",
                dc_replace(self.bifurcation_spec, open_ended_wsd_plateau=eff_open),
            )
        if self.optimizer not in ("muon", "adamw"):
            raise ValueError(f"optimizer must be 'muon' or 'adamw', got {self.optimizer!r}")
        if self.peak_lr_override is not None and float(self.peak_lr_override) <= 0.0:
            raise ValueError("peak_lr_override must be > 0 when specified")
        if self.cooldown_schedule not in ("cosine", "linear"):
            raise ValueError(f"cooldown_schedule must be 'cosine' or 'linear', got {self.cooldown_schedule!r}")
        if self.precision not in ("bf16", "fp32"):
            raise ValueError(f"precision must be 'bf16' or 'fp32', got {self.precision!r}")
        if int(self.eval_every_steps) < 1:
            raise ValueError(f"eval_every_steps must be >= 1, got {self.eval_every_steps}")
        if int(self.eval_batch_size) < 1:
            raise ValueError(f"eval_batch_size must be >= 1, got {self.eval_batch_size}")
        if self.homolog_mode not in ("auto", "within_batch", "bundle", "none"):
            raise ValueError(f"Unsupported homolog_mode {self.homolog_mode!r}")
        if int(self.checkpoint_every_steps) < 0:
            raise ValueError(f"checkpoint_every_steps must be >= 0 (0: time trigger only), got {self.checkpoint_every_steps}")
        if float(self.checkpoint_interval_sec) <= 0.0:
            raise ValueError(f"checkpoint_interval_sec must be > 0, got {self.checkpoint_interval_sec}")
        if float(self.heartbeat_interval_sec) <= 0.0:
            raise ValueError(f"heartbeat_interval_sec must be > 0, got {self.heartbeat_interval_sec}")
        if int(self.milestone_checkpoint_every_tokens) < 0:
            raise ValueError(
                f"milestone_checkpoint_every_tokens must be >= 0, got {self.milestone_checkpoint_every_tokens}"
            )
        if int(self.max_retained_milestone_checkpoints) < 0:
            raise ValueError(
                f"max_retained_milestone_checkpoints must be >= 0, got {self.max_retained_milestone_checkpoints}"
            )
        if int(self.online_slope_min_tokens) < 0:
            raise ValueError(f"online_slope_min_tokens must be >= 0, got {self.online_slope_min_tokens}")
        if int(self.online_slope_patience) < 1:
            raise ValueError(f"online_slope_patience must be >= 1, got {self.online_slope_patience}")
        if int(self.online_slope_window) < 3:
            raise ValueError(f"online_slope_window must be >= 3 evaluations, got {self.online_slope_window}")
        if (
            self.track == TRACK_A_ID
            and bool(self.open_ended_wsd_plateau)
            and self.bifurcation_spec.cooldown_tokens_override is not None
        ):
            raise ValueError(
                "An open-ended Track A plateau derives its cooldown at the trigger (cooldown_fraction of the whole "
                "run); drop cooldown_tokens_override"
            )
        validate_milestone_async_eval_cmd(self.milestone_async_eval_cmd)
        if self.max_sampler_steps_per_epoch is not None and int(self.max_sampler_steps_per_epoch) < 1:
            raise ValueError(
                f"max_sampler_steps_per_epoch must be >= 1 when specified, got {self.max_sampler_steps_per_epoch}"
            )
        if self.epoch_plan is not None:
            # The launch spec's `epoch_plan` object: which shards an epoch stages (`epoch_shard_plan`) and what the
            # budgeted sampler draws from them; an epoch then ends with the milestone checkpoint and a clean exit
            plan_keys = set(self.epoch_plan)
            if not EPOCH_PLAN_REQUIRED_KEYS <= plan_keys <= EPOCH_PLAN_REQUIRED_KEYS | {"source_tag_components"}:
                raise ValueError(
                    f"epoch_plan needs {sorted(EPOCH_PLAN_REQUIRED_KEYS)} and optionally source_tag_components, "
                    f"got {sorted(plan_keys)}"
                )
            if self.track != TRACK_A_ID:
                raise ValueError("epoch_plan is defined for Track A only")
            if self.global_batch_items is None:
                raise ValueError("epoch_plan needs global_batch_items: the staged shards must not set the batch")
            if int(self.milestone_checkpoint_every_tokens) != 0 or self.max_sampler_steps_per_epoch is not None:
                raise ValueError(
                    "with epoch_plan the epoch is the milestone and its length follows from the budgets; drop "
                    "milestone_checkpoint_every_tokens and max_sampler_steps_per_epoch"
                )
            object.__setattr__(self, "epoch_plan", json.loads(json.dumps(self.epoch_plan)))
        if float(self.engram_weight_decay) < 0.0:
            object.__setattr__(self, "engram_weight_decay", 0.0)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": FLAGSHIP_CONFIG_SCHEMA,
            "run_id": self.run_id,
            "track": self.track,
            "model_spec": self.model_spec.to_dict(),
            "bifurcation_spec": _serialize_bifurcation_spec(self.bifurcation_spec),
            "objective": self.objective,
            "two_stage_mlm_fraction": float(self.two_stage_mlm_fraction),
            "struct_batch_ratio": float(self.struct_batch_ratio),
            "micro_batch_size": int(self.micro_batch_size),
            "use_sequence_packing": bool(self.use_sequence_packing),
            "pack_max_tokens": int(self.pack_max_tokens),
            "target_global_real_tokens": (
                None if self.target_global_real_tokens is None else int(self.target_global_real_tokens)
            ),
            "open_ended_wsd_plateau": bool(self.open_ended_wsd_plateau),
            "optimizer": self.optimizer,
            "peak_lr_override": None if self.peak_lr_override is None else float(self.peak_lr_override),
            "muon_lr": float(self.muon_lr),
            "weight_decay": float(self.weight_decay),
            "engram_weight_decay": float(self.engram_weight_decay),
            "cooldown_schedule": self.cooldown_schedule,
            "precision": self.precision,
            "eval_every_steps": int(self.eval_every_steps),
            "eval_arm_id": self.eval_arm_id,
            "eval_batch_size": int(self.eval_batch_size),
            "homolog_mode": self.homolog_mode,
            "max_per_family_per_epoch": int(self.max_per_family_per_epoch),
            "dark_keep_fraction": float(self.dark_keep_fraction),
            "length_bucket_window": int(self.length_bucket_window),
            "checkpoint_every_steps": int(self.checkpoint_every_steps),
            "checkpoint_interval_sec": float(self.checkpoint_interval_sec),
            "heartbeat_interval_sec": float(self.heartbeat_interval_sec),
            "max_retained_milestone_checkpoints": int(self.max_retained_milestone_checkpoints),
            "milestone_async_eval_cmd": str(self.milestone_async_eval_cmd),
            "online_slope_min_tokens": int(self.online_slope_min_tokens),
            "online_slope_threshold": (
                None if self.online_slope_threshold is None else float(self.online_slope_threshold)
            ),
            "online_slope_patience": int(self.online_slope_patience),
            "online_slope_window": int(self.online_slope_window),
            "seed": int(self.seed),
            "extra_tags": dict(self.extra_tags),
        }
        if int(self.milestone_checkpoint_every_tokens) > 0:
            payload["milestone_checkpoint_every_tokens"] = int(self.milestone_checkpoint_every_tokens)
        if self.max_sampler_steps_per_epoch is not None:
            payload["max_sampler_steps_per_epoch"] = int(self.max_sampler_steps_per_epoch)
        if self.global_batch_items is not None:
            payload["global_batch_items"] = int(self.global_batch_items)
        if self.epoch_plan is not None:
            payload["epoch_plan"] = dict(self.epoch_plan)
        assert_no_forbidden_infra_strings(payload, label="FlagshipConfig")
        return payload

    def digest_payload(self) -> dict[str, Any]:
        """What `config_sha256` identifies this run by: `to_dict()` without `OPERATIONAL_CONFIG_FIELDS`."""
        return {k: v for k, v in self.to_dict().items() if k not in OPERATIONAL_CONFIG_FIELDS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FlagshipConfig:
        mspec = ArenaModelSpec.from_dict(data["model_spec"])
        bspec = _deserialize_bifurcation_spec(data["bifurcation_spec"])
        raw_plr = data.get("peak_lr_override")
        raw_max_sep = data.get("max_sampler_steps_per_epoch")
        raw_tgt_toks = data.get("target_global_real_tokens")
        raw_items = data.get("global_batch_items")
        raw_slope_thr = data.get("online_slope_threshold")
        return cls(
            run_id=str(data["run_id"]),
            track=str(data["track"]),
            model_spec=mspec,
            bifurcation_spec=bspec,
            objective=str(data.get("objective", "mlm_15")),
            two_stage_mlm_fraction=float(data.get("two_stage_mlm_fraction", 0.80)),
            struct_batch_ratio=float(data.get("struct_batch_ratio", 0.20)),
            micro_batch_size=int(data.get("micro_batch_size", 4)),
            use_sequence_packing=bool(data.get("use_sequence_packing", True)),
            pack_max_tokens=int(data.get("pack_max_tokens", 4096)),
            target_global_real_tokens=None if raw_tgt_toks is None else int(raw_tgt_toks),
            global_batch_items=None if raw_items is None else int(raw_items),
            open_ended_wsd_plateau=bool(data.get("open_ended_wsd_plateau", bspec.open_ended_wsd_plateau)),
            optimizer=str(data.get("optimizer", "muon")),
            peak_lr_override=None if raw_plr is None else float(raw_plr),
            muon_lr=float(data.get("muon_lr", 0.02)),
            weight_decay=float(data.get("weight_decay", 0.01)),
            engram_weight_decay=float(data.get("engram_weight_decay", -1.0)),
            cooldown_schedule=str(data.get("cooldown_schedule", "cosine")),
            precision=str(data.get("precision", "bf16")),
            eval_every_steps=int(data.get("eval_every_steps", 1000)),
            eval_arm_id=str(data.get("eval_arm_id", "M2000")),
            eval_batch_size=int(data.get("eval_batch_size", 32)),
            homolog_mode=str(data.get("homolog_mode", "auto")),
            max_per_family_per_epoch=int(data.get("max_per_family_per_epoch", 64)),
            dark_keep_fraction=float(data.get("dark_keep_fraction", 0.35)),
            length_bucket_window=int(data.get("length_bucket_window", 64)),
            checkpoint_every_steps=int(data.get("checkpoint_every_steps", 1000)),
            checkpoint_interval_sec=float(data.get("checkpoint_interval_sec", 2100.0)),
            heartbeat_interval_sec=float(data.get("heartbeat_interval_sec", 30.0)),
            milestone_checkpoint_every_tokens=int(data.get("milestone_checkpoint_every_tokens", 0)),
            max_retained_milestone_checkpoints=int(data.get("max_retained_milestone_checkpoints", 8)),
            milestone_async_eval_cmd=str(data.get("milestone_async_eval_cmd", "")),
            online_slope_min_tokens=int(data.get("online_slope_min_tokens", 0)),
            online_slope_threshold=None if raw_slope_thr is None else float(raw_slope_thr),
            online_slope_patience=int(data.get("online_slope_patience", 2)),
            online_slope_window=int(data.get("online_slope_window", 6)),
            max_sampler_steps_per_epoch=None if raw_max_sep is None else int(raw_max_sep),
            epoch_plan=data.get("epoch_plan"),
            seed=int(data.get("seed", 20261207)),
            extra_tags=dict(data.get("extra_tags") or {}),
        )


@dataclass(frozen=True)
class FlagshipPaths:
    """Resolved output, checkpoint, fork, milestone archive, and heartbeat artifact paths for a flagship run."""

    output_root: Path
    summary_path: Path
    run_receipt_path: Path
    checkpoints_root: Path
    fork_checkpoint_path: Path
    fork_manifest_path: Path
    track_checkpoint_dir: Path
    latest_checkpoint_path: Path
    milestones_dir: Path
    live_heartbeat_path: Path
    step_log_dir: Path


def resolve_flagship_paths(
    output_dir: Path | str,
    *,
    track: str,
    run_id: str,
    fork_checkpoint_filename: str = WSD_FORK_CHECKPOINT_FILENAME,
) -> FlagshipPaths:
    """Resolve canonical non-colliding Track A / Track B paths inside `output_dir`."""
    out_root = Path(output_dir)
    summary_name = TRACK_A_SUMMARY_FILENAME if track == TRACK_A_ID else TRACK_B_SUMMARY_FILENAME
    ckpt_root = out_root / "checkpoints"
    track_ckpt_dir = ckpt_root / track
    return FlagshipPaths(
        output_root=out_root,
        summary_path=out_root / summary_name,
        run_receipt_path=out_root / "runs" / f"{run_id}.json",
        checkpoints_root=ckpt_root,
        fork_checkpoint_path=ckpt_root / fork_checkpoint_filename,
        fork_manifest_path=ckpt_root / WSD_FORK_MANIFEST_FILENAME,
        track_checkpoint_dir=track_ckpt_dir,
        latest_checkpoint_path=track_ckpt_dir / FLAGSHIP_LATEST_CHECKPOINT_FILENAME,
        milestones_dir=out_root / "milestones",
        live_heartbeat_path=out_root / "live" / f"{run_id}.live.json",
        step_log_dir=out_root / "step_logs",
    )


def _resolve_fork_checkpoint_candidate(
    explicit_fork_path: Path | str | None,
    default_fork_path: Path,
    fork_filename: str,
) -> Path:
    if explicit_fork_path is None:
        return default_fork_path
    p = Path(explicit_fork_path)
    if p.is_dir():
        for cand in (p / "checkpoints" / fork_filename, p / fork_filename):
            if cand.is_file():
                return cand
        return p / "checkpoints" / fork_filename
    return p


def is_flagship_completed(
    summary_path: Path,
    *,
    expected_schema: str,
    expected_config_sha256: str | None = None,
    required_fork_checkpoint: Path | None = None,
) -> bool:
    """Return True iff `summary_path` (+ `.sha256`) is complete and any required fork checkpoint exists."""
    if not _is_verified_file_with_sha256(summary_path):
        return False
    try:
        doc = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(doc, dict):
        return False
    if expected_config_sha256 is not None:
        rec_sha = extract_recorded_config_sha256(doc)
        if rec_sha is not None and rec_sha != expected_config_sha256:
            raise RuntimeError(
                f"Flagship summary config_sha256 collision at {summary_path}: "
                f"recorded={rec_sha} != current={expected_config_sha256}"
            )
    if doc.get("schema") != expected_schema or doc.get("status") != "complete":
        return False
    if required_fork_checkpoint is not None and not _is_verified_file_with_sha256(required_fork_checkpoint):
        return False
    return True


def evaluate_flagship_realized_token_lr_multiplier(
    plan: Stage3BifurcationPlan,
    *,
    track: str,
    realized_tokens_seen: int,
    branch_realized_tokens_seen: int | None = None,
    cooldown_start_realized_tokens: int | None = None,
    fork_sealed: bool = True,
    cooldown_schedule: str = "cosine",
) -> tuple[float, bool]:
    """Compute `(lr_multiplier, in_cooldown)` strictly from cross-rank summed `realized_tokens_seen`."""
    tok = max(0, int(realized_tokens_seen))
    if track == TRACK_A_ID:
        if (
            cooldown_start_realized_tokens is None
            and int(plan.warmup_tokens) > 0
            and tok < int(plan.warmup_tokens)
        ):
            return max(0.0, float(tok) / float(plan.warmup_tokens)), False
        if bool(plan.spec.open_ended_wsd_plateau):
            if cooldown_start_realized_tokens is None:
                return 1.0, False
            return compute_wsd_token_lr_multiplier(
                tok,
                total_tokens=plan.total_tokens,
                warmup_tokens=plan.warmup_tokens,
                cooldown_tokens=open_ended_cooldown_tokens(cooldown_start_realized_tokens, plan.spec.cooldown_fraction),
                min_lr_ratio=plan.spec.min_lr_ratio,
                open_ended_wsd_plateau=True,
                cooldown_start_realized_tokens=cooldown_start_realized_tokens,
                cooldown_schedule=cooldown_schedule,
            )
        if not bool(fork_sealed):
            return 1.0, False
        return plan.lr_multiplier_track_a_tokens(
            tok,
            cooldown_start_realized_tokens=cooldown_start_realized_tokens,
            cooldown_schedule=cooldown_schedule,
        )

    eff_branch_toks = max(
        0,
        int(tok if branch_realized_tokens_seen is None else branch_realized_tokens_seen),
    )
    return plan.lr_multiplier_track_b_tokens(
        eff_branch_toks,
        cooldown_schedule=cooldown_schedule,
    )


def resolve_flagship_batch_geometry(
    global_batch_samples: int,
    micro_batch_size: int,
    world_size: int,
) -> tuple[int, int, int]:
    """Return `(eff_global_batch_samples, per_rank_micro_batch, grad_accum_steps)` across `1..128` DDP ranks."""
    ws = max(1, int(world_size))
    req_global = max(ws, int(global_batch_samples))
    per_rank_total = max(1, (req_global + ws - 1) // ws)
    eff_global = per_rank_total * ws
    per_rank_micro = max(1, min(int(micro_batch_size), per_rank_total))
    while per_rank_micro > 1 and (per_rank_total % per_rank_micro) != 0:
        per_rank_micro -= 1
    grad_accum = per_rank_total // per_rank_micro
    return eff_global, per_rank_micro, grad_accum


def _retrieve_shard_neighborhood_homologs(
    dataset: IndexedPanModalDataset,
    item_id: int,
    family_id_u32: int,
    query_seq: np.ndarray,
    *,
    max_needed: int,
    window_radius: int = 64,
) -> list[np.ndarray]:
    """O(1) zero-copy local-shard memmap lookup for same-superfamily homologs (`< 99%` identity)."""
    if family_id_u32 <= 0 or max_needed <= 0:
        return []
    found: list[np.ndarray] = []
    iid = int(item_id)
    if iid >= 0:
        loc = dataset.index.locate_sequence_sample(iid)
        sh = dataset.seq_shards[loc.shard_index]
        raw_i = loc.raw_local_index
        lo = max(0, raw_i - int(window_radius))
        hi = min(sh.n_sequences, raw_i + int(window_radius) + 1)
        fids_win = np.asarray(sh.family_ids[lo:hi], dtype=np.uint32)
        matches = np.flatnonzero(fids_win == np.uint32(family_id_u32))
        for off in matches.tolist():
            cand_raw = lo + int(off)
            if cand_raw == raw_i:
                continue
            s0 = int(sh.offsets[cand_raw])
            s1 = int(sh.offsets[cand_raw + 1])
            cand_tok = np.asarray(sh.tokens[s0:s1], dtype=np.int64)
            if not is_near_identical_homolog_tokens(query_seq, cand_tok, min_len_ratio=0.98, max_identity=0.99):
                found.append(cand_tok)
                if len(found) >= max_needed * 2:
                    break
    else:
        idx_3d = dataset.decode_3d_item_id(iid)
        loc3 = dataset.index.locate_struct3d_sample(idx_3d)
        sh3 = dataset.struct3d_shards[loc3.shard_index]
        raw_i = loc3.raw_local_index
        lo = max(0, raw_i - int(window_radius))
        hi = min(sh3.n_chains, raw_i + int(window_radius) + 1)
        fids_win = np.asarray(sh3.family_ids[lo:hi], dtype=np.uint32)
        matches = np.flatnonzero(fids_win == np.uint32(family_id_u32))
        for off in matches.tolist():
            cand_raw = lo + int(off)
            if cand_raw == raw_i:
                continue
            s0 = int(sh3.offsets[cand_raw])
            s1 = int(sh3.offsets[cand_raw + 1])
            cand_tok = np.asarray(sh3.tokens[s0:s1], dtype=np.int64)
            if not is_near_identical_homolog_tokens(query_seq, cand_tok, min_len_ratio=0.98, max_identity=0.99):
                found.append(cand_tok)
                if len(found) >= max_needed * 2:
                    break
    return found


def retrieve_megacorpus_step_homologs(
    dataset: IndexedPanModalDataset,
    item_ids: Sequence[int],
    targets_aa: torch.Tensor,
    valid_mask: torch.Tensor,
    family_ids: torch.Tensor,
    *,
    doc_spans: Sequence[tuple[int, int, int]] | None = None,
    max_seq_len: int = 1024,
    max_homologs: int,
    homolog_mode: str,
    bundle_u32_homolog_bank: FamilyHomologBank | None,
    global_step: int,
    acc_i: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Stateless, Spot-resume-deterministic superfamily homolog retrieval for an unpacked or packed micro-batch."""
    if homolog_mode == "none":
        return None, None
    k_use = int(max_homologs)
    if k_use <= 0:
        return None, None

    tok_np = targets_aa.detach().cpu().numpy().astype(np.int64)
    fam_np = family_ids.detach().cpu().numpy().astype(np.int64)
    if doc_spans is not None:
        n_units = len(doc_spans)
        if n_units <= 0:
            return None, None
        row_seqs = [tok_np[int(b_r), int(s0) : int(s1)] for (b_r, s0, s1) in doc_spans]
        max_doc_l = max((int(s1 - s0) for (_, s0, s1) in doc_spans), default=1)
        eff_padded_len = min(max(1, int(max_seq_len)), max(8, ((max_doc_l + 7) // 8) * 8))
    else:
        n_units, eff_padded_len = targets_aa.shape
        val_np = valid_mask.detach().cpu().numpy().astype(np.bool_)
        row_seqs = [tok_np[i, : int(val_np[i].sum())] for i in range(n_units)]

    hom_buf = np.full((n_units, k_use, eff_padded_len), PAD_AA_ID, dtype=np.int64)
    hom_val = np.zeros((n_units, k_use), dtype=np.bool_)
    any_valid = False

    bundle_ids_t: torch.Tensor | None = None
    bundle_val_t: torch.Tensor | None = None
    if homolog_mode in ("auto", "bundle") and bundle_u32_homolog_bank is not None:
        gks = [str(int(f)) if int(f) > 0 else "" for f in fam_np.tolist()]
        canon_ids = [abs(int(iid)) + int(global_step) * 17 + int(acc_i) for iid in item_ids]
        bundle_ids_t, bundle_val_t = bundle_u32_homolog_bank.retrieve_batch(
            gks,
            padded_len=eff_padded_len,
            device=torch.device("cpu"),
            exclude_sequences=row_seqs,
            canonical_item_ids=canon_ids,
            k_homologs=k_use,
            seed=int(seed) + int(global_step),
        )

    b_ids_np = bundle_ids_t.numpy() if bundle_ids_t is not None else None
    b_val_np = bundle_val_t.numpy() if bundle_val_t is not None else None

    for r_i in range(n_units):
        fid = int(fam_np[r_i])
        if fid <= 0:
            continue
        q_seq = row_seqs[r_i]
        cands: list[np.ndarray] = []

        if homolog_mode in ("auto", "within_batch"):
            for r_j in range(n_units):
                if r_j == r_i or int(fam_np[r_j]) != fid:
                    continue
                if not is_near_identical_homolog_tokens(
                    q_seq, row_seqs[r_j], min_len_ratio=0.98, max_identity=0.99
                ):
                    cands.append(row_seqs[r_j])

            if len(cands) < k_use:
                extra = _retrieve_shard_neighborhood_homologs(
                    dataset,
                    int(item_ids[r_i]),
                    fid,
                    q_seq,
                    max_needed=k_use - len(cands),
                )
                cands.extend(extra)

        if cands:
            rng = np.random.Generator(
                np.random.PCG64([int(seed), int(global_step), int(acc_i), abs(int(item_ids[r_i])), 0x9E3779B9])
            )
            if len(cands) > k_use:
                order = rng.choice(len(cands), size=k_use, replace=False).tolist()
                chosen = [cands[idx] for idx in order]
            else:
                chosen = cands
            for slot_j, arr in enumerate(chosen):
                take = min(eff_padded_len, int(arr.shape[0]))
                if take > 0:
                    hom_buf[r_i, slot_j, :take] = arr[:take]
                    hom_val[r_i, slot_j] = True
                    any_valid = True

        # Top up remaining empty slots from NaturalBundle homolog bank if available
        if b_ids_np is not None and b_val_np is not None:
            filled = int(hom_val[r_i].sum())
            if filled < k_use:
                for b_slot in range(int(b_val_np.shape[1])):
                    if not bool(b_val_np[r_i, b_slot]):
                        continue
                    hom_buf[r_i, filled, :] = b_ids_np[r_i, b_slot, :]
                    hom_val[r_i, filled] = True
                    any_valid = True
                    filled += 1
                    if filled >= k_use:
                        break

    if not any_valid:
        return None, None
    return (
        torch.from_numpy(hom_buf).to(device=device, dtype=torch.long),
        torch.from_numpy(hom_val).to(device=device, dtype=torch.bool),
    )


def build_flagship_step_sampler(
    dataset: IndexedPanModalDataset,
    config: FlagshipConfig,
    *,
    global_batch_size: int,
    num_replicas: int,
    rank: int,
    seed: int,
    steps_per_epoch: int | None = None,
) -> StratifiedPanModalMegacorpusSampler:
    """Build the batch sampler a flagship run draws its steps from: the single source of its data order.

    `execute_flagship_run` trains on exactly this sampler, so anything that has to reproduce a step's item ids --
    the structure-to-sequence mix and the per-family and per-source-cluster caps included -- builds it here from the
    run's recorded `seed` (`sampler_seed` in the step-log header, `active_rng_seed` in the checkpoint), its batch
    geometry (`global_batch_size`, `num_replicas`, `rank`) and `config.epoch_plan`, instead of re-deriving it.
    Position the returned sampler with `set_epoch` before iterating. `steps_per_epoch` sizes an epoch of the
    unbudgeted sampler and has no meaning under an epoch plan, whose token budgets size the epoch themselves.
    """
    geometry: dict[str, Any] = {
        "global_batch_size": global_batch_size,
        "max_seq_len": config.model_spec.max_seq_len,
        "p_3d_batch_ratio": config.struct_batch_ratio,
        "num_replicas": num_replicas,
        "rank": rank,
        "length_bucket_window": config.length_bucket_window,
        "balance_packed_step_tokens": bool(config.use_sequence_packing),
        "seed": seed,
    }
    if config.epoch_plan is not None:
        if steps_per_epoch is not None:
            raise ValueError("steps_per_epoch does not apply under an epoch plan: its token budgets size the epoch")
        return BudgetedEpochPanModalSampler(
            dataset,  # type: ignore[arg-type]
            sequence_token_budgets=config.epoch_plan["sequence_token_budgets"],
            max_per_family_per_epoch=int(config.epoch_plan["max_per_family"]),
            max_per_source_cluster_per_epoch=int(config.epoch_plan["max_per_source_cluster"]),
            **geometry,
        )
    return StratifiedPanModalMegacorpusSampler(
        dataset,  # type: ignore[arg-type]
        steps_per_epoch=steps_per_epoch,
        max_per_family_per_epoch=config.max_per_family_per_epoch,
        dark_keep_fraction=config.dark_keep_fraction,
        **geometry,
    )


def _open_positioned_sampler_iterator(
    sampler: StratifiedPanModalMegacorpusSampler,
    *,
    base_sampler_epoch: int,
    completed_branch_steps: int,
) -> tuple[int, Iterator[list[int]]]:
    """Position `sampler` deterministically at `completed_branch_steps` with zero duplicate batches."""
    sampler.set_epoch(int(base_sampler_epoch))
    steps_per_ep = max(1, len(sampler))
    cur_ep = int(base_sampler_epoch) + (int(completed_branch_steps) // steps_per_ep)
    skip_in_ep = int(completed_branch_steps) % steps_per_ep
    sampler.set_epoch(cur_ep)
    it = iter(sampler)
    for _ in range(skip_in_ep):
        next(it)
    return cur_ep, it


def read_checkpoint_epoch(checkpoint_path: Path | str) -> int:
    """Sampler epoch a flagship checkpoint resumes in, read without loading its tensors (they stay memory-mapped)."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False, mmap=True)
    return int(ckpt["data_stream_cursor"]["epoch"])


def execute_flagship_run(
    config: FlagshipConfig,
    *,
    output_dir: Path | str,
    megacorpus_root: Path | str,
    index_dir: Path | str | None = None,
    natural_bundle_dir: Path | str | None = None,
    fork_checkpoint_path: Path | str | None = None,
    init_from_steady_checkpoint: Path | str | None = None,
    allow_steady_init_into_cooldown: bool = False,
    ctx: DistributedContext | None = None,
    keep_latest_checkpoint: bool = True,
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    """Execute Dual-Track Pan-Modal Flagship training across 1..128 DDP GPUs (or CPU)."""
    t_invoc_start = time.perf_counter()
    if ctx is None:
        ctx = setup_distributed()

    paths = resolve_flagship_paths(
        output_dir,
        track=config.track,
        run_id=config.run_id,
        fork_checkpoint_filename=config.bifurcation_spec.fork_checkpoint_filename,
    )
    if ctx.rank == 0:
        for d_p in (
            paths.output_root,
            paths.run_receipt_path.parent,
            paths.checkpoints_root,
            paths.track_checkpoint_dir,
            paths.milestones_dir,
            paths.live_heartbeat_path.parent,
            paths.step_log_dir,
        ):
            d_p.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    expected_summary_schema = (
        FLAGSHIP_TRACK_A_SUMMARY_SCHEMA if config.track == TRACK_A_ID else FLAGSHIP_TRACK_B_SUMMARY_SCHEMA
    )
    prov = collect_runtime_provenance(config.digest_payload())
    ckpt_integrity_targets = [paths.latest_checkpoint_path]
    if config.track == TRACK_A_ID:
        ckpt_integrity_targets.append(paths.fork_checkpoint_path)

    verify_run_id_config_integrity(
        run_id=config.run_id,
        expected_config_sha256=prov["config_sha256"],
        receipt_paths=[paths.summary_path, paths.run_receipt_path],
        checkpoint_paths=ckpt_integrity_targets,
    )

    req_fork_for_done = paths.fork_checkpoint_path if config.track == TRACK_A_ID else None
    if is_flagship_completed(
        paths.summary_path,
        expected_schema=expected_summary_schema,
        expected_config_sha256=prov["config_sha256"],
        required_fork_checkpoint=req_fork_for_done,
    ):
        return json.loads(paths.summary_path.read_text(encoding="utf-8"))

    # Resolve dual-track corpus indices and build WSD bifurcation plan
    mega_root = Path(megacorpus_root).resolve()
    idx_root = Path(index_dir).resolve() if index_dir is not None else mega_root
    ta_idx_path = idx_root / config.bifurcation_spec.track_a_index_relpath
    tb_idx_path = idx_root / config.bifurcation_spec.track_b_index_relpath

    track_a_index: DualTrackCorpusIndex | None = (
        DualTrackCorpusIndex.load(ta_idx_path, megacorpus_root=mega_root) if ta_idx_path.is_file() else None
    )
    track_b_index: DualTrackCorpusIndex | None = (
        DualTrackCorpusIndex.load(tb_idx_path, megacorpus_root=mega_root) if tb_idx_path.is_file() else None
    )

    if config.track == TRACK_A_ID:
        if track_a_index is None:
            raise FileNotFoundError(f"Missing Track A zero-leakage index at {ta_idx_path}")
        active_index = track_a_index
        active_index_relpath = config.bifurcation_spec.track_a_index_relpath
    else:
        if track_b_index is None:
            raise FileNotFoundError(f"Missing Track B open-comparable index at {tb_idx_path}")
        active_index = track_b_index
        active_index_relpath = config.bifurcation_spec.track_b_index_relpath

    # With an epoch plan the run trains on the shards staged for the epoch of its data cursor and on nothing else
    epoch_shards: dict[str, Any] | None = None
    if config.epoch_plan is not None:
        if init_from_steady_checkpoint is not None:
            raise ValueError("epoch_plan does not combine with init_from_steady_checkpoint")
        epoch_shards = plan_epoch_shards(
            active_index.payload,
            active_index.index_sha256,
            config.bifurcation_spec.seed,
            read_checkpoint_epoch(paths.latest_checkpoint_path) if paths.latest_checkpoint_path.is_file() else 0,
            config.epoch_plan,
        )
        dataset = IndexedPanModalDataset(
            active_index.select_shards(epoch_shards["seq_shards"], epoch_shards["struct3d_shards"])
        )
    else:
        dataset = IndexedPanModalDataset(active_index)
    active_corpus_tokens = max(1, dataset.total_seq_tokens + dataset.total_3d_residues)

    if config.target_global_real_tokens is not None or bool(config.use_sequence_packing):
        eff_target_real_tokens = int(
            config.target_global_real_tokens
            if config.target_global_real_tokens is not None
            else config.bifurcation_spec.global_batch_tokens
        )
        if config.global_batch_items is not None:
            # An explicit item count fixes the data order whatever the world size, which must stripe it evenly;
            # the token target then only sets the learning-rate scale and the nominal step count
            validate_flagship_launch_batch_divisibility(
                ctx.world_size,
                int(config.global_batch_items),
                micro_batch_size=int(config.micro_batch_size),
                packed=bool(config.use_sequence_packing),
            )
            eff_global_samples = int(config.global_batch_items)
        else:
            eff_global_samples = resolve_real_token_global_batch_size(
                dataset,
                target_global_real_tokens=eff_target_real_tokens,
                p_3d_batch_ratio=config.struct_batch_ratio,
                num_replicas=ctx.world_size,
                max_seq_len=config.model_spec.max_seq_len,
            )
        per_rank_micro = max(1, int(config.micro_batch_size))
        if bool(config.use_sequence_packing):
            packed_rows_per_micro = max(
                1,
                (int(config.micro_batch_size) * int(config.model_spec.max_seq_len))
                // max(1, int(config.pack_max_tokens)),
            )
            per_rank_target_toks = float(eff_target_real_tokens) / float(max(1, ctx.world_size))
            grad_accum = max(
                1,
                int(math.ceil(per_rank_target_toks / float(packed_rows_per_micro * int(config.pack_max_tokens)))),
            )
        else:
            eff_global_samples, per_rank_micro, grad_accum = resolve_flagship_batch_geometry(
                eff_global_samples,
                config.micro_batch_size,
                ctx.world_size,
            )
            packed_rows_per_micro = 0
    else:
        eff_target_real_tokens = int(config.bifurcation_spec.global_batch_tokens)
        eff_global_samples, per_rank_micro, grad_accum = resolve_flagship_batch_geometry(
            config.bifurcation_spec.global_batch_samples,
            config.micro_batch_size,
            ctx.world_size,
        )
        packed_rows_per_micro = 0

    eff_open_ended = bool(config.open_ended_wsd_plateau or config.bifurcation_spec.open_ended_wsd_plateau)
    plan_spec = Stage3BifurcationSpec(
        total_tokens=config.bifurcation_spec.total_tokens,
        global_batch_tokens=eff_target_real_tokens,
        warmup_fraction=config.bifurcation_spec.warmup_fraction,
        bifurcation_fraction=config.bifurcation_spec.bifurcation_fraction,
        cooldown_fraction=config.bifurcation_spec.cooldown_fraction,
        min_lr_ratio=config.bifurcation_spec.min_lr_ratio,
        track_b_mode=config.bifurcation_spec.track_b_mode,
        track_b_branch_tokens_override=config.bifurcation_spec.track_b_branch_tokens_override,
        global_batch_samples=eff_global_samples,
        seed=config.bifurcation_spec.seed,
        track_a_index_relpath=config.bifurcation_spec.track_a_index_relpath,
        track_b_index_relpath=config.bifurcation_spec.track_b_index_relpath,
        fork_checkpoint_filename=config.bifurcation_spec.fork_checkpoint_filename,
        open_ended_wsd_plateau=eff_open_ended,
        warmup_tokens_override=config.bifurcation_spec.warmup_tokens_override,
        cooldown_tokens_override=config.bifurcation_spec.cooldown_tokens_override,
    )
    plan = build_wsd_bifurcation_plan(
        plan_spec,
        track_a_index=track_a_index,
        track_b_index=track_b_index,
    )
    if ctx.rank == 0 and config.track == TRACK_A_ID:
        write_json_with_sha256(
            paths.output_root / FLAGSHIP_WSD_PLAN_FILENAME,
            plan.to_dict(),
        )

    # Optional zero-leakage NaturalBundle for online milestone evaluation & superfamily homolog bank
    nat_bundle: NaturalBundle | None = None
    eval_homolog_bank: FamilyHomologBank | None = None
    bundle_u32_homolog_bank: FamilyHomologBank | None = None
    if natural_bundle_dir is not None:
        nat_bundle = NaturalBundle(natural_bundle_dir)
        if config.model_spec.supports_homolog_conditioning:
            nat_train_store, nat_meta = nat_bundle.load_split(f"train_{config.eval_arm_id}")
            nat_cath_h = nat_meta["cath_h"].tolist()
            eval_homolog_bank = FamilyHomologBank(
                nat_train_store,
                nat_cath_h,
                max_homologs=config.model_spec.max_homologs,
            )
            if config.homolog_mode in ("auto", "bundle"):
                u32_keys = [str(family_str_to_uint32(str(ch))) for ch in nat_cath_h]
                bundle_u32_homolog_bank = FamilyHomologBank(
                    nat_train_store,
                    u32_keys,
                    max_homologs=config.model_spec.max_homologs,
                )

    torch.manual_seed(int(config.seed) + ctx.rank)
    np.random.seed(int(config.seed) + ctx.rank)

    raw_model = PanModalArenaModel(config.model_spec).to(ctx.device)
    param_counts = count_arena_parameters(raw_model)

    lr_equiv_batch = (
        max(1, int(round(float(eff_target_real_tokens) / float(max(1, int(config.pack_max_tokens))))))
        if bool(config.use_sequence_packing)
        else eff_global_samples
    )
    peak_lr = compute_peak_lr(
        config.model_spec.base_lr,
        lr_equiv_batch,
        override=config.peak_lr_override,
    )
    optimizer, opt_summary = build_arena_optimizer(
        raw_model,
        optimizer_name=config.optimizer,
        peak_lr=peak_lr,
        muon_lr=config.muon_lr,
        weight_decay=config.weight_decay,
        engram_weight_decay=config.engram_weight_decay,
        device=ctx.device,
    )

    # Determine initial branch state, WSD fork inheritance, or rolling ckpt_latest.pt resume
    fork_source_meta: dict[str, Any] | None = None
    if config.track == TRACK_A_ID:
        branch_start_step = 0
        target_branch_steps = int(plan.total_steps)
        target_branch_tokens = int(plan.total_tokens)
        active_rng_seed = int(plan.spec.seed)
        base_sampler_epoch = 0
        forked_from_step: int | None = None
    else:
        branch_start_step = int(plan.track_b_start_step)
        target_branch_steps = int(plan.track_b_branch_steps)
        target_branch_tokens = int(plan.track_b_branch_tokens)
        active_rng_seed = int(getattr(plan, "track_b_fork_rng_seed", plan.track_b_entry_cursor.rng_seed))
        base_sampler_epoch = int(plan.track_b_entry_cursor.epoch)
        forked_from_step = (
            int(plan.bifurcation_step) if plan.spec.track_b_mode == "fork_from_track_a_wsd_plateau" else None
        )

    global_step = branch_start_step
    completed_branch_steps = 0
    sampler_branch_step_offset = 0
    realized_tokens_seen = 0
    branch_start_realized_tokens = 0
    branch_realized_tokens_seen = 0
    realized_padded_slots_seen = 0
    fork_sealed = bool(config.track != TRACK_A_ID or _is_verified_file_with_sha256(paths.fork_checkpoint_path))
    cooldown_start_realized_tokens: int | None = None
    cooldown_trigger_reason: str | None = None
    online_slope_consecutive_hits = 0
    prior_wall_sec = 0.0
    milestones: list[dict[str, Any]] = []
    max_delta_cal_observed = 0.0
    fork_manifest_record: dict[str, Any] | None = None
    steady_init_meta: dict[str, Any] | None = None
    ms_tok_interval = max(0, int(config.milestone_checkpoint_every_tokens))
    last_saved_ms_bucket = 0
    s_state: Mapping[str, Any] = {}

    resumed_from_latest = False
    if paths.latest_checkpoint_path.is_file():
        if not _is_verified_file_with_sha256(paths.latest_checkpoint_path):
            raise RuntimeError(
                f"Corrupt or unsealed rolling checkpoint {paths.latest_checkpoint_path} (.sha256 mismatch)"
            )
        # Memory-map on CPU: `load_state_dict` copies into the live GPU tensors, so mapping the checkpoint onto
        # the GPU would pin a second full model+optimizer copy (~34 GB at 1000m_iso_active) for the whole run.
        ckpt = torch.load(paths.latest_checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
        if not isinstance(ckpt, dict) or ckpt.get("schema") != FLAGSHIP_CHECKPOINT_SCHEMA:
            raise RuntimeError(f"Invalid checkpoint schema in {paths.latest_checkpoint_path}")
        if ckpt.get("track") != config.track:
            raise RuntimeError(
                f"Track mismatch in {paths.latest_checkpoint_path}: got {ckpt.get('track')!r}, expected {config.track!r}"
            )
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        saved_cursor = DataStreamCursorState.from_dict(ckpt["data_stream_cursor"])
        global_step = int(ckpt["global_step"])
        if saved_cursor.global_step != global_step or saved_cursor.active_track_id != config.track:
            raise RuntimeError(
                f"Inconsistent DataStreamCursorState in {paths.latest_checkpoint_path}: "
                f"cursor.global_step={saved_cursor.global_step} vs global_step={global_step}"
            )
        branch_start_step = int(ckpt.get("branch_start_step", branch_start_step))
        completed_branch_steps = int(ckpt["completed_branch_steps"])
        forked_from_step = saved_cursor.forked_from_track_a_step
        raw_rt = ckpt.get("realized_tokens_seen")
        realized_tokens_seen = (
            int(raw_rt)
            if raw_rt is not None
            else int(
                saved_cursor.consumed_tokens
                if saved_cursor.realized_tokens_seen is None
                else saved_cursor.realized_tokens_seen
            )
        )
        prior_wall_sec = float(ckpt.get("prior_wall_sec", 0.0))
        milestones = list(ckpt.get("milestones") or [])
        max_delta_cal_observed = float(ckpt.get("max_delta_cal_observed", 0.0))
        fork_source_meta = ckpt.get("fork_source_meta")
        fork_manifest_record = ckpt.get("fork_manifest_record")
        steady_init_meta = ckpt.get("steady_init_meta")

        default_b_start_tok = 0
        if config.track == TRACK_B_ID and isinstance(fork_source_meta, Mapping):
            f_cur = fork_source_meta.get("track_b_entry_cursor")
            f_cur_tok = (
                int(f_cur.get("realized_tokens_seen", f_cur.get("consumed_tokens", 0)))
                if isinstance(f_cur, Mapping)
                else 0
            )
            default_b_start_tok = min(
                realized_tokens_seen,
                int(fork_source_meta.get("bifurcation_realized_tokens", f_cur_tok)),
            )
        branch_start_realized_tokens = int(
            ckpt.get("branch_start_realized_tokens", 0 if config.track == TRACK_A_ID else default_b_start_tok)
        )
        branch_realized_tokens_seen = int(
            ckpt.get("branch_realized_tokens_seen", max(0, realized_tokens_seen - branch_start_realized_tokens))
        )
        realized_padded_slots_seen = int(
            ckpt.get("realized_padded_slots_seen", max(0, branch_realized_tokens_seen))
        )
        default_fork_sealed = (
            config.track != TRACK_A_ID
            or _is_verified_file_with_sha256(paths.fork_checkpoint_path)
            or ((not plan.spec.open_ended_wsd_plateau) and realized_tokens_seen >= plan.bifurcation_tokens)
        )
        fork_sealed = bool(ckpt.get("fork_sealed", default_fork_sealed))
        raw_cd_start = ckpt.get("cooldown_start_realized_tokens")
        if raw_cd_start is not None:
            cooldown_start_realized_tokens = int(raw_cd_start)
        elif (
            config.track == TRACK_A_ID
            and (not plan.spec.open_ended_wsd_plateau)
            and fork_sealed
            and realized_tokens_seen >= plan.plateau_end_tokens
        ):
            cooldown_start_realized_tokens = int(plan.plateau_end_tokens)
        else:
            cooldown_start_realized_tokens = None
        raw_cd_reason = ckpt.get("cooldown_trigger_reason")
        cooldown_trigger_reason = None if raw_cd_reason is None else str(raw_cd_reason)
        online_slope_consecutive_hits = int(ckpt.get("online_slope_consecutive_hits", 0))

        s_state = ckpt.get("sampler_state") or {}
        if "active_rng_seed" in s_state:
            active_rng_seed = int(s_state["active_rng_seed"])
        if "base_sampler_epoch" in s_state:
            base_sampler_epoch = int(s_state["base_sampler_epoch"])
        if "sampler_branch_step_offset" in s_state:
            sampler_branch_step_offset = max(0, int(s_state["sampler_branch_step_offset"]))
        if ms_tok_interval > 0:
            last_saved_ms_bucket = int(
                ckpt.get("last_saved_milestone_bucket", int(realized_tokens_seen) // ms_tok_interval)
            )
        if epoch_shards is not None:
            resumed_plan = (base_sampler_epoch, active_rng_seed, s_state.get("epoch_shard_plan_sha256"))
            staged_plan = (int(epoch_shards["epoch"]), int(epoch_shards["seed"]), epoch_shards["plan_sha256"])
            if resumed_plan != staged_plan:
                raise RuntimeError(
                    f"{paths.latest_checkpoint_path.name} continues (epoch, seed, plan) {resumed_plan}, but the index, "
                    f"seed and epoch_plan given now make {staged_plan}"
                )
        del ckpt
        resumed_from_latest = True

    if not resumed_from_latest and init_from_steady_checkpoint is not None:
        steady_p = Path(init_from_steady_checkpoint)
        if not _is_verified_file_with_sha256(steady_p):
            raise RuntimeError(f"Missing or unverified steady-state checkpoint (.sha256 required): {steady_p}")
        steady_ckpt = torch.load(steady_p, map_location="cpu", weights_only=False, mmap=True)
        if not isinstance(steady_ckpt, dict) or steady_ckpt.get("schema") != FLAGSHIP_CHECKPOINT_SCHEMA:
            raise RuntimeError(f"Invalid flagship checkpoint schema in {steady_p}")
        raw_model.load_state_dict(steady_ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in steady_ckpt and steady_ckpt["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(steady_ckpt["optimizer_state_dict"])
            set_optimizer_lr(optimizer, peak_lr, peak_lr=peak_lr)
        global_step = int(steady_ckpt["global_step"])
        completed_branch_steps = int(steady_ckpt.get("completed_branch_steps", max(0, global_step - branch_start_step)))
        steady_cur_raw = steady_ckpt.get("data_stream_cursor") or {}
        raw_steady_rt = steady_ckpt.get("realized_tokens_seen")
        realized_tokens_seen = (
            int(raw_steady_rt)
            if raw_steady_rt is not None
            else int(steady_cur_raw.get("realized_tokens_seen", steady_cur_raw.get("consumed_tokens", 0)))
        )
        branch_start_realized_tokens = int(steady_ckpt.get("branch_start_realized_tokens", 0))
        branch_realized_tokens_seen = max(0, realized_tokens_seen - branch_start_realized_tokens)
        realized_padded_slots_seen = int(
            steady_ckpt.get("realized_padded_slots_seen", branch_realized_tokens_seen)
        )
        prior_wall_sec = float(steady_ckpt.get("prior_wall_sec", 0.0))
        milestones = list(steady_ckpt.get("milestones") or [])
        max_delta_cal_observed = float(steady_ckpt.get("max_delta_cal_observed", 0.0))
        check_seen_toks = realized_tokens_seen if config.track == TRACK_A_ID else branch_realized_tokens_seen
        if check_seen_toks >= target_branch_tokens:
            raise ValueError(
                f"init_from_steady_checkpoint realized_tokens={check_seen_toks} >= target_tokens={target_branch_tokens}"
            )
        probe_step_toks = max(1, int(plan.spec.global_batch_tokens))
        lr_next, cd_next = evaluate_flagship_realized_token_lr_multiplier(
            plan,
            track=config.track,
            realized_tokens_seen=realized_tokens_seen + probe_step_toks,
            branch_realized_tokens_seen=branch_realized_tokens_seen + probe_step_toks,
            cooldown_start_realized_tokens=None,
            fork_sealed=True,
            cooldown_schedule=config.cooldown_schedule,
        )
        if not allow_steady_init_into_cooldown and (cd_next or abs(float(lr_next) - 1.0) > 1e-6):
            raise RuntimeError(
                f"Steady-state continuation at realized_tokens={realized_tokens_seen} would leave WSD plateau "
                f"(lr_mult={lr_next:.6f}, in_cooldown={cd_next}); adjust warmup/cooldown or set allow_steady_init_into_cooldown."
            )
        prev_s_state = steady_ckpt.get("sampler_state") or {}
        base_sampler_epoch = int(prev_s_state.get("sampler_epoch", 0)) + 1
        sampler_branch_step_offset = int(completed_branch_steps)
        if ms_tok_interval > 0:
            last_saved_ms_bucket = int(realized_tokens_seen) // ms_tok_interval
        if (
            allow_steady_init_into_cooldown
            and config.track == TRACK_A_ID
            and (not plan.spec.open_ended_wsd_plateau)
            and realized_tokens_seen >= plan.bifurcation_tokens
        ):
            fork_sealed = True
            if realized_tokens_seen >= plan.plateau_end_tokens:
                cooldown_start_realized_tokens = int(plan.plateau_end_tokens)
                cooldown_trigger_reason = "steady_init_into_cooldown"
        steady_init_meta = {
            "source_checkpoint_file": steady_p.name,
            "source_checkpoint_sha256": sha256_file(steady_p),
            "source_run_id": steady_ckpt.get("run_id"),
            "resumed_global_step": int(global_step),
            "resumed_realized_tokens_seen": int(realized_tokens_seen),
        }
        del steady_ckpt

    if (
        not resumed_from_latest
        and config.track == TRACK_B_ID
        and plan.spec.track_b_mode == "fork_from_track_a_wsd_plateau"
    ):
        resolved_fork_p = _resolve_fork_checkpoint_candidate(
            fork_checkpoint_path,
            paths.fork_checkpoint_path,
            plan.spec.fork_checkpoint_filename,
        )
        fork_payload, b_entry_cursor = load_verified_wsd_bifurcation_fork_checkpoint(
            resolved_fork_p,
            map_location="cpu",
        )
        fork_meta = fork_payload["wsd_bifurcation"]
        recorded_bif_step = int(fork_meta["bifurcation_step"])
        recorded_lr_mult = float(fork_meta["lr_multiplier_at_bifurcation"])
        if recorded_bif_step < 1:
            raise RuntimeError(f"Fork checkpoint bifurcation_step={recorded_bif_step} must be >= 1")
        if abs(recorded_lr_mult - 1.0) > 1e-9:
            raise RuntimeError(
                f"Fork checkpoint lr_multiplier_at_bifurcation={recorded_lr_mult} != 1.0 (must lie on WSD peak plateau)"
            )
        recorded_bif_tokens = int(
            fork_meta.get(
                "bifurcation_realized_tokens",
                fork_payload.get(
                    "realized_tokens_seen",
                    b_entry_cursor.consumed_tokens
                    if b_entry_cursor.realized_tokens_seen is None
                    else b_entry_cursor.realized_tokens_seen,
                ),
            )
        )
        raw_model.load_state_dict(fork_payload["model_state_dict"], strict=True)
        if "optimizer_state_dict" in fork_payload and fork_payload["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(fork_payload["optimizer_state_dict"])
        global_step = recorded_bif_step
        branch_start_step = recorded_bif_step
        completed_branch_steps = 0
        realized_tokens_seen = recorded_bif_tokens
        branch_start_realized_tokens = recorded_bif_tokens
        branch_realized_tokens_seen = 0
        realized_padded_slots_seen = 0
        fork_sealed = True
        max_delta_cal_observed = float(fork_payload.get("max_delta_cal_observed", 0.0))
        active_rng_seed = int(b_entry_cursor.rng_seed)
        base_sampler_epoch = int(b_entry_cursor.epoch)
        forked_from_step = recorded_bif_step
        if ms_tok_interval > 0:
            last_saved_ms_bucket = int(realized_tokens_seen) // ms_tok_interval
        fork_source_meta = {
            "fork_checkpoint_file": resolved_fork_p.name,
            "fork_checkpoint_sha256": sha256_file(resolved_fork_p),
            "forked_from_track_a_run_id": fork_payload.get("run_id"),
            "bifurcation_step": recorded_bif_step,
            "bifurcation_realized_tokens": recorded_bif_tokens,
            "lr_multiplier_at_bifurcation": recorded_lr_mult,
            "track_b_entry_cursor": b_entry_cursor.to_dict(),
        }
        del fork_payload

    if ctx.is_distributed:
        # Each rank restores from its own output root (rank 0 alone writes checkpoints): fail fast when the ranks do
        # not start from one state, e.g. a node lacking `ckpt_latest.pt`, instead of hanging in mismatched collectives
        start_t = torch.tensor([int(global_step), int(realized_tokens_seen)], dtype=torch.int64, device=ctx.device)
        lo_t, hi_t = start_t.clone(), start_t.clone()
        dist.all_reduce(lo_t, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi_t, op=dist.ReduceOp.MAX)
        if not torch.equal(lo_t, hi_t):
            raise RuntimeError(
                f"Ranks start from different (global_step, realized_tokens_seen): min {lo_t.tolist()}, max "
                f"{hi_t.tolist()}; every node needs the same {paths.latest_checkpoint_path.name} before launch"
            )

    if resumed_from_latest and isinstance(s_state, Mapping) and "steps_per_sampler_epoch" in s_state:
        sampler_steps_override: int | None = max(1, int(s_state["steps_per_sampler_epoch"]))
    elif dataset.n_seq_items > 0:
        if dataset.n_3d_items == 0:
            n_3d_est = 0
        else:
            n_3d_est = int(round(eff_global_samples * config.struct_batch_ratio))
            if config.struct_batch_ratio > 0.0:
                n_3d_est = max(1, min(eff_global_samples - 1, n_3d_est))
        n_seq_est = max(1, eff_global_samples - n_3d_est)
        raw_ep_steps = max(1, dataset.n_seq_items // n_seq_est)
        if config.max_sampler_steps_per_epoch is not None:
            sampler_steps_override = max(1, min(raw_ep_steps, int(config.max_sampler_steps_per_epoch)))
        else:
            sampler_steps_override = (
                max(1, target_branch_steps) if raw_ep_steps > max(1, target_branch_steps) else None
            )
    else:
        sampler_steps_override = None

    # Initialize and position the stratified memmap sampler BEFORE wrapping `DDP(raw_model)` so
    # 250M+ sequence superfamily stratification completes prior to starting NCCL collective timers.
    sampler = build_flagship_step_sampler(
        dataset,
        config,
        global_batch_size=eff_global_samples,
        num_replicas=ctx.world_size,
        rank=ctx.rank,
        seed=active_rng_seed,
        steps_per_epoch=None if config.epoch_plan is not None else sampler_steps_override,
    )
    cur_sampler_epoch, batch_iter = _open_positioned_sampler_iterator(
        sampler,
        base_sampler_epoch=base_sampler_epoch,
        completed_branch_steps=max(0, completed_branch_steps - sampler_branch_step_offset),
    )
    steps_per_sampler_epoch = max(1, len(sampler))
    if epoch_shards is not None and cur_sampler_epoch != base_sampler_epoch:
        raise RuntimeError(
            f"data cursor at step {completed_branch_steps - sampler_branch_step_offset} of epoch {base_sampler_epoch}, "
            f"which has {steps_per_sampler_epoch} steps"
        )

    if ctx.is_distributed:
        # Bucket-view gradients: without it DDP keeps a second fp32 gradient copy (~11 GiB at 1000m_iso_active).
        # Gradients defined at wrap time are adopted as bucket views, so the first step's `no_sync` micro-steps
        # (beside a resumed optimizer state) accumulate in place instead of allocating that copy transiently.
        for p in raw_model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        # No buffer broadcast: the buffers are deterministic tables (RoPE cos/sin, RBF grids) that packed rows wider
        # than `max_seq_len` grow rank-locally to rank-dependent widths (128-aligned), so a broadcast could mismatch;
        # `router_bias` (aux-loss-free MoE only) is kept identical by `step_moe_router_biases` all-reducing its counts
        ddp_kwargs: dict[str, Any] = {
            "find_unused_parameters": False,
            "gradient_as_bucket_view": True,
            "broadcast_buffers": False,
        }
        if ctx.device.type == "cuda":
            ddp_kwargs["device_ids"] = [ctx.device.index]
            ddp_kwargs["output_device"] = ctx.device.index
        model: nn.Module = DDP(raw_model, **ddp_kwargs)
    else:
        model = raw_model

    target_final_step = branch_start_step + target_branch_steps
    need_discrete_z1 = config.model_spec.arch_family in ("sota_prosst_saprot", "sota_dplm2_esm3")

    def _current_cursor() -> DataStreamCursorState:
        cur = DataStreamCursorState.derive_from_index(
            active_index,
            global_step=global_step,
            global_batch_tokens=plan.spec.global_batch_tokens,
            global_batch_samples=eff_global_samples,
            active_index_relpath=active_index_relpath,
            rng_seed=active_rng_seed,
            forked_from_track_a_step=forked_from_step,
            realized_tokens_seen=realized_tokens_seen,
        )
        return DataStreamCursorState(
            epoch=int(cur_sampler_epoch),
            shard_cursor=int(cur.shard_cursor),
            sample_offset=int(cur.sample_offset),
            global_step=int(global_step),
            consumed_tokens=int(realized_tokens_seen),
            active_track_id=config.track,
            active_index_relpath=active_index_relpath,
            active_index_sha256=active_index.index_sha256,
            rng_seed=int(active_rng_seed),
            forked_from_track_a_step=forked_from_step,
            realized_tokens_seen=int(realized_tokens_seen),
        )

    def _seal_track_a_wsd_fork_checkpoint(*, lr_mult_now: float) -> None:
        nonlocal fork_sealed, fork_manifest_record
        if abs(float(lr_mult_now) - 1.0) > 1e-9:
            raise RuntimeError(
                f"WSD plateau invariant violated at bifurcation (step={global_step}, realized_tokens={realized_tokens_seen}): "
                f"lr_mult={lr_mult_now} != 1.0"
            )
        a_fork_cursor = _current_cursor()
        if ctx.rank == 0 and not _is_verified_file_with_sha256(paths.fork_checkpoint_path):
            fork_state_payload = {
                "schema": FLAGSHIP_CHECKPOINT_SCHEMA,
                "checkpoint_kind": "wsd_bifurcation_fork",
                "run_id": config.run_id,
                "track": TRACK_A_ID,
                "config_sha256": prov["config_sha256"],
                "provenance": prov,
                "flagship_config": config.to_dict(),
                "global_step": int(global_step),
                "completed_branch_steps": int(completed_branch_steps),
                "realized_tokens_seen": int(realized_tokens_seen),
                "branch_start_realized_tokens": int(branch_start_realized_tokens),
                "branch_realized_tokens_seen": int(branch_realized_tokens_seen),
                "lr_multiplier_at_fork": float(lr_mult_now),
                "peak_lr": float(peak_lr),
                "data_stream_cursor": a_fork_cursor.to_dict(),
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "milestones": list(milestones),
                "max_delta_cal_observed": float(max_delta_cal_observed),
            }
            fork_manifest_record = save_atomic_wsd_bifurcation_fork_checkpoint(
                paths.checkpoints_root,
                fork_state_payload,
                plan=plan,
                track_a_cursor=a_fork_cursor,
                allow_overwrite=False,
            )
        fork_sealed = True
        if ctx.is_distributed:
            dist.barrier()

    # If `--init-from-steady-checkpoint --allow-steady-init-into-cooldown` starts directly inside cooldown,
    # seal the loaded steady-state plateau weights before any cooldown step mutates them.
    if (
        not resumed_from_latest
        and init_from_steady_checkpoint is not None
        and allow_steady_init_into_cooldown
        and config.track == TRACK_A_ID
        and fork_sealed
        and not _is_verified_file_with_sha256(paths.fork_checkpoint_path)
    ):
        _seal_track_a_wsd_fork_checkpoint(lr_mult_now=1.0)

    def _training_budget_satisfied() -> bool:
        if config.track == TRACK_A_ID:
            if bool(plan.spec.open_ended_wsd_plateau):
                return cooldown_start_realized_tokens is not None and int(realized_tokens_seen) >= int(
                    cooldown_start_realized_tokens
                    + open_ended_cooldown_tokens(cooldown_start_realized_tokens, plan.spec.cooldown_fraction)
                )
            req_end = max(
                int(plan.total_tokens),
                int(cooldown_start_realized_tokens + plan.track_a_cooldown_tokens)
                if cooldown_start_realized_tokens is not None
                else int(plan.total_tokens),
            )
            return bool(fork_sealed) and int(realized_tokens_seen) >= req_end
        return int(branch_realized_tokens_seen) >= int(plan.track_b_branch_tokens)

    def _padding_waste_fraction() -> float:
        if realized_padded_slots_seen <= 0:
            return 0.0
        return max(0.0, 1.0 - (float(branch_realized_tokens_seen) / float(realized_padded_slots_seen)))

    last_heartbeat_t = time.monotonic()
    last_ckpt_t = time.monotonic()
    last_ckpt_step = -1  # global step of the newest `ckpt_latest.pt`; a step's state is serialized at most once
    last_step_loss = 0.0
    last_lr_mult = 1.0
    in_step_mutation = False
    sigterm_pending = False
    hb_rate_anchor = (time.monotonic(), int(realized_tokens_seen), int(global_step))
    hb_rates: tuple[float | None, float | None] = (None, None)

    def _elapsed_total_wall() -> float:
        return float(prior_wall_sec + (time.perf_counter() - t_invoc_start))

    def _cooldown_tokens() -> int | None:
        """Track A cooldown length in realized tokens: fixed at the trigger for an open-ended plateau."""
        if config.track != TRACK_A_ID:
            return None
        if not bool(plan.spec.open_ended_wsd_plateau):
            return int(plan.track_a_cooldown_tokens)
        if cooldown_start_realized_tokens is None:
            return None
        return open_ended_cooldown_tokens(cooldown_start_realized_tokens, plan.spec.cooldown_fraction)

    def _realized_epochs() -> float:
        """Epochs completed: the plan's budgeted epochs, or without a plan passes over the corpus's tokens."""
        if epoch_shards is None:
            return float(realized_tokens_seen) / float(active_corpus_tokens)
        return float(cur_sampler_epoch) + float(completed_branch_steps - sampler_branch_step_offset) / float(
            steps_per_sampler_epoch
        )

    def _write_live_heartbeat(phase_name: str) -> None:
        nonlocal last_heartbeat_t, hb_rate_anchor, hb_rates
        if ctx.rank != 0:
            return
        cur_c = _current_cursor()
        realized_ep = _realized_epochs()
        # Wall-clock rates over the window since the last heartbeat that saw new steps (eval/checkpoint stalls
        # included); a heartbeat without new steps (e.g. at a pause) repeats the previous window's rates
        prev_t, prev_tokens, prev_step = hb_rate_anchor
        if int(global_step) > prev_step:
            now_t = time.monotonic()
            dt_hb = max(1e-9, now_t - prev_t)
            hb_rates = (
                round(float(int(realized_tokens_seen) - prev_tokens) / dt_hb, 1),
                round(float(int(global_step) - prev_step) / dt_hb, 5),
            )
            hb_rate_anchor = (now_t, int(realized_tokens_seen), int(global_step))
        hb = {
            "run_id": config.run_id,
            "track": config.track,
            "arch_family": config.model_spec.arch_family,
            "scale_tier": config.model_spec.scale_tier,
            "accounting_unit": "realized_non_pad_tokens",
            "open_ended_wsd_plateau": bool(plan.spec.open_ended_wsd_plateau),
            "use_sequence_packing": bool(config.use_sequence_packing),
            "global_step": int(global_step),
            "target_final_step": int(target_final_step),
            "completed_branch_steps": int(completed_branch_steps),
            "target_branch_steps": int(target_branch_steps),
            "realized_tokens_seen": int(realized_tokens_seen),
            "branch_realized_tokens_seen": int(branch_realized_tokens_seen),
            "target_branch_tokens": int(target_branch_tokens),
            "realized_effective_epochs": round(realized_ep, 6),
            "consumed_tokens": int(cur_c.consumed_tokens),
            "padding_waste_fraction": round(_padding_waste_fraction(), 6),
            "fork_sealed": bool(fork_sealed),
            "cooldown_start_realized_tokens": cooldown_start_realized_tokens,
            "cooldown_tokens": _cooldown_tokens(),
            "cooldown_trigger_reason": cooldown_trigger_reason,
            "online_slope_consecutive_hits": int(online_slope_consecutive_hits),
            "lr_multiplier": round(float(last_lr_mult), 6),
            "active_phase": phase_name,
            "last_train_loss": round(float(last_step_loss), 5),
            "max_delta_cal_observed": round(float(max_delta_cal_observed), 6),
            "guardrail_violated": bool(max_delta_cal_observed > ONLINE_DELTA_CAL_GUARDRAIL),
            "realized_tokens_per_sec": hb_rates[0],
            "steps_per_sec": hb_rates[1],
            "rank0_cuda_max_allocated_gib": (
                round(torch.cuda.max_memory_allocated(ctx.device) / 2**30, 3) if ctx.device.type == "cuda" else None
            ),
            "rank0_cuda_max_reserved_gib": (
                round(torch.cuda.max_memory_reserved(ctx.device) / 2**30, 3) if ctx.device.type == "cuda" else None
            ),
            "data_stream_cursor": cur_c.to_dict(),
            "updated_utc": _now_utc_iso(),
        }
        assert_no_forbidden_infra_strings(hb, label="flagship_live_heartbeat")
        write_json_with_sha256(paths.live_heartbeat_path, hb)
        last_heartbeat_t = time.monotonic()

    def _build_flagship_ckpt_payload(kind: str) -> dict[str, Any]:
        cur_c = _current_cursor()
        return {
            "schema": FLAGSHIP_CHECKPOINT_SCHEMA,
            "checkpoint_kind": str(kind),
            "run_id": config.run_id,
            "track": config.track,
            "config_sha256": prov["config_sha256"],
            "provenance": prov,
            "flagship_config": config.to_dict(),
            "global_step": int(global_step),
            "branch_start_step": int(branch_start_step),
            "completed_branch_steps": int(completed_branch_steps),
            "target_branch_steps": int(target_branch_steps),
            "realized_tokens_seen": int(realized_tokens_seen),
            "branch_start_realized_tokens": int(branch_start_realized_tokens),
            "branch_realized_tokens_seen": int(branch_realized_tokens_seen),
            "realized_padded_slots_seen": int(realized_padded_slots_seen),
            "fork_sealed": bool(fork_sealed),
            "cooldown_start_realized_tokens": cooldown_start_realized_tokens,
            "cooldown_trigger_reason": cooldown_trigger_reason,
            "online_slope_consecutive_hits": int(online_slope_consecutive_hits),
            "last_saved_milestone_bucket": int(last_saved_ms_bucket),
            "prior_wall_sec": _elapsed_total_wall(),
            "data_stream_cursor": cur_c.to_dict(),
            "sampler_state": {
                "base_sampler_epoch": int(base_sampler_epoch),
                "sampler_epoch": int(cur_sampler_epoch),
                "steps_per_sampler_epoch": int(steps_per_sampler_epoch),
                "sampler_branch_step_offset": int(sampler_branch_step_offset),
                "active_rng_seed": int(active_rng_seed),
                **({} if epoch_shards is None else {"epoch_shard_plan_sha256": epoch_shards["plan_sha256"]}),
            },
            "steady_init_meta": steady_init_meta,
            "fork_source_meta": fork_source_meta,
            "fork_manifest_record": fork_manifest_record,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "milestones": list(milestones),
            "max_delta_cal_observed": float(max_delta_cal_observed),
        }

    def _save_rolling_latest_ckpt() -> str | None:
        nonlocal last_ckpt_t, last_ckpt_step
        digest = None
        if ctx.rank == 0:
            ckpt_payload = _build_flagship_ckpt_payload("rolling_latest")
            digest = atomic_torch_save_streaming_sha256(paths.latest_checkpoint_path, ckpt_payload)
        last_ckpt_t = time.monotonic()
        last_ckpt_step = int(global_step)
        return digest

    def _seal_milestone_checkpoint(ms_ckpt_name: str) -> str | None:
        """Serialize `ckpt_latest.pt` once and hard-link it as the permanent milestone checkpoint (+ `.sha256`)."""
        digest = _save_rolling_latest_ckpt()
        if ctx.rank == 0:
            assert digest is not None
            ms_p = paths.track_checkpoint_dir / ms_ckpt_name
            link_tmp = ms_p.with_name(f".{ms_p.name}.link")
            link_tmp.unlink(missing_ok=True)
            os.link(paths.latest_checkpoint_path, link_tmp)
            os.replace(link_tmp, ms_p)
            _atomic_write_precomputed_sha256_sidecar(ms_p, digest)
            _prune_sparse_milestone_checkpoints(paths.track_checkpoint_dir, config.max_retained_milestone_checkpoints)
        return digest

    def _archive_standalone_milestone_json(
        ms_entry: Mapping[str, Any],
        *,
        sparse_ckpt_stem: str | None = None,
    ) -> None:
        if ctx.rank != 0:
            return
        doc = {
            "schema": FLAGSHIP_MILESTONE_ARCHIVE_SCHEMA,
            "run_id": config.run_id,
            "track": config.track,
            "git_commit": prov["git_commit"],
            "config_sha256": prov["config_sha256"],
            "global_step": int(ms_entry["global_step"]),
            "realized_tokens_seen": int(ms_entry["realized_tokens_seen"]),
            "realized_effective_epochs": float(ms_entry["realized_effective_epochs"]),
            "consumed_tokens": int(ms_entry["consumed_tokens"]),
            "milestone": dict(ms_entry),
            "archived_utc": _now_utc_iso(),
        }
        assert_no_forbidden_infra_strings(doc, label="flagship_milestone_archive")
        step_json = paths.milestones_dir / f"{config.run_id}_step_{int(ms_entry['global_step']):07d}.json"
        write_json_with_sha256(step_json, doc)
        if sparse_ckpt_stem is not None:
            tok_json = paths.milestones_dir / f"{config.track}_{sparse_ckpt_stem}.json"
            write_json_with_sha256(tok_json, doc)

    def _launch_milestone_async_eval(ms_ckpt_p: Path, sparse_ckpt_stem: str) -> None:
        if ctx.rank != 0 or not str(config.milestone_async_eval_cmd).strip():
            return
        cmd_tpl = str(config.milestone_async_eval_cmd).strip()
        fmt_vars = {
            "ckpt_path": str(ms_ckpt_p.resolve()),
            "milestone_stem": str(sparse_ckpt_stem),
            "output_dir": str(paths.output_root.resolve()),
            "milestones_dir": str(paths.milestones_dir.resolve()),
            "run_id": str(config.run_id),
            "track": str(config.track),
            "realized_tokens": int(realized_tokens_seen),
            "global_step": int(global_step),
        }
        rendered_cmd = cmd_tpl.format(**fmt_vars)  # placeholders validated with the config
        env_sub = dict(os.environ)
        env_sub.update({f"INFOSD_{k.upper()}": str(v) for k, v in fmt_vars.items()})
        paths.milestones_dir.mkdir(parents=True, exist_ok=True)
        log_p = paths.milestones_dir / f"{config.track}_{sparse_ckpt_stem}_async_eval.log"
        log_fh = log_p.open("ab")
        try:
            subprocess.Popen(
                rendered_cmd,
                shell=True,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env_sub,
                start_new_session=True,
            )
        finally:
            log_fh.close()

    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigterm = signal.getsignal(signal.SIGTERM) if is_main_thread else None

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal sigterm_pending
        sigterm_pending = True
        if not in_step_mutation:
            if last_ckpt_step != int(global_step):
                _save_rolling_latest_ckpt()
            raise SystemExit(FLAGSHIP_PREEMPT_EXIT_CODE)

    if is_main_thread:
        signal.signal(signal.SIGTERM, _handle_sigterm)

    # Per-step log (rank 0): one header record, then one record per optimizer step with the realized code length of
    # the masked amino acids split by document modality; the prequential demand estimate reads these files
    step_log_fh = None
    if ctx.rank == 0:
        step_log_header = {
            "record": "segment_header",
            "run_id": config.run_id,
            "track": config.track,
            "arch_family": config.model_spec.arch_family,
            "scale_tier": config.model_spec.scale_tier,
            "git_commit": prov["git_commit"],
            "config_sha256": prov["config_sha256"],
            "start_global_step": int(global_step),
            "start_realized_tokens": int(realized_tokens_seen),
            "world_size": int(ctx.world_size),
            "parameter_counts": param_counts,
            "peak_lr": float(peak_lr),
            "index_sha256": active_index.index_sha256,
            "total_sequences": int(dataset.n_seq_items),
            "total_sequence_tokens": int(dataset.total_seq_tokens),
            "total_structures_3d": int(dataset.n_3d_items),
            "total_residues_3d": int(dataset.total_3d_residues),
            "sampler_seed": int(active_rng_seed),
            "global_batch_items": int(eff_global_samples),
            "n_seq_per_global_batch": int(sampler.n_seq_per_batch),
            "n_3d_per_global_batch": int(sampler.n_3d_per_batch),
            "steps_per_sampler_epoch": int(steps_per_sampler_epoch),
            **(
                {
                    "max_per_family_per_epoch": int(config.max_per_family_per_epoch),
                    "dark_keep_fraction": float(config.dark_keep_fraction),
                }
                if epoch_shards is None
                else {
                    "sampler_epoch": int(cur_sampler_epoch),
                    "epoch_shard_plan_sha256": epoch_shards["plan_sha256"],
                    "epoch_plan": dict(config.epoch_plan or {}),
                    "epoch_pool": sampler.epoch_pool_summary,
                }
            ),
            "started_utc": _now_utc_iso(),
        }
        assert_no_forbidden_infra_strings(step_log_header, label="flagship_step_log_header")
        step_log_fh = step_log_segment_path(paths.step_log_dir, config.run_id, global_step).open(
            "w", encoding="utf-8", buffering=1
        )
        step_log_fh.write(json.dumps(step_log_header) + "\n")

    try:
        steps_executed_this_call = 0
        while not _training_budget_satisfied():
            step_t0 = time.monotonic()
            model.train()
            try:
                rank_item_ids = next(batch_iter)
            except StopIteration:
                cur_sampler_epoch += 1
                sampler.set_epoch(cur_sampler_epoch)
                batch_iter = iter(sampler)
                rank_item_ids = next(batch_iter)

            next_branch_step = completed_branch_steps + 1
            next_global_step = branch_start_step + next_branch_step

            # Collate micro-batches on CPU first so exact cross-rank `step_tokens_global` drives LR & phase
            micro_batches_cpu: list[dict[str, Any]] = []
            local_step_tokens = 0
            local_padded_slots = 0
            if bool(config.use_sequence_packing):
                item_lens = [dataset.get_item_length(int(iid)) for iid in rank_item_ids]
                packed_bins = partition_items_into_packed_bins(
                    rank_item_ids,
                    item_lens,
                    pack_max_tokens=int(config.pack_max_tokens),
                    max_seq_len=int(config.model_spec.max_seq_len),
                )
                rows_per_mb = max(1, int(packed_rows_per_micro))
                for mb_start in range(0, len(packed_bins), rows_per_mb):
                    bin_slice = packed_bins[mb_start : mb_start + rows_per_mb]
                    flat_ids = [int(iid) for b_list in bin_slice for iid in b_list]
                    if not flat_ids:
                        continue
                    mb_cpu = dataset.collate_packed_batch(
                        flat_ids,
                        pack_max_tokens=int(config.pack_max_tokens),
                        max_seq_len=int(config.model_spec.max_seq_len),
                        align_multiple=128,
                        pad_aa_id=PAD_AA_ID,
                        device=torch.device("cpu"),
                    )
                    mb_toks = int(mb_cpu["valid_mask"].sum().item())
                    mb_slots = int(mb_cpu["targets_aa"].numel())
                    mb_cpu["_real_tokens"] = mb_toks
                    local_step_tokens += mb_toks
                    local_padded_slots += mb_slots
                    micro_batches_cpu.append(mb_cpu)
            else:
                for acc_i in range(grad_accum):
                    sub_ids = [
                        int(i)
                        for i in rank_item_ids[acc_i * per_rank_micro : (acc_i + 1) * per_rank_micro]
                    ]
                    if not sub_ids:
                        continue
                    mb_cpu = dataset.collate_batch(
                        sub_ids,
                        max_len=int(config.model_spec.max_seq_len),
                        pad_aa_id=PAD_AA_ID,
                        device=torch.device("cpu"),
                    )
                    mb_toks = int(mb_cpu["valid_mask"].sum().item())
                    mb_slots = int(mb_cpu["targets_aa"].numel())
                    mb_cpu["doc_item_ids"] = sub_ids
                    mb_cpu["_real_tokens"] = mb_toks
                    local_step_tokens += mb_toks
                    local_padded_slots += mb_slots
                    micro_batches_cpu.append(mb_cpu)

            if ctx.is_distributed:
                tok_stats = all_reduce_sum_f64(
                    [float(local_step_tokens), float(local_padded_slots)],
                    device=ctx.device,
                )
                step_tokens_global = max(1, int(round(float(tok_stats[0]))))
                step_slots_global = max(step_tokens_global, int(round(float(tok_stats[1]))))
            else:
                step_tokens_global = max(1, int(local_step_tokens))
                step_slots_global = max(step_tokens_global, int(local_padded_slots))

            next_realized_tokens = realized_tokens_seen + step_tokens_global
            next_branch_realized_tokens = branch_realized_tokens_seen + step_tokens_global

            lr_mult, step_in_cooldown = evaluate_flagship_realized_token_lr_multiplier(
                plan,
                track=config.track,
                realized_tokens_seen=next_realized_tokens,
                branch_realized_tokens_seen=next_branch_realized_tokens,
                cooldown_start_realized_tokens=cooldown_start_realized_tokens,
                fork_sealed=fork_sealed,
                cooldown_schedule=config.cooldown_schedule,
            )
            cur_lr = float(peak_lr) * float(lr_mult)
            set_optimizer_lr(optimizer, cur_lr, peak_lr=peak_lr)

            if config.objective == "two_stage" and config.track == TRACK_A_ID and bool(plan.spec.open_ended_wsd_plateau):
                phase = "hybrid_mdm" if cooldown_start_realized_tokens is not None else "mlm_15"
            elif config.track == TRACK_B_ID and plan.spec.track_b_mode == "from_scratch_full_budget":
                phase = resolve_step_objective_phase(
                    next_branch_realized_tokens,
                    plan.track_b_branch_tokens,
                    objective=config.objective,
                    two_stage_mlm_fraction=config.two_stage_mlm_fraction,
                )
            else:
                phase_den = (
                    plan.total_tokens
                    if config.track == TRACK_A_ID
                    else max(plan.total_tokens, branch_start_realized_tokens + plan.track_b_branch_tokens)
                )
                phase = resolve_step_objective_phase(
                    next_realized_tokens,
                    phase_den,
                    objective=config.objective,
                    two_stage_mlm_fraction=config.two_stage_mlm_fraction,
                )

            # Zero in place so gradients stay DDP bucket views: freeing them would make the `no_sync` micro-steps
            # allocate a fresh fp32 gradient set beside the buckets (every parameter receives a gradient each step)
            optimizer.zero_grad(set_to_none=False)
            accum_loss_val = 0.0
            step_code = np.zeros(len(STEP_CODE_KEYS), dtype=np.float64)
            n_micro = len(micro_batches_cpu)

            for acc_i, batch_cpu in enumerate(micro_batches_cpu):
                tgt_t = batch_cpu["targets_aa"].to(ctx.device)
                val_t = batch_cpu["valid_mask"].to(ctx.device)
                doc_ids_t = (
                    batch_cpu["doc_ids"].to(ctx.device) if "doc_ids" in batch_cpu else None
                )
                pos_ids_t = (
                    batch_cpu["pos_ids"].to(ctx.device) if "pos_ids" in batch_cpu else None
                )
                doc_spans_mb: list[tuple[int, int, int]] | None = batch_cpu.get("doc_spans")
                mb_item_ids: list[int] = list(batch_cpu["doc_item_ids"])
                mb_real_toks = max(1, int(batch_cpu["_real_tokens"]))

                has_any_3d = bool(batch_cpu["has_3d"].any().item()) and config.model_spec.supports_3d_conditioning
                coords_ncaco_t = batch_cpu["coords_ncaco"].to(ctx.device) if has_any_3d else None
                coords_xyz_t = batch_cpu["coords_xyz"].to(ctx.device) if has_any_3d else None
                z1_t = batch_cpu["z1_targets"].to(ctx.device) if (has_any_3d and need_discrete_z1) else None
                # Tokens of documents that carry coordinates (`has_3d` is per packed document, else per row)
                struct_tok_t = (
                    batch_cpu["has_3d"][batch_cpu["doc_ids"].clamp(min=0)]
                    if "doc_ids" in batch_cpu
                    else batch_cpu["has_3d"][:, None].expand_as(batch_cpu["valid_mask"])
                ).to(ctx.device)

                hom_ids_t: torch.Tensor | None = None
                hom_val_t: torch.Tensor | None = None
                if config.model_spec.supports_homolog_conditioning and config.homolog_mode != "none":
                    hom_ids_t, hom_val_t = retrieve_megacorpus_step_homologs(
                        dataset,
                        mb_item_ids,
                        batch_cpu["targets_aa"],
                        batch_cpu["valid_mask"],
                        batch_cpu["family_ids"],
                        doc_spans=doc_spans_mb,
                        max_seq_len=int(config.model_spec.max_seq_len),
                        max_homologs=config.model_spec.max_homologs,
                        homolog_mode=config.homolog_mode,
                        bundle_u32_homolog_bank=bundle_u32_homolog_bank,
                        global_step=next_global_step,
                        acc_i=acc_i,
                        seed=config.seed,
                        device=ctx.device,
                    )

                micro_weight = (float(mb_real_toks) * float(ctx.world_size)) / float(step_tokens_global)
                sync_ctx = (
                    model.no_sync()
                    if (ctx.is_distributed and isinstance(model, DDP) and acc_i < n_micro - 1)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    loss, step_m = compute_arena_training_loss(
                        model,
                        targets_aa=tgt_t,
                        valid_mask=val_t,
                        phase=phase,
                        coords_xyz=coords_xyz_t,
                        coords_ncaco=coords_ncaco_t,
                        z1_targets=z1_t,
                        homolog_ids=hom_ids_t,
                        homolog_valid=hom_val_t,
                        doc_ids=doc_ids_t,
                        pos_ids=pos_ids_t,
                        doc_spans=doc_spans_mb,
                        structure_token_mask=struct_tok_t,
                        lr_scale=lr_mult,
                        in_cooldown=step_in_cooldown,
                        precision=config.precision,
                        is_distributed=ctx.is_distributed,
                    )
                    (loss * micro_weight).backward()
                    accum_loss_val += step_m["loss_total"] * micro_weight
                    step_code += [step_m[k] for k in STEP_CODE_KEYS]

            if ctx.is_distributed:
                red_step = all_reduce_sum_f64([accum_loss_val, *step_code], device=ctx.device)
                step_loss_global = float(red_step[0]) / float(ctx.world_size)
                step_code = red_step[1:]
            else:
                step_loss_global = float(accum_loss_val)

            in_step_mutation = True
            try:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
                optimizer.step()
                raw_model.step_moe_router_biases(sync_ddp=ctx.is_distributed)

                prev_realized_before_step = realized_tokens_seen
                global_step = next_global_step
                completed_branch_steps = next_branch_step
                realized_tokens_seen = next_realized_tokens
                branch_realized_tokens_seen = next_branch_realized_tokens
                realized_padded_slots_seen += step_slots_global
                last_step_loss = step_loss_global
                last_lr_mult = float(lr_mult)
                steps_executed_this_call += 1

                # Bounded Track A WSD plateau bifurcation fork seal & cooldown entry driven by `realized_tokens_seen`
                if config.track == TRACK_A_ID and not bool(plan.spec.open_ended_wsd_plateau):
                    if (not fork_sealed) and realized_tokens_seen >= plan.bifurcation_tokens:
                        _seal_track_a_wsd_fork_checkpoint(lr_mult_now=float(lr_mult))
                    if (
                        fork_sealed
                        and cooldown_start_realized_tokens is None
                        and realized_tokens_seen >= plan.plateau_end_tokens
                    ):
                        cooldown_start_realized_tokens = (
                            int(plan.plateau_end_tokens)
                            if prev_realized_before_step < int(plan.plateau_end_tokens)
                            and abs(float(lr_mult) - 1.0) > 1e-9
                            else (
                                int(plan.plateau_end_tokens)
                                if prev_realized_before_step >= int(plan.bifurcation_tokens)
                                else int(realized_tokens_seen)
                            )
                        )
                        cooldown_trigger_reason = "bounded_wsd_schedule"
            finally:
                in_step_mutation = False

            if step_log_fh is not None:
                step_log_fh.write(json.dumps({
                    "global_step": int(global_step),
                    "realized_tokens_seen": int(realized_tokens_seen),
                    "step_tokens": int(step_tokens_global),
                    "sampler_epoch": int(cur_sampler_epoch),
                    "phase": phase,
                    "lr_multiplier": float(lr_mult),
                    "loss_total": float(step_loss_global),
                    **{
                        k: (int(round(v)) if k.endswith("_tokens") else float(v))
                        for k, v in zip(STEP_CODE_KEYS, step_code)
                    },
                    "step_wall_sec": round(time.monotonic() - step_t0, 4),
                    "unix_time": round(time.time(), 3),
                }) + "\n")

            if sigterm_pending:
                _save_rolling_latest_ckpt()
                raise SystemExit(FLAGSHIP_PREEMPT_EXIT_CODE)

            # Permanent milestone checkpoint: at every token interval (e.g. 25B realized tokens), or with an epoch
            # plan at the end of each epoch, sealed with the data cursor already at the next epoch's first step
            ms_ckpt_name: str | None = None
            crossed_ms_bucket = last_saved_ms_bucket
            if ms_tok_interval > 0:
                crossed_ms_bucket = max(last_saved_ms_bucket, int(realized_tokens_seen) // ms_tok_interval)
                if crossed_ms_bucket > last_saved_ms_bucket:
                    ms_ckpt_name = _format_milestone_token_checkpoint_filename(crossed_ms_bucket * ms_tok_interval)
            epoch_finished = (
                epoch_shards is not None
                and completed_branch_steps - sampler_branch_step_offset >= steps_per_sampler_epoch
            )
            if epoch_finished:
                in_step_mutation = True  # a SIGTERM from here on waits until the epoch's milestone is sealed below
                cur_sampler_epoch += 1
                base_sampler_epoch = cur_sampler_epoch
                sampler_branch_step_offset = completed_branch_steps
                epoch_shards = plan_epoch_shards(
                    active_index.payload,
                    active_index.index_sha256,
                    active_rng_seed,
                    cur_sampler_epoch,
                    config.epoch_plan,
                )
                ms_ckpt_name = _format_milestone_token_checkpoint_filename(realized_tokens_seen)
            ms_ckpt_sha256: str | None = None

            # Online milestone DDP evaluation on zero-leakage NaturalBundle + marginal slope & Delta_cal guardrail
            is_eval_step = (
                (completed_branch_steps % int(config.eval_every_steps)) == 0
                or _training_budget_satisfied()
                or ms_ckpt_name is not None
            )
            if nat_bundle is not None and is_eval_step:
                ms_rec = evaluate_natural_panmodal_milestone(
                    raw_model,
                    nat_bundle,
                    arm_id=config.eval_arm_id,
                    epoch=cur_sampler_epoch,
                    batch_size=max(4, int(config.eval_batch_size)),
                    precision=config.precision,
                    train_homolog_bank=eval_homolog_bank,
                    eval_seed=config.seed,
                )
                cur_c_eval = _current_cursor()
                realized_ep = _realized_epochs()
                realized_seq_ep = (
                    float(realized_tokens_seen)
                    * (1.0 - float(config.struct_batch_ratio))
                    / float(max(1, active_index.total_sequence_tokens))
                )
                # Least-squares marginal slopes (bits/res per realized epoch) over the trailing evaluation window
                window = [*milestones[-(int(config.online_slope_window) - 1) :], {**ms_rec, "realized_effective_epochs": realized_ep}]
                slope_shared: tuple[float, float] | None = None
                slope_family: tuple[float, float] | None = None
                slope_tokens_per_epoch: float | None = None
                if len(window) >= int(config.online_slope_window):
                    xs = [float(m["realized_effective_epochs"]) for m in window]
                    slope_shared = least_squares_slope(xs, [float(m["delta_h_global_cal"]) for m in window])
                    slope_family = least_squares_slope(xs, [float(m["delta_h_cluster"]) for m in window])
                    # Realized tokens per epoch over the fit window, which converts the slopes to bits/res per token
                    slope_tokens_per_epoch = float(
                        int(realized_tokens_seen) - int(window[0]["realized_tokens_seen"])
                    ) / (xs[-1] - xs[0])
                slope_hit = (
                    config.online_slope_threshold is not None
                    and slope_shared is not None
                    and slope_family is not None
                    and int(realized_tokens_seen) >= int(config.online_slope_min_tokens)
                    and max(float(m["Delta_cal"]) for m in window) <= float(ONLINE_DELTA_CAL_GUARDRAIL)
                    and slope_shared[0] <= float(config.online_slope_threshold)
                    and slope_family[0] <= float(config.online_slope_threshold)
                )
                if config.online_slope_threshold is not None:
                    online_slope_consecutive_hits = (online_slope_consecutive_hits + 1) if slope_hit else 0

                ms_rec.update(
                    {
                        "global_step": int(global_step),
                        "branch_step": int(completed_branch_steps),
                        "track_id": config.track,
                        "lr_multiplier": float(lr_mult),
                        "train_step_loss": float(last_step_loss),
                        "realized_tokens_seen": int(realized_tokens_seen),
                        "branch_realized_tokens_seen": int(branch_realized_tokens_seen),
                        "consumed_tokens": int(cur_c_eval.consumed_tokens),
                        "realized_effective_epochs": realized_ep,
                        "realized_sequence_epochs_equiv": realized_seq_ep,
                        "d_delta_h_global_cal_dE": None if slope_shared is None else slope_shared[0],
                        "d_delta_h_global_cal_dE_se": None if slope_shared is None else slope_shared[1],
                        "d_delta_h_cluster_dE": None if slope_family is None else slope_family[0],
                        "d_delta_h_cluster_dE_se": None if slope_family is None else slope_family[1],
                        "slope_realized_tokens_per_epoch": slope_tokens_per_epoch,
                        "online_slope_hit": bool(slope_hit),
                        "online_slope_consecutive_hits": int(online_slope_consecutive_hits),
                    }
                )
                in_step_mutation = True
                try:
                    max_delta_cal_observed = max(max_delta_cal_observed, float(ms_rec["Delta_cal"]))
                    sparse_stem: str | None = None
                    milestones.append(ms_rec)
                    if ms_ckpt_name is not None:
                        last_saved_ms_bucket = crossed_ms_bucket
                        sparse_stem = Path(ms_ckpt_name).stem
                        ms_rec["milestone_checkpoint_file"] = ms_ckpt_name
                        # Known only after sealing, so it reaches the archive JSON and the next `ckpt_latest.pt`
                        ms_ckpt_sha256 = _seal_milestone_checkpoint(ms_ckpt_name)
                        ms_rec["milestone_checkpoint_sha256"] = ms_ckpt_sha256
                    # An evaluation alone saves nothing: the rolling checkpoint follows its own step and time triggers
                    _archive_standalone_milestone_json(ms_rec, sparse_ckpt_stem=sparse_stem)
                    if sparse_stem is not None:
                        _launch_milestone_async_eval(paths.track_checkpoint_dir / ms_ckpt_name, sparse_stem)
                    _write_live_heartbeat(phase)
                finally:
                    in_step_mutation = False
                if ctx.is_distributed:
                    dist.barrier()
                if sigterm_pending:
                    raise SystemExit(FLAGSHIP_PREEMPT_EXIT_CODE)
            elif ms_ckpt_name is not None:
                in_step_mutation = True
                try:
                    last_saved_ms_bucket = crossed_ms_bucket
                    ms_ckpt_sha256 = _seal_milestone_checkpoint(ms_ckpt_name)
                    _launch_milestone_async_eval(paths.track_checkpoint_dir / ms_ckpt_name, Path(ms_ckpt_name).stem)
                finally:
                    in_step_mutation = False
                if ctx.is_distributed:
                    dist.barrier()
                if sigterm_pending:
                    raise SystemExit(FLAGSHIP_PREEMPT_EXIT_CODE)

            # Open-ended WSD steady-state plateau -> atomic fork seal -> cooldown transition triggers on Track A
            if (
                config.track == TRACK_A_ID
                and bool(plan.spec.open_ended_wsd_plateau)
                and cooldown_start_realized_tokens is None
                and int(realized_tokens_seen) >= int(plan.warmup_tokens)
            ):
                trig_code = 0
                if ctx.rank == 0:
                    if (
                        config.online_slope_threshold is not None
                        and online_slope_consecutive_hits >= int(config.online_slope_patience)
                    ):
                        trig_code = 1
                    elif (paths.output_root / WSD_OPERATOR_TRIGGER_FILENAME).is_file():
                        trig_code = 2
                    elif int(realized_tokens_seen) + open_ended_cooldown_tokens(
                        realized_tokens_seen, plan.spec.cooldown_fraction
                    ) >= int(plan.total_tokens):
                        trig_code = 3
                if ctx.is_distributed:
                    trig_t = torch.tensor([trig_code], dtype=torch.int64, device=ctx.device)
                    dist.broadcast(trig_t, src=0)
                    trig_code = int(trig_t.item())
                if trig_code > 0:
                    reason_map = {
                        1: "online_marginal_slope_plateau",
                        2: "operator_trigger_file",
                        3: "total_tokens_safety_ceiling",
                    }
                    in_step_mutation = True
                    try:
                        if not fork_sealed:
                            _seal_track_a_wsd_fork_checkpoint(lr_mult_now=float(lr_mult))
                        cooldown_start_realized_tokens = int(realized_tokens_seen)
                        cooldown_trigger_reason = reason_map.get(trig_code, "open_ended_trigger")
                        _save_rolling_latest_ckpt()
                        _write_live_heartbeat(phase)
                    finally:
                        in_step_mutation = False
                    if ctx.is_distributed:
                        dist.barrier()
                    if sigterm_pending:
                        raise SystemExit(FLAGSHIP_PREEMPT_EXIT_CODE)

            # Periodic step & 35-minute wall-clock Spot checkpointing + live heartbeat; rank 0's operator stop file
            # (flag 2) pauses every rank after sealing `ckpt_latest.pt`, since a container stop cannot wait for it
            now_mono = time.monotonic()
            every_steps = int(config.checkpoint_every_steps)
            need_step_ckpt = every_steps > 0 and (completed_branch_steps % every_steps) == 0
            need_time_ckpt_local = (now_mono - last_ckpt_t) >= float(config.checkpoint_interval_sec)
            stop_file_p = paths.output_root / OPERATOR_STOP_FILENAME
            ckpt_flag = 0
            if ctx.rank == 0:
                ckpt_flag = 2 if stop_file_p.is_file() else int(bool(need_step_ckpt or need_time_ckpt_local))
            if ctx.is_distributed:
                flag_t = torch.tensor([ckpt_flag], dtype=torch.int64, device=ctx.device)
                dist.broadcast(flag_t, src=0)
                ckpt_flag = int(flag_t.item())
            should_save_ckpt = ckpt_flag == 1
            operator_stop = ckpt_flag == 2

            if should_save_ckpt and last_ckpt_step != int(global_step):
                in_step_mutation = True
                try:
                    _save_rolling_latest_ckpt()
                finally:
                    in_step_mutation = False
                if ctx.is_distributed:
                    dist.barrier()
                if sigterm_pending:
                    raise SystemExit(FLAGSHIP_PREEMPT_EXIT_CODE)

            if (now_mono - last_heartbeat_t) >= float(config.heartbeat_interval_sec):
                _write_live_heartbeat(phase)

            stop_after_reached = stop_after_steps is not None and steps_executed_this_call >= int(stop_after_steps)
            if (operator_stop or stop_after_reached or epoch_finished) and not _training_budget_satisfied():
                in_step_mutation = True
                try:
                    if last_ckpt_step != int(global_step):
                        _save_rolling_latest_ckpt()
                    _write_live_heartbeat(phase)
                    if ctx.rank == 0:
                        stop_file_p.unlink(missing_ok=True)
                        if epoch_finished and not operator_stop:
                            # The boot stages the next epoch's shards and restarts on this file alone, so an
                            # operator stop at the same step, which must end the job, leaves it unwritten
                            boundary_doc = {
                                "schema": EPOCH_BOUNDARY_SCHEMA,
                                "run_id": config.run_id,
                                "track": config.track,
                                "completed_epoch": int(cur_sampler_epoch) - 1,
                                "next_epoch": int(cur_sampler_epoch),
                                "global_step": int(global_step),
                                "realized_tokens_seen": int(realized_tokens_seen),
                                "milestone_checkpoint": ms_ckpt_name,
                                "milestone_checkpoint_sha256": ms_ckpt_sha256,
                                "written_utc": _now_utc_iso(),
                            }
                            assert_no_forbidden_infra_strings(boundary_doc, label="flagship_epoch_boundary")
                            write_json_with_sha256(paths.output_root / EPOCH_BOUNDARY_FILENAME, boundary_doc)
                finally:
                    in_step_mutation = False
                if ctx.is_distributed:
                    dist.barrier()
                paused_doc = {
                    "schema": expected_summary_schema,
                    "status": "paused",
                    "pause_reason": (
                        "operator_stop_file" if operator_stop else "epoch_boundary" if epoch_finished else "stop_after_steps"
                    ),
                    "run_id": config.run_id,
                    "track": config.track,
                    "global_step": int(global_step),
                    "completed_branch_steps": int(completed_branch_steps),
                    "target_branch_steps": int(target_branch_steps),
                    "realized_tokens_seen": int(realized_tokens_seen),
                    "branch_realized_tokens_seen": int(branch_realized_tokens_seen),
                    "target_branch_tokens": int(target_branch_tokens),
                    "realized_effective_epochs": round(_realized_epochs(), 6),
                    "cooldown_start_realized_tokens": cooldown_start_realized_tokens,
                    "cooldown_trigger_reason": cooldown_trigger_reason,
                    "data_stream_cursor": _current_cursor().to_dict(),
                }
                assert_no_forbidden_infra_strings(paused_doc, label="flagship_paused_status")
                return paused_doc

        # Finalize complete Flagship Summary Receipt
        final_cursor = _current_cursor()
        if config.track == TRACK_A_ID and fork_manifest_record is None and paths.fork_manifest_path.is_file():
            fork_manifest_record = json.loads(paths.fork_manifest_path.read_text(encoding="utf-8"))

        final_realized_ep = round(_realized_epochs(), 6)
        mean_real_toks_per_step = round(
            float(branch_realized_tokens_seen) / float(max(1, completed_branch_steps)),
            3,
        )
        pad_waste_final = round(_padding_waste_fraction(), 6)
        total_wall_sec = round(_elapsed_total_wall(), 3)
        summary: dict[str, Any] = {
            "schema": expected_summary_schema,
            "status": "complete",
            "run_id": config.run_id,
            "track": config.track,
            "git_commit": prov["git_commit"],
            "config_sha256": prov["config_sha256"],
            "provenance": prov,
            "realized_tokens_seen": int(realized_tokens_seen),
            "realized_effective_epochs": final_realized_ep,
            "flagship_config": config.to_dict(),
            "wsd_bifurcation_plan": plan.to_dict(),
            "corpus_index_summary": {
                "track_id": active_index.track_id,
                "index_file": active_index_relpath,
                "index_sha256": active_index.index_sha256,
                "n_seq_shards": len(active_index.seq_shards),
                "n_struct3d_shards": len(active_index.struct3d_shards),
                "total_sequences": active_index.total_sequences,
                "total_sequence_tokens": active_index.total_sequence_tokens,
                "total_structures_3d": active_index.total_structures_3d,
                "total_residues_3d": active_index.total_residues_3d,
                "composition": active_index.payload.get("composition", {}),
            },
            "parameter_counts": param_counts,
            "optimizer_summary": opt_summary,
            "training_geometry": {
                "accounting_unit": "realized_non_pad_tokens",
                "world_size": int(ctx.world_size),
                "use_sequence_packing": bool(config.use_sequence_packing),
                "pack_max_tokens": int(config.pack_max_tokens),
                "target_global_real_tokens": int(eff_target_real_tokens),
                "per_rank_micro_batch": int(per_rank_micro),
                "grad_accum_steps": int(grad_accum),
                "effective_global_batch_samples": int(eff_global_samples),
                "global_batch_tokens_nominal": int(plan.spec.global_batch_tokens),
                "struct_batch_ratio": float(config.struct_batch_ratio),
                "n_3d_per_global_batch": int(sampler.n_3d_per_batch),
                "n_seq_per_global_batch": int(sampler.n_seq_per_batch),
                "branch_start_step": int(branch_start_step),
                "completed_branch_steps": int(completed_branch_steps),
                "final_global_step": int(global_step),
                "realized_tokens_seen": int(realized_tokens_seen),
                "branch_start_realized_tokens": int(branch_start_realized_tokens),
                "branch_realized_tokens_seen": int(branch_realized_tokens_seen),
                "realized_effective_epochs": final_realized_ep,
                "mean_realized_tokens_per_step": mean_real_toks_per_step,
                "realized_padded_slots_seen": int(realized_padded_slots_seen),
                "padding_waste_fraction": pad_waste_final,
                "open_ended_wsd_plateau": bool(plan.spec.open_ended_wsd_plateau),
                "fork_sealed": bool(fork_sealed),
                "cooldown_start_realized_tokens": cooldown_start_realized_tokens,
                "cooldown_tokens": _cooldown_tokens(),
                "cooldown_trigger_reason": cooldown_trigger_reason,
                "peak_lr": float(peak_lr),
            },
            "wsd_fork_artifact": fork_manifest_record if config.track == TRACK_A_ID else fork_source_meta,
            "final_data_stream_cursor": final_cursor.to_dict(),
            "online_guardrail": {
                "threshold_bits": ONLINE_DELTA_CAL_GUARDRAIL,
                "max_delta_cal_observed": float(max_delta_cal_observed),
                "guardrail_violated": bool(max_delta_cal_observed > ONLINE_DELTA_CAL_GUARDRAIL),
            },
            "milestones": milestones,
            "final_milestone": milestones[-1] if milestones else None,
            "last_train_loss": round(float(last_step_loss), 6),
            "wall_sec": total_wall_sec,
            "completed_utc": _now_utc_iso(),
        }
        assert_no_forbidden_infra_strings(summary, label=expected_summary_schema)

        if ctx.rank == 0:
            if keep_latest_checkpoint:
                _save_rolling_latest_ckpt()
            else:
                paths.latest_checkpoint_path.unlink(missing_ok=True)
                Path(f"{paths.latest_checkpoint_path}.sha256").unlink(missing_ok=True)
            write_json_with_sha256(paths.summary_path, summary)
            write_json_with_sha256(paths.run_receipt_path, summary)
            if paths.live_heartbeat_path.exists():
                paths.live_heartbeat_path.unlink(missing_ok=True)
                Path(f"{paths.live_heartbeat_path}.sha256").unlink(missing_ok=True)

        if ctx.is_distributed:
            dist.barrier()
        return summary
    finally:
        if step_log_fh is not None:
            step_log_fh.close()
        if is_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)



__all__ = [
    "FLAGSHIP_CHECKPOINT_SCHEMA",
    "FLAGSHIP_CONFIG_SCHEMA",
    "FLAGSHIP_LATEST_CHECKPOINT_FILENAME",
    "FLAGSHIP_PREEMPT_EXIT_CODE",
    "FLAGSHIP_TRACK_A_SUMMARY_SCHEMA",
    "FLAGSHIP_TRACK_B_SUMMARY_SCHEMA",
    "FlagshipConfig",
    "FlagshipPaths",
    "TRACK_A_SUMMARY_FILENAME",
    "TRACK_B_SUMMARY_FILENAME",
    "OPERATOR_STOP_FILENAME",
    "TRACK_B_BRANCH_MODES",
    "WSD_OPERATOR_TRIGGER_FILENAME",
    "evaluate_flagship_realized_token_lr_multiplier",
    "execute_flagship_run",
    "is_flagship_completed",
    "read_checkpoint_epoch",
    "resolve_flagship_batch_geometry",
    "resolve_flagship_paths",
    "retrieve_megacorpus_step_homologs",
]
