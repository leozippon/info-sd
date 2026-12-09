"""Multi-node / multi-GPU Stage-3 Dual-Track Pan-Modal Flagship Trainer (Track A Zero-Leakage & Track B Open-Comparable).

Executes single-shot Eq. (4) pan-modal flagship training across 1..128 DDP GPUs over zero-copy
`DualTrackCorpusIndex` + `IndexedPanModalDataset` + `StratifiedPanModalMegacorpusSampler`:
  - `track = "track_a_zero_leakage"`:
      Trains from step `1` to `plan.total_steps` under hybrid `MuonWithAdamW` + WSD schedule on
      `track_a_zero_leakage_index.json` (`40%` 4-atom 3D + `60%` superfamily-balanced sequences),
      atomically seals immutable `ckpt_wsd_bifurcation_fork.pt` (+ `.sha256` + cursor manifest) at
      `plan.bifurcation_step` (`75%` constant-`peak_lr` plateau, verified `lr_multiplier == 1.0`),
      continues Track A through cooldown to `plan.total_steps`, and writes
      `s3_5_track_a_zero_leakage_flagship_summary.json` (+ `.sha256`).
  - `track = "track_b_open_comparable"`:
      In `fork_from_track_a_wsd_plateau` mode, SHA-256-verifies and loads `ckpt_wsd_bifurcation_fork.pt`,
      transitions DataLoader deterministically onto `track_b_open_comparable_index.json`, runs
      `plan.track_b_branch_steps` (`plateau_adapt_steps` at `peak_lr` + `cooldown_steps` decay),
      and writes `s3_5_track_b_open_comparable_flagship_summary.json` (+ `.sha256`).
  - High-frequency Spot-safe `ckpt_latest.pt` (+ `.sha256`) every `checkpoint_every_steps` (`200`),
    every `checkpoint_interval_sec` (`180s`), and immediately on `SIGTERM` (`SystemExit(143)`),
    resuming with zero duplicate steps and monitoring online `Delta_cal <= 0.25 bits/res`.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import signal
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..distributed_eval import all_reduce_sum_f64
from ..memory_capacity.optimizers import set_optimizer_lr
from ..provenance import (
    collect_runtime_provenance,
    extract_recorded_config_sha256,
    verify_run_id_config_integrity,
)
from ..supply_demand.corpus import Stage2Bundle, atomic_write_json_with_sha256, sha256_file
from ..supply_demand.training import (
    DistributedContext,
    atomic_torch_save,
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
    load_verified_wsd_bifurcation_fork_checkpoint,
    save_atomic_wsd_bifurcation_fork_checkpoint,
)
from .evaluation import (
    FamilyHomologBank,
    evaluate_natural_panmodal_milestone,
    is_near_identical_homolog_tokens,
)
from .megacorpus import (
    StratifiedPanModalMegacorpusSampler,
    family_str_to_uint32,
)
from .models import PanModalArenaModel, count_arena_parameters
from .spec import (
    ARENA_OBJECTIVES,
    ONLINE_DELTA_CAL_GUARDRAIL,
    PAD_AA_ID,
    ArenaModelSpec,
    assert_no_forbidden_infra_strings,
)
from .training import (
    _atomic_write_sha256_sidecar,
    _is_verified_file_with_sha256,
    build_arena_optimizer,
    compute_arena_training_loss,
    resolve_step_objective_phase,
)

STAGE3_FLAGSHIP_CONFIG_SCHEMA: str = "panmodal_stage3_flagship_config"
STAGE3_FLAGSHIP_CHECKPOINT_SCHEMA: str = "panmodal_stage3_flagship_checkpoint"
STAGE3_MILESTONE_ARCHIVE_SCHEMA: str = "s3_5_stage3_flagship_milestone_archive"
STAGE3_TRACK_A_SUMMARY_SCHEMA: str = "s3_5_track_a_zero_leakage_flagship_summary"
STAGE3_TRACK_B_SUMMARY_SCHEMA: str = "s3_5_track_b_open_comparable_flagship_summary"

TRACK_A_SUMMARY_FILENAME: str = "s3_5_track_a_zero_leakage_flagship_summary.json"
TRACK_B_SUMMARY_FILENAME: str = "s3_5_track_b_open_comparable_flagship_summary.json"
STAGE3_LATEST_CHECKPOINT_FILENAME: str = "ckpt_latest.pt"
STAGE3_PREEMPT_EXIT_CODE: int = 143


def _format_milestone_token_checkpoint_filename(target_tokens: int) -> str:
    tok = max(1, int(target_tokens))
    if tok >= 1_000_000_000 and (tok % 1_000_000_000) == 0:
        return f"ckpt_tok_{tok // 1_000_000_000:03d}b.pt"
    if tok >= 1_000_000 and (tok % 1_000_000) == 0:
        return f"ckpt_tok_{tok // 1_000_000:04d}m.pt"
    return f"ckpt_tok_{tok:09d}.pt"


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _serialize_bifurcation_spec(spec: Stage3BifurcationSpec) -> dict[str, Any]:
    return {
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
    }


def _deserialize_bifurcation_spec(data: Mapping[str, Any]) -> Stage3BifurcationSpec:
    raw_ovr = data.get("track_b_branch_tokens_override")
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
    )


@dataclass(frozen=True)
class Stage3FlagshipConfig:
    """Portable, host-agnostic configuration contract for Stage-3 Dual-Track Pan-Modal Flagship runs."""

    run_id: str
    track: str
    model_spec: ArenaModelSpec
    bifurcation_spec: Stage3BifurcationSpec
    objective: str = "mlm_15"
    two_stage_mlm_fraction: float = 0.80
    struct_batch_ratio: float = 0.40
    micro_batch_size: int = 4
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
    checkpoint_every_steps: int = 200
    checkpoint_interval_sec: float = 180.0
    heartbeat_interval_sec: float = 30.0
    milestone_checkpoint_every_tokens: int = 0
    max_sampler_steps_per_epoch: int | None = None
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
        if int(self.checkpoint_every_steps) < 1:
            raise ValueError(f"checkpoint_every_steps must be >= 1, got {self.checkpoint_every_steps}")
        if float(self.checkpoint_interval_sec) <= 0.0:
            raise ValueError(f"checkpoint_interval_sec must be > 0, got {self.checkpoint_interval_sec}")
        if float(self.heartbeat_interval_sec) <= 0.0:
            raise ValueError(f"heartbeat_interval_sec must be > 0, got {self.heartbeat_interval_sec}")
        if int(self.milestone_checkpoint_every_tokens) < 0:
            raise ValueError(
                f"milestone_checkpoint_every_tokens must be >= 0, got {self.milestone_checkpoint_every_tokens}"
            )
        if self.max_sampler_steps_per_epoch is not None and int(self.max_sampler_steps_per_epoch) < 1:
            raise ValueError(
                f"max_sampler_steps_per_epoch must be >= 1 when specified, got {self.max_sampler_steps_per_epoch}"
            )
        if float(self.engram_weight_decay) < 0.0:
            default_ewd = (
                0.01
                if (
                    (
                        self.model_spec.is_bifurcated_flash2_isd_candidate
                        or self.model_spec.is_champion_fusion_isd_candidate
                    )
                    and self.model_spec.uses_engram
                )
                else 0.0
            )
            object.__setattr__(self, "engram_weight_decay", default_ewd)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": STAGE3_FLAGSHIP_CONFIG_SCHEMA,
            "run_id": self.run_id,
            "track": self.track,
            "model_spec": self.model_spec.to_dict(),
            "bifurcation_spec": _serialize_bifurcation_spec(self.bifurcation_spec),
            "objective": self.objective,
            "two_stage_mlm_fraction": float(self.two_stage_mlm_fraction),
            "struct_batch_ratio": float(self.struct_batch_ratio),
            "micro_batch_size": int(self.micro_batch_size),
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
            "seed": int(self.seed),
            "extra_tags": dict(self.extra_tags),
        }
        if int(self.milestone_checkpoint_every_tokens) > 0:
            payload["milestone_checkpoint_every_tokens"] = int(self.milestone_checkpoint_every_tokens)
        if self.max_sampler_steps_per_epoch is not None:
            payload["max_sampler_steps_per_epoch"] = int(self.max_sampler_steps_per_epoch)
        assert_no_forbidden_infra_strings(payload, label="Stage3FlagshipConfig")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Stage3FlagshipConfig:
        mspec = ArenaModelSpec.from_dict(data["model_spec"])
        bspec = _deserialize_bifurcation_spec(data["bifurcation_spec"])
        raw_plr = data.get("peak_lr_override")
        raw_max_sep = data.get("max_sampler_steps_per_epoch")
        return cls(
            run_id=str(data["run_id"]),
            track=str(data["track"]),
            model_spec=mspec,
            bifurcation_spec=bspec,
            objective=str(data.get("objective", "mlm_15")),
            two_stage_mlm_fraction=float(data.get("two_stage_mlm_fraction", 0.80)),
            struct_batch_ratio=float(data.get("struct_batch_ratio", 0.40)),
            micro_batch_size=int(data.get("micro_batch_size", 4)),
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
            checkpoint_every_steps=int(data.get("checkpoint_every_steps", 200)),
            checkpoint_interval_sec=float(data.get("checkpoint_interval_sec", 180.0)),
            heartbeat_interval_sec=float(data.get("heartbeat_interval_sec", 30.0)),
            milestone_checkpoint_every_tokens=int(data.get("milestone_checkpoint_every_tokens", 0)),
            max_sampler_steps_per_epoch=None if raw_max_sep is None else int(raw_max_sep),
            seed=int(data.get("seed", 20261207)),
            extra_tags=dict(data.get("extra_tags") or {}),
        )


@dataclass(frozen=True)
class Stage3FlagshipPaths:
    """Resolved output, checkpoint, fork, milestone archive, and heartbeat artifact paths for a Stage-3 flagship run."""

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


def resolve_stage3_flagship_paths(
    output_dir: Path | str,
    *,
    track: str,
    run_id: str,
    fork_checkpoint_filename: str = WSD_FORK_CHECKPOINT_FILENAME,
) -> Stage3FlagshipPaths:
    """Resolve canonical non-colliding Track A / Track B paths inside `output_dir`."""
    out_root = Path(output_dir)
    summary_name = TRACK_A_SUMMARY_FILENAME if track == TRACK_A_ID else TRACK_B_SUMMARY_FILENAME
    ckpt_root = out_root / "checkpoints"
    track_ckpt_dir = ckpt_root / track
    return Stage3FlagshipPaths(
        output_root=out_root,
        summary_path=out_root / summary_name,
        run_receipt_path=out_root / "runs" / f"{run_id}.json",
        checkpoints_root=ckpt_root,
        fork_checkpoint_path=ckpt_root / fork_checkpoint_filename,
        fork_manifest_path=ckpt_root / WSD_FORK_MANIFEST_FILENAME,
        track_checkpoint_dir=track_ckpt_dir,
        latest_checkpoint_path=track_ckpt_dir / STAGE3_LATEST_CHECKPOINT_FILENAME,
        milestones_dir=out_root / "milestones",
        live_heartbeat_path=out_root / "live" / f"{run_id}.live.json",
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


def is_stage3_flagship_completed(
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
                f"Stage-3 summary config_sha256 collision at {summary_path}: "
                f"recorded={rec_sha} != current={expected_config_sha256}"
            )
    if doc.get("schema") != expected_schema or doc.get("status") != "complete":
        return False
    if required_fork_checkpoint is not None and not _is_verified_file_with_sha256(required_fork_checkpoint):
        return False
    return True


def evaluate_stage3_step_lr_multiplier(
    plan: Stage3BifurcationPlan,
    *,
    track: str,
    global_step_1based: int,
    branch_local_step_1based: int,
    cooldown_schedule: str = "cosine",
) -> tuple[float, bool]:
    """Compute `(lr_multiplier, in_cooldown)` for 1-based step on Track A or Track B."""
    min_r = float(plan.spec.min_lr_ratio)

    def _decay_factor(progress: float) -> float:
        p = min(1.0, max(0.0, float(progress)))
        if cooldown_schedule == "linear":
            return min_r + (1.0 - min_r) * (1.0 - p)
        cosine = 0.5 * (1.0 + math.cos(math.pi * p))
        return min_r + (1.0 - min_r) * cosine

    if track == TRACK_A_ID:
        s = max(1, min(int(plan.total_steps), int(global_step_1based)))
        if plan.warmup_steps > 0 and s <= plan.warmup_steps:
            return float(s) / float(plan.warmup_steps), False
        if s <= plan.plateau_end_step or plan.track_a_cooldown_steps <= 0:
            return 1.0, False
        prog = float(s - plan.plateau_end_step) / float(plan.track_a_cooldown_steps)
        return _decay_factor(prog), True

    loc = max(1, min(int(plan.track_b_branch_steps), int(branch_local_step_1based)))
    if plan.spec.track_b_mode == "from_scratch_full_budget":
        if plan.track_b_warmup_steps > 0 and loc <= plan.track_b_warmup_steps:
            return float(loc) / float(plan.track_b_warmup_steps), False
        plat_end = plan.track_b_branch_steps - plan.track_b_cooldown_steps
        if loc <= plat_end or plan.track_b_cooldown_steps <= 0:
            return 1.0, False
        prog = float(loc - plat_end) / float(plan.track_b_cooldown_steps)
        return _decay_factor(prog), True

    if loc <= plan.track_b_plateau_adapt_steps or plan.track_b_cooldown_steps <= 0:
        return 1.0, False
    prog = float(loc - plan.track_b_plateau_adapt_steps) / float(plan.track_b_cooldown_steps)
    return _decay_factor(prog), True


def resolve_stage3_batch_geometry(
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
    max_homologs: int,
    k_homologs: int | None,
    homolog_mode: str,
    bundle_u32_homolog_bank: FamilyHomologBank | None,
    global_step: int,
    acc_i: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Stateless, Spot-resume-deterministic superfamily homolog retrieval for a micro-batch."""
    if homolog_mode == "none":
        return None, None
    k_use = int(k_homologs if k_homologs is not None else max_homologs)
    if k_use <= 0:
        return None, None

    bsz, padded_len = targets_aa.shape
    tok_np = targets_aa.detach().cpu().numpy().astype(np.int64)
    val_np = valid_mask.detach().cpu().numpy().astype(np.bool_)
    fam_np = family_ids.detach().cpu().numpy().astype(np.int64)
    row_seqs = [tok_np[i, : int(val_np[i].sum())] for i in range(bsz)]

    hom_buf = np.full((bsz, k_use, padded_len), PAD_AA_ID, dtype=np.int64)
    hom_val = np.zeros((bsz, k_use), dtype=np.bool_)
    any_valid = False

    bundle_ids_t: torch.Tensor | None = None
    bundle_val_t: torch.Tensor | None = None
    if homolog_mode in ("auto", "bundle") and bundle_u32_homolog_bank is not None:
        gks = [str(int(f)) if int(f) > 0 else "" for f in fam_np.tolist()]
        canon_ids = [abs(int(iid)) + int(global_step) * 17 + int(acc_i) for iid in item_ids]
        bundle_ids_t, bundle_val_t = bundle_u32_homolog_bank.retrieve_batch(
            gks,
            padded_len=padded_len,
            device=torch.device("cpu"),
            exclude_sequences=row_seqs,
            canonical_item_ids=canon_ids,
            k_homologs=k_use,
            seed=int(seed) + int(global_step),
        )

    b_ids_np = bundle_ids_t.numpy() if bundle_ids_t is not None else None
    b_val_np = bundle_val_t.numpy() if bundle_val_t is not None else None

    for r_i in range(bsz):
        fid = int(fam_np[r_i])
        if fid <= 0:
            continue
        q_seq = row_seqs[r_i]
        cands: list[np.ndarray] = []

        if homolog_mode in ("auto", "within_batch"):
            for r_j in range(bsz):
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
                take = min(padded_len, int(arr.shape[0]))
                if take > 0:
                    hom_buf[r_i, slot_j, :take] = arr[:take]
                    hom_val[r_i, slot_j] = True
                    any_valid = True

        # Top up remaining empty slots from Stage2Bundle homolog bank if available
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


def _open_positioned_sampler_iterator(
    sampler: StratifiedPanModalMegacorpusSampler,
    *,
    base_sampler_epoch: int,
    completed_branch_steps: int,
) -> tuple[int, Iterator[list[int]]]:
    """Position `sampler` deterministically at `completed_branch_steps` with zero duplicate batches."""
    steps_per_ep = max(1, len(sampler))
    cur_ep = int(base_sampler_epoch) + (int(completed_branch_steps) // steps_per_ep)
    skip_in_ep = int(completed_branch_steps) % steps_per_ep
    sampler.set_epoch(cur_ep)
    it = iter(sampler)
    for _ in range(skip_in_ep):
        next(it)
    return cur_ep, it


def execute_stage3_flagship_run(
    config: Stage3FlagshipConfig,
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
    """Execute Stage-3 Dual-Track Pan-Modal Flagship training across 1..128 DDP GPUs (or CPU)."""
    t_invoc_start = time.perf_counter()
    if ctx is None:
        ctx = setup_distributed()

    paths = resolve_stage3_flagship_paths(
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
        ):
            d_p.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    expected_summary_schema = (
        STAGE3_TRACK_A_SUMMARY_SCHEMA if config.track == TRACK_A_ID else STAGE3_TRACK_B_SUMMARY_SCHEMA
    )
    prov = collect_runtime_provenance(config)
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
    if is_stage3_flagship_completed(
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

    eff_global_samples, per_rank_micro, grad_accum = resolve_stage3_batch_geometry(
        config.bifurcation_spec.global_batch_samples,
        config.micro_batch_size,
        ctx.world_size,
    )
    plan_spec = Stage3BifurcationSpec(
        total_tokens=config.bifurcation_spec.total_tokens,
        global_batch_tokens=config.bifurcation_spec.global_batch_tokens,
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
    )
    plan = build_wsd_bifurcation_plan(
        plan_spec,
        track_a_index=track_a_index,
        track_b_index=track_b_index,
    )

    dataset = IndexedPanModalDataset(active_index)
    active_corpus_tokens = max(1, dataset.total_seq_tokens + dataset.total_3d_residues)

    # Optional zero-leakage Stage2Bundle for online milestone evaluation & superfamily homolog bank
    nat_bundle: Stage2Bundle | None = None
    eval_homolog_bank: FamilyHomologBank | None = None
    bundle_u32_homolog_bank: FamilyHomologBank | None = None
    if natural_bundle_dir is not None:
        nat_bundle = Stage2Bundle(natural_bundle_dir)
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

    peak_lr = compute_peak_lr(
        config.model_spec.base_lr,
        eff_global_samples,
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
        active_rng_seed = int(plan.spec.seed)
        base_sampler_epoch = 0
        forked_from_step: int | None = None
    else:
        branch_start_step = int(plan.track_b_start_step)
        target_branch_steps = int(plan.track_b_branch_steps)
        active_rng_seed = int(getattr(plan, "track_b_fork_rng_seed", plan.track_b_entry_cursor.rng_seed))
        base_sampler_epoch = int(plan.track_b_entry_cursor.epoch)
        forked_from_step = (
            int(plan.bifurcation_step) if plan.spec.track_b_mode == "fork_from_track_a_wsd_plateau" else None
        )

    global_step = branch_start_step
    completed_branch_steps = 0
    sampler_branch_step_offset = 0
    realized_tokens_seen = 0
    prior_wall_sec = 0.0
    milestones: list[dict[str, Any]] = []
    max_delta_cal_observed = 0.0
    fork_manifest_record: dict[str, Any] | None = None
    steady_init_meta: dict[str, Any] | None = None
    ms_tok_interval = max(0, int(config.milestone_checkpoint_every_tokens))
    last_saved_ms_bucket = 0

    resumed_from_latest = False
    if paths.latest_checkpoint_path.is_file():
        if not _is_verified_file_with_sha256(paths.latest_checkpoint_path):
            raise RuntimeError(
                f"Corrupt or unsealed rolling checkpoint {paths.latest_checkpoint_path} (.sha256 mismatch)"
            )
        ckpt = torch.load(paths.latest_checkpoint_path, map_location=ctx.device, weights_only=False)
        if not isinstance(ckpt, dict) or ckpt.get("schema") != STAGE3_FLAGSHIP_CHECKPOINT_SCHEMA:
            raise RuntimeError(f"Invalid checkpoint schema in {paths.latest_checkpoint_path}")
        if ckpt.get("track") != config.track:
            raise RuntimeError(
                f"Track mismatch in {paths.latest_checkpoint_path}: got {ckpt.get('track')!r}, expected {config.track!r}"
            )
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = int(ckpt["global_step"])
        completed_branch_steps = int(ckpt["completed_branch_steps"])
        realized_tokens_seen = int(ckpt.get("realized_tokens_seen", 0))
        prior_wall_sec = float(ckpt.get("prior_wall_sec", 0.0))
        milestones = list(ckpt.get("milestones") or [])
        max_delta_cal_observed = float(ckpt.get("max_delta_cal_observed", 0.0))
        fork_source_meta = ckpt.get("fork_source_meta")
        fork_manifest_record = ckpt.get("fork_manifest_record")
        steady_init_meta = ckpt.get("steady_init_meta")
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
        saved_cursor = DataStreamCursorState.from_dict(ckpt["data_stream_cursor"])
        if saved_cursor.global_step != global_step or saved_cursor.active_track_id != config.track:
            raise RuntimeError(
                f"Inconsistent DataStreamCursorState in {paths.latest_checkpoint_path}: "
                f"cursor.global_step={saved_cursor.global_step} vs global_step={global_step}"
            )
        resumed_from_latest = True

    if not resumed_from_latest and init_from_steady_checkpoint is not None:
        steady_p = Path(init_from_steady_checkpoint)
        if not _is_verified_file_with_sha256(steady_p):
            raise RuntimeError(f"Missing or unverified steady-state checkpoint (.sha256 required): {steady_p}")
        steady_ckpt = torch.load(steady_p, map_location=ctx.device, weights_only=False)
        if not isinstance(steady_ckpt, dict) or steady_ckpt.get("schema") != STAGE3_FLAGSHIP_CHECKPOINT_SCHEMA:
            raise RuntimeError(f"Invalid Stage-3 checkpoint schema in {steady_p}")
        raw_model.load_state_dict(steady_ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in steady_ckpt and steady_ckpt["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(steady_ckpt["optimizer_state_dict"])
            set_optimizer_lr(optimizer, peak_lr, peak_lr=peak_lr)
        global_step = int(steady_ckpt["global_step"])
        completed_branch_steps = int(steady_ckpt.get("completed_branch_steps", global_step - branch_start_step))
        realized_tokens_seen = int(steady_ckpt.get("realized_tokens_seen", 0))
        prior_wall_sec = float(steady_ckpt.get("prior_wall_sec", 0.0))
        milestones = list(steady_ckpt.get("milestones") or [])
        max_delta_cal_observed = float(steady_ckpt.get("max_delta_cal_observed", 0.0))
        if completed_branch_steps >= target_branch_steps:
            raise ValueError(
                f"init_from_steady_checkpoint step {completed_branch_steps} >= target_branch_steps {target_branch_steps}"
            )
        lr_next, cd_next = evaluate_stage3_step_lr_multiplier(
            plan,
            track=config.track,
            global_step_1based=branch_start_step + completed_branch_steps + 1,
            branch_local_step_1based=completed_branch_steps + 1,
            cooldown_schedule=config.cooldown_schedule,
        )
        if not allow_steady_init_into_cooldown and (cd_next or abs(float(lr_next) - 1.0) > 1e-6):
            raise RuntimeError(
                f"Steady-state continuation at step {global_step + 1} would leave WSD plateau "
                f"(lr_mult={lr_next:.6f}, in_cooldown={cd_next}); adjust warmup/cooldown or set allow_steady_init_into_cooldown."
            )
        prev_s_state = steady_ckpt.get("sampler_state") or {}
        base_sampler_epoch = int(prev_s_state.get("sampler_epoch", 0)) + 1
        sampler_branch_step_offset = int(completed_branch_steps)
        if ms_tok_interval > 0:
            last_saved_ms_bucket = int(realized_tokens_seen) // ms_tok_interval
        steady_init_meta = {
            "source_checkpoint_file": steady_p.name,
            "source_checkpoint_sha256": sha256_file(steady_p),
            "source_run_id": steady_ckpt.get("run_id"),
            "resumed_global_step": int(global_step),
            "resumed_realized_tokens_seen": int(realized_tokens_seen),
        }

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
            map_location=str(ctx.device),
        )
        fork_meta = fork_payload["wsd_bifurcation"]
        recorded_bif_step = int(fork_meta["bifurcation_step"])
        recorded_lr_mult = float(fork_meta["lr_multiplier_at_bifurcation"])
        if recorded_bif_step != int(plan.bifurcation_step):
            raise RuntimeError(
                f"Fork checkpoint bifurcation_step={recorded_bif_step} != plan.bifurcation_step={plan.bifurcation_step}"
            )
        if abs(recorded_lr_mult - 1.0) > 1e-9:
            raise RuntimeError(
                f"Fork checkpoint lr_multiplier_at_bifurcation={recorded_lr_mult} != 1.0 (must lie on WSD peak plateau)"
            )
        raw_model.load_state_dict(fork_payload["model_state_dict"], strict=True)
        if "optimizer_state_dict" in fork_payload and fork_payload["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(fork_payload["optimizer_state_dict"])
        global_step = recorded_bif_step
        branch_start_step = recorded_bif_step
        completed_branch_steps = 0
        realized_tokens_seen = int(fork_payload.get("realized_tokens_seen", b_entry_cursor.consumed_tokens))
        max_delta_cal_observed = float(fork_payload.get("max_delta_cal_observed", 0.0))
        active_rng_seed = int(b_entry_cursor.rng_seed)
        base_sampler_epoch = int(b_entry_cursor.epoch)
        forked_from_step = recorded_bif_step
        fork_source_meta = {
            "fork_checkpoint_file": resolved_fork_p.name,
            "fork_checkpoint_sha256": sha256_file(resolved_fork_p),
            "forked_from_track_a_run_id": fork_payload.get("run_id"),
            "bifurcation_step": recorded_bif_step,
            "lr_multiplier_at_bifurcation": recorded_lr_mult,
            "track_b_entry_cursor": b_entry_cursor.to_dict(),
        }

    if resumed_from_latest and isinstance(s_state, dict) and "steps_per_sampler_epoch" in s_state:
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
    sampler = StratifiedPanModalMegacorpusSampler(
        dataset,  # type: ignore[arg-type]
        global_batch_size=eff_global_samples,
        p_3d_batch_ratio=config.struct_batch_ratio,
        num_replicas=ctx.world_size,
        rank=ctx.rank,
        steps_per_epoch=sampler_steps_override,
        max_per_family_per_epoch=config.max_per_family_per_epoch,
        dark_keep_fraction=config.dark_keep_fraction,
        length_bucket_window=config.length_bucket_window,
        seed=active_rng_seed,
    )
    steps_per_sampler_epoch = max(1, len(sampler))
    cur_sampler_epoch, batch_iter = _open_positioned_sampler_iterator(
        sampler,
        base_sampler_epoch=base_sampler_epoch,
        completed_branch_steps=max(0, completed_branch_steps - sampler_branch_step_offset),
    )

    if ctx.is_distributed:
        ddp_kwargs: dict[str, Any] = {"find_unused_parameters": False}
        if ctx.device.type == "cuda":
            ddp_kwargs["device_ids"] = [ctx.local_rank]
            ddp_kwargs["output_device"] = ctx.local_rank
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
        )
        return DataStreamCursorState(
            epoch=int(cur_sampler_epoch),
            shard_cursor=int(cur.shard_cursor),
            sample_offset=int(cur.sample_offset),
            global_step=int(global_step),
            consumed_tokens=int(cur.consumed_tokens),
            active_track_id=config.track,
            active_index_relpath=active_index_relpath,
            active_index_sha256=active_index.index_sha256,
            rng_seed=int(active_rng_seed),
            forked_from_track_a_step=forked_from_step,
        )

    last_heartbeat_t = time.monotonic()
    last_ckpt_t = time.monotonic()
    last_step_loss = 0.0
    last_lr_mult = 1.0
    in_step_mutation = False
    sigterm_pending = False

    def _elapsed_total_wall() -> float:
        return float(prior_wall_sec + (time.perf_counter() - t_invoc_start))

    def _write_live_heartbeat(phase_name: str) -> None:
        nonlocal last_heartbeat_t
        if ctx.rank != 0:
            return
        cur_c = _current_cursor()
        hb = {
            "run_id": config.run_id,
            "track": config.track,
            "arch_family": config.model_spec.arch_family,
            "scale_tier": config.model_spec.scale_tier,
            "global_step": int(global_step),
            "target_final_step": int(target_final_step),
            "completed_branch_steps": int(completed_branch_steps),
            "target_branch_steps": int(target_branch_steps),
            "consumed_tokens": int(cur_c.consumed_tokens),
            "realized_tokens_seen": int(realized_tokens_seen),
            "lr_multiplier": round(float(last_lr_mult), 6),
            "active_phase": phase_name,
            "last_train_loss": round(float(last_step_loss), 5),
            "max_delta_cal_observed": round(float(max_delta_cal_observed), 6),
            "guardrail_violated": bool(max_delta_cal_observed > ONLINE_DELTA_CAL_GUARDRAIL),
            "data_stream_cursor": cur_c.to_dict(),
            "updated_utc": _now_utc_iso(),
        }
        assert_no_forbidden_infra_strings(hb, label="stage3_live_heartbeat")
        atomic_write_json_with_sha256(paths.live_heartbeat_path, hb)
        last_heartbeat_t = time.monotonic()

    def _build_stage3_ckpt_payload(kind: str) -> dict[str, Any]:
        cur_c = _current_cursor()
        return {
            "schema": STAGE3_FLAGSHIP_CHECKPOINT_SCHEMA,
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
            "last_saved_milestone_bucket": int(last_saved_ms_bucket),
            "prior_wall_sec": _elapsed_total_wall(),
            "data_stream_cursor": cur_c.to_dict(),
            "sampler_state": {
                "base_sampler_epoch": int(base_sampler_epoch),
                "sampler_epoch": int(cur_sampler_epoch),
                "steps_per_sampler_epoch": int(steps_per_sampler_epoch),
                "sampler_branch_step_offset": int(sampler_branch_step_offset),
                "active_rng_seed": int(active_rng_seed),
            },
            "steady_init_meta": steady_init_meta,
            "fork_source_meta": fork_source_meta,
            "fork_manifest_record": fork_manifest_record,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "milestones": list(milestones),
            "max_delta_cal_observed": float(max_delta_cal_observed),
        }

    def _save_rolling_latest_ckpt() -> None:
        nonlocal last_ckpt_t
        if ctx.rank == 0:
            ckpt_payload = _build_stage3_ckpt_payload("rolling_latest")
            atomic_torch_save(paths.latest_checkpoint_path, ckpt_payload)
            _atomic_write_sha256_sidecar(paths.latest_checkpoint_path)
        last_ckpt_t = time.monotonic()

    def _archive_standalone_milestone_json(
        ms_entry: Mapping[str, Any],
        *,
        sparse_ckpt_stem: str | None = None,
    ) -> None:
        if ctx.rank != 0:
            return
        doc = {
            "schema": STAGE3_MILESTONE_ARCHIVE_SCHEMA,
            "run_id": config.run_id,
            "track": config.track,
            "git_commit": prov["git_commit"],
            "config_sha256": prov["config_sha256"],
            "global_step": int(ms_entry["global_step"]),
            "realized_tokens_seen": int(ms_entry["realized_tokens_seen"]),
            "consumed_tokens": int(ms_entry["consumed_tokens"]),
            "milestone": dict(ms_entry),
            "archived_utc": _now_utc_iso(),
        }
        assert_no_forbidden_infra_strings(doc, label="stage3_milestone_archive")
        step_json = paths.milestones_dir / f"{config.run_id}_step_{int(ms_entry['global_step']):07d}.json"
        atomic_write_json_with_sha256(step_json, doc)
        if sparse_ckpt_stem is not None:
            tok_json = paths.milestones_dir / f"{config.track}_{sparse_ckpt_stem}.json"
            atomic_write_json_with_sha256(tok_json, doc)

    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigterm = signal.getsignal(signal.SIGTERM) if is_main_thread else None

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal sigterm_pending
        sigterm_pending = True
        if not in_step_mutation:
            _save_rolling_latest_ckpt()
            raise SystemExit(STAGE3_PREEMPT_EXIT_CODE)

    if is_main_thread:
        signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        steps_executed_this_call = 0
        while completed_branch_steps < target_branch_steps:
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
            lr_mult, step_in_cooldown = evaluate_stage3_step_lr_multiplier(
                plan,
                track=config.track,
                global_step_1based=next_global_step,
                branch_local_step_1based=next_branch_step,
                cooldown_schedule=config.cooldown_schedule,
            )
            cur_lr = float(peak_lr) * float(lr_mult)
            set_optimizer_lr(optimizer, cur_lr, peak_lr=peak_lr)
            phase = resolve_step_objective_phase(
                next_global_step,
                plan.total_steps,
                objective=config.objective,
                two_stage_mlm_fraction=config.two_stage_mlm_fraction,
            )

            optimizer.zero_grad(set_to_none=True)
            accum_loss_val = 0.0
            local_step_tokens = 0

            for acc_i in range(grad_accum):
                sub_ids = rank_item_ids[acc_i * per_rank_micro : (acc_i + 1) * per_rank_micro]
                batch = dataset.collate_batch(
                    sub_ids,
                    max_len=config.model_spec.max_seq_len,
                    pad_aa_id=PAD_AA_ID,
                    device=ctx.device,
                )
                tgt_t = batch["targets_aa"]
                val_t = batch["valid_mask"]
                local_step_tokens += int(val_t.sum().item())

                has_any_3d = bool(batch["has_3d"].any().item()) and config.model_spec.supports_3d_conditioning
                coords_ncaco_t = batch["coords_ncaco"] if has_any_3d else None
                coords_xyz_t = batch["coords_xyz"] if has_any_3d else None
                z1_t = batch["z1_targets"] if (has_any_3d and need_discrete_z1) else None

                hom_ids_t: torch.Tensor | None = None
                hom_val_t: torch.Tensor | None = None
                hom_pre_sampled = False
                flash_k_keep: int | None = None
                if config.model_spec.supports_homolog_conditioning and config.homolog_mode != "none":
                    if config.model_spec.uses_flash_cross_homolog and not (
                        config.model_spec.is_bifurcated_flash2_isd_candidate
                        or config.model_spec.is_champion_fusion_isd_candidate
                    ):
                        hom_pre_sampled = True
                        step_rng = np.random.Generator(
                            np.random.PCG64([int(config.seed), int(next_global_step), int(acc_i), 0x7F4A7C15])
                        )
                        if float(step_rng.random()) >= float(config.model_spec.p_homolog_drop):
                            flash_k_keep = int(
                                step_rng.integers(1, max(1, int(config.model_spec.max_homologs)) + 1)
                            )
                    if (not hom_pre_sampled) or (flash_k_keep is not None):
                        hom_ids_t, hom_val_t = retrieve_megacorpus_step_homologs(
                            dataset,
                            sub_ids,
                            tgt_t,
                            val_t,
                            batch["family_ids"],
                            max_homologs=config.model_spec.max_homologs,
                            k_homologs=flash_k_keep,
                            homolog_mode=config.homolog_mode,
                            bundle_u32_homolog_bank=bundle_u32_homolog_bank,
                            global_step=next_global_step,
                            acc_i=acc_i,
                            seed=config.seed,
                            device=ctx.device,
                        )

                sync_ctx = (
                    model.no_sync()
                    if (ctx.is_distributed and isinstance(model, DDP) and acc_i < grad_accum - 1)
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
                        homolog_pre_sampled=hom_pre_sampled,
                        lr_scale=lr_mult,
                        in_cooldown=step_in_cooldown,
                        precision=config.precision,
                        is_distributed=ctx.is_distributed,
                    )
                    (loss / float(grad_accum)).backward()
                    accum_loss_val += step_m["loss_total"] / float(grad_accum)

            if ctx.is_distributed:
                red_stats = all_reduce_sum_f64([accum_loss_val, float(local_step_tokens)], device=ctx.device)
                step_loss_global = float(red_stats[0]) / float(ctx.world_size)
                step_tokens_global = int(round(float(red_stats[1])))
            else:
                step_loss_global = float(accum_loss_val)
                step_tokens_global = int(local_step_tokens)

            in_step_mutation = True
            try:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
                optimizer.step()
                raw_model.step_moe_router_biases(sync_ddp=ctx.is_distributed)

                global_step = next_global_step
                completed_branch_steps = next_branch_step
                realized_tokens_seen += step_tokens_global
                last_step_loss = step_loss_global
                last_lr_mult = float(lr_mult)
                steps_executed_this_call += 1

                # Immutable Track A WSD 75% plateau bifurcation fork seal
                if config.track == TRACK_A_ID and global_step == plan.bifurcation_step:
                    if abs(float(lr_mult) - 1.0) > 1e-9:
                        raise RuntimeError(
                            f"WSD plateau invariant violated at bifurcation_step={global_step}: lr_mult={lr_mult} != 1.0"
                        )
                    a_fork_cursor = _current_cursor()
                    if ctx.rank == 0 and not _is_verified_file_with_sha256(paths.fork_checkpoint_path):
                        fork_state_payload = {
                            "schema": STAGE3_FLAGSHIP_CHECKPOINT_SCHEMA,
                            "checkpoint_kind": "wsd_bifurcation_fork",
                            "run_id": config.run_id,
                            "track": TRACK_A_ID,
                            "config_sha256": prov["config_sha256"],
                            "provenance": prov,
                            "flagship_config": config.to_dict(),
                            "global_step": int(global_step),
                            "completed_branch_steps": int(completed_branch_steps),
                            "realized_tokens_seen": int(realized_tokens_seen),
                            "lr_multiplier_at_fork": float(lr_mult),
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
                    if ctx.is_distributed:
                        dist.barrier()
            finally:
                in_step_mutation = False

            if sigterm_pending:
                _save_rolling_latest_ckpt()
                raise SystemExit(STAGE3_PREEMPT_EXIT_CODE)

            # Sparse token-interval milestone checkpoint trigger (e.g. every 25B realized tokens)
            crossed_ms_bucket: int | None = None
            if ms_tok_interval > 0:
                cur_ms_bucket = int(realized_tokens_seen) // ms_tok_interval
                if cur_ms_bucket > last_saved_ms_bucket:
                    crossed_ms_bucket = cur_ms_bucket

            # Online milestone DDP evaluation on zero-leakage Stage2Bundle + marginal slope & Delta_cal guardrail
            is_eval_step = (
                (completed_branch_steps % int(config.eval_every_steps)) == 0
                or completed_branch_steps == target_branch_steps
                or crossed_ms_bucket is not None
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
                eff_ep = float(cur_c_eval.consumed_tokens) / float(active_corpus_tokens)
                realized_ep = float(realized_tokens_seen) / float(active_corpus_tokens)
                realized_seq_ep = (
                    float(realized_tokens_seen)
                    * (1.0 - float(config.struct_batch_ratio))
                    / float(max(1, dataset.total_seq_tokens))
                )
                prev_ms = milestones[-1] if milestones else None
                d_univ_dt: float | None = None
                d_spec_dt: float | None = None
                d_univ_de: float | None = None
                d_spec_de: float | None = None
                if prev_ms is not None:
                    dt_steps = int(global_step) - int(prev_ms["global_step"])
                    if dt_steps > 0:
                        d_univ_dt = (
                            float(ms_rec["delta_h_univ_cal"]) - float(prev_ms["delta_h_univ_cal"])
                        ) / float(dt_steps)
                        d_spec_dt = (
                            float(ms_rec["delta_h_spec_cal"]) - float(prev_ms["delta_h_spec_cal"])
                        ) / float(dt_steps)
                    de_ep = eff_ep - float(prev_ms.get("effective_epochs_equiv", 0.0))
                    if de_ep > 1e-12:
                        d_univ_de = (
                            float(ms_rec["delta_h_univ_cal"]) - float(prev_ms["delta_h_univ_cal"])
                        ) / de_ep
                        d_spec_de = (
                            float(ms_rec["delta_h_spec_cal"]) - float(prev_ms["delta_h_spec_cal"])
                        ) / de_ep

                ms_rec.update(
                    {
                        "global_step": int(global_step),
                        "branch_step": int(completed_branch_steps),
                        "track_id": config.track,
                        "lr_multiplier": float(lr_mult),
                        "train_step_loss": float(last_step_loss),
                        "consumed_tokens": int(cur_c_eval.consumed_tokens),
                        "realized_tokens_seen": int(realized_tokens_seen),
                        "effective_epochs_equiv": eff_ep,
                        "realized_epochs_equiv": realized_ep,
                        "realized_sequence_epochs_equiv": realized_seq_ep,
                        "d_delta_h_univ_cal_dt": d_univ_dt,
                        "d_delta_h_spec_cal_dt": d_spec_dt,
                        "d_delta_h_univ_cal_dE": d_univ_de,
                        "d_delta_h_spec_cal_dE": d_spec_de,
                    }
                )
                in_step_mutation = True
                try:
                    max_delta_cal_observed = max(max_delta_cal_observed, float(ms_rec["Delta_cal"]))
                    sparse_stem: str | None = None
                    if crossed_ms_bucket is not None:
                        last_saved_ms_bucket = int(crossed_ms_bucket)
                        ms_ckpt_name = _format_milestone_token_checkpoint_filename(
                            int(crossed_ms_bucket) * ms_tok_interval
                        )
                        sparse_stem = Path(ms_ckpt_name).stem
                        ms_rec["milestone_checkpoint_file"] = ms_ckpt_name
                        milestones.append(ms_rec)
                        if ctx.rank == 0:
                            ms_ckpt_p = paths.track_checkpoint_dir / ms_ckpt_name
                            atomic_torch_save(ms_ckpt_p, _build_stage3_ckpt_payload("sparse_token_milestone"))
                            _atomic_write_sha256_sidecar(ms_ckpt_p)
                            ms_rec["milestone_checkpoint_sha256"] = sha256_file(ms_ckpt_p)
                    else:
                        milestones.append(ms_rec)
                    _archive_standalone_milestone_json(ms_rec, sparse_ckpt_stem=sparse_stem)
                    _write_live_heartbeat(phase)
                    _save_rolling_latest_ckpt()
                finally:
                    in_step_mutation = False
                if ctx.is_distributed and crossed_ms_bucket is not None:
                    dist.barrier()
                if sigterm_pending:
                    raise SystemExit(STAGE3_PREEMPT_EXIT_CODE)
            elif crossed_ms_bucket is not None:
                in_step_mutation = True
                try:
                    last_saved_ms_bucket = int(crossed_ms_bucket)
                    ms_ckpt_name = _format_milestone_token_checkpoint_filename(
                        int(crossed_ms_bucket) * ms_tok_interval
                    )
                    if ctx.rank == 0:
                        ms_ckpt_p = paths.track_checkpoint_dir / ms_ckpt_name
                        atomic_torch_save(ms_ckpt_p, _build_stage3_ckpt_payload("sparse_token_milestone"))
                        _atomic_write_sha256_sidecar(ms_ckpt_p)
                    _save_rolling_latest_ckpt()
                finally:
                    in_step_mutation = False
                if ctx.is_distributed:
                    dist.barrier()
                if sigterm_pending:
                    raise SystemExit(STAGE3_PREEMPT_EXIT_CODE)

            # High-frequency step & wall-clock Spot checkpointing + live heartbeat
            now_mono = time.monotonic()
            need_step_ckpt = (completed_branch_steps % int(config.checkpoint_every_steps)) == 0
            need_time_ckpt_local = (now_mono - last_ckpt_t) >= float(config.checkpoint_interval_sec)
            if ctx.is_distributed:
                flag_t = torch.tensor(
                    [1 if (ctx.rank == 0 and (need_step_ckpt or need_time_ckpt_local)) else 0],
                    dtype=torch.int64,
                    device=ctx.device,
                )
                dist.broadcast(flag_t, src=0)
                should_save_ckpt = bool(flag_t.item() > 0)
            else:
                should_save_ckpt = bool(need_step_ckpt or need_time_ckpt_local)

            if should_save_ckpt and not (nat_bundle is not None and is_eval_step):
                in_step_mutation = True
                try:
                    _save_rolling_latest_ckpt()
                finally:
                    in_step_mutation = False
                if sigterm_pending:
                    raise SystemExit(STAGE3_PREEMPT_EXIT_CODE)

            if (now_mono - last_heartbeat_t) >= float(config.heartbeat_interval_sec):
                _write_live_heartbeat(phase)

            if (
                stop_after_steps is not None
                and steps_executed_this_call >= int(stop_after_steps)
                and completed_branch_steps < target_branch_steps
            ):
                in_step_mutation = True
                try:
                    _save_rolling_latest_ckpt()
                    _write_live_heartbeat(phase)
                finally:
                    in_step_mutation = False
                if ctx.is_distributed:
                    dist.barrier()
                paused_doc = {
                    "schema": expected_summary_schema,
                    "status": "paused",
                    "run_id": config.run_id,
                    "track": config.track,
                    "global_step": int(global_step),
                    "completed_branch_steps": int(completed_branch_steps),
                    "target_branch_steps": int(target_branch_steps),
                    "data_stream_cursor": _current_cursor().to_dict(),
                }
                assert_no_forbidden_infra_strings(paused_doc, label="stage3_paused_status")
                return paused_doc

        # Finalize complete Stage-3 Flagship Summary Receipt
        final_cursor = _current_cursor()
        if config.track == TRACK_A_ID and fork_manifest_record is None and paths.fork_manifest_path.is_file():
            fork_manifest_record = json.loads(paths.fork_manifest_path.read_text(encoding="utf-8"))

        total_wall_sec = round(_elapsed_total_wall(), 3)
        summary: dict[str, Any] = {
            "schema": expected_summary_schema,
            "status": "complete",
            "run_id": config.run_id,
            "track": config.track,
            "git_commit": prov["git_commit"],
            "config_sha256": prov["config_sha256"],
            "provenance": prov,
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
                "world_size": int(ctx.world_size),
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
            atomic_write_json_with_sha256(paths.summary_path, summary)
            atomic_write_json_with_sha256(paths.run_receipt_path, summary)
            if paths.live_heartbeat_path.exists():
                paths.live_heartbeat_path.unlink(missing_ok=True)
                Path(f"{paths.live_heartbeat_path}.sha256").unlink(missing_ok=True)

        if ctx.is_distributed:
            dist.barrier()
        return summary
    finally:
        if is_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


__all__ = [
    "STAGE3_FLAGSHIP_CHECKPOINT_SCHEMA",
    "STAGE3_FLAGSHIP_CONFIG_SCHEMA",
    "STAGE3_LATEST_CHECKPOINT_FILENAME",
    "STAGE3_PREEMPT_EXIT_CODE",
    "STAGE3_TRACK_A_SUMMARY_SCHEMA",
    "STAGE3_TRACK_B_SUMMARY_SCHEMA",
    "Stage3FlagshipConfig",
    "Stage3FlagshipPaths",
    "TRACK_A_SUMMARY_FILENAME",
    "TRACK_B_SUMMARY_FILENAME",
    "TRACK_B_BRANCH_MODES",
    "evaluate_stage3_step_lr_multiplier",
    "execute_stage3_flagship_run",
    "is_stage3_flagship_completed",
    "resolve_stage3_batch_geometry",
    "resolve_stage3_flagship_paths",
    "retrieve_megacorpus_step_homologs",
]
