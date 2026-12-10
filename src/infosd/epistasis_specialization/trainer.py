"""Spot-Resilient Multi-Mutant Epistasis Specialization Trainer (Step 1–Step 3).

Supports:
  - `--pool-type {pure_random,hetero_synthetic,natural,panmodal_corpus}` (`panmodal_corpus` continues over the
    sealed flagship corpus index through `corpus_reader.open_specialization_corpus`)
  - `--train-mode {from_scratch,midtrain_from_wsd_fork,continue_from_flagship}` (`continue_from_flagship`
    rebuilds the parent from a flagship checkpoint path alone, see `parent_checkpoint.load_parent_model`)
  - A branch budget in realized non-pad tokens, as a fraction of the parent's token count at the fork point
  - High-frequency atomic checkpointing (`checkpoint_interval_sec = 60.0` + every epoch)
  - POSIX `SIGTERM` / `SIGINT` Spot preemption trap with exact mid-epoch step-level resume
  - Online `Delta_cal <= 0.25 bits/res` calibration guardrail
  - Provenance-stamped & SHA-256-verified run receipts (`assert_no_forbidden_infra_strings`,
    `collect_runtime_provenance`, `verify_run_id_config_integrity`, `write_json_with_sha256`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import signal
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from ..distributed_eval import (
    all_reduce_sum_f64,
    build_canonical_batches,
    compute_distributed_temperature_calibrated_bits,
    gather_indexed_objects,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..memory_capacity.optimizers import (
    DEFAULT_MUON_MOMENTUM,
    DEFAULT_MUON_NS_STEPS,
    MuonWithAdamW,
    set_optimizer_lr,
)
from ..panmodal_arena.evaluation import (
    FamilyHomologBank,
    _collate_packed_slice,
    evaluate_natural_panmodal_milestone,
    evaluate_pure_random_track,
    extract_e_gen_and_window,
    fit_hill_saturation_curve,
    unwrap_arena_model,
)
from ..panmodal_arena.milestone_eval import MilestoneCheckpoint
from ..panmodal_arena.models import PanModalArenaModel, count_arena_parameters
from ..panmodal_arena.spec import (
    ArenaModelSpec,
    LN2,
    LOG2_20,
    MASK_AA_ID,
    ONLINE_DELTA_CAL_GUARDRAIL,
    PAD_AA_ID,
    VOCAB_AA,
    exact_arena_param_breakdown,
)
from ..core.io import assert_no_forbidden_infra_strings, write_json_with_sha256
from ..provenance import (
    collect_runtime_provenance,
    extract_recorded_config_sha256,
    verify_run_id_config_integrity,
)
from ..supply_demand.corpus import NaturalBundle, sha256_file
from ..supply_demand.training import (
    PREEMPT_EXIT_CODE,
    DistributedContext,
    atomic_torch_save,
    compute_lr,
    compute_peak_lr,
    compute_warmup_steps,
    setup_distributed,
)
from ..synthetic_pool.dataset import PureRandomMultiTrackDataset
from ..synthetic_pool.hetero_benchmark import (
    HeteroSplitDataset,
    HeteroSyntheticBenchmarkStore,
    HeteroSyntheticEvalSuite,
    collate_hetero_padded_batch,
)
from .corpus_reader import SpecializationCorpus
from .parent_checkpoint import load_parent_model, parent_fork_provenance, read_parent_checkpoint
from .protocol import (
    CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL,
    EpistasisObjectiveConfig,
    apply_continuous_moe_routing,
    compute_epistasis_step_loss,
    evaluate_epistasis_ledger_ddp,
    score_multimutant_eq5,
)
from ..core.notation import load_infosd_json

EPISTASIS_RUN_RECEIPT_SCHEMA: str = "epistasis_specialization_run_receipt"
EPISTASIS_CHECKPOINT_SCHEMA: str = "epistasis_specialization_checkpoint"
EPISTASIS_WSD_FORK_SCHEMA: str = "epistasis_wsd_fork_checkpoint"

EPISTASIS_POOL_TYPES: tuple[str, ...] = ("pure_random", "hetero_synthetic", "natural", "panmodal_corpus")

# Bucket-view gradients, as the flagship trainer wraps its replica (`panmodal_arena/flagship.py`): without it DDP
# keeps a second fp32 gradient copy of the whole model. A continuation trains the same model at the same scale, so
# the two must not drift apart (`tests/epistasis_specialization/test_distributed_wrapper.py`).
DDP_GRADIENT_AS_BUCKET_VIEW: bool = True

# The branch budget and every token number in a continuation receipt count realized non-pad tokens, the unit the
# flagship's `realized_tokens_seen` is written in.
BRANCH_TOKEN_ACCOUNTING_UNIT: str = "realized_non_pad_tokens"
BRANCH_BUDGET_STOP_REASON: str = "branch_token_budget_reached"
SCHEDULE_STOP_REASON: str = "schedule_completed"
EPISTASIS_TRAIN_MODES: tuple[str, ...] = ("from_scratch", "midtrain_from_wsd_fork", "continue_from_flagship")
# Modes that keep training an already-trained model and therefore take the reduced mid-training learning rate.
EPISTASIS_MIDTRAIN_MODES: tuple[str, ...] = ("midtrain_from_wsd_fork", "continue_from_flagship")


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class EpistasisRunSpec:
    """Serializable run contract for Multi-Mutant Epistasis Step 1–3 training & evaluation."""

    run_id: str
    pool_type: str  # "pure_random" | "hetero_synthetic" | "natural" | "panmodal_corpus"
    model_spec: ArenaModelSpec
    train_mode: str = "from_scratch"  # "from_scratch" | "midtrain_from_wsd_fork" | "continue_from_flagship"
    fork_checkpoint_name: str | None = None
    objective_cfg: EpistasisObjectiveConfig = field(default_factory=EpistasisObjectiveConfig)
    epochs: int = 12
    milestone_epochs: tuple[int, ...] = (2, 4, 8, 12)
    global_batch_size: int = 64
    micro_batch_size: int = 32
    optimizer: str = "muon"  # "muon" | "adamw"
    muon_lr: float = 0.02
    weight_decay: float = 0.01
    engram_weight_decay: float = -1.0
    lr_schedule: str = "wsd"  # "wsd" | "cosine"
    cooldown_fraction: float = 0.20
    midtrain_lr_scale: float = 0.50
    # Length of the continuation as a fraction of the parent's realized non-pad tokens at the fork point, which is
    # read from the parent checkpoint; `None` lets the epoch schedule alone end the run.
    branch_token_fraction: float | None = None
    precision: str = "bf16"  # "bf16" | "fp32"
    checkpoint_interval_sec: float = 60.0
    eval_track: str = "pure_seq"
    max_eval_sequences: int = 64
    seed: int = 20261208
    # Pure-random pool sizing
    capacity_ratio: float = 1.0
    pure_random_n_sequences: int | None = None
    # Natural subset arm
    natural_arm_id: str = "M500"
    extra_tags: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        assert_no_forbidden_infra_strings(self.run_id, label="run_id")
        if self.pool_type not in EPISTASIS_POOL_TYPES:
            raise ValueError(f"Unsupported pool_type {self.pool_type!r}; expected {EPISTASIS_POOL_TYPES}")
        if self.train_mode not in EPISTASIS_TRAIN_MODES:
            raise ValueError(f"Unsupported train_mode {self.train_mode!r}; expected {EPISTASIS_TRAIN_MODES}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if float(self.checkpoint_interval_sec) <= 0.0:
            raise ValueError(f"checkpoint_interval_sec must be > 0, got {self.checkpoint_interval_sec}")
        if self.branch_token_fraction is not None:
            frac = float(self.branch_token_fraction)
            if not (frac == frac and 0.0 < frac <= 1.0):
                raise ValueError(
                    f"branch_token_fraction must be a fraction in (0, 1] of the parent's realized tokens, got {frac}"
                )
            if self.train_mode != "continue_from_flagship":
                raise ValueError(
                    "branch_token_fraction needs train_mode='continue_from_flagship': the parent's realized token "
                    f"count is read from its checkpoint, which train_mode={self.train_mode!r} does not have"
                )
        if self.fork_checkpoint_name is not None:
            clean_name = Path(str(self.fork_checkpoint_name)).name
            assert_no_forbidden_infra_strings(clean_name, label="fork_checkpoint_name")
            object.__setattr__(self, "fork_checkpoint_name", clean_name)
        if float(self.engram_weight_decay) < 0.0:
            default_ewd = (
                0.01
                if (self.model_spec.is_champion_fusion_isd_candidate and self.model_spec.uses_engram)
                else 0.0
            )
            object.__setattr__(self, "engram_weight_decay", default_ewd)
        # An explicitly empty `milestone_epochs` requests no milestone evaluation at all; any non-empty request
        # always includes the final epoch.
        requested = {int(e) for e in self.milestone_epochs}
        ms = (
            ()
            if not requested
            else tuple(sorted({e for e in requested if 1 <= e <= int(self.epochs)} | {int(self.epochs)}))
        )
        object.__setattr__(self, "milestone_epochs", ms)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "run_id": self.run_id,
            "pool_type": self.pool_type,
            "model_spec": self.model_spec.to_dict(),
            "train_mode": self.train_mode,
            "fork_checkpoint_name": self.fork_checkpoint_name,
            "objective_cfg": self.objective_cfg.to_dict(),
            "epochs": int(self.epochs),
            "milestone_epochs": [int(e) for e in self.milestone_epochs],
            "global_batch_size": int(self.global_batch_size),
            "micro_batch_size": int(self.micro_batch_size),
            "optimizer": self.optimizer,
            "muon_lr": float(self.muon_lr),
            "weight_decay": float(self.weight_decay),
            "engram_weight_decay": float(self.engram_weight_decay),
            "lr_schedule": self.lr_schedule,
            "cooldown_fraction": float(self.cooldown_fraction),
            "midtrain_lr_scale": float(self.midtrain_lr_scale),
            "branch_token_fraction": (
                float(self.branch_token_fraction) if self.branch_token_fraction is not None else None
            ),
            "precision": self.precision,
            "checkpoint_interval_sec": float(self.checkpoint_interval_sec),
            "eval_track": self.eval_track,
            "max_eval_sequences": int(self.max_eval_sequences),
            "seed": int(self.seed),
            "capacity_ratio": float(self.capacity_ratio),
            "pure_random_n_sequences": (
                int(self.pure_random_n_sequences) if self.pure_random_n_sequences is not None else None
            ),
            "natural_arm_id": self.natural_arm_id,
            "extra_tags": dict(self.extra_tags),
        }
        assert_no_forbidden_infra_strings(payload, label="EpistasisRunSpec")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpistasisRunSpec:
        mspec = ArenaModelSpec.from_dict(data["model_spec"])
        obj_cfg = EpistasisObjectiveConfig.from_dict(data.get("objective_cfg") or {})
        return cls(
            run_id=str(data["run_id"]),
            pool_type=str(data["pool_type"]),
            model_spec=mspec,
            train_mode=str(data.get("train_mode", "from_scratch")),
            fork_checkpoint_name=(
                str(data["fork_checkpoint_name"]) if data.get("fork_checkpoint_name") is not None else None
            ),
            objective_cfg=obj_cfg,
            epochs=int(data.get("epochs", 12)),
            milestone_epochs=tuple(int(e) for e in data.get("milestone_epochs", (2, 4, 8, 12))),
            global_batch_size=int(data.get("global_batch_size", 64)),
            micro_batch_size=int(data.get("micro_batch_size", 32)),
            optimizer=str(data.get("optimizer", "muon")),
            muon_lr=float(data.get("muon_lr", 0.02)),
            weight_decay=float(data.get("weight_decay", 0.01)),
            engram_weight_decay=float(data.get("engram_weight_decay", -1.0)),
            lr_schedule=str(data.get("lr_schedule", "wsd")),
            cooldown_fraction=float(data.get("cooldown_fraction", 0.20)),
            midtrain_lr_scale=float(data.get("midtrain_lr_scale", 0.50)),
            branch_token_fraction=(
                float(data["branch_token_fraction"]) if data.get("branch_token_fraction") is not None else None
            ),
            precision=str(data.get("precision", "bf16")),
            checkpoint_interval_sec=float(data.get("checkpoint_interval_sec", 60.0)),
            eval_track=str(data.get("eval_track", "pure_seq")),
            max_eval_sequences=int(data.get("max_eval_sequences", 64)),
            seed=int(data.get("seed", 20261208)),
            capacity_ratio=float(data.get("capacity_ratio", 1.0)),
            pure_random_n_sequences=(
                int(data["pure_random_n_sequences"])
                if data.get("pure_random_n_sequences") is not None
                else None
            ),
            natural_arm_id=str(data.get("natural_arm_id", "M500")),
            extra_tags=dict(data.get("extra_tags") or {}),
        )


def build_flagship_fork_epistasis_run_spec(
    *,
    run_id: str,
    model_spec: ArenaModelSpec,
    fork_checkpoint_name: str,
    pool_type: str = "natural",
    natural_arm_id: str = "M2000",
    epochs: int = 4,
    milestone_epochs: Sequence[int] | None = None,
    global_batch_size: int = 64,
    micro_batch_size: int = 32,
    optimizer: str = "muon",
    muon_lr: float = 0.02,
    weight_decay: float = 0.01,
    cooldown_fraction: float = 0.25,
    midtrain_lr_scale: float = 0.50,
    precision: str = "bf16",
    eval_track: str = "joint_3d_homolog",
    max_eval_sequences: int = 64,
    seed: int = 20261208,
) -> EpistasisRunSpec:
    """Build the canonical flagship-fork WSD bifurcation specialization schedule (`L0_50MLM15_PureGeom`).

    Enforces `50%` standard `MLM-15%` + `50%` `L0_PureGeom` `(0, 15%]` with full-strength
    `aux_geom` supervision and strictly disables deprecated `L2 / L3a / L3b` perturbations.
    """
    eff_ms = (
        tuple(int(e) for e in milestone_epochs)
        if milestone_epochs is not None
        else (max(1, int(epochs) // 2), int(epochs))
    )
    return EpistasisRunSpec(
        run_id=run_id,
        pool_type=pool_type,
        model_spec=model_spec,
        train_mode="midtrain_from_wsd_fork",
        fork_checkpoint_name=fork_checkpoint_name,
        objective_cfg=EpistasisObjectiveConfig.converged_flagship_fork_recipe(),
        epochs=int(epochs),
        milestone_epochs=eff_ms,
        global_batch_size=int(global_batch_size),
        micro_batch_size=int(micro_batch_size),
        optimizer=optimizer,
        muon_lr=float(muon_lr),
        weight_decay=float(weight_decay),
        lr_schedule="wsd",
        cooldown_fraction=float(cooldown_fraction),
        midtrain_lr_scale=float(midtrain_lr_scale),
        precision=precision,
        eval_track=eval_track,
        max_eval_sequences=int(max_eval_sequences),
        seed=int(seed),
        natural_arm_id=natural_arm_id,
        extra_tags={"canonical_flagship_fork_recipe": CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL},
    )


def build_parent_continuation_run_spec(
    *,
    run_id: str,
    parent_checkpoint: Path | str,
    branch_token_fraction: float,
    pool_type: str = "panmodal_corpus",
    epochs: int = 1,
    milestone_epochs: Sequence[int] = (),
    global_batch_size: int = 64,
    micro_batch_size: int = 32,
    optimizer: str = "muon",
    muon_lr: float = 0.02,
    weight_decay: float = 0.01,
    cooldown_fraction: float = 0.25,
    midtrain_lr_scale: float = 0.50,
    precision: str = "bf16",
    eval_track: str = "joint_3d_homolog",
    max_eval_sequences: int = 64,
    seed: int = 20261208,
    natural_arm_id: str = "M2000",
) -> tuple[EpistasisRunSpec, MilestoneCheckpoint]:
    """The run contract of a continuation of `parent_checkpoint`, with the parent's own model spec.

    The spec is read off the checkpoint (`parent_checkpoint.read_parent_checkpoint`), never re-solved from an
    architecture family and a scale tier, so a continuation cannot be configured for a model the weights do not
    belong to. `branch_token_fraction` sizes the continuation against the parent's realized tokens at the fork
    point. Returns the run spec together with the parent identity it was built from.
    """
    parent = read_parent_checkpoint(parent_checkpoint)
    spec = EpistasisRunSpec(
        run_id=run_id,
        pool_type=pool_type,
        model_spec=parent.model_spec,
        train_mode="continue_from_flagship",
        fork_checkpoint_name=Path(parent_checkpoint).name,
        branch_token_fraction=float(branch_token_fraction),
        objective_cfg=EpistasisObjectiveConfig.converged_flagship_fork_recipe(),
        epochs=int(epochs),
        milestone_epochs=tuple(int(e) for e in milestone_epochs),
        global_batch_size=int(global_batch_size),
        micro_batch_size=int(micro_batch_size),
        optimizer=optimizer,
        muon_lr=float(muon_lr),
        weight_decay=float(weight_decay),
        lr_schedule="wsd",
        cooldown_fraction=float(cooldown_fraction),
        midtrain_lr_scale=float(midtrain_lr_scale),
        precision=precision,
        eval_track=eval_track,
        max_eval_sequences=int(max_eval_sequences),
        seed=int(seed),
        natural_arm_id=natural_arm_id,
        extra_tags={"canonical_flagship_fork_recipe": CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL},
    )
    return spec, parent


def is_epistasis_run_completed(
    runs_dir: Path,
    run_id: str,
    *,
    expected_config_sha256: str | None = None,
    expected_epochs: int | None = None,
    expected_milestone_epochs: Sequence[int] | None = None,
) -> bool:
    """Return True iff `<runs_dir>/<run_id>.json` matches `.sha256`, `status == 'complete'`, and final epoch/milestone completed."""
    json_path = Path(runs_dir) / f"{run_id}.json"
    sha_path = json_path.with_name(f"{json_path.name}.sha256")
    if not (json_path.is_file() and sha_path.is_file()):
        return False
    parts = sha_path.read_text(encoding="utf-8").strip().split()
    if not parts or parts[0] != sha256_file(json_path):
        return False
    try:
        doc = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(doc, dict):
        return False
    if expected_config_sha256 is not None:
        rec_sha = extract_recorded_config_sha256(doc)
        if rec_sha is not None and rec_sha != expected_config_sha256:
            raise RuntimeError(
                f"run_id collision detected for {run_id!r}: existing receipt {json_path} records "
                f"config_sha256={rec_sha} != current config_sha256={expected_config_sha256}."
            )
    if doc.get("schema") != EPISTASIS_RUN_RECEIPT_SCHEMA or doc.get("status") != "complete":
        return False

    budget = doc.get("branch_token_budget")
    if isinstance(budget, Mapping) and bool(budget.get("reached")):
        return True  # the branch budget, not the epoch schedule, ended this run

    doc_spec = doc.get("run_spec")
    req_epochs: int | None = int(expected_epochs) if expected_epochs is not None else None
    if req_epochs is None and isinstance(doc_spec, Mapping) and doc_spec.get("epochs") is not None:
        req_epochs = int(doc_spec["epochs"])
    if req_epochs is not None and int(doc.get("completed_epoch", -1)) != req_epochs:
        return False

    req_ms: set[int] = set()
    if expected_milestone_epochs is not None:
        req_ms = {int(e) for e in expected_milestone_epochs}
    elif isinstance(doc_spec, Mapping) and isinstance(doc_spec.get("milestone_epochs"), Sequence):
        req_ms = {int(e) for e in doc_spec["milestone_epochs"]}
    if req_epochs is not None and req_epochs in req_ms:
        ms_list = doc.get("milestones")
        if not isinstance(ms_list, list) or not any(
            isinstance(m, Mapping) and int(m.get("epoch", -1)) == req_epochs for m in ms_list
        ):
            return False

    return True


def save_wsd_fork_checkpoint(
    dest_path: Path | str,
    model: nn.Module,
    *,
    source_run_id: str = "pretrain_wsd_steady",
    epoch: int = 0,
    global_step: int = 0,
    wsd_phase_fraction: float = 0.75,
) -> dict[str, Any]:
    """Save a canonical `.wsd_fork.pt` steady-state checkpoint (`70%-80%` WSD phase) for Mid-Training."""
    raw = unwrap_arena_model(model)
    out_p = Path(dest_path)
    assert_no_forbidden_infra_strings(source_run_id, label="source_run_id")
    payload = {
        "schema": EPISTASIS_WSD_FORK_SCHEMA,
        "source_run_id": str(source_run_id),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "wsd_phase_fraction": float(wsd_phase_fraction),
        "model_spec": raw.spec.to_dict(),
        "model_state_dict": raw.state_dict(),
        "created_utc": _now_utc_iso(),
    }
    atomic_torch_save(out_p, payload)
    return {
        "file_name": out_p.name,
        "sha256": sha256_file(out_p),
        "wsd_phase_fraction": float(wsd_phase_fraction),
    }


def load_wsd_fork_weights(
    model: nn.Module,
    fork_checkpoint_path: Path | str,
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Load pre-trained WSD steady-state weights into `PanModalArenaModel` with strict shape verification."""
    raw = unwrap_arena_model(model)
    cp = Path(fork_checkpoint_path)
    if not cp.is_file():
        raise FileNotFoundError(f"WSD fork checkpoint not found at {cp}")

    map_loc = device if device is not None else "cpu"
    ckpt = torch.load(cp, map_location=map_loc, weights_only=False)
    if isinstance(ckpt, Mapping):
        if "model_spec" in ckpt and isinstance(ckpt["model_spec"], Mapping):
            src_fam = str(ckpt["model_spec"].get("arch_family", ""))
            if src_fam and src_fam != raw.spec.arch_family:
                raise ValueError(
                    f"WSD fork arch_family mismatch: checkpoint has {src_fam!r}, target model has {raw.spec.arch_family!r}"
                )
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        raise RuntimeError(f"Invalid WSD fork checkpoint payload type {type(ckpt).__name__} at {cp}")

    cleaned_sd: dict[str, Any] = {}
    for k, v in state_dict.items():
        clean_k = str(k)
        for pfx in ("module.", "_orig_mod."):
            if clean_k.startswith(pfx):
                clean_k = clean_k[len(pfx) :]
        cleaned_sd[clean_k] = v

    raw.load_state_dict(cleaned_sd, strict=True)
    return {
        "fork_checkpoint_name": cp.name,
        "fork_checkpoint_sha256": sha256_file(cp),
        "source_schema": str(ckpt.get("schema", "raw_state_dict")) if isinstance(ckpt, Mapping) else "raw",
        "source_epoch": int(ckpt.get("completed_epoch", ckpt.get("epoch", 0))) if isinstance(ckpt, Mapping) else 0,
        "source_global_step": int(ckpt.get("global_step", 0)) if isinstance(ckpt, Mapping) else 0,
    }


def _is_muon_eligible_param(name: str, param: nn.Parameter) -> bool:
    if param.ndim != 2:
        return False
    lname = name.lower()
    excluded = (
        "tok_emb",
        "compound_emb",
        "z1_emb",
        "hom_role_emb",
        "prosst_pair_bias",
        "engram_embed",
        "compact_engram",
        "lookup",
        "attnres_queries",
        "attnres_gates",
        "router",
        "experts.",
        "expert_w12",
        "expert_w3",
        "lm_head",
        "compound_head",
        "z1_head",
        "aux_head",
        "final_burial_head",
        "se3_reader",
    )
    return not any(tok in lname for tok in excluded)


def build_epistasis_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "muon",
    peak_lr: float,
    muon_lr: float = 0.02,
    weight_decay: float = 0.01,
    engram_weight_decay: float = 0.0,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, dict[str, int]]:
    """Build hybrid Muon (Newton-Schulz 5 on 2D dense trunk) + AdamW optimizer without touching `panmodal_arena/training.py`."""
    raw = unwrap_arena_model(model)
    spec = raw.spec
    opt_key = str(optimizer_name).strip().lower()
    if opt_key not in ("muon", "adamw"):
        raise ValueError(f"Unsupported optimizer {optimizer_name!r}; expected 'muon' or 'adamw'")

    width_scale = min(1.0, math.sqrt(512.0 / float(max(1, spec.d_model))))
    eff_muon_lr = float(muon_lr) * width_scale

    engram_params: list[nn.Parameter] = []
    muon_params: list[nn.Parameter] = []
    adamw_decay: list[nn.Parameter] = []
    adamw_nodecay: list[nn.Parameter] = []

    for name, param in raw.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if "engram_embed" in lname:
            engram_params.append(param)
        elif opt_key == "muon" and _is_muon_eligible_param(name, param):
            muon_params.append(param)
        elif param.ndim >= 2 and not any(
            tok in lname
            for tok in ("router", "attnres_", "hom_role_emb")
        ):
            adamw_decay.append(param)
        else:
            adamw_nodecay.append(param)

    summary = {
        "n_params_muon": int(sum(p.numel() for p in muon_params)),
        "n_params_engram": int(sum(p.numel() for p in engram_params)),
        "n_params_adamw_decay": int(sum(p.numel() for p in adamw_decay)),
        "n_params_adamw_no_decay": int(sum(p.numel() for p in adamw_nodecay)),
    }

    if opt_key == "adamw" or not muon_params:
        groups: list[dict[str, Any]] = []
        if adamw_decay or muon_params:
            groups.append(
                {
                    "params": [*muon_params, *adamw_decay],
                    "weight_decay": float(weight_decay),
                    "peak_lr": float(peak_lr),
                }
            )
        if engram_params:
            groups.append(
                {
                    "params": engram_params,
                    "weight_decay": float(engram_weight_decay),
                    "peak_lr": float(peak_lr),
                }
            )
        if adamw_nodecay:
            groups.append(
                {
                    "params": adamw_nodecay,
                    "weight_decay": 0.0,
                    "peak_lr": float(peak_lr),
                }
            )
        return (
            torch.optim.AdamW(
                groups,
                lr=float(peak_lr),
                betas=(0.9, 0.95),
                eps=1.0e-8,
                fused=(device.type == "cuda"),
            ),
            summary,
        )

    m_groups: list[dict[str, Any]] = [
        {
            "params": muon_params,
            "use_muon": True,
            "lr": eff_muon_lr,
            "peak_lr": eff_muon_lr,
            "momentum": DEFAULT_MUON_MOMENTUM,
            "nesterov": True,
            "ns_steps": DEFAULT_MUON_NS_STEPS,
            "weight_decay": float(weight_decay),
        }
    ]
    if engram_params:
        m_groups.append(
            {
                "params": engram_params,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": float(engram_weight_decay),
            }
        )
    if adamw_decay:
        m_groups.append(
            {
                "params": adamw_decay,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": float(weight_decay),
            }
        )
    if adamw_nodecay:
        m_groups.append(
            {
                "params": adamw_nodecay,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": 0.0,
            }
        )
    opt = MuonWithAdamW(
        m_groups,
        lr=float(peak_lr),
        muon_lr=eff_muon_lr,
        weight_decay=float(weight_decay),
    )
    return opt, summary


@torch.no_grad()
def evaluate_pure_random_epistasis_milestone(
    model: nn.Module,
    dataset: PureRandomMultiTrackDataset,
    *,
    epoch: int,
    objective_cfg: EpistasisObjectiveConfig,
    batch_size: int = 64,
    precision: str = "bf16",
    max_eval_sequences: int = 1024,
    eval_seed: int = 20261208,
) -> dict[str, Any]:
    """Evaluate both exact Eq. (2) `(0, 15%]` capacity and `MLM-15%` reference on `pure_random`."""
    raw_model = unwrap_arena_model(model)
    param_counts = count_arena_parameters(raw_model)
    was_tr = raw_model.training
    raw_model.eval()
    dev = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (str(precision).lower() == "bf16" and dev.type == "cuda")
        else contextlib.nullcontext()
    )

    n_corpus_seq = len(dataset)
    seq_len = 256
    d_corpus_tokens = float(n_corpus_seq * seq_len)
    n_eval = min(int(n_corpus_seq), int(max_eval_sequences))

    batches = build_canonical_batches(n_eval, batch_size)
    my_batches = stripe_canonical_batches(batches, ctx.rank, ctx.world_size)

    local_eq2_seq_nll_sum = 0.0
    local_eq2_seq_cnt = 0.0

    try:
        for cb in my_batches:
            idxs = cb.indices
            bsz = int(idxs.shape[0])
            seqs_np = np.stack([dataset.get_row_numpy(int(i))["seq"] for i in idxs], axis=0).astype(np.int64)
            tgt_t = torch.from_numpy(seqs_np).to(device=dev, dtype=torch.long)
            val_t = torch.ones((bsz, seq_len), dtype=torch.bool, device=dev)

            k_b = max(1, int(math.floor(float(objective_cfg.max_mask_fraction) * float(seq_len))))
            # 2 stratified draws across (0, 15%] with exact 1/m_b per-sequence Eq. (2) weighting
            for d_i in range(2):
                mask_np = np.zeros((bsz, seq_len), dtype=np.bool_)
                m_vec = np.zeros(bsz, dtype=np.int64)
                for r_i, s_idx in enumerate(idxs.tolist()):
                    r_rng = np.random.Generator(
                        np.random.PCG64([int(eval_seed), int(s_idx), int(d_i), 0x3C6EF372])
                    )
                    m_b = int(r_rng.integers(1, k_b + 1))
                    chosen = r_rng.choice(seq_len, size=m_b, replace=False)
                    mask_np[r_i, chosen] = True
                    m_vec[r_i] = m_b
                mask_t = torch.from_numpy(mask_np).to(device=dev, dtype=torch.bool)
                inp_t = torch.where(mask_t, torch.full_like(tgt_t, MASK_AA_ID), tgt_t)
                with ac_ctx:
                    out = raw_model(inp_t, val_t)
                nll_all = F.cross_entropy(
                    out.aa_logits.reshape(-1, VOCAB_AA).float(),
                    tgt_t.reshape(-1),
                    reduction="none",
                ).view(bsz, seq_len).to(torch.float64)
                for r_i in range(bsz):
                    seq_nll = float(nll_all[r_i, mask_t[r_i]].sum().item()) / float(m_vec[r_i])
                    local_eq2_seq_nll_sum += seq_nll
                    local_eq2_seq_cnt += 1.0

        mlm_ref = evaluate_pure_random_track(
            raw_model,
            dataset,
            batch_size=batch_size,
            precision=precision,
            max_eval_sequences=n_eval,
            mlm_num_draws=1,
            eval_seed=eval_seed,
        )
    finally:
        if was_tr:
            raw_model.train()

    red = all_reduce_sum_f64([local_eq2_seq_nll_sum, local_eq2_seq_cnt], device=dev)
    h_eq2 = float((red[0] / max(1.0, red[1])) / LN2)
    mem_eq2_bpr = max(0.0, float(LOG2_20 - h_eq2))
    tot_mem_eq2 = d_corpus_tokens * mem_eq2_bpr
    p_total = float(param_counts["P_total"])
    p_active = float(param_counts["P_active"])

    return {
        "epoch": int(epoch),
        "H_train_eq2_bits_per_res": h_eq2,
        "memorized_eq2_bits_per_res": mem_eq2_bpr,
        "c_total_bpp_eq2": tot_mem_eq2 / max(1.0, p_total),
        "c_active_bpp_eq2": tot_mem_eq2 / max(1.0, p_active),
        "H_train_mlm15_bits_per_res": float(mlm_ref["H_train_bits_per_res"]),
        "c_total_bpp": float(mlm_ref["c_total_bpp"]),
        "c_active_bpp": float(mlm_ref["c_active_bpp"]),
        "masked_token_acc_mlm15": float(mlm_ref["masked_token_acc"]),
        "corpus_tokens": d_corpus_tokens,
        "Delta_cal": 0.0,
        "guardrail_violated": False,
    }


@torch.no_grad()
def _score_hetero_split_eq2_ddp(
    raw_model: PanModalArenaModel,
    split_ds: HeteroSplitDataset,
    *,
    max_mask_fraction: float = 0.15,
    max_sequences: int = 64,
    batch_size: int = 32,
    precision: str = "bf16",
    collect_logits: bool = True,
    eval_seed: int = 20261208,
) -> tuple[float, dict[str, float] | None]:
    """DDP Eq. (2) `(0, 15%]` `1/m_b`-weighted holdout scorer on a `HeteroSplitDataset`."""
    dev = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (str(precision).lower() == "bf16" and dev.type == "cuda")
        else contextlib.nullcontext()
    )

    n_tot = int(split_ds.n_sequences)
    if n_tot > int(max_sequences):
        order_idx = np.linspace(0, n_tot - 1, int(max_sequences), dtype=np.int64)
    else:
        order_idx = np.arange(n_tot, dtype=np.int64)

    batches = build_canonical_batches(int(order_idx.size), batch_size, order_idx=order_idx)
    my_batches = stripe_canonical_batches(batches, ctx.rank, ctx.world_size)

    local_weighted_nll = 0.0
    local_weight_sum = 0.0
    lg_chunks: list[torch.Tensor] = []
    tg_chunks: list[torch.Tensor] = []
    w_chunks: list[torch.Tensor] = []

    for cb in my_batches:
        idxs = cb.indices
        items = [split_ds[int(i)] for i in idxs.tolist()]
        col = collate_hetero_padded_batch(items, pad_token_id=PAD_AA_ID, pad_z1_id=-1)
        tgt_t = col["seq"].to(device=dev, dtype=torch.long)
        val_t = col["valid_mask"].to(device=dev, dtype=torch.bool)
        bsz, padded_t = tgt_t.shape
        lens = col["lengths"].tolist()

        mask_np = np.zeros((bsz, padded_t), dtype=np.bool_)
        w_np = np.zeros((bsz, padded_t), dtype=np.float32)
        for r_i, (s_idx, l_b) in enumerate(zip(idxs.tolist(), lens)):
            lb = int(l_b)
            if lb <= 0:
                continue
            k_b = max(1, int(math.floor(float(max_mask_fraction) * float(lb))))
            r_rng = np.random.Generator(np.random.PCG64([int(eval_seed), int(s_idx), 0xA54FF53A]))
            m_b = int(r_rng.integers(1, k_b + 1))
            chosen = r_rng.choice(lb, size=m_b, replace=False)
            mask_np[r_i, chosen] = True
            # Weight each sequence by l_b so corpus token-rate weighting matches 3-tier holdout bits/res!
            w_np[r_i, chosen] = np.float32(float(lb) / float(m_b))

        mask_t = torch.from_numpy(mask_np).to(device=dev, dtype=torch.bool)
        w_t = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
        inp_t = torch.where(mask_t, torch.full_like(tgt_t, MASK_AA_ID), tgt_t)
        with ac_ctx:
            out = raw_model(inp_t, val_t)

        lg_m = out.aa_logits[mask_t].float()
        tg_m = tgt_t[mask_t].clamp(0, VOCAB_AA - 1)
        wm = w_t[mask_t]
        if tg_m.numel() > 0:
            nll = F.cross_entropy(lg_m, tg_m, reduction="none").to(torch.float64)
            local_weighted_nll += float((nll * wm.to(torch.float64)).sum().item())
            local_weight_sum += float(wm.to(torch.float64).sum().item())
            if collect_logits:
                lg_chunks.append(lg_m.detach().cpu())
                tg_chunks.append(tg_m.detach().cpu())
                w_chunks.append(wm.detach().cpu())

    red = all_reduce_sum_f64([local_weighted_nll, local_weight_sum], device=dev)
    raw_bits = float((red[0] / max(1.0, red[1])) / LN2)
    if not collect_logits:
        return raw_bits, None

    loc_lg = torch.cat(lg_chunks, dim=0) if lg_chunks else torch.empty((0, VOCAB_AA), dtype=torch.float32)
    loc_tg = torch.cat(tg_chunks, dim=0) if tg_chunks else torch.empty((0,), dtype=torch.long)
    loc_w = torch.cat(w_chunks, dim=0) if w_chunks else torch.empty((0,), dtype=torch.float32)
    cal = compute_distributed_temperature_calibrated_bits(loc_lg, loc_tg, weights=loc_w, device=dev)
    return raw_bits, cal


@torch.no_grad()
def _evaluate_hetero_panel_with_eq5_ddp(
    raw_model: PanModalArenaModel,
    suite: HeteroSyntheticEvalSuite,
    *,
    stratum: str = "unseen_fold",
    track: str = "pure_seq",
    batch_size: int = 64,
    precision: str = "bf16",
) -> dict[str, float]:
    """Score `HeteroSyntheticEvalSuite` mutational panel via Eq. (5) across DDP ranks."""
    panel = suite.get_mutational_panel(stratum)
    wt_seqs = panel["wt_sequences"]
    wt_fids = panel["wt_family_ids"]
    mut_wt_idx = panel["mut_wt_index"]
    is_dbl = panel["mut_is_double"]
    pos_i = panel["mut_pos_i"]
    pos_j = panel["mut_pos_j"]
    wt_i = panel["mut_wt_aa_i"]
    wt_j = panel["mut_wt_aa_j"]
    aa_i = panel["mut_aa_i"]
    aa_j = panel["mut_aa_j"]

    ensemble = suite.store.load_ensemble()
    n_wts = int(wt_seqs.shape[0])
    ctx = resolve_eval_dist_context()
    wt_batches = build_canonical_batches(n_wts, 1)
    my_wt_batches = stripe_canonical_batches(wt_batches, ctx.rank, ctx.world_size)

    local_preds: list[tuple[int, float]] = []
    for cb in my_wt_batches:
        w_i = int(cb.indices[0])
        sel = np.flatnonzero(mut_wt_idx == w_i)
        if sel.size == 0:
            continue
        wt_str = str(wt_seqs[w_i])
        fam = ensemble.get_family(int(wt_fids[w_i]))
        _, morph = fam.morph_for_length(len(wt_str))

        mut_list: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
        for k_idx in sel.tolist():
            if int(is_dbl[k_idx]) == 1:
                mut_list.append(
                    (
                        (int(pos_i[k_idx]), int(pos_j[k_idx])),
                        (int(wt_i[k_idx]), int(wt_j[k_idx])),
                        (int(aa_i[k_idx]), int(aa_j[k_idx])),
                    )
                )
            else:
                mut_list.append(((int(pos_i[k_idx]),), (int(wt_i[k_idx]),), (int(aa_i[k_idx]),)))

        res = score_multimutant_eq5(
            raw_model,
            wt_str,
            mut_list,
            track=track,
            coords_ncaco=morph.coords_ncaco,
            z1_ids=morph.z1_3di.astype(np.int64),
            batch_size=batch_size,
            precision=precision,
            use_trie_cache=True,
        )
        # Convert log-probability gain Delta E to destabilization energy (-Delta E) for GT energy comparison
        for loc_m, g_idx in enumerate(sel.tolist()):
            local_preds.append((int(g_idx), float(-res.delta_e_total[loc_m])))

    gathered = gather_indexed_objects(local_preds)
    pred_arr = np.asarray([sc for _, sc in gathered], dtype=np.float64)
    return suite.evaluate_mutational_predictions(pred_arr, stratum=stratum)


@torch.no_grad()
def evaluate_hetero_epistasis_milestone(
    model: nn.Module,
    store: HeteroSyntheticBenchmarkStore,
    suite: HeteroSyntheticEvalSuite,
    *,
    epoch: int,
    objective_cfg: EpistasisObjectiveConfig,
    track: str = "pure_seq",
    homolog_bank: FamilyHomologBank | None = None,
    max_eval_sequences: int = 64,
    batch_size: int = 32,
    precision: str = "bf16",
    eval_seed: int = 20261208,
) -> dict[str, Any]:
    """Full dual-pool `hetero_synthetic` (`synthetic_gt_hetero`) milestone evaluation across DDP ranks."""
    t0 = time.perf_counter()
    raw_model = unwrap_arena_model(model)
    was_tr = raw_model.training
    raw_model.eval()

    try:
        h_tr, _ = _score_hetero_split_eq2_ddp(
            raw_model,
            store.get_split("eval_train_sub"),
            max_mask_fraction=objective_cfg.max_mask_fraction,
            max_sequences=max_eval_sequences,
            batch_size=batch_size,
            precision=precision,
            collect_logits=False,
            eval_seed=eval_seed,
        )
        h_hom, _ = _score_hetero_split_eq2_ddp(
            raw_model,
            store.get_split("eval_unseen_homolog"),
            max_mask_fraction=objective_cfg.max_mask_fraction,
            max_sequences=max_eval_sequences,
            batch_size=batch_size,
            precision=precision,
            collect_logits=False,
            eval_seed=eval_seed,
        )
        h_uf_raw, uf_cal = _score_hetero_split_eq2_ddp(
            raw_model,
            store.get_split("eval_unseen_fold"),
            max_mask_fraction=objective_cfg.max_mask_fraction,
            max_sequences=max_eval_sequences,
            batch_size=batch_size,
            precision=precision,
            collect_logits=True,
            eval_seed=eval_seed,
        )
        assert uf_cal is not None
        h_uf_cal = float(uf_cal["calibrated_bits_per_tok"])
        delta_cal = float(uf_cal["Delta_cal"])

        ledger_eval = evaluate_epistasis_ledger_ddp(
            raw_model,
            hetero_store=store,
            hetero_split="eval_unseen_fold",
            track=track,
            homolog_bank=homolog_bank,
            max_proteins=min(int(max_eval_sequences), 32),
            batch_size=batch_size,
            precision=precision,
            evaluate_nonadditive_couplings=True,
            eval_seed=eval_seed,
        )
        panel_seen = _evaluate_hetero_panel_with_eq5_ddp(
            raw_model,
            suite,
            stratum="seen_family",
            track=track,
            batch_size=batch_size,
            precision=precision,
        )
        panel_unseen = _evaluate_hetero_panel_with_eq5_ddp(
            raw_model,
            suite,
            stratum="unseen_fold",
            track=track,
            batch_size=batch_size,
            precision=precision,
        )
    finally:
        if was_tr:
            raw_model.train()

    ledgers = ledger_eval["ledgers"]
    nonadd = ledger_eval["nonadditive_coupling_eval"] or {}

    return {
        "epoch": int(epoch),
        "track": track,
        "H_train": h_tr,
        "H_unseen_homolog": h_hom,
        "H_unseen_fold": h_uf_raw,
        "H_unseen_fold_cal": h_uf_cal,
        "optimal_temperature": float(uf_cal["optimal_temperature"]),
        "Delta_cal": delta_cal,
        "guardrail_violated": bool(delta_cal > ONLINE_DELTA_CAL_GUARDRAIL),
        "delta_h_shared_cal": float(LOG2_20 - h_uf_cal),
        "delta_h_family": float(h_uf_raw - h_hom),
        "delta_h_individual": float(h_hom - h_tr),
        "epistasis_ledgers": ledgers,
        "delta_h_epi_patch": float(ledgers.get("patch", {}).get("delta_h_epi", 0.0)),
        "delta_h_epi_distal": float(ledgers.get("distal", {}).get("delta_h_epi", 0.0)),
        "delta_h_epi_null_control": float(ledgers.get("null_control", {}).get("delta_h_epi", 0.0)),
        "nonadditive_coupling_eval": nonadd,
        "panel_seen_family": panel_seen,
        "panel_unseen_fold": panel_unseen,
        "eval_wall_sec": round(time.perf_counter() - t0, 3),
    }


def _load_natural_arm_struct_targets(
    bundle_dir: Path,
    arm_id: str,
) -> dict[str, np.ndarray] | None:
    splits_dir = Path(bundle_dir) / "splits"
    st_path = splits_dir / f"struct_targets_{arm_id}.npz"
    nc_path = splits_dir / f"coords_ncaco_packed_{arm_id}.npz"
    z1_path = splits_dir / f"z1_3di_packed_{arm_id}.npz"

    out: dict[str, np.ndarray] = {}
    if st_path.is_file():
        with np.load(st_path, allow_pickle=False) as zf:
            for k in zf.files:
                out[k] = np.array(zf[k])
    if nc_path.is_file():
        with np.load(nc_path, allow_pickle=False) as zf:
            if "coords_ncaco_flat" in zf.files and "has_coords" in zf.files and "offsets" in zf.files:
                out["nc_has_coords"] = np.array(zf["has_coords"], dtype=np.bool_)
                out["nc_offsets"] = np.array(zf["offsets"], dtype=np.int64)
                out["coords_ncaco_flat"] = np.array(zf["coords_ncaco_flat"])
                if "coord_mask_flat" in zf.files:
                    out["coord_mask_flat"] = np.array(zf["coord_mask_flat"], dtype=np.bool_)
    if "z1_flat" not in out and z1_path.is_file():
        with np.load(z1_path, allow_pickle=False) as zf:
            if "z1_tokens_flat" in zf.files and "offsets" in zf.files:
                out["z1_flat"] = np.array(zf["z1_tokens_flat"], dtype=np.uint8)
                out["z1_offsets"] = np.array(zf["offsets"], dtype=np.int64)
    if not out:
        return None
    return out


def _slice_natural_batch_struct_tensors(
    struct_targets: Mapping[str, np.ndarray] | None,
    indices: np.ndarray,
    padded_t: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if struct_targets is None:
        return None, None, None, None

    has_nc = "coords_ncaco_flat" in struct_targets and "nc_has_coords" in struct_targets
    has_st_arr = struct_targets.get("has_struct")
    st_offs = struct_targets.get("offsets")
    coords_flat = struct_targets.get("coords_flat")
    z1_flat = struct_targets.get("z1_flat")
    z1_offs = struct_targets.get("z1_offsets", st_offs if st_offs is not None else struct_targets.get("nc_offsets"))

    bsz = int(indices.shape[0])
    xyz_np = np.full((bsz, padded_t, 3), np.nan, dtype=np.float32)
    ncaco_np = np.full((bsz, padded_t, 4, 3), np.nan, dtype=np.float32) if has_nc else None
    sm_np = np.zeros((bsz, padded_t), dtype=np.bool_)
    z1_np = np.full((bsz, padded_t), -1, dtype=np.int64)
    any_xyz = False
    any_nc = False
    any_z1 = False

    nc_has_arr = struct_targets["nc_has_coords"] if has_nc else None
    nc_offs = struct_targets["nc_offsets"] if has_nc else None
    nc_flat = struct_targets["coords_ncaco_flat"] if has_nc else None
    nc_mask_flat = struct_targets.get("coord_mask_flat") if has_nc else None

    for r_i, s_idx in enumerate(indices.tolist()):
        idx = int(s_idx)
        if has_nc and nc_has_arr is not None and nc_offs is not None and nc_flat is not None and ncaco_np is not None:
            if idx < nc_has_arr.shape[0] and bool(nc_has_arr[idx]):
                s0, s1 = int(nc_offs[idx]), int(nc_offs[idx + 1])
                ln = min(int(padded_t), max(0, s1 - s0))
                if ln > 0:
                    nc_sl = nc_flat[s0 : s0 + ln].astype(np.float32)
                    if nc_mask_flat is not None:
                        m_sl = nc_mask_flat[s0 : s0 + ln].astype(np.bool_)
                        nc_sl = np.where(m_sl[:, None, None], nc_sl, np.float32(np.nan))
                    fin_ca = np.isfinite(nc_sl[:, 1, :]).all(axis=-1)
                    if np.any(fin_ca):
                        any_nc = True
                        any_xyz = True
                        ncaco_np[r_i, :ln] = nc_sl
                        xyz_np[r_i, :ln] = nc_sl[:, 1, :]
                        sm_np[r_i, :ln] = fin_ca

        if (not any_nc or not bool(sm_np[r_i].any())) and has_st_arr is not None and st_offs is not None and coords_flat is not None:
            if idx < has_st_arr.shape[0] and bool(has_st_arr[idx]):
                s0, s1 = int(st_offs[idx]), int(st_offs[idx + 1])
                ln = min(int(padded_t), max(0, s1 - s0))
                if ln > 0:
                    c_slice = coords_flat[s0 : s0 + ln].astype(np.float32)
                    fin = np.isfinite(c_slice).all(axis=-1)
                    if np.any(fin):
                        any_xyz = True
                        xyz_np[r_i, :ln] = c_slice
                        sm_np[r_i, :ln] = fin

        if z1_flat is not None and z1_offs is not None and idx + 1 < z1_offs.shape[0]:
            zs0, zs1 = int(z1_offs[idx]), int(z1_offs[idx + 1])
            zln = min(int(padded_t), max(0, zs1 - zs0))
            if zln > 0:
                any_z1 = True
                z1_np[r_i, :zln] = z1_flat[zs0 : zs0 + zln].astype(np.int64)

    if not any_xyz and not any_nc:
        return None, None, None, None
    return (
        torch.from_numpy(xyz_np).to(device=device, dtype=torch.float32) if any_xyz else None,
        torch.from_numpy(ncaco_np).to(device=device, dtype=torch.float32) if (any_nc and ncaco_np is not None) else None,
        torch.from_numpy(z1_np).to(device=device, dtype=torch.long) if any_z1 else None,
        torch.from_numpy(sm_np).to(device=device, dtype=torch.bool),
    )


def resolve_branch_token_budget(fraction: float | None, parent: MilestoneCheckpoint | None) -> int | None:
    """The continuation's absolute budget in realized non-pad tokens, or `None` when no fraction is configured."""
    if fraction is None:
        return None
    if parent is None or parent.realized_tokens_seen is None:
        raise ValueError(
            "a branch token budget needs the parent's `realized_tokens_seen`, which only a flagship parent "
            "checkpoint carries"
        )
    parent_tokens = int(parent.realized_tokens_seen)
    budget = int(math.floor(float(fraction) * float(parent_tokens)))
    if budget < 1:
        raise ValueError(
            f"branch_token_fraction={float(fraction)} of the parent's {parent_tokens} realized tokens is "
            f"{budget} tokens; the continuation would train on nothing"
        )
    return budget


def build_ddp_kwargs(ctx: DistributedContext) -> dict[str, Any]:
    """`DistributedDataParallel` settings of a continuation replica."""
    kwargs: dict[str, Any] = {
        "find_unused_parameters": False,
        "gradient_as_bucket_view": DDP_GRADIENT_AS_BUCKET_VIEW,
    }
    if ctx.device.type == "cuda":
        kwargs["device_ids"] = [ctx.local_rank]
        kwargs["output_device"] = ctx.local_rank
    return kwargs


def _corpus_batch_struct_tensors(
    batch: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """`(coords_xyz, coords_ncaco, z1_ids, struct_mask)` of one corpus batch, or four `None` without a 3D row.

    Same contract as the natural arm's slice: `struct_mask` marks the residues with a finite CA atom and `z1_ids`
    stays `-1` wherever the shard carries no 3D token.
    """
    if not bool(batch["has_3d"].any()):
        return None, None, None, None
    coords_ncaco = batch["coords_ncaco"]
    struct_mask = torch.isfinite(coords_ncaco[:, :, 1, :]).all(dim=-1)
    return batch["coords_xyz"], coords_ncaco, batch["z1_targets"], struct_mask


def run_epistasis_training(
    run_spec: EpistasisRunSpec,
    *,
    output_dir: Path | str,
    fork_checkpoint: Path | str | None = None,
    corpus: SpecializationCorpus | None = None,
    pure_random_dir: Path | str | None = None,
    hetero_bundle_dir: Path | str | None = None,
    natural_bundle_dir: Path | str | None = None,
    device: torch.device | str | None = None,
    force_rerun: bool = False,
    simulate_preempt_after_global_step: int | None = None,
) -> dict[str, Any]:
    """Execute Spot-resilient Multi-Mutant Epistasis training (From-Scratch or WSD-Fork Mid-Training)."""
    t_run_start = time.perf_counter()
    out_root = Path(output_dir)
    runs_dir = out_root / "runs"
    ckpts_dir = out_root / "checkpoints"
    live_dir = out_root / "live_status"
    for d in (runs_dir, ckpts_dir, live_dir):
        d.mkdir(parents=True, exist_ok=True)

    receipt_path = runs_dir / f"{run_spec.run_id}.json"
    ckpt_path = ckpts_dir / f"{run_spec.run_id}.pt"
    live_path = live_dir / f"{run_spec.run_id}.live.json"

    prov = collect_runtime_provenance(run_spec)
    verify_run_id_config_integrity(
        run_id=run_spec.run_id,
        expected_config_sha256=prov["config_sha256"],
        receipt_paths=(receipt_path,),
        checkpoint_paths=(ckpt_path,),
    )

    if not force_rerun and is_epistasis_run_completed(
        runs_dir,
        run_spec.run_id,
        expected_config_sha256=prov["config_sha256"],
        expected_epochs=int(run_spec.epochs),
        expected_milestone_epochs=run_spec.milestone_epochs,
    ):
        return load_infosd_json(receipt_path)

    ctx: DistributedContext = setup_distributed(device=device)
    torch.manual_seed(int(run_spec.seed) + ctx.rank)
    np.random.seed(int(run_spec.seed) + ctx.rank)

    fork_provenance: dict[str, Any] | None = None
    parent_meta: MilestoneCheckpoint | None = None
    if run_spec.train_mode == "continue_from_flagship":
        if fork_checkpoint is None:
            raise ValueError(
                "train_mode='continue_from_flagship' requires `fork_checkpoint`, the path of the checkpoint the "
                "flagship wrote"
            )
        raw_model, parent_meta = load_parent_model(fork_checkpoint, device=ctx.device)
        if parent_meta.model_spec.to_dict() != run_spec.model_spec.to_dict():
            raise ValueError(
                f"{parent_meta.name}: this run configures a different model spec than the parent was trained with; "
                "build the run spec from the checkpoint with `build_parent_continuation_run_spec`"
            )
        fork_provenance = dict(parent_fork_provenance(parent_meta))
    else:
        raw_model = PanModalArenaModel(run_spec.model_spec).to(ctx.device)
    param_counts = count_arena_parameters(raw_model)

    # Apply L3b continuous MoE routing iff explicitly enabled (strictly OFF in L0!)
    n_cont_moe_layers = apply_continuous_moe_routing(
        raw_model,
        enabled=bool(run_spec.objective_cfg.enable_l3_continuous_moe),
    )

    if run_spec.train_mode == "midtrain_from_wsd_fork":
        if fork_checkpoint is None:
            raise ValueError(
                "train_mode='midtrain_from_wsd_fork' requires `fork_checkpoint` path to a `.wsd_fork.pt` file"
            )
        fork_provenance = load_wsd_fork_weights(raw_model, fork_checkpoint, device=ctx.device)

    model: nn.Module
    if ctx.is_distributed:
        # Gradients that exist at wrap time are adopted as bucket views, so the gradient-accumulation `no_sync`
        # micro-steps accumulate in place instead of allocating that second copy transiently.
        for param in raw_model.parameters():
            if param.requires_grad and param.grad is None:
                param.grad = torch.zeros_like(param)
        model = DDP(raw_model, **build_ddp_kwargs(ctx))
    else:
        model = raw_model

    # Resolve training pool & evaluation stores
    pr_dataset: PureRandomMultiTrackDataset | None = None
    hetero_store: HeteroSyntheticBenchmarkStore | None = None
    hetero_suite: HeteroSyntheticEvalSuite | None = None
    hetero_train_ds: HeteroSplitDataset | None = None
    nat_bundle: NaturalBundle | None = None
    nat_train_store: Any = None
    nat_train_cath: list[str] = []
    nat_struct_targets: dict[str, np.ndarray] | None = None
    homolog_bank: FamilyHomologBank | None = None
    corpus_item_ids: np.ndarray | None = None

    if run_spec.pool_type == "pure_random":
        if run_spec.pure_random_n_sequences is not None:
            n_pr = int(run_spec.pure_random_n_sequences)
        else:
            p_tot = exact_arena_param_breakdown(run_spec.model_spec)["P_total"]
            target_bits = float(run_spec.capacity_ratio) * 0.75 * float(p_tot)
            n_pr = max(16, int(math.ceil(target_bits / (256.0 * LOG2_20))))
        pr_dataset = PureRandomMultiTrackDataset(
            n_sequences=n_pr,
            mode="single",
            pool_dir=pure_random_dir,
            seed=int(run_spec.seed),
            capacity_ratio=float(run_spec.capacity_ratio),
        )
        n_train_sequences = len(pr_dataset)
    elif run_spec.pool_type == "hetero_synthetic":
        if hetero_bundle_dir is None:
            raise ValueError("pool_type='hetero_synthetic' requires `hetero_bundle_dir`")
        hetero_store = HeteroSyntheticBenchmarkStore(hetero_bundle_dir)
        hetero_suite = HeteroSyntheticEvalSuite(hetero_bundle_dir)
        hetero_train_ds = hetero_store.get_split("train")
        n_train_sequences = int(hetero_train_ds.n_sequences)
        if run_spec.model_spec.supports_homolog_conditioning:
            from ..supply_demand.objectives import PackedSequenceStore

            tr_packed = PackedSequenceStore(
                tokens_flat=hetero_train_ds.tokens_flat,
                offsets=hetero_train_ds.offsets,
                lengths=hetero_train_ds.lengths,
            )
            homolog_bank = FamilyHomologBank(
                tr_packed,
                hetero_train_ds.family_codes.tolist(),
                max_homologs=run_spec.model_spec.max_homologs,
            )
    elif run_spec.pool_type == "panmodal_corpus":
        if corpus is None:
            raise ValueError(
                "pool_type='panmodal_corpus' requires `corpus`, the view returned by "
                "`epistasis_specialization.corpus_reader.open_specialization_corpus`"
            )
        corpus_item_ids = np.asarray(corpus.item_ids, dtype=np.int64)
        n_train_sequences = int(corpus_item_ids.size)
        # The held-out evaluation bundle is a separate artifact from the training corpus; it is needed only once a
        # milestone epoch completes, and its absence then fails explicitly in `_evaluate_and_append_milestone`.
        if natural_bundle_dir is not None:
            nat_bundle = NaturalBundle(Path(natural_bundle_dir))
            if run_spec.model_spec.supports_homolog_conditioning:
                eval_store, eval_meta = nat_bundle.load_split(f"train_{run_spec.natural_arm_id}")
                homolog_bank = FamilyHomologBank(
                    eval_store,
                    eval_meta["cath_h"].tolist(),
                    max_homologs=run_spec.model_spec.max_homologs,
                )
    else:
        if natural_bundle_dir is None:
            raise ValueError("pool_type='natural' requires `natural_bundle_dir`")
        nat_bundle = NaturalBundle(Path(natural_bundle_dir))
        nat_train_store, tr_meta = nat_bundle.load_split(f"train_{run_spec.natural_arm_id}")
        nat_train_cath = tr_meta["cath_h"].tolist()
        nat_struct_targets = _load_natural_arm_struct_targets(Path(natural_bundle_dir), run_spec.natural_arm_id)
        n_train_sequences = int(nat_train_store.n_sequences)
        if run_spec.model_spec.supports_homolog_conditioning:
            homolog_bank = FamilyHomologBank(
                nat_train_store,
                nat_train_cath,
                max_homologs=run_spec.model_spec.max_homologs,
            )

    max_per_rank = max(1, int(run_spec.global_batch_size) // max(1, ctx.world_size))
    per_rank_micro = max(
        1,
        min(int(run_spec.micro_batch_size), max_per_rank, max(1, n_train_sequences // max(1, ctx.world_size))),
    )
    step_span = per_rank_micro * ctx.world_size
    grad_accum = max(1, int(round(float(run_spec.global_batch_size) / float(max(1, step_span)))))
    eff_global_batch = step_span * grad_accum
    steps_per_epoch = max(1, n_train_sequences // eff_global_batch)
    total_steps = max(1, steps_per_epoch * int(run_spec.epochs))

    raw_peak_lr = compute_peak_lr(run_spec.model_spec.base_lr, eff_global_batch)
    if run_spec.train_mode in EPISTASIS_MIDTRAIN_MODES:
        peak_lr = raw_peak_lr * float(run_spec.midtrain_lr_scale)
        eff_muon_lr = float(run_spec.muon_lr) * float(run_spec.midtrain_lr_scale)
        warmup_steps = min(20, max(1, int(round(0.05 * float(total_steps)))))
    else:
        peak_lr = raw_peak_lr
        eff_muon_lr = float(run_spec.muon_lr)
        warmup_steps = compute_warmup_steps(total_steps)

    optimizer, opt_summary = build_epistasis_optimizer(
        raw_model,
        optimizer_name=run_spec.optimizer,
        peak_lr=peak_lr,
        muon_lr=eff_muon_lr,
        weight_decay=run_spec.weight_decay,
        engram_weight_decay=run_spec.engram_weight_decay,
        device=ctx.device,
    )

    # Resume from atomic checkpoint if present (supports epoch-boundary, mid-epoch, and completed-step milestone recovery!)
    start_epoch = 1
    resume_in_progress_epoch = 0
    resume_step_in_epoch = 0
    resume_completed_ep = 0
    global_step = 0
    branch_token_budget = resolve_branch_token_budget(run_spec.branch_token_fraction, parent_meta)
    branch_realized_tokens = 0
    budget_reached = False
    stopped_in_epoch = 0
    milestones: list[dict[str, Any]] = []
    max_delta_cal_observed = 0.0
    last_loss_val = 0.0
    resumed_from_checkpoint = False

    if not force_rerun and ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=ctx.device, weights_only=False)
        if isinstance(ckpt, dict) and ckpt.get("schema") == EPISTASIS_CHECKPOINT_SCHEMA:
            raw_model.load_state_dict(ckpt["model_state_dict"])
            with contextlib.suppress(Exception):
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            completed_ep = int(ckpt.get("completed_epoch", 0))
            in_prog_ep = int(ckpt.get("in_progress_epoch", 0))
            in_prog_step = int(ckpt.get("completed_step_in_epoch", 0))
            resume_completed_ep = completed_ep
            if in_prog_ep > completed_ep and in_prog_step > 0:
                start_epoch = in_prog_ep
                resume_in_progress_epoch = in_prog_ep
                resume_step_in_epoch = min(in_prog_step, steps_per_epoch)
            else:
                start_epoch = completed_ep + 1
            global_step = int(ckpt.get("global_step", 0))
            if branch_token_budget is not None and "branch_realized_tokens" not in ckpt:
                raise RuntimeError(
                    f"{ckpt_path.name} records no `branch_realized_tokens`, so a token-budgeted continuation "
                    "cannot resume from it without recounting the branch"
                )
            branch_realized_tokens = int(ckpt.get("branch_realized_tokens", 0))
            milestones = list(ckpt.get("milestones") or [])
            max_delta_cal_observed = float(ckpt.get("max_delta_cal_observed", 0.0))
            last_loss_val = float(ckpt.get("last_train_loss", 0.0))
            resumed_from_checkpoint = True

    # POSIX SIGTERM / SIGINT Spot preemption trap (restored cleanly on exit!)
    preempt_requested = False
    preempt_signal_num: int | None = None

    def _preempt_handler(signum: int, _frame: Any) -> None:
        nonlocal preempt_requested, preempt_signal_num
        preempt_requested = True
        preempt_signal_num = int(signum)

    old_sigterm = signal.getsignal(signal.SIGTERM)
    old_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _preempt_handler)
    signal.signal(signal.SIGINT, _preempt_handler)

    last_ckpt_t = time.monotonic()
    milestone_set = set(run_spec.milestone_epochs)

    def _has_milestone(target_ep: int) -> bool:
        return any(isinstance(m, Mapping) and int(m.get("epoch", -1)) == int(target_ep) for m in milestones)

    def _save_atomic_ckpt(
        *,
        completed_ep: int,
        in_prog_ep: int = 0,
        step_in_ep: int = 0,
        reason: str = "periodic",
    ) -> None:
        nonlocal last_ckpt_t
        if ctx.rank != 0:
            return
        payload = {
            "schema": EPISTASIS_CHECKPOINT_SCHEMA,
            "run_id": run_spec.run_id,
            "config_sha256": prov["config_sha256"],
            "provenance": prov,
            "run_spec": run_spec.to_dict(),
            "fork_provenance": fork_provenance,
            "completed_epoch": int(completed_ep),
            "in_progress_epoch": int(in_prog_ep),
            "completed_step_in_epoch": int(step_in_ep),
            "global_step": int(global_step),
            "branch_realized_tokens": int(branch_realized_tokens),
            "last_train_loss": float(last_loss_val),
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "milestones": milestones,
            "max_delta_cal_observed": float(max_delta_cal_observed),
            "checkpoint_reason": str(reason),
            "saved_utc": _now_utc_iso(),
        }
        atomic_torch_save(ckpt_path, payload)
        if ctx.rank == 0:
            live_payload = {
                "run_id": run_spec.run_id,
                "train_mode": run_spec.train_mode,
                "level": run_spec.objective_cfg.level,
                "completed_epoch": int(completed_ep),
                "in_progress_epoch": int(in_prog_ep),
                "completed_step_in_epoch": int(step_in_ep),
                "global_step": int(global_step),
                "total_steps": int(total_steps),
                "branch_realized_tokens": int(branch_realized_tokens),
                "branch_token_budget": branch_token_budget,
                "max_delta_cal_observed": round(float(max_delta_cal_observed), 6),
                "guardrail_violated": bool(max_delta_cal_observed > ONLINE_DELTA_CAL_GUARDRAIL),
                "checkpoint_reason": str(reason),
                "updated_utc": _now_utc_iso(),
            }
            assert_no_forbidden_infra_strings(live_payload, label="live_status")
            write_json_with_sha256(live_path, live_payload)
        last_ckpt_t = time.monotonic()

    def _evaluate_and_append_milestone(eval_ep: int) -> None:
        nonlocal max_delta_cal_observed
        if run_spec.pool_type == "pure_random":
            assert pr_dataset is not None
            ms_rec = evaluate_pure_random_epistasis_milestone(
                raw_model,
                pr_dataset,
                epoch=eval_ep,
                objective_cfg=run_spec.objective_cfg,
                batch_size=max(16, per_rank_micro),
                precision=run_spec.precision,
                max_eval_sequences=run_spec.max_eval_sequences,
                eval_seed=run_spec.seed,
            )
        elif run_spec.pool_type == "hetero_synthetic":
            assert hetero_store is not None and hetero_suite is not None
            ms_rec = evaluate_hetero_epistasis_milestone(
                raw_model,
                hetero_store,
                hetero_suite,
                epoch=eval_ep,
                objective_cfg=run_spec.objective_cfg,
                track=run_spec.eval_track,
                homolog_bank=homolog_bank,
                max_eval_sequences=run_spec.max_eval_sequences,
                batch_size=max(8, per_rank_micro),
                precision=run_spec.precision,
                eval_seed=run_spec.seed,
            )
        else:
            if nat_bundle is None:
                raise ValueError(
                    f"pool_type={run_spec.pool_type!r} milestone evaluation at epoch {eval_ep} requires "
                    "`natural_bundle_dir`, the held-out evaluation bundle"
                )
            ms_rec = evaluate_natural_panmodal_milestone(
                raw_model,
                nat_bundle,
                arm_id=run_spec.natural_arm_id,
                epoch=eval_ep,
                batch_size=max(8, per_rank_micro),
                precision=run_spec.precision,
                train_homolog_bank=homolog_bank,
                mlm_num_draws=1,
                eval_seed=run_spec.seed,
            )
            nat_ledgers = evaluate_epistasis_ledger_ddp(
                raw_model,
                natural_bundle=nat_bundle,
                track=run_spec.eval_track,
                homolog_bank=homolog_bank,
                max_proteins=min(32, int(run_spec.max_eval_sequences)),
                batch_size=max(8, per_rank_micro),
                precision=run_spec.precision,
                evaluate_nonadditive_couplings=False,
                eval_seed=run_spec.seed,
            )
            ms_rec["epistasis_ledgers"] = nat_ledgers["ledgers"]
            ms_rec["delta_h_epi_patch"] = float(
                nat_ledgers["ledgers"].get("patch", {}).get("delta_h_epi", 0.0)
            )
            ms_rec["delta_h_epi_distal"] = float(
                nat_ledgers["ledgers"].get("distal", {}).get("delta_h_epi", 0.0)
            )

        ms_rec["last_train_loss"] = round(float(last_loss_val), 6)
        ms_rec["global_step"] = int(global_step)
        max_delta_cal_observed = max(max_delta_cal_observed, float(ms_rec.get("Delta_cal", 0.0)))
        milestones.append(ms_rec)
    try:
        for epoch in range(start_epoch, int(run_spec.epochs) + 1):
            if branch_token_budget is not None and branch_realized_tokens >= branch_token_budget:
                budget_reached, stopped_in_epoch = True, epoch
                break
            model.train()
            ep_rng = np.random.Generator(np.random.PCG64([int(run_spec.seed), int(epoch), 0x5A5A5A5A]))

            if run_spec.pool_type == "panmodal_corpus":
                perm = ep_rng.permutation(n_train_sequences)
            elif run_spec.pool_type == "natural":
                assert nat_train_store is not None
                noise = ep_rng.uniform(-4.0, 4.0, size=n_train_sequences)
                perm = np.argsort(-(nat_train_store.lengths.astype(np.float64) + noise))
            elif run_spec.pool_type == "hetero_synthetic":
                assert hetero_train_ds is not None
                noise = ep_rng.uniform(-4.0, 4.0, size=n_train_sequences)
                perm = np.argsort(-(hetero_train_ds.lengths.astype(np.float64) + noise))
            else:
                perm = ep_rng.permutation(n_train_sequences)

            usable = steps_per_epoch * eff_global_batch
            perm = np.resize(perm, usable) if usable > n_train_sequences else perm[:usable]

            first_step_idx = resume_step_in_epoch if (epoch == resume_in_progress_epoch) else 0
            ptr = first_step_idx * eff_global_batch

            for step_in_ep in range(first_step_idx, steps_per_epoch):
                global_step += 1
                cur_lr = compute_lr(
                    global_step,
                    total_steps=total_steps,
                    peak_lr=peak_lr,
                    warmup_steps=warmup_steps,
                    schedule=run_spec.lr_schedule,
                    cooldown_fraction=run_spec.cooldown_fraction,
                )
                set_optimizer_lr(optimizer, cur_lr, peak_lr=peak_lr)
                lr_scale = float(cur_lr) / float(max(1.0e-12, peak_lr))
                if run_spec.lr_schedule == "wsd":
                    cd_steps = min(
                        int(round(float(run_spec.cooldown_fraction) * float(total_steps))),
                        max(0, total_steps - warmup_steps),
                    )
                    step_in_cooldown = bool(cd_steps > 0 and global_step > (total_steps - cd_steps))
                else:
                    step_in_cooldown = bool(global_step > warmup_steps and lr_scale < 0.999)
                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                local_step_tokens = 0

                for acc_i in range(grad_accum):
                    span_slice = perm[ptr : ptr + step_span]
                    ptr += step_span
                    my_idxs = span_slice[ctx.rank :: ctx.world_size]
                    step_rng = np.random.Generator(
                        np.random.PCG64(
                            [int(run_spec.seed), int(epoch), int(step_in_ep), int(acc_i), ctx.rank, 0x9E3779B9]
                        )
                    )

                    coords_xyz_t: torch.Tensor | None = None
                    coords_ncaco_t: torch.Tensor | None = None
                    z1_t: torch.Tensor | None = None
                    sm_t: torch.Tensor | None = None
                    hom_ids_t: torch.Tensor | None = None
                    hom_val_t: torch.Tensor | None = None

                    if run_spec.pool_type == "pure_random":
                        assert pr_dataset is not None
                        seqs_np = np.stack(
                            [pr_dataset.get_row_numpy(int(i))["seq"] for i in my_idxs],
                            axis=0,
                        ).astype(np.int64)
                        tgt_t = torch.from_numpy(seqs_np).to(device=ctx.device, dtype=torch.long)
                        val_t = torch.ones_like(tgt_t, dtype=torch.bool)
                    elif run_spec.pool_type == "hetero_synthetic":
                        assert hetero_train_ds is not None
                        items = [hetero_train_ds[int(i)] for i in my_idxs.tolist()]
                        col = collate_hetero_padded_batch(items, pad_token_id=PAD_AA_ID, pad_z1_id=-1)
                        tgt_t = col["seq"].to(device=ctx.device, dtype=torch.long)
                        val_t = col["valid_mask"].to(device=ctx.device, dtype=torch.bool)
                        if run_spec.model_spec.supports_3d_conditioning:
                            coords_ncaco_t = col["coords_ncaco"].to(device=ctx.device, dtype=torch.float32)
                            z1_t = col["z1"].to(device=ctx.device, dtype=torch.long)
                        if homolog_bank is not None and run_spec.model_spec.supports_homolog_conditioning:
                            gks = [str(hetero_train_ds.family_codes[int(i)]) for i in my_idxs.tolist()]
                            hom_ids_t, hom_val_t = homolog_bank.retrieve_batch(
                                gks,
                                padded_len=int(tgt_t.shape[1]),
                                device=ctx.device,
                                exclude_bank_indices=[int(i) for i in my_idxs.tolist()],
                                canonical_item_ids=[int(i) for i in my_idxs.tolist()],
                                seed=int(run_spec.seed) + int(epoch),
                            )
                    elif run_spec.pool_type == "panmodal_corpus":
                        assert corpus is not None and corpus_item_ids is not None
                        batch = corpus.dataset.collate_batch(
                            corpus_item_ids[my_idxs].tolist(),
                            max_len=int(run_spec.model_spec.max_seq_len),
                            pad_aa_id=PAD_AA_ID,
                            device=ctx.device,
                        )
                        tgt_t = batch["targets_aa"].to(dtype=torch.long)
                        val_t = batch["valid_mask"].to(dtype=torch.bool)
                        if run_spec.model_spec.supports_3d_conditioning:
                            coords_xyz_t, coords_ncaco_t, z1_t, raw_sm_t = _corpus_batch_struct_tensors(batch)
                            # Only discrete-Z1 gatekeepers read an explicit `struct_mask`, as in the natural arm.
                            if run_spec.model_spec.arch_family in ("sota_prosst_saprot", "sota_dplm2_esm3"):
                                sm_t = raw_sm_t
                    else:
                        assert nat_train_store is not None
                        tok_np, val_np, _ = _collate_packed_slice(
                            nat_train_store,
                            my_idxs,
                            max_len=run_spec.model_spec.max_seq_len,
                        )
                        tgt_t = torch.from_numpy(tok_np).to(device=ctx.device, dtype=torch.long)
                        val_t = torch.from_numpy(val_np).to(device=ctx.device, dtype=torch.bool)
                        if run_spec.model_spec.supports_3d_conditioning:
                            coords_xyz_t, coords_ncaco_t, z1_t, raw_sm_t = _slice_natural_batch_struct_tensors(
                                nat_struct_targets,
                                my_idxs,
                                int(tok_np.shape[1]),
                                device=ctx.device,
                            )
                            # Only pass explicit `struct_mask` for discrete-Z1 SOTA gatekeepers so continuous
                            # SE(3) readers execute their training-time tri-state 3D dropout (`50%` B_ext=0).
                            if run_spec.model_spec.arch_family in ("sota_prosst_saprot", "sota_dplm2_esm3"):
                                sm_t = raw_sm_t
                            else:
                                sm_t = None
                        if homolog_bank is not None and run_spec.model_spec.supports_homolog_conditioning:
                            gks = [str(nat_train_cath[int(i)]) for i in my_idxs.tolist()]
                            hom_ids_t, hom_val_t = homolog_bank.retrieve_batch(
                                gks,
                                padded_len=int(tok_np.shape[1]),
                                device=ctx.device,
                                exclude_bank_indices=[int(i) for i in my_idxs.tolist()],
                                canonical_item_ids=[int(i) for i in my_idxs.tolist()],
                                seed=int(run_spec.seed) + int(epoch),
                            )

                    local_step_tokens += int(val_t.sum().item())

                    # Deterministic per-microstep PyTorch RNG seeding guarantees bit-exact forward
                    # dropout/jitter reproducibility across mid-epoch Spot checkpoint resume!
                    micro_torch_rng = np.random.Generator(
                        np.random.PCG64(
                            [int(run_spec.seed), int(epoch), int(step_in_ep), int(acc_i), ctx.rank, 0x243F6A88]
                        )
                    )
                    micro_torch_seed = int(micro_torch_rng.integers(1, (1 << 62) - 1))
                    torch.manual_seed(micro_torch_seed)
                    if ctx.device.type == "cuda":
                        torch.cuda.manual_seed_all(micro_torch_seed)

                    sync_ctx = (
                        model.no_sync()  # type: ignore[attr-defined]
                        if (ctx.is_distributed and acc_i + 1 < grad_accum and hasattr(model, "no_sync"))
                        else contextlib.nullcontext()
                    )
                    with sync_ctx:
                        step_loss, _ = compute_epistasis_step_loss(
                            model,
                            tgt_t,
                            val_t,
                            cfg=run_spec.objective_cfg,
                            rng=step_rng,
                            precision=run_spec.precision,
                            coords_xyz=coords_xyz_t,
                            coords_ncaco=coords_ncaco_t,
                            z1_ids=z1_t,
                            struct_mask=sm_t,
                            homolog_ids=hom_ids_t,
                            homolog_valid=hom_val_t,
                            lr_scale=lr_scale,
                            in_cooldown=step_in_cooldown,
                            seed=int(run_spec.seed),
                            global_step=int(global_step),
                            sample_ids=my_idxs,
                        )
                        scaled = step_loss / float(grad_accum)
                        scaled.backward()
                        accum_loss += float(scaled.detach().item())

                branch_realized_tokens += (
                    int(round(all_reduce_sum_f64([float(local_step_tokens)], device=ctx.device)[0]))
                    if ctx.is_distributed
                    else int(local_step_tokens)
                )

                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
                optimizer.step()
                raw_model.step_moe_router_biases(sync_ddp=ctx.is_distributed)
                last_loss_val = accum_loss

                if branch_token_budget is not None and branch_realized_tokens >= branch_token_budget:
                    budget_reached, stopped_in_epoch = True, epoch
                    _save_atomic_ckpt(
                        completed_ep=epoch - 1,
                        in_prog_ep=epoch,
                        step_in_ep=step_in_ep + 1,
                        reason=BRANCH_BUDGET_STOP_REASON,
                    )
                    break

                if (
                    simulate_preempt_after_global_step is not None
                    and global_step >= int(simulate_preempt_after_global_step)
                ):
                    preempt_requested = True

                # High-frequency time-based atomic checkpointing (`checkpoint_interval_sec = 60.0`)
                if (time.monotonic() - last_ckpt_t) >= float(run_spec.checkpoint_interval_sec):
                    _save_atomic_ckpt(
                        completed_ep=epoch - 1,
                        in_prog_ep=epoch,
                        step_in_ep=step_in_ep + 1,
                        reason="interval_timer",
                    )

                if preempt_requested:
                    is_end_of_ep = (step_in_ep + 1) >= steps_per_epoch
                    needs_milestone = (epoch in milestone_set) and (not _has_milestone(epoch))
                    epoch_fully_done = bool(is_end_of_ep and not needs_milestone)
                    ckpt_completed_ep = epoch if epoch_fully_done else (epoch - 1)
                    ckpt_in_prog_ep = 0 if epoch_fully_done else epoch
                    ckpt_step_in_ep = 0 if epoch_fully_done else (step_in_ep + 1)
                    _save_atomic_ckpt(
                        completed_ep=ckpt_completed_ep,
                        in_prog_ep=ckpt_in_prog_ep,
                        step_in_ep=ckpt_step_in_ep,
                        reason="spot_preemption",
                    )
                    preempt_receipt = {
                        "schema": EPISTASIS_RUN_RECEIPT_SCHEMA,
                        "status": "preempted",
                        "exit_code": int(PREEMPT_EXIT_CODE),
                        "preempt_signal": preempt_signal_num,
                        "run_id": run_spec.run_id,
                        "config_sha256": prov["config_sha256"],
                        "provenance": prov,
                        "run_spec": run_spec.to_dict(),
                        "fork_provenance": fork_provenance,
                        "param_counts": param_counts,
                        "completed_epoch": int(ckpt_completed_ep),
                        "in_progress_epoch": int(ckpt_in_prog_ep),
                        "completed_step_in_epoch": int(ckpt_step_in_ep),
                        "global_step": int(global_step),
                        "total_steps": int(total_steps),
                        "branch_realized_tokens": int(branch_realized_tokens),
                        "milestones": milestones,
                        "max_delta_cal_observed": float(max_delta_cal_observed),
                        "guardrail_violated": bool(max_delta_cal_observed > ONLINE_DELTA_CAL_GUARDRAIL),
                        "updated_utc": _now_utc_iso(),
                    }
                    if ctx.rank == 0:
                        assert_no_forbidden_infra_strings(preempt_receipt, label="preempt_receipt")
                        write_json_with_sha256(receipt_path, preempt_receipt)
                    if ctx.is_distributed:
                        dist.barrier()
                    return preempt_receipt

            if budget_reached:
                break

            # Milestone evaluation at configured epochs (always includes final epoch!)
            if epoch in milestone_set and not _has_milestone(epoch):
                _evaluate_and_append_milestone(epoch)

            # Atomic checkpoint at every completed epoch
            _save_atomic_ckpt(completed_ep=epoch, reason="epoch_end")

        # Recovery for checkpoints where `completed_ep >= epochs` (`global_step >= total_steps`)
        # before the final epoch milestone evaluation ran.
        final_ep = int(run_spec.epochs)
        if (
            not preempt_requested
            and final_ep in milestone_set
            and not _has_milestone(final_ep)
            and (resume_completed_ep >= final_ep or global_step >= total_steps)
        ):
            _evaluate_and_append_milestone(final_ep)
            _save_atomic_ckpt(completed_ep=final_ep, reason="final_milestone_recovery")
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)
        signal.signal(signal.SIGINT, old_sigint)
        apply_continuous_moe_routing(raw_model, enabled=False)

    # Final pool-specific summary synthesis
    summary_metrics: dict[str, Any] = {}
    if run_spec.pool_type == "pure_random" and milestones:
        ep_list = [float(m["epoch"]) for m in milestones]
        c_eq2_list = [float(m["c_total_bpp_eq2"]) for m in milestones]
        c_mlm_list = [float(m["c_total_bpp"]) for m in milestones]
        hill_eq2 = fit_hill_saturation_curve(ep_list, c_eq2_list)
        hill_mlm = fit_hill_saturation_curve(ep_list, c_mlm_list)
        summary_metrics = {
            "hill_fit_eq2_low_mask": hill_eq2,
            "hill_fit_mlm15_reference": hill_mlm,
            "final_H_train_eq2_bits_per_res": float(milestones[-1]["H_train_eq2_bits_per_res"]),
        }
    elif milestones:
        win = extract_e_gen_and_window(milestones)
        fin = milestones[-1]
        summary_metrics = {
            **win,
            "final_H_unseen_fold_cal": fin.get("H_unseen_fold_cal"),
            "final_Delta_cal": fin.get("Delta_cal"),
            "final_delta_h_epi_patch": fin.get("delta_h_epi_patch"),
            "final_delta_h_epi_distal": fin.get("delta_h_epi_distal"),
            "final_delta_h_epi_null_control": fin.get("delta_h_epi_null_control"),
        }

    receipt: dict[str, Any] = {
        "schema": EPISTASIS_RUN_RECEIPT_SCHEMA,
        "status": "complete",
        "run_id": run_spec.run_id,
        "config_sha256": prov["config_sha256"],
        "provenance": prov,
        "run_spec": run_spec.to_dict(),
        "fork_provenance": fork_provenance,
        "resumed_from_checkpoint": bool(resumed_from_checkpoint),
        "corpus_provenance": corpus.provenance() if corpus is not None else None,
        "param_counts": param_counts,
        "optimizer_summary": opt_summary,
        "n_continuous_moe_layers_active": int(n_cont_moe_layers),
        "n_train_sequences": int(n_train_sequences),
        "effective_global_batch_size": int(eff_global_batch),
        "steps_per_epoch": int(steps_per_epoch),
        "total_steps": int(total_steps),
        "completed_epoch": int(max(0, stopped_in_epoch - 1)) if budget_reached else int(run_spec.epochs),
        "stop_reason": BRANCH_BUDGET_STOP_REASON if budget_reached else SCHEDULE_STOP_REASON,
        "global_step": int(global_step),
        "branch_realized_tokens": int(branch_realized_tokens),
        "branch_token_accounting_unit": BRANCH_TOKEN_ACCOUNTING_UNIT,
        "branch_token_budget": (
            None
            if branch_token_budget is None
            else {
                "fraction_of_parent_realized_tokens": float(run_spec.branch_token_fraction or 0.0),
                "parent_realized_tokens_seen": int((parent_meta.realized_tokens_seen or 0) if parent_meta else 0),
                "absolute_tokens": int(branch_token_budget),
                "realized_tokens": int(branch_realized_tokens),
                "reached": bool(budget_reached),
                "accounting_unit": BRANCH_TOKEN_ACCOUNTING_UNIT,
            }
        ),
        "max_delta_cal_observed": float(max_delta_cal_observed),
        "online_delta_cal_guardrail": float(ONLINE_DELTA_CAL_GUARDRAIL),
        "guardrail_violated": bool(max_delta_cal_observed > ONLINE_DELTA_CAL_GUARDRAIL),
        "summary_metrics": summary_metrics,
        "milestones": milestones,
        "wall_sec": round(time.perf_counter() - t_run_start, 3),
        "completed_utc": _now_utc_iso(),
    }

    if ctx.rank == 0:
        assert_no_forbidden_infra_strings(receipt, label="epistasis_run_receipt")
        write_json_with_sha256(receipt_path, receipt)
    if ctx.is_distributed:
        dist.barrier()
    return receipt


__all__ = [
    "BRANCH_BUDGET_STOP_REASON",
    "BRANCH_TOKEN_ACCOUNTING_UNIT",
    "DDP_GRADIENT_AS_BUCKET_VIEW",
    "EPISTASIS_CHECKPOINT_SCHEMA",
    "EPISTASIS_MIDTRAIN_MODES",
    "EPISTASIS_POOL_TYPES",
    "EPISTASIS_RUN_RECEIPT_SCHEMA",
    "EPISTASIS_TRAIN_MODES",
    "EPISTASIS_WSD_FORK_SCHEMA",
    "EpistasisRunSpec",
    "build_flagship_fork_epistasis_run_spec",
    "build_epistasis_optimizer",
    "build_ddp_kwargs",
    "build_parent_continuation_run_spec",
    "evaluate_hetero_epistasis_milestone",
    "evaluate_pure_random_epistasis_milestone",
    "is_epistasis_run_completed",
    "load_wsd_fork_weights",
    "resolve_branch_token_budget",
    "run_epistasis_training",
    "save_wsd_fork_checkpoint",
    "SCHEDULE_STOP_REASON",
]
