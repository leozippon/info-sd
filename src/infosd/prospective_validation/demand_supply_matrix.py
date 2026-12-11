"""Prospective Blind-Validation Suite for InfoSD Demand Scaling & Supply Data Collapse.

Implements a pre-registered blind-prediction experiment (1) and a direct measurement (2):
  1. Demand Diversity Matrix — fixed D (64,000,000 deduplicated AA residues, 14 epochs), superfamily
     diversity M x capacity P with Config A:
       - Calibration phase: M in {512, 1024, 2048} over the capacity tiers of the queued design.
       - Freeze: the model-free threshold capacity P_theta(M) (first crossing of theta * y_top(M) on the
         isotonic tier-mean curve, log-P interpolation, never extrapolated) for the observables
         reuse = delta_h_shared_cal + delta_h_family (primary), family and shared; competing prediction
         models for P_theta at the blind tiers (InfoSD prior with published (K_shared, A, alpha) and one
         fitted scale, fixed-alpha and free InfoSD forms, the fixed-D constant null, power law and
         log-linear in M) with seed-bootstrap prediction intervals; and the verbatim decision rule.
       - Blind phase: M in {4096, 8192}; queues are built only from a frozen file committed in Git HEAD
         and workers verify the shipped frozen file against the queue's SHA-256 (no Git needed).
       - Common-core holdout (supplementary, outside the registered evaluation): the final weights of a run
         are also scored on the unseen-homolog split of M = 512, whose superfamilies every tier contains,
         so that curves of different M are compared on one test set.
  2. Supply Data Collapse — fixed natural corpus (M = 1024), two training configurations on one corpus:
       - Config A (config_a_dense_attnres_mlm15, the reference) and Config B (config_b_engram2x_mlm15), each
         built by one constructor for natural and random data.
       - c_j(E) = D_rand [H_ref - L_train,j(E)]_+ / P_total,j is measured by memorizing a frozen pure-random
         AA20 pool at one scale and epoch budget, with each configuration's own training objective read out
         in eval mode and the common non-memorizing reference H_ref.
       - Measurement, with no freeze and no gate: Config B's natural-data runs copy Config A's tiers, seeds
         and training template and run alongside the calibrations. The zero-parameter prediction is the
         horizontal log-shift delta_pred = ln[c_B(E) / c_A(E)] between the two reusable-gain curves over
         ln P_total, against the parameter-count-only null delta = 0; the evaluation reports delta_pred
         with its drift over the last octave of epochs, the measured shift delta_hat with its interval
         (parametric bootstrap from the seed noise pooled along each curve), and which of the two the
         interval covers, from whatever epochs and receipts exist.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
import contextlib
from dataclasses import dataclass, fields
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from ..architectures.backbone import RMSNorm, count_architecture_parameters
from ..architectures.engram import distinct_primes_near
from ..architectures.spec import (
    AA20,
    AttnResConfig,
    DEFAULT_ENGRAM_D_MEM,
    DEFAULT_ENGRAM_HEADS,
    DEFAULT_ENGRAM_ORDERS,
    DEFAULT_MAX_SEQ_LEN,
    EngramConfig,
    INPUT_VOCAB_SIZE,
    LN2,
    LOG2_20,
    LoopedConfig,
    MASK_TOKEN_ID,
    ResidualRoutingConfig,
    ScaleSpec,
    VOCAB_AA,
    slugify_token,
)
from ..core.io import assert_no_forbidden_infra_strings, write_json_with_sha256
from ..core.notation import load_infosd_json
from ..distributed_eval import (
    all_reduce_sum_f64,
    build_canonical_batches,
    compute_distributed_temperature_calibrated_bits,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..provenance import collect_runtime_provenance
from ..pure_sequence_flagship.model import PureSeqNextGenModel
from ..pure_sequence_flagship.spec import (
    NextGenArchitectureSpec,
    _default_stem_engram_layers,
    default_max_batch_for_p_core,
    interpolate_base_lr_for_p_core,
)
from ..pure_sequence_flagship.training import build_nextgen_optimizer
from ..supply_demand.corpus import (
    AnnotatedSequence,
    cath_topology_of,
    iter_uniref50_fasta,
    load_packed_split_npz,
    load_single_cath_mapping_tsv,
    sha256_file,
)
from ..supply_demand.evaluation import _deterministic_valid_mask
from ..supply_demand.objectives import (
    PackedSequenceStore,
    compute_objective_loss,
    decode_aa_tokens,
    prepare_mlm15_batch,
)
from ..supply_demand.spec import DEFAULT_MIN_SEQ_LEN
from ..supply_demand.training import (
    PREEMPT_EXIT_CODE,
    ActiveLease,
    DistributedContext,
    SharedLeaseManager,
    atomic_torch_save,
    compute_lr,
    compute_peak_lr,
    setup_distributed,
)
from ..supply_demand.vocab_natural import (
    NaturalProteinTokenizer,
    SubwordSequenceStore,
    compute_subword_objective_loss,
    prepare_subword_objective_batch,
    train_protein_bpe_tokenizer,
)
from ..memory_capacity.optimizers import set_optimizer_lr

# --------------------------------------------------------------------------- #
# 1. Canonical Schemas, Constants, Atomic JSON I/O, & Pre-Registration Gate
# --------------------------------------------------------------------------- #

BUNDLE_SCHEMA: str = "infosd_prospective_fixed_d_demand_bundle"
LEGACY_EXP1_BUNDLE_SCHEMA: str = "infosd_prospective_exp1_fixed_d_bundle"
ACCEPTED_BUNDLE_SCHEMAS: frozenset[str] = frozenset({BUNDLE_SCHEMA, LEGACY_EXP1_BUNDLE_SCHEMA})

PROSPECTIVE_QUEUE_SCHEMA: str = "infosd_prospective_run_queue"
PROSPECTIVE_RUN_RECEIPT_SCHEMA: str = "infosd_prospective_run_receipt"
ACCEPTED_RUN_RECEIPT_SCHEMAS: frozenset[str] = frozenset(
    {
        PROSPECTIVE_RUN_RECEIPT_SCHEMA,
        "infosd_prospective_exp1_run_receipt",
        "infosd_prospective_exp2_run_receipt",
    }
)
PROSPECTIVE_CKPT_SCHEMA: str = "infosd_prospective_ckpt"

FROZEN_DEMAND_PREDICTION_SCHEMA: str = "infosd_frozen_demand_predictions"
ACCEPTED_FROZEN_DEMAND_SCHEMAS: frozenset[str] = frozenset(
    {FROZEN_DEMAND_PREDICTION_SCHEMA, "infosd_exp1_frozen_demand_predictions"}
)
DEMAND_BLIND_RECEIPT_SCHEMA: str = "infosd_demand_blind_validation_receipt"

RANDOM_SUPPLY_CALIBRATION_SCHEMA: str = "infosd_random_supply_calibration"

SUPPLY_COLLAPSE_RECEIPT_SCHEMA: str = "infosd_supply_collapse_validation_receipt"
COMMON_CORE_HOLDOUT_RECEIPT_SCHEMA: str = "infosd_common_core_holdout_receipt"
COMMON_CORE_ANALYSIS_SCHEMA: str = "infosd_common_core_holdout_analysis"
COMMON_CORE_HOLDOUT_DIRNAME: str = "common_core_holdout"
DEMAND_FREEZE_DIAGNOSTIC_SCHEMA: str = "infosd_demand_freeze_diagnostic"

# Frozen files written by this protocol carry this tag; files from the superseded Hill-fit freeze do not.
FROZEN_PROTOCOL: str = "isotonic_threshold_capacity"

# Repository root of the executing code bundle (works with or without `.git`, on every cluster).
CODE_ROOT: Path = Path(__file__).resolve().parents[3]
FROZEN_DEMAND_REL_PATH: str = "configs/prospective_validation/frozen_demand_predictions.json"
PUBLISHED_SIZING_REL_PATH: str = (
    "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_calibration_and_sizing.json"
)

# Model-free threshold-capacity statistic
DEMAND_OBSERVABLES: dict[str, tuple[str, ...]] = {
    "reuse": ("delta_h_shared_cal", "delta_h_family"),
    "family": ("delta_h_family",),
    "shared": ("delta_h_shared_cal",),
}
PRIMARY_OBSERVABLE: str = "reuse"
THRESHOLD_GRID: tuple[float, ...] = (0.80, 0.90, 0.95)
PRIMARY_THRESHOLD: float = 0.90
DEFAULT_BOOTSTRAP_DRAWS: int = 2000
DEFAULT_BOOTSTRAP_SEED: int = 20261209
MIN_VALID_BOOTSTRAP_FRACTION: float = 0.95

# Pre-registered decision thresholds (the Exp-1 refutation slope ceiling is half the slope implied by the
# published prior and is computed into each frozen file, never hard-coded)
DECISION_LOG_ERROR_TOLERANCE: float = math.log(1.5)
HELDOUT_RANDOM_SEED_OFFSET: int = 1_000_003
DROPOUT_SEED_OFFSET: int = 2_000_003

# Random-supply memorization reference: `H_ref` = min(unigram held-out cross-entropy, temperature-calibrated
# held-out loss) over every trajectory point of every config of one random-data specification and scale.
SUPPLY_REFERENCE_PROTOCOL: str = "min_unigram_or_calibrated_heldout"
SUPPLY_TRAJECTORY_FIELDS: tuple[str, ...] = (
    "epoch",
    "L_train",
    "L_objective_epoch_mean",
    "L_heldout_raw",
    "L_heldout_cal",
    "T_heldout",
    "H_unigram",
)

# Every pre-registered natural run trains on one 8-GPU node: global batch = batch_size * grad_accum_steps * 8,
# and the peak LR (`compute_peak_lr(base_lr, global batch)`) and optimizer step count follow from it.
CANONICAL_TRAINING_WORLD_SIZE: int = 8

DEMAND_MODEL_IDS: tuple[str, ...] = (
    "infosd_prior",
    "infosd_fixed_alpha",
    "infosd_free",
    "fixed_d_constant",
    "power_law_m",
    "log_linear_m",
)
# `infosd_free` is exactly determined on three calibration M and is reported for completeness only.
DECISIVE_DEMAND_MODEL_IDS: tuple[str, ...] = tuple(m for m in DEMAND_MODEL_IDS if m != "infosd_free")
FREE_EXPONENT_BOUNDS: tuple[float, float] = (0.0, 2.0)

# Per-tier training settings copied verbatim from the calibration design into every blind spec
DESIGN_TEMPLATE_FIELDS: tuple[str, ...] = (
    "target_p_total",
    "bpe_vocab_size",
    "max_seq_len",
    "batch_size",
    "grad_accum_steps",
    "optimizer",
    "lr_schedule",
    "weight_decay",
    "muon_lr",
    "precision",
    "eval_draws",
    "eval_max_sequences",
)
DESIGN_GLOBAL_FIELDS: tuple[str, ...] = (
    "config_id",
    "target_d_tokens",
    "epochs",
    "target_realized_tokens",
    "training_mask_rate",
)

DEMAND_CALIBRATION_M_TIERS: tuple[int, ...] = (512, 1024, 2048)
DEMAND_BLIND_M_TIERS: tuple[int, ...] = (4096, 8192)
DEMAND_ALL_M_TIERS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
# Common-core holdout: the unseen-homolog split of the smallest tier, and the readout metrics compared on it
COMMON_CORE_M: int = min(DEMAND_CALIBRATION_M_TIERS)
COMMON_CORE_METRICS: tuple[str, ...] = (
    "T_F_star",
    "L_F_cal",
    "L_H",
    "L_H_cal",
    "L_T_cal",
    "delta_h_shared_cal",
    "delta_h_family",
)

PROSPECTIVE_CAPACITY_TIERS: tuple[str, ...] = ("8m", "20m", "50m", "125m", "300m")
DEFAULT_MULTI_SEED_TIERS: tuple[str, ...] = ("20m", "50m", "125m")
DEFAULT_PROSPECTIVE_SEEDS: tuple[int, ...] = (20261209, 20261219, 20261229)

PROSPECTIVE_NOMINAL_PARAMS: dict[str, int] = {
    "0.3m": 300_000,
    "0.4m": 400_000,
    "0.5m": 500_000,
    "0.8m": 800_000,
    "1m": 1_000_000,
    "1.5m": 1_500_000,
    "2m": 2_000_000,
    "4m": 4_000_000,
    "8m": 8_000_000,
    "20m": 20_000_000,
    "50m": 50_000_000,
    "125m": 125_000_000,
    "300m": 300_000_000,
}

DEFAULT_TARGET_D_TOKENS: int = 64_000_000
DEFAULT_TARGET_EPOCHS: int = 14
DEFAULT_REALIZED_TOKENS: int = 896_000_000
DEFAULT_D_RAND_TOKENS: int = 640_000_000
DEFAULT_BPE_VOCAB_SIZE: int = 4096
DEFAULT_EVAL_DRAWS: int = 16
DEFAULT_UNIFIED_MASK_RATE: float = 0.15

CONFIG_A_ID: str = "config_a_dense_attnres_mlm15"
CONFIG_B_ID: str = "config_b_engram2x_mlm15"
CONFIG_C_MLM40_ID: str = "config_c_bpe4096_mlm40"
CONFIG_C_MLM15_ID: str = "config_c_bpe4096_mlm15"

ALL_PROSPECTIVE_CONFIG_IDS: tuple[str, ...] = (
    CONFIG_A_ID,
    CONFIG_B_ID,
    CONFIG_C_MLM40_ID,
    CONFIG_C_MLM15_ID,
)

# Supply test (reference Config A against Config B on one corpus). Random-data calibration: one scale, a
# pool of 0.8 tokens per parameter and a fixed epoch budget.
SUPPLY_CONFIG_IDS: tuple[str, str] = (CONFIG_A_ID, CONFIG_B_ID)
SUPPLY_REFERENCE_M: int = 1024
SUPPLY_CALIBRATION_SCALE_ID: str = "8m"
SUPPLY_CALIBRATION_EPOCHS: int = 8000
SUPPLY_POOL_TOKENS_PER_PARAM: float = 0.80
SUPPLY_LR_SCHEDULE: str = "wsd"
# Horizontal log-shift statistic: degree of the polynomial in ln P shared by the two curves, and the candidate
# shifts (search range, grid, local refinement, and the minimum number of tiers whose shifted abscissa must lie
# inside the reference curve's range).
SUPPLY_SHIFT_CURVE_DEGREE: int = 3
SUPPLY_SHIFT_SEARCH_LOG_RANGE: float = math.log(8.0)
SUPPLY_SHIFT_GRID_STEP: float = 1.0e-2
SUPPLY_SHIFT_REFINEMENT_STEP: float = 1.0e-4
SUPPLY_SHIFT_MIN_TIERS: int = 5

EXPERIMENT_DEMAND_MATRIX: str = "demand_diversity_matrix"
EXPERIMENT_SUPPLY_COLLAPSE: str = "supply_data_collapse"
# Single-pass runs of `prequential_demand_probe`: their own worker, no frozen file, no verdict
EXPERIMENT_PREQUENTIAL_PROBE: str = "prequential_demand_probe"

PHASE_CALIBRATION: str = "calibration"
PHASE_BLIND: str = "blind"
# Open natural-data runs of the supply-collapse test: no frozen file and no blind gate
PHASE_MEASUREMENT: str = "measurement"
CANONICAL_PHASES: tuple[str, ...] = (PHASE_CALIBRATION, PHASE_BLIND, PHASE_MEASUREMENT)

# Legacy constant aliases pointing to canonical phase names

LEGACY_PHASE_EXP1_STAGE1: str = "stage1_calibrate"
LEGACY_PHASE_EXP1_STAGE2: str = "stage2_blind"
LEGACY_PHASE_EXP2_CALIBRATE_A: str = "exp2_calibrate_a"
LEGACY_PHASE_EXP2_BLIND_BC: str = "exp2_blind_bc"
LEGACY_PHASE_EXP2_STAGE1: str = "exp2_stage1_config_a"
LEGACY_PHASE_EXP2_STAGE2: str = "exp2_stage2_blind"

ALLOWED_PHASES: tuple[str, ...] = (
    PHASE_CALIBRATION,
    PHASE_BLIND,
    PHASE_MEASUREMENT,
    LEGACY_PHASE_EXP1_STAGE1,
    LEGACY_PHASE_EXP1_STAGE2,
    LEGACY_PHASE_EXP2_CALIBRATE_A,
    LEGACY_PHASE_EXP2_BLIND_BC,
    LEGACY_PHASE_EXP2_STAGE1,
    LEGACY_PHASE_EXP2_STAGE2,
)

_EXPERIMENT_NAME_ALIASES: dict[str, str] = {
    EXPERIMENT_DEMAND_MATRIX: EXPERIMENT_DEMAND_MATRIX,
    "exp1_demand": EXPERIMENT_DEMAND_MATRIX,
    "demand_matrix": EXPERIMENT_DEMAND_MATRIX,
    "demand": EXPERIMENT_DEMAND_MATRIX,
    EXPERIMENT_SUPPLY_COLLAPSE: EXPERIMENT_SUPPLY_COLLAPSE,
    "exp2_supply": EXPERIMENT_SUPPLY_COLLAPSE,
    "supply_collapse": EXPERIMENT_SUPPLY_COLLAPSE,
    EXPERIMENT_PREQUENTIAL_PROBE: EXPERIMENT_PREQUENTIAL_PROBE,
    "supply": EXPERIMENT_SUPPLY_COLLAPSE,
}

_PROSPECTIVE_PHASE_ALIASES: dict[str, str] = {
    PHASE_CALIBRATION: PHASE_CALIBRATION,
    LEGACY_PHASE_EXP1_STAGE1: PHASE_CALIBRATION,
    LEGACY_PHASE_EXP2_CALIBRATE_A: PHASE_CALIBRATION,
    LEGACY_PHASE_EXP2_STAGE1: PHASE_CALIBRATION,
    PHASE_BLIND: PHASE_BLIND,
    LEGACY_PHASE_EXP1_STAGE2: PHASE_BLIND,
    LEGACY_PHASE_EXP2_BLIND_BC: PHASE_BLIND,
    LEGACY_PHASE_EXP2_STAGE2: PHASE_BLIND,
    PHASE_MEASUREMENT: PHASE_MEASUREMENT,
}


def canonicalize_experiment_name(experiment: str) -> str:
    """Map canonical or legacy (`exp1_demand`, `exp2_supply`) experiment tags to canonical semantic names."""
    key = str(experiment).strip().lower()
    canon = _EXPERIMENT_NAME_ALIASES.get(key)
    if canon is None:
        raise ValueError(
            f"Unsupported prospective experiment {experiment!r}; expected "
            f"{(EXPERIMENT_DEMAND_MATRIX, EXPERIMENT_SUPPLY_COLLAPSE)}"
        )
    return canon


def canonicalize_prospective_phase(phase: str) -> str:
    """Map canonical (`calibration`, `blind`, `measurement`) or legacy (`stage1_calibrate`, `exp2_*`) phases
    to canonical phases."""
    key = str(phase).strip().lower()
    canon = _PROSPECTIVE_PHASE_ALIASES.get(key)
    if canon is None:
        raise ValueError(
            f"Unsupported prospective phase {phase!r}; expected one of {ALLOWED_PHASES}"
        )
    return canon

_SCALE_SIZE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([kmb])?$")


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_git_head_commit(cwd: Path | str | None = None) -> str:
    """Resolve active Git HEAD SHA-1 (or `'uncommitted'` if outside a git repo with commits)."""
    run_cwd = str(Path(cwd).resolve()) if cwd is not None else None
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=run_cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "uncommitted"


def _git_toplevel(path: Path) -> Path:
    """Return the Git work-tree root containing `path` (raises when `path` is not inside a work tree)."""
    proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(path if path.is_dir() else path.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            f"{path} is not inside a Git work tree (git rev-parse --show-toplevel: {proc.stderr.strip()})"
        )
    return Path(proc.stdout.strip()).resolve()


def _require_sha256_sidecar(path: Path) -> str:
    """Return the SHA-256 of `path` after checking that its `.sha256` sidecar exists and matches."""
    sha_path = path.with_name(f"{path.name}.sha256")
    if not path.is_file():
        raise RuntimeError(f"Missing file {path}")
    if not sha_path.is_file():
        raise RuntimeError(f"Missing .sha256 sidecar {sha_path}")
    actual = sha256_file(path)
    tokens = sha_path.read_text(encoding="utf-8").strip().split()
    if not tokens or tokens[0] != actual:
        raise RuntimeError(
            f"SHA-256 mismatch on {path} (disk={actual}, sidecar={tokens[0] if tokens else 'empty'})"
        )
    return actual


def _require_schema(doc: Any, path: Path, expected_schema: str | Collection[str]) -> dict[str, Any]:
    allowed = {expected_schema} if isinstance(expected_schema, str) else {str(s) for s in expected_schema}
    if not isinstance(doc, dict) or doc.get("schema") not in allowed:
        got = doc.get("schema") if isinstance(doc, dict) else type(doc).__name__
        raise RuntimeError(f"Schema mismatch in {path}: expected {sorted(allowed)!r}, got {got!r}")
    return doc


def verify_frozen_prediction_committed(
    pred_json: Path | str,
    repo_root: Path | str | None = None,
    *,
    expected_schema: str | Collection[str] | None = None,
) -> dict[str, Any]:
    """Hub-side pre-registration gate: the frozen file must be committed in Git `HEAD` and unmodified.

    Enforces that `pred_json` and its `.sha256` sidecar agree, that the JSON matches `expected_schema`,
    and that `HEAD:<rel_path>` exists with a blob whose SHA-256 equals the on-disk file (blocking both
    uncommitted predictions and post-commit edits). Runs only where Git exists (queue building and
    evaluation on the hub); cluster workers use `verify_shipped_frozen_prediction` instead.
    """
    p_json = Path(pred_json).resolve()
    try:
        actual_sha = _require_sha256_sidecar(p_json)
    except RuntimeError as exc:
        raise RuntimeError(f"Pre-registration blind gate blocked execution: {exc}") from exc
    doc = json.loads(p_json.read_text(encoding="utf-8"))
    if expected_schema is not None:
        _require_schema(doc, p_json, expected_schema)

    eff_root = Path(repo_root).resolve() if repo_root is not None else _git_toplevel(p_json)
    try:
        rel_path = p_json.relative_to(eff_root).as_posix()
    except ValueError as exc:
        raise RuntimeError(
            f"Pre-registration blind gate blocked execution: {p_json} lies outside repo_root {eff_root}"
        ) from exc

    exists_proc = subprocess.run(
        ["git", "cat-file", "-e", f"HEAD:{rel_path}"],
        cwd=str(eff_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if exists_proc.returncode != 0:
        raise RuntimeError(
            f"Pre-registration blind gate blocked execution: {rel_path} is NOT committed to Git HEAD "
            f"(git cat-file -e HEAD:{rel_path} returned {exists_proc.returncode}). "
            f"Commit frozen predictions before building blind queues or evaluating blind runs."
        )
    blob_proc = subprocess.run(
        ["git", "cat-file", "blob", f"HEAD:{rel_path}"],
        cwd=str(eff_root),
        capture_output=True,
        check=False,
    )
    if blob_proc.returncode != 0:
        raise RuntimeError(f"Pre-registration blind gate failed reading committed blob HEAD:{rel_path}")
    head_blob_sha = hashlib.sha256(blob_proc.stdout).hexdigest()
    if head_blob_sha != actual_sha:
        raise RuntimeError(
            f"Pre-registration blind gate detected uncommitted tampering of {rel_path}: "
            f"disk sha256={actual_sha} != committed HEAD blob sha256={head_blob_sha}."
        )
    return doc


def _verify_committed_frozen_file(
    pred_json: Path | str,
    repo_root: Path | str | None,
    expected_schema: str,
) -> tuple[dict[str, Any], str, str]:
    """Verify a committed frozen file of this protocol; return `(doc, repo_relative_path, sha256)`.

    The file must be identical to `HEAD` and touched by exactly one commit in its history, so queues and
    blind evaluations all read the predictions the blind runs were gated on.
    """
    p_json = Path(pred_json).resolve()
    doc = verify_frozen_prediction_committed(p_json, repo_root, expected_schema=expected_schema)
    if doc.get("protocol") != FROZEN_PROTOCOL:
        raise RuntimeError(
            f"{p_json} was not written by the {FROZEN_PROTOCOL!r} freeze (protocol={doc.get('protocol')!r})"
        )
    eff_root = Path(repo_root).resolve() if repo_root is not None else _git_toplevel(p_json)
    rel = p_json.relative_to(eff_root).as_posix()
    log = subprocess.run(
        ["git", "log", "--format=%H", "--", rel], cwd=str(eff_root), capture_output=True, text=True, check=False
    )
    commits = log.stdout.split()
    if log.returncode != 0 or len(commits) != 1:
        raise RuntimeError(
            f"{rel} must be committed exactly once and never modified afterwards (commits: {commits}); "
            f"a re-freeze must be written to a new path"
        )
    return doc, rel, sha256_file(p_json)


def verify_shipped_frozen_prediction(
    rel_path: str | None,
    expected_sha256: str | None,
    *,
    code_root: Path | str | None = None,
    expected_schema: str | Collection[str],
) -> dict[str, Any]:
    """Run-time blind gate: the frozen file shipped in the code bundle must hash to the queue's SHA-256.

    Needs no `.git`; `rel_path` is repository-relative and resolved against `code_root` (default: the
    root of the executing code bundle).
    """
    if not rel_path:
        raise RuntimeError("Blind spec carries no frozen_prediction_rel_path; rebuild the blind queue.")
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise RuntimeError(f"frozen_prediction_rel_path must be repository-relative, got {rel_path!r}")
    if not expected_sha256 or not re.fullmatch(r"[0-9a-f]{64}", str(expected_sha256)):
        raise RuntimeError(
            "Blind queue carries no valid frozen_prediction_sha256; rebuild it with queue-*-blind on the hub."
        )
    root = Path(code_root).resolve() if code_root is not None else CODE_ROOT
    path = root / rel
    if not path.is_file():
        raise RuntimeError(f"Pre-registration blind gate blocked execution: {rel_path} not shipped under {root}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise RuntimeError(
            f"Pre-registration blind gate blocked execution: shipped {rel_path} sha256={actual} "
            f"!= queue frozen_prediction_sha256={expected_sha256}"
        )
    return _require_schema(json.loads(path.read_text(encoding="utf-8")), path, expected_schema)


# --------------------------------------------------------------------------- #
# 2. Iso-P_total Architecture Solver Across Configs A, B, and C
# --------------------------------------------------------------------------- #


def parse_nominal_params(scale_id: str | int | float) -> tuple[str, int]:
    """Parse canonical scale ID (e.g. `'8m'`, `'20m'`, `'300m'`, `'400k'`) into `(canon_id, target_params)`."""
    if isinstance(scale_id, (int, float)):
        val = int(round(float(scale_id)))
        if val <= 0:
            raise ValueError(f"target_params must be > 0, got {scale_id}")
        if val >= 1_000_000 and val % 1_000_000 == 0:
            return f"{val // 1_000_000}m", val
        if val >= 1_000 and val % 1_000 == 0:
            return f"{val // 1_000}k", val
        return f"p{val}", val

    raw = str(scale_id).strip().lower()
    if raw in PROSPECTIVE_NOMINAL_PARAMS:
        return raw, int(PROSPECTIVE_NOMINAL_PARAMS[raw])
    if raw.startswith("p") and raw[1:].isdigit():
        target = int(raw[1:])
        if target <= 0:
            raise ValueError(f"Parsed target_params <= 0 for {scale_id!r}")
        return raw, target
    norm_raw = raw.replace("_", ".")
    m = _SCALE_SIZE_RE.match(norm_raw)
    if m is None:
        raise ValueError(
            f"Unrecognized scale_id {scale_id!r}; expected one of {tuple(PROSPECTIVE_NOMINAL_PARAMS)} or '<num>[k|m|b]'"
        )
    num = float(m.group(1))
    unit = m.group(2) or ""
    mult = {"": 1.0, "k": 1.0e3, "m": 1.0e6, "b": 1.0e9}[unit]
    target = int(round(num * mult))
    if target <= 0:
        raise ValueError(f"Parsed target_params <= 0 for {scale_id!r}")
    return slugify_token(raw), target


def is_bpe_config(config_id: str) -> bool:
    cid = str(config_id).strip().lower()
    return cid in (CONFIG_C_MLM40_ID, CONFIG_C_MLM15_ID) or "bpe" in cid


class _SubwordLexicalEmbedding(nn.Module):
    """Static subword lexical table + linear projection (`tok_emb.*`, routed to AdamW, never Muon)."""

    def __init__(self, input_vocab_size: int, d_lexical: int, d_model: int) -> None:
        super().__init__()
        self.table = nn.Embedding(int(input_vocab_size), int(d_lexical))
        self.norm = RMSNorm(int(d_lexical))
        self.proj = nn.Linear(int(d_lexical), int(d_model), bias=False)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02 / math.sqrt(float(max(1, int(d_lexical)))))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(self.table(input_ids)))


class ProspectiveSequenceModel(PureSeqNextGenModel):
    """`PureSeqNextGenModel` with optional scale-consistent static subword lexical table (`d_lexical`)."""

    def __init__(
        self,
        arch_spec: NextGenArchitectureSpec,
        objective: str = "mlm_15",
        *,
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        input_vocab_size: int = INPUT_VOCAB_SIZE,
        output_vocab_size: int = VOCAB_AA,
        d_lexical: int | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__(
            arch_spec,
            objective,
            max_seq_len=max_seq_len,
            input_vocab_size=input_vocab_size,
            output_vocab_size=output_vocab_size,
            gradient_checkpointing=gradient_checkpointing,
        )
        eff_lex = int(d_lexical) if (d_lexical is not None and int(d_lexical) > 0) else None
        self.d_lexical: int | None = eff_lex
        if eff_lex is not None:
            d_m = int(self.spec.d_model)
            self.tok_emb = _SubwordLexicalEmbedding(self.input_vocab_size, eff_lex, d_m)  # type: ignore[assignment]
            self.lm_head = nn.Linear(d_m, eff_lex, bias=False)
            self.lm_head_norm: RMSNorm | None = RMSNorm(eff_lex)
            self.lm_head_unembed: nn.Linear | None = nn.Linear(eff_lex, self.output_vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02 / math.sqrt(float(max(1, d_m))))
            nn.init.normal_(self.lm_head_unembed.weight, mean=0.0, std=0.02 / math.sqrt(float(max(1, eff_lex))))
        else:
            self.lm_head_norm = None
            self.lm_head_unembed = None

    def forward_with_layer_taps(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        right_padded: bool = True,
        record_taps: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]]]:
        out, taps = super().forward_with_layer_taps(
            input_ids,
            attention_mask=attention_mask,
            right_padded=right_padded,
            record_taps=record_taps,
        )
        if self.lm_head_unembed is not None:
            assert self.lm_head_norm is not None
            amp_dev = "cuda" if out.is_cuda else "cpu"
            with torch.amp.autocast(amp_dev, enabled=False):
                logits = F.linear(self.lm_head_norm(out).float(), self.lm_head_unembed.weight.float())
            return logits, taps
        return out, taps


def build_prospective_model(
    arch_spec: NextGenArchitectureSpec,
    vocab_kwargs: Mapping[str, int],
    *,
    objective: str = "mlm_15",
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    gradient_checkpointing: bool = False,
) -> ProspectiveSequenceModel:
    """Instantiate `ProspectiveSequenceModel` honoring `vocab_kwargs` (`input_vocab_size`, `output_vocab_size`, `d_lexical`)."""
    d_lex_raw = int(vocab_kwargs.get("d_lexical", 0) or 0)
    return ProspectiveSequenceModel(
        arch_spec,
        objective,
        max_seq_len=max_seq_len,
        input_vocab_size=int(vocab_kwargs["input_vocab_size"]),
        output_vocab_size=int(vocab_kwargs["output_vocab_size"]),
        d_lexical=d_lex_raw if d_lex_raw > 0 else None,
        gradient_checkpointing=gradient_checkpointing,
    )


def build_prospective_config_model(
    config_id: str,
    scale_id: str | int | float,
    *,
    target_p_total: int,
    max_seq_len: int,
    device: torch.device,
    bpe_vocab_size: int = DEFAULT_BPE_VOCAB_SIZE,
) -> tuple[ProspectiveSequenceModel, NextGenArchitectureSpec, dict[str, Any]]:
    """The one constructor of a configuration's model: `(model on device, arch_spec, arch_meta)`.

    Natural-data runs and the random-data supply calibration both build through it, so a configuration's
    supply is measured on the architecture that trains on natural data. Only `max_seq_len` (no parameters)
    follows the data.
    """
    arch_spec, vocab_kwargs, arch_meta = solve_prospective_config_architecture(
        config_id,
        scale_id,
        target_p_total=target_p_total,
        bpe_vocab_size=bpe_vocab_size,
    )
    model = build_prospective_model(
        arch_spec,
        vocab_kwargs,
        objective="mlm_15",
        max_seq_len=max_seq_len,
        gradient_checkpointing=device.type == "cuda" and int(arch_meta["n_params_active_core"]) >= 100_000_000,
    ).to(device=device)
    return model, arch_spec, arch_meta


def count_prospective_parameters(model: nn.Module) -> dict[str, int]:
    """Compute exact parameter breakdown across active core, sparse Engram, and static lexical/embedding tables."""
    unwrapped: Any = model
    while hasattr(unwrapped, "module") or hasattr(unwrapped, "_orig_mod"):
        unwrapped = getattr(unwrapped, "module", getattr(unwrapped, "_orig_mod", unwrapped))
    if getattr(unwrapped, "d_lexical", None) is None:
        return count_architecture_parameters(unwrapped)

    n_emb = int(
        sum(p.numel() for p in unwrapped.tok_emb.parameters())
        + unwrapped.lm_head.weight.numel()
        + (sum(p.numel() for p in unwrapped.lm_head_norm.parameters()) if unwrapped.lm_head_norm is not None else 0)
        + (unwrapped.lm_head_unembed.weight.numel() if unwrapped.lm_head_unembed is not None else 0)
    )
    n_grand_total = int(sum(p.numel() for p in unwrapped.parameters()))
    n_non_emb_total = n_grand_total - n_emb
    n_sparse_engram = 0
    for block in unwrapped.blocks:
        if getattr(block, "engram", None) is not None:
            n_sparse_engram += int(block.engram.exact_sparse_table_params)
    n_active_core = n_non_emb_total - n_sparse_engram
    n_dense_ref = int(unwrapped.spec.exact_non_embedding_params)
    return {
        "n_params_dense_reference": n_dense_ref,
        "n_params_active_core": int(n_active_core),
        "n_params_core": int(n_active_core),
        "n_params_sparse_moe": 0,
        "n_params_sparse_engram": int(n_sparse_engram),
        "n_params_non_embedding": int(n_active_core),
        "n_params_non_embedding_total": int(n_non_emb_total),
        "n_params_embedding": int(n_emb),
        "n_params_total": int(n_grand_total),
    }


def _exact_block_attnres_dense_params(
    *,
    n_layers: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
    input_vocab_size: int,
    output_vocab_size: int,
    d_lexical: int | None = None,
) -> tuple[int, int, int]:
    """Return `(p_non_emb, p_emb, p_total)` for Dense Block-AttnRes `ProspectiveSequenceModel`."""
    head_dim = d_model // n_heads
    per_layer = 4 * (d_model ** 2) + 3 * d_model * d_ff + 4 * d_model + 2 * head_dim
    p_non_emb = n_layers * per_layer + 2 * d_model
    if d_lexical is not None and int(d_lexical) > 0:
        p_emb = (int(input_vocab_size) + int(output_vocab_size) + 2 * d_model + 2) * int(d_lexical)
    else:
        p_emb = (int(input_vocab_size) + int(output_vocab_size)) * d_model
    return int(p_non_emb), int(p_emb), int(p_non_emb + p_emb)


def solve_prospective_config_architecture(
    config_id: str,
    scale_id: str | int | float,
    *,
    target_p_total: int | None = None,
    bpe_vocab_size: int = DEFAULT_BPE_VOCAB_SIZE,
    target_bpe_static_fraction: float = 0.42,
) -> tuple[NextGenArchitectureSpec, dict[str, int], dict[str, Any]]:
    """Deterministically solve `(NextGenArchitectureSpec, vocab_kwargs, arch_meta)` at iso-`P_total`.

    Matches `P_total` across:
      - Config A (`V=20` Dense Block AttnRes),
      - Config B (`V=20` Block AttnRes + passive `2x Engram` with `P_engram ~= 2 * P_core`), and
      - Config C (`bpe4096` Block AttnRes with scale-consistent `>= 42%` static lexical table share)
    across all production tiers `{8M, 20M, 50M, 125M, 300M}` as well as fast CPU micro-tiers (`>= 12k`).
    """
    cid = str(config_id).strip().lower()
    if cid not in ALL_PROSPECTIVE_CONFIG_IDS:
        raise ValueError(f"Unsupported config_id {config_id!r}; expected {ALL_PROSPECTIVE_CONFIG_IDS}")

    canon_scale_id, parsed_target = parse_nominal_params(scale_id)
    target_tot = int(target_p_total) if target_p_total is not None else int(parsed_target)
    if target_tot < 12_000:
        raise ValueError(f"target_p_total must be >= 12,000, got {target_tot}")

    use_bpe = is_bpe_config(cid)
    use_engram = cid == CONFIG_B_ID
    v_out = int(bpe_vocab_size) if use_bpe else int(VOCAB_AA)
    v_in = (v_out + 3) if use_bpe else int(INPUT_VOCAB_SIZE)

    if use_engram:
        if target_tot >= 180_000:
            d_mem = int(DEFAULT_ENGRAM_D_MEM)
        elif target_tot >= 24_000:
            d_mem = 64
        else:
            d_mem = 48
    else:
        d_mem = int(DEFAULT_ENGRAM_D_MEM)

    width_candidates: tuple[tuple[int, int], ...] = (
        (12, 2),
        (16, 2),
        (20, 2),
        (24, 2),
        (28, 2),
        (32, 2),
        (36, 2),
        (40, 2),
        (44, 2),
        (48, 3),
        (64, 2),
        (96, 3),
        (128, 4),
        (160, 5),
        (192, 6),
        (224, 7),
        (256, 4),
        (320, 5),
        (384, 6),
        (448, 7),
        (512, 8),
        (640, 10),
        (768, 12),
        (896, 14),
        (1024, 16),
        (1152, 18),
        (1280, 20),
    )

    routing = ResidualRoutingConfig(attnres=AttnResConfig(mode="block"))
    looped = LoopedConfig(enabled=False)

    # Target non-table budget: 1/3 of P_total for Config B (so P_engram == 2 * P_core), else 100%
    non_table_target = int(round(float(target_tot) / 3.0)) if use_engram else target_tot
    bpe_static_frac = min(0.85, max(0.0, float(target_bpe_static_fraction)))

    best_key: tuple[float, float, float, int, int, int] | None = None
    best_geom: tuple[int, int, int, int, int | None] | None = None

    for d_model, n_heads in width_candidates:
        head_dim = d_model // n_heads
        if head_dim % 2 != 0:
            continue

        natural_p_emb = (v_in + v_out) * d_model
        d_lex_cand: int | None = None
        if use_bpe and bpe_static_frac > 0.0 and natural_p_emb < bpe_static_frac * float(target_tot):
            denom_lex = float(v_in + v_out + 2 * d_model + 2)
            raw_lex = (bpe_static_frac * float(target_tot)) / denom_lex
            lex_align = 8 if target_tot < 4_000_000 else 16
            d_lex_cand = max(d_model + lex_align, int(round(raw_lex / float(lex_align))) * lex_align)
            p_emb = (v_in + v_out + 2 * d_model + 2) * d_lex_cand
        else:
            p_emb = natural_p_emb

        max_emb_frac = 0.88 if use_bpe else 0.35
        if p_emb >= non_table_target * max_emb_frac:
            continue

        min_l = 2 if non_table_target < 3_000_000 else 4
        max_l = max(min_l + 2, min(32, max(16, int(math.ceil(d_model / 16.0)) + 4)))
        ff_align = 8 if d_model < 32 else (16 if d_model < 256 else (32 if d_model < 512 else 64))
        dff_lo = max(24, int(math.floor((1.5 * d_model) / ff_align)) * ff_align)
        dff_hi = max(dff_lo, int(math.ceil((3.5 * d_model) / ff_align)) * ff_align)

        for n_layers in range(min_l, max_l + 1):
            if use_engram:
                inj_here = _default_stem_engram_layers(n_layers)
                gate_ov_here = len(inj_here) * (2 * d_model + d_mem + 2 * d_model * d_mem + d_mem * d_mem)
            else:
                gate_ov_here = 0

            rem_non_emb = non_table_target - p_emb - gate_ov_here
            if rem_non_emb <= 2 * d_model:
                continue

            fixed_per_layer = 4 * (d_model ** 2) + 4 * d_model + 2 * head_dim
            avail_ff = float(rem_non_emb - 2 * d_model) / float(n_layers) - float(fixed_per_layer)
            raw_dff = avail_ff / float(3 * d_model)
            cands = {
                max(dff_lo, min(dff_hi, int(math.floor(raw_dff / ff_align)) * ff_align)),
                max(dff_lo, min(dff_hi, int(math.ceil(raw_dff / ff_align)) * ff_align)),
            }
            for d_ff in sorted(cands):
                _, _, p_dense_tot = _exact_block_attnres_dense_params(
                    n_layers=n_layers,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    input_vocab_size=v_in,
                    output_vocab_size=v_out,
                    d_lexical=d_lex_cand,
                )
                p_non_table_here = p_dense_tot + gate_ov_here
                rel_err = abs(float(p_non_table_here - non_table_target)) / float(max(1, non_table_target))
                target_aspect = 36.0 if non_table_target >= 4_000_000 else 16.0
                aspect_pen = abs(math.log(max(1.0, float(d_model) / float(n_layers)) / target_aspect))
                ff_pen = abs((float(d_ff) / float(d_model)) - (8.0 / 3.0))
                hd_pen = 0.0 if (non_table_target < 4_000_000 or head_dim == 64) else 0.008
                score = rel_err + 0.004 * aspect_pen + 0.003 * ff_pen + hd_pen
                key = (score, rel_err, aspect_pen, d_model, n_layers, d_ff)
                if best_key is None or key < best_key:
                    best_key = key
                    best_geom = (n_layers, d_model, n_heads, d_ff, d_lex_cand)

    if best_geom is None:
        raise ValueError(
            f"Could not solve iso-P_total={target_tot} for config_id={cid!r} (vocab=({v_in}, {v_out}))"
        )

    n_layers, d_model, n_heads, d_ff, d_lexical = best_geom
    custom_scale_id = slugify_token(f"{cid}_{canon_scale_id}")
    p_ne_dense, p_emb_dense, p_tot_dense = _exact_block_attnres_dense_params(
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        input_vocab_size=v_in,
        output_vocab_size=v_out,
        d_lexical=d_lexical,
    )
    base_lr = round(interpolate_base_lr_for_p_core(max(100_000, p_ne_dense)), 7)
    max_bs = default_max_batch_for_p_core(max(100_000, p_ne_dense))
    scale_spec = ScaleSpec(
        scale_id=custom_scale_id,
        nominal_params=target_tot,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        base_lr=base_lr,
        max_batch_size=max_bs,
    )

    if use_engram:
        inj_layers = _default_stem_engram_layers(n_layers)
        n_inj = len(inj_layers)
        per_inj_gate_overhead = 2 * d_model + d_mem + 2 * d_model * d_mem + d_mem * d_mem
        p_non_table = p_tot_dense + n_inj * per_inj_gate_overhead
        desired_table_params = max(128 * n_inj, target_tot - p_non_table)
        p_core_scale_ref = int(scale_spec.exact_non_embedding_params)
        tuned_mult = round(float(desired_table_params) / float(max(1, p_core_scale_ref)), 6)
        engram_cfg = EngramConfig(
            enabled=True,
            orders=DEFAULT_ENGRAM_ORDERS,
            n_heads=DEFAULT_ENGRAM_HEADS,
            d_mem=d_mem,
            table_multiplier=max(0.25, tuned_mult),
            inject_layers=inj_layers,
        )
        family = "s1_7_residual_routing"
        engram_drop = 0.1
    else:
        engram_cfg = EngramConfig(enabled=False)
        family = "s1_7_residual_routing"
        engram_drop = 0.0

    arch_spec = NextGenArchitectureSpec(
        arch_id=slugify_token(f"{cid}_{canon_scale_id}"),
        family=family,
        scale_id=custom_scale_id,
        engram=engram_cfg,
        looped=looped,
        routing=routing,
        custom_scale=scale_spec,
        engram_dropout=engram_drop,
        stabilized_routing=True,
    )

    vocab_kwargs = {
        "input_vocab_size": int(v_in),
        "output_vocab_size": int(v_out),
        "d_lexical": int(d_lexical) if d_lexical is not None else 0,
    }

    # Exact O(1) closed-form parameter breakdown matching `count_prospective_parameters` identically
    p_emb_exact = int(p_emb_dense)
    if use_engram:
        inj_l = engram_cfg.resolved_inject_layers(n_layers)
        p_core_scale_ref = int(scale_spec.exact_non_embedding_params)
        tot_eng_budget = int(round(float(engram_cfg.table_multiplier) * float(p_core_scale_ref)))
        per_l_eng = max(128, tot_eng_budget // max(1, len(inj_l)))
        tot_heads = len(engram_cfg.orders) * int(engram_cfg.n_heads)
        b_dim, b_rem = divmod(int(engram_cfg.d_mem), tot_heads)
        h_dims = [b_dim + (1 if idx < b_rem else 0) for idx in range(tot_heads)]
        raw_b = max(53, int(round(float(max(1, per_l_eng)) / float(engram_cfg.d_mem))))
        p_engram = 0
        for l_idx in inj_l:
            primes = distinct_primes_near(
                raw_b + int(l_idx) * 2,
                tot_heads,
                step_stride=6 + 2 * (int(l_idx) % 5),
            )
            p_engram += sum(int(primes[i]) * int(h_dims[i]) for i in range(tot_heads))
        d_m = int(engram_cfg.d_mem)
        gate_ov = len(inj_l) * (2 * d_model + d_m + 2 * d_model * d_m + d_m * d_m)
        p_core_active = int(p_ne_dense + gate_ov)
        p_realized = int(p_emb_exact + p_core_active + p_engram)
    else:
        p_engram = 0
        p_core_active = int(p_ne_dense)
        p_realized = int(p_tot_dense)

    meta: dict[str, Any] = {
        "config_id": cid,
        "scale_id": canon_scale_id,
        "target_p_total": int(target_tot),
        "n_params_total": p_realized,
        "n_params_active_core": p_core_active,
        "n_params_embedding": p_emb_exact,
        "n_params_sparse_engram": p_engram,
        "d_lexical": int(d_lexical) if d_lexical is not None else None,
        "engram_to_core_ratio": (
            float(p_engram) / float(max(1, p_core_active)) if use_engram else 0.0
        ),
        "embedding_fraction": float(p_emb_exact) / float(max(1, p_realized)),
        "total_param_rel_error": abs(float(p_realized - target_tot)) / float(max(1, target_tot)),
        "input_vocab_size": int(v_in),
        "output_vocab_size": int(v_out),
    }
    return arch_spec, vocab_kwargs, meta


@dataclass(frozen=True)
class ProspectiveRunSpec:
    """Self-contained run contract for Demand Diversity Matrix and Supply Data Collapse."""

    run_id: str
    experiment: str  # "demand_diversity_matrix" | "supply_data_collapse" (or legacy "exp1_demand" | "exp2_supply")
    phase: str  # "calibration" | "blind" | "measurement" (or legacy "stage1_calibrate", "stage2_blind", "exp2_*")
    config_id: str
    scale_id: str
    target_p_total: int
    m_superfamilies: int
    target_d_tokens: int
    epochs: int
    target_realized_tokens: int
    seed: int
    training_mask_rate: float = 0.15
    bpe_vocab_size: int = DEFAULT_BPE_VOCAB_SIZE
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    batch_size: int = 64
    grad_accum_steps: int = 1
    optimizer: str = "muon"
    lr_schedule: str = "wsd"
    weight_decay: float = 0.01
    muon_lr: float = 0.02
    precision: str = "bf16"
    eval_draws: int = DEFAULT_EVAL_DRAWS
    eval_max_sequences: int | None = None
    frozen_prediction_rel_path: str | None = None

    def __post_init__(self) -> None:
        assert_no_forbidden_infra_strings(self.run_id, label="run_id")
        canonicalize_experiment_name(self.experiment)
        canonicalize_prospective_phase(self.phase)
        if self.config_id not in ALL_PROSPECTIVE_CONFIG_IDS:
            raise ValueError(f"Unsupported config_id {self.config_id!r}")
        if int(self.m_superfamilies) < 2:
            raise ValueError(f"m_superfamilies must be >= 2, got {self.m_superfamilies}")
        if int(self.target_d_tokens) < 100:
            raise ValueError(f"target_d_tokens must be >= 100, got {self.target_d_tokens}")
        if int(self.target_realized_tokens) < 100:
            raise ValueError(f"target_realized_tokens must be >= 100, got {self.target_realized_tokens}")
        if not (0.01 <= float(self.training_mask_rate) <= 0.95):
            raise ValueError(f"training_mask_rate out of range: {self.training_mask_rate}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "phase": self.phase,
            "config_id": self.config_id,
            "scale_id": self.scale_id,
            "target_p_total": int(self.target_p_total),
            "m_superfamilies": int(self.m_superfamilies),
            "target_d_tokens": int(self.target_d_tokens),
            "epochs": int(self.epochs),
            "target_realized_tokens": int(self.target_realized_tokens),
            "seed": int(self.seed),
            "training_mask_rate": float(self.training_mask_rate),
            "bpe_vocab_size": int(self.bpe_vocab_size),
            "max_seq_len": int(self.max_seq_len),
            "batch_size": int(self.batch_size),
            "grad_accum_steps": int(self.grad_accum_steps),
            "optimizer": self.optimizer,
            "lr_schedule": self.lr_schedule,
            "weight_decay": float(self.weight_decay),
            "muon_lr": float(self.muon_lr),
            "precision": self.precision,
            "eval_draws": int(self.eval_draws),
            "eval_max_sequences": (
                int(self.eval_max_sequences) if self.eval_max_sequences is not None else None
            ),
            "frozen_prediction_rel_path": self.frozen_prediction_rel_path,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProspectiveRunSpec:
        return cls(
            run_id=str(data["run_id"]),
            experiment=str(data["experiment"]),
            phase=str(data["phase"]),
            config_id=str(data["config_id"]),
            scale_id=str(data["scale_id"]),
            target_p_total=int(data["target_p_total"]),
            m_superfamilies=int(data["m_superfamilies"]),
            target_d_tokens=int(data["target_d_tokens"]),
            epochs=int(data["epochs"]),
            target_realized_tokens=int(data["target_realized_tokens"]),
            seed=int(data["seed"]),
            training_mask_rate=float(data.get("training_mask_rate", 0.15)),
            bpe_vocab_size=int(data.get("bpe_vocab_size", DEFAULT_BPE_VOCAB_SIZE)),
            max_seq_len=int(data.get("max_seq_len", DEFAULT_MAX_SEQ_LEN)),
            batch_size=int(data.get("batch_size", 64)),
            grad_accum_steps=int(data.get("grad_accum_steps", 1)),
            optimizer=str(data.get("optimizer", "muon")),
            lr_schedule=str(data.get("lr_schedule", "wsd")),
            weight_decay=float(data.get("weight_decay", 0.01)),
            muon_lr=float(data.get("muon_lr", 0.02)),
            precision=str(data.get("precision", "bf16")),
            eval_draws=int(data.get("eval_draws", DEFAULT_EVAL_DRAWS)),
            eval_max_sequences=(
                int(data["eval_max_sequences"]) if data.get("eval_max_sequences") is not None else None
            ),
            frozen_prediction_rel_path=(
                str(data["frozen_prediction_rel_path"])
                if data.get("frozen_prediction_rel_path") is not None
                else None
            ),
        )


# --------------------------------------------------------------------------- #
# 3. Experiment 1 Controlled Fixed-D Nested Superfamily Corpus Builder
# --------------------------------------------------------------------------- #


def _derive_fold_topology(cath_h: str, cath_t: str) -> str:
    t = str(cath_t).strip()
    if t:
        return t
    h = str(cath_h).strip()
    if not h:
        return ""
    parts = h.split(".")
    if len(parts) == 4:
        return ".".join(parts[:3])
    if ":" in h:
        return h.split(":", 1)[0]
    if "_" in h:
        return h.rsplit("_", 1)[0]
    return h


def _slice_store_to_npz(
    path: Path,
    store: PackedSequenceStore,
    meta: Mapping[str, np.ndarray],
    selected_indices: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Slice a `PackedSequenceStore` by `selected_indices` and write compressed `.npz` without Python strings."""
    idx_arr = np.asarray(selected_indices, dtype=np.int64)
    n_sel = int(idx_arr.size)
    if n_sel == 0:
        raise ValueError(f"Cannot save empty split {path}")

    sel_lengths = store.lengths[idx_arr].astype(np.int32, copy=True)
    new_offsets = np.zeros(n_sel + 1, dtype=np.int64)
    np.cumsum(sel_lengths, out=new_offsets[1:])
    tot_tok = int(new_offsets[-1])
    new_flat = np.empty(tot_tok, dtype=np.uint8)

    cursor = 0
    src_flat = store.tokens_flat
    src_off = store.offsets
    for seq_i in idx_arr.tolist():
        s0 = int(src_off[seq_i])
        s1 = int(src_off[seq_i + 1])
        ln = s1 - s0
        new_flat[cursor : cursor + ln] = src_flat[s0:s1]
        cursor += ln

    sel_ids = np.asarray(meta["ids"][idx_arr], dtype=str)
    sel_h = np.asarray(meta["cath_h"][idx_arr], dtype=str)
    sel_t = np.asarray(meta["cath_t"][idx_arr], dtype=str)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            tokens_flat=new_flat,
            offsets=new_offsets,
            lengths=sel_lengths,
            ids=sel_ids,
            cath_h=sel_h,
            cath_t=sel_t,
        )
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "file": path.name,
        "n_sequences": n_sel,
        "total_tokens": tot_tok,
        "mean_length": float(tot_tok) / float(n_sel),
        "n_distinct_superfamilies": int(len(set(str(x) for x in sel_h.tolist() if str(x)))),
        "n_distinct_topologies": int(len(set(str(x) for x in sel_t.tolist() if str(x)))),
        "size_bytes": int(path.stat().st_size),
    }


def _compute_length_bin_edges(lengths: np.ndarray, n_bins: int) -> np.ndarray:
    """Compute strictly increasing integer quantile bin edges `[e_0, ..., e_B]` covering `lengths`."""
    l_min = int(lengths.min())
    l_max = int(lengths.max()) + 1
    if l_max - l_min <= n_bins:
        edges = np.linspace(l_min, l_max, max(2, l_max - l_min + 1), dtype=np.int64)
    else:
        qs = np.linspace(0.0, 1.0, int(n_bins) + 1)
        raw = np.floor(np.quantile(lengths.astype(np.float64), qs)).astype(np.int64)
        raw[0] = l_min
        raw[-1] = l_max
        dedup: list[int] = [int(raw[0])]
        for val in raw[1:]:
            iv = int(val)
            if iv > dedup[-1]:
                dedup.append(iv)
        if dedup[-1] < l_max:
            dedup.append(l_max)
        edges = np.asarray(dedup, dtype=np.int64)
    return edges


def _length_histogram_probs(
    lengths: np.ndarray,
    bin_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(seq_bin_probs, token_bin_probs)` over `bin_edges`."""
    n_bins = int(bin_edges.size - 1)
    bins = np.clip(np.searchsorted(bin_edges, lengths, side="right") - 1, 0, n_bins - 1)
    seq_counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
    tok_counts = np.bincount(bins, weights=lengths.astype(np.float64), minlength=n_bins)
    seq_probs = seq_counts / max(1.0, float(seq_counts.sum()))
    tok_probs = tok_counts / max(1.0, float(tok_counts.sum()))
    return seq_probs, tok_probs


def total_variation_distance(p: Sequence[float] | np.ndarray, q: Sequence[float] | np.ndarray) -> float:
    """Compute discrete Total Variation distance `0.5 * sum_b |p_b - q_b|`."""
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    return float(0.5 * np.abs(pa - qa).sum())


def _run_optional_diamond_leakage_audit(
    diamond_bin: Path,
    train_store: PackedSequenceStore,
    query_store: PackedSequenceStore,
    *,
    max_pident_exclusive: float,
    label: str,
) -> dict[str, Any]:
    """Run DIAMOND `blastp --very-sensitive` verifying zero hits >= `max_pident_exclusive`."""
    with tempfile.TemporaryDirectory(prefix="infosd_diamond_audit_") as tmp_d:
        tmp = Path(tmp_d)
        db_faa = tmp / "train.faa"
        q_faa = tmp / "query.faa"
        db_dmnd = tmp / "train.dmnd"
        hits_tsv = tmp / "hits.tsv"

        with db_faa.open("w", encoding="utf-8") as fh:
            for idx in range(train_store.n_sequences):
                fh.write(f">tr_{idx}\n{train_store.get_sequence(idx)}\n")
        with q_faa.open("w", encoding="utf-8") as fh:
            for idx in range(query_store.n_sequences):
                fh.write(f">q_{idx}\n{query_store.get_sequence(idx)}\n")

        subprocess.run(
            [str(diamond_bin), "makedb", "--in", str(db_faa), "--db", str(db_dmnd), "--quiet"],
            check=True,
        )
        subprocess.run(
            [
                str(diamond_bin),
                "blastp",
                "--db",
                str(db_dmnd),
                "--query",
                str(q_faa),
                "--out",
                str(hits_tsv),
                "--outfmt",
                "6",
                "qseqid",
                "sseqid",
                "pident",
                "--very-sensitive",
                "-b",
                "0.4",
                "-c",
                "1",
                "--max-target-seqs",
                "1",
                "--quiet",
            ],
            check=True,
        )
        max_obs = 0.0
        n_violations = 0
        if hits_tsv.is_file():
            for line in hits_tsv.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    pident = float(parts[2])
                    max_obs = max(max_obs, pident)
                    if pident >= float(max_pident_exclusive):
                        n_violations += 1
        if n_violations > 0:
            raise RuntimeError(
                f"DIAMOND zero-leakage audit failed on {label}: {n_violations} query hits >= "
                f"{max_pident_exclusive}% identity (max_pident={max_obs:.2f}%)."
            )
        return {
            "verified_with_diamond": True,
            "threshold_pident": float(max_pident_exclusive),
            "max_observed_pident": float(max_obs),
            "n_violations": 0,
        }


def _merge_packed_sequence_stores(
    stores_and_metas: Sequence[tuple[PackedSequenceStore, dict[str, np.ndarray]]],
) -> tuple[PackedSequenceStore, dict[str, np.ndarray]]:
    if len(stores_and_metas) == 1:
        return stores_and_metas[0]
    flats: list[np.ndarray] = []
    lengths_list: list[np.ndarray] = []
    ids_list: list[np.ndarray] = []
    h_list: list[np.ndarray] = []
    t_list: list[np.ndarray] = []
    for st, mt in stores_and_metas:
        flats.append(np.asarray(st.tokens_flat, dtype=np.uint8))
        lengths_list.append(np.asarray(st.lengths, dtype=np.int32))
        ids_list.append(np.asarray(mt["ids"], dtype=str))
        h_list.append(np.asarray(mt["cath_h"], dtype=str))
        t_list.append(np.asarray(mt["cath_t"], dtype=str))
    merged_lengths = np.concatenate(lengths_list, axis=0).astype(np.int32, copy=False)
    merged_offsets = np.zeros(int(merged_lengths.size) + 1, dtype=np.int64)
    np.cumsum(merged_lengths, out=merged_offsets[1:])
    merged_flat = np.concatenate(flats, axis=0).astype(np.uint8, copy=False)
    merged_store = PackedSequenceStore(
        tokens_flat=merged_flat,
        offsets=merged_offsets,
        lengths=merged_lengths,
    )
    merged_meta = {
        "ids": np.concatenate(ids_list, axis=0),
        "cath_h": np.concatenate(h_list, axis=0),
        "cath_t": np.concatenate(t_list, axis=0),
    }
    return merged_store, merged_meta


def _resolve_source_stores(
    *,
    source_bundle_dir: Path | None,
    train_npz: Path | None,
    extra_train_npzs: Sequence[Path] | None = None,
    unseen_fold_npz: Path | None,
    train_fasta: Path | None,
    cath_tsv: Path | None,
    unseen_fold_fasta: Path | None,
    min_len: int,
    max_len: int,
    n_unseen_fold_fallback: int,
    seed: int,
) -> tuple[PackedSequenceStore, dict[str, np.ndarray], PackedSequenceStore, dict[str, np.ndarray]]:
    """Load `(source_train_store, train_meta, unseen_fold_store, unseen_fold_meta)` from NPZ or FASTA."""
    resolved_tr_npz = train_npz
    resolved_unf_npz = unseen_fold_npz
    if source_bundle_dir is not None:
        splits_dir = Path(source_bundle_dir) / "splits"
        if resolved_tr_npz is None:
            pref = splits_dir / "train_s3_4_expanded_balanced_full.npz"
            if pref.is_file():
                resolved_tr_npz = pref
            else:
                cands = sorted(splits_dir.glob("train_*.npz"))
                if not cands:
                    raise FileNotFoundError(f"No train_*.npz found in {splits_dir}")
                resolved_tr_npz = max(cands, key=lambda p: p.stat().st_size)
        if resolved_unf_npz is None:
            for name in ("eval_unseen_fold.npz", "unseen_fold.npz"):
                cand = splits_dir / name
                if cand.is_file():
                    resolved_unf_npz = cand
                    break

    if resolved_tr_npz is not None:
        npz_paths = [Path(resolved_tr_npz)] + [Path(p) for p in (extra_train_npzs or ())]
        tr_store, tr_meta = _merge_packed_sequence_stores([load_packed_split_npz(p) for p in npz_paths])
    elif train_fasta is not None and cath_tsv is not None:
        cath_map = load_single_cath_mapping_tsv(Path(cath_tsv))
        assert isinstance(cath_map, dict)
        recs: list[AnnotatedSequence] = []
        for cid, acc, seq in iter_uniref50_fasta(Path(train_fasta), min_len=min_len, max_len=max_len):
            sf = cath_map.get(acc, "") or cath_map.get(cid, "")
            if not sf:
                continue
            top = cath_topology_of(sf) if len(sf.split(".")) == 4 else _derive_fold_topology(sf, "")
            recs.append(AnnotatedSequence(seq_id=cid, sequence=seq, cath_h=sf, cath_t=top))
        if not recs:
            raise ValueError(f"No annotated sequences loaded from {train_fasta} + {cath_tsv}")
        tr_store = PackedSequenceStore.from_sequences([r.sequence for r in recs])
        tr_meta = {
            "ids": np.asarray([r.seq_id for r in recs], dtype=str),
            "cath_h": np.asarray([r.cath_h for r in recs], dtype=str),
            "cath_t": np.asarray([r.cath_t for r in recs], dtype=str),
        }
    else:
        raise ValueError(
            "Provide either --source-bundle-dir, --train-npz, or (--train-fasta and --cath-tsv)."
        )

    if resolved_unf_npz is not None:
        unf_store, unf_meta = load_packed_split_npz(Path(resolved_unf_npz))
        return tr_store, tr_meta, unf_store, unf_meta

    if unseen_fold_fasta is not None:
        cath_map_u = load_single_cath_mapping_tsv(Path(cath_tsv)) if cath_tsv is not None else {}
        assert isinstance(cath_map_u, dict)
        u_recs: list[AnnotatedSequence] = []
        for cid, acc, seq in iter_uniref50_fasta(
            Path(unseen_fold_fasta), min_len=min_len, max_len=max_len
        ):
            sf = cath_map_u.get(acc, "") or cath_map_u.get(cid, "") or f"unseen_fold.{len(u_recs)}"
            top = _derive_fold_topology(sf, "")
            u_recs.append(AnnotatedSequence(seq_id=cid, sequence=seq, cath_h=sf, cath_t=top))
        unf_store = PackedSequenceStore.from_sequences([r.sequence for r in u_recs])
        unf_meta = {
            "ids": np.asarray([r.seq_id for r in u_recs], dtype=str),
            "cath_h": np.asarray([r.cath_h for r in u_recs], dtype=str),
            "cath_t": np.asarray([r.cath_t for r in u_recs], dtype=str),
        }
        return tr_store, tr_meta, unf_store, unf_meta

    # Carve out a strictly fold-disjoint unseen-fold split from minor topologies of tr_store
    top_to_indices: dict[str, list[int]] = defaultdict(list)
    cath_h_arr = tr_meta["cath_h"]
    cath_t_arr = tr_meta["cath_t"]
    for idx in range(tr_store.n_sequences):
        ln = int(tr_store.lengths[idx])
        if not (min_len <= ln <= max_len):
            continue
        top = _derive_fold_topology(str(cath_h_arr[idx]), str(cath_t_arr[idx]))
        if top:
            top_to_indices[top].append(idx)

    rng = np.random.default_rng(int(seed) + 7919)
    # Sort topologies ascending by superfamily count so holding out topologies preserves large M capacity
    top_list = sorted(top_to_indices.keys(), key=lambda t: (len(top_to_indices[t]), t))
    n_hold_tops = max(1, min(len(top_list) // 8, 64))
    perm_pool = top_list[: max(n_hold_tops * 2, n_hold_tops)]
    rng.shuffle(perm_pool)
    held_tops = set(perm_pool[:n_hold_tops])

    unf_indices: list[int] = []
    for t in sorted(held_tops):
        unf_indices.extend(top_to_indices[t])
    if len(unf_indices) > int(n_unseen_fold_fallback):
        rng.shuffle(unf_indices)
        unf_indices = sorted(unf_indices[: int(n_unseen_fold_fallback)])

    idx_np = np.asarray(unf_indices, dtype=np.int64)
    unf_seqs = [tr_store.get_tokens(int(i)) for i in idx_np.tolist()]
    unf_store = PackedSequenceStore.from_encoded(unf_seqs)
    unf_meta = {
        "ids": np.asarray(tr_meta["ids"][idx_np], dtype=str),
        "cath_h": np.asarray(tr_meta["cath_h"][idx_np], dtype=str),
        "cath_t": np.asarray(
            [_derive_fold_topology(str(tr_meta["cath_h"][i]), str(tr_meta["cath_t"][i])) for i in idx_np.tolist()],
            dtype=str,
        ),
    }
    return tr_store, tr_meta, unf_store, unf_meta


def build_fixed_d_demand_bundles(
    output_bundle_dir: Path | str,
    *,
    source_bundle_dir: Path | str | None = None,
    train_npz: Path | str | None = None,
    extra_train_npzs: Sequence[Path | str] | None = None,
    unseen_fold_npz: Path | str | None = None,
    train_fasta: Path | str | None = None,
    cath_tsv: Path | str | None = None,
    unseen_fold_fasta: Path | str | None = None,
    target_d_tokens: int = DEFAULT_TARGET_D_TOKENS,
    calibration_m_tiers: Sequence[int] = DEMAND_CALIBRATION_M_TIERS,
    blind_m_tiers: Sequence[int] = DEMAND_BLIND_M_TIERS,
    token_abs_tol: int = 500,
    n_length_bins: int = 8,
    max_tv_distance: float = 0.03,
    max_mean_len_rel_diff: float = 0.02,
    min_len: int = DEFAULT_MIN_SEQ_LEN,
    max_len: int = DEFAULT_MAX_SEQ_LEN,
    n_unseen_fold_eval: int = 2048,
    n_unseen_homolog_eval: int = 2048,
    n_train_eval: int = 1024,
    diamond_bin: Path | str | None = None,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Build 5 strictly fixed-D, nested-superfamily, length-matched natural training bundles + holdouts.

    Guarantees:
      1. Exact fixed true-residue count `|D_M - target_d_tokens| <= token_abs_tol` (`<= 500`) across all M.
      2. Strictly nested superfamily sets `S_{M_1} ⊂ S_{M_2} ⊂ ... ⊂ S_{M_K}` with balanced `D / M` quotas.
      3. Matched sequence-length histogram (`max_bin_tv_distance < 0.03`, mean length diff `< 2%`).
      4. Shared zero-leakage unseen-fold split `F` (fold-topology & sequence disjoint from all 5 pools)
         and per-M balanced disjoint unseen-homolog split `H_M`.
    """
    out_dir = Path(output_bundle_dir).resolve()
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    cal_tiers = tuple(sorted(int(m) for m in calibration_m_tiers))
    bld_tiers = tuple(sorted(int(m) for m in blind_m_tiers))
    if not cal_tiers or not bld_tiers:
        raise ValueError("Both calibration_m_tiers and blind_m_tiers must be non-empty")
    if max(cal_tiers) >= min(bld_tiers):
        raise ValueError(
            f"Blind M tiers {bld_tiers} must be strictly larger than calibration M tiers {cal_tiers}"
        )
    all_m_tiers = cal_tiers + bld_tiers
    d_target = int(target_d_tokens)
    abs_tol = max(1, int(token_abs_tol))

    tr_store, tr_meta, raw_unf_store, raw_unf_meta = _resolve_source_stores(
        source_bundle_dir=Path(source_bundle_dir) if source_bundle_dir is not None else None,
        train_npz=Path(train_npz) if train_npz is not None else None,
        extra_train_npzs=[Path(p) for p in extra_train_npzs] if extra_train_npzs else None,
        unseen_fold_npz=Path(unseen_fold_npz) if unseen_fold_npz is not None else None,
        train_fasta=Path(train_fasta) if train_fasta is not None else None,
        cath_tsv=Path(cath_tsv) if cath_tsv is not None else None,
        unseen_fold_fasta=Path(unseen_fold_fasta) if unseen_fold_fasta is not None else None,
        min_len=min_len,
        max_len=max_len,
        n_unseen_fold_fallback=n_unseen_fold_eval,
        seed=seed,
    )

    # 1. Deduplicate and filter unseen-fold split F in zero-copy memoryview over uint8 tokens
    unf_mv = memoryview(raw_unf_store.tokens_flat)
    unf_off = raw_unf_store.offsets
    unf_len = raw_unf_store.lengths
    seen_seq_digests: set[bytes] = set()
    forbidden_topologies: set[str] = set()
    forbidden_superfamilies: set[str] = set()
    unf_keep_indices: list[int] = []

    for idx in range(raw_unf_store.n_sequences):
        h_code = str(raw_unf_meta["cath_h"][idx]).strip()
        t_code = _derive_fold_topology(h_code, str(raw_unf_meta["cath_t"][idx]))
        if h_code:
            forbidden_superfamilies.add(h_code)
        if t_code:
            forbidden_topologies.add(t_code)
        ln = int(unf_len[idx])
        if not (min_len <= ln <= max_len):
            continue
        s0, s1 = int(unf_off[idx]), int(unf_off[idx + 1])
        dig = hashlib.blake2b(unf_mv[s0:s1], digest_size=16).digest()
        if dig in seen_seq_digests:
            continue
        seen_seq_digests.add(dig)
        unf_keep_indices.append(idx)

    if not unf_keep_indices:
        raise ValueError("Unseen-fold split has 0 valid sequences within [min_len, max_len]")
    if len(unf_keep_indices) > int(n_unseen_fold_eval):
        rng_u = np.random.default_rng(int(seed) + 101)
        chosen_u = rng_u.choice(len(unf_keep_indices), size=int(n_unseen_fold_eval), replace=False)
        unf_keep_indices = [unf_keep_indices[int(i)] for i in sorted(chosen_u)]

    # Normalize cath_t in raw_unf_meta before saving
    unf_norm_meta = {
        "ids": raw_unf_meta["ids"],
        "cath_h": raw_unf_meta["cath_h"],
        "cath_t": np.asarray(
            [
                _derive_fold_topology(str(raw_unf_meta["cath_h"][i]), str(raw_unf_meta["cath_t"][i]))
                for i in range(raw_unf_store.n_sequences)
            ],
            dtype=str,
        ),
    }
    unf_summary = _slice_store_to_npz(
        splits_dir / "eval_unseen_fold.npz",
        raw_unf_store,
        unf_norm_meta,
        unf_keep_indices,
    )
    saved_unf_store, _ = load_packed_split_npz(splits_dir / "eval_unseen_fold.npz")

    # 2. Single-pass zero-leakage deduplication & superfamily grouping over training candidate pool
    tr_mv = memoryview(tr_store.tokens_flat)
    tr_off = tr_store.offsets
    tr_lengths = tr_store.lengths
    tr_cath_h = tr_meta["cath_h"]
    tr_cath_t = tr_meta["cath_t"]

    fam_to_indices: dict[str, list[int]] = defaultdict(list)
    derived_t_all = np.empty(tr_store.n_sequences, dtype=object)

    for idx in range(tr_store.n_sequences):
        ln = int(tr_lengths[idx])
        if not (min_len <= ln <= max_len):
            derived_t_all[idx] = ""
            continue
        sf = str(tr_cath_h[idx]).strip()
        if not sf or sf in forbidden_superfamilies:
            derived_t_all[idx] = ""
            continue
        top = _derive_fold_topology(sf, str(tr_cath_t[idx]))
        derived_t_all[idx] = top
        if top and top in forbidden_topologies:
            continue
        s0, s1 = int(tr_off[idx]), int(tr_off[idx + 1])
        dig = hashlib.blake2b(tr_mv[s0:s1], digest_size=16).digest()
        if dig in seen_seq_digests:
            continue
        seen_seq_digests.add(dig)
        fam_to_indices[sf].append(idx)

    tr_norm_meta = {
        "ids": tr_meta["ids"],
        "cath_h": tr_cath_h,
        "cath_t": np.asarray(derived_t_all, dtype=str),
    }

    # 3. Pre-reserve disjoint unseen-homolog holdouts per superfamily BEFORE any training selection
    rng = np.random.default_rng(int(seed))
    fam_train_pool: dict[str, np.ndarray] = {}
    fam_homolog_pool: dict[str, np.ndarray] = {}
    fam_train_tokens: dict[str, int] = {}

    max_hom_per_fam = max(2, int(math.ceil(float(n_unseen_homolog_eval) / float(min(all_m_tiers)))) + 1)
    for sf in sorted(fam_to_indices.keys()):
        idxs = np.asarray(fam_to_indices[sf], dtype=np.int64)
        if idxs.size < 2:
            continue
        perm = rng.permutation(idxs.size)
        shuf = idxs[perm]
        n_hold = min(max_hom_per_fam, max(1, int(shuf.size // 8)))
        if shuf.size - n_hold < 1:
            n_hold = 1
        hom_idxs = shuf[:n_hold]
        trn_idxs = shuf[n_hold:]
        fam_homolog_pool[sf] = hom_idxs
        fam_train_pool[sf] = trn_idxs
        fam_train_tokens[sf] = int(tr_lengths[trn_idxs].sum())

    # 3b. When `diamond_bin` is supplied, enforce scale-invariant `<30%` train-vs-unseen_fold and
    # `<50%` train-vs-unseen_homolog sequence-identity separation BEFORE selecting nested pools
    # (essential when `train_npz` is clustered at UniRef90 90% rather than UniRef50 50%).
    if diamond_bin is not None and fam_train_pool:
        dmnd_exe_pre = Path(diamond_bin)
        with tempfile.TemporaryDirectory(prefix="infosd_demand_presep_", dir=str(splits_dir.parent)) as pre_td:
            pre_tmp = Path(pre_td)
            tr_faa = pre_tmp / "cand_train.faa"
            tr_db = pre_tmp / "cand_train.dmnd"
            unf_faa = pre_tmp / "unf.faa"
            hom_faa = pre_tmp / "hom.faa"
            unf_hits = pre_tmp / "unf_hits.tsv"
            hom_hits = pre_tmp / "hom_hits.tsv"

            idx_to_sf: dict[int, str] = {}
            with tr_faa.open("w", encoding="utf-8", buffering=1 << 20) as fh_t:
                for sf, trn_arr in fam_train_pool.items():
                    for tidx in trn_arr.tolist():
                        idx_to_sf[int(tidx)] = sf
                        fh_t.write(f">tr_{int(tidx)}\n{tr_store.get_sequence(int(tidx))}\n")
            with unf_faa.open("w", encoding="utf-8") as fh_u:
                for uidx in range(saved_unf_store.n_sequences):
                    fh_u.write(f">unf_{uidx}\n{saved_unf_store.get_sequence(uidx)}\n")
            with hom_faa.open("w", encoding="utf-8", buffering=1 << 20) as fh_h:
                for sf, hom_arr in fam_homolog_pool.items():
                    for hidx in hom_arr.tolist():
                        idx_to_sf[int(hidx)] = sf
                        fh_h.write(f">hom_{int(hidx)}\n{tr_store.get_sequence(int(hidx))}\n")

            subprocess.run(
                [str(dmnd_exe_pre), "makedb", "--in", str(tr_faa), "--db", str(tr_db), "--threads", "4", "--quiet"],
                check=True,
            )
            subprocess.run(
                [
                    str(dmnd_exe_pre),
                    "blastp",
                    "--db",
                    str(tr_db),
                    "--query",
                    str(unf_faa),
                    "--out",
                    str(unf_hits),
                    "--outfmt",
                    "6",
                    "qseqid",
                    "sseqid",
                    "pident",
                    "--very-sensitive",
                    "--evalue",
                    "10.0",
                    "--max-target-seqs",
                    "10000",
                    "-b",
                    "0.4",
                    "-c",
                    "1",
                    "--threads",
                    "4",
                    "--quiet",
                ],
                check=True,
            )
            evict_tr: set[int] = set()
            if unf_hits.is_file():
                with unf_hits.open("r", encoding="utf-8") as fh:
                    for ln in fh:
                        pts = ln.strip().split("\t")
                        if len(pts) >= 3 and float(pts[2]) >= 29.0:
                            evict_tr.add(int(pts[1].split("_", 1)[1]))

            subprocess.run(
                [
                    str(dmnd_exe_pre),
                    "blastp",
                    "--db",
                    str(tr_db),
                    "--query",
                    str(hom_faa),
                    "--out",
                    str(hom_hits),
                    "--outfmt",
                    "6",
                    "qseqid",
                    "sseqid",
                    "pident",
                    "--very-sensitive",
                    "--evalue",
                    "10.0",
                    "--max-target-seqs",
                    "5000",
                    "-b",
                    "0.4",
                    "-c",
                    "1",
                    "--threads",
                    "4",
                    "--quiet",
                ],
                check=True,
            )
            fam_tr_remaining: dict[str, set[int]] = {
                sf: {int(x) for x in arr.tolist() if int(x) not in evict_tr}
                for sf, arr in fam_train_pool.items()
            }
            fam_hom_remaining: dict[str, set[int]] = {
                sf: {int(x) for x in arr.tolist()}
                for sf, arr in fam_homolog_pool.items()
            }
            if hom_hits.is_file():
                with hom_hits.open("r", encoding="utf-8") as fh:
                    for ln in fh:
                        pts = ln.strip().split("\t")
                        if len(pts) < 3 or float(pts[2]) < 49.0:
                            continue
                        h_id = int(pts[0].split("_", 1)[1])
                        t_id = int(pts[1].split("_", 1)[1])
                        sf_t = idx_to_sf.get(t_id, "")
                        sf_h = idx_to_sf.get(h_id, "")
                        tr_set = fam_tr_remaining.get(sf_t)
                        hom_set = fam_hom_remaining.get(sf_h)
                        if tr_set is None or t_id not in tr_set:
                            continue
                        if hom_set is not None and h_id not in hom_set:
                            continue
                        if len(tr_set) >= 2:
                            tr_set.discard(t_id)
                        elif hom_set is not None:
                            hom_set.discard(h_id)

            for sf in list(fam_train_pool.keys()):
                tr_keep = sorted(fam_tr_remaining.get(sf, set()))
                hom_keep = sorted(fam_hom_remaining.get(sf, set()))
                if not tr_keep or not hom_keep:
                    fam_train_pool.pop(sf, None)
                    fam_homolog_pool.pop(sf, None)
                    fam_train_tokens.pop(sf, None)
                else:
                    trn_arr_new = np.asarray(tr_keep, dtype=np.int64)
                    fam_train_pool[sf] = trn_arr_new
                    fam_homolog_pool[sf] = np.asarray(hom_keep, dtype=np.int64)
                    fam_train_tokens[sf] = int(tr_lengths[trn_arr_new].sum())

    m_max = max(all_m_tiers)
    if len(fam_train_pool) < m_max:
        raise ValueError(
            f"Source pool only contains {len(fam_train_pool)} eligible zero-leakage superfamilies "
            f"(with >=2 sequences), fewer than max blind tier M={m_max}."
        )

    # 4. Select strictly nested superfamily sets S_{M_1} ⊂ S_{M_2} ⊂ ... ⊂ S_{M_K}
    # For each tier M_k, prefer superfamilies with >= 0.85 * (D / M_k) available train tokens,
    # drawing in a seeded order among eligible superfamilies so length distribution stays natural!
    nested_sets: dict[int, list[str]] = {}
    chosen_so_far: list[str] = []
    chosen_set: set[str] = set()
    all_fams_sorted_by_cap = sorted(
        fam_train_pool.keys(),
        key=lambda sf: (-fam_train_tokens[sf], sf),
    )

    for m_tier in all_m_tiers:
        need_new = int(m_tier) - len(chosen_so_far)
        if need_new < 0:
            raise ValueError(f"M tiers must be strictly increasing, got {all_m_tiers}")
        quota_m = float(d_target) / float(m_tier)
        min_pref_tok = int(0.85 * quota_m)
        remaining = [sf for sf in all_fams_sorted_by_cap if sf not in chosen_set]
        ample = [sf for sf in remaining if fam_train_tokens[sf] >= min_pref_tok]
        if len(ample) >= need_new:
            perm_a = rng.permutation(len(ample))
            picked = [ample[int(i)] for i in perm_a[:need_new]]
        else:
            # Take all ample families plus top-capacity remaining families
            ample_set = set(ample)
            fallback = [sf for sf in remaining if sf not in ample_set][: (need_new - len(ample))]
            picked = list(ample) + fallback
        picked.sort()
        chosen_so_far = chosen_so_far + picked
        chosen_set.update(picked)
        nested_sets[int(m_tier)] = list(chosen_so_far)

        avail_sum = sum(fam_train_tokens[sf] for sf in chosen_so_far)
        if avail_sum < d_target - abs_tol:
            raise ValueError(
                f"Insufficient training tokens ({avail_sum:,}) across M={m_tier} superfamilies "
                f"for target_d_tokens={d_target:,}."
            )

    # 5. Compute shared quantile length bins and feasible target token-bin distribution across all M tiers
    all_smax_indices = np.concatenate([fam_train_pool[sf] for sf in nested_sets[m_max]])
    bin_edges = _compute_length_bin_edges(tr_lengths[all_smax_indices], int(n_length_bins))
    n_bins = int(bin_edges.size - 1)
    seq_bin_of_all = np.clip(
        np.searchsorted(bin_edges, tr_lengths, side="right") - 1,
        0,
        n_bins - 1,
    )

    natural_tier_seq_probs: list[np.ndarray] = []
    natural_tier_tok_probs: list[np.ndarray] = []
    for m_tier in (all_m_tiers[0], all_m_tiers[-1]):
        tier_idxs = np.concatenate([fam_train_pool[sf] for sf in nested_sets[m_tier]])
        s_probs_n, t_probs_n = _length_histogram_probs(tr_lengths[tier_idxs], bin_edges)
        natural_tier_seq_probs.append(s_probs_n)
        natural_tier_tok_probs.append(t_probs_n)
    target_seq_probs = 0.5 * (natural_tier_seq_probs[0] + natural_tier_seq_probs[1])
    target_seq_probs = target_seq_probs / float(target_seq_probs.sum())
    target_tok_probs = 0.5 * (natural_tier_tok_probs[0] + natural_tier_tok_probs[1])
    target_tok_probs = target_tok_probs / float(target_tok_probs.sum())

    # 6. Build each fixed-D, length-matched, quota-balanced training split + homolog/train-eval holdouts
    tier_manifests: dict[str, Any] = {}
    tier_seq_probs: dict[int, np.ndarray] = {}
    tier_tok_probs: dict[int, np.ndarray] = {}
    tier_mean_lengths: dict[int, float] = {}
    diamond_exe = Path(diamond_bin) if diamond_bin is not None else None

    for m_tier in all_m_tiers:
        active_fams = nested_sets[m_tier]
        quota_per_fam = float(d_target) / float(m_tier)
        bin_tok_targets = target_tok_probs * float(d_target)

        # Organize each family's candidate sequences by length bin
        fam_bin_queues: list[list[list[int]]] = []
        fam_cur_tokens = np.zeros(m_tier, dtype=np.int64)
        fam_rem_counts = np.zeros(m_tier, dtype=np.int64)
        rng_m = np.random.default_rng(int(seed) + 31 * int(m_tier))

        for f_i, sf in enumerate(active_fams):
            pool_f = fam_train_pool[sf]
            p_ord = rng_m.permutation(pool_f.size)
            bins_f: list[list[int]] = [[] for _ in range(n_bins)]
            for idx_val in pool_f[p_ord].tolist():
                bins_f[int(seq_bin_of_all[idx_val])].append(int(idx_val))
            fam_bin_queues.append(bins_f)
            fam_rem_counts[f_i] = int(pool_f.size)

        selected_by_fam_bin: list[list[list[int]]] = [
            [[] for _ in range(n_bins)] for _ in range(m_tier)
        ]
        cur_bin_tokens = np.zeros(n_bins, dtype=np.float64)
        cur_total_tokens = 0

        # Ensure every single active superfamily contributes at least 1 sequence first
        init_order = rng_m.permutation(m_tier).tolist()
        for f_i in init_order:
            avail_bins = [b for b in range(n_bins) if fam_bin_queues[f_i][b]]
            if not avail_bins:
                continue
            best_b = max(
                avail_bins,
                key=lambda b: (bin_tok_targets[b] - cur_bin_tokens[b]) / max(1.0, bin_tok_targets[b]),
            )
            seq_idx = fam_bin_queues[f_i][best_b].pop()
            ln = int(tr_lengths[seq_idx])
            selected_by_fam_bin[f_i][best_b].append(seq_idx)
            fam_cur_tokens[f_i] += ln
            fam_rem_counts[f_i] -= 1
            cur_bin_tokens[best_b] += float(ln)
            cur_total_tokens += ln

        # Round-robin deficit-guided water-filling up to d_target
        while cur_total_tokens < d_target:
            active_f_indices = np.flatnonzero(fam_rem_counts > 0)
            if active_f_indices.size == 0:
                break
            # Process families currently lowest in realized tokens first for balanced D / M quotas
            sorted_f = active_f_indices[np.argsort(fam_cur_tokens[active_f_indices], kind="mergesort")]
            made_progress = False
            for f_i in sorted_f.tolist():
                if cur_total_tokens >= d_target:
                    break
                queues_f = fam_bin_queues[f_i]
                avail_bins = [b for b in range(n_bins) if queues_f[b]]
                if not avail_bins:
                    fam_rem_counts[f_i] = 0
                    continue
                best_b = max(
                    avail_bins,
                    key=lambda b: (bin_tok_targets[b] - cur_bin_tokens[b]) / max(1.0, bin_tok_targets[b]),
                )
                seq_idx = queues_f[best_b].pop()
                ln = int(tr_lengths[seq_idx])
                selected_by_fam_bin[f_i][best_b].append(seq_idx)
                fam_cur_tokens[f_i] += ln
                fam_rem_counts[f_i] -= 1
                cur_bin_tokens[best_b] += float(ln)
                cur_total_tokens += ln
                made_progress = True
            if not made_progress:
                break

        # Within-family bin-rebalancing swaps to drive length-bin TV distance < 0.005
        fams_by_bin_reserve: list[list[int]] = [[] for _ in range(n_bins)]
        for f_i in range(m_tier):
            for b in range(n_bins):
                if fam_bin_queues[f_i][b]:
                    fams_by_bin_reserve[b].append(f_i)

        max_rebal_iters = min(4096, max(256, m_tier * 2))
        for _ in range(max_rebal_iters):
            cur_probs = cur_bin_tokens / max(1.0, float(cur_total_tokens))
            if total_variation_distance(cur_probs, target_tok_probs) <= 0.004:
                break
            over_b = int(np.argmax(cur_probs - target_tok_probs))
            under_b = int(np.argmin(cur_probs - target_tok_probs))
            if over_b == under_b:
                break
            swapped = False
            cand_fams = fams_by_bin_reserve[under_b]
            for pos_f in range(len(cand_fams) - 1, -1, -1):
                f_i = cand_fams[pos_f]
                if not fam_bin_queues[f_i][under_b]:
                    cand_fams.pop(pos_f)
                    continue
                if len(selected_by_fam_bin[f_i][over_b]) >= 1 and (
                    sum(len(x) for x in selected_by_fam_bin[f_i]) >= 2
                    or len(selected_by_fam_bin[f_i][over_b]) >= 1
                ):
                    out_idx = selected_by_fam_bin[f_i][over_b].pop()
                    in_idx = fam_bin_queues[f_i][under_b].pop()
                    fam_bin_queues[f_i][over_b].append(out_idx)
                    if f_i not in fams_by_bin_reserve[over_b]:
                        fams_by_bin_reserve[over_b].append(f_i)
                    selected_by_fam_bin[f_i][under_b].append(in_idx)
                    l_out = int(tr_lengths[out_idx])
                    l_in = int(tr_lengths[in_idx])
                    cur_bin_tokens[over_b] -= float(l_out)
                    cur_bin_tokens[under_b] += float(l_in)
                    fam_cur_tokens[f_i] += l_in - l_out
                    cur_total_tokens += l_in - l_out
                    swapped = True
                    break
            if not swapped:
                break

        # Flatten selected indices (preserving >=1 seq per family) & fine-trim to exact d_target
        fam_seq_counts = np.zeros(m_tier, dtype=np.int64)
        selected_pairs: list[tuple[int, int, int]] = []  # (seq_idx, f_i, bin_b)
        reserve_pairs: list[tuple[int, int, int]] = []
        for f_i in range(m_tier):
            for b in range(n_bins):
                for s_idx in selected_by_fam_bin[f_i][b]:
                    selected_pairs.append((s_idx, f_i, b))
                    fam_seq_counts[f_i] += 1
                for r_idx in fam_bin_queues[f_i][b]:
                    reserve_pairs.append((r_idx, f_i, b))

        rng_m.shuffle(selected_pairs)  # type: ignore[arg-type]
        rng_m.shuffle(reserve_pairs)  # type: ignore[arg-type]

        # Drop excess sequences from overweight bins without emptying any superfamily
        while cur_total_tokens > d_target + abs_tol and len(selected_pairs) > m_tier:
            over_b = int(np.argmax(cur_bin_tokens - bin_tok_targets))
            drop_pos = -1
            for p_idx in range(len(selected_pairs) - 1, -1, -1):
                s_idx, f_i, b = selected_pairs[p_idx]
                if fam_seq_counts[f_i] > 1 and (b == over_b or drop_pos < 0):
                    drop_pos = p_idx
                    if b == over_b:
                        break
            if drop_pos < 0:
                break
            s_idx, f_i, b = selected_pairs.pop(drop_pos)
            ln = int(tr_lengths[s_idx])
            fam_seq_counts[f_i] -= 1
            cur_bin_tokens[b] -= float(ln)
            cur_total_tokens -= ln
            reserve_pairs.append((s_idx, f_i, b))

        # Add closest-length reserve sequence if below d_target - abs_tol
        while cur_total_tokens < d_target - abs_tol and reserve_pairs:
            gap = d_target - cur_total_tokens
            best_r_pos = -1
            best_err = abs(gap)
            scan_limit = min(len(reserve_pairs), 2048)
            for r_pos in range(scan_limit):
                r_idx, _, _ = reserve_pairs[r_pos]
                err = abs(gap - int(tr_lengths[r_idx]))
                if err < best_err or best_r_pos < 0:
                    best_err = err
                    best_r_pos = r_pos
                    if err <= min(16, abs_tol):
                        break
            if best_r_pos < 0:
                break
            r_idx, f_i, b = reserve_pairs.pop(best_r_pos)
            ln = int(tr_lengths[r_idx])
            if cur_total_tokens + ln > d_target + max(abs_tol, max_len):
                continue
            selected_pairs.append((r_idx, f_i, b))
            fam_seq_counts[f_i] += 1
            cur_bin_tokens[b] += float(ln)
            cur_total_tokens += ln

        # Exact 1-for-1 tail length swap if still outside abs_tol
        if abs(cur_total_tokens - d_target) > abs_tol and reserve_pairs and selected_pairs:
            tail_sel = selected_pairs[-min(256, len(selected_pairs)) :]
            tail_offset = len(selected_pairs) - len(tail_sel)
            cand_res = reserve_pairs[: min(2048, len(reserve_pairs))]
            best_gap = abs(cur_total_tokens - d_target)
            best_swap: tuple[int, int] | None = None
            for loc_s, (s_idx, _, _) in enumerate(tail_sel):
                ls = int(tr_lengths[s_idx])
                for loc_r, (r_idx, _, _) in enumerate(cand_res):
                    lr = int(tr_lengths[r_idx])
                    g = abs((cur_total_tokens - ls + lr) - d_target)
                    if g < best_gap:
                        best_gap = g
                        best_swap = (tail_offset + loc_s, loc_r)
                        if g <= abs_tol // 4:
                            break
                if best_gap <= abs_tol // 4:
                    break
            if best_swap is not None:
                si, ri = best_swap
                s_idx, sf_i, sb = selected_pairs[si]
                r_idx, rf_i, rb = reserve_pairs[ri]
                if sf_i == rf_i or fam_seq_counts[sf_i] > 1:
                    selected_pairs[si] = (r_idx, rf_i, rb)
                    reserve_pairs[ri] = (s_idx, sf_i, sb)
                    fam_seq_counts[sf_i] -= 1
                    fam_seq_counts[rf_i] += 1
                    cur_total_tokens += int(tr_lengths[r_idx]) - int(tr_lengths[s_idx])

        if abs(cur_total_tokens - d_target) > abs_tol:
            raise RuntimeError(
                f"Failed to match fixed-D token budget for M={m_tier}: realized={cur_total_tokens:,}, "
                f"target={d_target:,}, tol={abs_tol}"
            )

        # Post-trim joint (seq_probs + tok_probs) bin polish preserving fixed-D token tolerance!
        if reserve_pairs and len(selected_pairs) >= 4:
            cur_s_cnt = np.zeros(n_bins, dtype=np.float64)
            cur_t_cnt = np.zeros(n_bins, dtype=np.float64)
            for s_idx, _, b in selected_pairs:
                cur_s_cnt[b] += 1.0
                cur_t_cnt[b] += float(tr_lengths[s_idx])
            n_sel_f = float(len(selected_pairs))

            for _ in range(min(512, len(selected_pairs) * 4)):
                s_pr = cur_s_cnt / max(1.0, n_sel_f)
                t_pr = cur_t_cnt / max(1.0, float(cur_total_tokens))
                tv_s = total_variation_distance(s_pr, target_seq_probs)
                tv_t = total_variation_distance(t_pr, target_tok_probs)
                if max(tv_s, tv_t) <= 0.006:
                    break
                diff_vec = (s_pr - target_seq_probs) if tv_s >= tv_t else (t_pr - target_tok_probs)
                over_b = int(np.argmax(diff_vec))
                under_b = int(np.argmin(diff_vec))
                if over_b == under_b:
                    break
                did_swap = False
                for si, (s_idx, sf_i, sb) in enumerate(selected_pairs):
                    if sb != over_b:
                        continue
                    ls = int(tr_lengths[s_idx])
                    for ri, (r_idx, rf_i, rb) in enumerate(reserve_pairs):
                        if rb != under_b:
                            continue
                        if sf_i != rf_i and fam_seq_counts[sf_i] <= 1:
                            continue
                        lr = int(tr_lengths[r_idx])
                        new_tot = cur_total_tokens - ls + lr
                        if abs(new_tot - d_target) <= abs_tol:
                            selected_pairs[si] = (r_idx, rf_i, rb)
                            reserve_pairs[ri] = (s_idx, sf_i, sb)
                            fam_seq_counts[sf_i] -= 1
                            fam_seq_counts[rf_i] += 1
                            cur_s_cnt[over_b] -= 1.0
                            cur_s_cnt[under_b] += 1.0
                            cur_t_cnt[over_b] -= float(ls)
                            cur_t_cnt[under_b] += float(lr)
                            cur_total_tokens = new_tot
                            did_swap = True
                            break
                    if did_swap:
                        break
                if not did_swap:
                    break

        train_indices = sorted(s_idx for s_idx, _, _ in selected_pairs)
        train_summary = _slice_store_to_npz(
            splits_dir / f"train_M{m_tier}.npz",
            tr_store,
            tr_norm_meta,
            train_indices,
        )

        # Deterministic train subsample for fast online L_T evaluation
        if len(train_indices) <= int(n_train_eval):
            tr_eval_indices = list(train_indices)
        else:
            pick_te = rng_m.choice(len(train_indices), size=int(n_train_eval), replace=False)
            tr_eval_indices = [train_indices[int(i)] for i in sorted(pick_te)]
        tr_eval_summary = _slice_store_to_npz(
            splits_dir / f"eval_train_M{m_tier}.npz",
            tr_store,
            tr_norm_meta,
            tr_eval_indices,
        )

        # Balanced unseen-homolog split H_M strictly from pre-reserved homolog_pool[sf] for sf in S_M
        hom_candidates: list[int] = []
        per_fam_hom = max(1, int(math.ceil(float(n_unseen_homolog_eval) / float(m_tier))))
        for sf in active_fams:
            h_pool = fam_homolog_pool[sf]
            take_h = min(int(h_pool.size), per_fam_hom)
            hom_candidates.extend(int(x) for x in h_pool[:take_h].tolist())
        if len(hom_candidates) > int(n_unseen_homolog_eval):
            pick_h = rng_m.choice(len(hom_candidates), size=int(n_unseen_homolog_eval), replace=False)
            hom_candidates = [hom_candidates[int(i)] for i in sorted(pick_h)]
        else:
            hom_candidates.sort()
        hom_summary = _slice_store_to_npz(
            splits_dir / f"eval_unseen_homolog_M{m_tier}.npz",
            tr_store,
            tr_norm_meta,
            hom_candidates,
        )

        # Persist exact active superfamily list for strict nesting audits
        sf_list_path = splits_dir / f"superfamilies_M{m_tier}.json"
        write_json_with_sha256(
            sf_list_path,
            {
                "m_superfamilies": int(m_tier),
                "phase_role": PHASE_CALIBRATION if m_tier in cal_tiers else PHASE_BLIND,
                "superfamilies": active_fams,
            },
        )

        sel_lens = tr_lengths[np.asarray(train_indices, dtype=np.int64)]
        s_probs, t_probs = _length_histogram_probs(sel_lens, bin_edges)
        tier_seq_probs[m_tier] = s_probs
        tier_tok_probs[m_tier] = t_probs
        tier_mean_lengths[m_tier] = float(train_summary["mean_length"])

        diamond_audit: dict[str, Any] = {"verified_with_diamond": False}
        if diamond_exe is not None:
            saved_tr_m, _ = load_packed_split_npz(splits_dir / f"train_M{m_tier}.npz")
            saved_hom_m, _ = load_packed_split_npz(splits_dir / f"eval_unseen_homolog_M{m_tier}.npz")
            unf_d = _run_optional_diamond_leakage_audit(
                diamond_exe,
                saved_tr_m,
                saved_unf_store,
                max_pident_exclusive=30.0,
                label=f"M={m_tier} train vs unseen_fold",
            )
            hom_d = _run_optional_diamond_leakage_audit(
                diamond_exe,
                saved_tr_m,
                saved_hom_m,
                max_pident_exclusive=50.0,
                label=f"M={m_tier} train vs unseen_homolog",
            )
            diamond_audit = {
                "verified_with_diamond": True,
                "unseen_fold_lt30": unf_d,
                "unseen_homolog_lt50": hom_d,
            }

        tier_manifests[str(m_tier)] = {
            "m_superfamilies": int(m_tier),
            "phase_role": PHASE_CALIBRATION if m_tier in cal_tiers else PHASE_BLIND,
            "target_d_tokens": int(d_target),
            "realized_d_tokens": int(train_summary["total_tokens"]),
            "abs_token_error": abs(int(train_summary["total_tokens"]) - int(d_target)),
            "quota_tokens_per_superfamily": round(quota_per_fam, 2),
            "train": train_summary,
            "eval_train": tr_eval_summary,
            "eval_unseen_homolog": hom_summary,
            "superfamilies_file": sf_list_path.name,
            "length_bin_seq_probs": [round(float(x), 6) for x in s_probs.tolist()],
            "length_bin_token_probs": [round(float(x), 6) for x in t_probs.tolist()],
            "diamond_audit": diamond_audit,
        }

    # 7. Verify strict superfamily nesting, length-distribution matching, and zero leakage
    for m_prev, m_next in zip(all_m_tiers[:-1], all_m_tiers[1:]):
        s_prev = set(nested_sets[m_prev])
        s_next = set(nested_sets[m_next])
        if not (s_prev < s_next):
            raise AssertionError(f"Superfamily nesting violated between M={m_prev} and M={m_next}")

    max_seq_tv = 0.0
    max_tok_tv = 0.0
    for i, m1 in enumerate(all_m_tiers):
        for m2 in all_m_tiers[i + 1 :]:
            max_seq_tv = max(max_seq_tv, total_variation_distance(tier_seq_probs[m1], tier_seq_probs[m2]))
            max_tok_tv = max(max_tok_tv, total_variation_distance(tier_tok_probs[m1], tier_tok_probs[m2]))

    mean_vals = list(tier_mean_lengths.values())
    global_mean_len = float(np.mean(mean_vals))
    max_mean_rel_diff = (
        (max(mean_vals) - min(mean_vals)) / max(1e-9, global_mean_len) if mean_vals else 0.0
    )

    if max_seq_tv >= float(max_tv_distance) or max_tok_tv >= float(max_tv_distance):
        raise RuntimeError(
            f"Length-distribution TV distance exceeded threshold {max_tv_distance}: "
            f"max_seq_tv={max_seq_tv:.4f}, max_tok_tv={max_tok_tv:.4f}"
        )
    if max_mean_rel_diff >= float(max_mean_len_rel_diff):
        raise RuntimeError(
            f"Mean sequence length relative spread {max_mean_rel_diff:.4f} exceeded {max_mean_len_rel_diff}"
        )

    manifest: dict[str, Any] = {
        "schema": BUNDLE_SCHEMA,
        "created_at_utc": _now_utc(),
        "seed": int(seed),
        "target_d_tokens": int(d_target),
        "token_abs_tol": int(abs_tol),
        "calibration_m_tiers": list(cal_tiers),
        "blind_m_tiers": list(bld_tiers),
        "all_m_tiers": list(all_m_tiers),
        "is_strictly_nested": True,
        "length_matching": {
            "n_length_bins": int(n_bins),
            "bin_edges": [int(x) for x in bin_edges.tolist()],
            "max_pairwise_seq_tv_distance": round(float(max_seq_tv), 6),
            "max_pairwise_token_tv_distance": round(float(max_tok_tv), 6),
            "max_mean_length_rel_diff": round(float(max_mean_rel_diff), 6),
            "tv_threshold": float(max_tv_distance),
            "mean_length_rel_diff_threshold": float(max_mean_len_rel_diff),
        },
        "eval_unseen_fold": unf_summary,
        "tiers": tier_manifests,
    }
    write_json_with_sha256(out_dir / "bundle_manifest.json", manifest)
    return manifest




class ProspectiveNaturalBundle:
    """Reader for `build_fixed_d_demand_bundles` output directories (compatible with legacy exp1 manifests)."""

    def __init__(self, bundle_dir: Path | str) -> None:
        self.root = Path(bundle_dir).resolve()
        manifest_path = self.root / "bundle_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing bundle_manifest.json in {self.root}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") not in ACCEPTED_BUNDLE_SCHEMAS:
            raise ValueError(
                f"Expected schema in {sorted(ACCEPTED_BUNDLE_SCHEMAS)!r} in {manifest_path}, "
                f"got {self.manifest.get('schema')!r}"
            )
        self.splits_dir = self.root / "splits"

    def load_tier_stores(
        self,
        m_superfamilies: int,
        *,
        eval_max_sequences: int | None = None,
    ) -> dict[str, PackedSequenceStore]:
        m = int(m_superfamilies)
        tr_store, _ = load_packed_split_npz(self.splits_dir / f"train_M{m}.npz")
        te_store, _ = load_packed_split_npz(self.splits_dir / f"eval_train_M{m}.npz")
        hom_store, _ = load_packed_split_npz(self.splits_dir / f"eval_unseen_homolog_M{m}.npz")
        unf_store, _ = load_packed_split_npz(self.splits_dir / "eval_unseen_fold.npz")

        def _cap(st: PackedSequenceStore) -> PackedSequenceStore:
            if eval_max_sequences is None or st.n_sequences <= int(eval_max_sequences):
                return st
            k = int(eval_max_sequences)
            end_off = int(st.offsets[k])
            return PackedSequenceStore(
                tokens_flat=st.tokens_flat[:end_off].copy(),
                offsets=st.offsets[: k + 1].copy(),
                lengths=st.lengths[:k].copy(),
            )

        return {
            "train": tr_store,
            "eval_train": _cap(te_store),
            "unseen_homolog": _cap(hom_store),
            "unseen_fold": _cap(unf_store),
        }


# --------------------------------------------------------------------------- #
# 4. Unified 15% Single-Residue AA20 Conditional Readout (Configs A, B, & C!)
# --------------------------------------------------------------------------- #


def deterministic_residue_15pct_mask(
    global_indices: torch.Tensor,
    lengths: torch.Tensor,
    max_len: int,
    *,
    draw_idx: int,
    eval_seed: int = 20261209,
    mask_rate: float = DEFAULT_UNIFIED_MASK_RATE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared deterministic 15% residue mask `(mask [B, max_len], k_mask [B])` across ALL configs."""
    k_mask = torch.clamp(
        torch.round(lengths.to(dtype=torch.float32) * float(mask_rate)).to(dtype=torch.int64),
        min=1,
    )
    k_mask = torch.minimum(k_mask, lengths.to(dtype=torch.int64))
    mask = _deterministic_valid_mask(
        global_indices,
        lengths,
        k_mask,
        max_len,
        draw_idx=int(draw_idx),
        eval_seed=int(eval_seed),
    )
    return mask, k_mask


def _eval_autocast_ctx(device: torch.device, precision: str) -> Any:
    if precision == "bf16" and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def collect_aa20_split_masked_logits(
    model: nn.Module,
    store: PackedSequenceStore,
    *,
    batch_size: int = 64,
    precision: str = "bf16",
    n_draws: int = DEFAULT_EVAL_DRAWS,
    eval_seed: int = 20261209,
    mask_rate: float = DEFAULT_UNIFIED_MASK_RATE,
    rank: int | None = None,
    world_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Collect normalized `[N_local, 20]` AA20 log-probabilities, targets, and residue weights for V=20."""
    if store.n_sequences == 0:
        raise ValueError("Cannot evaluate empty PackedSequenceStore")
    ctx = resolve_eval_dist_context(rank, world_size)
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    ac_ctx = _eval_autocast_ctx(device, precision)

    order_idx = np.argsort(store.lengths, kind="mergesort")
    all_batches = build_canonical_batches(store.n_sequences, batch_size, order_idx=order_idx)
    my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)

    logits_chunks: list[torch.Tensor] = []
    targets_chunks: list[torch.Tensor] = []
    weights_chunks: list[torch.Tensor] = []
    local_correct = 0.0
    local_eval_tokens = 0.0
    local_total_residues = 0.0

    try:
        for cb in my_batches:
            b_idx = cb.indices
            tokens, lengths = store.collate_indices(b_idx, device=device, pad_to_multiple=8)
            _, max_len = tokens.shape
            g_idx_t = torch.from_numpy(b_idx).to(device=device, dtype=torch.int64)
            pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
            valid = pos < lengths.unsqueeze(1)
            local_total_residues += float(lengths.sum().item())

            for draw_i in range(int(n_draws)):
                mask, k_mask = deterministic_residue_15pct_mask(
                    g_idx_t,
                    lengths,
                    max_len,
                    draw_idx=draw_i,
                    eval_seed=eval_seed,
                    mask_rate=mask_rate,
                )
                inp = torch.where(mask, MASK_TOKEN_ID, tokens)
                with ac_ctx:
                    raw_logits = model(inp, valid, right_padded=True)
                # Normalize to exact 20-AA log-probabilities (sum_a exp(log_p) == 1; shift-invariant under /T)
                log_probs_20 = F.log_softmax(raw_logits[mask].float(), dim=-1)
                tgt_m = tokens[mask].long()
                w_row = (
                    lengths.to(dtype=torch.float32)
                    / (k_mask.to(dtype=torch.float32) * float(n_draws))
                ).unsqueeze(1).expand_as(tokens)
                w_m = w_row[mask]

                local_correct += float((log_probs_20.argmax(dim=-1) == tgt_m).sum().item())
                local_eval_tokens += float(tgt_m.numel())

                logits_chunks.append(log_probs_20.detach().cpu())
                targets_chunks.append(tgt_m.detach().cpu())
                weights_chunks.append(w_m.detach().cpu())
    finally:
        if was_training:
            model.train()

    red = all_reduce_sum_f64(
        [local_total_residues, local_correct, local_eval_tokens],
        device=device,
        is_distributed=ctx.is_distributed,
    )
    local_lg = torch.cat(logits_chunks, dim=0) if logits_chunks else torch.empty((0, VOCAB_AA), dtype=torch.float32)
    local_tg = torch.cat(targets_chunks, dim=0) if targets_chunks else torch.empty((0,), dtype=torch.long)
    local_wt = torch.cat(weights_chunks, dim=0) if weights_chunks else torch.empty((0,), dtype=torch.float32)
    meta = {
        "n_sequences": int(store.n_sequences),
        "total_residues": int(round(float(red[0]))),
        "token_accuracy": float(red[1]) / max(1.0, float(red[2])),
        "n_masked_positions_evaluated": int(round(float(red[2]))),
    }
    return local_lg, local_tg, local_wt, meta


def _get_iid_uniform_bpe_log_prior(tokenizer: NaturalProteinTokenizer) -> np.ndarray:
    """Return stationary subword log-prior `log q_0(v)` on an i.i.d. uniform AA20 reference stream.

    Uses ZERO natural or evaluation data:
      - For `aa20`, returns uniform `-ln(20)` across all 20 amino acids (constant offset that cancels
        identically under `log_softmax`, preserving bit-identical reduction to standard V=20 logits).
      - For subword/BPE tokenizers (`bpe1024`, `bpe4096`, fixed k-mers), estimates `q_0(v)` on a
        deterministic synthetic i.i.d. uniform AA20 stream with theoretical `20^{-|v|}` Dirichlet
        smoothing and caches the float64 log-prior vector on `tokenizer`.
    """
    cached = getattr(tokenizer, "_cached_iid_uniform_log_q0", None)
    if isinstance(cached, np.ndarray) and cached.shape == (tokenizer.output_vocab_size,):
        return cached

    v_out = int(tokenizer.output_vocab_size)
    if tokenizer.mode == "aa20":
        log_q0 = np.full(v_out, -math.log(float(VOCAB_AA)), dtype=np.float64)
        setattr(tokenizer, "_cached_iid_uniform_log_q0", log_q0)
        return log_q0

    rng = np.random.default_rng(20261209)
    aa_arr = np.asarray(list(AA20))
    tok_char_lens = np.asarray([max(1, len(tok)) for tok in tokenizer.id_to_token], dtype=np.float64)
    counts = 16.0 * np.power(float(VOCAB_AA), -tok_char_lens)
    for _ in range(1024):
        s_rand = "".join(rng.choice(aa_arr, size=256).tolist())
        tids = tokenizer.encode(s_rand).token_ids
        np.add.at(counts, np.asarray(tids, dtype=np.int64), 1.0)
    log_q0 = np.log(counts / float(counts.sum()))
    setattr(tokenizer, "_cached_iid_uniform_log_q0", log_q0)
    return log_q0


def _prepare_bpe_masked_residue_queries_for_draw(
    seq_tokens_u8: np.ndarray,
    masked_positions: Sequence[int],
    tokenizer: NaturalProteinTokenizer,
) -> list[tuple[int, float, list[tuple[tuple[int, ...], int, list[tuple[int, int]]]]]]:
    """Build zero-leakage single-covering-BPE-token queries for one sequence & draw.

    Strictly ignores `seq_tokens_u8[j]` at ALL masked positions `j in masked_positions` when
    constructing subword contexts! For each candidate amino acid `aa_id in {0..19}` at `pos_i`,
    locates the unique single BPE token `t*(aa_id)` whose character span covers `loc_pos`
    (keeping all tokens strictly outside `t*(aa_id)` in observed `left_str` / `right_str` unmasked),
    and groups candidates sharing identical `(masked_input_token_ids, mask_pos)`.

    Returns a list over `pos_i in masked_positions` of:
      `(true_target_aa_id, residue_weight, [(masked_input_token_ids, mask_pos, [(aa_id, cov_tok_id), ...]), ...])`.
    """
    seq_len = int(seq_tokens_u8.size)
    m_sorted = sorted(int(p) for p in masked_positions)
    n_m = len(m_sorted)
    if n_m == 0:
        return []

    # Extract observed unmasked substrings S_0 .. S_{n_m} strictly between masked positions
    boundaries = [-1, *m_sorted, seq_len]
    unmasked_strs: list[str] = []
    unmasked_toks: list[tuple[int, ...]] = []
    for seg_i in range(n_m + 1):
        s0 = boundaries[seg_i] + 1
        s1 = boundaries[seg_i + 1]
        if s1 > s0:
            s_str = decode_aa_tokens(seq_tokens_u8[s0:s1])
            unmasked_strs.append(s_str)
            unmasked_toks.append(tokenizer.encode(s_str).token_ids)
        else:
            unmasked_strs.append("")
            unmasked_toks.append(())

    mask_tok_Tuple = (int(tokenizer.mask_token_id),)

    # Prefix/suffix token accumulations across the unmasked segments separated by other <MASK> sites
    prefix_before_seg: list[tuple[int, ...]] = [() for _ in range(n_m)]
    acc_left: list[int] = []
    for idx_m in range(n_m):
        if idx_m > 0:
            acc_left.extend(unmasked_toks[idx_m - 1])
            acc_left.append(int(tokenizer.mask_token_id))
        prefix_before_seg[idx_m] = tuple(acc_left)

    suffix_after_seg: list[tuple[int, ...]] = [() for _ in range(n_m)]
    acc_right_rev: list[list[int]] = []
    for idx_m in range(n_m - 1, -1, -1):
        if idx_m < n_m - 1:
            seg_t = list(unmasked_toks[idx_m + 2])
            acc_right_rev.append([int(tokenizer.mask_token_id), *seg_t])
        if acc_right_rev:
            flat_r: list[int] = []
            for blk in reversed(acc_right_rev):
                flat_r.extend(blk)
            suffix_after_seg[idx_m] = tuple(flat_r)

    out_items: list[
        tuple[int, float, list[tuple[tuple[int, ...], int, list[tuple[int, int]]]]]
    ] = []
    for idx_m, pos_i in enumerate(m_sorted):
        true_aa_id = int(seq_tokens_u8[pos_i])
        left_str = unmasked_strs[idx_m]
        right_str = unmasked_strs[idx_m + 1]
        loc_pos = len(left_str)

        pre_seg = prefix_before_seg[idx_m]
        suf_seg = suffix_after_seg[idx_m]
        grouped_cands: dict[tuple[tuple[int, ...], int], list[tuple[int, int]]] = defaultdict(list)

        for aa_id, aa_ch in enumerate(AA20):
            enc_a = tokenizer.encode(f"{left_str}{aa_ch}{right_str}")
            t_star = -1
            for t_idx, (sp0, sp1) in enumerate(enc_a.spans):
                if sp0 <= loc_pos < sp1:
                    t_star = t_idx
                    break
            if t_star < 0:
                raise AssertionError(f"No BPE token span covered loc_pos={loc_pos} for aa_id={aa_id}")
            cov_tok_id = int(enc_a.token_ids[t_star])
            loc_pre_toks = enc_a.token_ids[:t_star]
            loc_suf_toks = enc_a.token_ids[t_star + 1 :]
            inp_toks = pre_seg + loc_pre_toks + mask_tok_Tuple + loc_suf_toks + suf_seg
            mask_pos = len(pre_seg) + len(loc_pre_toks)
            grouped_cands[(inp_toks, mask_pos)].append((aa_id, cov_tok_id))

        site_queries = [
            (inp_toks, mask_pos, cand_list)
            for (inp_toks, mask_pos), cand_list in grouped_cands.items()
        ]
        out_items.append((true_aa_id, 1.0, site_queries))
    return out_items


@torch.no_grad()
def compute_bpe_single_residue_20aa_logprobs(
    model: nn.Module,
    seq_tokens_u8: np.ndarray,
    masked_positions: Sequence[int],
    tokenizer: NaturalProteinTokenizer,
    *,
    forward_batch_size: int = 128,
    precision: str = "bf16",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact zero-leakage normalized `[len(masked_positions), 20]` AA20 conditional log-probs for BPE.

    Applies Bayes' single-covering-subword likelihood ratio relative to the stationary i.i.d. uniform
    AA20 subword prior `q_0(v)` (`score(a) = log P_theta(tok*(a) | left(a), <MASK>, right(a)) - log q_0(tok*(a))`):
      1. Zero target leakage: replacing `seq_tokens_u8[j]` at any/all `j in masked_positions` before
         calling this function produces bit-identical `[M, 20]` log-probabilities.
      2. Exact probability normalization: `sum_{a=0..19} exp(log_probs[m, a]) == 1` at every masked site.
      3. Exact zero-memorization null baseline: `L == log2(20) == 4.3219 bits/res` when `P_theta == q_0`.
      4. Reduces identically to standard V=20 15% masked log-probs when `tokenizer.mode == 'aa20'`.
    """
    items = _prepare_bpe_masked_residue_queries_for_draw(seq_tokens_u8, masked_positions, tokenizer)
    n_sites = len(items)
    if n_sites == 0:
        return torch.empty((0, VOCAB_AA), dtype=torch.float32), torch.empty((0,), dtype=torch.long)

    log_q0 = _get_iid_uniform_bpe_log_prior(tokenizer)
    device = next(model.parameters()).device
    ac_ctx = _eval_autocast_ctx(device, precision)
    was_training = model.training
    model.eval()

    # Flatten unique forward queries (deduplicating identical masked token tuples within the draw!)
    unique_inputs: list[tuple[int, ...]] = []
    input_to_qidx: dict[tuple[int, ...], int] = {}
    site_tasks: list[list[tuple[int, int, list[tuple[int, int]]]]] = [
        [] for _ in range(n_sites)
    ]
    targets = torch.empty((n_sites,), dtype=torch.long)

    for site_idx, (true_aa, _w, site_queries) in enumerate(items):
        targets[site_idx] = int(true_aa)
        for inp_toks, mask_pos, cand_list in site_queries:
            q_idx = input_to_qidx.get(inp_toks)
            if q_idx is None:
                q_idx = len(unique_inputs)
                input_to_qidx[inp_toks] = q_idx
                unique_inputs.append(inp_toks)
            site_tasks[site_idx].append((q_idx, mask_pos, cand_list))

    scores_20 = torch.full((n_sites, VOCAB_AA), -1.0e9, dtype=torch.float64)
    pad_id = int(tokenizer.pad_token_id)

    try:
        # Execute unique forward queries in padded microbatches
        q_logprobs: list[torch.Tensor] = [torch.empty(0) for _ in range(len(unique_inputs))]
        for start in range(0, len(unique_inputs), max(1, int(forward_batch_size))):
            chunk = unique_inputs[start : start + max(1, int(forward_batch_size))]
            bsz = len(chunk)
            t_lens = [len(c) for c in chunk]
            max_t = max(t_lens)
            padded_t = ((max_t + 7) // 8) * 8
            inp_buf = np.full((bsz, padded_t), pad_id, dtype=np.int64)
            attn_buf = np.zeros((bsz, padded_t), dtype=np.bool_)
            for r_i, c_toks in enumerate(chunk):
                tl = len(c_toks)
                inp_buf[r_i, :tl] = c_toks
                attn_buf[r_i, :tl] = True
            inp_t = torch.from_numpy(inp_buf).to(device=device, dtype=torch.long)
            attn_t = torch.from_numpy(attn_buf).to(device=device, dtype=torch.bool)
            with ac_ctx:
                lg = model(inp_t, attn_t, right_padded=True)
            lp = F.log_softmax(lg.float(), dim=-1).detach().cpu().to(dtype=torch.float64)
            for r_i, tl in enumerate(t_lens):
                q_logprobs[start + r_i] = lp[r_i, :tl, :]

        for site_idx in range(n_sites):
            for q_idx, mask_pos, cand_list in site_tasks[site_idx]:
                lp_row = q_logprobs[q_idx][mask_pos]
                for aa_id, cov_tok_id in cand_list:
                    scores_20[site_idx, int(aa_id)] = (
                        float(lp_row[int(cov_tok_id)].item()) - float(log_q0[int(cov_tok_id)])
                    )
    finally:
        if was_training:
            model.train()

    norm_log_probs = F.log_softmax(scores_20, dim=-1).to(dtype=torch.float32)
    return norm_log_probs, targets


@torch.no_grad()
def collect_bpe_split_unified_aa20_logits(
    model: nn.Module,
    store: PackedSequenceStore,
    tokenizer: NaturalProteinTokenizer,
    *,
    forward_batch_size: int = 256,
    precision: str = "bf16",
    n_draws: int = DEFAULT_EVAL_DRAWS,
    eval_seed: int = 20261209,
    mask_rate: float = DEFAULT_UNIFIED_MASK_RATE,
    rank: int | None = None,
    world_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Collect unified 15% single-residue `[N_local, 20]` AA20 log-probs for `bpe4096` across DDP ranks."""
    if store.n_sequences == 0:
        raise ValueError("Cannot evaluate empty PackedSequenceStore")
    ctx = resolve_eval_dist_context(rank, world_size)
    log_q0 = _get_iid_uniform_bpe_log_prior(tokenizer)
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    ac_ctx = _eval_autocast_ctx(device, precision)
    pad_id = int(tokenizer.pad_token_id)

    order_idx = np.argsort(store.lengths, kind="mergesort")
    # Use canonical batches of sequences identical to collect_aa20_split_masked_logits so masks match 1-to-1!
    all_batches = build_canonical_batches(store.n_sequences, 64, order_idx=order_idx)
    my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)

    logits_chunks: list[torch.Tensor] = []
    targets_chunks: list[torch.Tensor] = []
    weights_chunks: list[torch.Tensor] = []
    local_correct = 0.0
    local_eval_tokens = 0.0
    local_total_residues = 0.0

    try:
        for cb in my_batches:
            b_idx = cb.indices
            tokens_t, lengths_t = store.collate_indices(b_idx, device="cpu", pad_to_multiple=8)
            _, max_len = tokens_t.shape
            g_idx_t = torch.from_numpy(b_idx).to(dtype=torch.int64)
            local_total_residues += float(lengths_t.sum().item())

            # Collect unique subword queries across the entire canonical sequence batch & draws
            unique_inputs: list[tuple[int, ...]] = []
            input_to_qidx: dict[tuple[int, ...], int] = {}
            site_records: list[
                tuple[int, float, list[tuple[int, int, list[tuple[int, int]]]]]
            ] = []

            for draw_i in range(int(n_draws)):
                mask_t, k_mask_t = deterministic_residue_15pct_mask(
                    g_idx_t,
                    lengths_t,
                    max_len,
                    draw_idx=draw_i,
                    eval_seed=eval_seed,
                    mask_rate=mask_rate,
                )
                mask_np = mask_t.numpy()
                for row_i, seq_idx in enumerate(b_idx.tolist()):
                    ln = int(lengths_t[row_i].item())
                    km = int(k_mask_t[row_i].item())
                    w_site = float(ln) / (float(km) * float(n_draws))
                    seq_u8 = store.get_tokens(int(seq_idx))
                    m_pos = np.flatnonzero(mask_np[row_i, :ln]).tolist()
                    items = _prepare_bpe_masked_residue_queries_for_draw(seq_u8, m_pos, tokenizer)
                    for true_aa, _unused_w, site_queries in items:
                        tasks_here: list[tuple[int, int, list[tuple[int, int]]]] = []
                        for inp_toks, mask_pos, cand_list in site_queries:
                            q_idx = input_to_qidx.get(inp_toks)
                            if q_idx is None:
                                q_idx = len(unique_inputs)
                                input_to_qidx[inp_toks] = q_idx
                                unique_inputs.append(inp_toks)
                            tasks_here.append((q_idx, mask_pos, cand_list))
                        site_records.append((true_aa, w_site, tasks_here))

            if not site_records:
                continue

            # Length-sort unique subword queries within this batch for high GPU utilization
            q_order = sorted(range(len(unique_inputs)), key=lambda i: len(unique_inputs[i]))
            q_needed_positions: list[set[int]] = [set() for _ in range(len(unique_inputs))]
            for _aa, _ws, tasks_here in site_records:
                for q_idx, mask_pos, _cands in tasks_here:
                    q_needed_positions[q_idx].add(mask_pos)

            q_pos_logprobs: list[dict[int, np.ndarray]] = [{} for _ in range(len(unique_inputs))]
            f_bs = max(1, int(forward_batch_size))
            for s0 in range(0, len(q_order), f_bs):
                sub_q_ids = q_order[s0 : s0 + f_bs]
                bsz = len(sub_q_ids)
                max_t = max(len(unique_inputs[q]) for q in sub_q_ids)
                padded_t = ((max_t + 7) // 8) * 8
                inp_buf = np.full((bsz, padded_t), pad_id, dtype=np.int64)
                attn_buf = np.zeros((bsz, padded_t), dtype=np.bool_)
                for r_i, q_id in enumerate(sub_q_ids):
                    ct = unique_inputs[q_id]
                    tl = len(ct)
                    inp_buf[r_i, :tl] = ct
                    attn_buf[r_i, :tl] = True
                inp_dev = torch.from_numpy(inp_buf).to(device=device, dtype=torch.long)
                attn_dev = torch.from_numpy(attn_buf).to(device=device, dtype=torch.bool)
                with ac_ctx:
                    lg = model(inp_dev, attn_dev, right_padded=True)
                # Extract ONLY the masked subword rows we actually need before log_softmax to save RAM & bandwidth!
                for r_i, q_id in enumerate(sub_q_ids):
                    req_pos = sorted(q_needed_positions[q_id])
                    if not req_pos:
                        continue
                    pos_t = torch.tensor(req_pos, device=device, dtype=torch.long)
                    lp_rows = F.log_softmax(lg[r_i, pos_t, :].float(), dim=-1).detach().cpu().numpy()
                    pos_map = q_pos_logprobs[q_id]
                    for p_loc, p_val in enumerate(req_pos):
                        pos_map[p_val] = lp_rows[p_loc]

            n_b_sites = len(site_records)
            b_scores = np.full((n_b_sites, VOCAB_AA), -1.0e9, dtype=np.float64)
            b_tgts = np.empty(n_b_sites, dtype=np.int64)
            b_wts = np.empty(n_b_sites, dtype=np.float32)

            for site_i, (true_aa, w_site, tasks_here) in enumerate(site_records):
                b_tgts[site_i] = int(true_aa)
                b_wts[site_i] = float(w_site)
                for q_idx, mask_pos, cand_list in tasks_here:
                    lp_row = q_pos_logprobs[q_idx][mask_pos]
                    for aa_id, cov_tok_id in cand_list:
                        b_scores[site_i, int(aa_id)] = (
                            float(lp_row[int(cov_tok_id)]) - float(log_q0[int(cov_tok_id)])
                        )

            b_scores_t = torch.from_numpy(b_scores)
            b_logp_t = F.log_softmax(b_scores_t, dim=-1).to(dtype=torch.float32)
            b_tgts_t = torch.from_numpy(b_tgts).to(dtype=torch.long)
            b_wts_t = torch.from_numpy(b_wts).to(dtype=torch.float32)

            local_correct += float((b_logp_t.argmax(dim=-1) == b_tgts_t).sum().item())
            local_eval_tokens += float(n_b_sites)
            logits_chunks.append(b_logp_t)
            targets_chunks.append(b_tgts_t)
            weights_chunks.append(b_wts_t)
    finally:
        if was_training:
            model.train()

    red = all_reduce_sum_f64(
        [local_total_residues, local_correct, local_eval_tokens],
        device=device,
        is_distributed=ctx.is_distributed,
    )
    local_lg = torch.cat(logits_chunks, dim=0) if logits_chunks else torch.empty((0, VOCAB_AA), dtype=torch.float32)
    local_tg = torch.cat(targets_chunks, dim=0) if targets_chunks else torch.empty((0,), dtype=torch.long)
    local_wt = torch.cat(weights_chunks, dim=0) if weights_chunks else torch.empty((0,), dtype=torch.float32)
    meta = {
        "n_sequences": int(store.n_sequences),
        "total_residues": int(round(float(red[0]))),
        "token_accuracy": float(red[1]) / max(1.0, float(red[2])),
        "n_masked_positions_evaluated": int(round(float(red[2]))),
    }
    return local_lg, local_tg, local_wt, meta


@torch.no_grad()
def evaluate_logits_at_fixed_temperature(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    *,
    temperature: float,
    chunk_size: int = 262_144,
    device: torch.device | None = None,
    is_distributed: bool | None = None,
) -> float:
    """Evaluate distributed weighted cross-entropy `L(T)` in `bits/res` at fixed scalar `temperature > 0`."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    inv_t = 1.0 / float(temperature)
    n_local = int(targets.numel())
    local_w_sum = float(weights.to(dtype=torch.float64).sum().item()) if n_local > 0 else 0.0
    local_nll = 0.0
    step = max(1, int(chunk_size))
    for s in range(0, n_local, step):
        e = min(n_local, s + step)
        lg = logits[s:e].float() * inv_t
        tg = targets[s:e].long()
        wv = weights[s:e].to(dtype=torch.float64)
        nll_vec = F.cross_entropy(lg, tg, reduction="none").to(dtype=torch.float64)
        local_nll += float((nll_vec * wv).sum().item())

    red = all_reduce_sum_f64([local_nll, local_w_sum], device=device, is_distributed=is_distributed)
    tot_nll, tot_w = float(red[0]), float(red[1])
    if tot_w <= 0.0:
        raise ValueError("No scored positions: L(T) is undefined on an empty evaluation split")
    return float((tot_nll / tot_w) / LN2)


@torch.no_grad()
def evaluate_unified_three_tier_readout(
    model: nn.Module,
    *,
    eval_train_store: PackedSequenceStore,
    unseen_homolog_store: PackedSequenceStore,
    unseen_fold_store: PackedSequenceStore,
    tokenizer: NaturalProteinTokenizer | None = None,
    batch_size: int = 64,
    precision: str = "bf16",
    n_draws: int = DEFAULT_EVAL_DRAWS,
    eval_seed: int = 20261209,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Unified 15% single-residue AA20 calibrated 3-tier readout across ALL configs (V=20 & BPE-4096).

    Implements the strict InfoSD readout protocol:
      - Unseen-fold split F: `L_F_cal = min_{T>0} L_F(T) = L_F(T_F_star)`, `Delta_cal = L_F - L_F_cal >= 0`.
      - Unseen-homolog split H: `L_H_cal = L_H(T_F_star)` evaluated at unseen-fold `T_F_star`.
      - Train split T: `L_T_cal = L_T(T_F_star)` evaluated at unseen-fold `T_F_star`.
      - Canonical InfoSD gains (`bits/res`):
          `delta_h_shared_cal = log2(20) - L_F_cal`
          `delta_h_family = L_F_cal - L_H_cal`
          `delta_h_individual = L_H_cal - L_T_cal`
        so total reusable per-residue gain `delta_h_shared_cal + delta_h_family == log2(20) - L_H_cal`.
    """
    ctx = resolve_eval_dist_context(rank, world_size)
    device = next(model.parameters()).device
    use_bpe = tokenizer is not None and tokenizer.mode != "aa20"

    def _collect(st: PackedSequenceStore, seed_off: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        if use_bpe:
            assert tokenizer is not None
            return collect_bpe_split_unified_aa20_logits(
                model,
                st,
                tokenizer,
                forward_batch_size=max(64, int(batch_size) * 2),
                precision=precision,
                n_draws=n_draws,
                eval_seed=int(eval_seed) + seed_off,
                mask_rate=DEFAULT_UNIFIED_MASK_RATE,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        return collect_aa20_split_masked_logits(
            model,
            st,
            batch_size=batch_size,
            precision=precision,
            n_draws=n_draws,
            eval_seed=int(eval_seed) + seed_off,
            mask_rate=DEFAULT_UNIFIED_MASK_RATE,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )

    # 1. Unseen-fold F: fit strictly convex scalar temperature T_F_star
    lg_f, tg_f, wt_f, meta_f = _collect(unseen_fold_store, 0)
    cal_f = compute_distributed_temperature_calibrated_bits(
        lg_f,
        tg_f,
        weights=wt_f,
        device=device,
        is_distributed=ctx.is_distributed,
    )
    l_f_raw = float(cal_f["raw_bits_per_tok"])
    l_f_cal = float(cal_f["calibrated_bits_per_tok"])
    t_f_star = float(cal_f["optimal_temperature"])
    delta_cal = float(max(0.0, l_f_raw - l_f_cal))
    del lg_f, tg_f, wt_f

    # 2. Unseen-homolog H: evaluate L_H(1.0) and L_H_cal = L_H(T_F_star)
    lg_h, tg_h, wt_h, meta_h = _collect(unseen_homolog_store, 101)
    l_h_raw = evaluate_logits_at_fixed_temperature(
        lg_h, tg_h, wt_h, temperature=1.0, device=device, is_distributed=ctx.is_distributed
    )
    l_h_cal = evaluate_logits_at_fixed_temperature(
        lg_h, tg_h, wt_h, temperature=t_f_star, device=device, is_distributed=ctx.is_distributed
    )
    del lg_h, tg_h, wt_h

    # 3. Train split T: evaluate L_T(1.0) and L_T_cal = L_T(T_F_star)
    lg_t, tg_t, wt_t, meta_t = _collect(eval_train_store, 202)
    l_t_raw = evaluate_logits_at_fixed_temperature(
        lg_t, tg_t, wt_t, temperature=1.0, device=device, is_distributed=ctx.is_distributed
    )
    l_t_cal = evaluate_logits_at_fixed_temperature(
        lg_t, tg_t, wt_t, temperature=t_f_star, device=device, is_distributed=ctx.is_distributed
    )
    del lg_t, tg_t, wt_t

    delta_h_shared = float(LOG2_20 - l_f_raw)
    delta_h_shared_cal = float(LOG2_20 - l_f_cal)
    delta_h_family = float(l_f_cal - l_h_cal)
    delta_h_individual = float(l_h_cal - l_t_cal)

    return {
        "readout_protocol": "unified_15pct_single_residue_aa20_conditional",
        "vocab_mode": tokenizer.mode if tokenizer is not None else "aa20",
        "n_draws": int(n_draws),
        "H_0": float(LOG2_20),
        "T_F_star": t_f_star,
        "L_F": l_f_raw,
        "L_F_cal": l_f_cal,
        "H_f": l_f_raw,
        "H_f_cal": l_f_cal,
        "Delta_cal": delta_cal,
        "L_H": l_h_raw,
        "L_H_cal": l_h_cal,
        "H_h": l_h_raw,
        "H_h_cal": l_h_cal,
        "L_T": l_t_raw,
        "L_T_cal": l_t_cal,
        "H_t": l_t_raw,
        "H_t_cal": l_t_cal,
        "delta_h_shared": delta_h_shared,
        "delta_h_shared_cal": delta_h_shared_cal,
        "delta_h_family": delta_h_family,
        "delta_h_family_raw": float(l_f_raw - l_h_raw),
        "delta_h_individual": delta_h_individual,
        "delta_h_individual_raw": float(l_h_raw - l_t_raw),
        "splits": {
            "unseen_fold": meta_f,
            "unseen_homolog": meta_h,
            "train": meta_t,
        },
    }


# --------------------------------------------------------------------------- #
# 5. True-Token-Driven DDP + Spot-Resilient WSD Trainer & Random Supply Calibrator
# --------------------------------------------------------------------------- #


def _build_epoch_length_sorted_microbatches(
    aa_lengths: np.ndarray,
    *,
    micro_batch_size: int,
    world_size: int,
    seed: int,
    epoch_1based: int,
) -> list[list[np.ndarray]]:
    """Build deterministic megabucket length-sorted microbatches striped cleanly across `world_size` ranks.

    Returns a list of global microsteps, where each entry is `[rank_0_indices, ..., rank_{W-1}_indices]`
    with zero dropped sequences (any `< world_size` tail microbatches are assigned empty arrays on
    trailing ranks and handled via synchronized zero-weight dummy forward/backward on those ranks).
    """
    n_seq = int(aa_lengths.size)
    if n_seq == 0:
        raise ValueError("Cannot batch empty dataset")
    mbs = max(1, int(micro_batch_size))
    ws = max(1, int(world_size))

    rng = np.random.default_rng(int(seed) + 10007 * int(epoch_1based))
    perm = rng.permutation(n_seq)
    megabucket_span = max(mbs * ws * 32, mbs * ws)
    raw_microbatches: list[np.ndarray] = []

    for s0 in range(0, n_seq, megabucket_span):
        chunk = perm[s0 : s0 + megabucket_span]
        # Sort by AA length within megabucket to minimize padding while preserving stochastic mixing
        sorted_chunk = chunk[np.argsort(aa_lengths[chunk], kind="mergesort")]
        for b0 in range(0, int(sorted_chunk.size), mbs):
            raw_microbatches.append(sorted_chunk[b0 : b0 + mbs])

    # Shuffle microbatch execution order so gradient norm doesn't drift monotonically from short to long
    mb_order = rng.permutation(len(raw_microbatches))
    ordered_mbs = [raw_microbatches[int(i)] for i in mb_order.tolist()]

    grouped_steps: list[list[np.ndarray]] = []
    empty_idx = np.zeros(0, dtype=np.int64)
    for g0 in range(0, len(ordered_mbs), ws):
        step_slices = ordered_mbs[g0 : g0 + ws]
        while len(step_slices) < ws:
            step_slices.append(empty_idx)
        grouped_steps.append(step_slices)
    return grouped_steps


def _trim_rank_indices_to_exact_aa_quota(
    rank_slices: Sequence[np.ndarray],
    aa_lengths: np.ndarray,
    remaining_tokens: int,
) -> tuple[list[np.ndarray], list[int]]:
    """Trim a global microstep's rank slices so total true AA residues equals `remaining_tokens`."""
    rem = max(0, int(remaining_tokens))
    out_slices: list[np.ndarray] = []
    out_last_seq_cap: list[int] = []

    for r_arr in rank_slices:
        if rem <= 0 or r_arr.size == 0:
            out_slices.append(np.zeros(0, dtype=np.int64))
            out_last_seq_cap.append(0)
            continue
        kept: list[int] = []
        cap_last = 0
        for seq_idx in r_arr.tolist():
            ln = int(aa_lengths[seq_idx])
            if rem >= ln:
                kept.append(int(seq_idx))
                rem -= ln
                cap_last = ln
            elif rem > 0:
                kept.append(int(seq_idx))
                cap_last = rem
                rem = 0
                break
            if rem == 0:
                break
        out_slices.append(np.asarray(kept, dtype=np.int64))
        out_last_seq_cap.append(int(cap_last))
    return out_slices, out_last_seq_cap


def is_prospective_run_completed(runs_dir: Path, run_id: str) -> bool:
    """Verify completed prospective run receipt JSON and its `.sha256` sidecar."""
    json_path = runs_dir / f"{run_id}.json"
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
    return (
        isinstance(doc, dict)
        and doc.get("schema") in ACCEPTED_RUN_RECEIPT_SCHEMAS
        and doc.get("status") == "complete"
    )


def enforce_prospective_phase_and_blind_gate(
    run_spec: ProspectiveRunSpec,
    *,
    allow_phase: str | None,
    frozen_prediction_sha256: str | None = None,
    code_root: Path | str | None = None,
    max_calibration_m: int = 2048,
) -> None:
    """Enforce the calibration-vs-blind pre-registration gate before executing any training run.

    Calibration specs (either experiment) must be Config A at M <= `max_calibration_m`. Measurement specs
    are the open runs of the supply-collapse test: any config, no frozen file, at M <= `max_calibration_m`
    so that no blind demand tier trains through them. Blind specs exist only in the demand experiment and
    run only if the frozen file shipped under `code_root` hashes to the queue's `frozen_prediction_sha256`.
    """
    canon_exp = canonicalize_experiment_name(run_spec.experiment)
    canon_phase = canonicalize_prospective_phase(run_spec.phase)

    if allow_phase is not None:
        canon_allow = canonicalize_prospective_phase(str(allow_phase))
        if canon_phase != canon_allow:
            raise RuntimeError(
                f"Worker phase guard blocked run {run_spec.run_id!r}: run_spec.phase={run_spec.phase!r} "
                f"(canonical={canon_phase!r}) != --allow-phase={allow_phase!r} (canonical={canon_allow!r})."
            )

    if canon_phase == PHASE_CALIBRATION:
        if int(run_spec.m_superfamilies) > int(max_calibration_m):
            raise RuntimeError(
                f"Hard calibration blind guard violation on {run_spec.run_id!r}: "
                f"m_superfamilies={run_spec.m_superfamilies} > {int(max_calibration_m)} "
                f"is forbidden in calibration phase (blind demand tiers)."
            )
        if run_spec.config_id != CONFIG_A_ID:
            raise RuntimeError(
                f"Hard calibration blind guard violation on {run_spec.run_id!r}: only {CONFIG_A_ID!r} may train "
                f"on natural data in the calibration phase; other configs train only as measurement specs of "
                f"the supply-collapse experiment (got {run_spec.config_id!r})!"
            )
        return

    if canon_phase == PHASE_MEASUREMENT:
        if canon_exp != EXPERIMENT_SUPPLY_COLLAPSE or int(run_spec.m_superfamilies) > int(max_calibration_m):
            raise RuntimeError(
                f"Measurement phase guard blocked run {run_spec.run_id!r}: only {EXPERIMENT_SUPPLY_COLLAPSE!r} "
                f"runs at m_superfamilies <= {int(max_calibration_m)} are open measurements (got "
                f"{canon_exp!r} at m_superfamilies={run_spec.m_superfamilies})."
            )
        return

    if canon_exp != EXPERIMENT_DEMAND_MATRIX:
        raise RuntimeError(
            f"Blind phase guard blocked run {run_spec.run_id!r}: only {EXPERIMENT_DEMAND_MATRIX!r} has blind "
            f"runs (got {canon_exp!r})."
        )
    verify_shipped_frozen_prediction(
        run_spec.frozen_prediction_rel_path,
        frozen_prediction_sha256,
        code_root=code_root,
        expected_schema=FROZEN_DEMAND_PREDICTION_SCHEMA,
    )


def _build_natural_run_model(
    run_spec: ProspectiveRunSpec,
    train_store: PackedSequenceStore,
    *,
    tokenizer: NaturalProteinTokenizer | None,
    device: torch.device,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """The model of one natural-data run as its training builds it (the caller seeds the initialization)."""
    return build_prospective_config_model(
        run_spec.config_id,
        run_spec.scale_id,
        target_p_total=run_spec.target_p_total,
        max_seq_len=max(int(run_spec.max_seq_len), int(train_store.lengths.max()) + 16),
        device=device,
        bpe_vocab_size=tokenizer.output_vocab_size if tokenizer is not None else run_spec.bpe_vocab_size,
    )


def _build_natural_run_optimizer(
    run_spec: ProspectiveRunSpec,
    backbone: nn.Module,
    arch_spec: Any,
    *,
    world_size: int,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, dict[str, Any], float]:
    """The optimizer of one natural-data run as its training builds it, with the peak learning rate of its
    effective batch (`batch_size * grad_accum_steps * world_size` sequences)."""
    eff_bs = max(1, int(run_spec.batch_size)) * max(1, int(run_spec.grad_accum_steps)) * int(world_size)
    peak_lr = compute_peak_lr(backbone.spec.base_lr, eff_bs)
    narrow_muon_factor = (
        math.sqrt(float(backbone.spec.d_model) / 512.0) if int(backbone.spec.d_model) < 512 else 1.0
    )
    optimizer, opt_meta = build_nextgen_optimizer(
        list(backbone.named_parameters()),
        optimizer_name=run_spec.optimizer,
        peak_lr=peak_lr,
        weight_decay=run_spec.weight_decay,
        engram_weight_decay=arch_spec.engram.weight_decay,
        attnres_weight_decay=arch_spec.attnres_weight_decay,
        device=device,
        muon_lr=float(run_spec.muon_lr) * narrow_muon_factor,
        muon_lr_scale=None,
        d_model=int(backbone.spec.d_model),
        k_loop=1,
        core_layer_range=(0, 0),
        scale_muon_by_width_and_loop=True,
    )
    return optimizer, opt_meta, peak_lr


def _registered_run_readout(
    run_spec: ProspectiveRunSpec,
    model: nn.Module,
    stores: Mapping[str, PackedSequenceStore],
    *,
    tokenizer: NaturalProteinTokenizer | None,
    ctx: DistributedContext,
) -> dict[str, Any]:
    """The registered held-out readout of one natural-data run: the evaluation its receipt reports."""
    return evaluate_unified_three_tier_readout(
        model,
        eval_train_store=stores["eval_train"],
        unseen_homolog_store=stores["unseen_homolog"],
        unseen_fold_store=stores["unseen_fold"],
        tokenizer=tokenizer,
        batch_size=max(8, int(run_spec.batch_size)),
        precision=run_spec.precision,
        n_draws=int(run_spec.eval_draws),
        eval_seed=20261209,
        rank=ctx.rank,
        world_size=ctx.world_size,
    )


def execute_prospective_run(
    run_spec: ProspectiveRunSpec,
    out_dir: Path | str,
    *,
    bundle: ProspectiveNaturalBundle,
    allow_phase: str | None = None,
    frozen_prediction_sha256: str | None = None,
    code_root: Path | str | None = None,
    device: torch.device | str | None = None,
    resume: bool = True,
    checkpoint_interval_sec: float = 300.0,
    heartbeat_interval_sec: float = 30.0,
    lease_manager: SharedLeaseManager | None = None,
    active_lease: ActiveLease | None = None,
    install_signal_handlers: bool = False,
) -> dict[str, Any]:
    """Execute one prospective natural training + unified 3-tier evaluation cell (`DDP` + Spot resume)."""
    out_root = Path(out_dir).resolve()
    enforce_prospective_phase_and_blind_gate(
        run_spec,
        allow_phase=allow_phase,
        frozen_prediction_sha256=frozen_prediction_sha256,
        code_root=code_root,
    )

    ctx: DistributedContext = setup_distributed(device=device)
    runs_dir = out_root / "runs"
    ckpt_run_dir = out_root / "checkpoints" / run_spec.run_id
    live_run_dir = out_root / "live" / run_spec.run_id
    latest_ckpt_path = ckpt_run_dir / "ckpt_latest.pt"
    live_json_path = live_run_dir / "live.json"
    receipt_json_path = runs_dir / f"{run_spec.run_id}.json"

    if ctx.rank == 0:
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_run_dir.mkdir(parents=True, exist_ok=True)
        live_run_dir.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    if is_prospective_run_completed(runs_dir, run_spec.run_id):
        return json.loads(receipt_json_path.read_text(encoding="utf-8"))

    prov = collect_runtime_provenance(run_spec)
    stores = bundle.load_tier_stores(
        run_spec.m_superfamilies,
        eval_max_sequences=run_spec.eval_max_sequences,
    )
    train_aa_store = stores["train"]
    use_bpe = is_bpe_config(run_spec.config_id)

    # Train or restore BPE-4096 tokenizer strictly on this arm's natural training sequences ONLY
    tokenizer: NaturalProteinTokenizer | None = None
    subword_train_store: SubwordSequenceStore | None = None
    if use_bpe:
        tok_cache_path = ckpt_run_dir / f"tokenizer_bpe{run_spec.bpe_vocab_size}.json"
        if ctx.rank == 0 and not tok_cache_path.is_file():
            train_seqs = [train_aa_store.get_sequence(i) for i in range(train_aa_store.n_sequences)]
            tok_built = train_protein_bpe_tokenizer(
                train_seqs,
                target_vocab_size=int(run_spec.bpe_vocab_size),
                mode="bpe4096" if int(run_spec.bpe_vocab_size) == 4096 else "bpe1024",
                seed=int(run_spec.seed),
            )
            write_json_with_sha256(tok_cache_path, tok_built.to_dict())
        if ctx.is_distributed:
            dist.barrier()
        tokenizer = NaturalProteinTokenizer.from_dict(
            json.loads(tok_cache_path.read_text(encoding="utf-8"))
        )
        all_tr_seqs = [train_aa_store.get_sequence(i) for i in range(train_aa_store.n_sequences)]
        subword_train_store = SubwordSequenceStore.from_sequences(all_tr_seqs, tokenizer)

    torch.manual_seed(int(run_spec.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(run_spec.seed))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    backbone, arch_spec, arch_meta = _build_natural_run_model(
        run_spec, train_aa_store, tokenizer=tokenizer, device=ctx.device
    )
    param_counts = count_prospective_parameters(backbone)

    micro_bs = max(1, int(run_spec.batch_size))
    grad_accum = max(1, int(run_spec.grad_accum_steps))
    eff_bs = micro_bs * grad_accum * ctx.world_size
    mean_aa_len = max(1.0, float(train_aa_store.total_tokens) / float(train_aa_store.n_sequences))
    est_total_steps = max(
        1,
        int(math.ceil(float(run_spec.target_realized_tokens) / max(1.0, float(eff_bs) * mean_aa_len))),
    )
    optimizer, opt_meta, peak_lr = _build_natural_run_optimizer(
        run_spec, backbone, arch_spec, world_size=ctx.world_size, device=ctx.device
    )

    # Resume from atomic ckpt_latest.pt before wrapping DDP
    start_epoch = 1
    start_microstep_in_epoch = 0
    global_step = 0
    realized_tokens_seen = 0
    elapsed_prev_sec = 0.0
    last_train_loss_bits = float(LOG2_20)

    if resume and latest_ckpt_path.is_file():
        ckpt = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
        backbone.load_state_dict(ckpt["model_state_dict"], strict=True)
        if ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 1))
        start_microstep_in_epoch = int(ckpt.get("microstep_in_epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        realized_tokens_seen = int(ckpt.get("realized_tokens_seen", 0))
        elapsed_prev_sec = float(ckpt.get("wall_sec", 0.0))
        last_train_loss_bits = float(ckpt.get("last_train_loss_bits", LOG2_20))

    if ctx.is_distributed:
        sync_vec = torch.tensor(
            [
                start_epoch,
                start_microstep_in_epoch,
                global_step,
                realized_tokens_seen,
                int(round(elapsed_prev_sec * 1000.0)),
            ],
            dtype=torch.int64,
            device=ctx.device,
        )
        dist.broadcast(sync_vec, src=0)
        start_epoch = int(sync_vec[0].item())
        start_microstep_in_epoch = int(sync_vec[1].item())
        global_step = int(sync_vec[2].item())
        realized_tokens_seen = int(sync_vec[3].item())
        elapsed_prev_sec = float(sync_vec[4].item()) / 1000.0

    train_model: nn.Module = backbone
    if ctx.is_distributed:
        ddp_kw: dict[str, Any] = (
            {"device_ids": [ctx.local_rank], "output_device": ctx.local_rank}
            if ctx.device.type == "cuda"
            else {}
        )
        train_model = DDP(backbone, **ddp_kw)

    preempt_requested = False
    prev_sigterm: Any = None
    prev_sigint: Any = None

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal preempt_requested
        preempt_requested = True

    if install_signal_handlers:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
        prev_sigint = signal.signal(signal.SIGINT, _on_signal)

    ac_ctx = _eval_autocast_ctx(ctx.device, run_spec.precision)
    t_start = time.perf_counter()
    last_ckpt_t = t_start
    last_hb_t = t_start
    target_toks = int(run_spec.target_realized_tokens)
    aa_lengths_np = train_aa_store.lengths

    def _write_live(ep: int, ms_idx: int) -> None:
        if ctx.rank != 0:
            return
        live_payload = {
            "run_id": run_spec.run_id,
            "experiment": run_spec.experiment,
            "phase": run_spec.phase,
            "config_id": run_spec.config_id,
            "scale_id": run_spec.scale_id,
            "m_superfamilies": int(run_spec.m_superfamilies),
            "current_epoch": int(ep),
            "microstep_in_epoch": int(ms_idx),
            "global_step": int(global_step),
            "realized_tokens_seen": int(realized_tokens_seen),
            "target_realized_tokens": int(target_toks),
            "token_progress": round(float(realized_tokens_seen) / float(max(1, target_toks)), 6),
            "last_train_loss_bits": round(float(last_train_loss_bits), 6),
            "wall_sec": round(float(elapsed_prev_sec + (time.perf_counter() - t_start)), 3),
            "world_size": int(ctx.world_size),
            "updated_at_utc": _now_utc(),
        }
        write_json_with_sha256(live_json_path, live_payload)

    def _save_latest_ckpt(ep: int, ms_idx: int) -> None:
        if ctx.rank == 0:
            payload = {
                "schema": PROSPECTIVE_CKPT_SCHEMA,
                "run_id": run_spec.run_id,
                "config_sha256": prov["config_sha256"],
                "epoch": int(ep),
                "microstep_in_epoch": int(ms_idx),
                "global_step": int(global_step),
                "realized_tokens_seen": int(realized_tokens_seen),
                "wall_sec": float(elapsed_prev_sec + (time.perf_counter() - t_start)),
                "last_train_loss_bits": float(last_train_loss_bits),
                "model_state_dict": {k: v.detach().cpu() for k, v in backbone.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
            }
            atomic_torch_save(latest_ckpt_path, payload)
        if ctx.is_distributed:
            dist.barrier()

    _write_live(start_epoch, start_microstep_in_epoch)

    cur_epoch = start_epoch
    accum_counter = 0
    optimizer.zero_grad(set_to_none=True)

    try:
        while realized_tokens_seen < target_toks:
            epoch_steps = _build_epoch_length_sorted_microbatches(
                aa_lengths_np,
                micro_batch_size=micro_bs,
                world_size=ctx.world_size,
                seed=int(run_spec.seed),
                epoch_1based=cur_epoch,
            )
            ms_begin = start_microstep_in_epoch if cur_epoch == start_epoch else 0
            for ms_idx in range(ms_begin, len(epoch_steps)):
                if realized_tokens_seen >= target_toks:
                    break
                rank_slices = epoch_steps[ms_idx]
                step_aa_full = int(
                    sum(int(aa_lengths_np[s_arr].sum()) for s_arr in rank_slices if s_arr.size > 0)
                )
                rem_toks = target_toks - realized_tokens_seen
                if step_aa_full > rem_toks:
                    eff_slices, last_caps = _trim_rank_indices_to_exact_aa_quota(
                        rank_slices, aa_lengths_np, rem_toks
                    )
                    step_aa = rem_toks
                else:
                    eff_slices = rank_slices
                    last_caps = [
                        int(aa_lengths_np[s_arr[-1]]) if s_arr.size > 0 else 0
                        for s_arr in rank_slices
                    ]
                    step_aa = step_aa_full

                my_indices = eff_slices[ctx.rank]
                my_last_cap = last_caps[ctx.rank]
                active_ranks = sum(1 for s_arr in eff_slices if s_arr.size > 0)

                gen = torch.Generator(device=ctx.device)
                gen.manual_seed(int(run_spec.seed) + 1_000_003 * cur_epoch + 97 * ms_idx + ctx.rank)

                if my_indices.size == 0:
                    # Synchronized zero-weight dummy forward so DDP all-reduce never deadlocks
                    dummy_idx = np.asarray([0], dtype=np.int64)
                    if use_bpe:
                        assert subword_train_store is not None
                        d_tok, d_tl, _ = subword_train_store.collate_indices(
                            dummy_idx, device=ctx.device, pad_to_multiple=8
                        )
                        d_pos = torch.arange(d_tok.shape[1], device=ctx.device).unsqueeze(0)
                        d_val = d_pos < d_tl.unsqueeze(1)
                        with ac_ctx:
                            d_lg = train_model(d_tok, d_val, right_padded=True)
                    else:
                        d_tok, d_ll = train_aa_store.collate_indices(
                            dummy_idx, device=ctx.device, pad_to_multiple=8
                        )
                        d_pos = torch.arange(d_tok.shape[1], device=ctx.device).unsqueeze(0)
                        d_val = d_pos < d_ll.unsqueeze(1)
                        with ac_ctx:
                            d_lg = train_model(d_tok, d_val, right_padded=True)
                    loss_scaled = d_lg.float().sum() * 0.0
                    local_loss_val = 0.0
                else:
                    rank_scale = float(ctx.world_size) / float(max(1, active_ranks))
                    if use_bpe:
                        assert subword_train_store is not None and tokenizer is not None
                        b_tok, b_tl, b_aal = subword_train_store.collate_indices(
                            my_indices, device=ctx.device, pad_to_multiple=8
                        )
                        if my_last_cap < int(b_aal[-1].item()):
                            # Cap last sequence's effective subword length proportionally when boundary-trimmed
                            orig_aa = max(1, int(b_aal[-1].item()))
                            new_tl = max(
                                1,
                                int(round(float(b_tl[-1].item()) * float(my_last_cap) / float(orig_aa))),
                            )
                            b_tl = b_tl.clone()
                            b_aal = b_aal.clone()
                            b_tl[-1] = min(int(b_tl[-1].item()), new_tl)
                            b_aal[-1] = int(my_last_cap)
                        prep_sub = prepare_subword_objective_batch(
                            "mlm_15",
                            b_tok,
                            b_tl,
                            b_aal,
                            tokenizer=tokenizer,
                            mask_fraction=float(run_spec.training_mask_rate),
                            generator=gen,
                        )
                        with ac_ctx:
                            lg = train_model(prep_sub.input_ids, prep_sub.attention_mask, right_padded=True)
                        raw_loss = compute_subword_objective_loss(lg, prep_sub)
                    else:
                        b_tok, b_ll = train_aa_store.collate_indices(
                            my_indices, device=ctx.device, pad_to_multiple=8
                        )
                        if my_last_cap < int(b_ll[-1].item()):
                            b_ll = b_ll.clone()
                            b_ll[-1] = max(1, int(my_last_cap))
                        prep_aa = prepare_mlm15_batch(
                            b_tok,
                            b_ll,
                            mask_fraction=float(run_spec.training_mask_rate),
                            objective="mlm_15",
                            generator=gen,
                        )
                        with ac_ctx:
                            lg = train_model(prep_aa.input_ids, prep_aa.attention_mask, right_padded=True)
                        raw_loss = compute_objective_loss(lg, prep_aa)

                    local_loss_val = float(raw_loss.detach().item() / LN2)
                    loss_scaled = (raw_loss * rank_scale) / float(grad_accum)

                loss_scaled.backward()
                realized_tokens_seen += int(step_aa)
                accum_counter += 1
                if my_indices.size > 0:
                    last_train_loss_bits = local_loss_val

                is_final_token_boundary = realized_tokens_seen >= target_toks
                if accum_counter >= grad_accum or is_final_token_boundary:
                    global_step += 1
                    # True-token-driven WSD schedule!
                    virt_total = max(100, est_total_steps, global_step)
                    virt_warmup = max(1, int(round(0.03 * float(virt_total))))
                    prog = min(1.0, float(realized_tokens_seen) / float(max(1, target_toks)))
                    virt_step = max(1, int(round(prog * float(virt_total))))
                    cur_lr = compute_lr(
                        virt_step,
                        total_steps=virt_total,
                        peak_lr=peak_lr,
                        warmup_steps=virt_warmup,
                        schedule=run_spec.lr_schedule,
                    )
                    set_optimizer_lr(optimizer, cur_lr, peak_lr=peak_lr)
                    torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_counter = 0

                now_t = time.perf_counter()
                if (now_t - last_hb_t) >= float(heartbeat_interval_sec):
                    _write_live(cur_epoch, ms_idx + 1)
                    if ctx.rank == 0 and lease_manager is not None and active_lease is not None:
                        lease_manager.heartbeat(active_lease)
                    last_hb_t = now_t

                if (now_t - last_ckpt_t) >= float(checkpoint_interval_sec):
                    if accum_counter == 0:
                        _save_latest_ckpt(cur_epoch, ms_idx + 1)
                        last_ckpt_t = time.perf_counter()

                # Check Spot preemption flag across all DDP ranks strictly at optimizer step boundary
                if accum_counter == 0:
                    p_flag = 1 if preempt_requested else 0
                    if ctx.is_distributed:
                        pt = torch.tensor([p_flag], dtype=torch.int64, device=ctx.device)
                        dist.all_reduce(pt, op=dist.ReduceOp.MAX)
                        p_flag = int(pt.item())
                    if p_flag > 0:
                        _save_latest_ckpt(cur_epoch, ms_idx + 1)
                        _write_live(cur_epoch, ms_idx + 1)
                        return {
                            "schema": PROSPECTIVE_RUN_RECEIPT_SCHEMA,
                            "status": "preempted",
                            "exit_code": PREEMPT_EXIT_CODE,
                            "run_id": run_spec.run_id,
                            "realized_tokens_seen": int(realized_tokens_seen),
                        }

            cur_epoch += 1
    finally:
        if install_signal_handlers:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)

    # Save final checkpoint and run unified 15% single-residue AA20 calibrated 3-tier readout
    _save_latest_ckpt(cur_epoch, 0)
    three_tier = _registered_run_readout(run_spec, backbone, stores, tokenizer=tokenizer, ctx=ctx)

    total_wall_sec = float(elapsed_prev_sec + (time.perf_counter() - t_start))
    d_realized_dataset = int(train_aa_store.total_tokens)
    realized_epochs = float(realized_tokens_seen) / float(max(1, d_realized_dataset))

    receipt: dict[str, Any] = {
        "schema": PROSPECTIVE_RUN_RECEIPT_SCHEMA,
        "status": "complete",
        "completed_at_utc": _now_utc(),
        "run_id": run_spec.run_id,
        "experiment": run_spec.experiment,
        "phase": run_spec.phase,
        "config_id": run_spec.config_id,
        "scale_id": run_spec.scale_id,
        "seed": int(run_spec.seed),
        "m_superfamilies": int(run_spec.m_superfamilies),
        "target_d_tokens": int(run_spec.target_d_tokens),
        "realized_dataset_d_tokens": d_realized_dataset,
        "target_realized_tokens": int(target_toks),
        "realized_tokens_seen": int(realized_tokens_seen),
        "realized_epochs": round(realized_epochs, 6),
        "wall_sec": round(total_wall_sec, 4),
        "parameter_counts": param_counts,
        "architecture_meta": arch_meta,
        "optimizer_meta": opt_meta,
        "run_spec": run_spec.to_dict(),
        "provenance": prov,
        "H_0": float(three_tier["H_0"]),
        "T_F_star": float(three_tier["T_F_star"]),
        "L_F": float(three_tier["L_F"]),
        "L_F_cal": float(three_tier["L_F_cal"]),
        "Delta_cal": float(three_tier["Delta_cal"]),
        "L_H": float(three_tier["L_H"]),
        "L_H_cal": float(three_tier["L_H_cal"]),
        "L_T": float(three_tier["L_T"]),
        "L_T_cal": float(three_tier["L_T_cal"]),
        "delta_h_shared": float(three_tier["delta_h_shared"]),
        "delta_h_shared_cal": float(three_tier["delta_h_shared_cal"]),
        "delta_h_family": float(three_tier["delta_h_family"]),
        "delta_h_individual": float(three_tier["delta_h_individual"]),
        "three_tier_eval": three_tier,
    }

    if ctx.rank == 0:
        if lease_manager is not None and active_lease is not None:
            if not lease_manager.verify_ownership(active_lease):
                raise RuntimeError(f"Lost lease ownership before publishing {run_spec.run_id}")
        write_json_with_sha256(receipt_json_path, receipt)
        _write_live(cur_epoch, 0)
    if ctx.is_distributed:
        dist.barrier()
    return receipt


def run_prospective_worker_queue(
    queue_json: Path | str,
    out_dir: Path | str,
    *,
    bundle_dir: Path | str,
    allow_phase: str,
    code_root: Path | str | None = None,
    max_runs: int | None = None,
    device: torch.device | str | None = None,
    resume: bool = True,
    checkpoint_interval_sec: float = 300.0,
    heartbeat_interval_sec: float = 30.0,
    install_signal_handlers: bool = True,
    common_core_m: int | None = None,
    registered_runs_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Claim and execute pending `ProspectiveRunSpec` items under strict `--allow-phase` & blind gate.

    With `common_core_m`, a run is finished only once `evaluate_common_core_holdout` has also scored its
    final weights (under the run's lease, right after training, or on a later pass from the kept weights).
    """
    q_path = Path(queue_json).resolve()
    q_doc = json.loads(q_path.read_text(encoding="utf-8"))
    raw_specs = list(q_doc.get("specs", []))
    specs = [ProspectiveRunSpec.from_dict(item) for item in raw_specs]
    frozen_sha = q_doc.get("frozen_prediction_sha256")

    # Validate EVERY spec in the queue up front against --allow-phase and blind gate!
    out_root = Path(out_dir).resolve()
    for sp in specs:
        enforce_prospective_phase_and_blind_gate(
            sp,
            allow_phase=allow_phase,
            frozen_prediction_sha256=frozen_sha,
            code_root=code_root,
        )

    runs_dir = out_root / "runs"
    if registered_runs_dir is not None and Path(registered_runs_dir).resolve() == runs_dir:
        raise ValueError(f"Retrained runs need an output directory of their own, not the registered receipts' {out_root}")

    ctx = setup_distributed(device=device)
    bundle = ProspectiveNaturalBundle(bundle_dir)
    lease_mgr = SharedLeaseManager(out_root / "leases") if ctx.rank == 0 else None

    completed_ids: list[str] = []
    skipped_ids: list[str] = []
    n_executed = 0

    for sp in specs:
        if max_runs is not None and n_executed >= int(max_runs):
            break
        if is_prospective_run_completed(runs_dir, sp.run_id) and (
            common_core_m is None or common_core_receipt_path(out_root, sp.run_id).is_file()
        ):
            skipped_ids.append(sp.run_id)
            continue

        claimed_flag = 0
        lease: ActiveLease | None = None
        if ctx.rank == 0:
            assert lease_mgr is not None
            lease = lease_mgr.try_claim(sp.run_id)
            claimed_flag = 1 if lease is not None else 0
        if ctx.is_distributed:
            ct = torch.tensor([claimed_flag], dtype=torch.int64, device=ctx.device)
            dist.broadcast(ct, src=0)
            claimed_flag = int(ct.item())
        if claimed_flag == 0:
            continue

        try:
            rec = execute_prospective_run(
                sp,
                out_root,
                bundle=bundle,
                allow_phase=allow_phase,
                frozen_prediction_sha256=frozen_sha,
                code_root=code_root,
                device=ctx.device,
                resume=resume,
                checkpoint_interval_sec=checkpoint_interval_sec,
                heartbeat_interval_sec=heartbeat_interval_sec,
                lease_manager=lease_mgr,
                active_lease=lease,
                install_signal_handlers=install_signal_handlers,
            )
            n_executed += 1
            if rec.get("status") == "preempted":
                return {
                    "status": "preempted",
                    "exit_code": PREEMPT_EXIT_CODE,
                    "preempted_run_id": sp.run_id,
                    "completed_run_ids": completed_ids,
                }
            if common_core_m is not None:
                if lease_mgr is not None and lease is not None:
                    lease_mgr.heartbeat(lease)
                evaluate_common_core_holdout(
                    sp.run_id,
                    out_root,
                    bundle=bundle,
                    core_m=common_core_m,
                    registered_runs_dir=registered_runs_dir,
                    device=ctx.device,
                )
            completed_ids.append(sp.run_id)
        finally:
            if ctx.rank == 0 and lease is not None and lease.path.is_file():
                with contextlib.suppress(OSError):
                    lease.path.unlink()

    return {
        "status": "ok",
        "allow_phase": allow_phase,
        "n_executed": n_executed,
        "completed_run_ids": completed_ids,
        "already_complete_run_ids": skipped_ids,
    }


def _build_or_load_frozen_random_aa_store(
    *,
    d_rand_tokens: int,
    seq_len: int = 256,
    data_seed: int = 20261209,
    cache_dir: Path | None = None,
) -> PackedSequenceStore:
    """Build or load a frozen i.i.d. uniform AA20 sequence pool of `d_rand_tokens` true residues."""
    eff_len = max(16, int(seq_len))
    n_full, rem = divmod(int(d_rand_tokens), eff_len)
    lengths_list = [eff_len] * n_full + ([rem] if rem >= 16 else [])
    if not lengths_list:
        lengths_list = [max(16, int(d_rand_tokens))]
    lengths = np.asarray(lengths_list, dtype=np.int32)
    tot_toks = int(lengths.sum())

    cache_file: Path | None = None
    if cache_dir is not None:
        c_dir = Path(cache_dir).resolve()
        c_dir.mkdir(parents=True, exist_ok=True)
        cache_file = c_dir / f"pure_random_aa20_D{tot_toks}_L{eff_len}_seed{int(data_seed)}.npy"

    if cache_file is not None and cache_file.is_file():
        flat = np.load(cache_file, mmap_mode=None)
        if int(flat.size) == tot_toks and flat.dtype == np.uint8:
            offsets = np.zeros(lengths.size + 1, dtype=np.int64)
            np.cumsum(lengths, out=offsets[1:])
            return PackedSequenceStore(tokens_flat=flat, offsets=offsets, lengths=lengths)

    rng = np.random.Generator(np.random.PCG64(int(data_seed)))
    flat = np.empty(tot_toks, dtype=np.uint8)
    chunk_sz = 16_777_216
    for s0 in range(0, tot_toks, chunk_sz):
        s1 = min(tot_toks, s0 + chunk_sz)
        flat[s0:s1] = rng.integers(0, VOCAB_AA, size=(s1 - s0,), dtype=np.uint8)

    if cache_file is not None:
        tmp_f = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp.npy")
        np.save(tmp_f, flat)
        os.replace(tmp_f, cache_file)

    offsets = np.zeros(lengths.size + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    return PackedSequenceStore(tokens_flat=flat, offsets=offsets, lengths=lengths)


def supply_trajectory_epoch_grid(epochs: int, points: int) -> list[int]:
    """Trajectory epochs: `points` log-spaced epochs from 1 to `epochs`, plus `epochs / 2` and `0.9 epochs`.

    `0.9 epochs` is the last epoch before the WSD cooldown (the final 10% of steps), so the supply ratio is
    compared between two stable-phase epochs; `epochs` must be a multiple of 10 so both are whole epochs.
    """
    e_total = int(epochs)
    if e_total < 10 or e_total % 10 != 0:
        raise ValueError(f"epochs must be a positive multiple of 10 (E/2 and 0.9 E are trajectory epochs), got {epochs}")
    log_spaced = np.rint(np.geomspace(1.0, float(e_total), num=max(2, int(points))))
    return sorted({int(e) for e in log_spaced} | {e_total // 2, (9 * e_total) // 10, e_total})


def _supply_record_problem(rec: Mapping[str, Any]) -> str | None:
    """Why a per-config random-supply record cannot enter `supply_constants_from_trajectories`, if it cannot."""
    traj = rec.get("trajectory") or []
    if rec.get("memorization_reference") != SUPPLY_REFERENCE_PROTOCOL or not traj:
        return f"lacks the {SUPPLY_REFERENCE_PROTOCOL} trajectory (recalibrate with the current calibrate-random-supply)"
    missing = sorted({f for pt in traj for f in SUPPLY_TRAJECTORY_FIELDS if pt.get(f) is None})
    if missing:
        return f"trajectory lacks fields {missing}"
    return None


def supply_constants_from_trajectories(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Common memorization reference `H_ref` and per-config supply `c_j(E)` for one random-data specification
    (pool size and seed, epoch budget, trajectory grid and readout), at every trajectory epoch the records hold.

    `H_ref` (`bits/res`) is the lowest held-out loss of any non-memorizing predictor available: the minimum
    over every config and trajectory point of the unigram cross-entropy `H_unigram` and of the
    temperature-calibrated held-out loss `L_heldout_cal`. Then `c_j(E) = D_rand [H_ref - L_train,j(E)]_+ /
    P_total,j` with the raw (`T = 1`) eval-mode readout of the config's own training objective on the train
    slice (never temperature-scaled). The spread of the per-config minima is recorded as a diagnostic only.
    """
    problems = {cid: why for cid, rec in records.items() if (why := _supply_record_problem(rec)) is not None}
    if problems or not records:
        raise RuntimeError(f"Unusable random-supply records: {problems or 'none given'}")
    spec_keys = ("d_rand_tokens", "seed", "epochs", "trajectory_epoch_grid", "readout")
    specs = {json.dumps([rec[k] for k in spec_keys], sort_keys=True) for rec in records.values()}
    if len(specs) != 1:
        raise RuntimeError(f"Random-supply records differ in their random-data specification {spec_keys}: {specs}")

    candidates: list[tuple[float, dict[str, Any]]] = []
    per_config_min: dict[str, float] = {}
    for cid, rec in records.items():
        own = [
            (float(pt[field]), {"source": source, "config_id": cid, "epoch": int(pt["epoch"])})
            for pt in rec["trajectory"]
            for field, source in (("H_unigram", "unigram"), ("L_heldout_cal", "heldout_calibrated"))
        ]
        per_config_min[cid] = min(v for v, _ in own)
        candidates.extend(own)
    h_ref, h_src = min(candidates, key=lambda c: c[0])

    configs: dict[str, Any] = {}
    for cid, rec in records.items():
        d_rand = float(rec["d_rand_tokens"])
        p_tot = float(rec["parameter_counts"]["n_params_total"])
        c_traj = [
            {"epoch": int(pt["epoch"]), "c_tot_t": d_rand * max(0.0, h_ref - float(pt["L_train"])) / p_tot}
            for pt in rec["trajectory"]
        ]
        c_final = float(c_traj[-1]["c_tot_t"])
        configs[cid] = {"c_trajectory": c_traj, "c_final": c_final, "memorized_bits_final": c_final * p_tot}
    return {
        "protocol": SUPPLY_REFERENCE_PROTOCOL,
        "H_ref": float(h_ref),
        "H_ref_source": h_src,
        "per_config_min_reference": per_config_min,
        "per_config_min_reference_spread": float(max(per_config_min.values()) - min(per_config_min.values())),
        "configs": configs,
    }


def _random_pool_readout(
    model: nn.Module,
    store: PackedSequenceStore,
    *,
    forward_batch: int,
    precision: str,
    n_draws: int,
    eval_seed: int,
    ctx: DistributedContext,
    unigram_log_q: torch.Tensor | None = None,
) -> dict[str, float]:
    """Eval-mode readout (`bits/res`) of the MLM training objective of Configs A and B on deterministic masks.

    Masks follow the training rule (`max(1, round(0.15 L))` residues per sequence, each replaced by the mask
    token). Returns the raw (`T = 1`) loss `L`. With `unigram_log_q` (the held-out reference) it also returns
    the loss `L_cal` at the scalar temperature `T` fitted on this same sample, and the cross-entropy
    `H_unigram` of the same masked targets and weights under the residue distribution `unigram_log_q`.
    """
    lg, tg, wt, _ = collect_aa20_split_masked_logits(
        model,
        store,
        batch_size=max(8, int(forward_batch)),
        precision=precision,
        n_draws=max(1, int(n_draws)),
        eval_seed=int(eval_seed),
        mask_rate=DEFAULT_UNIFIED_MASK_RATE,
        rank=ctx.rank,
        world_size=ctx.world_size,
    )
    dist_kw: dict[str, Any] = {"device": ctx.device, "is_distributed": ctx.is_distributed}
    if unigram_log_q is None:
        return {"L": evaluate_logits_at_fixed_temperature(lg, tg, wt, temperature=1.0, **dist_kw)}
    cal = compute_distributed_temperature_calibrated_bits(lg, tg, weights=wt, **dist_kw)
    uni = unigram_log_q.to(dtype=torch.float32).unsqueeze(0).expand(int(tg.numel()), -1)
    return {
        "L": float(cal["raw_bits_per_tok"]),
        "L_cal": float(cal["calibrated_bits_per_tok"]),
        "T": float(cal["optimal_temperature"]),
        "H_unigram": evaluate_logits_at_fixed_temperature(uni, tg, wt, temperature=1.0, **dist_kw),
    }


def _broadcast_rank0_flag(flag: bool, ctx: DistributedContext) -> bool:
    if not ctx.is_distributed:
        return bool(flag)
    t = torch.tensor([1 if flag else 0], dtype=torch.int64, device=ctx.device)
    dist.broadcast(t, src=0)
    return bool(int(t.item()))


def calibrate_pure_random_supply(
    out_dir: Path | str,
    *,
    configs: Sequence[str] = SUPPLY_CONFIG_IDS,
    calibration_scale_id: str | int = SUPPLY_CALIBRATION_SCALE_ID,
    d_rand_master_tokens: int = DEFAULT_D_RAND_TOKENS,
    scale_pool_with_p: bool = True,
    pool_tokens_per_param: float = SUPPLY_POOL_TOKENS_PER_PARAM,
    epochs: int = SUPPLY_CALIBRATION_EPOCHS,
    seq_len: int = 256,
    batch_size: int = 64,
    grad_accum_steps: int = 1,
    optimizer_name: str = "muon",
    lr_schedule: str = SUPPLY_LR_SCHEDULE,
    weight_decay: float = 0.0,
    peak_lr_override: float | None = None,
    precision: str = "bf16",
    eval_max_sequences: int = 2048,
    eval_draws: int = 4,
    seed: int = 20261209,
    data_seed: int | None = None,
    device: torch.device | str | None = None,
    cache_dir: Path | str | None = None,
    trajectory_points: int = 32,
    checkpoint_interval_sec: float = 300.0,
) -> dict[str, Any]:
    """Calibrate per-parameter effective supply `c_j(E)` (`bits/param`) of Configs A and B on a random AA20 pool.

    Uses ZERO natural protein data; each model is built by `build_prospective_config_model`, the constructor of
    its natural-data runs, and trains with its natural-data objective (MLM, 15% of residues masked). At each
    epoch of `supply_trajectory_epoch_grid` (log-spaced, always holding `E/2`, `0.9 E` and `E`) a config keeps
    its weights under `trajectory_weights/` (never deleted here, so a readout can be recomputed) and records:
    the eval-mode readout of its training objective on a fixed slice of the training pool, `L_train` (raw,
    `T = 1`); its training-mode loss averaged over that epoch's masked residues, `L_objective_epoch_mean`; on
    an independent i.i.d. uniform AA20 pool with the same length structure, the raw loss `L_heldout_raw`,
    the temperature `T_heldout` fitted on that held-out sample and the calibrated loss `L_heldout_cal`; and
    the cross-entropy `H_unigram` of the same held-out targets under the training pool's residue frequencies.
    Supply is `c_j(E) = D_rand * [H_ref - L_train(E)]_+ / P_total` with `H_ref` the lowest of those
    non-memorizing references (`supply_constants_from_trajectories`): each per-config record stores its own
    provisional reference, and the summary (and `evaluate_supply_collapse`) the common reference over the
    configs it holds.

    Each config checkpoints (model, optimizer, counters, trajectory, generator state, the running epoch's
    training-loss sums of every rank) every `checkpoint_interval_sec` at optimizer-step boundaries and
    resumes exactly after preemption. When `scale_pool_with_p=True`, `D_rand = pool_tokens_per_param * P` is
    a prefix slice of the frozen master pool.

    `data_seed` draws the random pools (training and held-out reference) and `seed` everything a model does
    with them (weight initialization, masking, batch order), as `--data-seed` and `--model-seed` already
    separate those two roles in the memory-capacity campaign. It defaults to `seed`, the one integer the
    campaign on record used for both, so the frozen pool of a run already on disk is reproduced byte for byte;
    pass it only to vary the data while holding the model fixed, or the reverse. A separated data seed names
    itself in every per-config artifact, because a pool is not interchangeable with another pool.
    """
    cfg_ids = [str(c).strip().lower() for c in configs]
    if not cfg_ids or len(set(cfg_ids)) != len(cfg_ids) or any(c not in SUPPLY_CONFIG_IDS for c in cfg_ids):
        raise ValueError(f"configs must be distinct members of {SUPPLY_CONFIG_IDS}, got {list(configs)}")

    ctx = setup_distributed(device=device)
    eff_data_seed = int(seed) if data_seed is None else int(data_seed)
    data_tag = "" if eff_data_seed == int(seed) else f"_ds{eff_data_seed}"
    out_root = Path(out_dir).resolve()
    if ctx.rank == 0:
        out_root.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    canon_scale, nominal_p = parse_nominal_params(calibration_scale_id)
    if scale_pool_with_p:
        eff_d_rand = min(
            int(d_rand_master_tokens),
            max(1024, int(round(float(pool_tokens_per_param) * float(nominal_p)))),
        )
    else:
        eff_d_rand = int(d_rand_master_tokens)

    eff_cache = Path(cache_dir).resolve() if cache_dir is not None else (out_root / "random_pool_cache")
    if ctx.rank == 0:
        _build_or_load_frozen_random_aa_store(
            d_rand_tokens=eff_d_rand,
            seq_len=seq_len,
            data_seed=eff_data_seed,
            cache_dir=eff_cache,
        )
    if ctx.is_distributed:
        dist.barrier()

    rand_aa_store = _build_or_load_frozen_random_aa_store(
        d_rand_tokens=eff_d_rand,
        seq_len=seq_len,
        data_seed=eff_data_seed,
        cache_dir=eff_cache,
    )
    d_rand_realized = int(rand_aa_store.total_tokens)
    target_realized_toks = int(epochs) * d_rand_realized
    grid = supply_trajectory_epoch_grid(epochs, trajectory_points)
    grid_set = set(grid)
    epoch_width = len(str(int(epochs)))
    # Configs A and B train at the readout's mask rate, so the readout is their training objective in eval mode
    mask_rate = DEFAULT_UNIFIED_MASK_RATE

    # Fixed slice of the training pool and an independent held-out random pool with identical lengths
    n_eval_seq = min(int(rand_aa_store.n_sequences), int(eval_max_sequences))
    eval_end_off = int(rand_aa_store.offsets[n_eval_seq])
    eval_aa_slice = PackedSequenceStore(
        tokens_flat=rand_aa_store.tokens_flat[:eval_end_off].copy(),
        offsets=rand_aa_store.offsets[: n_eval_seq + 1].copy(),
        lengths=rand_aa_store.lengths[:n_eval_seq].copy(),
    )
    heldout_store = _build_or_load_frozen_random_aa_store(
        d_rand_tokens=eval_end_off,
        seq_len=seq_len,
        data_seed=eff_data_seed + HELDOUT_RANDOM_SEED_OFFSET,
        cache_dir=None,
    )
    if not np.array_equal(heldout_store.lengths, eval_aa_slice.lengths):
        raise RuntimeError("Held-out random reference must share the training-slice length structure")
    # Unigram reference: residue frequencies of the training pool (the stream every config trains on)
    pool_flat = rand_aa_store.tokens_flat
    aa_counts = np.zeros(VOCAB_AA, dtype=np.int64)
    for s in range(0, int(pool_flat.size), 1 << 24):
        chunk_counts = np.bincount(pool_flat[s : s + (1 << 24)], minlength=VOCAB_AA)
        if chunk_counts.size != VOCAB_AA:
            raise RuntimeError(f"Training pool holds token ids outside the 20 AAs (max {chunk_counts.size - 1})")
        aa_counts += chunk_counts
    if np.any(aa_counts == 0):
        raise RuntimeError(f"Training pool residue counts must cover exactly the 20 AAs, got {aa_counts.tolist()}")
    unigram_log_q = torch.from_numpy(np.log(aa_counts / float(aa_counts.sum())))
    readout = {
        "mask_rate": float(mask_rate),
        "n_sequences": int(n_eval_seq),
        "n_draws": int(eval_draws),
        "eval_seed": int(seed) + 555,
        "heldout_seed": int(seed) + HELDOUT_RANDOM_SEED_OFFSET,
    }

    per_config_results: dict[str, Any] = {}
    ac_ctx = _eval_autocast_ctx(ctx.device, precision)

    for cid in cfg_ids:
        cfg_tag = f"random_supply_{cid}_{canon_scale}_d{d_rand_realized}_ep{int(epochs)}_s{int(seed)}{data_tag}"
        cfg_cache_json = out_root / f"{cfg_tag}.json"
        if cfg_cache_json.is_file() and Path(f"{cfg_cache_json}.sha256").is_file():
            cached_rec = json.loads(cfg_cache_json.read_text(encoding="utf-8"))
            if (
                cached_rec.get("config_id") == cid
                and int(cached_rec.get("d_rand_tokens", -1)) == d_rand_realized
                and int(cached_rec.get("epochs", -1)) == int(epochs)
                and list(cached_rec.get("trajectory_epoch_grid", [])) == grid
                and _supply_record_problem(cached_rec) is None
                and int(cached_rec["trajectory"][-1]["epoch"]) == int(epochs)
            ):
                per_config_results[cid] = cached_rec
                continue

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        model, arch_spec, arch_meta = build_prospective_config_model(
            cid,
            canon_scale,
            target_p_total=nominal_p,
            max_seq_len=max(32, int(seq_len) + 16),
            device=ctx.device,
        )
        p_counts = count_prospective_parameters(model)

        mbs = max(1, min(int(batch_size), max(1, int(rand_aa_store.n_sequences) // max(1, ctx.world_size))))
        g_acc = max(1, int(grad_accum_steps))
        eff_bs = mbs * g_acc * ctx.world_size
        mean_l = max(1.0, float(d_rand_realized) / float(rand_aa_store.n_sequences))
        est_steps = max(1, int(math.ceil(float(target_realized_toks) / max(1.0, float(eff_bs) * mean_l))))
        peak_lr = (
            float(peak_lr_override)
            if peak_lr_override is not None
            else compute_peak_lr(model.spec.base_lr, eff_bs)
        )
        narrow_muon_factor = (
            math.sqrt(float(model.spec.d_model) / 512.0) if int(model.spec.d_model) < 512 else 1.0
        )

        opt, _ = build_nextgen_optimizer(
            list(model.named_parameters()),
            optimizer_name=optimizer_name,
            peak_lr=peak_lr,
            weight_decay=float(weight_decay),
            engram_weight_decay=arch_spec.engram.weight_decay,
            attnres_weight_decay=0.0,
            device=ctx.device,
            muon_lr=0.02 * narrow_muon_factor,
            muon_lr_scale=None,
            d_model=int(model.spec.d_model),
            k_loop=1,
            core_layer_range=(0, 0),
            scale_muon_by_width_and_loop=True,
        )

        # Exact resume from the per-config checkpoint (saved only at optimizer-step boundaries)
        ckpt_path = out_root / "checkpoints" / f"{cfg_tag}.pt"
        weights_dir = out_root / "trajectory_weights" / cfg_tag
        training = {
            "world_size": int(ctx.world_size),
            "micro_batch_size": int(mbs),
            "grad_accum_steps": int(g_acc),
            "optimizer": str(optimizer_name),
            "lr_schedule": str(lr_schedule),
            "peak_lr": float(peak_lr),
            "weight_decay": float(weight_decay),
            "precision": str(precision),
            "training_mask_rate": float(mask_rate),
        }
        resume_contract = {
            **training,
            "readout": readout,
            "trajectory_epoch_grid": grid,
            "trajectory_fields": list(SUPPLY_TRAJECTORY_FIELDS),
        }
        seen_toks = 0
        g_step = 0
        cur_ep = 1
        ms_start = 0
        trajectory: list[dict[str, Any]] = []
        wall_prev = 0.0
        full_gen_state: torch.Tensor | None = None
        # This rank's sums over the running epoch: [training loss in nats x masked residues, masked residues]
        epoch_objective = torch.zeros(2, dtype=torch.float64, device=ctx.device)
        if ckpt_path.is_file():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if ck.get("cfg_tag") != cfg_tag or ck.get("resume_contract") != resume_contract:
                raise RuntimeError(
                    f"Checkpoint {ckpt_path} cannot be resumed exactly: written for {ck.get('cfg_tag')!r} "
                    f"{ck.get('resume_contract')}, requested {cfg_tag!r} {resume_contract}"
                )
            model.load_state_dict(ck["model_state_dict"], strict=True)
            opt.load_state_dict(ck["optimizer_state_dict"])
            seen_toks = int(ck["seen_toks"])
            g_step = int(ck["g_step"])
            cur_ep = int(ck["next_epoch"])
            ms_start = int(ck["next_microstep"])
            trajectory = [dict(pt) for pt in ck["trajectory"]]
            wall_prev = float(ck["wall_sec"])
            full_gen_state = ck.get("full_gen_state")
            epoch_objective += torch.tensor(ck["epoch_objective_sums"][ctx.rank], dtype=torch.float64, device=ctx.device)

        train_mod: nn.Module = model
        if ctx.is_distributed:
            ddp_kw = (
                {"device_ids": [ctx.local_rank], "output_device": ctx.local_rank}
                if ctx.device.type == "cuda"
                else {}
            )
            train_mod = DDP(model, **ddp_kw)

        acc_cnt = 0
        t0 = time.perf_counter()
        last_ckpt_t = t0
        opt.zero_grad(set_to_none=True)

        def _save_ckpt(
            net: nn.Module,
            optim: torch.optim.Optimizer,
            next_epoch: int,
            next_microstep: int,
            gen_state: torch.Tensor | None,
        ) -> None:
            # Every rank contributes its own row, so each resumes its sums of the running epoch exactly
            sums = np.zeros((ctx.world_size, 2), dtype=np.float64)
            sums[ctx.rank] = epoch_objective.tolist()
            sums = all_reduce_sum_f64(sums.ravel(), device=ctx.device, is_distributed=ctx.is_distributed)
            if ctx.rank == 0:
                atomic_torch_save(
                    ckpt_path,
                    {
                        "cfg_tag": cfg_tag,
                        "resume_contract": resume_contract,
                        "model_state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                        "optimizer_state_dict": optim.state_dict(),
                        "seen_toks": int(seen_toks),
                        "g_step": int(g_step),
                        "next_epoch": int(next_epoch),
                        "next_microstep": int(next_microstep),
                        "trajectory": list(trajectory),
                        "wall_sec": float(wall_prev + (time.perf_counter() - t0)),
                        "full_gen_state": gen_state,
                        "epoch_objective_sums": sums.reshape(ctx.world_size, 2).tolist(),
                    },
                )
            if ctx.is_distributed:
                dist.barrier()

        def _add_epoch_objective(loss_nats: torch.Tensor, loss_mask: torch.Tensor) -> None:
            n_loss = loss_mask.sum().to(dtype=torch.float64)
            epoch_objective.add_(torch.stack((loss_nats.detach().to(dtype=torch.float64) * n_loss, n_loss)))

        def _close_epoch(net: nn.Module, epoch: int) -> None:
            """At a trajectory epoch keep the weights and record the readouts; then reset the epoch's sums."""
            if epoch in grid_set:
                obj = all_reduce_sum_f64(epoch_objective.tolist(), device=ctx.device, is_distributed=ctx.is_distributed)
                if not obj[1] > 0.0:
                    raise RuntimeError(f"Epoch {epoch} of {cid} trained on no masked residue")
                if ctx.rank == 0:
                    atomic_torch_save(
                        weights_dir / f"epoch_{epoch:0{epoch_width}d}.pt",
                        {
                            "cfg_tag": cfg_tag,
                            "epoch": int(epoch),
                            "model_state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                        },
                    )
                readout_kw: dict[str, Any] = {
                    "forward_batch": mbs,
                    "precision": precision,
                    "n_draws": eval_draws,
                    "eval_seed": readout["eval_seed"],
                    "ctx": ctx,
                }
                train_rd = _random_pool_readout(net, eval_aa_slice, **readout_kw)
                held_rd = _random_pool_readout(net, heldout_store, unigram_log_q=unigram_log_q, **readout_kw)
                trajectory.append(
                    {
                        "epoch": int(epoch),
                        "L_train": float(train_rd["L"]),
                        "L_objective_epoch_mean": float(obj[0] / obj[1] / LN2),
                        "L_heldout_raw": float(held_rd["L"]),
                        "L_heldout_cal": float(held_rd["L_cal"]),
                        "T_heldout": float(held_rd["T"]),
                        "H_unigram": float(held_rd["H_unigram"]),
                    }
                )
            epoch_objective.zero_()

        # Fast pre-collated full-pool path for single-rank compact calibration pools
        full_pool_single_step = (
            (not ctx.is_distributed)
            and g_acc == 1
            and mbs >= int(rand_aa_store.n_sequences)
            and (target_realized_toks % d_rand_realized == 0)
        )
        if full_pool_single_step:
            all_pool_idx = np.arange(rand_aa_store.n_sequences, dtype=np.int64)
            gen_full = torch.Generator(device=ctx.device)
            gen_full.manual_seed(int(seed) + 7919)
            if full_gen_state is not None:
                gen_full.set_state(full_gen_state)
            f_bt, f_bll = rand_aa_store.collate_indices(all_pool_idx, device=ctx.device, pad_to_multiple=8)
            n_full_epochs = target_realized_toks // d_rand_realized
            v_warm = max(1, int(round(0.04 * float(n_full_epochs))))
            for ep_i in range(cur_ep, n_full_epochs + 1):
                # Global RNG (Engram dropout) is a pure function of the step so resume is exact
                torch.manual_seed(int(seed) + DROPOUT_SEED_OFFSET + 7919 * ep_i)
                pa = prepare_mlm15_batch(
                    f_bt,
                    f_bll,
                    mask_fraction=mask_rate,
                    objective="mlm_15",
                    generator=gen_full,
                )
                with ac_ctx:
                    lg = train_mod(pa.input_ids, pa.attention_mask, right_padded=True)
                loss_s = compute_objective_loss(lg, pa)
                _add_epoch_objective(loss_s, pa.loss_mask)
                loss_s.backward()
                seen_toks += d_rand_realized
                g_step += 1
                lr_now = compute_lr(
                    ep_i,
                    total_steps=max(20, n_full_epochs),
                    peak_lr=peak_lr,
                    warmup_steps=v_warm,
                    schedule=lr_schedule,
                )
                set_optimizer_lr(opt, lr_now, peak_lr=peak_lr)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                cur_ep = ep_i + 1
                _close_epoch(model, ep_i)
                if (time.perf_counter() - last_ckpt_t) >= float(checkpoint_interval_sec):
                    _save_ckpt(model, opt, cur_ep, 0, gen_full.get_state())
                    last_ckpt_t = time.perf_counter()

        while cur_ep <= int(epochs):
            ep_steps = _build_epoch_length_sorted_microbatches(
                rand_aa_store.lengths,
                micro_batch_size=mbs,
                world_size=ctx.world_size,
                seed=int(seed),
                epoch_1based=cur_ep,
            )
            for ms_i, r_slices in enumerate(ep_steps):
                if ms_i < ms_start:
                    continue
                if seen_toks >= target_realized_toks:
                    break
                full_aa = int(sum(int(rand_aa_store.lengths[s].sum()) for s in r_slices if s.size > 0))
                rem = target_realized_toks - seen_toks
                if full_aa > rem:
                    eff_sl, _ = _trim_rank_indices_to_exact_aa_quota(r_slices, rand_aa_store.lengths, rem)
                    step_tok = rem
                else:
                    eff_sl = r_slices
                    step_tok = full_aa

                my_idx = eff_sl[ctx.rank]
                act_r = sum(1 for s in eff_sl if s.size > 0)
                gen = torch.Generator(device=ctx.device)
                gen.manual_seed(int(seed) + 7919 * cur_ep + 37 * ms_i + ctx.rank)
                torch.manual_seed(int(seed) + DROPOUT_SEED_OFFSET + 7919 * cur_ep + 37 * ms_i + ctx.rank)

                if my_idx.size == 0:
                    d_i = np.asarray([0], dtype=np.int64)
                    dt, dll = rand_aa_store.collate_indices(d_i, device=ctx.device, pad_to_multiple=8)
                    dv = torch.arange(dt.shape[1], device=ctx.device).unsqueeze(0) < dll.unsqueeze(1)
                    with ac_ctx:
                        dlg = train_mod(dt, dv, right_padded=True)
                    loss_s = dlg.float().sum() * 0.0
                else:
                    r_scale = float(ctx.world_size) / float(max(1, act_r))
                    bt, bll = rand_aa_store.collate_indices(my_idx, device=ctx.device, pad_to_multiple=8)
                    pa = prepare_mlm15_batch(
                        bt,
                        bll,
                        mask_fraction=mask_rate,
                        objective="mlm_15",
                        generator=gen,
                    )
                    with ac_ctx:
                        lg = train_mod(pa.input_ids, pa.attention_mask, right_padded=True)
                    rl = compute_objective_loss(lg, pa)
                    _add_epoch_objective(rl, pa.loss_mask)
                    loss_s = (rl * r_scale) / float(g_acc)

                loss_s.backward()
                seen_toks += int(step_tok)
                acc_cnt += 1

                if acc_cnt >= g_acc or seen_toks >= target_realized_toks:
                    g_step += 1
                    v_tot = max(20, est_steps, g_step)
                    v_warm = max(1, int(round(0.03 * float(v_tot))))
                    prog = min(1.0, float(seen_toks) / float(max(1, target_realized_toks)))
                    v_step = max(1, int(round(prog * float(v_tot))))
                    lr_now = compute_lr(
                        v_step,
                        total_steps=v_tot,
                        peak_lr=peak_lr,
                        warmup_steps=v_warm,
                        schedule=lr_schedule,
                    )
                    set_optimizer_lr(opt, lr_now, peak_lr=peak_lr)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    acc_cnt = 0
                    due = (time.perf_counter() - last_ckpt_t) >= float(checkpoint_interval_sec)
                    if _broadcast_rank0_flag(due, ctx):
                        _save_ckpt(model, opt, cur_ep, ms_i + 1, None)
                        last_ckpt_t = time.perf_counter()
            ms_start = 0
            _close_epoch(model, cur_ep)
            cur_ep += 1

        if not trajectory or int(trajectory[-1]["epoch"]) != int(epochs):
            raise RuntimeError(f"Random-supply trajectory for {cid} did not reach the final epoch {epochs}")
        rec = {
            "config_id": cid,
            "scale_id": canon_scale,
            "target_p_total": int(nominal_p),
            "d_rand_tokens": d_rand_realized,
            "heldout_reference_tokens": int(heldout_store.total_tokens),
            "seq_len": int(seq_len),
            "seed": int(seed),
            "epochs": int(epochs),
            "realized_tokens_seen": int(seen_toks),
            "H_0": float(LOG2_20),
            "memorization_reference": SUPPLY_REFERENCE_PROTOCOL,
            "training": training,
            "readout": readout,
            "trajectory_epoch_grid": grid,
            "trajectory": trajectory,
            "trajectory_weights_dir": weights_dir.relative_to(out_root).as_posix(),
            "parameter_counts": p_counts,
            "architecture_meta": arch_meta,
            "wall_sec": round(float(wall_prev + (time.perf_counter() - t0)), 4),
        }
        rec["provisional_supply"] = supply_constants_from_trajectories({cid: rec})
        per_config_results[cid] = rec
        if ctx.rank == 0:
            write_json_with_sha256(cfg_cache_json, per_config_results[cid])
            ckpt_path.unlink(missing_ok=True)
        if ctx.is_distributed:
            dist.barrier()
        del model, train_mod, opt

    summary: dict[str, Any] = {
        "schema": RANDOM_SUPPLY_CALIBRATION_SCHEMA,
        "calibrated_at_utc": _now_utc(),
        "natural_data_used": False,
        "memorization_reference": SUPPLY_REFERENCE_PROTOCOL,
        "calibration_scale_id": canon_scale,
        "target_p_total": int(nominal_p),
        "d_rand_master_tokens": int(d_rand_master_tokens),
        "d_rand_realized_tokens": int(d_rand_realized),
        "epochs": int(epochs),
        "trajectory_epoch_grid": grid,
        "realized_tokens_per_config": int(target_realized_toks),
        "configs": per_config_results,
        "supply": supply_constants_from_trajectories(per_config_results),
    }

    if ctx.rank == 0:
        write_json_with_sha256(out_root / "random_supply_calibration.json", summary)
    if ctx.is_distributed:
        dist.barrier()
    return summary




# --------------------------------------------------------------------------- #
# 6. Model-Free Threshold Capacity, Competing Predictions, Freeze & Blind Evaluation
# --------------------------------------------------------------------------- #

DEMAND_DECISION_RULE_TEXT: str = (
    "Primary statistic: observable reuse = delta_h_shared_cal + delta_h_family at theta = 0.90. After "
    "unblinding, P_theta_obs(M) is computed for all five M with the frozen model-free definition (tier "
    "means over seeds, equal-weight isotonic non-decreasing regression over the frozen analysis tiers, "
    "y_top(M) = isotonic value at the largest analysis tier, first crossing of theta * y_top(M) linearly "
    "interpolated in ln P, unresolved when at or below the smallest tier). s = OLS slope of ln P_theta_obs "
    "on ln M over all five M; CI(s) = 2.5 and 97.5 percentiles of its seed bootstrap (frozen B and RNG "
    "seed; draws with any unresolved P_theta are discarded; CI(s) is usable only if at least 95% of draws "
    "are valid). For each model m, e_m = mean over the blind M of |ln(P_hat_m / P_theta_obs)| using the "
    "frozen point predictions. supported: CI(s) lower bound > 0 AND min(e_infosd_prior, "
    "e_infosd_fixed_alpha) < e_fixed_d_constant AND that InfoSD error <= ln 1.5. refuted_at_fixed_D: "
    "e_fixed_d_constant is the smallest error, i.e. e_fixed_d_constant <= e_m for every other decisive model "
    "(infosd_prior, infosd_fixed_alpha, power_law_m, log_linear_m) AND CI(s) upper bound < half_implied_slope, "
    "half the slope of ln K_reuse on ln M implied by the published prior between the smallest and largest "
    "design M (both numbers stored in this file). Otherwise inconclusive, including any "
    "unresolved primary P_theta_obs or an unusable CI(s). infosd_free is exactly determined on three "
    "calibration M and is reported only. Secondary (reported, not decisive): the same statistics for "
    "family and shared and for the other theta, 95% prediction-interval coverage, and the collapse RMSD "
    "ratio of normalized curves with P rescaled by K_reuse(M) versus unrescaled."
)


def _theta_key(theta: float) -> str:
    return f"{float(theta):.2f}"


def isotonic_non_decreasing(values: Sequence[float]) -> np.ndarray:
    """Equal-weight pool-adjacent-violators fit: the closest non-decreasing sequence in least squares."""
    sums: list[float] = []
    counts: list[int] = []
    for v in values:
        sums.append(float(v))
        counts.append(1)
        while len(sums) > 1 and sums[-2] * counts[-1] > sums[-1] * counts[-2]:
            s_last, c_last = sums.pop(), counts.pop()
            sums[-1] += s_last
            counts[-1] += c_last
    return np.repeat(np.asarray(sums, dtype=np.float64) / np.asarray(counts, dtype=np.float64), counts)


def _crossing_from_isotonic(p_tiers: np.ndarray, iso: np.ndarray, theta: float) -> dict[str, Any]:
    y_top = float(iso[-1])
    if not y_top > 0.0:
        return {"status": "unresolved", "reason": "nonpositive_y_top", "y_top": y_top, "P_theta": None}
    target = float(theta) * y_top
    idx = int(np.argmax(iso >= target))
    if idx == 0:
        return {
            "status": "unresolved",
            "reason": "crossing_at_or_below_smallest_tier",
            "y_top": y_top,
            "P_theta": None,
        }
    lo, hi = float(iso[idx - 1]), float(iso[idx])
    frac = (target - lo) / (hi - lo)
    log_p = math.log(p_tiers[idx - 1]) + frac * (math.log(p_tiers[idx]) - math.log(p_tiers[idx - 1]))
    return {"status": "resolved", "reason": None, "y_top": y_top, "P_theta": float(math.exp(log_p))}


def threshold_capacity(p_tiers: Sequence[float], tier_means: Sequence[float], theta: float) -> dict[str, Any]:
    """Model-free threshold capacity `P_theta` on one capacity curve.

    `tier_means` (one value per tier, ordered by strictly increasing `p_tiers`) are fitted by equal-weight
    isotonic non-decreasing regression; `y_top` is the isotonic value at the largest tier; `P_theta` is the
    first crossing of `theta * y_top`, linearly interpolated in `ln P` between adjacent tiers. The result is
    `unresolved` (never extrapolated) when the crossing is at or below the smallest tier or `y_top <= 0`.
    """
    p = np.asarray(p_tiers, dtype=np.float64)
    if p.size < 2 or np.any(np.diff(p) <= 0.0) or np.any(p <= 0.0):
        raise ValueError(f"Capacity tiers must be >= 2 strictly increasing positive values, got {p.tolist()}")
    return _crossing_from_isotonic(p, isotonic_non_decreasing(tier_means), theta)


def _cell_observable(cell: Mapping[str, Any], observable: str) -> np.ndarray:
    return np.sum([np.asarray(cell[k], dtype=np.float64) for k in DEMAND_OBSERVABLES[observable]], axis=0)


def _cells_from_receipts(receipts: Sequence[Mapping[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Group run receipts into per-(M, capacity tier) cells carrying per-seed observable components."""
    grouped: dict[tuple[int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for rec in receipts:
        grouped[(int(rec["m_superfamilies"]), str(rec["scale_id"]))].append(rec)
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for (m_val, sc_id), recs in grouped.items():
        recs_sorted = sorted(recs, key=lambda r: int(r["seed"]))
        seeds = [int(r["seed"]) for r in recs_sorted]
        if len(set(seeds)) != len(seeds):
            raise RuntimeError(f"Duplicate seeds in cell M={m_val} tier={sc_id}: {seeds}")
        p_set = {int(r["parameter_counts"]["n_params_total"]) for r in recs_sorted}
        if len(p_set) != 1:
            raise RuntimeError(f"Inconsistent P_total within cell M={m_val} tier={sc_id}: {sorted(p_set)}")
        out[m_val].append(
            {
                "scale_id": sc_id,
                "P_total": float(p_set.pop()),
                "seeds": seeds,
                "run_ids": [str(r["run_id"]) for r in recs_sorted],
                "delta_h_shared_cal": [float(r["delta_h_shared_cal"]) for r in recs_sorted],
                "delta_h_family": [float(r["delta_h_family"]) for r in recs_sorted],
            }
        )
    for cells in out.values():
        cells.sort(key=lambda c: float(c["P_total"]))
    return dict(out)


def _restrict_to_tiers(cells: Sequence[Mapping[str, Any]], tiers: Sequence[str], label: str) -> list[dict[str, Any]]:
    by_tier = {str(c["scale_id"]): dict(c) for c in cells}
    missing = [t for t in tiers if t not in by_tier]
    if missing:
        raise RuntimeError(f"{label} lacks analysis tiers {missing}")
    out = [by_tier[t] for t in tiers]
    if any(float(a["P_total"]) >= float(b["P_total"]) for a, b in zip(out, out[1:])):
        raise RuntimeError(f"{label}: analysis tiers {list(tiers)} are not ordered by increasing P_total")
    return out


def _common_analysis_tiers(cells_by_m: Mapping[int, Sequence[Mapping[str, Any]]]) -> list[str]:
    """Capacity tiers present for every M, ordered by `P_total` (statistics use only these tiers)."""
    common = set.intersection(*[{str(c["scale_id"]) for c in cells} for cells in cells_by_m.values()])
    first = cells_by_m[min(cells_by_m)]
    tiers = [str(c["scale_id"]) for c in first if str(c["scale_id"]) in common]
    if len(tiers) < 2:
        raise RuntimeError(f"Need >= 2 capacity tiers common to all M, got {tiers}")
    return tiers


def _threshold_profile(cells: Sequence[Mapping[str, Any]], observable: str) -> dict[str, Any]:
    p = np.asarray([float(c["P_total"]) for c in cells], dtype=np.float64)
    means = [float(np.mean(_cell_observable(c, observable))) for c in cells]
    iso = isotonic_non_decreasing(means)
    return {
        "scale_ids": [str(c["scale_id"]) for c in cells],
        "P_total": p.tolist(),
        "tier_means": means,
        "isotonic": iso.tolist(),
        "y_top": float(iso[-1]),
        "P_theta": {_theta_key(t): threshold_capacity(p, means, t) for t in THRESHOLD_GRID},
    }


def _pooled_seed_sd(cells_by_m: Mapping[int, Sequence[Mapping[str, Any]]], observable: str) -> float:
    num = 0.0
    den = 0
    for cells in cells_by_m.values():
        for c in cells:
            v = _cell_observable(c, observable)
            if v.size >= 2:
                num += float(np.sum((v - v.mean()) ** 2))
                den += int(v.size) - 1
    if den <= 0:
        raise RuntimeError("No multi-seed tier: cannot form the pooled within-tier seed sd for the bootstrap")
    return math.sqrt(num / float(den))


def bootstrap_threshold_capacities(
    cells_by_m: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> dict[tuple[str, float], np.ndarray]:
    """Seed bootstrap of `P_theta(M)` for every observable and theta.

    Multi-seed tiers resample seeds with replacement (jointly for all observables); single-seed tiers add
    Gaussian noise with the pooled within-tier seed sd of that observable. Returns arrays
    `[n_draws, n_M]` in sorted-M order, with `nan` for unresolved draws.
    """
    m_list = sorted(cells_by_m)
    sds = {y: _pooled_seed_sd(cells_by_m, y) for y in DEMAND_OBSERVABLES}
    vals = {m: [{y: _cell_observable(c, y) for y in DEMAND_OBSERVABLES} for c in cells_by_m[m]] for m in m_list}
    p_tiers = {m: np.asarray([float(c["P_total"]) for c in cells_by_m[m]], dtype=np.float64) for m in m_list}
    out = {(y, t): np.full((int(n_draws), len(m_list)), np.nan) for y in DEMAND_OBSERVABLES for t in THRESHOLD_GRID}
    for b in range(int(n_draws)):
        for j, m_val in enumerate(m_list):
            means: dict[str, list[float]] = {y: [] for y in DEMAND_OBSERVABLES}
            for cell_vals in vals[m_val]:
                n_seed = int(cell_vals[PRIMARY_OBSERVABLE].size)
                if n_seed >= 2:
                    idx = rng.integers(0, n_seed, size=n_seed)
                    for y in DEMAND_OBSERVABLES:
                        means[y].append(float(cell_vals[y][idx].mean()))
                else:
                    for y in DEMAND_OBSERVABLES:
                        means[y].append(float(cell_vals[y][0]) + float(rng.normal(0.0, sds[y])))
            for y in DEMAND_OBSERVABLES:
                iso = isotonic_non_decreasing(means[y])
                for t in THRESHOLD_GRID:
                    res = _crossing_from_isotonic(p_tiers[m_val], iso, t)
                    if res["status"] == "resolved":
                        out[(y, t)][b, j] = float(res["P_theta"])
    return out


def _code_relative_path(path: Path) -> str:
    """Repository-relative provenance path when `path` lies in this checkout, else the resolved path."""
    try:
        return path.resolve().relative_to(CODE_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def load_published_demand_prior(sizing_receipt_json: Path | str | None = None) -> dict[str, Any]:
    """Load the sealed pure-sequence flagship demand parameters `(K_shared, A, alpha)` verbatim.

    Reads `superfamily_demand_extrapolation` through the `core.notation` legacy-key reader (`K_univ_bits`
    -> `K_shared_bits`); `K_spec_full_bits` and `K_useful_full_bits` have no canonical mapping there and
    are read under their sealed names. `A = K_family(M_full) / M_full^alpha`.
    """
    path = (
        Path(sizing_receipt_json).resolve()
        if sizing_receipt_json is not None
        else (CODE_ROOT / PUBLISHED_SIZING_REL_PATH)
    )
    digest = _require_sha256_sidecar(path)
    block = load_infosd_json(path, include_legacy_aliases=False)["superfamily_demand_extrapolation"]
    k_shared = float(block["K_shared_bits"])
    alpha = float(block["alpha_hat"])
    m_full = int(block["M_full"])
    k_family_full = float(block["K_spec_full_bits"])
    k_reuse_full = float(block["K_useful_full_bits"])
    if not math.isclose(k_shared + k_family_full, k_reuse_full, rel_tol=1.0e-9):
        raise RuntimeError(f"{path}: K_shared + K_family(M_full) != K_reuse(M_full)")
    return {
        "K_shared_bits": k_shared,
        "A_bits": k_family_full / (float(m_full) ** alpha),
        "alpha": alpha,
        "M_full": m_full,
        "K_reuse_at_M_full_bits": k_reuse_full,
        "source_path": _code_relative_path(path),
        "source_sha256": digest,
    }


def _prior_log_k_reuse(prior: Mapping[str, Any], m_values: Sequence[float] | np.ndarray) -> np.ndarray:
    m_arr = np.asarray(m_values, dtype=np.float64)
    return np.log(float(prior["K_shared_bits"]) + float(prior["A_bits"]) * m_arr ** float(prior["alpha"]))


def _best_shape_rows(log_p: np.ndarray, log_shapes: np.ndarray, chunk: int = 64) -> np.ndarray:
    """Per row of `log_p [B, n]`, index of the candidate `log_shapes [G, n]` minimizing log-space SSE
    with a free log scale."""
    best = np.empty(log_p.shape[0], dtype=np.int64)
    for s in range(0, log_p.shape[0], chunk):
        r = log_p[s : s + chunk, None, :] - log_shapes[None, :, :]
        sse = np.sum((r - r.mean(axis=-1, keepdims=True)) ** 2, axis=-1)
        best[s : s + chunk] = np.argmin(sse, axis=1)
    return best


def _fit_shape_family(
    log_p: np.ndarray,
    log_shape_fn: Any,
    grids: Sequence[np.ndarray],
    bounds: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit `ln P = ln S + log_shape(theta)` over a bounded parameter box by grid search + two local
    refinements; `S` is closed-form. Returns `(params [B, k], ln_S [B])`."""
    mesh = np.stack([g.ravel() for g in np.meshgrid(*grids, indexing="ij")], axis=-1)
    params = mesh[_best_shape_rows(log_p, log_shape_fn(mesh))]
    steps = [((hi - lo) / max(1, len(g) - 1)) if len(g) > 1 else 0.0 for g, (lo, hi) in zip(grids, bounds)]
    for shrink in (1.0, 1.0 / 40.0):
        for i in range(log_p.shape[0]):
            loc = [
                np.unique(np.clip(np.linspace(c - st * shrink, c + st * shrink, 41), lo, hi)) if st > 0 else np.array([c])
                for c, st, (lo, hi) in zip(params[i], steps, bounds)
            ]
            loc_mesh = np.stack([g.ravel() for g in np.meshgrid(*loc, indexing="ij")], axis=-1)
            params[i] = loc_mesh[_best_shape_rows(log_p[i : i + 1], log_shape_fn(loc_mesh))[0]]
    ln_s = np.mean(log_p - log_shape_fn(params), axis=-1) if params.shape[0] else np.zeros(0)
    return params, ln_s


def fit_demand_models(
    m_cal: Sequence[int],
    log_p: np.ndarray,
    *,
    prior: Mapping[str, Any],
    m_design: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """Fit every competing `P_theta(M)` model in log space to each row of `log_p [B, n_cal]`.

    Returns per model `params` (arrays `[B]`), `bound_hit` (bool `[B]`), `n_params`, and
    `log_predict(m) -> [B, len(m)]`. `m_design` (calibration + blind M) bounds the log-linear slope so its
    predictions stay positive at every design M.
    """
    lp = np.atleast_2d(np.asarray(log_p, dtype=np.float64))
    m_arr = np.asarray(m_cal, dtype=np.float64)
    x = np.log(m_arr)
    ln_m_ref = float(x.mean())
    u = x - ln_m_ref
    n_rows = lp.shape[0]
    fits: dict[str, dict[str, Any]] = {}

    lk_cal = _prior_log_k_reuse(prior, m_arr)
    ln_kappa = np.mean(lp - lk_cal[None, :], axis=1)
    fits["infosd_prior"] = {
        "n_params": 1,
        "params": {"kappa": np.exp(ln_kappa)},
        "bound_hit": np.zeros(n_rows, dtype=bool),
        "log_predict": lambda m, lk=ln_kappa: lk[:, None] + _prior_log_k_reuse(prior, m)[None, :],
    }

    alpha = float(prior["alpha"])

    def _mix_shape(params: np.ndarray) -> np.ndarray:
        w, beta = params[:, :1], params[:, 1:2]
        return np.log(w + (1.0 - w) * np.exp(beta * u[None, :]))

    def _mix_fit(params: np.ndarray, ln_s: np.ndarray, n_params: int, b_lo: float, b_hi: float, free: bool) -> dict[str, Any]:
        w, beta = params[:, 0], params[:, 1]
        scale = np.exp(ln_s)
        bound = (w <= 0.0) | (w >= 1.0)
        if free:
            bound = bound | (beta <= b_lo) | (beta >= b_hi)

        def _pred(m: Any, w: np.ndarray = w, beta: np.ndarray = beta, ln_s: np.ndarray = ln_s) -> np.ndarray:
            um = np.log(np.asarray(m, dtype=np.float64)) - ln_m_ref
            return ln_s[:, None] + np.log(w[:, None] + (1.0 - w[:, None]) * np.exp(beta[:, None] * um[None, :]))

        return {
            "n_params": n_params,
            "params": {
                "p_0": scale * w,
                "a": scale * (1.0 - w) * np.exp(-beta * ln_m_ref),
                "exponent": beta,
            },
            "bound_hit": bound,
            "log_predict": _pred,
        }

    w_grid = np.linspace(0.0, 1.0, 201)
    fa_params, fa_ln_s = _fit_shape_family(lp, _mix_shape, [w_grid, np.array([alpha])], [(0.0, 1.0), (alpha, alpha)])
    fits["infosd_fixed_alpha"] = _mix_fit(fa_params, fa_ln_s, 2, alpha, alpha, free=False)

    b_lo, b_hi = FREE_EXPONENT_BOUNDS
    fr_params, fr_ln_s = _fit_shape_family(
        lp, _mix_shape, [np.linspace(0.0, 1.0, 101), np.linspace(b_lo, b_hi, 101)], [(0.0, 1.0), (b_lo, b_hi)]
    )
    fits["infosd_free"] = _mix_fit(fr_params, fr_ln_s, 3, b_lo, b_hi, free=True)

    ln_const = np.mean(lp, axis=1)
    fits["fixed_d_constant"] = {
        "n_params": 1,
        "params": {"P_constant": np.exp(ln_const)},
        "bound_hit": np.zeros(n_rows, dtype=bool),
        "log_predict": lambda m, lc=ln_const: np.repeat(lc[:, None], np.asarray(m).size, axis=1),
    }

    beta_pl = ((lp - lp.mean(axis=1, keepdims=True)) @ u) / float(u @ u)
    ln_a_pl = lp.mean(axis=1) - beta_pl * x.mean()
    fits["power_law_m"] = {
        "n_params": 2,
        "params": {"a": np.exp(ln_a_pl), "exponent": beta_pl},
        "bound_hit": np.zeros(n_rows, dtype=bool),
        "log_predict": lambda m, la=ln_a_pl, bp=beta_pl: la[:, None]
        + bp[:, None] * np.log(np.asarray(m, dtype=np.float64))[None, :],
    }

    u_design = np.log(np.asarray(m_design, dtype=np.float64)) - ln_m_ref
    r_lo = -0.999 / float(u_design.max()) if float(u_design.max()) > 0.0 else -10.0
    r_hi = 0.999 / float(-u_design.min()) if float(u_design.min()) < 0.0 else 10.0
    ll_params, ll_ln_s = _fit_shape_family(
        lp,
        lambda prm: np.log(1.0 + prm[:, :1] * u[None, :]),
        [np.linspace(r_lo, r_hi, 2001)],
        [(r_lo, r_hi)],
    )
    r_ll = ll_params[:, 0]
    s_ll = np.exp(ll_ln_s)

    def _ll_pred(m: Any, r: np.ndarray = r_ll, ln_s: np.ndarray = ll_ln_s) -> np.ndarray:
        um = np.log(np.asarray(m, dtype=np.float64)) - ln_m_ref
        return ln_s[:, None] + np.log(1.0 + r[:, None] * um[None, :])

    fits["log_linear_m"] = {
        "n_params": 2,
        "params": {"a": s_ll * (1.0 - r_ll * ln_m_ref), "b": s_ll * r_ll},
        "bound_hit": (r_ll <= r_lo) | (r_ll >= r_hi),
        "log_predict": _ll_pred,
    }
    return fits


CENSORED_SHIFT_INTERVAL_NOTE: str = (
    "Bootstrap draws whose best shift pins at an end of the admissible range are kept, at that end, and the "
    "percentiles are order statistics of the kept draws, so an end of the interval is `null` (open) when more "
    "than 2.5% of draws pin there. Dropping pinned draws would pull both percentiles inward and could exclude a "
    "reference value the draws do not exclude. `pinned_fraction` is the share at each end and belongs with the "
    "interval: when a reference value lies beyond an end of `admissible_shift_range` the interval cannot cover "
    "it whatever the data say, so `interval_covers` is `null` there and the pinned fraction at that end is what "
    "bears on the comparison. Only draws with no admissible shift at all are unresolved and dropped."
)


def _censored_shift_interval(draws: np.ndarray | None) -> dict[str, Any]:
    """`CENSORED_SHIFT_INTERVAL_NOTE`: the 95% interval of shift draws, with pinned draws kept at their end.

    An open end is `None` rather than an infinity, so the receipt stays valid JSON; `_interval_covers` and
    `_fmt_interval` read `None` as unbounded on that side.
    """
    if draws is None:
        return {"interval95": None, "n_draws": None, "n_unresolved_draws": None, "pinned_fraction": None}
    unresolved = np.isnan(draws)
    kept = draws[~unresolved]
    bounds = (
        [float(np.quantile(kept, q, method=m)) for q, m in ((0.025, "lower"), (0.975, "higher"))]
        if kept.size
        else None
    )
    # Open at both ends is not an interval: every draw pinned, so the draws have located nothing.
    if bounds is not None and not any(np.isfinite(b) for b in bounds):
        bounds = None
    return {
        "interval95": [None if not np.isfinite(b) else b for b in bounds] if bounds is not None else None,
        "n_draws": int(draws.size),
        "n_unresolved_draws": int(unresolved.sum()),
        "pinned_fraction": {
            "low": float(np.mean(draws == -np.inf)),
            "high": float(np.mean(draws == np.inf)),
        },
        "note": CENSORED_SHIFT_INTERVAL_NOTE,
    }


def _interval_covers(interval: Sequence[float | None] | None, reference: float | None) -> bool | None:
    """Whether a possibly open-ended interval covers a reference value; `None` when either is absent."""
    if interval is None or reference is None:
        return None
    lo, hi = interval
    return bool((lo is None or lo <= reference) and (hi is None or reference <= hi))


def _beyond_admissible_end(admissible: Sequence[float] | None, reference: float | None) -> str | None:
    """Which end of the admissible shifts a reference value lies beyond, if any.

    A value outside that range is one the estimator cannot return, so an interval that misses it is no
    evidence about it; the pinned fraction at that end is.
    """
    if admissible is None or reference is None:
        return None
    if reference < admissible[0]:
        return "low"
    return "high" if reference > admissible[1] else None


def _pi95(draws: np.ndarray) -> list[float] | None:
    if draws.shape[0] == 0:
        return None
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return [float(lo), float(hi)]


def _demand_statistic_predictions(
    m_cal: Sequence[int],
    p_point: Sequence[float],
    boot: np.ndarray,
    *,
    blind_m: Sequence[int],
    prior: Mapping[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Point fits, calibration residuals, and 95% bootstrap prediction intervals of every model.

    Prediction-interval draws combine the refit on each valid bootstrap draw of calibration `P_theta`
    with an observation-noise term resampled from the pooled calibration bootstrap log-deviations
    `ln P_theta^b(M) - ln P_theta(M)`.
    """
    m_design = [*m_cal, *blind_m]
    log_point = np.log(np.asarray(p_point, dtype=np.float64))[None, :]
    valid = np.all(np.isfinite(boot), axis=1)
    log_boot = np.log(boot[valid])
    eps_pool = (log_boot - log_point).ravel()
    point = fit_demand_models(m_cal, log_point, prior=prior, m_design=m_design)
    boot_fits = fit_demand_models(m_cal, log_boot, prior=prior, m_design=m_design) if log_boot.shape[0] else None
    models: dict[str, Any] = {}
    for mid in DEMAND_MODEL_IDS:
        pf = point[mid]
        pred = np.exp(pf["log_predict"](blind_m))[0]
        resid = (log_point - pf["log_predict"](m_cal))[0]
        pis: dict[str, list[float] | None] = {str(m): None for m in blind_m}
        boot_bound_frac = None
        if boot_fits is not None:
            bp = boot_fits[mid]["log_predict"](blind_m)
            draws = np.exp(bp + rng.choice(eps_pool, size=bp.shape))
            pis = {str(m): _pi95(draws[:, k]) for k, m in enumerate(blind_m)}
            boot_bound_frac = float(np.mean(boot_fits[mid]["bound_hit"]))
        models[mid] = {
            "n_params": int(pf["n_params"]),
            "exactly_determined": bool(int(pf["n_params"]) == len(m_cal)),
            "decisive": mid in DECISIVE_DEMAND_MODEL_IDS,
            "params": {k: float(v[0]) for k, v in pf["params"].items()},
            "bound_hit": bool(pf["bound_hit"][0]),
            "bootstrap_bound_hit_fraction": boot_bound_frac,
            "calibration_log_residuals": {str(m): float(r) for m, r in zip(m_cal, resid)},
            "predicted_P_theta": {str(m): float(p) for m, p in zip(blind_m, pred)},
            "predicted_P_theta_pi95": pis,
        }
    return {
        "valid_bootstrap_draws": int(valid.sum()),
        "valid_bootstrap_fraction": float(valid.mean()) if valid.size else 0.0,
        "models": models,
    }


def _normalized_curve_rmsd(
    curves: Mapping[Any, tuple[Sequence[float], Sequence[float]]],
    log10_shift: Mapping[Any, float] | None = None,
) -> float | None:
    """Inter-curve RMSD of `y / y_top` curves on the common log10-x overlap (`x = P / shift`)."""
    prepared: list[tuple[np.ndarray, np.ndarray]] = []
    for key, (p_vals, means) in curves.items():
        y_top = float(isotonic_non_decreasing(means)[-1])
        if not y_top > 0.0:
            return None
        lx = np.log10(np.asarray(p_vals, dtype=np.float64)) - (float(log10_shift[key]) if log10_shift else 0.0)
        prepared.append((lx, np.asarray(means, dtype=np.float64) / y_top))
    return float(_pairwise_inter_curve_dispersion(prepared)["inter_curve_rmsd"])


def _demand_collapse(
    cells_by_m: Mapping[int, Sequence[Mapping[str, Any]]],
    prior: Mapping[str, Any],
) -> dict[str, Any]:
    m_list = sorted(cells_by_m)
    shift = dict(zip(m_list, (_prior_log_k_reuse(prior, m_list) / math.log(10.0)).tolist()))
    out: dict[str, Any] = {}
    for y in DEMAND_OBSERVABLES:
        curves = {
            m: ([float(c["P_total"]) for c in cells_by_m[m]], [float(np.mean(_cell_observable(c, y))) for c in cells_by_m[m]])
            for m in m_list
        }
        raw = _normalized_curve_rmsd(curves)
        rescaled = _normalized_curve_rmsd(curves, shift)
        out[y] = {
            "rmsd_unrescaled": raw,
            "rmsd_rescaled_by_K_reuse": rescaled,
            "rmsd_ratio_rescaled_over_unrescaled": (
                rescaled / raw if raw is not None and rescaled is not None and raw > 0.0 else None
            ),
        }
    return out


def _ols_slope_rows(x: np.ndarray, y_rows: np.ndarray) -> np.ndarray:
    xc = x - x.mean()
    return ((y_rows - y_rows.mean(axis=1, keepdims=True)) @ xc) / float(xc @ xc)


def classify_demand_verdict(
    errors: Mapping[str, float | None],
    slope_ci: Sequence[float] | None,
    valid_fraction: float,
    *,
    slope_ceiling: float,
) -> dict[str, Any]:
    """Apply the pre-registered Exp-1 decision rule (`DEMAND_DECISION_RULE_TEXT`).

    `slope_ceiling` is the frozen file's `decision_rule.half_implied_slope`.
    """
    ci_ok = slope_ci is not None and float(valid_fraction) >= MIN_VALID_BOOTSTRAP_FRACTION
    dec = {m: errors.get(m) for m in DECISIVE_DEMAND_MODEL_IDS}
    complete = all(v is not None for v in dec.values())
    infosd_err = min(float(dec["infosd_prior"]), float(dec["infosd_fixed_alpha"])) if complete else None
    e_const = dec["fixed_d_constant"]
    cond = {
        "slope_ci_usable": bool(ci_ok),
        "slope_ci_lower_gt_0": bool(ci_ok and float(slope_ci[0]) > 0.0),
        "slope_ci_upper_lt_ceiling": bool(ci_ok and float(slope_ci[1]) < float(slope_ceiling)),
        "infosd_beats_constant": bool(complete and infosd_err < float(e_const)),
        "infosd_within_ln1p5": bool(complete and infosd_err <= DECISION_LOG_ERROR_TOLERANCE),
        "constant_smallest_error": bool(
            complete and all(float(e_const) <= float(v) for k, v in dec.items() if k != "fixed_d_constant")
        ),
    }
    if cond["slope_ci_lower_gt_0"] and cond["infosd_beats_constant"] and cond["infosd_within_ln1p5"]:
        verdict = "supported"
    elif cond["constant_smallest_error"] and cond["slope_ci_upper_lt_ceiling"]:
        verdict = "refuted_at_fixed_D"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "infosd_error": infosd_err, "conditions": cond}


def _demand_blind_run_id(m_val: int, scale_id: str, seed: int) -> str:
    return slugify_token(f"demand_blind_m{int(m_val)}_{scale_id}_seed{int(seed)}")


def _supply_collapse_run_id(m_val: int, scale_id: str, seed: int) -> str:
    return slugify_token(f"supply_collapse_config_b_m{int(m_val)}_{scale_id}_seed{int(seed)}")


def _load_completed_receipts(
    runs_dir: Path,
    *,
    experiment: str | None = None,
    phase: str | None = None,
    allowed_m_set: set[int] | None = None,
    allowed_configs: set[str] | None = None,
) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    if not runs_dir.is_dir():
        return receipts
    canon_exp_filter = canonicalize_experiment_name(experiment) if experiment is not None else None
    canon_phase_filter = canonicalize_prospective_phase(phase) if phase is not None else None

    for jp in sorted(runs_dir.glob("*.json")):
        if not is_prospective_run_completed(runs_dir, jp.stem):
            continue
        doc = json.loads(jp.read_text(encoding="utf-8"))
        if canon_exp_filter is not None:
            try:
                rec_exp = canonicalize_experiment_name(str(doc.get("experiment", "")))
            except ValueError:
                continue
            if rec_exp != canon_exp_filter:
                continue
        if canon_phase_filter is not None:
            try:
                rec_phase = canonicalize_prospective_phase(str(doc.get("phase", "")))
            except ValueError:
                continue
            if rec_phase != canon_phase_filter:
                continue
        if allowed_m_set is not None and int(doc.get("m_superfamilies", -1)) not in allowed_m_set:
            continue
        if allowed_configs is not None and str(doc.get("config_id", "")) not in allowed_configs:
            continue
        receipts.append(doc)
    return receipts


REALIZED_TRAINING_RULE_TEXT: str = (
    "Receipts do not record realized world size or optimizer steps; both are read from the run's final "
    "live/<run_id>/live.json. A run is canonical iff its world size equals the frozen canonical world size "
    "(so global batch = batch_size * grad_accum_steps * world size and peak LR = compute_peak_lr(base_lr, "
    "global batch) match the design), it consumed exactly target_realized_tokens, and its final optimizer "
    "step count equals that of every other run with the same M and global batch (same bundle, batch and "
    "epochs), which also exposes runs resumed under a different world size."
)


def _verify_realized_training(
    receipts: Sequence[Mapping[str, Any]],
    live_dir: Path,
    *,
    world_size: int,
) -> list[dict[str, Any]]:
    """Reject receipts whose realized training differs from the canonical spec (`REALIZED_TRAINING_RULE_TEXT`)."""
    rows: list[dict[str, Any]] = []
    bad: list[str] = []
    for rec in receipts:
        rid = str(rec["run_id"])
        lp = live_dir / rid / "live.json"
        if not lp.is_file():
            bad.append(f"{rid}: no live record at {lp}")
            continue
        live = json.loads(lp.read_text(encoding="utf-8"))
        spec = rec["run_spec"]
        ws = int(live["world_size"])
        per_step = int(spec["batch_size"]) * int(spec["grad_accum_steps"])
        target = int(rec["target_realized_tokens"])
        row = {
            "run_id": rid,
            "m_superfamilies": int(rec["m_superfamilies"]),
            "world_size": ws,
            "global_batch_size": per_step * ws,
            "global_step": int(live["global_step"]),
            "realized_tokens_seen": int(rec["realized_tokens_seen"]),
            "live_sha256": sha256_file(lp),
        }
        why = []
        if str(live.get("run_id")) != rid:
            why.append(f"live record belongs to {live.get('run_id')!r}")
        if ws != int(world_size):
            why.append(f"world size {ws} != {world_size} (global batch {per_step * ws} != {per_step * int(world_size)})")
        if row["realized_tokens_seen"] != target or int(live["realized_tokens_seen"]) != target:
            why.append(f"realized tokens {row['realized_tokens_seen']} / live {live['realized_tokens_seen']} != {target}")
        if why:
            bad.append(f"{rid}: " + "; ".join(why))
        else:
            rows.append(row)
    groups: dict[tuple[int, int], dict[int, list[str]]] = {}
    for row in rows:
        key = (row["m_superfamilies"], row["global_batch_size"])
        groups.setdefault(key, {}).setdefault(row["global_step"], []).append(row["run_id"])
    for (m_val, gbs), by_step in sorted(groups.items()):
        if len(by_step) > 1:
            bad.append(f"M={m_val}, global batch {gbs}: optimizer step counts differ: {by_step}")
    if bad:
        raise RuntimeError(
            "Realized training differs from the canonical design (exclude a run with --exclude-run-id "
            "RUN_ID=REASON and rerun its cell under a new run id):\n" + "\n".join(bad)
        )
    return sorted(rows, key=lambda r: r["run_id"])


# Run-spec fields that legitimately differ between runs sharing one design cell's training recipe
PER_RUN_SPEC_FIELDS: frozenset[str] = frozenset(
    {"run_id", "seed", "m_superfamilies", "phase", "experiment", "frozen_prediction_rel_path"}
)


def _cell_training_fields(design: Mapping[str, Any], scale_id: str) -> dict[str, Any]:
    """Every non-per-run run-spec field of a design tier."""
    return {**design["global"], **design["tier_templates"][scale_id], "scale_id": scale_id}


def _load_design_receipts(
    runs_dir: Path,
    expected: Mapping[str, tuple[int, str, int]],
    *,
    experiment: str,
    phase: str,
    config_id: str,
    tier_fields: Mapping[str, Mapping[str, Any]],
    live_dir: Path,
    world_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, Any]]]:
    """Load every expected run receipt or fail listing the missing run ids; verify each matches its cell,
    recorded every non-per-run run-spec field of its tier (`tier_fields`), and was trained canonically
    (`_verify_realized_training`)."""
    missing = sorted(rid for rid in expected if not is_prospective_run_completed(runs_dir, rid))
    if missing:
        raise RuntimeError(
            f"Incomplete design: {len(missing)} of {len(expected)} expected runs are missing or unsealed "
            f"in {runs_dir}: {missing}"
        )
    spec_fields = [f.name for f in fields(ProspectiveRunSpec) if f.name not in PER_RUN_SPEC_FIELDS]
    receipts: list[dict[str, Any]] = []
    digests: list[dict[str, str]] = []
    deviating: list[str] = []
    for rid in sorted(expected):
        path = runs_dir / f"{rid}.json"
        rec = json.loads(path.read_text(encoding="utf-8"))
        cell = (int(rec["m_superfamilies"]), str(rec["scale_id"]), int(rec["seed"]))
        if (
            cell != tuple(expected[rid])
            or canonicalize_experiment_name(str(rec["experiment"])) != experiment
            or canonicalize_prospective_phase(str(rec["phase"])) != phase
            or str(rec["config_id"]) != config_id
        ):
            raise RuntimeError(f"Receipt {path} does not match its design cell {expected[rid]} ({config_id}, {phase})")
        got, want = rec.get("run_spec") or {}, tier_fields[cell[1]]
        diff = {f: [got.get(f), want.get(f)] for f in spec_fields if got.get(f) != want.get(f)}
        if diff:
            deviating.append(f"{rid}: {diff}")
        receipts.append(rec)
        digests.append({"run_id": rid, "sha256": sha256_file(path)})
    if deviating:
        raise RuntimeError(
            "Run specs differ from their design cell as {field: [receipt, design]} (exclude a run with "
            "--exclude-run-id RUN_ID=REASON and rerun its cell under a new run id):\n" + "\n".join(deviating)
        )
    return receipts, digests, _verify_realized_training(receipts, live_dir, world_size=world_size)


def _build_seed_map_for_tiers(
    capacity_tiers: Sequence[str],
    multi_seed_tiers: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, tuple[int, ...]]:
    ms_set = {slugify_token(t) for t in multi_seed_tiers}
    seed_tup = tuple(int(s) for s in seeds)
    if not seed_tup:
        raise ValueError("seeds must be non-empty")
    out: dict[str, tuple[int, ...]] = {}
    for t in capacity_tiers:
        ct, _ = parse_nominal_params(t)
        out[ct] = seed_tup if ct in ms_set else (seed_tup[0],)
    return out


def queue_demand_calibration_specs(
    queue_json: Path | str,
    *,
    calibration_m_tiers: Sequence[int] = DEMAND_CALIBRATION_M_TIERS,
    capacity_tiers: Sequence[str] = PROSPECTIVE_CAPACITY_TIERS,
    multi_seed_tiers: Sequence[str] = DEFAULT_MULTI_SEED_TIERS,
    seeds: Sequence[int] = DEFAULT_PROSPECTIVE_SEEDS,
    target_d_tokens: int = DEFAULT_TARGET_D_TOKENS,
    epochs: int = DEFAULT_TARGET_EPOCHS,
    batch_size: int = 64,
    grad_accum_steps: int = 1,
    precision: str = "bf16",
    eval_draws: int = DEFAULT_EVAL_DRAWS,
    eval_max_sequences: int | None = None,
    max_allowed_calibration_m: int = 2048,
) -> dict[str, Any]:
    """Generate demand calibration queue (`M in {512, 1024, 2048}` ONLY; hard error if any `M > 2048`)."""
    eff_max_m = int(max_allowed_calibration_m)
    m_list = [int(m) for m in calibration_m_tiers]
    for m_val in m_list:
        if m_val > eff_max_m:
            raise RuntimeError(
                f"Calibration blind guard blocked queue generation: M={m_val} > {eff_max_m} "
                f"belongs to blind phase!"
            )

    seed_map = _build_seed_map_for_tiers(capacity_tiers, multi_seed_tiers, seeds)
    target_realized = int(target_d_tokens) * int(epochs)
    specs: list[ProspectiveRunSpec] = []

    for m_val in sorted(m_list):
        for raw_tier in capacity_tiers:
            sc_id, p_nom = parse_nominal_params(raw_tier)
            for sd in seed_map[sc_id]:
                run_id = slugify_token(f"demand_cal_m{m_val}_{sc_id}_seed{sd}")
                specs.append(
                    ProspectiveRunSpec(
                        run_id=run_id,
                        experiment=EXPERIMENT_DEMAND_MATRIX,
                        phase=PHASE_CALIBRATION,
                        config_id=CONFIG_A_ID,
                        scale_id=sc_id,
                        target_p_total=p_nom,
                        m_superfamilies=m_val,
                        target_d_tokens=int(target_d_tokens),
                        epochs=int(epochs),
                        target_realized_tokens=target_realized,
                        seed=int(sd),
                        training_mask_rate=0.15,
                        batch_size=int(batch_size),
                        grad_accum_steps=int(grad_accum_steps),
                        precision=precision,
                        eval_draws=int(eval_draws),
                        eval_max_sequences=eval_max_sequences,
                    )
                )

    payload = {
        "schema": PROSPECTIVE_QUEUE_SCHEMA,
        "experiment": EXPERIMENT_DEMAND_MATRIX,
        "phase": PHASE_CALIBRATION,
        "created_at_utc": _now_utc(),
        "calibration_m_tiers": sorted(m_list),
        "n_specs": len(specs),
        "specs": [sp.to_dict() for sp in specs],
    }
    write_json_with_sha256(Path(queue_json).resolve(), payload)
    return payload




def _validated_exclusions(exclude_run_ids: Mapping[str, str], known_run_ids: Collection[str]) -> dict[str, str]:
    excluded = {str(rid): str(why).strip() for rid, why in exclude_run_ids.items()}
    blank = sorted(rid for rid, why in excluded.items() if not why)
    unknown = sorted(set(excluded) - set(known_run_ids))
    if blank or unknown:
        raise ValueError(f"Exclusions need a reason and a known run id: no reason {blank}, unknown {unknown}")
    return excluded


def _demand_design_from_queues(
    queue_jsons: Sequence[Path | str],
    exclude_run_ids: Mapping[str, str],
    runs_dir: Path,
) -> dict[str, Any]:
    """Expected calibration design (M x tiers x seeds, per-tier training template) from queue files.

    Excluded run ids are removed before cell ownership is resolved, so their cells count as missing
    until a replacement run id (from another queue file) claims them. An excluded run id absent from the
    queue files must name a completed receipt in `runs_dir` (a run outside the registered design); it is
    recorded with its cell and needs no replacement.
    """
    specs: dict[str, ProspectiveRunSpec] = {}
    for qp in queue_jsons:
        q_path = Path(qp).resolve()
        doc = json.loads(q_path.read_text(encoding="utf-8"))
        if doc.get("schema") != PROSPECTIVE_QUEUE_SCHEMA:
            raise RuntimeError(f"{q_path} is not a prospective run queue (schema={doc.get('schema')!r})")
        for item in doc.get("specs", []):
            sp = ProspectiveRunSpec.from_dict(item)
            if (
                canonicalize_experiment_name(sp.experiment) != EXPERIMENT_DEMAND_MATRIX
                or canonicalize_prospective_phase(sp.phase) != PHASE_CALIBRATION
                or sp.config_id != CONFIG_A_ID
            ):
                raise RuntimeError(f"{q_path}: spec {sp.run_id!r} is not a Config A demand calibration spec")
            prev = specs.get(sp.run_id)
            if prev is not None and prev.to_dict() != sp.to_dict():
                raise RuntimeError(f"Conflicting specs for run id {sp.run_id!r} across queue files")
            specs[sp.run_id] = sp
    cells = {rid: [int(sp.m_superfamilies), str(sp.scale_id), int(sp.seed)] for rid, sp in specs.items()}
    for rid in exclude_run_ids:
        if rid not in specs and is_prospective_run_completed(runs_dir, rid):
            rec = json.loads((runs_dir / f"{rid}.json").read_text(encoding="utf-8"))
            cells[rid] = [int(rec["m_superfamilies"]), str(rec["scale_id"]), int(rec["seed"])]
    excluded = _validated_exclusions(exclude_run_ids, cells)
    excluded_rows = [{"run_id": rid, "reason": why, "cell": cells[rid]} for rid, why in sorted(excluded.items())]
    queued_excluded = {rid for rid in excluded if rid in specs}
    for rid in queued_excluded:
        del specs[rid]
    if not specs:
        raise RuntimeError("Queue files contain no calibration specs")

    cell_owner: dict[tuple[int, str, int], str] = {}
    for rid, sp in specs.items():
        cell = (int(sp.m_superfamilies), str(sp.scale_id), int(sp.seed))
        if cell in cell_owner:
            raise RuntimeError(f"Design cell {cell} is claimed by two run ids: {cell_owner[cell]!r}, {rid!r}")
        cell_owner[cell] = rid
    unfilled = [
        row["cell"] for row in excluded_rows if row["run_id"] in queued_excluded and tuple(row["cell"]) not in cell_owner
    ]
    if unfilled:
        raise RuntimeError(
            f"Incomplete design: excluded cells {unfilled} have no replacement run id; queue each under a new run "
            f"id and pass that queue file"
        )

    global_fields: dict[str, Any] = {}
    for f in DESIGN_GLOBAL_FIELDS:
        vals = {getattr(sp, f) for sp in specs.values()}
        if len(vals) != 1:
            raise RuntimeError(f"Calibration design is not uniform in {f}: {sorted(vals, key=str)}")
        global_fields[f] = vals.pop()
    templates: dict[str, dict[str, Any]] = {}
    for sp in specs.values():
        tmpl = {f: getattr(sp, f) for f in DESIGN_TEMPLATE_FIELDS}
        prev_t = templates.setdefault(str(sp.scale_id), tmpl)
        if prev_t != tmpl:
            raise RuntimeError(f"Tier {sp.scale_id!r} has non-uniform training settings: {prev_t} vs {tmpl}")
    return {
        "expected_cells": {rid: cell for cell, rid in cell_owner.items()},
        "global": global_fields,
        "tier_templates": templates,
        "excluded_runs": excluded_rows,
    }


def _prepare_frozen_output(out_path: Path) -> Path:
    """Refuse to overwrite a frozen file and require a Git-tracked (non-ignored) location."""
    if out_path.exists():
        raise RuntimeError(f"{out_path} already exists; refusing to overwrite a frozen prediction file")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top = _git_toplevel(out_path.parent)
    if subprocess.run(["git", "check-ignore", "-q", str(out_path)], cwd=str(top), check=False).returncode == 0:
        raise RuntimeError(f"{out_path} is Git-ignored; frozen predictions must be committed (use configs/)")
    return top


def freeze_demand_predictions(
    runs_dir: Path | str,
    output_pred_json: Path | str | None = None,
    *,
    queue_jsons: Sequence[Path | str] = (),
    blind_m_tiers: Sequence[int] = DEMAND_BLIND_M_TIERS,
    sizing_receipt_json: Path | str | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    live_dir: Path | str | None = None,
    exclude_run_ids: Mapping[str, str] | None = None,
    diagnostic: bool = False,
) -> dict[str, Any]:
    """Freeze Exp-1 blind predictions of the model-free threshold capacity `P_theta(M)`.

    The calibration design comes from `queue_jsons` minus `exclude_run_ids` (run id -> reason, recorded; an
    id outside the queue files must name a completed receipt in `runs_dir`); every expected receipt must be complete (missing run ids are listed) and canonically trained per its
    `live_dir/<run_id>/live.json` (default: `live/` beside `runs_dir`), and the primary statistic (reuse,
    theta = 0.90) must resolve with >= 95% valid bootstrap draws at every calibration M. Writes
    `configs/prospective_validation/frozen_demand_predictions.json` (+ `.sha256`) by default.

    `diagnostic=True` derives the design from whatever receipts exist (minus exclusions), checks realized
    training only when `live_dir` is given, never fails on unresolved statistics, requires an explicit
    output path, and writes a non-frozen schema flagged `diagnostic_incomplete_design` that no blind
    queue accepts.
    """
    r_dir = Path(runs_dir).resolve()
    exclusions = dict(exclude_run_ids or {})
    bld_m = sorted({int(m) for m in blind_m_tiers})
    default_out = (CODE_ROOT / FROZEN_DEMAND_REL_PATH).resolve()
    out_path = Path(output_pred_json).resolve() if output_pred_json is not None else default_out
    if diagnostic:
        if output_pred_json is None or out_path == default_out:
            raise ValueError("Diagnostic mode requires an explicit output path away from the frozen location")
        if queue_jsons:
            raise ValueError("Diagnostic mode derives the design from existing receipts; omit queue files")
        repo_top = None
    else:
        if not queue_jsons:
            raise ValueError("Freezing requires the calibration design: pass every calibration queue file")
        repo_top = _prepare_frozen_output(out_path)

    prior = load_published_demand_prior(sizing_receipt_json)
    blind_existing = sorted(
        str(r.get("run_id"))
        for r in _load_completed_receipts(r_dir)
        if int(r.get("m_superfamilies", -1)) in set(bld_m)
    )
    if blind_existing:
        raise RuntimeError(
            f"Prospective pre-registration violation: receipts at blind M exist before freezing: {blind_existing}"
        )

    design: dict[str, Any] | None = None
    realized: list[dict[str, Any]] | None = None
    if diagnostic:
        found = [
            r
            for r in _load_completed_receipts(
                r_dir, experiment=EXPERIMENT_DEMAND_MATRIX, phase=PHASE_CALIBRATION, allowed_configs={CONFIG_A_ID}
            )
            if int(r["m_superfamilies"]) < min(bld_m)
        ]
        excluded = _validated_exclusions(exclusions, {str(r["run_id"]) for r in found})
        receipts = [r for r in found if str(r["run_id"]) not in excluded]
        excluded_rows = [{"run_id": rid, "reason": why} for rid, why in sorted(excluded.items())]
        digests = [{"run_id": str(r["run_id"]), "sha256": sha256_file(r_dir / f"{r['run_id']}.json")} for r in receipts]
        if live_dir is not None:
            realized = _verify_realized_training(
                receipts, Path(live_dir).resolve(), world_size=CANONICAL_TRAINING_WORLD_SIZE
            )
    else:
        design = _demand_design_from_queues(queue_jsons, exclusions, r_dir)
        excluded_rows = design["excluded_runs"]
        receipts, digests, realized = _load_design_receipts(
            r_dir,
            design["expected_cells"],
            experiment=EXPERIMENT_DEMAND_MATRIX,
            phase=PHASE_CALIBRATION,
            config_id=CONFIG_A_ID,
            tier_fields={t: _cell_training_fields(design, t) for t in design["tier_templates"]},
            live_dir=Path(live_dir).resolve() if live_dir is not None else r_dir.parent / "live",
            world_size=CANONICAL_TRAINING_WORLD_SIZE,
        )
        for rec in receipts:
            if int(rec["target_d_tokens"]) != int(design["global"]["target_d_tokens"]):
                raise RuntimeError(f"Receipt {rec['run_id']} target_d_tokens differs from the design")

    cells_by_m = _cells_from_receipts(receipts)
    cal_m = sorted(cells_by_m)
    if len(cal_m) < 3:
        raise RuntimeError(f"Need >= 3 calibration M with receipts, got {cal_m}")
    if max(cal_m) >= min(bld_m):
        raise ValueError(f"Blind M tiers {bld_m} must exceed calibration M tiers {cal_m}")
    tiers = _common_analysis_tiers(cells_by_m)
    analysis = {m: _restrict_to_tiers(cells_by_m[m], tiers, f"calibration M={m}") for m in cal_m}
    seeds_by_tier = {t: analysis[cal_m[0]][k]["seeds"] for k, t in enumerate(tiers)}
    if not diagnostic:
        uneven = {
            f"M={m} {t}": analysis[m][k]["seeds"]
            for m in cal_m
            for k, t in enumerate(tiers)
            if analysis[m][k]["seeds"] != seeds_by_tier[t]
        }
        if uneven:
            raise RuntimeError(f"Seed allocation differs across calibration M on analysis tiers: {uneven}")

    profiles = {str(m): {y: _threshold_profile(analysis[m], y) for y in DEMAND_OBSERVABLES} for m in cal_m}
    prim_key = _theta_key(PRIMARY_THRESHOLD)
    prim_unresolved = [m for m in cal_m if profiles[str(m)][PRIMARY_OBSERVABLE]["P_theta"][prim_key]["status"] != "resolved"]
    if prim_unresolved and not diagnostic:
        raise RuntimeError(
            f"Primary statistic ({PRIMARY_OBSERVABLE}, theta={prim_key}) is unresolved at calibration M "
            f"{prim_unresolved}: {[profiles[str(m)][PRIMARY_OBSERVABLE]['P_theta'][prim_key] for m in prim_unresolved]}"
        )

    rng = np.random.default_rng(int(bootstrap_seed))
    boot = bootstrap_threshold_capacities(analysis, n_draws=int(n_bootstrap), rng=rng)
    valid_by_m = {
        key: {str(m): float(np.mean(np.isfinite(rows[:, k]))) for k, m in enumerate(cal_m)} for key, rows in boot.items()
    }
    prim_low = {
        m: f for m, f in valid_by_m[(PRIMARY_OBSERVABLE, PRIMARY_THRESHOLD)].items() if f < MIN_VALID_BOOTSTRAP_FRACTION
    }
    if prim_low and not diagnostic:
        raise RuntimeError(
            f"Primary statistic ({PRIMARY_OBSERVABLE}, theta={prim_key}) resolves in fewer than "
            f"{MIN_VALID_BOOTSTRAP_FRACTION:.0%} of bootstrap draws at calibration M: {prim_low}"
        )
    statistics: dict[str, dict[str, Any]] = {}
    for y in DEMAND_OBSERVABLES:
        statistics[y] = {}
        for t in THRESHOLD_GRID:
            tk = _theta_key(t)
            res = [profiles[str(m)][y]["P_theta"][tk] for m in cal_m]
            unresolved = [m for m, r in zip(cal_m, res) if r["status"] != "resolved"]
            if unresolved:
                statistics[y][tk] = {
                    "status": "unresolved",
                    "unresolved_calibration_m": unresolved,
                    "valid_bootstrap_fraction_by_m": valid_by_m[(y, t)],
                }
                continue
            p_point = [float(r["P_theta"]) for r in res]
            statistics[y][tk] = {
                "status": "resolved",
                "calibration_P_theta": {str(m): p for m, p in zip(cal_m, p_point)},
                "valid_bootstrap_fraction_by_m": valid_by_m[(y, t)],
                **_demand_statistic_predictions(cal_m, p_point, boot[(y, t)], blind_m=bld_m, prior=prior, rng=rng),
            }

    all_m = [*cal_m, *bld_m]
    implied_slope = float(
        (_prior_log_k_reuse(prior, [max(all_m)])[0] - _prior_log_k_reuse(prior, [min(all_m)])[0])
        / (math.log(max(all_m)) - math.log(min(all_m)))
    )
    payload: dict[str, Any] = {
        "schema": DEMAND_FREEZE_DIAGNOSTIC_SCHEMA if diagnostic else FROZEN_DEMAND_PREDICTION_SCHEMA,
        "protocol": FROZEN_PROTOCOL,
        "experiment": EXPERIMENT_DEMAND_MATRIX,
        "frozen_at_utc": _now_utc(),
        "frozen_at_git_commit": resolve_git_head_commit(repo_top) if repo_top is not None else None,
        "diagnostic_incomplete_design": bool(diagnostic),
        "calibration_m_tiers": cal_m,
        "blind_m_tiers": bld_m,
        "analysis_tiers": tiers,
        "non_analysis_tiers": {
            str(m): [str(c["scale_id"]) for c in cells_by_m[m] if str(c["scale_id"]) not in tiers] for m in cal_m
        },
        "observables": {y: list(c) for y, c in DEMAND_OBSERVABLES.items()},
        "threshold_grid": [_theta_key(t) for t in THRESHOLD_GRID],
        "primary": {"observable": PRIMARY_OBSERVABLE, "theta": prim_key},
        "bootstrap": {
            "n_draws": int(n_bootstrap),
            "rng_seed": int(bootstrap_seed),
            "method": (
                "resample seeds with replacement within each (M, tier); single-seed tiers add Gaussian noise "
                "with the pooled within-tier seed sd of the observable; prediction intervals add an "
                "observation-noise draw from the pooled calibration log-deviations"
            ),
            "min_valid_fraction_for_decisions": MIN_VALID_BOOTSTRAP_FRACTION,
        },
        "published_prior": {
            **prior,
            "K_reuse_by_m_bits": {str(m): float(np.exp(_prior_log_k_reuse(prior, [m])[0])) for m in all_m},
        },
        "free_exponent_bounds": list(FREE_EXPONENT_BOUNDS),
        "calibration_receipts": sorted(digests, key=lambda d: d["run_id"]),
        "excluded_runs": excluded_rows,
        "realized_training": {
            "rule": REALIZED_TRAINING_RULE_TEXT,
            "canonical_world_size": CANONICAL_TRAINING_WORLD_SIZE,
            "verified": realized is not None,
            "runs": realized,
        },
        "calibration_cells": {str(m): cells_by_m[m] for m in cal_m},
        "calibration_profiles": profiles,
        "statistics": statistics,
        "collapse_prediction": {
            "method": (
                "inter-curve RMSD of y(P; M) / y_top(M) on the common log10 grid with P rescaled by "
                "K_reuse(M) from the published prior versus unrescaled; evaluated over all five M after "
                "unblinding"
            ),
            "calibration": _demand_collapse(analysis, prior),
        },
        "decision_rule": {
            "text": DEMAND_DECISION_RULE_TEXT,
            "log_error_tolerance": DECISION_LOG_ERROR_TOLERANCE,
            "implied_slope_published_prior": implied_slope,
            "half_implied_slope": 0.5 * implied_slope,
            "implied_slope_m_range": [min(all_m), max(all_m)],
            "decisive_models": list(DECISIVE_DEMAND_MODEL_IDS),
        },
    }
    if design is not None:
        payload["blind_design"] = {
            "m_tiers": bld_m,
            "tiers": tiers,
            "seeds_by_tier": seeds_by_tier,
            "tier_templates": {t: design["tier_templates"][t] for t in tiers},
            "global": design["global"],
            "canonical_world_size": CANONICAL_TRAINING_WORLD_SIZE,
        }
    write_json_with_sha256(out_path, payload)
    return payload


def queue_demand_blind_specs(
    queue_json: Path | str,
    *,
    frozen_pred_json: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Build the blind demand queue from a frozen file committed in Git `HEAD` (hub only).

    Specs replicate the frozen calibration design (analysis tiers, seed allocation, per-tier training
    settings) at the blind M and carry the repository-relative frozen path; the queue carries its SHA-256.
    """
    pred_p = Path(frozen_pred_json) if frozen_pred_json is not None else CODE_ROOT / FROZEN_DEMAND_REL_PATH
    frozen, rel_path, digest = _verify_committed_frozen_file(pred_p, repo_root, FROZEN_DEMAND_PREDICTION_SCHEMA)
    design = frozen["blind_design"]
    specs: list[ProspectiveRunSpec] = []
    for m_val in design["m_tiers"]:
        for sc_id in design["tiers"]:
            for sd in design["seeds_by_tier"][sc_id]:
                specs.append(
                    ProspectiveRunSpec(
                        run_id=_demand_blind_run_id(m_val, sc_id, sd),
                        experiment=EXPERIMENT_DEMAND_MATRIX,
                        phase=PHASE_BLIND,
                        m_superfamilies=int(m_val),
                        seed=int(sd),
                        frozen_prediction_rel_path=rel_path,
                        **_cell_training_fields(design, sc_id),
                    )
                )
    payload = {
        "schema": PROSPECTIVE_QUEUE_SCHEMA,
        "experiment": EXPERIMENT_DEMAND_MATRIX,
        "phase": PHASE_BLIND,
        "created_at_utc": _now_utc(),
        "frozen_prediction_sha256": digest,
        "blind_m_tiers": list(design["m_tiers"]),
        "n_specs": len(specs),
        "specs": [sp.to_dict() for sp in specs],
    }
    write_json_with_sha256(Path(queue_json).resolve(), payload)
    return payload


def evaluate_demand_blind(
    runs_dir: Path | str,
    output_receipt_json: Path | str,
    *,
    frozen_pred_json: Path | str | None = None,
    repo_root: Path | str | None = None,
    live_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Unblind Exp-1: apply the frozen decision rule to the committed frozen file + blind receipts.

    Refuses to run unless every blind (M, tier, seed) of the frozen design has a sealed, canonically
    trained receipt (`live_dir` defaults to `live/` beside `runs_dir`).
    """
    pred_p = Path(frozen_pred_json) if frozen_pred_json is not None else CODE_ROOT / FROZEN_DEMAND_REL_PATH
    frozen, rel_path, digest = _verify_committed_frozen_file(pred_p, repo_root, FROZEN_DEMAND_PREDICTION_SCHEMA)
    design = frozen["blind_design"]
    tiers = list(frozen["analysis_tiers"])
    bld_m = [int(m) for m in design["m_tiers"]]
    expected = {
        _demand_blind_run_id(m, t, sd): (m, t, int(sd))
        for m in bld_m
        for t in design["tiers"]
        for sd in design["seeds_by_tier"][t]
    }
    r_dir = Path(runs_dir).resolve()
    receipts, digests, realized = _load_design_receipts(
        r_dir,
        expected,
        experiment=EXPERIMENT_DEMAND_MATRIX,
        phase=PHASE_BLIND,
        config_id=CONFIG_A_ID,
        tier_fields={t: _cell_training_fields(design, t) for t in design["tiers"]},
        live_dir=Path(live_dir).resolve() if live_dir is not None else r_dir.parent / "live",
        world_size=int(design["canonical_world_size"]),
    )
    blind_cells = _cells_from_receipts(receipts)
    all_cells = {int(m): cells for m, cells in frozen["calibration_cells"].items()}
    all_cells.update(blind_cells)
    analysis = {m: _restrict_to_tiers(all_cells[m], tiers, f"M={m}") for m in sorted(all_cells)}
    m_all = sorted(analysis)
    ln_m = np.log(np.asarray(m_all, dtype=np.float64))
    boot = bootstrap_threshold_capacities(
        analysis,
        n_draws=int(frozen["bootstrap"]["n_draws"]),
        rng=np.random.default_rng(int(frozen["bootstrap"]["rng_seed"])),
    )

    results: dict[str, dict[str, Any]] = {}
    for y in DEMAND_OBSERVABLES:
        results[y] = {}
        profile = {m: _threshold_profile(analysis[m], y) for m in m_all}
        for t in THRESHOLD_GRID:
            tk = _theta_key(t)
            observed = {m: profile[m]["P_theta"][tk] for m in m_all}
            p_obs = {m: observed[m]["P_theta"] for m in m_all}
            slope = (
                float(_ols_slope_rows(ln_m, np.log(np.asarray([[p_obs[m] for m in m_all]])))[0])
                if all(v is not None for v in p_obs.values())
                else None
            )
            rows = boot[(y, t)]
            valid = np.all(np.isfinite(rows), axis=1)
            slopes = _ols_slope_rows(ln_m, np.log(rows[valid])) if valid.any() else np.zeros(0)
            slope_ci = _pi95(slopes)
            stat = frozen["statistics"][y][tk]
            errors: dict[str, float | None] = {m: None for m in DEMAND_MODEL_IDS}
            coverage: dict[str, dict[str, bool | None]] = {}
            if stat["status"] == "resolved" and all(p_obs[m] is not None for m in bld_m):
                for mid, mdl in stat["models"].items():
                    errors[mid] = float(
                        np.mean([abs(math.log(float(mdl["predicted_P_theta"][str(m)]) / float(p_obs[m]))) for m in bld_m])
                    )
                    coverage[mid] = {
                        str(m): (
                            None
                            if mdl["predicted_P_theta_pi95"][str(m)] is None
                            else bool(
                                mdl["predicted_P_theta_pi95"][str(m)][0]
                                <= float(p_obs[m])
                                <= mdl["predicted_P_theta_pi95"][str(m)][1]
                            )
                        )
                        for m in bld_m
                    }
            results[y][tk] = {
                "observed_P_theta": {str(m): observed[m] for m in m_all},
                "blind_profiles": {str(m): profile[m] for m in bld_m},
                "slope_ln_P_on_ln_M": slope,
                "slope_ci95": slope_ci,
                "slope_valid_bootstrap_fraction": float(valid.mean()),
                "mean_abs_log_error_by_model": errors,
                "pi95_coverage_by_model": coverage,
                **classify_demand_verdict(
                    errors,
                    slope_ci,
                    float(valid.mean()),
                    slope_ceiling=float(frozen["decision_rule"]["half_implied_slope"]),
                ),
            }

    prim = results[PRIMARY_OBSERVABLE][_theta_key(PRIMARY_THRESHOLD)]
    receipt = {
        "schema": DEMAND_BLIND_RECEIPT_SCHEMA,
        "protocol": FROZEN_PROTOCOL,
        "experiment": EXPERIMENT_DEMAND_MATRIX,
        "evaluated_at_utc": _now_utc(),
        "frozen_prediction_sha256": digest,
        "frozen_prediction_rel_path": rel_path,
        "frozen_at_git_commit": frozen.get("frozen_at_git_commit"),
        "evaluated_at_git_commit": resolve_git_head_commit(repo_root if repo_root is not None else pred_p.resolve().parent),
        "verdict": prim["verdict"],
        "decision_rule": frozen["decision_rule"]["text"],
        "primary": {"observable": PRIMARY_OBSERVABLE, "theta": _theta_key(PRIMARY_THRESHOLD), **prim},
        "statistics": results,
        "collapse": _demand_collapse(analysis, frozen["published_prior"]),
        "blind_receipts": digests,
        "blind_realized_training": realized,
        "blind_cells": {str(m): blind_cells[m] for m in bld_m},
    }
    write_json_with_sha256(Path(output_receipt_json).resolve(), receipt)
    return receipt


def _admissible_shifts(ref_log_p: np.ndarray, log_p: np.ndarray) -> np.ndarray:
    """Candidate shifts: the grid over `[-ln 8, ln 8]`, kept where at least `SUPPLY_SHIFT_MIN_TIERS` shifted
    abscissae `ln P_t + delta` lie inside the reference range (a contiguous stretch of the grid)."""
    n_half = int(math.ceil(SUPPLY_SHIFT_SEARCH_LOG_RANGE / SUPPLY_SHIFT_GRID_STEP))
    grid = np.linspace(-SUPPLY_SHIFT_SEARCH_LOG_RANGE, SUPPLY_SHIFT_SEARCH_LOG_RANGE, 2 * n_half + 1)
    shifted = log_p[None, :] + grid[:, None]
    n_inside = ((shifted >= ref_log_p[0]) & (shifted <= ref_log_p[-1])).sum(axis=1)
    return grid[n_inside >= SUPPLY_SHIFT_MIN_TIERS]


def admissible_log_shift_range(ref_p_tiers: Sequence[float], p_tiers: Sequence[float]) -> list[float] | None:
    """Smallest and largest candidate shift (`_admissible_shifts`); `None` when no shift is admissible."""
    ok = _admissible_shifts(np.log(np.asarray(ref_p_tiers, dtype=np.float64)), np.log(np.asarray(p_tiers, dtype=np.float64)))
    return [float(ok.min()), float(ok.max())] if ok.size else None


def _shared_curve_fits(
    shifts: np.ndarray,
    ref_x: np.ndarray,
    ref_means: np.ndarray,
    ref_n_seeds: np.ndarray,
    x: np.ndarray,
    tier_means: np.ndarray,
    n_seeds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per candidate shift, the least-squares polynomial of degree `SUPPLY_SHIFT_CURVE_DEGREE` through every
    run of both curves (tier means weighted by their seed counts), the second curve read at `x + delta`:
    coefficients `[n_shifts, degree + 1]` in ascending powers of the abscissa, and the residual sum of squares
    over runs. Every tier of both curves enters the fit at every shift."""
    abscissa = np.concatenate([np.broadcast_to(ref_x, (shifts.size, ref_x.size)), x[None, :] + shifts[:, None]], axis=1)
    design = abscissa[:, :, None] ** np.arange(SUPPLY_SHIFT_CURVE_DEGREE + 1)
    values, weights = np.concatenate([ref_means, tier_means]), np.concatenate([ref_n_seeds, n_seeds])
    weighted = (design * weights[None, :, None]).transpose(0, 2, 1)
    coef = np.linalg.solve(weighted @ design, weighted @ values[:, None])[:, :, 0]
    residual = values[None, :] - (design @ coef[:, :, None])[:, :, 0]
    return coef, (weights[None, :] * residual**2).sum(axis=1)


def estimate_horizontal_log_shift(
    ref_p_tiers: Sequence[float],
    ref_tier_means: Sequence[float],
    p_tiers: Sequence[float],
    tier_means: Sequence[float],
    *,
    ref_n_seeds: Sequence[int],
    n_seeds: Sequence[int],
) -> dict[str, Any]:
    """Horizontal log-shift `delta_hat` of a capacity curve against a reference curve, `y(P) = y_ref(P e^delta)`.

    Both curves are taken as one smooth curve in `ln P`, a polynomial of degree `SUPPLY_SHIFT_CURVE_DEGREE`,
    the second read at `ln P + delta`. For every candidate shift the polynomial is fitted by least squares to
    all runs of both curves (`_shared_curve_fits`), and `delta_hat` minimizes the residual sum of squares
    (grid search, then a local refinement around the grid minimum). Every tier enters at every candidate, so
    the estimate cannot choose which tiers to compare; no vertical offset is fitted. The candidates are the
    shifts in `[-ln 8, ln 8]` that keep at least `SUPPLY_SHIFT_MIN_TIERS` shifted tiers inside the reference
    curve's range (`_admissible_shifts`), which bounds how far the two curves may be pulled apart.
    Unresolved when the reference curve has fewer than two tiers, no shift is admissible or the minimum lies
    at an end of the admissible shifts.

    A resolved result also gives the residual mean square of the fit (per run, over the tiers of both curves
    minus the `degree + 2` fitted parameters; compare with the seed variance), the number of shifted tiers
    inside the reference range and the mean slope of the fitted curve per unit `ln P` over the shifted tiers.
    """
    ref_log_p = np.log(np.asarray(ref_p_tiers, dtype=np.float64))
    log_p = np.log(np.asarray(p_tiers, dtype=np.float64))
    if np.any(np.diff(ref_log_p) <= 0.0) or np.any(np.diff(log_p) <= 0.0):
        raise ValueError("Capacity tiers of both curves must be strictly increasing")
    unresolved = {
        "status": "unresolved",
        "delta_hat": None,
        "residual_mean_square": None,
        "n_tiers_inside_reference_range": None,
        "curve_slope_per_ln_P": None,
        "pinned_end": None,
    }
    if ref_log_p.size < 2:
        return {**unresolved, "reason": "fewer_than_two_reference_tiers"}
    candidates = _admissible_shifts(ref_log_p, log_p)
    if candidates.size == 0:
        return {**unresolved, "reason": "fewer_than_min_tiers_inside_reference_range"}
    center = float(ref_log_p.mean())
    curves = (
        ref_log_p - center,
        np.asarray(ref_tier_means, dtype=np.float64),
        np.asarray(ref_n_seeds, dtype=np.float64),
        log_p - center,
        np.asarray(tier_means, dtype=np.float64),
        np.asarray(n_seeds, dtype=np.float64),
    )
    _, rss = _shared_curve_fits(candidates, *curves)
    i = int(np.argmin(rss))
    if i == 0 or i == candidates.size - 1:
        # The best shift of these curves is at or beyond an end of the admissible range. `delta_hat` stays
        # unresolved, because the bound is not an estimate, but which end it is bears on the direction and a
        # bootstrap draw is censored there rather than missing.
        return {
            **unresolved,
            "reason": "minimum_at_end_of_admissible_shifts",
            "pinned_end": "low" if i == 0 else "high",
        }
    n_fine = int(round((candidates[i + 1] - candidates[i - 1]) / SUPPLY_SHIFT_REFINEMENT_STEP))
    fine = np.linspace(candidates[i - 1], candidates[i + 1], n_fine + 1)
    coef, rss_fine = _shared_curve_fits(fine, *curves)
    j = int(np.argmin(rss_fine))
    shifted = log_p + fine[j]
    ends = np.asarray([shifted[0], shifted[-1]]) - center
    g_lo, g_hi = np.polynomial.polynomial.polyval(ends, coef[j])
    return {
        "status": "resolved",
        "reason": None,
        "delta_hat": float(fine[j]),
        "residual_mean_square": float(rss_fine[j] / (ref_log_p.size + log_p.size - SUPPLY_SHIFT_CURVE_DEGREE - 2)),
        "n_tiers_inside_reference_range": int(((shifted >= ref_log_p[0]) & (shifted <= ref_log_p[-1])).sum()),
        "curve_slope_per_ln_P": float((g_hi - g_lo) / (ends[1] - ends[0])),
    }


def _curve_of_cells(cells: Sequence[Mapping[str, Any]]) -> tuple[list[float], list[np.ndarray]]:
    """`(P_total per tier, per-seed primary observable per tier)` of one configuration's analysis cells."""
    return [float(c["P_total"]) for c in cells], [_cell_observable(c, PRIMARY_OBSERVABLE) for c in cells]


POOLED_SCALE_BOOTSTRAP_NOTE: str = (
    "Parametric bootstrap with percentile intervals. Seed noise along a curve is taken as Gaussian with one "
    "standard deviation s, estimated from the within-cell sums of squares pooled over the curve's cells (df = "
    "runs minus cells). Each draw first draws the scale, s*^2 = s^2 df / chi2_df, then every tier mean as its "
    "observed mean plus s* z / sqrt(seeds in the tier): the interval of a tier mean is its Student-t interval "
    "with df degrees of freedom, and a single-seed tier is drawn with the curve's s. A curve without a "
    "replicated cell gives no interval. One s per curve is an assumption: where seed noise differs between "
    "capacity tiers, the interval of one tier's offset is too narrow at a noisy tier and too wide at a quiet "
    "one, while whole-curve quantities (shift, mean offset, trend) keep close to nominal coverage. Simulated "
    "coverage: test_pooled_seed_noise_bootstrap_covers_at_its_nominal_level_with_three_seeds."
)


def _curve_seed_sd(cell_values: Sequence[np.ndarray]) -> dict[str, Any]:
    """Within-cell seed standard deviation pooled over the cells of one curve (`None` without a replicated
    cell) and its degrees of freedom."""
    df = int(sum(v.size - 1 for v in cell_values))
    ss = float(sum(float(np.sum((v - v.mean()) ** 2)) for v in cell_values))
    return {"sd": math.sqrt(ss / df) if df > 0 else None, "df": df}


def _tier_mean_draws(cell_values: Sequence[np.ndarray], *, n_draws: int, rng: np.random.Generator) -> np.ndarray | None:
    """Draws `[n_draws, n_tiers]` of one curve's tier means (`POOLED_SCALE_BOOTSTRAP_NOTE`); `None` when the
    curve has no replicated cell."""
    seed_sd = _curve_seed_sd(cell_values)
    if seed_sd["sd"] is None:
        return None
    means = np.asarray([float(v.mean()) for v in cell_values], dtype=np.float64)
    n_seeds = np.asarray([v.size for v in cell_values], dtype=np.float64)
    scale = seed_sd["sd"] * np.sqrt(seed_sd["df"] / rng.chisquare(seed_sd["df"], size=(int(n_draws), 1)))
    return means + scale * rng.standard_normal((int(n_draws), means.size)) / np.sqrt(n_seeds)


def _log_shift_draws(
    ref_p_tiers: Sequence[float],
    ref_draws: np.ndarray,
    ref_n_seeds: Sequence[int],
    p_tiers: Sequence[float],
    draws: np.ndarray,
    n_seeds: Sequence[int],
) -> np.ndarray:
    """`delta_hat` of every joint draw of the two curves' tier means.

    A draw whose best shift pins at an end of the admissible range is censored there, as `-inf` or `+inf`:
    its data want a shift at least that extreme. Only a draw with no admissible shift at all, which says
    nothing about direction, is missing (`nan`). `_censored_shift_interval` reads the three apart.
    """
    out = np.full(ref_draws.shape[0], np.nan)
    for b, (ref_means, means) in enumerate(zip(ref_draws, draws)):
        res = estimate_horizontal_log_shift(ref_p_tiers, ref_means, p_tiers, means, ref_n_seeds=ref_n_seeds, n_seeds=n_seeds)
        if res["status"] == "resolved":
            out[b] = float(res["delta_hat"])
        elif res.get("pinned_end") is not None:
            out[b] = -np.inf if res["pinned_end"] == "low" else np.inf
    return out


def _residual_to_seed_variance(shift: Mapping[str, Any], *curves: Sequence[np.ndarray]) -> float | None:
    """Residual mean square of a resolved shared-curve fit over the within-cell seed variance pooled over the
    curves: about 1 when the tier means follow one smooth curve up to seed noise, larger when tiers deviate
    from any smooth curve by more than that, which the bootstrap intervals (seed noise only) do not carry."""
    seed = [_curve_seed_sd(cell_values) for cell_values in curves]
    df = sum(s["df"] for s in seed)
    sum_sq = sum(s["sd"] ** 2 * s["df"] for s in seed if s["df"] > 0)
    if shift["residual_mean_square"] is None or sum_sq <= 0.0:
        return None
    return float(shift["residual_mean_square"] * df / sum_sq)


def bootstrap_horizontal_log_shift(
    ref_cells: Sequence[Mapping[str, Any]],
    cells: Sequence[Mapping[str, Any]],
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Parametric bootstrap of `delta_hat` (`POOLED_SCALE_BOOTSTRAP_NOTE`): the tier means of both curves are
    drawn, the reference curve first. Returns `[n_draws]` with `nan` for unresolved draws, or `None` when a
    curve has no replicated cell."""
    ref_p, ref_vals = _curve_of_cells(ref_cells)
    p, vals = _curve_of_cells(cells)
    ref_draws = _tier_mean_draws(ref_vals, n_draws=n_draws, rng=rng)
    draws = _tier_mean_draws(vals, n_draws=n_draws, rng=rng)
    if ref_draws is None or draws is None:
        return None
    return _log_shift_draws(ref_p, ref_draws, [v.size for v in ref_vals], p, draws, [v.size for v in vals])


def _supply_collapse_design(frozen_demand_json: Path | str | None = None) -> dict[str, Any]:
    """The natural-data runs the supply-collapse test compares at M = `SUPPLY_REFERENCE_M`.

    Config A: the calibration cells of the committed demand design at that M. Config B: the same tiers, seeds
    and training template with Config B's model, ordered one seed of every tier at a time, largest tier first,
    so that a full curve exists as early as possible. Per config: `{run_id: (M, tier, seed)}` and the run-spec
    fields of every tier.
    """
    path = Path(frozen_demand_json) if frozen_demand_json is not None else CODE_ROOT / FROZEN_DEMAND_REL_PATH
    demand = _require_schema(json.loads(path.read_text(encoding="utf-8")), path, FROZEN_DEMAND_PREDICTION_SCHEMA)
    m_ref = SUPPLY_REFERENCE_M
    tiers = [str(t) for t in demand["analysis_tiers"]]
    design_a = demand["blind_design"]
    design_b = {**design_a, "global": {**design_a["global"], "config_id": CONFIG_B_ID}}
    cells_a = {str(c["scale_id"]): c for c in demand["calibration_cells"][str(m_ref)]}
    seeds = {t: [int(sd) for sd in design_a["seeds_by_tier"][t]] for t in tiers}
    return {
        "m_superfamilies": m_ref,
        "canonical_world_size": int(design_a["canonical_world_size"]),
        "runs": {
            CONFIG_A_ID: {
                str(rid): (m_ref, t, int(sd))
                for t in tiers
                for rid, sd in zip(cells_a[t]["run_ids"], cells_a[t]["seeds"])
            },
            CONFIG_B_ID: {
                _supply_collapse_run_id(m_ref, t, sd): (m_ref, t, sd)
                for i in range(max(len(s) for s in seeds.values()))
                for t in reversed(tiers)
                for sd in seeds[t][i : i + 1]
            },
        },
        "tier_fields": {
            cid: {t: _cell_training_fields(design, t) for t in tiers}
            for cid, design in ((CONFIG_A_ID, design_a), (CONFIG_B_ID, design_b))
        },
    }


def queue_supply_collapse_specs(
    queue_json: Path | str,
    *,
    frozen_demand_json: Path | str | None = None,
) -> dict[str, Any]:
    """Queue Config B's natural-data runs of the supply-collapse test (`_supply_collapse_design`).

    The runs are an open measurement: they depend on no calibration output and no frozen supply file, and
    workers execute them under `--allow-phase measurement`.
    """
    design = _supply_collapse_design(frozen_demand_json)
    fields_b = design["tier_fields"][CONFIG_B_ID]
    specs = [
        ProspectiveRunSpec(
            run_id=rid,
            experiment=EXPERIMENT_SUPPLY_COLLAPSE,
            phase=PHASE_MEASUREMENT,
            m_superfamilies=m_val,
            seed=sd,
            **fields_b[tier],
        )
        for rid, (m_val, tier, sd) in design["runs"][CONFIG_B_ID].items()
    ]
    payload = {
        "schema": PROSPECTIVE_QUEUE_SCHEMA,
        "experiment": EXPERIMENT_SUPPLY_COLLAPSE,
        "phase": PHASE_MEASUREMENT,
        "created_at_utc": _now_utc(),
        "config_id": CONFIG_B_ID,
        "m_superfamilies": design["m_superfamilies"],
        "n_specs": len(specs),
        "specs": [sp.to_dict() for sp in specs],
    }
    write_json_with_sha256(Path(queue_json).resolve(), payload)
    return payload


# Name of a config's sealed record and of its rolling checkpoint, as `calibrate_pure_random_supply` writes them; a
# calibration on a separately seeded pool ends in `_ds<data seed>`. A name that starts like a record of a known
# config (`_RANDOM_SUPPLY_RECORD_PREFIX_RE`) but does not parse is an error, never skipped: the next naming change
# would otherwise make records disappear and surface only as an empty directory.
_RANDOM_SUPPLY_RECORD_PREFIX_RE = re.compile(
    r"random_supply_(?P<config_id>" + "|".join(re.escape(cid) for cid in SUPPLY_CONFIG_IDS) + r")_"
)
_RANDOM_SUPPLY_TAG_RE = re.compile(
    _RANDOM_SUPPLY_RECORD_PREFIX_RE.pattern
    + r"(?P<scale_id>[^_]+)_d(?P<d_rand_tokens>\d+)_ep(?P<epochs>\d+)_s(?P<seed>\d+)(?:_ds(?P<data_seed>\d+))?"
)


def load_random_supply_records(calibration_dirs: Sequence[Path | str]) -> dict[str, dict[str, Any]]:
    """Per-config random-supply records in `calibrate-random-supply` output directories, finished or running.

    A finished config is its sealed record `random_supply_<config>_<scale>_d<D>_ep<E>_s<seed>.json`. A config
    still training is read from its rolling checkpoint of the same name under `checkpoints/`: the trajectory
    holds the grid epochs reached at the last checkpoint, pool size, epoch budget and seed come from the name,
    and `P_total` from the architecture solver the model constructor calls. A finished record wins over a
    leftover checkpoint; every record names its file (`source`) and says whether it is finished (`complete`).
    """
    found: dict[bool, dict[str, dict[str, Any]]] = {True: {}, False: {}}
    for raw_dir in calibration_dirs:
        root = Path(raw_dir).resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"No directory of random-supply records at {root}")
        before = sum(len(v) for v in found.values())
        for complete, paths in ((True, root.glob("*.json")), (False, (root / "checkpoints").glob("*.pt"))):
            for path in sorted(paths):
                tag = _RANDOM_SUPPLY_TAG_RE.fullmatch(path.stem)
                if tag is None:
                    named = _RANDOM_SUPPLY_RECORD_PREFIX_RE.match(path.stem)
                    if named is not None:
                        raise ValueError(
                            f"{path} is named like a random-supply record of {named['config_id']!r} but does not "
                            f"parse as one (expected {_RANDOM_SUPPLY_TAG_RE.pattern}); it would otherwise be skipped"
                        )
                    continue
                cid = tag["config_id"]
                if cid in found[complete]:
                    raise RuntimeError(
                        f"{cid} has more than one calibration: {found[complete][cid]['source']} and {path.name}"
                    )
                if complete:
                    rec = json.loads(path.read_text(encoding="utf-8"))
                else:
                    ck = torch.load(path, map_location="cpu", weights_only=False)
                    contract = ck["resume_contract"]
                    arch_meta = solve_prospective_config_architecture(
                        cid, tag["scale_id"], target_p_total=parse_nominal_params(tag["scale_id"])[1]
                    )[2]
                    rec = {
                        "config_id": cid,
                        "d_rand_tokens": int(tag["d_rand_tokens"]),
                        "epochs": int(tag["epochs"]),
                        "seed": int(tag["seed"]),
                        "memorization_reference": (
                            SUPPLY_REFERENCE_PROTOCOL
                            if contract["trajectory_fields"] == list(SUPPLY_TRAJECTORY_FIELDS)
                            else None
                        ),
                        "readout": contract["readout"],
                        "trajectory_epoch_grid": contract["trajectory_epoch_grid"],
                        "trajectory": ck["trajectory"],
                        "parameter_counts": {"n_params_total": int(arch_meta["n_params_total"])},
                    }
                found[complete][cid] = {**rec, "source": path.name, "complete": complete}
        if sum(len(v) for v in found.values()) == before:
            raise RuntimeError(f"No random-supply record, finished or running, in {root}: nothing has been written there yet")
    return {**found[False], **found[True]}


def _pairwise_inter_curve_dispersion(
    curves_log_x_and_y: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    n_grid: int = 64,
) -> dict[str, float]:
    """Compute pairwise inter-curve RMSD and mean across-curve variance over the shared log-x overlap."""
    if len(curves_log_x_and_y) < 2:
        return {"inter_curve_rmsd": 0.0, "mean_inter_curve_variance": 0.0, "overlap_span_log10": 0.0}

    lo = max(float(np.min(lx)) for lx, _ in curves_log_x_and_y)
    hi = min(float(np.max(lx)) for lx, _ in curves_log_x_and_y)
    if hi <= lo + 1.0e-9:
        # Fallback to midpoint evaluation if overlap is degenerate
        mid = 0.5 * (lo + hi)
        grid = np.asarray([mid], dtype=np.float64)
    else:
        grid = np.linspace(lo, hi, max(8, int(n_grid)), dtype=np.float64)

    interp_mat = np.stack(
        [np.interp(grid, lx, ly) for lx, ly in curves_log_x_and_y],
        axis=0,
    )  # [C, G]
    n_c = interp_mat.shape[0]
    pair_sq_diffs: list[np.ndarray] = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            diff = interp_mat[i] - interp_mat[j]
            pair_sq_diffs.append(diff * diff)
    rmsd = float(math.sqrt(float(np.mean(np.stack(pair_sq_diffs, axis=0)))))
    mean_var = float(np.mean(np.var(interp_mat, axis=0, ddof=0)))
    return {
        "inter_curve_rmsd": rmsd,
        "mean_inter_curve_variance": mean_var,
        "overlap_span_log10": float(max(0.0, hi - lo)),
    }


def _supply_collapse_rmsd(
    curves: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    c_by_config: Mapping[str, float] | None,
) -> dict[str, float | None]:
    """RMSD between the tier-mean curves on their common overlap, against `P` and (given every `c_j`) `c_j P`."""

    def _rmsd(log10_c: Mapping[str, float]) -> float | None:
        prepared = [
            (np.log10(np.asarray(p, dtype=np.float64)) + log10_c[cid], np.asarray(means, dtype=np.float64))
            for cid, (p, means) in curves.items()
        ]
        disp = _pairwise_inter_curve_dispersion(prepared)
        return float(disp["inter_curve_rmsd"]) if disp["overlap_span_log10"] > 0.0 else None

    have_curves = all(len(p) > 0 for p, _ in curves.values())
    raw = _rmsd(dict.fromkeys(curves, 0.0)) if have_curves else None
    rescaled = (
        _rmsd({cid: math.log10(float(c)) for cid, c in c_by_config.items()})
        if have_curves and c_by_config is not None
        else None
    )
    return {
        "rmsd_against_P": raw,
        "rmsd_against_c_j_P": rescaled,
        "rmsd_ratio_rescaled_over_unrescaled": (
            rescaled / raw if raw is not None and rescaled is not None and raw > 0.0 else None
        ),
    }


def _supply_collapse_reading(
    prediction: Mapping[str, Any],
    shift: Mapping[str, Any],
    offset: Mapping[str, Any],
    runs_b: Mapping[str, Any],
) -> str:
    """Plain-language statement of the receipt's numbers; it adds no criterion of its own."""
    d_pred, d_hat, interval = prediction["delta_pred"], shift["delta_hat"], shift["interval95"]
    if d_pred is None:
        why = (
            "no trajectory epoch is reached by both calibrations"
            if prediction["epoch"] is None
            else f"a supply constant is zero or missing at epoch {prediction['epoch']}"
        )
        parts = [f"No prediction yet: {why}."]
    else:
        drift = prediction["log_ratio_drift_last_octave"]
        parts = [
            f"delta_pred = ln r = {d_pred:+.3f} at epoch {prediction['epoch']}"
            + ("" if prediction["final"] else " (calibration not finished)")
            + (f"; ln r moved {drift:+.3f} over the last octave of epochs." if drift is not None else "; its drift is undefined.")
        ]
    if d_hat is None:
        parts.append(f"delta_hat is unresolved ({shift['reason']}).")
    else:
        boot = shift["bootstrap"]
        seed_sd = boot["seed_sd_by_config"]
        if boot["n_unresolved_draws"] is None:
            lacking = [name for name, cid in (("Config A", CONFIG_A_ID), ("Config B", CONFIG_B_ID)) if seed_sd[cid]["sd"] is None]
            parts.append(f"delta_hat = {d_hat:+.3f}, without an interval: no tier of {' and '.join(lacking)} has two seeds yet.")
        else:
            parts.append(
                f"delta_hat = {d_hat:+.3f}"
                + (f", {_fmt_interval(interval, '+.3f')}" if interval is not None else "")
                + f" (seed noise pooled over {seed_sd[CONFIG_A_ID]['df']} degrees of freedom for Config A and "
                f"{seed_sd[CONFIG_B_ID]['df']} for Config B; {boot['n_unresolved_draws']} of {boot['n_draws']} draws unresolved)."
            )
        if shift["residual_to_seed_variance"] is not None:
            parts.append(
                f"The tier means scatter about the fitted curve with {shift['residual_to_seed_variance']:.1f} times "
                f"the seed variance; the interval carries seed noise only."
            )
        covers = shift["interval_covers"]
        if covers["delta_null"] is not None:
            named = [name for name, key in (("the prediction", "delta_pred"), ("the null delta = 0", "delta_null")) if covers[key]]
            others = [name for name, key in (("the prediction", "delta_pred"), ("the null delta = 0", "delta_null")) if covers[key] is False]
            parts.append(
                "The interval "
                + " and ".join(
                    phrase
                    for phrase in (
                        "covers " + " and ".join(named) if named else "",
                        "excludes " + " and ".join(others) if others else "",
                    )
                    if phrase
                )
                + "."
            )
        parts.append(
            f"A uniform vertical offset of {offset['offset_bits_per_res']:+.4f} bits/res between the two curves "
            f"would give the same delta_hat."
        )
    if runs_b["missing"]:
        parts.append(f"{len(runs_b['missing'])} of {runs_b['n_expected']} Config B runs are missing.")
    return " ".join(parts)


SUPPLY_OFFSET_ALIASING_NOTE: str = (
    "No vertical offset is fitted. Where the curves are close to linear in ln P, a uniform vertical offset "
    "between them is indistinguishable from a horizontal shift: offset_bits_per_res = delta_hat x "
    "shift.curve_slope_per_ln_P, the mean slope of the fitted curve over the shifted Config B tiers (Config B "
    "above Config A when positive)."
)


def evaluate_supply_collapse(
    calibration_dirs: Sequence[Path | str],
    reference_runs_dir: Path | str,
    runs_dir: Path | str,
    output_receipt_json: Path | str,
    *,
    frozen_demand_json: Path | str | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Measure the supply collapse from whatever calibration epochs and Config B receipts exist.

    Prediction: `delta_pred = ln r(E)`, `r = c_B / c_A`, at the latest trajectory epoch both random-data
    calibrations have reached (`load_random_supply_records` over `calibration_dirs`), with the change of `ln r`
    since the common epoch nearest `E / 2` beside it as its uncertainty. Measurement: the horizontal log-shift
    `delta_hat` of Config B's reusable-gain curve (`runs_dir`) against Config A's (`reference_runs_dir`) at
    M = `SUPPLY_REFERENCE_M`, with its interval (`POOLED_SCALE_BOOTSTRAP_NOTE`). Nothing is gated: missing
    cells, unresolved estimates and unresolved draws are counted and reported, and `reading` states in words
    which of the prediction and the null `delta = 0` the interval covers.

    Raises only on inconsistent inputs: a receipt that contradicts its design cell or was not trained
    canonically (`_load_design_receipts`, with `live/` beside each runs directory), receipts from more than
    one corpus, or calibrations of different random-data specifications.
    """
    design = _supply_collapse_design(frozen_demand_json)
    m_ref = int(design["m_superfamilies"])
    runs: dict[str, dict[str, Any]] = {}
    for cid, raw_dir, experiment, phase in (
        (CONFIG_A_ID, reference_runs_dir, EXPERIMENT_DEMAND_MATRIX, PHASE_CALIBRATION),
        (CONFIG_B_ID, runs_dir, EXPERIMENT_SUPPLY_COLLAPSE, PHASE_MEASUREMENT),
    ):
        r_dir = Path(raw_dir).resolve()
        expected = design["runs"][cid]
        present = {rid: cell for rid, cell in expected.items() if is_prospective_run_completed(r_dir, rid)}
        receipts, digests, realized = _load_design_receipts(
            r_dir,
            present,
            experiment=experiment,
            phase=phase,
            config_id=cid,
            tier_fields=design["tier_fields"][cid],
            live_dir=r_dir.parent / "live",
            world_size=int(design["canonical_world_size"]),
        )
        cells = _cells_from_receipts(receipts).get(m_ref, [])
        runs[cid] = {
            "n_expected": len(expected),
            "n_present": len(present),
            "missing": [
                {"scale_id": t, "seed": sd, "run_id": rid} for rid, (_, t, sd) in expected.items() if rid not in present
            ],
            "realized_dataset_d_tokens": sorted({int(r["realized_dataset_d_tokens"]) for r in receipts}),
            "cells": cells,
            "receipts": digests,
            "realized_training": realized,
        }
    corpus = {cid: runs[cid]["realized_dataset_d_tokens"] for cid in SUPPLY_CONFIG_IDS}
    if len({d for tokens in corpus.values() for d in tokens}) > 1:
        raise RuntimeError(f"Configs A and B were not trained on one corpus: realized D by config = {corpus}")

    # Measurement: horizontal log-shift of Config B's curve against Config A's
    (p_a, vals_a), (p_b, vals_b) = (_curve_of_cells(runs[cid]["cells"]) for cid in SUPPLY_CONFIG_IDS)
    means_a, means_b = [float(v.mean()) for v in vals_a], [float(v.mean()) for v in vals_b]
    point = estimate_horizontal_log_shift(
        p_a, means_a, p_b, means_b, ref_n_seeds=[v.size for v in vals_a], n_seeds=[v.size for v in vals_b]
    )
    draws = bootstrap_horizontal_log_shift(
        runs[CONFIG_A_ID]["cells"],
        runs[CONFIG_B_ID]["cells"],
        n_draws=int(n_bootstrap),
        rng=np.random.default_rng(int(bootstrap_seed)),
    )
    censored = _censored_shift_interval(draws)
    interval = censored["interval95"]
    resolved = draws[np.isfinite(draws)] if draws is not None else np.empty(0)
    d_hat = point["delta_hat"]

    # Prediction: supply ratio on the trajectory grid, from finished or still-running calibrations
    records = load_random_supply_records(calibration_dirs)
    unusable = {cid: why for cid, rec in records.items() if (why := _supply_record_problem(rec)) is not None}
    usable = {cid: rec for cid, rec in records.items() if cid not in unusable}
    supply = supply_constants_from_trajectories(usable) if usable else None
    c_of = {
        cid: {int(pt["epoch"]): float(pt["c_tot_t"]) for pt in supply["configs"][cid]["c_trajectory"]} for cid in usable
    }

    def _log_ratio(epoch: int) -> float | None:
        c_a, c_b = (c_of.get(cid, {}).get(epoch, 0.0) for cid in SUPPLY_CONFIG_IDS)
        return math.log(c_b / c_a) if c_a > 0.0 and c_b > 0.0 else None

    common = sorted(set(c_of.get(CONFIG_A_ID, ())) & set(c_of.get(CONFIG_B_ID, ())))
    e_pred = common[-1] if common else None
    d_pred = _log_ratio(e_pred) if e_pred is not None else None
    # The last octave runs from the earlier common epoch nearest (in ln E) to half the prediction epoch
    e_octave = min(common[:-1], key=lambda e: abs(math.log(2.0 * e / e_pred))) if len(common) > 1 else None
    log_r_octave = _log_ratio(e_octave) if e_octave is not None else None
    prediction = {
        "epoch": e_pred,
        "final": len(usable) == len(SUPPLY_CONFIG_IDS) and all(rec["complete"] for rec in usable.values()),
        "delta_pred": d_pred,
        "ratio_c_B_over_c_A": math.exp(d_pred) if d_pred is not None else None,
        "octave_start_epoch": e_octave,
        "log_ratio_drift_last_octave": d_pred - log_r_octave if d_pred is not None and log_r_octave is not None else None,
    }

    def _difference(reference: float | None) -> dict[str, Any] | None:
        if d_hat is None or reference is None:
            return None
        return {
            "value": d_hat - reference,
            "interval95": (
                [None if bound is None else bound - reference for bound in interval]
                if interval is not None
                else None
            ),
        }

    admissible = admissible_log_shift_range(p_a, p_b) if p_a else None

    def _covers(reference: float | None) -> bool | None:
        """`None` when the estimator could not have returned the reference value, so a miss is no evidence."""
        if d_hat is None or _beyond_admissible_end(admissible, reference) is not None:
            return None
        return _interval_covers(interval, reference)

    shift = {
        **point,
        "interval95": interval,
        "interval_covers": {"delta_pred": _covers(d_pred), "delta_null": _covers(0.0)},
        "beyond_admissible_end": {
            "delta_pred": _beyond_admissible_end(admissible, d_pred),
            "delta_null": _beyond_admissible_end(admissible, 0.0),
        },
        "bootstrap": {
            "n_draws": int(n_bootstrap),
            "rng_seed": int(bootstrap_seed),
            "n_unresolved_draws": censored["n_unresolved_draws"],
            "pinned_fraction": censored["pinned_fraction"],
            "median": float(np.median(resolved)) if resolved.size else None,
            "seed_sd_by_config": {CONFIG_A_ID: _curve_seed_sd(vals_a), CONFIG_B_ID: _curve_seed_sd(vals_b)},
            "method": POOLED_SCALE_BOOTSTRAP_NOTE,
            "censoring": CENSORED_SHIFT_INTERVAL_NOTE,
        },
        "admissible_shift_range": admissible,
        "residual_to_seed_variance": _residual_to_seed_variance(point, vals_a, vals_b),
    }
    offset = {
        "offset_bits_per_res": point["curve_slope_per_ln_P"] * d_hat if d_hat is not None else None,
        "note": SUPPLY_OFFSET_ALIASING_NOTE,
    }
    receipt: dict[str, Any] = {
        "schema": SUPPLY_COLLAPSE_RECEIPT_SCHEMA,
        "experiment": EXPERIMENT_SUPPLY_COLLAPSE,
        "evaluated_at_utc": _now_utc(),
        "evaluated_at_git_commit": resolve_git_head_commit(CODE_ROOT),
        "m_superfamilies": m_ref,
        "reference_config_id": CONFIG_A_ID,
        "config_id": CONFIG_B_ID,
        "observable": PRIMARY_OBSERVABLE,
        "statistic": "horizontal_log_shift",
        "reading": _supply_collapse_reading(prediction, shift, offset, runs[CONFIG_B_ID]),
        "prediction": prediction,
        "delta_null": 0.0,
        "shift": shift,
        "delta_hat_minus_delta_pred": _difference(d_pred),
        "delta_hat_minus_delta_null": _difference(0.0),
        "vertical_offset_equivalent": offset,
        "collapse": {
            "c_epoch": e_pred if d_pred is not None else None,
            **_supply_collapse_rmsd(
                {CONFIG_A_ID: (p_a, means_a), CONFIG_B_ID: (p_b, means_b)},
                {cid: c_of[cid][e_pred] for cid in SUPPLY_CONFIG_IDS} if d_pred is not None else None,
            ),
        },
        "calibration": {
            "configs": {
                cid: {
                    "source": rec["source"],
                    "complete": rec["complete"],
                    "epochs": int(rec["epochs"]),
                    "latest_epoch": int(rec["trajectory"][-1]["epoch"]),
                    "d_rand_tokens": int(rec["d_rand_tokens"]),
                    "P_total": int(rec["parameter_counts"]["n_params_total"]),
                }
                for cid, rec in usable.items()
            },
            "unusable": unusable,
            "not_found": [cid for cid in SUPPLY_CONFIG_IDS if cid not in records],
            "H_ref": supply["H_ref"] if supply is not None else None,
            "H_ref_source": supply["H_ref_source"] if supply is not None else None,
            "trajectory": [
                {
                    "epoch": epoch,
                    "c_tot_t": {cid: c_of[cid].get(epoch) for cid in c_of},
                    "log_ratio_c_B_over_c_A": _log_ratio(epoch),
                }
                for epoch in sorted(set().union(*c_of.values()))
            ],
        },
        "natural_runs": runs,
    }
    write_json_with_sha256(Path(output_receipt_json).resolve(), receipt)
    return receipt


# --------------------------------------------------------------------------- #
# 7. Common-Core Holdout of the Demand Diversity Matrix (supplementary, inference only)
# --------------------------------------------------------------------------- #


class NotFinalCheckpointError(RuntimeError):
    """The kept weights of a run are not the state its receipt was evaluated from."""


def common_core_receipt_path(out_dir: Path | str, run_id: str) -> Path:
    return Path(out_dir).resolve() / COMMON_CORE_HOLDOUT_DIRNAME / f"{run_id}.json"


def evaluate_common_core_holdout(
    run_id: str,
    out_dir: Path | str,
    *,
    bundle: ProspectiveNaturalBundle,
    core_m: int = COMMON_CORE_M,
    registered_runs_dir: Path | str | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Score the final weights of one finished natural-data run on the common-core holdout (inference only).

    `out_dir` is the worker output directory of the training that produced the weights (`runs/<run_id>.json`,
    `checkpoints/<run_id>/ckpt_latest.pt`). The model is rebuilt as the run built it and read out twice with
    the run's registered readout: on the run's own splits, which reproduces the receipt when the weights are
    the trained ones (the differences are recorded, not gated), and with the unseen-homolog split of tier
    `core_m` in place of the run's own, so that runs of every M are compared on one test set under the same
    masking seeds, the same unseen-fold temperature and the same `log2(20)` reference. Weights that are not
    the final state of the run are refused (`NotFinalCheckpointError`). With `registered_runs_dir`, for a
    retrained run, the difference of this training's receipt from the registered receipt of the same run id
    is recorded when that receipt exists. Writes `common_core_holdout/<run_id>.json` under `out_dir`.
    """
    out_root = Path(out_dir).resolve()
    runs_dir = out_root / "runs"
    if not is_prospective_run_completed(runs_dir, run_id):
        raise RuntimeError(f"No finished run receipt for {run_id!r} in {runs_dir}")
    receipt_path = runs_dir / f"{run_id}.json"
    run_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    run_spec = ProspectiveRunSpec.from_dict(run_receipt["run_spec"])
    if is_bpe_config(run_spec.config_id):
        raise RuntimeError(f"The common-core evaluation covers residue-vocabulary configurations, not {run_spec.config_id!r}")

    # The final checkpoint is the only one that has seen every token the receipt reports
    ckpt_path = out_root / "checkpoints" / run_id / "ckpt_latest.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    expected = {
        "run_id": run_id,
        "config_sha256": str(run_receipt["provenance"]["config_sha256"]),
        "realized_tokens_seen": int(run_receipt["realized_tokens_seen"]),
    }
    found = {key: ckpt.get(key) for key in expected}
    if found != expected:
        raise NotFinalCheckpointError(
            f"{ckpt_path} is not the final state of run {run_id!r}: the checkpoint records {found}, the receipt {expected}"
        )

    ctx: DistributedContext = setup_distributed(device=device)
    stores = bundle.load_tier_stores(run_spec.m_superfamilies, eval_max_sequences=run_spec.eval_max_sequences)
    backbone, _, _ = _build_natural_run_model(run_spec, stores["train"], tokenizer=None, device=ctx.device)
    backbone.load_state_dict(ckpt["model_state_dict"], strict=True)
    own = _registered_run_readout(run_spec, backbone, stores, tokenizer=None, ctx=ctx)
    if int(run_spec.m_superfamilies) == int(core_m):
        core = own
    else:
        core_holdout = bundle.load_tier_stores(core_m, eval_max_sequences=run_spec.eval_max_sequences)["unseen_homolog"]
        core = _registered_run_readout(run_spec, backbone, {**stores, "unseen_homolog": core_holdout}, tokenizer=None, ctx=ctx)

    reproduction: dict[str, Any] | None = None
    if registered_runs_dir is not None:
        registered_dir = Path(registered_runs_dir).resolve()
        if is_prospective_run_completed(registered_dir, run_id):
            registered_path = registered_dir / f"{run_id}.json"
            registered = json.loads(registered_path.read_text(encoding="utf-8"))
            reproduction = {
                "registered_receipt_sha256": sha256_file(registered_path),
                "retrained_minus_registered": {
                    key: float(run_receipt[key]) - float(registered[key]) for key in COMMON_CORE_METRICS
                },
            }
    receipt: dict[str, Any] = {
        "schema": COMMON_CORE_HOLDOUT_RECEIPT_SCHEMA,
        "evaluated_at_utc": _now_utc(),
        "run_id": run_id,
        "experiment": canonicalize_experiment_name(str(run_receipt["experiment"])),
        "config_id": str(run_receipt["config_id"]),
        "scale_id": str(run_receipt["scale_id"]),
        "seed": int(run_receipt["seed"]),
        "m_superfamilies": int(run_receipt["m_superfamilies"]),
        "parameter_counts": run_receipt["parameter_counts"],
        "common_core_m_superfamilies": int(core_m),
        "run_receipt_sha256": sha256_file(receipt_path),
        "checkpoint": {
            "global_step": int(ckpt["global_step"]),
            "realized_tokens_seen": int(ckpt["realized_tokens_seen"]),
        },
        "evaluation_world_size": int(ctx.world_size),
        "common_core": {
            **{key: float(core[key]) for key in COMMON_CORE_METRICS},
            "n_sequences": int(core["splits"]["unseen_homolog"]["n_sequences"]),
            "total_residues": int(core["splits"]["unseen_homolog"]["total_residues"]),
        },
        "own_holdout": {
            "receipt": {key: float(run_receipt[key]) for key in COMMON_CORE_METRICS},
            "rescored_minus_receipt": {key: float(own[key]) - float(run_receipt[key]) for key in COMMON_CORE_METRICS},
        },
        "reproduction": reproduction,
    }
    if ctx.rank == 0:
        write_json_with_sha256(common_core_receipt_path(out_root, run_id), receipt)
    if ctx.is_distributed:
        dist.barrier()
    return receipt


def evaluate_common_core_holdouts(
    out_dir: Path | str,
    *,
    bundle_dir: Path | str,
    core_m: int = COMMON_CORE_M,
    registered_runs_dir: Path | str | None = None,
    run_ids: Sequence[str] | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """`evaluate_common_core_holdout` for the finished runs under `out_dir` (all, or `run_ids`) that lack their
    common-core receipt. Runs without kept weights and refused checkpoints are listed and do not stop the rest;
    the status is `refused` when any checkpoint was refused."""
    out_root = Path(out_dir).resolve()
    runs_dir = out_root / "runs"
    bundle = ProspectiveNaturalBundle(bundle_dir)
    wanted = (
        [str(rid) for rid in run_ids]
        if run_ids
        else sorted(p.stem for p in runs_dir.glob("*.json") if is_prospective_run_completed(runs_dir, p.stem))
    )
    evaluated: list[str] = []
    already_evaluated: list[str] = []
    without_kept_weights: list[str] = []
    refused: dict[str, str] = {}
    for rid in wanted:
        if common_core_receipt_path(out_root, rid).is_file():
            already_evaluated.append(rid)
        elif not (out_root / "checkpoints" / rid / "ckpt_latest.pt").is_file():
            without_kept_weights.append(rid)
        else:
            try:
                evaluate_common_core_holdout(
                    rid, out_root, bundle=bundle, core_m=core_m, registered_runs_dir=registered_runs_dir, device=device
                )
                evaluated.append(rid)
            except NotFinalCheckpointError as exc:
                refused[rid] = str(exc)
    return {
        "status": "refused" if refused else "ok",
        "evaluated": evaluated,
        "already_evaluated": already_evaluated,
        "without_kept_weights": without_kept_weights,
        "refused": refused,
    }


COMMON_CORE_SHIFT_CONVENTION: str = (
    "y_core(P) = y_M(P e^delta): the curve of M is the reference and the common-core tier's curve is shifted "
    "onto it, so delta > 0 when M needs more capacity for the same reusable gain. The K_reuse law predicts "
    "delta = ln[K_reuse(M) / K_reuse(M_core)]; delta = 0 is no capacity shift."
)
COMMON_CORE_ALIASING_NOTE: str = (
    "A capacity shift and a capacity-independent offset (at fixed D a larger M leaves fewer training sequences "
    "per common-core family) both lower the common-core gain of M. They differ only where the common-core "
    "tier's curve bends: on a curve that is linear in ln P a shift delta is a constant offset of delta x slope, "
    "the offset trend is flat under both, and delta_hat absorbs any offset as offset / slope. Read the measured "
    "trend against the slope the law predicts on the same tiers (computed from the tier means of the "
    "common-core tier's curve), not against zero."
)


def _require_receipt_paths(directory: Path | str, pattern: str, what: str) -> list[Path]:
    """The `pattern` files of one input directory, which must exist and hold at least one.

    A directory that is missing, is not a directory, or holds nothing matching is an error and never an
    empty contribution. Analyses here take their input directories one at a time and check only that the
    receipts found in total are not empty, so a mistyped path among several would otherwise reduce the
    sample in silence and the reading would be computed from whatever happened to be there. The two cases
    call for different actions and raise different errors: a path that is not a directory is a mistake in
    the command (`NotADirectoryError`); a directory holding no matching receipt is a state, nothing written
    there yet (`RuntimeError`).
    """
    root = Path(directory).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"No directory of {what}s at {root}")
    paths = sorted(root.glob(pattern))
    if not paths:
        raise RuntimeError(f"No {what} matching {pattern} in {root}: nothing has been written there yet")
    return paths


def _load_common_core_receipts(common_core_dirs: Sequence[Path | str]) -> list[dict[str, Any]]:
    by_run: dict[str, dict[str, Any]] = {}
    for directory in common_core_dirs:
        for path in _require_receipt_paths(directory, "*.json", "common-core receipt"):
            rec = _require_schema(json.loads(path.read_text(encoding="utf-8")), path, COMMON_CORE_HOLDOUT_RECEIPT_SCHEMA)
            if str(rec["run_id"]) in by_run:
                raise RuntimeError(f"More than one common-core receipt for run {rec['run_id']!r} in {list(common_core_dirs)}")
            by_run[str(rec["run_id"])] = rec
    return [by_run[rid] for rid in sorted(by_run)]


def _fmt_interval(interval: Sequence[float | None] | None, spec: str) -> str:
    """An interval for a reading; an end that is `None` is open, which a censored shift interval can be."""
    if interval is None:
        return "no interval"
    lo, hi = ("unbounded" if b is None else f"{b:{spec}}" for b in interval)
    return f"95% [{lo}, {hi}]"


COMMON_CORE_DETECTABLE_NOTE: str = (
    "Beside every offset (per tier, the mean over tiers, and the mean over the tiers where the K_reuse law predicts "
    "one): its standard error from seed noise, each curve's pooled seed variance over the cell's seed count; the "
    "offsets two and three standard errors from zero, of which an effect of exactly that size reaches that "
    "significance half the time (an 80% chance takes about 1.28 times the three-standard-error size); the law's "
    "offset in standard errors where the law predicts one; and the equal seed count per cell at which the law's "
    "offset would be three standard errors. Seed noise only: a comparison whose two curves come from different "
    "training protocols also carries the protocol difference."
)


def _detectable_offset(variance_per_seed: float, variance: float, law: float | None) -> dict[str, Any]:
    """`COMMON_CORE_DETECTABLE_NOTE` for an offset of seed variance `variance`, which with one seed per cell would
    be `variance_per_seed`."""
    se = math.sqrt(variance)
    return {
        "se": se,
        "detectable_2se": 2.0 * se,
        "detectable_3se": 3.0 * se,
        "law_offset_in_se": law / se if law is not None else None,
        "seeds_per_cell_for_law_offset_at_3se": math.ceil(9.0 * variance_per_seed / law**2) if law else None,
    }


def _common_core_comparison(
    m_val: int,
    core_m: int,
    cells: Sequence[Mapping[str, Any]],
    core_cells: Sequence[Mapping[str, Any]],
    *,
    law_delta: float,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Common-core reusable gain of tier M against the common-core tier: per-capacity offsets, their trend
    with `ln P`, and the horizontal log-shift, each beside what the K_reuse law predicts. Every interval comes
    from one set of joint draws of the two curves' tier means (`POOLED_SCALE_BOOTSTRAP_NOTE`)."""
    m_p, m_vals = _curve_of_cells(cells)
    core_p, core_vals = _curve_of_cells(core_cells)
    m_means = np.asarray([float(v.mean()) for v in m_vals], dtype=np.float64)
    core_means = np.asarray([float(v.mean()) for v in core_vals], dtype=np.float64)
    core_index = {str(c["scale_id"]): j for j, c in enumerate(core_cells)}
    pairs = [(i, core_index[str(c["scale_id"])]) for i, c in enumerate(cells) if str(c["scale_id"]) in core_index]
    i_m, i_core = [i for i, _ in pairs], [j for _, j in pairs]
    scale_ids = [str(cells[i]["scale_id"]) for i in i_m]
    differing = [str(cells[i]["scale_id"]) for i, j in pairs if m_p[i] != core_p[j]]
    if differing:
        raise RuntimeError(f"P_total differs between M={m_val} and M={core_m} at capacity tiers {differing}")
    log_p = np.log(np.asarray([m_p[i] for i in i_m], dtype=np.float64))
    offsets = m_means[i_m] - core_means[i_core]

    m_draws = _tier_mean_draws(m_vals, n_draws=n_bootstrap, rng=rng)
    core_draws = _tier_mean_draws(core_vals, n_draws=n_bootstrap, rng=rng)
    boot = m_draws[:, i_m] - core_draws[:, i_core] if m_draws is not None and core_draws is not None else None

    # What the law predicts at each tier: the common-core tier's curve read at P e^-delta, minus its value at P
    predicted: list[float | None] = [None] * len(pairs)
    if core_cells:
        core_log_p = np.log(np.asarray(core_p, dtype=np.float64))
        core_iso = isotonic_non_decreasing(core_means)
        for t, (x, j) in enumerate(zip(log_p - float(law_delta), i_core)):
            if core_log_p[0] <= x <= core_log_p[-1]:
                predicted[t] = float(np.interp(x, core_log_p, core_iso) - core_means[j])

    def _slope(idx: Sequence[int], values: np.ndarray) -> np.ndarray | None:
        """Least-squares slope per unit `ln P` over the tiers `idx` of `values[..., tier]`."""
        if len(idx) < 2:
            return None
        x = log_p[list(idx)] - log_p[list(idx)].mean()
        return values[..., list(idx)] @ (x / float(x @ x))

    all_idx = list(range(len(pairs)))
    law_idx = [t for t in all_idx if predicted[t] is not None]
    slope = _slope(all_idx, offsets)
    slope_boot = _slope(all_idx, boot) if boot is not None else None
    law_slope = _slope(law_idx, np.asarray([np.nan if v is None else v for v in predicted], dtype=np.float64))
    measured_on_law_tiers = _slope(law_idx, offsets)
    trend = {
        "slope_per_ln_P": float(slope) if slope is not None else None,
        "interval95": _pi95(slope_boot) if slope_boot is not None else None,
        "predicted_by_law": {
            "scale_ids": [scale_ids[t] for t in law_idx],
            "slope_per_ln_P": float(law_slope) if law_slope is not None else None,
            "measured_slope_on_these_tiers": float(measured_on_law_tiers) if measured_on_law_tiers is not None else None,
        },
    }

    m_n, core_n = [v.size for v in m_vals], [v.size for v in core_vals]
    point = estimate_horizontal_log_shift(m_p, m_means, core_p, core_means, ref_n_seeds=m_n, n_seeds=core_n)
    draws = _log_shift_draws(m_p, m_draws, m_n, core_p, core_draws, core_n) if boot is not None else None
    censored = _censored_shift_interval(draws)
    d_hat = point["delta_hat"]
    interval = censored["interval95"] if d_hat is not None else None
    admissible = admissible_log_shift_range(m_p, core_p) if len(m_p) >= 2 and core_p else None

    def _covers(reference: float) -> bool | None:
        """`None` when the estimator could not have returned the reference value, so a miss is no evidence."""
        if _beyond_admissible_end(admissible, reference) is not None:
            return None
        return _interval_covers(interval, reference)

    shift = {
        **point,
        "interval95": interval,
        "n_unresolved_draws": censored["n_unresolved_draws"],
        "pinned_fraction": censored["pinned_fraction"],
        "censoring": CENSORED_SHIFT_INTERVAL_NOTE,
        "admissible_shift_range": admissible,
        "residual_to_seed_variance": _residual_to_seed_variance(point, m_vals, core_vals),
        "predicted_by_law": float(law_delta),
        "interval_covers": {"law": _covers(float(law_delta)), "no_shift": _covers(0.0)},
        "beyond_admissible_end": {
            "law": _beyond_admissible_end(admissible, float(law_delta)),
            "no_shift": _beyond_admissible_end(admissible, 0.0),
        },
    }
    mean_offset = float(offsets.mean()) if pairs else None

    # Detectable sizes from each curve's pooled seed variance
    sd_m, sd_core = (_curve_seed_sd(vals)["sd"] for vals in (m_vals, core_vals))
    tier_var = [sd_m**2 / m_vals[i].size + sd_core**2 / core_vals[j].size for i, j in pairs] if sd_m and sd_core else None

    def _mean_detectable(idx: Sequence[int]) -> dict[str, Any] | None:
        if tier_var is None or not idx:
            return None
        law = float(np.mean([predicted[t] for t in idx])) if all(predicted[t] is not None for t in idx) else None
        return _detectable_offset((sd_m**2 + sd_core**2) / len(idx), sum(tier_var[t] for t in idx) / len(idx) ** 2, law)

    mean_detectable = _mean_detectable(all_idx)
    law_tiers_mean = {
        "scale_ids": [scale_ids[t] for t in law_idx],
        "offset_bits_per_res": float(offsets[law_idx].mean()) if law_idx else None,
        "offset_predicted_by_law": float(np.mean([predicted[t] for t in law_idx])) if law_idx else None,
        "detectable": _mean_detectable(law_idx),
    }

    head = f"M={m_val} against M={core_m} on the common-core holdout"
    if not pairs:
        reading = f"{head}: no capacity tier has receipts for both."
    else:
        reading = f"{head}: reusable gain differs by {mean_offset:+.4f} bits/res on average over {len(pairs)} tiers"
        if slope is not None:
            reading += f"; the difference changes by {float(slope):+.4f} per unit ln P"
            lo_hi = trend["interval95"]
            if lo_hi is not None:
                if _interval_covers(lo_hi, 0.0):
                    words = "no resolved change with capacity"
                else:
                    words = ("shrinking" if float(slope) * mean_offset < 0.0 else "growing") + " in magnitude towards large P"
                reading += f" ({_fmt_interval(lo_hi, '+.4f')}), {words}"
            if law_slope is not None:
                reading += (
                    f" (the K_reuse law predicts {float(law_slope):+.4f} over the {len(law_idx)} tiers it covers, "
                    f"measured there {float(measured_on_law_tiers):+.4f})"
                )
        if d_hat is not None:
            reading += f". Horizontal shift delta_hat = {d_hat:+.3f} ({_fmt_interval(interval, '+.3f')})"
        else:
            reading += f". Horizontal shift unresolved ({point['reason']})"
        reading += f" against {float(law_delta):+.3f} from the K_reuse law and 0 for no capacity shift."
        if shift["residual_to_seed_variance"] is not None:
            reading += (
                f" The tier means scatter about the fitted curve with {shift['residual_to_seed_variance']:.1f} times "
                f"the seed variance; the shift interval carries seed noise only."
            )
        if boot is None:
            reading += " No intervals: one of the two curves has no capacity tier with two seeds."
        if mean_detectable is not None:
            per_tier = [3.0 * math.sqrt(v) for v in tier_var]
            reading += (
                f" Three standard errors of seed noise are {min(per_tier):.4f} to {max(per_tier):.4f} bits/res per tier "
                f"and {mean_detectable['detectable_3se']:.4f} for the mean"
            )
            law_mean = law_tiers_mean["detectable"]
            if law_mean is not None and law_mean["law_offset_in_se"] is not None:
                reading += (
                    f"; the law's mean offset over the {len(law_idx)} tiers it covers, "
                    f"{law_tiers_mean['offset_predicted_by_law']:+.4f}, is {law_mean['law_offset_in_se']:+.1f} standard errors"
                )
            reading += "."
    return {
        "m_superfamilies": int(m_val),
        "reading": reading,
        "seed_sd": {"m": _curve_seed_sd(m_vals), "common_core_m": _curve_seed_sd(core_vals)},
        "tiers": [
            {
                "scale_id": scale_ids[t],
                "P_total": float(m_p[i]),
                "n_seeds": {"m": int(m_vals[i].size), "common_core_m": int(core_vals[j].size)},
                "offset_bits_per_res": float(offsets[t]),
                "interval95": _pi95(boot[:, t]) if boot is not None else None,
                "offset_predicted_by_law": predicted[t],
                "detectable": _detectable_offset(sd_m**2 + sd_core**2, tier_var[t], predicted[t]) if tier_var else None,
            }
            for t, (i, j) in enumerate(pairs)
        ],
        "mean_offset": {
            "offset_bits_per_res": mean_offset,
            "interval95": _pi95(boot.mean(axis=1)) if boot is not None and pairs else None,
            "detectable": mean_detectable,
        },
        "law_tiers_mean_offset": law_tiers_mean,
        "offset_trend": trend,
        "shift": shift,
    }


def analyze_common_core_holdout(
    common_core_dirs: Sequence[Path | str],
    output_json: Path | str,
    *,
    frozen_demand_json: Path | str | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compare the demand matrix across M on the common-core holdout, from whatever receipts exist.

    Per M other than the common-core tier: the offset of the common-core reusable gain at every capacity tier,
    the least-squares trend of that offset with `ln P`, and the horizontal log-shift between the two curves
    (`estimate_horizontal_log_shift`), each with its interval (`POOLED_SCALE_BOOTSTRAP_NOTE`) and beside the
    prediction of the published `K_reuse(M)` law recorded in the committed demand predictions. The trend
    separates a capacity shift from a capacity-independent offset only where the common-core tier's curve
    bends (`COMMON_CORE_ALIASING_NOTE`). A supplementary measurement with no gate and no verdict: it reads the
    frozen demand file for the law and the run ids of the registered design (receipts of other runs, such as
    the excluded ones, are listed and left out) and does not enter the registered demand evaluation.
    """
    demand_path = Path(frozen_demand_json) if frozen_demand_json is not None else CODE_ROOT / FROZEN_DEMAND_REL_PATH
    demand = _require_schema(json.loads(demand_path.read_text(encoding="utf-8")), demand_path, FROZEN_DEMAND_PREDICTION_SCHEMA)
    prior, design = demand["published_prior"], demand["blind_design"]
    registered = {str(rid) for cells in demand["calibration_cells"].values() for c in cells for rid in c["run_ids"]} | {
        _demand_blind_run_id(int(m), t, sd) for m in design["m_tiers"] for t in design["tiers"] for sd in design["seeds_by_tier"][t]
    }
    found = _load_common_core_receipts(common_core_dirs)
    receipts = [r for r in found if str(r["run_id"]) in registered]
    if not receipts:
        raise RuntimeError(f"No common-core receipts of the registered design in {[str(d) for d in common_core_dirs]}")
    core_ms = sorted({int(r["common_core_m_superfamilies"]) for r in receipts})
    if len(core_ms) != 1:
        raise RuntimeError(f"Common-core receipts were scored on more than one holdout tier: {core_ms}")
    core_m = core_ms[0]
    cells_by_m = _cells_from_receipts(
        [
            {
                **{key: rec[key] for key in ("run_id", "m_superfamilies", "scale_id", "seed", "parameter_counts")},
                "delta_h_shared_cal": rec["common_core"]["delta_h_shared_cal"],
                "delta_h_family": rec["common_core"]["delta_h_family"],
            }
            for rec in receipts
        ]
    )
    other_m = sorted(m for m in cells_by_m if m != core_m)
    law = {m: float(d) for m, d in zip(other_m, _prior_log_k_reuse(prior, other_m) - _prior_log_k_reuse(prior, [core_m]))}
    by_m = {
        str(m): _common_core_comparison(
            m,
            core_m,
            cells_by_m[m],
            cells_by_m.get(core_m, []),
            law_delta=law[m],
            n_bootstrap=n_bootstrap,
            rng=np.random.default_rng([int(bootstrap_seed), int(m)]),
        )
        for m in other_m
    }
    reproduced = [r["reproduction"] for r in receipts if r["reproduction"] is not None]
    analysis: dict[str, Any] = {
        "schema": COMMON_CORE_ANALYSIS_SCHEMA,
        "experiment": EXPERIMENT_DEMAND_MATRIX,
        "analyzed_at_utc": _now_utc(),
        "analyzed_at_git_commit": resolve_git_head_commit(CODE_ROOT),
        "config_id": str(design["global"]["config_id"]),
        "common_core_m_superfamilies": core_m,
        "observable": PRIMARY_OBSERVABLE,
        "shift_convention": COMMON_CORE_SHIFT_CONVENTION,
        "aliasing_note": COMMON_CORE_ALIASING_NOTE,
        "reading": [by_m[str(m)]["reading"] for m in other_m],
        "K_reuse_law": {
            "frozen_demand_sha256": sha256_file(demand_path),
            **{key: float(prior[key]) for key in ("K_shared_bits", "A_bits", "alpha")},
            "log_shift_by_m": {str(m): law[m] for m in other_m},
        },
        "by_m": by_m,
        "bootstrap": {
            "n_draws": int(n_bootstrap),
            "rng_seed": int(bootstrap_seed),
            "method": POOLED_SCALE_BOOTSTRAP_NOTE,
        },
        "detectable_effect": COMMON_CORE_DETECTABLE_NOTE,
        "n_runs_by_m": {str(m): sum(len(c["seeds"]) for c in cells_by_m[m]) for m in sorted(cells_by_m)},
        "outside_registered_design": sorted(str(r["run_id"]) for r in found if str(r["run_id"]) not in registered),
        "cells": {str(m): cells_by_m[m] for m in sorted(cells_by_m)},
        "reload_check": {
            "n_runs": len(receipts),
            "max_abs_rescored_minus_receipt": {
                key: max(abs(float(r["own_holdout"]["rescored_minus_receipt"][key])) for r in receipts)
                for key in COMMON_CORE_METRICS
            },
        },
        "reproduction": {
            "n_retrained_runs_with_registered_receipt": len(reproduced),
            "max_abs_retrained_minus_registered": (
                {key: max(abs(float(r["retrained_minus_registered"][key])) for r in reproduced) for key in COMMON_CORE_METRICS}
                if reproduced
                else None
            ),
        },
    }
    write_json_with_sha256(Path(output_json).resolve(), analysis)
    return analysis


__all__ = [
    "ACCEPTED_BUNDLE_SCHEMAS",
    "ACCEPTED_FROZEN_DEMAND_SCHEMAS",
    "ACCEPTED_RUN_RECEIPT_SCHEMAS",
    "ALLOWED_PHASES",
    "ALL_PROSPECTIVE_CONFIG_IDS",
    "BUNDLE_SCHEMA",
    "CANONICAL_PHASES",
    "COMMON_CORE_ANALYSIS_SCHEMA",
    "COMMON_CORE_DETECTABLE_NOTE",
    "COMMON_CORE_HOLDOUT_DIRNAME",
    "COMMON_CORE_HOLDOUT_RECEIPT_SCHEMA",
    "COMMON_CORE_M",
    "CONFIG_A_ID",
    "CONFIG_B_ID",
    "CONFIG_C_MLM15_ID",
    "CONFIG_C_MLM40_ID",
    "DEFAULT_BPE_VOCAB_SIZE",
    "DEFAULT_D_RAND_TOKENS",
    "DEFAULT_EVAL_DRAWS",
    "DEFAULT_MULTI_SEED_TIERS",
    "DEFAULT_PROSPECTIVE_SEEDS",
    "DEFAULT_REALIZED_TOKENS",
    "DEFAULT_TARGET_D_TOKENS",
    "DEFAULT_TARGET_EPOCHS",
    "DEMAND_ALL_M_TIERS",
    "DEMAND_BLIND_M_TIERS",
    "DEMAND_BLIND_RECEIPT_SCHEMA",
    "DEMAND_CALIBRATION_M_TIERS",
    "EXPERIMENT_DEMAND_MATRIX",
    "EXPERIMENT_PREQUENTIAL_PROBE",
    "EXPERIMENT_SUPPLY_COLLAPSE",
    "FROZEN_DEMAND_PREDICTION_SCHEMA",
    "FROZEN_DEMAND_REL_PATH",
    "LEGACY_EXP1_BUNDLE_SCHEMA",
    "LEGACY_PHASE_EXP1_STAGE1",
    "LEGACY_PHASE_EXP1_STAGE2",
    "LEGACY_PHASE_EXP2_BLIND_BC",
    "LEGACY_PHASE_EXP2_CALIBRATE_A",
    "LEGACY_PHASE_EXP2_STAGE1",
    "LEGACY_PHASE_EXP2_STAGE2",
    "PHASE_BLIND",
    "PHASE_CALIBRATION",
    "PHASE_MEASUREMENT",
    "POOLED_SCALE_BOOTSTRAP_NOTE",
    "PROSPECTIVE_CAPACITY_TIERS",
    "PROSPECTIVE_NOMINAL_PARAMS",
    "PROSPECTIVE_QUEUE_SCHEMA",
    "PROSPECTIVE_RUN_RECEIPT_SCHEMA",
    "RANDOM_SUPPLY_CALIBRATION_SCHEMA",
    "SUPPLY_CALIBRATION_EPOCHS",
    "SUPPLY_CALIBRATION_SCALE_ID",
    "SUPPLY_COLLAPSE_RECEIPT_SCHEMA",
    "SUPPLY_CONFIG_IDS",
    "SUPPLY_POOL_TOKENS_PER_PARAM",
    "ProspectiveNaturalBundle",
    "ProspectiveRunSpec",
    "ProspectiveSequenceModel",
    "NotFinalCheckpointError",
    "admissible_log_shift_range",
    "analyze_common_core_holdout",
    "bootstrap_horizontal_log_shift",
    "bootstrap_threshold_capacities",
    "build_fixed_d_demand_bundles",
    "build_prospective_config_model",
    "build_prospective_model",
    "calibrate_pure_random_supply",
    "canonicalize_experiment_name",
    "canonicalize_prospective_phase",
    "classify_demand_verdict",
    "collect_aa20_split_masked_logits",
    "collect_bpe_split_unified_aa20_logits",
    "common_core_receipt_path",
    "compute_bpe_single_residue_20aa_logprobs",
    "count_prospective_parameters",
    "deterministic_residue_15pct_mask",
    "enforce_prospective_phase_and_blind_gate",
    "estimate_horizontal_log_shift",
    "evaluate_common_core_holdout",
    "evaluate_common_core_holdouts",
    "evaluate_demand_blind",
    "evaluate_logits_at_fixed_temperature",
    "evaluate_supply_collapse",
    "evaluate_unified_three_tier_readout",
    "execute_prospective_run",
    "fit_demand_models",
    "freeze_demand_predictions",
    "is_bpe_config",
    "is_prospective_run_completed",
    "isotonic_non_decreasing",
    "load_random_supply_records",
    "load_published_demand_prior",
    "parse_nominal_params",
    "queue_demand_blind_specs",
    "queue_demand_calibration_specs",
    "queue_supply_collapse_specs",
    "run_prospective_worker_queue",
    "solve_prospective_config_architecture",
    "supply_constants_from_trajectories",
    "supply_trajectory_epoch_grid",
    "threshold_capacity",
    "total_variation_distance",
    "verify_frozen_prediction_committed",
    "verify_shipped_frozen_prediction",
]
