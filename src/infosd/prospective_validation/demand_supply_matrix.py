"""Prospective Blind-Validation Suite for InfoSD Demand Scaling & Supply Data Collapse.

Implements two strictly pre-registered prospective blind-prediction experiments:
  1. Demand Diversity Matrix — Fixed-D (D = 64,000,000 deduplicated true AA residues) Superfamily Diversity
     M x Capacity P Blind Matrix:
       - Calibration Phase: M in {512, 1024, 2048} across P in {8M, 20M, 50M, 125M, 300M}
         trained for 14 epochs (896,000,000 realized non-padding AA residues).
       - Pre-Registration Freeze: Fits Hill saturation of total reusable gain
         delta_h_shared_cal + delta_h_family (= log2(20) - L_H_cal, with L_H_cal = L_H(T_F_star))
         to extract P_90(M) (and cross-check P_85(M)), fits InfoSD sublinear demand scaling
         P_90(M) = p_shared + a * M^alpha (= [K_shared + A * M^alpha] / c(14)), and commits
         frozen_demand_predictions.json (+ .sha256) to Git HEAD before blind runs.
       - Blind Phase: M in {4096, 8192}, blocked by hard Git HEAD + SHA-256 verification.
  2. Supply Data Collapse — Fixed-Corpus Varying Per-Parameter Supply c(14) Blind Test & Zero-Refit Collapse:
       - Config A (config_a_dense_attnres_mlm15): High c_A(14) — Dense Block AttnRes (V=20) + MLM-15%.
       - Config B (config_b_engram2x_mlm15): Medium c_B(14) — Block AttnRes + 2x Engram + MLM-15%.
       - Config C (config_c_bpe4096_mlm40 / config_c_bpe4096_mlm15): Low c_C(14) — Block AttnRes +
         bpe4096 static subword vocabulary + MLM-40% (or MLM-15%).
       - Unified Readout Invariant: All 3 configs (including bpe4096 Config C) are evaluated on F
         and H under the exact same 16 deterministic 15% single-residue AA20 masks and unseen-fold
         convex scalar temperature T_F_star.
       - Pure-Random Calibration & Zero-Free-Parameter Collapse: Calibrates c_j(14) on a frozen
         pure-random AA20 pool with zero natural data, freezes P_hat_{90,j} = [c_A(14)/c_j(14)] P_{90,A}
         in Git HEAD before running Configs B & C on natural data, and evaluates zero-refit data
         collapse along eta(14) = c_j(14) * P_total / K_reuse.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
import contextlib
from dataclasses import dataclass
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
    assert_no_forbidden_infra_strings,
    slugify_token,
)
from ..core.notation import compute_supply_demand_ledger, stamp_infosd_primary_keys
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
EXP1_BUNDLE_SCHEMA: str = BUNDLE_SCHEMA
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
LEGACY_RANDOM_SUPPLY_CALIBRATION_SCHEMA: str = "infosd_pure_random_supply_calibration"
ACCEPTED_RANDOM_SUPPLY_SCHEMAS: frozenset[str] = frozenset(
    {
        RANDOM_SUPPLY_CALIBRATION_SCHEMA,
        LEGACY_RANDOM_SUPPLY_CALIBRATION_SCHEMA,
        "infosd_exp2_random_supply_calibration",
    }
)

FROZEN_SUPPLY_PREDICTION_SCHEMA: str = "infosd_frozen_supply_predictions"
ACCEPTED_FROZEN_SUPPLY_SCHEMAS: frozenset[str] = frozenset(
    {FROZEN_SUPPLY_PREDICTION_SCHEMA, "infosd_exp2_frozen_supply_predictions"}
)
SUPPLY_COLLAPSE_RECEIPT_SCHEMA: str = "infosd_supply_collapse_validation_receipt"

DEMAND_CALIBRATION_M_TIERS: tuple[int, ...] = (512, 1024, 2048)
DEMAND_BLIND_M_TIERS: tuple[int, ...] = (4096, 8192)
DEMAND_ALL_M_TIERS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
EXP1_CALIBRATION_M_TIERS: tuple[int, ...] = DEMAND_CALIBRATION_M_TIERS
EXP1_BLIND_M_TIERS: tuple[int, ...] = DEMAND_BLIND_M_TIERS
EXP1_ALL_M_TIERS: tuple[int, ...] = DEMAND_ALL_M_TIERS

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

EXPERIMENT_DEMAND_MATRIX: str = "demand_diversity_matrix"
EXPERIMENT_SUPPLY_COLLAPSE: str = "supply_data_collapse"

PHASE_CALIBRATION: str = "calibration"
PHASE_BLIND: str = "blind"
CANONICAL_PHASES: tuple[str, str] = (PHASE_CALIBRATION, PHASE_BLIND)

# Legacy constant aliases pointing to canonical phase names
PHASE_EXP1_STAGE1: str = PHASE_CALIBRATION
PHASE_EXP1_STAGE2: str = PHASE_BLIND
PHASE_EXP2_STAGE1: str = PHASE_CALIBRATION
PHASE_EXP2_STAGE2: str = PHASE_BLIND

LEGACY_PHASE_EXP1_STAGE1: str = "stage1_calibrate"
LEGACY_PHASE_EXP1_STAGE2: str = "stage2_blind"
LEGACY_PHASE_EXP2_CALIBRATE_A: str = "exp2_calibrate_a"
LEGACY_PHASE_EXP2_BLIND_BC: str = "exp2_blind_bc"
LEGACY_PHASE_EXP2_STAGE1: str = "exp2_stage1_config_a"
LEGACY_PHASE_EXP2_STAGE2: str = "exp2_stage2_blind"

ALLOWED_PHASES: tuple[str, ...] = (
    PHASE_CALIBRATION,
    PHASE_BLIND,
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
    """Map canonical (`calibration`, `blind`) or legacy (`stage1_calibrate`, `exp2_*`) phases to canonical phases."""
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


def atomic_write_canonical_infosd_json(path: Path, payload: Any) -> str:
    """Atomically write JSON with strictly canonical InfoSD symbols and a `.sha256` sidecar."""
    if isinstance(payload, Mapping) and "specs" not in payload:
        payload = stamp_infosd_primary_keys(payload, keep_compat_aliases=False)
    assert_no_forbidden_infra_strings(payload, label=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    digest = sha256_file(path)
    path.with_name(f"{path.name}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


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


def verify_frozen_prediction_committed(
    pred_json: Path | str,
    repo_root: Path | str | None = None,
    *,
    expected_schema: str | Collection[str] | None = None,
    skip_git_head_check: bool = False,
) -> dict[str, Any]:
    """Hard pre-registration blind gate verifying SHA-256 sidecar AND Git `HEAD` blob commitment.

    Enforces:
      1. `pred_json` and `pred_json.sha256` exist on disk and match SHA-256 exactly.
      2. JSON parses cleanly and matches `expected_schema` when provided.
      3. Unless `skip_git_head_check=True` (strictly for isolated non-git unit-test fixtures),
         `git cat-file -e HEAD:<rel_path>` succeeds (`returncode == 0`) AND the committed
         `HEAD:<rel_path>` blob's SHA-256 matches `pred_json`'s on-disk SHA-256 (blocking both
         uncommitted predictions and post-commit tampering).
    """
    p_json = Path(pred_json).resolve()
    sha_path = p_json.with_name(f"{p_json.name}.sha256")
    if not p_json.is_file():
        raise RuntimeError(
            f"Pre-registration blind gate blocked execution: missing frozen prediction file {p_json}"
        )
    if not sha_path.is_file():
        raise RuntimeError(
            f"Pre-registration blind gate blocked execution: missing .sha256 sidecar {sha_path}"
        )

    actual_sha = sha256_file(p_json)
    sha_tokens = sha_path.read_text(encoding="utf-8").strip().split()
    if not sha_tokens or sha_tokens[0] != actual_sha:
        raise RuntimeError(
            f"Pre-registration blind gate blocked execution: SHA-256 mismatch on {p_json} "
            f"(disk={actual_sha}, sidecar={sha_tokens[0] if sha_tokens else 'empty'})."
        )

    try:
        doc = json.loads(p_json.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Invalid JSON in frozen prediction file {p_json}: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError(f"Expected JSON object in {p_json}, got {type(doc).__name__}")
    if expected_schema is not None:
        allowed_schemas = (
            {expected_schema}
            if isinstance(expected_schema, str)
            else {str(s) for s in expected_schema}
        )
        if doc.get("schema") not in allowed_schemas:
            raise RuntimeError(
                f"Schema mismatch in {p_json}: expected {sorted(allowed_schemas)!r}, got {doc.get('schema')!r}"
            )

    if not skip_git_head_check:
        if repo_root is not None:
            eff_root = Path(repo_root).resolve()
        else:
            top_proc = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=str(p_json.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            if top_proc.returncode != 0 or not top_proc.stdout.strip():
                raise RuntimeError(
                    f"Pre-registration blind gate blocked execution: {p_json} is not inside a Git "
                    f"repository (git rev-parse --show-toplevel failed: {top_proc.stderr.strip()})."
                )
            eff_root = Path(top_proc.stdout.strip()).resolve()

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
                f"Commit frozen predictions before launching or evaluating Stage-2 blind runs."
            )

        blob_proc = subprocess.run(
            ["git", "cat-file", "blob", f"HEAD:{rel_path}"],
            cwd=str(eff_root),
            capture_output=True,
            check=False,
        )
        if blob_proc.returncode != 0:
            raise RuntimeError(
                f"Pre-registration blind gate failed reading committed blob HEAD:{rel_path}"
            )
        head_blob_sha = hashlib.sha256(blob_proc.stdout).hexdigest()
        if head_blob_sha != actual_sha:
            raise RuntimeError(
                f"Pre-registration blind gate detected uncommitted tampering of {rel_path}: "
                f"disk sha256={actual_sha} != committed HEAD blob sha256={head_blob_sha}."
            )

    return doc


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


def default_training_mask_rate_for_config(config_id: str, override: float | None = None) -> float:
    if override is not None:
        rate = float(override)
        if not (0.01 <= rate <= 0.95):
            raise ValueError(f"mask_rate must be in [0.01, 0.95], got {rate}")
        return rate
    cid = str(config_id).strip().lower()
    if cid == CONFIG_C_MLM40_ID:
        return 0.40
    return 0.15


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
    engram_orders_override: tuple[int, ...] | None = None,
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

    eff_orders = tuple(int(k) for k in engram_orders_override) if engram_orders_override is not None else DEFAULT_ENGRAM_ORDERS
    if use_engram:
        if target_tot >= 180_000:
            d_mem = int(DEFAULT_ENGRAM_D_MEM)
        elif target_tot >= 24_000:
            d_mem = 64
        else:
            d_mem = 48
        n_eng_heads = DEFAULT_ENGRAM_HEADS if d_mem >= len(eff_orders) * DEFAULT_ENGRAM_HEADS else 2
    else:
        d_mem = int(DEFAULT_ENGRAM_D_MEM)
        n_eng_heads = int(DEFAULT_ENGRAM_HEADS)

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
            orders=eff_orders,
            include_6mer=(6 in eff_orders),
            n_heads=n_eng_heads,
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
    phase: str  # "calibration" | "blind" (or legacy "stage1_calibrate", "stage2_blind", "exp2_*")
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
        with tempfile.TemporaryDirectory(prefix="infosd_exp1_presep_", dir=str(splits_dir.parent)) as pre_td:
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
        atomic_write_canonical_infosd_json(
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
    atomic_write_canonical_infosd_json(out_dir / "bundle_manifest.json", manifest)
    return manifest


build_exp1_controlled_bundles = build_fixed_d_demand_bundles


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
        return float("nan")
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
    out_root: Path,
    repo_root: Path | None = None,
    max_calibration_m: int = 2048,
    max_exp1_calibration_m: int | None = None,
    skip_git_head_check: bool = False,
) -> None:
    """Enforce strict Calibration vs Blind prospective pre-registration gate before executing any training run."""
    canon_exp = canonicalize_experiment_name(run_spec.experiment)
    canon_phase = canonicalize_prospective_phase(run_spec.phase)
    eff_max_cal_m = int(max_exp1_calibration_m) if max_exp1_calibration_m is not None else int(max_calibration_m)

    if allow_phase is not None:
        canon_allow = canonicalize_prospective_phase(str(allow_phase))
        if canon_phase != canon_allow:
            raise RuntimeError(
                f"Worker phase guard blocked run {run_spec.run_id!r}: run_spec.phase={run_spec.phase!r} "
                f"(canonical={canon_phase!r}) != --allow-phase={allow_phase!r} (canonical={canon_allow!r})."
            )

    if canon_exp == EXPERIMENT_DEMAND_MATRIX:
        if canon_phase == PHASE_CALIBRATION:
            if int(run_spec.m_superfamilies) > eff_max_cal_m:
                raise RuntimeError(
                    f"Hard calibration blind guard violation on {run_spec.run_id!r}: "
                    f"m_superfamilies={run_spec.m_superfamilies} > {eff_max_cal_m} "
                    f"is strictly forbidden in calibration phase!"
                )
        elif canon_phase == PHASE_BLIND:
            rel = run_spec.frozen_prediction_rel_path or "frozen_demand_predictions.json"
            pred_path = (out_root / rel) if not Path(rel).is_absolute() else Path(rel)
            verify_frozen_prediction_committed(
                pred_path,
                repo_root=repo_root,
                expected_schema=ACCEPTED_FROZEN_DEMAND_SCHEMAS,
                skip_git_head_check=skip_git_head_check,
            )
        else:
            raise RuntimeError(f"Invalid phase {run_spec.phase!r} for {run_spec.experiment!r}")

    elif canon_exp == EXPERIMENT_SUPPLY_COLLAPSE:
        if canon_phase == PHASE_CALIBRATION:
            if run_spec.config_id != CONFIG_A_ID:
                raise RuntimeError(
                    f"Hard supply calibration blind guard violation on {run_spec.run_id!r}: "
                    f"only {CONFIG_A_ID!r} may run on natural data before frozen_supply_predictions.json "
                    f"is committed (got {run_spec.config_id!r})!"
                )
        elif canon_phase == PHASE_BLIND:
            rel = run_spec.frozen_prediction_rel_path or "frozen_supply_predictions.json"
            pred_path = (out_root / rel) if not Path(rel).is_absolute() else Path(rel)
            verify_frozen_prediction_committed(
                pred_path,
                repo_root=repo_root,
                expected_schema=ACCEPTED_FROZEN_SUPPLY_SCHEMAS,
                skip_git_head_check=skip_git_head_check,
            )
        else:
            raise RuntimeError(f"Invalid phase {run_spec.phase!r} for {run_spec.experiment!r}")


def execute_prospective_run(
    run_spec: ProspectiveRunSpec,
    out_dir: Path | str,
    *,
    bundle: ProspectiveNaturalBundle,
    allow_phase: str | None = None,
    repo_root: Path | str | None = None,
    skip_git_head_check: bool = False,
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
    eff_repo_root = Path(repo_root).resolve() if repo_root is not None else None
    enforce_prospective_phase_and_blind_gate(
        run_spec,
        allow_phase=allow_phase,
        out_root=out_root,
        repo_root=eff_repo_root,
        skip_git_head_check=skip_git_head_check,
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
            atomic_write_canonical_infosd_json(tok_cache_path, tok_built.to_dict())
        if ctx.is_distributed:
            dist.barrier()
        tokenizer = NaturalProteinTokenizer.from_dict(
            json.loads(tok_cache_path.read_text(encoding="utf-8"))
        )
        all_tr_seqs = [train_aa_store.get_sequence(i) for i in range(train_aa_store.n_sequences)]
        subword_train_store = SubwordSequenceStore.from_sequences(all_tr_seqs, tokenizer)

    arch_spec, vocab_kwargs, arch_meta = solve_prospective_config_architecture(
        run_spec.config_id,
        run_spec.scale_id,
        target_p_total=run_spec.target_p_total,
        bpe_vocab_size=tokenizer.output_vocab_size if tokenizer is not None else run_spec.bpe_vocab_size,
    )

    torch.manual_seed(int(run_spec.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(run_spec.seed))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    eff_max_len = max(int(run_spec.max_seq_len), int(train_aa_store.lengths.max()) + 16)
    use_grad_ckpt = ctx.device.type == "cuda" and int(arch_meta["n_params_active_core"]) >= 100_000_000
    backbone = build_prospective_model(
        arch_spec,
        vocab_kwargs,
        objective="mlm_15",
        max_seq_len=eff_max_len,
        gradient_checkpointing=use_grad_ckpt,
    ).to(device=ctx.device)
    param_counts = count_prospective_parameters(backbone)

    micro_bs = max(1, int(run_spec.batch_size))
    grad_accum = max(1, int(run_spec.grad_accum_steps))
    eff_bs = micro_bs * grad_accum * ctx.world_size
    mean_aa_len = max(1.0, float(train_aa_store.total_tokens) / float(train_aa_store.n_sequences))
    est_total_steps = max(
        1,
        int(math.ceil(float(run_spec.target_realized_tokens) / max(1.0, float(eff_bs) * mean_aa_len))),
    )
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
        device=ctx.device,
        muon_lr=float(run_spec.muon_lr) * narrow_muon_factor,
        muon_lr_scale=None,
        d_model=int(backbone.spec.d_model),
        k_loop=1,
        core_layer_range=(0, 0),
        scale_muon_by_width_and_loop=True,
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
        atomic_write_canonical_infosd_json(live_json_path, live_payload)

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
    three_tier = evaluate_unified_three_tier_readout(
        backbone,
        eval_train_store=stores["eval_train"],
        unseen_homolog_store=stores["unseen_homolog"],
        unseen_fold_store=stores["unseen_fold"],
        tokenizer=tokenizer,
        batch_size=max(8, micro_bs),
        precision=run_spec.precision,
        n_draws=int(run_spec.eval_draws),
        eval_seed=20261209,
        rank=ctx.rank,
        world_size=ctx.world_size,
    )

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
        atomic_write_canonical_infosd_json(receipt_json_path, receipt)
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
    repo_root: Path | str | None = None,
    skip_git_head_check: bool = False,
    max_runs: int | None = None,
    device: torch.device | str | None = None,
    resume: bool = True,
    checkpoint_interval_sec: float = 300.0,
    heartbeat_interval_sec: float = 30.0,
    install_signal_handlers: bool = True,
) -> dict[str, Any]:
    """Claim and execute pending `ProspectiveRunSpec` items under strict `--allow-phase` & blind gate."""
    q_path = Path(queue_json).resolve()
    q_doc = json.loads(q_path.read_text(encoding="utf-8"))
    raw_specs = list(q_doc.get("specs", []))
    specs = [ProspectiveRunSpec.from_dict(item) for item in raw_specs]

    # Validate EVERY spec in the queue up front against --allow-phase and blind gate!
    out_root = Path(out_dir).resolve()
    eff_repo = Path(repo_root).resolve() if repo_root is not None else None
    for sp in specs:
        enforce_prospective_phase_and_blind_gate(
            sp,
            allow_phase=allow_phase,
            out_root=out_root,
            repo_root=eff_repo,
            skip_git_head_check=skip_git_head_check,
        )

    ctx = setup_distributed(device=device)
    bundle = ProspectiveNaturalBundle(bundle_dir)
    runs_dir = out_root / "runs"
    lease_mgr = SharedLeaseManager(out_root / "leases") if ctx.rank == 0 else None

    completed_ids: list[str] = []
    skipped_ids: list[str] = []
    n_executed = 0

    for sp in specs:
        if max_runs is not None and n_executed >= int(max_runs):
            break
        if is_prospective_run_completed(runs_dir, sp.run_id):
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
                repo_root=eff_repo,
                skip_git_head_check=skip_git_head_check,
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


def calibrate_pure_random_supply(
    out_dir: Path | str,
    *,
    configs: Sequence[str] = (CONFIG_A_ID, CONFIG_B_ID, CONFIG_C_MLM40_ID),
    calibration_scale_id: str | int = "20m",
    d_rand_master_tokens: int = DEFAULT_D_RAND_TOKENS,
    scale_pool_with_p: bool = True,
    pool_tokens_per_param: float = 0.80,
    epochs: int = DEFAULT_TARGET_EPOCHS,
    seq_len: int = 256,
    bpe_vocab_size: int = DEFAULT_BPE_VOCAB_SIZE,
    config_c_mask_rate: float | None = None,
    batch_size: int = 64,
    grad_accum_steps: int = 1,
    optimizer_name: str = "muon",
    lr_schedule: str = "wsd",
    weight_decay: float = 0.0,
    peak_lr_override: float | None = None,
    precision: str = "bf16",
    eval_max_sequences: int = 2048,
    eval_draws: int = 4,
    seed: int = 20261209,
    device: torch.device | str | None = None,
    cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Calibrate per-parameter effective supply `c_j` (`bits/param`) on a frozen pure-random AA20 pool.

    Uses ZERO natural protein data:
      - Generates/loads frozen i.i.d. uniform AA20 sequences (`K_reuse = 0`, true entropy `D_rand * log2(20)`).
      - When `scale_pool_with_p=True`, draws a deterministic prefix slice of `D_rand = pool_tokens_per_param * P`
        from the frozen `300M`-residue master random pool (`D_rand * H_0 >= 3.46 * P >> c_infty * P`).
        When `scale_pool_with_p=False`, uses the full `d_rand_master_tokens` pool directly.
      - For `bpe4096` Config C, trains BPE merges on an independent disjoint i.i.d. random AA20 stream
        (zero overlap with `rand_aa_store`, zero natural data) and measures exact sequence compression bits
        `[D_rand * H_0 - NLL_bits(pool)]_+` stored in `P_total` via the unified zero-leakage 15%
        single-residue AA20 conditional readout.
    """
    ctx = setup_distributed(device=device)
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
            data_seed=seed,
            cache_dir=eff_cache,
        )
    if ctx.is_distributed:
        dist.barrier()

    rand_aa_store = _build_or_load_frozen_random_aa_store(
        d_rand_tokens=eff_d_rand,
        seq_len=seq_len,
        data_seed=seed,
        cache_dir=eff_cache,
    )
    d_rand_realized = int(rand_aa_store.total_tokens)
    target_realized_toks = int(epochs) * d_rand_realized

    # Keep Engram k-mer orders in the collided regime (20^k <= D_rand / 6):
    # resolves to canonical (3, 4, 5) for all pools D_rand >= 20M (including production 300M),
    # while preventing primary-key hash-table cheating on tiny unit-test micro-pools.
    collided_orders = tuple(
        int(k) for k in DEFAULT_ENGRAM_ORDERS if (VOCAB_AA ** int(k)) <= max(1, d_rand_realized // 6)
    )
    eff_engram_orders: tuple[int, ...] = collided_orders if collided_orders else (2,)

    # Shared eval slice of the frozen random training pool for unbiased pool NLL estimation
    n_eval_seq = min(int(rand_aa_store.n_sequences), int(eval_max_sequences))
    eval_end_off = int(rand_aa_store.offsets[n_eval_seq])
    eval_aa_slice = PackedSequenceStore(
        tokens_flat=rand_aa_store.tokens_flat[:eval_end_off].copy(),
        offsets=rand_aa_store.offsets[: n_eval_seq + 1].copy(),
        lengths=rand_aa_store.lengths[:n_eval_seq].copy(),
    )

    per_config_results: dict[str, Any] = {}
    ac_ctx = _eval_autocast_ctx(ctx.device, precision)

    for cfg_raw in configs:
        cid = str(cfg_raw).strip().lower()
        cfg_cache_json = out_root / f"random_supply_{cid}_{canon_scale}_d{d_rand_realized}_ep{int(epochs)}_s{int(seed)}.json"
        if cfg_cache_json.is_file() and Path(f"{cfg_cache_json}.sha256").is_file():
            cached_rec = json.loads(cfg_cache_json.read_text(encoding="utf-8"))
            if (
                cached_rec.get("config_id") == cid
                and int(cached_rec.get("d_rand_tokens", -1)) == d_rand_realized
                and int(cached_rec.get("epochs", -1)) == int(epochs)
            ):
                per_config_results[cid] = cached_rec
                continue

        use_bpe = is_bpe_config(cid)
        mask_rate = default_training_mask_rate_for_config(
            cid,
            override=config_c_mask_rate if use_bpe else None,
        )

        rand_tokenizer: NaturalProteinTokenizer | None = None
        rand_sub_store: SubwordSequenceStore | None = None
        if use_bpe:
            tok_path = out_root / f"random_bpe{bpe_vocab_size}_{canon_scale}.json"
            if ctx.rank == 0 and not tok_path.is_file():
                # Train BPE merges on an independent disjoint i.i.d. uniform AA20 stream (zero natural data,
                # zero overlap with `rand_aa_store`) so the tokenizer merge table stores 0 bits of the pool!
                bpe_cal_tokens = max(64 * int(bpe_vocab_size), min(4_000_000, max(32_768, d_rand_realized)))
                indep_bpe_store = _build_or_load_frozen_random_aa_store(
                    d_rand_tokens=bpe_cal_tokens,
                    seq_len=max(32, int(seq_len)),
                    data_seed=int(seed) + 999_983,
                    cache_dir=None,
                )
                r_seqs = [indep_bpe_store.get_sequence(i) for i in range(indep_bpe_store.n_sequences)]
                built_tok = train_protein_bpe_tokenizer(
                    r_seqs,
                    target_vocab_size=int(bpe_vocab_size),
                    mode="bpe4096" if int(bpe_vocab_size) == 4096 else "bpe1024",
                    seed=int(seed),
                )
                atomic_write_canonical_infosd_json(tok_path, built_tok.to_dict())
            if ctx.is_distributed:
                dist.barrier()
            rand_tokenizer = NaturalProteinTokenizer.from_dict(
                json.loads(tok_path.read_text(encoding="utf-8"))
            )
            all_r_seqs = [rand_aa_store.get_sequence(i) for i in range(rand_aa_store.n_sequences)]
            rand_sub_store = SubwordSequenceStore.from_sequences(all_r_seqs, rand_tokenizer)

        arch_spec, vocab_kwargs, arch_meta = solve_prospective_config_architecture(
            cid,
            canon_scale,
            target_p_total=nominal_p,
            bpe_vocab_size=rand_tokenizer.output_vocab_size if rand_tokenizer is not None else bpe_vocab_size,
            engram_orders_override=eff_engram_orders if cid == CONFIG_B_ID else None,
        )

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        use_rand_grad_ckpt = ctx.device.type == "cuda" and int(arch_meta["n_params_active_core"]) >= 100_000_000
        model = build_prospective_model(
            arch_spec,
            vocab_kwargs,
            objective="mlm_15",
            max_seq_len=max(32, int(seq_len) + 16),
            gradient_checkpointing=use_rand_grad_ckpt,
        ).to(device=ctx.device)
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
            engram_weight_decay=arch_spec.engram.weight_decay if float(weight_decay) > 0.0 else 0.0,
            attnres_weight_decay=0.0,
            device=ctx.device,
            muon_lr=0.02 * narrow_muon_factor,
            muon_lr_scale=None,
            d_model=int(model.spec.d_model),
            k_loop=1,
            core_layer_range=(0, 0),
            scale_muon_by_width_and_loop=True,
        )

        train_mod: nn.Module = model
        if ctx.is_distributed:
            ddp_kw = (
                {"device_ids": [ctx.local_rank], "output_device": ctx.local_rank}
                if ctx.device.type == "cuda"
                else {}
            )
            train_mod = DDP(model, **ddp_kw)

        seen_toks = 0
        g_step = 0
        acc_cnt = 0
        cur_ep = 1
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)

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
            if use_bpe:
                assert rand_sub_store is not None and rand_tokenizer is not None
                f_bt, f_btl, f_baal = rand_sub_store.collate_indices(
                    all_pool_idx, device=ctx.device, pad_to_multiple=8
                )
            else:
                f_bt, f_bll = rand_aa_store.collate_indices(
                    all_pool_idx, device=ctx.device, pad_to_multiple=8
                )
            n_full_epochs = target_realized_toks // d_rand_realized
            v_warm = max(1, int(round(0.04 * float(n_full_epochs))))
            for ep_i in range(1, n_full_epochs + 1):
                if use_bpe:
                    assert rand_tokenizer is not None
                    ps = prepare_subword_objective_batch(
                        "mlm_15",
                        f_bt,
                        f_btl,
                        f_baal,
                        tokenizer=rand_tokenizer,
                        mask_fraction=mask_rate,
                        generator=gen_full,
                    )
                    with ac_ctx:
                        lg = train_mod(ps.input_ids, ps.attention_mask, right_padded=True)
                    loss_s = compute_subword_objective_loss(lg, ps)
                else:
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

        while seen_toks < target_realized_toks:
            ep_steps = _build_epoch_length_sorted_microbatches(
                rand_aa_store.lengths,
                micro_batch_size=mbs,
                world_size=ctx.world_size,
                seed=int(seed),
                epoch_1based=cur_ep,
            )
            for ms_i, r_slices in enumerate(ep_steps):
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

                if my_idx.size == 0:
                    d_i = np.asarray([0], dtype=np.int64)
                    if use_bpe:
                        assert rand_sub_store is not None
                        dt, dtl, _ = rand_sub_store.collate_indices(d_i, device=ctx.device, pad_to_multiple=8)
                        dv = torch.arange(dt.shape[1], device=ctx.device).unsqueeze(0) < dtl.unsqueeze(1)
                        with ac_ctx:
                            dlg = train_mod(dt, dv, right_padded=True)
                    else:
                        dt, dll = rand_aa_store.collate_indices(d_i, device=ctx.device, pad_to_multiple=8)
                        dv = torch.arange(dt.shape[1], device=ctx.device).unsqueeze(0) < dll.unsqueeze(1)
                        with ac_ctx:
                            dlg = train_mod(dt, dv, right_padded=True)
                    loss_s = dlg.float().sum() * 0.0
                else:
                    r_scale = float(ctx.world_size) / float(max(1, act_r))
                    if use_bpe:
                        assert rand_sub_store is not None and rand_tokenizer is not None
                        bt, btl, baal = rand_sub_store.collate_indices(my_idx, device=ctx.device, pad_to_multiple=8)
                        ps = prepare_subword_objective_batch(
                            "mlm_15",
                            bt,
                            btl,
                            baal,
                            tokenizer=rand_tokenizer,
                            mask_fraction=mask_rate,
                            generator=gen,
                        )
                        with ac_ctx:
                            lg = train_mod(ps.input_ids, ps.attention_mask, right_padded=True)
                        rl = compute_subword_objective_loss(lg, ps)
                    else:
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
            cur_ep += 1

        # Evaluate sequence compression NLL_bits(pool) on the frozen random pool under the EXACT SAME
        # zero-leakage unified 15% single-residue AA20 conditional readout across Configs A, B, and C!
        if use_bpe:
            assert rand_tokenizer is not None
            lg_r, tg_r, wt_r, _ = collect_bpe_split_unified_aa20_logits(
                model,
                eval_aa_slice,
                rand_tokenizer,
                forward_batch_size=max(64, mbs * 2),
                precision=precision,
                n_draws=max(1, int(eval_draws)),
                eval_seed=int(seed) + 555,
                mask_rate=DEFAULT_UNIFIED_MASK_RATE,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        else:
            lg_r, tg_r, wt_r, _ = collect_aa20_split_masked_logits(
                model,
                eval_aa_slice,
                batch_size=max(8, mbs),
                precision=precision,
                n_draws=max(1, int(eval_draws)),
                eval_seed=int(seed) + 555,
                mask_rate=DEFAULT_UNIFIED_MASK_RATE,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        nll_bits_per_res = evaluate_logits_at_fixed_temperature(
            lg_r, tg_r, wt_r, temperature=1.0, device=ctx.device, is_distributed=ctx.is_distributed
        )

        d_rand_h0_bits = float(d_rand_realized) * float(LOG2_20)
        nll_bits_pool = float(d_rand_realized) * float(nll_bits_per_res)
        memorized_bits = max(0.0, d_rand_h0_bits - nll_bits_pool)
        p_tot = int(p_counts["n_params_total"])
        p_core = int(p_counts["n_params_active_core"])
        c_tot = memorized_bits / float(max(1, p_tot))
        c_core = memorized_bits / float(max(1, p_core))

        per_config_results[cid] = {
            "config_id": cid,
            "scale_id": canon_scale,
            "training_mask_rate": float(mask_rate),
            "vocab_mode": rand_tokenizer.mode if rand_tokenizer is not None else "aa20",
            "d_rand_tokens": d_rand_realized,
            "epochs": int(epochs),
            "realized_tokens_seen": int(seen_toks),
            "H_0": float(LOG2_20),
            "L_T": float(nll_bits_per_res),
            "pool_entropy_bits": d_rand_h0_bits,
            "pool_nll_bits": nll_bits_pool,
            "memorized_bits": memorized_bits,
            "c_t": float(c_tot),
            "c_tot_t": float(c_tot),
            "c_core_t": float(c_core),
            "parameter_counts": p_counts,
            "architecture_meta": arch_meta,
            "wall_sec": round(float(time.perf_counter() - t0), 4),
        }
        if ctx.rank == 0:
            atomic_write_canonical_infosd_json(cfg_cache_json, per_config_results[cid])
        if ctx.is_distributed:
            dist.barrier()
        del model, train_mod, opt

    summary: dict[str, Any] = {
        "schema": RANDOM_SUPPLY_CALIBRATION_SCHEMA,
        "calibrated_at_utc": _now_utc(),
        "natural_data_used": False,
        "calibration_scale_id": canon_scale,
        "target_p_total": int(nominal_p),
        "d_rand_master_tokens": int(d_rand_master_tokens),
        "d_rand_realized_tokens": int(d_rand_realized),
        "epochs": int(epochs),
        "realized_tokens_per_config": int(target_realized_toks),
        "configs": per_config_results,
    }
    if (
        CONFIG_A_ID in per_config_results
        and CONFIG_B_ID in per_config_results
        and any(k in per_config_results for k in (CONFIG_C_MLM40_ID, CONFIG_C_MLM15_ID))
    ):
        c_key = CONFIG_C_MLM40_ID if CONFIG_C_MLM40_ID in per_config_results else CONFIG_C_MLM15_ID
        ca = float(per_config_results[CONFIG_A_ID]["c_t"])
        cb = float(per_config_results[CONFIG_B_ID]["c_t"])
        cc = float(per_config_results[c_key]["c_t"])
        summary["supply_ordering_verified"] = bool(ca > cb > cc > 0.0)

    if ctx.rank == 0:
        atomic_write_canonical_infosd_json(out_root / "random_supply_calibration.json", summary)
    if ctx.is_distributed:
        dist.barrier()
    return summary


calibrate_random_supply = calibrate_pure_random_supply


# --------------------------------------------------------------------------- #
# 6. Saturation Curve Fitting, Pre-Registration Freeze, & Zero-Refit Collapse
# --------------------------------------------------------------------------- #


def fit_reusable_gain_saturation_curve(
    p_values: Sequence[float],
    reusable_gains: Sequence[float],
) -> dict[str, float]:
    """Fit Hill / Michaelis-Menten saturation curve of `delta_h_shared_cal + delta_h_family` vs `P`.

    Model:
      `y(P) = y_max * P^gamma / (P_50^gamma + P^gamma)`
    Extracts:
      - `P_90 = P_50 * 9^(1 / gamma)` where `y(P_90) = 0.90 * y_max`,
      - `P_85 = P_50 * (0.85 / 0.15)^(1 / gamma)` where `y(P_85) = 0.85 * y_max` (cross-check),
      - `y_max`, `P_50`, `hill_gamma`, and fit `R^2`.
    """
    pairs = [
        (float(p), max(0.0, float(y)))
        for p, y in zip(p_values, reusable_gains)
        if float(p) > 0.0 and math.isfinite(float(p)) and math.isfinite(float(y))
    ]
    if len(pairs) < 2:
        raise ValueError(f"Need >= 2 finite (P, gain) points to fit saturation curve, got {len(pairs)}")

    pairs.sort(key=lambda kv: kv[0])
    p_arr = np.asarray([kv[0] for kv in pairs], dtype=np.float64)
    y_arr = np.asarray([kv[1] for kv in pairs], dtype=np.float64)
    y_obs_max = float(np.max(y_arr))
    if y_obs_max <= 1e-8:
        p_med = float(np.median(p_arr))
        return {
            "y_max_bits_per_res": 0.0,
            "P_50": p_med,
            "P_90": p_med * (9.0 ** (1.0 / 1.5)),
            "P_85": p_med * ((0.85 / 0.15) ** (1.0 / 1.5)),
            "hill_gamma": 1.5,
            "hill_r2": 0.0,
            "rmse_bits_per_res": 0.0,
            "observed_peak_gain_bits_per_res": 0.0,
        }

    log_p = np.log(p_arr)
    lp_min = float(np.min(log_p)) - 2.0
    lp_max = float(np.max(log_p)) + 2.5
    y_lo = 0.92 * y_obs_max
    y_hi = max(y_lo, min(float(LOG2_20), 1.60 * y_obs_max))

    def _eval_grid(gammas: np.ndarray, log_p50s: np.ndarray) -> tuple[float, float, float, float]:
        g_col = gammas[:, None, None]
        lp50_col = log_p50s[None, :, None]
        z = np.clip(g_col * (log_p[None, None, :] - lp50_col), -50.0, 50.0)
        f = 1.0 / (1.0 + np.exp(-z))
        denom = np.sum(f * f, axis=-1) + 1.0e-15
        numer = np.sum(f * y_arr[None, None, :], axis=-1)
        y_hat = np.clip(numer / denom, y_lo, y_hi)
        resid = y_hat[:, :, None] * f - y_arr[None, None, :]
        sse = np.sum(resid * resid, axis=-1)
        flat_idx = int(np.argmin(sse))
        gi, mi = divmod(flat_idx, len(log_p50s))
        return float(sse[gi, mi]), float(y_hat[gi, mi]), float(gammas[gi]), float(log_p50s[mi])

    g_coarse = np.linspace(0.45, 4.0, 60, dtype=np.float64)
    lp_coarse = np.linspace(lp_min, lp_max, 140, dtype=np.float64)
    _, _, bg, blp = _eval_grid(g_coarse, lp_coarse)

    g_fine = np.linspace(max(0.35, bg - 0.20), min(5.0, bg + 0.20), 81, dtype=np.float64)
    lp_fine = np.linspace(max(lp_min, blp - 0.30), min(lp_max, blp + 0.30), 101, dtype=np.float64)
    best_sse, best_ymax, best_g, best_lp50 = _eval_grid(g_fine, lp_fine)

    # Third ultra-fine zoom for sub-0.05% precision on synthetic & smooth natural curves
    g_uf = np.linspace(max(0.35, best_g - 0.03), min(5.0, best_g + 0.03), 61, dtype=np.float64)
    lp_uf = np.linspace(max(lp_min, best_lp50 - 0.04), min(lp_max, best_lp50 + 0.04), 81, dtype=np.float64)
    best_sse, best_ymax, best_g, best_lp50 = _eval_grid(g_uf, lp_uf)

    p_50 = float(math.exp(best_lp50))
    p_90 = float(p_50 * (9.0 ** (1.0 / max(0.25, best_g))))
    p_85 = float(p_50 * ((0.85 / 0.15) ** (1.0 / max(0.25, best_g))))
    ss_tot = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
    r2 = 1.0 - (best_sse / ss_tot) if ss_tot > 1e-12 else 1.0
    rmse = math.sqrt(best_sse / float(len(pairs)))

    return {
        "y_max_bits_per_res": float(best_ymax),
        "P_50": p_50,
        "P_90": p_90,
        "P_85": p_85,
        "hill_gamma": float(best_g),
        "hill_r2": float(max(0.0, min(1.0, r2))),
        "rmse_bits_per_res": float(rmse),
        "observed_peak_gain_bits_per_res": y_obs_max,
    }


def evaluate_hill_curve(
    p_values: np.ndarray | Sequence[float],
    *,
    y_max: float,
    p_50: float,
    gamma: float,
) -> np.ndarray:
    p_arr = np.maximum(1.0e-9, np.asarray(p_values, dtype=np.float64))
    z = np.clip(float(gamma) * (np.log(p_arr) - math.log(max(1.0e-9, float(p_50)))), -50.0, 50.0)
    return float(y_max) / (1.0 + np.exp(-z))


def fit_infosd_sublinear_demand_law(
    m_values: Sequence[int | float],
    p_star_values: Sequence[float],
) -> dict[str, float]:
    """Fit canonical InfoSD superfamily demand sizing law `P*(M, t) = p_shared + a * M^alpha`.

    Directly corresponds to Eq. (4) `P*(M, t) = [K_shared + A * M^alpha] / c(t)` (`B_ext = 0`),
    with `p_shared = K_shared / c(t) >= 0`, `a = A / c(t) >= 0`, and `alpha > 0` (zero extra variables!).
    """
    pairs = sorted((float(m), float(p)) for m, p in zip(m_values, p_star_values))
    if len(pairs) < 3:
        raise ValueError(f"Need >= 3 calibration M tiers to fit (p_shared, a, alpha), got {len(pairs)}")
    m_arr = np.asarray([kv[0] for kv in pairs], dtype=np.float64)
    p_arr = np.asarray([kv[1] for kv in pairs], dtype=np.float64)
    if np.any(m_arr <= 0.0) or np.any(p_arr <= 0.0):
        raise ValueError("M and P*(M) must be strictly positive")

    log_p = np.log(p_arr)
    p_min = float(np.min(p_arr))

    def _search_2d(alphas: np.ndarray, p_shareds: np.ndarray) -> tuple[float, float, float, float]:
        # m_pow: [A, N]
        m_pow = m_arr[None, :] ** alphas[:, None]
        # rem: [P, N] = max(1e-6, p_arr - p_shared)
        rem = np.maximum(1.0e-6 * p_min, p_arr[None, :] - p_shareds[:, None])
        # Optimal log(a) in log-residual space: mean_m(log(rem) - log(m_pow)) -> [A, P]
        log_a = np.mean(np.log(rem)[None, :, :] - np.log(m_pow)[:, None, :], axis=-1)
        a_mat = np.maximum(0.0, np.exp(log_a))
        pred = p_shareds[None, :, None] + a_mat[:, :, None] * m_pow[:, None, :]
        log_resid = np.log(np.maximum(1.0e-9, pred)) - log_p[None, None, :]
        sse = np.sum(log_resid * log_resid, axis=-1)
        flat_idx = int(np.argmin(sse))
        ai, pi = divmod(flat_idx, len(p_shareds))
        best_a = float(a_mat[ai, pi])
        # Refine `a` via 1D golden-section at fixed `(alpha, p_shared)` in exact log(p_shared + a*M^alpha)
        al_val = float(alphas[ai])
        ps_val = float(p_shareds[pi])
        mp_vec = m_arr ** al_val
        lo_a = max(0.0, best_a * 0.75)
        hi_a = max(1.0e-9, best_a * 1.35)
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        c_pt = hi_a - inv_phi * (hi_a - lo_a)
        d_pt = lo_a + inv_phi * (hi_a - lo_a)

        def _loss_a(a_cand: float) -> float:
            pr = np.maximum(1.0e-9, ps_val + a_cand * mp_vec)
            lr = np.log(pr) - log_p
            return float(np.sum(lr * lr))

        fc, fd = _loss_a(c_pt), _loss_a(d_pt)
        for _ in range(28):
            if fc < fd:
                hi_a, d_pt, fd = d_pt, c_pt, fc
                c_pt = hi_a - inv_phi * (hi_a - lo_a)
                fc = _loss_a(c_pt)
            else:
                lo_a, c_pt, fc = c_pt, d_pt, fd
                d_pt = lo_a + inv_phi * (hi_a - lo_a)
                fd = _loss_a(d_pt)
        opt_a = 0.5 * (lo_a + hi_a)
        return _loss_a(opt_a), ps_val, opt_a, al_val

    al_coarse = np.linspace(0.08, 1.45, 140, dtype=np.float64)
    ps_coarse = np.linspace(0.0, 0.96 * p_min, 140, dtype=np.float64)
    _, ps1, _, al1 = _search_2d(al_coarse, ps_coarse)

    al_fine = np.linspace(max(0.05, al1 - 0.04), min(1.50, al1 + 0.04), 121, dtype=np.float64)
    ps_fine = np.linspace(max(0.0, ps1 - 0.06 * p_min), min(0.98 * p_min, ps1 + 0.06 * p_min), 121, dtype=np.float64)
    _, ps2, _, al2 = _search_2d(al_fine, ps_fine)

    al_uf = np.linspace(max(0.05, al2 - 0.005), min(1.50, al2 + 0.005), 81, dtype=np.float64)
    ps_uf = np.linspace(max(0.0, ps2 - 0.008 * p_min), min(0.985 * p_min, ps2 + 0.008 * p_min), 81, dtype=np.float64)
    best_log_sse, best_ps, best_a, best_alpha = _search_2d(al_uf, ps_uf)

    pred_p = best_ps + best_a * (m_arr ** best_alpha)
    ss_res_lin = float(np.sum((pred_p - p_arr) ** 2))
    ss_tot_lin = float(np.sum((p_arr - float(np.mean(p_arr))) ** 2))
    r2_lin = 1.0 - (ss_res_lin / ss_tot_lin) if ss_tot_lin > 1e-12 else 1.0

    return {
        "p_shared_params": float(best_ps),
        "a_family_coeff_params": float(best_a),
        "alpha": float(best_alpha),
        "calibration_r2": float(max(0.0, min(1.0, r2_lin))),
        "calibration_log_rmse": float(math.sqrt(best_log_sse / float(len(pairs)))),
    }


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


def _extract_reusable_gain_from_receipt(rec: Mapping[str, Any]) -> float:
    """Return canonical total per-residue reusable gain `delta_h_shared_cal + delta_h_family`."""
    return float(rec["delta_h_shared_cal"]) + float(rec["delta_h_family"])


def _group_tier_observations(
    receipts: Sequence[Mapping[str, Any]],
) -> tuple[list[float], list[float], list[dict[str, Any]]]:
    """Group receipts by `scale_id` returning sorted `(p_means, gain_means, cell_summaries)`."""
    by_scale: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in receipts:
        by_scale[str(rec["scale_id"])].append(rec)

    cells: list[dict[str, Any]] = []
    for sc_id, recs in by_scale.items():
        p_vals = [float(r["parameter_counts"]["n_params_total"]) for r in recs]
        gains = [_extract_reusable_gain_from_receipt(r) for r in recs]
        sh_vals = [float(r["delta_h_shared_cal"]) for r in recs]
        fm_vals = [float(r["delta_h_family"]) for r in recs]
        ind_vals = [float(r["delta_h_individual"]) for r in recs]
        dcal_vals = [float(r["Delta_cal"]) for r in recs]
        cells.append(
            {
                "scale_id": sc_id,
                "n_seeds": len(recs),
                "seeds": sorted(int(r["seed"]) for r in recs),
                "P_total": float(np.mean(p_vals)),
                "delta_h_shared_cal_mean": float(np.mean(sh_vals)),
                "delta_h_family_mean": float(np.mean(fm_vals)),
                "delta_h_individual_mean": float(np.mean(ind_vals)),
                "Delta_cal_mean": float(np.mean(dcal_vals)),
                "reusable_gain_per_seed": [float(g) for g in gains],
                "reusable_gain_mean": float(np.mean(gains)),
                "reusable_gain_sd": float(np.std(gains, ddof=1)) if len(gains) >= 2 else 0.0,
            }
        )
    cells.sort(key=lambda c: float(c["P_total"]))
    return (
        [float(c["P_total"]) for c in cells],
        [float(c["reusable_gain_mean"]) for c in cells],
        cells,
    )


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
    max_allowed_stage1_m: int | None = None,
) -> dict[str, Any]:
    """Generate demand calibration queue (`M in {512, 1024, 2048}` ONLY; hard error if any `M > 2048`)."""
    eff_max_m = int(max_allowed_stage1_m) if max_allowed_stage1_m is not None else int(max_allowed_calibration_m)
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
    atomic_write_canonical_infosd_json(Path(queue_json).resolve(), payload)
    return payload


queue_exp1_stage1_specs = queue_demand_calibration_specs


def freeze_demand_predictions(
    runs_dir: Path | str,
    output_pred_json: Path | str,
    *,
    calibration_m_tiers: Sequence[int] = DEMAND_CALIBRATION_M_TIERS,
    blind_m_tiers: Sequence[int] = DEMAND_BLIND_M_TIERS,
    c_t_bpp: float | None = None,
    n_bootstrap: int = 1000,
    seed: int = 20261209,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Fit InfoSD demand scaling strictly on calibration M tiers and freeze blind predictions."""
    r_dir = Path(runs_dir).resolve()
    cal_m = tuple(sorted(int(m) for m in calibration_m_tiers))
    bld_m = tuple(sorted(int(m) for m in blind_m_tiers))
    if max(cal_m) >= min(bld_m):
        raise ValueError(f"Blind M tiers {bld_m} must exceed calibration M tiers {cal_m}")

    # Refuse to run if ANY blind M receipt already exists in runs_dir!
    blind_existing = _load_completed_receipts(
        r_dir, experiment=EXPERIMENT_DEMAND_MATRIX, allowed_m_set=set(bld_m)
    )
    if blind_existing:
        raise RuntimeError(
            f"Prospective pre-registration violation: found {len(blind_existing)} completed "
            f"blind receipts in {r_dir} BEFORE freezing calibration demand predictions!"
        )

    all_stage1 = _load_completed_receipts(
        r_dir, experiment=EXPERIMENT_DEMAND_MATRIX, allowed_m_set=set(cal_m)
    )
    by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in all_stage1:
        by_m[int(rec["m_superfamilies"])].append(rec)

    per_m_fits: dict[str, Any] = {}
    p90_cal: list[float] = []
    p85_cal: list[float] = []
    cells_by_m: dict[int, list[dict[str, Any]]] = {}

    for m_val in cal_m:
        recs_m = by_m.get(m_val, [])
        if len(recs_m) < 3:
            raise RuntimeError(
                f"Stage-1 M={m_val} has only {len(recs_m)} completed receipts; need >= 3 capacity tiers."
            )
        p_vec, g_vec, cell_rows = _group_tier_observations(recs_m)
        if len(p_vec) < 3:
            raise RuntimeError(f"Stage-1 M={m_val} has only {len(p_vec)} distinct capacity tiers; need >= 3.")
        h_fit = fit_reusable_gain_saturation_curve(p_vec, g_vec)
        p90_cal.append(float(h_fit["P_90"]))
        p85_cal.append(float(h_fit["P_85"]))
        cells_by_m[m_val] = cell_rows
        per_m_fits[str(m_val)] = {
            "m_superfamilies": m_val,
            "saturation_fit": h_fit,
            "cells": cell_rows,
        }

    law_p90 = fit_infosd_sublinear_demand_law(cal_m, p90_cal)
    law_p85 = fit_infosd_sublinear_demand_law(cal_m, p85_cal)
    p_trad_p90 = float(np.mean(p90_cal))
    p_trad_p85 = float(np.mean(p85_cal))

    # Parametric + multi-seed bootstrap for 95% blind prediction intervals
    rng = np.random.default_rng(int(seed))
    boot_preds_p90: dict[int, list[float]] = {m_b: [] for m_b in bld_m}
    boot_alphas: list[float] = []

    for _ in range(max(100, int(n_bootstrap))):
        b_p90_cal: list[float] = []
        rel_obs_jitters: list[float] = []
        for idx_m, m_val in enumerate(cal_m):
            c_rows = cells_by_m[m_val]
            fit_ref = per_m_fits[str(m_val)]["saturation_fit"]
            sigma_fit = max(0.002, float(fit_ref["rmse_bits_per_res"]))
            p_b: list[float] = []
            y_b: list[float] = []
            for cr in c_rows:
                p_b.append(float(cr["P_total"]))
                seeds_g = cr["reusable_gain_per_seed"]
                if len(seeds_g) >= 2:
                    drawn = rng.choice(seeds_g, size=len(seeds_g), replace=True)
                    val_g = float(np.mean(drawn)) + float(rng.normal(0.0, 0.5 * sigma_fit))
                else:
                    val_g = float(seeds_g[0]) + float(rng.normal(0.0, sigma_fit))
                y_b.append(max(1.0e-5, val_g))
            bf = fit_reusable_gain_saturation_curve(p_b, y_b)
            b_p90 = float(bf["P_90"])
            b_p90_cal.append(b_p90)
            rel_obs_jitters.append(math.log(max(1.0, b_p90) / max(1.0, p90_cal[idx_m])))

        blaw = fit_infosd_sublinear_demand_law(cal_m, b_p90_cal)
        boot_alphas.append(float(blaw["alpha"]))
        obs_sd_log = max(0.03, float(np.std(rel_obs_jitters)))
        for m_b in bld_m:
            mean_pred = float(blaw["p_shared_params"]) + float(blaw["a_family_coeff_params"]) * (
                float(m_b) ** float(blaw["alpha"])
            )
            # Predictive draw includes Stage-2 finite-seed curve estimation noise
            pred_draw = mean_pred * math.exp(float(rng.normal(0.0, obs_sd_log)))
            boot_preds_p90[m_b].append(pred_draw)

    blind_predictions: dict[str, Any] = {}
    for m_b in bld_m:
        pred_p90 = float(law_p90["p_shared_params"]) + float(law_p90["a_family_coeff_params"]) * (
            float(m_b) ** float(law_p90["alpha"])
        )
        pred_p85 = float(law_p85["p_shared_params"]) + float(law_p85["a_family_coeff_params"]) * (
            float(m_b) ** float(law_p85["alpha"])
        )
        arr_b = np.asarray(boot_preds_p90[m_b], dtype=np.float64)
        pi_lo, pi_hi = np.quantile(arr_b, [0.025, 0.975]).tolist()

        entry_b: dict[str, Any] = {
            "m_superfamilies": int(m_b),
            "P_star_M_t": pred_p90,
            "predicted_P_90": pred_p90,
            "predicted_P_90_pi95": [float(pi_lo), float(pi_hi)],
            "predicted_P_85_crosscheck": pred_p85,
            "traditional_fixed_d_baseline_P_90": p_trad_p90,
            "traditional_fixed_d_baseline_P_85": p_trad_p85,
        }
        if c_t_bpp is not None and float(c_t_bpp) > 0.0:
            ct = float(c_t_bpp)
            k_sh = ct * float(law_p90["p_shared_params"])
            k_fm = ct * float(law_p90["a_family_coeff_params"]) * (float(m_b) ** float(law_p90["alpha"]))
            entry_b["infosd_ledger"] = compute_supply_demand_ledger(
                c_t=ct,
                total_params=pred_p90,
                k_shared_bits=k_sh,
                k_family_bits=k_fm,
            )
        blind_predictions[str(m_b)] = entry_b

    alpha_ci = np.quantile(np.asarray(boot_alphas, dtype=np.float64), [0.025, 0.975]).tolist()
    git_head = resolve_git_head_commit(repo_root if repo_root is not None else Path(output_pred_json).parent)

    payload: dict[str, Any] = {
        "schema": FROZEN_DEMAND_PREDICTION_SCHEMA,
        "experiment": EXPERIMENT_DEMAND_MATRIX,
        "frozen_at_utc": _now_utc(),
        "frozen_at_git_commit": git_head,
        "calibration_m_tiers": list(cal_m),
        "blind_m_tiers": list(bld_m),
        "calibration_fits": per_m_fits,
        "infosd_demand_law_P90": {
            **law_p90,
            "alpha_ci95": [float(alpha_ci[0]), float(alpha_ci[1])],
        },
        "infosd_demand_law_P85_crosscheck": law_p85,
        "traditional_fixed_d_constant_baseline": {
            "P_90_constant": p_trad_p90,
            "P_85_constant": p_trad_p85,
        },
        "blind_predictions": blind_predictions,
    }
    if c_t_bpp is not None and float(c_t_bpp) > 0.0:
        ct = float(c_t_bpp)
        payload["c_t"] = ct
        payload["K_shared"] = ct * float(law_p90["p_shared_params"])
        payload["A_family_bits_coeff"] = ct * float(law_p90["a_family_coeff_params"])

    atomic_write_canonical_infosd_json(Path(output_pred_json).resolve(), payload)
    return payload


freeze_exp1_demand_predictions = freeze_demand_predictions


def queue_demand_blind_specs(
    queue_json: Path | str,
    *,
    frozen_pred_json: Path | str,
    repo_root: Path | str | None = None,
    skip_git_head_check: bool = False,
    blind_m_tiers: Sequence[int] = DEMAND_BLIND_M_TIERS,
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
) -> dict[str, Any]:
    """Verify committed `frozen_demand_predictions.json` in Git HEAD, then emit blind demand queue."""
    pred_p = Path(frozen_pred_json).resolve()
    verify_frozen_prediction_committed(
        pred_p,
        repo_root=repo_root,
        expected_schema=ACCEPTED_FROZEN_DEMAND_SCHEMAS,
        skip_git_head_check=skip_git_head_check,
    )

    seed_map = _build_seed_map_for_tiers(capacity_tiers, multi_seed_tiers, seeds)
    target_realized = int(target_d_tokens) * int(epochs)
    specs: list[ProspectiveRunSpec] = []

    for m_val in sorted(int(m) for m in blind_m_tiers):
        for raw_tier in capacity_tiers:
            sc_id, p_nom = parse_nominal_params(raw_tier)
            for sd in seed_map[sc_id]:
                run_id = slugify_token(f"demand_blind_m{m_val}_{sc_id}_seed{sd}")
                specs.append(
                    ProspectiveRunSpec(
                        run_id=run_id,
                        experiment=EXPERIMENT_DEMAND_MATRIX,
                        phase=PHASE_BLIND,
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
                        frozen_prediction_rel_path=str(pred_p),
                    )
                )

    payload = {
        "schema": PROSPECTIVE_QUEUE_SCHEMA,
        "experiment": EXPERIMENT_DEMAND_MATRIX,
        "phase": PHASE_BLIND,
        "created_at_utc": _now_utc(),
        "frozen_prediction_sha256": sha256_file(pred_p),
        "blind_m_tiers": sorted(int(m) for m in blind_m_tiers),
        "n_specs": len(specs),
        "specs": [sp.to_dict() for sp in specs],
    }
    atomic_write_canonical_infosd_json(Path(queue_json).resolve(), payload)
    return payload


queue_exp1_stage2_specs = queue_demand_blind_specs


def evaluate_demand_blind(
    runs_dir: Path | str,
    frozen_pred_json: Path | str,
    output_receipt_json: Path | str,
    *,
    repo_root: Path | str | None = None,
    skip_git_head_check: bool = False,
) -> dict[str, Any]:
    """Verify Git-committed demand predictions, evaluate blind M observations, & emit receipt."""
    pred_p = Path(frozen_pred_json).resolve()
    frozen_doc = verify_frozen_prediction_committed(
        pred_p,
        repo_root=repo_root,
        expected_schema=ACCEPTED_FROZEN_DEMAND_SCHEMAS,
        skip_git_head_check=skip_git_head_check,
    )

    bld_m = [int(m) for m in frozen_doc["blind_m_tiers"]]
    r_dir = Path(runs_dir).resolve()
    blind_recs = _load_completed_receipts(
        r_dir, experiment=EXPERIMENT_DEMAND_MATRIX, allowed_m_set=set(bld_m)
    )
    by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in blind_recs:
        by_m[int(rec["m_superfamilies"])].append(rec)

    comparisons: dict[str, Any] = {}
    infosd_rel_errors: list[float] = []
    trad_rel_errors: list[float] = []
    pi_covered_flags: list[bool] = []

    for m_val in bld_m:
        recs_m = by_m.get(m_val, [])
        if len(recs_m) < 3:
            raise RuntimeError(
                f"Blind M={m_val} has only {len(recs_m)} completed receipts; need >= 3 capacity tiers."
            )
        p_vec, g_vec, cell_rows = _group_tier_observations(recs_m)
        obs_fit = fit_reusable_gain_saturation_curve(p_vec, g_vec)
        obs_p90 = float(obs_fit["P_90"])
        obs_p85 = float(obs_fit["P_85"])

        f_entry = frozen_doc["blind_predictions"][str(m_val)]
        pred_p90 = float(f_entry["predicted_P_90"])
        trad_p90 = float(f_entry["traditional_fixed_d_baseline_P_90"])
        pi_lo, pi_hi = [float(x) for x in f_entry["predicted_P_90_pi95"]]

        rel_err_infosd = abs(pred_p90 - obs_p90) / max(1.0, obs_p90)
        rel_err_trad = abs(trad_p90 - obs_p90) / max(1.0, obs_p90)
        in_pi95 = bool(pi_lo <= obs_p90 <= pi_hi)

        pred_p85 = float(f_entry["predicted_P_85_crosscheck"])
        trad_p85 = float(f_entry["traditional_fixed_d_baseline_P_85"])
        rel_err_p85 = abs(pred_p85 - obs_p85) / max(1.0, obs_p85)
        rel_err_trad_p85 = abs(trad_p85 - obs_p85) / max(1.0, obs_p85)

        infosd_rel_errors.append(rel_err_infosd)
        trad_rel_errors.append(rel_err_trad)
        pi_covered_flags.append(in_pi95)

        comparisons[str(m_val)] = {
            "m_superfamilies": m_val,
            "predicted_P_90": pred_p90,
            "observed_P_90": obs_p90,
            "predicted_P_90_pi95": [pi_lo, pi_hi],
            "within_pi95": in_pi95,
            "infosd_rel_error_pct": round(100.0 * rel_err_infosd, 3),
            "traditional_baseline_P_90": trad_p90,
            "traditional_rel_error_pct": round(100.0 * rel_err_trad, 3),
            "error_reduction_vs_traditional_factor": round(
                rel_err_trad / max(1.0e-9, rel_err_infosd), 3
            ),
            "crosscheck_P_85": {
                "predicted_P_85": pred_p85,
                "observed_P_85": obs_p85,
                "infosd_rel_error_pct": round(100.0 * rel_err_p85, 3),
                "traditional_rel_error_pct": round(100.0 * rel_err_trad_p85, 3),
            },
            "observed_saturation_fit": obs_fit,
            "cells": cell_rows,
        }

    mean_infosd_err = float(np.mean(infosd_rel_errors))
    mean_trad_err = float(np.mean(trad_rel_errors))
    receipt = {
        "schema": DEMAND_BLIND_RECEIPT_SCHEMA,
        "experiment": EXPERIMENT_DEMAND_MATRIX,
        "evaluated_at_utc": _now_utc(),
        "frozen_prediction_sha256": sha256_file(pred_p),
        "frozen_at_git_commit": frozen_doc.get("frozen_at_git_commit", "unknown"),
        "evaluated_at_git_commit": resolve_git_head_commit(repo_root if repo_root is not None else pred_p.parent),
        "blind_m_tiers": bld_m,
        "mean_infosd_rel_error_pct": round(100.0 * mean_infosd_err, 3),
        "mean_traditional_rel_error_pct": round(100.0 * mean_trad_err, 3),
        "mean_error_reduction_fraction": round(
            1.0 - (mean_infosd_err / max(1.0e-9, mean_trad_err)), 4
        ),
        "pi95_coverage_rate": float(np.mean([1.0 if f else 0.0 for f in pi_covered_flags])),
        "blind_comparisons": comparisons,
    }
    atomic_write_canonical_infosd_json(Path(output_receipt_json).resolve(), receipt)
    return receipt


evaluate_exp1_demand_blind = evaluate_demand_blind


# --------------------------------------------------------------------------- #
# Supply Data Collapse: Zero-Free-Parameter Freeze & Zero-Refit Data Collapse
# --------------------------------------------------------------------------- #


def queue_supply_calibration_specs(
    queue_json: Path | str,
    *,
    m_superfamilies: int = 4096,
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
) -> dict[str, Any]:
    """Generate Supply Data Collapse calibration queue (`Config A` ONLY on the fixed `(D, M)` natural corpus)."""
    seed_map = _build_seed_map_for_tiers(capacity_tiers, multi_seed_tiers, seeds)
    target_realized = int(target_d_tokens) * int(epochs)
    specs: list[ProspectiveRunSpec] = []

    for raw_tier in capacity_tiers:
        sc_id, p_nom = parse_nominal_params(raw_tier)
        for sd in seed_map[sc_id]:
            run_id = slugify_token(f"supply_cal_cfga_m{int(m_superfamilies)}_{sc_id}_seed{sd}")
            specs.append(
                ProspectiveRunSpec(
                    run_id=run_id,
                    experiment=EXPERIMENT_SUPPLY_COLLAPSE,
                    phase=PHASE_CALIBRATION,
                    config_id=CONFIG_A_ID,
                    scale_id=sc_id,
                    target_p_total=p_nom,
                    m_superfamilies=int(m_superfamilies),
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
        "experiment": EXPERIMENT_SUPPLY_COLLAPSE,
        "phase": PHASE_CALIBRATION,
        "created_at_utc": _now_utc(),
        "config_id": CONFIG_A_ID,
        "m_superfamilies": int(m_superfamilies),
        "n_specs": len(specs),
        "specs": [sp.to_dict() for sp in specs],
    }
    atomic_write_canonical_infosd_json(Path(queue_json).resolve(), payload)
    return payload


queue_exp2_stage1_specs = queue_supply_calibration_specs


def freeze_supply_predictions(
    runs_dir: Path | str,
    random_supply_json: Path | str,
    output_pred_json: Path | str,
    *,
    m_superfamilies: int = 4096,
    blind_configs: Sequence[str] = (CONFIG_B_ID, CONFIG_C_MLM40_ID),
    allow_reuse_demand_config_a: bool = True,
    allow_reuse_exp1_config_a: bool | None = None,
    n_bootstrap: int = 1000,
    seed: int = 20261209,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Freeze zero-free-parameter supply predictions `P_hat_{90,j} = [c_A(14)/c_j(14)] P_{90,A}`.

    Uses ONLY:
      1. Pure-random calibrated `c_A(14), c_B(14), c_C(14)` (zero natural data!), and
      2. Config A's natural saturation curve on `(D, M = 4096)`.
    Refuses to execute if any blind Config B or Config C natural receipt already exists!
    """
    eff_reuse_demand = (
        bool(allow_reuse_exp1_config_a)
        if allow_reuse_exp1_config_a is not None
        else bool(allow_reuse_demand_config_a)
    )
    r_dir = Path(runs_dir).resolve()
    bld_cfgs = [str(c).strip().lower() for c in blind_configs]
    existing_blind = _load_completed_receipts(
        r_dir,
        allowed_m_set={int(m_superfamilies)},
        allowed_configs=set(bld_cfgs),
    )
    if existing_blind:
        raise RuntimeError(
            f"Prospective pre-registration violation: found {len(existing_blind)} completed natural "
            f"receipts for blind configs {bld_cfgs} BEFORE freezing supply predictions!"
        )

    rand_doc = json.loads(Path(random_supply_json).resolve().read_text(encoding="utf-8"))
    if rand_doc.get("schema") not in ACCEPTED_RANDOM_SUPPLY_SCHEMAS:
        raise ValueError(
            f"Invalid random supply calibration schema {rand_doc.get('schema')!r} in {random_supply_json}"
        )
    rand_cfgs = rand_doc["configs"]
    if CONFIG_A_ID not in rand_cfgs:
        raise KeyError(f"Missing {CONFIG_A_ID!r} in {random_supply_json}")
    c_a = float(rand_cfgs[CONFIG_A_ID]["c_t"])
    if c_a <= 0.0:
        raise ValueError(f"Pure-random calibrated c_A(14) must be > 0, got {c_a}")

    # Load Config A natural receipts (accepting either supply_data_collapse calibration or shared demand Config A)
    cfga_recs = _load_completed_receipts(
        r_dir,
        experiment=EXPERIMENT_SUPPLY_COLLAPSE,
        allowed_m_set={int(m_superfamilies)},
        allowed_configs={CONFIG_A_ID},
    )
    if len(cfga_recs) < 3 and eff_reuse_demand:
        cfga_recs = _load_completed_receipts(
            r_dir,
            experiment=EXPERIMENT_DEMAND_MATRIX,
            allowed_m_set={int(m_superfamilies)},
            allowed_configs={CONFIG_A_ID},
        )
    if len(cfga_recs) < 3:
        raise RuntimeError(
            f"Config A on M={m_superfamilies} has only {len(cfga_recs)} completed receipts; need >= 3 tiers."
        )

    p_vec_a, g_vec_a, cells_a = _group_tier_observations(cfga_recs)
    fit_a = fit_reusable_gain_saturation_curve(p_vec_a, g_vec_a)
    p90_a = float(fit_a["P_90"])
    p85_a = float(fit_a["P_85"])
    k_reuse_hat = float(c_a * p90_a)

    # Bootstrap uncertainty from Config A seed/curve residuals
    rng = np.random.default_rng(int(seed))
    sigma_a = max(0.002, float(fit_a["rmse_bits_per_res"]))
    boot_p90_a: list[float] = []
    for _ in range(max(100, int(n_bootstrap))):
        pb: list[float] = []
        yb: list[float] = []
        for cr in cells_a:
            pb.append(float(cr["P_total"]))
            sg = cr["reusable_gain_per_seed"]
            if len(sg) >= 2:
                val = float(np.mean(rng.choice(sg, size=len(sg), replace=True))) + float(
                    rng.normal(0.0, 0.5 * sigma_a)
                )
            else:
                val = float(sg[0]) + float(rng.normal(0.0, sigma_a))
            yb.append(max(1.0e-5, val))
        bf = fit_reusable_gain_saturation_curve(pb, yb)
        boot_p90_a.append(float(bf["P_90"]))

    obs_sd_log_a = max(
        0.04,
        float(np.std([math.log(max(1.0, x) / max(1.0, p90_a)) for x in boot_p90_a])),
    )

    blind_preds: dict[str, Any] = {}
    c_map: dict[str, float] = {CONFIG_A_ID: c_a}
    for cid in bld_cfgs:
        if cid not in rand_cfgs:
            raise KeyError(f"Missing pure-random calibration for blind config {cid!r}")
        c_j = float(rand_cfgs[cid]["c_t"])
        if c_j <= 0.0:
            raise ValueError(f"Pure-random calibrated c_j(14) for {cid!r} must be > 0, got {c_j}")
        c_map[cid] = c_j
        ratio = c_a / c_j
        pred_p90_j = ratio * p90_a
        pred_p85_j = ratio * p85_a
        draws_j = [
            ratio * b_pa * math.exp(float(rng.normal(0.0, obs_sd_log_a)))
            for b_pa in boot_p90_a
        ]
        pi_lo, pi_hi = np.quantile(np.asarray(draws_j, dtype=np.float64), [0.025, 0.975]).tolist()
        blind_preds[cid] = {
            "config_id": cid,
            "c_t": c_j,
            "supply_ratio_c_A_over_c_j": ratio,
            "P_star_M_t": pred_p90_j,
            "predicted_P_90": pred_p90_j,
            "predicted_P_90_pi95": [float(pi_lo), float(pi_hi)],
            "predicted_P_85_crosscheck": pred_p85_j,
            "traditional_c_blind_baseline_P_90": p90_a,
        }

    git_head = resolve_git_head_commit(repo_root if repo_root is not None else Path(output_pred_json).parent)
    payload: dict[str, Any] = {
        "schema": FROZEN_SUPPLY_PREDICTION_SCHEMA,
        "experiment": EXPERIMENT_SUPPLY_COLLAPSE,
        "frozen_at_utc": _now_utc(),
        "frozen_at_git_commit": git_head,
        "m_superfamilies": int(m_superfamilies),
        "reference_config_id": CONFIG_A_ID,
        "blind_configs": bld_cfgs,
        "random_supply_sha256": sha256_file(Path(random_supply_json).resolve()),
        "c_t_by_config": c_map,
        "c_t": c_a,
        "K_reuse": k_reuse_hat,
        "config_a_natural_fit": {
            "P_90_A": p90_a,
            "P_85_A": p85_a,
            "saturation_fit": fit_a,
            "cells": cells_a,
        },
        # Pre-registered zero-refit dimensionless master curve y_master(eta) = y_max_A * 9*eta^gamma_A / (1 + 9*eta^gamma_A)
        "zero_refit_master_curve": {
            "y_max_bits_per_res": float(fit_a["y_max_bits_per_res"]),
            "hill_gamma": float(fit_a["hill_gamma"]),
            "eta_50": float(1.0 / (9.0 ** (1.0 / max(0.25, float(fit_a["hill_gamma"]))))),
        },
        "blind_predictions": blind_preds,
    }
    atomic_write_canonical_infosd_json(Path(output_pred_json).resolve(), payload)
    return payload


freeze_exp2_supply_predictions = freeze_supply_predictions


def queue_supply_blind_specs(
    queue_json: Path | str,
    *,
    frozen_pred_json: Path | str,
    repo_root: Path | str | None = None,
    skip_git_head_check: bool = False,
    blind_configs: Sequence[str] = (CONFIG_B_ID, CONFIG_C_MLM40_ID),
    m_superfamilies: int = 4096,
    capacity_tiers: Sequence[str] = PROSPECTIVE_CAPACITY_TIERS,
    multi_seed_tiers: Sequence[str] = DEFAULT_MULTI_SEED_TIERS,
    seeds: Sequence[int] = DEFAULT_PROSPECTIVE_SEEDS,
    target_d_tokens: int = DEFAULT_TARGET_D_TOKENS,
    epochs: int = DEFAULT_TARGET_EPOCHS,
    bpe_vocab_size: int = DEFAULT_BPE_VOCAB_SIZE,
    config_c_mask_rate: float | None = None,
    batch_size: int = 64,
    grad_accum_steps: int = 1,
    precision: str = "bf16",
    eval_draws: int = DEFAULT_EVAL_DRAWS,
    eval_max_sequences: int | None = None,
) -> dict[str, Any]:
    """Verify Git-committed `frozen_supply_predictions.json` in HEAD, then emit Config B & C blind queue."""
    pred_p = Path(frozen_pred_json).resolve()
    verify_frozen_prediction_committed(
        pred_p,
        repo_root=repo_root,
        expected_schema=ACCEPTED_FROZEN_SUPPLY_SCHEMAS,
        skip_git_head_check=skip_git_head_check,
    )

    seed_map = _build_seed_map_for_tiers(capacity_tiers, multi_seed_tiers, seeds)
    target_realized = int(target_d_tokens) * int(epochs)
    specs: list[ProspectiveRunSpec] = []

    for raw_cfg in blind_configs:
        cid = str(raw_cfg).strip().lower()
        if cid == CONFIG_A_ID:
            raise ValueError("Blind supply queue must only include blind configs (e.g. Config B & C)")
        m_rate = default_training_mask_rate_for_config(
            cid,
            override=config_c_mask_rate if is_bpe_config(cid) else None,
        )
        for raw_tier in capacity_tiers:
            sc_id, p_nom = parse_nominal_params(raw_tier)
            for sd in seed_map[sc_id]:
                run_id = slugify_token(f"supply_blind_{cid}_m{int(m_superfamilies)}_{sc_id}_seed{sd}")
                specs.append(
                    ProspectiveRunSpec(
                        run_id=run_id,
                        experiment=EXPERIMENT_SUPPLY_COLLAPSE,
                        phase=PHASE_BLIND,
                        config_id=cid,
                        scale_id=sc_id,
                        target_p_total=p_nom,
                        m_superfamilies=int(m_superfamilies),
                        target_d_tokens=int(target_d_tokens),
                        epochs=int(epochs),
                        target_realized_tokens=target_realized,
                        seed=int(sd),
                        training_mask_rate=m_rate,
                        bpe_vocab_size=int(bpe_vocab_size),
                        batch_size=int(batch_size),
                        grad_accum_steps=int(grad_accum_steps),
                        precision=precision,
                        eval_draws=int(eval_draws),
                        eval_max_sequences=eval_max_sequences,
                        frozen_prediction_rel_path=str(pred_p),
                    )
                )

    payload = {
        "schema": PROSPECTIVE_QUEUE_SCHEMA,
        "experiment": EXPERIMENT_SUPPLY_COLLAPSE,
        "phase": PHASE_BLIND,
        "created_at_utc": _now_utc(),
        "frozen_prediction_sha256": sha256_file(pred_p),
        "blind_configs": [str(c).strip().lower() for c in blind_configs],
        "m_superfamilies": int(m_superfamilies),
        "n_specs": len(specs),
        "specs": [sp.to_dict() for sp in specs],
    }
    atomic_write_canonical_infosd_json(Path(queue_json).resolve(), payload)
    return payload


queue_exp2_stage2_specs = queue_supply_blind_specs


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


def evaluate_supply_collapse(
    runs_dir: Path | str,
    frozen_pred_json: Path | str,
    output_receipt_json: Path | str,
    *,
    allow_reuse_demand_config_a: bool = True,
    allow_reuse_exp1_config_a: bool | None = None,
    repo_root: Path | str | None = None,
    skip_git_head_check: bool = False,
) -> dict[str, Any]:
    """Evaluate zero-free-parameter supply blind predictions AND zero-refit `eta(14)` data collapse."""
    eff_reuse_demand = (
        bool(allow_reuse_exp1_config_a)
        if allow_reuse_exp1_config_a is not None
        else bool(allow_reuse_demand_config_a)
    )
    pred_p = Path(frozen_pred_json).resolve()
    frozen_doc = verify_frozen_prediction_committed(
        pred_p,
        repo_root=repo_root,
        expected_schema=ACCEPTED_FROZEN_SUPPLY_SCHEMAS,
        skip_git_head_check=skip_git_head_check,
    )

    m_val = int(frozen_doc["m_superfamilies"])
    bld_cfgs = [str(c) for c in frozen_doc["blind_configs"]]
    all_cfgs = [CONFIG_A_ID, *bld_cfgs]
    c_map = {str(k): float(v) for k, v in frozen_doc["c_t_by_config"].items()}
    k_reuse_hat = float(frozen_doc["K_reuse"])
    p90_a_frozen = float(frozen_doc["config_a_natural_fit"]["P_90_A"])

    r_dir = Path(runs_dir).resolve()
    curves_by_cfg: dict[str, dict[str, Any]] = {}
    raw_logp_curves: list[tuple[np.ndarray, np.ndarray]] = []
    eta_log_curves: list[tuple[np.ndarray, np.ndarray]] = []

    all_p_joint: list[float] = []
    all_eta_joint: list[float] = []
    all_y_joint: list[float] = []
    blind_eta_points: list[float] = []
    blind_y_points: list[float] = []

    for cid in all_cfgs:
        recs_c = _load_completed_receipts(
            r_dir,
            experiment=EXPERIMENT_SUPPLY_COLLAPSE,
            allowed_m_set={m_val},
            allowed_configs={cid},
        )
        if cid == CONFIG_A_ID and len(recs_c) < 3 and eff_reuse_demand:
            recs_c = _load_completed_receipts(
                r_dir,
                experiment=EXPERIMENT_DEMAND_MATRIX,
                allowed_m_set={m_val},
                allowed_configs={CONFIG_A_ID},
            )
        if len(recs_c) < 3:
            raise RuntimeError(
                f"Config {cid!r} on M={m_val} has only {len(recs_c)} completed receipts; need >= 3 tiers."
            )
        p_vec, g_vec, cell_rows = _group_tier_observations(recs_c)
        sat_fit = fit_reusable_gain_saturation_curve(p_vec, g_vec)
        c_j = float(c_map[cid])
        p_np = np.asarray(p_vec, dtype=np.float64)
        y_np = np.asarray(g_vec, dtype=np.float64)
        eta_np = (c_j * p_np) / max(1.0e-9, k_reuse_hat)

        for cr, eta_val in zip(cell_rows, eta_np.tolist()):
            cr["c_t"] = c_j
            cr["eta_t"] = float(eta_val)

        raw_logp_curves.append((np.log10(p_np), y_np))
        eta_log_curves.append((np.log10(eta_np), y_np))

        all_p_joint.extend(p_np.tolist())
        all_eta_joint.extend(eta_np.tolist())
        all_y_joint.extend(y_np.tolist())
        if cid != CONFIG_A_ID:
            blind_eta_points.extend(eta_np.tolist())
            blind_y_points.extend(y_np.tolist())

        curves_by_cfg[cid] = {
            "config_id": cid,
            "c_t": c_j,
            "saturation_fit": sat_fit,
            "cells": cell_rows,
        }

    # 1. Blind P_90 prediction comparisons for Config B & Config C
    blind_comparisons: dict[str, Any] = {}
    infosd_errs: list[float] = []
    trad_errs: list[float] = []
    pi_hits: list[bool] = []

    for cid in bld_cfgs:
        obs_fit = curves_by_cfg[cid]["saturation_fit"]
        obs_p90 = float(obs_fit["P_90"])
        obs_p85 = float(obs_fit["P_85"])
        f_pred = frozen_doc["blind_predictions"][cid]
        pred_p90 = float(f_pred["predicted_P_90"])
        pred_p85 = float(f_pred["predicted_P_85_crosscheck"])
        pi_lo, pi_hi = [float(x) for x in f_pred["predicted_P_90_pi95"]]

        err_infosd = abs(pred_p90 - obs_p90) / max(1.0, obs_p90)
        err_trad = abs(p90_a_frozen - obs_p90) / max(1.0, obs_p90)
        in_pi = bool(pi_lo <= obs_p90 <= pi_hi)

        infosd_errs.append(err_infosd)
        trad_errs.append(err_trad)
        pi_hits.append(in_pi)

        blind_comparisons[cid] = {
            "config_id": cid,
            "c_t": float(c_map[cid]),
            "predicted_P_90": pred_p90,
            "observed_P_90": obs_p90,
            "predicted_P_90_pi95": [pi_lo, pi_hi],
            "within_pi95": in_pi,
            "infosd_rel_error_pct": round(100.0 * err_infosd, 3),
            "traditional_c_blind_P_90": p90_a_frozen,
            "traditional_rel_error_pct": round(100.0 * err_trad, 3),
            "error_reduction_vs_traditional_factor": round(
                err_trad / max(1.0e-9, err_infosd), 3
            ),
            "crosscheck_P_85": {
                "predicted_P_85": pred_p85,
                "observed_P_85": obs_p85,
                "infosd_rel_error_pct": round(100.0 * abs(pred_p85 - obs_p85) / max(1.0, obs_p85), 3),
            },
        }

    # 2. Zero-Refit Data Collapse Evaluation
    disp_raw = _pairwise_inter_curve_dispersion(raw_logp_curves)
    disp_eta = _pairwise_inter_curve_dispersion(eta_log_curves)

    mc = frozen_doc["zero_refit_master_curve"]
    y_max_a = float(mc["y_max_bits_per_res"])
    gamma_a = float(mc["hill_gamma"])
    eta_50_a = float(mc["eta_50"])

    eta_all_np = np.asarray(all_eta_joint, dtype=np.float64)
    y_all_np = np.asarray(all_y_joint, dtype=np.float64)
    y_master_all = evaluate_hill_curve(eta_all_np, y_max=y_max_a, p_50=eta_50_a, gamma=gamma_a)
    ss_res_master_all = float(np.sum((y_all_np - y_master_all) ** 2))
    ss_tot_all = float(np.sum((y_all_np - float(np.mean(y_all_np))) ** 2))
    zero_refit_joint_r2 = 1.0 - (ss_res_master_all / ss_tot_all) if ss_tot_all > 1e-12 else 1.0
    zero_refit_joint_rmse = math.sqrt(ss_res_master_all / float(max(1, y_all_np.size)))

    # Blind-only points (Configs B & C ONLY) against Config A's frozen master curve (0 refit params!)
    eta_bld_np = np.asarray(blind_eta_points, dtype=np.float64)
    y_bld_np = np.asarray(blind_y_points, dtype=np.float64)
    y_master_bld = evaluate_hill_curve(eta_bld_np, y_max=y_max_a, p_50=eta_50_a, gamma=gamma_a)
    ss_res_bld = float(np.sum((y_bld_np - y_master_bld) ** 2))
    ss_tot_bld = float(np.sum((y_bld_np - float(np.mean(y_bld_np))) ** 2))
    zero_refit_blind_r2 = 1.0 - (ss_res_bld / ss_tot_bld) if ss_tot_bld > 1e-12 else 1.0
    zero_refit_blind_rmse = math.sqrt(ss_res_bld / float(max(1, y_bld_np.size)))

    # Compare against unrescaled raw P_total against Config A's curve y_A(P_total)
    p_all_np = np.asarray(all_p_joint, dtype=np.float64)
    p50_a_raw = float(frozen_doc["config_a_natural_fit"]["saturation_fit"]["P_50"])
    y_unrescaled_all = evaluate_hill_curve(p_all_np, y_max=y_max_a, p_50=p50_a_raw, gamma=gamma_a)
    ss_res_unrescaled = float(np.sum((y_all_np - y_unrescaled_all) ** 2))
    raw_unrescaled_r2 = 1.0 - (ss_res_unrescaled / ss_tot_all) if ss_tot_all > 1e-12 else 0.0
    raw_joint_refit = fit_reusable_gain_saturation_curve(all_p_joint, all_y_joint)

    rmsd_before = float(disp_raw["inter_curve_rmsd"])
    rmsd_after = float(disp_eta["inter_curve_rmsd"])
    var_before = float(disp_raw["mean_inter_curve_variance"])
    var_after = float(disp_eta["mean_inter_curve_variance"])

    receipt = {
        "schema": SUPPLY_COLLAPSE_RECEIPT_SCHEMA,
        "experiment": EXPERIMENT_SUPPLY_COLLAPSE,
        "evaluated_at_utc": _now_utc(),
        "frozen_prediction_sha256": sha256_file(pred_p),
        "frozen_at_git_commit": frozen_doc.get("frozen_at_git_commit", "unknown"),
        "evaluated_at_git_commit": resolve_git_head_commit(repo_root if repo_root is not None else pred_p.parent),
        "m_superfamilies": m_val,
        "K_reuse": k_reuse_hat,
        "c_t_by_config": c_map,
        "mean_infosd_rel_error_pct": round(100.0 * float(np.mean(infosd_errs)), 3),
        "mean_traditional_rel_error_pct": round(100.0 * float(np.mean(trad_errs)), 3),
        "pi95_coverage_rate": float(np.mean([1.0 if h else 0.0 for h in pi_hits])),
        "blind_saturation_comparisons": blind_comparisons,
        "zero_refit_data_collapse": {
            "n_refitted_parameters": 0,
            "inter_curve_rmsd_before_rescaling_bits_per_res": rmsd_before,
            "inter_curve_rmsd_after_eta_rescaling_bits_per_res": rmsd_after,
            "rmsd_reduction_fraction": (
                1.0 - (rmsd_after / rmsd_before) if rmsd_before > 1.0e-12 else 0.0
            ),
            "inter_curve_variance_before_rescaling": var_before,
            "inter_curve_variance_after_eta_rescaling": var_after,
            "variance_reduction_fraction": (
                1.0 - (var_after / var_before) if var_before > 1.0e-15 else 0.0
            ),
            "raw_p_total_vs_config_a_r2": float(raw_unrescaled_r2),
            "raw_p_total_best_single_curve_r2": float(raw_joint_refit["hill_r2"]),
            "zero_refit_eta_joint_master_r2": float(zero_refit_joint_r2),
            "zero_refit_eta_joint_master_rmse_bits_per_res": float(zero_refit_joint_rmse),
            "zero_refit_eta_blind_only_r2": float(zero_refit_blind_r2),
            "zero_refit_eta_blind_only_rmse_bits_per_res": float(zero_refit_blind_rmse),
        },
        "curves_by_config": curves_by_cfg,
    }
    atomic_write_canonical_infosd_json(Path(output_receipt_json).resolve(), receipt)
    return receipt


evaluate_exp2_supply_collapse = evaluate_supply_collapse


__all__ = [
    "ACCEPTED_BUNDLE_SCHEMAS",
    "ACCEPTED_FROZEN_DEMAND_SCHEMAS",
    "ACCEPTED_FROZEN_SUPPLY_SCHEMAS",
    "ACCEPTED_RANDOM_SUPPLY_SCHEMAS",
    "ACCEPTED_RUN_RECEIPT_SCHEMAS",
    "ALL_PROSPECTIVE_CONFIG_IDS",
    "ALLOWED_PHASES",
    "BUNDLE_SCHEMA",
    "CANONICAL_PHASES",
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
    "EXP1_ALL_M_TIERS",
    "EXP1_BLIND_M_TIERS",
    "EXP1_BUNDLE_SCHEMA",
    "EXP1_CALIBRATION_M_TIERS",
    "EXPERIMENT_DEMAND_MATRIX",
    "EXPERIMENT_SUPPLY_COLLAPSE",
    "FROZEN_DEMAND_PREDICTION_SCHEMA",
    "FROZEN_SUPPLY_PREDICTION_SCHEMA",
    "LEGACY_EXP1_BUNDLE_SCHEMA",
    "LEGACY_PHASE_EXP1_STAGE1",
    "LEGACY_PHASE_EXP1_STAGE2",
    "LEGACY_PHASE_EXP2_BLIND_BC",
    "LEGACY_PHASE_EXP2_CALIBRATE_A",
    "LEGACY_PHASE_EXP2_STAGE1",
    "LEGACY_PHASE_EXP2_STAGE2",
    "LEGACY_RANDOM_SUPPLY_CALIBRATION_SCHEMA",
    "PHASE_BLIND",
    "PHASE_CALIBRATION",
    "PHASE_EXP1_STAGE1",
    "PHASE_EXP1_STAGE2",
    "PHASE_EXP2_STAGE1",
    "PHASE_EXP2_STAGE2",
    "PROSPECTIVE_CAPACITY_TIERS",
    "PROSPECTIVE_NOMINAL_PARAMS",
    "PROSPECTIVE_QUEUE_SCHEMA",
    "PROSPECTIVE_RUN_RECEIPT_SCHEMA",
    "ProspectiveNaturalBundle",
    "ProspectiveRunSpec",
    "ProspectiveSequenceModel",
    "RANDOM_SUPPLY_CALIBRATION_SCHEMA",
    "SUPPLY_COLLAPSE_RECEIPT_SCHEMA",
    "atomic_write_canonical_infosd_json",
    "build_exp1_controlled_bundles",
    "build_fixed_d_demand_bundles",
    "build_prospective_model",
    "calibrate_pure_random_supply",
    "calibrate_random_supply",
    "canonicalize_experiment_name",
    "canonicalize_prospective_phase",
    "collect_aa20_split_masked_logits",
    "collect_bpe_split_unified_aa20_logits",
    "compute_bpe_single_residue_20aa_logprobs",
    "count_prospective_parameters",
    "deterministic_residue_15pct_mask",
    "enforce_prospective_phase_and_blind_gate",
    "evaluate_demand_blind",
    "evaluate_exp1_demand_blind",
    "evaluate_exp2_supply_collapse",
    "evaluate_hill_curve",
    "evaluate_logits_at_fixed_temperature",
    "evaluate_supply_collapse",
    "evaluate_unified_three_tier_readout",
    "execute_prospective_run",
    "fit_infosd_sublinear_demand_law",
    "fit_reusable_gain_saturation_curve",
    "freeze_demand_predictions",
    "freeze_exp1_demand_predictions",
    "freeze_exp2_supply_predictions",
    "freeze_supply_predictions",
    "is_bpe_config",
    "is_prospective_run_completed",
    "parse_nominal_params",
    "queue_demand_blind_specs",
    "queue_demand_calibration_specs",
    "queue_exp1_stage1_specs",
    "queue_exp1_stage2_specs",
    "queue_exp2_stage1_specs",
    "queue_exp2_stage2_specs",
    "queue_supply_blind_specs",
    "queue_supply_calibration_specs",
    "run_prospective_worker_queue",
    "solve_prospective_config_architecture",
    "total_variation_distance",
    "verify_frozen_prediction_committed",
]
