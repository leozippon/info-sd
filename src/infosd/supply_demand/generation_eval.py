"""Module 1: Controlled Checkpoint Unconditional Sampling, Training-Set Similarity & AF3 Confidence.

Implements resumable, sharded unconditional generation evaluation across controlled
``VariableLengthProteinTransformer`` checkpoints (``0.5M..650M`` across ``p2_uniref50_240m``,
``stage2_large_25m``, ``stage2_inversion``, ``probing_trajectories``, ``supply_stage2_muon``,
``knob3_m2000``, and ``p2_m4096``):
  1. Unconditional token sampling under ``AR`` (ancestral from ``<BOS>``, ``T=1.0``, stopping at
     ``<EOS>`` or drawn target length cap, masked to 20 canonical tokens + ``<EOS>``),
     ``MDM`` (``oa_uniform``, 64-step uniform-random iterative unmasking from all-``<MASK>``),
     and ``MLM-15%`` (64-step uniform-random iterative unmasking from all-``<MASK>``, plus
     optional 20-step 15%-remask Gibbs refinement diagnostic).
  2. Per-sample native model log-likelihood (``bits/res``), Shannon AA entropy ``H_seq``, and
     ``distinct_5mer`` ratio with regular-sequence gate ``H_seq >= 3.0`` bits.
  3. Nearest-training-example sequence identity (``max_train_seq_id`` in ``[0.0, 1.0]``) against
     each checkpoint's exact ``train_*.npz`` corpus via ``diamond blastp --ultra-sensitive`` +
     exact substring + BLOSUM62 Smith-Waterman fallback for short sequences (returning ``0.0``
     cleanly when no significant hit exists).
  4. Sharded, resumable ``AlphaFold 3`` (``run_alphafold.py --norun_data_pipeline``) single-chain
     confidence runner & parser sorted by XLA length bucket, reporting
     ``structural_confidence_pass_rate`` (``pLDDT >= 70 & pTM >= 0.50 & H_seq >= 3.0``),
     ``max_train_seq_id`` memorization summary, and ``novel_confident_yield`` (``< 0.30`` and
     ``< 0.20``), aligned against checkpoint ``Delta_cal(theta)`` (``<= 0.25`` vs ``> 0.25``)
     and Eq. (4b) ``E_max``.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..distributed_eval import (
    build_canonical_batches,
    gather_indexed_objects,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..probing.extractor import LoadedCheckpoint, load_stage2_checkpoint
from .corpus import (
    atomic_write_json_with_sha256,
    load_packed_split_npz,
    seq_sha256,
)
from .evaluation import NUM_EVAL_STRATA, _deterministic_valid_mask, evaluate_split_native
from .objectives import (
    PackedSequenceStore,
    decode_aa_tokens,
    encode_aa_sequence,
    prepare_ar_batch,
)
from .production_criteria import (
    ObjectiveSupplyProfile,
    compute_safe_stopping_horizon,
    default_supply_profiles,
    estimate_k_useful_bits,
)
from .spec import (
    AA20,
    BOS_TOKEN_ID,
    LN2,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    SCALE_SPECS,
    VOCAB_AA,
    canonicalize_objective,
    default_mask_rate_for_objective,
    is_fixed_mask_objective,
    objective_display_name,
    slugify_token,
)
from ..core.io import assert_no_forbidden_infra_strings

GENERATION_EVAL_CHECKPOINT_SCHEMA = "controlled_generation_checkpoint_eval_v1"
GENERATION_EVAL_CAMPAIGN_SCHEMA = "controlled_generation_campaign_summary_v1"
GENERATED_SAMPLE_SCHEMA = "controlled_generation_sample_v1"
AF3_SCORE_RECEIPT_SCHEMA = "af3_single_sequence_confidence_v1"

DEFAULT_SAMPLE_COUNT: int = 64
DEFAULT_MIN_SAMPLE_LEN: int = 60
DEFAULT_MAX_SAMPLE_LEN: int = 320
DEFAULT_UNMASK_STEPS: int = 64
DEFAULT_GIBBS_POLISH_STEPS: int = 20
DEFAULT_GIBBS_REMASK_RATE: float = 0.15
DEFAULT_SAMPLING_TEMPERATURE: float = 1.0

REGULAR_SEQUENCE_MIN_H_BITS: float = 3.0
CONFIDENT_MIN_PLDDT: float = 70.0
CONFIDENT_MIN_PTM: float = 0.50
CALIBRATED_MAX_DELTA_CAL_BITS: float = 0.25

DEFAULT_AF3_BUCKETS: tuple[int, ...] = (128, 256, 384, 512)
DEFAULT_AF3_PYTHON: str = "/alphafold3_venv/bin/python3"
DEFAULT_AF3_SCRIPT: str = "/app/alphafold/run_alphafold.py"
DEFAULT_AF3_MODEL_DIR: str = "/app/alphafold/models"
DEFAULT_DIAMOND_REL: Path = Path("external/tools/diamond/diamond")

AA20_SET: frozenset[str] = frozenset(AA20)

# Standard NCBI BLOSUM62 matrix over AA20 = "ACDEFGHIKLMNPQRSTVWY" for exact short-sequence SW fallback.
_BLOSUM62_ROWS: tuple[tuple[int, ...], ...] = (
    ( 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2),  # A
    ( 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2),  # C
    (-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3),  # D
    (-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2),  # E
    (-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3),  # F
    ( 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3),  # G
    (-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2),  # H
    (-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1),  # I
    (-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2),  # K
    (-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1),  # L
    (-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1),  # M
    (-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2),  # N
    (-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3),  # P
    (-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1),  # Q
    (-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2),  # R
    ( 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2),  # S
    ( 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2),  # T
    ( 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1),  # V
    (-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2),  # W
    (-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7),  # Y
)
BLOSUM62_MATRIX: np.ndarray = np.asarray(_BLOSUM62_ROWS, dtype=np.int32)
# Karlin-Altschul gapped BLOSUM62 (gap open 11, extend 1) statistical parameters (NCBI BLASTP):
_KA_LAMBDA: float = 0.267
_KA_K: float = 0.041
SW_SIGNIFICANCE_MAX_EVALUE: float = 1e-3

KNOWN_BUNDLE_CANDIDATES: tuple[str, ...] = (
    "p2_uniref50_240m_bundle",
    "stage2_large_25m",
    "stage2_bundle",
    "p2_m4096_bundle",
    "knob3_m2000",
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _autocast_ctx(device: torch.device, precision: str) -> Any:
    if precision == "bf16" and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _deterministic_seed(base_seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}|{tag}".encode("utf-8")).hexdigest()
    return int(int(digest[:12], 16) % 2_147_483_000) + 17


# --------------------------------------------------------------------------- #
# 1. Sequence Complexity & Regular-Sequence Gate (Experiment 4.1 Aligned)
# --------------------------------------------------------------------------- #


def is_canonical_aa20(sequence: str) -> bool:
    return bool(sequence) and (set(sequence) <= AA20_SET)


def sequence_shannon_entropy_bits(sequence: str) -> float:
    """Per-sequence amino-acid Shannon entropy ``H_seq`` in bits (0.0 for empty/homopolymer)."""
    if not sequence:
        return 0.0
    counts = Counter(sequence)
    n = float(len(sequence))
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


def sequence_distinct_5mer_ratio(sequence: str) -> float:
    """Fraction of overlapping 5-mers that are distinct (0.0 if ``len(sequence) < 5``)."""
    n_k = len(sequence) - 4
    if n_k <= 0:
        return 0.0
    return float(len({sequence[i : i + 5] for i in range(n_k)}) / float(n_k))


def longest_homopolymer_fraction(sequence: str) -> float:
    """Longest identical consecutive amino-acid run divided by sequence length."""
    if not sequence:
        return 0.0
    best = 1
    cur = 1
    for idx in range(1, len(sequence)):
        if sequence[idx] == sequence[idx - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return float(best) / float(len(sequence))


def compute_sequence_regularity_metrics(
    sequence: str,
    *,
    min_entropy_bits: float = REGULAR_SEQUENCE_MIN_H_BITS,
) -> dict[str, Any]:
    """Compute ``H_seq``, ``distinct_5mer``, ``homopolymer_frac``, and ``regular_sequence_gate``."""
    seq = sequence.strip().upper()
    if not is_canonical_aa20(seq):
        raise ValueError(f"Sequence contains non-canonical amino acid or is empty: {sequence!r}")
    h_seq = sequence_shannon_entropy_bits(seq)
    d5 = sequence_distinct_5mer_ratio(seq)
    homo = longest_homopolymer_fraction(seq)
    return {
        "length": int(len(seq)),
        "H_seq": float(h_seq),
        "distinct_5mer": float(d5),
        "homopolymer_frac": float(homo),
        "is_regular_sequence": bool(h_seq >= float(min_entropy_bits)),
    }


# --------------------------------------------------------------------------- #
# 2. Checkpoint Discovery, Corpus Resolution & Delta_cal / Eq. (4b) Metadata
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CheckpointEvalContext:
    """Resolved checkpoint, training corpus split, ``Delta_cal``, and Eq. (4b) ``E_max`` context."""

    loaded: LoadedCheckpoint
    train_npz_path: Path
    unseen_fold_npz_path: Path | None
    campaign_id: str
    optimizer: str
    realized_families: int | None
    n_train_sequences: int
    delta_cal_bits: float | None
    delta_cal_source: str | None
    eq4b_stopping: dict[str, Any] | None


def _extract_milestone_delta_cal(receipt_doc: Mapping[str, Any], target_epoch: int) -> float | None:
    """Extract ``Delta_cal`` at ``target_epoch`` from a Stage-2 run receipt JSON if present."""
    candidates: list[Mapping[str, Any]] = []
    init_ev = receipt_doc.get("init_eval")
    if isinstance(init_ev, Mapping):
        candidates.append(init_ev)
    for m in receipt_doc.get("milestones") or []:
        if isinstance(m, Mapping):
            candidates.append(m)
    fin = receipt_doc.get("final_eval")
    if isinstance(fin, Mapping):
        candidates.append(fin)

    for rec in candidates:
        if int(rec.get("epoch", -1)) != int(target_epoch):
            continue
        tt = rec.get("three_tier_bits") or {}
        nat = tt.get("native") or {}
        if nat.get("Delta_cal") is not None:
            val = float(nat["Delta_cal"])
            if math.isfinite(val):
                return val
        tc = tt.get("temperature_calibration") or {}
        if tc.get("Delta_cal") is not None:
            val = float(tc["Delta_cal"])
            if math.isfinite(val):
                return val
    return None


def resolve_bundle_and_train_npz(
    arm_id: str,
    *,
    train_npz: Path | None = None,
    bundle_dir: Path | None = None,
    output_root: Path | None = None,
) -> tuple[Path, Path | None, int | None]:
    """Resolve ``(train_npz_path, unseen_fold_npz_path, realized_families)`` for ``arm_id``.

    Fails explicitly with ``FileNotFoundError`` when no exact ``train_<arm_id>.npz`` is found.
    """
    if train_npz is not None:
        tp = Path(train_npz)
        if not tp.is_file():
            raise FileNotFoundError(f"Explicit train_npz does not exist: {tp}")
        uf_path: Path | None = None
        realized_m: int | None = None
        cand_bundle = tp.parent.parent / "bundle_manifest.json"
        if cand_bundle.is_file():
            bdoc = json.loads(cand_bundle.read_text(encoding="utf-8"))
            arm_entry = (bdoc.get("arms") or {}).get(arm_id) or {}
            if arm_entry.get("realized_families") is not None:
                realized_m = int(arm_entry["realized_families"])
            shared = bdoc.get("shared_eval") or {}
            uf_file = (shared.get("eval_unseen_fold") or {}).get("file")
            if uf_file and (tp.parent / str(uf_file)).is_file():
                uf_path = tp.parent / str(uf_file)
        return tp, uf_path, realized_m

    search_bundles: list[Path] = []
    if bundle_dir is not None:
        bd = Path(bundle_dir)
        if not bd.is_dir():
            raise FileNotFoundError(f"bundle_dir does not exist: {bd}")
        search_bundles.append(bd)
    if output_root is not None:
        out_r = Path(output_root)
        for name in KNOWN_BUNDLE_CANDIDATES:
            cand = out_r / name
            if cand.is_dir() and cand not in search_bundles:
                search_bundles.append(cand)

    for bd in search_bundles:
        manifest_path = bd / "bundle_manifest.json"
        splits_dir = bd / "splits"
        if manifest_path.is_file():
            bdoc = json.loads(manifest_path.read_text(encoding="utf-8"))
            arms = bdoc.get("arms") or {}
            if arm_id in arms:
                train_file = (arms[arm_id].get("train") or {}).get("file") or f"train_{arm_id}.npz"
                tp = splits_dir / str(train_file)
                if not tp.is_file():
                    raise FileNotFoundError(f"Manifest {manifest_path} references missing {tp}")
                realized_m = (
                    int(arms[arm_id]["realized_families"])
                    if arms[arm_id].get("realized_families") is not None
                    else None
                )
                shared = bdoc.get("shared_eval") or {}
                uf_file = (shared.get("eval_unseen_fold") or {}).get("file")
                uf_cand = splits_dir / str(uf_file) if uf_file else (splits_dir / "eval_unseen_fold.npz")
                uf_path = uf_cand if uf_cand.is_file() else None
                return tp, uf_path, realized_m
        direct = splits_dir / f"train_{arm_id}.npz"
        if direct.is_file():
            uf_cand = splits_dir / "eval_unseen_fold.npz"
            return direct, (uf_cand if uf_cand.is_file() else None), None

    raise FileNotFoundError(
        f"Could not resolve train_{arm_id}.npz; supply --train-npz or --bundle-dir explicitly"
    )


def resolve_checkpoint_eval_context(
    checkpoint_path: Path | str,
    *,
    device: torch.device | str = "cpu",
    train_npz: Path | None = None,
    bundle_dir: Path | None = None,
    output_root: Path | None = None,
    run_receipt_json: Path | None = None,
    probe_json: Path | None = None,
    campaign_id: str | None = None,
    compute_live_delta_cal_if_missing: bool = False,
    supply_profiles: Mapping[str, ObjectiveSupplyProfile] | None = None,
    objective_override: str | None = None,
    scale_id_override: str | None = None,
) -> CheckpointEvalContext:
    """Load a controlled Stage-2 checkpoint and attach corpus, ``Delta_cal``, and Eq. (4b) ``E_max``."""
    loaded = load_stage2_checkpoint(
        checkpoint_path,
        device=device,
        objective_override=objective_override,
        scale_id_override=scale_id_override,
    )
    tp, uf_path, realized_m = resolve_bundle_and_train_npz(
        loaded.arm_id,
        train_npz=train_npz,
        bundle_dir=bundle_dir,
        output_root=output_root,
    )
    train_store, train_meta = load_packed_split_npz(tp)
    if realized_m is None:
        cath_h_set = {str(h) for h in train_meta.get("cath_h", []) if str(h)}
        if cath_h_set:
            realized_m = len(cath_h_set)

    # Resolve Delta_cal(theta) from explicit probe JSON, run receipt JSON, or sibling runs/
    delta_cal: float | None = None
    delta_cal_source: str | None = None

    if probe_json is not None and Path(probe_json).is_file():
        pdoc = json.loads(Path(probe_json).read_text(encoding="utf-8"))
        tc = pdoc.get("temperature_calibration") or {}
        if tc.get("Delta_cal") is not None and math.isfinite(float(tc["Delta_cal"])):
            delta_cal = float(tc["Delta_cal"])
            delta_cal_source = f"probe_json:{Path(probe_json).name}"

    receipt_candidates: list[Path] = []
    if run_receipt_json is not None:
        receipt_candidates.append(Path(run_receipt_json))
    ckpt_p = Path(checkpoint_path).resolve()
    for cand_dir in (ckpt_p.parent, ckpt_p.parent.parent / "runs"):
        cand_r = cand_dir / f"{loaded.run_id}.json"
        if cand_r.is_file() and cand_r not in receipt_candidates:
            receipt_candidates.append(cand_r)
    if output_root is not None:
        for sub in (
            "p2_uniref50_240m",
            "stage2_large_25m",
            "stage2_inversion",
            "supply_stage2_muon",
            "knob3_m2000",
            "p2_m4096",
        ):
            cand_r = Path(output_root) / sub / "runs" / f"{loaded.run_id}.json"
            if cand_r.is_file() and cand_r not in receipt_candidates:
                receipt_candidates.append(cand_r)

    if delta_cal is None:
        for rpath in receipt_candidates:
            if not rpath.is_file():
                continue
            rdoc = json.loads(rpath.read_text(encoding="utf-8"))
            val = _extract_milestone_delta_cal(rdoc, loaded.epoch)
            if val is not None:
                delta_cal = val
                delta_cal_source = f"run_receipt:{rpath.name}@e{loaded.epoch}"
                break

    if delta_cal is None and compute_live_delta_cal_if_missing and uf_path is not None:
        uf_store, _ = load_packed_split_npz(uf_path)
        ev = evaluate_split_native(
            loaded.model,
            uf_store,
            objective=loaded.objective,
            batch_size=64,
            precision=str(loaded.run_spec.get("precision", "bf16")),
            eval_temperature_calibration=True,
        )
        tc = ev.get("temperature_calibration") or {}
        if tc.get("Delta_cal") is not None and math.isfinite(float(tc["Delta_cal"])):
            delta_cal = float(tc["Delta_cal"])
            delta_cal_source = f"live_eval_unseen_fold:{uf_path.name}"

    profiles = supply_profiles if supply_profiles is not None else default_supply_profiles()
    eq4b_stopping: dict[str, Any] | None = None
    if realized_m is not None and realized_m > 0 and loaded.objective in profiles:
        k_est = estimate_k_useful_bits(realized_m, task_type="in_family_fitness")
        p_non_emb = SCALE_SPECS[loaded.scale_id].exact_non_embedding_params
        stop_info = compute_safe_stopping_horizon(
            n_params_non_emb=p_non_emb,
            k_useful_bits=float(k_est["K_useful_bits"]),
            objective=loaded.objective,
            supply_profiles=profiles,
        )
        e_max_safe = stop_info.get("E_max_safe_epochs")
        eq4b_stopping = {
            **stop_info,
            "realized_families_M": int(realized_m),
            "checkpoint_epoch": int(loaded.epoch),
            "epoch_to_E_max_ratio": (
                float(loaded.epoch) / float(e_max_safe)
                if e_max_safe is not None and float(e_max_safe) > 0.0
                else None
            ),
            "past_E_max": (
                bool(float(loaded.epoch) > float(e_max_safe))
                if e_max_safe is not None
                else False
            ),
        }

    opt_name = str(loaded.run_spec.get("optimizer", "adamw"))
    inferred_campaign = campaign_id or str(ckpt_p.parent.parent.name or "stage2_controlled")
    return CheckpointEvalContext(
        loaded=loaded,
        train_npz_path=tp,
        unseen_fold_npz_path=uf_path,
        campaign_id=inferred_campaign,
        optimizer=opt_name,
        realized_families=realized_m,
        n_train_sequences=int(train_store.n_sequences),
        delta_cal_bits=delta_cal,
        delta_cal_source=delta_cal_source,
        eq4b_stopping=eq4b_stopping,
    )


# --------------------------------------------------------------------------- #
# 3. Unconditional Token Sampling (AR, MDM, MLM-15% + Optional Gibbs Polish)
# --------------------------------------------------------------------------- #


def sample_target_lengths(
    train_lengths: Sequence[int] | np.ndarray,
    n_samples: int = DEFAULT_SAMPLE_COUNT,
    *,
    min_len: int = DEFAULT_MIN_SAMPLE_LEN,
    max_len: int = DEFAULT_MAX_SAMPLE_LEN,
    seed: int = 20261129,
) -> np.ndarray:
    """Draw ``n_samples`` target lengths deterministically from empirical training lengths in ``[min_len, max_len]``."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if min_len < 1 or max_len < min_len:
        raise ValueError(f"Invalid length bounds [{min_len}, {max_len}]")
    arr = np.asarray(train_lengths, dtype=np.int32)
    eligible = arr[(arr >= int(min_len)) & (arr <= int(max_len))]
    if eligible.size == 0:
        raise ValueError(
            f"No training sequence lengths fall inside [{min_len}, {max_len}] "
            f"(observed range: {int(arr.min()) if arr.size else None}..{int(arr.max()) if arr.size else None})"
        )
    rng = np.random.default_rng(int(seed))
    picks = rng.integers(0, int(eligible.size), size=int(n_samples))
    return eligible[picks].astype(np.int32, copy=True)


def _mask_sampling_logits(
    logits_step: torch.Tensor,
    *,
    temperature: float,
    allow_eos_token_id: int | None = None,
) -> torch.Tensor:
    """Mask logits strictly to the 20 canonical AA tokens (+ optional ``<EOS>``) and scale by ``1/T``."""
    if temperature <= 0.0 or not math.isfinite(float(temperature)):
        raise ValueError(f"Sampling temperature must be positive finite, got {temperature!r}")
    vocab_width = int(logits_step.shape[-1])
    if vocab_width < VOCAB_AA:
        raise ValueError(f"Model output vocab {vocab_width} < VOCAB_AA ({VOCAB_AA})")

    scaled = logits_step.float() / float(temperature)
    if vocab_width == VOCAB_AA:
        return scaled

    allowed = torch.zeros(vocab_width, dtype=torch.bool, device=logits_step.device)
    allowed[:VOCAB_AA] = True
    if allow_eos_token_id is not None:
        if not (VOCAB_AA <= int(allow_eos_token_id) < vocab_width):
            raise ValueError(
                f"eos_token_id {allow_eos_token_id} out of non-AA range [{VOCAB_AA}, {vocab_width})"
            )
        allowed[int(allow_eos_token_id)] = True
    return scaled.masked_fill(~allowed, float("-inf"))


@torch.no_grad()
def sample_unconditional_ar(
    model: nn.Module,
    target_lengths: Sequence[int] | np.ndarray,
    *,
    temperature: float = DEFAULT_SAMPLING_TEMPERATURE,
    batch_size: int = 64,
    precision: str = "bf16",
    seed: int = 20261129,
    eos_token_id: int | None = None,
    min_eos_len: int = 1,
    rank: int | None = None,
    world_size: int | None = None,
) -> list[dict[str, Any]]:
    """Ancestral unconditional AR token sampling from ``<BOS>`` (``T=1.0``).

    Logits are masked strictly to the 20 canonical amino-acid tokens (+ ``eos_token_id`` when
    present in the model's output head). Generation stops per sequence at ``<EOS>`` (once at
    least ``min_eos_len`` canonical tokens have been emitted) or at the drawn length cap ``L_i``.
    """
    lens = np.asarray(target_lengths, dtype=np.int32)
    if lens.size == 0 or np.any(lens < 1):
        raise ValueError("target_lengths must be non-empty positive integers")

    ctx = resolve_eval_dist_context(rank, world_size)
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    autocast_ctx = _autocast_ctx(device, precision)
    gen = torch.Generator(device=device)
    if ctx.world_size == 1:
        gen.manual_seed(int(seed))

    all_batches = build_canonical_batches(int(lens.size), batch_size)
    my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
    local_pairs: list[tuple[int, dict[str, Any]]] = []
    try:
        for cb in my_batches:
            if ctx.world_size > 1:
                gen = torch.Generator(device=device)
                gen.manual_seed(int(seed) + int(cb.batch_idx) * 1_000_003)
            start = int(cb.start)
            b_lens = lens[cb.indices]
            bsz = int(b_lens.size)
            max_cap = int(b_lens.max())

            # Input buffer: [BOS, a_0, a_1, ..., a_{t-1}]
            input_ids = torch.full((bsz, max_cap), PAD_TOKEN_ID, dtype=torch.long, device=device)
            input_ids[:, 0] = BOS_TOKEN_ID
            emitted = torch.full((bsz, max_cap), PAD_TOKEN_ID, dtype=torch.long, device=device)
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)
            stop_reasons = ["length_cap"] * bsz
            realized_lens = b_lens.copy()
            b_lens_t = torch.from_numpy(b_lens).to(device=device, dtype=torch.long)

            for step in range(max_cap):
                cur_in = input_ids[:, : step + 1]
                with autocast_ctx:
                    logits = model(cur_in, right_padded=True)
                step_logits = logits[:, -1, :]
                eff_eos = eos_token_id if (eos_token_id is not None and step >= int(min_eos_len)) else None
                masked_logits = _mask_sampling_logits(
                    step_logits,
                    temperature=temperature,
                    allow_eos_token_id=eff_eos,
                )
                probs = F.softmax(masked_logits, dim=-1)
                sampled = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

                reached_cap = (step + 1) >= b_lens_t
                if eff_eos is not None:
                    hit_eos = (~finished) & (sampled == int(eff_eos))
                    if bool(hit_eos.any()):
                        for idx_row in torch.nonzero(hit_eos, as_tuple=False).flatten().tolist():
                            realized_lens[idx_row] = step
                            stop_reasons[idx_row] = "eos"
                        finished = finished | hit_eos

                active = ~finished
                emitted[:, step] = torch.where(active, sampled, PAD_TOKEN_ID)
                if step + 1 < max_cap:
                    # Feed canonical token for active sequences that have not yet hit cap; BOS/PAD safe placeholder otherwise
                    next_in = torch.where(active & (~reached_cap), sampled.clamp(0, VOCAB_AA - 1), PAD_TOKEN_ID)
                    input_ids[:, step + 1] = next_in

                finished = finished | reached_cap
                if bool(finished.all()):
                    break

            emitted_cpu = emitted.cpu().numpy()
            for row_i in range(bsz):
                r_len = int(realized_lens[row_i])
                seq = decode_aa_tokens(emitted_cpu[row_i, :r_len])
                s_idx = int(start + row_i)
                local_pairs.append(
                    (
                        s_idx,
                        {
                            "sample_index": s_idx,
                            "target_length": int(b_lens[row_i]),
                            "length": int(len(seq)),
                            "sequence": seq,
                            "stop_reason": stop_reasons[row_i],
                            "decoding_mode": "ancestral_ar",
                            "n_steps": int(len(seq)),
                        },
                    )
                )
    finally:
        if was_training:
            model.train()
    merged = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
    return [rec for _, rec in merged]


@torch.no_grad()
def sample_unconditional_iterative_unmasking(
    model: nn.Module,
    target_lengths: Sequence[int] | np.ndarray,
    *,
    objective: str,
    n_steps: int = DEFAULT_UNMASK_STEPS,
    temperature: float = DEFAULT_SAMPLING_TEMPERATURE,
    gibbs_steps: int = 0,
    gibbs_remask_rate: float = DEFAULT_GIBBS_REMASK_RATE,
    batch_size: int = 64,
    precision: str = "bf16",
    seed: int = 20261129,
    rank: int | None = None,
    world_size: int | None = None,
) -> list[dict[str, Any]]:
    """64-step uniform-random position iterative unmasking from all-``<MASK>`` (+ optional Gibbs polish).

    Used identically for ``MDM`` (``oa_uniform``) and ``MLM-15%`` (``mlm_15``) to isolate how
    high-mask OOD calibration affects *de novo* generation, with optional 20-step 15%-remask
    Gibbs refinement diagnostic.
    """
    canon_obj = canonicalize_objective(objective)
    if canon_obj == "ar":
        raise ValueError("Iterative unmasking is for bidirectional objectives, not 'ar'")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if gibbs_steps < 0:
        raise ValueError(f"gibbs_steps must be >= 0, got {gibbs_steps}")
    if gibbs_steps > 0 and not (0.0 < float(gibbs_remask_rate) <= 1.0):
        raise ValueError(f"gibbs_remask_rate must be in (0, 1], got {gibbs_remask_rate}")

    lens = np.asarray(target_lengths, dtype=np.int32)
    if lens.size == 0 or np.any(lens < 1):
        raise ValueError("target_lengths must be non-empty positive integers")

    ctx = resolve_eval_dist_context(rank, world_size)
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    autocast_ctx = _autocast_ctx(device, precision)
    gen = torch.Generator(device=device)
    if ctx.world_size == 1:
        gen.manual_seed(int(seed))

    mode_label = (
        f"uniform_unmask_{int(n_steps)}_gibbs_{int(gibbs_steps)}"
        if gibbs_steps > 0
        else f"uniform_unmask_{int(n_steps)}"
    )
    all_batches = build_canonical_batches(int(lens.size), batch_size)
    my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
    local_pairs: list[tuple[int, dict[str, Any]]] = []
    try:
        for cb in my_batches:
            if ctx.world_size > 1:
                gen = torch.Generator(device=device)
                gen.manual_seed(int(seed) + int(cb.batch_idx) * 1_000_003)
            start = int(cb.start)
            b_lens = lens[cb.indices]
            bsz = int(b_lens.size)
            max_len = int(b_lens.max())
            padded_len = ((max_len + 7) // 8) * 8

            b_lens_t = torch.from_numpy(b_lens).to(device=device, dtype=torch.long)
            pos = torch.arange(padded_len, device=device, dtype=torch.long).unsqueeze(0)
            valid = pos < b_lens_t.unsqueeze(1)

            tokens = torch.where(
                valid,
                torch.full((bsz, padded_len), MASK_TOKEN_ID, dtype=torch.long, device=device),
                torch.full((bsz, padded_len), PAD_TOKEN_ID, dtype=torch.long, device=device),
            )

            # Uniform-random position ordering strictly inside [0, L_i) per sequence:
            noise = torch.rand((bsz, padded_len), device=device, generator=gen, dtype=torch.float32)
            priorities = torch.where(valid, noise, torch.full_like(noise, 2.0))
            order = torch.argsort(priorities, dim=-1)  # (B, padded_len)
            rank_in_order = torch.zeros_like(order)
            rank_in_order.scatter_(1, order, pos.expand(bsz, padded_len))

            for s in range(int(n_steps)):
                lo = torch.round(b_lens_t.float() * (float(s) / float(n_steps))).long()
                hi = (
                    b_lens_t
                    if s == int(n_steps) - 1
                    else torch.round(b_lens_t.float() * (float(s + 1) / float(n_steps))).long()
                )
                step_mask = valid & (rank_in_order >= lo.unsqueeze(1)) & (rank_in_order < hi.unsqueeze(1))
                if not bool(step_mask.any()):
                    continue

                with autocast_ctx:
                    logits = model(tokens, valid)
                masked_logits = _mask_sampling_logits(logits, temperature=temperature)
                probs = F.softmax(masked_logits, dim=-1)
                flat_draws = torch.multinomial(
                    probs.reshape(-1, probs.shape[-1]),
                    num_samples=1,
                    generator=gen,
                ).reshape(bsz, padded_len)
                tokens = torch.where(step_mask, flat_draws, tokens)

            if bool(((tokens == MASK_TOKEN_ID) & valid).any()):
                raise RuntimeError("Iterative unmasking left residual <MASK> tokens in valid positions")

            # Optional fixed-rate Gibbs refinement diagnostic (e.g. 20 steps of 15% random re-masking)
            if gibbs_steps > 0:
                k_remask = torch.clamp(
                    torch.round(b_lens_t.float() * float(gibbs_remask_rate)).long(),
                    min=1,
                )
                k_remask = torch.minimum(k_remask, b_lens_t)
                for _ in range(int(gibbs_steps)):
                    g_noise = torch.rand(
                        (bsz, padded_len), device=device, generator=gen, dtype=torch.float32
                    )
                    g_prio = torch.where(valid, g_noise, torch.full_like(g_noise, 2.0))
                    g_ord = torch.argsort(g_prio, dim=-1)
                    remask = torch.zeros((bsz, padded_len), dtype=torch.bool, device=device)
                    remask.scatter_(1, g_ord, pos < k_remask.unsqueeze(1))
                    remask = remask & valid

                    inp = torch.where(remask, MASK_TOKEN_ID, tokens)
                    with autocast_ctx:
                        logits = model(inp, valid)
                    masked_logits = _mask_sampling_logits(logits, temperature=temperature)
                    probs = F.softmax(masked_logits, dim=-1)
                    flat_draws = torch.multinomial(
                        probs.reshape(-1, probs.shape[-1]),
                        num_samples=1,
                        generator=gen,
                    ).reshape(bsz, padded_len)
                    tokens = torch.where(remask, flat_draws, tokens)

            tokens_cpu = tokens.cpu().numpy()
            for row_i in range(bsz):
                r_len = int(b_lens[row_i])
                seq = decode_aa_tokens(tokens_cpu[row_i, :r_len])
                s_idx = int(start + row_i)
                local_pairs.append(
                    (
                        s_idx,
                        {
                            "sample_index": s_idx,
                            "target_length": r_len,
                            "length": int(len(seq)),
                            "sequence": seq,
                            "stop_reason": "unmasked_complete",
                            "decoding_mode": mode_label,
                            "n_steps": int(n_steps + gibbs_steps),
                        },
                    )
                )
    finally:
        if was_training:
            model.train()
    merged = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
    return [rec for _, rec in merged]


@torch.no_grad()
def score_sequences_native_likelihood(
    model: nn.Module,
    sequences: Sequence[str],
    *,
    objective: str,
    batch_size: int = 64,
    precision: str = "bf16",
    n_draws: int = NUM_EVAL_STRATA,
    eval_seed: int = 20261129,
    mask_rate: float | None = None,
    rank: int | None = None,
    world_size: int | None = None,
) -> list[dict[str, float]]:
    """Compute exact per-sequence native log-likelihood (``bits/res``) under ``ar``, ``oa_uniform``, or ``mlm_15``.

    Returns one dict per input sequence in input order:
      - ``native_nll_bits_per_res``: positive cross-entropy / NELBO in ``bits/res`` (lower = more probable)
      - ``native_loglik_bits_per_res``: ``-native_nll_bits_per_res`` in ``bits/res`` (higher = more probable)
    """
    if not sequences:
        return []
    ctx = resolve_eval_dist_context(rank, world_size)
    canon_obj = canonicalize_objective(objective)
    store = PackedSequenceStore.from_sequences(sequences)
    eff_mask_rate = (
        float(mask_rate) if mask_rate is not None else default_mask_rate_for_objective(canon_obj)
    )

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    autocast_ctx = _autocast_ctx(device, precision)

    n_seq = store.n_sequences
    order_idx = np.argsort(store.lengths, kind="mergesort")
    all_batches = build_canonical_batches(n_seq, batch_size, order_idx=order_idx)
    my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
    local_pairs: list[tuple[int, float]] = []

    try:
        for cb in my_batches:
            batch_global_np = cb.indices
            tokens, lengths = store.collate_indices(batch_global_np, device=device, pad_to_multiple=8)
            bsz, max_len = tokens.shape
            global_idx_t = torch.from_numpy(batch_global_np).to(device=device, dtype=torch.int64)
            pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
            valid = pos < lengths.unsqueeze(1)

            if canon_obj == "ar":
                prep = prepare_ar_batch(tokens, lengths)
                with autocast_ctx:
                    logits = model(prep.input_ids, prep.attention_mask, right_padded=True)
                safe_t = torch.where(prep.loss_mask, prep.targets, torch.zeros_like(prep.targets))
                tok_bits = (
                    F.cross_entropy(logits.float().transpose(1, 2), safe_t, reduction="none").to(
                        torch.float64
                    )
                    / LN2
                )
                tok_bits = torch.where(prep.loss_mask, tok_bits, torch.zeros_like(tok_bits))
                seq_h = tok_bits.sum(dim=-1) / lengths.to(dtype=torch.float64)
            elif canon_obj in ("oa_uniform", "mdm_cosine"):
                h_draws = torch.empty((bsz, int(n_draws)), dtype=torch.float64, device=device)
                for s in range(int(n_draws)):
                    off = torch.remainder(global_idx_t + 7 * s, int(n_draws))
                    u = (float(s) + (off.to(dtype=torch.float64) + 0.5) / float(n_draws)) / float(
                        n_draws
                    )
                    if canon_obj == "mdm_cosine":
                        rate = 1.0 - torch.cos(0.5 * math.pi * u)
                    else:
                        rate = u
                    m_mask = torch.clamp(
                        torch.floor(rate * lengths.to(dtype=torch.float64)).to(torch.int64) + 1,
                        min=1,
                    )
                    m_mask = torch.minimum(m_mask, lengths.to(dtype=torch.int64))
                    mask = _deterministic_valid_mask(
                        global_idx_t,
                        lengths,
                        m_mask,
                        max_len,
                        draw_idx=s,
                        eval_seed=eval_seed,
                    )
                    safe_targets = torch.where(valid, tokens, torch.zeros_like(tokens))
                    inp = torch.where(mask, MASK_TOKEN_ID, tokens)
                    with autocast_ctx:
                        logits = model(inp, valid)
                    tok_bits = (
                        F.cross_entropy(
                            logits.float().transpose(1, 2), safe_targets, reduction="none"
                        ).to(torch.float64)
                        / LN2
                    )
                    masked_bits = torch.where(mask, tok_bits, torch.zeros_like(tok_bits))
                    h_draws[:, s] = masked_bits.sum(dim=-1) / m_mask.to(dtype=torch.float64)
                seq_h = h_draws.mean(dim=-1)
            elif is_fixed_mask_objective(canon_obj):
                k_mask = torch.clamp(
                    torch.round(lengths.to(dtype=torch.float32) * eff_mask_rate).to(torch.int64),
                    min=1,
                )
                k_mask = torch.minimum(k_mask, lengths.to(dtype=torch.int64))
                h_draws = torch.empty((bsz, int(n_draws)), dtype=torch.float64, device=device)
                for d in range(int(n_draws)):
                    mask = _deterministic_valid_mask(
                        global_idx_t,
                        lengths,
                        k_mask,
                        max_len,
                        draw_idx=d,
                        eval_seed=eval_seed,
                    )
                    safe_targets = torch.where(valid, tokens, torch.zeros_like(tokens))
                    inp = torch.where(mask, MASK_TOKEN_ID, tokens)
                    with autocast_ctx:
                        logits = model(inp, valid)
                    tok_bits = (
                        F.cross_entropy(
                            logits.float().transpose(1, 2), safe_targets, reduction="none"
                        ).to(torch.float64)
                        / LN2
                    )
                    masked_bits = torch.where(mask, tok_bits, torch.zeros_like(tok_bits))
                    h_draws[:, d] = masked_bits.sum(dim=-1) / k_mask.to(dtype=torch.float64)
                seq_h = h_draws.mean(dim=-1)
            else:
                raise ValueError(f"Unsupported objective {objective!r}")

            for g_i, nll_v in zip(batch_global_np.tolist(), seq_h.cpu().tolist()):
                local_pairs.append((int(g_i), float(nll_v)))
    finally:
        if was_training:
            model.train()

    merged = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
    return [
        {
            "native_nll_bits_per_res": float(nll),
            "native_loglik_bits_per_res": float(-nll),
        }
        for _g_i, nll in merged
    ]


def sample_and_score_checkpoint(
    loaded: LoadedCheckpoint,
    target_lengths: Sequence[int] | np.ndarray,
    *,
    temperature: float = DEFAULT_SAMPLING_TEMPERATURE,
    n_unmask_steps: int = DEFAULT_UNMASK_STEPS,
    gibbs_steps: int = 0,
    gibbs_remask_rate: float = DEFAULT_GIBBS_REMASK_RATE,
    batch_size: int = 64,
    precision: str = "bf16",
    seed: int = 20261129,
    eos_token_id: int | None = None,
) -> list[dict[str, Any]]:
    """Sample ``N`` unconditional sequences from ``loaded`` and attach native likelihood + regularity metrics."""
    ckpt_seed = _deterministic_seed(seed, f"{loaded.checkpoint_id}|{loaded.objective}|g{gibbs_steps}")
    if loaded.objective == "ar":
        raw_samples = sample_unconditional_ar(
            loaded.model,
            target_lengths,
            temperature=temperature,
            batch_size=batch_size,
            precision=precision,
            seed=ckpt_seed,
            eos_token_id=eos_token_id,
        )
    else:
        raw_samples = sample_unconditional_iterative_unmasking(
            loaded.model,
            target_lengths,
            objective=loaded.objective,
            n_steps=n_unmask_steps,
            temperature=temperature,
            gibbs_steps=gibbs_steps,
            gibbs_remask_rate=gibbs_remask_rate,
            batch_size=batch_size,
            precision=precision,
            seed=ckpt_seed,
        )

    seqs = [r["sequence"] for r in raw_samples]
    liks = score_sequences_native_likelihood(
        loaded.model,
        seqs,
        objective=loaded.objective,
        batch_size=batch_size,
        precision=precision,
        eval_seed=ckpt_seed + 101,
    )

    enriched: list[dict[str, Any]] = []
    mode_tag = "gibbs" if gibbs_steps > 0 else "primary"
    for rec, lk in zip(raw_samples, liks):
        seq = rec["sequence"]
        sha = seq_sha256(seq)
        reg = compute_sequence_regularity_metrics(seq)
        seq_id = f"{slugify_token(loaded.checkpoint_id)}_{mode_tag}_{int(rec['sample_index']):04d}"
        enriched.append(
            {
                "schema": GENERATED_SAMPLE_SCHEMA,
                "seq_id": seq_id,
                "checkpoint_id": loaded.checkpoint_id,
                "run_id": loaded.run_id,
                "arm_id": loaded.arm_id,
                "objective": loaded.objective,
                "paradigm_display": loaded.paradigm_display,
                "scale_id": loaded.scale_id,
                "epoch": int(loaded.epoch),
                "sample_index": int(rec["sample_index"]),
                "target_length": int(rec["target_length"]),
                "length": int(reg["length"]),
                "sequence": seq,
                "sequence_sha256": sha,
                "stop_reason": rec["stop_reason"],
                "decoding_mode": rec["decoding_mode"],
                "n_steps": int(rec["n_steps"]),
                "temperature": float(temperature),
                "native_nll_bits_per_res": float(lk["native_nll_bits_per_res"]),
                "native_loglik_bits_per_res": float(lk["native_loglik_bits_per_res"]),
                "H_seq": float(reg["H_seq"]),
                "distinct_5mer": float(reg["distinct_5mer"]),
                "homopolymer_frac": float(reg["homopolymer_frac"]),
                "is_regular_sequence": bool(reg["is_regular_sequence"]),
            }
        )
    return enriched


# --------------------------------------------------------------------------- #
# 4. Nearest-Training-Example Sequence Identity (DIAMOND + Substring + SW)
# --------------------------------------------------------------------------- #


def smith_waterman_blosum62(
    query_codes: np.ndarray,
    target_codes: np.ndarray,
    *,
    gap_open: int = 11,
    gap_extend: int = 1,
) -> tuple[int, int]:
    """Exact affine-gap BLOSUM62 Smith-Waterman returning ``(max_score, n_identical_in_opt_alignment)``.

    Vectorized across target positions per query row in NumPy for fast short-sequence fallback.
    """
    q_len = int(query_codes.size)
    t_len = int(target_codes.size)
    if q_len == 0 or t_len == 0:
        return 0, 0

    # Affine gap Gotoh recurrence tracking exact identical-residue count along best path:
    # H[j]: best local score ending at (i, j)
    # E[j]: best score ending with gap in target (horizontal)
    # F[j]: best score ending with gap in query (vertical)
    h_prev = np.zeros(t_len + 1, dtype=np.int32)
    h_id_prev = np.zeros(t_len + 1, dtype=np.int32)
    f_score = np.full(t_len + 1, -1_000_000, dtype=np.int32)
    f_id = np.zeros(t_len + 1, dtype=np.int32)

    best_score = 0
    best_nident = 0
    eq_targets = target_codes  # (t_len,)

    for i in range(q_len):
        q_aa = int(query_codes[i])
        sub_row = BLOSUM62_MATRIX[q_aa, eq_targets]  # (t_len,)
        is_match = (eq_targets == q_aa).astype(np.int32)

        # Diagonal candidate: h_prev[:-1] + sub_row
        diag_score = h_prev[:-1] + sub_row
        diag_id = h_id_prev[:-1] + is_match

        # Vertical gap candidate (gap in query): max(h_prev[1:] - gap_open, f_score[1:] - gap_extend)
        f_open = h_prev[1:] - int(gap_open)
        f_ext = f_score[1:] - int(gap_extend)
        use_f_open = f_open >= f_ext
        f_next = np.where(use_f_open, f_open, f_ext)
        f_id_next = np.where(use_f_open, h_id_prev[1:], f_id[1:])
        f_score[1:] = f_next
        f_id[1:] = f_id_next

        # Combine zero, diagonal, vertical before horizontal sweep
        cand_score = np.maximum(0, np.maximum(diag_score, f_next))
        cand_id = np.where(
            cand_score == 0,
            0,
            np.where(diag_score >= f_next, diag_id, f_id_next),
        )

        # Horizontal gap sweep (only needed where cand_score > gap_open)
        h_cur = np.zeros(t_len + 1, dtype=np.int32)
        h_id_cur = np.zeros(t_len + 1, dtype=np.int32)
        h_cur[1:] = cand_score
        h_id_cur[1:] = cand_id

        if int(cand_score.max()) > int(gap_open):
            e_val = -1_000_000
            e_id = 0
            for j in range(1, t_len + 1):
                open_e = int(h_cur[j - 1]) - int(gap_open)
                ext_e = e_val - int(gap_extend)
                if open_e >= ext_e:
                    e_val = open_e
                    e_id = int(h_id_cur[j - 1])
                else:
                    e_val = ext_e
                if e_val > int(h_cur[j]):
                    h_cur[j] = e_val
                    h_id_cur[j] = e_id

        row_max_j = int(np.argmax(h_cur))
        row_max = int(h_cur[row_max_j])
        if row_max > best_score or (row_max == best_score and int(h_id_cur[row_max_j]) > best_nident):
            best_score = row_max
            best_nident = int(h_id_cur[row_max_j])

        h_prev = h_cur
        h_id_prev = h_id_cur

    return best_score, best_nident


def _sw_evalue(raw_score: int, q_len: int, db_total_residues: int) -> float:
    if raw_score <= 0 or q_len <= 0 or db_total_residues <= 0:
        return float("inf")
    return float(_KA_K * float(q_len) * float(db_total_residues) * math.exp(-_KA_LAMBDA * float(raw_score)))


def _resolve_diamond_binary(diamond_bin: Path | str | None = None, repo_root: Path | None = None) -> Path | None:
    if diamond_bin is not None:
        p = Path(diamond_bin)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit diamond_bin not found: {p}")
        return p
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(Path(repo_root) / DEFAULT_DIAMOND_REL)
    here_root = Path(__file__).resolve().parents[3]
    candidates.append(here_root / DEFAULT_DIAMOND_REL)
    candidates.append(Path("/Data/lzp/plm-capability-boundaries") / DEFAULT_DIAMOND_REL)
    which_dm = shutil.which("diamond")
    if which_dm:
        candidates.append(Path(which_dm))
    for c in candidates:
        if c.is_file():
            return c
    return None


def ensure_train_diamond_db(
    train_store: PackedSequenceStore,
    *,
    db_cache_dir: Path,
    corpus_tag: str,
    diamond_bin: Path,
    threads: int = 8,
) -> Path:
    """Build (or reuse cached) DIAMOND ``.dmnd`` database for a ``PackedSequenceStore``."""
    db_cache_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(
        train_store.tokens_flat[: min(65536, train_store.total_tokens)].tobytes()
        + np.asarray([train_store.n_sequences, train_store.total_tokens], dtype=np.int64).tobytes()
    ).hexdigest()[:16]
    db_prefix = db_cache_dir / f"{slugify_token(corpus_tag)}_{fingerprint}"
    dmnd_path = db_prefix.with_suffix(".dmnd")
    if dmnd_path.is_file() and dmnd_path.stat().st_size > 0:
        return dmnd_path

    with tempfile.TemporaryDirectory(prefix="gen_eval_makedb_", dir=str(db_cache_dir)) as tmpd:
        tmp_dir = Path(tmpd)
        faa_path = tmp_dir / "train_corpus.faa"
        tmp_db = tmp_dir / "train_corpus.dmnd"
        with faa_path.open("w", encoding="utf-8") as fh:
            for idx in range(train_store.n_sequences):
                fh.write(f">train_{idx}\n{train_store.get_sequence(idx)}\n")
        cmd = [
            str(diamond_bin),
            "makedb",
            "--in",
            str(faa_path),
            "--db",
            str(tmp_db),
            "--threads",
            str(max(1, int(threads))),
            "--quiet",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp_db.is_file():
            raise RuntimeError(f"diamond makedb failed ({res.returncode}): {res.stderr[-2000:]}")
        os.replace(tmp_db, dmnd_path)
    return dmnd_path


def _short_seq_substring_and_sw_fallback(
    query_seq: str,
    train_store: PackedSequenceStore,
    *,
    train_strings: Sequence[str] | None = None,
    max_evalue: float = SW_SIGNIFICANCE_MAX_EVALUE,
    run_full_sw: bool = True,
) -> dict[str, Any]:
    """Exact substring check + BLOSUM62 Smith-Waterman fallback returning ``0.0`` when no hit exists."""
    q = query_seq.strip().upper()
    qlen = len(q)
    if qlen == 0 or train_store.n_sequences == 0:
        return {"max_train_seq_id": 0.0, "nearest_train_index": None, "method": "no_hit"}

    # 1. Exact substring check across training sequences (returns 1.0 immediately on exact containment)
    strs = train_strings if train_strings is not None else [
        train_store.get_sequence(i) for i in range(train_store.n_sequences)
    ]
    for idx, t_seq in enumerate(strs):
        if len(t_seq) >= qlen and q in t_seq:
            return {
                "max_train_seq_id": 1.0,
                "nearest_train_index": int(idx),
                "evalue": 0.0,
                "method": "exact_substring",
            }

    if not run_full_sw:
        return {"max_train_seq_id": 0.0, "nearest_train_index": None, "evalue": None, "method": "no_hit"}

    # 2. Exact BLOSUM62 Smith-Waterman local alignment gated at Karlin-Altschul E-value <= max_evalue
    q_codes = encode_aa_sequence(q)
    db_residues = max(1, int(train_store.total_tokens))
    best_ident = 0.0
    best_idx: int | None = None
    best_eval: float | None = None

    for idx in range(train_store.n_sequences):
        t_codes = train_store.get_tokens(idx)
        raw_score, nident = smith_waterman_blosum62(q_codes, t_codes)
        ev = _sw_evalue(raw_score, qlen, db_residues)
        if ev <= float(max_evalue):
            ident = min(1.0, max(0.0, float(nident) / float(qlen)))
            if ident > best_ident:
                best_ident = ident
                best_idx = int(idx)
                best_eval = float(ev)

    if best_idx is None:
        return {"max_train_seq_id": 0.0, "nearest_train_index": None, "evalue": None, "method": "no_hit"}
    return {
        "max_train_seq_id": float(best_ident),
        "nearest_train_index": best_idx,
        "evalue": best_eval,
        "method": "smith_waterman_blosum62",
    }


def compute_max_train_seq_id(
    sequences: Sequence[str],
    train_store: PackedSequenceStore,
    *,
    corpus_tag: str = "train",
    cache_dir: Path | None = None,
    diamond_bin: Path | str | None = None,
    threads: int = 8,
    evalue: float = 1e-3,
    max_target_seqs: int = 25,
    short_seq_sw_max_len: int = 29,
    sw_corpus_max_sequences: int = 50_000,
) -> list[dict[str, Any]]:
    """Compute per-sequence ``max_train_seq_id`` in ``[0.0, 1.0]`` against ``train_store``.

    Executes:
      1. ``diamond blastp --ultra-sensitive --masking 0`` against ``train_store``'s cached ``.dmnd``.
      2. Exact substring check + BLOSUM62 Smith-Waterman fallback for short sequences
         (``len <= short_seq_sw_max_len``) or unhit queries on compact corpora, returning ``0.0``
         cleanly when zero hits exist above random background.
    """
    if not sequences:
        return []
    if train_store.n_sequences == 0:
        return [
            {"max_train_seq_id": 0.0, "nearest_train_index": None, "evalue": None, "method": "empty_corpus"}
            for _ in sequences
        ]

    unique_by_sha: dict[str, str] = {}
    for seq in sequences:
        s = seq.strip().upper()
        if not is_canonical_aa20(s):
            raise ValueError(f"Non-canonical sequence in compute_max_train_seq_id: {seq!r}")
        unique_by_sha[seq_sha256(s)] = s

    resolved_dm = _resolve_diamond_binary(diamond_bin)
    if resolved_dm is None and train_store.n_sequences > int(sw_corpus_max_sequences):
        raise FileNotFoundError(
            "DIAMOND binary not found and training corpus exceeds Smith-Waterman fallback cap "
            f"({train_store.n_sequences} > {sw_corpus_max_sequences})"
        )

    best_by_sha: dict[str, dict[str, Any]] = {}
    work_ctx = (
        contextlib.nullcontext(Path(cache_dir))
        if cache_dir is not None
        else tempfile.TemporaryDirectory(prefix="gen_eval_dm_")
    )
    with work_ctx as raw_dir:
        cdir = Path(raw_dir)
        cdir.mkdir(parents=True, exist_ok=True)

        if resolved_dm is not None:
            dmnd_path = ensure_train_diamond_db(
                train_store,
                db_cache_dir=cdir,
                corpus_tag=corpus_tag,
                diamond_bin=resolved_dm,
                threads=threads,
            )
            with tempfile.TemporaryDirectory(prefix="gen_eval_q_", dir=str(cdir)) as qtmp:
                qdir = Path(qtmp)
                q_faa = qdir / "queries.faa"
                hits_tsv = qdir / "hits.tsv"
                with q_faa.open("w", encoding="utf-8") as fh:
                    for sha, seq in sorted(unique_by_sha.items()):
                        fh.write(f">{sha}\n{seq}\n")

                cmd = [
                    str(resolved_dm),
                    "blastp",
                    "--query",
                    str(q_faa),
                    "--db",
                    str(dmnd_path),
                    "--out",
                    str(hits_tsv),
                    "--outfmt",
                    "6",
                    "qseqid",
                    "sseqid",
                    "nident",
                    "qlen",
                    "evalue",
                    "--ultra-sensitive",
                    "--masking",
                    "0",
                    "--evalue",
                    str(float(evalue)),
                    "--max-target-seqs",
                    str(int(max_target_seqs)),
                    "--threads",
                    str(max(1, int(threads))),
                    "--quiet",
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(f"diamond blastp failed ({res.returncode}): {res.stderr[-2000:]}")

                if hits_tsv.is_file():
                    with hits_tsv.open("r", encoding="utf-8") as fh:
                        for line in fh:
                            parts = line.rstrip("\n").split("\t")
                            if len(parts) < 5:
                                continue
                            qsha, subj, nident_s, qlen_s, eval_s = parts[:5]
                            qlen = float(qlen_s)
                            if qlen <= 0.0:
                                continue
                            ident = min(1.0, max(0.0, float(nident_s) / qlen))
                            ev = float(eval_s)
                            subj_idx = (
                                int(subj.split("_", 1)[1])
                                if subj.startswith("train_") and subj.split("_", 1)[1].isdigit()
                                else None
                            )
                            prev = best_by_sha.get(qsha)
                            if prev is None or ident > float(prev["max_train_seq_id"]):
                                best_by_sha[qsha] = {
                                    "max_train_seq_id": float(ident),
                                    "nearest_train_index": subj_idx,
                                    "evalue": ev,
                                    "method": "diamond_ultra_sensitive",
                                }

    # Substring + Smith-Waterman fallback for short sequences or when DIAMOND had no hit on compact corpora
    need_fallback = [
        (sha, seq)
        for sha, seq in unique_by_sha.items()
        if (
            resolved_dm is None
            or len(seq) <= int(short_seq_sw_max_len)
            or (sha not in best_by_sha and train_store.n_sequences <= int(sw_corpus_max_sequences))
        )
        and float((best_by_sha.get(sha) or {}).get("max_train_seq_id", 0.0)) < 1.0
    ]
    if need_fallback and train_store.n_sequences <= int(sw_corpus_max_sequences):
        train_strs = [train_store.get_sequence(i) for i in range(train_store.n_sequences)]
        for sha, seq in need_fallback:
            run_sw = (resolved_dm is None) or (len(seq) <= int(short_seq_sw_max_len))
            fb = _short_seq_substring_and_sw_fallback(
                seq,
                train_store,
                train_strings=train_strs,
                max_evalue=float(evalue),
                run_full_sw=run_sw,
            )
            prev = best_by_sha.get(sha)
            if prev is None or float(fb["max_train_seq_id"]) > float(prev["max_train_seq_id"]):
                if float(fb["max_train_seq_id"]) > 0.0:
                    best_by_sha[sha] = fb

    out: list[dict[str, Any]] = []
    for seq in sequences:
        sha = seq_sha256(seq.strip().upper())
        hit = best_by_sha.get(sha)
        if hit is None:
            out.append(
                {
                    "max_train_seq_id": 0.0,
                    "nearest_train_index": None,
                    "evalue": None,
                    "method": "no_hit",
                }
            )
        else:
            out.append(dict(hit))
    return out


def summarize_train_similarity(identities: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Aggregate ``max_train_seq_id`` (in ``[0.0, 1.0]``) per checkpoint."""
    arr = np.asarray(identities, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "max": None,
            "high_sim_ge_0p90_rate": None,
            "high_sim_ge_0p50_rate": None,
            "novelty_lt_0p30_rate": None,
            "novelty_lt_0p20_rate": None,
        }
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
        "high_sim_ge_0p90_rate": float(np.mean(arr >= 0.90)),
        "high_sim_ge_0p50_rate": float(np.mean(arr >= 0.50)),
        "novelty_lt_0p30_rate": float(np.mean(arr < 0.30)),
        "novelty_lt_0p20_rate": float(np.mean(arr < 0.20)),
    }


# --------------------------------------------------------------------------- #
# 5. Sharded Resumable AlphaFold 3 (--norun_data_pipeline) Runner & Parser
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AF3RunnerConfig:
    """Configuration for single-sequence ``AlphaFold 3`` (``--norun_data_pipeline``) folding."""

    python_bin: str = DEFAULT_AF3_PYTHON
    run_alphafold_py: str = DEFAULT_AF3_SCRIPT
    model_dir: str = DEFAULT_AF3_MODEL_DIR
    jax_compilation_cache_dir: str | None = None
    num_diffusion_samples: int = 1
    num_recycles: int | None = None
    model_seeds: tuple[int, ...] = (1,)
    buckets: tuple[int, ...] = DEFAULT_AF3_BUCKETS
    gpu_device: int | None = None
    extra_env: Mapping[str, str] | None = None


def sanitize_af3_job_name(raw_id: str) -> str:
    """Normalize an arbitrary sequence ID to lowercase ``[a-z0-9_]`` matching AF3 output folder naming."""
    cleaned = re.sub(r"[^a-z0-9_]+", "_", str(raw_id).strip().lower()).strip("_")
    if not cleaned:
        raise ValueError(f"Cannot build AF3 job name from empty/invalid ID: {raw_id!r}")
    assert_no_forbidden_infra_strings(cleaned, label="af3_job_name")
    return cleaned


def assign_af3_length_bucket(length: int, buckets: Sequence[int] = DEFAULT_AF3_BUCKETS) -> int:
    """Return smallest XLA token bucket ``>= length`` (or exact length if larger than max bucket)."""
    sorted_b = sorted(int(b) for b in buckets if int(b) > 0)
    for b in sorted_b:
        if int(length) <= b:
            return b
    return int(length)


def build_af3_single_chain_json(
    job_name: str,
    sequence: str,
    *,
    model_seeds: Sequence[int] = (1,),
) -> dict[str, Any]:
    """Construct verified ``alphafold3`` v1 single-sequence monomer input JSON (no MSA, no templates)."""
    clean_name = sanitize_af3_job_name(job_name)
    seq = sequence.strip().upper()
    if not is_canonical_aa20(seq):
        raise ValueError(f"AF3 monomer sequence must be non-empty canonical AA20: {job_name!r}")
    seeds = [int(s) for s in model_seeds]
    if not seeds:
        raise ValueError("model_seeds must be non-empty")
    return {
        "name": clean_name,
        "modelSeeds": seeds,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
        "dialect": "alphafold3",
        "version": 1,
    }


def normalize_plddt_to_100(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Normalize per-atom or per-CA pLDDT array onto ``[0.0, 100.0]``.

    Verified AF3 ``atom_plddts`` outputs ``0..100`` directly; if an upstream producer emits
    ``0..1`` fractional confidences (``0 < max <= 1.0``), scales explicitly by ``100.0``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("atom_plddts must be non-empty and strictly finite")
    if np.any(arr < -1e-6) or np.any(arr > 100.0 + 1e-4):
        raise ValueError(f"atom_plddts values out of [0, 100] range: min={arr.min()}, max={arr.max()}")
    max_v = float(arr.max())
    if 0.0 < max_v <= 1.0:
        arr = arr * 100.0
    return np.clip(arr, 0.0, 100.0)


def parse_af3_cif_ca_trace(cif_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract ordered first-chain ``CA`` coordinates ``(L, 3)`` and ``CA`` B-factor pLDDTs ``(L,)`` from AF3 mmCIF."""
    text = Path(cif_path).read_text(encoding="utf-8")
    coords: list[tuple[float, float, float]] = []
    b_factors: list[float] = []
    seen_res: set[int] = set()
    first_chain: str | None = None

    # Standard AF3 _atom_site columns:
    # 0:ATOM 1:id 2:type_symbol 3:label_atom_id 4:label_alt_id 5:label_comp_id
    # 6:label_asym_id 7:label_entity_id 8:label_seq_id 9:pdbx_PDB_ins_code
    # 10:Cartn_x 11:Cartn_y 12:Cartn_z 13:occupancy 14:B_iso_or_equiv
    for line in text.splitlines():
        if not line.startswith("ATOM "):
            continue
        parts = line.split()
        if len(parts) < 15:
            continue
        atom_name = parts[3]
        chain_id = parts[6]
        if first_chain is None:
            first_chain = chain_id
        if chain_id != first_chain or atom_name != "CA":
            continue
        seq_num = int(parts[8])
        if seq_num in seen_res:
            continue
        seen_res.add(seq_num)
        coords.append((float(parts[10]), float(parts[11]), float(parts[12])))
        b_factors.append(float(parts[14]))

    if not coords:
        raise ValueError(f"No CA ATOM records found in AF3 mmCIF: {cif_path}")
    return np.asarray(coords, dtype=np.float64), normalize_plddt_to_100(b_factors)


def parse_af3_prediction_dir(
    af3_output_root: Path,
    job_name: str,
) -> dict[str, Any] | None:
    """Parse ``<af3_output_root>/<name>/<name>_{summary_confidences,confidences}.json`` (+ optional ``_model.cif``).

    Returns ``None`` when the prediction directory has not been written yet (for clean resume).
    Raises ``ValueError`` if present files are malformed or non-finite.
    """
    clean_name = sanitize_af3_job_name(job_name)
    job_dir = Path(af3_output_root) / clean_name
    sum_path = job_dir / f"{clean_name}_summary_confidences.json"
    conf_path = job_dir / f"{clean_name}_confidences.json"
    if not (sum_path.is_file() and conf_path.is_file()):
        return None

    sum_doc = json.loads(sum_path.read_text(encoding="utf-8"))
    conf_doc = json.loads(conf_path.read_text(encoding="utf-8"))

    raw_ptm = sum_doc.get("ptm")
    if raw_ptm is None:
        chain_ptm = sum_doc.get("chain_ptm")
        if isinstance(chain_ptm, list) and chain_ptm:
            raw_ptm = chain_ptm[0]
    if raw_ptm is None or not math.isfinite(float(raw_ptm)):
        raise ValueError(f"Missing or non-finite ptm in {sum_path}")
    ptm = float(raw_ptm)
    if not (0.0 <= ptm <= 1.0 + 1e-5):
        raise ValueError(f"ptm={ptm} out of [0, 1] range in {sum_path}")
    ptm = min(1.0, max(0.0, ptm))

    raw_rank = sum_doc.get("ranking_score")
    ranking_score = float(raw_rank) if raw_rank is not None and math.isfinite(float(raw_rank)) else ptm
    frac_dis = (
        float(sum_doc["fraction_disordered"])
        if sum_doc.get("fraction_disordered") is not None
        else None
    )
    has_clash = bool(float(sum_doc["has_clash"]) > 0.0) if sum_doc.get("has_clash") is not None else None

    atom_plddts = normalize_plddt_to_100(conf_doc.get("atom_plddts") or [])
    mean_atom_plddt = float(np.mean(atom_plddts))

    cif_path = job_dir / f"{clean_name}_model.cif"
    mean_ca_plddt: float | None = None
    n_ca_residues: int | None = None
    if cif_path.is_file():
        ca_coords, ca_plddts = parse_af3_cif_ca_trace(cif_path)
        mean_ca_plddt = float(np.mean(ca_plddts))
        n_ca_residues = int(ca_coords.shape[0])

    return {
        "schema": AF3_SCORE_RECEIPT_SCHEMA,
        "af3_job_name": clean_name,
        "ptm": ptm,
        "ranking_score": ranking_score,
        "mean_atom_plddt": mean_atom_plddt,
        "mean_ca_plddt": mean_ca_plddt,
        "plddt": mean_atom_plddt,
        "fraction_disordered": frac_dis,
        "has_clash": has_clash,
        "n_atoms": int(atom_plddts.size),
        "n_ca_residues": n_ca_residues,
        "cif_path": str(cif_path) if cif_path.is_file() else None,
    }


def load_af3_receipt_cache(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """Load persisted per-sequence AF3 confidence receipts keyed by ``seq_id``."""
    cache: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return cache
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        sid = str(doc.get("seq_id") or "")
        if sid:
            cache[sid] = doc
    return cache


def append_af3_receipts_atomic(jsonl_path: Path, new_records: Sequence[Mapping[str, Any]]) -> None:
    """Append newly parsed AF3 confidence receipts cleanly with fsync."""
    if not new_records:
        return
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for rec in new_records:
            assert_no_forbidden_infra_strings(rec, label="af3_receipt")
            fh.write(json.dumps(dict(rec), sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def stage_af3_single_chain_inputs(
    items: Sequence[Mapping[str, Any]],
    *,
    staging_dir: Path,
    af3_output_dir: Path,
    existing_cache: Mapping[str, Mapping[str, Any]] | None = None,
    model_seeds: Sequence[int] = (1,),
    buckets: Sequence[int] = DEFAULT_AF3_BUCKETS,
    worker_rank: int = 0,
    num_workers: int = 1,
) -> dict[str, Any]:
    """Emit length-bucket-sorted AF3 input JSONs for uncached sequences assigned to ``worker_rank``.

    Items are sorted globally by ``(xla_bucket, length, seq_id)`` so XLA compiles minimal bucket
    shapes in order, then sharded contiguously across ``num_workers`` so each worker sees the
    narrowest length span (minimizing per-worker XLA recompilations!).
    Already-scored items (either in ``existing_cache`` or on disk in ``af3_output_dir``) are
    harvested immediately and skipped on resume.
    """
    if num_workers < 1 or not (0 <= worker_rank < num_workers):
        raise ValueError(f"Invalid worker_rank={worker_rank} for num_workers={num_workers}")

    cache_map = dict(existing_cache or {})
    harvested_from_disk: list[dict[str, Any]] = []
    pending: list[tuple[int, int, str, str, str]] = []

    seen_ids: set[str] = set()
    for row in items:
        seq_id = str(row["seq_id"])
        if seq_id in seen_ids:
            continue
        seen_ids.add(seq_id)
        seq = str(row["sequence"]).strip().upper()
        job_name = sanitize_af3_job_name(str(row.get("af3_job_name") or seq_id))

        if seq_id in cache_map:
            continue
        parsed_disk = parse_af3_prediction_dir(af3_output_dir, job_name)
        if parsed_disk is not None:
            rec = {
                **parsed_disk,
                "seq_id": seq_id,
                "sequence_sha256": seq_sha256(seq),
                "length": len(seq),
            }
            cache_map[seq_id] = rec
            harvested_from_disk.append(rec)
            continue

        bkt = assign_af3_length_bucket(len(seq), buckets=buckets)
        pending.append((bkt, len(seq), seq_id, job_name, seq))

    # Sort globally by (bucket, length, seq_id) and assign contiguous slice to worker_rank
    pending.sort(key=lambda t: (t[0], t[1], t[2]))
    n_pend = len(pending)
    lo = (n_pend * int(worker_rank)) // int(num_workers)
    hi = (n_pend * (int(worker_rank) + 1)) // int(num_workers)
    shard_pending = pending[lo:hi]

    staging_dir.mkdir(parents=True, exist_ok=True)
    for old_f in staging_dir.glob("*.json"):
        old_f.unlink()

    staged_files: list[Path] = []
    for order_i, (bkt, _slen, _sid, job_name, seq) in enumerate(shard_pending):
        payload = build_af3_single_chain_json(job_name, seq, model_seeds=model_seeds)
        fname = staging_dir / f"b{bkt:04d}_{order_i:06d}_{job_name}.json"
        fname.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staged_files.append(fname)

    return {
        "cached_by_seq_id": cache_map,
        "harvested_from_disk": harvested_from_disk,
        "n_total_unique": len(seen_ids),
        "n_already_scored": len(seen_ids) - n_pend,
        "n_pending_global": n_pend,
        "shard_pending": [
            {
                "bucket": bkt,
                "length": slen,
                "seq_id": sid,
                "af3_job_name": jname,
                "sequence": seq,
            }
            for bkt, slen, sid, jname, seq in shard_pending
        ],
        "staged_json_files": staged_files,
    }


def build_af3_command(
    config: AF3RunnerConfig,
    *,
    input_dir: Path,
    output_dir: Path,
) -> list[str]:
    """Build exact verified ``run_alphafold.py --norun_data_pipeline`` CLI command."""
    cmd = [
        str(config.python_bin),
        str(config.run_alphafold_py),
        "--norun_data_pipeline",
        f"--model_dir={config.model_dir}",
        f"--input_dir={input_dir}",
        f"--output_dir={output_dir}",
        f"--num_diffusion_samples={int(config.num_diffusion_samples)}",
    ]
    if config.num_recycles is not None:
        cmd.append(f"--num_recycles={int(config.num_recycles)}")
    if config.buckets:
        cmd.append("--buckets=" + ",".join(str(int(b)) for b in sorted(set(config.buckets))))
    if config.jax_compilation_cache_dir:
        cmd.append(f"--jax_compilation_cache_dir={config.jax_compilation_cache_dir}")
    if config.gpu_device is not None:
        cmd.append(f"--gpu_device={int(config.gpu_device)}")
    return cmd


def run_af3_single_sequence_batch(
    items: Sequence[Mapping[str, Any]],
    *,
    work_dir: Path,
    config: AF3RunnerConfig | None = None,
    worker_rank: int = 0,
    num_workers: int = 1,
    execute_af3: bool = True,
) -> dict[str, dict[str, Any]]:
    """Stage, optionally execute ``run_alphafold.py --norun_data_pipeline``, and parse AF3 confidences.

    Fully resumable: skips any ``seq_id`` already recorded in ``af3_scores_rank*.jsonl`` or
    already present in ``<work_dir>/af3_raw_outputs/<job_name>/``. When ``execute_af3=False``
    (e.g. stage-only or post-hoc parse mode), stages input JSONs and parses all available outputs.
    """
    cfg = config if config is not None else AF3RunnerConfig()
    work_dir = Path(work_dir)
    af3_out_dir = work_dir / "af3_raw_outputs"
    staging_dir = work_dir / f"af3_inputs_rank{int(worker_rank):02d}_of_{int(num_workers):02d}"
    af3_out_dir.mkdir(parents=True, exist_ok=True)

    # Merge any existing receipt shards
    merged_cache: dict[str, dict[str, Any]] = {}
    for p in sorted(work_dir.glob("af3_scores*.jsonl")):
        merged_cache.update(load_af3_receipt_cache(p))

    rank_receipt_path = (
        work_dir / "af3_scores.jsonl"
        if int(num_workers) == 1
        else work_dir / f"af3_scores_rank{int(worker_rank):02d}_of_{int(num_workers):02d}.jsonl"
    )

    plan = stage_af3_single_chain_inputs(
        items,
        staging_dir=staging_dir,
        af3_output_dir=af3_out_dir,
        existing_cache=merged_cache,
        model_seeds=cfg.model_seeds,
        buckets=cfg.buckets,
        worker_rank=worker_rank,
        num_workers=num_workers,
    )
    merged_cache.update(plan["cached_by_seq_id"])
    if plan["harvested_from_disk"]:
        append_af3_receipts_atomic(rank_receipt_path, plan["harvested_from_disk"])

    shard_pending = plan["shard_pending"]
    if execute_af3 and shard_pending:
        py_path = Path(cfg.python_bin)
        sc_path = Path(cfg.run_alphafold_py)
        if not py_path.is_file() and shutil.which(cfg.python_bin) is None:
            raise FileNotFoundError(
                f"AlphaFold 3 python runtime not found at {cfg.python_bin!r}; "
                "run inside the AF3 container or pass --skip-af3-run to stage inputs only"
            )
        if not sc_path.is_file():
            raise FileNotFoundError(f"AlphaFold 3 script not found at {cfg.run_alphafold_py!r}")
        if cfg.jax_compilation_cache_dir:
            Path(cfg.jax_compilation_cache_dir).mkdir(parents=True, exist_ok=True)

        cmd = build_af3_command(cfg, input_dir=staging_dir, output_dir=af3_out_dir)
        env = dict(os.environ)
        env.setdefault("XLA_CLIENT_MEM_FRACTION", "0.95")
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
        env.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false")
        if cfg.extra_env:
            env.update({str(k): str(v) for k, v in cfg.extra_env.items()})

        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"AlphaFold 3 failed (exit {res.returncode}) on shard {worker_rank}/{num_workers}:\n"
                f"{(res.stderr or res.stdout)[-3000:]}"
            )

        newly_parsed: list[dict[str, Any]] = []
        for item in shard_pending:
            parsed = parse_af3_prediction_dir(af3_out_dir, item["af3_job_name"])
            if parsed is None:
                raise RuntimeError(
                    f"AlphaFold 3 exited 0 but output files missing for {item['af3_job_name']!r}"
                )
            rec = {
                **parsed,
                "seq_id": item["seq_id"],
                "sequence_sha256": seq_sha256(item["sequence"]),
                "length": int(item["length"]),
            }
            merged_cache[item["seq_id"]] = rec
            newly_parsed.append(rec)
        append_af3_receipts_atomic(rank_receipt_path, newly_parsed)

    return merged_cache


# --------------------------------------------------------------------------- #
# 6. Per-Checkpoint & Campaign Aggregators (Aligned to Delta_cal & Eq. 4b E_max)
# --------------------------------------------------------------------------- #


def summarize_checkpoint_generation_eval(
    samples: Sequence[Mapping[str, Any]],
    *,
    context: CheckpointEvalContext | None = None,
    checkpoint_meta: Mapping[str, Any] | None = None,
    min_plddt: float = CONFIDENT_MIN_PLDDT,
    min_ptm: float = CONFIDENT_MIN_PTM,
    min_entropy_bits: float = REGULAR_SEQUENCE_MIN_H_BITS,
    max_calibrated_delta_cal: float = CALIBRATED_MAX_DELTA_CAL_BITS,
) -> dict[str, Any]:
    """Compute per-checkpoint generative, memorization, and novel confident yield endpoints."""
    n_total = len(samples)
    if n_total == 0:
        raise ValueError("Cannot summarize empty sample list")

    h_arr = np.asarray([float(s["H_seq"]) for s in samples], dtype=np.float64)
    d5_arr = np.asarray([float(s["distinct_5mer"]) for s in samples], dtype=np.float64)
    ll_arr = np.asarray([float(s["native_loglik_bits_per_res"]) for s in samples], dtype=np.float64)
    nll_arr = np.asarray([float(s["native_nll_bits_per_res"]) for s in samples], dtype=np.float64)
    len_arr = np.asarray([int(s["length"]) for s in samples], dtype=np.float64)
    regular_mask = h_arr >= float(min_entropy_bits)

    has_sim = all(s.get("max_train_seq_id") is not None for s in samples)
    sim_arr = (
        np.asarray([float(s["max_train_seq_id"]) for s in samples], dtype=np.float64)
        if has_sim
        else np.array([], dtype=np.float64)
    )
    sim_summary = summarize_train_similarity(sim_arr) if has_sim else summarize_train_similarity([])

    scored_af3 = [
        s
        for s in samples
        if s.get("af3_plddt") is not None and s.get("af3_ptm") is not None
    ]
    n_af3 = len(scored_af3)
    af3_complete = n_af3 == n_total

    if n_af3 > 0:
        plddt_arr = np.asarray([float(s["af3_plddt"]) for s in scored_af3], dtype=np.float64)
        ptm_arr = np.asarray([float(s["af3_ptm"]) for s in scored_af3], dtype=np.float64)
        h_af3 = np.asarray([float(s["H_seq"]) for s in scored_af3], dtype=np.float64)
        pass_mask = (
            (plddt_arr >= float(min_plddt))
            & (ptm_arr >= float(min_ptm))
            & (h_af3 >= float(min_entropy_bits))
        )
        pass_rate = float(np.mean(pass_mask))
        mean_plddt = float(np.mean(plddt_arr))
        mean_ptm = float(np.mean(ptm_arr))

        if all(s.get("max_train_seq_id") is not None for s in scored_af3):
            sim_af3 = np.asarray([float(s["max_train_seq_id"]) for s in scored_af3], dtype=np.float64)
            novel_lt30 = sim_af3 < 0.30
            novel_lt20 = sim_af3 < 0.20
            novel_yield_lt30 = float(np.mean(pass_mask & novel_lt30))
            novel_yield_lt20 = float(np.mean(pass_mask & novel_lt20))
            cond_pass_lt30 = (
                float(np.mean(pass_mask[novel_lt30])) if bool(novel_lt30.any()) else None
            )
            cond_pass_lt20 = (
                float(np.mean(pass_mask[novel_lt20])) if bool(novel_lt20.any()) else None
            )
        else:
            novel_yield_lt30 = None
            novel_yield_lt20 = None
            cond_pass_lt30 = None
            cond_pass_lt20 = None
    else:
        pass_rate = None
        mean_plddt = None
        mean_ptm = None
        novel_yield_lt30 = None
        novel_yield_lt20 = None
        cond_pass_lt30 = None
        cond_pass_lt20 = None

    meta: dict[str, Any] = {}
    if context is not None:
        dcal = context.delta_cal_bits
        dcal_regime = (
            None
            if dcal is None
            else (
                "calibrated_le_0p25"
                if float(dcal) <= float(max_calibrated_delta_cal)
                else "miscalibrated_gt_0p25"
            )
        )
        meta = {
            "checkpoint_id": context.loaded.checkpoint_id,
            "run_id": context.loaded.run_id,
            "arm_id": context.loaded.arm_id,
            "campaign_id": context.campaign_id,
            "objective": context.loaded.objective,
            "paradigm_display": context.loaded.paradigm_display,
            "scale_id": context.loaded.scale_id,
            "optimizer": context.optimizer,
            "epoch": int(context.loaded.epoch),
            "tokens_seen": int(context.loaded.tokens_seen),
            "n_train_sequences": int(context.n_train_sequences),
            "realized_families_M": context.realized_families,
            "Delta_cal": dcal,
            "Delta_cal_source": context.delta_cal_source,
            "calibration_regime": dcal_regime,
            "eq4b_stopping": context.eq4b_stopping,
        }
    elif checkpoint_meta is not None:
        meta = dict(checkpoint_meta)
    else:
        first = samples[0]
        meta = {
            "checkpoint_id": first.get("checkpoint_id"),
            "run_id": first.get("run_id"),
            "arm_id": first.get("arm_id"),
            "objective": first.get("objective"),
            "paradigm_display": first.get("paradigm_display"),
            "scale_id": first.get("scale_id"),
            "epoch": first.get("epoch"),
        }

    return {
        "schema": GENERATION_EVAL_CHECKPOINT_SCHEMA,
        "created_utc": _now_utc(),
        **meta,
        "decoding_mode": str(samples[0].get("decoding_mode", "unknown")),
        "n_samples": int(n_total),
        "n_af3_scored": int(n_af3),
        "af3_complete": bool(af3_complete),
        "sequence_metrics": {
            "mean_length": float(np.mean(len_arr)),
            "mean_H_seq": float(np.mean(h_arr)),
            "mean_distinct_5mer": float(np.mean(d5_arr)),
            "regular_sequence_rate": float(np.mean(regular_mask)),
            "mean_native_loglik_bits_per_res": float(np.mean(ll_arr)),
            "mean_native_nll_bits_per_res": float(np.mean(nll_arr)),
        },
        "structural_confidence": {
            "pass_gate": {
                "min_plddt": float(min_plddt),
                "min_ptm": float(min_ptm),
                "min_H_seq_bits": float(min_entropy_bits),
            },
            "structural_confidence_pass_rate": pass_rate,
            "mean_plddt": mean_plddt,
            "mean_ptm": mean_ptm,
        },
        "max_train_seq_id_summary": sim_summary,
        "novel_confident_yield": {
            "novel_confident_yield_lt_0p30": novel_yield_lt30,
            "novel_confident_yield_lt_0p20": novel_yield_lt20,
            "conditional_pass_given_lt_0p30": cond_pass_lt30,
            "conditional_pass_given_lt_0p20": cond_pass_lt20,
        },
    }


def aggregate_generation_eval_campaign(
    checkpoint_summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-checkpoint generation evaluations aligned by ``Delta_cal`` (``<=0.25`` vs ``>0.25``) & ``E_max``."""

    def _group_means(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n_checkpoints": 0}
        out: dict[str, Any] = {"n_checkpoints": len(rows)}
        for key, getter in (
            ("structural_confidence_pass_rate", lambda r: (r.get("structural_confidence") or {}).get("structural_confidence_pass_rate")),
            ("mean_plddt", lambda r: (r.get("structural_confidence") or {}).get("mean_plddt")),
            ("mean_ptm", lambda r: (r.get("structural_confidence") or {}).get("mean_ptm")),
            ("max_train_seq_id_mean", lambda r: (r.get("max_train_seq_id_summary") or {}).get("mean")),
            ("memorization_ge_0p50_rate", lambda r: (r.get("max_train_seq_id_summary") or {}).get("high_sim_ge_0p50_rate")),
            ("memorization_ge_0p90_rate", lambda r: (r.get("max_train_seq_id_summary") or {}).get("high_sim_ge_0p90_rate")),
            ("novel_confident_yield_lt_0p30", lambda r: (r.get("novel_confident_yield") or {}).get("novel_confident_yield_lt_0p30")),
            ("novel_confident_yield_lt_0p20", lambda r: (r.get("novel_confident_yield") or {}).get("novel_confident_yield_lt_0p20")),
            ("regular_sequence_rate", lambda r: (r.get("sequence_metrics") or {}).get("regular_sequence_rate")),
        ):
            vals = [float(v) for v in (getter(r) for r in rows) if v is not None and math.isfinite(float(v))]
            out[key] = float(np.mean(vals)) if vals else None
        return out

    primary_rows = [
        r for r in checkpoint_summaries if "gibbs" not in str(r.get("decoding_mode", "")).lower()
    ]
    cal_le = [r for r in primary_rows if r.get("calibration_regime") == "calibrated_le_0p25"]
    cal_gt = [r for r in primary_rows if r.get("calibration_regime") == "miscalibrated_gt_0p25"]

    pre_emax = [
        r
        for r in primary_rows
        if isinstance(r.get("eq4b_stopping"), Mapping)
        and r["eq4b_stopping"].get("past_E_max") is False
    ]
    post_emax = [
        r
        for r in primary_rows
        if isinstance(r.get("eq4b_stopping"), Mapping)
        and r["eq4b_stopping"].get("past_E_max") is True
    ]

    by_paradigm: dict[str, Any] = {}
    for obj in ("ar", "mlm_15", "oa_uniform"):
        sub = [r for r in primary_rows if r.get("objective") == obj]
        if sub:
            by_paradigm[objective_display_name(obj)] = _group_means(sub)

    return {
        "schema": GENERATION_EVAL_CAMPAIGN_SCHEMA,
        "created_utc": _now_utc(),
        "n_checkpoint_modes": len(checkpoint_summaries),
        "n_primary_checkpoints": len(primary_rows),
        "by_calibration_regime": {
            "Delta_cal_le_0p25": _group_means(cal_le),
            "Delta_cal_gt_0p25": _group_means(cal_gt),
        },
        "by_eq4b_stopping_horizon": {
            "at_or_below_E_max": _group_means(pre_emax),
            "past_E_max": _group_means(post_emax),
        },
        "by_paradigm": by_paradigm,
        "checkpoints": [dict(r) for r in checkpoint_summaries],
    }


def evaluate_checkpoint_generation_pipeline(
    checkpoint_path: Path | str,
    *,
    out_dir: Path,
    n_samples: int = DEFAULT_SAMPLE_COUNT,
    min_len: int = DEFAULT_MIN_SAMPLE_LEN,
    max_len: int = DEFAULT_MAX_SAMPLE_LEN,
    temperature: float = DEFAULT_SAMPLING_TEMPERATURE,
    n_unmask_steps: int = DEFAULT_UNMASK_STEPS,
    include_mlm_gibbs_diagnostic: bool = False,
    gibbs_steps: int = DEFAULT_GIBBS_POLISH_STEPS,
    gibbs_remask_rate: float = DEFAULT_GIBBS_REMASK_RATE,
    batch_size: int = 64,
    precision: str = "bf16",
    seed: int = 20261129,
    device: torch.device | str = "cpu",
    train_npz: Path | None = None,
    bundle_dir: Path | None = None,
    output_root: Path | None = None,
    run_receipt_json: Path | None = None,
    probe_json: Path | None = None,
    campaign_id: str | None = None,
    compute_live_delta_cal_if_missing: bool = False,
    diamond_bin: Path | str | None = None,
    diamond_threads: int = 8,
    af3_config: AF3RunnerConfig | None = None,
    execute_af3: bool = False,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """End-to-end resumable Module-1 evaluator for one checkpoint (primary + optional MLM Gibbs diagnostic).

    Persists:
      - ``<out_dir>/samples/<ckpt_slug>[_gibbs].jsonl``: sampled sequences + likelihoods + ``max_train_seq_id``
      - ``<out_dir>/af3/``: length-bucketed AF3 JSON inputs & ``af3_scores.jsonl`` receipts
      - ``<out_dir>/checkpoints/<ckpt_slug>[_gibbs].gen_eval.json`` (+ ``.sha256``)
    """
    out_dir = Path(out_dir)
    samples_dir = out_dir / "samples"
    ckpts_out_dir = out_dir / "checkpoints"
    dm_cache_dir = out_dir / "diamond_cache"
    af3_work_dir = out_dir / "af3"
    samples_dir.mkdir(parents=True, exist_ok=True)
    ckpts_out_dir.mkdir(parents=True, exist_ok=True)

    ctx = resolve_checkpoint_eval_context(
        checkpoint_path,
        device=device,
        train_npz=train_npz,
        bundle_dir=bundle_dir,
        output_root=output_root,
        run_receipt_json=run_receipt_json,
        probe_json=probe_json,
        campaign_id=campaign_id,
        compute_live_delta_cal_if_missing=compute_live_delta_cal_if_missing,
    )
    train_store, _ = load_packed_split_npz(ctx.train_npz_path)

    modes: list[tuple[str, int]] = [("primary", 0)]
    if include_mlm_gibbs_diagnostic and ctx.loaded.objective == "mlm_15" and int(gibbs_steps) > 0:
        modes.append((f"gibbs{int(gibbs_steps)}", int(gibbs_steps)))

    summaries: list[dict[str, Any]] = []
    for mode_suffix, g_steps in modes:
        slug = slugify_token(ctx.loaded.checkpoint_id)
        if mode_suffix != "primary":
            slug = f"{slug}_{mode_suffix}"
        sample_jsonl = samples_dir / f"{slug}.jsonl"
        summary_json = ckpts_out_dir / f"{slug}.gen_eval.json"

        # Load cached samples + similarity on resume so GPU sampling & DIAMOND are never repeated
        rows: list[dict[str, Any]] | None = None
        if resume and sample_jsonl.is_file():
            loaded_rows = [
                json.loads(line)
                for line in sample_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if len(loaded_rows) == int(n_samples) and all(
                r.get("max_train_seq_id") is not None for r in loaded_rows
            ):
                rows = loaded_rows

        if rows is None:
            len_seed = _deterministic_seed(seed, f"lengths|{ctx.loaded.arm_id}|{ctx.loaded.checkpoint_id}")
            target_lens = sample_target_lengths(
                train_store.lengths,
                n_samples=n_samples,
                min_len=min_len,
                max_len=max_len,
                seed=len_seed,
            )
            sampled = sample_and_score_checkpoint(
                ctx.loaded,
                target_lens,
                temperature=temperature,
                n_unmask_steps=n_unmask_steps,
                gibbs_steps=g_steps,
                gibbs_remask_rate=gibbs_remask_rate,
                batch_size=batch_size,
                precision=precision,
                seed=seed,
            )
            sims = compute_max_train_seq_id(
                [r["sequence"] for r in sampled],
                train_store,
                corpus_tag=ctx.train_npz_path.stem,
                cache_dir=dm_cache_dir,
                diamond_bin=diamond_bin,
                threads=diamond_threads,
            )
            rows = []
            for rec, sim in zip(sampled, sims):
                rows.append(
                    {
                        **rec,
                        "max_train_seq_id": float(sim["max_train_seq_id"]),
                        "nearest_train_index": sim.get("nearest_train_index"),
                        "train_hit_evalue": sim.get("evalue"),
                        "train_similarity_method": sim.get("method"),
                    }
                )
            tmp_s = sample_jsonl.with_name(f".{sample_jsonl.name}.tmp-{os.getpid()}")
            tmp_s.write_text(
                "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
                encoding="utf-8",
            )
            os.replace(tmp_s, sample_jsonl)

        af3_scores = run_af3_single_sequence_batch(
            rows,
            work_dir=af3_work_dir,
            config=af3_config,
            execute_af3=execute_af3,
        )
        merged_rows: list[dict[str, Any]] = []
        for r in rows:
            af3_rec = af3_scores.get(str(r["seq_id"]))
            if af3_rec is not None:
                plddt_val = float(af3_rec["plddt"])
                ptm_val = float(af3_rec["ptm"])
                conf_pass = (
                    plddt_val >= CONFIDENT_MIN_PLDDT
                    and ptm_val >= CONFIDENT_MIN_PTM
                    and float(r["H_seq"]) >= REGULAR_SEQUENCE_MIN_H_BITS
                )
                merged_rows.append(
                    {
                        **r,
                        "af3_plddt": plddt_val,
                        "af3_mean_ca_plddt": af3_rec.get("mean_ca_plddt"),
                        "af3_ptm": ptm_val,
                        "af3_ranking_score": float(af3_rec["ranking_score"]),
                        "af3_fraction_disordered": af3_rec.get("fraction_disordered"),
                        "structural_confidence_pass": bool(conf_pass),
                    }
                )
            else:
                merged_rows.append(dict(r))

        summary = summarize_checkpoint_generation_eval(merged_rows, context=ctx)
        atomic_write_json_with_sha256(summary_json, summary)
        summaries.append(summary)

    return summaries


def collect_all_campaign_samples(out_dir: Path) -> list[dict[str, Any]]:
    """Load all persisted per-checkpoint sample JSONLs under ``<out_dir>/samples/``."""
    samples_dir = Path(out_dir) / "samples"
    all_rows: list[dict[str, Any]] = []
    if not samples_dir.is_dir():
        return all_rows
    for p in sorted(samples_dir.glob("*.jsonl")):
        if p.name.startswith("."):
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_rows.append(json.loads(line))
    return all_rows


def refresh_generation_eval_with_af3(
    out_dir: Path,
    *,
    af3_config: AF3RunnerConfig | None = None,
    execute_af3: bool = False,
    worker_rank: int = 0,
    num_workers: int = 1,
) -> dict[str, Any]:
    """Stage/run/harvest AF3 across all sampled sequences in ``out_dir`` and write ``generation_eval_summary.json``."""
    out_dir = Path(out_dir)
    samples_dir = out_dir / "samples"
    ckpts_out_dir = out_dir / "checkpoints"
    af3_work_dir = out_dir / "af3"
    ckpts_out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = collect_all_campaign_samples(out_dir)
    af3_scores = run_af3_single_sequence_batch(
        all_rows,
        work_dir=af3_work_dir,
        config=af3_config,
        worker_rank=worker_rank,
        num_workers=num_workers,
        execute_af3=execute_af3,
    )

    updated_summaries: list[dict[str, Any]] = []
    if samples_dir.is_dir():
        for spath in sorted(samples_dir.glob("*.jsonl")):
            if spath.name.startswith("."):
                continue
            slug = spath.stem
            rows = [
                json.loads(line)
                for line in spath.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not rows:
                continue
            prev_json = ckpts_out_dir / f"{slug}.gen_eval.json"
            prev_meta: dict[str, Any] = {}
            if prev_json.is_file():
                pdoc = json.loads(prev_json.read_text(encoding="utf-8"))
                for k in (
                    "checkpoint_id",
                    "run_id",
                    "arm_id",
                    "campaign_id",
                    "objective",
                    "paradigm_display",
                    "scale_id",
                    "optimizer",
                    "epoch",
                    "tokens_seen",
                    "n_train_sequences",
                    "realized_families_M",
                    "Delta_cal",
                    "Delta_cal_source",
                    "calibration_regime",
                    "eq4b_stopping",
                ):
                    if k in pdoc:
                        prev_meta[k] = pdoc[k]

            merged: list[dict[str, Any]] = []
            for r in rows:
                af3_rec = af3_scores.get(str(r["seq_id"]))
                if af3_rec is not None:
                    plddt_val = float(af3_rec["plddt"])
                    ptm_val = float(af3_rec["ptm"])
                    conf_pass = (
                        plddt_val >= CONFIDENT_MIN_PLDDT
                        and ptm_val >= CONFIDENT_MIN_PTM
                        and float(r["H_seq"]) >= REGULAR_SEQUENCE_MIN_H_BITS
                    )
                    merged.append(
                        {
                            **r,
                            "af3_plddt": plddt_val,
                            "af3_mean_ca_plddt": af3_rec.get("mean_ca_plddt"),
                            "af3_ptm": ptm_val,
                            "af3_ranking_score": float(af3_rec["ranking_score"]),
                            "af3_fraction_disordered": af3_rec.get("fraction_disordered"),
                            "structural_confidence_pass": bool(conf_pass),
                        }
                    )
                else:
                    merged.append(dict(r))

            summary = summarize_checkpoint_generation_eval(
                merged,
                checkpoint_meta=prev_meta or None,
            )
            atomic_write_json_with_sha256(prev_json, summary)
            updated_summaries.append(summary)
    else:
        for jp in sorted(ckpts_out_dir.glob("*.gen_eval.json")):
            updated_summaries.append(json.loads(jp.read_text(encoding="utf-8")))

    campaign_summary = aggregate_generation_eval_campaign(updated_summaries)
    atomic_write_json_with_sha256(out_dir / "generation_eval_summary.json", campaign_summary)
    return campaign_summary

