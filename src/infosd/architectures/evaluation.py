"""Unified Dual-Pool + Natural Evaluation & Closed-Form Layerwise Ridge Probes (1.5-1.7, 2.1)."""
from __future__ import annotations

import contextlib
import inspect
import json
import math
import os
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..distributed_eval import (
    all_reduce_sum_f64,
    broadcast_object_from_rank0,
    build_canonical_batches,
    gather_indexed_objects,
    lpt_partition_indices,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..probing.probes import (
    CONTACT_DISTANCE_ANGSTROM,
    DEFAULT_RIDGE_LAMBDAS,
    FoldSufficientStats,
    _assign_domain_folds,
    _build_pair_features_gpu_or_np,
    _safe_mean,
    _safe_r2,
    _safe_spearman,
    compute_contact_metrics_for_domain,
    fit_ridge_from_stats_cv,
    fit_ridge_svd_cv,
)
from ..supply_demand.corpus import NaturalBundle
from ..supply_demand.evaluation import (
    _fast_binary_auroc,
    compute_temperature_calibrated_bits,
    evaluate_megascale_ddg,
    evaluate_proteingym_substitutions,
    evaluate_three_tier_bits,
    evaluate_unseen_fold_contacts,
)
from ..supply_demand.objectives import (
    PackedSequenceStore,
    collate_variable_length_sequences,
    encode_aa_sequence,
)
from .backbone import ArchitectureTransformer, count_architecture_parameters
from .spec import (
    AA_TO_ID,
    BOS_TOKEN_ID,
    FIXED_SPECIAL_TOKEN_ID,
    LN2,
    LOG2_20,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    VOCAB_AA,
    canonicalize_objective,
    default_mask_rate_for_objective,
    is_fixed_mask_objective,
    objective_display_name,
)

MLM_NUM_STRATA: int = 16
DEFAULT_MLM_FIXED_NUM_DRAWS: int = 16


def _u64_to_i64(val: int) -> int:
    val &= (1 << 64) - 1
    return val - (1 << 64) if val >= (1 << 63) else val


def _ushift_right_i64(z: torch.Tensor, k: int) -> torch.Tensor:
    return (z >> k) & ((1 << (64 - k)) - 1)


_SM_C0 = _u64_to_i64(0x9E3779B97F4A7C15)
_SM_C1 = _u64_to_i64(0xD1B54A32D192ED03)
_SM_C2 = _u64_to_i64(0x94D049BB133111EB)
_SM_M1 = _u64_to_i64(0xBF58476D1CE4E5B9)
_SM_M2 = _u64_to_i64(0x94D049BB133111EB)


def _splitmix64_priorities(
    global_indices: torch.Tensor,
    stratum: int,
    seq_len: int,
    seed: int,
) -> torch.Tensor:
    device = global_indices.device
    pos = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(0)
    idx = global_indices.to(dtype=torch.int64).unsqueeze(1)
    base_seed = _u64_to_i64(int(seed))
    s_term = _u64_to_i64(int(stratum) * 0x517CC1B727220A95)
    z = base_seed + idx * _SM_C0 + s_term + pos * _SM_C1 + _SM_C2
    z = (z ^ _ushift_right_i64(z, 30)) * _SM_M1
    z = (z ^ _ushift_right_i64(z, 27)) * _SM_M2
    return z ^ _ushift_right_i64(z, 31)


def compute_mlm_stratum_mask_counts(
    global_indices: torch.Tensor,
    stratum: int,
    seq_len: int,
) -> torch.Tensor:
    if not (0 <= stratum < MLM_NUM_STRATA):
        raise ValueError(f"stratum must be in [0, {MLM_NUM_STRATA - 1}], got {stratum}")
    idx_i64 = global_indices.to(dtype=torch.int64)
    offset_mod16 = torch.remainder(idx_i64 + 7 * int(stratum), MLM_NUM_STRATA)
    if seq_len == 256:
        return 16 * int(stratum) + offset_mod16 + 1
    u = (
        float(stratum) + (offset_mod16.to(dtype=torch.float64) + 0.5) / float(MLM_NUM_STRATA)
    ) / float(MLM_NUM_STRATA)
    n_mask = torch.floor(u * float(seq_len)).to(dtype=torch.int64) + 1
    return torch.clamp(n_mask, 1, int(seq_len))


def deterministic_mask_for_stratum(
    global_indices: torch.Tensor,
    stratum: int,
    seq_len: int,
    *,
    eval_seed: int = 20261129,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_mask = compute_mlm_stratum_mask_counts(global_indices, stratum=stratum, seq_len=seq_len)
    priorities = _splitmix64_priorities(global_indices, stratum=stratum, seq_len=seq_len, seed=eval_seed)
    order = torch.argsort(priorities, dim=-1, stable=True)
    pos_idx = torch.arange(seq_len, device=global_indices.device, dtype=torch.int64).unsqueeze(0)
    mask = torch.zeros((global_indices.shape[0], seq_len), dtype=torch.bool, device=global_indices.device)
    mask.scatter_(1, order, pos_idx < n_mask.unsqueeze(1))
    return mask, n_mask


def deterministic_fixed_rate_mask(
    global_indices: torch.Tensor,
    draw_idx: int,
    seq_len: int,
    mask_count: int,
    *,
    eval_seed: int = 20261141,
) -> torch.Tensor:
    if not (1 <= int(mask_count) <= int(seq_len)):
        raise ValueError(f"mask_count must be in [1, {seq_len}], got {mask_count}")
    priorities = _splitmix64_priorities(global_indices, stratum=draw_idx, seq_len=seq_len, seed=eval_seed)
    order = torch.argsort(priorities, dim=-1, stable=True)
    mask = torch.zeros((global_indices.shape[0], seq_len), dtype=torch.bool, device=global_indices.device)
    mask.scatter_(1, order[:, : int(mask_count)], True)
    return mask


def summarize_memorization_metrics(
    *,
    paradigm: str,
    n_sequences_total: int,
    n_sequences_evaluated: int,
    seq_len: int,
    mean_seq_xent_bits: float,
    seq_xent_std_bits: float,
    eval_mc_se_seq_bits: float,
    n_params_non_embedding: int,
    n_params_total: int | None = None,
    vocab_size: int = VOCAB_AA,
) -> dict[str, Any]:
    """Compute unified joint-bit memorization accounting from mean per-sequence NLL in bits."""
    canon_paradigm = canonicalize_objective(paradigm)
    mean_tok_xent_bits = float(mean_seq_xent_bits) / float(seq_len)
    total_model_xent_bits = float(n_sequences_total) * float(mean_seq_xent_bits)

    seq_null_bits = float(seq_len) * math.log2(float(vocab_size))
    h_null = float(n_sequences_total) * seq_null_bits if n_sequences_total > 0 else 0.0
    h_dataset = (
        h_null - math.lgamma(n_sequences_total + 1) / LN2
        if n_sequences_total > 0
        else 0.0
    )
    h_gibbs = (
        float(n_sequences_total) * (seq_null_bits - math.log2(float(n_sequences_total)))
        if n_sequences_total > 0
        else 0.0
    )

    memorized_bits = float(n_sequences_total) * (seq_null_bits - float(mean_seq_xent_bits))
    memorized_bits_se = float(n_sequences_total) * float(eval_mc_se_seq_bits)

    denom_total_params = (
        int(n_params_total)
        if n_params_total is not None and n_params_total > 0
        else int(n_params_non_embedding)
    )
    bpp_non_emb = float(memorized_bits) / float(n_params_non_embedding)
    bpp_total = float(memorized_bits) / float(denom_total_params)
    frac_data = (float(memorized_bits) / float(h_dataset)) if h_dataset > 0.0 else 0.0
    frac_gibbs = (float(memorized_bits) / float(h_gibbs)) if h_gibbs > 0.0 else 0.0
    frac_null = (float(memorized_bits) / float(h_null)) if h_null > 0.0 else 0.0

    return {
        "paradigm": canon_paradigm,
        "paradigm_display": objective_display_name(canon_paradigm),
        "vocab_size": int(vocab_size),
        "n_sequences_total": int(n_sequences_total),
        "eval_n_sequences": int(n_sequences_evaluated),
        "n_sequences_evaluated": int(n_sequences_evaluated),
        "seq_len": int(seq_len),
        "token_xent_bits": float(mean_tok_xent_bits),
        "mean_tok_xent_bits": float(mean_tok_xent_bits),
        "mean_seq_xent_bits": float(mean_seq_xent_bits),
        "seq_xent_std_bits": float(seq_xent_std_bits),
        "eval_mc_se_seq_bits": float(eval_mc_se_seq_bits),
        "memorized_bits_se": float(memorized_bits_se),
        "total_model_xent_bits": float(total_model_xent_bits),
        "H_null_ordered_bits": float(h_null),
        "H_data_bits": float(h_dataset),
        "H_gibbs_max_bits": float(h_gibbs),
        "memorized_bits": float(memorized_bits),
        "bits_per_non_emb_param": float(bpp_non_emb),
        "bits_per_total_param": float(bpp_total),
        "memorized_bits_per_param": float(bpp_non_emb),
        "fraction_of_H_data": float(frac_data),
        "fraction_of_H_gibbs": float(frac_gibbs),
        "fraction_of_H_null": float(frac_null),
        "mlm_quadrature_16pt_bits_per_tok": None,
        "mlm_loo_pseudo_tok_xent_bits": None,
        "mlm_loo_pseudo_memorized_bits": None,
    }


def _autocast_ctx(device: torch.device, precision: str) -> Any:
    if precision == "bf16" and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _unwrap_arch_model(model: torch.nn.Module) -> ArchitectureTransformer:
    cur: Any = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        cur = getattr(cur, "module", getattr(cur, "_orig_mod", cur))
    if not isinstance(cur, ArchitectureTransformer):
        raise TypeError(f"Expected ArchitectureTransformer, got {type(cur).__name__}")
    return cur


def _fixed_array_to_packed_store(arr: np.ndarray) -> PackedSequenceStore:
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D sequence array, got shape={arr.shape}")
    u8 = np.ascontiguousarray(arr, dtype=np.uint8)
    n_seq, seq_len = u8.shape
    lengths = np.full(n_seq, seq_len, dtype=np.int32)
    offsets = np.arange(0, (n_seq + 1) * seq_len, seq_len, dtype=np.int64)
    return PackedSequenceStore(tokens_flat=u8.reshape(-1), offsets=offsets, lengths=lengths)


def _prime_attnres_eval_stats_ddp(arch_model: ArchitectureTransformer, max_batches: int = 16) -> None:
    arch_model.reset_attnres_eval_stats(max_batches=max_batches)
    if arch_model._attnres_eval_accum is not None:
        arch_model._attnres_eval_accum._ddp_rem_batches = int(max_batches)  # type: ignore[attr-defined]


def _sync_attnres_eval_stats(
    arch_model: ArchitectureTransformer,
    *,
    device: torch.device | None = None,
    is_distributed: bool = False,
) -> None:
    accum = arch_model._attnres_eval_accum
    if accum is None:
        return
    if hasattr(accum, "_ddp_rem_batches"):
        delattr(accum, "_ddp_rem_batches")
    if not is_distributed:
        return
    n_sites = int(accum.n_sites)
    if n_sites <= 0:
        return

    c_dev = torch.device("cpu")
    if dist.is_available() and dist.is_initialized() and dist.get_backend() == "nccl":
        c_dev = (
            device
            if (device is not None and device.type == "cuda")
            else torch.device(f"cuda:{torch.cuda.current_device()}")
        )

    local_widths = [int(a.numel()) if a is not None else 0 for a in accum._alpha_sums]
    w_t = torch.tensor(local_widths, dtype=torch.int64, device=c_dev)
    dist.all_reduce(w_t, op=dist.ReduceOp.MAX)
    global_widths = [int(x) for x in w_t.cpu().tolist()]
    if max(global_widths, default=0) <= 0:
        return

    local_recorded_batches = sum(
        1 for c in [accum._token_counts[0]] if c > 0.0
    )  # overridden below via explicit sum
    del local_recorded_batches
    flat_parts: list[np.ndarray] = [
        np.asarray(accum._token_counts, dtype=np.float64),
        np.asarray(accum._entropy_sums, dtype=np.float64),
    ]
    for s_i, w_i in enumerate(global_widths):
        if w_i <= 0:
            continue
        a_t = accum._alpha_sums[s_i]
        if a_t is None:
            flat_parts.append(np.zeros(w_i, dtype=np.float64))
        else:
            flat_parts.append(a_t.detach().to(device="cpu", dtype=torch.float64).numpy())

    red = all_reduce_sum_f64(
        np.concatenate(flat_parts, axis=0),
        device=device,
        is_distributed=True,
    )
    off = 0
    accum._token_counts = [float(x) for x in red[off : off + n_sites]]
    off += n_sites
    accum._entropy_sums = [float(x) for x in red[off : off + n_sites]]
    off += n_sites
    for s_i, w_i in enumerate(global_widths):
        if w_i <= 0 or accum._token_counts[s_i] <= 0.0:
            accum._alpha_sums[s_i] = None
        else:
            accum._alpha_sums[s_i] = torch.from_numpy(red[off : off + w_i].copy())
        off += max(0, w_i)
    if any(c > 0.0 for c in accum._token_counts):
        accum.batches_recorded = int(accum.max_batches)


# --------------------------------------------------------------------------- #
# 1. Pure-Random Pool Exact Capacity Evaluation (P_core AND P_total!)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_pure_random_capacity(
    model: torch.nn.Module,
    sequences: np.ndarray,
    *,
    objective: str,
    batch_size: int = 128,
    precision: str = "bf16",
    mask_rate: float | None = None,
    max_eval_sequences_mlm: int = 16_384,
    eval_seed: int = 20261129,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate exact memorization capacity on pure-random 20-AA sequences.

    Reports both ``c_eff_core`` (``bits / P_core``), ``c_eff_active_core`` (``bits / P_active``),
    and ``c_eff_total`` (``bits / P_total``), plus ``bits_per_grand_total_param``.
    """
    t0 = time.perf_counter()
    ctx = resolve_eval_dist_context(rank, world_size)
    arch_model = _unwrap_arch_model(model)
    param_counts = count_architecture_parameters(arch_model)
    canon_obj = canonicalize_objective(objective)

    was_training = model.training
    model.eval()
    device = next(arch_model.parameters()).device
    autocast_ctx = _autocast_ctx(device, precision)

    n_total, seq_len = int(sequences.shape[0]), int(sequences.shape[1])
    bos_id = BOS_TOKEN_ID if arch_model.input_vocab_size > BOS_TOKEN_ID else FIXED_SPECIAL_TOKEN_ID
    mask_id = (
        MASK_TOKEN_ID
        if arch_model.input_vocab_size > MASK_TOKEN_ID
        else FIXED_SPECIAL_TOKEN_ID
    )
    accum = arch_model._attnres_eval_accum

    def _gate_attnres_for_batch(canonical_b_idx: int, fwd_per_batch: int) -> None:
        if accum is None:
            return
        prior_fwds = int(canonical_b_idx) * int(fwd_per_batch)
        if prior_fwds < 16:
            allow = min(int(fwd_per_batch), 16 - prior_fwds)
            accum.frozen = False
            accum.max_batches = 16
            accum.batches_recorded = 16 - allow
        else:
            accum.frozen = True

    try:
        _prime_attnres_eval_stats_ddp(arch_model, max_batches=16)
        local_n_eval = 0
        sum_seq_bits = 0.0
        sum_seq_bits_sq = 0.0
        tok_correct = 0
        tok_count = 0

        if canon_obj == "ar":
            n_eval = n_total
            all_batches = build_canonical_batches(n_eval, batch_size)
            my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
            for cb in my_batches:
                _gate_attnres_for_batch(cb.batch_idx, 1)
                start = int(cb.start)
                end = start + int(cb.indices.size)
                tgt = torch.from_numpy(sequences[start:end]).to(device=device, dtype=torch.long)
                bsz = tgt.shape[0]
                bos_col = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
                inp = torch.cat((bos_col, tgt[:, :-1]), dim=1)
                valid = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
                with autocast_ctx:
                    logits = model(inp, valid, right_padded=True)
                nll_bits = (
                    F.cross_entropy(logits.float().transpose(1, 2), tgt, reduction="none").to(
                        torch.float64
                    )
                    / LN2
                )
                b_seq_bits = nll_bits.sum(dim=-1).cpu().numpy()
                local_n_eval += int(b_seq_bits.size)
                sum_seq_bits += float(b_seq_bits.sum())
                sum_seq_bits_sq += float(np.square(b_seq_bits).sum())
                tok_correct += int((logits.argmax(dim=-1) == tgt).sum().item())
                tok_count += int(tgt.numel())

            red = all_reduce_sum_f64(
                [float(local_n_eval), sum_seq_bits, sum_seq_bits_sq, float(tok_correct), float(tok_count)],
                device=device,
                is_distributed=ctx.is_distributed,
            )
            eff_n = max(1, int(round(float(red[0]))))
            mean_seq_bits = float(red[1] / float(eff_n))
            std_seq_bits = math.sqrt(max(0.0, float(red[2] / float(eff_n)) - mean_seq_bits * mean_seq_bits))
            tok_correct = int(round(float(red[3])))
            tok_count = int(round(float(red[4])))
            mc_se_bits = 0.0

        elif is_fixed_mask_objective(canon_obj):
            n_eval = min(n_total, int(max_eval_sequences_mlm))
            eff_rate = (
                float(mask_rate)
                if mask_rate is not None
                else default_mask_rate_for_objective(canon_obj)
            )
            k_mask = max(1, min(seq_len, int(round(eff_rate * float(seq_len)))))
            n_draws = DEFAULT_MLM_FIXED_NUM_DRAWS
            all_batches = build_canonical_batches(n_eval, batch_size)
            my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)

            for cb in my_batches:
                _gate_attnres_for_batch(cb.batch_idx, n_draws)
                start = int(cb.start)
                end = start + int(cb.indices.size)
                tgt = torch.from_numpy(sequences[start:end]).to(device=device, dtype=torch.long)
                g_idx = torch.arange(start, end, device=device, dtype=torch.int64)
                valid = torch.ones_like(tgt, dtype=torch.bool)
                batch_sum = torch.zeros(end - start, dtype=torch.float64, device=device)
                for draw_i in range(n_draws):
                    m_bool = deterministic_fixed_rate_mask(
                        g_idx, draw_i, seq_len, k_mask, eval_seed=eval_seed
                    )
                    inp = torch.where(m_bool, mask_id, tgt)
                    with autocast_ctx:
                        logits = model(inp, valid, right_padded=True)
                    ce = (
                        F.cross_entropy(logits.float().transpose(1, 2), tgt, reduction="none").to(
                            torch.float64
                        )
                        / LN2
                    )
                    masked_ce = torch.where(m_bool, ce, torch.zeros_like(ce))
                    batch_sum += masked_ce.sum(dim=-1) * (float(seq_len) / float(k_mask))
                    preds = logits.argmax(dim=-1)
                    tok_correct += int(((preds == tgt) & m_bool).sum().item())
                    tok_count += int(m_bool.sum().item())
                b_seq_bits = (batch_sum / float(n_draws)).cpu().numpy()
                local_n_eval += int(b_seq_bits.size)
                sum_seq_bits += float(b_seq_bits.sum())
                sum_seq_bits_sq += float(np.square(b_seq_bits).sum())

            red = all_reduce_sum_f64(
                [float(local_n_eval), sum_seq_bits, sum_seq_bits_sq, float(tok_correct), float(tok_count)],
                device=device,
                is_distributed=ctx.is_distributed,
            )
            eff_n = max(1, int(round(float(red[0]))))
            mean_seq_bits = float(red[1] / float(eff_n))
            std_seq_bits = math.sqrt(max(0.0, float(red[2] / float(eff_n)) - mean_seq_bits * mean_seq_bits))
            tok_correct = int(round(float(red[3])))
            tok_count = int(round(float(red[4])))
            mc_se_bits = float(std_seq_bits / math.sqrt(max(1, n_eval)))

        else:
            # 16-stratum exact order-averaged MDM NELBO
            n_eval = min(n_total, int(max_eval_sequences_mlm))
            n_strata = MLM_NUM_STRATA
            all_batches = build_canonical_batches(n_eval, batch_size)
            my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)

            for cb in my_batches:
                _gate_attnres_for_batch(cb.batch_idx, n_strata)
                start = int(cb.start)
                end = start + int(cb.indices.size)
                tgt = torch.from_numpy(sequences[start:end]).to(device=device, dtype=torch.long)
                g_idx = torch.arange(start, end, device=device, dtype=torch.int64)
                valid = torch.ones_like(tgt, dtype=torch.bool)
                batch_sum = torch.zeros(end - start, dtype=torch.float64, device=device)
                for s_idx in range(n_strata):
                    m_bool, n_mask = deterministic_mask_for_stratum(
                        g_idx, s_idx, seq_len, eval_seed=eval_seed
                    )
                    inp = torch.where(m_bool, mask_id, tgt)
                    with autocast_ctx:
                        logits = model(inp, valid, right_padded=True)
                    ce = (
                        F.cross_entropy(logits.float().transpose(1, 2), tgt, reduction="none").to(
                            torch.float64
                        )
                        / LN2
                    )
                    masked_ce = torch.where(m_bool, ce, torch.zeros_like(ce))
                    batch_sum += masked_ce.sum(dim=-1) * (
                        float(seq_len) / n_mask.to(dtype=torch.float64)
                    )
                    preds = logits.argmax(dim=-1)
                    tok_correct += int(((preds == tgt) & m_bool).sum().item())
                    tok_count += int(m_bool.sum().item())
                b_seq_bits = (batch_sum / float(n_strata)).cpu().numpy()
                local_n_eval += int(b_seq_bits.size)
                sum_seq_bits += float(b_seq_bits.sum())
                sum_seq_bits_sq += float(np.square(b_seq_bits).sum())

            red = all_reduce_sum_f64(
                [float(local_n_eval), sum_seq_bits, sum_seq_bits_sq, float(tok_correct), float(tok_count)],
                device=device,
                is_distributed=ctx.is_distributed,
            )
            eff_n = max(1, int(round(float(red[0]))))
            mean_seq_bits = float(red[1] / float(eff_n))
            std_seq_bits = math.sqrt(max(0.0, float(red[2] / float(eff_n)) - mean_seq_bits * mean_seq_bits))
            tok_correct = int(round(float(red[3])))
            tok_count = int(round(float(red[4])))
            mc_se_bits = float(std_seq_bits / math.sqrt(max(1, n_eval)))
    finally:
        _sync_attnres_eval_stats(arch_model, device=device, is_distributed=ctx.is_distributed)
        arch_model.freeze_attnres_eval_stats()
        if was_training:
            model.train()

    base_summary = summarize_memorization_metrics(
        paradigm=canon_obj,
        n_sequences_total=n_total,
        n_sequences_evaluated=n_eval,
        seq_len=seq_len,
        mean_seq_xent_bits=mean_seq_bits,
        seq_xent_std_bits=std_seq_bits,
        eval_mc_se_seq_bits=mc_se_bits,
        n_params_non_embedding=param_counts["n_params_core"],
        n_params_total=param_counts["n_params_non_embedding_total"],
        vocab_size=VOCAB_AA,
    )
    mem_bits = float(base_summary["memorized_bits"])
    p_core = max(1, param_counts["n_params_core"])
    p_active = max(1, param_counts["n_params_active_core"])
    p_non_emb_total = max(1, param_counts["n_params_non_embedding_total"])
    p_grand_total = max(1, param_counts["n_params_total"])

    base_summary.update(
        {
            "token_accuracy": float(tok_correct / max(1, tok_count)),
            "P_core": int(param_counts["n_params_core"]),
            "P_active_core": int(param_counts["n_params_active_core"]),
            "P_sparse_moe": int(param_counts["n_params_sparse_moe"]),
            "P_total": int(param_counts["n_params_non_embedding_total"]),
            "P_grand_total": int(param_counts["n_params_total"]),
            "c_eff_core": float(mem_bits / float(p_core)),
            "c_eff_active_core": float(mem_bits / float(p_active)),
            "c_eff_total": float(mem_bits / float(p_non_emb_total)),
            "c_eff_grand_total": float(mem_bits / float(p_grand_total)),
            "eval_wall_sec": float(time.perf_counter() - t0),
        }
    )
    return base_summary


# --------------------------------------------------------------------------- #
# 2. Layerwise Hidden-State Tap Extraction for ArchitectureTransformer
# --------------------------------------------------------------------------- #


@torch.no_grad()
def extract_architecture_layer_taps(
    model: torch.nn.Module,
    sequences: Sequence[str | np.ndarray] | np.ndarray,
    *,
    objective: str,
    batch_size: int = 64,
    precision: str = "bf16",
    rank: int | None = None,
    world_size: int | None = None,
) -> tuple[list[str], list[list[np.ndarray]]]:
    """Extract per-sequence hidden states `[(L_i, d), ...]` across all taps of ArchitectureTransformer.

    - For ``ar``: prepends ``<BOS>`` and slices positions ``1 .. L_i`` so ``h^(l)_t`` represents
      position ``t`` after observing ``<BOS>, s_0, ..., s_t`` (strictly causal, zero ``<PAD>`` leak).
    - For ``mlm_*`` / ``oa_uniform`` / ``mdm_cosine``: passes unmasked sequence with strict
      key-padding mask blocking all ``<PAD>`` positions.
    """
    ctx = resolve_eval_dist_context(rank, world_size)
    arch_model = _unwrap_arch_model(model)
    canon_obj = canonicalize_objective(objective)
    was_training = model.training
    model.eval()
    device = next(arch_model.parameters()).device
    autocast_ctx = _autocast_ctx(device, precision)

    if isinstance(sequences, np.ndarray) and sequences.ndim == 2:
        seq_list: list[np.ndarray] = [sequences[i] for i in range(sequences.shape[0])]
    else:
        seq_list = [
            encode_aa_sequence(s) if isinstance(s, str) else np.asarray(s, dtype=np.uint8)
            for s in sequences
        ]

    n_seq = len(seq_list)
    if n_seq == 0:
        raise ValueError("Cannot extract hidden states from empty sequence list")

    bos_id = BOS_TOKEN_ID if arch_model.input_vocab_size > BOS_TOKEN_ID else FIXED_SPECIAL_TOKEN_ID
    pad_id = PAD_TOKEN_ID if arch_model.input_vocab_size > PAD_TOKEN_ID else FIXED_SPECIAL_TOKEN_ID

    all_batches = build_canonical_batches(n_seq, batch_size)
    my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
    layer_names: list[str] = []
    local_pairs: list[tuple[int, list[np.ndarray]]] = []

    try:
        for cb in my_batches:
            start = int(cb.start)
            chunk = [seq_list[int(idx_i)] for idx_i in cb.indices]
            lens = [int(len(a)) for a in chunk]
            max_l = max(lens)

            if canon_obj == "ar":
                inp_len = max_l + 1
                buf = np.full((len(chunk), inp_len), pad_id, dtype=np.int64)
                valid_np = np.zeros((len(chunk), inp_len), dtype=np.bool_)
                for r_i, arr in enumerate(chunk):
                    buf[r_i, 0] = bos_id
                    buf[r_i, 1 : 1 + len(arr)] = arr
                    valid_np[r_i, : 1 + len(arr)] = True
                inp_t = torch.from_numpy(buf).to(device=device, dtype=torch.long)
                valid_t = torch.from_numpy(valid_np).to(device=device, dtype=torch.bool)
                with autocast_ctx:
                    _, taps = arch_model.forward_with_layer_taps(
                        inp_t, valid_t, right_padded=True, record_taps=True
                    )
                if not layer_names:
                    layer_names = [name for name, _ in taps]
                for r_i, l_i in enumerate(lens):
                    local_pairs.append(
                        (
                            int(start + r_i),
                            [
                                t_tensor[r_i, 1 : 1 + l_i].detach().float().cpu().numpy()
                                for _, t_tensor in taps
                            ],
                        )
                    )
            else:
                tokens_t, lengths_t = collate_variable_length_sequences(
                    chunk, device=device, pad_to_multiple=8
                )
                if arch_model.input_vocab_size <= PAD_TOKEN_ID:
                    tokens_t = torch.where(tokens_t == PAD_TOKEN_ID, pad_id, tokens_t)
                pos = torch.arange(tokens_t.shape[1], device=device, dtype=torch.long).unsqueeze(0)
                valid_t = pos < lengths_t.unsqueeze(1)
                with autocast_ctx:
                    _, taps = arch_model.forward_with_layer_taps(
                        tokens_t, valid_t, right_padded=True, record_taps=True
                    )
                if not layer_names:
                    layer_names = [name for name, _ in taps]
                for r_i, l_i in enumerate(lens):
                    local_pairs.append(
                        (
                            int(start + r_i),
                            [
                                t_tensor[r_i, :l_i].detach().float().cpu().numpy()
                                for _, t_tensor in taps
                            ],
                        )
                    )
    finally:
        if was_training:
            model.train()

    layer_names = broadcast_object_from_rank0(layer_names, is_distributed=ctx.is_distributed)
    merged = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
    out_by_seq = [taps_row for _seq_i, taps_row in merged]
    return layer_names, out_by_seq


# --------------------------------------------------------------------------- #
# 3. Synthetic Ground-Truth Pool Adapter & Analytical Probes
# --------------------------------------------------------------------------- #


@dataclass
class SyntheticPoolSlice:
    """Normalized in-memory/mmap view of a synthetic_gt_100m slice + ground-truth eval targets."""

    pool_dir: Path
    d_tokens: int
    m_families: int
    train_sequences: np.ndarray               # (N_train, L) uint8
    train_eval_sequences: np.ndarray          # (N_tr_eval, L) uint8
    unseen_homolog_sequences: np.ndarray      # (N_uh, L) uint8
    unseen_family_sequences: np.ndarray       # (N_uf, L) uint8
    unseen_family_ids: np.ndarray             # (N_uf,) int64
    eval_bundle: dict[str, Any]
    manifest: dict[str, Any]
    eval_suite: Any = None


def resolve_synthetic_pool_dir(pool_dir: Path | str | None = None) -> Path:
    """Resolve frozen synthetic_gt_100m directory via explicit path, env override, or synthetic_pool."""
    candidates: list[Path] = []
    if pool_dir is not None:
        p = Path(pool_dir)
        candidates.append(p / "synthetic_gt_100m" if (p / "synthetic_gt_100m").exists() else p)
    env_root = os.environ.get("PLM_FROZEN_POOLS_ROOT")
    if env_root:
        er = Path(env_root)
        candidates.append(er / "synthetic_gt_100m" if (er / "synthetic_gt_100m").exists() else er)
    try:
        from src.infosd.synthetic_pool import resolve_frozen_pools_root  # type: ignore[import-not-found]

        sp_root = Path(resolve_frozen_pools_root())
        candidates.append(sp_root / "synthetic_gt_100m" if (sp_root / "synthetic_gt_100m").exists() else sp_root)
    except Exception:
        pass
    candidates.append(
        Path("/Data/lzp/plm-capability-boundaries/output/canonical/s1_0_frozen_pools/synthetic_gt_100m")
    )
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def _pick_first_key(mapping: Mapping[str, Any], candidates: Sequence[str]) -> Any:
    for k in candidates:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def _coerce_ddg_panel_obj(panel: Any) -> dict[str, Any] | None:
    """Normalize a SyntheticEvalSuite.get_ddg_panel() return object or dict into our ddG dict."""
    if panel is None:
        return None
    if isinstance(panel, Mapping):
        return {
            "wt_sequences": _pick_first_key(panel, ("wt_sequences", "wildtypes", "seqs", "wt_seqs")),
            "mut_pos": _pick_first_key(panel, ("mut_positions", "mut_pos", "positions", "pos")),
            "wt_aa": _pick_first_key(panel, ("wt_aa", "wt_tokens")),
            "mut_aa": _pick_first_key(panel, ("mut_aa", "mut_tokens")),
            "ddg": _pick_first_key(panel, ("ddg_true", "ddg", "delta_delta_g", "values", "targets")),
            "wt_idx": _pick_first_key(panel, ("wt_idx", "wt_indices", "seq_idx")),
        }
    return {
        "wt_sequences": getattr(panel, "wt_sequences", None),
        "mut_pos": getattr(panel, "mut_positions", getattr(panel, "mut_pos", None)),
        "wt_aa": getattr(panel, "wt_aa", None),
        "mut_aa": getattr(panel, "mut_aa", None),
        "ddg": getattr(panel, "ddg_true", getattr(panel, "ddg", None)),
        "wt_idx": getattr(panel, "wt_idx", None),
    }


def load_synthetic_pool_slice(
    pool_dir: Path | str | None = None,
    *,
    d_tokens: int = 25_000_000,
    m_families: int = 4096,
) -> SyntheticPoolSlice:
    """Load a deterministic `(D_tokens, M_families)` slice from `synthetic_gt_100m`.

    Integrates directly with `src.infosd.synthetic_pool` (`SyntheticPoolStore` &
    `SyntheticEvalSuite`) when present, and falls back seamlessly to direct on-disk loading of
    `manifest.json`, `.npy`/`.npz` splits, and `eval_bundle.npz`.
    """
    root = resolve_synthetic_pool_dir(pool_dir)
    if not root.exists():
        raise FileNotFoundError(f"Synthetic pool directory does not exist: {root}")

    manifest_path = root / "manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )

    eval_bundle: dict[str, Any] = {}
    eval_npz_path = root / "eval_bundle.npz"
    if eval_npz_path.is_file():
        with np.load(eval_npz_path, allow_pickle=False) as zf:
            for k in zf.files:
                eval_bundle[k] = zf[k]

    # 1) Official SyntheticPoolStore + SyntheticEvalSuite integration (#418 contract)
    try:
        from src.infosd.synthetic_pool import (  # type: ignore[import-not-found]
            SyntheticEvalSuite,
            SyntheticPoolStore,
        )

        try:
            store = SyntheticPoolStore(root)
        except TypeError:
            store = SyntheticPoolStore(pool_dir=root)
        train_view = store.get_slice(
            D_tokens=int(d_tokens),
            M_families=int(m_families),
            tracks=("s",),
        )
        holdouts = store.get_all_holdouts(M_families=int(m_families), max_sequences=2048)

        try:
            suite = SyntheticEvalSuite(root)
        except TypeError:
            suite = SyntheticEvalSuite(pool_dir=root)
        seen_panel = _coerce_ddg_panel_obj(suite.get_ddg_panel("seen_family"))
        unseen_panel = _coerce_ddg_panel_obj(suite.get_ddg_panel("unseen_family"))
        if seen_panel is not None:
            eval_bundle["ddg_seen_family"] = seen_panel
        if unseen_panel is not None:
            eval_bundle["ddg_unseen_family"] = unseen_panel

        return SyntheticPoolSlice(
            pool_dir=root,
            d_tokens=int(d_tokens),
            m_families=int(m_families),
            train_sequences=np.ascontiguousarray(train_view.sequences, dtype=np.uint8),
            train_eval_sequences=np.ascontiguousarray(holdouts["train_eval"].sequences, dtype=np.uint8),
            unseen_homolog_sequences=np.ascontiguousarray(
                holdouts["unseen_seq_seen_family"].sequences, dtype=np.uint8
            ),
            unseen_family_sequences=np.ascontiguousarray(
                holdouts["unseen_family"].sequences, dtype=np.uint8
            ),
            unseen_family_ids=np.asarray(holdouts["unseen_family"].family_ids, dtype=np.int64),
            eval_bundle=eval_bundle,
            manifest=manifest,
            eval_suite=suite,
        )
    except (ImportError, FileNotFoundError, KeyError, AttributeError):
        pass

    # 3) Direct on-disk reader for frozen numpy/npz files in `root`
    arrays: dict[str, np.ndarray] = dict(eval_bundle)
    for npy_path in sorted(root.glob("*.npy")):
        arrays[npy_path.stem] = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    for npz_path in sorted(root.glob("*.npz")):
        if npz_path.name == "eval_bundle.npz":
            continue
        with np.load(npz_path, allow_pickle=False) as zf:
            for k in zf.files:
                arrays[f"{npz_path.stem}.{k}"] = zf[k]
                arrays.setdefault(k, zf[k])
    splits_dir = root / "splits"
    if splits_dir.is_dir():
        for npy_path in sorted(splits_dir.glob("*.npy")):
            arrays[npy_path.stem] = np.load(npy_path, mmap_mode="r", allow_pickle=False)
        for npz_path in sorted(splits_dir.glob("*.npz")):
            with np.load(npz_path, allow_pickle=False) as zf:
                for k in zf.files:
                    arrays[f"{npz_path.stem}.{k}"] = zf[k]
                    arrays.setdefault(k, zf[k])

    raw_train = _pick_first_key(
        arrays, ("train_S", "train_sequences", "S_train", "sequences", "S", "train.S", "train.sequences")
    )
    if raw_train is None:
        raise KeyError(
            f"Could not find training sequence array in {root} (found keys: {sorted(arrays.keys())[:20]})"
        )
    raw_train_fids = _pick_first_key(
        arrays, ("train_family_id", "train_family_ids", "family_id", "family_ids", "train.family_id")
    )

    seq_len = int(raw_train.shape[1])
    target_n_seq = max(1, int(round(float(d_tokens) / float(seq_len))))

    # Balanced deterministic prefix slice across family_id < m_families
    if raw_train_fids is not None:
        fids = np.asarray(raw_train_fids, dtype=np.int64)
        mask_m = fids < int(m_families)
        filtered_idx = np.flatnonzero(mask_m)
        if filtered_idx.size > target_n_seq:
            # Deterministic balanced interleaved selection across families 0..M-1
            fam_buckets: dict[int, list[int]] = {}
            for idx_val in filtered_idx.tolist():
                fam_buckets.setdefault(int(fids[idx_val]), []).append(idx_val)
            selected: list[int] = []
            round_idx = 0
            sorted_fams = sorted(fam_buckets.keys())
            while len(selected) < target_n_seq:
                added = False
                for fam in sorted_fams:
                    b_list = fam_buckets[fam]
                    if round_idx < len(b_list):
                        selected.append(b_list[round_idx])
                        added = True
                        if len(selected) >= target_n_seq:
                            break
                if not added:
                    break
                round_idx += 1
            chosen_idx = np.asarray(selected, dtype=np.int64)
        else:
            chosen_idx = filtered_idx
        train_sequences = np.ascontiguousarray(raw_train[chosen_idx], dtype=np.uint8)
    else:
        train_sequences = np.ascontiguousarray(raw_train[:target_n_seq], dtype=np.uint8)

    # Holdout splits: train_eval, unseen_seq_seen_family, unseen_family
    raw_tr_eval = _pick_first_key(
        arrays, ("train_eval_S", "train_eval", "train_eval_sequences", "train_eval.S")
    )
    raw_tr_eval_fids = _pick_first_key(
        arrays, ("train_eval_family_id", "train_eval_family_ids", "train_eval.family_id")
    )
    if raw_tr_eval is not None:
        if raw_tr_eval_fids is not None:
            m_tr = np.asarray(raw_tr_eval_fids, dtype=np.int64) < int(m_families)
            train_eval_sequences = np.ascontiguousarray(raw_tr_eval[m_tr], dtype=np.uint8)
        else:
            train_eval_sequences = np.ascontiguousarray(raw_tr_eval, dtype=np.uint8)
        if len(train_eval_sequences) == 0:
            train_eval_sequences = train_sequences[: min(len(train_sequences), 2048)]
    else:
        step = max(1, len(train_sequences) // 2048)
        train_eval_sequences = np.ascontiguousarray(train_sequences[::step][:2048], dtype=np.uint8)

    raw_uh = _pick_first_key(
        arrays,
        (
            "unseen_seq_seen_family_S",
            "unseen_seq_seen_family",
            "unseen_homolog_S",
            "unseen_homolog",
            "unseen_seq_seen_family.S",
        ),
    )
    raw_uh_fids = _pick_first_key(
        arrays,
        (
            "unseen_seq_seen_family_family_id",
            "unseen_seq_seen_family_family_ids",
            "unseen_homolog_family_id",
            "unseen_seq_seen_family.family_id",
        ),
    )
    if raw_uh is None:
        raise KeyError(f"Missing unseen_seq_seen_family split in {root}")
    if raw_uh_fids is not None:
        m_uh = np.asarray(raw_uh_fids, dtype=np.int64) < int(m_families)
        unseen_homolog_sequences = np.ascontiguousarray(raw_uh[m_uh], dtype=np.uint8)
    else:
        unseen_homolog_sequences = np.ascontiguousarray(raw_uh[: int(m_families)], dtype=np.uint8)

    raw_uf = _pick_first_key(
        arrays,
        (
            "unseen_family_S",
            "unseen_family",
            "unseen_fold_S",
            "unseen_fold",
            "unseen_family.S",
        ),
    )
    if raw_uf is None:
        raise KeyError(f"Missing unseen_family split in {root}")
    unseen_family_sequences = np.ascontiguousarray(raw_uf, dtype=np.uint8)

    uf_fids = _pick_first_key(
        arrays,
        (
            "unseen_family_family_id",
            "unseen_family_family_ids",
            "unseen_family_ids",
            "unseen_family.family_id",
        ),
    )
    if uf_fids is None:
        uf_fids = np.arange(len(unseen_family_sequences), dtype=np.int64) % 64

    return SyntheticPoolSlice(
        pool_dir=root,
        d_tokens=int(d_tokens),
        m_families=int(m_families),
        train_sequences=train_sequences,
        train_eval_sequences=train_eval_sequences,
        unseen_homolog_sequences=unseen_homolog_sequences,
        unseen_family_sequences=unseen_family_sequences,
        unseen_family_ids=np.asarray(uf_fids, dtype=np.int64),
        eval_bundle=arrays,
        manifest=manifest,
    )


def build_mini_synthetic_fixture(
    out_dir: Path | str,
    *,
    n_families: int = 64,
    seqs_per_family: int = 8,
    seq_len: int = 64,
    seed: int = 20261129,
) -> Path:
    """Create a compact deterministic synthetic ground-truth fixture on disk for fast unit tests."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(int(seed)))

    n_train = int(n_families) * int(seqs_per_family)
    train_s = rng.integers(0, VOCAB_AA, size=(n_train, seq_len), dtype=np.uint8)
    train_fid = np.repeat(np.arange(n_families, dtype=np.int32), seqs_per_family)

    # Inject deterministic local 3-mer rule + 3-hop chord rule (i0=4 -> i1=30 -> i2=56 -> i3=60)
    # so unit tests verify multi-hop, burial, contacts, and ddG probes end-to-end!
    def _apply_rules(seqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = seqs.copy()
        n = s.shape[0]
        mh = np.zeros((n, seq_len, 3), dtype=np.int64)
        if seq_len >= 32:
            i0, i1, i2, i3 = 2, min(seq_len - 3, 28), min(seq_len - 2, 54), seq_len - 1
            u1 = (s[:, i0].astype(np.int64) + s[:, i1].astype(np.int64)) % 2
            u2 = (u1 + (s[:, i2].astype(np.int64) % 2)) % 2
            u3 = (u2 + (s[:, 0].astype(np.int64) % 2)) % 2
            s[:, i3] = np.where(u3 == 1, s[:, i3] % 10, 10 + (s[:, i3] % 10)).astype(np.uint8)
            mh[:, :, 0] = u1[:, None]
            mh[:, :, 1] = u2[:, None]
            mh[:, :, 2] = u3[:, None]
        return s, mh

    train_s, _ = _apply_rules(train_s)
    uh_s, _ = _apply_rules(rng.integers(0, VOCAB_AA, size=(n_families, seq_len), dtype=np.uint8))
    uh_fid = np.arange(n_families, dtype=np.int32)

    n_uf = 32
    uf_s, uf_mh = _apply_rules(rng.integers(0, VOCAB_AA, size=(n_uf, seq_len), dtype=np.uint8))
    uf_fid = np.arange(n_families, n_families + n_uf, dtype=np.int32)

    # Burial in [0, 1] correlated with hydrophobic token parity + smooth profile
    pos_grid = np.linspace(0.0, math.pi, seq_len, dtype=np.float32)[None, :]
    burial_uf = (
        0.5 * np.sin(pos_grid) + 0.5 * ((uf_s < 10).astype(np.float32))
    ).clip(0.0, 1.0)

    # Long-range contact map (N_uf, L, L) uint8 with |i-j| >= 24
    contacts_uf = np.zeros((n_uf, seq_len, seq_len), dtype=np.uint8)
    for i in range(0, max(0, seq_len - 26), 4):
        j = i + 25
        contacts_uf[:, i, j] = ((uf_s[:, i] + uf_s[:, j]) % 3 == 0).astype(np.uint8)
        contacts_uf[:, j, i] = contacts_uf[:, i, j]

    # Single-mutant ddG tables (seen & unseen): 8 WTs x 16 mutations
    def _make_ddg(wt_pool: np.ndarray) -> dict[str, np.ndarray]:
        n_wt = min(8, len(wt_pool))
        wts = wt_pool[:n_wt].copy()
        n_mut = 16
        wt_idx = np.repeat(np.arange(n_wt, dtype=np.int32), n_mut)
        mut_pos = rng.integers(0, seq_len, size=n_wt * n_mut, dtype=np.int32)
        wt_aa = wts[wt_idx, mut_pos].astype(np.uint8)
        mut_aa = ((wt_aa.astype(np.int32) + rng.integers(1, VOCAB_AA, size=n_wt * n_mut)) % VOCAB_AA).astype(
            np.uint8
        )
        ddg_val = ((mut_aa.astype(np.float32) - wt_aa.astype(np.float32)) * 0.15).astype(np.float32)
        return {
            "wt_sequences": wts,
            "wt_idx": wt_idx,
            "mut_pos": mut_pos,
            "wt_aa": wt_aa,
            "mut_aa": mut_aa,
            "ddg": ddg_val,
        }

    ddg_seen = _make_ddg(uh_s)
    ddg_unseen = _make_ddg(uf_s)

    np.save(root / "train_sequences.npy", train_s)
    np.save(root / "train_family_id.npy", train_fid)
    extra_mh_npz: dict[str, np.ndarray] = {}
    if seq_len >= 32:
        i0_c, i1_c, i2_c, i3_c = 2, min(seq_len - 3, 28), min(seq_len - 2, 54), seq_len - 1
        extra_mh_npz["multihop_chords"] = np.array([[i0_c, i1_c, i2_c, i3_c]], dtype=np.int32)
        extra_mh_npz["hop3_chord_unseen_family"] = uf_mh[:, i3_c : i3_c + 1, 2].astype(np.uint8)
    np.savez_compressed(
        root / "eval_bundle.npz",
        train_eval_sequences=train_s[: min(32, len(train_s))],
        train_eval_family_id=train_fid[: min(32, len(train_s))],
        unseen_seq_seen_family=uh_s,
        unseen_seq_seen_family_family_id=uh_fid,
        unseen_family=uf_s,
        unseen_family_ids=uf_fid,
        burial_targets=burial_uf,
        long_range_contacts=contacts_uf,
        multihop_targets=uf_mh,
        ddg_seen_wt_sequences=ddg_seen["wt_sequences"],
        ddg_seen_wt_idx=ddg_seen["wt_idx"],
        ddg_seen_mut_pos=ddg_seen["mut_pos"],
        ddg_seen_wt_aa=ddg_seen["wt_aa"],
        ddg_seen_mut_aa=ddg_seen["mut_aa"],
        ddg_seen_values=ddg_seen["ddg"],
        ddg_unseen_wt_sequences=ddg_unseen["wt_sequences"],
        ddg_unseen_wt_idx=ddg_unseen["wt_idx"],
        ddg_unseen_mut_pos=ddg_unseen["mut_pos"],
        ddg_unseen_wt_aa=ddg_unseen["wt_aa"],
        ddg_unseen_mut_aa=ddg_unseen["mut_aa"],
        ddg_unseen_values=ddg_unseen["ddg"],
        **extra_mh_npz,
    )
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "synthetic_gt_mini_fixture",
                "seq_len": seq_len,
                "n_families": n_families,
                "n_train_sequences": n_train,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


def _parse_synthetic_ddg_split(
    bundle: Mapping[str, Any],
    prefix: str,
) -> dict[str, np.ndarray] | None:
    """Extract normalized `{wt_sequences, wt_idx, mut_pos, wt_aa, mut_aa, ddg}` from eval_bundle."""
    nested = bundle.get(f"ddg_{prefix}_family") or bundle.get(f"ddg_{prefix}")
    if isinstance(nested, Mapping):
        wt_s = _pick_first_key(nested, ("wt_sequences", "wildtypes", "seqs", "wt_seqs"))
        wt_i = _pick_first_key(nested, ("wt_idx", "wt_indices", "seq_idx"))
        m_pos = _pick_first_key(nested, ("mut_pos", "positions", "pos"))
        w_aa = _pick_first_key(nested, ("wt_aa", "wt_tokens"))
        m_aa = _pick_first_key(nested, ("mut_aa", "mut_tokens"))
        vals = _pick_first_key(nested, ("ddg", "delta_delta_g", "values", "targets"))
        if wt_s is not None and m_pos is not None and m_aa is not None and vals is not None:
            wt_s_np = np.asarray(wt_s, dtype=np.uint8)
            m_pos_np = np.asarray(m_pos, dtype=np.int64)
            m_aa_np = np.asarray(m_aa, dtype=np.int64)
            vals_np = np.asarray(vals, dtype=np.float64)
            if m_pos_np.ndim == 2:
                # Shape (N_wt, N_mut_per_wt) -> flatten cleanly
                n_w, n_m = m_pos_np.shape
                wt_i_np = np.repeat(np.arange(n_w, dtype=np.int64), n_m)
                m_pos_np = m_pos_np.reshape(-1)
                m_aa_np = m_aa_np.reshape(-1)
                vals_np = vals_np.reshape(-1)
                w_aa_np = (
                    np.asarray(w_aa, dtype=np.int64).reshape(-1)
                    if w_aa is not None
                    else wt_s_np[wt_i_np, m_pos_np].astype(np.int64)
                )
            else:
                wt_i_np = (
                    np.asarray(wt_i, dtype=np.int64)
                    if wt_i is not None
                    else np.zeros_like(m_pos_np)
                )
                w_aa_np = (
                    np.asarray(w_aa, dtype=np.int64)
                    if w_aa is not None
                    else wt_s_np[wt_i_np, m_pos_np].astype(np.int64)
                )
            return {
                "wt_sequences": wt_s_np,
                "wt_idx": wt_i_np,
                "mut_pos": m_pos_np,
                "wt_aa": w_aa_np,
                "mut_aa": m_aa_np,
                "ddg": vals_np,
            }

    wt_s = _pick_first_key(
        bundle,
        (
            f"ddg_{prefix}_family_wt_sequences",
            f"ddg_{prefix}_wt_sequences",
            f"ddg_{prefix}_family_wt_seqs",
            f"ddg_{prefix}_wt_seqs",
            f"ddg_{prefix}_family.wt_sequences",
        ),
    )
    m_pos = _pick_first_key(
        bundle,
        (
            f"ddg_{prefix}_family_mut_pos",
            f"ddg_{prefix}_mut_pos",
            f"ddg_{prefix}_family_positions",
            f"ddg_{prefix}_positions",
            f"ddg_{prefix}_family.mut_pos",
        ),
    )
    m_aa = _pick_first_key(
        bundle,
        (
            f"ddg_{prefix}_family_mut_aa",
            f"ddg_{prefix}_mut_aa",
            f"ddg_{prefix}_family_mut_tokens",
            f"ddg_{prefix}_family.mut_aa",
        ),
    )
    vals = _pick_first_key(
        bundle,
        (
            f"ddg_{prefix}_family_values",
            f"ddg_{prefix}_values",
            f"ddg_{prefix}_family_ddg",
            f"ddg_{prefix}_ddg",
            f"ddg_{prefix}_family",
            f"ddg_{prefix}_family.ddg",
        ),
    )
    if wt_s is None or m_pos is None or m_aa is None or vals is None or isinstance(vals, Mapping):
        return None

    wt_s_np = np.asarray(wt_s, dtype=np.uint8)
    m_pos_np = np.asarray(m_pos, dtype=np.int64)
    m_aa_np = np.asarray(m_aa, dtype=np.int64)
    vals_np = np.asarray(vals, dtype=np.float64)

    wt_i = _pick_first_key(
        bundle,
        (
            f"ddg_{prefix}_family_wt_idx",
            f"ddg_{prefix}_wt_idx",
            f"ddg_{prefix}_family.wt_idx",
        ),
    )
    w_aa = _pick_first_key(
        bundle,
        (
            f"ddg_{prefix}_family_wt_aa",
            f"ddg_{prefix}_wt_aa",
            f"ddg_{prefix}_family.wt_aa",
        ),
    )
    if m_pos_np.ndim == 2:
        n_w, n_m = m_pos_np.shape
        wt_i_np = np.repeat(np.arange(n_w, dtype=np.int64), n_m)
        m_pos_np = m_pos_np.reshape(-1)
        m_aa_np = m_aa_np.reshape(-1)
        vals_np = vals_np.reshape(-1)
        w_aa_np = (
            np.asarray(w_aa, dtype=np.int64).reshape(-1)
            if w_aa is not None
            else wt_s_np[wt_i_np, m_pos_np].astype(np.int64)
        )
    else:
        wt_i_np = (
            np.asarray(wt_i, dtype=np.int64)
            if wt_i is not None
            else np.zeros_like(m_pos_np)
        )
        w_aa_np = (
            np.asarray(w_aa, dtype=np.int64)
            if w_aa is not None
            else wt_s_np[wt_i_np, m_pos_np].astype(np.int64)
        )

    return {
        "wt_sequences": wt_s_np,
        "wt_idx": wt_i_np,
        "mut_pos": m_pos_np,
        "wt_aa": w_aa_np,
        "mut_aa": m_aa_np,
        "ddg": vals_np,
    }


@torch.no_grad()
def score_synthetic_ddg_zeroshot(
    model: torch.nn.Module,
    ddg_table: Mapping[str, np.ndarray],
    *,
    objective: str,
    batch_size: int = 128,
    precision: str = "bf16",
    optimal_temperature: float = 1.0,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot single-mutant Spearman correlation against ground-truth synthetic ddG.

    Convention: higher model log-likelihood ratio ``log P(mut) - log P(wt)`` corresponds to
    more favorable (lower energy ``Delta Delta G = E(mut) - E(wt)``), so we correlate
    ``-(log P(mut) - log P(wt))`` (predicted ``Delta E``) directly against ``ddg`` AND report
    signed/magnitude consistency cleanly.
    """
    ctx = resolve_eval_dist_context(rank, world_size)
    arch_model = _unwrap_arch_model(model)
    canon_obj = canonicalize_objective(objective)
    was_training = model.training
    model.eval()
    device = next(arch_model.parameters()).device
    autocast_ctx = _autocast_ctx(device, precision)

    wt_seqs = ddg_table["wt_sequences"]
    wt_idx = ddg_table["wt_idx"]
    mut_pos = ddg_table["mut_pos"]
    wt_aa = ddg_table["wt_aa"]
    mut_aa = ddg_table["mut_aa"]
    ddg_true = ddg_table["ddg"]

    n_wt, seq_len = wt_seqs.shape
    n_var = int(ddg_true.size)
    inv_t = 1.0 / max(1e-6, float(optimal_temperature))

    bos_id = BOS_TOKEN_ID if arch_model.input_vocab_size > BOS_TOKEN_ID else FIXED_SPECIAL_TOKEN_ID
    mask_id = (
        MASK_TOKEN_ID
        if arch_model.input_vocab_size > MASK_TOKEN_ID
        else FIXED_SPECIAL_TOKEN_ID
    )

    wt_costs = [float(max(1, int(np.sum(wt_idx == w_i))) * seq_len) for w_i in range(n_wt)]
    my_wt_indices = lpt_partition_indices(wt_costs, rank=ctx.rank, world_size=ctx.world_size)
    local_pairs: list[tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []

    try:
        for w_i in my_wt_indices:
            sel = np.flatnonzero(wt_idx == w_i)
            if sel.size == 0:
                continue
            wt_t = torch.from_numpy(wt_seqs[w_i]).to(device=device, dtype=torch.long)
            p_arr = mut_pos[sel]
            w_tok = wt_aa[sel]
            m_tok = mut_aa[sel]
            raw_sel = np.empty(sel.size, dtype=np.float64)
            cal_sel = np.empty(sel.size, dtype=np.float64)

            if canon_obj == "ar":
                wt_inp = torch.cat(
                    (torch.tensor([bos_id], device=device, dtype=torch.long), wt_t[:-1]),
                    dim=0,
                ).unsqueeze(0)
                valid_1 = torch.ones((1, seq_len), dtype=torch.bool, device=device)
                with autocast_ctx:
                    wt_lg = model(wt_inp, valid_1, right_padded=True)[0].float()
                wt_e_raw = float(F.cross_entropy(wt_lg, wt_t, reduction="sum").item())
                wt_e_cal = float(F.cross_entropy(wt_lg * inv_t, wt_t, reduction="sum").item())

                for s in range(0, sel.size, max(1, int(batch_size))):
                    e = min(sel.size, s + int(batch_size))
                    cur = e - s
                    mut_seqs = wt_t.unsqueeze(0).expand(cur, seq_len).clone()
                    row_ar = torch.arange(cur, device=device, dtype=torch.long)
                    mut_seqs[row_ar, torch.from_numpy(p_arr[s:e]).to(device=device)] = (
                        torch.from_numpy(m_tok[s:e]).to(device=device)
                    )
                    bos_c = torch.full((cur, 1), bos_id, dtype=torch.long, device=device)
                    m_inp = torch.cat((bos_c, mut_seqs[:, :-1]), dim=1)
                    val_b = torch.ones((cur, seq_len), dtype=torch.bool, device=device)
                    with autocast_ctx:
                        m_lg = model(m_inp, val_b, right_padded=True).float()
                    m_e_raw = (
                        F.cross_entropy(m_lg.transpose(1, 2), mut_seqs, reduction="none")
                        .to(torch.float64)
                        .sum(dim=-1)
                        .cpu()
                        .numpy()
                    )
                    m_e_cal = (
                        F.cross_entropy((m_lg * inv_t).transpose(1, 2), mut_seqs, reduction="none")
                        .to(torch.float64)
                        .sum(dim=-1)
                        .cpu()
                        .numpy()
                    )
                    raw_sel[s:e] = m_e_raw - wt_e_raw
                    cal_sel[s:e] = m_e_cal - wt_e_cal
            else:
                uniq_p = np.unique(p_arr)
                pos_map = {int(p): idx for idx, p in enumerate(uniq_p)}
                lp_raw = np.empty((uniq_p.size, VOCAB_AA), dtype=np.float64)
                lp_cal = np.empty((uniq_p.size, VOCAB_AA), dtype=np.float64)
                for s in range(0, uniq_p.size, max(1, int(batch_size))):
                    e = min(uniq_p.size, s + int(batch_size))
                    cur = e - s
                    inp = wt_t.unsqueeze(0).expand(cur, seq_len).clone()
                    row_ar = torch.arange(cur, device=device, dtype=torch.long)
                    p_t = torch.from_numpy(uniq_p[s:e]).to(device=device, dtype=torch.long)
                    inp[row_ar, p_t] = mask_id
                    val_b = torch.ones((cur, seq_len), dtype=torch.bool, device=device)
                    with autocast_ctx:
                        lg = model(inp, val_b, right_padded=True)[row_ar, p_t].float()
                    lp_raw[s:e] = F.log_softmax(lg, dim=-1).to(torch.float64).cpu().numpy()
                    lp_cal[s:e] = F.log_softmax(lg * inv_t, dim=-1).to(torch.float64).cpu().numpy()

                mapped_idx = np.asarray([pos_map[int(p)] for p in p_arr], dtype=np.int64)
                # Delta E_pred = -(log P(mut) - log P(wt)) = log P(wt) - log P(mut)
                raw_sel = lp_raw[mapped_idx, w_tok] - lp_raw[mapped_idx, m_tok]
                cal_sel = lp_cal[mapped_idx, w_tok] - lp_cal[mapped_idx, m_tok]

            local_pairs.append((int(w_i), (sel, raw_sel, cal_sel)))
    finally:
        if was_training:
            model.train()

    pred_delta_e_raw = np.zeros(n_var, dtype=np.float64)
    pred_delta_e_cal = np.zeros(n_var, dtype=np.float64)
    for _w_i, (sel, raw_sel, cal_sel) in gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed):
        pred_delta_e_raw[sel] = raw_sel
        pred_delta_e_cal[sel] = cal_sel

    per_wt_raw: list[float] = []
    per_wt_cal: list[float] = []
    for w_i in range(n_wt):
        sel = np.flatnonzero(wt_idx == w_i)
        if sel.size >= 3:
            per_wt_raw.append(_safe_spearman(pred_delta_e_raw[sel], ddg_true[sel]))
            per_wt_cal.append(_safe_spearman(pred_delta_e_cal[sel], ddg_true[sel]))

    return {
        "n_wt": int(n_wt),
        "n_variants": int(n_var),
        "wt_spearman_raw": _safe_mean(per_wt_raw),
        "wt_spearman_calibrated": _safe_mean(per_wt_cal),
        "pooled_spearman_raw": _safe_spearman(pred_delta_e_raw, ddg_true),
        "pooled_spearman_calibrated": _safe_spearman(pred_delta_e_cal, ddg_true),
    }


def evaluate_synthetic_pool(
    model: torch.nn.Module,
    pool_slice: SyntheticPoolSlice,
    *,
    objective: str,
    batch_size: int = 128,
    precision: str = "bf16",
    mask_rate: float | None = None,
    eval_temperature_calibration: bool = True,
    eval_ddg: bool = True,
    eval_layerwise_probes: bool = False,
    max_probe_seqs: int = 256,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate 3-tier calibrated entropies, zero-shot ddG, and optional layerwise Ridge probes."""
    ctx = resolve_eval_dist_context(rank, world_size)
    arch_model = _unwrap_arch_model(model)
    device = next(arch_model.parameters()).device
    param_counts = count_architecture_parameters(arch_model)
    canon_obj = canonicalize_objective(objective)

    train_store = _fixed_array_to_packed_store(pool_slice.train_eval_sequences)
    uh_store = _fixed_array_to_packed_store(pool_slice.unseen_homolog_sequences)
    uf_store = _fixed_array_to_packed_store(pool_slice.unseen_family_sequences)

    # Note: PackedSequenceStore collates with PAD=22; ensure fixed-vocab models work cleanly
    _prime_attnres_eval_stats_ddp(arch_model, max_batches=16)
    try:
        three_tier = evaluate_three_tier_bits(
            model,
            train_sub_store=train_store,
            unseen_homolog_store=uh_store,
            unseen_fold_store=uf_store,
            objective=canon_obj,
            batch_size=batch_size,
            precision=precision,
            loo_probes=2,
            mask_rate=mask_rate,
            eval_temperature_calibration=eval_temperature_calibration,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
    finally:
        _sync_attnres_eval_stats(arch_model, device=device, is_distributed=ctx.is_distributed)
        arch_model.freeze_attnres_eval_stats()
    nat = three_tier["native"]
    t_opt = float(nat.get("optimal_temperature_unseen_fold") or 1.0)
    if not math.isfinite(t_opt) or t_opt <= 0.0:
        t_opt = 1.0

    # Compute total absorbed bits across training slice D_tokens & c_eff wrt P_core and P_total!
    total_train_residues = int(pool_slice.train_sequences.size)
    dh_total_train = float(nat["delta_h_total"])
    absorbed_bits = max(0.0, dh_total_train * float(total_train_residues))
    p_core = max(1, param_counts["n_params_core"])
    p_active = max(1, param_counts["n_params_active_core"])
    p_total = max(1, param_counts["n_params_non_embedding_total"])

    l_f = float(nat.get("L_F", nat.get("H_unseen_fold")))
    h_uf_cal = float(nat.get("L_F_cal", nat.get("H_unseen_fold_cal", l_f)))
    out: dict[str, Any] = {
        "pool_type": "synthetic_gt",
        "d_tokens": int(pool_slice.d_tokens),
        "m_families": int(pool_slice.m_families),
        "n_train_sequences": int(pool_slice.train_sequences.shape[0]),
        "total_train_residues": total_train_residues,
        "three_tier_bits": three_tier,
        "H_unseen_fold": l_f,
        "H_unseen_fold_cal": h_uf_cal,
        "Delta_cal": float(nat.get("Delta_cal", 0.0)),
        "optimal_temperature": t_opt,
        "delta_h_global": float(nat["delta_h_global"]),
        "delta_h_global_cal": float(LOG2_20 - h_uf_cal),
        "delta_h_cluster": float(nat["delta_h_cluster"]),
        "delta_h_instance": float(nat["delta_h_instance"]),
        "absorbed_train_bits": float(absorbed_bits),
        "P_core": int(param_counts["n_params_core"]),
        "P_active_core": int(param_counts["n_params_active_core"]),
        "P_sparse_moe": int(param_counts["n_params_sparse_moe"]),
        "P_total": int(param_counts["n_params_non_embedding_total"]),
        "c_eff_core": float(absorbed_bits / float(p_core)),
        "c_eff_active_core": float(absorbed_bits / float(p_active)),
        "c_eff_total": float(absorbed_bits / float(p_total)),
    }

    if eval_ddg:
        ddg_block: dict[str, Any] = {}
        seen_tbl = _parse_synthetic_ddg_split(pool_slice.eval_bundle, "seen")
        unseen_tbl = _parse_synthetic_ddg_split(pool_slice.eval_bundle, "unseen")
        if seen_tbl is not None:
            ddg_block["seen_family"] = score_synthetic_ddg_zeroshot(
                model,
                seen_tbl,
                objective=canon_obj,
                batch_size=batch_size,
                precision=precision,
                optimal_temperature=t_opt,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        if unseen_tbl is not None:
            ddg_block["unseen_family"] = score_synthetic_ddg_zeroshot(
                model,
                unseen_tbl,
                objective=canon_obj,
                batch_size=batch_size,
                precision=precision,
                optimal_temperature=t_opt,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        out["synthetic_ddg_zeroshot"] = ddg_block

    if eval_layerwise_probes:
        out["layerwise_probes"] = evaluate_synthetic_layerwise_probes(
            model,
            pool_slice,
            objective=canon_obj,
            batch_size=min(64, batch_size),
            precision=precision,
            max_probe_seqs=max_probe_seqs,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )

    return out


# --------------------------------------------------------------------------- #
# 4. Closed-Form Layerwise Ridge Probes (Synthetic 1/2/3-Hop + Geometry + ddG)
# --------------------------------------------------------------------------- #


def _fit_oof_ridge_per_group(
    x: np.ndarray,
    y: np.ndarray,
    fold_ids: np.ndarray,
    *,
    n_folds: int,
    device: torch.device | None = None,
) -> np.ndarray:
    """Out-of-fold 1D Ridge regression predictions using exact sufficient-statistics inner CV."""
    preds = np.zeros(x.shape[0], dtype=np.float64)
    shift = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    x_s = x.astype(np.float32, copy=False) - shift[None, :]

    folds = [
        FoldSufficientStats.from_array_fast(
            x_s[fold_ids == f],
            y[fold_ids == f],
            device=device,
        )
        for f in range(n_folds)
    ]
    for f_out in range(n_folds):
        val_m = fold_ids == f_out
        if not np.any(val_m):
            continue
        tr_folds = [folds[f] for f in range(n_folds) if f != f_out and folds[f].n > 0]
        if not tr_folds:
            tr_folds = [folds[f_out]]
        fit = fit_ridge_from_stats_cv(tr_folds, lambdas=DEFAULT_RIDGE_LAMBDAS, device=device)
        w = fit["weights"]
        b = float(fit["intercept"])
        preds[val_m] = x_s[val_m].astype(np.float64) @ w + b
    return preds


def _fit_oof_multiclass_or_binary_ridge(
    x: np.ndarray,
    labels: np.ndarray,
    fold_ids: np.ndarray,
    *,
    n_folds: int,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Out-of-fold closed-form Ridge classification accuracy & R^2 for discrete circuit states."""
    valid = labels >= 0
    if int(valid.sum()) < 10:
        return {"accuracy": float("nan"), "r2": float("nan"), "n_tokens": int(valid.sum())}
    xv = x[valid]
    yv = labels[valid].astype(np.int64)
    fv = fold_ids[valid]
    classes = sorted(set(yv.tolist()))
    if len(classes) <= 1:
        return {"accuracy": 1.0, "r2": 0.0, "n_tokens": int(yv.size)}
    if len(classes) == 2:
        y_bin = (yv == classes[1]).astype(np.float64)
        oof = _fit_oof_ridge_per_group(xv, y_bin, fv, n_folds=n_folds, device=device)
        acc = float(np.mean((oof >= 0.5) == (y_bin >= 0.5)))
        return {"accuracy": acc, "r2": _safe_r2(y_bin, oof), "n_tokens": int(yv.size)}

    # Multi-class one-vs-rest closed-form Ridge
    scores = np.zeros((yv.size, len(classes)), dtype=np.float64)
    for c_i, c_val in enumerate(classes):
        y_c = (yv == c_val).astype(np.float64)
        scores[:, c_i] = _fit_oof_ridge_per_group(xv, y_c, fv, n_folds=n_folds, device=device)
    pred_cls = np.asarray([classes[idx] for idx in np.argmax(scores, axis=-1)], dtype=np.int64)
    acc = float(np.mean(pred_cls == yv))
    return {"accuracy": acc, "r2": float("nan"), "n_tokens": int(yv.size)}


def _erasure_summary(values: Sequence[float]) -> dict[str, float]:
    finite = [(idx, float(v)) for idx, v in enumerate(values) if math.isfinite(float(v))]
    if not finite:
        return {"peak": float("nan"), "final": float("nan"), "erasure_drop": float("nan"), "peak_layer_idx": -1}
    peak_idx, peak_val = max(finite, key=lambda item: item[1])
    final_val = float(values[-1]) if math.isfinite(float(values[-1])) else finite[-1][1]
    return {
        "peak": float(peak_val),
        "final": float(final_val),
        "erasure_drop": float(peak_val - final_val),
        "peak_layer_idx": int(peak_idx),
    }


def _unbiased_multihop_summary(
    values: Sequence[float],
    layer_names: Sequence[str],
) -> dict[str, Any]:
    vals = [float(v) for v in values]
    emb_val = (
        float(vals[layer_names.index("emb")])
        if len(layer_names) == len(vals) and "emb" in layer_names
        else float("nan")
    )
    finite = [(idx, v) for idx, v in enumerate(vals) if math.isfinite(v)]
    if not finite:
        return {
            "by_layer": vals,
            "emb": emb_val,
            "peak": float("nan"),
            "final": float("nan"),
            "peak_layer": "",
            "gain_over_emb": float("nan"),
            "erasure_drop": float("nan"),
        }
    peak_idx, peak_val = max(finite, key=lambda item: item[1])
    final_val = float(vals[-1]) if math.isfinite(float(vals[-1])) else finite[-1][1]
    peak_layer = str(layer_names[peak_idx]) if 0 <= peak_idx < len(layer_names) else ""
    gain_over_emb = (
        float(peak_val - emb_val)
        if (math.isfinite(peak_val) and math.isfinite(emb_val))
        else float("nan")
    )
    return {
        "by_layer": vals,
        "emb": emb_val,
        "peak": float(peak_val),
        "final": float(final_val),
        "peak_layer": peak_layer,
        "gain_over_emb": gain_over_emb,
        "erasure_drop": float(peak_val - final_val),
    }


def _fit_oof_residualized_binary_probe(
    x: np.ndarray,
    y_bin: np.ndarray,
    category_ids: np.ndarray,
    fold_ids: np.ndarray,
    *,
    n_folds: int,
    device: torch.device | None = None,
) -> float:
    """Out-of-fold binary Ridge probe after projecting out single-site category means on train folds.

    Guarantees zero single-site marginal leakage: at ``emb`` (where features depend purely on the
    local input token), residualized features vanish identically on every fold so classification
    scores are strictly zero and out-of-fold accuracy equals the ~0.50 balanced label prior
    without leave-one-out majority-vote anti-correlation.
    """
    n_samples, feat_dim = int(x.shape[0]), int(x.shape[1])
    if n_samples < 4 or feat_dim < 1:
        return float("nan")

    y_bool = np.asarray(y_bin, dtype=np.int64) > 0
    y_pm = np.where(y_bool, 1.0, -1.0).astype(np.float64)
    cats = np.asarray(category_ids, dtype=np.int64)
    n_cats = int(cats.max()) + 1 if cats.size > 0 else 1
    scores = np.zeros(n_samples, dtype=np.float64)

    for f_out in range(n_folds):
        val_m = fold_ids == f_out
        if not bool(np.any(val_m)):
            continue
        tr_m = ~val_m
        if not bool(np.any(tr_m)):
            tr_m = val_m

        cat_tr = cats[tr_m]
        x_tr_raw = x[tr_m].astype(np.float64, copy=False)
        counts = np.bincount(cat_tr, minlength=n_cats)
        cat_sums = np.zeros((n_cats, feat_dim), dtype=np.float64)
        np.add.at(cat_sums, cat_tr, x_tr_raw)
        seen_cat = counts > 0
        cat_means = np.zeros((n_cats, feat_dim), dtype=np.float64)
        cat_means[seen_cat] = cat_sums[seen_cat] / counts[seen_cat, None]

        x_tr_res = x_tr_raw - cat_means[cat_tr]
        if float(np.max(np.abs(x_tr_res))) <= 1.0e-7:
            scores[val_m] = 0.0
            continue

        cat_val = cats[val_m]
        x_val_raw = x[val_m].astype(np.float64, copy=False)
        x_val_res = np.where(seen_cat[cat_val, None], x_val_raw - cat_means[cat_val], 0.0)

        f_tr = fold_ids[tr_m]
        inner_folds = [
            FoldSufficientStats.from_array_fast(
                x_tr_res[f_tr == f_in].astype(np.float32, copy=False),
                y_pm[tr_m][f_tr == f_in],
                device=device,
            )
            for f_in in range(n_folds)
            if f_in != f_out and int(np.sum(f_tr == f_in)) > 0
        ]
        if not inner_folds:
            inner_folds = [
                FoldSufficientStats.from_array_fast(
                    x_tr_res.astype(np.float32, copy=False),
                    y_pm[tr_m],
                    device=device,
                )
            ]
        fit = fit_ridge_from_stats_cv(inner_folds, lambdas=DEFAULT_RIDGE_LAMBDAS, device=device)
        scores[val_m] = x_val_res @ fit["weights"]

    return float(np.mean((scores >= 0.0) == y_bool))


@torch.no_grad()
def _extract_masked_chord_endpoint_taps(
    model: torch.nn.Module,
    sub_seqs: np.ndarray,
    endpoint_positions: np.ndarray,
    *,
    objective: str,
    batch_size: int = 64,
    precision: str = "bf16",
    rank: int | None = None,
    world_size: int | None = None,
) -> list[np.ndarray]:
    """Extract per-tap `(N_seq, N_chords, d_model)` hidden states with `endpoint_positions` masked."""
    del objective
    ctx = resolve_eval_dist_context(rank, world_size)
    arch_model = _unwrap_arch_model(model)
    mask_id = (
        MASK_TOKEN_ID
        if arch_model.input_vocab_size > MASK_TOKEN_ID
        else FIXED_SPECIAL_TOKEN_ID
    )
    masked = np.array(sub_seqs, dtype=np.int64, copy=True)
    masked[:, endpoint_positions] = int(mask_id)

    was_training = model.training
    model.eval()
    device = next(arch_model.parameters()).device
    autocast_ctx = _autocast_ctx(device, precision)
    n_seq, seq_len = int(masked.shape[0]), int(masked.shape[1])
    ep_idx = np.asarray(endpoint_positions, dtype=np.int64)
    all_batches = build_canonical_batches(n_seq, batch_size)
    my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
    local_pairs: list[tuple[int, np.ndarray]] = []

    try:
        for cb in my_batches:
            start = int(cb.start)
            end = start + int(cb.indices.size)
            inp_t = torch.from_numpy(masked[start:end]).to(device=device, dtype=torch.long)
            valid_t = torch.ones((end - start, seq_len), device=device, dtype=torch.bool)
            with autocast_ctx:
                _, taps = arch_model.forward_with_layer_taps(
                    inp_t, valid_t, right_padded=True, record_taps=True
                )
            # Shape per batch: (n_taps, cur_b, n_chords, d_dim)
            batch_arr = np.stack(
                [t_tensor[:, ep_idx, :].detach().float().cpu().numpy() for _, t_tensor in taps],
                axis=0,
            )
            for r_i in range(end - start):
                local_pairs.append((int(start + r_i), batch_arr[:, r_i]))
    finally:
        if was_training:
            model.train()

    merged = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
    if not merged:
        return []
    stacked_seq = np.stack([arr for _seq_i, arr in merged], axis=1)  # (n_taps, n_seq, n_chords, d_dim)
    return [stacked_seq[tap_i] for tap_i in range(stacked_seq.shape[0])]


@torch.no_grad()
def evaluate_synthetic_layerwise_probes(
    model: torch.nn.Module,
    pool_slice: SyntheticPoolSlice,
    *,
    objective: str,
    batch_size: int = 64,
    precision: str = "bf16",
    max_probe_seqs: int = 256,
    n_folds: int = 5,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Run closed-form layerwise Ridge probes on synthetic_gt_100m (`1/2/3-hop`, burial, LR contacts, ddG)."""
    t0 = time.perf_counter()
    ctx = resolve_eval_dist_context(rank, world_size)
    arch_model = _unwrap_arch_model(model)
    device = next(arch_model.parameters()).device
    canon_obj = canonicalize_objective(objective)

    uf_seqs = pool_slice.unseen_family_sequences
    n_uf = min(len(uf_seqs), int(max_probe_seqs))
    idx_uf = (
        np.linspace(0, len(uf_seqs) - 1, n_uf, dtype=np.int64)
        if len(uf_seqs) > n_uf
        else np.arange(n_uf, dtype=np.int64)
    )
    sub_seqs = uf_seqs[idx_uf]
    sub_fids = pool_slice.unseen_family_ids[idx_uf]
    seq_len = int(sub_seqs.shape[1])

    layer_names, hidden_by_seq = extract_architecture_layer_taps(
        model,
        sub_seqs,
        objective=canon_obj,
        batch_size=batch_size,
        precision=precision,
        rank=ctx.rank,
        world_size=ctx.world_size,
    )
    n_taps = len(layer_names)

    uniq_fams = sorted(set(sub_fids.tolist()))
    eff_folds = min(max(2, int(n_folds)), max(2, len(uniq_fams)))
    fam_to_fold = {fam: i % eff_folds for i, fam in enumerate(uniq_fams)}
    seq_folds = np.asarray([fam_to_fold[int(f)] for f in sub_fids.tolist()], dtype=np.int64)
    tok_folds = np.repeat(seq_folds, seq_len)

    bundle = pool_slice.eval_bundle
    results: dict[str, Any] = {
        "objective": canon_obj,
        "n_probe_sequences": int(n_uf),
        "seq_len": seq_len,
        "layer_names": layer_names,
    }

    suite_bundle_raw = getattr(pool_slice.eval_suite, "bundle", None)
    chords_raw = _pick_first_key(bundle, ("multihop_chords",))
    if chords_raw is None and isinstance(suite_bundle_raw, Mapping):
        chords_raw = _pick_first_key(suite_bundle_raw, ("multihop_chords",))
    if chords_raw is None and seq_len >= 32 and _pick_first_key(bundle, ("multihop_targets",)) is not None:
        chords_raw = np.array(
            [[2, min(seq_len - 3, 28), min(seq_len - 2, 54), seq_len - 1]],
            dtype=np.int32,
        )

    chords_valid_np: np.ndarray | None = None
    if chords_raw is not None and n_taps > 0:
        cand_ch = np.asarray(chords_raw, dtype=np.int64)
        if (
            cand_ch.ndim == 2
            and cand_ch.shape[1] >= 4
            and int(cand_ch.min()) >= 0
            and int(cand_ch.max()) < seq_len
            and int(cand_ch[:, 1:].min()) >= 1
        ):
            chords_valid_np = cand_ch

    stacked_4d = (
        np.stack(
            [np.stack([hidden_by_seq[i][tap] for i in range(n_uf)], axis=0) for tap in range(n_taps)],
            axis=0,
        )
        if n_taps > 0
        else None
    )  # (n_layers, N_eval, L, d_model)

    masked_hop_states_3: list[np.ndarray] | None = None
    if chords_valid_np is not None and stacked_4d is not None:
        if canon_obj == "ar":
            # Causal AR: read pos_k - 1 (predicting s_{pos_k} strictly before observing s_{pos_k})
            masked_hop_states_3 = [
                stacked_4d[:, :, chords_valid_np[:, hk + 1] - 1, :] for hk in (0, 1, 2)
            ]
        elif isinstance(arch_model, ArchitectureTransformer):
            # Bidirectional MLM/MDM: mask target pos_k = chords[:, hk + 1] -> [MASK] and read hl[:, pos_k, :]
            masked_hop_states_3 = [
                np.stack(
                    _extract_masked_chord_endpoint_taps(
                        model,
                        sub_seqs,
                        chords_valid_np[:, hk + 1],
                        objective=canon_obj,
                        batch_size=batch_size,
                        precision=precision,
                        rank=ctx.rank,
                        world_size=ctx.world_size,
                    ),
                    axis=0,
                )
                for hk in (0, 1, 2)
            ]

    # Pre-extract all collective neural-network features across all ranks before local probe fits.
    seen_ddg = _parse_synthetic_ddg_split(bundle, "seen")
    unseen_ddg = _parse_synthetic_ddg_split(bundle, "unseen")
    ddg_extracted: tuple[list[np.ndarray], np.ndarray, np.ndarray, list[np.ndarray], np.ndarray] | None = None
    if seen_ddg is not None and unseen_ddg is not None:

        def _extract_ddg_delta_features(
            tbl: Mapping[str, np.ndarray], max_var: int = 1024
        ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
            wt_s = tbl["wt_sequences"]
            n_v = min(int(tbl["ddg"].size), max_var)
            w_idx = tbl["wt_idx"][:n_v]
            m_pos = tbl["mut_pos"][:n_v]
            m_aa = tbl["mut_aa"][:n_v]
            y_val = tbl["ddg"][:n_v]

            _, wt_hidden = extract_architecture_layer_taps(
                model,
                wt_s,
                objective=canon_obj,
                batch_size=batch_size,
                precision=precision,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            mut_seqs = wt_s[w_idx].copy()
            mut_seqs[np.arange(n_v), m_pos] = m_aa.astype(np.uint8)
            _, mut_hidden = extract_architecture_layer_taps(
                model,
                mut_seqs,
                objective=canon_obj,
                batch_size=batch_size,
                precision=precision,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            feats_per_tap: list[np.ndarray] = []
            for tap in range(n_taps):
                rows = [
                    mut_hidden[v_i][tap][int(m_pos[v_i])] - wt_hidden[int(w_idx[v_i])][tap][int(m_pos[v_i])]
                    for v_i in range(n_v)
                ]
                feats_per_tap.append(np.stack(rows, axis=0))
            return feats_per_tap, y_val, w_idx

        tr_feats, tr_y, tr_groups = _extract_ddg_delta_features(seen_ddg)
        te_feats, te_y, _ = _extract_ddg_delta_features(unseen_ddg)
        ddg_extracted = (tr_feats, tr_y, tr_groups, te_feats, te_y)

    fallback_masked_taps_3: list[np.ndarray] | None = None
    if (
        chords_raw is not None
        and n_taps > 0
        and canon_obj != "ar"
        and isinstance(arch_model, ArchitectureTransformer)
        and masked_hop_states_3 is None
    ):
        chords_chk = np.asarray(chords_raw, dtype=np.int64)
        if (
            chords_chk.ndim == 2
            and chords_chk.shape[1] >= 4
            and int(chords_chk.min()) >= 0
            and int(chords_chk.max()) < seq_len
            and int(chords_chk[:, 3].min()) >= 1
        ):
            fallback_masked_taps_3 = _extract_masked_chord_endpoint_taps(
                model,
                sub_seqs,
                chords_chk[:, 3],
                objective=canon_obj,
                batch_size=batch_size,
                precision=precision,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )

    if not ctx.is_rank0:
        return broadcast_object_from_rank0(None, is_distributed=ctx.is_distributed)

    # Resolve the suite's keyword contract before calling it; never retry a runtime error.
    run_suite = getattr(pool_slice.eval_suite, "run_layerwise_probes", None)
    suite_kwargs: dict[str, Any] = {"split": "unseen_family"}
    if run_suite is not None:
        params = {
            p.name for p in inspect.signature(run_suite).parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        if "max_sequences" in params:
            suite_kwargs["max_sequences"] = len(uf_seqs)
        if "sequence_indices" in params:
            suite_kwargs["sequence_indices"] = idx_uf
        elif n_uf != len(uf_seqs):
            # The legacy interface is safe only when features are in full split order.
            warnings.warn(
                "Skipping official layerwise probes: the suite does not declare sequence_indices "
                "for subsampled rows; using local probes instead.",
                RuntimeWarning,
                stacklevel=2,
            )
            run_suite = None
        if masked_hop_states_3 is not None and "masked_hop_hidden_states" in params:
            suite_kwargs["masked_hop_hidden_states"] = masked_hop_states_3

    if run_suite is not None and stacked_4d is not None:
        suite_metrics = run_suite(stacked_4d, **suite_kwargs)
        results["official_suite_probes"] = suite_metrics
        if isinstance(suite_metrics, Mapping):
            mh_suite: dict[str, Any] = {}
            for h_key, s_key in (("1_hop", "hop1_acc"), ("2_hop", "hop2_acc"), ("3_hop", "hop3_acc")):
                if s_key in suite_metrics and isinstance(suite_metrics[s_key], Sequence):
                    vals = [float(v) for v in suite_metrics[s_key]]
                    mh_suite[h_key] = {"accuracy_by_layer": vals, **_erasure_summary(vals)}
            if mh_suite:
                results["multihop"] = mh_suite
            mmh_suite: dict[str, Any] = {}
            for h_key, s_key in (
                ("1_hop", "masked_hop1_acc"),
                ("2_hop", "masked_hop2_acc"),
                ("3_hop", "masked_hop3_acc"),
            ):
                if s_key in suite_metrics and isinstance(suite_metrics[s_key], Sequence):
                    vals = [float(v) for v in suite_metrics[s_key]]
                    mmh_suite[h_key] = {
                        "accuracy_by_layer": vals,
                        "emb": float(vals[0]) if vals else float("nan"),
                        "random_baseline": 0.25,
                        **_erasure_summary(vals),
                    }
            if mmh_suite:
                results["masked_multihop"] = mmh_suite
            if "burial_r2" in suite_metrics and isinstance(suite_metrics["burial_r2"], Sequence):
                b_vals = [float(v) for v in suite_metrics["burial_r2"]]
                results["burial"] = {"r2_by_layer": b_vals, **_erasure_summary(b_vals)}
            if "long_range_contact_auroc" in suite_metrics and isinstance(
                suite_metrics["long_range_contact_auroc"], Sequence
            ):
                c_vals = [float(v) for v in suite_metrics["long_range_contact_auroc"]]
                results["long_range_contacts"] = {
                    "auroc_by_layer": c_vals,
                    **_erasure_summary(c_vals),
                }
        elif isinstance(suite_metrics, Sequence) and len(suite_metrics) > 0 and isinstance(suite_metrics[0], Mapping):
            mh_list: dict[str, Any] = {}
            for h_key, s_key in (("1_hop", "hop1_acc"), ("2_hop", "hop2_acc"), ("3_hop", "hop3_acc")):
                if s_key in suite_metrics[0]:
                    vals = [float(row[s_key]) for row in suite_metrics]
                    mh_list[h_key] = {"accuracy_by_layer": vals, **_erasure_summary(vals)}
            if mh_list:
                results["multihop"] = mh_list
            mmh_list: dict[str, Any] = {}
            for h_key, s_key in (
                ("1_hop", "masked_hop1_acc"),
                ("2_hop", "masked_hop2_acc"),
                ("3_hop", "masked_hop3_acc"),
            ):
                if s_key in suite_metrics[0]:
                    vals = [float(row[s_key]) for row in suite_metrics]
                    mmh_list[h_key] = {
                        "accuracy_by_layer": vals,
                        "emb": float(vals[0]) if vals else float("nan"),
                        "random_baseline": 0.25,
                        **_erasure_summary(vals),
                    }
            if mmh_list:
                results["masked_multihop"] = mmh_list
            if "burial_r2" in suite_metrics[0]:
                b_vals = [float(row["burial_r2"]) for row in suite_metrics]
                results["burial"] = {"r2_by_layer": b_vals, **_erasure_summary(b_vals)}
            if "long_range_contact_auroc" in suite_metrics[0]:
                c_vals = [float(row["long_range_contact_auroc"]) for row in suite_metrics]
                results["long_range_contacts"] = {
                    "auroc_by_layer": c_vals,
                    **_erasure_summary(c_vals),
                }

    @cache
    def token_features(tap: int) -> np.ndarray:
        if stacked_4d is not None:
            return stacked_4d[tap].reshape(n_uf * seq_len, stacked_4d.shape[-1])
        return np.concatenate([hidden_by_seq[i][tap] for i in range(n_uf)], axis=0)

    # 1) Multi-hop (1-hop / 2-hop / 3-hop) circuit probes
    if "multihop" not in results:
        mh_raw = _pick_first_key(
            bundle,
            (
                "multihop_targets",
                "unseen_family_multihop_targets",
                "unseen_family_multihop",
                "multihop_labels",
            ),
        )
        hop_arrays: dict[str, np.ndarray] = {}
        if mh_raw is not None:
            mh_arr = np.asarray(mh_raw)
            if mh_arr.ndim == 3 and mh_arr.shape[-1] >= 3:
                mh_arr = mh_arr[idx_uf]
                hop_arrays["1_hop"] = mh_arr[:, :, 0].reshape(-1)
                hop_arrays["2_hop"] = mh_arr[:, :, 1].reshape(-1)
                hop_arrays["3_hop"] = mh_arr[:, :, 2].reshape(-1)
        for k_idx, key_cands in (
            ("1_hop", ("hop1_targets", "multihop_1", "unseen_family_hop1")),
            ("2_hop", ("hop2_targets", "multihop_2", "unseen_family_hop2")),
            ("3_hop", ("hop3_targets", "multihop_3", "unseen_family_hop3")),
        ):
            if k_idx not in hop_arrays:
                cand = _pick_first_key(bundle, key_cands)
                if cand is not None:
                    hop_arrays[k_idx] = np.asarray(cand)[idx_uf].reshape(-1)

        if hop_arrays:
            mh_res: dict[str, Any] = {}
            for hop_name, y_hop in hop_arrays.items():
                if y_hop.size != n_uf * seq_len:
                    continue
                per_tap = [
                    _fit_oof_multiclass_or_binary_ridge(
                        token_features(tap),
                        y_hop,
                        tok_folds,
                        n_folds=eff_folds,
                        device=device,
                    )
                    for tap in range(n_taps)
                ]
                accs = [r["accuracy"] for r in per_tap]
                mh_res[hop_name] = {
                    "accuracy_by_layer": accs,
                    **_erasure_summary(accs),
                }
            results["multihop"] = mh_res

    # 1b) Fallback `masked_multihop` (4-class, 25% baseline) + companion `3_hop_unbiased` parity probes
    if chords_raw is not None and n_taps > 0:
        chords_np = np.asarray(chords_raw, dtype=np.int64)
        if (
            chords_np.ndim == 2
            and chords_np.shape[1] >= 4
            and int(chords_np.min()) >= 0
            and int(chords_np.max()) < seq_len
            and int(chords_np[:, 3].min()) >= 1
        ):
            n_chords = int(chords_np.shape[0])
            chord_folds = np.repeat(seq_folds, n_chords)
            chord_ids_flat = np.tile(np.arange(n_chords, dtype=np.int64), n_uf)
            d_tap = int(hidden_by_seq[0][0].shape[-1])

            if "masked_multihop" not in results and masked_hop_states_3 is not None:
                mmh_fb: dict[str, Any] = {}
                mh_fb_arr = _pick_first_key(bundle, ("multihop_targets",))
                for hk_i, hk_name in ((0, "1_hop"), (1, "2_hop"), (2, "3_hop")):
                    y_hk_4: np.ndarray | None = None
                    c_raw_hk = _pick_first_key(
                        bundle,
                        (f"hop{hk_i + 1}_chord_unseen_family", f"unseen_family_hop{hk_i + 1}_chord"),
                    )
                    if c_raw_hk is None and isinstance(suite_bundle_raw, Mapping):
                        c_raw_hk = _pick_first_key(
                            suite_bundle_raw,
                            (f"hop{hk_i + 1}_chord_unseen_family", f"unseen_family_hop{hk_i + 1}_chord"),
                        )
                    if c_raw_hk is not None and np.asarray(c_raw_hk).shape[0] == len(uf_seqs):
                        y_hk_4 = np.asarray(c_raw_hk)[idx_uf, :n_chords].astype(np.int64).reshape(-1)
                    elif mh_fb_arr is not None and np.asarray(mh_fb_arr).ndim == 3:
                        y_hk_4 = (
                            np.asarray(mh_fb_arr)[idx_uf][:, chords_np[:, hk_i + 1], hk_i]
                            .astype(np.int64)
                            .reshape(-1)
                        )
                    if y_hk_4 is not None and int(np.unique(y_hk_4).size) >= 2:
                        accs_4 = [
                            _fit_oof_multiclass_or_binary_ridge(
                                masked_hop_states_3[hk_i][t_i].reshape(n_uf * n_chords, d_tap),
                                y_hk_4,
                                chord_folds,
                                n_folds=eff_folds,
                                device=device,
                            )["accuracy"]
                            for t_i in range(n_taps)
                        ]
                        mmh_fb[hk_name] = {
                            "accuracy_by_layer": accs_4,
                            "emb": float(accs_4[0]) if accs_4 else float("nan"),
                            "random_baseline": 0.25,
                            **_erasure_summary(accs_4),
                        }
                if mmh_fb:
                    results["masked_multihop"] = mmh_fb

            # Ground-truth 3-hop circuit parity label u_3 % 2 (with upstream AA parity fallback)
            hop3_chord_raw = _pick_first_key(
                bundle,
                ("hop3_chord_unseen_family", "unseen_family_hop3_chord"),
            )
            if hop3_chord_raw is None and isinstance(suite_bundle_raw, Mapping):
                hop3_chord_raw = _pick_first_key(
                    suite_bundle_raw,
                    ("hop3_chord_unseen_family", "unseen_family_hop3_chord"),
                )
            if hop3_chord_raw is not None and np.asarray(hop3_chord_raw).shape[0] == len(uf_seqs):
                y_hop3_unbiased = (np.asarray(hop3_chord_raw)[idx_uf, :n_chords].astype(np.int64) % 2).reshape(-1)
            else:
                mh_fallback = _pick_first_key(bundle, ("multihop_targets",))
                if mh_fallback is not None and np.asarray(mh_fallback).ndim == 3:
                    y_hop3_unbiased = (
                        np.asarray(mh_fallback)[idx_uf][:, chords_np[:, 3], 2].astype(np.int64) % 2
                    ).reshape(-1)
                else:
                    y_hop3_unbiased = (
                        (sub_seqs[:, chords_np[:, 0]].astype(np.int64) % 2)
                        ^ (sub_seqs[:, chords_np[:, 1]].astype(np.int64) % 2)
                        ^ (sub_seqs[:, chords_np[:, 2]].astype(np.int64) % 2)
                    ).reshape(-1)

            def _gather_chord_positions(pos_1d: np.ndarray) -> list[np.ndarray]:
                out_taps = [np.empty((n_uf * n_chords, d_tap), dtype=np.float32) for _ in range(n_taps)]
                for s_i in range(n_uf):
                    lo = s_i * n_chords
                    hi = lo + n_chords
                    for tap_i in range(n_taps):
                        out_taps[tap_i][lo:hi] = hidden_by_seq[s_i][tap_i][pos_1d]
                return out_taps

            # Masked / causal-predictive endpoint features (zero endpoint s_{i_3} exposure!)
            ep_feats_by_tap: list[np.ndarray] | None = None
            ep_cat_ids: np.ndarray | None = None
            if canon_obj == "ar":
                pred_pos = chords_np[:, 3] - 1
                ep_feats_by_tap = _gather_chord_positions(pred_pos)
                local_tok_ar = sub_seqs[:, pred_pos].astype(np.int64).reshape(-1)
                ep_cat_ids = chord_ids_flat * 32 + local_tok_ar
            elif isinstance(arch_model, ArchitectureTransformer):
                if masked_hop_states_3 is not None:
                    ep_feats_by_tap = [
                        masked_hop_states_3[2][t_i].reshape(n_uf * n_chords, d_tap)
                        for t_i in range(n_taps)
                    ]
                else:
                    assert fallback_masked_taps_3 is not None
                    ep_feats_by_tap = [
                        arr.reshape(n_uf * n_chords, d_tap) for arr in fallback_masked_taps_3
                    ]
                ep_cat_ids = chord_ids_flat
            else:
                # Fallback when `model` is a lightweight test stub without `ArchitectureTransformer`:
                # probe remote parity from origin i_0 with one-hot (chord, s_{i_0}) projected out.
                orig_pos = chords_np[:, 0]
                ep_feats_by_tap = _gather_chord_positions(orig_pos)
                local_tok_orig = sub_seqs[:, orig_pos].astype(np.int64).reshape(-1)
                ep_cat_ids = chord_ids_flat * 32 + local_tok_orig

            accs_unbiased = [
                _fit_oof_residualized_binary_probe(
                    ep_feats_by_tap[tap_i],
                    y_hop3_unbiased,
                    ep_cat_ids,
                    chord_folds,
                    n_folds=eff_folds,
                    device=device,
                )
                for tap_i in range(n_taps)
            ]
            mh_block = results.setdefault("multihop", {})
            mh_block["3_hop_unbiased"] = _unbiased_multihop_summary(accs_unbiased, layer_names)

            # Companion 3-way token parity XOR probe (`b(s_1) ^ b(s_2) ^ b(s_3)` at i_0 for bidirectional,
            # `b(s_0) ^ b(s_1) ^ b(s_2)` at causal predictive i_3 - 1 for AR)
            if canon_obj == "ar":
                xor_pos = chords_np[:, 3] - 1
                xor_feats = ep_feats_by_tap
                xor_cats = ep_cat_ids
                y_xor_chain = (
                    (sub_seqs[:, chords_np[:, 0]].astype(np.int64) % 2)
                    ^ (sub_seqs[:, chords_np[:, 1]].astype(np.int64) % 2)
                    ^ (sub_seqs[:, chords_np[:, 2]].astype(np.int64) % 2)
                ).reshape(-1)
            else:
                xor_pos = chords_np[:, 0]
                xor_feats = _gather_chord_positions(xor_pos)
                xor_cats = chord_ids_flat * 32 + sub_seqs[:, xor_pos].astype(np.int64).reshape(-1)
                y_xor_chain = (
                    (sub_seqs[:, chords_np[:, 1]].astype(np.int64) % 2)
                    ^ (sub_seqs[:, chords_np[:, 2]].astype(np.int64) % 2)
                    ^ (sub_seqs[:, chords_np[:, 3]].astype(np.int64) % 2)
                ).reshape(-1)
            accs_xor = [
                _fit_oof_residualized_binary_probe(
                    xor_feats[tap_i],
                    y_xor_chain,
                    xor_cats,
                    chord_folds,
                    n_folds=eff_folds,
                    device=device,
                )
                for tap_i in range(n_taps)
            ]
            mh_block["3_hop_unbiased_xor"] = _unbiased_multihop_summary(accs_xor, layer_names)

    # 2) Residue burial R^2 probe
    burial_raw = _pick_first_key(
        bundle,
        ("burial_targets", "unseen_family_burial", "burial", "unseen_fold_burial"),
    )
    if burial_raw is not None and "burial" not in results:
        b_arr = np.asarray(burial_raw)[idx_uf].astype(np.float64, copy=False).reshape(-1)
        if b_arr.size == n_uf * seq_len:
            r2_by_layer: list[float] = []
            rho_by_layer: list[float] = []
            for tap in range(n_taps):
                oof_b = _fit_oof_ridge_per_group(
                    token_features(tap),
                    b_arr,
                    tok_folds,
                    n_folds=eff_folds,
                    device=device,
                )
                r2_by_layer.append(_safe_r2(b_arr, oof_b))
                rho_by_layer.append(_safe_spearman(b_arr, oof_b))
            results["burial"] = {
                "r2_by_layer": r2_by_layer,
                "spearman_by_layer": rho_by_layer,
                **_erasure_summary(r2_by_layer),
            }

    # 3) Long-range contact (|i - j| >= 24) pairwise probe
    contacts_raw = _pick_first_key(
        bundle,
        (
            "long_range_contacts",
            "unseen_family_contacts",
            "contact_maps",
            "unseen_family_contact_maps",
        ),
    )
    if contacts_raw is not None and "long_range_contacts" not in results:
        c_arr = np.asarray(contacts_raw)
        if c_arr.ndim == 3 and c_arr.shape[1] == seq_len and seq_len > 24:
            # Work in sampled-row coordinates, including when maps cover only a split prefix.
            contact_rows = np.flatnonzero(idx_uf < c_arr.shape[0])[:96]
            ii, jj = np.triu_indices(seq_len, k=24)
            # Subsample negative pairs deterministically per domain if needed for speed
            max_pairs_per_dom = 512
            if ii.size > max_pairs_per_dom:
                stride = max(1, ii.size // max_pairs_per_dom)
                ii_sub = ii[::stride][:max_pairs_per_dom]
                jj_sub = jj[::stride][:max_pairs_per_dom]
            else:
                ii_sub, jj_sub = ii, jj

            pair_folds = np.repeat(seq_folds[contact_rows], ii_sub.size)
            y_pairs = c_arr[idx_uf[contact_rows, None], ii_sub, jj_sub].astype(np.float64).reshape(-1)
            if int(y_pairs.sum()) > 0 and int((1.0 - y_pairs).sum()) > 0:
                auroc_by_layer: list[float] = []
                for tap in range(n_taps):
                    phi_parts: list[np.ndarray] = []
                    for d_i in contact_rows:
                        hd = hidden_by_seq[d_i][tap]
                        hi = hd[ii_sub]
                        hj = hd[jj_sub]
                        phi_parts.append(np.concatenate((hi * hj, np.abs(hi - hj)), axis=-1))
                    x_pairs = np.concatenate(phi_parts, axis=0)
                    oof_c = _fit_oof_ridge_per_group(
                        x_pairs,
                        y_pairs,
                        pair_folds,
                        n_folds=eff_folds,
                        device=device,
                    )
                    auroc_by_layer.append(_fast_binary_auroc(oof_c, y_pairs >= 0.5))
                results["long_range_contacts"] = {
                    "auroc_by_layer": auroc_by_layer,
                    **_erasure_summary(auroc_by_layer),
                }

    # 4) Synthetic Delta Delta G layerwise Ridge probe (trained on seen_family -> tested on unseen_family)
    if ddg_extracted is not None:
        tr_feats, tr_y, tr_groups, te_feats, te_y = ddg_extracted
        ddg_rho_by_layer: list[float] = []
        for tap in range(n_taps):
            fit = fit_ridge_svd_cv(
                tr_feats[tap],
                tr_y,
                tr_groups,
                lambdas=DEFAULT_RIDGE_LAMBDAS,
                n_cv_folds=5,
                device=device,
            )
            pred_te = te_feats[tap].astype(np.float64) @ fit["weights"] + float(fit["intercept"])
            ddg_rho_by_layer.append(_safe_spearman(pred_te, te_y))
        results["synthetic_ddg_probe"] = {
            "unseen_spearman_by_layer": ddg_rho_by_layer,
            **_erasure_summary(ddg_rho_by_layer),
        }

    results["wall_sec"] = float(time.perf_counter() - t0)
    return broadcast_object_from_rank0(results, is_distributed=ctx.is_distributed)


# --------------------------------------------------------------------------- #
# 5. Natural CATH/UniRef50 (2.1) Validation + Layerwise Geometry/ddG Probes
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_natural_layerwise_probes(
    model: torch.nn.Module,
    bundle: NaturalBundle,
    *,
    objective: str,
    batch_size: int = 64,
    precision: str = "bf16",
    max_variants_per_wt: int = 200,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Run closed-form Ridge layerwise probes on natural unseen-fold burial, LR contacts, & MegaScale ddG."""
    ctx = resolve_eval_dist_context(rank, world_size)
    t0 = time.perf_counter()
    arch_model = _unwrap_arch_model(model)
    device = next(arch_model.parameters()).device
    canon_obj = canonicalize_objective(objective)

    contact_domains = bundle.load_contacts()
    sequences = [str(d["sequence"]) for d in contact_domains]
    layer_names, hidden_by_dom = extract_architecture_layer_taps(
        model,
        sequences,
        objective=canon_obj,
        batch_size=batch_size,
        precision=precision,
        rank=ctx.rank,
        world_size=ctx.world_size,
    )
    n_taps = len(layer_names)
    d_model = int(arch_model.spec.d_model)
    fold_of = _assign_domain_folds(contact_domains, n_folds=5)
    eff_folds = max(fold_of) + 1

    # 1) Unseen-fold per-residue 3D burial coordination R^2 probe
    burial_targets_per_dom: list[np.ndarray] = []
    valid_res_masks: list[np.ndarray] = []
    for dom in contact_domains:
        L = len(str(dom["sequence"]))
        cb = np.asarray(dom["cb_coords"], dtype=np.float64)
        mask = np.asarray(dom["cb_mask"], dtype=np.bool_)
        dist_mat = np.linalg.norm(cb[:, None, :] - cb[None, :, :], axis=-1)
        idx_grid = np.arange(L)
        sep_ok = np.abs(idx_grid[:, None] - idx_grid[None, :]) >= 6
        valid_pair = mask[:, None] & mask[None, :] & sep_ok
        coord_num = ((dist_mat < CONTACT_DISTANCE_ANGSTROM) & valid_pair).sum(axis=-1).astype(np.float64)
        burial_targets_per_dom.append(coord_num[mask])
        valid_res_masks.append(mask)

    y_burial = np.concatenate(burial_targets_per_dom, axis=0)
    f_burial = np.concatenate(
        [np.full(int(m.sum()), fold_of[i], dtype=np.int64) for i, m in enumerate(valid_res_masks)],
        axis=0,
    )
    local_burial: list[tuple[int, float]] = []
    for tap in range(n_taps):
        if tap % ctx.world_size != ctx.rank:
            continue
        x_b = np.concatenate(
            [hidden_by_dom[i][tap][valid_res_masks[i]] for i in range(len(contact_domains))],
            axis=0,
        )
        oof_b = _fit_oof_ridge_per_group(x_b, y_burial, f_burial, n_folds=eff_folds, device=device)
        local_burial.append((tap, float(_safe_r2(y_burial, oof_b))))
    burial_r2_layers = [
        val for _, val in gather_indexed_objects(local_burial, is_distributed=ctx.is_distributed)
    ]

    # 2) Unseen-fold long-range (|i - j| >= 24) pairwise contact probe
    dom_pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for dom in contact_domains:
        L = len(str(dom["sequence"]))
        cb = np.asarray(dom["cb_coords"], dtype=np.float64)
        mask = np.asarray(dom["cb_mask"], dtype=np.bool_)
        if L <= 24:
            dom_pairs.append((np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)))
            continue
        ii, jj = np.triu_indices(L, k=24)
        vp = mask[ii] & mask[jj]
        ii, jj = ii[vp], jj[vp]
        lbl = (np.linalg.norm(cb[ii] - cb[jj], axis=-1) < CONTACT_DISTANCE_ANGSTROM).astype(np.float64)
        dom_pairs.append((ii, jj, lbl))

    feat_dim_pair = 2 * d_model
    local_lr: list[tuple[int, float]] = []
    for tap in range(n_taps):
        if tap % ctx.world_size != ctx.rank:
            continue
        folds_stats = [FoldSufficientStats.empty(feat_dim_pair) for _ in range(eff_folds)]
        for dom_i, (ii, jj, lbl) in enumerate(dom_pairs):
            if lbl.size == 0:
                continue
            ht = torch.from_numpy(hidden_by_dom[dom_i][tap]).to(device=device, dtype=torch.float32)
            phi = _build_pair_features_gpu_or_np(ht, ii, jj)
            st_batch = FoldSufficientStats.from_array_fast(
                phi.detach().cpu().numpy(), lbl, device=device
            )
            f_slot = folds_stats[fold_of[dom_i]]
            f_slot.n += st_batch.n
            f_slot.sum_x += st_batch.sum_x
            f_slot.gram_x += st_batch.gram_x
            f_slot.sum_xy += st_batch.sum_xy
            f_slot.sum_y += st_batch.sum_y
            f_slot.sum_y2 += st_batch.sum_y2

        fold_models = []
        for f_out in range(eff_folds):
            tr_f = [folds_stats[f] for f in range(eff_folds) if f != f_out and folds_stats[f].n > 0]
            if not tr_f:
                tr_f = [folds_stats[f_out]]
            fit = fit_ridge_from_stats_cv(tr_f, lambdas=DEFAULT_RIDGE_LAMBDAS, device=device)
            fold_models.append((fit["weights"], float(fit["intercept"])))

        dom_aurocs: list[float] = []
        for dom_i, (ii, jj, lbl) in enumerate(dom_pairs):
            if lbl.size == 0:
                continue
            dom = contact_domains[dom_i]
            L = len(str(dom["sequence"]))
            wf, bf = fold_models[fold_of[dom_i]]
            ht = torch.from_numpy(hidden_by_dom[dom_i][tap]).to(device=device, dtype=torch.float32)
            phi = _build_pair_features_gpu_or_np(ht, ii, jj).detach().cpu().numpy()
            sc = phi.astype(np.float64) @ wf + bf
            smat = np.zeros((L, L), dtype=np.float64)
            smat[ii, jj] = sc
            smat[jj, ii] = sc
            m24 = compute_contact_metrics_for_domain(
                smat,
                np.asarray(dom["cb_coords"], dtype=np.float32),
                np.asarray(dom["cb_mask"], dtype=np.bool_),
                min_sep=24,
            )
            if m24 is not None and math.isfinite(m24["auroc"]):
                dom_aurocs.append(float(m24["auroc"]))
        local_lr.append((tap, float(_safe_mean(dom_aurocs))))
    lr_auroc_layers = [
        val for _, val in gather_indexed_objects(local_lr, is_distributed=ctx.is_distributed)
    ]

    # 3) Compact MegaScale ddG OOD Ridge probe across taps
    ms_payload = bundle.load_megascale() or {}
    seen_doms = [d for d in ms_payload.get("domains", []) if d.get("stratum") == "seen_pool_natural"][:24]
    ood_doms = [
        d for d in ms_payload.get("domains", [])
        if d.get("stratum") in ("unseen_fold_natural", "de_novo_design")
    ][:24]

    def _collect_ms_split(doms: Sequence[Mapping[str, Any]]) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        costs: list[float] = []
        for dom in doms:
            vars_raw = dom["variants"]
            step = max(1, len(vars_raw) // max(1, int(max_variants_per_wt)))
            n_sel = len(vars_raw[::step][: int(max_variants_per_wt)])
            costs.append(float(n_sel * len(str(dom["wildtype"]))) if n_sel >= 3 else 0.0)

        my_dom_indices = lpt_partition_indices(costs, ctx.rank, ctx.world_size)
        local_dom_rows: list[tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        for d_idx in my_dom_indices:
            dom = doms[d_idx]
            wt_str = str(dom["wildtype"])
            wt_enc = encode_aa_sequence(wt_str)
            vars_raw = dom["variants"]
            step = max(1, len(vars_raw) // max(1, int(max_variants_per_wt)))
            sel_v = vars_raw[::step][: int(max_variants_per_wt)]
            if len(sel_v) < 3:
                continue
            _, wt_taps = extract_architecture_layer_taps(
                model,
                [wt_enc],
                objective=canon_obj,
                batch_size=1,
                precision=precision,
                rank=0,
                world_size=1,
            )
            mut_arrs: list[np.ndarray] = []
            pos_list: list[int] = []
            y_list: list[float] = []
            for v in sel_v:
                p_i = int(v[0])
                m_id = AA_TO_ID[str(v[2])]
                mc = wt_enc.copy()
                mc[p_i] = m_id
                mut_arrs.append(mc)
                pos_list.append(p_i)
                y_list.append(float(v[3]))
            _, mut_taps = extract_architecture_layer_taps(
                model,
                mut_arrs,
                objective=canon_obj,
                batch_size=batch_size,
                precision=precision,
                rank=0,
                world_size=1,
            )
            d_mats_3d = np.stack(
                [
                    np.stack(
                        [
                            mut_taps[k][tap][pos_list[k]] - wt_taps[0][tap][pos_list[k]]
                            for k in range(len(sel_v))
                        ],
                        axis=0,
                    )
                    for tap in range(n_taps)
                ],
                axis=0,
            )
            local_dom_rows.append(
                (
                    d_idx,
                    (
                        d_mats_3d,
                        np.asarray(y_list, dtype=np.float64),
                        np.full(len(sel_v), d_idx, dtype=np.int64),
                    ),
                )
            )

        merged_doms = gather_indexed_objects(local_dom_rows, is_distributed=ctx.is_distributed)
        if not merged_doms:
            return [], np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
        feats_taps = [
            np.concatenate([payload[0][tap] for _, payload in merged_doms], axis=0)
            for tap in range(n_taps)
        ]
        ys_all = np.concatenate([payload[1] for _, payload in merged_doms], axis=0)
        gids_all = np.concatenate([payload[2] for _, payload in merged_doms], axis=0)
        return feats_taps, ys_all, gids_all

    ms_rho_layers: list[float] = []
    if seen_doms and ood_doms:
        tr_f, tr_y, tr_g = _collect_ms_split(seen_doms)
        te_f, te_y, te_g = _collect_ms_split(ood_doms)
        if tr_y.size > 0 and te_y.size > 0:
            local_ms: list[tuple[int, float]] = []
            for tap in range(n_taps):
                if tap % ctx.world_size != ctx.rank:
                    continue
                fit = fit_ridge_svd_cv(
                    tr_f[tap], tr_y, tr_g, lambdas=DEFAULT_RIDGE_LAMBDAS, n_cv_folds=5, device=device
                )
                preds = te_f[tap].astype(np.float64) @ fit["weights"] + float(fit["intercept"])
                wt_rhos = [
                    _safe_spearman(preds[te_g == g], te_y[te_g == g])
                    for g in sorted(set(te_g.tolist()))
                    if int((te_g == g).sum()) >= 3
                ]
                local_ms.append((tap, float(_safe_mean(wt_rhos))))
            ms_rho_layers = [
                val for _, val in gather_indexed_objects(local_ms, is_distributed=ctx.is_distributed)
            ]

    return {
        "objective": canon_obj,
        "paradigm_display": objective_display_name(canon_obj),
        "layer_names": layer_names,
        "burial": {
            "r2_by_layer": burial_r2_layers,
            **_erasure_summary(burial_r2_layers),
        },
        "long_range_contacts_sep_ge_24": {
            "auroc_by_layer": lr_auroc_layers,
            **_erasure_summary(lr_auroc_layers),
        },
        "megascale_ood_ddg": {
            "spearman_by_layer": ms_rho_layers,
            **_erasure_summary(ms_rho_layers),
        },
        "wall_sec": float(time.perf_counter() - t0),
    }


def evaluate_natural_pool(
    model: torch.nn.Module,
    bundle: NaturalBundle,
    arm_id: str,
    *,
    objective: str,
    batch_size: int = 128,
    precision: str = "bf16",
    mask_rate: float | None = None,
    eval_temperature_calibration: bool = True,
    eval_downstream: bool = True,
    eval_proteingym_full: bool = False,
    eval_layerwise_probes: bool = False,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate natural CATH/UniRef50 3-tier bits + Delta_cal + downstream + optional layerwise probes."""
    ctx = resolve_eval_dist_context(rank, world_size)
    arch_model = _unwrap_arch_model(model)
    device = next(arch_model.parameters()).device
    param_counts = count_architecture_parameters(arch_model)
    canon_obj = canonicalize_objective(objective)

    arm_splits = bundle.load_arm_splits(arm_id)
    train_eval_store = arm_splits["eval_train_sub"]
    uh_store = arm_splits["eval_unseen_homolog"]
    uf_store = arm_splits["eval_unseen_fold"]

    _prime_attnres_eval_stats_ddp(arch_model, max_batches=16)
    try:
        three_tier = evaluate_three_tier_bits(
            model,
            train_sub_store=train_eval_store,
            unseen_homolog_store=uh_store,
            unseen_fold_store=uf_store,
            objective=canon_obj,
            batch_size=batch_size,
            precision=precision,
            loo_probes=4,
            mask_rate=mask_rate,
            eval_temperature_calibration=eval_temperature_calibration,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
    finally:
        _sync_attnres_eval_stats(
            arch_model,
            device=device,
            is_distributed=ctx.is_distributed,
        )
        arch_model.freeze_attnres_eval_stats()
    nat = three_tier["native"]
    l_f = float(nat.get("L_F", nat.get("H_unseen_fold")))
    h_uf_cal = float(nat.get("L_F_cal", nat.get("H_unseen_fold_cal", l_f)))

    out: dict[str, Any] = {
        "pool_type": "natural",
        "arm_id": arm_id,
        "three_tier_bits": three_tier,
        "H_unseen_fold": l_f,
        "H_unseen_fold_cal": h_uf_cal,
        "Delta_cal": float(nat.get("Delta_cal", 0.0)),
        "optimal_temperature": float(nat.get("optimal_temperature_unseen_fold", 1.0)),
        "delta_h_global": float(nat["delta_h_global"]),
        "delta_h_global_cal": float(LOG2_20 - h_uf_cal),
        "delta_h_cluster": float(nat["delta_h_cluster"]),
        "delta_h_instance": float(nat["delta_h_instance"]),
        "P_core": int(param_counts["n_params_core"]),
        "P_active_core": int(param_counts["n_params_active_core"]),
        "P_sparse_moe": int(param_counts["n_params_sparse_moe"]),
        "P_total": int(param_counts["n_params_non_embedding_total"]),
    }

    if eval_downstream:
        downstream: dict[str, Any] = {}
        ms_data = bundle.load_megascale()
        if ms_data is not None:
            downstream["megascale_ddg"] = evaluate_megascale_ddg(
                model,
                ms_data,
                objective=canon_obj,
                batch_size=min(256, batch_size * 2),
                precision=precision,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        pg_data = bundle.load_proteingym()
        if pg_data is not None:
            downstream["proteingym"] = evaluate_proteingym_substitutions(
                model,
                pg_data,
                objective=canon_obj,
                milestone_only=not eval_proteingym_full,
                batch_size=min(256, batch_size * 2),
                precision=precision,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        ct_doms = bundle.load_contacts()
        if ct_doms:
            downstream["unseen_fold_contacts"] = evaluate_unseen_fold_contacts(
                model,
                ct_doms,
                objective=canon_obj,
                batch_size=min(256, batch_size * 2),
                precision=precision,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        out["downstream"] = downstream

    if eval_layerwise_probes:
        out["layerwise_probes"] = evaluate_natural_layerwise_probes(
            model,
            bundle,
            objective=canon_obj,
            batch_size=min(64, batch_size),
            precision=precision,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )

    return out


__all__ = [
    "SyntheticPoolSlice",
    "build_mini_synthetic_fixture",
    "compute_temperature_calibrated_bits",
    "evaluate_natural_layerwise_probes",
    "evaluate_natural_pool",
    "evaluate_pure_random_capacity",
    "evaluate_synthetic_layerwise_probes",
    "evaluate_synthetic_pool",
    "extract_architecture_layer_taps",
    "load_synthetic_pool_slice",
    "resolve_synthetic_pool_dir",
    "score_synthetic_ddg_zeroshot",
]
