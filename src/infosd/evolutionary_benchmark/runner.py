"""Full Section 2.4 Explicit Evolutionary Information Benchmark runner & aggregator.

Evaluates Profile, Regularized Potts (Full Pairwise + 3D Contact-Sparse), and GEMME on:
  1. ``p2_m4096_M_sweep``: All 7 M-tiers (M64..M4096) of ``p2_m4096_bundle`` + unseen_fold control.
  2. ``stage2_large_25m``: ``M256`` (depth ~451) and ``M2372_all_cath`` (2,372 families) + unseen_fold control.
  3. ``p2_uniref50_240m_depth_strata``: Natural power-law depths (up to N_m = 3,073) across 6 depth bins
     + exact ``Gbit / Tbit`` scaling extrapolation across ``M`` anchoring Section 3.1.
  4. ``contact_sparse_vs_full_potts``: 3D-structure-equipped held-out families matched to ``data/alphafold/``
     comparing Full Pairwise Potts (``19L + L(L-1)/2 * 361``) vs Contact-Sparse Potts (``|i-j|>=6, d_CB<8A``,
     ``19L + |E_contact| * 361``).
  5. ``dms_megascale_mutation_comparison``: Zero-shot mutation ``Spearman rho`` (Profile vs GEMME vs Potts
     vs Section 2.1 ``AR/MLM/MDM``) on overlapping ProteinGym DMS & MegaScale ddG families, plus
     concordance cross-check against official frozen ``GEMME`` / ``plmc`` matrices where available.
"""
from __future__ import annotations

import gzip
import json
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

from ..core.io import write_json_with_sha256
from ..supply_demand.spec import LOG2_20, VOCAB_AA
from .alignment import (
    AlignedFamilyMSA,
    build_afdb_accession_index,
    build_query_anchored_msas_diamond,
    compute_sequence_weights_torch,
    decode_packed_sequences,
    encode_aa_int8,
    load_domain_gemme_matrix,
    resolve_contact_mask_for_msa,
)
from .models import (
    DEFAULT_POTTS_LAMBDA_H,
    DEFAULT_POTTS_LAMBDA_SCALE_GRID,
    DEFAULT_PROFILE_ALPHA_GRID,
    compute_background_aa_probs,
    cross_validate_potts_lambda_scale,
    cross_validate_profile_alpha,
    evaluate_logits_bits_and_cal,
    evaluate_potts_pll_logits,
    fit_gemme_from_msa,
    fit_potts_pll_torch,
    fit_profile_from_msa,
    score_mutations_gemme,
    score_mutations_potts,
    score_mutations_profile,
)
from ..core.notation import load_infosd_json

EXPLICIT_EVOLUTIONARY_BENCHMARK_SCHEMA = "s2_4_explicit_evolutionary_benchmark_v1"

DEPTH_BINS: tuple[tuple[str, int, int], ...] = (
    ("depth_0", 0, 0),
    ("depth_1_4", 1, 4),
    ("depth_5_19", 5, 19),
    ("depth_20_49", 20, 49),
    ("depth_50_199", 50, 199),
    ("depth_200_plus", 200, 10_000_000),
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_spearman(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    if int(mask.sum()) < 3:
        return float("nan")
    if float(np.std(xa[mask])) == 0.0 or float(np.std(ya[mask])) == 0.0:
        return 0.0
    val = float(spearmanr(xa[mask], ya[mask]).statistic)
    return val if math.isfinite(val) else 0.0


def _depth_bin_of(depth: int) -> str:
    for name, lo, hi in DEPTH_BINS:
        if lo <= int(depth) <= hi:
            return name
    return "depth_200_plus"


def _select_potts_subset_indices(
    msas: Sequence[AlignedFamilyMSA],
    *,
    max_families: int,
    min_depth: int = 5,
    max_seq_len: int = 384,
    stratify_by_depth: bool = False,
    seed: int = 20261129,
) -> list[int]:
    """Select deterministic subset of held-out queries for GPU Potts PLL fitting."""
    rng = np.random.default_rng(seed)
    eligible = [
        i
        for i, m in enumerate(msas)
        if m.depth >= int(min_depth) and 20 <= m.length <= int(max_seq_len)
    ]
    if len(eligible) <= int(max_families):
        return eligible

    if not stratify_by_depth:
        # Spread across depths cleanly by sorting on (depth, query_id) then uniform stride
        eligible.sort(key=lambda i: (msas[i].depth, msas[i].query_id))
        pick = np.linspace(0, len(eligible) - 1, int(max_families), dtype=int)
        return sorted({eligible[int(p)] for p in pick})

    by_bin: dict[str, list[int]] = defaultdict(list)
    for i in eligible:
        by_bin[_depth_bin_of(msas[i].depth)].append(i)
    non_empty = [b for b in [x[0] for x in DEPTH_BINS] if by_bin[b]]
    per_bin = max(1, int(max_families) // max(1, len(non_empty)))
    chosen: list[int] = []
    leftover: list[int] = []
    for b in non_empty:
        pool = list(by_bin[b])
        rng.shuffle(pool)
        chosen.extend(pool[:per_bin])
        leftover.extend(pool[per_bin:])
    if len(chosen) < int(max_families) and leftover:
        rng.shuffle(leftover)
        chosen.extend(leftover[: int(max_families) - len(chosen)])
    return sorted(set(chosen))


def _compute_param_efficiency_metrics(
    *,
    delta_h_cal: float,
    delta_h_cluster: float,
    mean_length: float,
    mean_params_per_family: float,
    mean_train_depth_per_family: float,
    realized_M: int,
) -> dict[str, float]:
    """Compute exact per-family parameter count, bits/param efficiency, and Gbit scaling."""
    bits_per_seq = float(delta_h_cal * mean_length) if math.isfinite(delta_h_cal) else float("nan")
    spec_bits_per_seq = float(delta_h_cluster * mean_length) if math.isfinite(delta_h_cluster) else float("nan")
    bits_per_param_1seq = (
        float(spec_bits_per_seq / mean_params_per_family)
        if mean_params_per_family > 0 and math.isfinite(spec_bits_per_seq)
        else float("nan")
    )
    corpus_spec_bits_per_family = (
        float(spec_bits_per_seq * mean_train_depth_per_family)
        if math.isfinite(spec_bits_per_seq)
        else float("nan")
    )
    corpus_bits_per_param = (
        float(corpus_spec_bits_per_family / mean_params_per_family)
        if mean_params_per_family > 0 and math.isfinite(corpus_spec_bits_per_family)
        else float("nan")
    )
    total_params_at_M = float(realized_M * mean_params_per_family)
    # Explicit storage cost at 16-bit / 32-bit float precision (in Gbit) and MDL empirical K_cluster
    explicit_storage_fp16_gbit = total_params_at_M * 16.0 / 1e9
    explicit_storage_fp32_gbit = total_params_at_M * 32.0 / 1e9
    # MDL information capacity across M families at 1.0 bit/param reference & empirical per-seq gain
    corpus_k_cluster_gbit_at_M = (
        float(realized_M * corpus_spec_bits_per_family / 1e9)
        if math.isfinite(corpus_spec_bits_per_family)
        else float("nan")
    )
    return {
        "mean_length": float(mean_length),
        "mean_params_per_family": float(mean_params_per_family),
        "total_params_at_M": total_params_at_M,
        "explicit_storage_fp16_gbit_at_M": explicit_storage_fp16_gbit,
        "explicit_storage_fp32_gbit_at_M": explicit_storage_fp32_gbit,
        "spec_bits_per_seq": spec_bits_per_seq,
        "total_bits_per_seq": bits_per_seq,
        "spec_bits_per_param_single_seq": bits_per_param_1seq,
        "corpus_spec_bits_per_param": corpus_bits_per_param,
        "corpus_k_cluster_gbit_at_M": corpus_k_cluster_gbit_at_M,
    }


def _evaluate_arm_explicit_models(
    *,
    arm_label: str,
    bundle_dir: Path,
    arm_id: str,
    diamond_bin: Path,
    device: torch.device,
    max_uh_eval: int = 1024,
    max_uf_eval: int = 512,
    max_potts_families: int = 96,
    potts_max_iter: int = 70,
    max_hits_per_query: int = 512,
    threads: int = 16,
    stratify_potts_by_depth: bool = False,
    seed: int = 20261129,
    cache_dir: Path | None = None,
) -> tuple[dict[str, Any], list[AlignedFamilyMSA], np.ndarray]:
    """Evaluate Profile, Full Potts PLL, and GEMME on one Section 2.1 arm (+ unseen_fold control)."""
    t0 = time.perf_counter()
    splits_dir = bundle_dir / "splits"
    bmanifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    arm_meta = (bmanifest.get("arms") or {}).get(arm_id) or {}
    realized_M = int(arm_meta.get("realized_families") or 0)
    mean_train_depth = float(arm_meta.get("mean_depth") or 1.0)

    train_npz = splits_dir / str((arm_meta.get("train") or {}).get("file") or f"train_{arm_id}.npz")
    uh_npz = splits_dir / str(
        (arm_meta.get("eval_unseen_homolog") or {}).get("file") or f"eval_unseen_homolog_{arm_id}.npz"
    )
    uf_npz = splits_dir / "eval_unseen_fold.npz"

    tr_ids, tr_seqs, _, _ = decode_packed_sequences(train_npz)
    uh_ids, uh_seqs, uh_ch, uh_ct = decode_packed_sequences(uh_npz)
    uf_ids, uf_seqs, uf_ch, uf_ct = decode_packed_sequences(uf_npz)

    # Background AA distribution strictly from training sequences (subsampled up to 100k for speed)
    bg_sample = tr_seqs if len(tr_seqs) <= 100_000 else tr_seqs[:: max(1, len(tr_seqs) // 100_000)]
    bg_probs = compute_background_aa_probs(bg_sample)
    log_bg = np.log(np.clip(bg_probs, 1e-12, 1.0))
    h_bg_bits = float(-(bg_probs * np.log2(np.clip(bg_probs, 1e-12, 1.0))).sum())

    uh_queries = list(zip(uh_ids[:max_uh_eval], uh_seqs[:max_uh_eval], uh_ch[:max_uh_eval], uh_ct[:max_uh_eval]))
    uf_queries = list(zip(uf_ids[:max_uf_eval], uf_seqs[:max_uf_eval], uf_ch[:max_uf_eval], uf_ct[:max_uf_eval]))
    train_records = list(zip(tr_ids, tr_seqs))

    db_cache = (cache_dir / f"{bundle_dir.name}_{arm_id}_train") if cache_dir is not None else None
    all_queries = uh_queries + uf_queries
    all_msas = build_query_anchored_msas_diamond(
        all_queries,
        train_records,
        diamond_bin=diamond_bin,
        max_hits_per_query=max_hits_per_query,
        evalue=1e-3,
        min_query_coverage=0.50,
        sensitivity="sensitive",
        threads=threads,
        exclude_exact_sequence_matches=True,
        db_cache_path=db_cache,
    )
    uh_msas = all_msas[: len(uh_queries)]
    uf_msas = all_msas[len(uh_queries) :]

    # Compute 80%-identity sequence weights on GPU for every MSA
    uh_weights: list[np.ndarray] = []
    uh_neffs: list[float] = []
    for m in uh_msas:
        w, neff = compute_sequence_weights_torch(m.msa_rows, device=device)
        uh_weights.append(w)
        uh_neffs.append(neff)

    uf_weights: list[np.ndarray] = []
    for m in uf_msas:
        w, _ = compute_sequence_weights_torch(m.msa_rows, device=device)
        uf_weights.append(w)

    # 1. Cross-validate Profile Dirichlet alpha strictly on seen-family training homologs
    cv_pool = [(m.msa_rows, w) for m, w in zip(uh_msas, uh_weights) if m.depth >= 5][:128]
    best_alpha, alpha_cv_curve = cross_validate_profile_alpha(
        cv_pool,
        bg_probs,
        alpha_grid=DEFAULT_PROFILE_ALPHA_GRID,
        seed=seed,
    )

    # Fit Profile & GEMME on ALL unseen_homolog + unseen_fold queries
    prof_uh_logits: list[np.ndarray] = []
    prof_uh_targets: list[np.ndarray] = []
    prof_uh_cov_masks: list[np.ndarray] = []
    gemme_uh_logits: list[np.ndarray] = []
    prof_uf_logits: list[np.ndarray] = []
    prof_uf_targets: list[np.ndarray] = []
    gemme_uf_logits: list[np.ndarray] = []
    bg_uh_logits: list[np.ndarray] = []
    bg_uf_logits: list[np.ndarray] = []

    uh_per_seq_meta: list[dict[str, Any]] = []
    for m, w, neff in zip(uh_msas, uh_weights, uh_neffs):
        tg = encode_aa_int8(m.query_seq)
        pf = fit_profile_from_msa(m.msa_rows, w, bg_probs, alpha=best_alpha)
        gm = fit_gemme_from_msa(m.msa_rows, w, bg_probs, reference_seq=None)
        cov_mask = pf.col_weights > 0.0
        prof_uh_logits.append(pf.log_probs)
        prof_uh_targets.append(tg)
        prof_uh_cov_masks.append(cov_mask)
        gemme_uh_logits.append(gm.combined_scores)
        bg_uh_logits.append(np.broadcast_to(log_bg[None, :], (m.length, VOCAB_AA)))
        uh_per_seq_meta.append(
            {
                "query_id": m.query_id,
                "cath_h": m.cath_h,
                "length": m.length,
                "depth": m.depth,
                "neff": neff,
                "covered_frac": float(cov_mask.mean()) if m.length > 0 else 0.0,
                "p_profile": pf.n_params,
                "p_gemme": gm.n_params,
            }
        )

    for m, w in zip(uf_msas, uf_weights):
        tg = encode_aa_int8(m.query_seq)
        pf = fit_profile_from_msa(m.msa_rows, w, bg_probs, alpha=best_alpha)
        gm = fit_gemme_from_msa(m.msa_rows, w, bg_probs, reference_seq=None)
        prof_uf_logits.append(pf.log_probs)
        prof_uf_targets.append(tg)
        gemme_uf_logits.append(gm.combined_scores)
        bg_uf_logits.append(np.broadcast_to(log_bg[None, :], (m.length, VOCAB_AA)))

    # Calibrate GEMME scalar softmax temperature strictly on held-out training rows (never eval!)
    gemme_cal_lg: list[np.ndarray] = []
    gemme_cal_tg: list[np.ndarray] = []
    rng_g = np.random.default_rng(seed + 101)
    for m, w in zip(uh_msas, uh_weights):
        if m.depth < 8 or len(gemme_cal_lg) >= 48:
            continue
        perm = rng_g.permutation(m.depth)
        n_val = max(1, min(5, m.depth // 5))
        tr_i, val_i = perm[n_val:], perm[:n_val]
        gm_tr = fit_gemme_from_msa(m.msa_rows[tr_i], w[tr_i], bg_probs, reference_seq=None)
        for vi in val_i:
            row = m.msa_rows[vi]
            vm = row < VOCAB_AA
            if np.any(vm):
                gemme_cal_lg.append(gm_tr.combined_scores[vm])
                gemme_cal_tg.append(row[vm])
    if gemme_cal_lg:
        g_tr_cal = evaluate_logits_bits_and_cal(gemme_cal_lg, gemme_cal_tg)
        gemme_train_temp = float(g_tr_cal["optimal_temperature"])
        if not math.isfinite(gemme_train_temp) or gemme_train_temp <= 0.0:
            gemme_train_temp = 1.0
    else:
        gemme_train_temp = 1.0

    gemme_uh_scaled = [lg / gemme_train_temp for lg in gemme_uh_logits]
    gemme_uf_scaled = [lg / gemme_train_temp for lg in gemme_uf_logits]

    # Aggregate full-sequence and covered-column-only metrics for Profile, GEMME, and Background
    bg_uh_eval = evaluate_logits_bits_and_cal(bg_uh_logits, prof_uh_targets)
    bg_uf_eval = evaluate_logits_bits_and_cal(bg_uf_logits, prof_uf_targets)
    prof_uh_eval = evaluate_logits_bits_and_cal(prof_uh_logits, prof_uh_targets)
    prof_uh_cov_eval = evaluate_logits_bits_and_cal(prof_uh_logits, prof_uh_targets, mask_list=prof_uh_cov_masks)
    prof_uf_eval = evaluate_logits_bits_and_cal(prof_uf_logits, prof_uf_targets)
    gemme_uh_eval = evaluate_logits_bits_and_cal(gemme_uh_scaled, prof_uh_targets)
    gemme_uh_cov_eval = evaluate_logits_bits_and_cal(gemme_uh_scaled, prof_uh_targets, mask_list=prof_uh_cov_masks)
    gemme_uf_eval = evaluate_logits_bits_and_cal(gemme_uf_scaled, prof_uf_targets)

    # 2. Regularized Full Pairwise Potts PLL on GPU across stratified subset of families
    potts_indices = _select_potts_subset_indices(
        uh_msas,
        max_families=max_potts_families,
        min_depth=3,
        stratify_by_depth=stratify_potts_by_depth,
        seed=seed + 17,
    )
    # Cross-validate Potts lambda_scale strictly on held-out training rows from deep families
    potts_cv_pool = [
        (uh_msas[i].msa_rows, uh_weights[i], None)
        for i in potts_indices
        if uh_msas[i].depth >= 20
    ][:12]
    if potts_cv_pool:
        best_lambda_scale, potts_cv_curve = cross_validate_potts_lambda_scale(
            potts_cv_pool,
            bg_probs,
            lambda_scale_grid=DEFAULT_POTTS_LAMBDA_SCALE_GRID,
            lambda_h=DEFAULT_POTTS_LAMBDA_H,
            max_iter=50,
            seed=seed + 31,
            device=device,
        )
    else:
        best_lambda_scale = 0.20
        potts_cv_curve = {"0.2": float("nan")}

    potts_lg_sub: list[np.ndarray] = []
    prof_lg_sub: list[np.ndarray] = []
    gemme_lg_sub: list[np.ndarray] = []
    tg_sub: list[np.ndarray] = []
    cov_sub: list[np.ndarray] = []
    potts_records: list[dict[str, Any]] = []
    n_converged = 0

    for idx in potts_indices:
        m = uh_msas[idx]
        w = uh_weights[idx]
        fit = fit_potts_pll_torch(
            m.msa_rows,
            w,
            bg_probs,
            contact_mask=None,
            lambda_h=DEFAULT_POTTS_LAMBDA_H,
            lambda_scale=best_lambda_scale,
            max_iter=potts_max_iter,
            device=device,
        )
        if fit.converged:
            n_converged += 1
        p_lg = evaluate_potts_pll_logits(fit, m.query_seq)
        tg = prof_uh_targets[idx]
        cm = prof_uh_cov_masks[idx]
        potts_lg_sub.append(p_lg)
        prof_lg_sub.append(prof_uh_logits[idx])
        gemme_lg_sub.append(gemme_uh_scaled[idx])
        tg_sub.append(tg)
        cov_sub.append(cm)

        # Per-family individual metrics (for depth-stratum breakdown!)
        ev_prof = evaluate_logits_bits_and_cal(prof_uh_logits[idx], tg)
        ev_potts = evaluate_logits_bits_and_cal(p_lg, tg)
        ev_gemme = evaluate_logits_bits_and_cal(gemme_uh_scaled[idx], tg)
        ev_prof_cov = evaluate_logits_bits_and_cal(prof_uh_logits[idx], tg, mask_list=cm)
        ev_potts_cov = evaluate_logits_bits_and_cal(p_lg, tg, mask_list=cm)
        potts_records.append(
            {
                "query_id": m.query_id,
                "cath_h": m.cath_h,
                "length": m.length,
                "depth": m.depth,
                "depth_bin": _depth_bin_of(m.depth),
                "neff": fit.neff,
                "covered_frac": float(cm.mean()) if m.length > 0 else 0.0,
                "p_profile": int((VOCAB_AA - 1) * m.length),
                "p_potts_full": int(fit.n_params),
                "p_gemme": int(VOCAB_AA * m.length),
                "converged": fit.converged,
                "grad_norm": fit.grad_norm,
                "H_profile_cal": ev_prof["H_cal"],
                "H_potts_raw": ev_potts["H_raw"],
                "H_potts_cal": ev_potts["H_cal"],
                "Delta_cal_potts": ev_potts["Delta_cal"],
                "H_gemme_cal": ev_gemme["H_cal"],
                "delta_h_pair_fullseq": float(ev_prof["H_cal"] - ev_potts["H_cal"]),
                "delta_h_pair_covered": float(ev_prof_cov["H_cal"] - ev_potts_cov["H_cal"])
                if math.isfinite(ev_prof_cov["H_cal"]) and math.isfinite(ev_potts_cov["H_cal"])
                else float("nan"),
            }
        )

    potts_sub_eval = evaluate_logits_bits_and_cal(potts_lg_sub, tg_sub)
    potts_sub_cov_eval = evaluate_logits_bits_and_cal(potts_lg_sub, tg_sub, mask_list=cov_sub)
    prof_sub_eval = evaluate_logits_bits_and_cal(prof_lg_sub, tg_sub)
    prof_sub_cov_eval = evaluate_logits_bits_and_cal(prof_lg_sub, tg_sub, mask_list=cov_sub)
    gemme_sub_eval = evaluate_logits_bits_and_cal(gemme_lg_sub, tg_sub)

    # Depth-stratum breakdown across ALL unseen_homolog (Profile & GEMME) and Potts subset
    by_depth_bin: dict[str, Any] = {}
    for bin_name, lo, hi in DEPTH_BINS:
        b_idx = [i for i, m in enumerate(uh_msas) if lo <= m.depth <= hi]
        if not b_idx:
            continue
        b_prof = evaluate_logits_bits_and_cal(
            [prof_uh_logits[i] for i in b_idx], [prof_uh_targets[i] for i in b_idx]
        )
        b_gemme = evaluate_logits_bits_and_cal(
            [gemme_uh_scaled[i] for i in b_idx], [prof_uh_targets[i] for i in b_idx]
        )
        p_pos = [pos for pos, r in enumerate(potts_records) if r["depth_bin"] == bin_name]
        if p_pos:
            b_potts = evaluate_logits_bits_and_cal(
                [potts_lg_sub[p] for p in p_pos], [tg_sub[p] for p in p_pos]
            )
            b_prof_p = evaluate_logits_bits_and_cal(
                [prof_lg_sub[p] for p in p_pos], [tg_sub[p] for p in p_pos]
            )
            b_potts_cov = evaluate_logits_bits_and_cal(
                [potts_lg_sub[p] for p in p_pos], [tg_sub[p] for p in p_pos], mask_list=[cov_sub[p] for p in p_pos]
            )
            b_prof_p_cov = evaluate_logits_bits_and_cal(
                [prof_lg_sub[p] for p in p_pos], [tg_sub[p] for p in p_pos], mask_list=[cov_sub[p] for p in p_pos]
            )
            potts_bin_block: dict[str, Any] | None = {
                "n_families": len(p_pos),
                "mean_neff": float(np.mean([potts_records[p]["neff"] for p in p_pos])),
                "H_profile_cal": b_prof_p["H_cal"],
                "H_potts_raw": b_potts["H_raw"],
                "H_potts_cal": b_potts["H_cal"],
                "Delta_cal_potts": b_potts["Delta_cal"],
                "delta_h_potts_cal": b_potts["delta_h_cal"],
                "delta_h_pair_fullseq": float(b_prof_p["H_cal"] - b_potts["H_cal"]),
                "delta_h_pair_covered": float(b_prof_p_cov["H_cal"] - b_potts_cov["H_cal"]),
            }
        else:
            potts_bin_block = None

        by_depth_bin[bin_name] = {
            "n_sequences": len(b_idx),
            "mean_depth": float(np.mean([uh_msas[i].depth for i in b_idx])),
            "mean_neff": float(np.mean([uh_neffs[i] for i in b_idx])),
            "mean_covered_frac": float(np.mean([uh_per_seq_meta[i]["covered_frac"] for i in b_idx])),
            "profile": b_prof,
            "gemme": b_gemme,
            "potts_subset": potts_bin_block,
        }

    mean_len_all = float(np.mean([m.length for m in uh_msas])) if uh_msas else 0.0
    mean_len_potts = float(np.mean([uh_msas[i].length for i in potts_indices])) if potts_indices else mean_len_all
    mean_p_profile = float(np.mean([r["p_profile"] for r in uh_per_seq_meta])) if uh_per_seq_meta else 0.0
    mean_p_gemme = float(np.mean([r["p_gemme"] for r in uh_per_seq_meta])) if uh_per_seq_meta else 0.0
    mean_p_potts = (
        float(np.mean([r["p_potts_full"] for r in potts_records]))
        if potts_records
        else float(19 * mean_len_potts + (mean_len_potts * (mean_len_potts - 1) / 2) * 361)
    )

    dh_cluster_profile_all = float(prof_uf_eval["H_cal"] - prof_uh_eval["H_cal"])
    dh_cluster_gemme_all = float(gemme_uf_eval["H_cal"] - gemme_uh_eval["H_cal"])
    dh_cluster_potts_sub = float(prof_uf_eval["H_cal"] - potts_sub_eval["H_cal"]) if potts_records else float("nan")
    dh_pair_sub = float(prof_sub_eval["H_cal"] - potts_sub_eval["H_cal"]) if potts_records else float("nan")
    dh_pair_sub_cov = (
        float(prof_sub_cov_eval["H_cal"] - potts_sub_cov_eval["H_cal"]) if potts_records else float("nan")
    )

    result = {
        "arm_label": arm_label,
        "bundle": bundle_dir.name,
        "arm_id": arm_id,
        "realized_M": realized_M,
        "mean_train_depth_per_family": mean_train_depth,
        "n_train_sequences": len(tr_seqs),
        "n_uh_evaluated": len(uh_msas),
        "n_uf_evaluated": len(uf_msas),
        "uh_alignment_hit_rate": float(np.mean([m.depth > 0 for m in uh_msas])) if uh_msas else 0.0,
        "uf_alignment_hit_rate": float(np.mean([m.depth > 0 for m in uf_msas])) if uf_msas else 0.0,
        "uh_median_aligned_depth": float(np.median([m.depth for m in uh_msas])) if uh_msas else 0.0,
        "uh_mean_neff": float(np.mean(uh_neffs)) if uh_neffs else 0.0,
        "uh_mean_covered_frac": float(np.mean([r["covered_frac"] for r in uh_per_seq_meta])) if uh_per_seq_meta else 0.0,
        "background_1gram_entropy_bits": h_bg_bits,
        "background_eval": {"unseen_homolog": bg_uh_eval, "unseen_fold": bg_uf_eval},
        "profile": {
            "cv_alpha": best_alpha,
            "cv_alpha_curve_bits": alpha_cv_curve,
            "unseen_homolog_fullseq": prof_uh_eval,
            "unseen_homolog_covered_cols": prof_uh_cov_eval,
            "unseen_fold_control": prof_uf_eval,
            "delta_h_cluster_cal": dh_cluster_profile_all,
            "param_efficiency": _compute_param_efficiency_metrics(
                delta_h_cal=prof_uh_eval["delta_h_cal"],
                delta_h_cluster=dh_cluster_profile_all,
                mean_length=mean_len_all,
                mean_params_per_family=mean_p_profile,
                mean_train_depth_per_family=mean_train_depth,
                realized_M=realized_M,
            ),
        },
        "gemme": {
            "train_calibrated_temperature": gemme_train_temp,
            "unseen_homolog_fullseq": gemme_uh_eval,
            "unseen_homolog_covered_cols": gemme_uh_cov_eval,
            "unseen_fold_control": gemme_uf_eval,
            "delta_h_cluster_cal": dh_cluster_gemme_all,
            "param_efficiency": _compute_param_efficiency_metrics(
                delta_h_cal=gemme_uh_eval["delta_h_cal"],
                delta_h_cluster=dh_cluster_gemme_all,
                mean_length=mean_len_all,
                mean_params_per_family=mean_p_gemme,
                mean_train_depth_per_family=mean_train_depth,
                realized_M=realized_M,
            ),
        },
        "potts_full_subset": {
            "n_families": len(potts_records),
            "n_converged": n_converged,
            "convergence_rate": float(n_converged / max(1, len(potts_records))),
            "cv_lambda_scale": best_lambda_scale,
            "cv_lambda_curve_bits": potts_cv_curve,
            "mean_depth": float(np.mean([r["depth"] for r in potts_records])) if potts_records else 0.0,
            "mean_neff": float(np.mean([r["neff"] for r in potts_records])) if potts_records else 0.0,
            "matched_profile_fullseq": prof_sub_eval,
            "matched_profile_covered_cols": prof_sub_cov_eval,
            "matched_gemme_fullseq": gemme_sub_eval,
            "potts_fullseq": potts_sub_eval,
            "potts_covered_cols": potts_sub_cov_eval,
            "delta_h_pair_fullseq": dh_pair_sub,
            "delta_h_pair_covered_cols": dh_pair_sub_cov,
            "delta_h_cluster_cal": dh_cluster_potts_sub,
            "param_efficiency": _compute_param_efficiency_metrics(
                delta_h_cal=potts_sub_eval["delta_h_cal"],
                delta_h_cluster=dh_cluster_potts_sub,
                mean_length=mean_len_potts,
                mean_params_per_family=mean_p_potts,
                mean_train_depth_per_family=mean_train_depth,
                realized_M=realized_M,
            ),
        },
        "by_depth_bin": by_depth_bin,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    return result, uh_msas, bg_probs


def _run_contact_sparse_vs_full_potts_suite(
    *,
    msa_pools: Sequence[tuple[str, list[AlignedFamilyMSA], np.ndarray]],
    af_index: Mapping[str, Path],
    device: torch.device,
    min_depth: int = 15,
    max_families: int = 96,
    potts_max_iter: int = 80,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Compare Profile vs Contact-Sparse Potts (|i-j|>=6, d_CB<8A) vs Full Pairwise Potts on 3D-equipped families."""
    t0 = time.perf_counter()
    matched_items: list[tuple[str, AlignedFamilyMSA, np.ndarray, np.ndarray, int, float, str]] = []
    seen_qids: set[str] = set()
    for pool_name, msas, bg_probs in msa_pools:
        for m in msas:
            if m.depth < int(min_depth) or m.query_id in seen_qids:
                continue
            c_res = resolve_contact_mask_for_msa(m, af_index, min_seq_sep=6, dist_cutoff_angstrom=8.0)
            if c_res is None:
                continue
            cmask, n_edges, cov, src = c_res
            if n_edges < 10:
                continue
            seen_qids.add(m.query_id)
            matched_items.append((pool_name, m, bg_probs, cmask, n_edges, cov, src))

    # Prefer deepest MSAs so pairwise coevolution signal is cleanly resolved
    matched_items.sort(key=lambda x: (-x[1].depth, x[1].query_id))
    matched_items = matched_items[: int(max_families)]

    if not matched_items:
        return {"n_families": 0, "wall_sec": round(time.perf_counter() - t0, 2)}

    # Cross-validate regularization separately for Full, Contact-Sparse (|i-j|>=6, <8A), and Local+Contact-Sparse
    cv_full_pool = []
    cv_sparse_pool = []
    cv_local_contact_pool = []
    for _, m, bg, cmask, _, _, _ in matched_items[:12]:
        w, _ = compute_sequence_weights_torch(m.msa_rows, device=device)
        idx_l = np.arange(m.length)
        local_m = (np.abs(idx_l[:, None] - idx_l[None, :]) >= 1) & (np.abs(idx_l[:, None] - idx_l[None, :]) <= 5)
        lc_mask = cmask | local_m
        np.fill_diagonal(lc_mask, False)
        cv_full_pool.append((m.msa_rows, w, None))
        cv_sparse_pool.append((m.msa_rows, w, cmask))
        cv_local_contact_pool.append((m.msa_rows, w, lc_mask))

    bg_ref = matched_items[0][2]
    ls_full, cv_full_curve = cross_validate_potts_lambda_scale(
        cv_full_pool, bg_ref, max_iter=50, seed=seed, device=device
    )
    lj_sparse, cv_sparse_curve = cross_validate_potts_lambda_scale(
        cv_sparse_pool,
        bg_ref,
        lambda_scale_grid=(4.0, 12.0, 32.0, 80.0),
        use_absolute_lambda_J=True,
        max_iter=50,
        seed=seed + 1,
        device=device,
    )
    lj_local_contact, cv_lc_curve = cross_validate_potts_lambda_scale(
        cv_local_contact_pool,
        bg_ref,
        lambda_scale_grid=(4.0, 12.0, 32.0, 80.0),
        use_absolute_lambda_J=True,
        max_iter=50,
        seed=seed + 2,
        device=device,
    )

    prof_lgs, full_lgs, sparse_lgs, lc_lgs, targets, cov_masks = [], [], [], [], [], []
    per_family: list[dict[str, Any]] = []

    for pool_name, m, bg, cmask, n_contacts, struct_cov, struct_src in matched_items:
        w, neff = compute_sequence_weights_torch(m.msa_rows, device=device)
        idx_l = np.arange(m.length)
        local_m = (np.abs(idx_l[:, None] - idx_l[None, :]) >= 1) & (np.abs(idx_l[:, None] - idx_l[None, :]) <= 5)
        lc_mask = cmask | local_m
        np.fill_diagonal(lc_mask, False)

        pf = fit_profile_from_msa(m.msa_rows, w, bg, alpha=1.0)
        fit_full = fit_potts_pll_torch(
            m.msa_rows, w, bg, contact_mask=None, lambda_scale=ls_full, max_iter=potts_max_iter, device=device
        )
        fit_sparse = fit_potts_pll_torch(
            m.msa_rows,
            w,
            bg,
            contact_mask=cmask,
            lambda_J_override=lj_sparse,
            max_iter=potts_max_iter,
            device=device,
        )
        fit_lc = fit_potts_pll_torch(
            m.msa_rows,
            w,
            bg,
            contact_mask=lc_mask,
            lambda_J_override=lj_local_contact,
            max_iter=potts_max_iter,
            device=device,
        )
        lg_full = evaluate_potts_pll_logits(fit_full, m.query_seq)
        lg_sparse = evaluate_potts_pll_logits(fit_sparse, m.query_seq)
        lg_lc = evaluate_potts_pll_logits(fit_lc, m.query_seq)
        tg = encode_aa_int8(m.query_seq)
        cm = pf.col_weights > 0.0

        prof_lgs.append(pf.log_probs)
        full_lgs.append(lg_full)
        sparse_lgs.append(lg_sparse)
        lc_lgs.append(lg_lc)
        targets.append(tg)
        cov_masks.append(cm)

        ev_p = evaluate_logits_bits_and_cal(pf.log_probs, tg)
        ev_f = evaluate_logits_bits_and_cal(lg_full, tg)
        ev_s = evaluate_logits_bits_and_cal(lg_sparse, tg)
        ev_lc = evaluate_logits_bits_and_cal(lg_lc, tg)
        per_family.append(
            {
                "pool": pool_name,
                "query_id": m.query_id,
                "cath_h": m.cath_h,
                "structure_source": struct_src,
                "structure_coverage": round(struct_cov, 4),
                "length": m.length,
                "depth": m.depth,
                "neff": round(neff, 2),
                "n_edges_full": fit_full.n_edges,
                "n_edges_contact": fit_sparse.n_edges,
                "n_edges_local_plus_contact": fit_lc.n_edges,
                "edge_sparsity_ratio": round(fit_sparse.n_edges / max(1, fit_full.n_edges), 5),
                "p_profile": pf.n_params,
                "p_potts_full": fit_full.n_params,
                "p_potts_contact": fit_sparse.n_params,
                "p_potts_local_plus_contact": fit_lc.n_params,
                "param_compression_ratio": round(fit_full.n_params / max(1, fit_sparse.n_params), 2),
                "H_profile_cal": ev_p["H_cal"],
                "H_potts_full_cal": ev_f["H_cal"],
                "H_potts_contact_cal": ev_s["H_cal"],
                "H_potts_local_plus_contact_cal": ev_lc["H_cal"],
                "delta_h_pair_full": float(ev_p["H_cal"] - ev_f["H_cal"]),
                "delta_h_pair_contact": float(ev_p["H_cal"] - ev_s["H_cal"]),
                "delta_h_pair_local_plus_contact": float(ev_p["H_cal"] - ev_lc["H_cal"]),
            }
        )

    agg_prof = evaluate_logits_bits_and_cal(prof_lgs, targets)
    agg_full = evaluate_logits_bits_and_cal(full_lgs, targets)
    agg_sparse = evaluate_logits_bits_and_cal(sparse_lgs, targets)
    agg_lc = evaluate_logits_bits_and_cal(lc_lgs, targets)
    agg_prof_cov = evaluate_logits_bits_and_cal(prof_lgs, targets, mask_list=cov_masks)
    agg_full_cov = evaluate_logits_bits_and_cal(full_lgs, targets, mask_list=cov_masks)
    agg_sparse_cov = evaluate_logits_bits_and_cal(sparse_lgs, targets, mask_list=cov_masks)
    agg_lc_cov = evaluate_logits_bits_and_cal(lc_lgs, targets, mask_list=cov_masks)

    dh_pair_full = float(agg_prof["H_cal"] - agg_full["H_cal"])
    dh_pair_sparse = float(agg_prof["H_cal"] - agg_sparse["H_cal"])
    dh_pair_lc = float(agg_prof["H_cal"] - agg_lc["H_cal"])
    dh_pair_full_cov = float(agg_prof_cov["H_cal"] - agg_full_cov["H_cal"])
    dh_pair_sparse_cov = float(agg_prof_cov["H_cal"] - agg_sparse_cov["H_cal"])
    dh_pair_lc_cov = float(agg_prof_cov["H_cal"] - agg_lc_cov["H_cal"])

    mean_L = float(np.mean([r["length"] for r in per_family]))
    mean_p_prof = float(np.mean([r["p_profile"] for r in per_family]))
    mean_p_full = float(np.mean([r["p_potts_full"] for r in per_family]))
    mean_p_sparse = float(np.mean([r["p_potts_contact"] for r in per_family]))
    mean_p_lc = float(np.mean([r["p_potts_local_plus_contact"] for r in per_family]))
    mean_edges_full = float(np.mean([r["n_edges_full"] for r in per_family]))
    mean_edges_contact = float(np.mean([r["n_edges_contact"] for r in per_family]))
    mean_edges_lc = float(np.mean([r["n_edges_local_plus_contact"] for r in per_family]))

    # Pairwise bits per coupling parameter (contact vs local+contact vs full)
    pair_params_full = max(1.0, mean_p_full - mean_p_prof)
    pair_params_sparse = max(1.0, mean_p_sparse - mean_p_prof)
    pair_params_lc = max(1.0, mean_p_lc - mean_p_prof)
    pair_bits_per_param_full = (dh_pair_full * mean_L) / pair_params_full
    pair_bits_per_param_sparse = (dh_pair_sparse * mean_L) / pair_params_sparse
    pair_bits_per_param_lc = (dh_pair_lc * mean_L) / pair_params_lc

    return {
        "n_families": len(per_family),
        "contact_definition": "|i-j| >= 6 and d_CB < 8.0 A (C-alpha for GLY)",
        "local_plus_contact_definition": "|i-j| <= 5 OR (|i-j| >= 6 and d_CB < 8.0 A)",
        "cv_lambda_scale_full": ls_full,
        "cv_lambda_curve_full": cv_full_curve,
        "cv_lambda_J_contact": lj_sparse,
        "cv_lambda_curve_contact": cv_sparse_curve,
        "cv_lambda_J_local_plus_contact": lj_local_contact,
        "cv_lambda_curve_local_plus_contact": cv_lc_curve,
        "mean_length": mean_L,
        "mean_depth": float(np.mean([r["depth"] for r in per_family])),
        "mean_neff": float(np.mean([r["neff"] for r in per_family])),
        "mean_edges_full": mean_edges_full,
        "mean_edges_contact": mean_edges_contact,
        "mean_edges_local_plus_contact": mean_edges_lc,
        "mean_edge_fraction_contact": mean_edges_contact / max(1.0, mean_edges_full),
        "mean_edge_fraction_local_plus_contact": mean_edges_lc / max(1.0, mean_edges_full),
        "mean_params_profile": mean_p_prof,
        "mean_params_potts_full": mean_p_full,
        "mean_params_potts_contact": mean_p_sparse,
        "mean_params_potts_local_plus_contact": mean_p_lc,
        "param_compression_full_over_contact": mean_p_full / max(1.0, mean_p_sparse),
        "param_compression_full_over_local_plus_contact": mean_p_full / max(1.0, mean_p_lc),
        "profile_fullseq": agg_prof,
        "potts_full_fullseq": agg_full,
        "potts_contact_fullseq": agg_sparse,
        "potts_local_plus_contact_fullseq": agg_lc,
        "profile_covered": agg_prof_cov,
        "potts_full_covered": agg_full_cov,
        "potts_contact_covered": agg_sparse_cov,
        "potts_local_plus_contact_covered": agg_lc_cov,
        "delta_h_pair_full": dh_pair_full,
        "delta_h_pair_contact": dh_pair_sparse,
        "delta_h_pair_local_plus_contact": dh_pair_lc,
        "delta_h_pair_full_covered": dh_pair_full_cov,
        "delta_h_pair_contact_covered": dh_pair_sparse_cov,
        "delta_h_pair_local_plus_contact_covered": dh_pair_lc_cov,
        "retained_pair_gain_fraction_contact_over_full": (
            dh_pair_sparse / dh_pair_full if abs(dh_pair_full) > 1e-6 else float("nan")
        ),
        "retained_pair_gain_fraction_local_plus_contact_over_full": (
            dh_pair_lc / dh_pair_full if abs(dh_pair_full) > 1e-6 else float("nan")
        ),
        "pair_bits_per_coupling_param_full": pair_bits_per_param_full,
        "pair_bits_per_coupling_param_contact": pair_bits_per_param_sparse,
        "pair_bits_per_coupling_param_local_plus_contact": pair_bits_per_param_lc,
        "coupling_param_efficiency_ratio_contact_over_full": (
            pair_bits_per_param_sparse / pair_bits_per_param_full
            if abs(pair_bits_per_param_full) > 1e-12
            else float("nan")
        ),
        "coupling_param_efficiency_ratio_local_plus_contact_over_full": (
            pair_bits_per_param_lc / pair_bits_per_param_full
            if abs(pair_bits_per_param_full) > 1e-12
            else float("nan")
        ),
        "per_family_sample": per_family[:20],
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def _extract_2_1_plm_baselines(repo_root: Path) -> dict[str, Any]:
    """Harvest Section 2.1 controlled AR / MLM-15% / MDM metrics for direct side-by-side comparison."""
    out: dict[str, Any] = {"p2_m4096_8m": {}, "stage2_large_25m": {}, "p2_uniref50_240m": {}}

    # 1. p2_m4096 summary (8M across M64..M4096)
    m4096_path = repo_root / "results/demand_and_phase_transitions/phase_diagram_63/campaign_summaries/family_diversity_m4096_summary.json"
    if m4096_path.is_file():
        doc = load_infosd_json(m4096_path)
        for run in doc.get("runs") or []:
            arm = str(run.get("arm_id"))
            obj = str(run.get("objective"))
            traj = run.get("trajectory") or []
            # Best calibrated (Delta_cal <= 0.25) delta_h_cluster and peak downstream
            cal_pts = [t for t in traj if t.get("Delta_cal") is not None and float(t["Delta_cal"]) <= 0.25]
            best_spec = max((float(t["delta_h_cluster"]) for t in cal_pts if t.get("delta_h_cluster") is not None), default=float("nan"))
            best_univ = max((float(t["delta_h_global_cal"]) for t in cal_pts if t.get("delta_h_global_cal") is not None), default=float("nan"))
            best_pg = max((float(t["proteingym_full"]) for t in traj if t.get("proteingym_full") is not None), default=float("nan"))
            best_ms = max((float(t["megascale_all"]) for t in traj if t.get("megascale_all") is not None), default=float("nan"))
            out["p2_m4096_8m"].setdefault(arm, {})[obj] = {
                "run_id": run.get("run_id"),
                "peak_calibrated_delta_h_cluster": best_spec,
                "peak_calibrated_delta_h_global": best_univ,
                "peak_proteingym_full": best_pg,
                "peak_megascale_all": best_ms,
            }

    # 2. stage2_large_25m & p2_uniref50_240m run receipts
    for key, rdir in [
        ("stage2_large_25m", repo_root / "output/stage2_large_25m/runs"),
        ("p2_uniref50_240m", repo_root / "output/p2_uniref50_240m/runs"),
    ]:
        if not rdir.is_dir():
            continue
        for fp in sorted(rdir.glob("*.json")):
            try:
                doc = load_infosd_json(fp)
            except Exception:
                continue
            evals = []
            for m in doc.get("milestones") or []:
                if isinstance(m, Mapping):
                    evals.append(m)
            if isinstance(doc.get("final_eval"), Mapping):
                evals.append(doc["final_eval"])
            if not evals:
                continue

            best_cal_dh_cluster = float("-inf")
            best_cal_dh_global = float("-inf")
            best_pg_full = float("-inf")
            best_pg_seen = float("-inf")
            best_ms_all = float("-inf")
            best_ms_seen = float("-inf")
            for ev in evals:
                nat = (ev.get("three_tier_bits") or {}).get("native") or {}
                dcal = nat.get("Delta_cal")
                if dcal is not None and float(dcal) <= 0.25:
                    if nat.get("delta_h_cluster") is not None:
                        best_cal_dh_cluster = max(best_cal_dh_cluster, float(nat["delta_h_cluster"]))
                    if nat.get("delta_h_global_cal") is not None:
                        best_cal_dh_global = max(best_cal_dh_global, float(nat["delta_h_global_cal"]))
                pg = ev.get("proteingym_full") or ev.get("proteingym_milestone") or {}
                if isinstance(pg, Mapping):
                    v = pg.get("assay_spearman_mean") or pg.get("mean_spearman") or pg.get("overall_spearman_mean")
                    if v is not None and math.isfinite(float(v)):
                        best_pg_full = max(best_pg_full, float(v))
                    bs = pg.get("by_stratum") or {}
                    sv = (bs.get("seen_fold") or {}).get("assay_spearman_mean") or (bs.get("seen_fold") or {}).get("mean_spearman")
                    if sv is not None and math.isfinite(float(sv)):
                        best_pg_seen = max(best_pg_seen, float(sv))
                ms = ev.get("megascale") or {}
                if isinstance(ms, Mapping):
                    v = ms.get("overall_spearman_mean") or ms.get("mean_spearman")
                    if v is not None and math.isfinite(float(v)):
                        best_ms_all = max(best_ms_all, float(v))
                    bs = ms.get("by_stratum") or {}
                    sv = (bs.get("seen_pool_natural") or {}).get("spearman_mean") or (bs.get("seen_pool_natural") or {}).get("mean_spearman")
                    if sv is not None and math.isfinite(float(sv)):
                        best_ms_seen = max(best_ms_seen, float(sv))

            out[key][fp.stem] = {
                "status": doc.get("status"),
                "objective": doc.get("objective"),
                "scale_id": doc.get("scale_id"),
                "n_params_non_embedding": doc.get("n_params_non_embedding"),
                "peak_calibrated_delta_h_cluster": best_cal_dh_cluster if math.isfinite(best_cal_dh_cluster) else None,
                "peak_calibrated_delta_h_global": best_cal_dh_global if math.isfinite(best_cal_dh_global) else None,
                "peak_proteingym_overall": best_pg_full if math.isfinite(best_pg_full) else None,
                "peak_proteingym_seen_fold": best_pg_seen if math.isfinite(best_pg_seen) else None,
                "peak_megascale_overall": best_ms_all if math.isfinite(best_ms_all) else None,
                "peak_megascale_seen_natural": best_ms_seen if math.isfinite(best_ms_seen) else None,
            }
    return out


def _run_dms_megascale_mutation_suite(
    *,
    repo_root: Path,
    diamond_bin: Path,
    device: torch.device,
    threads: int = 16,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare zero-shot mutation Spearman rho: Profile vs GEMME vs Potts vs 2.1 AR/MLM/MDM.

    Evaluates on overlapping ProteinGym DMS (``seen_fold`` assays) and MegaScale ddG
    (``seen_pool_natural`` domains) using MSAs built STRICTLY from the Section 2.1
    training corpora (``stage2_large_25m/M2372_all_cath`` and ``p2_uniref50_240m``),
    PLUS verifies direct concordance against official frozen GEMME matrices where present.
    """
    t0 = time.perf_counter()
    pg_path = repo_root / "output/stage2_large_25m/benchmarks/proteingym_substitutions.json.gz"
    ms_path = repo_root / "output/stage2_large_25m/benchmarks/megascale_ddg.json.gz"
    pg_doc = json.loads(gzip.open(pg_path, "rt", encoding="utf-8").read())
    ms_doc = json.loads(gzip.open(ms_path, "rt", encoding="utf-8").read())

    pg_seen = [a for a in pg_doc["assays"] if a.get("fold_stratum") == "seen_fold" and len(a.get("variants") or []) >= 10]
    ms_seen = [d for d in ms_doc["domains"] if d.get("stratum") == "seen_pool_natural" and len(d.get("variants") or []) >= 10]

    # Index official frozen GEMME matrices by WT sequence for exact concordance cross-check
    official_gemme_by_wt: dict[str, np.ndarray] = {}
    for g_root in (
        repo_root / "results/extensions/statistical_ladder_20261106/gemme",
        repo_root / "results/extensions/explicit_statistics_pairwise_20261109/gemme",
    ):
        if not g_root.is_dir():
            continue
        for sub in sorted(g_root.iterdir()):
            if not sub.is_dir():
                continue
            try:
                wt_g, mat_g, _ = load_domain_gemme_matrix(sub)
                official_gemme_by_wt[wt_g] = mat_g
            except Exception:
                continue

    corpus_results: dict[str, Any] = {}
    for corpus_name, train_npz in [
        ("stage2_large_25m_M2372", repo_root / "output/stage2_large_25m/splits/train_M2372_all_cath.npz"),
        ("p2_uniref50_240m", repo_root / "output/p2_uniref50_240m_bundle/splits/train_uniref50_240m.npz"),
    ]:
        if not train_npz.is_file():
            continue
        tr_ids, tr_seqs, _, _ = decode_packed_sequences(train_npz)
        bg_sample = tr_seqs if len(tr_seqs) <= 100_000 else tr_seqs[:: max(1, len(tr_seqs) // 100_000)]
        bg_probs = compute_background_aa_probs(bg_sample)
        db_cache = (cache_dir / f"dms_{corpus_name}_train") if cache_dir is not None else None
        train_records = list(zip(tr_ids, tr_seqs))

        # --- ProteinGym seen_fold ---
        pg_queries = [(str(a["dms_id"]), str(a["wildtype"]), str(a.get("cath_superfamily") or ""), "") for a in pg_seen]
        pg_msas = build_query_anchored_msas_diamond(
            pg_queries,
            train_records,
            diamond_bin=diamond_bin,
            max_hits_per_query=512,
            evalue=1e-3,
            min_query_coverage=0.50,
            sensitivity="sensitive",
            threads=threads,
            exclude_exact_sequence_matches=False,  # WT itself may or may not be in UniRef50; keep strictly homologs!=WT below
            db_cache_path=db_cache,
        )
        pg_rows: list[dict[str, Any]] = []
        pg_off_corr: list[float] = []
        for assay, m in zip(pg_seen, pg_msas):
            wt = str(assay["wildtype"])
            raw_vars = assay["variants"]
            if raw_vars and isinstance(raw_vars[0], Mapping):
                muts = [str(v["mutant"]) for v in raw_vars]
                y = np.asarray([float(v["dms_score"]) for v in raw_vars], dtype=np.float64)
            else:
                muts = [str(v[0]) for v in raw_vars]
                y = np.asarray([float(v[1]) for v in raw_vars], dtype=np.float64)
            w, neff = compute_sequence_weights_torch(m.msa_rows, device=device)
            pf = fit_profile_from_msa(m.msa_rows, w, bg_probs, alpha=1.0)
            gm = fit_gemme_from_msa(m.msa_rows, w, bg_probs, reference_seq=wt)
            s_prof = score_mutations_profile(pf, wt, muts)
            s_gemme = score_mutations_gemme(gm, wt, muts)
            if m.depth >= 5:
                potts_fit = fit_potts_pll_torch(
                    m.msa_rows, w, bg_probs, contact_mask=None, lambda_scale=0.20, max_iter=60, device=device
                )
                s_potts = score_mutations_potts(potts_fit, wt, muts)
            else:
                s_potts = s_prof.copy()
            r_prof = _safe_spearman(s_prof, y)
            r_gemme = _safe_spearman(s_gemme, y)
            r_potts = _safe_spearman(s_potts, y)
            r_off = None
            if wt in official_gemme_by_wt:
                mat_off = official_gemme_by_wt[wt]
                s_off = np.zeros(len(muts), dtype=np.float64)
                for mi, ms_str in enumerate(muts):
                    val = 0.0
                    for part in ms_str.split(":"):
                        part = part.strip()
                        if len(part) >= 3:
                            p0 = int(part[1:-1]) - 1
                            mc = part[-1].upper()
                            if 0 <= p0 < len(wt) and mc in "ACDEFGHIKLMNPQRSTVWY":
                                val += float(mat_off[p0, "ACDEFGHIKLMNPQRSTVWY".index(mc)])
                    s_off[mi] = val
                r_off = _safe_spearman(s_off, y)
                c_g = _safe_spearman(s_gemme, s_off)
                if math.isfinite(c_g):
                    pg_off_corr.append(c_g)
            pg_rows.append(
                {
                    "dms_id": str(assay["dms_id"]),
                    "cath_h": str(assay.get("cath_superfamily") or ""),
                    "length": len(wt),
                    "n_variants": len(muts),
                    "depth": m.depth,
                    "neff": round(neff, 2),
                    "rho_profile": r_prof,
                    "rho_gemme": r_gemme,
                    "rho_potts": r_potts,
                    "rho_official_gemme": r_off,
                }
            )

        # --- MegaScale seen_pool_natural (deduplicate by WT sequence for speed, evaluate all domains) ---
        uniq_ms_wts: dict[str, str] = {}
        for d in ms_seen:
            wt = str(d["wildtype"])
            if wt not in uniq_ms_wts:
                uniq_ms_wts[wt] = str(d["wt_name"])
        ms_wt_list = list(uniq_ms_wts.items())
        ms_queries = [(wname, wt, "", "") for wt, wname in ms_wt_list]
        ms_msas = build_query_anchored_msas_diamond(
            ms_queries,
            train_records,
            diamond_bin=diamond_bin,
            max_hits_per_query=512,
            evalue=1e-3,
            min_query_coverage=0.50,
            sensitivity="sensitive",
            threads=threads,
            exclude_exact_sequence_matches=False,
            db_cache_path=db_cache,
        )
        ms_models: dict[str, tuple[AlignedFamilyMSA, Any, Any, Any]] = {}
        for (wt, _), m in zip(ms_wt_list, ms_msas):
            w, _ = compute_sequence_weights_torch(m.msa_rows, device=device)
            pf = fit_profile_from_msa(m.msa_rows, w, bg_probs, alpha=1.0)
            gm = fit_gemme_from_msa(m.msa_rows, w, bg_probs, reference_seq=wt)
            pt = (
                fit_potts_pll_torch(
                    m.msa_rows, w, bg_probs, contact_mask=None, lambda_scale=0.20, max_iter=60, device=device
                )
                if m.depth >= 5
                else None
            )
            ms_models[wt] = (m, pf, gm, pt)

        ms_rows: list[dict[str, Any]] = []
        ms_off_corr: list[float] = []
        for d in ms_seen:
            wt = str(d["wildtype"])
            m, pf, gm, pt = ms_models[wt]
            raw_vars = d["variants"]
            if raw_vars and isinstance(raw_vars[0], Mapping):
                muts = [str(v["mutant"]) for v in raw_vars]
                y = np.asarray([float(v["ddg"]) for v in raw_vars], dtype=np.float64)
            else:
                # Compact MegaScale format: [pos0, wt_aa, mut_aa, ddg]
                muts = [f"{v[1]}{int(v[0]) + 1}{v[2]}" for v in raw_vars]
                y = np.asarray([float(v[3]) for v in raw_vars], dtype=np.float64)
            s_prof = score_mutations_profile(pf, wt, muts)
            s_gemme = score_mutations_gemme(gm, wt, muts)
            s_potts = score_mutations_potts(pt, wt, muts) if pt is not None else s_prof.copy()
            r_prof = _safe_spearman(s_prof, y)
            r_gemme = _safe_spearman(s_gemme, y)
            r_potts = _safe_spearman(s_potts, y)
            r_off = None
            if wt in official_gemme_by_wt:
                mat_off = official_gemme_by_wt[wt]
                s_off = np.zeros(len(muts), dtype=np.float64)
                for mi, ms_str in enumerate(muts):
                    val = 0.0
                    for part in ms_str.split(":"):
                        part = part.strip()
                        if len(part) >= 3:
                            p0 = int(part[1:-1]) - 1
                            mc = part[-1].upper()
                            if 0 <= p0 < len(wt) and mc in "ACDEFGHIKLMNPQRSTVWY":
                                val += float(mat_off[p0, "ACDEFGHIKLMNPQRSTVWY".index(mc)])
                    s_off[mi] = val
                r_off = _safe_spearman(s_off, y)
                c_g = _safe_spearman(s_gemme, s_off)
                if math.isfinite(c_g):
                    ms_off_corr.append(c_g)
            ms_rows.append(
                {
                    "wt_name": str(d["wt_name"]),
                    "length": len(wt),
                    "n_variants": len(muts),
                    "depth": m.depth,
                    "rho_profile": r_prof,
                    "rho_gemme": r_gemme,
                    "rho_potts": r_potts,
                    "rho_official_gemme": r_off,
                }
            )

        def _agg_mut(rows: list[dict[str, Any]], min_d: int = 0) -> dict[str, Any]:
            sub = [r for r in rows if r["depth"] >= min_d]
            if not sub:
                return {"n": 0}
            return {
                "n": len(sub),
                "mean_depth": float(np.mean([r["depth"] for r in sub])),
                "profile_mean_spearman": float(np.nanmean([r["rho_profile"] for r in sub])),
                "gemme_mean_spearman": float(np.nanmean([r["rho_gemme"] for r in sub])),
                "potts_mean_spearman": float(np.nanmean([r["rho_potts"] for r in sub])),
                "official_gemme_mean_spearman": (
                    float(np.nanmean([r["rho_official_gemme"] for r in sub if r["rho_official_gemme"] is not None]))
                    if any(r["rho_official_gemme"] is not None for r in sub)
                    else None
                ),
            }

        corpus_results[corpus_name] = {
            "proteingym_seen_fold": {
                "all_assays": _agg_mut(pg_rows, min_d=0),
                "depth_ge_5_assays": _agg_mut(pg_rows, min_d=5),
                "depth_ge_20_assays": _agg_mut(pg_rows, min_d=20),
                "n_official_gemme_overlap": len(pg_off_corr),
                "mean_spearman_vs_official_gemme": float(np.mean(pg_off_corr)) if pg_off_corr else None,
            },
            "megascale_seen_natural": {
                "all_domains": _agg_mut(ms_rows, min_d=0),
                "depth_ge_5_domains": _agg_mut(ms_rows, min_d=5),
                "depth_ge_20_domains": _agg_mut(ms_rows, min_d=20),
                "n_official_gemme_overlap": len(ms_off_corr),
                "mean_spearman_vs_official_gemme": float(np.mean(ms_off_corr)) if ms_off_corr else None,
            },
        }

    return {
        "by_training_corpus": corpus_results,
        "section_2_1_plm_baselines": _extract_2_1_plm_baselines(repo_root),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def _extrapolate_k_cluster_across_M(
    *,
    mean_length: float,
    mean_profile_params: float,
    mean_potts_full_params: float,
    mean_potts_contact_params: float,
    mean_gemme_params: float,
    delta_h_cluster_profile: float,
    delta_h_cluster_potts: float,
    delta_h_pair: float,
    delta_h_cluster_gemme: float,
    reference_M_grid: Sequence[int] = (64, 256, 1024, 4096, 20_000, 50_000, 1_000_000),
) -> list[dict[str, Any]]:
    """Extrapolate explicit parameter count and K_cluster storage (Gbit/Tbit) across M tiers (Section 3.1)."""
    rows: list[dict[str, Any]] = []
    # Reference effective precision bits/param for explicit family tables (4-bit quantized, 16-bit fp16, 32-bit fp32)
    for M in reference_M_grid:
        p_prof = float(M * mean_profile_params)
        p_potts = float(M * mean_potts_full_params)
        p_sparse = float(M * mean_potts_contact_params)
        p_gemme = float(M * mean_gemme_params)
        rows.append(
            {
                "M_families": int(M),
                "profile_params": p_prof,
                "profile_storage_4bit_gbit": p_prof * 4.0 / 1e9,
                "profile_storage_fp16_gbit": p_prof * 16.0 / 1e9,
                "profile_storage_fp32_gbit": p_prof * 32.0 / 1e9,
                "gemme_params": p_gemme,
                "gemme_storage_fp16_gbit": p_gemme * 16.0 / 1e9,
                "potts_contact_params": p_sparse,
                "potts_contact_storage_4bit_gbit": p_sparse * 4.0 / 1e9,
                "potts_contact_storage_fp16_gbit": p_sparse * 16.0 / 1e9,
                "potts_full_params": p_potts,
                "potts_full_storage_4bit_gbit": p_potts * 4.0 / 1e9,
                "potts_full_storage_fp16_gbit": p_potts * 16.0 / 1e9,
                "potts_full_storage_fp16_tbit": p_potts * 16.0 / 1e12,
                "potts_full_storage_fp32_tbit": p_potts * 32.0 / 1e12,
                "per_family_delta_h_cluster_profile_bits_per_res": delta_h_cluster_profile,
                "per_family_delta_h_cluster_potts_bits_per_res": delta_h_cluster_potts,
                "per_family_delta_h_pair_bits_per_res": delta_h_pair,
                "per_family_delta_h_cluster_gemme_bits_per_res": delta_h_cluster_gemme,
                "mean_length": mean_length,
            }
        )
    return rows


def run_explicit_evolutionary_benchmark(
    *,
    repo_root: Path,
    canonical_out_json: Path,
    results_out_json: Path | None = None,
    device_str: str = "cuda:0",
    threads: int = 16,
    max_potts_per_m_tier: int = 64,
    max_potts_large: int = 128,
    max_potts_u50: int = 160,
    max_contact_sparse: int = 96,
    potts_max_iter: int = 70,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Execute the complete Section 2.4 Explicit Evolutionary Information Benchmark."""
    t_start = time.perf_counter()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    diamond_bin = repo_root / "external/tools/diamond/diamond"
    af_index = build_afdb_accession_index(repo_root / "data/alphafold")
    cache_dir = canonical_out_json.parent / "_diamond_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[s2.4] Starting Explicit Evolutionary Information Benchmark on {device} "
        f"(AFDB PDBs indexed: {len(af_index)})",
        flush=True,
    )

    msa_pools_for_contacts: list[tuple[str, list[AlignedFamilyMSA], np.ndarray]] = []

    # --- Suite 1: p2_m4096 M-diversity sweep (M64..M4096) ---
    m4096_dir = repo_root / "output/p2_m4096_bundle"
    m4096_results: dict[str, Any] = {}
    for arm_id in ("M64", "M128", "M256", "M512", "M1024", "M2048", "M4096"):
        print(f"[s2.4] Suite 1 (p2_m4096_bundle): {arm_id} ...", flush=True)
        res, msas, bg = _evaluate_arm_explicit_models(
            arm_label=f"p2_m4096_{arm_id}",
            bundle_dir=m4096_dir,
            arm_id=arm_id,
            diamond_bin=diamond_bin,
            device=device,
            max_uh_eval=1024,
            max_uf_eval=512,
            max_potts_families=max_potts_per_m_tier,
            potts_max_iter=potts_max_iter,
            threads=threads,
            seed=seed,
            cache_dir=cache_dir,
        )
        m4096_results[arm_id] = res
        msa_pools_for_contacts.append((f"p2_m4096_{arm_id}", msas, bg))
        print(
            f"  -> {arm_id}: Profile dh_cal={res['profile']['unseen_homolog_fullseq']['delta_h_cal']:.4f}, "
            f"GEMME dh_cal={res['gemme']['unseen_homolog_fullseq']['delta_h_cal']:.4f}, "
            f"Potts dh_pair={res['potts_full_subset']['delta_h_pair_fullseq']:.4f} "
            f"(n={res['potts_full_subset']['n_families']}, {res['wall_sec']:.1f}s)",
            flush=True,
        )

    # --- Suite 2: stage2_large_25m (M256 & M2372_all_cath) ---
    s2lg_dir = repo_root / "output/stage2_large_25m"
    s2lg_results: dict[str, Any] = {}
    for arm_id in ("M256", "M2372_all_cath"):
        print(f"[s2.4] Suite 2 (stage2_large_25m): {arm_id} ...", flush=True)
        res, msas, bg = _evaluate_arm_explicit_models(
            arm_label=f"stage2_large_25m_{arm_id}",
            bundle_dir=s2lg_dir,
            arm_id=arm_id,
            diamond_bin=diamond_bin,
            device=device,
            max_uh_eval=1024,
            max_uf_eval=512,
            max_potts_families=max_potts_large,
            potts_max_iter=potts_max_iter,
            threads=threads,
            stratify_potts_by_depth=True,
            seed=seed,
            cache_dir=cache_dir,
        )
        s2lg_results[arm_id] = res
        msa_pools_for_contacts.append((f"stage2_large_25m_{arm_id}", msas, bg))
        print(
            f"  -> {arm_id}: Profile dh_cal={res['profile']['unseen_homolog_fullseq']['delta_h_cal']:.4f}, "
            f"GEMME dh_cal={res['gemme']['unseen_homolog_fullseq']['delta_h_cal']:.4f}, "
            f"Potts dh_pair={res['potts_full_subset']['delta_h_pair_fullseq']:.4f} "
            f"(cov={res['potts_full_subset']['delta_h_pair_covered_cols']:.4f}, n={res['potts_full_subset']['n_families']}, {res['wall_sec']:.1f}s)",
            flush=True,
        )

    # --- Suite 3: p2_uniref50_240m (natural power-law depth strata) ---
    u50_dir = repo_root / "output/p2_uniref50_240m_bundle"
    print("[s2.4] Suite 3 (p2_uniref50_240m_bundle): uniref50_240m ...", flush=True)
    u50_res, u50_msas, u50_bg = _evaluate_arm_explicit_models(
        arm_label="p2_uniref50_240m",
        bundle_dir=u50_dir,
        arm_id="uniref50_240m",
        diamond_bin=diamond_bin,
        device=device,
        max_uh_eval=1024,
        max_uf_eval=512,
        max_potts_families=max_potts_u50,
        potts_max_iter=potts_max_iter,
        threads=threads,
        stratify_potts_by_depth=True,
        seed=seed,
        cache_dir=cache_dir,
    )
    msa_pools_for_contacts.append(("p2_uniref50_240m", u50_msas, u50_bg))
    print(
        f"  -> uniref50_240m: Profile dh_cal={u50_res['profile']['unseen_homolog_fullseq']['delta_h_cal']:.4f}, "
        f"GEMME dh_cal={u50_res['gemme']['unseen_homolog_fullseq']['delta_h_cal']:.4f}, "
        f"Potts dh_pair={u50_res['potts_full_subset']['delta_h_pair_fullseq']:.4f} "
        f"(n={u50_res['potts_full_subset']['n_families']}, {u50_res['wall_sec']:.1f}s)",
        flush=True,
    )

    # --- Suite 4: Contact-Sparse Potts vs Full Pairwise Potts on 3D-equipped families ---
    print("[s2.4] Suite 4: Contact-Sparse Potts vs Full Pairwise Potts on 3D-equipped families ...", flush=True)
    contact_res = _run_contact_sparse_vs_full_potts_suite(
        msa_pools=msa_pools_for_contacts,
        af_index=af_index,
        device=device,
        min_depth=10,
        max_families=max_contact_sparse,
        potts_max_iter=potts_max_iter,
        seed=seed,
    )
    print(
        f"  -> Contact-Sparse vs Local+Contact vs Full (n={contact_res.get('n_families')}): "
        f"dh_pair_full={contact_res.get('delta_h_pair_full')}, "
        f"dh_pair_contact={contact_res.get('delta_h_pair_contact')}, "
        f"dh_pair_local_contact={contact_res.get('delta_h_pair_local_plus_contact')}, "
        f"compression={contact_res.get('param_compression_full_over_contact')}x ({contact_res.get('wall_sec')}s)",
        flush=True,
    )

    # --- Suite 5: Overlapping DMS / MegaScale zero-shot Spearman rho comparison ---
    print("[s2.4] Suite 5: DMS (ProteinGym) & MegaScale ddG zero-shot Spearman comparison ...", flush=True)
    dms_res = _run_dms_megascale_mutation_suite(
        repo_root=repo_root,
        diamond_bin=diamond_bin,
        device=device,
        threads=threads,
        cache_dir=cache_dir,
    )
    print(f"  -> DMS/MegaScale complete ({dms_res['wall_sec']:.1f}s)", flush=True)

    # --- Extrapolation table anchoring Section 3.1 (Gbit / Tbit across M) ---
    ref_arm = s2lg_results["M2372_all_cath"]
    mean_L_ref = float(ref_arm["profile"]["param_efficiency"]["mean_length"])
    mean_p_prof_ref = float(ref_arm["profile"]["param_efficiency"]["mean_params_per_family"])
    mean_p_gemme_ref = float(ref_arm["gemme"]["param_efficiency"]["mean_params_per_family"])
    mean_p_full_ref = float(ref_arm["potts_full_subset"]["param_efficiency"]["mean_params_per_family"])
    edge_frac_contact = float(contact_res.get("mean_edge_fraction_contact") or 0.025)
    mean_p_sparse_ref = mean_p_prof_ref + edge_frac_contact * (mean_p_full_ref - mean_p_prof_ref)

    extrapolation = _extrapolate_k_cluster_across_M(
        mean_length=mean_L_ref,
        mean_profile_params=mean_p_prof_ref,
        mean_potts_full_params=mean_p_full_ref,
        mean_potts_contact_params=mean_p_sparse_ref,
        mean_gemme_params=mean_p_gemme_ref,
        delta_h_cluster_profile=float(ref_arm["profile"]["delta_h_cluster_cal"]),
        delta_h_cluster_potts=float(ref_arm["potts_full_subset"]["delta_h_cluster_cal"]),
        delta_h_pair=float(ref_arm["potts_full_subset"]["delta_h_pair_fullseq"]),
        delta_h_cluster_gemme=float(ref_arm["gemme"]["delta_h_cluster_cal"]),
    )

    total_potts_fits = (
        sum(r["potts_full_subset"]["n_families"] for r in m4096_results.values())
        + sum(r["potts_full_subset"]["n_families"] for r in s2lg_results.values())
        + int(u50_res["potts_full_subset"]["n_families"])
        + int(contact_res.get("n_families") or 0) * 2
    )

    payload = {
        "schema": EXPLICIT_EVOLUTIONARY_BENCHMARK_SCHEMA,
        "generated_utc": _now_utc(),
        "protocol": {
            "H0_bits_per_res": LOG2_20,
            "alphabet_size": VOCAB_AA,
            "query_weight_zero_leakage": True,
            "exact_sequence_matches_excluded": True,
            "reweight_identity_threshold": 0.80,
            "potts_solver": "pytorch_gpu_lbfgs_symmetric_gap_ignoring_pll",
            "potts_lambda_h": DEFAULT_POTTS_LAMBDA_H,
            "contact_sparse_definition": "|i-j| >= 6 and d_CB < 8.0 A",
            "gemme_formula": "Laine-Carbone-2019 7-class reduced-alphabet + phylogenetic evolutionary trace (alpha=0.6)",
            "calibration": "Eq. (3b) scalar temperature scaling min_{T>0} H(T) in bits/res",
            "device": str(device),
            "seed": int(seed),
        },
        "headline_counts": {
            "n_p2_m4096_tiers": len(m4096_results),
            "n_stage2_large_arms": len(s2lg_results),
            "n_total_potts_fits": int(total_potts_fits),
            "n_contact_sparse_3d_families": int(contact_res.get("n_families") or 0),
        },
        "suite1_p2_m4096_M_sweep": m4096_results,
        "suite2_stage2_large_25m": s2lg_results,
        "suite3_p2_uniref50_240m_depth_strata": u50_res,
        "suite4_contact_sparse_vs_full_potts": contact_res,
        "suite5_dms_megascale_mutation_comparison": dms_res,
        "k_cluster_extrapolation_across_M": extrapolation,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }

    digest = write_json_with_sha256(canonical_out_json, payload)
    print(f"[s2.4] Wrote canonical summary: {canonical_out_json} (sha256={digest[:16]}...)", flush=True)
    if results_out_json is not None:
        digest2 = write_json_with_sha256(results_out_json, payload)
        print(f"[s2.4] Wrote results summary: {results_out_json} (sha256={digest2[:16]}...)", flush=True)

    return payload
