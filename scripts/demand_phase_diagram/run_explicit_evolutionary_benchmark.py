#!/usr/bin/env python3
"""CLI for Section 2.4 Explicit Evolutionary Information Benchmark (Profile, Potts PLL, GEMME)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.evolutionary_benchmark.alignment import (
    build_query_anchored_msas_diamond,
    compute_sequence_weights_torch,
    decode_packed_sequences,
    encode_aa_int8,
)
from src.infosd.evolutionary_benchmark.models import (
    DEFAULT_POTTS_LAMBDA_H,
    compute_background_aa_probs,
    evaluate_logits_bits_and_cal,
    evaluate_potts_pll_logits,
    fit_gemme_from_msa,
    fit_potts_pll_torch,
    fit_profile_from_msa,
)
from src.infosd.evolutionary_benchmark.runner import (
    _select_potts_subset_indices,
    run_explicit_evolutionary_benchmark,
)
from src.infosd.supply_demand.spec import LN2, LOG2_20, VOCAB_AA
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256


def _resolve_git_commit(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "unknown"


def _resolve_explicit_evolutionary_bundle_sha256(repo_root: Path) -> str:
    h = hashlib.sha256()
    for rel in (
        "output/stage2_large_25m/bundle_manifest.json",
        "output/p2_m4096_bundle/bundle_manifest.json",
        "output/p2_uniref50_240m_bundle/bundle_manifest.json",
    ):
        p = repo_root / rel
        if p.is_file():
            h.update(rel.encode("utf-8"))
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def per_residue_bits_at_temperature(
    logits_20: np.ndarray,
    targets_20: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Compute exact 20-AA cross-entropy (bits/res) at each position for fixed scalar ``temperature``."""
    temp = max(1e-6, float(temperature))
    z = np.asarray(logits_20, dtype=np.float64) / temp
    y = np.asarray(targets_20, dtype=np.int64)
    m = np.max(z, axis=1, keepdims=True)
    log_z = m[:, 0] + np.log(np.sum(np.exp(z - m), axis=1))
    true_z = z[np.arange(len(y)), y]
    return (log_z - true_z) / LN2


def _evaluate_2fold_split_single_model(
    logits_flat: np.ndarray,
    targets_flat: np.ndarray,
    fold0_mask: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """Fit T* on each fold and evaluate cross-entropy strictly out-of-fold on the complementary half."""
    f0 = np.asarray(fold0_mask, dtype=bool)
    f1 = ~f0
    if int(f0.sum()) == 0 or int(f1.sum()) == 0:
        raise ValueError("Both 2-fold partitions must be non-empty")

    cal_on_0 = evaluate_logits_bits_and_cal(logits_flat[f0], targets_flat[f0])
    cal_on_1 = evaluate_logits_bits_and_cal(logits_flat[f1], targets_flat[f1])
    t0 = float(cal_on_0["optimal_temperature"])
    t1 = float(cal_on_1["optimal_temperature"])

    raw_bits = per_residue_bits_at_temperature(logits_flat, targets_flat, 1.0)
    oof_bits = np.empty(len(targets_flat), dtype=np.float64)
    # Fold 1 is evaluated using T* fit strictly on Fold 0, and vice versa
    oof_bits[f1] = per_residue_bits_at_temperature(logits_flat[f1], targets_flat[f1], t0)
    oof_bits[f0] = per_residue_bits_at_temperature(logits_flat[f0], targets_flat[f0], t1)

    h_raw = float(np.mean(raw_bits))
    h_oof = float(np.mean(oof_bits))
    in_sample = evaluate_logits_bits_and_cal(logits_flat, targets_flat)
    h_in = float(in_sample["H_cal"])

    summary = {
        "n_residues": int(len(targets_flat)),
        "n_fold0": int(f0.sum()),
        "n_fold1": int(f1.sum()),
        "H_raw": h_raw,
        "H_cal_in_sample": h_in,
        "H_cal_oof": h_oof,
        "Delta_cal_in_sample": float(h_raw - h_in),
        "Delta_cal_oof": float(h_raw - h_oof),
        "oof_optimism_gap_bits": float(h_oof - h_in),
        "delta_h_raw": float(LOG2_20 - h_raw),
        "delta_h_cal_in_sample": float(LOG2_20 - h_in),
        "delta_h_cal_oof": float(LOG2_20 - h_oof),
        "T_opt_in_sample": float(in_sample["optimal_temperature"]),
        "T_opt_fold0_train": t0,
        "T_opt_fold1_train": t1,
    }
    return summary, oof_bits


def _build_balanced_family_disjoint_fold0_mask(
    family_ids_per_seq: Sequence[str],
    seq_residue_counts: Sequence[int],
    *,
    seed: int = 20261129,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Assign each unique family/superfamily to Fold 0 or Fold 1 balancing residue counts with zero overlap."""
    fam_totals: dict[str, int] = {}
    for fid, cnt in zip(family_ids_per_seq, seq_residue_counts):
        fk = str(fid)
        fam_totals[fk] = fam_totals.get(fk, 0) + int(cnt)

    rng = np.random.default_rng(int(seed))
    unique_fams = sorted(fam_totals.keys())
    # Deterministic tie-breaking shuffle followed by greedy largest-first residue balancing
    perm_fams = [unique_fams[i] for i in rng.permutation(len(unique_fams))]
    perm_fams.sort(key=lambda k: -fam_totals[k])

    fold0_fams: set[str] = set()
    fold1_fams: set[str] = set()
    sum0 = 0
    sum1 = 0
    for fk in perm_fams:
        if sum0 <= sum1:
            fold0_fams.add(fk)
            sum0 += fam_totals[fk]
        else:
            fold1_fams.add(fk)
            sum1 += fam_totals[fk]
    if not fold0_fams or not fold1_fams:
        raise ValueError("Need at least 2 distinct families for family-disjoint 2-fold split")

    assert len(fold0_fams & fold1_fams) == 0
    mask_chunks = [
        np.full(int(cnt), str(fid) in fold0_fams, dtype=bool)
        for fid, cnt in zip(family_ids_per_seq, seq_residue_counts)
    ]
    return np.concatenate(mask_chunks, axis=0), sorted(fold0_fams), sorted(fold1_fams)


def _family_cluster_bootstrap_gain(
    gain_bits_per_pos: np.ndarray,
    cluster_ids_per_pos: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261203,
) -> dict[str, float | int]:
    """Cluster bootstrap 95% CI resampling superfamilies/families with replacement."""
    uniq, inv = np.unique(cluster_ids_per_pos, return_inverse=True)
    n_cl = int(len(uniq))
    cl_sums = np.bincount(inv, weights=gain_bits_per_pos, minlength=n_cl)
    cl_cnts = np.bincount(inv, minlength=n_cl).astype(np.float64)
    pt = float(np.sum(cl_sums) / max(1.0, float(np.sum(cl_cnts))))
    if n_cl < 2:
        return {"n_clusters": n_cl, "value": pt, "bootstrap_se": 0.0, "ci95_low": pt, "ci95_high": pt}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_cl, size=(int(n_boot), n_cl))
    boot_vals = np.sum(cl_sums[idx], axis=1) / np.maximum(1.0, np.sum(cl_cnts[idx], axis=1))
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return {
        "n_clusters": n_cl,
        "value": pt,
        "bootstrap_se": float(np.std(boot_vals, ddof=1)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def compute_2fold_oof_temperature_calibration(
    potts_logits_list: Sequence[np.ndarray],
    profile_logits_list: Sequence[np.ndarray],
    targets_list: Sequence[np.ndarray],
    *,
    gemme_logits_list: Sequence[np.ndarray] | None = None,
    cov_mask_list: Sequence[np.ndarray] | None = None,
    family_ids: Sequence[str] | None = None,
    seed: int = 20261129,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute uncalibrated, in-sample calibrated, and 2-fold OOF calibrated cross-entropy & epistatic gain."""
    if not (len(potts_logits_list) == len(profile_logits_list) == len(targets_list)):
        raise ValueError("Potts, Profile, and target sequence lists must have identical length")

    n_seqs = len(targets_list)
    fids = [str(family_ids[i]) if family_ids is not None else f"fam_{i:04d}" for i in range(n_seqs)]

    def _run_subset(use_cov_only: bool) -> dict[str, Any]:
        p_chunks: list[np.ndarray] = []
        pr_chunks: list[np.ndarray] = []
        gm_chunks: list[np.ndarray] = []
        tg_chunks: list[np.ndarray] = []
        fid_seq: list[str] = []
        cnt_seq: list[int] = []
        cl_chunks: list[np.ndarray] = []

        for i in range(n_seqs):
            tg = np.asarray(targets_list[i], dtype=np.int64)
            valid = (tg >= 0) & (tg < VOCAB_AA)
            if use_cov_only and cov_mask_list is not None:
                valid = valid & np.asarray(cov_mask_list[i], dtype=bool)
            cnt = int(valid.sum())
            if cnt == 0:
                continue
            p_chunks.append(np.asarray(potts_logits_list[i], dtype=np.float32)[valid])
            pr_chunks.append(np.asarray(profile_logits_list[i], dtype=np.float32)[valid])
            if gemme_logits_list is not None:
                gm_chunks.append(np.asarray(gemme_logits_list[i], dtype=np.float32)[valid])
            tg_chunks.append(tg[valid])
            fid_seq.append(fids[i])
            cnt_seq.append(cnt)
            cl_chunks.append(np.full(cnt, fids[i], dtype=object))

        p_flat = np.concatenate(p_chunks, axis=0)
        pr_flat = np.concatenate(pr_chunks, axis=0)
        tg_flat = np.concatenate(tg_chunks, axis=0)
        cl_flat = np.concatenate(cl_chunks, axis=0)
        n_tot = int(len(tg_flat))

        # 1. Residue-level seeded 2-fold split + deterministic even/odd residue split
        rng = np.random.default_rng(int(seed) + (503 if use_cov_only else 101))
        perm = rng.permutation(n_tot)
        res_fold0 = np.zeros(n_tot, dtype=bool)
        res_fold0[perm[: (n_tot + 1) // 2]] = True

        even_fold0 = (np.arange(n_tot) % 2) == 0

        # 2. Superfamily/family-disjoint 2-fold split
        fam_fold0, f0_fams, f1_fams = _build_balanced_family_disjoint_fold0_mask(
            fid_seq, cnt_seq, seed=int(seed) + 211
        )

        p_raw_bits = per_residue_bits_at_temperature(p_flat, tg_flat, 1.0)
        pr_raw_bits = per_residue_bits_at_temperature(pr_flat, tg_flat, 1.0)

        p_res, p_res_oof = _evaluate_2fold_split_single_model(p_flat, tg_flat, res_fold0)
        pr_res, pr_res_oof = _evaluate_2fold_split_single_model(pr_flat, tg_flat, res_fold0)

        p_eo, p_eo_oof = _evaluate_2fold_split_single_model(p_flat, tg_flat, even_fold0)
        pr_eo, pr_eo_oof = _evaluate_2fold_split_single_model(pr_flat, tg_flat, even_fold0)

        p_fam, p_fam_oof = _evaluate_2fold_split_single_model(p_flat, tg_flat, fam_fold0)
        pr_fam, pr_fam_oof = _evaluate_2fold_split_single_model(pr_flat, tg_flat, fam_fold0)

        out_sub: dict[str, Any] = {
            "n_sequences": len(cnt_seq),
            "n_distinct_superfamilies": len(set(fid_seq)),
            "n_residues": n_tot,
            "side_by_side_comparison": {
                "uncalibrated_raw": {
                    "H_profile": pr_res["H_raw"],
                    "H_potts": p_res["H_raw"],
                    "delta_h_profile": pr_res["delta_h_raw"],
                    "delta_h_potts": p_res["delta_h_raw"],
                    "delta_h_pair_potts_over_profile": float(pr_res["H_raw"] - p_res["H_raw"]),
                    "family_bootstrap_delta_h_pair": _family_cluster_bootstrap_gain(
                        pr_raw_bits - p_raw_bits, cl_flat, n_boot=n_boot, seed=seed + 1
                    ),
                },
                "in_sample_calibrated": {
                    "H_profile": pr_res["H_cal_in_sample"],
                    "H_potts": p_res["H_cal_in_sample"],
                    "T_opt_profile": pr_res["T_opt_in_sample"],
                    "T_opt_potts": p_res["T_opt_in_sample"],
                    "Delta_cal_profile": pr_res["Delta_cal_in_sample"],
                    "Delta_cal_potts": p_res["Delta_cal_in_sample"],
                    "delta_h_profile": pr_res["delta_h_cal_in_sample"],
                    "delta_h_potts": p_res["delta_h_cal_in_sample"],
                    "delta_h_pair_potts_over_profile": float(
                        pr_res["H_cal_in_sample"] - p_res["H_cal_in_sample"]
                    ),
                },
                "residue_2fold_oof_calibrated": {
                    "H_profile": pr_res["H_cal_oof"],
                    "H_potts": p_res["H_cal_oof"],
                    "T_opt_profile_folds": [pr_res["T_opt_fold0_train"], pr_res["T_opt_fold1_train"]],
                    "T_opt_potts_folds": [p_res["T_opt_fold0_train"], p_res["T_opt_fold1_train"]],
                    "Delta_cal_profile_oof": pr_res["Delta_cal_oof"],
                    "Delta_cal_potts_oof": p_res["Delta_cal_oof"],
                    "oof_optimism_gap_profile": pr_res["oof_optimism_gap_bits"],
                    "oof_optimism_gap_potts": p_res["oof_optimism_gap_bits"],
                    "delta_h_profile_oof": pr_res["delta_h_cal_oof"],
                    "delta_h_potts_oof": p_res["delta_h_cal_oof"],
                    "delta_h_pair_potts_over_profile_oof": float(pr_res["H_cal_oof"] - p_res["H_cal_oof"]),
                    "family_bootstrap_delta_h_pair_oof": _family_cluster_bootstrap_gain(
                        pr_res_oof - p_res_oof, cl_flat, n_boot=n_boot, seed=seed + 2
                    ),
                },
                "even_odd_residue_2fold_oof_calibrated": {
                    "H_profile": pr_eo["H_cal_oof"],
                    "H_potts": p_eo["H_cal_oof"],
                    "delta_h_pair_potts_over_profile_oof": float(pr_eo["H_cal_oof"] - p_eo["H_cal_oof"]),
                },
                "family_disjoint_2fold_oof_calibrated": {
                    "n_superfamilies_fold0": len(f0_fams),
                    "n_superfamilies_fold1": len(f1_fams),
                    "superfamily_overlap_count": 0,
                    "n_residues_fold0": p_fam["n_fold0"],
                    "n_residues_fold1": p_fam["n_fold1"],
                    "H_profile": pr_fam["H_cal_oof"],
                    "H_potts": p_fam["H_cal_oof"],
                    "T_opt_profile_folds": [pr_fam["T_opt_fold0_train"], pr_fam["T_opt_fold1_train"]],
                    "T_opt_potts_folds": [p_fam["T_opt_fold0_train"], p_fam["T_opt_fold1_train"]],
                    "Delta_cal_profile_oof": pr_fam["Delta_cal_oof"],
                    "Delta_cal_potts_oof": p_fam["Delta_cal_oof"],
                    "oof_optimism_gap_profile": pr_fam["oof_optimism_gap_bits"],
                    "oof_optimism_gap_potts": p_fam["oof_optimism_gap_bits"],
                    "delta_h_profile_oof": pr_fam["delta_h_cal_oof"],
                    "delta_h_potts_oof": p_fam["delta_h_cal_oof"],
                    "delta_h_pair_potts_over_profile_oof": float(pr_fam["H_cal_oof"] - p_fam["H_cal_oof"]),
                    "family_bootstrap_delta_h_pair_oof": _family_cluster_bootstrap_gain(
                        pr_fam_oof - p_fam_oof, cl_flat, n_boot=n_boot, seed=seed + 3
                    ),
                },
            },
            "potts_detail": {"residue_2fold_oof": p_res, "family_disjoint_2fold_oof": p_fam},
            "profile_detail": {"residue_2fold_oof": pr_res, "family_disjoint_2fold_oof": pr_fam},
        }
        if gm_chunks:
            gm_flat = np.concatenate(gm_chunks, axis=0)
            gm_res, _ = _evaluate_2fold_split_single_model(gm_flat, tg_flat, res_fold0)
            gm_fam, _ = _evaluate_2fold_split_single_model(gm_flat, tg_flat, fam_fold0)
            out_sub["gemme_detail"] = {"residue_2fold_oof": gm_res, "family_disjoint_2fold_oof": gm_fam}
        return out_sub

    res: dict[str, Any] = {"full_sequence": _run_subset(use_cov_only=False)}
    if cov_mask_list is not None:
        res["msa_covered_columns"] = _run_subset(use_cov_only=True)
    return res


def _fit_single_potts_cpu_worker(args_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, str, float, int]) -> tuple[np.ndarray, bool]:
    msa_rows, weights, bg_probs, query_seq, lambda_scale, max_iter = args_tuple
    torch.set_num_threads(1)
    fit = fit_potts_pll_torch(
        msa_rows,
        weights,
        bg_probs,
        contact_mask=None,
        lambda_h=DEFAULT_POTTS_LAMBDA_H,
        lambda_scale=float(lambda_scale),
        max_iter=int(max_iter),
        device=torch.device("cpu"),
    )
    lg = evaluate_potts_pll_logits(fit, query_seq)
    return np.asarray(lg, dtype=np.float32), bool(fit.converged)


def _compute_or_load_m2372_potts128_logits(
    *,
    repo_root: Path,
    cache_npz: Path,
    cv_alpha: float = 5.0,
    cv_lambda_scale: float = 0.05,
    gemme_train_temp: float = 0.45032497391333376,
    max_potts_families: int = 128,
    potts_max_iter: int = 70,
    threads: int = 16,
    seed: int = 20261129,
    recompute: bool = False,
) -> dict[str, Any]:
    """Load cached (15,521 x 20) logits or compute them on CPU using cached DIAMOND alignments."""
    if cache_npz.is_file() and not recompute:
        z = np.load(cache_npz, allow_pickle=False)
        lengths = [int(x) for x in z["lengths"]]
        offsets = np.cumsum([0] + lengths)
        p_flat = z["potts_logits"]
        pr_flat = z["profile_logits"]
        gm_flat = z["gemme_logits"]
        tg_flat = z["targets"]
        cov_flat = z["cov_masks"]
        return {
            "potts_logits": [p_flat[offsets[i] : offsets[i + 1]] for i in range(len(lengths))],
            "profile_logits": [pr_flat[offsets[i] : offsets[i + 1]] for i in range(len(lengths))],
            "gemme_logits": [gm_flat[offsets[i] : offsets[i + 1]] for i in range(len(lengths))],
            "targets": [tg_flat[offsets[i] : offsets[i + 1]] for i in range(len(lengths))],
            "cov_masks": [cov_flat[offsets[i] : offsets[i + 1]] for i in range(len(lengths))],
            "cath_ids": [str(x) for x in z["cath_ids"]],
            "query_ids": [str(x) for x in z["query_ids"]],
            "n_converged": int(z["n_converged"][0]),
            "cache_hit": True,
        }

    bundle_dir = repo_root / "output/stage2_large_25m"
    splits_dir = bundle_dir / "splits"
    bmanifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    arm_meta = (bmanifest.get("arms") or {}).get("M2372_all_cath") or {}
    train_npz = splits_dir / str((arm_meta.get("train") or {}).get("file") or "train_M2372_all_cath.npz")
    uh_npz = splits_dir / str(
        (arm_meta.get("eval_unseen_homolog") or {}).get("file") or "eval_unseen_homolog_M2372_all_cath.npz"
    )
    uf_npz = splits_dir / "eval_unseen_fold.npz"

    tr_ids, tr_seqs, _, _ = decode_packed_sequences(train_npz)
    uh_ids, uh_seqs, uh_ch, uh_ct = decode_packed_sequences(uh_npz)
    uf_ids, uf_seqs, uf_ch, uf_ct = decode_packed_sequences(uf_npz)

    bg_sample = tr_seqs if len(tr_seqs) <= 100_000 else tr_seqs[:: max(1, len(tr_seqs) // 100_000)]
    bg_probs = compute_background_aa_probs(bg_sample)

    uh_queries = list(zip(uh_ids[:1024], uh_seqs[:1024], uh_ch[:1024], uh_ct[:1024]))
    uf_queries = list(zip(uf_ids[:512], uf_seqs[:512], uf_ch[:512], uf_ct[:512]))
    diamond_bin = repo_root / "external/tools/diamond/diamond"
    db_cache = repo_root / "output/canonical/s2_4_evolutionary_explicit/_diamond_cache/stage2_large_25m_M2372_all_cath_train"

    all_msas = build_query_anchored_msas_diamond(
        uh_queries + uf_queries,
        list(zip(tr_ids, tr_seqs)),
        diamond_bin=diamond_bin,
        max_hits_per_query=512,
        evalue=1e-3,
        min_query_coverage=0.50,
        sensitivity="sensitive",
        threads=threads,
        exclude_exact_sequence_matches=True,
        db_cache_path=db_cache,
    )
    uh_msas = all_msas[: len(uh_queries)]
    potts_indices = _select_potts_subset_indices(
        uh_msas,
        max_families=max_potts_families,
        min_depth=3,
        stratify_by_depth=True,
        seed=seed + 17,
    )

    cpu_dev = torch.device("cpu")
    worker_inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, str, float, int]] = []
    prof_list: list[np.ndarray] = []
    gemme_list: list[np.ndarray] = []
    tg_list: list[np.ndarray] = []
    cov_list: list[np.ndarray] = []
    cath_ids: list[str] = []
    query_ids: list[str] = []

    for idx in potts_indices:
        m = uh_msas[idx]
        w, _ = compute_sequence_weights_torch(m.msa_rows, device=cpu_dev)
        pf = fit_profile_from_msa(m.msa_rows, w, bg_probs, alpha=cv_alpha)
        gm = fit_gemme_from_msa(m.msa_rows, w, bg_probs, reference_seq=None)
        prof_list.append(np.asarray(pf.log_probs, dtype=np.float32))
        gemme_list.append(np.asarray(gm.combined_scores / float(gemme_train_temp), dtype=np.float32))
        tg_list.append(encode_aa_int8(m.query_seq))
        cov_list.append(np.asarray(pf.col_weights > 0.0, dtype=bool))
        cath_ids.append(str(m.cath_h))
        query_ids.append(str(m.query_id))
        worker_inputs.append((m.msa_rows, w, bg_probs, m.query_seq, float(cv_lambda_scale), int(potts_max_iter)))

    n_workers = max(1, min(int(threads), 16, len(worker_inputs)))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        potts_out = list(pool.map(_fit_single_potts_cpu_worker, worker_inputs))

    potts_list = [x[0] for x in potts_out]
    n_conv = sum(1 for x in potts_out if x[1])

    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_npz,
        lengths=np.asarray([len(t) for t in tg_list], dtype=np.int32),
        potts_logits=np.concatenate(potts_list, axis=0),
        profile_logits=np.concatenate(prof_list, axis=0),
        gemme_logits=np.concatenate(gemme_list, axis=0),
        targets=np.concatenate(tg_list, axis=0),
        cov_masks=np.concatenate(cov_list, axis=0),
        cath_ids=np.asarray(cath_ids, dtype="U64"),
        query_ids=np.asarray(query_ids, dtype="U128"),
        n_converged=np.asarray([n_conv], dtype=np.int32),
    )
    return {
        "potts_logits": potts_list,
        "profile_logits": prof_list,
        "gemme_logits": gemme_list,
        "targets": tg_list,
        "cov_masks": cov_list,
        "cath_ids": cath_ids,
        "query_ids": query_ids,
        "n_converged": n_conv,
        "cache_hit": False,
    }


def refuse_existing_outputs(*paths: Path | None) -> None:
    """Fail before any compute unless every output path is distinct and neither it nor its sidecar exists.

    A written receipt is sealed: a rerun writes new files and never replaces one.
    """
    given = [p.resolve() for p in paths if p is not None]
    if len(set(given)) != len(given):
        raise ValueError(f"Output paths must be distinct: {[str(p) for p in given]}")
    for path in given:
        if path.exists() or path.with_name(f"{path.name}.sha256").exists():
            raise FileExistsError(f"Refusing to overwrite existing receipt {path}; write to a new path")


def run_explicit_evolutionary_oof_calibration_update(
    *,
    repo_root: Path,
    source_summary_json: Path,
    canonical_out_json: Path,
    results_out_json: Path | None,
    source_compact_json: Path | None = None,
    compact_out_json: Path | None = None,
    threads: int = 16,
    potts_max_iter: int = 70,
    seed: int = 20261129,
    git_commit: str | None = None,
    recompute_cache: bool = False,
) -> dict[str, Any]:
    """Compute 2-fold OOF scalar temperature calibration on M2372_all_cath (15,521 residues) on CPU.

    The source summaries are only read; the calibrated full summary (and, when a source compact
    summary is given, the calibrated compact summary) are written as new receipts.
    """
    if (source_compact_json is None) != (compact_out_json is None):
        raise ValueError("source_compact_json and compact_out_json must be given together")
    refuse_existing_outputs(canonical_out_json, results_out_json, compact_out_json)
    t0 = time.perf_counter()
    cache_npz = (
        repo_root
        / "output/canonical/s2_4_evolutionary_explicit/_diamond_cache/m2372_potts128_oof_logits_cache.npz"
    )
    full_doc = json.loads(source_summary_json.read_text(encoding="utf-8"))
    m2372 = full_doc["suite2_stage2_large_25m"]["M2372_all_cath"]
    cv_alpha = float(m2372["profile"]["cv_alpha"])
    gemme_temp = float(m2372["gemme"]["train_calibrated_temperature"])
    cv_ls = float(m2372["potts_full_subset"]["cv_lambda_scale"])

    data = _compute_or_load_m2372_potts128_logits(
        repo_root=repo_root,
        cache_npz=cache_npz,
        cv_alpha=cv_alpha,
        cv_lambda_scale=cv_ls,
        gemme_train_temp=gemme_temp,
        max_potts_families=int(m2372["potts_full_subset"]["n_families"]),
        potts_max_iter=potts_max_iter,
        threads=threads,
        seed=seed,
        recompute=recompute_cache,
    )

    oof_cal = compute_2fold_oof_temperature_calibration(
        data["potts_logits"],
        data["profile_logits"],
        data["targets"],
        gemme_logits_list=data["gemme_logits"],
        cov_mask_list=data["cov_masks"],
        family_ids=data["cath_ids"],
        seed=seed,
        n_boot=2000,
    )
    oof_cal["cohort"] = "stage2_large_25m.M2372_all_cath.potts_full_subset"
    oof_cal["cv_alpha"] = cv_alpha
    oof_cal["cv_lambda_scale"] = cv_ls
    oof_cal["wall_sec"] = round(time.perf_counter() - t0, 2)

    if int(oof_cal["full_sequence"]["n_residues"]) != 15_521:
        raise RuntimeError(
            f"Expected exact 15,521 held-out residues on M2372_all_cath, got {oof_cal['full_sequence']['n_residues']}"
        )

    git_c = _resolve_git_commit(git_commit)
    b_sha = _resolve_explicit_evolutionary_bundle_sha256(repo_root)

    full_doc["generated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    full_doc["git_commit"] = git_c
    full_doc["bundle_sha256"] = b_sha
    full_doc["oof_temperature_calibration_m2372_15521"] = oof_cal
    full_doc["suite2_stage2_large_25m"]["M2372_all_cath"]["potts_full_subset"][
        "oof_temperature_calibration"
    ] = oof_cal
    assert_no_forbidden_infra_strings(full_doc, label="explicit_evolutionary_benchmark_summary")
    full_digest = write_json_with_sha256(canonical_out_json, full_doc)
    if results_out_json is not None:
        write_json_with_sha256(results_out_json, full_doc)

    if source_compact_json is not None and compact_out_json is not None:
        comp_doc = json.loads(source_compact_json.read_text(encoding="utf-8"))
        comp_doc["generated_utc"] = full_doc["generated_utc"]
        comp_doc["source_artifact"] = {
            **comp_doc.get("source_artifact", {}),
            "canonical_mirror_path": os.path.relpath(canonical_out_json, repo_root),
            "results_path": None if results_out_json is None else os.path.relpath(results_out_json, repo_root),
            "sha256": full_digest,
            "source_generated_utc": full_doc["generated_utc"],
        }
        comp_doc["git_commit"] = git_c
        comp_doc["bundle_sha256"] = b_sha
        comp_doc["oof_temperature_calibration_m2372_15521"] = oof_cal
        if (
            isinstance(comp_doc.get("suite2_stage2_large_25m_summary"), dict)
            and isinstance(comp_doc["suite2_stage2_large_25m_summary"].get("M2372_all_cath"), dict)
            and isinstance(
                comp_doc["suite2_stage2_large_25m_summary"]["M2372_all_cath"].get("potts_full_subset"), dict
            )
        ):
            comp_doc["suite2_stage2_large_25m_summary"]["M2372_all_cath"]["potts_full_subset"][
                "oof_temperature_calibration"
            ] = oof_cal
        assert_no_forbidden_infra_strings(comp_doc, label="explicit_evolutionary_summary")
        write_json_with_sha256(compact_out_json, comp_doc)

    return oof_cal


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run Section 2.4 Explicit Evolutionary Information Benchmark "
            "(Profile, Regularized Full & Contact-Sparse Potts PLL, GEMME) on Section 2.1 held-out families."
        )
    )
    p.add_argument(
        "--repo-root",
        type=Path,
        default=Path("/Data/lzp/plm-capability-boundaries"),
        help="Repository root containing output/, data/, external/, and results/.",
    )
    p.add_argument(
        "--canonical-out-json",
        type=Path,
        default=Path(
            "/Data/lzp/plm-capability-boundaries/output/canonical/s2_4_evolutionary_explicit/explicit_evolutionary_benchmark_summary.json"
        ),
        help="Canonical summary JSON output path; must not exist.",
    )
    p.add_argument(
        "--results-out-json",
        type=Path,
        required=True,
        help="Results mirror summary JSON output path; must not exist.",
    )
    p.add_argument("--device", type=str, default="cpu", help="PyTorch device (default cpu).")
    p.add_argument("--threads", type=int, default=16, help="CPU threads for DIAMOND alignments and parallel CPU Potts fits.")
    p.add_argument("--max-potts-per-m-tier", type=int, default=64, help="Potts families per M-tier in p2_m4096.")
    p.add_argument("--max-potts-large", type=int, default=128, help="Potts families per arm in stage2_large_25m.")
    p.add_argument("--max-potts-u50", type=int, default=160, help="Potts families in p2_uniref50_240m.")
    p.add_argument("--max-contact-sparse", type=int, default=96, help="3D-structure families for Contact-Sparse vs Full Potts.")
    p.add_argument("--potts-max-iter", type=int, default=70, help="Max L-BFGS iterations per Potts PLL fit.")
    p.add_argument("--seed", type=int, default=20261129, help="Deterministic RNG seed.")
    p.add_argument(
        "--oof-calibration-only",
        action="store_true",
        help=(
            "Run CPU-only 2-fold out-of-fold temperature calibration on M2372_all_cath (15,521 residues), "
            "reading --source-summary-json and writing the calibrated summaries as new files."
        ),
    )
    p.add_argument(
        "--source-summary-json",
        type=Path,
        default=None,
        help="With --oof-calibration-only (required there): existing full benchmark summary to calibrate; only read.",
    )
    p.add_argument(
        "--source-compact-json",
        type=Path,
        default=None,
        help="With --oof-calibration-only: existing compact summary to carry the calibration; only read.",
    )
    p.add_argument(
        "--compact-out-json",
        type=Path,
        default=None,
        help="With --source-compact-json: calibrated compact summary output path; must not exist.",
    )
    p.add_argument("--recompute-oof-cache", action="store_true")
    p.add_argument("--git-commit", type=str, default=None)
    args = p.parse_args(argv)
    if args.oof_calibration_only and args.source_summary_json is None:
        p.error("--oof-calibration-only requires --source-summary-json")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.oof_calibration_only:
        oof = run_explicit_evolutionary_oof_calibration_update(
            repo_root=args.repo_root,
            source_summary_json=args.source_summary_json,
            canonical_out_json=args.canonical_out_json,
            results_out_json=args.results_out_json,
            source_compact_json=args.source_compact_json,
            compact_out_json=args.compact_out_json,
            threads=args.threads,
            potts_max_iter=args.potts_max_iter,
            seed=args.seed,
            git_commit=args.git_commit,
            recompute_cache=args.recompute_oof_cache,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "n_residues": oof["full_sequence"]["n_residues"],
                    "wall_sec": oof["wall_sec"],
                    "side_by_side_fullseq": oof["full_sequence"]["side_by_side_comparison"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    refuse_existing_outputs(args.canonical_out_json, args.results_out_json)
    run_explicit_evolutionary_benchmark(
        repo_root=args.repo_root,
        canonical_out_json=args.canonical_out_json,
        results_out_json=args.results_out_json,
        device_str=args.device,
        threads=args.threads,
        max_potts_per_m_tier=args.max_potts_per_m_tier,
        max_potts_large=args.max_potts_large,
        max_potts_u50=args.max_potts_u50,
        max_contact_sparse=args.max_contact_sparse,
        potts_max_iter=args.potts_max_iter,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
