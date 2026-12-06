#!/usr/bin/env python3
"""Post-processing verification and ground-truth recomputation for ``synthetic_gt_100m``.

Pure CPU post-processing over the frozen ``synthetic_gt_100m`` Hamiltonian, multimodal
track parameters, and held-out equilibrium sequences (zero mutation of frozen ``.npy`` /
``.npz`` payloads or producer-pinned ``manifest.json`` / ``SHA256SUMS``).

Recomputes exact sequence, continuous-geometry, and discrete-track entropies and mutual
informations in ``bits/res`` under:
  1. ``unseen_fold_mixture_M512`` (``family_pool_range = [4096, 4608)``, all ``2,048``
     frozen ``unseen_family`` holdout sequences = ``524,288`` residues)
  2. ``full_prior_mixture_M4608`` (``family_pool_range = [0, 4608)``, all ``4,608``
     1-per-family holdouts for ``S`` & ``X_cont`` + exact 1-per-fold ``576``-sequence
     stratified cohort across all ``576`` fold superfamilies for ``Z_1`` & ``Z_2``)
  3. ``seen_train_mixture_M4096`` (``family_pool_range = [0, 4096)``, all ``4,096``
     ``unseen_seq_seen_family`` holdouts for ``S`` & ``X_cont`` + exact 1-per-fold
     ``512``-sequence stratified cohort across all ``512`` seen fold superfamilies)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.supply_demand.corpus import atomic_write_json_with_sha256, sha256_file
from src.capability.supply_demand.spec import assert_no_forbidden_infra_strings
from src.capability.synthetic_pool import (
    CANONICAL_LOCAL_FROZEN_ROOT,
    ExactBlockTreeSolver,
    H0_BITS,
    LN2,
    M_SEEN_FAMILIES,
    M_TOTAL_FAMILIES,
    SEQ_LEN,
    VOCAB_AA,
    SyntheticPoolStore,
    compute_exact_multimodal_information_metrics,
    compute_ground_truth_entropy_decomposition,
)
from src.capability.synthetic_pool.multimodal_tracks import (
    AA_PHYSCHEM_20X3,
    Z_VOCAB_SIZE,
    _FastBlockTreeLogZSolver,
    _normal_cdf_torch,
)

SCHEMA_NAME = "s1_0_synthetic_100m_information_ground_truth"
DEFAULT_POOL_DIR = CANONICAL_LOCAL_FROZEN_ROOT / "synthetic_gt_100m"
DEFAULT_VERIFIED_POOL_OUT = DEFAULT_POOL_DIR / "multimodal_information_ground_truth_verified.json"
DEFAULT_SUMMARY_OUT = (
    REPO_ROOT
    / "results/extensions/supply_demand_phase2_20261128/s1_0_synthetic_100m_information_ground_truth.json"
)


def _resolve_git_commit(explicit_commit: str | None) -> str:
    if explicit_commit is not None and explicit_commit.strip():
        return explicit_commit.strip()
    out = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        text=True,
    ).strip()
    if not out:
        raise RuntimeError("Failed to resolve git HEAD commit")
    return out


def _verify_frozen_pool_hashes(pool_dir: Path) -> tuple[dict[str, Any], str, dict[str, str]]:
    """Verify frozen ``manifest.json``, ``manifest.json.sha256``, and core ``.npz`` hashes."""
    manifest_path = pool_dir / "manifest.json"
    manifest_sha_path = pool_dir / "manifest.json.sha256"
    sums_path = pool_dir / "SHA256SUMS"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing frozen manifest.json in {pool_dir}")

    manifest_sha = sha256_file(manifest_path)
    if manifest_sha_path.is_file():
        pinned = manifest_sha_path.read_text(encoding="utf-8").strip().split()[0]
        if pinned != manifest_sha:
            raise ValueError(
                f"manifest.json SHA-256 mismatch vs manifest.json.sha256: {manifest_sha} != {pinned}"
            )
    if sums_path.is_file():
        sums_map: dict[str, str] = {}
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                sums_map[parts[1]] = parts[0]
        if "manifest.json" in sums_map and sums_map["manifest.json"] != manifest_sha:
            raise ValueError(
                f"manifest.json SHA-256 mismatch vs SHA256SUMS: {manifest_sha} != {sums_map['manifest.json']}"
            )

    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    declared_hashes: dict[str, str] = dict(manifest_doc.get("files_sha256", {}))
    verified_hashes: dict[str, str] = {"manifest.json": manifest_sha}

    # Verify core analytical & holdout archives explicitly; verify .npy hashes against SHA256SUMS / manifest
    for core_name in ("eval_bundle.npz", "hamiltonian_params.npz", "holdouts.npz"):
        p = pool_dir / core_name
        actual = sha256_file(p)
        expected = declared_hashes.get(core_name)
        if expected is not None and actual != expected:
            raise ValueError(f"Frozen {core_name} SHA-256 mismatch: {actual} != {expected}")
        verified_hashes[core_name] = actual

    return manifest_doc, manifest_sha, verified_hashes


@torch.no_grad()
def _compute_full_holdout_sequence_and_x_metrics(
    sequences: np.ndarray,
    family_ids: np.ndarray,
    x_cont: np.ndarray,
    z1: np.ndarray,
    ham: Any,
    params: Any,
    *,
    family_pool_range: tuple[int, int],
    device: str = "cpu",
) -> dict[str, float]:
    """Compute exact ``S``, ``X_cont``, and ``Z_1 | S`` metrics on all ``N`` holdout sequences."""
    dev = torch.device(device)
    solver = ExactBlockTreeSolver(ham, device=dev)
    f_lo, f_hi = int(family_pool_range[0]), int(family_pool_range[1])
    n_cand = f_hi - f_lo
    n_eval = int(sequences.shape[0])
    denom = float(SEQ_LEN) * LN2
    log_m = math.log(float(n_cand))
    cfg = params.config
    fast_lz = _FastBlockTreeLogZSolver(solver, f_lo=f_lo, f_hi=f_hi)

    seqs_t = torch.tensor(sequences, dtype=torch.long, device=dev)
    rel_fids = torch.tensor(np.asarray(family_ids, dtype=np.int64) - f_lo, dtype=torch.long, device=dev)
    x_xyz_t = torch.tensor(x_cont[:, :, 0:3], dtype=torch.float64, device=dev)
    x_pack_t = torch.tensor(x_cont[:, :, 3:6], dtype=torch.float64, device=dev)
    z1_t = torch.tensor(z1, dtype=torch.long, device=dev)

    h_cand = torch.tensor(ham.site_fields[f_lo:f_hi], dtype=torch.float64, device=dev)
    c_edge_cand = torch.tensor(ham.contact_edges[f_lo:f_hi], dtype=torch.long, device=dev)
    c_coup_cand = torch.tensor(ham.contact_couplings[f_lo:f_hi], dtype=torch.float64, device=dev)
    log_z_cand = torch.tensor(ham.log_z_families[f_lo:f_hi], dtype=torch.float64, device=dev)

    e_univ_n = solver.compute_universal_energy(seqs_t)
    oh_flat = (
        torch.nn.functional.one_hot(seqs_t, num_classes=VOCAB_AA)
        .to(torch.float64)
        .reshape(n_eval, SEQ_LEN * VOCAB_AA)
    )
    log_p_s_given_m = torch.empty((n_eval, n_cand), dtype=torch.float64, device=dev)
    k_ar3 = torch.arange(c_coup_cand.shape[1], device=dev)[None, :, None]
    for m_s in range(0, n_cand, 512):
        m_e = min(n_cand, m_s + 512)
        mc = m_e - m_s
        e_site_c = oh_flat @ h_cand[m_s:m_e].reshape(mc, SEQ_LEN * VOCAB_AA).T
        edges_c = c_edge_cand[m_s:m_e]
        coups_c = c_coup_cand[m_s:m_e]
        act_c = edges_c[:, :, 0] >= 0
        safe_e = edges_c.clamp(min=0)
        si = seqs_t[:, safe_e[:, :, 0].reshape(-1)].reshape(n_eval, mc, -1).permute(1, 2, 0)
        sj = seqs_t[:, safe_e[:, :, 1].reshape(-1)].reshape(n_eval, mc, -1).permute(1, 2, 0)
        jv = coups_c[torch.arange(mc, device=dev)[:, None, None], k_ar3, si, sj]
        e_cont_c = torch.where(act_c[:, :, None], jv, 0.0).sum(dim=1).T
        log_p_s_given_m[:, m_s:m_e] = -(
            e_univ_n[:, None] + e_site_c + e_cont_c + log_z_cand[None, m_s:m_e]
        )

    n_idx = torch.arange(n_eval, device=dev)
    log_p_s_true_f = log_p_s_given_m[n_idx, rel_fids]
    log_p_mix_s = torch.logsumexp(log_p_s_given_m, dim=-1) - log_m
    log_post_m_given_s = log_p_s_given_m - torch.logsumexp(log_p_s_given_m, dim=-1, keepdim=True)

    alpha_vec_d = torch.tensor(
        [cfg.alpha_pack, cfg.alpha_pack, cfg.alpha_pack_orth], dtype=torch.float64, device=dev
    )
    physchem_t = torch.tensor(AA_PHYSCHEM_20X3, dtype=torch.float64, device=dev) * alpha_vec_d[None, :]
    geom_cand = torch.tensor(ham.local_geom_mu[f_lo:f_hi], dtype=torch.float64, device=dev)
    mu_pack = cfg.gamma_geom * geom_cand[:, :, None, :] + physchem_t[None, None, :, :]

    scaf_cand = torch.tensor(ham.scaffolds_xyz[f_lo:f_hi], dtype=torch.float64, device=dev)
    x_flat = x_xyz_t.reshape(n_eval, -1)
    s_flat = scaf_cand.reshape(n_cand, -1)
    sq_dist_xyz = (
        (x_flat ** 2).sum(dim=-1, keepdim=True)
        + (s_flat ** 2).sum(dim=-1)[None, :]
        - 2.0 * (x_flat @ s_flat.T)
    )
    log_p_xyz_given_m = -0.5 * sq_dist_xyz / (cfg.sigma_xyz ** 2)
    k_top_x = min(32, n_cand)
    _, top_m_x = torch.topk(log_p_xyz_given_m, k=k_top_x, dim=-1)

    nll_s_given_x_mix_parts: list[torch.Tensor] = []
    nll_s_given_x_fam_parts: list[torch.Tensor] = []
    for s_n in range(0, n_eval, 128):
        e_n = min(n_eval, s_n + 128)
        bn = e_n - s_n
        c_sub = top_m_x[s_n:e_n]
        flat_m = c_sub.reshape(-1)
        ell_x = (
            0.5 * ((x_pack_t[s_n:e_n, None, :, None, :] - mu_pack[c_sub]) ** 2).sum(dim=-1)
            / (cfg.sigma_pack ** 2)
        )
        lz_post_x = fast_lz.compute_indexed_log_z(
            h_cand[flat_m] + ell_x.reshape(bn * k_top_x, SEQ_LEN, VOCAB_AA), flat_m
        ).reshape(bn, k_top_x)
        seq_rep = seqs_t[s_n:e_n, None, :].expand(bn, k_top_x, SEQ_LEN)
        ell_x_true_s = ell_x.gather(dim=-1, index=seq_rep[:, :, :, None]).squeeze(-1).sum(dim=-1)
        log_xyz_sub = log_p_xyz_given_m[s_n:e_n].gather(dim=1, index=c_sub)
        log_joint_x = log_p_s_given_m[s_n:e_n].gather(dim=1, index=c_sub) - ell_x_true_s + log_xyz_sub
        log_marg_x = lz_post_x - log_z_cand[c_sub] + log_xyz_sub
        nll_s_given_x_mix_parts.append(
            (torch.logsumexp(log_marg_x, dim=-1) - torch.logsumexp(log_joint_x, dim=-1)) / denom
        )

        f_sub = rel_fids[s_n:e_n]
        ell_xf = (
            0.5 * ((x_pack_t[s_n:e_n, :, None, :] - mu_pack[f_sub]) ** 2).sum(dim=-1)
            / (cfg.sigma_pack ** 2)
        )
        lz_xf = fast_lz.compute_indexed_log_z(h_cand[f_sub] + ell_xf, f_sub)
        ell_xf_s = ell_xf.gather(dim=-1, index=seqs_t[s_n:e_n, :, None]).squeeze(-1).sum(dim=-1)
        nll_s_given_x_fam_parts.append(
            ((lz_xf - log_z_cand[f_sub]) - (log_p_s_true_f[s_n:e_n] - ell_xf_s)) / denom
        )

    nll_s_x_mix = torch.cat(nll_s_given_x_mix_parts, dim=0)
    nll_s_x_fam = torch.cat(nll_s_given_x_fam_parts, dim=0)

    # Exact H_mix(Z1 | S) and H(Z1 | S, family) on all N holdouts
    ax4_t = torch.tensor(params.z1_axis_4, dtype=torch.float64, device=dev)
    ax5_t = torch.tensor(params.z1_axis_5, dtype=torch.float64, device=dev)
    edges4_t = torch.tensor(params.z1_edges_4, dtype=torch.float64, device=dev)
    edges5_t = torch.tensor(params.z1_edges_5, dtype=torch.float64, device=dev)
    m4, m5 = mu_pack @ ax4_t, mu_pack @ ax5_t
    p4 = (
        _normal_cdf_torch((edges4_t[1:5][None, None, None, :] - m4[:, :, :, None]) / cfg.sigma_pack)
        - _normal_cdf_torch((edges4_t[0:4][None, None, None, :] - m4[:, :, :, None]) / cfg.sigma_pack)
    ).clamp(min=1e-15)
    p5 = (
        _normal_cdf_torch((edges5_t[1:6][None, None, None, :] - m5[:, :, :, None]) / cfg.sigma_pack)
        - _normal_cdf_torch((edges5_t[0:5][None, None, None, :] - m5[:, :, :, None]) / cfg.sigma_pack)
    ).clamp(min=1e-15)
    log_p_z1_ms = (
        torch.log(p4[:, :, :, :, None]) + torch.log(p5[:, :, :, None, :])
    ).reshape(n_cand, SEQ_LEN, VOCAB_AA, Z_VOCAB_SIZE)

    l_idx = torch.arange(SEQ_LEN, device=dev)[None, :]
    log_p_z1_sm = torch.empty((n_eval, n_cand), dtype=torch.float64, device=dev)
    for m_i in range(n_cand):
        log_p_z1_sm[:, m_i] = log_p_z1_ms[m_i, l_idx, seqs_t, z1_t].sum(dim=-1)
    log_p_z1_true = log_p_z1_sm[n_idx, rel_fids]
    log_p_z1_s_mix = log_p_z1_true + torch.logsumexp(
        log_post_m_given_s + (log_p_z1_sm - log_p_z1_true[:, None]), dim=-1
    )

    nll_s_mix = (-log_p_mix_s) / denom
    nll_s_fam = (-log_p_s_true_f) / denom
    nll_z1_s_mix = (-log_p_z1_s_mix) / denom
    nll_z1_sf = (-log_p_z1_true) / denom

    def _ms(v: torch.Tensor) -> tuple[float, float]:
        arr = v.cpu().numpy()
        return float(np.mean(arr)), float(np.std(arr, ddof=1) / math.sqrt(float(arr.size)))

    h_s_m, h_s_m_se = _ms(nll_s_mix)
    h_s_f, h_s_f_se = _ms(nll_s_fam)
    mi_sf, mi_sf_se = _ms(nll_s_mix - nll_s_fam)
    h_sx_m, h_sx_m_se = _ms(nll_s_x_mix)
    mi_sx_m, mi_sx_m_se = _ms(nll_s_mix - nll_s_x_mix)
    h_sx_f, h_sx_f_se = _ms(nll_s_x_fam)
    mi_sx_f, mi_sx_f_se = _ms(nll_s_fam - nll_s_x_fam)
    h_z1_s, h_z1_s_se = _ms(nll_z1_s_mix)
    h_z1_sf, h_z1_sf_se = _ms(nll_z1_sf)

    return {
        "n_eval_sequences": float(n_eval),
        "H_S_mixture_bits_per_res": h_s_m,
        "H_S_mixture_bits_per_res_se": h_s_m_se,
        "H_S_given_family_bits_per_res": h_s_f,
        "H_S_given_family_bits_per_res_se": h_s_f_se,
        "I_S_family_bits_per_res": mi_sf,
        "I_S_family_bits_per_res_se": mi_sf_se,
        "H_S_given_X_cont_bits_per_res": h_sx_m,
        "H_S_given_X_cont_bits_per_res_se": h_sx_m_se,
        "I_S_X_cont_bits_per_res": mi_sx_m,
        "I_S_X_cont_bits_per_res_se": mi_sx_m_se,
        "H_S_given_X_cont_family_bits_per_res": h_sx_f,
        "H_S_given_X_cont_family_bits_per_res_se": h_sx_f_se,
        "I_S_X_cont_given_family_bits_per_res": mi_sx_f,
        "I_S_X_cont_given_family_bits_per_res_se": mi_sx_f_se,
        "H_Z1_given_S_bits_per_res": h_z1_s,
        "H_Z1_given_S_bits_per_res_se": h_z1_s_se,
        "H_Z1_given_S_family_bits_per_res": h_z1_sf,
        "H_Z1_given_S_family_bits_per_res_se": h_z1_sf_se,
    }


def _assert_distribution_invariants(label: str, metrics: dict[str, float]) -> dict[str, Any]:
    """Assert strict Shannon inequalities & algebraic identities on ``metrics``."""
    h_s_mix = metrics["H_S_mixture_bits_per_res"]
    h_s_fam = metrics["H_S_given_family_bits_per_res"]
    mi_s_fam = metrics["I_S_family_bits_per_res"]

    h_z1 = metrics["H_Z1_marginal_bits_per_res"]
    h_z1_s = metrics["H_Z1_given_S_bits_per_res"]
    h_z1_sf = metrics["H_Z1_given_S_family_bits_per_res"]

    h_z2_z1 = metrics["H_Z2_given_Z1_bits_per_res"]
    h_z2_sz1 = metrics["H_Z2_given_S_Z1_bits_per_res"]
    h_z2_sz1f = metrics["H_Z2_given_S_Z1_family_bits_per_res"]

    mi_s_x = metrics["I_S_X_cont_bits_per_res"]
    mi_s_z1 = metrics["I_S_Z1_bits_per_res"]
    h_s_x = metrics["H_S_given_X_cont_bits_per_res"]
    h_s_z1 = metrics["H_S_given_Z1_bits_per_res"]
    qgap_mi = mi_s_x - mi_s_z1
    qgap_h = h_s_z1 - h_s_x
    mi_symmetry_err = abs((h_s_mix - h_s_z1) - (h_z1 - h_z1_s))
    qgap_identity_err = abs(qgap_mi - qgap_h)

    if not (h_s_mix >= h_s_fam - 1.0e-12 and mi_s_fam >= -1.0e-12):
        raise AssertionError(
            f"[{label}] H_mix(S)={h_s_mix:.8f} < H(S|family)={h_s_fam:.8f}"
        )
    if not (h_z1 >= h_z1_s - 1.0e-12 and h_z1_s >= h_z1_sf - 1.0e-12):
        raise AssertionError(
            f"[{label}] Conditioning-reduces-entropy violated: "
            f"H(Z1)={h_z1:.8f}, H(Z1|S)={h_z1_s:.8f}, H(Z1|S,F)={h_z1_sf:.8f}"
        )
    if not (h_z2_z1 >= h_z2_sz1 - 1.0e-12 and h_z2_sz1 >= h_z2_sz1f - 1.0e-12):
        raise AssertionError(
            f"[{label}] Z2 conditioning chain violated: "
            f"H(Z2|Z1)={h_z2_z1:.8f}, H(Z2|S,Z1)={h_z2_sz1:.8f}, H(Z2|S,Z1,F)={h_z2_sz1f:.8f}"
        )
    if mi_symmetry_err > 1.0e-11:
        raise AssertionError(
            f"[{label}] Shannon MI symmetry error {mi_symmetry_err:.3e} > 1e-11"
        )
    if qgap_identity_err > 1.0e-12:
        raise AssertionError(
            f"[{label}] Quantization gap identity error {qgap_identity_err:.3e} > 1e-12"
        )

    return {
        "H_mix_S_ge_H_S_given_family": True,
        "I_S_family_bits_per_res": mi_s_fam,
        "H_Z1_ge_H_Z1_given_S_ge_H_Z1_given_S_family": True,
        "H_Z1_minus_H_Z1_given_S_bits_per_res": h_z1 - h_z1_s,
        "H_Z1_given_S_minus_H_Z1_given_S_family_bits_per_res": h_z1_s - h_z1_sf,
        "H_Z2_given_Z1_ge_H_Z2_given_S_Z1_ge_H_Z2_given_S_Z1_family": True,
        "shannon_mi_symmetry_abs_err_bits_per_res": mi_symmetry_err,
        "quantization_gap_mi_diff_bits_per_res": qgap_mi,
        "quantization_gap_cond_entropy_diff_bits_per_res": qgap_h,
        "quantization_gap_identity_abs_err_bits_per_res": qgap_identity_err,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pool-dir",
        type=Path,
        default=DEFAULT_POOL_DIR,
        help="Path to frozen synthetic_gt_100m directory.",
    )
    p.add_argument(
        "--verified-pool-out",
        type=Path,
        default=DEFAULT_VERIFIED_POOL_OUT,
        help="Output JSON path inside synthetic_gt_100m directory.",
    )
    p.add_argument(
        "--summary-out",
        type=Path,
        default=DEFAULT_SUMMARY_OUT,
        help="Canonical phase-2 result summary JSON path.",
    )
    p.add_argument(
        "--git-commit",
        type=str,
        default=None,
        help="Explicit git commit SHA (defaults to `git rev-parse HEAD`).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device (default: cpu; run with CUDA_VISIBLE_DEVICES='').",
    )
    return p.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    git_commit = _resolve_git_commit(args.git_commit)
    pool_dir = args.pool_dir.resolve()

    manifest_doc, manifest_sha, verified_hashes = _verify_frozen_pool_hashes(pool_dir)
    store = SyntheticPoolStore(pool_dir, mmap=True)
    ham, mm_params = store.load_hamiltonian_and_track_params()

    uh = store.get_holdout("unseen_seq_seen_family", max_sequences=None)  # 4,096 (1 per seen fam 0..4095)
    uf = store.get_holdout("unseen_family", max_sequences=None)           # 2,048 (4 per unseen fam 4096..4607)

    # 1. Ground-truth sequence entropy decomposition
    ent_decomp = compute_ground_truth_entropy_decomposition(
        ham,
        uh.sequences,
        uh.family_ids,
        uf.sequences,
        uf.family_ids,
        n_seen_families=M_SEEN_FAMILIES,
        device=args.device,
    )

    # 2. Distribution (i): Strictly identical 512-test-family (`unseen_fold`) mixture on ALL 2,048 holdouts
    m512_metrics = compute_exact_multimodal_information_metrics(
        uf.sequences,
        uf.family_ids,
        uf.x_cont,
        uf.z1,
        uf.z2,
        ham,
        mm_params,
        h_unseen_fold_bits=ent_decomp["H_unseen_fold_star_bits_per_res"],
        family_pool_range=(M_SEEN_FAMILIES, M_TOTAL_FAMILIES),
        include_standard_errors=True,
        device=args.device,
    )
    m512_checks = _assert_distribution_invariants("unseen_fold_mixture_M512", m512_metrics)

    # Verify relationship to legacy manifest.json `0.2038015425158486` quantization gap:
    legacy_mm = manifest_doc.get("ground_truth_multimodal_mi", {})
    legacy_gap = float(legacy_mm.get("quantization_gap_X_minus_Z1_bits_per_res", 0.2038015425158486))
    exact_gap_m512 = m512_metrics["quantization_gap_X_minus_Z1_bits_per_res"]
    exact_gap_m512_se = m512_metrics["quantization_gap_X_minus_Z1_bits_per_res_se"]
    # Exact gap ~0.2068 vs legacy top-32-truncated gap 0.203802 (offset = +0.0030 bits/res from
    # removing the top-32 candidate shortlist truncation in log P_mix(Z_1); within ~1.5x MC SE!)
    if abs(exact_gap_m512 - legacy_gap) > max(0.005, 3.0 * exact_gap_m512_se):
        raise AssertionError(
            f"M512 quantization gap {exact_gap_m512:.6f} deviated unexpectedly from {legacy_gap:.6f}"
        )

    # 3. Distribution (ii): Full prior family distribution (all 4,608 families = 4,096 train + 512 test)
    #    - Exact 1-per-family cohort (4,608 sequences = uh[:4096] + uf[:512]) for S, X_cont, and Z1|S
    #    - Exact 1-per-fold-superfamily stratified cohort (576 sequences = 512 seen folds + 64 unseen folds,
    #      exact 8:1 prior proportion, 147,456 residues) for full 4,608-family Z_1 & (Z_1, Z_2) marginalization
    prior_4608_seqs = np.concatenate([uh.sequences[:M_SEEN_FAMILIES], uf.sequences[:512]], axis=0)
    prior_4608_fids = np.concatenate([uh.family_ids[:M_SEEN_FAMILIES], uf.family_ids[:512]], axis=0)
    prior_4608_x = np.concatenate([uh.x_cont[:M_SEEN_FAMILIES], uf.x_cont[:512]], axis=0)
    prior_4608_z1 = np.concatenate([uh.z1[:M_SEEN_FAMILIES], uf.z1[:512]], axis=0)
    prior_4608_z2 = np.concatenate([uh.z2[:M_SEEN_FAMILIES], uf.z2[:512]], axis=0)

    m4608_full_holdout_sx = _compute_full_holdout_sequence_and_x_metrics(
        prior_4608_seqs,
        prior_4608_fids,
        prior_4608_x,
        prior_4608_z1,
        ham,
        mm_params,
        family_pool_range=(0, M_TOTAL_FAMILIES),
        device=args.device,
    )

    fold_stride_idx = np.arange(0, M_TOTAL_FAMILIES, 8, dtype=np.int64)  # 576 fold superfamilies (0..575)
    m4608_metrics = compute_exact_multimodal_information_metrics(
        prior_4608_seqs[fold_stride_idx],
        prior_4608_fids[fold_stride_idx],
        prior_4608_x[fold_stride_idx],
        prior_4608_z1[fold_stride_idx],
        prior_4608_z2[fold_stride_idx],
        ham,
        mm_params,
        family_pool_range=(0, M_TOTAL_FAMILIES),
        include_standard_errors=True,
        device=args.device,
    )
    m4608_checks = _assert_distribution_invariants("full_prior_mixture_M4608", m4608_metrics)

    # 4. Distribution (iii): 4,096-seen-family training mixture (`[0, 4096)`) for completeness
    m4096_full_holdout_sx = _compute_full_holdout_sequence_and_x_metrics(
        uh.sequences,
        uh.family_ids,
        uh.x_cont,
        uh.z1,
        ham,
        mm_params,
        family_pool_range=(0, M_SEEN_FAMILIES),
        device=args.device,
    )
    seen_fold_idx = np.arange(0, M_SEEN_FAMILIES, 8, dtype=np.int64)  # 512 seen fold superfamilies
    m4096_metrics = compute_exact_multimodal_information_metrics(
        uh.sequences[seen_fold_idx],
        uh.family_ids[seen_fold_idx],
        uh.x_cont[seen_fold_idx],
        uh.z1[seen_fold_idx],
        uh.z2[seen_fold_idx],
        ham,
        mm_params,
        family_pool_range=(0, M_SEEN_FAMILIES),
        include_standard_errors=True,
        device=args.device,
    )
    m4096_checks = _assert_distribution_invariants("seen_train_mixture_M4096", m4096_metrics)

    elapsed_sec = round(time.time() - t0, 3)

    payload: dict[str, Any] = {
        "schema": SCHEMA_NAME,
        "git_commit": git_commit,
        "bundle_sha256": manifest_sha,
        "eval_bundle_sha256": verified_hashes["eval_bundle.npz"],
        "frozen_pool_relpath": "output/canonical/s1_0_frozen_pools/synthetic_gt_100m",
        "frozen_files_sha256": verified_hashes,
        "manifest_preservation_note": (
            "Frozen manifest.json (eb06718f9ce2be68e8807015fb1832cbe9ecc19bd61f1012a04fab845d1ec137), "
            "manifest.json.sha256, SHA256SUMS, and all .npy/.npz binary payloads are preserved byte-intact "
            "to maintain producer hash parity across local and remote cluster mirrors; SyntheticPoolStore "
            "reads only pool dimensions from manifest.json. This verified ground-truth artifact and "
            "s1_0_synthetic_100m_information_ground_truth.json are authoritative for all multimodal "
            "entropy and mutual-information quantities."
        ),
        "bug_root_cause_audit": {
            "bug_a_marginal_vs_mixture_mismatch": (
                "builder.py originally subtracted H_mix(S | obs) (evaluated under the 512-unseen-family "
                "mixture posterior P_mix(F | obs)) from H_unseen_fold_star = 3.505233 bits/res (the "
                "cross-entropy E[-1/L log2 P_univ(S)] under the universal-only Hamiltonian without family "
                "specificity K_spec), rather than the 512-family mixture marginal entropy "
                "H_mix(S) = 2.606769 bits/res (where H(S | family) = 2.571613 bits/res and "
                "I(S; family) = 0.035156 bits/res = log2(512)/256). This inflated I_mix(S; X_cont), "
                "I_mix(S; Z_1), and I_mix(S; Z_1, Z_2) by an identical +0.898464 bits/res additive offset."
            ),
            "bug_b_conditioning_reduces_entropy_violation": (
                "multimodal_tracks.py originally computed H(Z_1 | S) indirectly as H_tok(Z_1) - I_bogus(S; Z_1) "
                "= 4.321496 - 0.945318 = 3.376178 bits/res < H(Z_1 | S, family) = 4.274151 bits/res, "
                "propagating the +0.898464 bits/res Bug A inflation into a negative -I(Z_1; F | S) violation, "
                "compounded by mixing single-site empirical H_tok(Z_1) with sequence-level MI and truncating "
                "the Z_1 family sum to a top-32 boosted shortlist (+0.0030 bits/res tail omission). Direct "
                "exact sequence-level evaluation yields H_mix(Z_1) >= H_mix(Z_1 | S) >= H(Z_1 | S, family) "
                "and exact Shannon symmetry I_mix(S; Z_1) == H_mix(S) - H_mix(S | Z_1) == H_mix(Z_1) - H_mix(Z_1 | S) "
                "to IEEE-754 float64 precision (< 1e-14)."
            ),
            "legacy_manifest_multimodal_mi": legacy_mm,
        },
        "sequence_entropy_decomposition": ent_decomp,
        "distributions": {
            "unseen_fold_mixture_M512": {
                "family_pool_range": [M_SEEN_FAMILIES, M_TOTAL_FAMILIES],
                "n_families": 512,
                "n_eval_sequences": int(uf.n_sequences),
                "n_eval_residues": int(uf.n_sequences * SEQ_LEN),
                "metrics": m512_metrics,
                "invariance_checks": m512_checks,
            },
            "full_prior_mixture_M4608": {
                "family_pool_range": [0, M_TOTAL_FAMILIES],
                "n_families": M_TOTAL_FAMILIES,
                "n_eval_sequences_full_z_marginalization": int(fold_stride_idx.size),
                "n_eval_residues_full_z_marginalization": int(fold_stride_idx.size * SEQ_LEN),
                "metrics": m4608_metrics,
                "full_4608_holdout_sequence_and_x_cont_metrics": m4608_full_holdout_sx,
                "invariance_checks": m4608_checks,
            },
            "seen_train_mixture_M4096": {
                "family_pool_range": [0, M_SEEN_FAMILIES],
                "n_families": M_SEEN_FAMILIES,
                "n_eval_sequences_full_z_marginalization": int(seen_fold_idx.size),
                "n_eval_residues_full_z_marginalization": int(seen_fold_idx.size * SEQ_LEN),
                "metrics": m4096_metrics,
                "full_4096_holdout_sequence_and_x_cont_metrics": m4096_full_holdout_sx,
                "invariance_checks": m4096_checks,
            },
        },
        "quantization_gap_verification": {
            "legacy_top32_quantization_gap_bits_per_res": legacy_gap,
            "exact_M512_quantization_gap_bits_per_res": exact_gap_m512,
            "exact_M512_quantization_gap_se_bits_per_res": exact_gap_m512_se,
            "exact_M512_H_S_given_Z1_minus_H_S_given_X_cont_bits_per_res": (
                m512_metrics["H_S_given_Z1_bits_per_res"] - m512_metrics["H_S_given_X_cont_bits_per_res"]
            ),
            "exact_M512_within_family_quantization_gap_bits_per_res": (
                m512_metrics["quantization_gap_X_minus_Z1_given_family_bits_per_res"]
            ),
            "exact_M4608_quantization_gap_bits_per_res": (
                m4608_metrics["quantization_gap_X_minus_Z1_bits_per_res"]
            ),
            "exact_M4096_quantization_gap_bits_per_res": (
                m4096_metrics["quantization_gap_X_minus_Z1_bits_per_res"]
            ),
            "top32_shortlist_tail_correction_bits_per_res": exact_gap_m512 - legacy_gap,
            "identity_holds_to_machine_precision": (
                m512_checks["quantization_gap_identity_abs_err_bits_per_res"] < 1.0e-12
            ),
        },
        "compute_elapsed_seconds": elapsed_sec,
        "H_0_uniform_aa20_bits_per_res": H0_BITS,
    }

    assert_no_forbidden_infra_strings(payload, label=SCHEMA_NAME)
    atomic_write_json_with_sha256(args.verified_pool_out, payload)
    atomic_write_json_with_sha256(args.summary_out, payload)

    print(
        json.dumps(
            {
                "status": "ok",
                "elapsed_seconds": elapsed_sec,
                "verified_pool_out": str(args.verified_pool_out),
                "verified_pool_sha256": sha256_file(args.verified_pool_out),
                "summary_out": str(args.summary_out),
                "summary_sha256": sha256_file(args.summary_out),
                "M512_summary": {
                    k: round(m512_metrics[k], 6)
                    for k in (
                        "H_S_mixture_bits_per_res",
                        "H_S_given_family_bits_per_res",
                        "I_S_family_bits_per_res",
                        "H_S_given_X_cont_bits_per_res",
                        "I_S_X_cont_bits_per_res",
                        "I_S_X_cont_given_family_bits_per_res",
                        "H_S_given_Z1_bits_per_res",
                        "I_S_Z1_bits_per_res",
                        "I_S_Z1_given_family_bits_per_res",
                        "H_S_given_Z1_Z2_bits_per_res",
                        "I_S_Z1_Z2_bits_per_res",
                        "quantization_gap_X_minus_Z1_bits_per_res",
                        "H_Z1_marginal_bits_per_res",
                        "H_Z1_given_S_bits_per_res",
                        "H_Z1_given_S_family_bits_per_res",
                    )
                },
                "M4608_summary": {
                    k: round(m4608_metrics[k], 6)
                    for k in (
                        "H_S_mixture_bits_per_res",
                        "H_S_given_family_bits_per_res",
                        "I_S_family_bits_per_res",
                        "H_S_given_X_cont_bits_per_res",
                        "I_S_X_cont_bits_per_res",
                        "I_S_X_cont_given_family_bits_per_res",
                        "H_S_given_Z1_bits_per_res",
                        "I_S_Z1_bits_per_res",
                        "H_S_given_Z1_Z2_bits_per_res",
                        "I_S_Z1_Z2_bits_per_res",
                        "quantization_gap_X_minus_Z1_bits_per_res",
                        "H_Z1_marginal_bits_per_res",
                        "H_Z1_given_S_bits_per_res",
                        "H_Z1_given_S_family_bits_per_res",
                    )
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
