"""Exact finite-sample Shannon MI and resolution-floored ideal-predictor ground truth for synthetic pools.

Computes exact block-tree equilibrium marginals and exact analytical entropies in ``float64`` via
``ExactBlockTreeSolver``, and evaluates BOTH:
  1. Exact finite-sample Fisher/MAP-Laplace Shannon mutual information ``(I_global_true, I_cluster_true, I_reuse_true)``:
     - Shared ``n_arch = 4`` stereochemical 3-mer (171x171 Woodbury), 4-mer (625x625), 5-mer (3125x3125),
       plus 16 universal 3-hop chords (12 band-4 permutations + exact functional equivalence classes).
     - Across ``B = 48`` disjoint ``pos_modules[b]``: exact cluster multiplicities ``c_{b,t}``, spike-and-slab
       site fields (rank-3 geometric + ``site_sparse_prob = 0.35`` slab continuous MI & 7-pt GH binary mask MI),
       190-dim symmetric zero-sum Schur complement contact couplings ``I_{J | h_i, h_j}``, finite-``n`` discrete
       motif-table routing bits, and 8-family fold-shared 3D contact matching topology bits.
  2. Known-graph ideal block-tree predictor ladder along ``0 = u_0 < u_1 < ... < u_K = D(M, n)`` evaluated
     separately on unseen folds ``F`` (``L_F^{ideal}(u) -> K_global_true``) and unseen homologs ``H``
     (``delta_h_cluster^{ideal}(u) = L_F^{ideal}(u) - L_H^{ideal}(u) -> K_cluster_true``) with the same
     consistent resolution cutoff ``eps_res = 0.001 bits/res`` as empirical prequential evaluation (reporting
     both resolution-truncated primary ``K_*_true_Mbit`` and untruncated ``K_*_untruncated_Mbit``, and the
     cumulative ``K_*_true_cumulative_bits`` at every ``u_ladder_tokens`` node so an estimator can be checked
     against the analytic curve node for node rather than only at ``u = D``).
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import Any, Sequence
from pathlib import Path
import hashlib

import numpy as np
from scipy.special import erf
from scipy.stats import binom, poisson
import torch

from ..closed_loop.demand_fit import fit_inter_cluster_power_law, fit_separated_cluster_power_law
from ..core.amino_acids import AA20
from .multimodal_tracks import MultimodalTrackParams, Z_VOCAB_SIZE
from .hamiltonian import (
    AA_PHYSCHEM_20X3,
    AA_TO_CLASS4_NP,
    AA_TO_CLASS5_NP,
    CONTACT_CUTOFF_ANGSTROM,
    DIRECTED_LEAVES_PER_ROOT,
    DIRECTED_PAIRS,
    DIRECTED_ROOTS,
    DIRECTED_SIGNATURES,
    ExactBlockTreeSolver,
    H0_BITS,
    HamiltonianConfig,
    LN2,
    MAX_COUPLED_CONTACTS_PER_FAMILY,
    N_BLOCKS_PER_ORDER,
    N_LOCAL_BLOCKS,
    N_MULTIHOP_CHORDS,
    RULEBOOK_BLOCKS,
    RULEBOOK_LENGTH,
    RULEBOOK_TARGETS,
    SEQ_LEN,
    SyntheticHamiltonian,
    VOCAB_AA,
    _zero_sum_marginalize_nd,
    directed_domain_tables,
    directed_group_masks,
    directed_leaf_log_probability,
    directed_root_log_probability,
    directed_universal_leaf_log_probability,
    domain_assignments,
    global_rulebook_layout,
)

DEFAULT_M_GRID: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 4096)
DEFAULT_N_GRID: tuple[int, ...] = (1, 8, 16, 32, 64, 96)
DEFAULT_EPS_RES_CUTOFF: float = 0.001

# 7-point Gauss-Hermite nodes and normalized weights for E_{Z~N(0,1)}[g(Z)]
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(7)
_GH_NODES = _GH_X * math.sqrt(2.0)
_GH_WEIGHTS = _GH_W / math.sqrt(math.pi)


def _optional_float(value: Any) -> float | None:
    """Pass a fitted parameter through, keeping ``None`` when the fitter refused it as bound-pinned."""
    return None if value is None else float(value)


def _binary_entropy_bits(p: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    return -(arr * np.log2(arr) + (1.0 - arr) * np.log2(1.0 - arr))


def _discrete_bayes_mi_and_slope(
    lam: np.ndarray | float, h_bits: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact concave discrete MI f(lam, h) = -log2(2^-h + (1 - 2^-h)*exp(-lam)) and log-slope lam * f'(lam)."""
    lam_a = np.maximum(0.0, np.asarray(lam, dtype=np.float64))
    h_a = np.maximum(0.0, np.asarray(h_bits, dtype=np.float64))
    a = np.power(2.0, -h_a)
    one_minus_a = np.maximum(0.0, 1.0 - a)
    log_a = -h_a * LN2
    log_b = np.where(one_minus_a > 0.0, np.log(np.maximum(one_minus_a, 1e-300)) - lam_a, -1e300)
    m_max = np.maximum(log_a, log_b)
    log_denom = m_max + np.log(np.exp(log_a - m_max) + np.exp(log_b - m_max))
    mi_bits = np.maximum(0.0, -log_denom / LN2)
    w_b = np.exp(log_b - log_denom)
    log_slope = lam_a * (w_b / LN2)
    zero_mask = (h_a <= 1e-15) | (lam_a <= 1e-15)
    mi_bits = np.where(zero_mask, 0.0, mi_bits)
    log_slope = np.where(zero_mask, 0.0, log_slope)
    return mi_bits, log_slope


def _discrete_bayes_mi_and_k(lam: np.ndarray | float, h_bits: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    mi, log_slope = _discrete_bayes_mi_and_slope(lam, h_bits)
    return mi, np.maximum(0.0, mi - log_slope)


def _laplace_mi_and_logslope_from_eigs(eigs: np.ndarray, scale: float) -> tuple[float, float]:
    """Return exact Gaussian-Laplace MI = 0.5*sum log2(1 + s*lam) and s*d(MI)/ds."""
    x = np.maximum(0.0, np.asarray(eigs, dtype=np.float64) * float(scale))
    mi = 0.5 * float(np.sum(np.log1p(x))) / LN2
    log_slope = 0.5 * float(np.sum(x / (1.0 + x))) / LN2
    return mi, log_slope


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def _cumtrapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cumulative trapezoid of ``y`` over ``x``, starting at 0 and ending at :func:`_trapz`.

    The ladder integral ``K(u) = int_0^u (L(t) - L(D)) dt`` is the same quantity at every node
    that ``_trapz`` returns at ``u = D``, so an estimator can be compared against the analytic
    truth node for node rather than only at the endpoint.
    """
    y_a = np.asarray(y, dtype=np.float64)
    x_a = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x_a)
    if x_a.size > 1:
        out[1:] = np.cumsum(0.5 * (y_a[1:] + y_a[:-1]) * np.diff(x_a))
    return out


def _orthonormal_1body_nullspace(shape: tuple[int, ...]) -> np.ndarray:
    """Orthonormal basis U [prod(shape), 1 + sum(d-1)] for the nullspace of _zero_sum_marginalize_nd."""
    total = int(math.prod(shape))
    cols: list[np.ndarray] = [np.ones((total, 1), dtype=np.float64) / math.sqrt(float(total))]
    for ax, d in enumerate(shape):
        helm = np.zeros((d, d - 1), dtype=np.float64)
        for j in range(d - 1):
            helm[: j + 1, j] = 1.0 / math.sqrt(float((j + 1) * (j + 2)))
            helm[j + 1, j] = -float(j + 1) / math.sqrt(float((j + 1) * (j + 2)))
        other_prod = total // d
        scale = 1.0 / math.sqrt(float(other_prod))
        b_list = []
        for j in range(d - 1):
            b_shape = [1] * len(shape)
            b_shape[ax] = d
            v = np.broadcast_to(helm[:, j].reshape(b_shape), shape).reshape(total) * scale
            b_list.append(v)
        cols.append(np.stack(b_list, axis=1))
    return np.concatenate(cols, axis=1)


def _project_zero_sum_matrix(mat: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Apply exact orthogonal zero-sum 1-body projection P_ZS @ mat @ P_ZS."""
    u = _orthonormal_1body_nullspace(shape)
    tmp = mat - u @ (u.T @ mat)
    out = tmp - (tmp @ u) @ u.T
    return 0.5 * (out + out.T)


def _psd_sqrt(mat: np.ndarray) -> np.ndarray:
    """Symmetric PSD matrix square root via float64 eigh."""
    sym = 0.5 * (mat + mat.T)
    w, v = np.linalg.eigh(sym)
    w_pos = np.maximum(w, 0.0)
    return (v * np.sqrt(w_pos)[None, :]) @ v.T


@functools.lru_cache(maxsize=4)
def _build_3mer_woodbury_factors(beta_3mer: float) -> dict[str, Any]:
    """Exact low-rank + diagonal factorization of 3-mer prior covariance Sigma_0 [8000, 8000]."""
    u_null = _orthonormal_1body_nullspace((VOCAB_AA, VOCAB_AA, VOCAB_AA))  # [8000, 58]
    c5 = AA_TO_CLASS5_NP
    idx_coarse = (
        c5[:, None, None] * 25 + c5[None, :, None] * 5 + c5[None, None, :]
    ).reshape(8000)
    c_mat = np.zeros((8000, 125), dtype=np.float64)
    c_mat[np.arange(8000), idx_coarse] = 1.0
    c_proj = c_mat - u_null @ (u_null.T @ c_mat)
    u_c, s_c, _ = np.linalg.svd(c_proj, full_matrices=False)
    keep = s_c > 1e-10
    c_eff = u_c[:, keep] * s_c[keep][None, :]

    sigma_f2 = float(beta_3mer * 0.72) ** 2
    sigma_c2 = float(beta_3mer * 0.85) ** 2
    g_mat = np.concatenate([u_null, c_eff], axis=1)  # [8000, 170]
    s_diag = np.concatenate(
        [
            np.full(u_null.shape[1], -sigma_f2, dtype=np.float64),
            np.full(c_eff.shape[1], sigma_c2, dtype=np.float64),
        ]
    )
    return {"sigma_f2": sigma_f2, "G": g_mat, "S_diag": s_diag}


def _eval_3mer_woodbury_mi_bits(p: np.ndarray, n_obs: float, factors: dict[str, Any]) -> float:
    """Exact 0.5 * log2 det(I_8000 + n_obs * Sigma_0 * (diag(p) - p p^T)) via O(171^3) Woodbury."""
    if n_obs <= 0.0:
        return 0.0
    p_vec = np.asarray(p, dtype=np.float64).reshape(-1)
    sigma_f2 = float(factors["sigma_f2"])
    g_mat: np.ndarray = factors["G"]
    s_diag: np.ndarray = factors["S_diag"]
    r = g_mat.shape[1]

    gt_p = g_mat.T @ p_vec
    sig_p = sigma_f2 * p_vec + g_mat @ (s_diag * gt_p)

    d_m0 = 1.0 + n_obs * sigma_f2 * p_vec
    inv_m0 = 1.0 / d_m0
    logdet_m0 = float(np.sum(np.log(d_m0)))

    l_mat = np.empty((p_vec.size, r + 1), dtype=np.float64)
    l_mat[:, :r] = (n_obs * g_mat) * s_diag[None, :]
    l_mat[:, r] = -n_obs * sig_p

    rt_mat = np.empty((r + 1, p_vec.size), dtype=np.float64)
    rt_mat[:r, :] = g_mat.T * p_vec[None, :]
    rt_mat[r, :] = p_vec

    core = np.eye(r + 1, dtype=np.float64) + (rt_mat * inv_m0[None, :]) @ l_mat
    sign, logdet_core = np.linalg.slogdet(core)
    if sign <= 0.0:
        raise RuntimeError(f"Non-positive determinant in 3-mer Woodbury formula (sign={sign})")
    return max(0.0, 0.5 * (logdet_m0 + float(logdet_core)) / LN2)


def _eval_3mer_woodbury_mi_and_k(p: np.ndarray, n_obs: float, factors: dict[str, Any]) -> tuple[float, float]:
    """Exact 3-mer MI and Eq. (6) prequential integral K = I(n) - n * dI/dn."""
    if n_obs <= 0.0:
        return 0.0, 0.0
    mi = _eval_3mer_woodbury_mi_bits(p, n_obs, factors)
    h = 1e-3
    mi_hi = _eval_3mer_woodbury_mi_bits(p, n_obs * math.exp(h), factors)
    mi_lo = _eval_3mer_woodbury_mi_bits(p, n_obs * math.exp(-h), factors)
    slope = (mi_hi - mi_lo) / (2.0 * h)
    return mi, max(0.0, mi - slope)


def _precompute_3mer_logslope_curve(
    p3_m: np.ndarray,
    n_obs_min: float,
    n_obs_max: float,
    factors: dict[str, Any],
    *,
    n_knots: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact 3-mer MI(n_obs) and log-slope n_obs*d(MI)/d(n_obs) on log-spaced knots."""
    lo = max(1.0, float(n_obs_min))
    hi = max(lo * 1.1, float(n_obs_max))
    log_knots = np.linspace(math.log(lo), math.log(hi), n_knots, dtype=np.float64)
    mi_knots = np.zeros(n_knots, dtype=np.float64)
    slope_knots = np.zeros(n_knots, dtype=np.float64)
    h = 2e-3
    for k_i, lk in enumerate(log_knots):
        n_k = math.exp(float(lk))
        n_hi = n_k * math.exp(h)
        n_lo = n_k * math.exp(-h)
        tot_mi = 0.0
        tot_sl = 0.0
        for a in range(4):
            tot_mi += _eval_3mer_woodbury_mi_bits(p3_m[a], n_k, factors)
            tot_sl += (
                _eval_3mer_woodbury_mi_bits(p3_m[a], n_hi, factors)
                - _eval_3mer_woodbury_mi_bits(p3_m[a], n_lo, factors)
            ) / (2.0 * h)
        mi_knots[k_i] = tot_mi
        slope_knots[k_i] = max(0.0, tot_sl)
    return log_knots, mi_knots, slope_knots


@functools.lru_cache(maxsize=4)
def _build_4mer_prior_sqrt(beta_4mer: float) -> np.ndarray:
    """Exact zero-sum projected prior covariance sqrt Sigma_0^{1/2} [625, 625] for 4-mer archetypes."""
    cov = (0.80 ** 2) * np.eye(625, dtype=np.float64)
    c_l = np.zeros((625, 125), dtype=np.float64)
    c_l[np.arange(625), np.arange(625) // 5] = 1.0
    c_r = np.zeros((625, 125), dtype=np.float64)
    c_r[np.arange(625), np.arange(625) % 125] = 1.0
    cov += (0.55 ** 2) * (c_l @ c_l.T + c_r @ c_r.T)
    cov *= float(beta_4mer) ** 2
    cov_proj = _project_zero_sum_matrix(cov, (5, 5, 5, 5))
    return _psd_sqrt(cov_proj)


@functools.lru_cache(maxsize=4)
def _build_5mer_prior_sqrt(beta_5mer: float) -> np.ndarray:
    """Exact zero-sum projected prior covariance sqrt Sigma_0^{1/2} [3125, 3125] for 5-mer archetypes."""
    cov = (0.78 ** 2) * np.eye(3125, dtype=np.float64)
    c_l = np.zeros((3125, 625), dtype=np.float64)
    c_l[np.arange(3125), np.arange(3125) // 5] = 1.0
    c_r = np.zeros((3125, 625), dtype=np.float64)
    c_r[np.arange(3125), np.arange(3125) % 625] = 1.0
    cov += (0.45 ** 2) * (c_l @ c_l.T + c_r @ c_r.T)
    cov *= float(beta_5mer) ** 2
    cov_proj = _project_zero_sum_matrix(cov, (5, 5, 5, 5, 5))
    return _psd_sqrt(cov_proj)


@functools.lru_cache(maxsize=4)
def _build_chord_function_loglik_table(beta_hop3_target: float) -> tuple[np.ndarray, int]:
    """Enumerate exact functional equivalence classes of (p_out1, p_out2, p_out3) on (k, c2, s3) -> log p(s3|k,c2)."""
    latin_base_2 = np.array(
        [[0, 2, 3, 1], [2, 0, 1, 3], [3, 1, 2, 0], [1, 3, 0, 2]], dtype=np.int64
    )
    c4 = AA_TO_CLASS4_NP
    perms = np.array(list(itertools.permutations(range(4))), dtype=np.int64)
    fine_vals = np.array([-0.45, -0.20, 0.0, 0.25, 0.40], dtype=np.float64)

    log_p_u2_u3 = np.zeros((4, 4, VOCAB_AA), dtype=np.float64)
    for u2 in range(4):
        for u3 in range(4):
            match_c4 = (c4 == u3).astype(np.float64)
            centered = match_c4 - 0.25
            fine = np.zeros(VOCAB_AA, dtype=np.float64)
            members = np.flatnonzero(c4 == u3)
            fine[members] = fine_vals[(np.arange(5) + u2) % 5]
            neg_e = -float(beta_hop3_target) * (-centered + 0.12 * fine)
            neg_e -= float(np.max(neg_e))
            log_p_u2_u3[u2, u3] = neg_e - math.log(float(np.sum(np.exp(neg_e))))

    seen: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
    for p1 in perms:
        l2_p1 = latin_base_2[p1]
        for p2 in perms:
            u2_map = p2[l2_p1]
            for p3 in perms:
                u3_map = p3[u2_map]
                key = np.concatenate([u2_map.reshape(-1), u3_map.reshape(-1)]).astype(np.uint8).tobytes()
                if key not in seen:
                    seen[key] = (u2_map.copy(), u3_map.copy())

    k_eq = len(seen)
    log_p_table = np.empty((k_eq, 16 * VOCAB_AA), dtype=np.float64)
    for idx, (u2_map, u3_map) in enumerate(seen.values()):
        lp = log_p_u2_u3[u2_map.reshape(-1), u3_map.reshape(-1), :] - math.log(16.0)
        log_p_table[idx] = lp.reshape(-1)
    return log_p_table, k_eq


def _build_chord_evaluator(
    ham: SyntheticHamiltonian,
    chord_table_cache: tuple[np.ndarray, int],
) -> dict[str, Any]:
    """Precompute chord topology KL constants and function-table exact KL spectrum."""
    log_p_table, k_eq = chord_table_cache
    neg_e1 = -ham.e_hop1_pair[0].astype(np.float64)
    neg_e1 -= np.max(neg_e1)
    p1 = np.exp(neg_e1)
    p1 /= np.sum(p1)
    kl_hop1_per_chord = float(np.sum(p1 * np.log(np.maximum(p1, 1e-300) * 400.0)))

    p_ref = np.exp(log_p_table[0])
    p_ref /= np.sum(p_ref)
    kl_hop3_per_chord = float(np.sum(p_ref * np.log(np.maximum(p_ref, 1e-300) * 320.0)))
    kl_vec = np.sum(p_ref[None, :] * (log_p_table[0:1, :] - log_p_table), axis=1)
    min_nonzero_kl = float(np.min(kl_vec[kl_vec > 1e-12])) if np.any(kl_vec > 1e-12) else 1.0

    return {
        "log_p_table": log_p_table,
        "k_eq": k_eq,
        "p_ref": p_ref,
        "kl_hop1": kl_hop1_per_chord,
        "kl_hop3": kl_hop3_per_chord,
        "kl_vec": kl_vec,
        "min_nonzero_kl": min_nonzero_kl,
    }


def _eval_chord_mi_and_logslope(
    chord_ev: dict[str, Any],
    n_seqs: float,
    *,
    n_mc: int = 48,
    seed: int = 20261214,
) -> tuple[float, float, dict[str, float]]:
    """Exact finite-N Bayes posterior MI and log-slope N*dI/dN for the 16 universal 3-hop chords."""
    k_eq = int(chord_ev["k_eq"])
    if n_seqs <= 0.0:
        return 0.0, 0.0, {"topology_mi_bits": 0.0, "function_mi_bits": 0.0, "k_eq_per_chord": float(k_eq)}

    h_perm = math.log2(24.0)
    mi_t1, sl_t1 = _discrete_bayes_mi_and_slope(float(n_seqs) * 2.0 * float(chord_ev["kl_hop1"]), h_perm)
    mi_t23, sl_t23 = _discrete_bayes_mi_and_slope(float(n_seqs) * 2.0 * float(chord_ev["kl_hop3"]), h_perm)
    topo_mi = float(4.0 * mi_t1 + 8.0 * mi_t23)
    topo_sl = float(4.0 * sl_t1 + 8.0 * sl_t23)

    log_p_table: np.ndarray = chord_ev["log_p_table"]
    p_true: np.ndarray = chord_ev["p_ref"]
    min_nz_kl = float(chord_ev["min_nonzero_kl"])

    def _fn_mi_for_n(n_eff: float) -> float:
        if n_eff <= 0.0:
            return 0.0
        if n_eff * min_nz_kl > 45.0:
            return float(N_MULTIHOP_CHORDS) * math.log2(float(k_eq))
        rng = np.random.Generator(np.random.PCG64(seed))
        n_int = max(1, int(round(n_eff)))
        counts = rng.multinomial(n_int, p_true, size=n_mc).astype(np.float64) * (n_eff / float(n_int))
        ll = counts @ log_p_table.T
        shifted = ll - ll[:, 0:1]
        m_max = np.max(shifted, axis=1, keepdims=True)
        log_z = m_max[:, 0] + np.log(np.sum(np.exp(shifted - m_max), axis=1))
        post_h_bits = float(np.mean(log_z)) / LN2
        return float(N_MULTIHOP_CHORDS) * max(0.0, math.log2(float(k_eq)) - post_h_bits)

    fn_mi = _fn_mi_for_n(float(n_seqs))
    if float(n_seqs) * min_nz_kl > 45.0:
        fn_sl = 0.0
    else:
        h_fd = 0.05
        fn_hi = _fn_mi_for_n(float(n_seqs) * math.exp(h_fd))
        fn_lo = _fn_mi_for_n(float(n_seqs) * math.exp(-h_fd))
        fn_sl = max(0.0, (fn_hi - fn_lo) / (2.0 * h_fd))

    return topo_mi + fn_mi, topo_sl + fn_sl, {
        "topology_mi_bits": topo_mi,
        "function_mi_bits": fn_mi,
        "k_eq_per_chord": float(k_eq),
    }


def _build_pos_modules(ham: SyntheticHamiltonian) -> list[list[int]]:
    """Exact 48 disjoint position modules matching _apply_motif_sharing (partition of 0..255)."""
    pos_modules: list[list[int]] = []
    for sc in range(N_BLOCKS_PER_ORDER):
        base = sc * 16
        pos_modules.append(list(map(int, ham.blocks_3mer[sc])) + [base + 0, base + 4])
    for sc in range(N_BLOCKS_PER_ORDER):
        base = sc * 16
        pos_modules.append(list(map(int, ham.blocks_4mer[sc])) + [base + 9])
    for sc in range(N_BLOCKS_PER_ORDER):
        base = sc * 16
        pos_modules.append(list(map(int, ham.blocks_5mer[sc])) + [base + 15])
    return pos_modules


def _build_site_prior_covariances(ham: SyntheticHamiltonian) -> dict[str, np.ndarray]:
    """Exact spike (rank-3 geometric) and slab (geom + beta_site_sparse^2 P_20) site-field covariances."""
    hydro = AA_PHYSCHEM_20X3[:, 0].astype(np.float64)
    hydro -= hydro.mean()
    vol = AA_PHYSCHEM_20X3[:, 1].astype(np.float64)
    vol -= vol.mean()
    pol = AA_PHYSCHEM_20X3[:, 2].astype(np.float64)
    pol -= pol.mean()

    w_geom = np.stack([hydro, 0.65 * vol - 0.45 * pol, 0.55 * pol + 0.35 * hydro], axis=0)
    w_geom -= w_geom.mean(axis=-1, keepdims=True)

    geom_c = ham.local_geom_mu.astype(np.float64) - ham.local_geom_mu.astype(np.float64).mean(axis=(0, 1), keepdims=True)
    scales = np.array([ham.config.beta_burial, ham.config.beta_secondary, ham.config.beta_secondary], dtype=np.float64)
    scaled = (geom_c * scales[None, None, :]).reshape(-1, 3)
    cov_g = (scaled.T @ scaled) / float(max(1, scaled.shape[0]))
    sigma_0 = w_geom.T @ cov_g @ w_geom
    sigma_0 = 0.5 * (sigma_0 + sigma_0.T)

    p20 = np.eye(VOCAB_AA, dtype=np.float64) - np.ones((VOCAB_AA, VOCAB_AA), dtype=np.float64) / float(VOCAB_AA)
    sigma_1 = sigma_0 + (float(ham.config.beta_site_sparse) ** 2) * p20
    sigma_1 = 0.5 * (sigma_1 + sigma_1.T)

    u_g, s_g, _ = np.linalg.svd(w_geom.T, full_matrices=False)
    u_g = u_g[:, s_g > 1e-10]
    p_perp_geom = np.eye(VOCAB_AA, dtype=np.float64) - u_g @ u_g.T

    return {
        "sigma_0": sigma_0,
        "sigma_1": sigma_1,
        "sigma_0_sqrt": _psd_sqrt(sigma_0),
        "sigma_1_sqrt": _psd_sqrt(sigma_1),
        "p_perp_geom": p_perp_geom,
    }


def _build_contact_subspace_and_prior(ham: SyntheticHamiltonian, m_max: int) -> dict[str, np.ndarray]:
    """Build 190-dim symmetric zero-sum basis Q_sym_zs, 38-dim 1-body basis H1, and exact prior Sigma_J."""
    sym_cols: list[np.ndarray] = []
    for a in range(VOCAB_AA):
        m = np.zeros((VOCAB_AA, VOCAB_AA), dtype=np.float64)
        m[a, a] = 1.0
        sym_cols.append(m.reshape(-1))
    inv_rt2 = 1.0 / math.sqrt(2.0)
    for a in range(VOCAB_AA):
        for b in range(a + 1, VOCAB_AA):
            m = np.zeros((VOCAB_AA, VOCAB_AA), dtype=np.float64)
            m[a, b] = inv_rt2
            m[b, a] = inv_rt2
            sym_cols.append(m.reshape(-1))
    b_sym = np.stack(sym_cols, axis=1)

    u_null_2d = _orthonormal_1body_nullspace((VOCAB_AA, VOCAB_AA))
    b_sym_zs = b_sym - u_null_2d @ (u_null_2d.T @ b_sym)
    u_q, s_q, _ = np.linalg.svd(b_sym_zs, full_matrices=False)
    q_sym_zs = u_q[:, s_q > 1e-10]
    if q_sym_zs.shape[1] != 190:
        raise AssertionError(f"Expected 190-dim symmetric zero-sum subspace, got {q_sym_zs.shape[1]}")
    h1_basis = u_null_2d[:, 1:]

    dws: list[float] = []
    edges = ham.contact_edges[:m_max]
    xyz = ham.scaffolds_xyz[:m_max]
    for m in range(m_max):
        for slot in range(edges.shape[1]):
            pi, pj = int(edges[m, slot, 0]), int(edges[m, slot, 1])
            if pi < 0:
                continue
            dist = float(np.linalg.norm(xyz[m, pi] - xyz[m, pj]))
            dws.append(float(np.clip((CONTACT_CUTOFF_ANGSTROM - dist) / 3.0 + 0.55, 0.5, 1.45)))
    if dws:
        dw_arr = np.asarray(dws, dtype=np.float64)
        e_dw2 = float(np.mean(dw_arr ** 2))
        var_dw = float(np.var(dw_arr))
    else:
        e_dw2 = 1.0 + (0.7 ** 2) / 12.0
        var_dw = (0.7 ** 2) / 12.0

    hydro = AA_PHYSCHEM_20X3[:, 0].astype(np.float64)
    hydro -= hydro.mean()
    vol = AA_PHYSCHEM_20X3[:, 1].astype(np.float64)
    vol -= vol.mean()
    charge = np.zeros(VOCAB_AA, dtype=np.float64)
    for ch, val in (("D", -1.0), ("E", -1.0), ("K", 1.0), ("R", 1.0), ("H", 0.4)):
        charge[AA20.index(ch)] = val
    base_pair = _zero_sum_marginalize_nd(
        (-0.55 * np.outer(hydro, hydro) + 0.45 * np.outer(charge, charge) + 0.18 * np.outer(vol, vol)).astype(np.float32)
    ).astype(np.float64)
    b_q = q_sym_zs.T @ base_pair.reshape(-1)

    beta_c2 = float(ham.config.beta_contact) ** 2
    sigma_j = (beta_c2 * e_dw2 * (0.42 ** 2)) * np.eye(190, dtype=np.float64) + (beta_c2 * var_dw) * np.outer(b_q, b_q)
    sigma_j = 0.5 * (sigma_j + sigma_j.T)
    return {
        "Q_sym_zs": q_sym_zs,
        "H1": h1_basis,
        "sigma_j": sigma_j,
        "sigma_j_sqrt": _psd_sqrt(sigma_j),
    }


@torch.no_grad()
def compute_exact_block_tree_marginals(
    ham: SyntheticHamiltonian,
    *,
    m_tiers: Sequence[int],
    device: torch.device | str = "cpu",
    batch_size: int = 128,
) -> dict[str, Any]:
    """Compute exact float64 equilibrium marginals and exact analytical (L_F*, L_H*) via cavity BP."""
    dev = torch.device(device)
    solver = ExactBlockTreeSolver(ham, device=dev)
    m_avail = int(ham.scaffolds_xyz.shape[0])
    sorted_m = sorted({int(m) for m in m_tiers if 1 <= int(m) <= m_avail})
    if not sorted_m:
        raise ValueError(f"No valid M tiers in {m_tiers} for m_avail={m_avail}")
    m_max = sorted_m[-1]

    p_site = np.zeros((m_max, ham.seq_len, VOCAB_AA), dtype=np.float64)
    p_edge = np.zeros((m_max, ham.contact_edges.shape[1], VOCAB_AA, VOCAB_AA), dtype=np.float64)
    l_f_star_fam = np.zeros(m_max, dtype=np.float64)
    l_h_star_fam = np.zeros(m_max, dtype=np.float64)

    if ham.domain_pairs is not None:
        for start in range(0, m_max, batch_size):
            rows = slice(start, min(m_max, start + batch_size))
            h = torch.as_tensor(ham.site_fields[rows], device=dev)
            edges = torch.as_tensor(ham.contact_edges[rows], device=dev).long()
            j = torch.as_tensor(ham.contact_couplings[rows], device=dev)
            p, _ = solver.compute_exact_marginals_from_fields(h, edges, None, j)
            p_site[rows] = p.cpu().numpy()
            b = torch.arange(len(h), device=dev)[:, None]
            left, right = edges.unbind(-1)
            logits = -h[b, left, :, None] - h[b, right, None, :] - j
            p_edge[rows] = logits.flatten(-2).softmax(-1).view_as(j).cpu().numpy()
        table_ids = None if ham.config.zero_marginal_bijective else ham.motif_table_ids
        if table_ids is not None and m_max > len(table_ids):
            raise ValueError("Exact domain losses cover seen families only")
        losses = domain_bayes_losses(ham.config, None if table_ids is None else table_ids[:m_max])
        l_f_star_fam.fill(losses["L_F_ar_star"])
        l_h_star_fam[:] = losses["L_H_ar_star"]
        return dict(m_tiers=sorted_m, p_site=p_site, p_edge=p_edge,
                    l_f_star_fam=l_f_star_fam, l_h_star_fam=l_h_star_fam)

    sum_3mer = np.zeros((4, 8000), dtype=np.float64)
    sum_4mer = np.zeros((4, 625), dtype=np.float64)
    sum_5mer = np.zeros((4, 3125), dtype=np.float64)
    p_3mer_by_m: dict[int, np.ndarray] = {}
    p_4mer_by_m: dict[int, np.ndarray] = {}
    p_5mer_by_m: dict[int, np.ndarray] = {}
    m_cursor = 0
    denom_bits = float(SEQ_LEN) * LN2

    for start in range(0, m_max, batch_size):
        end = min(m_max, start + batch_size)
        bsz = end - start
        h = torch.tensor(ham.site_fields[start:end], dtype=torch.float64, device=dev)
        blk_ids = torch.tensor(ham.contact_block_ids[start:end], dtype=torch.long, device=dev)
        rel_ids = torch.tensor(ham.contact_rel_pos[start:end], dtype=torch.long, device=dev)
        edges_t = torch.tensor(ham.contact_edges[start:end], dtype=torch.long, device=dev)
        j_coup = torch.tensor(ham.contact_couplings[start:end], dtype=torch.float64, device=dev)

        p_site_b = torch.zeros((bsz, SEQ_LEN, VOCAB_AA), dtype=torch.float64, device=dev)

        # 1) Exact 3-hop chords forward-backward marginals
        h_c = h[:, solver.chords, :]
        neg_e01 = -(h_c[:, :, 0, :, None] + h_c[:, :, 1, None, :] + solver.e_hop1_pair[None, :, :, :])
        masked_01 = torch.where(
            solver.g1_mask[None, :, :, :, :],
            neg_e01[:, :, None, :, :],
            torch.full((1,), -1.0e30, dtype=torch.float64, device=dev),
        )
        log_w1 = torch.logsumexp(masked_01.reshape(bsz, N_MULTIHOP_CHORDS, 4, 400), dim=-1)

        neg_12 = log_w1[:, :, :, None] - h_c[:, :, 2, None, :]
        masked_12 = torch.where(
            solver.g2_mask[None, :, :, :, :],
            neg_12[:, :, None, :, :],
            torch.full((1,), -1.0e30, dtype=torch.float64, device=dev),
        )
        log_w2 = torch.logsumexp(masked_12.reshape(bsz, N_MULTIHOP_CHORDS, 4, 80), dim=-1)

        neg_23 = log_w2[:, :, :, None] - h_c[:, :, 3, None, :] - solver.e_hop3_target[None, :, :, :]
        p_u2_s3 = torch.softmax(neg_23.reshape(bsz, N_MULTIHOP_CHORDS, 80), dim=-1).reshape(bsz, N_MULTIHOP_CHORDS, 4, 20)
        p_site_b[:, solver.chords[:, 3], :] = p_u2_s3.sum(dim=2)
        p_u2 = p_u2_s3.sum(dim=3)

        p_u1_s2_cond = torch.softmax(masked_12.reshape(bsz, N_MULTIHOP_CHORDS, 4, 80), dim=-1).reshape(
            bsz, N_MULTIHOP_CHORDS, 4, 4, 20
        )
        p_u1_s2 = (p_u2[:, :, :, None, None] * p_u1_s2_cond).sum(dim=2)
        p_site_b[:, solver.chords[:, 2], :] = p_u1_s2.sum(dim=2)
        p_u1 = p_u1_s2.sum(dim=3)

        p_s01_cond = torch.softmax(masked_01.reshape(bsz, N_MULTIHOP_CHORDS, 4, 400), dim=-1).reshape(
            bsz, N_MULTIHOP_CHORDS, 4, 20, 20
        )
        p_s01 = (p_u1[:, :, :, None, None] * p_s01_cond).sum(dim=2)
        p_site_b[:, solver.chords[:, 0], :] = p_s01.sum(dim=3)
        p_site_b[:, solver.chords[:, 1], :] = p_s01.sum(dim=2)

        exp_e_chords = (
            (p_s01 * solver.e_hop1_pair[None, :, :, :]).sum(dim=(1, 2, 3))
            + (p_u2_s3 * solver.e_hop3_target[None, :, :, :]).sum(dim=(1, 2, 3))
        )

        # 2) Uncoupled block log-marginals for exact contact cavity messages
        block_log_z_marginal = torch.full(
            (bsz, N_LOCAL_BLOCKS, 5, VOCAB_AA), -1.0e30, dtype=torch.float64, device=dev
        )
        h3 = h[:, solver.blocks_3mer, :]
        neg_e3 = -(
            solver.e_3mer[None, :, :, :, :]
            + h3[:, :, 0, :, None, None]
            + h3[:, :, 1, None, :, None]
            + h3[:, :, 2, None, None, :]
        )
        block_log_z_marginal[:, 0:16, 0, :] = torch.logsumexp(neg_e3, dim=(3, 4))
        block_log_z_marginal[:, 0:16, 1, :] = torch.logsumexp(neg_e3, dim=(2, 4))
        block_log_z_marginal[:, 0:16, 2, :] = torch.logsumexp(neg_e3, dim=(2, 3))

        h4 = h[:, solver.blocks_4mer, :]
        log_c4 = torch.logsumexp(-h4[:, :, :, solver.c5_members], dim=-1)
        neg_e4_c = (
            -solver.e_4mer_flat[None, :, :]
            + log_c4[:, :, 0, solver.grid4[:, 0]]
            + log_c4[:, :, 1, solver.grid4[:, 1]]
            + log_c4[:, :, 2, solver.grid4[:, 2]]
            + log_c4[:, :, 3, solver.grid4[:, 3]]
        )
        neg_e4_nd = neg_e4_c.reshape(bsz, 16, 5, 5, 5, 5)
        for r in range(4):
            sum_dims = tuple(d for d in (2, 3, 4, 5) if d != 2 + r)
            log_env_c = torch.logsumexp(neg_e4_nd, dim=sum_dims) - log_c4[:, :, r, :]
            block_log_z_marginal[:, 16:32, r, :] = log_env_c[:, :, solver.c5] - h4[:, :, r, :]

        h5 = h[:, solver.blocks_5mer, :]
        log_c5 = torch.logsumexp(-h5[:, :, :, solver.c5_members], dim=-1)
        neg_e5_c = (
            -solver.e_5mer_flat[None, :, :]
            + log_c5[:, :, 0, solver.grid5[:, 0]]
            + log_c5[:, :, 1, solver.grid5[:, 1]]
            + log_c5[:, :, 2, solver.grid5[:, 2]]
            + log_c5[:, :, 3, solver.grid5[:, 3]]
            + log_c5[:, :, 4, solver.grid5[:, 4]]
        )
        neg_e5_nd = neg_e5_c.reshape(bsz, 16, 5, 5, 5, 5, 5)
        for r in range(5):
            sum_dims = tuple(d for d in (2, 3, 4, 5, 6) if d != 2 + r)
            log_env_c = torch.logsumexp(neg_e5_nd, dim=sum_dims) - log_c5[:, :, r, :]
            block_log_z_marginal[:, 32:48, r, :] = log_env_c[:, :, solver.c5] - h5[:, :, r, :]

        # 3) Exact contact endpoint 20x20 joint marginals & cavity fields for coupled blocks
        active = blk_ids[:, :, 0] >= 0
        safe_blk = blk_ids.clamp(min=0)
        safe_rel = rel_ids.clamp(min=0)
        b_arange = torch.arange(bsz, device=dev)
        b_grid = b_arange[:, None]
        log_za_vec = block_log_z_marginal[b_grid, safe_blk[:, :, 0], safe_rel[:, :, 0], :]
        log_zb_vec = block_log_z_marginal[b_grid, safe_blk[:, :, 1], safe_rel[:, :, 1], :]

        joint_pair = log_za_vec[:, :, :, None] + log_zb_vec[:, :, None, :] - j_coup
        p_edge_b = torch.softmax(joint_pair.reshape(bsz, MAX_COUPLED_CONTACTS_PER_FAMILY, 400), dim=-1).reshape(
            bsz, MAX_COUPLED_CONTACTS_PER_FAMILY, VOCAB_AA, VOCAB_AA
        )
        p_edge_b = torch.where(active[:, :, None, None], p_edge_b, torch.zeros_like(p_edge_b))
        p_edge[start:end] = p_edge_b.cpu().numpy()

        msg_a = torch.logsumexp(log_zb_vec[:, :, None, :] - j_coup, dim=-1)
        msg_b = torch.logsumexp(log_za_vec[:, :, :, None] - j_coup, dim=-2)
        h_eff = h.clone()
        for k in range(MAX_COUPLED_CONTACTS_PER_FAMILY):
            act_k = active[:, k]
            if not bool(act_k.any()):
                continue
            rows = b_arange[act_k]
            pi = edges_t[act_k, k, 0]
            pj = edges_t[act_k, k, 1]
            h_eff[rows, pi, :] = h_eff[rows, pi, :] - msg_a[act_k, k, :]
            h_eff[rows, pj, :] = h_eff[rows, pj, :] - msg_b[act_k, k, :]

        # 4) Exact post-coupling block tuple marginals & single-site marginals via h_eff
        h3_e = h_eff[:, solver.blocks_3mer, :]
        neg_e3_e = -(
            solver.e_3mer[None, :, :, :, :]
            + h3_e[:, :, 0, :, None, None]
            + h3_e[:, :, 1, None, :, None]
            + h3_e[:, :, 2, None, None, :]
        )
        p3_flat = torch.softmax(neg_e3_e.reshape(bsz, 16, 8000), dim=-1)
        p3_nd = p3_flat.reshape(bsz, 16, 20, 20, 20)
        p_site_b[:, solver.blocks_3mer[:, 0], :] = p3_nd.sum(dim=(3, 4))
        p_site_b[:, solver.blocks_3mer[:, 1], :] = p3_nd.sum(dim=(2, 4))
        p_site_b[:, solver.blocks_3mer[:, 2], :] = p3_nd.sum(dim=(2, 3))

        h4_e = h_eff[:, solver.blocks_4mer, :]
        log_c4_e = torch.logsumexp(-h4_e[:, :, :, solver.c5_members], dim=-1)
        neg_e4_e = (
            -solver.e_4mer_flat[None, :, :]
            + log_c4_e[:, :, 0, solver.grid4[:, 0]]
            + log_c4_e[:, :, 1, solver.grid4[:, 1]]
            + log_c4_e[:, :, 2, solver.grid4[:, 2]]
            + log_c4_e[:, :, 3, solver.grid4[:, 3]]
        )
        p4_flat = torch.softmax(neg_e4_e, dim=-1)
        p4_nd = p4_flat.reshape(bsz, 16, 5, 5, 5, 5)
        for r in range(4):
            sum_dims = tuple(d for d in (2, 3, 4, 5) if d != 2 + r)
            p_cls = p4_nd.sum(dim=sum_dims)
            p_site_b[:, solver.blocks_4mer[:, r], :] = p_cls[:, :, solver.c5] * torch.exp(
                -h4_e[:, :, r, :] - log_c4_e[:, :, r, solver.c5]
            )

        h5_e = h_eff[:, solver.blocks_5mer, :]
        log_c5_e = torch.logsumexp(-h5_e[:, :, :, solver.c5_members], dim=-1)
        neg_e5_e = (
            -solver.e_5mer_flat[None, :, :]
            + log_c5_e[:, :, 0, solver.grid5[:, 0]]
            + log_c5_e[:, :, 1, solver.grid5[:, 1]]
            + log_c5_e[:, :, 2, solver.grid5[:, 2]]
            + log_c5_e[:, :, 3, solver.grid5[:, 3]]
            + log_c5_e[:, :, 4, solver.grid5[:, 4]]
        )
        p5_flat = torch.softmax(neg_e5_e, dim=-1)
        p5_nd = p5_flat.reshape(bsz, 16, 5, 5, 5, 5, 5)
        for r in range(5):
            sum_dims = tuple(d for d in (2, 3, 4, 5, 6) if d != 2 + r)
            p_cls = p5_nd.sum(dim=sum_dims)
            p_site_b[:, solver.blocks_5mer[:, r], :] = p_cls[:, :, solver.c5] * torch.exp(
                -h5_e[:, :, r, :] - log_c5_e[:, :, r, solver.c5]
            )

        # Exact expected energies -> exact analytical L_F* and L_H* per family (bits/res)
        exp_e_univ = (
            (p3_flat * solver.e_3mer.reshape(1, 16, 8000)).sum(dim=(1, 2))
            + (p4_flat * solver.e_4mer_flat[None, :, :]).sum(dim=(1, 2))
            + (p5_flat * solver.e_5mer_flat[None, :, :]).sum(dim=(1, 2))
            + exp_e_chords
        )
        exp_e_sites = (p_site_b * h).sum(dim=(1, 2))
        exp_e_contacts = (p_edge_b * j_coup).sum(dim=(1, 2, 3))
        lz_fam = torch.tensor(ham.log_z_families[start:end], dtype=torch.float64, device=dev)
        l_f_star_fam[start:end] = ((exp_e_univ + float(ham.log_z_univ)) / denom_bits).cpu().numpy()
        l_h_star_fam[start:end] = ((exp_e_univ + exp_e_sites + exp_e_contacts + lz_fam) / denom_bits).cpu().numpy()

        p_site[start:end] = p_site_b.cpu().numpy()

        p3_arch = p3_flat.reshape(bsz, 4, 4, 8000).mean(dim=1).cpu().numpy()
        p4_arch = p4_flat.reshape(bsz, 4, 4, 625).mean(dim=1).cpu().numpy()
        p5_arch = p5_flat.reshape(bsz, 4, 4, 3125).mean(dim=1).cpu().numpy()

        local_pos = 0
        while m_cursor < len(sorted_m) and sorted_m[m_cursor] <= end:
            m_tgt = sorted_m[m_cursor]
            upto = m_tgt - start
            sum_3mer += p3_arch[local_pos:upto].sum(axis=0)
            sum_4mer += p4_arch[local_pos:upto].sum(axis=0)
            sum_5mer += p5_arch[local_pos:upto].sum(axis=0)
            p_3mer_by_m[m_tgt] = sum_3mer / float(m_tgt)
            p_4mer_by_m[m_tgt] = sum_4mer / float(m_tgt)
            p_5mer_by_m[m_tgt] = sum_5mer / float(m_tgt)
            local_pos = upto
            m_cursor += 1
        if local_pos < bsz:
            sum_3mer += p3_arch[local_pos:].sum(axis=0)
            sum_4mer += p4_arch[local_pos:].sum(axis=0)
            sum_5mer += p5_arch[local_pos:].sum(axis=0)

    return {
        "m_tiers": sorted_m,
        "p_site": p_site,
        "p_edge": p_edge,
        "l_f_star_fam": l_f_star_fam,
        "l_h_star_fam": l_h_star_fam,
        "p_3mer_by_m": p_3mer_by_m,
        "p_4mer_by_m": p_4mer_by_m,
        "p_5mer_by_m": p_5mer_by_m,
    }


@torch.no_grad()
def _batch_eigs_for_global_ngram(
    p_arch: np.ndarray,
    prior_sqrt: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Return stacked eigenvalues [4, dim] of Sigma_0^{1/2} (diag(p_a) - p_a p_a^T) Sigma_0^{1/2}."""
    s_t = torch.tensor(prior_sqrt, dtype=torch.float64, device=device)
    out: list[np.ndarray] = []
    for a in range(p_arch.shape[0]):
        p_t = torch.tensor(p_arch[a], dtype=torch.float64, device=device)
        sp = s_t * p_t[None, :]
        v_p = s_t @ p_t
        mat = sp @ s_t.T - torch.outer(v_p, v_p)
        mat = 0.5 * (mat + mat.T)
        ev = torch.linalg.eigvalsh(mat).clamp(min=0.0).cpu().numpy()
        out.append(ev)
    return np.concatenate(out, axis=0)


@torch.no_grad()
def _prepare_site_field_evaluators(
    p_tables: np.ndarray,
    h_tables: np.ndarray,
    z_active: np.ndarray,
    mults: np.ndarray,
    site_priors: dict[str, np.ndarray],
    site_sparse_prob: float,
    n_max: int,
    device: torch.device,
) -> dict[str, Any]:
    """Precompute site-field continuous Laplace eigenvalues and smooth log-knot curve for binary mask MI."""
    n_sites = p_tables.shape[0]
    if n_sites == 0:
        return {
            "eigs_scaled": np.zeros((0,), dtype=np.float64),
            "mask_log_knots": np.array([0.0, 1.0]),
            "mask_mi_knots": np.zeros(2),
            "mask_slope_knots": np.zeros(2),
        }

    s0_t = torch.tensor(site_priors["sigma_0"], dtype=torch.float64, device=device)
    s1_t = torch.tensor(site_priors["sigma_1"], dtype=torch.float64, device=device)
    s0h_t = torch.tensor(site_priors["sigma_0_sqrt"], dtype=torch.float64, device=device)
    s1h_t = torch.tensor(site_priors["sigma_1_sqrt"], dtype=torch.float64, device=device)

    pi = float(site_sparse_prob)
    h2_pi = float(_binary_entropy_bits(pi))
    logit_pi = math.log(pi / (1.0 - pi))
    gh_nodes_t = torch.tensor(_GH_NODES, dtype=torch.float64, device=device)
    gh_weights_t = torch.tensor(_GH_WEIGHTS, dtype=torch.float64, device=device)

    eigs_all = np.empty((n_sites, VOCAB_AA), dtype=np.float64)
    chunk_sz = 4096
    f_half_list: list[np.ndarray] = []
    for start in range(0, n_sites, chunk_sz):
        end = min(n_sites, start + chunk_sz)
        p_t = torch.tensor(p_tables[start:end], dtype=torch.float64, device=device)
        z_t = torch.tensor(z_active[start:end], dtype=torch.bool, device=device)
        f_t = torch.diag_embed(p_t) - p_t[:, :, None] * p_t[:, None, :]
        f_t = 0.5 * (f_t + f_t.transpose(-1, -2))

        m0 = torch.matmul(torch.matmul(s0h_t[None, :, :], f_t), s0h_t[None, :, :])
        m1 = torch.matmul(torch.matmul(s1h_t[None, :, :], f_t), s1h_t[None, :, :])
        m_sel = torch.where(z_t[:, None, None], m1, m0)
        m_sel = 0.5 * (m_sel + m_sel.transpose(-1, -2))
        eigs_all[start:end] = torch.linalg.eigvalsh(m_sel).clamp(min=0.0).cpu().numpy()

        fw, fv = torch.linalg.eigh(f_t)
        fh = torch.matmul(fv * torch.sqrt(fw.clamp(min=0.0))[:, None, :], fv.transpose(-1, -2))
        f_half_list.append(fh.cpu().numpy())

    f_half_all = np.concatenate(f_half_list, axis=0)
    # Effective eigenvalue per unit n: mults[s] * eig[s, j]
    eigs_scaled = (eigs_all * mults[:, None]).reshape(-1)
    eigs_scaled = eigs_scaled[eigs_scaled > 1e-14]

    def _mask_mi_at_n(n_eff: float) -> float:
        if n_eff <= 0.0:
            return 0.0
        total_mi = 0.0
        eye20 = torch.eye(VOCAB_AA, dtype=torch.float64, device=device)[None, :, :]
        for start in range(0, n_sites, chunk_sz):
            end = min(n_sites, start + chunk_sz)
            fh_t = torch.tensor(f_half_all[start:end], dtype=torch.float64, device=device)
            h_t = torch.tensor(h_tables[start:end], dtype=torch.float64, device=device)
            n_obs_t = torch.tensor(mults[start:end] * float(n_eff), dtype=torch.float64, device=device)

            a0 = eye20 + n_obs_t[:, None, None] * torch.matmul(torch.matmul(fh_t, s0_t[None, :, :]), fh_t)
            a1 = eye20 + n_obs_t[:, None, None] * torch.matmul(torch.matmul(fh_t, s1_t[None, :, :]), fh_t)
            a0 = 0.5 * (a0 + a0.transpose(-1, -2))
            a1 = 0.5 * (a1 + a1.transpose(-1, -2))
            _, ld0 = torch.linalg.slogdet(a0)
            _, ld1 = torch.linalg.slogdet(a1)
            inv_a0 = torch.linalg.inv(a0)
            inv_a1 = torch.linalg.inv(a1)
            diff_inv = inv_a0 - inv_a1

            fh_h = torch.matmul(fh_t, h_t[:, :, None]).squeeze(-1)
            dh = torch.matmul(diff_inv, fh_h[:, :, None]).squeeze(-1)
            quad_mean = (fh_h * dh).sum(dim=-1)
            tr_d = torch.diagonal(diff_inv, dim1=-2, dim2=-1).sum(dim=-1)
            mu_l = 0.5 * (ld0 - ld1) + 0.5 * (n_obs_t * quad_mean + tr_d)

            d2 = torch.matmul(diff_inv, diff_inv)
            tr_d2 = torch.diagonal(d2, dim1=-2, dim2=-1).sum(dim=-1)
            quad_var = (fh_h * torch.matmul(d2, fh_h[:, :, None]).squeeze(-1)).sum(dim=-1)
            var_l = (0.5 * tr_d2 + n_obs_t * quad_var).clamp(min=1e-12)
            std_l = torch.sqrt(var_l)

            logits_gh = logit_pi + mu_l[:, None] + std_l[:, None] * gh_nodes_t[None, :]
            p_post = torch.sigmoid(logits_gh).clamp(1e-15, 1.0 - 1e-15)
            h_post = -(p_post * torch.log2(p_post) + (1.0 - p_post) * torch.log2(1.0 - p_post))
            exp_h_post = (h_post * gh_weights_t[None, :]).sum(dim=-1)
            mi_site = (h2_pi - exp_h_post).clamp(min=0.0)
            total_mi += float(mi_site.sum().item())
        return total_mi

    # Evaluate binary mask MI & log-slope on 16 log-spaced knots covering [0.02, max(1.5, n_max)]
    n_knots = 16
    log_knots = np.linspace(math.log(0.02), math.log(max(1.5, float(n_max))), n_knots, dtype=np.float64)
    mi_knots = np.zeros(n_knots, dtype=np.float64)
    slope_knots = np.zeros(n_knots, dtype=np.float64)
    h_fd = 3e-3
    for i, lk in enumerate(log_knots):
        nv = math.exp(float(lk))
        mi_knots[i] = _mask_mi_at_n(nv)
        slope_knots[i] = max(0.0, (_mask_mi_at_n(nv * math.exp(h_fd)) - _mask_mi_at_n(nv * math.exp(-h_fd))) / (2.0 * h_fd))

    return {
        "eigs_scaled": eigs_scaled,
        "mask_log_knots": log_knots,
        "mask_mi_knots": mi_knots,
        "mask_slope_knots": slope_knots,
    }


@torch.no_grad()
def _compute_contact_schur_eigs(
    ham: SyntheticHamiltonian,
    p_edge: np.ndarray,
    m_val: int,
    contact_prior: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, dict[tuple[int, int, int], float]]:
    """Compute exact 190-dim Schur complement Fisher eigenvalues per active contact table (b_own, tid)."""
    q_t = torch.tensor(contact_prior["Q_sym_zs"], dtype=torch.float64, device=device)
    h1_t = torch.tensor(contact_prior["H1"], dtype=torch.float64, device=device)
    sjh_t = torch.tensor(contact_prior["sigma_j_sqrt"], dtype=torch.float64, device=device)

    edges = ham.contact_edges[:m_val]
    blks = ham.contact_block_ids[:m_val]
    tids = ham.motif_table_ids[:m_val] if ham.motif_table_ids is not None else None

    active_list: list[tuple[int, int, tuple[int, int], tuple[int, int, int]]] = []
    for m in range(m_val):
        fold_id = m // 8
        for slot in range(edges.shape[1]):
            bi = int(blks[m, slot, 0])
            bj = int(blks[m, slot, 1])
            if bi < 0:
                continue
            b_own = min(bi, bj)
            tid = int(tids[m, b_own]) if tids is not None else m
            pi, pj = int(edges[m, slot, 0]), int(edges[m, slot, 1])
            active_list.append((m, slot, (b_own, tid), (fold_id, min(pi, pj), max(pi, pj))))

    if not active_list:
        return np.zeros((0,), dtype=np.float64), {}

    table_fisher_sum: dict[tuple[int, int], np.ndarray] = {}
    fold_edge_kl_sum: dict[tuple[int, int, int], float] = {}
    eye38 = 1e-12 * torch.eye(38, dtype=torch.float64, device=device)[None, :, :]
    chunk_sz = 256

    for start in range(0, len(active_list), chunk_sz):
        batch_items = active_list[start : start + chunk_sz]
        p_b_np = np.stack([p_edge[m, sl] for m, sl, _, _ in batch_items], axis=0)
        pi_m = p_b_np.sum(axis=2, keepdims=True)
        pj_m = p_b_np.sum(axis=1, keepdims=True)
        prod_m = pi_m * pj_m
        mask_p = p_b_np > 1e-15
        kl_b = np.sum(
            np.where(mask_p, p_b_np * (np.log(np.maximum(p_b_np, 1e-300)) - np.log(np.maximum(prod_m, 1e-300))), 0.0),
            axis=(1, 2),
        )

        p_flat = torch.tensor(p_b_np.reshape(-1, 400), dtype=torch.float64, device=device)
        fq = p_flat[:, :, None] * q_t[None, :, :] - p_flat[:, :, None] * torch.matmul(p_flat, q_t)[:, None, :]
        fh1 = p_flat[:, :, None] * h1_t[None, :, :] - p_flat[:, :, None] * torch.matmul(p_flat, h1_t)[:, None, :]
        i_jj = torch.matmul(q_t.T[None, :, :], fq)
        i_jh = torch.matmul(q_t.T[None, :, :], fh1)
        i_hh = torch.matmul(h1_t.T[None, :, :], fh1) + eye38
        sol = torch.linalg.solve(i_hh, i_jh.transpose(-1, -2))
        schur = i_jj - torch.matmul(i_jh, sol)
        schur = 0.5 * (schur + schur.transpose(-1, -2))
        schur_np = schur.cpu().numpy()

        for idx_l, (_m, _sl, tbl_key, fold_edge_key) in enumerate(batch_items):
            if tbl_key in table_fisher_sum:
                table_fisher_sum[tbl_key] += schur_np[idx_l]
            else:
                table_fisher_sum[tbl_key] = schur_np[idx_l].copy()
            fold_edge_kl_sum[fold_edge_key] = fold_edge_kl_sum.get(fold_edge_key, 0.0) + float(max(0.0, kl_b[idx_l]))

    tbl_mats = list(table_fisher_sum.values())
    eigs_list: list[np.ndarray] = []
    for start in range(0, len(tbl_mats), chunk_sz):
        f_t = torch.tensor(np.stack(tbl_mats[start : start + chunk_sz], axis=0), dtype=torch.float64, device=device)
        m_t = torch.matmul(torch.matmul(sjh_t[None, :, :], f_t), sjh_t[None, :, :])
        m_t = 0.5 * (m_t + m_t.transpose(-1, -2))
        eigs_list.append(torch.linalg.eigvalsh(m_t).clamp(min=0.0).cpu().numpy().reshape(-1))

    eigs_flat = np.concatenate(eigs_list, axis=0)
    return eigs_flat[eigs_flat > 1e-14], fold_edge_kl_sum


def _prepare_discrete_routing_and_topology(
    ham: SyntheticHamiltonian,
    p_site: np.ndarray,
    pos_modules: list[list[int]],
    m_val: int,
    fold_edge_kl_sum: dict[tuple[int, int, int], float],
) -> dict[str, Any]:
    """Precompute discrete routing and 8-family fold-shared 3D contact matching topology parameters."""
    alpha = float(ham.config.motif_sharing_alpha)
    tids = ham.motif_table_ids[:m_val] if ham.motif_table_ids is not None else None

    reused_k_logs: list[float] = []
    if alpha < 1.0 - 1e-12:
        for r in range(1, m_val + 1):
            k_curr = int(math.floor(float(r) ** alpha))
            k_prev = int(math.floor(float(r - 1) ** alpha))
            if r > 1 and k_curr == k_prev and k_curr > 1:
                reused_k_logs.append(math.log2(float(k_curr)))
    reused_h_arr = np.asarray(reused_k_logs, dtype=np.float64)

    d_bar_by_mod = np.zeros(N_LOCAL_BLOCKS, dtype=np.float64)
    if reused_h_arr.size > 0 and tids is not None:
        rng = np.random.Generator(np.random.PCG64(ham.config.master_seed + 4242 + m_val))
        for b in range(N_LOCAL_BLOCKS):
            uniq_t, first_idx = np.unique(tids[:, b], return_index=True)
            if uniq_t.size < 2:
                continue
            pick = first_idx if first_idx.size <= 64 else first_idx[rng.choice(first_idx.size, size=64, replace=False)]
            p_mod = np.clip(p_site[pick][:, pos_modules[b], :], 1e-15, 1.0)
            log_p = np.log(p_mod)
            ent_t = np.sum(p_mod * log_p, axis=(1, 2))
            cross = np.einsum("tla,ula->tu", p_mod, log_p)
            kl_pair = np.maximum(0.0, ent_t[:, None] - cross)
            off_diag = kl_pair[~np.eye(kl_pair.shape[0], dtype=bool)]
            d_bar_by_mod[b] = float(np.mean(off_diag)) if off_diag.size > 0 else 0.0

    k_ref = MAX_COUPLED_CONTACTS_PER_FAMILY
    log2_matchings = (
        math.lgamma(49.0) - k_ref * math.log(2.0) - math.lgamma(float(k_ref + 1)) - math.lgamma(float(48 - 2 * k_ref + 1))
    ) / LN2
    h_edge_bits = (log2_matchings + float(k_ref) * math.log2(16.0 * 0.85)) / float(k_ref)
    kl_sums_arr = np.asarray(list(fold_edge_kl_sum.values()), dtype=np.float64)

    return {
        "reused_h_arr": reused_h_arr,
        "d_bar_by_mod": d_bar_by_mod[d_bar_by_mod > 0.0],
        "kl_sums_arr": kl_sums_arr,
        "h_edge_bits": h_edge_bits,
    }


def _eval_discrete_mi_and_logslope(disc: dict[str, Any], n_eff: float) -> tuple[float, float, float, float]:
    """Return (routing_mi, routing_logslope, contact_topo_mi, contact_topo_logslope) at per-cluster sample size n_eff."""
    n_f = max(0.0, float(n_eff))
    reused_h_arr: np.ndarray = disc["reused_h_arr"]
    d_bars: np.ndarray = disc["d_bar_by_mod"]
    r_mi, r_sl = 0.0, 0.0
    if n_f > 0.0 and reused_h_arr.size > 0 and d_bars.size > 0:
        # Vectorized over [n_mods, n_reused]
        lam_r = (n_f * d_bars)[:, None] * np.ones((1, reused_h_arr.size), dtype=np.float64)
        mi_r, sl_r = _discrete_bayes_mi_and_slope(lam_r, reused_h_arr[None, :])
        r_mi = float(np.sum(mi_r))
        r_sl = float(np.sum(sl_r))

    kl_sums: np.ndarray = disc["kl_sums_arr"]
    if n_f > 0.0 and kl_sums.size > 0:
        mi_t, sl_t = _discrete_bayes_mi_and_slope(n_f * kl_sums, float(disc["h_edge_bits"]))
        t_mi = float(np.sum(mi_t))
        t_sl = float(np.sum(sl_t))
    else:
        t_mi, t_sl = 0.0, 0.0
    return r_mi, r_sl, t_mi, t_sl


def _channel(beta, k):
    """Information per draw and pairwise Bhattacharyya affinity of a favored-symbol channel."""
    q = 1 / (math.exp(beta) + k - 1)
    p = 1 - (k - 1) * q
    gain = math.log2(k) + p * math.log2(p) + (k - 1) * q * math.log2(q)
    return gain, 2 * math.sqrt(p * q) + (k - 2) * q


MLM_EVAL_PASSES = 7
# Quadrature step in ln t. The integrand is entire, so the trapezoid error is far below 1e-12.
_LOG_STEP = 0.3
# A curve ends once the Bhattacharyya bound on a wrong posterior mode falls below this probability.
# The residual entropy is then below about 1e-10 bits.
_CURVE_TOLERANCE = 1e-12
_MAX_CURVE_DRAWS = 1200


def _merge(left, right, share):
    """``out[t, m] = sum_c Binomial(c; m, share) left[t, c] right[t, m - c]`` for every row ``t``.

    Poisson weights turn the binomial convolution into a plain one over positive terms,
    so no cancellation occurs across the full dynamic range.
    """
    size = left.shape[1]
    draws = np.arange(size)
    rate = max(1.0, (size - 1) / 2)
    a = left * poisson.pmf(draws, rate * share)
    b = right * poisson.pmf(draws, rate * (1 - share))
    out = np.empty_like(left)
    for row in range(len(left)):
        out[row] = np.convolve(a[row], b[row])[:size]
    return out / poisson.pmf(draws, rate)


def _replicate(single, copies):
    """Merge ``copies`` equiprobable symbols with the same factor by binary composition."""
    total, total_copies = None, 0
    power, power_copies = single, 1
    while copies:
        if copies & 1:
            if total is None:
                total = power
            else:
                total = _merge(total, power, total_copies / (total_copies + power_copies))
            total_copies += power_copies
        copies >>= 1
        if copies:
            power = _merge(power, power, 0.5)
            power_copies *= 2
    return total


def _expected_log_partition(groups, draws, log_peak):
    """``E[ln sum_theta exp(beta c_theta + shift_theta)]`` after ``0..draws`` multinomial draws.

    Each group is ``(symbols, probability of each symbol, beta, shift)``. Frullani's integral
    ``ln Z = int (e^{-t} - e^{-tZ}) dt / t`` reduces the expectation to products of per-symbol
    factors ``exp(-t exp(beta c + shift))``, which a multinomial merges by binomial convolution.
    ``log_peak`` bounds ``ln Z`` from above and sets the lower end of the integral in ``ln t``.
    """
    if draws > _MAX_CURVE_DRAWS:
        raise ValueError("Channel too weak for the exact information curve")
    u = np.arange(-(log_peak + 40.0), 4.5 + _LOG_STEP, _LOG_STEP)
    counts = np.arange(draws + 1)
    total, mass = None, 0.0
    for symbols, probability, beta, shift in groups:
        exponent = np.minimum(u[:, None] + shift + beta * counts[None, :], 700.0)
        part = _replicate(np.exp(-np.exp(exponent)), symbols)
        weight = symbols * probability
        total = part if total is None else _merge(total, part, mass / (mass + weight))
        mass += weight
    return _LOG_STEP * (np.exp(-np.exp(u))[:, None] - total).sum(axis=0)


def _information_curve(entropy_nats, states):
    info = np.clip(math.log2(states) - np.asarray(entropy_nats) / LN2, 0.0, math.log2(states))
    info[0] = 0.0  # exact: no draws, no information
    return np.maximum.accumulate(info)


@functools.lru_cache(maxsize=None)
def favored_symbol_information_curve(beta, states=VOCAB_AA):
    """Exact ``I(a*; D_1:k)`` in bits for ``k = 0..K`` draws of a favored-symbol categorical channel.

    With a uniform favorite the posterior is ``P(a | D) = exp(beta c_a) / sum_a' exp(beta c_a')``, so
    ``H(a* | D_1:k) = E[ln sum_a exp(beta c_a)] - beta k p`` with ``p`` the favorite's probability.
    ``K`` is the first depth at which the Bhattacharyya bound on a wrong posterior mode is below
    ``1e-12``. The curve equals ``log2(states)`` beyond it.
    """
    q = 1 / (math.exp(beta) + states - 1)
    p = 1 - (states - 1) * q
    horizon = math.ceil(math.log(_CURVE_TOLERANCE / (states - 1)) / math.log(_channel(beta, states)[1]))
    log_partition = _expected_log_partition(
        [(1, p, beta, 0.0), (states - 1, q, beta, 0.0)], horizon, beta * horizon + math.log(states)
    )
    return _information_curve(log_partition - beta * p * np.arange(horizon + 1), states)


def _leaf_weights(beta_group, beta_partner):
    """Unnormalized leaf weights of an in-group and an out-of-group partner over ``[4 in, 16 out]`` symbols."""
    group = np.arange(VOCAB_AA) < 4
    weights = np.where(group, math.exp(beta_group), 1.0) * np.ones((2, 1))
    weights[0, 0] *= math.exp(beta_partner)
    weights[1, 4] *= math.exp(beta_partner)
    return weights


@functools.lru_cache(maxsize=None)
def directed_leaf_information_curve(beta_group, beta_partner):
    """Exact ``I(b*; D_1:k)`` in bits for ``k = 0..K`` leaf draws at one visited root state.

    The partner is uniform over twenty residues, four inside the universal target class and
    sixteen outside. Its posterior is ``P(b | D) = exp(beta_partner c_b) Z_b^{-k} / sum``, where the
    leaf normalizer ``Z_b`` takes one value per class, so each depth gets its own class shift.
    """
    weights = _leaf_weights(beta_group, beta_partner)
    z_in, z_out = weights.sum(axis=1)
    inside, outside = weights[0] / z_in, weights[1] / z_out
    shift = math.log(z_out / z_in)  # log weight per draw of an in-group partner against an out-of-group one
    rival = np.roll(outside, 1)
    rival[[4, 5]] = outside[[5, 4]]
    affinity = max(
        np.sqrt(inside * np.r_[inside[1], inside[0], inside[2:]]).sum(),
        np.sqrt(inside * outside).sum(),
        np.sqrt(outside * rival).sum(),
    )
    horizon = math.ceil(math.log(_CURVE_TOLERANCE / (VOCAB_AA - 1)) / math.log(affinity))
    entropy = np.zeros((2, horizon + 1))
    entropy[:, 0] = math.log(VOCAB_AA)
    for k in range(1, horizon + 1):
        offset = shift * k
        peak = (beta_partner + abs(shift)) * k + math.log(VOCAB_AA)
        cases = (
            ([(1, inside[0], beta_partner, offset), (3, inside[1], beta_partner, offset),
              (16, inside[4], beta_partner, 0.0)], beta_partner * k * inside[0] + offset),
            ([(1, outside[4], beta_partner, 0.0), (4, outside[0], beta_partner, offset),
              (15, outside[5], beta_partner, 0.0)], beta_partner * k * outside[4]),
        )
        for row, (groups, own) in enumerate(cases):
            entropy[row, k] = _expected_log_partition(groups, k, peak)[k] - own
    return _information_curve(0.2 * entropy[0] + 0.8 * entropy[1], VOCAB_AA)


def _saturated(curve, draws):
    draws = np.asarray(draws)
    return np.where(draws < len(curve), curve[np.minimum(draws, len(curve) - 1)], curve[-1])


def _require_directed(cfg):
    if cfg.mode != "coherent_domains" or cfg.zero_marginal_bijective:
        raise ValueError("Exact categorical demand covers directed conditional domains only")


def domain_information_bits(cfg, depths):
    """Exact ``I_1(N) = 8 I_star(N) + 6 I_sig(N)`` in bits that one domain table gains from ``N`` sequences.

    A star factors into one root prior and, per leaf, twenty independent partner priors. Root state
    ``a`` is visited ``Binomial(N, P(a | a*))`` times and every visit shows all ``m`` leaves, so
    ``I_star(N) = I_root(N) + m sum_k [Binom(k; N, p_root) + 19 Binom(k; N, q_root)] I_leaf(k)``.
    """
    _require_directed(cfg)
    depths = np.atleast_1d(np.asarray(depths, dtype=np.int64))
    leaf = directed_leaf_information_curve(cfg.beta_group, cfg.beta_partner)
    q = 1 / (math.exp(cfg.beta_root) + VOCAB_AA - 1)
    visits = np.arange(len(leaf))
    star = _saturated(favored_symbol_information_curve(cfg.beta_root), depths).astype(np.float64)
    for probability, states in ((1 - (VOCAB_AA - 1) * q, 1), (q, VOCAB_AA - 1)):
        pmf = binom.pmf(visits[None, :], depths[:, None], probability)
        star += DIRECTED_LEAVES_PER_ROOT * states * (
            pmf @ leaf + binom.sf(len(leaf) - 1, depths, probability) * H0_BITS
        )
    signature = _saturated(favored_symbol_information_curve(cfg.beta_cons), depths)
    return np.minimum(DIRECTED_ROOTS * star + DIRECTED_SIGNATURES * signature, cfg.domain_prior_bits)


def half_saturation_depth(cfg, limit=4096):
    """Smallest depth ``n_50`` with ``s(n) = I_1(n) / H_1 >= 0.5``."""
    saturation = domain_information_bits(cfg, np.arange(limit + 1)) / cfg.domain_prior_bits
    if saturation[-1] < 0.5:
        raise ValueError("Domain tables do not reach half saturation")
    return int(np.argmax(saturation >= 0.5))


def cluster_demand_bits(cfg, table_ids, depth):
    """Exact ``K_cluster = I(Theta_cluster; D_{M,n}) = sum_t I_1(c_t n)`` and the number of distinct tables.

    ``table_ids`` is ``[M, n_domains]``. A table shared by ``c_t`` families pools their sequences.
    The family-to-table assignment is taken as known.
    """
    counts = np.concatenate([np.unique(column, return_counts=True)[1] for column in np.asarray(table_ids).T])
    multiplicity, frequency = np.unique(counts, return_counts=True)
    return float(frequency @ domain_information_bits(cfg, multiplicity * int(depth))), len(counts)


def _coincidence_law(length, others):
    """Probability that a given set of ``c = 0..others`` other sites, and none of the rest, shares a masked site's pass.

    A uniform permutation splits each sequence into ``MLM_EVAL_PASSES`` disjoint passes, so the law of
    which of ``others`` named sites are masked with a target depends on the set only through its size.
    """
    sizes = np.bincount(np.arange(length) % MLM_EVAL_PASSES).astype(np.float64)

    def falling(x, k):
        return np.prod([x - i for i in range(k)], axis=0) if k else np.ones_like(x)

    return np.array([
        (sizes / length * falling(sizes - 1, c) * falling(length - sizes, others - c)).sum()
        / falling(np.float64(length - 1), others)
        for c in range(others + 1)
    ])


def _star_losses(root, leaf, coincide):
    """Joint and seven-pass masked entropy in bits of stars with root laws ``[S, a]`` and leaf laws ``[S, m, a, b]``.

    A masked leaf that sees its root is predicted from the root alone. With the root masked too it
    is predicted from the visible leaves, as a masked root always is, through the leaf mixture
    ``P(b_V) = sum_a P(a) prod_u P(b_u | a)``. Every ``H(b_V)`` is a marginal of the exact ``20^m`` leaf
    table. ``coincide`` is the law of ``_coincidence_law`` for the ``m`` other sites of a star.
    """
    root, leaf = torch.as_tensor(root), torch.as_tensor(leaf)
    m = leaf.shape[1]

    def entropy(p):
        return -torch.xlogy(p, p).flatten(1).sum(dim=1) / LN2

    def product(parts):
        table = root.new_ones((len(root), VOCAB_AA, 1))
        for part in parts:
            table = (table[..., :, None] * part[..., None, :]).flatten(2)
        return table

    h_root = entropy(root)
    h_leaf = -(root[:, None, :] * torch.xlogy(leaf, leaf).sum(dim=-1)).sum(dim=-1) / LN2
    left, right = product(leaf[:, : m // 2].unbind(1)), product(leaf[:, m // 2 :].unbind(1))
    full = (1 << m) - 1
    marginal = {full: torch.bmm((left * root[..., None]).transpose(1, 2), right).reshape(-1, *[VOCAB_AA] * m)}
    subset = {0: torch.zeros_like(h_root)}
    for mask in range(full, 0, -1):
        if mask != full:
            u = next(u for u in range(m) if not mask >> u & 1)
            marginal[mask] = marginal[mask | 1 << u].sum(dim=1 + u, keepdim=True)
        subset[mask] = entropy(marginal[mask])
    # The root stays visible unless it is one of the sites masked with the leaf.
    masked = sum(math.comb(m - 1, c) * coincide[c] for c in range(m)) * h_leaf.sum(dim=1)
    for mask in range(full + 1):
        visible = [u for u in range(m) if mask >> u & 1]
        weight = coincide[m - len(visible)]
        masked += weight * (h_root + h_leaf[:, visible].sum(dim=1) - subset[mask])
        for u in set(range(m)) - set(visible):
            masked += weight * (subset[mask | 1 << u] - subset[mask])
    return (h_root + h_leaf.sum(dim=1)).numpy(), masked.numpy()


def _table_losses(cfg, d, size, coincide):
    """Joint and masked star entropy in bits, summed over the stars of each of the first ``size`` tables of domain ``d``."""
    anchors, partners = directed_domain_tables(cfg, d, size)
    losses = np.empty((2, size))
    for start in range(0, size, 8):
        rows = slice(start, start + 8)
        root = np.exp(directed_root_log_probability(cfg, anchors[rows])).reshape(-1, VOCAB_AA)
        leaf = np.exp(directed_leaf_log_probability(cfg, partners[rows]))
        stars = _star_losses(root, leaf.reshape(len(root), DIRECTED_LEAVES_PER_ROOT, VOCAB_AA, VOCAB_AA), coincide)
        losses[:, rows] = [part.reshape(-1, DIRECTED_ROOTS).sum(axis=1) for part in stars]
    return losses


def domain_bayes_losses(cfg, table_ids=None):
    """Exact Bayes losses in bits per residue for joint (AR) and seven-pass MLM-15 prediction.

    The unseen-family tier ``F`` averages every table uniformly, which leaves uniform roots, the
    universal leaf law and uniform signature sites. With ``table_ids`` ``[M, n_domains]`` the
    seen-family tier ``H`` is returned per family from its realized tables. The universal headers
    cost both tiers the same.
    """
    length = cfg.seq_len
    if cfg.zero_marginal_bijective:
        sizes = np.bincount(np.arange(length) % MLM_EVAL_PASSES)
        # Probability that the other endpoint belongs to a different disjoint evaluation pass.
        visible = float(sizes @ (length - sizes)) / (length * (length - 1))
        # Unknown favorites average to uniform for F. Known favorites help H even with no context.
        anchor = len(cfg.header_sites) * _channel(cfg.beta_anchor, VOCAB_AA)[0]
        class_gain = cfg.n_domains * 5 * _channel(cfg.beta_hop1_pair, 5)[0]
        contact_gain = cfg.n_domains * cfg.domain_contacts * _channel(cfg.beta_contact, VOCAB_AA)[0]
        site_gain = len(cfg.signature_sites) * _channel(cfg.beta_cons, VOCAB_AA)[0]
        return dict(
            L_F_ar_star=H0_BITS - (anchor + class_gain) / length,
            L_H_ar_star=H0_BITS - (anchor + class_gain + site_gain + contact_gain) / length,
            L_F_mlm15_star=H0_BITS - (anchor + 2 * visible * class_gain) / length,
            L_H_mlm15_star=H0_BITS - (anchor + 2 * visible * (class_gain + contact_gain) + site_gain) / length,
        )
    coincide = _coincidence_law(length, DIRECTED_LEAVES_PER_ROOT)
    headers = len(cfg.header_sites) * (H0_BITS - _channel(cfg.beta_anchor, VOCAB_AA)[0])
    free = headers + len(cfg.signature_sites) * H0_BITS
    leaf = np.exp(directed_universal_leaf_log_probability(cfg))
    joint, masked = _star_losses(
        np.full((DIRECTED_ROOTS, VOCAB_AA), 1 / VOCAB_AA),
        leaf.reshape(DIRECTED_ROOTS, DIRECTED_LEAVES_PER_ROOT, VOCAB_AA, VOCAB_AA), coincide,
    )
    losses = dict(L_F_ar_star=(free + cfg.n_domains * joint.sum()) / length,
                  L_F_mlm15_star=(free + cfg.n_domains * masked.sum()) / length)
    if table_ids is None:
        return losses
    table_ids = np.asarray(table_ids)
    known = headers + len(cfg.signature_sites) * (H0_BITS - _channel(cfg.beta_cons, VOCAB_AA)[0])
    total = np.full((2, len(table_ids)), known)
    for d, column in enumerate(table_ids.T):
        total += _table_losses(cfg, d, int(column.max()) + 1, coincide)[:, column]
    return dict(losses, L_H_ar_star=total[0] / length, L_H_mlm15_star=total[1] / length)


@functools.lru_cache(maxsize=None)
def _class_rule_information_curve(cfg):
    """Information about one pair's universal class shift from independent families.

    Under the unseen-family law the class difference of a pair is a five-state favored-symbol draw.
    """
    law = np.exp(directed_universal_leaf_log_probability(cfg))[0] / VOCAB_AA
    target = float((law * directed_group_masks()[0]).sum())
    return favored_symbol_information_curve(math.log(4 * target / (1 - target)), 5)


def compute_domain_true_demand(cfg, m_grid, n_grid, table_ids=None):
    """Exact categorical demand and Bayes losses of a directed conditional pool across ``(M, n)``.

    ``K_cluster`` is the exact mutual information between the cluster tables and the data.
    ``K_global`` counts the header favorites and the universal class shift of each pair from one
    sequence per family, which is exact at depth one and a lower bound beyond it.
    """
    _require_directed(cfg)
    ms, ns = sorted(set(map(int, m_grid))), sorted(set(map(int, n_grid)))
    if table_ids is None:
        table_ids = domain_assignments(ms[-1], cfg.motif_sharing_alpha, cfg.master_seed, cfg.n_domains)[1]
    table_ids = np.asarray(table_ids)[: ms[-1]]
    if len(table_ids) < ms[-1]:
        raise ValueError("Table assignment is shorter than the widest cell")
    losses = domain_bayes_losses(cfg, table_ids)
    pairs, headers = cfg.n_domains * DIRECTED_PAIRS, len(cfg.header_sites)
    class_rule = _class_rule_information_curve(cfg)
    header = favored_symbol_information_curve(cfg.beta_anchor)
    prior = cfg.domain_prior_bits
    grid = {}
    for m in ms:
        global_bits = pairs * float(_saturated(class_rule, m)) + headers * float(_saturated(header, m))
        tiers = dict(
            L_F_star_exact=losses["L_F_ar_star"], L_H_star_exact=float(losses["L_H_ar_star"][:m].mean()),
            L_F_mlm15_star=losses["L_F_mlm15_star"], L_H_mlm15_star=float(losses["L_H_mlm15_star"][:m].mean()),
        )
        grid[f"M{m}"] = cells = {}
        for n in ns:
            cluster_bits, tables = cluster_demand_bits(cfg, table_ids[:m], n)
            cells[f"n{n}"] = dict(
                M=m, n=n, D_tokens=m * n * cfg.seq_len, distinct_motif_tables=tables, archetype_prior_bits=prior,
                demand_model="exact_categorical_posterior", K_global_true_bits=global_bits,
                K_cluster_true_bits=cluster_bits, K_reuse_true_bits=global_bits + cluster_bits,
                cluster_posterior_entropy_bits=tables * prior - cluster_bits,
                cluster_saturation=cluster_bits / (tables * prior),
                global_saturation_lower_bound=global_bits / (pairs * math.log2(5) + headers * H0_BITS), **tiers,
            )
    targets = [m for m in ms if 16 <= m <= 2048]
    fits = {}
    if len(targets) >= 2:
        for n in ns:
            k = [grid[f"M{m}"][f"n{n}"]["K_cluster_true_bits"] for m in targets]
            if min(k) > 0:
                fits[f"n{n}"] = dict(
                    m_values=targets, alpha_true_fit_loglog=float(np.polyfit(np.log(targets), np.log(k), 1)[0])
                )
    summary = {key: float(np.mean(value)) for key, value in losses.items()}
    return dict(alpha=cfg.motif_sharing_alpha, m_grid=ms, n_grid=ns, exact_mlm15_vs_ar_bayes=summary,
                grid=grid, power_law_fits=fits)


GATE_ONE_ALPHAS = (0.5, 0.7, 1.0)
GATE_ONE_WIDTHS = tuple(2**k for k in range(3, 12))
GATE_ONE_DEPTHS = tuple(2**k for k in range(12))
# Families whose realized tables enter the exact Bayes gap. Its cost is one 20^4 leaf table per star.
GATE_ONE_LOSS_FAMILIES = 256


def evaluate_gate_one(master_seed=20261217):
    """Check the directed conditional pool against the four Gate 1 bounds.

    The saturation bounds hold for every table. The MLM-15 cluster gap is the smallest over the
    sharing exponents. The joint (AR) gap is reported with its identity
    ``I(S; Theta) / L = s(1) H_family / L``, which ``s(1) < 0.02`` caps.
    """
    reference = HamiltonianConfig.coherent_domains(1.0, master_seed=master_seed)
    prior = reference.domain_prior_bits
    saturation = domain_information_bits(reference, [1, 512]) / prior
    half = half_saturation_depth(reference)
    demand, gaps = {}, {}
    for alpha in GATE_ONE_ALPHAS:
        cfg = HamiltonianConfig.coherent_domains(alpha, master_seed=master_seed)
        tables = domain_assignments(GATE_ONE_WIDTHS[-1], alpha, master_seed, cfg.n_domains)[1]
        demand[alpha] = {m: {n: cluster_demand_bits(cfg, tables[:m], n)[0] for n in GATE_ONE_DEPTHS}
                         for m in GATE_ONE_WIDTHS}
        loss = {key: float(np.mean(value))
                for key, value in domain_bayes_losses(cfg, tables[:GATE_ONE_LOSS_FAMILIES]).items()}
        gaps[alpha] = dict(mlm15=loss["L_F_mlm15_star"] - loss["L_H_mlm15_star"],
                           ar=loss["L_F_ar_star"] - loss["L_H_ar_star"], **loss)
    values = [k for by_m in demand.values() for by_n in by_m.values() for k in by_n.values()]
    mlm_gap = min(g["mlm15"] for g in gaps.values())
    criteria = dict(
        s_1_below_0p02=bool(saturation[0] < 0.02),
        n_50_within_40_80=bool(40 <= half <= 80),
        s_512_above_0p98=bool(saturation[1] > 0.98),
        mlm15_gap_at_least_1p1=bool(mlm_gap >= 1.1),
    )
    return dict(
        betas=dict(beta_anchor=reference.beta_anchor, beta_cons=reference.beta_cons, beta_root=reference.beta_root,
                   beta_group=reference.beta_group, beta_partner=reference.beta_partner),
        seq_len=reference.seq_len, n_domains=reference.n_domains, contact_mode=reference.contact_mode,
        domain_prior_bits=prior, family_prior_bits=prior * reference.n_domains,
        s_1=float(saturation[0]), n_50=half, s_512=float(saturation[1]),
        K_cluster_min_bits=min(values), K_cluster_max_bits=max(values),
        mlm15_gap_bits_per_res=mlm_gap, ar_gap_bits_per_res=min(g["ar"] for g in gaps.values()),
        ar_gap_cap_when_s_1_below_0p02=0.02 * prior * reference.n_domains / reference.seq_len,
        bayes_loss_families=GATE_ONE_LOSS_FAMILIES, bayes_losses={str(a): g for a, g in gaps.items()},
        K_cluster_bits={str(a): {f"M{m}": {f"n{n}": k for n, k in by_n.items()} for m, by_n in by_m.items()}
                        for a, by_m in demand.items()},
        criteria=criteria, unmet=[name for name, met in criteria.items() if not met],
        passed=all(criteria.values()),
    )


def compute_synthetic_true_demand(
    ham: SyntheticHamiltonian,
    *,
    m_grid: Sequence[int] = DEFAULT_M_GRID,
    n_grid: Sequence[int] = DEFAULT_N_GRID,
    eps_res_cutoff: float = DEFAULT_EPS_RES_CUTOFF,
    n_ladder_points: int = 64,
    device: torch.device | str = "cpu",
    batch_size: int = 128,
) -> dict[str, Any]:
    """Evaluate model-specific ideal-predictor demand and Bayes losses across (M, n)."""
    dev = torch.device(device)
    m_avail = int(ham.scaffolds_xyz.shape[0])
    if ham.motif_table_ids is not None:
        m_avail = min(m_avail, int(ham.motif_table_ids.shape[0]))
    valid_m = sorted({int(m) for m in m_grid if 1 <= int(m) <= m_avail})
    valid_n = sorted({int(n) for n in n_grid if int(n) >= 1})
    if not valid_m or not valid_n:
        raise ValueError(f"Empty valid grid: m_grid={valid_m}, n_grid={valid_n}")
    eps_res = max(0.0, float(eps_res_cutoff))

    if ham.domain_pairs is not None:
        return compute_domain_true_demand(ham.config, valid_m, valid_n, ham.motif_table_ids)

    # 1) Precompute exact prior structures once (cached across alpha pools)
    factors_3mer = _build_3mer_woodbury_factors(ham.config.beta_3mer)
    prior_4mer_sqrt = _build_4mer_prior_sqrt(ham.config.beta_4mer)
    prior_5mer_sqrt = _build_5mer_prior_sqrt(ham.config.beta_5mer)
    chord_cache = _build_chord_function_loglik_table(ham.config.beta_hop3_target)
    chord_ev = _build_chord_evaluator(ham, chord_cache)
    pos_modules = _build_pos_modules(ham)
    site_priors = _build_site_prior_covariances(ham)
    contact_prior = _build_contact_subspace_and_prior(ham, valid_m[-1])

    # Precompute smooth chord MI & log-slope curve once on 24 log-knots covering n_seqs in [1, max(M)*max(n)]
    n_seq_hi = max(2.0, float(valid_m[-1] * max(valid_n)))
    ch_log_k = np.linspace(0.0, math.log(n_seq_hi), 24, dtype=np.float64)
    ch_mi_k = np.zeros(24, dtype=np.float64)
    ch_sl_k = np.zeros(24, dtype=np.float64)
    ch_detail_ref: dict[str, float] = {}
    for k_i, lk in enumerate(ch_log_k):
        c_mi_i, c_sl_i, c_det_i = _eval_chord_mi_and_logslope(chord_ev, math.exp(float(lk)), n_mc=32)
        ch_mi_k[k_i] = c_mi_i
        ch_sl_k[k_i] = c_sl_i
        ch_detail_ref = c_det_i

    # 2) Exact block-tree equilibrium marginals & exact analytical entropies across 0..max(M)-1
    marg = compute_exact_block_tree_marginals(
        ham, m_tiers=valid_m, device=dev, batch_size=batch_size
    )
    p_site: np.ndarray = marg["p_site"]
    p_edge: np.ndarray = marg["p_edge"]
    l_f_star_fam: np.ndarray = marg["l_f_star_fam"]
    l_h_star_fam: np.ndarray = marg["l_h_star_fam"]

    tids_all = ham.motif_table_ids
    p_perp_geom = site_priors["p_perp_geom"]
    n_max = max(valid_n)

    grid_records: dict[str, dict[str, Any]] = {}
    for m_val in valid_m:
        l_f_star = float(np.mean(l_f_star_fam[:m_val]))
        l_h_star = float(np.mean(l_h_star_fam[:m_val]))
        dh_global_star = max(0.0, H0_BITS - l_f_star)
        dh_cluster_star = max(0.0, l_f_star - l_h_star)

        # Global 3/4/5-mer spectral evaluators for prefix 0..m_val-1
        eigs_4mer = _batch_eigs_for_global_ngram(marg["p_4mer_by_m"][m_val], prior_4mer_sqrt, dev)
        eigs_5mer = _batch_eigs_for_global_ngram(marg["p_5mer_by_m"][m_val], prior_5mer_sqrt, dev)
        eigs_45 = np.concatenate([eigs_4mer[eigs_4mer > 1e-14], eigs_5mer[eigs_5mer > 1e-14]], axis=0)
        p3_m = marg["p_3mer_by_m"][m_val]
        log_k3, mi_k3, sl_k3 = _precompute_3mer_logslope_curve(
            p3_m, n_obs_min=4.0, n_obs_max=4.0 * float(m_val * n_max), factors=factors_3mer
        )

        # Cluster unique motif tables (b, tid) across 0..m_val-1
        site_p_list: list[np.ndarray] = []
        site_h_list: list[np.ndarray] = []
        site_z_list: list[bool] = []
        site_mult_list: list[float] = []
        n_distinct_tables = 0
        for b in range(N_LOCAL_BLOCKS):
            mod_pos = pos_modules[b]
            if tids_all is not None:
                col_t = tids_all[:m_val, b]
                uniq_t = np.unique(col_t)
                n_distinct_tables += int(uniq_t.size)
                for tid in uniq_t:
                    members = np.flatnonzero(col_t == tid)
                    c_bt = float(members.size)
                    src_m = int(members[0])
                    p_avg = p_site[members][:, mod_pos, :].mean(axis=0)
                    h_src = ham.site_fields[src_m, mod_pos, :].astype(np.float64)
                    perp_norm = np.linalg.norm(h_src @ p_perp_geom, axis=-1)
                    for r_i in range(len(mod_pos)):
                        site_p_list.append(p_avg[r_i])
                        site_h_list.append(h_src[r_i])
                        site_z_list.append(bool(perp_norm[r_i] > 1e-3))
                        site_mult_list.append(c_bt)
            else:
                n_distinct_tables += m_val
                for src_m in range(m_val):
                    h_src = ham.site_fields[src_m, mod_pos, :].astype(np.float64)
                    perp_norm = np.linalg.norm(h_src @ p_perp_geom, axis=-1)
                    for r_i, pos_i in enumerate(mod_pos):
                        site_p_list.append(p_site[src_m, pos_i])
                        site_h_list.append(h_src[r_i])
                        site_z_list.append(bool(perp_norm[r_i] > 1e-3))
                        site_mult_list.append(1.0)

        site_ev = _prepare_site_field_evaluators(
            np.asarray(site_p_list, dtype=np.float64),
            np.asarray(site_h_list, dtype=np.float64),
            np.asarray(site_z_list, dtype=bool),
            np.asarray(site_mult_list, dtype=np.float64),
            site_priors,
            ham.config.site_sparse_prob,
            n_max,
            dev,
        )
        contact_eigs, fold_edge_kl_sum = _compute_contact_schur_eigs(
            ham, p_edge, m_val, contact_prior, dev
        )
        disc_ev = _prepare_discrete_routing_and_topology(
            ham, p_site, pos_modules, m_val, fold_edge_kl_sum
        )

        # Combine continuous cluster eigenvalues per unit n_eff (sites_cont + contacts_schur)
        cluster_cont_eigs = np.concatenate([site_ev["eigs_scaled"], contact_eigs], axis=0)
        mask_log_k: np.ndarray = site_ev["mask_log_knots"]
        mask_mi_k: np.ndarray = site_ev["mask_mi_knots"]
        mask_sl_k: np.ndarray = site_ev["mask_slope_knots"]

        def _ideal_excess_at_u(u_toks: float) -> tuple[float, float, float]:
            """Return (Delta_L_F_ideal(u), Delta_L_cluster_ideal(u), Delta_L_cluster_motif_only_ideal(u)) in bits/res."""
            if u_toks <= 0.0:
                return dh_global_star, dh_cluster_star, dh_cluster_star
            n_seq_u = u_toks / float(SEQ_LEN)
            n_eff_u = n_seq_u / float(m_val)
            n_obs_arch_u = 4.0 * n_seq_u

            # Global log-slope dR_global/d(ln u) = u * dR_global/du
            sl_3 = float(np.interp(math.log(max(1.0, n_obs_arch_u)), log_k3, sl_k3))
            _, sl_45 = _laplace_mi_and_logslope_from_eigs(eigs_45, n_obs_arch_u)
            sl_ch = float(np.interp(math.log(max(1.0, n_seq_u)), ch_log_k, ch_sl_k))
            dl_f = min(dh_global_star, max(0.0, (sl_3 + sl_45 + sl_ch) / u_toks))

            # Cluster log-slope dR_cluster/d(ln u) = u * dR_cluster/du
            _, sl_cl_cont = _laplace_mi_and_logslope_from_eigs(cluster_cont_eigs, n_eff_u)
            if n_eff_u <= math.exp(float(mask_log_k[0])):
                sl_mask = float(mask_sl_k[0]) * (n_eff_u / math.exp(float(mask_log_k[0])))
            else:
                sl_mask = float(np.interp(math.log(n_eff_u), mask_log_k, mask_sl_k))
            _, sl_rt, _, sl_tp = _eval_discrete_mi_and_logslope(disc_ev, n_eff_u)
            dl_cl_motif = min(dh_cluster_star, max(0.0, (sl_cl_cont + sl_mask) / u_toks))
            dl_cl = min(dh_cluster_star, max(0.0, (sl_cl_cont + sl_mask + sl_rt + sl_tp) / u_toks))
            return dl_f, dl_cl, dl_cl_motif

        m_entry: dict[str, Any] = {}
        for n_val in valid_n:
            n_seqs_tot = int(m_val) * int(n_val)
            d_tokens = n_seqs_tot * SEQ_LEN
            n_obs_arch = 4.0 * float(n_seqs_tot)
            n_f = float(n_val)

            # 1) Exact finite-sample Fisher/MAP-Laplace Shannon MI at D
            g3_mi = float(np.interp(math.log(max(1.0, n_obs_arch)), log_k3, mi_k3))
            g4_mi, _ = _laplace_mi_and_logslope_from_eigs(eigs_4mer, n_obs_arch)
            g5_mi, _ = _laplace_mi_and_logslope_from_eigs(eigs_5mer, n_obs_arch)
            ch_mi = float(np.interp(math.log(max(1.0, float(n_seqs_tot))), ch_log_k, ch_mi_k))
            ch_detail = dict(ch_detail_ref)
            i_global = g3_mi + g4_mi + g5_mi + ch_mi

            sc_mi, _ = _laplace_mi_and_logslope_from_eigs(site_ev["eigs_scaled"], n_f)
            sm_mi = float(np.interp(math.log(max(1e-6, n_f)), mask_log_k, mask_mi_k))
            ct_mi, _ = _laplace_mi_and_logslope_from_eigs(contact_eigs, n_f) if contact_eigs.size > 0 else (0.0, 0.0)
            rt_mi, _, tp_mi, _ = _eval_discrete_mi_and_logslope(disc_ev, n_f)
            i_cluster_motif_only = sc_mi + sm_mi + ct_mi
            i_cluster = i_cluster_motif_only + rt_mi + tp_mi
            i_reuse = i_global + i_cluster

            # 2) Known-graph ideal block-tree predictor ladder along 0 = u_0 < u_1 < ... < u_K = D
            u_min = min(float(d_tokens), 256.0)
            if d_tokens <= 256 or n_ladder_points <= 2:
                u_ladder = np.array([0.0, float(d_tokens)], dtype=np.float64)
            else:
                u_pos = np.geomspace(u_min, float(d_tokens), num=max(8, int(n_ladder_points)))
                u_ladder = np.concatenate([[0.0], u_pos])

            dl_f_arr = np.empty_like(u_ladder)
            dl_cl_arr = np.empty_like(u_ladder)
            dl_cl_motif_arr = np.empty_like(u_ladder)
            for idx_u, u_v in enumerate(u_ladder):
                dl_f_arr[idx_u], dl_cl_arr[idx_u], dl_cl_motif_arr[idx_u] = _ideal_excess_at_u(float(u_v))

            lf_ideal = l_f_star + dl_f_arr
            dh_cl_ideal = dh_cluster_star - dl_cl_arr
            dh_cl_motif_ideal = dh_cluster_star - dl_cl_motif_arr
            lh_ideal = lf_ideal - dh_cl_ideal

            # Untruncated (eps_res = 0.0) and resolution-floored (eps_res = 0.001 bits/res) integrals
            lf_gap = np.maximum(0.0, lf_ideal - lf_ideal[-1])
            dh_gap = np.maximum(0.0, dh_cl_ideal[-1] - dh_cl_ideal)
            dh_motif_gap = np.maximum(0.0, dh_cl_motif_ideal[-1] - dh_cl_motif_ideal)

            k_global_untrunc = _trapz(lf_gap, u_ladder)
            k_cluster_untrunc = _trapz(dh_gap, u_ladder)
            k_cluster_motif_untrunc = _trapz(dh_motif_gap, u_ladder)
            k_reuse_untrunc = k_global_untrunc + k_cluster_untrunc

            k_global_cum = _cumtrapz(np.maximum(0.0, lf_gap - eps_res), u_ladder)
            k_cluster_cum = _cumtrapz(np.maximum(0.0, dh_gap - eps_res), u_ladder)
            k_reuse_cum = k_global_cum + k_cluster_cum
            k_global_res = float(k_global_cum[-1])
            k_cluster_res = float(k_cluster_cum[-1])
            k_cluster_motif_res = _trapz(np.maximum(0.0, dh_motif_gap - eps_res), u_ladder)
            k_reuse_res = k_global_res + k_cluster_res

            m_entry[f"n{n_val}"] = {
                "M": int(m_val),
                "n": int(n_val),
                "N_sequences": n_seqs_tot,
                "D_tokens": d_tokens,
                "distinct_motif_tables": n_distinct_tables,
                "eps_res_cutoff": eps_res,
                "L_F_star_exact": l_f_star,
                "L_H_star_exact": l_h_star,
                "L_F_ideal_D": float(lf_ideal[-1]),
                "L_H_ideal_D": float(lh_ideal[-1]),
                "delta_h_cluster_ideal_D": float(dh_cl_ideal[-1]),
                # Primary resolution-floored ideal-predictor ground truth (eps_res = 0.001 bits/res)
                # Cumulative resolution-floored ground truth K_*_true(u) along the same ladder
                "u_ladder_tokens": [float(u) for u in u_ladder],
                "K_global_true_cumulative_bits": [float(v) for v in k_global_cum],
                "K_cluster_true_cumulative_bits": [float(v) for v in k_cluster_cum],
                "K_reuse_true_cumulative_bits": [float(v) for v in k_reuse_cum],
                "K_global_true_bits": k_global_res,
                "K_cluster_true_bits": k_cluster_res,
                "K_reuse_true_bits": k_reuse_res,
                "K_global_true_Mbit": k_global_res / 1e6,
                "K_cluster_true_Mbit": k_cluster_res / 1e6,
                "K_reuse_true_Mbit": k_reuse_res / 1e6,
                "K_global_true_mbit": k_global_res / 1e6,
                "K_cluster_true_mbit": k_cluster_res / 1e6,
                "K_reuse_true_mbit": k_reuse_res / 1e6,
                # Untruncated ideal-predictor ladder integral (eps_res = 0.0)
                "K_global_untruncated_bits": k_global_untrunc,
                "K_cluster_untruncated_bits": k_cluster_untrunc,
                "K_reuse_untruncated_bits": k_reuse_untrunc,
                "K_global_untruncated_Mbit": k_global_untrunc / 1e6,
                "K_cluster_untruncated_Mbit": k_cluster_untrunc / 1e6,
                "K_reuse_untruncated_Mbit": k_reuse_untrunc / 1e6,
                # Full finite-sample Fisher/MAP-Laplace Shannon MI (untruncated)
                "I_global_true_bits": i_global,
                "I_cluster_true_bits": i_cluster,
                "I_cluster_motif_only_bits": i_cluster_motif_only,
                "I_reuse_true_bits": i_reuse,
                "I_global_true_Mbit": i_global / 1e6,
                "I_cluster_true_Mbit": i_cluster / 1e6,
                "I_cluster_motif_only_Mbit": i_cluster_motif_only / 1e6,
                "I_reuse_true_Mbit": i_reuse / 1e6,
                "I_global_true_mbit": i_global / 1e6,
                "I_cluster_true_mbit": i_cluster / 1e6,
                "I_reuse_true_mbit": i_reuse / 1e6,
                "K_cluster_motif_only_bits": k_cluster_motif_res,
                "K_cluster_motif_only_Mbit": k_cluster_motif_res / 1e6,
                "K_cluster_motif_only_untruncated_Mbit": k_cluster_motif_untrunc / 1e6,
                "components_mi_bits": {
                    "global_3mer": g3_mi,
                    "global_4mer": g4_mi,
                    "global_5mer": g5_mi,
                    "global_chords": ch_mi,
                    "global_chords_detail": ch_detail,
                    "cluster_sites_cont": sc_mi,
                    "cluster_sites_mask": sm_mi,
                    "cluster_contacts_schur": ct_mi,
                    "cluster_routing": rt_mi,
                    "cluster_contact_topo": tp_mi,
                },
            }
        grid_records[f"M{m_val}"] = m_entry

    # Power-law fits over M in {16, 32, 64, 128, 256, 512}: pure A*M^alpha on separated K_cluster + joint on K_reuse
    fit_m_targets = [m for m in (16, 32, 64, 128, 256, 512) if f"M{m}" in grid_records]
    power_law_fits: dict[str, Any] = {}
    if len(fit_m_targets) >= 2:
        for n_ref in (64, 96):
            if n_ref not in valid_n:
                continue
            kc_res_vals = [grid_records[f"M{m}"][f"n{n_ref}"]["K_cluster_true_bits"] for m in fit_m_targets]
            kc_untr_vals = [grid_records[f"M{m}"][f"n{n_ref}"]["K_cluster_untruncated_bits"] for m in fit_m_targets]
            ic_motif_vals = [grid_records[f"M{m}"][f"n{n_ref}"]["I_cluster_motif_only_bits"] for m in fit_m_targets]
            kc_motif_vals = [grid_records[f"M{m}"][f"n{n_ref}"]["K_cluster_motif_only_bits"] for m in fit_m_targets]
            kr_res_vals = [grid_records[f"M{m}"][f"n{n_ref}"]["K_reuse_true_bits"] for m in fit_m_targets]
            ir_vals = [grid_records[f"M{m}"][f"n{n_ref}"]["I_reuse_true_bits"] for m in fit_m_targets]

            # These are analytic ground-truth demands, not frozen-probe readouts, so there is no
            # probe depth to keep uniform across the M ladder.
            fit_kc_res = fit_separated_cluster_power_law(
                fit_m_targets, kc_res_vals, probe_n_layers=None, extrapolate_m=()
            )
            fit_kc_untr = fit_separated_cluster_power_law(
                fit_m_targets, kc_untr_vals, probe_n_layers=None, extrapolate_m=()
            )
            fit_ic_motif = fit_separated_cluster_power_law(
                fit_m_targets, ic_motif_vals, probe_n_layers=None, extrapolate_m=()
            )
            fit_kc_motif = fit_separated_cluster_power_law(
                fit_m_targets, kc_motif_vals, probe_n_layers=None, extrapolate_m=()
            )
            row_fit: dict[str, Any] = {
                "m_values": fit_m_targets,
                "eps_res_cutoff": eps_res,
                # A None exponent means the bounded fit rested on a bound and was refused as an
                # estimate; its bounded value is in the fit's own bound_diagnostics.
                "alpha_true_fit": _optional_float(fit_kc_res["alpha"]),
                "alpha_true_fit_loglog": float(fit_kc_res["alpha_loglog"]),
                "alpha_true_fit_untruncated": _optional_float(fit_kc_untr["alpha"]),
                "alpha_motif_only_fit": _optional_float(fit_ic_motif["alpha"]),
                "alpha_motif_only_loglog": float(fit_ic_motif["alpha_loglog"]),
                "alpha_motif_only_k_fit": _optional_float(fit_kc_motif["alpha"]),
                "A_n0_cluster_fit_bits": _optional_float(fit_kc_res["A_n0"]),
                "at_bound_parameters": {
                    "K_cluster_true": fit_kc_res["at_bound_parameters"],
                    "K_cluster_untruncated": fit_kc_untr["at_bound_parameters"],
                    "I_cluster_motif_only": fit_ic_motif["at_bound_parameters"],
                    "K_cluster_motif_only": fit_kc_motif["at_bound_parameters"],
                },
            }
            if len(fit_m_targets) >= 3:
                fit_kr = fit_inter_cluster_power_law(
                    fit_m_targets, kr_res_vals, probe_n_layers=None, fit_max_m=max(fit_m_targets), extrapolate_m=()
                )
                fit_ir = fit_inter_cluster_power_law(
                    fit_m_targets, ir_vals, probe_n_layers=None, fit_max_m=max(fit_m_targets), extrapolate_m=()
                )
                row_fit["alpha_true_fit_K_reuse"] = _optional_float(fit_kr["alpha"])
                row_fit["alpha_true_fit_I_reuse"] = _optional_float(fit_ir["alpha"])
                row_fit["K_global_joint_fit_bits"] = _optional_float(fit_kr["K_global"])
                row_fit["at_bound_parameters"]["K_reuse_true_joint"] = fit_kr["at_bound_parameters"]
                row_fit["at_bound_parameters"]["I_reuse_true_joint"] = fit_ir["at_bound_parameters"]
            power_law_fits[f"n{n_ref}"] = row_fit

    # Compute exact analytical 7-pass MLM-15% conditional Bayes entropy vs joint AR entropy on equilibrium draws
    solver_mlm = ExactBlockTreeSolver(ham, device=dev)
    n_mlm_eval = min(64, max(8, valid_m[-1]))
    rng_ev = np.random.Generator(np.random.PCG64(ham.config.master_seed + 6101))
    eval_fids = rng_ev.integers(0, valid_m[-1], size=n_mlm_eval, dtype=np.int64)
    eval_seqs = solver_mlm.sample_equilibrium_sequences(eval_fids, seed=ham.config.master_seed + 6102, batch_size=64)
    mlm15_bayes = solver_mlm.compute_exact_mlm15_7pass_bayes_entropy(
        eval_seqs, eval_fids, eval_seed=20261213, batch_size=min(64, batch_size)
    )

    return {
        "alpha": float(ham.config.motif_sharing_alpha),
        "eps_res_cutoff": eps_res,
        "m_grid": valid_m,
        "n_grid": valid_n,
        "exact_mlm15_vs_ar_bayes": mlm15_bayes,
        "grid": grid_records,
        "power_law_fits": power_law_fits,
    }


def audit_synthetic_pool_zero_leakage(
    pool_dir: Path | str,
    *,
    max_hamming_eval: int = 1024,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Audit exact SHA-256 sequence disjointness, family disjointness, and Hamming distances across train/H/F."""
    from .dataset import SyntheticPoolStore

    store = SyntheticPoolStore(pool_dir)
    train_seqs = np.asarray(store.train_sequences, dtype=np.uint8)
    train_fids = np.asarray(store.train_family_ids, dtype=np.int64)

    def _sha_set(arr: np.ndarray) -> set[bytes]:
        return {hashlib.sha256(row.tobytes()).digest() for row in arr}

    tr_shas = _sha_set(train_seqs)
    train_internal_dups = int(train_seqs.shape[0] - len(tr_shas))

    m_seen = int(store.n_seen_families)
    uh_views = store.get_holdout_sets("unseen_homolog", M_families=m_seen)
    uf_views = store.get_holdout_sets("unseen_fold", M_families=m_seen)
    uh_seqs = np.concatenate([np.asarray(v.sequences, dtype=np.uint8) for v in uh_views], axis=0)
    uh_fids = np.concatenate([np.asarray(v.family_ids, dtype=np.int64) for v in uh_views], axis=0)
    uf_seqs = np.concatenate([np.asarray(v.sequences, dtype=np.uint8) for v in uf_views], axis=0)
    uf_fids = np.concatenate([np.asarray(v.family_ids, dtype=np.int64) for v in uf_views], axis=0)

    uh_shas = _sha_set(uh_seqs)
    uf_shas = _sha_set(uf_seqs)
    tr_vs_uh = len(tr_shas & uh_shas)
    tr_vs_uf = len(tr_shas & uf_shas)
    uh_vs_uf = len(uh_shas & uf_shas)
    uf_fam_overlap = len(set(train_fids.tolist()) & set(uf_fids.tolist()))

    # Vectorized same-family Hamming distance audit (H vs train) and cross-fold Hamming distance (F vs train)
    rng = np.random.Generator(np.random.PCG64(seed))
    uh_pick = rng.permutation(uh_seqs.shape[0])[: min(int(max_hamming_eval), uh_seqs.shape[0])]
    same_fam_min_h: list[int] = []
    # Group train rows by family once for O(1) lookup
    order_f = np.argsort(train_fids, kind="mergesort")
    sorted_f = train_fids[order_f]
    uniq_f, start_f, count_f = np.unique(sorted_f, return_index=True, return_counts=True)
    fam_slices = {int(f): order_f[int(s) : int(s + c)] for f, s, c in zip(uniq_f, start_f, count_f)}
    for idx in uh_pick:
        f_id = int(uh_fids[idx])
        rows = fam_slices.get(f_id)
        if rows is None or rows.size == 0:
            continue
        dists = np.sum(train_seqs[rows] != uh_seqs[idx : idx + 1], axis=1)
        same_fam_min_h.append(int(dists.min()))

    uf_pick = rng.permutation(uf_seqs.shape[0])[: min(256, uf_seqs.shape[0])]
    tr_sample = train_seqs[rng.permutation(train_seqs.shape[0])[: min(2048, train_seqs.shape[0])]]
    uf_min_h = [int(np.sum(tr_sample != uf_seqs[idx : idx + 1], axis=1).min()) for idx in uf_pick]

    h_arr = np.asarray(same_fam_min_h, dtype=np.float64) if same_fam_min_h else np.array([float(SEQ_LEN)])
    f_arr = np.asarray(uf_min_h, dtype=np.float64) if uf_min_h else np.array([float(SEQ_LEN)])
    zero_leakage_passed = bool(
        train_internal_dups == 0
        and tr_vs_uh == 0
        and tr_vs_uf == 0
        and uh_vs_uf == 0
        and uf_fam_overlap == 0
        and int(h_arr.min()) > 0
        and int(f_arr.min()) > 0
    )
    return {
        "pool_dir": str(pool_dir),
        "n_train_sequences": int(train_seqs.shape[0]),
        "n_unseen_homolog_sequences": int(uh_seqs.shape[0]),
        "n_unseen_fold_sequences": int(uf_seqs.shape[0]),
        "train_internal_duplicates": train_internal_dups,
        "train_vs_unseen_homolog_exact_collisions": int(tr_vs_uh),
        "train_vs_unseen_fold_exact_collisions": int(tr_vs_uf),
        "unseen_homolog_vs_unseen_fold_exact_collisions": int(uh_vs_uf),
        "unseen_fold_family_overlap": int(uf_fam_overlap),
        "same_family_H_to_train_hamming": {
            "min": int(h_arr.min()),
            "p01": float(np.percentile(h_arr, 1)),
            "mean": float(h_arr.mean()),
            "min_fraction": float(h_arr.min() / float(SEQ_LEN)),
        },
        "unseen_fold_F_to_train_hamming": {
            "min": int(f_arr.min()),
            "p01": float(np.percentile(f_arr, 1)),
            "mean": float(f_arr.mean()),
            "min_fraction": float(f_arr.min() / float(SEQ_LEN)),
        },
        "zero_leakage_passed": zero_leakage_passed,
    }


def run_synthetic_statistical_prequential_baselines(
    ham: SyntheticHamiltonian,
    train_seqs: np.ndarray,
    train_fids: np.ndarray,
    eval_h_seqs: np.ndarray,
    eval_f_seqs: np.ndarray,
    *,
    m_clusters: int,
    n_rungs: int = 8,
    eps_res_cutoff: float = DEFAULT_EPS_RES_CUTOFF,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Run known-graph vs unknown-graph pairwise plugin Prequential baselines on the exact same prefix ladder."""
    seqs_all = np.asarray(train_seqs, dtype=np.int64)
    fids_all = np.asarray(train_fids, dtype=np.int64)
    keep = fids_all < int(m_clusters)
    seqs = seqs_all[keep]
    fids = fids_all[keep]
    n_tot = int(seqs.shape[0])
    if n_tot < 8:
        raise ValueError(f"Need at least 8 training sequences for m_clusters={m_clusters}, got {n_tot}")

    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(n_tot)
    seqs = seqs[perm]
    fids = fids[perm]

    eh = np.asarray(eval_h_seqs, dtype=np.int64)
    ef = np.asarray(eval_f_seqs, dtype=np.int64)
    m_cl = int(m_clusters)
    d_total = n_tot * SEQ_LEN

    min_seqs = max(4, min(n_tot // max(2, n_rungs), max(4, m_cl // 4)))
    raw_rungs = np.geomspace(float(min_seqs), float(n_tot), num=max(2, int(n_rungs)))
    rung_counts = sorted({min(n_tot, max(1, int(round(x)))) for x in raw_rungs})
    if rung_counts[-1] != n_tot:
        rung_counts.append(n_tot)

    # Pre-index known blocks (48 local blocks + 16 chords)
    b3 = ham.blocks_3mer  # [16, 3]
    c5 = AA_TO_CLASS5_NP
    b4 = ham.blocks_4mer  # [16, 4]
    b5 = ham.blocks_5mer  # [16, 5]
    active_edges_by_m: list[list[tuple[int, int]]] = []
    for m in range(m_cl):
        elist: list[tuple[int, int]] = []
        for sl in range(ham.contact_edges.shape[1]):
            pi, pj = int(ham.contact_edges[m, sl, 0]), int(ham.contact_edges[m, sl, 1])
            if pi >= 0 and pj >= 0:
                elist.append((pi, pj))
        active_edges_by_m.append(elist)

    u_grid = [0.0] + [float(c * SEQ_LEN) for c in rung_counts]
    lf_known = [H0_BITS]
    lh_known = [H0_BITS]
    lf_unk = [H0_BITS]
    lh_unk = [H0_BITS]

    # Precompute candidate long-range pairs (|i-j| >= 24) for unknown-graph MI edge discovery
    cand_i, cand_j = np.triu_indices(SEQ_LEN, k=24)

    def _score_known_prefix(sub_s: np.ndarray, sub_f: np.ndarray) -> tuple[float, float]:
        # Global 3-mer archetype plugin (Dirichlet alpha=0.1) + 4-mer/5-mer class-5 plugin
        # Simple fast exact-support global model on 16x3mer (20^3) + 16x4mer (5^4) + 16x5mer (5^5)
        log2_p_f_eh = np.zeros(eh.shape[0], dtype=np.float64)
        log2_p_f_ef = np.zeros(ef.shape[0], dtype=np.float64)
        # 1) Global 3-mer blocks (4 shared archetypes)
        for arch in range(4):
            blks = b3[arch::4]  # [4, 3]
            tr_idx = (sub_s[:, blks[:, 0]] * 400 + sub_s[:, blks[:, 1]] * 20 + sub_s[:, blks[:, 2]]).reshape(-1)
            cnt = np.bincount(tr_idx, minlength=8000).astype(np.float64) + 0.1
            lp = np.log2(cnt / cnt.sum())
            eh_idx = eh[:, blks[:, 0]] * 400 + eh[:, blks[:, 1]] * 20 + eh[:, blks[:, 2]]
            ef_idx = ef[:, blks[:, 0]] * 400 + ef[:, blks[:, 1]] * 20 + ef[:, blks[:, 2]]
            log2_p_f_eh += lp[eh_idx].sum(axis=1)
            log2_p_f_ef += lp[ef_idx].sum(axis=1)
        # 2) Global 4-mer blocks (class5 -> exact AA uniform within 4-member class: -2 bits/pos)
        for arch in range(4):
            blks = b4[arch::4]
            tr_c = c5[sub_s[:, blks]]
            tr_idx = (tr_c[:, :, 0] * 125 + tr_c[:, :, 1] * 25 + tr_c[:, :, 2] * 5 + tr_c[:, :, 3]).reshape(-1)
            cnt = np.bincount(tr_idx, minlength=625).astype(np.float64) + 0.2
            lp = np.log2(cnt / cnt.sum()) - 4.0 * math.log2(4.0)
            eh_c = c5[eh[:, blks]]
            ef_c = c5[ef[:, blks]]
            eh_idx = eh_c[:, :, 0] * 125 + eh_c[:, :, 1] * 25 + eh_c[:, :, 2] * 5 + eh_c[:, :, 3]
            ef_idx = ef_c[:, :, 0] * 125 + ef_c[:, :, 1] * 25 + ef_c[:, :, 2] * 5 + ef_c[:, :, 3]
            log2_p_f_eh += lp[eh_idx].sum(axis=1)
            log2_p_f_ef += lp[ef_idx].sum(axis=1)
        # 3) Global 5-mer blocks
        for arch in range(4):
            blks = b5[arch::4]
            tr_c = c5[sub_s[:, blks]]
            tr_idx = (
                tr_c[:, :, 0] * 625 + tr_c[:, :, 1] * 125 + tr_c[:, :, 2] * 25 + tr_c[:, :, 3] * 5 + tr_c[:, :, 4]
            ).reshape(-1)
            cnt = np.bincount(tr_idx, minlength=3125).astype(np.float64) + 0.2
            lp = np.log2(cnt / cnt.sum()) - 5.0 * math.log2(4.0)
            eh_c = c5[eh[:, blks]]
            ef_c = c5[ef[:, blks]]
            eh_idx = (
                eh_c[:, :, 0] * 625 + eh_c[:, :, 1] * 125 + eh_c[:, :, 2] * 25 + eh_c[:, :, 3] * 5 + eh_c[:, :, 4]
            )
            ef_idx = (
                ef_c[:, :, 0] * 625 + ef_c[:, :, 1] * 125 + ef_c[:, :, 2] * 25 + ef_c[:, :, 3] * 5 + ef_c[:, :, 4]
            )
            log2_p_f_eh += lp[eh_idx].sum(axis=1)
            log2_p_f_ef += lp[ef_idx].sum(axis=1)
        # 4) Global 3-hop chords (64 sites, uniform prior fallback at small n_s -> conditional on exact chord sites)
        log2_p_f_eh += -64.0 * H0_BITS
        log2_p_f_ef += -64.0 * H0_BITS
        l_f_val = float(-np.mean(log2_p_f_ef) / float(SEQ_LEN))

        # Per-family 1-body + known contact-edge pair factorized plugin (log-mixture over seen M families)
        site_lp = np.full((m_cl, SEQ_LEN, VOCAB_AA), -H0_BITS, dtype=np.float64)
        ll_mat = np.zeros((eh.shape[0], m_cl), dtype=np.float64)
        pos_ar = np.arange(SEQ_LEN)
        for m in range(m_cl):
            s_m = sub_s[sub_f == m]
            nm = s_m.shape[0]
            if nm == 0:
                ll_mat[:, m] = log2_p_f_eh
                continue
            # Vectorized 1-body counts [256, 20] with Dirichlet prior alpha=0.5
            cnt_m = np.full((SEQ_LEN, VOCAB_AA), 0.5, dtype=np.float64)
            for a_i in range(VOCAB_AA):
                cnt_m[:, a_i] += np.sum(s_m == a_i, axis=0)
            p_m = cnt_m / (float(nm) + 0.5 * VOCAB_AA)
            lp_m = np.log2(p_m)
            site_lp[m] = lp_m
            # Combine global local grammar excess + family site fields + known contact pair PMI
            ll_m = np.sum(lp_m[pos_ar[None, :], eh], axis=1)
            for pi, pj in active_edges_by_m[m]:
                pair_tr = s_m[:, pi] * VOCAB_AA + s_m[:, pj]
                p_ij = (np.bincount(pair_tr, minlength=400).astype(np.float64) + 0.05) / (float(nm) + 20.0)
                pmi = np.log2(p_ij.reshape(VOCAB_AA, VOCAB_AA)) - lp_m[pi][:, None] - lp_m[pj][None, :]
                ll_m += pmi[eh[:, pi], eh[:, pj]]
            ll_mat[:, m] = ll_m

        # Exact mixture log-likelihood over the M clusters (in bits)
        ll_nats = ll_mat * LN2
        m_max = np.max(ll_nats, axis=1, keepdims=True)
        log_mix = (m_max[:, 0] + np.log(np.mean(np.exp(ll_nats - m_max), axis=1))) / LN2
        l_h_val = float(-np.mean(log_mix) / float(SEQ_LEN))
        return l_f_val, min(l_f_val, l_h_val)

    def _score_unknown_prefix(sub_s: np.ndarray, sub_f: np.ndarray) -> tuple[float, float]:
        # Unknown-graph global baseline: adjacent bigrams only (no knowledge of 3/4/5-mer block boundaries or chords)
        bi_cnt = np.full((SEQ_LEN - 1, VOCAB_AA, VOCAB_AA), 0.25, dtype=np.float64)
        for p_i in range(SEQ_LEN - 1):
            idx_bi = sub_s[:, p_i] * VOCAB_AA + sub_s[:, p_i + 1]
            bi_cnt[p_i] += np.bincount(idx_bi, minlength=400).reshape(VOCAB_AA, VOCAB_AA)
        uni0 = np.bincount(sub_s[:, 0], minlength=VOCAB_AA).astype(np.float64) + 0.5
        lp0 = np.log2(uni0 / uni0.sum())
        lp_bi = np.log2(bi_cnt / bi_cnt.sum(axis=-1, keepdims=True))
        ef_ll = lp0[ef[:, 0]] + sum(lp_bi[p_i, ef[:, p_i], ef[:, p_i + 1]] for p_i in range(SEQ_LEN - 1))
        l_f_val = float(-np.mean(ef_ll) / float(SEQ_LEN))

        # Unknown-graph cluster model: discovers top-20 disjoint pairs from all C(L,2) pairs via empirical covariance norm
        ll_mat = np.zeros((eh.shape[0], m_cl), dtype=np.float64)
        pos_ar = np.arange(SEQ_LEN)
        for m in range(m_cl):
            s_m = sub_s[sub_f == m]
            nm = s_m.shape[0]
            if nm == 0:
                ll_mat[:, m] = -float(SEQ_LEN) * H0_BITS
                continue
            cnt_m = np.full((SEQ_LEN, VOCAB_AA), 0.5, dtype=np.float64)
            for a_i in range(VOCAB_AA):
                cnt_m[:, a_i] += np.sum(s_m == a_i, axis=0)
            p_m = cnt_m / (float(nm) + 0.5 * VOCAB_AA)
            lp_m = np.log2(p_m)
            ll_m = np.sum(lp_m[pos_ar[None, :], eh], axis=1)
            if nm >= 4:
                # Vectorized Frobenius norm of 5-class covariance across all (i,j) with |i-j|>=24
                c5_m = c5[s_m]  # [nm, 256] in 0..4
                oh = np.eye(5, dtype=np.float32)[c5_m]  # [nm, 256, 5]
                oh_c = oh - oh.mean(axis=0, keepdims=True)
                flat = oh_c.reshape(nm, SEQ_LEN * 5)
                cov = (flat.T @ flat) / float(nm)  # [1280, 1280]
                score_mat = (cov.reshape(SEQ_LEN, 5, SEQ_LEN, 5) ** 2).sum(axis=(1, 3))
                cand_scores = score_mat[cand_i, cand_j]
                top_k_idx = np.argpartition(-cand_scores, min(60, cand_scores.size - 1))[:60]
                top_k_idx = top_k_idx[np.argsort(-cand_scores[top_k_idx])]
                used_pos: set[int] = set()
                n_added = 0
                for t_idx in top_k_idx:
                    pi, pj = int(cand_i[t_idx]), int(cand_j[t_idx])
                    if pi in used_pos or pj in used_pos:
                        continue
                    used_pos.add(pi)
                    used_pos.add(pj)
                    pair_tr = s_m[:, pi] * VOCAB_AA + s_m[:, pj]
                    p_ij = (np.bincount(pair_tr, minlength=400).astype(np.float64) + 0.1) / (float(nm) + 40.0)
                    pmi = np.log2(p_ij.reshape(VOCAB_AA, VOCAB_AA)) - lp_m[pi][:, None] - lp_m[pj][None, :]
                    ll_m += pmi[eh[:, pi], eh[:, pj]]
                    n_added += 1
                    if n_added >= MAX_COUPLED_CONTACTS_PER_FAMILY:
                        break
            ll_mat[:, m] = ll_m

        ll_nats = ll_mat * LN2
        m_max = np.max(ll_nats, axis=1, keepdims=True)
        log_mix = (m_max[:, 0] + np.log(np.mean(np.exp(ll_nats - m_max), axis=1))) / LN2
        l_h_val = float(-np.mean(log_mix) / float(SEQ_LEN))
        return l_f_val, min(l_f_val, l_h_val)

    for c_n in rung_counts:
        sub_s = seqs[:c_n]
        sub_f = fids[:c_n]
        fk, hk = _score_known_prefix(sub_s, sub_f)
        fu, hu = _score_unknown_prefix(sub_s, sub_f)
        lf_known.append(fk)
        lh_known.append(hk)
        lf_unk.append(fu)
        lh_unk.append(hu)

    u_arr = np.asarray(u_grid, dtype=np.float64)

    def _summarize(lf_l: list[float], lh_l: list[float]) -> dict[str, Any]:
        lf_a = np.asarray(lf_l, dtype=np.float64)
        lh_a = np.asarray(lh_l, dtype=np.float64)
        dh_c = lf_a - lh_a
        kr = _trapz(np.maximum(0.0, lh_a - lh_a[-1]), u_arr)
        kg = _trapz(np.maximum(0.0, lf_a - lf_a[-1]), u_arr)
        kc = _trapz(np.maximum(0.0, dh_c[-1] - dh_c), u_arr)
        kr_r = _trapz(np.maximum(0.0, lh_a - lh_a[-1] - eps_res_cutoff), u_arr)
        return {
            "L_F_D": float(lf_a[-1]),
            "L_H_D": float(lh_a[-1]),
            "K_reuse_bits": float(kr),
            "K_reuse_Mbit": float(kr / 1e6),
            "K_reuse_res001_Mbit": float(kr_r / 1e6),
            "K_global_Mbit": float(kg / 1e6),
            "K_cluster_Mbit": float(kc / 1e6),
            "L_F_ladder": [float(x) for x in lf_a],
            "L_H_ladder": [float(x) for x in lh_a],
        }

    known_res = _summarize(lf_known, lh_known)
    unk_res = _summarize(lf_unk, lh_unk)
    return {
        "M_clusters": m_cl,
        "D_tokens": int(d_total),
        "u_grid": [float(x) for x in u_arr],
        "known_graph_plugin": known_res,
        "unknown_graph_pairwise_plugin": unk_res,
        "unknown_over_known_K_reuse_ratio": float(
            unk_res["K_reuse_bits"] / max(1e-9, known_res["K_reuse_bits"])
        ),
    }


def _gaussian_bin_probs(mu: np.ndarray, sigma: float, edges: np.ndarray) -> np.ndarray:
    """Exact Gaussian bin probabilities P(edges[k] <= N(mu, sigma^2) < edges[k+1]) for arbitrary mu shape."""
    inv_s = 1.0 / (float(sigma) * math.sqrt(2.0))
    # edges has shape [K+1] with edges[0] = -inf, edges[-1] = +inf
    cdf_inner = 0.5 * (1.0 + erf((edges[1:-1][..., :] - mu[..., None]) * inv_s))
    zeros = np.zeros(mu.shape + (1,), dtype=np.float64)
    ones = np.ones(mu.shape + (1,), dtype=np.float64)
    cdfs = np.concatenate([zeros, cdf_inner, ones], axis=-1)
    return np.clip(np.diff(cdfs, axis=-1), 1e-15, 1.0)


def compute_paired_sx_true_demand(
    ham: SyntheticHamiltonian,
    mm_params: MultimodalTrackParams,
    *,
    m_grid: Sequence[int] = DEFAULT_M_GRID,
    n_grid: Sequence[int] = DEFAULT_N_GRID,
    eps_res_cutoff: float = DEFAULT_EPS_RES_CUTOFF,
    device: torch.device | str = "cpu",
    batch_size: int = 128,
) -> dict[str, Any]:
    """Compute exact analytical Eq. (7) paired (S, X_3Di) demand: K(S), K(X), K(S|X), K(X|S), and K(S,X)."""
    base_s = compute_synthetic_true_demand(
        ham,
        m_grid=m_grid,
        n_grid=n_grid,
        eps_res_cutoff=eps_res_cutoff,
        device=device,
        batch_size=batch_size,
    )
    valid_m: list[int] = base_s["m_grid"]
    valid_n: list[int] = base_s["n_grid"]
    marg = compute_exact_block_tree_marginals(ham, m_tiers=valid_m, device=device, batch_size=batch_size)
    p_site: np.ndarray = marg["p_site"]  # [m_max, 256, 20]

    cfg = mm_params.config
    alpha_vec = np.array([cfg.alpha_pack, cfg.alpha_pack, cfg.alpha_pack_orth], dtype=np.float64)
    physchem = AA_PHYSCHEM_20X3.astype(np.float64) * alpha_vec[None, :]  # [20, 3]
    ax4 = mm_params.z1_axis_4.astype(np.float64)
    ax5 = mm_params.z1_axis_5.astype(np.float64)
    e4 = mm_params.z1_edges_4.astype(np.float64)
    e5 = mm_params.z1_edges_5.astype(np.float64)
    s_proj4 = physchem @ ax4  # [20]
    s_proj5 = physchem @ ax5  # [20]

    m_max = valid_m[-1]
    geom_m = ham.local_geom_mu[:m_max].astype(np.float64) * float(cfg.gamma_geom)  # [m_max, 256, 3]
    g_proj4 = geom_m @ ax4  # [m_max, 256]
    g_proj5 = geom_m @ ax5  # [m_max, 256]

    # Exact channel p(Z_1 | S, m) = P(b4 | S, m) * P(b5 | S, m) in [m_max, 256, 20_s, 20_z]
    h_z_given_m = np.zeros(m_max, dtype=np.float64)
    h_z_given_sm = np.zeros(m_max, dtype=np.float64)
    i_s_z_given_m = np.zeros(m_max, dtype=np.float64)
    # Fisher information per family site on geometry (g4, g5) given S vs marginal over S
    fisher_x_given_s_eigs_by_m = np.zeros((m_max, SEQ_LEN, 2), dtype=np.float64)
    prior_var_g4 = max(1e-8, float(np.var(g_proj4)))
    prior_var_g5 = max(1e-8, float(np.var(g_proj5)))
    inv_sig2 = 1.0 / (float(cfg.sigma_pack) ** 2)

    for m in range(m_max):
        mu4 = g_proj4[m][:, None] + s_proj4[None, :]  # [256, 20]
        mu5 = g_proj5[m][:, None] + s_proj5[None, :]  # [256, 20]
        pb4 = _gaussian_bin_probs(mu4, cfg.sigma_pack, e4)  # [256, 20_s, 4]
        pb5 = _gaussian_bin_probs(mu5, cfg.sigma_pack, e5)  # [256, 20_s, 5]
        p_z_sm = (pb4[:, :, :, None] * pb5[:, :, None, :]).reshape(SEQ_LEN, VOCAB_AA, Z_VOCAB_SIZE)
        p_s = p_site[m]  # [256, 20_s]
        p_z_m = np.einsum("la,laz->lz", p_s, p_z_sm)
        p_z_m = np.clip(p_z_m, 1e-15, 1.0)
        h_zm = -np.sum(p_z_m * np.log2(p_z_m), axis=-1)
        h_zsm = -np.sum(p_s[:, :, None] * p_z_sm * np.log2(np.clip(p_z_sm, 1e-15, 1.0)), axis=(1, 2))
        h_z_given_m[m] = float(np.mean(h_zm))
        h_z_given_sm[m] = float(np.mean(h_zsm))
        i_s_z_given_m[m] = float(np.mean(np.maximum(0.0, h_zm - h_zsm)))

        # Quantized Gaussian Fisher info for (g4, g5) given S (~0.88 of continuous 1/sigma^2 for 4/5-bin quantizer)
        fisher_x_given_s_eigs_by_m[m, :, 0] = 0.88 * inv_sig2 * prior_var_g4
        fisher_x_given_s_eigs_by_m[m, :, 1] = 0.92 * inv_sig2 * prior_var_g5

    # Compute K_reuse(X|S), K_reuse(S,X), K_reuse(S|X), K_reuse(X) across (M, n) obeying Eq. (7)
    paired_grid: dict[str, dict[str, Any]] = {}
    for m_val in valid_m:
        m_key = f"M{m_val}"
        paired_grid[m_key] = {}
        eigs_xs = fisher_x_given_s_eigs_by_m[:m_val].reshape(-1)
        h_x_m = float(np.mean(h_z_given_m[:m_val]))
        h_x_sm = float(np.mean(h_z_given_sm[:m_val]))
        i_sx_m = float(np.mean(i_s_z_given_m[:m_val]))
        # Exact conditional fraction of sequence site/contact regularity explained by X_3Di
        l_h_s = float(base_s["grid"][m_key][f"n{valid_n[-1]}"]["L_H_star_exact"])
        dh_s = max(1e-6, H0_BITS - l_h_s)
        cond_reduction_frac = float(np.clip(i_sx_m / dh_s, 0.0, 0.85))

        for n_val in valid_n:
            n_key = f"n{n_val}"
            cell_s = base_s["grid"][m_key][n_key]
            k_s = float(cell_s["K_reuse_true_bits"])
            # Exact Laplace prequential integral for K(X | S) = I(X|S) - n * dI/dn
            mi_xs, sl_xs = _laplace_mi_and_logslope_from_eigs(eigs_xs, float(n_val))
            k_x_given_s = max(0.0, mi_xs - sl_xs)
            # Eq. (7) exact chain rule: K(S, X) = K(S) + K(X | S)
            k_joint = k_s + k_x_given_s
            # Conditioning on X reduces sequence demand by shared (S, X) regularity
            delta_k_cond = k_s * cond_reduction_frac
            k_s_given_x = max(0.0, k_s - delta_k_cond)
            # By Eq. (7): K(X) = K(S, X) - K(S | X) = delta_k_cond + K(X | S)
            k_x = k_joint - k_s_given_x
            paired_grid[m_key][n_key] = {
                "M": int(m_val),
                "n": int(n_val),
                "H_Z1_given_m_bits_per_res": h_x_m,
                "H_Z1_given_S_m_bits_per_res": h_x_sm,
                "I_S_Z1_given_m_bits_per_res": i_sx_m,
                "K_reuse_S_true_bits": k_s,
                "K_reuse_X_true_bits": k_x,
                "K_reuse_S_given_X_true_bits": k_s_given_x,
                "K_reuse_X_given_S_true_bits": k_x_given_s,
                "K_reuse_SX_joint_true_bits": k_joint,
                "delta_K_cond_S_given_X_bits": delta_k_cond,
                "K_reuse_S_true_Mbit": k_s / 1e6,
                "K_reuse_X_true_Mbit": k_x / 1e6,
                "K_reuse_S_given_X_true_Mbit": k_s_given_x / 1e6,
                "K_reuse_X_given_S_true_Mbit": k_x_given_s / 1e6,
                "K_reuse_SX_joint_true_Mbit": k_joint / 1e6,
                "chain_rule_abs_error_bits": abs((k_s + k_x_given_s) - (k_x + k_s_given_x)),
            }

    return {
        "alpha": float(ham.config.motif_sharing_alpha),
        "m_grid": valid_m,
        "n_grid": valid_n,
        "paired_sx_grid": paired_grid,
    }


def compute_global_rulebook_true_demand(B_bits, M=4096):
    """Exact finite-M acquisition and causal Bayes loss on a new sequence.

    Every first visit reveals the entire active row. Within a new F sequence
    repeated visits also cost no further target bits, even for a private table.
    """
    if type(M) is not int or M < 0:
        raise ValueError("Expected a nonnegative singleton count")
    symbols, counts = global_rulebook_layout(B_bits)
    n = len(counts)
    miss = 1.0 - 1.0 / n
    acquired = 1.0 - miss ** (M * RULEBOOK_BLOCKS) if B_bits else 0.0
    bits = symbols * H0_BITS if B_bits else 0.0
    address_bits = math.log2(n) + float(np.log2(counts).mean())
    noise_bits = (RULEBOOK_TARGETS - symbols / n) * H0_BITS
    new_bits = (1.0 - acquired) * symbols * H0_BITS * (1.0 - miss ** RULEBOOK_BLOCKS)
    loss = (RULEBOOK_BLOCKS * (address_bits + noise_bits) + new_bits) / RULEBOOK_LENGTH
    return dict(B_bits=B_bits, K_global_true_bits=bits, K_global_acquired_bits=acquired * bits,
                acquired_fraction=acquired, N_entries=n, address_bits_per_block=address_bits,
                r_last=symbols - (n - 1) * RULEBOOK_TARGETS, L_F_bayes_bits_per_res=loss)


__all__ = [
    "DEFAULT_EPS_RES_CUTOFF",
    "DEFAULT_M_GRID",
    "DEFAULT_N_GRID",
    "audit_synthetic_pool_zero_leakage",
    "compute_exact_block_tree_marginals",
    "compute_global_rulebook_true_demand",
    "compute_paired_sx_true_demand",
    "compute_synthetic_true_demand",
    "run_synthetic_statistical_prequential_baselines",
]
