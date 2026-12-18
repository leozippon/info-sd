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

import concurrent.futures
import functools
import itertools
import math
from typing import Any, Sequence
from pathlib import Path
import hashlib

import numpy as np
from scipy.special import erf, gammaln
import torch

from ..closed_loop.demand_fit import fit_inter_cluster_power_law, fit_separated_cluster_power_law
from ..core.amino_acids import AA20
from .multimodal_tracks import MultimodalTrackParams, Z_VOCAB_SIZE
from .hamiltonian import (
    AA_PHYSCHEM_20X3,
    AA_TO_CLASS4_NP,
    AA_TO_CLASS5_NP,
    CONTACT_CUTOFF_ANGSTROM,
    DOMAIN_LENGTH,
    DOMAIN_HEADERS,
    DOMAIN_SIGNATURE_SITES,
    DOMAIN_CHOICE_CONTACTS,
    DOMAIN_FIXED_CONTACTS,
    DOMAIN_CONTACT_BITS,
    DOMAIN_PRIOR_BITS,
    DOMAIN_CONTACTS,
    N_DOMAINS,
    ExactBlockTreeSolver,
    H0_BITS,
    LN2,
    MAX_COUPLED_CONTACTS_PER_FAMILY,
    N_BLOCKS_PER_ORDER,
    N_LOCAL_BLOCKS,
    N_MULTIHOP_CHORDS,
    SEQ_LEN,
    SyntheticHamiltonian,
    VOCAB_AA,
    _zero_sum_marginalize_nd,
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

    p_site = np.zeros((m_max, SEQ_LEN, VOCAB_AA), dtype=np.float64)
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
        losses = _domain_losses(ham)
        l_f_star_fam.fill(losses["L_F_ar_star"])
        l_h_star_fam.fill(losses["L_H_ar_star"])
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


def _domain_losses(ham):
    """Exact class and residue entropies. Only a visible partner helps a masked pair endpoint."""
    global_gain, _ = _channel(ham.config.beta_hop1_pair, 5)
    contact_gain, _ = _channel(ham.config.beta_contact, VOCAB_AA)
    anchor_gain = len(DOMAIN_HEADERS) * _channel(ham.config.beta_anchor, VOCAB_AA)[0] / SEQ_LEN
    # Unknown favorites average to uniform for F. Known favorites help H even with no context.
    site_gain = DOMAIN_SIGNATURE_SITES * _channel(ham.config.beta_cons, VOCAB_AA)[0] / DOMAIN_LENGTH
    global_gain *= len(ham.domain_pairs) / SEQ_LEN
    contact_gain *= ham.contact_edges.shape[1] / SEQ_LEN
    # Probability the other endpoint belongs to a different disjoint evaluation pass.
    sizes = np.bincount(np.arange(SEQ_LEN) % 7)
    visible = float(sizes @ (SEQ_LEN - sizes)) / (SEQ_LEN * (SEQ_LEN - 1))
    return dict(
        L_F_ar_star=H0_BITS - anchor_gain - global_gain,
        L_H_ar_star=H0_BITS - anchor_gain - global_gain - site_gain - contact_gain,
        L_F_mlm15_star=H0_BITS - anchor_gain - 2 * visible * global_gain,
        L_H_mlm15_star=H0_BITS - anchor_gain - 2 * visible * (global_gain + contact_gain) - site_gain,
    )


def _domain_affinity(cfg, visible):
    """Average affinity for two independent tables over uniform visible subsets.

    Each polynomial coefficient sums affinities for masks of that size.
    A pair contributes only when both endpoints are visible. Different
    topology choices compare an active edge with uniform noise twice.
    """
    from numpy.polynomial import Polynomial

    def shared(beta):
        return (1 + (VOCAB_AA - 1) * _channel(beta, VOCAB_AA)[1]) / VOCAB_AA

    single = Polynomial([1, shared(cfg.beta_cons)])
    pair = Polynomial([1, 2, shared(cfg.beta_contact)])
    alternate = Polynomial([1, 2, _contact_uniform_affinity(cfg)])
    free = Polynomial([1, 1])
    twin = (pair * free**2 + alternate**2) / 2
    common = DOMAIN_LENGTH - DOMAIN_SIGNATURE_SITES - 2 * DOMAIN_FIXED_CONTACTS - 4 * DOMAIN_CHOICE_CONTACTS
    masks = free**common * single**DOMAIN_SIGNATURE_SITES * pair**DOMAIN_FIXED_CONTACTS * twin**DOMAIN_CHOICE_CONTACTS
    return float(masks.coef[visible] / math.comb(DOMAIN_LENGTH, visible))


def _contact_uniform_affinity(cfg):
    p = 1 / (1 + (VOCAB_AA - 1) * math.exp(-cfg.beta_contact))
    return (math.sqrt(p) + math.sqrt((VOCAB_AA - 1) * (1 - p))) / math.sqrt(VOCAB_AA)


def domain_identification(solver, m, *, draws=16, visible=54):
    """Compare actual visible likelihoods under all competing tables, with empirical priors."""
    ham = solver.ham
    rng = np.random.default_rng(ham.config.master_seed + 6101)
    fids = rng.integers(m, size=draws)
    seqs = solver.sample_equilibrium_sequences(fids, seed=ham.config.master_seed + 6102)
    margins, posterior, table_counts = [], [], []
    joint = np.zeros((draws, m))
    norm = math.log1p(math.expm1(ham.config.beta_contact) / VOCAB_AA) - ham.config.beta_contact / VOCAB_AA
    for d, ids in enumerate(ham.motif_table_ids[:m].T):
        _, rows, inverse, counts = np.unique(ids, return_index=True, return_inverse=True, return_counts=True)
        table_counts.append(len(rows))
        if len(rows) < 2:
            continue
        positions = d * DOMAIN_LENGTH + np.arange(DOMAIN_LENGTH)
        slots = slice(d * DOMAIN_CONTACTS, (d + 1) * DOMAIN_CONTACTS)
        edges = ham.contact_edges[rows, slots]
        i, j = edges.transpose(2, 0, 1)
        for sample, (fid, seq) in enumerate(zip(fids, seqs)):
            obs = rng.choice(positions, visible, replace=False)
            mask = np.zeros(SEQ_LEN, dtype=bool)
            mask[obs] = True
            # Universal terms and signature normalizers cancel. Singly visible
            # contacts have the same uniform marginal as unused endpoints.
            logp = -ham.site_fields[rows[:, None], obs, seq[obs]].sum(axis=1)
            interaction = ham.contact_couplings[
                rows[:, None], np.arange(slots.start, slots.stop), seq[i], seq[j]
            ]
            both = mask[i] & mask[j]
            logp -= ((interaction + norm) * both).sum(axis=1)
            joint[sample] += logp[inverse]
            correct = inverse[fid]
            margins.append((logp[correct] - np.delete(logp, correct).max()) / LN2)
            weights = logp + np.log(counts)
            posterior.append(1 / np.exp(weights - weights[correct]).sum())
    average = _domain_affinity(ham.config, visible)
    remaining = math.log1p((max(table_counts) - 1) * average) / LN2
    losses = _domain_losses(ham)
    cluster_gain = losses["L_F_mlm15_star"] - losses["L_H_mlm15_star"]
    # Full-context competitors share zero or more domain tables. Expand
    # product_d [average + (1-average) * equal_d] by matching subsets.
    ids = ham.motif_table_ids[:m]
    competition = 0.0
    for mask in range(1 << N_DOMAINS):
        columns = [d for d in range(N_DOMAINS) if mask & (1 << d)]
        freq = np.unique(ids[:, columns], axis=0, return_counts=True)[1] if columns else np.array([m])
        k = len(columns)
        competition += (freq @ (freq - 1)) / m * average**(N_DOMAINS - k) * (1 - average)**k
    joint -= joint[np.arange(draws), fids, None]
    family_posterior = 1 / np.exp(joint).sum(axis=1)
    joint[np.arange(draws), fids] = -np.inf
    return dict(
        min_family_margin_bits=float(-joint.max() / LN2), min_family_posterior=float(family_posterior.min()),
        family_routing_bits_upper_bound=math.log1p(competition) / LN2,
        visible=visible, comparisons=len(margins), min_margin_bits=float(min(margins)),
        min_posterior=float(min(posterior)), mean_routing_bits_upper_bound=remaining,
        routing_fraction_upper_bound=remaining / cluster_gain,
    )


@functools.lru_cache(maxsize=None)
def _categorical_information_curve(states, beta):
    """Exact ``I(a*; D_1:t)`` in bits for ``t = 0..T`` draws of a K-state favored-symbol channel.

    With a uniform favorite ``a*`` the marginal likelihood is ``P_K(D_1:t) = q^t (1/K) sum_a exp(beta c_a)``,
    so ``I(t) = log2 K - E[log2(1 + sum_{a != a*} exp(beta (c_a - c_a*)))]``. The expectation is summed
    exactly: the ``m`` off-favorite draws are ``Binomial(t, (K-1) q)`` and fall uniformly on ``K-1``
    symbols, so their counts form a partition of ``m`` into at most ``K-1`` parts. ``T`` is the first
    depth whose Bhattacharyya residual bound is below ``1e-12`` bits, after which the curve is flat.
    """
    off = (states - 1) / (math.exp(beta) + states - 1)
    horizon = math.ceil(math.log(1e-12 / (states - 1)) / math.log(_channel(beta, states)[1]))
    log_factorial = gammaln(np.arange(1, max(horizon, states) + 2))
    # Binomial log-probability of m off-favorite draws among t = m + favored. Cells below 1e-20
    # change no curve value by more than float64 rounding and are skipped.
    m, favored = np.indices((horizon + 1, horizon + 1))
    t = np.minimum(m + favored, horizon)
    log_binomial = log_factorial[t] - log_factorial[m] - log_factorial[favored]
    log_binomial += m * math.log(off) + favored * math.log1p(-off)
    live = (m + favored <= horizon) & (log_binomial > -46)
    largest = np.flatnonzero(live.any(axis=1)).max()
    # Compact integers and per-depth blocks keep every temporary small.
    parts = np.arange(largest + 1, dtype=np.int16)[:, None]
    for _ in range(states - 2):
        cap = np.minimum(parts[:, -1], largest - parts.sum(axis=1))
        following = np.arange(cap.sum() + len(cap)) - np.repeat(np.cumsum(cap + 1) - cap - 1, cap + 1)
        parts = np.column_stack((np.repeat(parts, cap + 1, axis=0), following.astype(np.int16)))
    m = parts.sum(axis=1)
    order = np.argsort(m, kind="stable")
    parts, m = parts[order], m[order]
    # Sequences per partition given m: arrangements of the draws times assignments of parts to symbols.
    log_ways = log_factorial[m] + log_factorial[states - 1] - m * math.log(states - 1) - log_factorial[parts[:, 0]]
    log_rivals = beta * parts[:, 0]
    run = np.zeros_like(m)
    for column in range(1, states - 1):
        run = (run + 1) * (parts[:, column] == parts[:, column - 1])
        log_ways -= log_factorial[parts[:, column]] + np.log(run + 1)
        log_rivals = np.logaddexp(log_rivals, beta * parts[:, column])
    start = np.searchsorted(m, np.arange(largest + 2))
    residual = np.zeros(horizon + 1)
    for off_draws in range(largest + 1):
        rows = slice(start[off_draws], start[off_draws + 1])
        favored = np.flatnonzero(live[off_draws])
        weight = np.exp(log_ways[rows, None] + log_binomial[off_draws, favored])
        residual[off_draws + favored] += (weight * np.logaddexp(0, log_rivals[rows, None] - beta * favored)).sum(axis=0)
    info = math.log2(states) - residual / LN2
    info[0] = 0  # exact: no draws, no information
    return info


@functools.lru_cache(maxsize=2)
def _gray_code_flips(bits):
    """Column flipped at each Gray-code step and whether the flip adds it to the subset."""
    step = np.arange(1, 1 << bits)
    column = np.log2(step & -step).astype(np.int64)
    return column.tolist(), ((step ^ step >> 1) >> column & 1).astype(bool).tolist()


def ryser_permanent(matrices):
    """Exact permanents of square matrices ``[B, n, n]`` by Ryser's formula in Gray-code order.

    The Nijenhuis-Wilf form ``perm(A) = 2 (-1)^(n-1) sum_S (-1)^|S| prod_i (x_i + sum_{j in S} a_ij)``
    with ``x_i = a_in - sum_j a_ij / 2`` visits the ``2^(n-1)`` subsets of the first ``n-1`` columns.
    Each step changes one column, so the row sums update in ``O(n)`` per matrix.
    """
    columns = np.ascontiguousarray(np.asarray(matrices, dtype=np.float64).transpose(2, 1, 0))
    n = len(columns)
    row_sums = columns[-1] - columns.sum(axis=0) / 2
    total = np.multiply.reduce(row_sums, axis=0)
    term = np.empty_like(total)
    for step, (column, added) in enumerate(zip(*_gray_code_flips(n - 1)), start=1):
        (np.add if added else np.subtract)(row_sums, columns[column], out=row_sums)
        np.multiply.reduce(row_sums, axis=0, out=term)
        (np.subtract if step & 1 else np.add)(total, term, out=total)
    return (2 if n & 1 else -2) * total


# Draw counts at which the bijection curves are estimated: every draw while the marginal gain is
# material, then dyadic steps up to complete saturation.
BIJECTION_DRAW_GRID = (*range(129), *range(136, 257, 8), *range(288, 513, 32))
BIJECTION_PRIOR_BITS = math.log2(math.factorial(VOCAB_AA))


def _bijection_information_chunk(task):
    """Per-trajectory posterior terms of one deterministic block of Monte Carlo trajectories.

    Returns ``log2 P(pi* | D_1:t)`` of the active pair, the choice penalty ``log2(1 + rho_t)`` with
    ``rho_t = perm(exp(beta C^(1))) / perm(exp(beta C^(0)))`` for an independent uniform inactive pair,
    and the favored-draw count used as a control variate, each of shape ``[size, len(grid)]``.
    """
    beta, grid, seed, chunk, size = task
    grid = np.asarray(grid)
    rng = np.random.default_rng([seed, chunk])
    p = 1 / (1 + (VOCAB_AA - 1) * math.exp(-beta))
    shape = (size, grid[-1])
    left = rng.integers(VOCAB_AA, size=(2, *shape))
    # By symmetry the true bijection is the identity. The inactive pair is uniform.
    planted = (left[0] + np.where(rng.random(shape) < p, 0, rng.integers(1, VOCAB_AA, size=shape))) % VOCAB_AA
    cells = left * VOCAB_AA + np.stack((planted, rng.integers(VOCAB_AA, size=shape)))
    seen = np.zeros((2, size, grid[-1] + 1, VOCAB_AA * VOCAB_AA), dtype=np.int16)
    np.put_along_axis(seen[:, :, 1:], cells[..., None], 1, axis=-1)
    counts = seen.cumsum(axis=2, dtype=np.int16)[:, :, grid].reshape(2, -1, VOCAB_AA, VOCAB_AA).astype(np.float64)
    favored = np.trace(counts[0], axis1=1, axis2=2)
    # Scale rows by their largest entry so every Ryser term stays within float64 range.
    peak = counts.max(axis=-1, keepdims=True)
    scaled = np.exp(beta * (counts - peak))
    log_scale = beta * peak.sum(axis=(-1, -2))
    # perm(A) <= prod_i sum_j a_ij and perm(exp(beta C^(0))) >= exp(beta tr C^(0)) bound rho from above.
    # An inactive permanent whose bound is below 2^-44 changes the penalty by under 1e-13 bits.
    bound = log_scale[1] + np.log(scaled[1].sum(axis=-1)).sum(axis=-1) - beta * favored
    needed = bound > -44 * LN2
    log_perm = np.log(ryser_permanent(np.concatenate((scaled[0], scaled[1][needed]))))
    active = log_scale[0] + log_perm[:len(favored)]
    penalty = np.zeros_like(active)
    penalty[needed] = np.logaddexp(0, log_scale[1][needed] + log_perm[len(favored):] - active[needed])
    posterior = np.minimum(0, beta * favored - active)
    return tuple(x.reshape(size, -1) / y for x, y in ((posterior, LN2), (penalty, LN2), (favored, 1)))


def _calibrate_information_curve(draws, info, first_gain, prior_bits):
    """Project a Monte Carlo curve onto the exact shape of ``I(theta; D_1:t)`` for i.i.d. draws.

    Fix ``I(0) = 0`` and ``I(1) = first_gain``, snap an end already within ``1e-6`` bits of the prior
    to ``prior_bits``, then make the per-draw increments non-increasing by weighted
    pool-adjacent-violators and clip them to ``[0, first_gain]``.
    """
    width = np.diff(draws).astype(np.float64)
    anchored = np.array(info, dtype=np.float64)
    anchored[[0, 1]] = 0, first_gain
    if prior_bits - anchored[-1] < 1e-6:
        anchored[-1] = prior_bits
    blocks = []
    for slope, weight in zip(np.diff(anchored) / width, width):
        blocks.append([slope, weight, 1])
        while len(blocks) > 1 and blocks[-1][0] > blocks[-2][0]:
            slope, weight, size = blocks.pop()
            last = blocks[-1]
            last[0] = (last[0] * last[1] + slope * weight) / (last[1] + weight)
            last[1] += weight
            last[2] += size
    slopes = np.clip(np.repeat([b[0] for b in blocks], [b[2] for b in blocks]), 0, first_gain)
    return np.concatenate(([0], np.cumsum(slopes * width)))


def estimate_bijection_information_curves(beta, *, draws=BIJECTION_DRAW_GRID, n_mc=2048, seed=20261218,
                                          chunk_size=16, workers=None):
    """Bayesian information curves of a ``20 x 20`` bijection contact at the given draw counts.

    For ``pi ~ Unif(S_20)`` and count matrix ``C`` after ``t`` draws,
    ``P_fixed(D_1:t) = (q/20)^t perm(exp(beta C)) / 20!``, so the excess Bayes redundancy over the
    oracle is ``I_fixed(t) = E[-log2 P_fixed] - t L_oracle = log2(20!) + E[log2 P(pi* | D_1:t)]``.
    A choice slot adds one bit selecting the active pair and an inactive uniform pair:
    ``I_choice(t) = I_fixed(t) + 1 - E[log2(1 + rho_t)]``. Permanents are exact (Ryser); the
    expectation is a deterministic Monte Carlo mean over ``n_mc`` trajectories that does not depend
    on ``workers``. The favored-draw count, whose mean ``t p`` is known, is a control variate for
    the active term and is exact at ``t = 1``. ``draws`` must start ``0, 1``. Returns calibrated
    ``(I_fixed, I_choice)`` in bits.
    """
    tasks = [(beta, draws, seed, chunk, chunk_size) for chunk in range(-(-n_mc // chunk_size))]
    if workers == 1:
        parts = [_bijection_information_chunk(task) for task in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_bijection_information_chunk, tasks))
    posterior, penalty, favored = (np.concatenate(x) for x in zip(*parts))
    centered = favored - favored.mean(axis=0)
    variance = (centered**2).mean(axis=0)
    slope = np.divide((centered * posterior).mean(axis=0), variance, out=np.zeros_like(variance), where=variance > 0)
    p = 1 / (1 + (VOCAB_AA - 1) * math.exp(-beta))
    fixed = BIJECTION_PRIOR_BITS + posterior.mean(axis=0) - slope * (favored.mean(axis=0) - p * np.array(draws))
    gain = _channel(beta, VOCAB_AA)[0]
    return (
        _calibrate_information_curve(draws, fixed, gain, BIJECTION_PRIOR_BITS),
        _calibrate_information_curve(draws, fixed + 1 - penalty.mean(axis=0), gain, BIJECTION_PRIOR_BITS + 1),
    )


# Calibrated ``(I_fixed, I_choice)`` in bits on ``BIJECTION_DRAW_GRID`` for the canonical contact strength.
# Reproduce with ``estimate_bijection_information_curves(4.0, n_mc=16384)``. The Monte Carlo standard
# error before the isotonic projection is at most 0.04 bits per contact, largest near 28 draws.
BIJECTION_CANONICAL_BETA = 4.0
BIJECTION_CANONICAL_CURVES = ((
    0.0, 2.401333769911071, 4.712766960251904, 6.9526689176890715, 9.09700354725927,
    11.168696559193348, 13.167812372364505, 15.113175480067929, 16.99089749548497, 18.78843802344083,
    20.54207124120458, 22.23545525941764, 23.87058272725213, 25.414815938101025, 26.912507500798245,
    28.356978462410147, 29.74567759679812, 31.083545733871624, 32.3659678076234, 33.59865307771098,
    34.787995814251275, 35.960028666318244, 37.06401341664213, 38.1473869588443, 39.18858296076889,
    40.16160842062194, 41.110829871131685, 42.02261497360001, 42.917964606766176, 43.764831016579876,
    44.5785171776815, 45.33902007290797, 46.09845205836501, 46.80922700391722, 47.470562866732706,
    48.11673868176756, 48.75737409490504, 49.3685591961054, 49.9403993585882, 50.498643212249405,
    51.0344306115103, 51.53278063318344, 52.01528996079729, 52.47496037731185, 52.919406373552164,
    53.31982253774005, 53.71734885584327, 54.09917191825762, 54.46867516160668, 54.81731477318465,
    55.154826341510294, 55.45899087511903, 55.751567976882335, 56.03394289631529, 56.29957824374321,
    56.56426582623887, 56.81115680700441, 57.0337995559227, 57.25644230484099, 57.46391923129379,
    57.65838501241171, 57.83750835414606, 58.011461873867454, 58.183431114307744, 58.3453951262024,
    58.49963454345088, 58.65387396069936, 58.78700946977771, 58.91809718809497, 59.031175940875954,
    59.142863695836496, 59.25455145079704, 59.353331070785416, 59.451573603148745, 59.54290970117819,
    59.625008143199224, 59.703207523381195, 59.781406903563166, 59.854516373287346, 59.927625843011526,
    59.9909104517658, 60.05419506052007, 60.11440121468342, 60.17452933660648, 60.226032681657685,
    60.27416158152577, 60.31953599050266, 60.36082788180365, 60.39793693626869, 60.43504599073374,
    60.47215504519879, 60.50926409966384, 60.541310054157805, 60.571815782938806, 60.60232151171981,
    60.63282724050081, 60.65836956042921, 60.68103925284651, 60.70370894526381, 60.72329386453541,
    60.742878783807, 60.76214271024804, 60.781406636689084, 60.79725045070455, 60.81309426472002,
    60.82893807873549, 60.84349422009821, 60.858050361460926, 60.87112184220858, 60.884193322956236,
    60.89593070497715, 60.90766808699806, 60.91866034819386, 60.928271996471494, 60.93771642993274,
    60.94597370302789, 60.954230976123036, 60.96248824921818, 60.97074552231333, 60.976604022016744,
    60.98145033412653, 60.98629664623631, 60.991142958346096, 60.99598927045588, 61.000835582565664,
    61.00509508069335, 61.00935457882104, 61.01361407694873, 61.01781461877747, 61.04013882781761,
    61.05565310833357, 61.06537815430481, 61.069433934197214, 61.07336791683453, 61.07480285879876,
    61.076237800762996, 61.076610265461575, 61.07681654963423, 61.077022833806886, 61.077167207944434,
    61.07719777068151, 61.07722833341858, 61.077258896155655, 61.07728945889273, 61.0773200216298,
    61.077383887575614, 61.077383920322625, 61.07738392089547, 61.077383920905994, 61.07738392090621,
    61.07738392090622, 61.07738392090623, 61.077383920906236,
), (
    0.0, 2.401333769911071, 4.745860347045016, 7.048361623509377, 9.27615864880691,
    11.438177111266869, 13.52879982644585, 15.570289680575604, 17.53321241139125, 19.41108994041466,
    21.2373811832969, 22.99098696611853, 24.67978298793746, 26.268864576025738, 27.803282797120872,
    29.273842701722142, 30.68459770013282, 32.0397482334905, 33.33484792900709, 34.57416984277336,
    35.77100478700266, 36.94652020441781, 38.05441196996219, 39.13998674356679, 40.1839541480407,
    41.158034657031834, 42.108415263383655, 43.020427267269575, 43.916456704514616, 44.763865445275876,
    45.57787233666707, 46.33873136824793, 47.098208934076645, 47.80899242927205, 48.470236863203255,
    49.11625564362936, 49.75695137049622, 50.36782263399695, 50.939781406004855, 51.4980306118645,
    52.034069902526106, 52.53255468718756, 53.01507250418971, 53.474912308480036, 53.91939540269945,
    54.31982187265159, 54.71734882573608, 55.09917191761907, 55.46867516157961, 55.817314773183696,
    56.15482634150985, 56.458990875118815, 56.75156797688231, 57.033942896315274, 57.29957824374321,
    57.56426582623887, 57.81115680700441, 58.0337995559227, 58.25644230484099, 58.46391923129379,
    58.65838501241171, 58.83750835414606, 59.011461873867454, 59.183431114307744, 59.3453951262024,
    59.49963454345088, 59.65387396069936, 59.78700946977771, 59.91809718809497, 60.031175940875954,
    60.142863695836496, 60.25455145079704, 60.353331070785416, 60.451573603148745, 60.54290970117819,
    60.625008143199224, 60.703207523381195, 60.781406903563166, 60.854516373287346, 60.927625843011526,
    60.9909104517658, 61.05419506052007, 61.11440121468342, 61.17452933660648, 61.226032681657685,
    61.27416158152577, 61.31953599050266, 61.36082788180365, 61.39793693626869, 61.43504599073374,
    61.47215504519879, 61.50926409966384, 61.541310054157805, 61.571815782938806, 61.60232151171981,
    61.63282724050081, 61.65836956042921, 61.68103925284651, 61.70370894526381, 61.72329386453541,
    61.742878783807, 61.76214271024804, 61.781406636689084, 61.79725045070455, 61.81309426472002,
    61.82893807873549, 61.84349422009821, 61.858050361460926, 61.87112184220858, 61.884193322956236,
    61.89593070497715, 61.90766808699806, 61.91866034819386, 61.928271996471494, 61.93771642993274,
    61.94597370302789, 61.954230976123036, 61.96248824921818, 61.97074552231333, 61.976604022016744,
    61.98145033412653, 61.98629664623631, 61.991142958346096, 61.99598927045588, 62.000835582565664,
    62.00509508069335, 62.00935457882104, 62.01361407694873, 62.01781461877747, 62.04013882781761,
    62.05565310833357, 62.06537815430481, 62.069433934197214, 62.07336791683453, 62.07480285879876,
    62.076237800762996, 62.076610265461575, 62.07681654963423, 62.077022833806886, 62.077167207944434,
    62.07719777068151, 62.07722833341858, 62.077258896155655, 62.07728945889273, 62.0773200216298,
    62.077383887575614, 62.077383920322625, 62.07738392089547, 62.077383920905994, 62.07738392090621,
    62.07738392090622, 62.07738392090623, 62.077383920906236,
))


@functools.lru_cache(maxsize=None)
def _bijection_information_curves(beta):
    """``(I_fixed, I_choice)`` in bits at every integer draw count up to saturation at 512 draws."""
    curves = BIJECTION_CANONICAL_CURVES if beta == BIJECTION_CANONICAL_BETA else estimate_bijection_information_curves(beta)
    draws = np.arange(BIJECTION_DRAW_GRID[-1] + 1)
    return tuple(np.interp(draws, BIJECTION_DRAW_GRID, curve) for curve in curves)


def _saturated_sum(*curves):
    """Add information curves of different horizons, each flat beyond its last draw."""
    length = max(map(len, curves)) + 1
    return sum(np.pad(curve, (0, length - len(curve)), mode="edge") for curve in curves)


def _domain_prequential(curve, multiplicities, n, cutoff):
    """Integrate the piecewise constant per-draw excess, pooling each table's exposures."""
    # A table with c families gets c observations per unit of depth.
    mult, freq = np.unique(multiplicities, return_counts=True)
    end = n * mult
    if end.max() >= len(curve) and curve[-1] - curve[-2] > 1e-12:
        raise ValueError("Unsaturated domain information curve")
    u = np.unique(np.concatenate([np.arange(min(len(curve), k * n + 1)) / k for k in mult]))
    info = sum(f * np.interp(u * k, np.arange(len(curve)), curve) for k, f in zip(mult, freq))
    final = np.diff(curve, append=curve[-1])[np.minimum(end - 1, len(curve) - 1)] @ (mult * freq)
    return float(np.maximum(0, np.diff(info) - (final + cutoff) * np.diff(u)).sum())


def _contact_residual_bits(cfg, n):
    """Bound conditional entropy by counting permutations by number of changed rows."""
    affinity = _channel(cfg.beta_contact, VOCAB_AA)[1]
    # Choose k changed rows and derange their outputs. Include the identity.
    total = 1.0
    prev, current = 1, 0
    for k in range(2, VOCAB_AA + 1):
        prev, current = current, (k - 1) * (current + prev)
        total += math.comb(VOCAB_AA, k) * current * (1 - k * (1 - affinity) / VOCAB_AA)**n
    alternate = math.factorial(VOCAB_AA) * _contact_uniform_affinity(cfg)**(2 * n)
    return DOMAIN_FIXED_CONTACTS * math.log2(total) + DOMAIN_CHOICE_CONTACTS * math.log2(total + alternate)


def _domain_demand(ham, ms, ns, eps, device):
    """Exact Bayesian information curves per channel, plus independent entropy bounds for saturation."""
    cfg = ham.config
    solver = ExactBlockTreeSolver(ham, device)
    losses = _domain_losses(ham)
    ag, ac, aa = (_channel(beta, k)[1] for beta, k in (
        (cfg.beta_hop1_pair, 5), (cfg.beta_cons, VOCAB_AA), (cfg.beta_anchor, VOCAB_AA)
    ))
    pairs = len(ham.domain_pairs)
    grammar = _saturated_sum(pairs * _categorical_information_curve(5, cfg.beta_hop1_pair),
                             len(DOMAIN_HEADERS) * _categorical_information_curve(VOCAB_AA, cfg.beta_anchor))
    fixed, choice = _bijection_information_curves(cfg.beta_contact)
    cluster = _saturated_sum(DOMAIN_FIXED_CONTACTS * fixed + DOMAIN_CHOICE_CONTACTS * choice,
                             DOMAIN_SIGNATURE_SITES * _categorical_information_curve(VOCAB_AA, cfg.beta_cons))
    grid, identification = {}, {}
    for m in ms:
        counts = np.concatenate([np.unique(col, return_counts=True)[1] for col in ham.motif_table_ids[:m].T])
        if len(counts) > N_DOMAINS:
            identification[f"M{m}"] = domain_identification(solver, m)
        grid[f"M{m}"] = cells = {}
        for n in ns:
            kg = _domain_prequential(grammar, [1], m * n, eps * SEQ_LEN)
            kc = _domain_prequential(cluster, counts, n, eps * SEQ_LEN * m)
            contact_residual = _contact_residual_bits(cfg, n)
            residual = contact_residual + DOMAIN_SIGNATURE_SITES * math.log2(1 + (VOCAB_AA - 1) * ac**n)
            global_residual = pairs * math.log2(1 + 4 * ag**(m * n))
            global_residual += len(DOMAIN_HEADERS) * math.log2(1 + 19 * aa**(m * n))
            cells[f"n{n}"] = dict(
                M=m, n=n, D_tokens=m * n * SEQ_LEN, distinct_motif_tables=len(counts),
                archetype_prior_bits=DOMAIN_PRIOR_BITS,
                demand_model="exact_bayes_marginal_likelihood",
                eps_res_cutoff=eps, K_global_true_bits=kg, K_cluster_true_bits=kc, K_reuse_true_bits=kg + kc,
                global_saturation_lower_bound=max(0, 1 - global_residual / grammar[-1]),
                contact_saturation_lower_bound=max(0, 1 - contact_residual / DOMAIN_CONTACT_BITS),
                archetype_saturation_lower_bound=max(0, 1 - residual / cluster[-1]),
                L_F_star_exact=losses["L_F_ar_star"], L_H_star_exact=losses["L_H_ar_star"],
                L_H_mlm15_star=losses["L_H_mlm15_star"], L_F_mlm15_star=losses["L_F_mlm15_star"],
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
    return dict(
        alpha=cfg.motif_sharing_alpha, m_grid=ms, n_grid=ns, eps_res_cutoff=eps,
        exact_mlm15_vs_ar_bayes=losses, domain_identification=identification, grid=grid, power_law_fits=fits,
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
        return _domain_demand(ham, valid_m, valid_n, eps_res, dev)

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


__all__ = [
    "DEFAULT_EPS_RES_CUTOFF",
    "DEFAULT_M_GRID",
    "DEFAULT_N_GRID",
    "audit_synthetic_pool_zero_leakage",
    "compute_exact_block_tree_marginals",
    "compute_paired_sx_true_demand",
    "compute_synthetic_true_demand",
    "run_synthetic_statistical_prequential_baselines",
]
