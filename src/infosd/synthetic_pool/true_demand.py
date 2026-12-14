"""Exact finite-sample Shannon MI and Bayes prequential ground truth for the synthetic protein Hamiltonian.

Computes exact block-tree equilibrium marginals in ``float64`` via ``ExactBlockTreeSolver`` and evaluates:
  1. ``K_global_true(M, n)``:
     - Shared ``n_arch = 4`` stereochemical 3-mer (Woodbury/Matrix Determinant Lemma on 184x184),
       4-mer (625x625), and 5-mer (3125x3125) Gaussian-Laplace mutual information with exact zero-sum
       gauge-projected prior covariances matching ``_build_universal_potentials``.
     - 16 universal 3-hop chords: discrete chord topology (12 band-4 permutations) plus exact discrete
       functional equivalence classes of ``(p_out1, p_out2, p_out3)`` under finite-``N`` Bayes posterior MI.
  2. ``K_cluster_true(M, n; alpha)``:
     - Exact cluster multiplicities ``c_{b,t}`` across the ``B = 48`` disjoint ``pos_modules[b]``.
     - Site fields ``h_i`` under the exact spike-and-slab prior (rank-3 geometric covariance +
       ``site_sparse_prob = 0.35`` slab) including both continuous Laplace MI and binary active-mask MI.
     - Pairwise contact couplings ``j_tables[(b, tid)]`` projected onto the 190-dim symmetric zero-sum
       subspace using the Schur complement ``I_{J | h_i, h_j}`` so 1-body site fields are never double-counted.
     - Finite-``n`` identifiable discrete motif-table routing bits and 8-family fold-shared 3D contact
       matching topology bits.
  3. Both total finite-sample Shannon MI ``(I_global_true, I_cluster_true, I_reuse_true)`` and the exact
     Eq. (6) Bayes prequential integral ``K_true(D) = R(D) - D * dR(D)/dD`` in ``bits`` and ``Mbit``.
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import Any, Sequence

import numpy as np
import torch

from ..closed_loop.demand_fit import fit_inter_cluster_power_law
from ..core.amino_acids import AA20
from .hamiltonian import (
    AA_PHYSCHEM_20X3,
    AA_TO_CLASS4_NP,
    AA_TO_CLASS5_NP,
    CONTACT_CUTOFF_ANGSTROM,
    ExactBlockTreeSolver,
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

# 7-point Gauss-Hermite nodes and normalized weights for E_{Z~N(0,1)}[g(Z)]
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(7)
_GH_NODES = _GH_X * math.sqrt(2.0)
_GH_WEIGHTS = _GH_W / math.sqrt(math.pi)


def _binary_entropy_bits(p: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    return -(arr * np.log2(arr) + (1.0 - arr) * np.log2(1.0 - arr))


def _discrete_bayes_mi_and_k(lam: np.ndarray | float, h_bits: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Exact concave discrete hypothesis MI f(lam, h) = -log2(2^-h + (1 - 2^-h)*exp(-lam)) and K = f - lam*f'."""
    lam_a = np.maximum(0.0, np.asarray(lam, dtype=np.float64))
    h_a = np.maximum(0.0, np.asarray(h_bits, dtype=np.float64))
    a = np.power(2.0, -h_a)
    one_minus_a = np.maximum(0.0, 1.0 - a)
    # Use log-sum-exp form for numerical stability when lam is large
    log_a = -h_a * LN2
    log_b = np.where(one_minus_a > 0.0, np.log(np.maximum(one_minus_a, 1e-300)) - lam_a, -1e300)
    m_max = np.maximum(log_a, log_b)
    log_denom = m_max + np.log(np.exp(log_a - m_max) + np.exp(log_b - m_max))
    mi_bits = np.maximum(0.0, -log_denom / LN2)
    # Derivative d(mi_bits)/d(lam) = (1/ln2) * (b / (a + b))
    w_b = np.exp(log_b - log_denom)
    dmi_dlam = w_b / LN2
    k_bits = np.maximum(0.0, mi_bits - lam_a * dmi_dlam)
    zero_mask = (h_a <= 1e-15) | (lam_a <= 1e-15)
    mi_bits = np.where(zero_mask, 0.0, mi_bits)
    k_bits = np.where(zero_mask, 0.0, k_bits)
    return mi_bits, k_bits


def _laplace_mi_and_k_from_eigs(eigs: np.ndarray, scale: float) -> tuple[float, float]:
    """Exact Gaussian-Laplace MI = 0.5*sum log2(1 + s*lam) and Eq. (6) K = MI - s*d(MI)/ds."""
    x = np.maximum(0.0, np.asarray(eigs, dtype=np.float64) * float(scale))
    mi = 0.5 * float(np.sum(np.log1p(x))) / LN2
    slope = 0.5 * float(np.sum(x / (1.0 + x))) / LN2
    return mi, max(0.0, mi - slope)


def _orthonormal_1body_nullspace(shape: tuple[int, ...]) -> np.ndarray:
    """Orthonormal basis U [prod(shape), 1 + sum(d-1)] for the nullspace of _zero_sum_marginalize_nd."""
    total = int(math.prod(shape))
    cols: list[np.ndarray] = [np.ones((total, 1), dtype=np.float64) / math.sqrt(float(total))]
    for ax, d in enumerate(shape):
        # Explicit Helmert orthonormal contrast vectors orthogonal to 1_d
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
    u = np.concatenate(cols, axis=1)
    return u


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
    # Project C onto range(P_ZS) so U^T C = 0
    c_proj = c_mat - u_null @ (u_null.T @ c_mat)
    # Reduce C_proj to full-rank orthonormal-weighted columns (112 non-zero singular values)
    u_c, s_c, _ = np.linalg.svd(c_proj, full_matrices=False)
    keep = s_c > 1e-10
    c_eff = u_c[:, keep] * s_c[keep][None, :]  # [8000, 112], c_eff @ c_eff.T == c_proj @ c_proj.T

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
    g_mat: np.ndarray = factors["G"]       # [8000, r]
    s_diag: np.ndarray = factors["S_diag"] # [r]
    r = g_mat.shape[1]

    # Sigma_0 @ p = sigma_f2 * p + G @ (S_diag * (G^T @ p))
    gt_p = g_mat.T @ p_vec
    sig_p = sigma_f2 * p_vec + g_mat @ (s_diag * gt_p)

    # M_0 = I + n_obs * sigma_f2 * diag(p)
    d_m0 = 1.0 + n_obs * sigma_f2 * p_vec
    inv_m0 = 1.0 / d_m0
    logdet_m0 = float(np.sum(np.log(d_m0)))

    # L = [n_obs * G * S_diag, -n_obs * sig_p], R^T = [G^T * p; p^T] -> (r+1) x (r+1)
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


@functools.lru_cache(maxsize=4)
def _build_4mer_prior_sqrt(beta_4mer: float) -> np.ndarray:
    """Exact zero-sum projected prior covariance sqrt Sigma_0^{1/2} [625, 625] for 4-mer archetypes."""
    cov = (0.80 ** 2) * np.eye(625, dtype=np.float64)
    # sub3_l[:, :, :, None]: shared over last axis (index = i0*125 + i1*25 + i2*5 + i3 -> group by idx // 5)
    c_l = np.zeros((625, 125), dtype=np.float64)
    c_l[np.arange(625), np.arange(625) // 5] = 1.0
    # sub3_r[None, :, :, :]: shared over first axis (group by idx % 125)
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
    perms = np.array(list(itertools.permutations(range(4))), dtype=np.int64)  # [24, 4]
    fine_vals = np.array([-0.45, -0.20, 0.0, 0.25, 0.40], dtype=np.float64)

    # Precompute log p(s3 | u2, u3) for q=0 (invariant up to permutation of members within each c4 class)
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

    # Deduplicate (u2(k, c2), u3(k, c2)) mappings over all 24^3 = 13,824 triples
    seen: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
    for p1 in perms:
        l2_p1 = latin_base_2[p1]  # [4_k, 4_c2]
        for p2 in perms:
            u2_map = p2[l2_p1]  # [4_k, 4_c2]
            for p3 in perms:
                u3_map = p3[u2_map]  # [4_k, 4_c2]
                key = np.concatenate([u2_map.reshape(-1), u3_map.reshape(-1)]).astype(np.uint8).tobytes()
                if key not in seen:
                    seen[key] = (u2_map.copy(), u3_map.copy())

    k_eq = len(seen)
    log_p_table = np.empty((k_eq, 16 * VOCAB_AA), dtype=np.float64)
    for idx, (u2_map, u3_map) in enumerate(seen.values()):
        # Joint log p(k, c2, s3) = log(1/16) + log p(s3 | u2(k,c2), u3(k,c2))
        lp = log_p_u2_u3[u2_map.reshape(-1), u3_map.reshape(-1), :] - math.log(16.0)
        log_p_table[idx] = lp.reshape(-1)
    return log_p_table, k_eq


def _compute_chord_global_mi_and_k(
    ham: SyntheticHamiltonian,
    n_seqs: int,
    chord_table_cache: tuple[np.ndarray, int],
    *,
    n_mc: int = 64,
    seed: int = 20261214,
) -> tuple[float, float, dict[str, float]]:
    """Exact finite-N Bayes posterior MI & Eq. (6) K for the 16 universal 3-hop chords (topology + functions)."""
    log_p_table, k_eq = chord_table_cache
    if n_seqs <= 0:
        return 0.0, 0.0, {"topology_mi_bits": 0.0, "function_mi_bits": 0.0, "k_eq_per_chord": float(k_eq)}

    # 1) Discrete chord topology: 12 independent band-4 permutations (4 bands x 3 hops, log2(24) bits each)
    # Per-sequence KL of wrong permutation: hop 1 uses e_hop1_pair (4 chords/band), hops 2 & 3 use e_hop3_target
    # Exact single-chord KL for hop 1 (e_hop1_pair vs uniform) and hop 3 (e_hop3_target vs uniform)
    neg_e1 = -ham.e_hop1_pair[0].astype(np.float64)
    neg_e1 -= np.max(neg_e1)
    p1 = np.exp(neg_e1)
    p1 /= np.sum(p1)
    kl_hop1_per_chord = float(np.sum(p1 * np.log(np.maximum(p1, 1e-300) * 400.0)))

    p_ref = np.exp(log_p_table[0])  # [320], sums to 1
    p_ref /= np.sum(p_ref)
    kl_hop3_per_chord = float(np.sum(p_ref * np.log(np.maximum(p_ref, 1e-300) * 320.0)))

    # A wrong band-4 permutation mismatches at least 2 of the 4 chords in the band
    h_perm = math.log2(24.0)
    mi_t1, k_t1 = _discrete_bayes_mi_and_k(float(n_seqs) * 2.0 * kl_hop1_per_chord, h_perm)
    mi_t23, k_t23 = _discrete_bayes_mi_and_k(float(n_seqs) * 2.0 * kl_hop3_per_chord, h_perm)
    topo_mi = float(4.0 * mi_t1 + 8.0 * mi_t23)
    topo_k = float(4.0 * k_t1 + 8.0 * k_t23)

    # 2) Discrete chord function tables (16 independent chords, exact K_eq equivalence classes)
    # Compute exact finite-N Bayes posterior MI via multinomial sufficient statistics + log-space stability
    p_true = p_ref
    log_p_true = log_p_table[0]
    kl_vec = np.sum(p_true[None, :] * (log_p_true[None, :] - log_p_table), axis=1)  # [K_eq]

    def _fn_mi_for_n(n_eff: float) -> float:
        if n_eff <= 0.0:
            return 0.0
        # For large N where even the closest competitor has N*KL > 40, posterior is exact delta
        min_nonzero_kl = float(np.min(kl_vec[kl_vec > 1e-12])) if np.any(kl_vec > 1e-12) else 1.0
        if n_eff * min_nonzero_kl > 45.0:
            return float(N_MULTIHOP_CHORDS) * math.log2(float(k_eq))
        # Exact continuous-N smooth Bayes factor via Gaussian-CLT / multinomial variance on log-likelihood ratios
        # For exact integer N <= 20000 we use deterministic multinomial draws with common random numbers
        rng = np.random.Generator(np.random.PCG64(seed))
        n_int = max(1, int(round(n_eff)))
        counts = rng.multinomial(n_int, p_true, size=n_mc).astype(np.float64) * (n_eff / float(n_int))
        ll = counts @ log_p_table.T  # [n_mc, K_eq]
        ll_true = ll[:, 0:1]
        shifted = ll - ll_true
        m_max = np.max(shifted, axis=1, keepdims=True)
        log_z = m_max[:, 0] + np.log(np.sum(np.exp(shifted - m_max), axis=1))
        post_h_bits = float(np.mean(log_z)) / LN2
        return float(N_MULTIHOP_CHORDS) * max(0.0, math.log2(float(k_eq)) - post_h_bits)

    fn_mi = _fn_mi_for_n(float(n_seqs))
    h_fd = 0.05
    fn_hi = _fn_mi_for_n(float(n_seqs) * math.exp(h_fd))
    fn_lo = _fn_mi_for_n(float(n_seqs) * math.exp(-h_fd))
    fn_slope = max(0.0, (fn_hi - fn_lo) / (2.0 * h_fd))
    fn_k = max(0.0, fn_mi - fn_slope)

    return topo_mi + fn_mi, topo_k + fn_k, {
        "topology_mi_bits": topo_mi,
        "topology_k_bits": topo_k,
        "function_mi_bits": fn_mi,
        "function_k_bits": fn_k,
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

    w_geom = np.stack([hydro, 0.65 * vol - 0.45 * pol, 0.55 * pol + 0.35 * hydro], axis=0)  # [3, 20]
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

    # Orthonormal projector onto orthogonal complement of span(w_geom) to identify exact realized z_i in {0, 1}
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
    # 1) 210-dim Frobenius-orthonormal symmetric basis of 20x20 matrices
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
    b_sym = np.stack(sym_cols, axis=1)  # [400, 210]

    # Project symmetric basis onto zero-sum 1-body gauge subspace -> exact rank 190
    u_null_2d = _orthonormal_1body_nullspace((VOCAB_AA, VOCAB_AA))  # [400, 39]
    b_sym_zs = b_sym - u_null_2d @ (u_null_2d.T @ b_sym)
    u_q, s_q, _ = np.linalg.svd(b_sym_zs, full_matrices=False)
    q_sym_zs = u_q[:, s_q > 1e-10]  # [400, 190]
    if q_sym_zs.shape[1] != 190:
        raise AssertionError(f"Expected 190-dim symmetric zero-sum subspace, got {q_sym_zs.shape[1]}")

    # 2) 38-dim 1-body zero-sum basis (excluding constant vector, which is in nullspace of F_400)
    h1_basis = u_null_2d[:, 1:]  # [400, 38]

    # 3) Empirical dist_weight moments across active contact edges (matching lines 785-788 & 1441-1445)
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

    # Biophysical base_pair vector projected onto Q_sym_zs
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
    b_q = q_sym_zs.T @ base_pair.reshape(-1)  # [190]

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
    """Compute exact float64 equilibrium marginals for families 0..max(m_tiers)-1 via cavity BP on the block-tree."""
    dev = torch.device(device)
    solver = ExactBlockTreeSolver(ham, device=dev)
    m_avail = int(ham.scaffolds_xyz.shape[0])
    sorted_m = sorted({int(m) for m in m_tiers if 1 <= int(m) <= m_avail})
    if not sorted_m:
        raise ValueError(f"No valid M tiers in {m_tiers} for m_avail={m_avail}")
    m_max = sorted_m[-1]

    p_site = np.zeros((m_max, SEQ_LEN, VOCAB_AA), dtype=np.float64)
    p_edge = np.zeros((m_max, MAX_COUPLED_CONTACTS_PER_FAMILY, VOCAB_AA, VOCAB_AA), dtype=np.float64)

    sum_3mer = np.zeros((4, 8000), dtype=np.float64)
    sum_4mer = np.zeros((4, 625), dtype=np.float64)
    sum_5mer = np.zeros((4, 3125), dtype=np.float64)
    p_3mer_by_m: dict[int, np.ndarray] = {}
    p_4mer_by_m: dict[int, np.ndarray] = {}
    p_5mer_by_m: dict[int, np.ndarray] = {}
    m_cursor = 0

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
        h_c = h[:, solver.chords, :]  # [B, 16, 4, 20]
        neg_e01 = -(h_c[:, :, 0, :, None] + h_c[:, :, 1, None, :] + solver.e_hop1_pair[None, :, :, :])
        masked_01 = torch.where(
            solver.g1_mask[None, :, :, :, :],
            neg_e01[:, :, None, :, :],
            torch.full((1,), -1.0e30, dtype=torch.float64, device=dev),
        )  # [B, 16, 4_u1, 20, 20]
        log_w1 = torch.logsumexp(masked_01.reshape(bsz, N_MULTIHOP_CHORDS, 4, 400), dim=-1)

        neg_12 = log_w1[:, :, :, None] - h_c[:, :, 2, None, :]
        masked_12 = torch.where(
            solver.g2_mask[None, :, :, :, :],
            neg_12[:, :, None, :, :],
            torch.full((1,), -1.0e30, dtype=torch.float64, device=dev),
        )  # [B, 16, 4_u2, 4_u1, 20]
        log_w2 = torch.logsumexp(masked_12.reshape(bsz, N_MULTIHOP_CHORDS, 4, 80), dim=-1)

        neg_23 = log_w2[:, :, :, None] - h_c[:, :, 3, None, :] - solver.e_hop3_target[None, :, :, :]  # [B, 16, 4_u2, 20]
        p_u2_s3 = torch.softmax(neg_23.reshape(bsz, N_MULTIHOP_CHORDS, 80), dim=-1).reshape(bsz, N_MULTIHOP_CHORDS, 4, 20)
        p_site_b[:, solver.chords[:, 3], :] = p_u2_s3.sum(dim=2)
        p_u2 = p_u2_s3.sum(dim=3)  # [B, 16, 4]

        p_u1_s2_cond = torch.softmax(masked_12.reshape(bsz, N_MULTIHOP_CHORDS, 4, 80), dim=-1).reshape(
            bsz, N_MULTIHOP_CHORDS, 4, 4, 20
        )
        p_u1_s2 = (p_u2[:, :, :, None, None] * p_u1_s2_cond).sum(dim=2)  # [B, 16, 4_u1, 20]
        p_site_b[:, solver.chords[:, 2], :] = p_u1_s2.sum(dim=2)
        p_u1 = p_u1_s2.sum(dim=3)

        p_s01_cond = torch.softmax(masked_01.reshape(bsz, N_MULTIHOP_CHORDS, 4, 400), dim=-1).reshape(
            bsz, N_MULTIHOP_CHORDS, 4, 20, 20
        )
        p_s01 = (p_u1[:, :, :, None, None] * p_s01_cond).sum(dim=2)  # [B, 16, 20, 20]
        p_site_b[:, solver.chords[:, 0], :] = p_s01.sum(dim=3)
        p_site_b[:, solver.chords[:, 1], :] = p_s01.sum(dim=2)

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
        log_za_vec = block_log_z_marginal[b_grid, safe_blk[:, :, 0], safe_rel[:, :, 0], :]  # [B, K, 20]
        log_zb_vec = block_log_z_marginal[b_grid, safe_blk[:, :, 1], safe_rel[:, :, 1], :]  # [B, K, 20]

        joint_pair = log_za_vec[:, :, :, None] + log_zb_vec[:, :, None, :] - j_coup  # [B, K, 20, 20]
        p_edge_b = torch.softmax(joint_pair.reshape(bsz, MAX_COUPLED_CONTACTS_PER_FAMILY, 400), dim=-1).reshape(
            bsz, MAX_COUPLED_CONTACTS_PER_FAMILY, VOCAB_AA, VOCAB_AA
        )
        p_edge_b = torch.where(active[:, :, None, None], p_edge_b, torch.zeros_like(p_edge_b))
        p_edge[start:end] = p_edge_b.cpu().numpy()

        # Cavity messages into block A and block B: exact marginal reweighting on single contact endpoint
        msg_a = torch.logsumexp(log_zb_vec[:, :, None, :] - j_coup, dim=-1)  # [B, K, 20]
        msg_b = torch.logsumexp(log_za_vec[:, :, :, None] - j_coup, dim=-2)  # [B, K, 20]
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
        p4_flat = torch.softmax(neg_e4_e, dim=-1)  # [B, 16, 625]
        p4_nd = p4_flat.reshape(bsz, 16, 5, 5, 5, 5)
        for r in range(4):
            sum_dims = tuple(d for d in (2, 3, 4, 5) if d != 2 + r)
            p_cls = p4_nd.sum(dim=sum_dims)  # [B, 16, 5]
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
        p5_flat = torch.softmax(neg_e5_e, dim=-1)  # [B, 16, 3125]
        p5_nd = p5_flat.reshape(bsz, 16, 5, 5, 5, 5, 5)
        for r in range(5):
            sum_dims = tuple(d for d in (2, 3, 4, 5, 6) if d != 2 + r)
            p_cls = p5_nd.sum(dim=sum_dims)
            p_site_b[:, solver.blocks_5mer[:, r], :] = p_cls[:, :, solver.c5] * torch.exp(
                -h5_e[:, :, r, :] - log_c5_e[:, :, r, solver.c5]
            )

        p_site[start:end] = p_site_b.cpu().numpy()

        # Archetype-averaged block marginals per family: [B, 4, K]
        p3_arch = p3_flat.reshape(bsz, 4, 4, 8000).mean(dim=1).cpu().numpy()  # b % 4 == a -> reshape (4_rep, 4_arch)
        p4_arch = p4_flat.reshape(bsz, 4, 4, 625).mean(dim=1).cpu().numpy()
        p5_arch = p5_flat.reshape(bsz, 4, 4, 3125).mean(dim=1).cpu().numpy()

        # Accumulate prefix sums and snapshot cleanly at each requested M tier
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
        "p_3mer_by_m": p_3mer_by_m,
        "p_4mer_by_m": p_4mer_by_m,
        "p_5mer_by_m": p_5mer_by_m,
    }


@torch.no_grad()
def _batch_eigs_for_global_ngram(
    p_arch: np.ndarray,
    prior_sqrt: np.ndarray,
    device: torch.device,
) -> list[np.ndarray]:
    """Compute eigenvalues of Sigma_0^{1/2} (diag(p_a) - p_a p_a^T) Sigma_0^{1/2} for a = 0..3."""
    s_t = torch.tensor(prior_sqrt, dtype=torch.float64, device=device)
    out: list[np.ndarray] = []
    for a in range(p_arch.shape[0]):
        p_t = torch.tensor(p_arch[a], dtype=torch.float64, device=device)
        sp = s_t * p_t[None, :]
        # S @ (diag(p) - p p^T) @ S = (S * p) @ S^T - (S @ p)(S @ p)^T
        v_p = s_t @ p_t
        mat = sp @ s_t.T - torch.outer(v_p, v_p)
        mat = 0.5 * (mat + mat.T)
        ev = torch.linalg.eigvalsh(mat).clamp(min=0.0).cpu().numpy()
        out.append(ev)
    return out


@torch.no_grad()
def _compute_site_field_terms(
    p_tables: np.ndarray,
    h_tables: np.ndarray,
    z_active: np.ndarray,
    mults: np.ndarray,
    site_priors: dict[str, np.ndarray],
    site_sparse_prob: float,
    n_grid: Sequence[int],
    device: torch.device,
) -> dict[int, dict[str, float]]:
    """Exact spike-and-slab continuous Laplace MI + binary active-mask MI for all unique module sites."""
    n_sites = p_tables.shape[0]
    if n_sites == 0:
        return {
            int(n): {"cont_mi": 0.0, "cont_k": 0.0, "mask_mi": 0.0, "mask_k": 0.0}
            for n in n_grid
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

    # Precompute continuous eigenvalues per site (matched to true z_i) and F^{1/2} for mask Bayes factor
    eigs_all = np.empty((n_sites, VOCAB_AA), dtype=np.float64)
    # Process in chunks to keep GPU memory small
    chunk_sz = 4096
    f_half_list: list[np.ndarray] = []
    for start in range(0, n_sites, chunk_sz):
        end = min(n_sites, start + chunk_sz)
        p_t = torch.tensor(p_tables[start:end], dtype=torch.float64, device=device)  # [C, 20]
        z_t = torch.tensor(z_active[start:end], dtype=torch.bool, device=device)
        f_t = torch.diag_embed(p_t) - p_t[:, :, None] * p_t[:, None, :]  # [C, 20, 20]
        f_t = 0.5 * (f_t + f_t.transpose(-1, -2))

        # Continuous conditional Laplace eigenvalues under Sigma_0 (z=0) or Sigma_1 (z=1)
        m0 = torch.matmul(torch.matmul(s0h_t[None, :, :], f_t), s0h_t[None, :, :])
        m1 = torch.matmul(torch.matmul(s1h_t[None, :, :], f_t), s1h_t[None, :, :])
        m_sel = torch.where(z_t[:, None, None], m1, m0)
        m_sel = 0.5 * (m_sel + m_sel.transpose(-1, -2))
        eigs_all[start:end] = torch.linalg.eigvalsh(m_sel).clamp(min=0.0).cpu().numpy()

        # F^{1/2} for binary mask Bayes factor
        fw, fv = torch.linalg.eigh(f_t)
        fh = torch.matmul(fv * torch.sqrt(fw.clamp(min=0.0))[:, None, :], fv.transpose(-1, -2))
        f_half_list.append(fh.cpu().numpy())

    f_half_all = np.concatenate(f_half_list, axis=0)  # [n_sites, 20, 20]

    def _mask_mi_for_n_eff(n_eff: float) -> float:
        if n_eff <= 0.0:
            return 0.0
        total_mi = 0.0
        eye20 = torch.eye(VOCAB_AA, dtype=torch.float64, device=device)[None, :, :]
        for start in range(0, n_sites, chunk_sz):
            end = min(n_sites, start + chunk_sz)
            fh_t = torch.tensor(f_half_all[start:end], dtype=torch.float64, device=device)
            h_t = torch.tensor(h_tables[start:end], dtype=torch.float64, device=device)
            n_obs_t = torch.tensor(mults[start:end] * float(n_eff), dtype=torch.float64, device=device)  # [C]

            a0 = eye20 + n_obs_t[:, None, None] * torch.matmul(torch.matmul(fh_t, s0_t[None, :, :]), fh_t)
            a1 = eye20 + n_obs_t[:, None, None] * torch.matmul(torch.matmul(fh_t, s1_t[None, :, :]), fh_t)
            a0 = 0.5 * (a0 + a0.transpose(-1, -2))
            a1 = 0.5 * (a1 + a1.transpose(-1, -2))
            _, ld0 = torch.linalg.slogdet(a0)
            _, ld1 = torch.linalg.slogdet(a1)
            inv_a0 = torch.linalg.inv(a0)
            inv_a1 = torch.linalg.inv(a1)
            diff_inv = inv_a0 - inv_a1  # [C, 20, 20]

            fh_h = torch.matmul(fh_t, h_t[:, :, None]).squeeze(-1)  # [C, 20]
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

    results: dict[int, dict[str, float]] = {}
    for n_val in n_grid:
        n_f = float(n_val)
        x = np.maximum(0.0, eigs_all * (mults[:, None] * n_f))
        cont_mi = 0.5 * float(np.sum(np.log1p(x))) / LN2
        cont_slope = 0.5 * float(np.sum(x / (1.0 + x))) / LN2
        cont_k = max(0.0, cont_mi - cont_slope)

        mask_mi = _mask_mi_for_n_eff(n_f)
        h_fd = 2e-3
        mask_hi = _mask_mi_for_n_eff(n_f * math.exp(h_fd))
        mask_lo = _mask_mi_for_n_eff(n_f * math.exp(-h_fd))
        mask_slope = max(0.0, (mask_hi - mask_lo) / (2.0 * h_fd))
        mask_k = max(0.0, mask_mi - mask_slope)

        results[int(n_val)] = {
            "cont_mi": cont_mi,
            "cont_k": cont_k,
            "mask_mi": mask_mi,
            "mask_k": mask_k,
        }
    return results


@torch.no_grad()
def _compute_contact_schur_eigs(
    ham: SyntheticHamiltonian,
    p_edge: np.ndarray,
    m_val: int,
    contact_prior: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, dict[tuple[int, int, int], float]]:
    """Compute exact 190-dim Schur complement Fisher eigenvalues per active contact table (b_own, tid)."""
    q_t = torch.tensor(contact_prior["Q_sym_zs"], dtype=torch.float64, device=device)      # [400, 190]
    h1_t = torch.tensor(contact_prior["H1"], dtype=torch.float64, device=device)           # [400, 38]
    sjh_t = torch.tensor(contact_prior["sigma_j_sqrt"], dtype=torch.float64, device=device) # [190, 190]

    edges = ham.contact_edges[:m_val]
    blks = ham.contact_block_ids[:m_val]
    tids = ham.motif_table_ids[:m_val] if ham.motif_table_ids is not None else None

    # Gather all active edge instances in 0..m_val-1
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
        return np.zeros((0, 190), dtype=np.float64), {}

    # Compute per-edge exact 190x190 Schur Fisher matrix and exact per-sequence contact MI I(S_i; S_j)
    table_fisher_sum: dict[tuple[int, int], np.ndarray] = {}
    fold_edge_kl_sum: dict[tuple[int, int, int], float] = {}
    eye38 = 1e-12 * torch.eye(38, dtype=torch.float64, device=device)[None, :, :]
    chunk_sz = 256

    for start in range(0, len(active_list), chunk_sz):
        batch_items = active_list[start : start + chunk_sz]
        p_b_np = np.stack([p_edge[m, sl] for m, sl, _, _ in batch_items], axis=0)  # [C, 20, 20]
        # Exact contact mutual information I(S_i; S_j) = D_KL(p_ij || p_i x p_j) in nats
        pi_m = p_b_np.sum(axis=2, keepdims=True)
        pj_m = p_b_np.sum(axis=1, keepdims=True)
        prod_m = pi_m * pj_m
        mask_p = p_b_np > 1e-15
        kl_b = np.sum(
            np.where(mask_p, p_b_np * (np.log(np.maximum(p_b_np, 1e-300)) - np.log(np.maximum(prod_m, 1e-300))), 0.0),
            axis=(1, 2),
        )

        p_flat = torch.tensor(p_b_np.reshape(-1, 400), dtype=torch.float64, device=device)  # [C, 400]
        # Avoid forming C x 400 x 400 explicitly: F @ X = (p[:, :, None] * X) - p[:, :, None] * (p @ X)
        fq = p_flat[:, :, None] * q_t[None, :, :] - p_flat[:, :, None] * torch.matmul(p_flat, q_t)[:, None, :]
        fh1 = p_flat[:, :, None] * h1_t[None, :, :] - p_flat[:, :, None] * torch.matmul(p_flat, h1_t)[:, None, :]
        i_jj = torch.matmul(q_t.T[None, :, :], fq)   # [C, 190, 190]
        i_jh = torch.matmul(q_t.T[None, :, :], fh1)  # [C, 190, 38]
        i_hh = torch.matmul(h1_t.T[None, :, :], fh1) + eye38  # [C, 38, 38]
        sol = torch.linalg.solve(i_hh, i_jh.transpose(-1, -2))  # [C, 38, 190]
        schur = i_jj - torch.matmul(i_jh, sol)  # [C, 190, 190]
        schur = 0.5 * (schur + schur.transpose(-1, -2))
        schur_np = schur.cpu().numpy()

        for idx_l, (_m, _sl, tbl_key, fold_edge_key) in enumerate(batch_items):
            if tbl_key in table_fisher_sum:
                table_fisher_sum[tbl_key] += schur_np[idx_l]
            else:
                table_fisher_sum[tbl_key] = schur_np[idx_l].copy()
            fold_edge_kl_sum[fold_edge_key] = fold_edge_kl_sum.get(fold_edge_key, 0.0) + float(max(0.0, kl_b[idx_l]))

    # Eigenvalues of Sigma_J^{1/2} @ F_sum @ Sigma_J^{1/2} per active table
    tbl_mats = list(table_fisher_sum.values())
    eigs_list: list[np.ndarray] = []
    for start in range(0, len(tbl_mats), chunk_sz):
        f_t = torch.tensor(np.stack(tbl_mats[start : start + chunk_sz], axis=0), dtype=torch.float64, device=device)
        m_t = torch.matmul(torch.matmul(sjh_t[None, :, :], f_t), sjh_t[None, :, :])
        m_t = 0.5 * (m_t + m_t.transpose(-1, -2))
        eigs_list.append(torch.linalg.eigvalsh(m_t).clamp(min=0.0).cpu().numpy())

    return np.concatenate(eigs_list, axis=0), fold_edge_kl_sum


def _compute_discrete_routing_and_topology(
    ham: SyntheticHamiltonian,
    p_site: np.ndarray,
    pos_modules: list[list[int]],
    m_val: int,
    fold_edge_kl_sum: dict[tuple[int, int, int], float],
    n_grid: Sequence[int],
) -> dict[int, dict[str, float]]:
    """Exact finite-n discrete motif-table routing bits and 8-family fold-shared 3D contact topology bits."""
    alpha = float(ham.config.motif_sharing_alpha)
    tids = ham.motif_table_ids[:m_val] if ham.motif_table_ids is not None else None

    # 1) Discrete motif-table routing across B = 48 modules
    # Collect reused rank table-pool sizes K_r = floor(r^alpha)
    reused_k_logs: list[float] = []
    if alpha < 1.0 - 1e-12:
        for r in range(1, m_val + 1):
            k_curr = int(math.floor(float(r) ** alpha))
            k_prev = int(math.floor(float(r - 1) ** alpha))
            if r > 1 and k_curr == k_prev and k_curr > 1:
                reused_k_logs.append(math.log2(float(k_curr)))
    reused_h_arr = np.asarray(reused_k_logs, dtype=np.float64)

    # Average pairwise module KL D_bar_b between distinct opened tables in module b
    d_bar_by_mod = np.zeros(N_LOCAL_BLOCKS, dtype=np.float64)
    if reused_h_arr.size > 0 and tids is not None:
        rng = np.random.Generator(np.random.PCG64(ham.config.master_seed + 4242 + m_val))
        for b in range(N_LOCAL_BLOCKS):
            uniq_t, first_idx = np.unique(tids[:, b], return_index=True)
            if uniq_t.size < 2:
                continue
            pick = first_idx if first_idx.size <= 64 else first_idx[rng.choice(first_idx.size, size=64, replace=False)]
            p_mod = np.clip(p_site[pick][:, pos_modules[b], :], 1e-15, 1.0)  # [T, L_b, 20]
            log_p = np.log(p_mod)
            # Direct vectorized KL summed over positions in module b: sum_{l,a} p_t * (log p_t - log p_u)
            ent_t = np.sum(p_mod * log_p, axis=(1, 2))  # [T]
            cross = np.einsum("tla,ula->tu", p_mod, log_p)  # [T, T]
            kl_pair = np.maximum(0.0, ent_t[:, None] - cross)
            off_diag = kl_pair[~np.eye(kl_pair.shape[0], dtype=bool)]
            d_bar_by_mod[b] = float(np.mean(off_diag)) if off_diag.size > 0 else 0.0

    # 2) Cluster 3D contact-graph matching topology bits (accounting for 8-family fold sharing!)
    # Combinatorial per-edge matching prior cost on 48 blocks (~mean 4 residues/block, ~85% with |i-j| >= 24)
    # For K = 20 disjoint edges: log2(48! / (2^20 * 20! * 8!)) + 20 * log2(16 * 0.85) = 185.0 bits -> ~9.25 bits/edge
    k_ref = MAX_COUPLED_CONTACTS_PER_FAMILY
    log2_matchings = (
        math.lgamma(49.0) - k_ref * math.log(2.0) - math.lgamma(float(k_ref + 1)) - math.lgamma(float(48 - 2 * k_ref + 1))
    ) / LN2
    h_edge_bits = (log2_matchings + float(k_ref) * math.log2(16.0 * 0.85)) / float(k_ref)
    kl_sums_arr = np.asarray(list(fold_edge_kl_sum.values()), dtype=np.float64)

    out: dict[int, dict[str, float]] = {}
    for n_val in n_grid:
        n_f = float(n_val)
        routing_mi = 0.0
        routing_k = 0.0
        if reused_h_arr.size > 0:
            for b in range(N_LOCAL_BLOCKS):
                if d_bar_by_mod[b] <= 0.0:
                    continue
                mi_b, k_b = _discrete_bayes_mi_and_k(n_f * d_bar_by_mod[b], reused_h_arr)
                routing_mi += float(np.sum(mi_b))
                routing_k += float(np.sum(k_b))

        if kl_sums_arr.size > 0:
            # fold_edge_kl_sum already summed per-sequence KL over all member families sharing edge e in the fold
            mi_e, k_e = _discrete_bayes_mi_and_k(n_f * kl_sums_arr, h_edge_bits)
            topo_mi = float(np.sum(mi_e))
            topo_k = float(np.sum(k_e))
        else:
            topo_mi = 0.0
            topo_k = 0.0

        out[int(n_val)] = {
            "routing_mi": routing_mi,
            "routing_k": routing_k,
            "contact_topo_mi": topo_mi,
            "contact_topo_k": topo_k,
        }
    return out


def compute_synthetic_true_demand(
    ham: SyntheticHamiltonian,
    *,
    m_grid: Sequence[int] = DEFAULT_M_GRID,
    n_grid: Sequence[int] = DEFAULT_N_GRID,
    device: torch.device | str = "cpu",
    batch_size: int = 128,
) -> dict[str, Any]:
    """Compute exact finite-sample Shannon MI and Eq. (6) Bayes prequential ground truth across (M, n)."""
    dev = torch.device(device)
    m_avail = int(ham.scaffolds_xyz.shape[0])
    if ham.motif_table_ids is not None:
        m_avail = min(m_avail, int(ham.motif_table_ids.shape[0]))
    valid_m = sorted({int(m) for m in m_grid if 1 <= int(m) <= m_avail})
    valid_n = sorted({int(n) for n in n_grid if int(n) >= 1})
    if not valid_m or not valid_n:
        raise ValueError(f"Empty valid grid: m_grid={valid_m}, n_grid={valid_n}")

    # 1) Precompute exact prior structures once
    factors_3mer = _build_3mer_woodbury_factors(ham.config.beta_3mer)
    prior_4mer_sqrt = _build_4mer_prior_sqrt(ham.config.beta_4mer)
    prior_5mer_sqrt = _build_5mer_prior_sqrt(ham.config.beta_5mer)
    chord_cache = _build_chord_function_loglik_table(ham.config.beta_hop3_target)
    pos_modules = _build_pos_modules(ham)
    site_priors = _build_site_prior_covariances(ham)
    contact_prior = _build_contact_subspace_and_prior(ham, valid_m[-1])

    # 2) Exact block-tree equilibrium marginals across 0..max(M)-1
    marg = compute_exact_block_tree_marginals(
        ham, m_tiers=valid_m, device=dev, batch_size=batch_size
    )
    p_site: np.ndarray = marg["p_site"]
    p_edge: np.ndarray = marg["p_edge"]

    tids_all = ham.motif_table_ids
    p_perp_geom = site_priors["p_perp_geom"]

    grid_records: dict[str, dict[str, Any]] = {}
    for m_val in valid_m:
        # Global 4-mer & 5-mer eigenvalues for prefix 0..m_val-1
        eigs_4mer = _batch_eigs_for_global_ngram(marg["p_4mer_by_m"][m_val], prior_4mer_sqrt, dev)
        eigs_5mer = _batch_eigs_for_global_ngram(marg["p_5mer_by_m"][m_val], prior_5mer_sqrt, dev)
        p3_m = marg["p_3mer_by_m"][m_val]  # [4, 8000]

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
                    p_avg = p_site[members][:, mod_pos, :].mean(axis=0)  # [L_b, 20]
                    h_src = ham.site_fields[src_m, mod_pos, :].astype(np.float64)  # [L_b, 20]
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

        site_terms = _compute_site_field_terms(
            np.asarray(site_p_list, dtype=np.float64),
            np.asarray(site_h_list, dtype=np.float64),
            np.asarray(site_z_list, dtype=bool),
            np.asarray(site_mult_list, dtype=np.float64),
            site_priors,
            ham.config.site_sparse_prob,
            valid_n,
            dev,
        )

        contact_eigs, fold_edge_kl_sum = _compute_contact_schur_eigs(
            ham, p_edge, m_val, contact_prior, dev
        )
        discrete_terms = _compute_discrete_routing_and_topology(
            ham, p_site, pos_modules, m_val, fold_edge_kl_sum, valid_n
        )

        m_entry: dict[str, Any] = {}
        for n_val in valid_n:
            n_seqs_tot = int(m_val) * int(n_val)
            d_tokens = n_seqs_tot * SEQ_LEN
            n_obs_arch = 4.0 * float(n_seqs_tot)

            # Global 3/4/5-mer + 3-hop chords
            g3_mi, g3_k = 0.0, 0.0
            g4_mi, g4_k = 0.0, 0.0
            g5_mi, g5_k = 0.0, 0.0
            for a in range(4):
                mi3, k3 = _eval_3mer_woodbury_mi_and_k(p3_m[a], n_obs_arch, factors_3mer)
                mi4, k4 = _laplace_mi_and_k_from_eigs(eigs_4mer[a], n_obs_arch)
                mi5, k5 = _laplace_mi_and_k_from_eigs(eigs_5mer[a], n_obs_arch)
                g3_mi += mi3
                g3_k += k3
                g4_mi += mi4
                g4_k += k4
                g5_mi += mi5
                g5_k += k5

            ch_mi, ch_k, ch_detail = _compute_chord_global_mi_and_k(ham, n_seqs_tot, chord_cache)

            i_global = g3_mi + g4_mi + g5_mi + ch_mi
            k_global = g3_k + g4_k + g5_k + ch_k

            # Cluster: site fields + contact Schur couplings + routing + contact topology
            st = site_terms[n_val]
            c_mi, c_k = _laplace_mi_and_k_from_eigs(contact_eigs, float(n_val)) if contact_eigs.size > 0 else (0.0, 0.0)
            dt = discrete_terms[n_val]

            i_cluster = st["cont_mi"] + st["mask_mi"] + c_mi + dt["routing_mi"] + dt["contact_topo_mi"]
            k_cluster = st["cont_k"] + st["mask_k"] + c_k + dt["routing_k"] + dt["contact_topo_k"]

            i_reuse = i_global + i_cluster
            k_reuse = k_global + k_cluster

            m_entry[f"n{n_val}"] = {
                "M": int(m_val),
                "n": int(n_val),
                "N_sequences": n_seqs_tot,
                "D_tokens": d_tokens,
                "distinct_motif_tables": n_distinct_tables,
                "I_global_true_bits": i_global,
                "I_cluster_true_bits": i_cluster,
                "I_reuse_true_bits": i_reuse,
                "I_global_true_mbit": i_global / 1e6,
                "I_cluster_true_mbit": i_cluster / 1e6,
                "I_reuse_true_mbit": i_reuse / 1e6,
                "K_global_true_bits": k_global,
                "K_cluster_true_bits": k_cluster,
                "K_reuse_true_bits": k_reuse,
                "K_global_true_mbit": k_global / 1e6,
                "K_cluster_true_mbit": k_cluster / 1e6,
                "K_reuse_true_mbit": k_reuse / 1e6,
                "components_mi_bits": {
                    "global_3mer": g3_mi,
                    "global_4mer": g4_mi,
                    "global_5mer": g5_mi,
                    "global_chords": ch_mi,
                    "global_chords_detail": ch_detail,
                    "cluster_sites_cont": st["cont_mi"],
                    "cluster_sites_mask": st["mask_mi"],
                    "cluster_contacts_schur": c_mi,
                    "cluster_routing": dt["routing_mi"],
                    "cluster_contact_topo": dt["contact_topo_mi"],
                },
                "components_k_bits": {
                    "global_3mer": g3_k,
                    "global_4mer": g4_k,
                    "global_5mer": g5_k,
                    "global_chords": ch_k,
                    "cluster_sites_cont": st["cont_k"],
                    "cluster_sites_mask": st["mask_k"],
                    "cluster_contacts_schur": c_k,
                    "cluster_routing": dt["routing_k"],
                    "cluster_contact_topo": dt["contact_topo_k"],
                },
            }
        grid_records[f"M{m_val}"] = m_entry

    # Power-law fits over M in {16, 32, 64, 128, 256, 512} at fixed n (64 and 96 when available)
    fit_m_targets = [m for m in (16, 32, 64, 128, 256, 512) if f"M{m}" in grid_records]
    power_law_fits: dict[str, Any] = {}
    if len(fit_m_targets) >= 3:
        for n_ref in (64, 96):
            if n_ref not in valid_n:
                continue
            k_vals = [grid_records[f"M{m}"][f"n{n_ref}"]["K_reuse_true_bits"] for m in fit_m_targets]
            i_vals = [grid_records[f"M{m}"][f"n{n_ref}"]["I_reuse_true_bits"] for m in fit_m_targets]
            k_cl_vals = [grid_records[f"M{m}"][f"n{n_ref}"]["K_cluster_true_bits"] for m in fit_m_targets]
            fit_k_all = fit_inter_cluster_power_law(
                fit_m_targets, k_vals, fit_max_m=max(fit_m_targets), extrapolate_m=()
            )
            fit_i_all = fit_inter_cluster_power_law(
                fit_m_targets, i_vals, fit_max_m=max(fit_m_targets), extrapolate_m=()
            )
            # Log-log slope of pure K_cluster_true(M) over fit_m_targets
            log_m = np.log(np.asarray(fit_m_targets, dtype=np.float64))
            log_kc = np.log(np.maximum(np.asarray(k_cl_vals, dtype=np.float64), 1e-9))
            slope_kc = float(np.polyfit(log_m, log_kc, 1)[0])
            power_law_fits[f"n{n_ref}"] = {
                "m_values": fit_m_targets,
                "alpha_true_fit": float(fit_k_all["alpha"]),
                "alpha_true_fit_K_reuse": float(fit_k_all["alpha"]),
                "alpha_true_fit_I_reuse": float(fit_i_all["alpha"]),
                "alpha_true_fit_K_cluster_loglog": slope_kc,
                "K_global_fit_bits": float(fit_k_all["K_global"]),
                "A_n0_fit_bits": float(fit_k_all["A_n0"]),
            }

    return {
        "alpha": float(ham.config.motif_sharing_alpha),
        "m_grid": valid_m,
        "n_grid": valid_n,
        "grid": grid_records,
        "power_law_fits": power_law_fits,
    }


__all__ = [
    "DEFAULT_M_GRID",
    "DEFAULT_N_GRID",
    "compute_exact_block_tree_marginals",
    "compute_synthetic_true_demand",
]
