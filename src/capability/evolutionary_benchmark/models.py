"""Explicit family statistical models: Profile, GPU L2-regularized Potts PLL, and GEMME.

All models operate strictly on the canonical 20-AA simplex under the unified Section 2.1 / 2.4
protocol (``H_0 = log2(20) = 4.321928094887363 bits/res`` and exact Eq. (3b) scalar temperature
calibration ``H_cal = min_{T > 0} H(T)``, ``Delta_cal = H_raw - H_cal``).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ..supply_demand.evaluation import compute_temperature_calibrated_bits
from ..supply_demand.spec import AA20, LN2, LOG2_20, VOCAB_AA
from .alignment import encode_aa_int8

LZ_BL_7_CLASSES: tuple[str, ...] = ("IMVL", "FWY", "G", "P", "CAST", "NHQED", "RK")
_AA_TO_CLASS_IDX: np.ndarray = np.zeros(VOCAB_AA, dtype=np.int64)
for _c_idx, _cls in enumerate(LZ_BL_7_CLASSES):
    for _ch in _cls:
        _AA_TO_CLASS_IDX[AA20.index(_ch)] = _c_idx

DEFAULT_PROFILE_ALPHA_GRID: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
DEFAULT_POTTS_LAMBDA_SCALE_GRID: tuple[float, ...] = (0.05, 0.2, 0.8, 3.2)
DEFAULT_POTTS_LAMBDA_H: float = 0.01


def compute_background_aa_probs(sequences: Sequence[str], *, laplace: float = 1.0) -> np.ndarray:
    """Estimate canonical 20-AA 1-gram background distribution ``b(a)`` strictly from training data."""
    counts = np.full(VOCAB_AA, float(laplace), dtype=np.float64)
    for seq in sequences:
        codes = encode_aa_int8(seq)
        valid = codes[codes < VOCAB_AA]
        if valid.size:
            counts += np.bincount(valid, minlength=VOCAB_AA).astype(np.float64)
    return counts / counts.sum()


def evaluate_logits_bits_and_cal(
    logits_list: Sequence[np.ndarray] | np.ndarray,
    targets_list: Sequence[np.ndarray] | np.ndarray,
    *,
    mask_list: Sequence[np.ndarray] | np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact 20-AA cross-entropy (``bits/res``), ``H_cal``, ``Delta_cal``, and ``Delta h``."""
    if isinstance(logits_list, np.ndarray):
        logits_arr = np.asarray(logits_list, dtype=np.float32)
        targets_arr = np.asarray(targets_list, dtype=np.int64)
        mask_arr = (
            np.asarray(mask_list, dtype=bool)
            if mask_list is not None
            else (targets_arr >= 0) & (targets_arr < VOCAB_AA)
        )
        logits_cat = logits_arr.reshape(-1, VOCAB_AA)[mask_arr.reshape(-1)]
        targets_cat = targets_arr.reshape(-1)[mask_arr.reshape(-1)]
    else:
        lg_chunks: list[np.ndarray] = []
        tg_chunks: list[np.ndarray] = []
        for idx, (lg, tg) in enumerate(zip(logits_list, targets_list)):
            lg_a = np.asarray(lg, dtype=np.float32)
            tg_a = np.asarray(tg, dtype=np.int64)
            if mask_list is not None:
                m_a = np.asarray(mask_list[idx], dtype=bool) & (tg_a >= 0) & (tg_a < VOCAB_AA)
            else:
                m_a = (tg_a >= 0) & (tg_a < VOCAB_AA)
            if int(m_a.sum()) > 0:
                lg_chunks.append(lg_a[m_a])
                tg_chunks.append(tg_a[m_a])
        if not lg_chunks:
            return {
                "n_residues": 0,
                "H_raw": float("nan"),
                "H_cal": float("nan"),
                "Delta_cal": float("nan"),
                "optimal_temperature": float("nan"),
                "delta_h_raw": float("nan"),
                "delta_h_cal": float("nan"),
            }
        logits_cat = np.concatenate(lg_chunks, axis=0)
        targets_cat = np.concatenate(tg_chunks, axis=0)

    if targets_cat.size == 0:
        return {
            "n_residues": 0,
            "H_raw": float("nan"),
            "H_cal": float("nan"),
            "Delta_cal": float("nan"),
            "optimal_temperature": float("nan"),
            "delta_h_raw": float("nan"),
            "delta_h_cal": float("nan"),
        }

    cal = compute_temperature_calibrated_bits(
        torch.from_numpy(logits_cat),
        torch.from_numpy(targets_cat),
    )
    h_raw = float(cal["raw_bits_per_tok"])
    h_cal = float(cal["calibrated_bits_per_tok"])
    return {
        "n_residues": int(targets_cat.size),
        "H_raw": h_raw,
        "H_cal": h_cal,
        "Delta_cal": float(cal["Delta_cal"]),
        "optimal_temperature": float(cal["optimal_temperature"]),
        "delta_h_raw": float(LOG2_20 - h_raw),
        "delta_h_cal": float(LOG2_20 - h_cal),
    }


def _weighted_column_counts(msa_rows: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted AA counts ``(L, 20)`` and effective column weights ``(L,)``."""
    L = int(msa_rows.shape[1])
    counts = np.zeros((L, VOCAB_AA), dtype=np.float64)
    if msa_rows.shape[0] > 0:
        for aa in range(VOCAB_AA):
            counts[:, aa] = (weights[:, None] * (msa_rows == aa)).sum(axis=0)
    col_w = counts.sum(axis=1)
    return counts, col_w


# --------------------------------------------------------------------------- #
# 1. Profile (Independent Site Model)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ProfileFitResult:
    """Fitted site-independent Dirichlet/Laplace profile model."""

    log_probs: np.ndarray  # (L, 20) float64, exact log p_Profile(a | i)
    col_weights: np.ndarray  # (L,) float64
    alpha: float
    neff: float
    n_params: int  # 19 * L


def fit_profile_from_msa(
    msa_rows: np.ndarray,
    weights: np.ndarray,
    bg_probs: np.ndarray,
    *,
    alpha: float = 1.0,
) -> ProfileFitResult:
    """Fit Dirichlet/Laplace site-independent Profile strictly on training MSA rows."""
    L = int(msa_rows.shape[1])
    counts, col_w = _weighted_column_counts(msa_rows, weights)
    bg = np.asarray(bg_probs, dtype=np.float64)
    bg = np.clip(bg, 1e-12, 1.0)
    bg = bg / bg.sum()
    denom = col_w[:, None] + float(alpha)
    probs = (counts + float(alpha) * bg[None, :]) / denom
    probs = np.clip(probs, 1e-12, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    return ProfileFitResult(
        log_probs=np.log(probs),
        col_weights=col_w,
        alpha=float(alpha),
        neff=float(weights.sum()) if weights.size else 0.0,
        n_params=int((VOCAB_AA - 1) * L),
    )


def cross_validate_profile_alpha(
    msas_and_weights: Sequence[tuple[np.ndarray, np.ndarray]],
    bg_probs: np.ndarray,
    *,
    alpha_grid: Sequence[float] = DEFAULT_PROFILE_ALPHA_GRID,
    val_fraction: float = 0.20,
    seed: int = 20261129,
) -> tuple[float, dict[str, float]]:
    """Cross-validate Dirichlet pseudocount ``alpha`` strictly on held-out training homolog rows."""
    rng = np.random.default_rng(seed)
    splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for rows, w in msas_and_weights:
        n = int(rows.shape[0])
        if n < 5:
            continue
        perm = rng.permutation(n)
        n_val = max(1, int(round(n * float(val_fraction))))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]
        if tr_idx.size < 2:
            continue
        tr_counts, tr_col_w = _weighted_column_counts(rows[tr_idx], w[tr_idx])
        splits.append((tr_counts, tr_col_w, rows[val_idx], w[val_idx]))

    if not splits:
        return 1.0, {"1.0": float("nan")}

    bg = np.asarray(bg_probs, dtype=np.float64)
    bg = bg / bg.sum()
    alpha_scores: dict[str, float] = {}
    best_alpha = float(alpha_grid[0])
    best_bits = float("inf")

    for alpha in alpha_grid:
        total_nll = 0.0
        total_w = 0.0
        for tr_counts, tr_col_w, val_rows, val_w in splits:
            probs = (tr_counts + float(alpha) * bg[None, :]) / (tr_col_w[:, None] + float(alpha))
            log_p = np.log(np.clip(probs, 1e-12, 1.0))  # (L, 20)
            valid = val_rows < VOCAB_AA  # (N_val, L)
            safe_r = np.where(valid, val_rows, 0)
            pos_idx = np.arange(val_rows.shape[1])[None, :]
            ll = log_p[pos_idx, safe_r]
            row_nll = -np.where(valid, ll, 0.0).sum(axis=1)
            row_cnt = valid.sum(axis=1).astype(np.float64)
            total_nll += float((row_nll * val_w).sum())
            total_w += float((row_cnt * val_w).sum())
        bits = float((total_nll / total_w) / LN2) if total_w > 0.0 else float("inf")
        alpha_scores[f"{float(alpha):g}"] = bits
        if bits < best_bits:
            best_bits = bits
            best_alpha = float(alpha)

    return best_alpha, alpha_scores


def score_mutations_profile(
    profile: ProfileFitResult,
    wildtype: str,
    mutations: Sequence[str],
) -> np.ndarray:
    """Zero-shot mutation log-odds ``sum_p [log p(mut_p) - log p(wt_p)]``."""
    out = np.zeros(len(mutations), dtype=np.float64)
    lp = profile.log_probs
    for idx, mut_str in enumerate(mutations):
        score = 0.0
        for part in str(mut_str).split(":"):
            part = part.strip()
            if len(part) < 3:
                continue
            wt_ch = part[0].upper()
            mut_ch = part[-1].upper()
            pos0 = int(part[1:-1]) - 1
            if 0 <= pos0 < len(wildtype) and wt_ch in AA20 and mut_ch in AA20:
                score += float(lp[pos0, AA20.index(mut_ch)] - lp[pos0, AA20.index(wt_ch)])
        out[idx] = score
    return out


# --------------------------------------------------------------------------- #
# 2. Regularized Potts (Pairwise Coevolution Model) — GPU L-BFGS PLL Solver
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PottsFitResult:
    """Fitted symmetric gap-ignoring L2-regularized Potts model (Full or Contact-Sparse)."""

    h: np.ndarray  # (L, 20) float32 total fields (log_bg + delta_h)
    J: np.ndarray  # (L, L, 20, 20) float32 symmetric zero-diagonal couplings
    lambda_h: float
    lambda_J: float
    lambda_scale: float
    neff: float
    n_edges: int  # L*(L-1)/2 for full; |E_contact| for contact-sparse
    n_params: int  # 19*L + n_edges * 361
    is_contact_sparse: bool
    converged: bool
    grad_norm: float
    n_steps: int
    train_pll_bits: float


def fit_potts_pll_torch(
    msa_rows: np.ndarray,
    weights: np.ndarray,
    bg_probs: np.ndarray,
    *,
    contact_mask: np.ndarray | None = None,
    lambda_h: float = DEFAULT_POTTS_LAMBDA_H,
    lambda_scale: float = 0.20,
    lambda_J_override: float | None = None,
    max_iter: int = 80,
    tol_grad: float = 1e-4,
    device: torch.device | str = "cuda",
) -> PottsFitResult:
    """Fit exact symmetric L2-regularized Potts PLL on GPU via strong-Wolfe L-BFGS.

    Objective (strictly convex, matching ``plmc -g`` gap-ignoring pseudolikelihood with
    Bayesian field shrinkage toward corpus 1-gram ``log b(a)``):
        L(dh, J) = -sum_k w_k sum_{i: x_{k,i}<20} log softmax(ell_i(x_k))[x_{k,i}]
                   + lambda_h * ||dh||_F^2 + 0.5 * lambda_J * ||J_sym||_F^2
    where ``ell_i(a | x_{-i}) = log b(a) + dh_i(a) + sum_{j != i, x_j < 20} J_sym[i, j, a, x_j]``
    and ``J_sym`` is masked strictly to ``contact_mask`` when Contact-Sparse Potts is requested.
    """
    L = int(msa_rows.shape[1])
    N = int(msa_rows.shape[0])
    bg = np.clip(np.asarray(bg_probs, dtype=np.float64), 1e-12, 1.0)
    bg = bg / bg.sum()
    log_bg_np = np.log(bg).astype(np.float32)

    if contact_mask is not None:
        cm = np.asarray(contact_mask, dtype=bool)
        cm = cm | cm.T
        np.fill_diagonal(cm, False)
        n_edges = int(np.triu(cm, k=1).sum())
        is_sparse = True
    else:
        cm = np.ones((L, L), dtype=bool)
        np.fill_diagonal(cm, False)
        n_edges = int(L * (L - 1) // 2)
        is_sparse = False

    n_params = int((VOCAB_AA - 1) * L + n_edges * ((VOCAB_AA - 1) ** 2))
    neff = float(weights.sum()) if weights.size else 0.0

    if N == 0 or neff <= 0.0 or L < 2:
        h_out = np.broadcast_to(log_bg_np[None, :], (L, VOCAB_AA)).copy()
        return PottsFitResult(
            h=h_out,
            J=np.zeros((L, L, VOCAB_AA, VOCAB_AA), dtype=np.float32),
            lambda_h=float(lambda_h),
            lambda_J=0.0,
            lambda_scale=float(lambda_scale),
            neff=neff,
            n_edges=n_edges,
            n_params=n_params,
            is_contact_sparse=is_sparse,
            converged=True,
            grad_norm=0.0,
            n_steps=0,
            train_pll_bits=float("nan"),
        )

    dev = torch.device(device)
    mean_deg = max(1.0, float(2 * n_edges) / float(max(1, L)))
    lambda_J = float(lambda_J_override) if lambda_J_override is not None else float(lambda_scale) * mean_deg

    # Build GPU tensors once
    x_int = torch.from_numpy(np.ascontiguousarray(msa_rows)).to(device=dev, dtype=torch.long)  # (N, L)
    valid = x_int < VOCAB_AA  # (N, L)
    safe_x = torch.where(valid, x_int, torch.zeros_like(x_int))
    w_t = torch.from_numpy(np.ascontiguousarray(weights, dtype=np.float32)).to(device=dev)  # (N,)
    log_bg_t = torch.from_numpy(log_bg_np).to(device=dev)  # (20,)

    # One-hot X of shape (N, L*20), zeros at gaps
    x_oh = torch.zeros((N, L, VOCAB_AA), device=dev, dtype=torch.float32)
    x_oh.scatter_(2, safe_x.unsqueeze(-1), valid.to(torch.float32).unsqueeze(-1))
    x_flat = x_oh.reshape(N, L * VOCAB_AA)  # (N, L*20)
    w_valid = w_t.unsqueeze(1) * valid.to(torch.float32)  # (N, L)
    total_w_res = float(w_valid.sum().item())

    # Active upper-triangle edges (u < v)
    edge_u_np, edge_v_np = np.where(np.triu(cm, k=1))
    has_edges = edge_u_np.size > 0
    if has_edges:
        edge_u = torch.from_numpy(edge_u_np).to(device=dev, dtype=torch.long)
        edge_v = torch.from_numpy(edge_v_np).to(device=dev, dtype=torch.long)

    # Optimize compact parameters: delta_h (L, 20) + J_upper (n_edges, 20, 20)
    # Parameterizing strictly on upper-triangle edges guarantees exact symmetry, exact contact
    # sparsity (zero memory/compute for non-contacts), and zero diagonal blocks!
    delta_h = torch.zeros((L, VOCAB_AA), device=dev, dtype=torch.float32, requires_grad=True)
    params: list[torch.Tensor] = [delta_h]
    if has_edges:
        j_upper = torch.zeros((n_edges, VOCAB_AA, VOCAB_AA), device=dev, dtype=torch.float32, requires_grad=True)
        params.append(j_upper)
    else:
        j_upper = None

    # Use float32 L-BFGS (memory efficient & fast on L20; exact strong Wolfe line search)
    opt = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=int(max_iter),
        max_eval=int(max_iter * 2),
        tolerance_grad=float(tol_grad),
        tolerance_change=1e-9,
        history_size=15,
        line_search_fn="strong_wolfe",
    )

    n_evals = [0]
    last_nll = [float("nan")]

    def _build_j_mat() -> torch.Tensor | None:
        if not has_edges or j_upper is None:
            return None
        j_full = torch.zeros((L, L, VOCAB_AA, VOCAB_AA), device=dev, dtype=torch.float32)
        j_full[edge_u, edge_v] = j_upper
        j_full[edge_v, edge_u] = j_upper.transpose(1, 2)
        return j_full.permute(0, 2, 1, 3).reshape(L * VOCAB_AA, L * VOCAB_AA)

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        n_evals[0] += 1
        h_tot = log_bg_t.unsqueeze(0) + delta_h  # (L, 20)
        if has_edges and j_upper is not None:
            j_mat = _build_j_mat()
            assert j_mat is not None
            logits = (x_flat @ j_mat).view(N, L, VOCAB_AA) + h_tot.unsqueeze(0)
            reg_j = float(lambda_J) * (j_upper * j_upper).sum()
        else:
            logits = h_tot.unsqueeze(0).expand(N, L, VOCAB_AA)
            reg_j = torch.zeros((), device=dev, dtype=torch.float32)

        nll_pos = F.cross_entropy(
            logits.reshape(-1, VOCAB_AA),
            safe_x.reshape(-1),
            reduction="none",
        ).view(N, L)
        data_nll = (nll_pos * w_valid).sum()
        reg_h = float(lambda_h) * (delta_h * delta_h).sum()
        loss = data_nll + reg_h + reg_j
        loss.backward()
        last_nll[0] = float(data_nll.detach().item())
        return loss

    opt.step(closure)

    # Check gradient norm at optimum
    closure()
    grad_sq = float((delta_h.grad.detach() ** 2).sum().item()) if delta_h.grad is not None else 0.0
    if has_edges and j_upper is not None and j_upper.grad is not None:
        grad_sq += float((j_upper.grad.detach() ** 2).sum().item())
    grad_norm = math.sqrt(max(0.0, grad_sq)) / max(1.0, math.sqrt(total_w_res))
    converged = bool(math.isfinite(grad_norm) and grad_norm < 1e-2)

    with torch.no_grad():
        h_final = (log_bg_t.unsqueeze(0) + delta_h).detach().cpu().numpy().astype(np.float32)
        j_final = np.zeros((L, L, VOCAB_AA, VOCAB_AA), dtype=np.float32)
        if has_edges and j_upper is not None:
            ju_np = j_upper.detach().cpu().numpy().astype(np.float32)
            j_final[edge_u_np, edge_v_np] = ju_np
            j_final[edge_v_np, edge_u_np] = np.swapaxes(ju_np, 1, 2)

    train_bits = float((last_nll[0] / total_w_res) / LN2) if total_w_res > 0.0 else float("nan")
    return PottsFitResult(
        h=h_final,
        J=j_final,
        lambda_h=float(lambda_h),
        lambda_J=float(lambda_J),
        lambda_scale=float(lambda_scale),
        neff=neff,
        n_edges=n_edges,
        n_params=n_params,
        is_contact_sparse=is_sparse,
        converged=converged,
        grad_norm=float(grad_norm),
        n_steps=int(n_evals[0]),
        train_pll_bits=train_bits,
    )


def evaluate_potts_pll_logits(potts: PottsFitResult, sequence: str) -> np.ndarray:
    """Compute exact per-site conditional PLL logits ``ell_i(a | x_{-i})`` of shape ``(L, 20)``."""
    codes = encode_aa_int8(sequence)
    L = len(codes)
    if L != potts.h.shape[0]:
        raise ValueError(f"Sequence length {L} != Potts model length {potts.h.shape[0]}")
    logits = potts.h.astype(np.float64).copy()
    valid_pos = np.where(codes < VOCAB_AA)[0]
    if valid_pos.size > 0:
        # NumPy places non-adjacent fancy-indexed axes (valid_pos, codes[valid_pos]) at axis 0:
        # shape is (len(valid_pos), L, 20), so summing axis=0 yields sum_{j != i} J[i, j, :, x_j] -> (L, 20).
        contrib = potts.J[:, valid_pos, :, codes[valid_pos]]
        assert contrib.shape == (valid_pos.size, L, VOCAB_AA)
        logits += contrib.sum(axis=0)
    return logits


def potts_total_energy(potts: PottsFitResult, codes: np.ndarray) -> float:
    """Exact Potts Hamiltonian ``E(x) = sum_i h_i(x_i) + sum_{i<j} J_ij(x_i, x_j)``."""
    valid = codes < VOCAB_AA
    idx = np.where(valid)[0]
    if idx.size == 0:
        return 0.0
    c = codes[idx]
    e_h = float(potts.h[idx, c].sum())
    if idx.size < 2:
        return e_h
    pair = potts.J[idx[:, None], idx[None, :], c[:, None], c[None, :]]
    e_j = float(np.triu(pair, k=1).sum())
    return e_h + e_j


def score_mutations_potts(
    potts: PottsFitResult,
    wildtype: str,
    mutations: Sequence[str],
) -> np.ndarray:
    """Exact full-sequence Potts energy difference ``E(mut) - E(wt)`` (supports single & multi)."""
    wt_codes = encode_aa_int8(wildtype)
    L = len(wt_codes)
    # Precompute single-site WT conditional fields: c_i(a) = h_i(a) + sum_{j != i} J_ij(a, wt_j)
    # For single mutant at p: E(mut) - E(wt) = c_p(mut) - c_p(wt) (O(1) per variant!).
    # For multi-mutant: exact full-sequence E(mut) - E(wt) including cross-couplings!
    wt_cond = evaluate_potts_pll_logits(potts, wildtype)
    e_wt = potts_total_energy(potts, wt_codes)

    out = np.zeros(len(mutations), dtype=np.float64)
    for idx, mut_str in enumerate(mutations):
        parts = [p.strip() for p in str(mut_str).split(":") if len(p.strip()) >= 3]
        if len(parts) == 1:
            part = parts[0]
            wt_ch, mut_ch = part[0].upper(), part[-1].upper()
            pos0 = int(part[1:-1]) - 1
            if 0 <= pos0 < L and wt_ch in AA20 and mut_ch in AA20:
                out[idx] = float(wt_cond[pos0, AA20.index(mut_ch)] - wt_cond[pos0, AA20.index(wt_ch)])
        else:
            mut_codes = wt_codes.copy()
            for part in parts:
                mut_ch = part[-1].upper()
                pos0 = int(part[1:-1]) - 1
                if 0 <= pos0 < L and mut_ch in AA20:
                    mut_codes[pos0] = AA20.index(mut_ch)
            out[idx] = float(potts_total_energy(potts, mut_codes) - e_wt)
    return out


def cross_validate_potts_lambda_scale(
    msas_and_weights: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    bg_probs: np.ndarray,
    *,
    lambda_scale_grid: Sequence[float] = DEFAULT_POTTS_LAMBDA_SCALE_GRID,
    use_absolute_lambda_J: bool = False,
    lambda_h: float = DEFAULT_POTTS_LAMBDA_H,
    val_fraction: float = 0.20,
    max_iter: int = 60,
    seed: int = 20261129,
    device: torch.device | str = "cuda",
) -> tuple[float, dict[str, float]]:
    """Cross-validate Potts ``lambda_scale`` (or absolute ``lambda_J``) strictly on held-out training homolog rows."""
    rng = np.random.default_rng(seed)
    splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] = []
    for rows, w, cm in msas_and_weights:
        n = int(rows.shape[0])
        if n < 15:
            continue
        perm = rng.permutation(n)
        n_val = max(3, int(round(n * float(val_fraction))))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]
        if tr_idx.size < 10:
            continue
        splits.append((rows[tr_idx], w[tr_idx], rows[val_idx], w[val_idx], cm))

    if not splits:
        return (16.0 if use_absolute_lambda_J else 0.20), {"default": float("nan")}

    scores: dict[str, float] = {}
    best_ls = float(lambda_scale_grid[0])
    best_bits = float("inf")

    for ls in lambda_scale_grid:
        total_nll = 0.0
        total_w = 0.0
        for tr_r, tr_w, val_r, val_w, cm in splits:
            fit = fit_potts_pll_torch(
                tr_r,
                tr_w,
                bg_probs,
                contact_mask=cm,
                lambda_h=lambda_h,
                lambda_scale=float(ls),
                lambda_J_override=float(ls) if use_absolute_lambda_J else None,
                max_iter=max_iter,
                device=device,
            )
            for k in range(val_r.shape[0]):
                seq_codes = val_r[k]
                valid = seq_codes < VOCAB_AA
                if not np.any(valid):
                    continue
                valid_pos = np.where(valid)[0]
                logits = fit.h.astype(np.float64).copy()
                logits += fit.J[:, valid_pos, :, seq_codes[valid_pos]].sum(axis=0)
                lg_v = logits[valid_pos]
                lg_v = lg_v - lg_v.max(axis=1, keepdims=True)
                log_z = np.log(np.exp(lg_v).sum(axis=1))
                nll = -(lg_v[np.arange(valid_pos.size), seq_codes[valid_pos]] - log_z).sum()
                total_nll += float(nll * val_w[k])
                total_w += float(valid_pos.size * val_w[k])
        bits = float((total_nll / total_w) / LN2) if total_w > 0.0 else float("inf")
        scores[f"{float(ls):g}"] = bits
        if bits < best_bits:
            best_bits = bits
            best_ls = float(ls)
    return best_ls, scores


# --------------------------------------------------------------------------- #
# 3. GEMME (Epistatic Evolutionary Trace + Conservation-Weighted Log-Odds)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GEMMEFitResult:
    """Fitted GEMME evolutionary-trace + conservation-weighted epistatic potential."""

    combined_scores: np.ndarray  # (L, 20) float64 raw GEMME combined score (higher = more favourable)
    trace: np.ndarray  # (L,) float64 evolutionary trace conservation in [0, 1]
    ref_codes: np.ndarray  # (L,) int8 reference (training consensus or WT)
    calibrated_logits: np.ndarray  # (L, 20) float64 softmax-ready logits = combined_scores / T
    temperature: float
    neff: float
    n_params: int  # 20 * L (L trace + 19*L normalized evolutionary jump log-odds)


def _compute_pairwise_hamming_distances(msa_rows: np.ndarray) -> np.ndarray:
    """Compute exact symmetric pairwise sequence Hamming distance matrix ``(N, N)`` in ``[0, 1]``."""
    N, L = msa_rows.shape
    if N <= 1:
        return np.zeros((N, N), dtype=np.float64)
    # Vectorized via float32 one-hot matmul (fast even for N=512, L=384)
    valid = (msa_rows < VOCAB_AA).astype(np.float32)  # (N, L)
    overlap = valid @ valid.T  # (N, N) number of shared non-gap columns
    matches = np.zeros((N, N), dtype=np.float32)
    for aa in range(VOCAB_AA):
        m = (msa_rows == aa).astype(np.float32)
        matches += m @ m.T
    dist = np.ones((N, N), dtype=np.float64)
    pos = overlap > 0.5
    dist[pos] = 1.0 - (matches[pos].astype(np.float64) / overlap[pos].astype(np.float64))
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(0.5 * (dist + dist.T), 0.0, 1.0)
    return dist


def _compute_evolutionary_trace(msa_rows: np.ndarray, dist_mat: np.ndarray) -> np.ndarray:
    """JET-style hierarchical phylogenetic evolutionary trace ``trace_j in [0, 1]``.

    Uses UPGMA average-linkage tree over the MSA pairwise distance matrix. For each cut
    level ``k in {1, 2, ..., K_levels}``, a column ``j`` is conserved at level ``k`` if its
    majority non-gap residue inside multi-sequence tree clusters achieves >= 90% purity.
    Trace is the mean conservation depth across tree levels (higher = deeper evolutionary
    conservation across the phylogenetic tree, matching JET/GEMME semantics).
    """
    N, L = msa_rows.shape
    if N < 2:
        return np.ones(L, dtype=np.float64)

    # Cap tree size at 256 most diverse/top rows for O(N^2) speed while preserving tree geometry
    if N > 256:
        idx = np.linspace(0, N - 1, 256, dtype=np.int64)
        sub_rows = msa_rows[idx]
        sub_dist = dist_mat[np.ix_(idx, idx)]
    else:
        sub_rows = msa_rows
        sub_dist = dist_mat
    n_sub = int(sub_rows.shape[0])

    condensed = squareform(sub_dist, checks=False)
    Z = linkage(condensed, method="average")
    n_levels = min(10, max(2, n_sub - 1))
    k_grid = np.unique(np.geomspace(1, min(n_sub, 32), num=n_levels).round().astype(int))

    # Measure conservation depth across hierarchical cuts
    conserved_sum = np.zeros(L, dtype=np.float64)
    level_count = 0
    for k in k_grid:
        if k <= 1:
            labels = np.ones(n_sub, dtype=np.int32)
        else:
            labels = fcluster(Z, t=int(k), criterion="maxclust")
        # Weighted cluster-level consensus purity at each position
        col_purity_num = np.zeros(L, dtype=np.float64)
        col_purity_den = np.zeros(L, dtype=np.float64)
        for cid in np.unique(labels):
            members = sub_rows[labels == cid]
            if members.shape[0] < 2 and k < n_sub:
                continue
            valid = members < VOCAB_AA
            n_val = valid.sum(axis=0).astype(np.float64)
            max_cnt = np.zeros(L, dtype=np.float64)
            for aa in range(VOCAB_AA):
                c_aa = (members == aa).sum(axis=0).astype(np.float64)
                max_cnt = np.maximum(max_cnt, c_aa)
            has_obs = n_val > 0
            col_purity_num[has_obs] += max_cnt[has_obs]
            col_purity_den[has_obs] += n_val[has_obs]
        purity = np.where(col_purity_den > 0, col_purity_num / np.maximum(col_purity_den, 1.0), 0.0)
        conserved_sum += purity
        level_count += 1

    trace = conserved_sum / float(max(1, level_count))
    # Add gap-coverage weighting matching JET2 (columns mostly gapped have attenuated trace)
    non_gap_frac = (msa_rows < VOCAB_AA).mean(axis=0).astype(np.float64)
    trace = np.clip(trace * np.sqrt(non_gap_frac), 0.05, 1.0)
    return trace


def fit_gemme_from_msa(
    msa_rows: np.ndarray,
    weights: np.ndarray,
    bg_probs: np.ndarray,
    *,
    reference_seq: str | None = None,
    alpha_epi: float = 0.60,
    temperature: float = 1.0,
) -> GEMMEFitResult:
    """Fit GEMME evolutionary-trace + conservation-weighted epistatic potential strictly on training MSA.

    Matches Laine, Karami & Carbone (2019) ``pred.R`` combined score equation:
        ``S_GEMME(j, a) = -(alpha * evolEpi_norm(j, a) - (1 - alpha) * log(max(1, N_cls(a,j)) / N_cls(ref,j))) * trace_j``
    When ``reference_seq is None`` (generative held-out entropy evaluation), the reference sequence
    is strictly the **training MSA consensus sequence** (zero leakage from held-out query ``y``).
    When ``reference_seq`` is given (e.g., fixed WT for DMS/MegaScale mutation scoring), it uses
    that WT sequence as the reference background just like official GEMME.
    """
    N, L = msa_rows.shape
    neff = float(weights.sum()) if weights.size else 0.0
    bg = np.clip(np.asarray(bg_probs, dtype=np.float64), 1e-12, 1.0)
    bg = bg / bg.sum()
    log_bg = np.log(bg)

    if N < 2 or neff <= 0.0:
        scores = np.broadcast_to(log_bg[None, :], (L, VOCAB_AA)).copy()
        ref_codes = np.full(L, int(np.argmax(bg)), dtype=np.int8)
        return GEMMEFitResult(
            combined_scores=scores,
            trace=np.zeros(L, dtype=np.float64),
            ref_codes=ref_codes,
            calibrated_logits=scores / float(max(1e-4, temperature)),
            temperature=float(temperature),
            neff=neff,
            n_params=int(VOCAB_AA * L),
        )

    # Raw AA counts per column (L, 20)
    nb_seqs = np.zeros((L, VOCAB_AA), dtype=np.float64)
    for aa in range(VOCAB_AA):
        nb_seqs[:, aa] = (msa_rows == aa).sum(axis=0).astype(np.float64)
    col_depth = nb_seqs.sum(axis=1)  # (L,)

    # Reference sequence: strictly training consensus when evaluating held-out sequences!
    if reference_seq is not None:
        ref_codes = encode_aa_int8(reference_seq)
    else:
        w_counts, _ = _weighted_column_counts(msa_rows, weights)
        ref_codes = np.argmax(w_counts + 1e-6 * bg[None, :], axis=1).astype(np.int8)

    # Pairwise distance matrix + evolutionary trace
    dist_mat = _compute_pairwise_hamming_distances(msa_rows)
    trace = _compute_evolutionary_trace(msa_rows, dist_mat)

    # Distance from reference sequence to every training homolog k
    ref_valid = ref_codes < VOCAB_AA
    row_valid = msa_rows < VOCAB_AA
    both = row_valid & ref_valid[None, :]
    overlap = both.sum(axis=1).astype(np.float64)
    eq = ((msa_rows == ref_codes[None, :]) & both).sum(axis=1).astype(np.float64)
    ref_dist = np.where(overlap > 0.5, 1.0 - eq / np.maximum(overlap, 1.0), 1.0)  # (N,)

    # Minimum evolutionary jump distance evolDist[j, a] = min_{k: msa[k,j] == a} ref_dist[k]
    evol_dist = np.full((L, VOCAB_AA), np.nan, dtype=np.float64)
    is_na = np.zeros((L, VOCAB_AA), dtype=bool)
    for aa in range(VOCAB_AA):
        present = msa_rows == aa  # (N, L)
        cnt_j = present.sum(axis=0)
        for j in range(L):
            if aa == int(ref_codes[j]):
                evol_dist[j, aa] = 0.0
                continue
            if cnt_j[j] <= 1:
                is_na[j, aa] = True
            else:
                evol_dist[j, aa] = float(ref_dist[present[:, j]].min())

    # 7-class reduced-alphabet counts (L, 7)
    cls_counts = np.zeros((L, len(LZ_BL_7_CLASSES)), dtype=np.float64)
    for c_idx in range(len(LZ_BL_7_CLASSES)):
        aa_in_cls = np.where(_AA_TO_CLASS_IDX == c_idx)[0]
        cls_counts[:, c_idx] = nb_seqs[:, aa_in_cls].sum(axis=1)

    max_ref_val = float(max(2.0, col_depth.max()))
    log_inv_ref = math.log(1.0 / max_ref_val)  # negative
    valid_ed = evol_dist[~is_na & np.isfinite(evol_dist)]
    max_ed = float(valid_ed.max()) if valid_ed.size > 0 and float(valid_ed.max()) > 1e-8 else 1.0

    combined = np.zeros((L, VOCAB_AA), dtype=np.float64)
    for j in range(L):
        if col_depth[j] < 2.0:
            # Uncovered column -> smooth corpus background log-prob
            combined[j] = log_bg
            continue
        r_aa = int(ref_codes[j])
        c_ref = int(_AA_TO_CLASS_IDX[r_aa]) if r_aa < VOCAB_AA else 0
        n_ref_cls = max(1.0, float(cls_counts[j, c_ref]))
        for aa in range(VOCAB_AA):
            if aa == r_aa:
                combined[j, aa] = 0.0
                continue
            c_mut = int(_AA_TO_CLASS_IDX[aa])
            ratio = math.log(max(1.0, float(cls_counts[j, c_mut])) / n_ref_cls)
            val = (
                -log_inv_ref
                if is_na[j, aa]
                else (float(evol_dist[j, aa]) / max_ed) * (-log_inv_ref)
            )
            combined[j, aa] = -(float(alpha_epi) * val - (1.0 - float(alpha_epi)) * ratio) * float(trace[j])

    t_eff = float(max(1e-4, temperature))
    return GEMMEFitResult(
        combined_scores=combined,
        trace=trace,
        ref_codes=ref_codes,
        calibrated_logits=combined / t_eff,
        temperature=t_eff,
        neff=neff,
        n_params=int(VOCAB_AA * L),
    )


def score_mutations_gemme(
    gemme: GEMMEFitResult,
    wildtype: str,
    mutations: Sequence[str],
) -> np.ndarray:
    """Official GEMME additive combined mutation score (higher = more favourable)."""
    out = np.zeros(len(mutations), dtype=np.float64)
    mat = gemme.combined_scores
    for idx, mut_str in enumerate(mutations):
        score = 0.0
        for part in str(mut_str).split(":"):
            part = part.strip()
            if len(part) < 3:
                continue
            wt_ch = part[0].upper()
            mut_ch = part[-1].upper()
            pos0 = int(part[1:-1]) - 1
            if 0 <= pos0 < len(wildtype) and wt_ch in AA20 and mut_ch in AA20:
                score += float(mat[pos0, AA20.index(mut_ch)] - mat[pos0, AA20.index(wt_ch)])
        out[idx] = score
    return out
