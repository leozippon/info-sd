"""Information-theoretic metrics, AA20/BPE calibration, and cluster bootstrap (`open_model_audit`).

All notation follows ``docs/foundational-plm-theory.md``:
  - $H_0 = \\log_2 20 = 4.321928094887363$ bits/res (strict 20 canonical amino acids)
  - Eq. (3a) three-tier conservation:
      $\\Delta h_{\\mathrm{univ}} = H_0 - H_{\\mathrm{unseen\\_fold}}$
      $\\Delta h_{\\mathrm{spec}} = H_{\\mathrm{unseen\\_fold}} - H_{\\mathrm{unseen\\_homolog}}$
      $\\Delta h_{\\mathrm{res}}  = H_{\\mathrm{unseen\\_homolog}} - H_{\\mathrm{seen}}$
  - Eq. (3b) temperature scaling:
      $H_{\\mathrm{cal}}(\\theta) = \\min_{T > 0} H(\\theta, T)$
      $\\Delta_{\\mathrm{cal}}(\\theta) = H(\\theta, 1) - H_{\\mathrm{cal}}(\\theta) \\ge 0$
  - Horvitz-Thompson corpus integral over 5 family/cluster-depth buckets:
      $\\hat{B}_{\\mathrm{total}}(\\theta) = \\sum_b T_b \\, \\Delta \\hat{h}_b(\\theta)$
      $\\hat{c}_{\\mathrm{app,total}}(\\theta) = \\hat{B}_{\\mathrm{total}}(\\theta) / P_{\\mathrm{non\\_emb,total}}$
      $\\hat{c}_{\\mathrm{app,active}}(\\theta) = \\hat{B}_{\\mathrm{total}}(\\theta) / P_{\\mathrm{non\\_emb,active}}$
  - External conditioning supply $B_{\\mathrm{ext}}(Z)$ (per-residue $b_{\\mathrm{ext}}(Z)$):
      $b_{\\mathrm{ext}}(Z) = H(X_{\\mathrm{seq}} \\mid Z=\\varnothing) - H(X_{\\mathrm{seq}} \\mid Z_{\\mathrm{3D}})$
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.capability.core.amino_acids import AA20

AA20_INDEX: dict[str, int] = {aa: idx for idx, aa in enumerate(AA20)}
AA20_SET: frozenset[str] = frozenset(AA20)
LN2: float = math.log(2.0)
H0_BITS: float = math.log2(20.0)  # 4.321928094887363 bits/res

#: Canonical 5 family/cluster-depth buckets over UniRef50 cluster member count `n=d`.
DEPTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("singleton", 1, 1),
    ("small", 2, 16),
    ("medium", 17, 128),
    ("deep", 129, 1024),
    ("ultra_deep", 1025, None),
)
DEPTH_BUCKET_ORDER: tuple[str, ...] = tuple(name for name, _, _ in DEPTH_BUCKETS)

DEFAULT_MLM15_DRAWS: int = 16
DEFAULT_LOO_PROBES: int = 32
DEFAULT_MDM_STRATA: int = 16
DEFAULT_BOOTSTRAP_DRAWS: int = 2000
DEFAULT_BOOTSTRAP_SEED: int = 20261203

#: Memory-safe 65-point log-spaced temperature grid T in [0.20, 5.00] (index 32 is exact T = 1.0).
BPE_TEMP_GRID_MIN: float = 0.20
BPE_TEMP_GRID_MAX: float = 5.00
BPE_TEMP_GRID_SIZE: int = 65
BPE_TEMP_UNIT_INDEX: int = 32
BPE_TEMP_GRID: np.ndarray = np.geomspace(
    BPE_TEMP_GRID_MIN,
    BPE_TEMP_GRID_MAX,
    BPE_TEMP_GRID_SIZE,
    dtype=np.float64,
)
BPE_TEMP_GRID[BPE_TEMP_UNIT_INDEX] = 1.0
BPE_LOG_TEMP_GRID: np.ndarray = np.log(BPE_TEMP_GRID)
BPE_LOG_TEMP_GRID[BPE_TEMP_UNIT_INDEX] = 0.0
BPE_LOG_TEMP_STEP: float = float(
    (math.log(BPE_TEMP_GRID_MAX) - math.log(BPE_TEMP_GRID_MIN)) / float(BPE_TEMP_GRID_SIZE - 1)
)


def assign_depth_bucket(cluster_size: int) -> str:
    """Map UniRef50 cluster depth ``d = n`` into one of the 5 canonical buckets."""
    d = int(cluster_size)
    if d < 1:
        raise ValueError(f"cluster_size must be >= 1, got {cluster_size}")
    for name, lo, hi in DEPTH_BUCKETS:
        if d >= lo and (hi is None or d <= hi):
            return name
    raise RuntimeError(f"Unreachable cluster_size={d}")


# --------------------------------------------------------------------------- #
# 1. Strict 20-AA Logit Renormalization & Temperature Scaling Eq. (3b)
# --------------------------------------------------------------------------- #


def aa20_restricted_logits(
    logits: torch.Tensor,
    aa20_ids: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """Slice arbitrary-vocabulary logits strictly onto the 20 canonical AA token IDs.

    Strips `<eos>`, `<pad>`, `<bos>`, `X`, `B`, `Z`, `U`, `O`, and any non-AA tokens so
    every tokenizer is compared on the exact same 20-class simplex ($H_0 = \\log_2 20$).
    """
    if isinstance(aa20_ids, torch.Tensor):
        idx = aa20_ids.to(device=logits.device, dtype=torch.long)
    else:
        idx = torch.as_tensor(list(aa20_ids), device=logits.device, dtype=torch.long)
    if idx.shape != (20,):
        raise ValueError(f"aa20_ids must have shape (20,), got {tuple(idx.shape)}")
    return logits.index_select(-1, idx).float()


def aa20_log_probs(
    logits: torch.Tensor,
    aa20_ids: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """Return normalized log-probabilities strictly over the 20 canonical amino acids."""
    return F.log_softmax(aa20_restricted_logits(logits, aa20_ids), dim=-1)


@torch.no_grad()
def evaluate_aa20_bits_at_temperature(
    logits_20: torch.Tensor | np.ndarray,
    targets_20: torch.Tensor | np.ndarray,
    temperature: float,
    weights: torch.Tensor | np.ndarray | None = None,
) -> float:
    """Evaluate AA20 cross-entropy in ``bits/res`` at an explicit scalar temperature ``T > 0``."""
    if not (math.isfinite(float(temperature)) and float(temperature) > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    z = (
        logits_20.detach().float()
        if isinstance(logits_20, torch.Tensor)
        else torch.as_tensor(logits_20, dtype=torch.float32)
    ).reshape(-1, 20)
    y = (
        targets_20.detach().long()
        if isinstance(targets_20, torch.Tensor)
        else torch.as_tensor(targets_20, dtype=torch.long)
    ).reshape(-1)
    if z.shape[0] != y.shape[0]:
        raise ValueError(f"logits_20 rows {z.shape[0]} != targets_20 len {y.shape[0]}")
    if y.numel() == 0:
        return float("nan")
    z = z - z.max(dim=-1, keepdim=True).values
    inv_t = 1.0 / float(temperature)
    ce = F.cross_entropy(z * inv_t, y.to(device=z.device), reduction="none").to(torch.float64)
    if weights is not None:
        w = (
            weights.detach().to(device=z.device, dtype=torch.float64)
            if isinstance(weights, torch.Tensor)
            else torch.as_tensor(weights, device=z.device, dtype=torch.float64)
        ).reshape(-1)
        w_sum = float(w.sum().item())
        if w_sum <= 0.0:
            return float("nan")
        return float((ce * (w / w_sum)).sum().item() / LN2)
    return float(ce.mean().item() / LN2)


@torch.no_grad()
def per_position_aa20_bits_at_temperature(
    logits_20: torch.Tensor | np.ndarray,
    targets_20: torch.Tensor | np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Return per-position AA20 cross-entropy in bits (float64 array of shape ``(N,)``) at ``T``."""
    if not (math.isfinite(float(temperature)) and float(temperature) > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    z = (
        logits_20.detach().float()
        if isinstance(logits_20, torch.Tensor)
        else torch.as_tensor(logits_20, dtype=torch.float32)
    ).reshape(-1, 20)
    y = (
        targets_20.detach().long()
        if isinstance(targets_20, torch.Tensor)
        else torch.as_tensor(targets_20, dtype=torch.long)
    ).reshape(-1)
    if y.numel() == 0:
        return np.zeros(0, dtype=np.float64)
    z = z - z.max(dim=-1, keepdim=True).values
    inv_t = 1.0 / float(temperature)
    ce = F.cross_entropy(z * inv_t, y.to(device=z.device), reduction="none").to(torch.float64)
    return (ce / LN2).cpu().numpy()


@torch.no_grad()
def compute_temperature_calibrated_bits(
    logits_20: torch.Tensor | np.ndarray,
    targets_20: torch.Tensor | np.ndarray,
    weights: torch.Tensor | np.ndarray | None = None,
    *,
    log_t_bounds: tuple[float, float] = (-4.0, 6.0),
    n_iter: int = 36,
) -> dict[str, float]:
    """Compute Eq. (3b) raw vs scalar-temperature-calibrated cross-entropy in ``bits/res``.

    Solves $H_{\\mathrm{cal}}(\\theta) = \\min_{T > 0} H(\\theta, T)$ via exact 1D golden-section
    search on the strictly convex objective $\\log T \\mapsto \\mathrm{CE}(z / T, y) / \\ln 2$.
    Optional non-negative ``weights`` (e.g. OA/MDM stratum weights $1 / m_{i,s}$) yield
    exact weighted NELBO temperature calibration.
    """
    z = (
        logits_20.detach().float()
        if isinstance(logits_20, torch.Tensor)
        else torch.as_tensor(logits_20, dtype=torch.float32)
    )
    y = (
        targets_20.detach().long()
        if isinstance(targets_20, torch.Tensor)
        else torch.as_tensor(targets_20, dtype=torch.long)
    )
    z = z.reshape(-1, 20)
    y = y.reshape(-1)
    if z.shape[0] != y.shape[0]:
        raise ValueError(f"logits_20 rows {z.shape[0]} != targets_20 len {y.shape[0]}")

    if y.numel() == 0:
        return {
            "raw_bits_per_res": float("nan"),
            "calibrated_bits_per_res": float("nan"),
            "optimal_temperature": float("nan"),
            "delta_cal_bits": float("nan"),
            "n_scored_positions": 0,
        }

    if weights is not None:
        w = (
            weights.detach().to(device=z.device, dtype=torch.float64)
            if isinstance(weights, torch.Tensor)
            else torch.as_tensor(weights, device=z.device, dtype=torch.float64)
        ).reshape(-1)
        if w.shape[0] != y.shape[0]:
            raise ValueError(f"weights len {w.shape[0]} != targets len {y.shape[0]}")
        w_sum = float(w.sum().item())
        if w_sum <= 0.0:
            raise ValueError("Sum of weights must be positive")
        w = w / w_sum
    else:
        w = None

    # Center logits per row for numerical stability across extreme temperatures.
    z = z - z.max(dim=-1, keepdim=True).values
    y = y.to(device=z.device)

    def _bits_at_log_t(log_t: float) -> float:
        inv_t = math.exp(-float(log_t))
        ce = F.cross_entropy(z * inv_t, y, reduction="none").to(torch.float64)
        val = float((ce * w).sum().item()) if w is not None else float(ce.mean().item())
        return val / LN2

    raw_bits = _bits_at_log_t(0.0)

    a, b = float(log_t_bounds[0]), float(log_t_bounds[1])
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc = _bits_at_log_t(c)
    fd = _bits_at_log_t(d)
    for _ in range(int(n_iter)):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = _bits_at_log_t(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = _bits_at_log_t(d)

    best_log_t = 0.5 * (a + b)
    cand_bits = _bits_at_log_t(best_log_t)
    if cand_bits < raw_bits:
        cal_bits = cand_bits
        opt_t = math.exp(best_log_t)
    else:
        cal_bits = raw_bits
        opt_t = 1.0

    return {
        "raw_bits_per_res": float(raw_bits),
        "calibrated_bits_per_res": float(cal_bits),
        "optimal_temperature": float(opt_t),
        "delta_cal_bits": float(max(0.0, raw_bits - cal_bits)),
        "n_scored_positions": int(y.numel()),
    }


# --------------------------------------------------------------------------- #
# 1b. Memory-Safe 65-Point Log-Spaced Temperature Grid Calibration (Full-Vocab BPE)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_full_vocab_seq_bits_on_temp_grid(
    logits: torch.Tensor,
    targets: torch.Tensor | Sequence[int],
    *,
    temp_grid: np.ndarray = BPE_TEMP_GRID,
    max_temp_elements: int = 8_000_000,
) -> np.ndarray:
    """Evaluate exact full-vocabulary NLL total sequence bits across a 65-point log-T grid.

    Never materializes ``(N_tokens_cohort, |V|)`` in RAM: given one sequence's scored
    token logits ``(M, |V|)`` (with ``|V|`` up to 152k+), returns a compact ``(65,)``
    float64 vector of exact sequence total bits $\\sum_{t=1}^M -\\log_2 p(y_t \\mid T_k)$.
    """
    z = logits.detach().float()
    if z.ndim != 2:
        raise ValueError(f"logits must have shape (M, |V|), got {tuple(z.shape)}")
    y = (
        targets.detach().to(device=z.device, dtype=torch.long)
        if isinstance(targets, torch.Tensor)
        else torch.as_tensor(list(targets), device=z.device, dtype=torch.long)
    ).reshape(-1)
    if z.shape[0] != y.shape[0]:
        raise ValueError(f"logits rows {z.shape[0]} != targets len {y.shape[0]}")
    k_grid = int(temp_grid.shape[0])
    if y.numel() == 0:
        return np.zeros(k_grid, dtype=np.float64)

    # Shift each token's logits by its row max <= 0 so z_shifted * (1/T) <= 0 everywhere:
    # guaranteed zero overflow even at T = 0.20 on fp32 logits.
    row_max = z.max(dim=-1, keepdim=True).values
    z_shifted = z - row_max
    target_shifted_sum = float(
        z_shifted.gather(1, y.unsqueeze(1)).squeeze(1).to(torch.float64).sum().item()
    )

    inv_t_np = (1.0 / np.asarray(temp_grid, dtype=np.float64)).astype(np.float64)
    n_elem = max(1, int(z_shifted.numel()))
    chunk_k = max(1, min(k_grid, int(max_temp_elements) // n_elem))

    lse_sums = np.empty(k_grid, dtype=np.float64)
    if chunk_k == 1:
        for k_idx in range(k_grid):
            inv_t = float(inv_t_np[k_idx])
            if abs(inv_t - 1.0) <= 1e-12:
                lse = torch.logsumexp(z_shifted, dim=-1)
            else:
                lse = torch.logsumexp(z_shifted * inv_t, dim=-1)
            lse_sums[k_idx] = float(lse.to(torch.float64).sum().item())
    else:
        inv_t_tensor = torch.as_tensor(inv_t_np, device=z.device, dtype=torch.float32)
        for start in range(0, k_grid, chunk_k):
            stop = min(k_grid, start + chunk_k)
            scales = inv_t_tensor[start:stop].view(-1, 1, 1)
            # (chunk, M, |V|) -> logsumexp over |V| -> sum over M
            scaled = z_shifted.unsqueeze(0) * scales
            lse = torch.logsumexp(scaled, dim=-1).to(torch.float64).sum(dim=-1)
            lse_sums[start:stop] = lse.cpu().numpy()

    total_nats = lse_sums - inv_t_np * target_shifted_sum
    return np.maximum(0.0, total_nats / LN2)


def _lagrange_cubic_weights(s: float) -> np.ndarray:
    """4-point Lagrange cubic interpolation weights on uniform nodes {0, 1, 2, 3}."""
    w0 = -((s - 1.0) * (s - 2.0) * (s - 3.0)) / 6.0
    w1 = (s * (s - 2.0) * (s - 3.0)) / 2.0
    w2 = -(s * (s - 1.0) * (s - 3.0)) / 2.0
    w3 = (s * (s - 1.0) * (s - 2.0)) / 6.0
    return np.array([w0, w1, w2, w3], dtype=np.float64)


def _minimize_cubic_on_stencil(y4: np.ndarray, s_lo: float, s_hi: float) -> tuple[float, float]:
    """Minimize the unique cubic polynomial passing through ``(0, y0)..(3, y3)`` on ``[s_lo, s_hi]``."""
    y0, y1, y2, y3 = float(y4[0]), float(y4[1]), float(y4[2]), float(y4[3])
    # P(s) = c0 + c1*s + c2*s^2 + c3*s^3 on s in {0, 1, 2, 3}
    c0 = y0
    c1 = (-11.0 * y0 + 18.0 * y1 - 9.0 * y2 + 2.0 * y3) / 6.0
    c2 = (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) / 2.0
    c3 = (-y0 + 3.0 * y1 - 3.0 * y2 + y3) / 6.0

    def _eval(sv: float) -> float:
        return ((c3 * sv + c2) * sv + c1) * sv + c0

    candidates = [float(s_lo), float(s_hi)]
    for node in (0.0, 1.0, 2.0, 3.0):
        if s_lo <= node <= s_hi:
            candidates.append(node)

    # Stationary points of P'(s) = 3*c3*s^2 + 2*c2*s + c1 = 0
    if abs(c3) > 1e-14:
        disc = 4.0 * c2 * c2 - 12.0 * c3 * c1
        if disc >= 0.0:
            root_disc = math.sqrt(disc)
            for s_cand in ((-2.0 * c2 - root_disc) / (6.0 * c3), (-2.0 * c2 + root_disc) / (6.0 * c3)):
                if s_lo <= s_cand <= s_hi:
                    candidates.append(float(s_cand))
    elif abs(c2) > 1e-14:
        s_cand = -c1 / (2.0 * c2)
        if s_lo <= s_cand <= s_hi:
            candidates.append(float(s_cand))

    best_s = candidates[0]
    best_val = _eval(best_s)
    for sv in candidates[1:]:
        val = _eval(sv)
        if val < best_val:
            best_val = val
            best_s = sv
    return best_s, best_val


def interpolate_temp_grid_seq_bits(
    seq_grid_bits: np.ndarray,
    temperature: float,
    *,
    log_temp_grid: np.ndarray = BPE_LOG_TEMP_GRID,
) -> np.ndarray:
    """Evaluate per-sequence total bits at arbitrary ``temperature`` from ``(N, 65)`` grid curves.

    Uses vectorized 4-point cubic Lagrange interpolation in $\\ln T$ (exact at every grid node,
    including $T = 1.0$, and $< 10^{-6}$ bits/res interpolation error across $[0.20, 5.00]$).
    """
    arr = np.asarray(seq_grid_bits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_seq, k_grid = arr.shape
    if n_seq == 0:
        return np.zeros(0, dtype=np.float64)
    if k_grid != log_temp_grid.shape[0]:
        raise ValueError(f"Expected {log_temp_grid.shape[0]} temp grid columns, got {k_grid}")

    t_clamped = min(max(float(temperature), float(math.exp(log_temp_grid[0]))), float(math.exp(log_temp_grid[-1])))
    if abs(t_clamped - 1.0) <= 1e-12 and abs(float(log_temp_grid[BPE_TEMP_UNIT_INDEX])) <= 1e-12:
        return arr[:, BPE_TEMP_UNIT_INDEX].copy()

    u = math.log(t_clamped)
    u0 = float(log_temp_grid[0])
    step = float(log_temp_grid[1] - log_temp_grid[0])
    pos = (u - u0) / step
    j = int(min(max(math.floor(pos), 0), k_grid - 2))
    m = int(min(max(j - 1, 0), k_grid - 4))
    s = float(pos - float(m))
    weights = _lagrange_cubic_weights(s)
    return np.maximum(0.0, arr[:, m : m + 4] @ weights)


def fit_bpe_temp_grid_calibration(
    seq_grid_bits: np.ndarray,
    seq_aa_lengths: np.ndarray | Sequence[int],
    *,
    log_temp_grid: np.ndarray = BPE_LOG_TEMP_GRID,
) -> dict[str, Any]:
    """Fit Eq. (3b) optimal temperature $T^* \\in [0.20, 5.00]$ from ``(N, 65)`` sequence bit curves.

    Minimizes $\\sum_i B_i(T) / \\sum_i L_{\\mathrm{AA}, i}$ across the 65-point log-spaced grid
    with local 4-point cubic interpolation refinement around the grid minimum, strictly
    guaranteeing $\\Delta_{\\mathrm{cal}} = H(1) - H(T^*) \\ge 0$.
    """
    arr = np.asarray(seq_grid_bits, dtype=np.float64)
    lens = np.asarray(seq_aa_lengths, dtype=np.float64).reshape(-1)
    if arr.ndim != 2 or arr.shape[0] != lens.shape[0]:
        raise ValueError(f"Shape mismatch: seq_grid_bits {arr.shape} vs seq_aa_lengths {lens.shape}")
    total_aa = float(lens.sum())
    if arr.shape[0] == 0 or total_aa <= 0.0:
        return {
            "raw_bits_per_res": float("nan"),
            "calibrated_bits_per_res": float("nan"),
            "cal_bits_per_res": float("nan"),
            "optimal_temperature": float("nan"),
            "delta_cal_bits": float("nan"),
            "delta_cal_bits_per_res": float("nan"),
            "grid_curve_bits_per_res": [],
        }

    k_grid = arr.shape[1]
    curve = arr.sum(axis=0) / total_aa
    raw_bits = float(curve[BPE_TEMP_UNIT_INDEX])

    k_min = int(np.argmin(curve))
    m = int(min(max(k_min - 1, 0), k_grid - 4))
    s_lo = float(max(0, k_min - 1) - m)
    s_hi = float(min(k_grid - 1, k_min + 1) - m)
    best_s, _ = _minimize_cubic_on_stencil(curve[m : m + 4], s_lo, s_hi)
    u0 = float(log_temp_grid[0])
    step = float(log_temp_grid[1] - log_temp_grid[0])
    best_u = u0 + (float(m) + best_s) * step
    best_t = float(math.exp(min(max(best_u, float(log_temp_grid[0])), float(log_temp_grid[-1]))))

    cal_seq_bits = interpolate_temp_grid_seq_bits(arr, best_t, log_temp_grid=log_temp_grid)
    cand_bits = float(cal_seq_bits.sum() / total_aa)

    # Also compare the exact discrete grid argmin in case cubic slightly overshot near boundary
    grid_min_bits = float(curve[k_min])
    if grid_min_bits < cand_bits:
        cand_bits = grid_min_bits
        best_t = float(math.exp(float(log_temp_grid[k_min])))

    if cand_bits < raw_bits - 1e-15:
        cal_bits = cand_bits
        opt_t = best_t
    else:
        cal_bits = raw_bits
        opt_t = 1.0

    delta_cal = float(max(0.0, raw_bits - cal_bits))
    return {
        "raw_bits_per_res": float(raw_bits),
        "calibrated_bits_per_res": float(cal_bits),
        "cal_bits_per_res": float(cal_bits),
        "optimal_temperature": float(opt_t),
        "delta_cal_bits": delta_cal,
        "delta_cal_bits_per_res": delta_cal,
        "grid_min_temperature": float(math.exp(float(log_temp_grid[k_min]))),
        "grid_min_bits_per_res": float(grid_min_bits),
        "grid_curve_bits_per_res": [float(x) for x in curve.tolist()],
    }


def apply_bpe_temp_grid_calibration(
    seq_grid_bits: np.ndarray,
    seq_aa_lengths: np.ndarray | Sequence[int],
    temperature: float,
    *,
    log_temp_grid: np.ndarray = BPE_LOG_TEMP_GRID,
) -> dict[str, Any]:
    """Apply a transferred temperature $T^*$ (from ``seen_cath_matched``) to any cohort's ``(N, 65)`` grid."""
    arr = np.asarray(seq_grid_bits, dtype=np.float64)
    lens = np.asarray(seq_aa_lengths, dtype=np.float64).reshape(-1)
    total_aa = float(lens.sum()) if lens.size > 0 else 0.0
    if arr.shape[0] == 0 or total_aa <= 0.0:
        return {
            "raw_bits_per_res": float("nan"),
            "calibrated_bits_per_res": float("nan"),
            "cal_bits_per_res": float("nan"),
            "applied_temperature": float(temperature),
            "optimal_temperature": float("nan"),
            "delta_cal_bits": float("nan"),
            "delta_cal_bits_per_res": float("nan"),
            "per_seq_raw_bits": np.zeros(0, dtype=np.float64),
            "per_seq_cal_bits": np.zeros(0, dtype=np.float64),
        }

    raw_seq_bits = arr[:, BPE_TEMP_UNIT_INDEX].copy()
    cal_seq_bits = interpolate_temp_grid_seq_bits(arr, float(temperature), log_temp_grid=log_temp_grid)
    raw_bits = float(raw_seq_bits.sum() / total_aa)
    cal_bits = float(cal_seq_bits.sum() / total_aa)
    delta_cal = float(raw_bits - cal_bits)

    in_cohort = fit_bpe_temp_grid_calibration(arr, lens, log_temp_grid=log_temp_grid)
    return {
        "raw_bits_per_res": raw_bits,
        "calibrated_bits_per_res": cal_bits,
        "cal_bits_per_res": cal_bits,
        "applied_temperature": float(temperature),
        "optimal_temperature": float(temperature),
        "delta_cal_bits": delta_cal,
        "delta_cal_bits_per_res": delta_cal,
        "in_cohort_optimal_temperature": float(in_cohort["optimal_temperature"]),
        "in_cohort_calibrated_bits_per_res": float(in_cohort["calibrated_bits_per_res"]),
        "in_cohort_delta_cal_bits": float(in_cohort["delta_cal_bits"]),
        "per_seq_raw_bits": raw_seq_bits,
        "per_seq_cal_bits": cal_seq_bits,
    }


# --------------------------------------------------------------------------- #
# 2. Deterministic SplitMix64 Masking (Batch-Invariant, Matching Stage-1/2)
# --------------------------------------------------------------------------- #


def _u64_to_i64(val: int) -> int:
    val &= (1 << 64) - 1
    return val - (1 << 64) if val >= (1 << 63) else val


_SM_C0 = _u64_to_i64(0x9E3779B97F4A7C15)
_SM_C1 = _u64_to_i64(0xD1B54A32D192ED03)
_SM_C2 = _u64_to_i64(0x94D049BB133111EB)
_SM_M1 = _u64_to_i64(0xBF58476D1CE4E5B9)
_SM_M2 = _u64_to_i64(0x94D049BB133111EB)


def _splitmix64_priorities_np(seq_idx: int, draw_idx: int, seq_len: int, seed: int) -> np.ndarray:
    """Deterministic uint64 priorities of shape ``(seq_len,)`` for ``(seq_idx, draw_idx)``."""
    mask64 = (1 << 64) - 1
    base = (
        (int(seed) & mask64)
        + ((int(seq_idx) & mask64) * 0x9E3779B97F4A7C15)
        + ((int(draw_idx) & mask64) * 0x517CC1B727220A95)
        + 0x94D049BB133111EB
    ) & mask64
    pos = np.arange(int(seq_len), dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = np.uint64(base) + pos * np.uint64(0xD1B54A32D192ED03)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def deterministic_fixed_rate_mask(
    seq_idx: int,
    seq_len: int,
    *,
    draw_idx: int,
    mask_rate: float = 0.15,
    eval_seed: int = 20261141,
) -> np.ndarray:
    """Deterministic boolean mask of shape ``(seq_len,)`` masking ``round(mask_rate * L)`` sites."""
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    k_mask = max(1, min(int(seq_len), int(round(float(seq_len) * float(mask_rate)))))
    prio = _splitmix64_priorities_np(seq_idx, draw_idx, seq_len, eval_seed)
    order = np.argsort(prio, kind="mergesort")
    mask = np.zeros(seq_len, dtype=np.bool_)
    mask[order[:k_mask]] = True
    return mask


def deterministic_mdm_stratum_mask(
    seq_idx: int,
    seq_len: int,
    *,
    stratum: int,
    n_strata: int = DEFAULT_MDM_STRATA,
    eval_seed: int = 20261129,
) -> tuple[np.ndarray, int, float]:
    """Deterministic OA-ARDM / MDM stratum mask ``(mask, n_mask, u_stratum)``.

    Exact 16-stratum estimator matching ``src/capability/supply_demand/evaluation.py``:
      $u_{i,s} = (s + ((i + 7 s) \\bmod S + 0.5) / S) / S$,
      $m_{i,s} = \\mathrm{clip}(\\lfloor u_{i,s} L \\rfloor + 1, 1, L)$.
    Averaging $\\frac{1}{m_{i,s}} \\sum_{j \\in M_{i,s}} -\\log_2 p_\\theta(x_j \\mid x_{\\setminus M_{i,s}})$
    over $s = 0, \\dots, S-1$ yields an unbiased per-residue joint NELBO upper bound on
    $-\\frac{1}{L} \\log_2 p_\\theta(x)$.
    """
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    if not (0 <= stratum < n_strata):
        raise ValueError(f"stratum must be in [0, {n_strata - 1}], got {stratum}")
    off = (int(seq_idx) + 7 * int(stratum)) % int(n_strata)
    u = (float(stratum) + (float(off) + 0.5) / float(n_strata)) / float(n_strata)
    m_mask = max(1, min(int(seq_len), int(math.floor(u * float(seq_len))) + 1))
    prio = _splitmix64_priorities_np(seq_idx, stratum, seq_len, eval_seed)
    order = np.argsort(prio, kind="mergesort")
    mask = np.zeros(seq_len, dtype=np.bool_)
    mask[order[:m_mask]] = True
    return mask, m_mask, u


def deterministic_loo_positions(
    seq_idx: int,
    seq_len: int,
    *,
    n_probes: int = DEFAULT_LOO_PROBES,
    eval_seed: int = 20261153,
) -> np.ndarray:
    """Select ``min(n_probes, seq_len)`` deterministic unique 0-based probe positions."""
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    k = max(1, min(int(seq_len), int(n_probes)))
    prio = _splitmix64_priorities_np(seq_idx, 0, seq_len, eval_seed)
    order = np.argsort(prio, kind="mergesort")
    return np.sort(order[:k]).astype(np.int64)


# --------------------------------------------------------------------------- #
# 3. Total & Active Non-Embedding Parameter Accounting (Dense + MoE)
# --------------------------------------------------------------------------- #


def _infer_moe_routing_counts(model: nn.Module, config: Any = None) -> tuple[int, int]:
    """Infer ``(num_experts, num_experts_per_tok)`` from HF/custom model config or ModuleLists."""
    cfg = config if config is not None else getattr(model, "config", None)
    num_experts = 1
    experts_per_tok = 1
    if cfg is not None:
        for attr in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 1:
                num_experts = int(val)
                break
        for attr in ("num_experts_per_tok", "experts_per_token", "moe_top_k", "num_selected_experts", "top_k"):
            # Guard against generation `top_k=50` on standard HF PretrainedConfig when num_experts == 1!
            if attr == "top_k" and num_experts <= 1:
                continue
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and 1 <= val <= max(1, num_experts):
                experts_per_tok = int(val)
                break

    if num_experts <= 1:
        for mod_name, mod in model.named_modules():
            if isinstance(mod, nn.ModuleList) and mod_name.endswith("experts") and len(mod) > 1:
                num_experts = len(mod)
                for parent_name, parent_mod in model.named_modules():
                    if mod_name.startswith(parent_name) and parent_name != mod_name:
                        for attr in ("top_k", "num_experts_per_tok", "experts_per_token"):
                            v = getattr(parent_mod, attr, None)
                            if isinstance(v, int) and 1 <= v < num_experts:
                                experts_per_tok = int(v)
                                break
                break

    if num_experts <= 1:
        return 1, 1
    experts_per_tok = max(1, min(int(num_experts), int(experts_per_tok)))
    return int(num_experts), int(experts_per_tok)


def count_model_parameters(model: nn.Module, config: Any = None) -> dict[str, Any]:
    """Count total, embedding/vocab-head, and total/active non-embedding parameters.

    Follows the Kaplan/Chinchilla/foundational-PLM-theory convention:
    ``P_non_emb`` excludes lookup embedding tables (``nn.Embedding``) and untied 2D
    vocabulary output projection matrices (``lm_head.weight``, ``embed_out.weight``,
    ``output_projection.weight``, ``decoder.weight`` inside LM heads, etc.), while
    deduplicating weight-tied pointers via ``data_ptr()``.

    For sparse Mixture-of-Experts models (``ProGen3``, ``Dayhoff`` / Jamba, ``ProtGPT3`` /
    Mixtral), routed multi-expert FFN banks are scaled by ``num_experts_per_tok / num_experts``
    per layer (respecting hybrid Jamba dense layers where ``len(experts) == 1``) to report
    both ``n_non_embedding_params_total`` and ``n_non_embedding_params_active``.
    """
    seen_ptrs: set[int] = set()
    emb_ptrs: set[int] = set()
    emb_dims: set[tuple[int, int]] = set()

    num_experts, num_experts_per_tok = _infer_moe_routing_counts(model, config=config)

    # Map parameter data_ptr -> per-token active fraction for ModuleList expert banks.
    routed_ptr_fraction: dict[int, float] = {}
    dense_single_expert_ptrs: set[int] = set()
    for mod_name, mod in model.named_modules():
        low_mod = mod_name.lower()
        if isinstance(mod, nn.ModuleList) and (low_mod == "experts" or low_mod.endswith(".experts")):
            n_bank = len(mod)
            if n_bank > 1:
                k_act = min(n_bank, num_experts_per_tok if num_experts > 1 else 1)
                frac = float(k_act) / float(n_bank)
                for p in mod.parameters():
                    routed_ptr_fraction[int(p.data_ptr())] = frac
            elif n_bank == 1:
                for p in mod.parameters():
                    dense_single_expert_ptrs.add(int(p.data_ptr()))

    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            for p in mod.parameters(recurse=False):
                emb_ptrs.add(int(p.data_ptr()))
                if p.ndim == 2:
                    emb_dims.add((int(p.shape[0]), int(p.shape[1])))

    vocab_head_suffixes = (
        "lm_head.weight",
        "lm_head.decoder.weight",
        "embed_out.weight",
        "output_projection.weight",
        "predictions.decoder.weight",
        "cls.predictions.decoder.weight",
        ".w_out.weight",
        "w_out.weight",
        "sequence_head.weight",
    )

    total = 0
    emb = 0
    non_emb_active_float = 0.0
    fallback_moe_frac = (
        float(num_experts_per_tok) / float(num_experts)
        if (num_experts > 1 and num_experts_per_tok < num_experts)
        else 1.0
    )

    for name, p in model.named_parameters():
        ptr = int(p.data_ptr())
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        n = int(p.numel())
        total += n
        low_name = name.lower()
        is_untied_vocab_head = (
            p.ndim == 2
            and (
                any(low_name == suf or low_name.endswith("." + suf.lstrip(".")) for suf in vocab_head_suffixes)
                or (low_name.endswith("decoder.weight") and (int(p.shape[0]), int(p.shape[1])) in emb_dims)
            )
        )
        is_emb_name = (
            ptr in emb_ptrs
            or is_untied_vocab_head
            or "embed_tokens" in low_name
            or "word_embeddings" in low_name
            or "position_embeddings" in low_name
            or "wte." in low_name
            or "wpe." in low_name
            or low_name.endswith(".w_s.weight")
            or low_name == "w_s.weight"
        )
        if is_emb_name:
            emb += n
            continue

        if ptr in routed_ptr_fraction:
            non_emb_active_float += float(n) * routed_ptr_fraction[ptr]
        elif ptr in dense_single_expert_ptrs:
            non_emb_active_float += float(n)
        elif (
            fallback_moe_frac < 1.0
            and ".experts." in low_name
            and "shared_expert" not in low_name
            and "router" not in low_name
            and ".gate." not in low_name
        ):
            non_emb_active_float += float(n) * fallback_moe_frac
        else:
            non_emb_active_float += float(n)

    non_emb_total = max(1, total - emb)
    non_emb_active = max(1, min(non_emb_total, int(round(non_emb_active_float))))
    return {
        "n_params_total": int(total),
        "n_params_emb": int(emb),
        "n_params_non_emb": int(non_emb_total),
        "n_non_embedding_params_total": int(non_emb_total),
        "n_non_embedding_params_active": int(non_emb_active),
        "moe_num_experts": int(num_experts),
        "moe_num_experts_per_tok": int(num_experts_per_tok),
        "active_non_emb_fraction": float(non_emb_active) / float(non_emb_total),
    }


# --------------------------------------------------------------------------- #
# 4. Vectorized B = 2,000 Cluster-Resampling Bootstrap (seed = 20261203)
# --------------------------------------------------------------------------- #


def _derive_seed(base_seed: int, tag: str) -> int:
    digest = hashlib.blake2b(f"{int(base_seed)}|{tag}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def record_cluster_key(rec: Any, *, fallback_idx: int = 0) -> str:
    """Canonical cluster-resampling key per audit sequence or 3D/MSA panel record.

    Priority order:
      1. ``cath_h`` if non-empty
      2. ``cath_t`` if non-empty
      3. ``depth_bucket:record_id`` (stratified within each of the 5 UniRef50 depth buckets)
      4. ``design_series`` / ``cath_id`` / ``family_id`` / ``record_id``
    """
    def _get(k: str) -> Any:
        return rec.get(k, "") if isinstance(rec, Mapping) else getattr(rec, k, "")

    cath_h = str(_get("cath_h") or "").strip()
    if cath_h:
        return f"cath_h:{cath_h}"
    cath_t = str(_get("cath_t") or "").strip()
    if cath_t:
        return f"cath_t:{cath_t}"

    rec_id = str(_get("record_id") or _get("protein_id") or _get("id") or f"idx_{fallback_idx}").strip()
    depth_bucket = str(_get("depth_bucket") or "").strip()
    if depth_bucket:
        return f"{depth_bucket}:{rec_id}"

    uniref50_id = str(_get("uniref50_id") or "").strip()
    if uniref50_id:
        return f"uniref50:{uniref50_id}"

    design_series = str(_get("design_series") or "").strip()
    if design_series:
        return f"design_series:{design_series}"

    cath_id = str(_get("cath_id") or "").strip()
    if cath_id:
        return f"cath_id:{cath_id}"

    family_id = str(_get("family_id") or "").strip()
    if family_id:
        return f"family_id:{family_id}"

    return f"record:{rec_id}"


def summarize_bootstrap_replicates(
    value: float,
    replicates: np.ndarray | None,
) -> dict[str, float]:
    """Format point estimate and ``B`` bootstrap replicates as ``(value, bootstrap_se, ci95_low, ci95_high)``."""
    val = float(value)
    if not math.isfinite(val) or replicates is None or replicates.size == 0:
        return {
            "value": val,
            "bootstrap_se": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    finite = np.asarray(replicates, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {
            "value": val,
            "bootstrap_se": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    se = float(np.std(finite, ddof=1)) if finite.size >= 2 else 0.0
    lo, hi = np.quantile(finite, [0.025, 0.975])
    return {
        "value": val,
        "bootstrap_se": se,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def _group_by_cluster(
    records: Sequence[Any],
) -> tuple[list[str], np.ndarray]:
    """Map ``N`` records to ``G`` sorted unique cluster keys and integer cluster indices ``(N,)``."""
    raw_keys = [record_cluster_key(rec, fallback_idx=i) for i, rec in enumerate(records)]
    unique_keys = sorted(set(raw_keys))
    key_to_gid = {k: gid for gid, k in enumerate(unique_keys)}
    gids = np.asarray([key_to_gid[k] for k in raw_keys], dtype=np.int64)
    return unique_keys, gids


def cluster_bootstrap_ratio_matrix(
    records: Sequence[Any],
    numerators: np.ndarray,
    weights: np.ndarray,
    *,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    seed_tag: str = "default",
) -> dict[str, Any]:
    """Vectorized cluster-resampling bootstrap for $K$ ratio estimators sharing ``records`` & ``weights``.

    Parameters
    ----------
    records:
        Sequence of length ``N`` (``AuditSequenceRecord``, ``Paired3DRecord``, or dicts).
    numerators:
        Float64 array of shape ``(N, K)`` where ``numerators[i, k]`` is record ``i``'s
        weighted sum contribution (e.g. ``bits_per_res_i * L_i``) for quantity ``k``.
    weights:
        Positive float64 array of shape ``(N,)`` (e.g. ``L_i`` or scored site count).

    Returns
    -------
    Dict with ``point`` ``(K,)``, ``replicates`` ``(B, K)``, ``n_clusters``, and ``summaries`` list.
    """
    num = np.asarray(numerators, dtype=np.float64)
    if num.ndim == 1:
        num = num[:, None]
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    n_rec, n_cols = num.shape
    if n_rec != len(records) or w.shape[0] != n_rec:
        raise ValueError(
            f"Length mismatch: records={len(records)}, numerators={num.shape}, weights={w.shape}"
        )
    w_tot = float(w.sum())
    if n_rec == 0 or w_tot <= 0.0:
        nan_pt = np.full(n_cols, np.nan, dtype=np.float64)
        return {
            "point": nan_pt,
            "replicates": np.empty((0, n_cols), dtype=np.float64),
            "n_clusters": 0,
            "summaries": [summarize_bootstrap_replicates(float("nan"), None) for _ in range(n_cols)],
        }

    unique_keys, gids = _group_by_cluster(records)
    n_clusters = len(unique_keys)
    point = num.sum(axis=0) / w_tot

    if n_clusters <= 1:
        reps = np.repeat(point[None, :], int(n_draws), axis=0)
        return {
            "point": point,
            "replicates": reps,
            "n_clusters": int(n_clusters),
            "summaries": [summarize_bootstrap_replicates(float(point[k]), reps[:, k]) for k in range(n_cols)],
        }

    cluster_num = np.zeros((n_clusters, n_cols), dtype=np.float64)
    cluster_w = np.zeros(n_clusters, dtype=np.float64)
    np.add.at(cluster_num, gids, num)
    np.add.at(cluster_w, gids, w)

    rng = np.random.default_rng(_derive_seed(int(seed), seed_tag))
    probs = np.full(n_clusters, 1.0 / float(n_clusters), dtype=np.float64)
    counts = rng.multinomial(n_clusters, probs, size=int(n_draws)).astype(np.float64)
    denom = np.maximum(counts @ cluster_w, 1e-12)
    reps = (counts @ cluster_num) / denom[:, None]

    return {
        "point": point,
        "replicates": reps,
        "n_clusters": int(n_clusters),
        "summaries": [summarize_bootstrap_replicates(float(point[k]), reps[:, k]) for k in range(n_cols)],
    }


def compute_split_cluster_bootstrap(
    records: Sequence[Any],
    seq_raw_bits: np.ndarray,
    seq_weights: np.ndarray,
    *,
    seq_cal_bits: np.ndarray | None = None,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    seed_tag: str = "split",
) -> dict[str, Any]:
    """Compute joint cluster-resampling bootstrap for a split's raw/cal entropy and $\\Delta_{\\mathrm{cal}}$."""
    raw_b = np.asarray(seq_raw_bits, dtype=np.float64).reshape(-1)
    w = np.asarray(seq_weights, dtype=np.float64).reshape(-1)
    if seq_cal_bits is not None:
        cal_b = np.asarray(seq_cal_bits, dtype=np.float64).reshape(-1)
        cols = np.column_stack([raw_b, cal_b, raw_b - cal_b])
    else:
        cols = raw_b[:, None]

    boot = cluster_bootstrap_ratio_matrix(
        records,
        cols,
        w,
        n_draws=n_draws,
        seed=seed,
        seed_tag=seed_tag,
    )
    out: dict[str, Any] = {
        "n_clusters": int(boot["n_clusters"]),
        "bootstrap_draws": int(n_draws),
        "bootstrap_seed": int(seed),
        "bits_per_res": boot["summaries"][0],
        "_replicates_raw": boot["replicates"][:, 0] if boot["replicates"].size else np.zeros(0, dtype=np.float64),
    }
    if seq_cal_bits is not None and len(boot["summaries"]) >= 3:
        out["calibrated_bits_per_res"] = boot["summaries"][1]
        out["delta_cal_bits"] = boot["summaries"][2]
        out["_replicates_cal"] = (
            boot["replicates"][:, 1] if boot["replicates"].size else np.zeros(0, dtype=np.float64)
        )
    return out


# --------------------------------------------------------------------------- #
# 5. Eq. (3a) Three-Tier Conservation, Horvitz-Thompson Corpus Integral & b_ext
# --------------------------------------------------------------------------- #


def compute_three_tier_decomposition(
    h_seen: float,
    h_unseen_homolog: float,
    h_unseen_fold: float,
    *,
    h_seen_cal: float | None = None,
    h_unseen_homolog_cal: float | None = None,
    h_unseen_fold_cal: float | None = None,
    seen_replicates: Mapping[str, np.ndarray] | None = None,
    unseen_homolog_replicates: Mapping[str, np.ndarray] | None = None,
    unseen_fold_replicates: Mapping[str, np.ndarray] | None = None,
    h0_bits: float = H0_BITS,
) -> dict[str, Any]:
    """Compute exact Eq. (3a) RHS 3-tier absorbed bits, Eq. (3b) calibrated version, and 95% CIs.

    Identity:
      ``delta_h_univ + delta_h_spec + delta_h_res == H_0 - H_seen``
    """
    h_s = float(h_seen)
    h_uh = float(h_unseen_homolog)
    h_uf = float(h_unseen_fold)

    dh_univ = float(h0_bits - h_uf)
    dh_spec = float(h_uf - h_uh)
    dh_res = float(h_uh - h_s)
    dh_total = float(h0_bits - h_s)
    conservation_err = abs((dh_univ + dh_spec + dh_res) - dh_total)

    out: dict[str, Any] = {
        "H_0_bits": float(h0_bits),
        "H_seen_bits": h_s,
        "H_unseen_homolog_bits": h_uh,
        "H_unseen_fold_bits": h_uf,
        "delta_h_univ": dh_univ,
        "delta_h_spec": dh_spec,
        "delta_h_res": dh_res,
        "delta_h_total": dh_total,
        "conservation_abs_error": float(conservation_err),
    }

    has_raw_reps = (
        seen_replicates is not None
        and unseen_homolog_replicates is not None
        and unseen_fold_replicates is not None
        and seen_replicates.get("raw") is not None
        and unseen_homolog_replicates.get("raw") is not None
        and unseen_fold_replicates.get("raw") is not None
        and len(seen_replicates["raw"]) > 0
        and len(unseen_homolog_replicates["raw"]) == len(seen_replicates["raw"])
        and len(unseen_fold_replicates["raw"]) == len(seen_replicates["raw"])
    )
    if has_raw_reps:
        rs = np.asarray(seen_replicates["raw"], dtype=np.float64)  # type: ignore[index]
        ruh = np.asarray(unseen_homolog_replicates["raw"], dtype=np.float64)  # type: ignore[index]
        ruf = np.asarray(unseen_fold_replicates["raw"], dtype=np.float64)  # type: ignore[index]
        out["bootstrap"] = {
            "H_seen_bits": summarize_bootstrap_replicates(h_s, rs),
            "H_unseen_homolog_bits": summarize_bootstrap_replicates(h_uh, ruh),
            "H_unseen_fold_bits": summarize_bootstrap_replicates(h_uf, ruf),
            "delta_h_univ": summarize_bootstrap_replicates(dh_univ, float(h0_bits) - ruf),
            "delta_h_spec": summarize_bootstrap_replicates(dh_spec, ruf - ruh),
            "delta_h_res": summarize_bootstrap_replicates(dh_res, ruh - rs),
            "delta_h_total": summarize_bootstrap_replicates(dh_total, float(h0_bits) - rs),
        }

    if h_seen_cal is not None and h_unseen_homolog_cal is not None and h_unseen_fold_cal is not None:
        hs_c = float(h_seen_cal)
        huh_c = float(h_unseen_homolog_cal)
        huf_c = float(h_unseen_fold_cal)
        dh_univ_c = float(h0_bits - huf_c)
        dh_spec_c = float(huf_c - huh_c)
        dh_res_c = float(huh_c - hs_c)
        dh_tot_c = float(h0_bits - hs_c)
        dc_s = float(h_s - hs_c)
        dc_uh = float(h_uh - huh_c)
        dc_uf = float(h_uf - huf_c)
        cal_block: dict[str, Any] = {
            "H_seen_cal_bits": hs_c,
            "H_unseen_homolog_cal_bits": huh_c,
            "H_unseen_fold_cal_bits": huf_c,
            "delta_h_univ_cal": dh_univ_c,
            "delta_h_spec_cal": dh_spec_c,
            "delta_h_res_cal": dh_res_c,
            "delta_h_total_cal": dh_tot_c,
            "delta_cal_seen": dc_s,
            "delta_cal_unseen_homolog": dc_uh,
            "delta_cal_unseen_fold": dc_uf,
        }
        has_cal_reps = (
            has_raw_reps
            and seen_replicates.get("cal") is not None  # type: ignore[union-attr]
            and unseen_homolog_replicates.get("cal") is not None  # type: ignore[union-attr]
            and unseen_fold_replicates.get("cal") is not None  # type: ignore[union-attr]
            and len(seen_replicates["cal"]) == len(seen_replicates["raw"])  # type: ignore[index]
            and len(unseen_homolog_replicates["cal"]) == len(seen_replicates["raw"])  # type: ignore[index]
            and len(unseen_fold_replicates["cal"]) == len(seen_replicates["raw"])  # type: ignore[index]
        )
        if has_cal_reps:
            rs = np.asarray(seen_replicates["raw"], dtype=np.float64)  # type: ignore[index]
            ruh = np.asarray(unseen_homolog_replicates["raw"], dtype=np.float64)  # type: ignore[index]
            ruf = np.asarray(unseen_fold_replicates["raw"], dtype=np.float64)  # type: ignore[index]
            rsc = np.asarray(seen_replicates["cal"], dtype=np.float64)  # type: ignore[index]
            ruhc = np.asarray(unseen_homolog_replicates["cal"], dtype=np.float64)  # type: ignore[index]
            rufc = np.asarray(unseen_fold_replicates["cal"], dtype=np.float64)  # type: ignore[index]
            cal_block["bootstrap"] = {
                "H_seen_cal_bits": summarize_bootstrap_replicates(hs_c, rsc),
                "H_unseen_homolog_cal_bits": summarize_bootstrap_replicates(huh_c, ruhc),
                "H_unseen_fold_cal_bits": summarize_bootstrap_replicates(huf_c, rufc),
                "delta_h_univ_cal": summarize_bootstrap_replicates(dh_univ_c, float(h0_bits) - rufc),
                "delta_h_spec_cal": summarize_bootstrap_replicates(dh_spec_c, rufc - ruhc),
                "delta_h_res_cal": summarize_bootstrap_replicates(dh_res_c, ruhc - rsc),
                "delta_h_total_cal": summarize_bootstrap_replicates(dh_tot_c, float(h0_bits) - rsc),
                "delta_cal_seen": summarize_bootstrap_replicates(dc_s, rs - rsc),
                "delta_cal_unseen_homolog": summarize_bootstrap_replicates(dc_uh, ruh - ruhc),
                "delta_cal_unseen_fold": summarize_bootstrap_replicates(dc_uf, ruf - rufc),
            }
        out["calibrated"] = cal_block
    return out


def compute_horvitz_thompson_corpus_estimate(
    bucket_eval_stats: Mapping[str, Mapping[str, Any]],
    population_bucket_stats: Mapping[str, Mapping[str, Any]],
    *,
    n_params_non_emb: int,
    n_non_embedding_params_active: int | None = None,
    n_params_total: int | None = None,
    bucket_bootstrap_replicates: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    h0_bits: float = H0_BITS,
    population_key: str = "total_residues",
) -> dict[str, Any]:
    """Compute Horvitz-Thompson corpus bits explained and total/active apparent ``bits/param``.

    For each family/cluster-depth bucket $b \\in \\{\\text{singleton}, \\text{small},
    \\text{medium}, \\text{deep}, \\text{ultra\\_deep}\\}$ with full-UniRef50 population
    residue count $T_b$ and sampled bucket mean entropy $\\hat{h}_b(\\theta)$ (residue-weighted):

      $\\Delta \\hat{h}_b(\\theta) = H_0 - \\hat{h}_b(\\theta)$
      $\\hat{B}_{\\mathrm{total}}(\\theta) = \\sum_b T_b \\, \\Delta \\hat{h}_b(\\theta)$
      $\\hat{c}_{\\mathrm{app,total}}(\\theta) = \\hat{B}_{\\mathrm{total}}(\\theta) / P_{\\mathrm{non\\_emb,total}}$
      $\\hat{c}_{\\mathrm{app,active}}(\\theta) = \\hat{B}_{\\mathrm{total}}(\\theta) / P_{\\mathrm{non\\_emb,active}}$
    """
    if n_params_non_emb <= 0:
        raise ValueError(f"n_params_non_emb must be > 0, got {n_params_non_emb}")
    p_non_emb_total = int(n_params_non_emb)
    p_non_emb_active = (
        int(n_non_embedding_params_active)
        if (n_non_embedding_params_active is not None and int(n_non_embedding_params_active) > 0)
        else p_non_emb_total
    )
    p_tot = int(n_params_total) if (n_params_total is not None and n_params_total > 0) else p_non_emb_total

    per_bucket: dict[str, dict[str, Any]] = {}
    b_total = 0.0
    b_var = 0.0
    t_total = 0
    n_clusters_total = 0
    b_total_cal = 0.0
    has_cal = True

    b_reps_raw: np.ndarray | None = None
    b_reps_cal: np.ndarray | None = None
    has_boot_raw = bucket_bootstrap_replicates is not None
    has_boot_cal = bucket_bootstrap_replicates is not None

    for b_name in DEPTH_BUCKET_ORDER:
        if b_name not in bucket_eval_stats or b_name not in population_bucket_stats:
            continue
        ev = bucket_eval_stats[b_name]
        pop = population_bucket_stats[b_name]
        t_b = int(pop.get(population_key, pop.get("total_residues", 0)))
        n_pop = int(pop.get("n_clusters", 0))
        h_b = float(ev["bits_per_res"])
        dh_b = float(h0_bits - h_b)
        se_h_b = float(ev.get("se_bits_per_res", 0.0))
        contrib_bits = float(t_b) * dh_b
        contrib_var = (float(t_b) * se_h_b) ** 2

        b_total += contrib_bits
        b_var += contrib_var
        t_total += t_b
        n_clusters_total += n_pop

        h_b_cal = ev.get("calibrated_bits_per_res")
        if h_b_cal is not None and math.isfinite(float(h_b_cal)):
            dh_b_cal = float(h0_bits - float(h_b_cal))
            b_total_cal += float(t_b) * dh_b_cal
        else:
            has_cal = False
            dh_b_cal = None

        if has_boot_raw and bucket_bootstrap_replicates is not None:
            b_rep_entry = bucket_bootstrap_replicates.get(b_name)
            if b_rep_entry is not None and b_rep_entry.get("raw") is not None and len(b_rep_entry["raw"]) > 0:
                r_raw = np.asarray(b_rep_entry["raw"], dtype=np.float64)
                contrib_rep = float(t_b) * (float(h0_bits) - r_raw)
                if b_reps_raw is None:
                    b_reps_raw = contrib_rep
                elif b_reps_raw.shape == contrib_rep.shape:
                    b_reps_raw = b_reps_raw + contrib_rep
                else:
                    has_boot_raw = False
            else:
                has_boot_raw = False

        if has_boot_cal and has_cal and bucket_bootstrap_replicates is not None:
            b_rep_entry = bucket_bootstrap_replicates.get(b_name)
            if b_rep_entry is not None and b_rep_entry.get("cal") is not None and len(b_rep_entry["cal"]) > 0:
                r_cal = np.asarray(b_rep_entry["cal"], dtype=np.float64)
                contrib_cal_rep = float(t_b) * (float(h0_bits) - r_cal)
                if b_reps_cal is None:
                    b_reps_cal = contrib_cal_rep
                elif b_reps_cal.shape == contrib_cal_rep.shape:
                    b_reps_cal = b_reps_cal + contrib_cal_rep
                else:
                    has_boot_cal = False
            else:
                has_boot_cal = False

        per_bucket[b_name] = {
            "population_clusters_N_b": n_pop,
            "population_residues_T_b": t_b,
            "sample_n_sequences": int(ev.get("n_sequences", 0)),
            "sample_n_residues": int(ev.get("n_residues", 0)),
            "H_b_bits_per_res": h_b,
            "delta_h_b_bits_per_res": dh_b,
            "se_H_b_bits_per_res": se_h_b,
            "delta_h_b_cal_bits_per_res": dh_b_cal,
            "B_b_bits": contrib_bits,
            "B_b_gbits": contrib_bits / 1e9,
        }

    b_se = math.sqrt(max(0.0, b_var))
    c_app_total_non_emb = b_total / float(p_non_emb_total)
    c_app_active_non_emb = b_total / float(p_non_emb_active)
    c_app_se = b_se / float(p_non_emb_total)
    c_app_active_se = b_se / float(p_non_emb_active)
    c_app_all_params = b_total / float(p_tot)
    corpus_mean_dh = (b_total / float(t_total)) if t_total > 0 else float("nan")
    corpus_mean_h = (float(h0_bits) - corpus_mean_dh) if math.isfinite(corpus_mean_dh) else float("nan")

    result: dict[str, Any] = {
        "population_key": population_key,
        "population_total_clusters_N": int(n_clusters_total),
        "population_total_residues_T": int(t_total),
        "n_params_non_emb": int(p_non_emb_total),
        "n_non_embedding_params_total": int(p_non_emb_total),
        "n_non_embedding_params_active": int(p_non_emb_active),
        "n_params_total": int(p_tot),
        "corpus_weighted_H_bits_per_res": float(corpus_mean_h),
        "corpus_weighted_delta_h_bits_per_res": float(corpus_mean_dh),
        "B_total_bits": float(b_total),
        "B_total_gbits": float(b_total / 1e9),
        "B_total_se_bits": float(b_se),
        "c_app_bits_per_non_emb_param": float(c_app_total_non_emb),
        "c_app_total_bits_per_param": float(c_app_total_non_emb),
        "c_app_active_bits_per_param": float(c_app_active_non_emb),
        "c_app_se_bits_per_non_emb_param": float(c_app_se),
        "c_app_active_se_bits_per_param": float(c_app_active_se),
        "c_app_bits_per_total_param": float(c_app_all_params),
        "per_bucket": per_bucket,
    }
    if has_cal and per_bucket:
        c_cal_tot = b_total_cal / float(p_non_emb_total)
        c_cal_act = b_total_cal / float(p_non_emb_active)
        result["B_total_cal_bits"] = float(b_total_cal)
        result["B_total_cal_gbits"] = float(b_total_cal / 1e9)
        result["c_app_cal_bits_per_non_emb_param"] = float(c_cal_tot)
        result["c_app_cal_total_bits_per_param"] = float(c_cal_tot)
        result["c_app_cal_active_bits_per_param"] = float(c_cal_act)

    if has_boot_raw and b_reps_raw is not None and t_total > 0:
        boot_dict: dict[str, Any] = {
            "B_total_bits": summarize_bootstrap_replicates(b_total, b_reps_raw),
            "B_total_gbits": summarize_bootstrap_replicates(b_total / 1e9, b_reps_raw / 1e9),
            "corpus_weighted_delta_h_bits_per_res": summarize_bootstrap_replicates(
                corpus_mean_dh, b_reps_raw / float(t_total)
            ),
            "corpus_weighted_H_bits_per_res": summarize_bootstrap_replicates(
                corpus_mean_h, float(h0_bits) - (b_reps_raw / float(t_total))
            ),
            "c_app_total_bits_per_param": summarize_bootstrap_replicates(
                c_app_total_non_emb, b_reps_raw / float(p_non_emb_total)
            ),
            "c_app_active_bits_per_param": summarize_bootstrap_replicates(
                c_app_active_non_emb, b_reps_raw / float(p_non_emb_active)
            ),
        }
        if has_boot_cal and has_cal and b_reps_cal is not None:
            boot_dict["B_total_cal_bits"] = summarize_bootstrap_replicates(b_total_cal, b_reps_cal)
            boot_dict["B_total_cal_gbits"] = summarize_bootstrap_replicates(
                b_total_cal / 1e9, b_reps_cal / 1e9
            )
            boot_dict["c_app_cal_total_bits_per_param"] = summarize_bootstrap_replicates(
                b_total_cal / float(p_non_emb_total), b_reps_cal / float(p_non_emb_total)
            )
            boot_dict["c_app_cal_active_bits_per_param"] = summarize_bootstrap_replicates(
                b_total_cal / float(p_non_emb_active), b_reps_cal / float(p_non_emb_active)
            )
        result["bootstrap"] = boot_dict
    return result


def compute_multitrack_b_ext(
    h_conditioned: float,
    *,
    h_unconditioned: float | None = None,
    h_seq_reference: float | None = None,
    h0_bits: float = H0_BITS,
) -> dict[str, Any]:
    """Compute multi-track / structure-conditioned external supply $b_{\\mathrm{ext}}(Z)$ (bits/res)."""
    h_cond = float(h_conditioned)
    total_explained = float(h0_bits - h_cond)
    out: dict[str, Any] = {
        "H_0_bits": float(h0_bits),
        "H_seq_given_Z_bits": h_cond,
        "total_bits_explained_given_Z": total_explained,
    }
    if h_unconditioned is not None and math.isfinite(float(h_unconditioned)):
        h_uncond = float(h_unconditioned)
        seq_only_explained = float(h0_bits - h_uncond)
        b_ext = float(h_uncond - h_cond)
        out.update(
            {
                "H_seq_given_null_Z_bits": h_uncond,
                "seq_only_bits_explained": seq_only_explained,
                "b_ext_bits_per_res": b_ext,
                "chain_rule_abs_error": float(abs((seq_only_explained + b_ext) - total_explained)),
                "b_ext_share_of_total_explained": (
                    float(b_ext / total_explained) if abs(total_explained) > 1e-12 else float("nan")
                ),
            }
        )
    if h_seq_reference is not None and math.isfinite(float(h_seq_reference)):
        h_ref = float(h_seq_reference)
        out["H_seq_reference_bits"] = h_ref
        out["b_ext_vs_seq_reference_bits_per_res"] = float(h_ref - h_cond)
    return out


def compute_paired_b_ext_with_bootstrap(
    records: Sequence[Any],
    conditioned_seq_bits: np.ndarray,
    baseline_seq_bits: np.ndarray,
    weights: np.ndarray,
    *,
    conditioned_cal_seq_bits: np.ndarray | None = None,
    baseline_cal_seq_bits: np.ndarray | None = None,
    h0_bits: float = H0_BITS,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    seed_tag: str = "paired_b_ext",
) -> dict[str, Any]:
    """Compute paired $b_{\\mathrm{ext}} = H_{\\mathrm{base}} - H_{\\mathrm{cond}}$ with joint cluster bootstrap.

    Resamples clusters jointly across baseline (`empty` / `shuffled` / `col_align=off`) and
    conditioned (`true` / `col_align=on`) arms so within-protein pairing variance reduction
    is preserved exactly.
    """
    cond_b = np.asarray(conditioned_seq_bits, dtype=np.float64).reshape(-1)
    base_b = np.asarray(baseline_seq_bits, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    has_cal = conditioned_cal_seq_bits is not None and baseline_cal_seq_bits is not None

    if has_cal:
        cond_c = np.asarray(conditioned_cal_seq_bits, dtype=np.float64).reshape(-1)
        base_c = np.asarray(baseline_cal_seq_bits, dtype=np.float64).reshape(-1)
        cols = np.column_stack([cond_b, base_b, base_b - cond_b, cond_c, base_c, base_c - cond_c])
    else:
        cols = np.column_stack([cond_b, base_b, base_b - cond_b])

    boot = cluster_bootstrap_ratio_matrix(
        records,
        cols,
        w,
        n_draws=n_draws,
        seed=seed,
        seed_tag=seed_tag,
    )
    h_cond = float(boot["point"][0])
    h_base = float(boot["point"][1])
    out = compute_multitrack_b_ext(h_cond, h_unconditioned=h_base, h0_bits=h0_bits)
    out["b_ext_raw_bits_per_res"] = float(out["b_ext_bits_per_res"])
    out["se_b_ext_raw_bits_per_res"] = float(boot["summaries"][2]["bootstrap_se"])
    out["n_clusters"] = int(boot["n_clusters"])
    out["bootstrap"] = {
        "H_seq_given_Z_bits": boot["summaries"][0],
        "H_seq_given_null_Z_bits": boot["summaries"][1],
        "b_ext_bits_per_res": boot["summaries"][2],
    }
    if has_cal and len(boot["summaries"]) >= 6:
        h_cond_c = float(boot["point"][3])
        h_base_c = float(boot["point"][4])
        b_ext_c = float(boot["point"][5])
        out["b_ext_cal_bits_per_res"] = b_ext_c
        out["se_b_ext_cal_bits_per_res"] = float(boot["summaries"][5]["bootstrap_se"])
        out["calibrated"] = {
            "H_seq_given_Z_cal_bits": h_cond_c,
            "H_seq_given_null_Z_cal_bits": h_base_c,
            "b_ext_cal_bits_per_res": b_ext_c,
            "delta_cal_conditioned": float(h_cond - h_cond_c),
            "delta_cal_baseline": float(h_base - h_base_c),
            "bootstrap": {
                "H_seq_given_Z_cal_bits": boot["summaries"][3],
                "H_seq_given_null_Z_cal_bits": boot["summaries"][4],
                "b_ext_cal_bits_per_res": boot["summaries"][5],
            },
        }
    return out


# --------------------------------------------------------------------------- #
# 6. Inter-Tier Length-Matched IPW Reweighting & Subsetting for Eq. (3a)
# --------------------------------------------------------------------------- #

DEFAULT_EQ3A_LENGTH_BINS: tuple[tuple[str, int, int], ...] = (
    ("50_79", 50, 79),
    ("80_119", 80, 119),
    ("120_169", 120, 169),
    ("170_229", 170, 229),
    ("230_299", 230, 299),
    ("300_384", 300, 384),
)


def compute_length_matched_ipw_weights(
    target_lengths: Sequence[int] | np.ndarray,
    candidate_lengths: Sequence[int] | np.ndarray,
    *,
    length_bins: Sequence[tuple[str, int, int]] = DEFAULT_EQ3A_LENGTH_BINS,
) -> dict[str, Any]:
    """Compute 6-bin inverse-propensity length weights matching candidate lengths to target lengths."""
    t_len = np.asarray(target_lengths, dtype=np.float64).reshape(-1)
    c_len = np.asarray(candidate_lengths, dtype=np.float64).reshape(-1)
    if t_len.size == 0 or c_len.size == 0:
        raise ValueError("target_lengths and candidate_lengths must be non-empty")

    weights = np.ones_like(c_len, dtype=np.float64)
    per_bin: dict[str, dict[str, Any]] = {}
    t_n = float(t_len.size)
    c_n = float(c_len.size)

    for b_name, lo, hi in length_bins:
        t_m = (t_len >= float(lo)) & (t_len <= float(hi))
        c_m = (c_len >= float(lo)) & (c_len <= float(hi))
        t_frac = float(t_m.sum()) / t_n
        c_cnt = int(c_m.sum())
        c_frac = float(c_cnt) / c_n
        if c_cnt > 0 and t_frac > 0.0:
            w_bin = t_frac / c_frac
        elif c_cnt > 0:
            w_bin = 0.0
        else:
            w_bin = 0.0
        weights[c_m] = w_bin
        per_bin[str(b_name)] = {
            "min_len": int(lo),
            "max_len": int(hi),
            "target_count": int(t_m.sum()),
            "target_frac": round(t_frac, 6),
            "candidate_count": c_cnt,
            "candidate_frac": round(c_frac, 6),
            "inverse_propensity_weight": round(w_bin, 6),
        }

    w_sum = float(weights.sum())
    if w_sum <= 0.0:
        weights = np.ones_like(c_len, dtype=np.float64)
        w_sum = float(weights.sum())
    w_sq_sum = float(np.sum(weights * weights))
    kish_ess = (w_sum * w_sum) / max(w_sq_sum, 1e-12)

    unw_mean = float(c_len.mean())
    unw_res_mean = float(np.sum(c_len * c_len) / max(float(c_len.sum()), 1.0))
    rew_mean = float(np.sum(weights * c_len) / w_sum)
    rew_res_mean = float(np.sum(weights * c_len * c_len) / max(float(np.sum(weights * c_len)), 1.0))
    tgt_mean = float(t_len.mean())
    tgt_res_mean = float(np.sum(t_len * t_len) / max(float(t_len.sum()), 1.0))

    return {
        "weights": weights,
        "effective_sample_size_kish": float(kish_ess),
        "target_seq_mean_len": tgt_mean,
        "target_res_weighted_mean_len": tgt_res_mean,
        "unweighted_seq_mean_len": unw_mean,
        "unweighted_res_weighted_mean_len": unw_res_mean,
        "reweighted_seq_mean_len": rew_mean,
        "reweighted_res_weighted_mean_len": rew_res_mean,
        "per_bin": per_bin,
    }


def compute_length_matched_three_tier_from_sequences(
    seen_records: Sequence[Any],
    seen_seq_bits_per_res: Sequence[float] | np.ndarray,
    unseen_homolog_records: Sequence[Any],
    unseen_homolog_seq_bits_per_res: Sequence[float] | np.ndarray,
    unseen_fold_records: Sequence[Any],
    unseen_fold_seq_bits_per_res: Sequence[float] | np.ndarray,
    *,
    seen_cal_seq_bits_per_res: Sequence[float] | np.ndarray | None = None,
    unseen_homolog_cal_seq_bits_per_res: Sequence[float] | np.ndarray | None = None,
    unseen_fold_cal_seq_bits_per_res: Sequence[float] | np.ndarray | None = None,
    length_bins: Sequence[tuple[str, int, int]] = DEFAULT_EQ3A_LENGTH_BINS,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    h0_bits: float = H0_BITS,
) -> dict[str, Any]:
    """Compute exact 6-bin IPW length-matched Eq. (3a) decomposition from per-sequence entropies."""
    def _lens(recs: Sequence[Any]) -> np.ndarray:
        out_l = []
        for r in recs:
            val = r.get("seq_len") if isinstance(r, Mapping) else getattr(r, "seq_len", None)
            if val is None:
                seq = r.get("sequence", "") if isinstance(r, Mapping) else getattr(r, "sequence", "")
                val = len(seq)
            out_l.append(float(val))
        return np.asarray(out_l, dtype=np.float64)

    l_s = _lens(seen_records)
    l_uh = _lens(unseen_homolog_records)
    l_uf = _lens(unseen_fold_records)

    ipw_uh = compute_length_matched_ipw_weights(l_s, l_uh, length_bins=length_bins)
    ipw_uf = compute_length_matched_ipw_weights(l_s, l_uf, length_bins=length_bins)

    w_s = l_s
    w_uh = ipw_uh["weights"] * l_uh
    w_uf = ipw_uf["weights"] * l_uf

    b_s = np.asarray(seen_seq_bits_per_res, dtype=np.float64).reshape(-1)
    b_uh = np.asarray(unseen_homolog_seq_bits_per_res, dtype=np.float64).reshape(-1)
    b_uf = np.asarray(unseen_fold_seq_bits_per_res, dtype=np.float64).reshape(-1)

    has_cal = (
        seen_cal_seq_bits_per_res is not None
        and unseen_homolog_cal_seq_bits_per_res is not None
        and unseen_fold_cal_seq_bits_per_res is not None
    )
    c_s = np.asarray(seen_cal_seq_bits_per_res, dtype=np.float64).reshape(-1) if has_cal else None
    c_uh = np.asarray(unseen_homolog_cal_seq_bits_per_res, dtype=np.float64).reshape(-1) if has_cal else None
    c_uf = np.asarray(unseen_fold_cal_seq_bits_per_res, dtype=np.float64).reshape(-1) if has_cal else None

    boot_s = compute_split_cluster_bootstrap(
        seen_records,
        b_s * w_s,
        w_s,
        seq_cal_bits=(c_s * w_s) if c_s is not None else None,
        n_draws=n_draws,
        seed=seed,
        seed_tag="eq3a_lm_seen",
    )
    boot_uh = compute_split_cluster_bootstrap(
        unseen_homolog_records,
        b_uh * w_uh,
        w_uh,
        seq_cal_bits=(c_uh * w_uh) if c_uh is not None else None,
        n_draws=n_draws,
        seed=seed,
        seed_tag="eq3a_lm_uh",
    )
    boot_uf = compute_split_cluster_bootstrap(
        unseen_fold_records,
        b_uf * w_uf,
        w_uf,
        seq_cal_bits=(c_uf * w_uf) if c_uf is not None else None,
        n_draws=n_draws,
        seed=seed,
        seed_tag="eq3a_lm_uf",
    )

    h_s = float(np.sum(b_s * w_s) / np.sum(w_s))
    h_uh = float(np.sum(b_uh * w_uh) / np.sum(w_uh))
    h_uf = float(np.sum(b_uf * w_uf) / np.sum(w_uf))
    hs_c = float(np.sum(c_s * w_s) / np.sum(w_s)) if c_s is not None else None
    huh_c = float(np.sum(c_uh * w_uh) / np.sum(w_uh)) if c_uh is not None else None
    huf_c = float(np.sum(c_uf * w_uf) / np.sum(w_uf)) if c_uf is not None else None

    def _reps(bt: Mapping[str, Any]) -> dict[str, np.ndarray]:
        d = {"raw": bt["_replicates_raw"]}
        if "_replicates_cal" in bt:
            d["cal"] = bt["_replicates_cal"]
        return d

    decomp = compute_three_tier_decomposition(
        h_s,
        h_uh,
        h_uf,
        h_seen_cal=hs_c,
        h_unseen_homolog_cal=huh_c,
        h_unseen_fold_cal=huf_c,
        seen_replicates=_reps(boot_s),
        unseen_homolog_replicates=_reps(boot_uh),
        unseen_fold_replicates=_reps(boot_uf),
        h0_bits=h0_bits,
    )
    decomp["length_matching_diagnostics"] = {
        "method": "6_bin_inverse_propensity_to_seen_cath_matched",
        "seen_seq_mean_len": ipw_uf["target_seq_mean_len"],
        "seen_res_weighted_mean_len": ipw_uf["target_res_weighted_mean_len"],
        "unseen_homolog_unweighted_seq_mean_len": ipw_uh["unweighted_seq_mean_len"],
        "unseen_homolog_reweighted_seq_mean_len": ipw_uh["reweighted_seq_mean_len"],
        "unseen_homolog_kish_ess": ipw_uh["effective_sample_size_kish"],
        "unseen_fold_unweighted_seq_mean_len": ipw_uf["unweighted_seq_mean_len"],
        "unseen_fold_reweighted_seq_mean_len": ipw_uf["reweighted_seq_mean_len"],
        "unseen_fold_kish_ess": ipw_uf["effective_sample_size_kish"],
    }
    return decomp


def reweight_split_summary_to_target_length(
    split_summary: Mapping[str, Any],
    *,
    source_seq_mean_len: float,
    source_res_weighted_len: float,
    target_res_weighted_len: float,
) -> dict[str, float | None]:
    """Moment-exact IPW length standardization from ``(bits_per_res, seq_mean_bits_per_res)``.

    Uses the exact identity $\\bar{h}_{\\mathrm{res}} - \\bar{h}_{\\mathrm{seq}} = \\beta_s (\\tilde{L}_{\\mathrm{res}, s} - \\bar{L}_s)$
    to evaluate a split's residue-weighted entropy at the common reference length $\\tilde{L}_{\\mathrm{target}}$.
    """
    h_res = split_summary.get("bits_per_res")
    if h_res is None or not math.isfinite(float(h_res)):
        return {"raw_bits": None, "cal_bits": None, "length_slope_bits_per_aa": None}
    h_res_f = float(h_res)
    h_seq = split_summary.get("seq_mean_bits_per_res")
    len_gap_within = float(source_res_weighted_len) - float(source_seq_mean_len)
    if h_seq is not None and math.isfinite(float(h_seq)) and len_gap_within > 1.0:
        slope = (h_res_f - float(h_seq)) / len_gap_within
        shift = slope * (float(target_res_weighted_len) - float(source_res_weighted_len))
    else:
        slope = 0.0
        shift = 0.0
    h_raw_lm = float(np.clip(h_res_f + shift, 0.0, 50.0))
    h_cal = split_summary.get("calibrated_bits_per_res")
    h_cal_lm: float | None = None
    if h_cal is not None and math.isfinite(float(h_cal)):
        h_cal_lm = float(np.clip(float(h_cal) + shift, 0.0, 50.0))
    return {
        "raw_bits": h_raw_lm,
        "cal_bits": h_cal_lm,
        "length_slope_bits_per_aa": float(slope),
    }
