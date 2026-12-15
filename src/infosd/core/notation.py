"""Canonical InfoSD notation definitions, publication labels, and supply-demand ledger helpers (Eq. 1-19)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

# Canonical InfoSD symbol groups (docs/foundational-plm-theory.md, Ch. 1-4, Eq. 1-15).
CANONICAL_GLOBAL_SYMBOLS: tuple[str, ...] = (
    "K_total",
    "K_reuse",
    "K_instance",
    "K_global",
    "K_cluster",
    "s_n",
    "delta_K_cond",
    "cP",
)

CANONICAL_PER_UNIT_SYMBOLS: tuple[str, ...] = (
    "H_0",
    "L_T",
    "L_H",
    "L_F",
    "L_H_cal",
    "L_F_cal",
    "delta_h_global",
    "delta_h_global_cal",
    "delta_h_cluster",
    "delta_h_instance",
    "delta_h_reuse",
    "delta_cal",
    "delta_cal_star",
)

CANONICAL_DYNAMICS_SYMBOLS: tuple[str, ...] = (
    "c",
    "c_inf",
    "c_used",
    "c_reuse",
    "c_instance",
    "eta",
    "P_star",
    "W",
    "E_gen",
    "E_mem",
)

CANONICAL_SYMBOLS: tuple[str, ...] = (
    *CANONICAL_GLOBAL_SYMBOLS,
    *CANONICAL_PER_UNIT_SYMBOLS,
    *CANONICAL_DYNAMICS_SYMBOLS,
)

# Publication-ready axis labels and table headers aligned with foundational-plm-theory.md.
CANONICAL_AXIS_LABELS: dict[str, str] = {
    "K_total": r"$K_{\mathrm{total}} = K_{\mathrm{reuse}} + K_{\mathrm{instance}}$ (bits)",
    "K_reuse": r"$K_{\mathrm{reuse}} = K_{\mathrm{global}} + K_{\mathrm{cluster}}$ (bits)",
    "K_instance": r"$K_{\mathrm{instance}}$ (bits)",
    "K_global": r"$K_{\mathrm{global}}$ (bits)",
    "K_cluster": r"$K_{\mathrm{cluster}} = A\bigl(\sum_{m=1}^{M} s(n_m)\bigr)^{\alpha}$ (bits)",
    "s_n": r"$s(n) \in [0, 1]$",
    "delta_K_cond": r"$\Delta K_{\mathrm{cond}} = K_{\mathrm{reuse}}(Y) - K_{\mathrm{reuse}}(Y \mid X)$ (bits)",
    "cP": r"$c P$ (bits)",
    "H_0": r"$H_0$ (bits/unit)",
    "L_T": r"$L_T$ (bits/unit)",
    "L_H": r"$L_H$ (bits/unit)",
    "L_F": r"$L_F$ (bits/unit)",
    "L_H_cal": r"$L_H^{\mathrm{cal}}$ (bits/unit)",
    "L_F_cal": r"$L_F^{\mathrm{cal}}$ (bits/unit)",
    "delta_h_global": r"$\Delta h_{\mathrm{global}} = H_0 - L_F$ (bits/unit)",
    "delta_h_global_cal": r"$\Delta h_{\mathrm{global}}^{\mathrm{cal}} = H_0 - L_F^{\mathrm{cal}}$ (bits/unit)",
    "delta_h_cluster": r"$\Delta h_{\mathrm{cluster}} = L_F^{\mathrm{cal}} - L_H^{\mathrm{cal}}$ (bits/unit)",
    "delta_h_instance": r"$\Delta h_{\mathrm{instance}} = [L_H^{\mathrm{cal}} - L_T]_+$ (bits/unit)",
    "delta_h_reuse": r"$\Delta h_{\mathrm{reuse}} = H_0 - L_H^{\mathrm{cal}}$ (bits/unit)",
    "delta_cal": r"$\Delta_{\mathrm{cal}}$ (bits/unit)",
    "delta_cal_star": r"$\Delta_{\mathrm{cal}}^*$ (bits/unit)",
    "c": r"$c = D[H_0 - L_T]_+ / P$ (bits/param)",
    "c_inf": r"$c_{\infty}$ (bits/param)",
    "c_used": r"$c_{\mathrm{used}}(E) = c_{\mathrm{reuse}}(E) + c_{\mathrm{instance}}(E)$ (bits/param)",
    "c_reuse": r"$c_{\mathrm{reuse}}(E) = K_{\mathrm{reuse}}(E) / P$ (bits/param)",
    "c_instance": r"$c_{\mathrm{instance}}(E) = D \Delta h_{\mathrm{instance}}(E) / P$ (bits/param)",
    "eta": r"$\eta = cP / K_{\mathrm{reuse}}$",
    "P_star": r"$P^* = K_{\mathrm{reuse}} / c$",
    "W": r"$W = E_{\mathrm{mem}} / E_{\mathrm{gen}}$",
    "E_gen": r"$E_{\mathrm{gen}}$",
    "E_mem": r"$E_{\mathrm{mem}}$",
}


def compute_supply_demand_ledger(
    *,
    c: float,
    total_params: float,
    k_global_bits: float,
    k_cluster_bits: float,
    k_instance_bits: float = 0.0,
) -> dict[str, float]:
    """Evaluate canonical Eq. (1)-(3) InfoSD demand K_reuse/K_total, supply cP, ratio eta, and sizing P_star."""
    if c <= 0.0:
        raise ValueError(f"Effective per-parameter capacity c must be positive, got {c}")
    k_reuse = float(k_global_bits) + float(k_cluster_bits)
    k_total = k_reuse + float(k_instance_bits)
    c_p = float(c) * float(total_params)
    eta = (c_p / k_reuse) if k_reuse > 0.0 else float("inf")
    p_star = k_reuse / float(c)
    return {
        "K_global": float(k_global_bits),
        "K_cluster": float(k_cluster_bits),
        "K_reuse": k_reuse,
        "K_instance": float(k_instance_bits),
        "K_total": k_total,
        "c": float(c),
        "cP": c_p,
        "eta": eta,
        "P_star": p_star,
    }


def compute_multitarget_p_star(
    k_reuse_by_target: Mapping[str, float],
    c_inf_by_target: Mapping[str, float],
    *,
    total_params: float | None = None,
) -> dict[str, Any]:
    """Evaluate Eq. (10): P* = sum_{q=1}^Q K_{reuse,q} / c_{inf,q} and joint eta = P / P*."""
    if not k_reuse_by_target:
        raise ValueError("k_reuse_by_target must be non-empty")
    per_target: dict[str, dict[str, float]] = {}
    p_star_total = 0.0
    for q, k_q in k_reuse_by_target.items():
        if q not in c_inf_by_target:
            raise ValueError(f"Missing c_inf calibration for target {q!r}")
        c_q = float(c_inf_by_target[q])
        if c_q <= 0.0:
            raise ValueError(f"c_inf for target {q!r} must be positive, got {c_q}")
        k_val = max(0.0, float(k_q))
        p_q = k_val / c_q
        p_star_total += p_q
        per_target[str(q)] = {"K_reuse": k_val, "c_inf": c_q, "P_star_contribution": p_q}
    out: dict[str, Any] = {"P_star": p_star_total, "by_target": per_target}
    if total_params is not None:
        p_f = float(total_params)
        out["P"] = p_f
        out["eta"] = (p_f / p_star_total) if p_star_total > 0.0 else float("inf")
        out["static_regularity_share"] = (p_star_total / p_f) if p_f > 0.0 else float("inf")
    return out


def compute_capacity_decomposition(
    *,
    k_reuse_encoded_bits: float,
    d_tokens: float,
    delta_h_instance_bits_per_unit: float,
    total_params: float,
    c_inf: float | None = None,
) -> dict[str, float]:
    """Evaluate Eq. (12) & Eq. (15): c_used = c_reuse + c_instance and normalized share / c_inf."""
    p_f = float(total_params)
    if p_f <= 0.0:
        raise ValueError(f"total_params must be positive, got {total_params}")
    c_reuse = max(0.0, float(k_reuse_encoded_bits)) / p_f
    c_instance = float(d_tokens) * max(0.0, float(delta_h_instance_bits_per_unit)) / p_f
    c_used = c_reuse + c_instance
    out: dict[str, float] = {
        "c_reuse": c_reuse,
        "c_instance": c_instance,
        "c_used": c_used,
    }
    if c_inf is not None:
        if float(c_inf) <= 0.0:
            raise ValueError(f"c_inf must be positive, got {c_inf}")
        out["c_reuse_share"] = c_reuse / float(c_inf)
        out["c_instance_share"] = c_instance / float(c_inf)
        out["c_used_share"] = c_used / float(c_inf)
    return out


def load_infosd_json(path: str | Path) -> Any:
    """Load an InfoSD JSON receipt directly from disk without mutating or remapping keys."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
