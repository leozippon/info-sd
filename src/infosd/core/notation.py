"""Canonical InfoSD notation definitions, publication labels, and supply-demand ledger helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Canonical InfoSD symbol groups (docs/foundational-plm-theory.md, Ch. 1-4).
CANONICAL_GLOBAL_SYMBOLS: tuple[str, ...] = (
    "K",
    "K_reuse",
    "K_instance",
    "K_global",
    "K_cluster",
    "s_n",
    "B_ext",
    "cP",
)

CANONICAL_PER_UNIT_SYMBOLS: tuple[str, ...] = (
    "H_0",
    "L_T",
    "L_H",
    "L_F",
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
    "K": r"$K = K_{\mathrm{reuse}} + K_{\mathrm{instance}}$ (bits)",
    "K_reuse": r"$K_{\mathrm{reuse}} = K_{\mathrm{global}} + K_{\mathrm{cluster}}$ (bits)",
    "K_instance": r"$K_{\mathrm{instance}}$ (bits)",
    "K_global": r"$K_{\mathrm{global}}$ (bits)",
    "K_cluster": r"$K_{\mathrm{cluster}} = A\bigl(\sum_{m=1}^{M} s(n_m)\bigr)^{\alpha}$ (bits)",
    "s_n": r"$s(n) \in [0, 1]$",
    "B_ext": r"$B_{\mathrm{ext}}$ (bits)",
    "cP": r"$c P$ (bits)",
    "H_0": r"$H_0$ (bits/unit)",
    "L_T": r"$L_T$ (bits/unit)",
    "L_H": r"$L_H$ (bits/unit)",
    "L_F": r"$L_F$ (bits/unit)",
    "L_F_cal": r"$L_F^{\mathrm{cal}}$ (bits/unit)",
    "delta_h_global": r"$\Delta h_{\mathrm{global}} = H_0 - L_F$ (bits/unit)",
    "delta_h_global_cal": r"$\Delta h_{\mathrm{global}}^{\mathrm{cal}} = H_0 - L_F^{\mathrm{cal}}$ (bits/unit)",
    "delta_h_cluster": r"$\Delta h_{\mathrm{cluster}} = L_F - L_H$ (bits/unit)",
    "delta_h_instance": r"$\Delta h_{\mathrm{instance}} = L_H - L_T$ (bits/unit)",
    "delta_h_reuse": r"$\Delta h_{\mathrm{reuse}} = H_0 - L_H$ (bits/unit)",
    "delta_cal": r"$\Delta_{\mathrm{cal}}$ (bits/unit)",
    "delta_cal_star": r"$\Delta_{\mathrm{cal}}^*$ (bits/unit)",
    "c": r"$c = D[H_0 - L_T]_+ / P$ (bits/param)",
    "c_inf": r"$c_{\infty}$ (bits/param)",
    "eta": r"$\eta = cP / [K_{\mathrm{reuse}} - B_{\mathrm{ext}}]_+$",
    "P_star": r"$P^* = [K_{\mathrm{reuse}} - B_{\mathrm{ext}}]_+ / c$",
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
    b_ext_bits: float = 0.0,
) -> dict[str, float]:
    """Evaluate canonical InfoSD demand K_reuse / K, supply cP, ratio eta, and sizing P_star."""
    if c <= 0.0:
        raise ValueError(f"Effective per-parameter capacity c must be positive, got {c}")
    k_reuse = float(k_global_bits) + float(k_cluster_bits)
    k_total = k_reuse + float(k_instance_bits)
    net_demand = max(0.0, k_reuse - float(b_ext_bits))
    c_p = float(c) * float(total_params)
    eta = (c_p / net_demand) if net_demand > 0.0 else float("inf")
    p_star = net_demand / float(c)
    return {
        "K_global": float(k_global_bits),
        "K_cluster": float(k_cluster_bits),
        "K_reuse": k_reuse,
        "K_instance": float(k_instance_bits),
        "K": k_total,
        "c": float(c),
        "cP": c_p,
        "B_ext": float(b_ext_bits),
        "net_reusable_demand_bits": net_demand,
        "eta": eta,
        "P_star": p_star,
    }


def load_infosd_json(path: str | Path) -> Any:
    """Load an InfoSD JSON receipt directly from disk without mutating or remapping keys."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
