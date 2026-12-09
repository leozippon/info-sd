"""Canonical InfoSD notation definitions, display labels, and read-only legacy JSON compatibility."""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

# Bidirectional canonical <-> legacy field pairs (canonical InfoSD key first, legacy key second).
CANONICAL_TO_LEGACY_KEY_PAIRS: tuple[tuple[str, str], ...] = (
    # Global demand ledger (bits / Mbit / Gbit)
    ("K_shared", "K_univ"),
    ("K_shared_bits", "K_univ_bits"),
    ("K_shared_mbit", "K_univ_mbit"),
    ("K_shared_gbit", "K_univ_gbit"),
    ("K_family", "K_spec"),
    ("K_family_bits", "K_spec_bits"),
    ("K_family_mbit", "K_spec_mbit"),
    ("K_family_gbit", "K_spec_gbit"),
    ("K_family_at_M_full_bits", "K_spec_at_M_full_bits"),
    ("K_individual", "K_res"),
    ("K_individual_bits", "K_res_bits"),
    ("K_individual_mbit", "K_res_mbit"),
    ("K_individual_gbit", "K_res_gbit"),
    ("K_reuse", "K_useful"),
    ("K_reuse_bits", "K_useful_bits"),
    ("K_reuse_mbit", "K_useful_mbit"),
    ("K_reuse_gbit", "K_useful_gbit"),
    ("K_reuse_net_bits", "K_useful_net_bits"),
    ("K_reuse_prequential_mdl_bits", "K_useful_prequential_mdl_bits"),
    # Supply & corpus cumulative saved bit traffic
    ("B_corpus", "corpus_saved_bits"),
    ("B_corpus_bits", "total_saved_bits"),
    ("B_corpus_gbit", "corpus_saved_gbit"),
    ("c_t", "c_eff_bits_per_param"),
    ("c_core_t", "c_core_bits_per_param"),
    ("c_tot_t", "c_total_bits_per_param"),
    ("c_infty", "c_inf_bits_per_param"),
    # Three-tier per-sequence cross-entropy losses (bits/res)
    ("H_t", "H_train"),
    ("H_h", "H_unseen_homolog"),
    ("H_f", "H_unseen_fold"),
    ("H_t_cal", "H_train_cal"),
    ("H_h_cal", "H_unseen_homolog_cal"),
    ("H_f_cal", "H_unseen_fold_cal"),
    ("L_T", "H_train"),
    ("L_H", "H_unseen_homolog"),
    ("L_F", "H_unseen_fold"),
    # Three-tier per-sequence entropy gains (bits/res)
    ("delta_h_shared", "delta_h_univ"),
    ("delta_h_shared_raw", "delta_h_univ_raw"),
    ("delta_h_shared_cal", "delta_h_univ_cal"),
    ("delta_h_shared_cal_ind", "delta_h_univ_cal_ind"),
    ("delta_h_family", "delta_h_spec"),
    ("delta_h_family_raw", "delta_h_spec_raw"),
    ("delta_h_family_cal", "delta_h_spec_cal"),
    ("delta_h_family_cal_ind", "delta_h_spec_cal_ind"),
    ("delta_h_individual", "delta_h_res"),
    ("delta_h_individual_raw", "delta_h_res_raw"),
    ("delta_h_individual_cal", "delta_h_res_cal"),
    ("delta_h_reuse", "delta_h_useful"),
    ("delta_h_reuse_cal", "delta_h_useful_cal"),
    # Sizing & supply-demand ratio
    ("eta_t", "eta"),
    ("P_star_M_t", "P_star"),
    ("P_star_M_t_params", "P_star_total_params"),
)

LEGACY_TO_CANONICAL_KEYS: dict[str, list[str]] = {}
CANONICAL_TO_LEGACY_KEYS: dict[str, str] = {}
for _can_k, _leg_k in CANONICAL_TO_LEGACY_KEY_PAIRS:
    LEGACY_TO_CANONICAL_KEYS.setdefault(_leg_k, []).append(_can_k)
    CANONICAL_TO_LEGACY_KEYS.setdefault(_can_k, _leg_k)

# Publication-ready axis labels and table headers aligned with finalized InfoSD Overleaf notation.
CANONICAL_AXIS_LABELS: dict[str, str] = {
    "K": r"$K = K_{\mathrm{reuse}} + K_{\mathrm{individual}}$ (bits)",
    "K_reuse": r"$K_{\mathrm{reuse}} = K_{\mathrm{shared}} + K_{\mathrm{family}}$ (bits)",
    "K_shared": r"$K_{\mathrm{shared}}$ (bits)",
    "K_family": r"$K_{\mathrm{family}} = A M^{\alpha}$ (bits)",
    "K_individual": r"$K_{\mathrm{individual}}$ (bits)",
    "c_t": r"$c(t)$ (bits/param)",
    "c_core_t": r"$c_{\mathrm{core}}(t)$ (bits/param)",
    "c_tot_t": r"$c_{\mathrm{tot}}(t)$ (bits/param)",
    "c_infty": r"$c_{\infty}$ (bits/param)",
    "S_t": r"$S(t) = c(t)\,P + B_{\mathrm{ext}}$ (bits)",
    "B_ext": r"$B_{\mathrm{ext}}$ (bits)",
    "B_corpus": r"$B_{\mathrm{corpus}}$ (bits)",
    "L_T": r"$L_T$ ($H_t$, bits/res)",
    "L_H": r"$L_H$ ($H_h$, bits/res)",
    "L_F": r"$L_F$ ($H_f$, bits/res)",
    "H_t": r"$H_t$ (bits/res)",
    "H_h": r"$H_h$ (bits/res)",
    "H_f": r"$H_f$ (bits/res)",
    "H_f_cal": r"$H_f^{\mathrm{cal}}$ (bits/res)",
    "delta_h_shared": r"$\Delta h_{\mathrm{shared}}$ (bits/res)",
    "delta_h_shared_cal": r"$\Delta h_{\mathrm{shared}}^{\mathrm{cal}}$ (bits/res)",
    "delta_h_family": r"$\Delta h_{\mathrm{family}}$ (bits/res)",
    "delta_h_family_cal": r"$\Delta h_{\mathrm{family}}^{\mathrm{cal}}$ (bits/res)",
    "delta_h_individual": r"$\Delta h_{\mathrm{individual}}$ (bits/res)",
    "delta_h_reuse": r"$\Delta h_{\mathrm{reuse}}$ (bits/res)",
    "Delta_cal": r"$\Delta_{\mathrm{cal}}$ (bits/res)",
    "W": r"$W = E_{\mathrm{mem}} / E_{\mathrm{gen}}$",
    "eta_t": r"$\eta(t) = c(t)\,P / [K_{\mathrm{reuse}} - B_{\mathrm{ext}}]_+$",
    "P_star_M_t": r"$P^*(M, t) = [K_{\mathrm{shared}} + A M^{\alpha} - B_{\mathrm{ext}}]_+ / c(t)$",
}


def compute_supply_demand_ledger(
    *,
    c_t: float,
    total_params: float,
    k_shared_bits: float,
    k_family_bits: float,
    k_individual_bits: float = 0.0,
    b_ext_bits: float = 0.0,
) -> dict[str, float]:
    """Evaluate canonical InfoSD supply S(t), demand K_reuse / K, ratio eta(t), and sizing P*(M, t)."""
    if c_t <= 0.0:
        raise ValueError(f"Effective per-parameter supply c(t) must be positive, got {c_t}")
    k_reuse = float(k_shared_bits) + float(k_family_bits)
    k_total = k_reuse + float(k_individual_bits)
    net_demand = max(0.0, k_reuse - float(b_ext_bits))
    param_supply = float(c_t) * float(total_params)
    s_t = param_supply + float(b_ext_bits)
    eta_t = (param_supply / net_demand) if net_demand > 0.0 else float("inf")
    p_star = net_demand / float(c_t)
    return {
        "K_shared": float(k_shared_bits),
        "K_family": float(k_family_bits),
        "K_reuse": k_reuse,
        "K_individual": float(k_individual_bits),
        "K": k_total,
        "c_t": float(c_t),
        "B_ext": float(b_ext_bits),
        "S_t": s_t,
        "net_reusable_demand_bits": net_demand,
        "eta_t": eta_t,
        "P_star_M_t": p_star,
    }


def _synthesize_derived_canonical_fields(out: dict[str, Any]) -> None:
    """Populate derived InfoSD totals (`K_reuse`, `K`, `S_t`, `L_T/L_H/L_F`) when components exist."""
    if "K_reuse" not in out and isinstance(out.get("K_shared"), (int, float)) and isinstance(out.get("K_family"), (int, float)):
        out["K_reuse"] = float(out["K_shared"]) + float(out["K_family"])
    if "K_reuse_bits" not in out and isinstance(out.get("K_shared_bits"), (int, float)) and isinstance(out.get("K_family_bits"), (int, float)):
        out["K_reuse_bits"] = float(out["K_shared_bits"]) + float(out["K_family_bits"])
    if "K" not in out and isinstance(out.get("K_reuse"), (int, float)) and isinstance(out.get("K_individual"), (int, float)):
        out["K"] = float(out["K_reuse"]) + float(out["K_individual"])
    if "K_bits" not in out and isinstance(out.get("K_reuse_bits"), (int, float)) and isinstance(out.get("K_individual_bits"), (int, float)):
        out["K_bits"] = float(out["K_reuse_bits"]) + float(out["K_individual_bits"])

    for h_key, l_key in (("H_t", "L_T"), ("H_h", "L_H"), ("H_f", "L_F")):
        if h_key in out and l_key not in out:
            out[l_key] = out[h_key]
        elif l_key in out and h_key not in out:
            out[h_key] = out[l_key]


_PROTECTED_CONFIG_SUBTREES: frozenset[str] = frozenset(
    {"config_snapshot", "spec", "run_spec", "model_spec", "specs", "provenance"}
)


def normalize_infosd_record(
    obj: Any,
    *,
    include_legacy_aliases: bool = True,
) -> Any:
    """Return a non-mutating normalized copy exposing canonical InfoSD keys (and optional legacy aliases)."""
    if isinstance(obj, list):
        return [normalize_infosd_record(item, include_legacy_aliases=include_legacy_aliases) for item in obj]
    if not isinstance(obj, Mapping):
        return obj

    # First normalize children without mutating input mapping (preserving serialized config snapshots verbatim)
    raw_items: dict[str, Any] = {
        str(k): (
            v
            if str(k) in _PROTECTED_CONFIG_SUBTREES
            else normalize_infosd_record(v, include_legacy_aliases=include_legacy_aliases)
        )
        for k, v in obj.items()
    }

    out: dict[str, Any] = {}
    # 1. Emit canonical InfoSD keys first when either canonical or legacy key is present
    for can_k, leg_k in CANONICAL_TO_LEGACY_KEY_PAIRS:
        if can_k in raw_items:
            out[can_k] = raw_items[can_k]
        elif leg_k in raw_items:
            out[can_k] = raw_items[leg_k]

    # 2. Copy all original non-legacy keys (and legacy keys only if include_legacy_aliases=True)
    legacy_only_keys = set(LEGACY_TO_CANONICAL_KEYS.keys()) - set(CANONICAL_TO_LEGACY_KEYS.keys())
    for k, v in raw_items.items():
        if k in out:
            continue
        if not include_legacy_aliases and k in legacy_only_keys:
            continue
        out[k] = v

    _synthesize_derived_canonical_fields(out)

    # 3. When requested, ensure backward-compatible read aliases exist for older callers/tests
    if include_legacy_aliases:
        for can_k, leg_k in CANONICAL_TO_LEGACY_KEY_PAIRS:
            if can_k in out and leg_k not in out:
                out[leg_k] = out[can_k]

    return out


def stamp_infosd_primary_keys(
    payload: Mapping[str, Any],
    *,
    keep_compat_aliases: bool = True,
) -> dict[str, Any]:
    """Order canonical InfoSD keys as primary fields on newly emitted JSON payloads."""
    res = normalize_infosd_record(payload, include_legacy_aliases=keep_compat_aliases)
    if not isinstance(res, dict):
        raise TypeError(f"Expected Mapping payload, got {type(payload)!r}")
    return res


def load_infosd_json(
    path: str | Path,
    *,
    include_legacy_aliases: bool = True,
) -> Any:
    """Read-only JSON loader normalizing legacy frozen receipts to canonical InfoSD keys without touching disk."""
    p = Path(path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    return normalize_infosd_record(doc, include_legacy_aliases=include_legacy_aliases)
