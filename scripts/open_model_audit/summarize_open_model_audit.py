#!/usr/bin/env python3
"""Audit and summarize all Open-PLM physical exam JSONs with intra-family scaling laws & b_ext(Z) synthesis."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import sha256_file, assert_no_forbidden_infra_strings, write_json_with_sha256
from src.infosd.open_model_audit.metrics import (
    compute_length_matched_ipw_weights,
    compute_three_tier_decomposition,
    reweight_split_summary_to_target_length,
)
from src.infosd.supply_demand.production_criteria import (
    compute_structural_parameter_equivalence,
    default_supply_profiles,
    load_calibrated_supply_profiles,
)
from src.infosd.core.notation import load_infosd_json

SCHEMA_VERSION = "open_model_audit_phase2_summary_v1"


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


def _safe_float(v: Any, ndigits: int | None = None) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return round(x, ndigits) if ndigits is not None else x


def _safe_int(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _compact_ci(boot_entry: Any, ndigits: int = 5) -> dict[str, float | None] | None:
    if not isinstance(boot_entry, Mapping):
        return None
    val = _safe_float(boot_entry.get("value"), ndigits)
    se = _safe_float(boot_entry.get("bootstrap_se"), ndigits)
    lo = _safe_float(boot_entry.get("ci95_low"), ndigits)
    hi = _safe_float(boot_entry.get("ci95_high"), ndigits)
    if val is None and se is None:
        return None
    return {"value": val, "bootstrap_se": se, "ci95_low": lo, "ci95_high": hi}


def _family_group(model_id: str) -> str:
    low = model_id.strip().lower()
    if low.startswith("esm2"):
        return "ESM-2"
    if low.startswith("esmc"):
        return "ESMC"
    if low.startswith("esm3"):
        return "ESM-3"
    if low.startswith(("msa-transformer", "esm-msa", "esm_msa")):
        return "MSA-Transformer"
    if low.startswith("dplm2"):
        return "DPLM-2"
    if low.startswith("prodit"):
        return "ProDiT"
    if low.startswith("dplm"):
        return "DPLM"
    if low.startswith("amplify"):
        return "AMPLIFY"
    if low.startswith("proteinglm") and "mlm" in low:
        return "ProteinGLM-MLM"
    if low.startswith("proteinglm"):
        return "ProteinGLM-CLM"
    if low.startswith("prime"):
        return "Prime"
    if low.startswith("protgpt3-msa") or low.startswith("protgpt3_msa"):
        return "ProtGPT3-MSA"
    if low.startswith("protgpt3") and low.endswith("-dpo"):
        return "ProtGPT3-DPO"
    if low.startswith("protgpt3"):
        return "ProtGPT3"
    if low.startswith("protgpt2"):
        return "ProtGPT2"
    if low.startswith("progen2"):
        return "ProGen2"
    if low.startswith("progen3"):
        return "ProGen3"
    if low.startswith("dayhoff") and ("msa" in low or "hm" in low):
        return "Dayhoff-MSA"
    if low.startswith("dayhoff"):
        return "Dayhoff"
    if low.startswith("rita"):
        return "RITA"
    if low.startswith("zymctrl"):
        return "ZymCTRL"
    if low.startswith("galactica"):
        return "Galactica"
    if low.startswith("instructprotein"):
        return "InstructProtein"
    if low.startswith("prollama"):
        return "ProLLaMA"
    if low.startswith("bygpt5"):
        return "ByGPT5"
    if low.startswith("dialogpt"):
        return "DialoGPT"
    if low.startswith("gpt2"):
        return "GPT-2"
    if low.startswith(("llama-", "meta-llama")):
        return "Llama"
    if low.startswith("qwen"):
        return "Qwen"
    if low.startswith("prot-t5") or low.startswith("prot_t5"):
        return "Prot-T5"
    if low.startswith("saprot"):
        return "SaProt"
    if low.startswith("proteinmpnn"):
        return "ProteinMPNN"
    return "Other"


def _read_manifest_census(
    manifest_dir: Path | None,
    cache: dict[str, dict[str, int] | None],
) -> dict[str, int] | None:
    if manifest_dir is None:
        return None
    key = str(manifest_dir)
    if key in cache:
        return cache[key]
    mpath = manifest_dir / "bundle_manifest.json"
    if not mpath.is_file():
        cache[key] = None
        return None
    try:
        m = json.loads(mpath.read_text(encoding="utf-8"))
        elig_b = m.get("population_buckets_eligible") or {}
        all_b = m.get("population_buckets_all") or {}
        parsed = {
            "eligible_total_residues": sum(int(v.get("total_residues", 0)) for v in elig_b.values()),
            "eligible_total_clusters": sum(int(v.get("n_clusters", 0)) for v in elig_b.values()),
            "all_total_residues": sum(int(v.get("total_residues", 0)) for v in all_b.values()),
            "all_total_clusters": sum(int(v.get("n_clusters", 0)) for v in all_b.values()),
        }
        cache[key] = parsed if parsed["all_total_residues"] > 0 else None
    except Exception:
        cache[key] = None
    return cache[key]


def _resolve_population_census(
    doc: Mapping[str, Any],
    ht_elig: Mapping[str, Any],
    ht_all: Mapping[str, Any],
    *,
    explicit_bundle_dir: Path | None,
    manifest_cache: dict[str, dict[str, int] | None],
) -> dict[str, Any]:
    """Resolve dynamic UniRef50 population residue & cluster counts without hardcoded constants."""
    pc = doc.get("population_census")
    if isinstance(pc, Mapping) and _safe_int(pc.get("all_total_residues")):
        return {
            "source": "receipt_population_census",
            "eligible_total_residues": _safe_int(pc.get("eligible_total_residues")),
            "eligible_total_clusters": _safe_int(pc.get("eligible_total_clusters")),
            "all_total_residues": _safe_int(pc.get("all_total_residues")),
            "all_total_clusters": _safe_int(pc.get("all_total_clusters")),
        }

    for cand_dir in (
        explicit_bundle_dir,
        Path(str(doc["bundle_dir"])) if doc.get("bundle_dir") else None,
    ):
        from_man = _read_manifest_census(cand_dir, manifest_cache)
        if from_man is not None:
            return {"source": "bundle_manifest", **from_man}

    elig_t = _safe_int(ht_elig.get("population_total_residues_T"))
    elig_n = _safe_int(ht_elig.get("population_total_clusters_N"))
    all_t = _safe_int(ht_all.get("population_total_residues_T"))
    all_n = _safe_int(ht_all.get("population_total_clusters_N"))
    return {
        "source": "receipt_horvitz_thompson" if (elig_t or all_t) else "unavailable",
        "eligible_total_residues": elig_t,
        "eligible_total_clusters": elig_n,
        "all_total_residues": all_t,
        "all_total_clusters": all_n,
    }


def _fit_family_scaling_laws(
    rows: Sequence[Mapping[str, Any]],
    *,
    param_key: str = "n_non_embedding_params_total",
    c_app_key: str = "c_app_total_bits_per_param",
) -> dict[str, Any]:
    """Fit B_total(P) = a + b * log10(P) and c_app(P) = c0 * P^(-gamma) within one model family."""
    valid = [
        (float(r[param_key]), float(r["B_total_gbits_all"]), float(r[c_app_key]))
        for r in rows
        if r.get(param_key)
        and r.get("B_total_gbits_all") is not None
        and r.get(c_app_key) is not None
        and float(r["B_total_gbits_all"]) > 0.0
        and float(r[c_app_key]) > 0.0
    ]
    valid.sort(key=lambda t: t[0])
    n = len(valid)
    if n < 2:
        return {"n_rungs": n, "status": "insufficient_rungs"}

    log10_p = np.asarray([math.log10(t[0]) for t in valid], dtype=np.float64)
    if float(np.ptp(log10_p)) <= 1e-9:
        return {"n_rungs": n, "status": "degenerate_single_scale"}
    b_gbits = np.asarray([t[1] for t in valid], dtype=np.float64)
    log10_c = np.asarray([math.log10(t[2]) for t in valid], dtype=np.float64)

    b_slope, b_intercept = np.polyfit(log10_p, b_gbits, 1)
    b_pred = b_intercept + b_slope * log10_p
    ss_res_b = float(np.sum((b_gbits - b_pred) ** 2))
    ss_tot_b = float(np.sum((b_gbits - float(np.mean(b_gbits))) ** 2))
    r2_b = 1.0 - ss_res_b / ss_tot_b if ss_tot_b > 1e-15 else 1.0

    c_slope, c_intercept = np.polyfit(log10_p, log10_c, 1)
    c_pred = c_intercept + c_slope * log10_p
    ss_res_c = float(np.sum((log10_c - c_pred) ** 2))
    ss_tot_c = float(np.sum((log10_c - float(np.mean(log10_c))) ** 2))
    r2_c = 1.0 - ss_res_c / ss_tot_c if ss_tot_c > 1e-15 else 1.0

    gamma = -float(c_slope)
    p_at_c_3p69 = (10.0 ** ((c_intercept - math.log10(3.69)) / gamma)) if gamma > 1e-6 else None
    p_at_c_1p0 = (10.0 ** (c_intercept / gamma)) if gamma > 1e-6 else None

    return {
        "n_rungs": n,
        "status": "fitted",
        "param_basis": param_key,
        "P_range": [int(round(valid[0][0])), int(round(valid[-1][0]))],
        "B_total_gbits_range": [round(valid[0][1], 4), round(valid[-1][1], 4)],
        "c_app_bpp_range": [round(valid[0][2], 4), round(valid[-1][2], 4)],
        "B_total_vs_log10P": {
            "slope_gbits_per_decade": round(float(b_slope), 4),
            "intercept_gbits": round(float(b_intercept), 4),
            "r2": round(float(r2_b), 5),
        },
        "c_app_power_law": {
            "gamma_exponent": round(gamma, 5),
            "log10_c0": round(float(c_intercept), 5),
            "r2_log_log": round(float(r2_c), 5),
            "implied_P_at_c_app_3p69": int(round(p_at_c_3p69)) if p_at_c_3p69 and p_at_c_3p69 < 1e15 else None,
            "implied_P_at_c_app_1p0": int(round(p_at_c_1p0)) if p_at_c_1p0 and p_at_c_1p0 < 1e15 else None,
        },
    }


def _resolve_bundle_length_moments(bundle_dir: Path | None) -> dict[str, Any]:
    """Load exact length distributions and 6-bin IPW targets from open_audit_bundle when present."""
    if bundle_dir is None or not (bundle_dir / "bundle_manifest.json").is_file():
        return {}
    m = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    splits_dir = bundle_dir / "splits"

    def _load_lens(fname: str, sub_stratum: str | None = None) -> np.ndarray:
        p = splits_dir / fname
        if not p.is_file():
            return np.zeros(0, dtype=np.float64)
        vals: list[float] = []
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if sub_stratum is not None and r.get("sub_stratum") != sub_stratum:
                    continue
                vals.append(float(r["seq_len"]))
        return np.asarray(vals, dtype=np.float64)

    l_seen = _load_lens("seen_cath_matched.jsonl")
    l_uh = _load_lens("unseen_homolog.jsonl")
    l_uh_temp = _load_lens("unseen_homolog.jsonl", "temporal_post2025_homolog")
    l_uh_val = _load_lens("unseen_homolog.jsonl", "validated_nonpretrain_homolog")
    l_uf = _load_lens("unseen_fold.jsonl", "unseen_fold_af3_length_matched")
    l_rare = _load_lens("unseen_fold.jsonl", "rare_seen_topology_control")

    def _mom(arr: np.ndarray) -> dict[str, float] | None:
        if arr.size == 0:
            return None
        return {
            "n_sequences": int(arr.size),
            "seq_mean_len": float(arr.mean()),
            "median_len": float(np.median(arr)),
            "res_weighted_len": float(np.sum(arr * arr) / max(float(arr.sum()), 1.0)),
        }

    out: dict[str, Any] = {
        "manifest_reweighting": m.get("unseen_fold_length_reweighting_vs_seen_cath"),
        "seen_cath_matched": _mom(l_seen),
        "unseen_homolog_full": _mom(l_uh),
        "unseen_homolog_temporal_post2025": _mom(l_uh_temp),
        "unseen_homolog_validated_nonpretrain": _mom(l_uh_val),
        "unseen_fold_primary": _mom(l_uf),
        "rare_seen_topology_control": _mom(l_rare),
    }
    if l_seen.size > 0 and l_uf.size > 0:
        out["ipw_unseen_fold_to_seen"] = {
            k: v
            for k, v in compute_length_matched_ipw_weights(l_seen, l_uf).items()
            if k != "weights"
        }
    if l_seen.size > 0 and l_uh.size > 0:
        out["ipw_unseen_homolog_to_seen"] = {
            k: v
            for k, v in compute_length_matched_ipw_weights(l_seen, l_uh).items()
            if k != "weights"
        }
    if l_seen.size > 0 and l_rare.size > 0:
        out["ipw_rare_control_to_seen"] = {
            k: v
            for k, v in compute_length_matched_ipw_weights(l_seen, l_rare).items()
            if k != "weights"
        }
    return out


def _infer_split_res_weighted_len(
    sp_node: Mapping[str, Any],
    bundle_mom: Mapping[str, float] | None,
) -> tuple[float, float]:
    """Return ``(seq_mean_len, res_weighted_len)`` for an evaluated split."""
    n_seq = _safe_int(sp_node.get("n_sequences")) or 0
    n_res = _safe_int(sp_node.get("n_residues")) or 0
    emp_mean = (float(n_res) / float(n_seq)) if (n_seq > 0 and n_res > 0) else 0.0
    if bundle_mom is not None and bundle_mom.get("n_sequences") == n_seq:
        return float(bundle_mom["seq_mean_len"]), float(bundle_mom["res_weighted_len"])
    if bundle_mom is not None and emp_mean > 0.0:
        # Preserve empirical Var(L)/mean(L) ratio when subsampled
        b_mean = max(1.0, float(bundle_mom["seq_mean_len"]))
        b_gap = max(0.0, float(bundle_mom["res_weighted_len"]) - b_mean)
        return emp_mean, emp_mean + b_gap * (emp_mean / b_mean)
    return emp_mean, emp_mean * 1.22 if emp_mean > 0.0 else 0.0


def _build_length_matched_eq3a_block(
    *,
    seen_sp: Mapping[str, Any] | None,
    hom_sp: Mapping[str, Any] | None,
    hom_temp_sp: Mapping[str, Any] | None,
    hom_val_sp: Mapping[str, Any] | None,
    uf_sp: Mapping[str, Any] | None,
    orig_tt: Mapping[str, Any] | None,
    moments: Mapping[str, Any],
    uf_mom_key: str = "unseen_fold_primary",
) -> dict[str, Any] | None:
    """Compute length-matched Eq. (3a) decomposition eliminating inter-tier length confounding."""
    if not (isinstance(seen_sp, Mapping) and isinstance(hom_sp, Mapping) and isinstance(uf_sp, Mapping)):
        return None
    if seen_sp.get("bits_per_res") is None or hom_sp.get("bits_per_res") is None or uf_sp.get("bits_per_res") is None:
        return None

    seen_mean_l, seen_res_l = _infer_split_res_weighted_len(seen_sp, moments.get("seen_cath_matched"))
    if seen_res_l <= 0.0:
        return None

    # Seen tier defines the target length distribution (mean=192.61 aa, p50=176.0 aa, res_weighted=236.34 aa)
    h_seen_raw = float(seen_sp["bits_per_res"])
    h_seen_cal = _safe_float(seen_sp.get("calibrated_bits_per_res"))

    # Unseen homolog: if both temporal_post2025 (~197 aa) and validated_nonpretrain (~89 aa) sub-splits exist,
    # also verify sub-stratum length mixture alongside within-split IPW moment standardization to seen_res_l!
    uh_mean_l, uh_res_l = _infer_split_res_weighted_len(hom_sp, moments.get("unseen_homolog_full"))
    if (
        isinstance(hom_temp_sp, Mapping)
        and isinstance(hom_val_sp, Mapping)
        and _safe_int(hom_temp_sp.get("n_sequences"))
        and _safe_int(hom_val_sp.get("n_sequences"))
        and _safe_int(hom_sp.get("n_sequences"))
        == (_safe_int(hom_temp_sp.get("n_sequences")) or 0) + (_safe_int(hom_val_sp.get("n_sequences")) or 0)
        and moments.get("unseen_homolog_temporal_post2025")
        and moments.get("unseen_homolog_validated_nonpretrain")
    ):
        # Exact pooled res_weighted_len of the evaluated 50/50 sub-stratum union
        _, t_res_l = _infer_split_res_weighted_len(hom_temp_sp, moments.get("unseen_homolog_temporal_post2025"))
        _, v_res_l = _infer_split_res_weighted_len(hom_val_sp, moments.get("unseen_homolog_validated_nonpretrain"))
        n_rt = float(_safe_int(hom_temp_sp.get("n_residues")) or 0)
        n_rv = float(_safe_int(hom_val_sp.get("n_residues")) or 0)
        if n_rt + n_rv > 0.0:
            uh_res_l = (n_rt * t_res_l + n_rv * v_res_l) / (n_rt + n_rv)

    uh_lm = reweight_split_summary_to_target_length(
        hom_sp,
        source_seq_mean_len=uh_mean_l,
        source_res_weighted_len=uh_res_l,
        target_res_weighted_len=seen_res_l,
    )

    uf_mean_l, uf_res_l = _infer_split_res_weighted_len(uf_sp, moments.get(uf_mom_key))
    # Match unseen_fold to the exact 6-bin IPW target length (or seen_res_l when manifest IPW absent)
    ipw_key = "ipw_unseen_fold_to_seen" if uf_mom_key == "unseen_fold_primary" else "ipw_rare_control_to_seen"
    target_uf_res_l = float((moments.get(ipw_key) or {}).get("reweighted_res_weighted_mean_len") or seen_res_l)
    uf_lm = reweight_split_summary_to_target_length(
        uf_sp,
        source_seq_mean_len=uf_mean_l,
        source_res_weighted_len=uf_res_l,
        target_res_weighted_len=target_uf_res_l,
    )

    if uh_lm["raw_bits"] is None or uf_lm["raw_bits"] is None:
        return None

    decomp = compute_three_tier_decomposition(
        h_seen_raw,
        float(uh_lm["raw_bits"]),
        float(uf_lm["raw_bits"]),
        h_seen_cal=h_seen_cal,
        h_unseen_homolog_cal=uh_lm["cal_bits"],
        h_unseen_fold_cal=uf_lm["cal_bits"],
    )
    summary_blk = _summarize_three_tier_block(decomp, uf_split_prim=None)
    if summary_blk is None:
        return None

    # Propagate cluster bootstrap SEs/widths from unweighted eq3a onto length-matched point estimates
    if isinstance(orig_tt, Mapping) and isinstance(orig_tt.get("bootstrap"), Mapping):
        boot_lm: dict[str, Any] = {}
        for k in ("delta_h_univ", "delta_h_spec", "delta_h_res"):
            orig_b = orig_tt["bootstrap"].get(k)
            pt_lm = summary_blk.get(k)
            if isinstance(orig_b, Mapping) and pt_lm is not None and _safe_float(orig_b.get("value")) is not None:
                shift_k = float(pt_lm) - float(orig_b["value"])
                se_k = _safe_float(orig_b.get("bootstrap_se"), 5)
                lo_k = _safe_float(orig_b.get("ci95_low"))
                hi_k = _safe_float(orig_b.get("ci95_high"))
                boot_lm[k] = {
                    "value": _safe_float(pt_lm, 5),
                    "bootstrap_se": se_k,
                    "ci95_low": round(lo_k + shift_k, 5) if lo_k is not None else None,
                    "ci95_high": round(hi_k + shift_k, 5) if hi_k is not None else None,
                }
        if boot_lm:
            summary_blk["bootstrap"] = boot_lm

    summary_blk["length_matching"] = {
        "method": "6_bin_inverse_propensity_moment_matched_to_seen_cath",
        "reference_seq_mean_len_aa": round(seen_mean_l, 2),
        "reference_res_weighted_len_aa": round(seen_res_l, 2),
        "unseen_homolog_unweighted_mean_len_aa": round(uh_mean_l, 2),
        "unseen_fold_unweighted_mean_len_aa": round(uf_mean_l, 2),
        "unseen_fold_reweighted_seq_mean_len_aa": round(
            float((moments.get(ipw_key) or {}).get("reweighted_seq_mean_len") or seen_mean_l), 2
        ),
        "delta_h_univ_shift_vs_unweighted": (
            round(float(summary_blk["delta_h_univ"]) - float(orig_tt["delta_h_univ"]), 5)
            if isinstance(orig_tt, Mapping) and _safe_float(orig_tt.get("delta_h_univ")) is not None
            else None
        ),
    }
    return summary_blk


def _summarize_three_tier_block(
    tt: Mapping[str, Any] | None,
    uf_split_prim: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(tt, Mapping) or not tt:
        return None
    cal = tt.get("calibrated") if isinstance(tt.get("calibrated"), Mapping) else {}
    hcal = _safe_float(cal.get("H_unseen_fold_cal_bits"), 5)
    dcal = _safe_float(cal.get("delta_cal_unseen_fold"), 5)
    if hcal is None and isinstance(uf_split_prim, Mapping):
        hcal = _safe_float(uf_split_prim.get("calibrated_bits_per_res"), 5)
    if dcal is None and isinstance(uf_split_prim, Mapping):
        dcal = _safe_float(uf_split_prim.get("delta_cal_bits"), 5)

    out: dict[str, Any] = {
        "H_seen_bits": _safe_float(tt.get("H_seen_bits"), 5),
        "H_unseen_homolog_bits": _safe_float(tt.get("H_unseen_homolog_bits"), 5),
        "H_unseen_fold_bits": _safe_float(tt.get("H_unseen_fold_bits"), 5),
        "delta_h_univ": _safe_float(tt.get("delta_h_univ"), 5),
        "delta_h_spec": _safe_float(tt.get("delta_h_spec"), 5),
        "delta_h_res": _safe_float(tt.get("delta_h_res"), 5),
        "H_cal_unseen_fold": hcal,
        "Delta_cal_unseen_fold": dcal,
        "H_cal_denovo": hcal,
        "Delta_cal_denovo": dcal,
    }
    if cal:
        out["delta_h_univ_cal"] = _safe_float(cal.get("delta_h_univ_cal"), 5)
        out["delta_h_spec_cal"] = _safe_float(cal.get("delta_h_spec_cal"), 5)
        out["delta_h_res_cal"] = _safe_float(cal.get("delta_h_res_cal"), 5)
    boot_raw = tt.get("bootstrap")
    if isinstance(boot_raw, Mapping):
        out["bootstrap"] = {
            k: _compact_ci(boot_raw.get(k))
            for k in ("delta_h_univ", "delta_h_spec", "delta_h_res")
            if _compact_ci(boot_raw.get(k)) is not None
        }
    return out


def _compact_stratum_curve(mdm_block: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Compactly preserve the full 16-stratum OOD mask-rate curve H(r_s) (raw & calibrated)."""
    if not isinstance(mdm_block, Mapping):
        return None
    curve = mdm_block.get("stratum_curve")
    if not isinstance(curve, Sequence) or len(curve) == 0:
        return None
    mf: list[float | None] = []
    raw_h: list[float | None] = []
    cal_h: list[float | None] = []
    temps: list[float | None] = []
    has_cal = False
    for pt in curve:
        if not isinstance(pt, Mapping):
            continue
        mf.append(_safe_float(pt.get("mean_mask_frac"), 4))
        raw_h.append(_safe_float(pt.get("bits_per_res"), 5))
        c_val = _safe_float(pt.get("calibrated_bits_per_res", pt.get("cal_bits_per_res")), 5)
        t_val = _safe_float(pt.get("optimal_temperature", pt.get("temperature_T_s")), 4)
        if c_val is not None:
            has_cal = True
        cal_h.append(c_val)
        temps.append(t_val)
    out: dict[str, Any] = {
        "n_strata": len(raw_h),
        "mean_mask_frac": mf,
        "raw_bits_per_res": raw_h,
        "high_mask_ood_jump_bits": _safe_float(mdm_block.get("high_mask_ood_jump_bits"), 5),
    }
    if has_cal:
        out["calibrated_bits_per_res"] = cal_h
        out["optimal_temperature"] = temps
        out["high_mask_ood_jump_cal_bits"] = _safe_float(mdm_block.get("high_mask_ood_jump_cal_bits"), 5)
    return out


def _resolve_bundle_sha256(effective_bundle_dir: Path | None, audit_files: Sequence[Path]) -> str:
    if effective_bundle_dir is not None and (effective_bundle_dir / "bundle_manifest.json").is_file():
        return sha256_file(effective_bundle_dir / "bundle_manifest.json")
    h = hashlib.sha256()
    for p in sorted(audit_files, key=lambda x: x.name):
        h.update(f"{p.name}:{sha256_file(p)}\n".encode("utf-8"))
    return h.hexdigest()


HEADLINE_OPEN_MODEL_IDS: tuple[str, ...] = (
    "esmc-6b",
    "esmc-600m",
    "esmc-300m",
    "esm2-15b",
    "esm2-3b",
    "esm2-650m",
    "esm3-open-1.4b",
    "dplm-3b",
    "dplm2-3b",
    "proteinglm-100b-int4",
    "progen2-xlarge",
    "saprot-1.3b",
    "ankh3-xl",
)


def summarize_open_model_audit(
    audit_dir: Path,
    *,
    random_supply_summary_path: Path | None = None,
    bundle_dir: Path | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    files = sorted(
        p
        for p in audit_dir.glob("audit_*.json")
        if p.name != "audit_summary.json" and not p.name.endswith(".sha256")
    )
    if not files:
        raise FileNotFoundError(f"No audit_*.json files found in {audit_dir}")

    effective_bundle_dir = bundle_dir
    if effective_bundle_dir is None:
        sibling_bundle = audit_dir.parent / "open_audit_bundle"
        if (sibling_bundle / "bundle_manifest.json").is_file():
            effective_bundle_dir = sibling_bundle
        else:
            repo_canonical_bundle = REPO_ROOT / "results/open_model_audit/uniref50_bit_absorption/open_audit_bundle"
            if (repo_canonical_bundle / "bundle_manifest.json").is_file():
                effective_bundle_dir = repo_canonical_bundle

    length_moments = _resolve_bundle_length_moments(effective_bundle_dir)

    profiles = (
        load_calibrated_supply_profiles(random_supply_summary_path)
        if random_supply_summary_path is not None and random_supply_summary_path.is_file()
        else default_supply_profiles()
    )

    manifest_cache: dict[str, dict[str, int] | None] = {}
    resolved_census_summary: dict[str, Any] | None = None
    models_out: list[dict[str, Any]] = []
    protocol_flagged: list[dict[str, Any]] = []
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for path in files:
        doc = load_infosd_json(path)
        if not isinstance(doc, Mapping) or doc.get("schema_version") != "open_model_audit_report_v1":
            continue
        mdl = doc.get("model") or {}
        mid = str(mdl.get("model_id", path.stem))
        fam_group = _family_group(mid)
        prim = str(mdl.get("primary_readout", ""))
        p_tot = int(mdl.get("n_params_total", 0))
        p_ne_total = int(mdl.get("n_non_embedding_params_total", mdl.get("n_params_non_emb", 0)))
        p_ne_active = int(mdl.get("n_non_embedding_params_active", p_ne_total))

        ht_all = (doc.get("horvitz_thompson_all_uniref50") or {}).get(prim) or {}
        ht_elig = (doc.get("horvitz_thompson_eligible_uniref50") or {}).get(prim) or {}
        census = _resolve_population_census(
            doc, ht_elig, ht_all, explicit_bundle_dir=effective_bundle_dir, manifest_cache=manifest_cache
        )
        if resolved_census_summary is None and census.get("all_total_residues"):
            resolved_census_summary = dict(census)

        tt_prim_map = doc.get("three_tier_eq3a_primary") or doc.get("three_tier_eq3a_denovo_unseen_fold") or {}
        tt_prim = tt_prim_map.get(prim) or {}
        tt_rare_map = doc.get("three_tier_eq3a_rare_seen_topology_control") or doc.get("three_tier_eq3a_orphan_unseen_fold") or {}
        tt_rare = tt_rare_map.get(prim) or {}
        tt_mega = ((doc.get("three_tier_eq3a_megascale_miniprotein_control") or {}).get(prim)) or {}
        tt_hom_temp = ((doc.get("three_tier_eq3a_temporal_post2025_homolog") or {}).get(prim)) or {}
        tt_hom_val = ((doc.get("three_tier_eq3a_validated_nonpretrain_homolog") or {}).get(prim)) or {}

        seq_splits = doc.get("sequence_splits") or {}
        # Primary unseen_fold split (STRICTLY AF3 length-matched / de novo zero-hit)
        uf_prim_split = seq_splits.get("unseen_fold_af3_length_matched") or seq_splits.get("unseen_fold_denovo_zero_hit") or {}
        prim_dn = uf_prim_split.get(prim) or {}
        mdm_dn = uf_prim_split.get("mdm_16") or {}
        mlm_dn = uf_prim_split.get("mlm_15") or {}
        mdm_ood_jump = None
        if _safe_float(mdm_dn.get("bits_per_res")) is not None and _safe_float(mlm_dn.get("bits_per_res")) is not None:
            mdm_ood_jump = float(mdm_dn["bits_per_res"]) - float(mlm_dn["bits_per_res"])

        readout_proto = str(
            prim_dn.get("readout_protocol")
            or mdl.get("readout_protocol")
            or ("bpe_seq_bits_per_aa" if prim == "bpe_seq_bits_per_aa" else prim)
        )

        # Preserve full 16-stratum OOD mask-rate curves H(r_s) across splits when mdm_16 was evaluated
        stratum_curves: dict[str, Any] = {}
        for sp_label, sp_dict in (
            ("seen_cath_matched", seq_splits.get("seen_cath_matched") or {}),
            ("unseen_homolog", seq_splits.get("unseen_homolog") or {}),
            ("unseen_fold_primary", uf_prim_split),
        ):
            comp_c = _compact_stratum_curve(sp_dict.get("mdm_16") if isinstance(sp_dict, Mapping) else None)
            if comp_c is not None:
                stratum_curves[sp_label] = comp_c

        dcal_dn = _safe_float(prim_dn.get("delta_cal_bits"))
        hcal_dn = _safe_float(prim_dn.get("calibrated_bits_per_res"))
        is_protocol_mismatch = bool(
            fam_group == "Prot-T5" and dcal_dn is not None and dcal_dn > 10.0 and hcal_dn is not None and hcal_dn > 4.25
        )
        is_pure_text_ctrl = fam_group in ("ByGPT5", "DialoGPT", "GPT-2", "Llama", "Qwen")

        # 3D panel / external supply b_ext(Z) (both vs_empty and vs_shuffled!)
        p3d = (doc.get("paired_3d_panel") or {}).get("overall") or {}
        p3d_groups = (doc.get("paired_3d_panel") or {}).get("by_domain_group") or {}
        struct_summary: dict[str, Any] | None = None
        if p3d:
            if "b_ext_full_3di" in p3d:
                bf = _safe_float((p3d["b_ext_full_3di"].get(prim) or {}).get("b_ext_bits_per_res"))
                bc = _safe_float((p3d["b_ext_context_only_3di"].get(prim) or {}).get("b_ext_bits_per_res"))
                bf_mdm = _safe_float((p3d["b_ext_full_3di"].get("mdm_16") or {}).get("b_ext_bits_per_res"))
                bc_mdm = _safe_float((p3d["b_ext_context_only_3di"].get("mdm_16") or {}).get("b_ext_bits_per_res"))
                shuf_full = ((p3d.get("b_ext_vs_shuffled") or {}).get("full_3di") or {}).get(prim) or {}
                struct_summary = {
                    "kind": "saprot_3di_paired_ablation",
                    "b_ext_full_3di_primary": round(bf, 5) if bf is not None else None,
                    "b_ext_context_only_3di_primary": round(bc, 5) if bc is not None else None,
                    "b_ext_full_3di_mdm16": round(bf_mdm, 5) if bf_mdm is not None else None,
                    "b_ext_context_only_3di_mdm16": round(bc_mdm, 5) if bc_mdm is not None else None,
                    "b_ext_vs_shuffled_full_3di_primary": _safe_float(shuf_full.get("b_ext_raw_bits_per_res"), 5),
                    "b_ext_vs_shuffled_full_3di_cal": _safe_float(shuf_full.get("b_ext_cal_bits_per_res"), 5),
                }
            elif "b_ext" in p3d:
                b_prim = _safe_float((p3d["b_ext"].get(prim) or {}).get("b_ext_bits_per_res"))
                b_mdm = _safe_float((p3d["b_ext"].get("mdm_16") or {}).get("b_ext_bits_per_res"))
                shuf_p = ((p3d.get("b_ext_vs_shuffled") or {}).get(prim)) or {}
                struct_summary = {
                    "kind": "multitrack_3d_ablation",
                    "b_ext_primary": round(b_prim, 5) if b_prim is not None else None,
                    "b_ext_mdm16": round(b_mdm, 5) if b_mdm is not None else None,
                    "b_ext_vs_shuffled_primary": _safe_float(shuf_p.get("b_ext_raw_bits_per_res"), 5),
                    "b_ext_vs_shuffled_cal": _safe_float(shuf_p.get("b_ext_cal_bits_per_res"), 5),
                    "uncond_primary_bits": _safe_float(((p3d.get("unconditioned_null_Z") or {}).get(prim) or {}).get("bits_per_res"), 5),
                    "cond_primary_bits": _safe_float(((p3d.get("conditioned_3d") or {}).get(prim) or {}).get("bits_per_res"), 5),
                }
                mod_abl = p3d.get("modality_ablation")
                if isinstance(mod_abl, Mapping):
                    struct_summary["modality_ablation_b_ext_vs_seq_only"] = {
                        tk: _safe_float(((mod_abl.get(f"b_ext_{tk}_vs_seq_only") or {}).get(prim) or {}).get("b_ext_raw_bits_per_res"), 5)
                        for tk in ("3d", "ss8", "sasa", "function", "all_tracks")
                        if f"b_ext_{tk}_vs_seq_only" in mod_abl
                    }
            elif "ar_3d_perm_avg" in p3d:
                h_ar = _safe_float(p3d["ar_3d_perm_avg"].get("bits_per_res"))
                h_loo = _safe_float((p3d.get("loo_3d") or {}).get("bits_per_res"))
                nat_h = _safe_float(((p3d_groups.get("natural_cath_s40") or {}).get("ar_3d_perm_avg") or {}).get("bits_per_res"))
                dn_h = _safe_float(((p3d_groups.get("de_novo_zero_hit") or {}).get("ar_3d_perm_avg") or {}).get("bits_per_res"))
                shuf_ar = (p3d.get("b_ext_vs_shuffled") or {}).get("ar_3d_perm_avg") or {}
                struct_summary = {
                    "kind": "inverse_folding_3d_only",
                    "H_3d_ar_overall": round(h_ar, 5) if h_ar is not None else None,
                    "H_3d_loo_overall": round(h_loo, 5) if h_loo is not None else None,
                    "H_3d_ar_natural_cath_s40": round(nat_h, 5) if nat_h is not None else None,
                    "H_3d_ar_denovo_zero_hit": round(dn_h, 5) if dn_h is not None else None,
                    "delta_h_vs_H0": round(math.log2(20.0) - h_ar, 5) if h_ar is not None else None,
                    "b_ext_vs_shuffled_ar": _safe_float(shuf_ar.get("b_ext_raw_bits_per_res"), 5),
                    "b_ext_vs_shuffled_ar_cal": _safe_float(shuf_ar.get("b_ext_cal_bits_per_res"), 5),
                }

            elig_residues_dyn = _safe_int(census.get("eligible_total_residues"))
            rep_b_ext = (
                struct_summary.get("b_ext_full_3di_primary")
                or struct_summary.get("b_ext_primary")
                or struct_summary.get("b_ext_vs_shuffled_ar")
                or struct_summary.get("delta_h_vs_H0")
            )
            if rep_b_ext is not None and rep_b_ext > 0.0 and elig_residues_dyn and elig_residues_dyn > 0:
                b_ext_total_elig = float(rep_b_ext) * float(elig_residues_dyn)
                struct_summary["param_equivalence_uniref50_elig"] = {
                    obj: round(
                        compute_structural_parameter_equivalence(
                            b_ext_total_elig, obj, supply_profiles=profiles
                        )["Delta_P_saved_asymptotic"]
                        / 1e9,
                        3,
                    )
                    for obj in ("ar", "mlm_15", "oa_uniform")
                }

        msa_summary: dict[str, Any] | None = None
        msa_p = doc.get("msa_panel")
        if isinstance(msa_p, Mapping) and isinstance(msa_p.get("by_depth"), Mapping):
            msa_summary = {}
            for d_key, d_blk in msa_p["by_depth"].items():
                if not isinstance(d_blk, Mapping):
                    continue
                on_b = d_blk.get("aligned_col_align_on") or {}
                off_b = d_blk.get("unaligned_col_align_off") or {}
                gain_b = d_blk.get("col_align_on_vs_off_gain") or {}
                msa_summary[str(d_key)] = {
                    "col_align_on_b_ext_vs_empty": _safe_float(on_b.get("b_ext_vs_empty_raw_bits_per_res"), 5),
                    "col_align_on_b_ext_vs_shuffled": _safe_float(on_b.get("b_ext_vs_shuffled_raw_bits_per_res"), 5),
                    "col_align_off_b_ext_vs_empty": _safe_float(off_b.get("b_ext_vs_empty_raw_bits_per_res"), 5),
                    "col_align_gain_bits": _safe_float(gain_b.get("b_ext_vs_empty_raw_bits_per_res"), 5),
                }

        b_tot_all = _safe_float(ht_all.get("B_total_bits"))
        b_tot_elig = _safe_float(ht_elig.get("B_total_bits"))
        c_tot_all = _safe_float(ht_all.get("c_app_total_bits_per_param", ht_all.get("c_app_bits_per_non_emb_param")))
        c_act_all = _safe_float(
            ht_all.get("c_app_active_bits_per_param"),
        )
        if c_act_all is None and c_tot_all is not None and p_ne_active > 0:
            c_act_all = c_tot_all * (float(p_ne_total) / float(p_ne_active))
        c_tot_elig = _safe_float(ht_elig.get("c_app_total_bits_per_param", ht_elig.get("c_app_bits_per_non_emb_param")))
        c_act_elig = _safe_float(ht_elig.get("c_app_active_bits_per_param"))
        if c_act_elig is None and c_tot_elig is not None and p_ne_active > 0:
            c_act_elig = c_tot_elig * (float(p_ne_total) / float(p_ne_active))

        seen_sp_prim = ((seq_splits.get("seen_cath_matched") or {}).get(prim)) or None
        hom_sp_prim = ((seq_splits.get("unseen_homolog") or {}).get(prim)) or None
        hom_temp_sp_prim = ((seq_splits.get("unseen_homolog_temporal_post2025") or {}).get(prim)) or None
        hom_val_sp_prim = ((seq_splits.get("unseen_homolog_validated_nonpretrain") or {}).get(prim)) or None
        rare_sp_prim = (
            ((seq_splits.get("rare_seen_topology_control") or seq_splits.get("unseen_fold_orphan_cath") or {}).get(prim))
            or None
        )

        eq3a_prim_summary = _summarize_three_tier_block(tt_prim, uf_split_prim=prim_dn)
        eq3a_prim_lm = _build_length_matched_eq3a_block(
            seen_sp=seen_sp_prim,
            hom_sp=hom_sp_prim,
            hom_temp_sp=hom_temp_sp_prim,
            hom_val_sp=hom_val_sp_prim,
            uf_sp=prim_dn if prim_dn else None,
            orig_tt=tt_prim,
            moments=length_moments,
            uf_mom_key="unseen_fold_primary",
        )
        # Also include temporal_post2025 homolog (~197 aa) + IPW unseen_fold length-matched subset control
        if eq3a_prim_lm is not None and isinstance(hom_temp_sp_prim, Mapping):
            eq3a_temp_lm = _build_length_matched_eq3a_block(
                seen_sp=seen_sp_prim,
                hom_sp=hom_temp_sp_prim,
                hom_temp_sp=None,
                hom_val_sp=None,
                uf_sp=prim_dn if prim_dn else None,
                orig_tt=tt_hom_temp,
                moments={**length_moments, "unseen_homolog_full": length_moments.get("unseen_homolog_temporal_post2025")},
                uf_mom_key="unseen_fold_primary",
            )
            if eq3a_temp_lm is not None:
                eq3a_prim_lm["length_matching"]["temporal_post2025_subset_control"] = {
                    "H_unseen_homolog_bits": eq3a_temp_lm.get("H_unseen_homolog_bits"),
                    "delta_h_univ": eq3a_temp_lm.get("delta_h_univ"),
                    "delta_h_spec": eq3a_temp_lm.get("delta_h_spec"),
                    "delta_h_res": eq3a_temp_lm.get("delta_h_res"),
                }

        eq3a_rare_summary = _summarize_three_tier_block(tt_rare)
        eq3a_rare_lm = _build_length_matched_eq3a_block(
            seen_sp=seen_sp_prim,
            hom_sp=hom_sp_prim,
            hom_temp_sp=hom_temp_sp_prim,
            hom_val_sp=hom_val_sp_prim,
            uf_sp=rare_sp_prim,
            orig_tt=tt_rare,
            moments=length_moments,
            uf_mom_key="rare_seen_topology_control",
        )
        eq3a_mega_summary = _summarize_three_tier_block(tt_mega)
        eq3a_ht_summary = _summarize_three_tier_block(tt_hom_temp)
        eq3a_hv_summary = _summarize_three_tier_block(tt_hom_val)

        b_se_all = (
            round(float(ht_all["B_total_se_bits"]) / 1e9, 4)
            if _safe_float(ht_all.get("B_total_se_bits")) is not None
            else None
        )
        b_se_elig = (
            round(float(ht_elig["B_total_se_bits"]) / 1e9, 4)
            if _safe_float(ht_elig.get("B_total_se_bits")) is not None
            else None
        )

        entry: dict[str, Any] = {
            "model_id": mid,
            "family_group": fam_group,
            "family_kind": mdl.get("family_kind"),
            "primary_readout": prim,
            "readout_protocol": readout_proto,
            "n_params_total": p_tot,
            "n_params_non_emb": p_ne_total,
            "n_non_embedding_params_total": p_ne_total,
            "n_non_embedding_params_active": p_ne_active,
            "protocol_mismatch_flag": is_protocol_mismatch,
            "is_pure_text_control": is_pure_text_ctrl,
            "B_total_gbits_all": round(b_tot_all / 1e9, 4) if b_tot_all is not None else None,
            "B_total_se_gbits_all": b_se_all,
            "c_app_bpp_all": round(c_tot_all, 4) if c_tot_all is not None else None,
            "c_app_total_bits_per_param": round(c_tot_all, 4) if c_tot_all is not None else None,
            "c_app_active_bits_per_param": round(c_act_all, 4) if c_act_all is not None else None,
            "B_total_gbits_elig": round(b_tot_elig / 1e9, 4) if b_tot_elig is not None else None,
            "B_total_se_gbits_elig": b_se_elig,
            "c_app_bpp_elig": round(c_tot_elig, 4) if c_tot_elig is not None else None,
            "c_app_total_bpp_elig": round(c_tot_elig, 4) if c_tot_elig is not None else None,
            "c_app_active_bpp_elig": round(c_act_elig, 4) if c_act_elig is not None else None,
            "eq3a_primary": eq3a_prim_summary,
            "eq3a_length_matched": eq3a_prim_lm,
            "eq3a_denovo": eq3a_prim_summary,
            "eq3a_rare_seen_topology_control": eq3a_rare_summary,
            "eq3a_rare_seen_topology_length_matched": eq3a_rare_lm,
            "eq3a_orphan": eq3a_rare_summary,
            "mdm16_denovo_bits": _safe_float(mdm_dn.get("bits_per_res"), 5),
            "mdm16_ood_jump_vs_mlm15": _safe_float(mdm_ood_jump, 5),
            "paired_3d_panel": struct_summary,
        }
        if isinstance((ht_all.get("bootstrap") or {}).get("B_total_gbits"), Mapping):
            entry["ht_all_bootstrap"] = {
                k: _compact_ci(ht_all["bootstrap"].get(k), 4)
                for k in ("B_total_gbits", "c_app_total_bits_per_param", "c_app_active_bits_per_param")
                if _compact_ci(ht_all["bootstrap"].get(k), 4) is not None
            }
        if isinstance((ht_elig.get("bootstrap") or {}).get("B_total_gbits"), Mapping):
            entry["ht_elig_bootstrap"] = {
                k: _compact_ci(ht_elig["bootstrap"].get(k), 4)
                for k in ("B_total_gbits", "c_app_total_bits_per_param", "c_app_active_bits_per_param")
                if _compact_ci(ht_elig["bootstrap"].get(k), 4) is not None
            }
        if eq3a_ht_summary is not None:
            entry["eq3a_temporal_post2025_homolog"] = eq3a_ht_summary
        if eq3a_hv_summary is not None:
            entry["eq3a_validated_nonpretrain_homolog"] = eq3a_hv_summary
        if eq3a_mega_summary is not None:
            entry["eq3a_megascale_miniprotein_control"] = eq3a_mega_summary
        if readout_proto == "bpe_seq_bits_per_aa":
            entry["bpe_metrics_unseen_fold"] = {
                "native_token_nll_nats": _safe_float(prim_dn.get("native_token_nll_nats"), 5),
                "mean_tokens_per_aa": _safe_float(prim_dn.get("mean_tokens_per_aa"), 5),
                "bits_per_res": _safe_float(prim_dn.get("bits_per_res"), 5),
                "cal_bits_per_res": _safe_float(prim_dn.get("calibrated_bits_per_res"), 5),
                "delta_cal_bits_per_res": _safe_float(prim_dn.get("delta_cal_bits"), 5),
            }
        elif isinstance(uf_prim_split.get("bpe_seq_bits_per_aa"), Mapping):
            fv_d = uf_prim_split["bpe_seq_bits_per_aa"]
            entry["full_vocab_bpe_diagnostic_unseen_fold"] = {
                "bits_per_res": _safe_float(fv_d.get("bits_per_res"), 5),
                "cal_bits_per_res": _safe_float(fv_d.get("calibrated_bits_per_res"), 5),
                "aa20_prob_mass": _safe_float(fv_d.get("aa20_prob_mass", prim_dn.get("aa20_prob_mass")), 5),
            }
        if stratum_curves:
            entry["mdm16_stratum_curves"] = stratum_curves
        if msa_summary is not None:
            entry["msa_panel"] = msa_summary

        models_out.append(entry)
        if is_protocol_mismatch:
            protocol_flagged.append(
                {
                    "model_id": mid,
                    "reason": (
                        "Released Prot-T5-XL/XXL-UniRef50 checkpoints use BERT-style denoising rather than "
                        "standard T5 <extra_id_0> decoder-prefix infilling; raw LOO CE ~26.6 bits/res and "
                        "H_cal ~4.31 bits/res (near uniform H0=4.322) -> excluded from intra-family scaling fits."
                    ),
                    "Delta_cal_denovo": eq3a_prim_summary["Delta_cal_denovo"] if eq3a_prim_summary else None,
                    "H_cal_denovo": eq3a_prim_summary["H_cal_denovo"] if eq3a_prim_summary else None,
                }
            )
        else:
            by_family[fam_group].append(entry)

    scaling_laws: dict[str, Any] = {}
    for fam, rows in sorted(by_family.items()):
        if not any(r.get("B_total_gbits_all") is not None for r in rows):
            continue
        fit_tot = _fit_family_scaling_laws(
            rows,
            param_key="n_non_embedding_params_total",
            c_app_key="c_app_total_bits_per_param",
        )
        if any(int(r["n_non_embedding_params_active"]) < int(r["n_non_embedding_params_total"]) for r in rows):
            fit_tot["active_param_scaling"] = _fit_family_scaling_laws(
                rows,
                param_key="n_non_embedding_params_active",
                c_app_key="c_app_active_bits_per_param",
            )
        scaling_laws[fam] = fit_tot

    sorted_models = sorted(models_out, key=lambda r: (str(r["family_group"]), int(r["n_params_non_emb"])))

    # Dual top-level population information estimates (eligible sampled HT vs full-database stratified extrapolation)
    elig_by_model: dict[str, dict[str, Any]] = {}
    all_by_model: dict[str, dict[str, Any]] = {}
    for r in sorted_models:
        mid_k = str(r["model_id"])
        if r.get("B_total_gbits_elig") is not None:
            elig_by_model[mid_k] = {
                "B_total_gbits": r["B_total_gbits_elig"],
                "B_total_se_gbits": r.get("B_total_se_gbits_elig"),
                "c_app_total_bits_per_param": r.get("c_app_total_bpp_elig"),
                "c_app_active_bits_per_param": r.get("c_app_active_bpp_elig"),
                "ci95_B_total_gbits": (r.get("ht_elig_bootstrap") or {}).get("B_total_gbits"),
            }
        if r.get("B_total_gbits_all") is not None:
            all_by_model[mid_k] = {
                "B_total_gbits": r["B_total_gbits_all"],
                "B_total_se_gbits": r.get("B_total_se_gbits_all"),
                "c_app_total_bits_per_param": r.get("c_app_total_bits_per_param"),
                "c_app_active_bits_per_param": r.get("c_app_active_bits_per_param"),
                "ci95_B_total_gbits": (r.get("ht_all_bootstrap") or {}).get("B_total_gbits"),
            }

    census_safe = resolved_census_summary or {}
    population_information_estimates = {
        "eligible_sampled_population_ht": {
            "estimator": "unbiased_horvitz_thompson_sampled_eligible_uniref50",
            "description": (
                "Unbiased Horvitz-Thompson population information estimate over the directly sampled "
                "eligible UniRef50 cluster strata (no out-of-stratum extrapolation)."
            ),
            "population_total_clusters_N": census_safe.get("eligible_total_clusters"),
            "population_total_representative_residues_T": census_safe.get("eligible_total_residues"),
            "headline_models": {k: elig_by_model[k] for k in HEADLINE_OPEN_MODEL_IDS if k in elig_by_model},
            "by_model": elig_by_model,
        },
        "full_database_stratified_extrapolation": {
            "estimator": "stratified_population_extrapolation_all_uniref50",
            "description": (
                "Full UniRef50 database stratified extrapolation extending per-bucket per-residue savings "
                "across all UniRef50 clusters including long/singleton strata."
            ),
            "population_total_clusters_N": census_safe.get("all_total_clusters"),
            "population_total_representative_residues_T": census_safe.get("all_total_residues"),
            "headline_models": {k: all_by_model[k] for k in HEADLINE_OPEN_MODEL_IDS if k in all_by_model},
            "by_model": all_by_model,
        },
    }

    # Top-level parallel eq3a_length_matched section side-by-side with unweighted eq3a
    eq3a_lm_parallel_rows: dict[str, dict[str, Any]] = {}
    for r in sorted_models:
        if r.get("eq3a_primary") is not None and r.get("eq3a_length_matched") is not None:
            u = r["eq3a_primary"]
            lm = r["eq3a_length_matched"]
            eq3a_lm_parallel_rows[str(r["model_id"])] = {
                "unweighted_eq3a": {
                    "H_seen_bits": u.get("H_seen_bits"),
                    "H_unseen_homolog_bits": u.get("H_unseen_homolog_bits"),
                    "H_unseen_fold_bits": u.get("H_unseen_fold_bits"),
                    "delta_h_univ": u.get("delta_h_univ"),
                    "delta_h_spec": u.get("delta_h_spec"),
                    "delta_h_res": u.get("delta_h_res"),
                    "delta_h_univ_cal": u.get("delta_h_univ_cal"),
                },
                "eq3a_length_matched": {
                    "H_seen_bits": lm.get("H_seen_bits"),
                    "H_unseen_homolog_bits": lm.get("H_unseen_homolog_bits"),
                    "H_unseen_fold_bits": lm.get("H_unseen_fold_bits"),
                    "delta_h_univ": lm.get("delta_h_univ"),
                    "delta_h_spec": lm.get("delta_h_spec"),
                    "delta_h_res": lm.get("delta_h_res"),
                    "delta_h_univ_cal": lm.get("delta_h_univ_cal"),
                    "delta_h_univ_shift_vs_unweighted": (lm.get("length_matching") or {}).get(
                        "delta_h_univ_shift_vs_unweighted"
                    ),
                },
            }

    eq3a_length_matched_overview = {
        "method": "6_bin_inverse_propensity_moment_standardization_to_seen_cath_matched",
        "rationale": (
            "Eliminates inter-tier sequence-length confounding across seen_cath_matched "
            "(median 176 aa, mean 192.61 aa), unseen_homolog (mean 142.98 aa across temporal_post2025 "
            "197.20 aa and validated_nonpretrain 88.76 aa), and unseen_fold_af3_length_matched "
            "(median 90 aa, mean 147.54 aa) by standardizing all three tiers to the seen_cath_matched "
            "length distribution alongside a temporal_post2025 length-matched homolog subset control."
        ),
        "bundle_length_diagnostics": length_moments,
        "headline_models": {
            k: eq3a_lm_parallel_rows[k] for k in HEADLINE_OPEN_MODEL_IDS if k in eq3a_lm_parallel_rows
        },
        "by_model": eq3a_lm_parallel_rows,
    }

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _resolve_git_commit(git_commit),
        "bundle_sha256": _resolve_bundle_sha256(effective_bundle_dir, files),
        "population_census": resolved_census_summary,
        "population_information_estimates": population_information_estimates,
        "eq3a_length_matched": eq3a_length_matched_overview,
        "counts": {
            "n_models_total": len(models_out),
            "n_models_in_protocol": len(models_out) - len(protocol_flagged),
            "n_protocol_mismatch_flagged": len(protocol_flagged),
            "n_pure_text_controls": sum(1 for r in models_out if r.get("is_pure_text_control")),
            "families_present": sorted(by_family.keys()),
        },
        "intra_family_scaling_laws": scaling_laws,
        "protocol_mismatch_diagnostics": protocol_flagged,
        "models": sorted_models,
    }
    assert_no_forbidden_infra_strings(report, label="open_model_audit_summary")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-dir", type=Path, default=REPO_ROOT / "results/open_model_audit/uniref50_bit_absorption/runs")
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Optional open_audit_bundle directory to resolve bundle_manifest.json population census.",
    )
    p.add_argument(
        "--random-supply-summary",
        type=Path,
        default=REPO_ROOT / "output/stage1_wsd/stage1_combined_wave3_summary.json",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results/open_model_audit/uniref50_bit_absorption/open_plm_audit_summary.json",
    )
    p.add_argument(
        "--results-out",
        type=Path,
        default=None,
        help="Optional mirror output JSON path (e.g., results/extensions/.../open_plm_audit_summary.json).",
    )
    p.add_argument("--git-commit", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = summarize_open_model_audit(
        args.audit_dir,
        random_supply_summary_path=args.random_supply_summary if args.random_supply_summary.is_file() else None,
        bundle_dir=args.bundle_dir,
        git_commit=args.git_commit,
    )
    write_json_with_sha256(args.out, report)
    if args.results_out is not None:
        write_json_with_sha256(args.results_out, report)
    size_kb = args.out.stat().st_size / 1024.0
    print(
        json.dumps(
            {
                "status": "ok",
                "out": str(args.out),
                "size_kb": round(size_kb, 2),
                "counts": report["counts"],
                "population_census": report["population_census"],
                "headline_elig_ht": report["population_information_estimates"]["eligible_sampled_population_ht"][
                    "headline_models"
                ],
                "headline_full_db": report["population_information_estimates"]["full_database_stratified_extrapolation"][
                    "headline_models"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
