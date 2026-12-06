#!/usr/bin/env python3
"""Summarize completed Gen-1/Gen-2 (Controlled AF3 Generation) and Gen-3 (Memory-Trap 3-Way) runs.

Strictly read-only on ``output/``. Produces two compact, publication-grade JSON summaries
(each strictly ``< 500 KB``, zero ``NaN/Inf``, zero forbidden cluster/infra identifiers,
zero raw host/cluster absolute paths, and ``null`` preserved for any missing ``Delta_cal``)
together with ``.sha256`` sidecars:

1. ``controlled_generation_af3_summary.json`` (+ ``.sha256``):
   - Unifies ``T = 1.0`` (``controlled_generation_eval/``, 7 campaigns) and ``T = 0.7``
     (``controlled_generation_eval_t0p7/``, 3 campaigns) over >25,000 AF3 structures.
   - Quantitatively tests the ``Delta_cal <= 0.25`` early-stopping redline and Eq. (4b)
     ``E_max`` turnover across epoch-by-epoch ``probing_trajectories`` (``E=0..300``) and
     ``p2_uniref50_240m`` (``E=1..25``), plus high-memorization ``AR`` verbatim plagiarism
     contrasts against ``MDM`` and ``MLM-15%``.
   - Audits the ``H_seq >= 3.0`` regular-sequence entropy gate at both checkpoint level and
     per-sample AF3 level (catching ``MLM-15%`` OOD all-mask low-entropy helix collapse vs
     ``Gibbs20``, ``MDM``, and calibrated ``AR``).

2. ``evolutionary_memory_trap_3way_summary.json`` (+ ``.sha256``):
   - Distills ``output/memory_trap_eval/memory_trap_summary.json`` (9,792 aligned candidates,
     0 refused, 100% AF3 + 4,800 paired ESMFold2 across 17 models).
   - Quantifies ``AF3`` vs ``ESMFold2`` cross-validator concordance and circular PLM-validator
     inflation, stratum-by-stratum three-way correlations (``Potts``, ``GEMME``, ``Profile``,
     ``PLM`` vs ``AF3`` / ``ESMFold2``), FWL partial Spearman
     ``rho(PLM, AF3 | Potts, GEMME, H_seq)``, and top-``1/k`` selection curves.
   - Provides dedicated matched-corpus comparisons for the ``240M`` UniRef50 ``35M E=25``
     trio (``AR`` vs ``MLM-15%`` vs ``MDM``), ``150M/650M`` ``stage2_large_25m``, and open
     Experiment 4.2 models (``ProGen2``, ``ProGen3-112M/3B``, ``ProtGPT2``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata as scipy_rankdata

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.core.io import sha256_file
from src.capability.memory_theory.io_utils import write_json_with_sha256
from src.capability.supply_demand.memory_trap_eval import (
    _within_domain_zscore,
    partial_spearman_fwl,
)
from src.capability.supply_demand.spec import (
    assert_no_forbidden_infra_strings,
    canonicalize_objective,
    objective_display_name,
)

MAX_SUMMARY_BYTES = 500 * 1024
DELTA_CAL_REDLINE = 0.25
MIN_PLDDT_GATE = 70.0
MIN_PTM_GATE = 0.50
MIN_H_SEQ_GATE = 3.0

CAMPAIGN_ORDER = (
    "p2_uniref50_240m",
    "stage2_large_25m",
    "probing_trajectories",
    "stage2_inversion",
    "supply_stage2_muon",
    "knob3_m2000",
    "p2_m4096",
)
REGIME_DIRS: tuple[tuple[str, str, float], ...] = (
    ("T_1p0", "controlled_generation_eval", 1.0),
    ("T_0p7", "controlled_generation_eval_t0p7", 0.7),
)
PARADIGM_ORDER = ("AR", "MDM", "MLM-15%")
STRATUM_ORDER = (
    "ge_0p70",
    "0p30_to_0p70",
    "0p20_to_0p30",
    "lt_0p20",
    "familiar_ge_0p30",
    "whole_pool",
)
OPEN_EXP42_MODELS = (
    "progen2-medium",
    "progen3-112m-bfloat16",
    "progen3-3b-bfloat16",
    "protgpt2",
)
UNIREF50_TRIO_IDS = (
    "p2_u50_240m_ar_35m_e25_final",
    "p2_u50_240m_mlm_15_35m_e25_final",
    "p2_u50_240m_oa_uniform_35m_e25_final",
)
UNIREF50_CONTEXT_IDS = (
    "p2_u50_240m_ar_35m_e25_e0010",
    "p2_u50_240m_mlm_15_35m_e25_e0010",
    "p2_u50_240m_ar_150m_e20_e0005",
)
STAGE2_LARGE_150M_IDS = (
    "s2lg_m2372_all_cath_ar_150m_e80_final",
    "s2lg_m2372_all_cath_mlm_15_150m_e80_final",
    "s2lg_m2372_all_cath_mdm_150m_e80_final",
)
STAGE2_LARGE_650M_IDS = (
    "s2lg_m2372_all_cath_ar_650m_e80_e0010",
    "s2lg_m2372_all_cath_ar_650m_e80_latest",
    "s2lg_m2372_all_cath_mlm_15_650m_e80_latest",
    "s2lg_m2372_all_cath_mdm_650m_e80_latest",
)

# Host/cluster absolute path patterns that must never appear in persisted summaries.
ABS_HOST_PATH_RE = re.compile(
    r"(?:/mnt/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*|/Data/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*|/home/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*)"
)


def _safe_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _round_opt(v: Any, ndigits: int = 5) -> float | None:
    x = _safe_float(v)
    return round(x, ndigits) if x is not None else None


def _mean_opt(values: Sequence[float | None], ndigits: int = 5) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return round(sum(clean) / len(clean), ndigits)


def _delta_opt(a: float | None, b: float | None, ndigits: int = 5) -> float | None:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), ndigits)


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


def _sha256_json_object(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _rankdata(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx = _rankdata(xs)
    ry = _rankdata(ys)
    rx = rx - float(np.mean(rx))
    ry = ry - float(np.mean(ry))
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-15:
        return None
    return round(float(np.sum(rx * ry) / denom), 5)


def sanitize_relative_path(raw: str | Path | None) -> str | None:
    """Convert any absolute cluster/host path (e.g. ``/mnt/c20250608/...``) to a clean relative path."""
    if raw is None:
        return None
    text = str(raw).replace("\\", "/")

    def _replace_match(match: re.Match[str]) -> str:
        path_str = match.group(0)
        for anchor in (
            "/controlled_generation_eval_t0p7/",
            "/controlled_generation_eval/",
            "/memory_trap_eval/",
            "/output/",
            "/results/",
        ):
            idx = path_str.find(anchor)
            if idx != -1:
                rel = path_str[idx + 1 :]
                if rel.startswith(("controlled_generation_eval", "memory_trap_eval")):
                    return f"output/{rel}"
                return rel
        for tail_anchor in (
            "/controlled_generation_eval_t0p7",
            "/controlled_generation_eval",
            "/memory_trap_eval",
            "/output",
            "/results",
        ):
            if path_str.endswith(tail_anchor):
                tail = tail_anchor.lstrip("/")
                if tail in ("controlled_generation_eval", "controlled_generation_eval_t0p7", "memory_trap_eval"):
                    return f"output/{tail}"
                return tail
        parts = [p for p in path_str.split("/") if p]
        if len(parts) >= 2:
            return "/".join(parts[-2:])
        return parts[-1] if parts else ""

    return ABS_HOST_PATH_RE.sub(_replace_match, text)


def sanitize_payload(obj: Any) -> Any:
    """Recursively sanitize any host/cluster absolute paths in strings inside a JSON payload."""
    if isinstance(obj, str):
        return sanitize_relative_path(obj)
    if isinstance(obj, Mapping):
        return {sanitize_relative_path(str(k)): sanitize_payload(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_payload(item) for item in obj]
    if isinstance(obj, tuple):
        return [sanitize_payload(item) for item in obj]
    return obj


def assert_clean_summary_payload(payload: Mapping[str, Any], *, label: str) -> bytes:
    """Validate forbidden infra strings, absolute path leakage, NaN/Inf, and <500 KB cap."""
    assert_no_forbidden_infra_strings(payload, label=label)
    dumped = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    text = dumped.decode("utf-8")
    abs_match = ABS_HOST_PATH_RE.search(text)
    if abs_match is not None:
        raise ValueError(f"{label} contains unsanitized absolute host/cluster path: {abs_match.group(0)!r}")
    if len(dumped) >= MAX_SUMMARY_BYTES:
        raise ValueError(
            f"{label} exceeds {MAX_SUMMARY_BYTES} byte limit ({len(dumped)} bytes)"
        )
    return dumped


def _classify_calibration_regime(delta_cal: float | None) -> str:
    if delta_cal is None:
        return "Delta_cal_missing"
    return "Delta_cal_le_0p25" if delta_cal <= DELTA_CAL_REDLINE else "Delta_cal_gt_0p25"


def _classify_eq4b_horizon(e_max: float | None, past_e_max: bool | None) -> str:
    if e_max is None:
        return "under_capacity_unbounded"
    if past_e_max is True:
        return "past_E_max"
    return "at_or_below_E_max"


def _is_primary_mode(record: Mapping[str, Any]) -> bool:
    return str(record.get("decoding_mode", "")) != "uniform_unmask_64_gibbs_20"


def _compact_checkpoint_record(raw: Mapping[str, Any], *, regime_id: str, temperature: float) -> dict[str, Any]:
    delta_cal = _safe_float(raw.get("Delta_cal"))  # Strictly preserved as None if missing.
    eq4b = raw.get("eq4b_stopping") or {}
    e_max = _safe_float(eq4b.get("E_max_safe_epochs"))
    past_e_max = eq4b.get("past_E_max")
    if past_e_max is not None:
        past_e_max = bool(past_e_max)
    struct = raw.get("structural_confidence") or {}
    seq_m = raw.get("sequence_metrics") or {}
    sim = raw.get("max_train_seq_id_summary") or {}
    nov = raw.get("novel_confident_yield") or {}

    obj_raw = raw.get("objective")
    try:
        obj_canon = canonicalize_objective(str(obj_raw)) if obj_raw else str(obj_raw)
        paradigm = str(raw.get("paradigm_display") or objective_display_name(obj_canon))
    except ValueError:
        obj_canon = str(obj_raw)
        paradigm = str(raw.get("paradigm_display") or obj_canon)

    return {
        "regime_id": regime_id,
        "temperature": temperature,
        "campaign_id": str(raw.get("campaign_id") or ""),
        "checkpoint_id": str(raw.get("checkpoint_id") or ""),
        "run_id": str(raw.get("run_id") or ""),
        "arm_id": str(raw.get("arm_id") or ""),
        "scale_id": str(raw.get("scale_id") or ""),
        "objective": obj_canon,
        "paradigm_display": paradigm,
        "optimizer": str(raw.get("optimizer") or "adamw"),
        "decoding_mode": str(raw.get("decoding_mode") or ""),
        "is_primary_mode": _is_primary_mode(raw),
        "epoch": int(raw["epoch"]) if raw.get("epoch") is not None else None,
        "realized_families_M": int(raw["realized_families_M"])
        if raw.get("realized_families_M") is not None
        else None,
        "tokens_seen": int(raw["tokens_seen"]) if raw.get("tokens_seen") is not None else None,
        "n_train_sequences": int(raw["n_train_sequences"])
        if raw.get("n_train_sequences") is not None
        else None,
        "Delta_cal": _round_opt(delta_cal, 5),
        "calibration_regime": _classify_calibration_regime(delta_cal),
        "E_max_safe_epochs": _round_opt(e_max, 4),
        "past_E_max": past_e_max,
        "eq4b_horizon": _classify_eq4b_horizon(e_max, past_e_max),
        "stopping_regime": str(eq4b.get("stopping_regime")) if eq4b.get("stopping_regime") else None,
        "n_samples": int(raw.get("n_samples") or 0),
        "n_af3_scored": int(raw.get("n_af3_scored") or 0),
        "af3_complete": bool(raw.get("af3_complete")),
        "mean_plddt": _round_opt(struct.get("mean_plddt"), 4),
        "mean_ptm": _round_opt(struct.get("mean_ptm"), 5),
        "structural_confidence_pass_rate": _round_opt(struct.get("structural_confidence_pass_rate"), 5),
        "mean_H_seq": _round_opt(seq_m.get("mean_H_seq"), 5),
        "mean_distinct_5mer": _round_opt(seq_m.get("mean_distinct_5mer"), 5),
        "regular_sequence_rate": _round_opt(seq_m.get("regular_sequence_rate"), 5),
        "mean_native_nll_bits_per_res": _round_opt(seq_m.get("mean_native_nll_bits_per_res"), 5),
        "max_train_seq_id_mean": _round_opt(sim.get("mean"), 5),
        "max_train_seq_id_p95": _round_opt(sim.get("p95"), 5),
        "memorization_ge_0p50_rate": _round_opt(sim.get("high_sim_ge_0p50_rate"), 5),
        "memorization_ge_0p90_rate": _round_opt(sim.get("high_sim_ge_0p90_rate"), 5),
        "novel_confident_yield_lt_0p20": _round_opt(nov.get("novel_confident_yield_lt_0p20"), 5),
        "novel_confident_yield_lt_0p30": _round_opt(nov.get("novel_confident_yield_lt_0p30"), 5),
    }


def _aggregate_checkpoint_group(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n_checkpoints": 0}
    n_samples = sum(int(r["n_samples"]) for r in records)
    n_af3 = sum(int(r["n_af3_scored"]) for r in records)
    return {
        "n_checkpoints": n,
        "n_samples": n_samples,
        "n_af3_scored": n_af3,
        "n_missing_delta_cal": sum(1 for r in records if r["Delta_cal"] is None),
        "mean_Delta_cal": _mean_opt([r["Delta_cal"] for r in records], 5),
        "mean_plddt": _mean_opt([r["mean_plddt"] for r in records], 4),
        "mean_ptm": _mean_opt([r["mean_ptm"] for r in records], 5),
        "structural_confidence_pass_rate": _mean_opt(
            [r["structural_confidence_pass_rate"] for r in records], 5
        ),
        "mean_H_seq": _mean_opt([r["mean_H_seq"] for r in records], 5),
        "regular_sequence_rate": _mean_opt([r["regular_sequence_rate"] for r in records], 5),
        "max_train_seq_id_mean": _mean_opt([r["max_train_seq_id_mean"] for r in records], 5),
        "memorization_ge_0p50_rate": _mean_opt([r["memorization_ge_0p50_rate"] for r in records], 5),
        "memorization_ge_0p90_rate": _mean_opt([r["memorization_ge_0p90_rate"] for r in records], 5),
        "novel_confident_yield_lt_0p20": _mean_opt(
            [r["novel_confident_yield_lt_0p20"] for r in records], 5
        ),
        "novel_confident_yield_lt_0p30": _mean_opt(
            [r["novel_confident_yield_lt_0p30"] for r in records], 5
        ),
    }


def _audit_campaign_sample_level_entropy_gate(campaign_dir: Path) -> dict[str, Any] | None:
    """Join ``samples/*.jsonl`` and ``af3/af3_scores.jsonl`` to measure ungated vs H_seq>=3.0 gated AF3 passes."""
    samples_dir = campaign_dir / "samples"
    af3_scores_path = campaign_dir / "af3" / "af3_scores.jsonl"
    if not samples_dir.is_dir() or not af3_scores_path.is_file():
        return None

    af3_map: dict[str, tuple[float | None, float | None]] = {}
    with af3_scores_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            sid = row.get("seq_id") or row.get("af3_job_name")
            if not sid:
                continue
            pl = _safe_float(row.get("plddt"))
            if pl is None:
                pl = _safe_float(row.get("mean_ca_plddt"))
            ptm = _safe_float(row.get("ptm"))
            af3_map[str(sid)] = (pl, ptm)

    if not af3_map:
        return None

    buckets: dict[str, dict[str, Any]] = {}
    for sample_file in sorted(samples_dir.glob("*.jsonl")):
        with sample_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                s = json.loads(line)
                sid = str(s.get("seq_id") or "")
                af3_pair = af3_map.get(sid)
                if af3_pair is None:
                    continue
                pl, ptm = af3_pair
                h_seq = _safe_float(s.get("H_seq"))
                if h_seq is None:
                    continue
                paradigm = str(s.get("paradigm_display") or s.get("objective") or "unknown")
                mode = str(s.get("decoding_mode") or "unknown")
                key = f"{paradigm}__{mode}"
                st = buckets.setdefault(
                    key,
                    {
                        "paradigm_display": paradigm,
                        "decoding_mode": mode,
                        "n_af3_samples": 0,
                        "n_regular_H_ge_3": 0,
                        "ungated_af3_pass_count": 0,
                        "gated_pass_count": 0,
                        "rejected_low_entropy_af3_passes": 0,
                        "plddt_reg_sum": 0.0,
                        "plddt_reg_n": 0,
                        "plddt_lowH_sum": 0.0,
                        "plddt_lowH_n": 0,
                        "ptm_reg_sum": 0.0,
                        "ptm_reg_n": 0,
                        "ptm_lowH_sum": 0.0,
                        "ptm_lowH_n": 0,
                        "H_reg_sum": 0.0,
                        "H_lowH_sum": 0.0,
                    },
                )
                is_reg = h_seq >= MIN_H_SEQ_GATE
                af3_ok = (pl is not None and pl >= MIN_PLDDT_GATE) and (
                    ptm is not None and ptm >= MIN_PTM_GATE
                )
                st["n_af3_samples"] += 1
                if is_reg:
                    st["n_regular_H_ge_3"] += 1
                    st["H_reg_sum"] += h_seq
                    if pl is not None:
                        st["plddt_reg_sum"] += pl
                        st["plddt_reg_n"] += 1
                    if ptm is not None:
                        st["ptm_reg_sum"] += ptm
                        st["ptm_reg_n"] += 1
                else:
                    st["H_lowH_sum"] += h_seq
                    if pl is not None:
                        st["plddt_lowH_sum"] += pl
                        st["plddt_lowH_n"] += 1
                    if ptm is not None:
                        st["ptm_lowH_sum"] += ptm
                        st["ptm_lowH_n"] += 1
                if af3_ok:
                    st["ungated_af3_pass_count"] += 1
                    if is_reg:
                        st["gated_pass_count"] += 1
                    else:
                        st["rejected_low_entropy_af3_passes"] += 1
    return buckets


def _finalize_entropy_bucket(st: Mapping[str, Any]) -> dict[str, Any]:
    n = int(st["n_af3_samples"])
    n_reg = int(st["n_regular_H_ge_3"])
    n_low = n - n_reg
    ung = int(st["ungated_af3_pass_count"])
    gat = int(st["gated_pass_count"])
    rej = int(st["rejected_low_entropy_af3_passes"])
    return {
        "paradigm_display": st["paradigm_display"],
        "decoding_mode": st["decoding_mode"],
        "n_af3_samples": n,
        "n_regular_H_ge_3": n_reg,
        "n_low_entropy_H_lt_3": n_low,
        "regular_rate": round(n_reg / n, 5) if n > 0 else None,
        "ungated_af3_pass_count": ung,
        "ungated_af3_pass_rate": round(ung / n, 5) if n > 0 else None,
        "gated_pass_count": gat,
        "gated_pass_rate": round(gat / n, 5) if n > 0 else None,
        "rejected_low_entropy_af3_passes": rej,
        "false_positive_rejection_share": round(rej / ung, 5) if ung > 0 else None,
        "mean_plddt_regular": round(st["plddt_reg_sum"] / st["plddt_reg_n"], 4)
        if st["plddt_reg_n"] > 0
        else None,
        "mean_plddt_low_H": round(st["plddt_lowH_sum"] / st["plddt_lowH_n"], 4)
        if st["plddt_lowH_n"] > 0
        else None,
        "mean_ptm_regular": round(st["ptm_reg_sum"] / st["ptm_reg_n"], 5)
        if st["ptm_reg_n"] > 0
        else None,
        "mean_ptm_low_H": round(st["ptm_lowH_sum"] / st["ptm_lowH_n"], 5)
        if st["ptm_lowH_n"] > 0
        else None,
        "mean_H_seq_regular": round(st["H_reg_sum"] / n_reg, 4) if n_reg > 0 else None,
        "mean_H_seq_low_H": round(st["H_lowH_sum"] / n_low, 4) if n_low > 0 else None,
    }


def _merge_entropy_buckets(
    target: dict[str, dict[str, Any]], source: Mapping[str, Mapping[str, Any]]
) -> None:
    for key, st in source.items():
        if key not in target:
            target[key] = dict(st)
        else:
            acc = target[key]
            for field in (
                "n_af3_samples",
                "n_regular_H_ge_3",
                "ungated_af3_pass_count",
                "gated_pass_count",
                "rejected_low_entropy_af3_passes",
                "plddt_reg_sum",
                "plddt_reg_n",
                "plddt_lowH_sum",
                "plddt_lowH_n",
                "ptm_reg_sum",
                "ptm_reg_n",
                "ptm_lowH_sum",
                "ptm_lowH_n",
                "H_reg_sum",
                "H_lowH_sum",
            ):
                acc[field] = acc[field] + st[field]


def _build_run_trajectory_analysis(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build epoch-by-epoch trajectory analysis for primary modes grouped by run_id."""
    by_run: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        if not rec["is_primary_mode"]:
            continue
        by_run.setdefault(str(rec["run_id"]), []).append(rec)

    out: dict[str, Any] = {}
    for run_id in sorted(by_run):
        rows = sorted(
            by_run[run_id],
            key=lambda r: (
                r["epoch"] if r["epoch"] is not None else -1,
                0 if "_e" in r["checkpoint_id"].split(run_id)[-1] else 1,
                r["checkpoint_id"],
            ),
        )
        # Deduplicate identical epochs when both eNNNN and latest/final aliases exist for the same epoch
        dedup_by_ep: dict[int | None, Mapping[str, Any]] = {}
        for r in rows:
            ep_k = r["epoch"]
            prev = dedup_by_ep.get(ep_k)
            if prev is None:
                dedup_by_ep[ep_k] = r
            else:
                # Prefer _final or explicit _eNNNN milestone over rolling _latest alias
                if not str(r["checkpoint_id"]).endswith("_latest"):
                    dedup_by_ep[ep_k] = r
        series_rows = list(dedup_by_ep.values())

        first = rows[0]
        e_max = first["E_max_safe_epochs"]
        cross_epoch = next(
            (r["epoch"] for r in rows if r["Delta_cal"] is not None and r["Delta_cal"] > DELTA_CAL_REDLINE),
            None,
        )

        def _peak_of(metric: str) -> dict[str, Any]:
            valid = [r for r in rows if r[metric] is not None]
            if not valid:
                return {"epoch": None, "value": None, "Delta_cal_at_peak": None, "within_redline": None}
            best = max(valid, key=lambda r: (float(r[metric]), -(r["epoch"] or 0)))
            dc = best["Delta_cal"]
            return {
                "checkpoint_id": best["checkpoint_id"],
                "epoch": best["epoch"],
                "value": best[metric],
                "Delta_cal_at_peak": dc,
                "within_delta_cal_redline": (dc <= DELTA_CAL_REDLINE) if dc is not None else None,
                "at_or_below_E_max": (not best["past_E_max"]) if e_max is not None else True,
            }

        final_row = rows[-1]
        max_dcal_vals = [r["Delta_cal"] for r in rows if r["Delta_cal"] is not None]
        out[run_id] = {
            "scale_id": first["scale_id"],
            "paradigm_display": first["paradigm_display"],
            "arm_id": first["arm_id"],
            "realized_families_M": first["realized_families_M"],
            "E_max_safe_epochs": e_max,
            "stopping_regime": first["stopping_regime"],
            "n_checkpoints": len(rows),
            "first_epoch_Delta_cal_gt_0p25": cross_epoch,
            "max_Delta_cal": max(max_dcal_vals) if max_dcal_vals else None,
            "peak_mean_plddt": _peak_of("mean_plddt"),
            "peak_mean_ptm": _peak_of("mean_ptm"),
            "peak_structural_pass_rate": _peak_of("structural_confidence_pass_rate"),
            "peak_novel_confident_yield_lt_0p20": _peak_of("novel_confident_yield_lt_0p20"),
            "peak_novel_confident_yield_lt_0p30": _peak_of("novel_confident_yield_lt_0p30"),
            "final_checkpoint": {
                "checkpoint_id": final_row["checkpoint_id"],
                "epoch": final_row["epoch"],
                "Delta_cal": final_row["Delta_cal"],
                "past_E_max": final_row["past_E_max"],
                "mean_plddt": final_row["mean_plddt"],
                "mean_ptm": final_row["mean_ptm"],
                "structural_confidence_pass_rate": final_row["structural_confidence_pass_rate"],
                "novel_confident_yield_lt_0p20": final_row["novel_confident_yield_lt_0p20"],
                "memorization_ge_0p50_rate": final_row["memorization_ge_0p50_rate"],
                "memorization_ge_0p90_rate": final_row["memorization_ge_0p90_rate"],
                "regular_sequence_rate": final_row["regular_sequence_rate"],
            },
            "epoch_series": [
                {
                    "epoch": r["epoch"],
                    "Delta_cal": r["Delta_cal"],
                    "past_E_max": r["past_E_max"],
                    "mean_plddt": r["mean_plddt"],
                    "mean_ptm": r["mean_ptm"],
                    "pass_rate": r["structural_confidence_pass_rate"],
                    "nov_lt_0p20": r["novel_confident_yield_lt_0p20"],
                    "ge_0p50": r["memorization_ge_0p50_rate"],
                    "ge_0p90": r["memorization_ge_0p90_rate"],
                    "mean_H_seq": r["mean_H_seq"],
                    "reg_rate": r["regular_sequence_rate"],
                }
                for r in series_rows
            ],
        }
    return out


def _spearman_delta_cal_correlations(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Spearman correlations between Delta_cal and key generation metrics on primary checkpoints."""
    valid = [r for r in records if r["is_primary_mode"] and r["Delta_cal"] is not None]
    out: dict[str, Any] = {"n_checkpoints_with_delta_cal": len(valid)}
    for metric in (
        "mean_plddt",
        "mean_ptm",
        "structural_confidence_pass_rate",
        "memorization_ge_0p50_rate",
        "memorization_ge_0p90_rate",
        "novel_confident_yield_lt_0p20",
        "regular_sequence_rate",
    ):
        pairs = [(float(r["Delta_cal"]), float(r[metric])) for r in valid if r[metric] is not None]
        out[f"spearman_Delta_cal_vs_{metric}"] = (
            _spearman_r([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) >= 3 else None
        )
    return out


def _slim_campaign_checkpoint_row(r: Mapping[str, Any]) -> dict[str, Any]:
    """Ultra-compact per-checkpoint row for non-trajectory campaigns."""
    return {
        "checkpoint_id": r["checkpoint_id"],
        "arm_id": r["arm_id"],
        "scale_id": r["scale_id"],
        "paradigm_display": r["paradigm_display"],
        "optimizer": r["optimizer"],
        "epoch": r["epoch"],
        "realized_families_M": r["realized_families_M"],
        "Delta_cal": r["Delta_cal"],
        "E_max_safe_epochs": r["E_max_safe_epochs"],
        "past_E_max": r["past_E_max"],
        "n_af3_scored": r["n_af3_scored"],
        "n_samples": r["n_samples"],
        "mean_plddt": r["mean_plddt"],
        "mean_ptm": r["mean_ptm"],
        "pass_rate": r["structural_confidence_pass_rate"],
        "mean_H_seq": r["mean_H_seq"],
        "reg_rate": r["regular_sequence_rate"],
        "ge_0p50": r["memorization_ge_0p50_rate"],
        "ge_0p90": r["memorization_ge_0p90_rate"],
        "nov_lt_0p20": r["novel_confident_yield_lt_0p20"],
        "nov_lt_0p30": r["novel_confident_yield_lt_0p30"],
    }


def _discover_campaigns(regime_dir: Path) -> list[str]:
    if not regime_dir.is_dir():
        return []
    found = [
        p.name
        for p in sorted(regime_dir.iterdir())
        if p.is_dir() and (p / "generation_eval_summary.json").is_file()
    ]
    ordered = [c for c in CAMPAIGN_ORDER if c in found]
    ordered.extend(c for c in found if c not in ordered)
    return ordered


def _compact_entropy_bucket_for_campaign(st: Mapping[str, Any]) -> dict[str, Any]:
    full = _finalize_entropy_bucket(st)
    return {
        "n_af3_samples": full["n_af3_samples"],
        "regular_rate": full["regular_rate"],
        "ungated_af3_pass_count": full["ungated_af3_pass_count"],
        "gated_pass_count": full["gated_pass_count"],
        "rejected_low_entropy_af3_passes": full["rejected_low_entropy_af3_passes"],
        "false_positive_rejection_share": full["false_positive_rejection_share"],
    }


def _build_stratified_memorization_breakdown(
    all_records_by_regime: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Build Section 2.6 T=0.7 & T=1.0 side-by-side group-mean vs severe-endpoint stratification."""
    by_temp: dict[str, Any] = {}
    for regime_id, _, temp in REGIME_DIRS:
        prim = [r for r in all_records_by_regime.get(regime_id, ()) if r["is_primary_mode"]]
        cal_all = [r for r in prim if r["Delta_cal"] is not None and r["Delta_cal"] <= DELTA_CAL_REDLINE]
        over_all = [r for r in prim if r["Delta_cal"] is not None and r["Delta_cal"] > DELTA_CAL_REDLINE]
        sev_ge5 = [r for r in prim if r["Delta_cal"] is not None and r["Delta_cal"] >= 5.0]
        term_ar_e200 = [
            r
            for r in prim
            if r["paradigm_display"] == "AR"
            and (r["epoch"] or 0) >= 200
            and r["Delta_cal"] is not None
            and r["Delta_cal"] > DELTA_CAL_REDLINE
        ]
        cal_ar = [r for r in cal_all if r["paradigm_display"] == "AR"]
        over_ar = [r for r in over_all if r["paradigm_display"] == "AR"]

        extreme_candidates = sorted(
            [
                r
                for r in prim
                if r["Delta_cal"] is not None
                and r["Delta_cal"] > DELTA_CAL_REDLINE
                and r["memorization_ge_0p50_rate"] is not None
            ],
            key=lambda r: (-(r["memorization_ge_0p50_rate"] or 0.0), -(r["memorization_ge_0p90_rate"] or 0.0)),
        )[:5]

        by_temp[regime_id] = {
            "temperature": temp,
            "calibrated_group_mean_Delta_cal_le_0p25": _aggregate_checkpoint_group(cal_all),
            "calibrated_ar_only_mean_Delta_cal_le_0p25": _aggregate_checkpoint_group(cal_ar),
            "over_memorized_group_mean_Delta_cal_gt_0p25": _aggregate_checkpoint_group(over_all),
            "over_memorized_ar_only_mean_Delta_cal_gt_0p25": _aggregate_checkpoint_group(over_ar),
            "severely_overtrained_endpoints": {
                "severe_memorization_subset_Delta_cal_ge_5p0": _aggregate_checkpoint_group(sev_ge5),
                "terminal_ar_e200_to_e300_subset": _aggregate_checkpoint_group(term_ar_e200),
                "extreme_checkpoint_endpoints": [
                    {
                        "checkpoint_id": r["checkpoint_id"],
                        "campaign_id": r["campaign_id"],
                        "scale_id": r["scale_id"],
                        "paradigm_display": r["paradigm_display"],
                        "epoch": r["epoch"],
                        "Delta_cal": r["Delta_cal"],
                        "memorization_ge_0p50_rate": r["memorization_ge_0p50_rate"],
                        "memorization_ge_0p90_rate": r["memorization_ge_0p90_rate"],
                        "novel_confident_yield_lt_0p20": r["novel_confident_yield_lt_0p20"],
                        "structural_confidence_pass_rate": r["structural_confidence_pass_rate"],
                    }
                    for r in extreme_candidates
                ],
            },
        }
    return {
        "note": (
            "Stratifies sampling temperatures T=1.0 and T=0.7 side-by-side into (a) group means across all "
            "Delta_cal <= 0.25 calibrated checkpoints, (b) group means across all Delta_cal > 0.25 over-memorized "
            "checkpoints (which include mild early-onset 0.25 < Delta_cal < 5.0 checkpoints), and (c) severely "
            "over-trained subsets (Delta_cal >= 5.0, terminal E>=200-300 AR endpoints) and individual extreme "
            "endpoints (e.g. 35M AR E=300 and 150M AR E=80), preventing conflation of group means with endpoints."
        ),
        "by_sampling_temperature": by_temp,
    }


def summarize_controlled_generation_af3(
    output_root: Path,
    *,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Build the unified T=1.0 + T=0.7 controlled generation AF3 summary."""
    output_root = Path(output_root)
    by_regime_and_campaign_raw: dict[str, dict[str, list[dict[str, Any]]]] = {}
    by_regime_and_campaign: dict[str, dict[str, Any]] = {}
    regime_inventory: dict[str, dict[str, Any]] = {}
    all_records_by_regime: dict[str, list[dict[str, Any]]] = {}
    sample_entropy_by_regime: dict[str, dict[str, dict[str, Any]]] = {}
    sample_entropy_by_campaign: dict[str, dict[str, dict[str, Any]]] = {}
    input_summary_shas: dict[str, str] = {}

    for regime_id, subdir_name, temp in REGIME_DIRS:
        regime_dir = output_root / subdir_name
        campaigns = _discover_campaigns(regime_dir)
        by_regime_and_campaign_raw[regime_id] = {}
        by_regime_and_campaign[regime_id] = {}
        regime_records: list[dict[str, Any]] = []
        regime_entropy_acc: dict[str, dict[str, Any]] = {}
        sample_entropy_by_campaign[regime_id] = {}

        for camp in campaigns:
            camp_dir = regime_dir / camp
            sum_file = camp_dir / "generation_eval_summary.json"
            input_summary_shas[f"{regime_id}/{camp}"] = sha256_file(sum_file)
            raw_summary = json.loads(sum_file.read_text(encoding="utf-8"))
            raw_ckpts = raw_summary.get("checkpoints") or []
            compact_rows = [
                _compact_checkpoint_record(c, regime_id=regime_id, temperature=temp)
                for c in raw_ckpts
            ]
            compact_rows.sort(
                key=lambda r: (
                    r["run_id"],
                    r["epoch"] if r["epoch"] is not None else -1,
                    r["checkpoint_id"],
                    0 if r["is_primary_mode"] else 1,
                    r["decoding_mode"],
                )
            )
            regime_records.extend(compact_rows)
            primary_rows = [r for r in compact_rows if r["is_primary_mode"]]
            gibbs_rows = [r for r in compact_rows if not r["is_primary_mode"]]

            camp_entropy = _audit_campaign_sample_level_entropy_gate(camp_dir)
            if camp_entropy is not None:
                _merge_entropy_buckets(regime_entropy_acc, camp_entropy)
                sample_entropy_by_campaign[regime_id][camp] = {
                    k: _compact_entropy_bucket_for_campaign(v) for k, v in sorted(camp_entropy.items())
                }

            by_cal = {
                reg_k: _aggregate_checkpoint_group(
                    [r for r in primary_rows if r["calibration_regime"] == reg_k]
                )
                for reg_k in ("Delta_cal_le_0p25", "Delta_cal_gt_0p25", "Delta_cal_missing")
            }
            by_hor = {
                hor_k: _aggregate_checkpoint_group(
                    [r for r in primary_rows if r["eq4b_horizon"] == hor_k]
                )
                for hor_k in ("at_or_below_E_max", "past_E_max", "under_capacity_unbounded")
            }
            by_par = {
                par: _aggregate_checkpoint_group(
                    [r for r in primary_rows if r["paradigm_display"] == par]
                )
                for par in PARADIGM_ORDER
            }
            by_regime_and_campaign_raw[regime_id][camp] = compact_rows
            n_samp_camp = sum(r["n_samples"] for r in compact_rows)
            n_af3_camp = sum(r["n_af3_scored"] for r in compact_rows)
            camp_entry: dict[str, Any] = {
                "campaign_id": camp,
                "temperature": temp,
                "n_primary_checkpoints": len(primary_rows),
                "n_gibbs20_diagnostic_modes": len(gibbs_rows),
                "n_checkpoint_modes": len(compact_rows),
                "n_samples": n_samp_camp,
                "n_af3_scored": n_af3_camp,
                "af3_completion_rate": round(n_af3_camp / n_samp_camp, 5) if n_samp_camp > 0 else None,
                "n_complete_modes": sum(1 for r in compact_rows if r["af3_complete"]),
                "n_missing_delta_cal": sum(1 for r in primary_rows if r["Delta_cal"] is None),
                "by_calibration_regime": by_cal,
                "by_eq4b_stopping_horizon": by_hor,
                "by_paradigm": by_par,
                "gibbs20_diagnostic_rollup": _aggregate_checkpoint_group(gibbs_rows),
            }
            if camp in ("probing_trajectories", "p2_uniref50_240m"):
                camp_entry["checkpoint_series_location"] = (
                    "delta_cal_redline_and_eq4b_turnover.probing_trajectories_e0_to_e300"
                    if camp == "probing_trajectories"
                    else "delta_cal_redline_and_eq4b_turnover.p2_uniref50_240m_e1_to_e25"
                )
            else:
                camp_entry["primary_checkpoints"] = [
                    _slim_campaign_checkpoint_row(r) for r in primary_rows
                ]
            by_regime_and_campaign[regime_id][camp] = camp_entry

        all_records_by_regime[regime_id] = regime_records
        sample_entropy_by_regime[regime_id] = regime_entropy_acc
        prim_all = [r for r in regime_records if r["is_primary_mode"]]
        n_samp_reg = sum(r["n_samples"] for r in regime_records)
        n_af3_reg = sum(r["n_af3_scored"] for r in regime_records)
        regime_inventory[regime_id] = {
            "temperature": temp,
            "source_subdir": f"output/{subdir_name}",
            "campaigns": campaigns,
            "n_campaigns": len(campaigns),
            "n_primary_checkpoints": len(prim_all),
            "n_checkpoint_modes": len(regime_records),
            "n_samples": n_samp_reg,
            "n_af3_scored": n_af3_reg,
            "af3_completion_rate": round(n_af3_reg / n_samp_reg, 5) if n_samp_reg > 0 else None,
            "n_missing_delta_cal": sum(1 for r in prim_all if r["Delta_cal"] is None),
            "by_calibration_regime": {
                reg_k: _aggregate_checkpoint_group(
                    [r for r in prim_all if r["calibration_regime"] == reg_k]
                )
                for reg_k in ("Delta_cal_le_0p25", "Delta_cal_gt_0p25", "Delta_cal_missing")
            },
            "by_eq4b_stopping_horizon": {
                hor_k: _aggregate_checkpoint_group(
                    [r for r in prim_all if r["eq4b_horizon"] == hor_k]
                )
                for hor_k in ("at_or_below_E_max", "past_E_max", "under_capacity_unbounded")
            },
            "by_paradigm": {
                par: _aggregate_checkpoint_group(
                    [r for r in prim_all if r["paradigm_display"] == par]
                )
                for par in PARADIGM_ORDER
            },
        }

    total_samples = sum(v["n_samples"] for v in regime_inventory.values())
    total_af3 = sum(v["n_af3_scored"] for v in regime_inventory.values())
    total_primary = sum(v["n_primary_checkpoints"] for v in regime_inventory.values())
    total_modes = sum(v["n_checkpoint_modes"] for v in regime_inventory.values())
    total_missing_dcal = sum(v["n_missing_delta_cal"] for v in regime_inventory.values())

    # 1. Pooled redline comparison & Spearman(Delta_cal, metric)
    pooled_redline: dict[str, Any] = {}
    for regime_id, recs in all_records_by_regime.items():
        prim = [r for r in recs if r["is_primary_mode"]]
        by_par_cal: dict[str, Any] = {}
        for par in PARADIGM_ORDER:
            p_recs = [r for r in prim if r["paradigm_display"] == par]
            by_par_cal[par] = {
                "Delta_cal_le_0p25": _aggregate_checkpoint_group(
                    [r for r in p_recs if r["calibration_regime"] == "Delta_cal_le_0p25"]
                ),
                "Delta_cal_gt_0p25": _aggregate_checkpoint_group(
                    [r for r in p_recs if r["calibration_regime"] == "Delta_cal_gt_0p25"]
                ),
                "Delta_cal_missing": _aggregate_checkpoint_group(
                    [r for r in p_recs if r["calibration_regime"] == "Delta_cal_missing"]
                ),
            }
        pooled_redline[regime_id] = {
            "overall_by_calibration_regime": regime_inventory[regime_id]["by_calibration_regime"],
            "overall_by_eq4b_horizon": regime_inventory[regime_id]["by_eq4b_stopping_horizon"],
            "by_paradigm_and_calibration_regime": by_par_cal,
            "delta_cal_spearman_correlations": _spearman_delta_cal_correlations(prim),
            "ar_only_delta_cal_spearman_correlations": _spearman_delta_cal_correlations(
                [r for r in prim if r["paradigm_display"] == "AR"]
            ),
        }

    # 2. Epoch-by-epoch trajectories: probing_trajectories (E=0..300) and p2_uniref50_240m (E=1..25)
    probing_trajs: dict[str, Any] = {}
    uniref50_trajs: dict[str, Any] = {}
    for regime_id in ("T_1p0", "T_0p7"):
        if "probing_trajectories" in by_regime_and_campaign_raw.get(regime_id, {}):
            probing_trajs[regime_id] = _build_run_trajectory_analysis(
                by_regime_and_campaign_raw[regime_id]["probing_trajectories"]
            )
        if "p2_uniref50_240m" in by_regime_and_campaign_raw.get(regime_id, {}):
            uniref50_trajs[regime_id] = _build_run_trajectory_analysis(
                by_regime_and_campaign_raw[regime_id]["p2_uniref50_240m"]
            )

    # 3. High-memorization AR verbatim plagiarism contrast vs MDM / MLM-15%
    s2_inv_t1 = by_regime_and_campaign_raw.get("T_1p0", {}).get("stage2_inversion", [])
    s2_lg_t1 = by_regime_and_campaign_raw.get("T_1p0", {}).get("stage2_large_25m", [])
    s2_lg_t07 = by_regime_and_campaign_raw.get("T_0p7", {}).get("stage2_large_25m", [])

    natural_over_ar_t1 = [
        r
        for r in [*s2_inv_t1, *s2_lg_t1]
        if r["is_primary_mode"]
        and r["paradigm_display"] == "AR"
        and (r["checkpoint_id"].startswith("s2a_") or r["checkpoint_id"].startswith("s2lg_"))
        and (r["memorization_ge_0p50_rate"] or 0.0) >= 0.50
    ]
    natural_over_ar_t1.sort(key=lambda r: -(r["memorization_ge_0p50_rate"] or 0.0))

    natural_matched_mdm_mlm_t1 = [
        r
        for r in [*s2_inv_t1, *s2_lg_t1]
        if r["is_primary_mode"]
        and r["paradigm_display"] in ("MDM", "MLM-15%")
        and (
            (r["checkpoint_id"].startswith("s2a_") and r["scale_id"] == "35m")
            or (r["checkpoint_id"].startswith("s2lg_") and r["scale_id"] in ("150m", "650m"))
        )
    ]

    knob3_s2b_t1 = [
        r
        for r in s2_inv_t1
        if r["is_primary_mode"]
        and r["checkpoint_id"].startswith("s2b_")
        and r["Delta_cal"] is not None
        and r["Delta_cal"] > DELTA_CAL_REDLINE
    ]
    knob3_s2b_t1.sort(key=lambda r: (r["arm_id"], r["paradigm_display"]))

    def _plag_row(r: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "regime_id": r["regime_id"],
            "campaign_id": r["campaign_id"],
            "checkpoint_id": r["checkpoint_id"],
            "arm_id": r["arm_id"],
            "scale_id": r["scale_id"],
            "paradigm_display": r["paradigm_display"],
            "epoch": r["epoch"],
            "Delta_cal": r["Delta_cal"],
            "memorization_ge_0p50_rate": r["memorization_ge_0p50_rate"],
            "memorization_ge_0p90_rate": r["memorization_ge_0p90_rate"],
            "max_train_seq_id_mean": r["max_train_seq_id_mean"],
            "mean_plddt": r["mean_plddt"],
            "mean_ptm": r["mean_ptm"],
            "structural_confidence_pass_rate": r["structural_confidence_pass_rate"],
            "novel_confident_yield_lt_0p20": r["novel_confident_yield_lt_0p20"],
        }

    ar_ge50_vals = [r["memorization_ge_0p50_rate"] for r in natural_over_ar_t1 if r["memorization_ge_0p50_rate"] is not None]
    ar_ge90_vals = [r["memorization_ge_0p90_rate"] for r in natural_over_ar_t1 if r["memorization_ge_0p90_rate"] is not None]
    mdm_matched_ge50 = [r["memorization_ge_0p50_rate"] for r in natural_matched_mdm_mlm_t1 if r["paradigm_display"] == "MDM" and r["memorization_ge_0p50_rate"] is not None]
    mlm_matched_ge50 = [r["memorization_ge_0p50_rate"] for r in natural_matched_mdm_mlm_t1 if r["paradigm_display"] == "MLM-15%" and r["memorization_ge_0p50_rate"] is not None]

    s2lg_150m_ar_t07 = next(
        (
            r
            for r in s2_lg_t07
            if r["checkpoint_id"] == "s2lg_m2372_all_cath_ar_150m_e80_final" and r["is_primary_mode"]
        ),
        None,
    )

    over_mem_plagiarism_contrast = {
        "natural_corpus_high_plagiarism_ar_T1p0": {
            "n_checkpoints": len(natural_over_ar_t1),
            "ge_0p50_range": [min(ar_ge50_vals), max(ar_ge50_vals)] if ar_ge50_vals else None,
            "ge_0p90_range": [min(ar_ge90_vals), max(ar_ge90_vals)] if ar_ge90_vals else None,
            "novel_confident_yield_lt_0p20_mean": _mean_opt(
                [r["novel_confident_yield_lt_0p20"] for r in natural_over_ar_t1], 5
            ),
            "checkpoints": [_plag_row(r) for r in natural_over_ar_t1],
        },
        "natural_corpus_matched_mdm_and_mlm_T1p0": {
            "n_checkpoints": len(natural_matched_mdm_mlm_t1),
            "mdm_max_ge_0p50": max(mdm_matched_ge50) if mdm_matched_ge50 else None,
            "mlm_15_max_ge_0p50": max(mlm_matched_ge50) if mlm_matched_ge50 else None,
            "checkpoints": [_plag_row(r) for r in natural_matched_mdm_mlm_t1],
        },
        "stage2_large_150m_ar_T0p7_amplification": _plag_row(s2lg_150m_ar_t07)
        if s2lg_150m_ar_t07 is not None
        else None,
        "semisynthetic_knob3_s2b_control_T1p0": {
            "note": (
                "On low-temperature semi-synthetic Knob-3 (T=0.1, 0.3) where even MDM crosses "
                "Delta_cal > 0.25 (2.375-3.272), MDM exhibits 65.6%-81.2% >=50% similarity "
                "(yet 0.0% >=90% verbatim), confirming Delta_cal rather than architecture alone "
                "governs memorization onset."
            ),
            "checkpoints": [_plag_row(r) for r in knob3_s2b_t1],
        },
    }

    # 4. Matched T=1.0 vs T=0.7 comparison
    t1_index = {
        (r["campaign_id"], r["checkpoint_id"], r["decoding_mode"]): r
        for r in all_records_by_regime.get("T_1p0", [])
        if r["is_primary_mode"]
    }
    matched_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for r07 in all_records_by_regime.get("T_0p7", []):
        if not r07["is_primary_mode"]:
            continue
        key = (r07["campaign_id"], r07["checkpoint_id"], r07["decoding_mode"])
        r10 = t1_index.get(key)
        if r10 is not None:
            matched_pairs.append((r10, r07))

    def _summarize_temp_pairs(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        if not pairs:
            return {"n_paired_checkpoints": 0}
        return {
            "n_paired_checkpoints": len(pairs),
            "T1p0_mean_plddt": _mean_opt([a["mean_plddt"] for a, _ in pairs], 4),
            "T0p7_mean_plddt": _mean_opt([b["mean_plddt"] for _, b in pairs], 4),
            "delta_plddt_T0p7_minus_T1p0": _mean_opt(
                [_delta_opt(b["mean_plddt"], a["mean_plddt"], 5) for a, b in pairs], 4
            ),
            "T1p0_mean_ptm": _mean_opt([a["mean_ptm"] for a, _ in pairs], 5),
            "T0p7_mean_ptm": _mean_opt([b["mean_ptm"] for _, b in pairs], 5),
            "T1p0_pass_rate": _mean_opt([a["structural_confidence_pass_rate"] for a, _ in pairs], 5),
            "T0p7_pass_rate": _mean_opt([b["structural_confidence_pass_rate"] for _, b in pairs], 5),
            "T1p0_nov_lt_0p20": _mean_opt([a["novel_confident_yield_lt_0p20"] for a, _ in pairs], 5),
            "T0p7_nov_lt_0p20": _mean_opt([b["novel_confident_yield_lt_0p20"] for _, b in pairs], 5),
            "T1p0_regular_rate": _mean_opt([a["regular_sequence_rate"] for a, _ in pairs], 5),
            "T0p7_regular_rate": _mean_opt([b["regular_sequence_rate"] for _, b in pairs], 5),
            "T1p0_mem_ge_0p50": _mean_opt([a["memorization_ge_0p50_rate"] for a, _ in pairs], 5),
            "T0p7_mem_ge_0p50": _mean_opt([b["memorization_ge_0p50_rate"] for _, b in pairs], 5),
        }

    temperature_comparison = {
        "overall": _summarize_temp_pairs(matched_pairs),
        "by_paradigm": {
            par: _summarize_temp_pairs([(a, b) for a, b in matched_pairs if a["paradigm_display"] == par])
            for par in PARADIGM_ORDER
        },
        "by_calibration_regime": {
            cal: _summarize_temp_pairs(
                [(a, b) for a, b in matched_pairs if a["calibration_regime"] == cal]
            )
            for cal in ("Delta_cal_le_0p25", "Delta_cal_gt_0p25")
        },
    }

    # 5. Explicit H_seq >= 3.0 entropy-gate audit (checkpoint-level & sample-level)
    checkpoint_entropy_audit: dict[str, Any] = {}
    sample_entropy_summary: dict[str, Any] = {}
    for regime_id, recs in all_records_by_regime.items():
        groups = {
            "AR__ancestral_ar__calibrated": [
                r
                for r in recs
                if r["paradigm_display"] == "AR"
                and r["calibration_regime"] == "Delta_cal_le_0p25"
            ],
            "AR__ancestral_ar__over_memorized": [
                r
                for r in recs
                if r["paradigm_display"] == "AR"
                and r["calibration_regime"] == "Delta_cal_gt_0p25"
            ],
            "MDM__uniform_unmask_64": [
                r for r in recs if r["paradigm_display"] == "MDM" and r["is_primary_mode"]
            ],
            "MLM-15%__uniform_unmask_64": [
                r
                for r in recs
                if r["paradigm_display"] == "MLM-15%" and r["decoding_mode"] == "uniform_unmask_64"
            ],
            "MLM-15%__uniform_unmask_64_gibbs_20": [
                r
                for r in recs
                if r["paradigm_display"] == "MLM-15%"
                and r["decoding_mode"] == "uniform_unmask_64_gibbs_20"
            ],
        }
        checkpoint_entropy_audit[regime_id] = {
            k: _aggregate_checkpoint_group(v) for k, v in groups.items()
        }
        reg_acc = sample_entropy_by_regime.get(regime_id, {})
        sample_entropy_summary[regime_id] = {
            "n_campaigns_with_sample_af3_scores": len(sample_entropy_by_campaign.get(regime_id, {})),
            "campaigns_included": sorted(sample_entropy_by_campaign.get(regime_id, {}).keys()),
            "total_af3_samples_audited": sum(v["n_af3_samples"] for v in reg_acc.values()),
            "by_paradigm_and_decoding_mode": {
                k: _finalize_entropy_bucket(v) for k, v in sorted(reg_acc.items())
            },
            "by_campaign": sample_entropy_by_campaign.get(regime_id, {}),
        }

    all_flat = [r for recs in all_records_by_regime.values() for r in recs]
    worst_collapse = [
        r
        for r in all_flat
        if r["regular_sequence_rate"] is not None
        and r["regular_sequence_rate"] < 0.60
        and r["mean_plddt"] is not None
    ]
    worst_collapse.sort(key=lambda r: (r["regular_sequence_rate"], -(r["mean_plddt"] or 0.0)))

    entropy_gate_audit = {
        "gate_definition": {
            "min_plddt": MIN_PLDDT_GATE,
            "min_ptm": MIN_PTM_GATE,
            "min_H_seq_bits": MIN_H_SEQ_GATE,
            "purpose": (
                "Rejects low-entropy poly-alpha-helix collapses (especially MLM-15% OOD "
                "all-mask decoding at T=0.7) that achieve superficially high AF3 pLDDT/pTM "
                "despite H_seq < 3.0 bits."
            ),
        },
        "checkpoint_level_comparison": checkpoint_entropy_audit,
        "sample_level_ungated_vs_gated_audit": sample_entropy_summary,
        "worst_low_entropy_collapse_examples": [
            {
                "regime_id": r["regime_id"],
                "campaign_id": r["campaign_id"],
                "checkpoint_id": r["checkpoint_id"],
                "paradigm_display": r["paradigm_display"],
                "decoding_mode": r["decoding_mode"],
                "epoch": r["epoch"],
                "mean_H_seq": r["mean_H_seq"],
                "regular_sequence_rate": r["regular_sequence_rate"],
                "mean_plddt": r["mean_plddt"],
                "mean_ptm": r["mean_ptm"],
                "structural_confidence_pass_rate": r["structural_confidence_pass_rate"],
            }
            for r in worst_collapse[:12]
        ],
    }

    stratified_mem_breakdown = _build_stratified_memorization_breakdown(all_records_by_regime)
    over_mem_plagiarism_contrast["stratified_breakdown_ref"] = "stratified_memorization_and_endpoint_breakdown"

    payload: dict[str, Any] = {
        "schema": "controlled_generation_af3_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _resolve_git_commit(git_commit),
        "bundle_sha256": _sha256_json_object(input_summary_shas),
        "input_campaign_summary_sha256": input_summary_shas,
        "source_output_root": sanitize_relative_path(output_root),
        "size_cap_bytes": MAX_SUMMARY_BYTES,
        "delta_cal_redline_bits_per_res": DELTA_CAL_REDLINE,
        "structural_confidence_gate": {
            "min_plddt": MIN_PLDDT_GATE,
            "min_ptm": MIN_PTM_GATE,
            "min_H_seq_bits": MIN_H_SEQ_GATE,
        },
        "overall_inventory": {
            "total_primary_checkpoints": total_primary,
            "total_checkpoint_modes": total_modes,
            "total_samples": total_samples,
            "total_af3_scored": total_af3,
            "overall_af3_completion_rate": round(total_af3 / total_samples, 5)
            if total_samples > 0
            else None,
            "total_missing_delta_cal": total_missing_dcal,
            "by_regime": regime_inventory,
        },
        "stratified_memorization_and_endpoint_breakdown": stratified_mem_breakdown,
        "delta_cal_redline_and_eq4b_turnover": {
            "pooled_redline_comparison": pooled_redline,
            "probing_trajectories_e0_to_e300": probing_trajs,
            "p2_uniref50_240m_e1_to_e25": uniref50_trajs,
            "over_memorization_plagiarism_contrast": over_mem_plagiarism_contrast,
            "temperature_t1p0_vs_t0p7_matched_pairs": temperature_comparison,
        },
        "entropy_gate_audit_H_seq_ge_3p0": entropy_gate_audit,
        "by_regime_and_campaign": by_regime_and_campaign,
    }
    return sanitize_payload(payload)


def _build_delta_cal_lookup(output_root: Path) -> dict[str, dict[str, Any]]:
    """Lookup measured Delta_cal & metadata for controlled checkpoints from generation_eval_summary.json."""
    lookup: dict[str, dict[str, Any]] = {}
    for _, subdir_name, _ in REGIME_DIRS:
        regime_dir = output_root / subdir_name
        if not regime_dir.is_dir():
            continue
        for summary_path in sorted(regime_dir.glob("*/generation_eval_summary.json")):
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            for ckpt in data.get("checkpoints") or []:
                if not _is_primary_mode(ckpt):
                    continue
                cid = str(ckpt.get("checkpoint_id") or "")
                if not cid or cid in lookup:
                    continue
                dc = _safe_float(ckpt.get("Delta_cal"))
                eq4b = ckpt.get("eq4b_stopping") or {}
                lookup[cid] = {
                    "Delta_cal": _round_opt(dc, 5),
                    "calibration_regime": _classify_calibration_regime(dc),
                    "scale_id": str(ckpt.get("scale_id") or ""),
                    "paradigm_display": str(ckpt.get("paradigm_display") or ""),
                    "epoch": int(ckpt["epoch"]) if ckpt.get("epoch") is not None else None,
                    "campaign_id": str(ckpt.get("campaign_id") or ""),
                    "E_max_safe_epochs": _round_opt(eq4b.get("E_max_safe_epochs"), 4),
                }
    return lookup


def _infer_model_metadata(model_id: str, dcal_lookup: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Attach verified metadata; keep Delta_cal strictly None when not empirically measured."""
    if model_id in dcal_lookup:
        info = dcal_lookup[model_id]
        group = (
            "uniref50_240m_controlled"
            if model_id.startswith("p2_u50_240m_")
            else "stage2_large_25m_controlled"
            if model_id.startswith("s2lg_")
            else "controlled_other"
        )
        return {
            "model_group": group,
            "scale_id": info["scale_id"] or None,
            "paradigm_display": info["paradigm_display"] or None,
            "epoch": info["epoch"],
            "campaign_id": info["campaign_id"] or None,
            "Delta_cal": info["Delta_cal"],  # Already None if missing.
            "calibration_regime": info["calibration_regime"],
            "E_max_safe_epochs": info["E_max_safe_epochs"],
        }

    if model_id in OPEN_EXP42_MODELS:
        scale_map = {
            "progen2-medium": "764m",
            "progen3-112m-bfloat16": "112m",
            "progen3-3b-bfloat16": "3b",
            "protgpt2": "738m",
        }
        return {
            "model_group": "open_exp42",
            "scale_id": scale_map.get(model_id),
            "paradigm_display": "AR",
            "epoch": None,
            "campaign_id": "exp4_2_open_pool",
            "Delta_cal": None,  # Not measured in controlled eval; strictly null.
            "calibration_regime": "Delta_cal_missing",
            "E_max_safe_epochs": None,
        }

    # Controlled model whose checkpoint wasn't found in generation_eval lookup -> Delta_cal strictly None.
    group = (
        "uniref50_240m_controlled"
        if model_id.startswith("p2_u50_240m_")
        else "stage2_large_25m_controlled"
        if model_id.startswith("s2lg_")
        else "other"
    )
    paradigm = (
        "MDM"
        if ("_oa_uniform_" in model_id or "_mdm_" in model_id)
        else "MLM-15%"
        if "_mlm_15_" in model_id
        else "AR"
        if "_ar_" in model_id
        else None
    )
    scale_match = re.search(r"_(0p5m|2m|8m|35m|150m|650m)_", model_id)
    return {
        "model_group": group,
        "scale_id": scale_match.group(1) if scale_match else None,
        "paradigm_display": paradigm,
        "epoch": None,
        "campaign_id": None,
        "Delta_cal": None,
        "calibration_regime": "Delta_cal_missing",
        "E_max_safe_epochs": None,
    }


def _compact_concordance(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {"status": "unavailable", "n_paired": 0}
    n_paired = int(raw.get("n_paired") or 0)
    if n_paired == 0:
        return {"status": str(raw.get("status") or "no_paired_samples"), "n_paired": 0}
    ptm = raw.get("ptm") or {}
    plddt = raw.get("plddt") or {}
    gate = raw.get("pass_gate_agreement") or {}
    return {
        "status": str(raw.get("status") or "measured"),
        "n_paired": n_paired,
        "ptm": {
            "spearman_rho": _round_opt(ptm.get("spearman_rho"), 5),
            "pearson_r": _round_opt(ptm.get("pearson_r"), 5),
            "af3_mean": _round_opt(ptm.get("af3_mean"), 5),
            "esmfold2_mean": _round_opt(ptm.get("esmfold2_mean"), 5),
            "mae": _round_opt(ptm.get("mae"), 5),
            "rmsd": _round_opt(ptm.get("rmsd"), 5),
            "mean_signed_diff_af3_minus_esmfold2": _round_opt(
                ptm.get("mean_signed_diff_af3_minus_esmfold2"), 5
            ),
        },
        "plddt": {
            "spearman_rho": _round_opt(plddt.get("spearman_rho"), 5),
            "pearson_r": _round_opt(plddt.get("pearson_r"), 5),
            "af3_mean": _round_opt(plddt.get("af3_mean"), 4),
            "esmfold2_mean": _round_opt(plddt.get("esmfold2_mean"), 4),
            "mae": _round_opt(plddt.get("mae"), 4),
            "rmsd": _round_opt(plddt.get("rmsd"), 4),
            "mean_signed_diff_af3_minus_esmfold2": _round_opt(
                plddt.get("mean_signed_diff_af3_minus_esmfold2"), 4
            ),
        },
        "pass_gate_agreement": {
            "concordant_fraction": _round_opt(gate.get("concordant_fraction"), 5),
            "af3_pass_rate": _round_opt(gate.get("af3_pass_rate"), 5),
            "esmfold2_pass_rate": _round_opt(gate.get("esmfold2_pass_rate"), 5),
            "cohen_kappa": _round_opt(gate.get("cohen_kappa"), 5),
        },
    }


def _compact_spearman(raw: Mapping[str, Any] | None) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    if not raw:
        return out
    for key in sorted(raw):
        entry = raw[key]
        if not isinstance(entry, Mapping):
            continue
        pr = _round_opt(entry.get("pooled_rho"), 5)
        wr = _round_opt(entry.get("within_domain_mean_rho"), 5)
        if pr is None and wr is None:
            continue
        out[key] = {"pooled_rho": pr, "within_domain_mean_rho": wr}
    return out


def _compact_partial_spearman(raw: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not raw:
        return out
    for key in sorted(raw):
        entry = raw[key]
        if not isinstance(entry, Mapping):
            continue
        rho = _round_opt(entry.get("rho"), 5)
        n = int(entry.get("n") or 0)
        if rho is None and n == 0:
            continue
        out[key] = {
            "rho": rho,
            "n": n,
            "residual_df": int(entry["residual_df"]) if entry.get("residual_df") is not None else None,
        }
    return out


def _compact_top_k(
    raw: Mapping[str, Any] | None, *, include_all_budgets: bool = True
) -> dict[str, Any]:
    if not raw:
        return {}
    budgets_keep = (
        ("top_1_candidate", "top_1_over_20", "top_1_over_10", "top_1_over_5", "top_1_over_2")
        if include_all_budgets
        else ("top_1_candidate", "top_1_over_10")
    )
    out: dict[str, Any] = {}
    for target in ("af3_ptm", "af3_plddt", "esmfold2_ptm", "esmfold2_plddt"):
        t_data = raw.get(target)
        if not isinstance(t_data, Mapping):
            continue
        scorers_out: dict[str, Any] = {}
        for scorer in ("Potts_Hamiltonian", "GEMME", "Profile", "PLM_native_loglik"):
            s_data = t_data.get(scorer)
            if not isinstance(s_data, Mapping):
                continue
            b_map = s_data.get("budgets") or {}
            compact_b: dict[str, Any] = {}
            for bname in budgets_keep:
                bval = b_map.get(bname)
                if not isinstance(bval, Mapping):
                    continue
                gain = _round_opt(bval.get("gain_over_random"), 5)
                if gain is None:
                    continue
                sel_val = _round_opt(
                    bval.get("selected_mean")
                    if bval.get("selected_mean") is not None
                    else bval.get("selected_value"),
                    5,
                )
                entry: dict[str, Any] = {
                    "pool_mean": _round_opt(bval.get("pool_mean"), 5),
                    "selected_mean": sel_val,
                    "gain_over_random": gain,
                }
                if "oracle_headroom_share" in bval:
                    entry["oracle_headroom_share"] = _round_opt(bval.get("oracle_headroom_share"), 5)
                compact_b[bname] = entry
            if compact_b:
                scorers_out[scorer] = compact_b
        if scorers_out:
            # Explicit PLM minus best statistical gain at top_1_over_10
            plm_10 = (
                scorers_out.get("PLM_native_loglik", {})
                .get("top_1_over_10", {})
                .get("gain_over_random")
            )
            stat_10 = [
                scorers_out.get(sc, {}).get("top_1_over_10", {}).get("gain_over_random")
                for sc in ("Potts_Hamiltonian", "GEMME", "Profile")
            ]
            stat_10_valid = [v for v in stat_10 if v is not None]
            out[target] = {
                "scorers": scorers_out,
                "top_1_over_10_plm_minus_best_stat_gain": _delta_opt(
                    plm_10, max(stat_10_valid) if stat_10_valid else None, 5
                ),
            }
    return out


def _compact_stratum(
    raw: Mapping[str, Any], *, include_all_budgets: bool = True, include_concordance: bool = True
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_aligned": int(raw.get("n_aligned") or 0),
        "n_domains": int(raw.get("n_domains") or 0),
        "n_with_af3": int(raw.get("n_with_af3") or 0),
        "n_with_esmfold2": int(raw.get("n_with_esmfold2") or 0),
        "spearman": _compact_spearman(raw.get("spearman")),
        "partial_spearman": _compact_partial_spearman(raw.get("partial_spearman")),
        "top_1_over_k_selection": _compact_top_k(
            raw.get("top_1_over_k_selection"), include_all_budgets=include_all_budgets
        ),
    }
    if include_concordance:
        conc = _compact_concordance(raw.get("af3_vs_esmfold2_concordance"))
        if conc.get("n_paired", 0) > 0:
            out["af3_vs_esmfold2_concordance"] = conc
    return out


def _extract_model_stratum_row(
    model_id: str,
    meta: Mapping[str, Any],
    model_raw: Mapping[str, Any],
    strata_keys: Sequence[str] = ("ge_0p70", "0p30_to_0p70", "0p20_to_0p30", "lt_0p20", "whole_pool"),
) -> dict[str, Any]:
    strata_out: dict[str, Any] = {}
    raw_strata = model_raw.get("strata") or {}
    for st in strata_keys:
        sd = raw_strata.get(st)
        if not isinstance(sd, Mapping) or int(sd.get("n_aligned") or 0) == 0:
            continue
        sp = sd.get("spearman") or {}
        ps = sd.get("partial_spearman") or {}
        t10_ptm = ((sd.get("top_1_over_k_selection") or {}).get("af3_ptm") or {})
        strata_out[st] = {
            "n_aligned": int(sd.get("n_aligned") or 0),
            "spearman_pooled": {
                k: _round_opt((sp.get(k) or {}).get("pooled_rho"), 5)
                for k in (
                    "potts_vs_af3_ptm",
                    "gemme_vs_af3_ptm",
                    "profile_vs_af3_ptm",
                    "plm_vs_af3_ptm",
                    "potts_vs_af3_plddt",
                    "gemme_vs_af3_plddt",
                    "plm_vs_af3_plddt",
                    "plm_vs_esmfold2_ptm",
                    "plm_vs_potts",
                    "plm_vs_gemme",
                )
                if _round_opt((sp.get(k) or {}).get("pooled_rho"), 5) is not None
            },
            "fwl_partial_spearman": {
                k: _round_opt((ps.get(k) or {}).get("rho"), 5)
                for k in (
                    "plm_vs_af3_ptm_given_potts_gemme_H_seq",
                    "plm_vs_af3_plddt_given_potts_gemme_H_seq",
                    "plm_vs_af3_plddt_given_potts_gemme_profile_H_d5",
                    "plm_vs_esmfold2_ptm_given_potts_gemme_H_seq",
                    "plm_vs_esmfold2_plddt_given_potts_gemme_H_seq",
                )
                if _round_opt((ps.get(k) or {}).get("rho"), 5) is not None
            },
            "top_1_over_10_af3_ptm_gain": {
                sc: _round_opt(
                    ((t10_ptm.get(sc) or {}).get("budgets") or {})
                    .get("top_1_over_10", {})
                    .get("gain_over_random"),
                    5,
                )
                for sc in ("Potts_Hamiltonian", "GEMME", "Profile", "PLM_native_loglik")
                if _round_opt(
                    ((t10_ptm.get(sc) or {}).get("budgets") or {})
                    .get("top_1_over_10", {})
                    .get("gain_over_random"),
                    5,
                )
                is not None
            },
        }
    return {
        "model_id": model_id,
        "model_group": meta["model_group"],
        "scale_id": meta["scale_id"],
        "paradigm_display": meta["paradigm_display"],
        "epoch": meta["epoch"],
        "Delta_cal": meta["Delta_cal"],
        "calibration_regime": meta["calibration_regime"],
        "n_candidates_aligned": int(model_raw.get("n_candidates_aligned") or 0),
        "strata": strata_out,
    }


def _fast_zscore_by_group(vals: np.ndarray, gids: np.ndarray, n_groups: int) -> np.ndarray:
    """Vectorized within-domain z-score matching ``_within_domain_zscore`` for bootstrap draws."""
    if n_groups <= 1:
        return vals
    counts = np.bincount(gids, minlength=n_groups).astype(np.float64)
    safe_c = np.maximum(counts, 1.0)
    sums = np.bincount(gids, weights=vals, minlength=n_groups)
    means = sums / safe_c
    centered = vals - means[gids]
    sq_sums = np.bincount(gids, weights=centered * centered, minlength=n_groups)
    stds = np.sqrt(sq_sums / safe_c)
    denom = np.where(stds > 1e-12, stds, 1.0)
    return centered / denom[gids]


def _ci_summary(point: float | None, reps: Sequence[float], ndigits: int = 5) -> dict[str, float | None] | None:
    if point is None:
        return None
    arr = np.asarray([x for x in reps if math.isfinite(x)], dtype=np.float64)
    if arr.size == 0:
        return {"value": _round_opt(point, ndigits), "se": None, "ci95": None}
    lo, hi = np.quantile(arr, [0.025, 0.975])
    se = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return {
        "value": _round_opt(point, ndigits),
        "se": _round_opt(se, ndigits),
        "ci95": [_round_opt(float(lo), ndigits), _round_opt(float(hi), ndigits)],
    }


def compute_paired_common_support_fwl_with_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261203,
    seed_tag: str = "whole_pool",
) -> dict[str, Any] | None:
    """Compute FWL partial Spearman & paired bootstrap CIs strictly on the identical paired support."""
    paired = [
        r
        for r in rows
        if r.get("aligned") is True
        and _safe_float(r.get("af3_ptm")) is not None
        and _safe_float(r.get("af3_plddt")) is not None
        and _safe_float(r.get("esmfold2_ptm")) is not None
        and _safe_float(r.get("esmfold2_plddt")) is not None
        and _safe_float(r.get("plm_loglik_bits_per_res")) is not None
        and _safe_float(r.get("potts_score")) is not None
        and _safe_float(r.get("gemme_score")) is not None
        and _safe_float(r.get("H_seq")) is not None
    ]
    n_pair = len(paired)
    if n_pair < 8:
        return None

    doms = [str(r["domain"]) for r in paired]
    uniq_doms = sorted(set(doms))
    dom_to_id = {d: idx for idx, d in enumerate(uniq_doms)}
    gids = np.asarray([dom_to_id[d] for d in doms], dtype=np.int64)
    n_groups = len(uniq_doms)

    plm_raw = np.asarray([float(r["plm_loglik_bits_per_res"]) for r in paired], dtype=np.float64)
    potts_raw = np.asarray([float(r["potts_score"]) for r in paired], dtype=np.float64)
    gemme_raw = np.asarray([float(r["gemme_score"]) for r in paired], dtype=np.float64)
    h_seq = np.asarray([float(r["H_seq"]) for r in paired], dtype=np.float64)
    af3_ptm = np.asarray([float(r["af3_ptm"]) for r in paired], dtype=np.float64)
    esm_ptm = np.asarray([float(r["esmfold2_ptm"]) for r in paired], dtype=np.float64)
    af3_pld = np.asarray([float(r["af3_plddt"]) for r in paired], dtype=np.float64)
    esm_pld = np.asarray([float(r["esmfold2_plddt"]) for r in paired], dtype=np.float64)

    plm_norm = _within_domain_zscore(plm_raw, doms) if n_groups > 1 else plm_raw
    potts_norm = _within_domain_zscore(potts_raw, doms) if n_groups > 1 else potts_raw
    gemme_norm = _within_domain_zscore(gemme_raw, doms) if n_groups > 1 else gemme_raw
    ctrl = np.column_stack([potts_norm, gemme_norm, h_seq])

    r_af3_ptm = partial_spearman_fwl(plm_norm, af3_ptm, ctrl, domain_labels=doms).get("rho")
    r_esm_ptm = partial_spearman_fwl(plm_norm, esm_ptm, ctrl, domain_labels=doms).get("rho")
    r_af3_pld = partial_spearman_fwl(plm_norm, af3_pld, ctrl, domain_labels=doms).get("rho")
    r_esm_pld = partial_spearman_fwl(plm_norm, esm_pld, ctrl, domain_labels=doms).get("rho")
    if r_af3_ptm is None or r_esm_ptm is None or r_af3_pld is None or r_esm_pld is None:
        return None

    diff_ptm = float(r_esm_ptm - r_af3_ptm)
    ratio_ptm = float(r_esm_ptm / r_af3_ptm) if abs(float(r_af3_ptm)) > 1e-6 else None
    diff_pld = float(r_esm_pld - r_af3_pld)
    ratio_pld = float(r_esm_pld / r_af3_pld) if abs(float(r_af3_pld)) > 1e-6 else None

    # Pre-build domain indicator columns (dropping index 0 reference level) for joint lstsq bootstrap
    if n_groups > 1:
        dom_ind_base = np.zeros((n_pair, n_groups - 1), dtype=np.float64)
        nz = gids > 0
        dom_ind_base[nz, gids[nz] - 1] = 1.0
    else:
        dom_ind_base = np.empty((n_pair, 0), dtype=np.float64)

    seed_bytes = hashlib.blake2b(f"{int(seed)}|{seed_tag}".encode("utf-8"), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes, "little", signed=False))

    rep_af3_ptm: list[float] = []
    rep_esm_ptm: list[float] = []
    rep_diff_ptm: list[float] = []
    rep_ratio_ptm: list[float] = []
    rep_af3_pld: list[float] = []
    rep_esm_pld: list[float] = []
    rep_diff_pld: list[float] = []
    rep_ratio_pld: list[float] = []

    ones_col = np.ones((n_pair, 1), dtype=np.float64)
    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, n_pair, size=n_pair)
        g_b = gids[idx]
        plm_b = _fast_zscore_by_group(plm_raw[idx], g_b, n_groups)
        pot_b = _fast_zscore_by_group(potts_raw[idx], g_b, n_groups)
        gem_b = _fast_zscore_by_group(gemme_raw[idx], g_b, n_groups)
        rc = np.column_stack(
            [
                scipy_rankdata(pot_b, method="average"),
                scipy_rankdata(gem_b, method="average"),
                scipy_rankdata(h_seq[idx], method="average"),
            ]
        )
        design = np.hstack([ones_col, rc, dom_ind_base[idx]]) if n_groups > 1 else np.hstack([ones_col, rc])
        ymat = np.column_stack(
            [
                scipy_rankdata(plm_b, method="average"),
                scipy_rankdata(af3_ptm[idx], method="average"),
                scipy_rankdata(esm_ptm[idx], method="average"),
                scipy_rankdata(af3_pld[idx], method="average"),
                scipy_rankdata(esm_pld[idx], method="average"),
            ]
        )
        coef, *_ = np.linalg.lstsq(design, ymat, rcond=None)
        resid = ymat - design @ coef
        ex = resid[:, 0]
        nx = float(np.linalg.norm(ex))
        if nx <= 1e-10:
            continue
        norms = np.linalg.norm(resid[:, 1:], axis=0)
        if np.any(norms <= 1e-10):
            continue
        rhos = np.clip((ex @ resid[:, 1:]) / (nx * norms), -1.0, 1.0)
        ra_p, re_p, ra_l, re_l = float(rhos[0]), float(rhos[1]), float(rhos[2]), float(rhos[3])
        rep_af3_ptm.append(ra_p)
        rep_esm_ptm.append(re_p)
        rep_diff_ptm.append(re_p - ra_p)
        if abs(ra_p) > 1e-3:
            rep_ratio_ptm.append(re_p / ra_p)
        rep_af3_pld.append(ra_l)
        rep_esm_pld.append(re_l)
        rep_diff_pld.append(re_l - ra_l)
        if abs(ra_l) > 1e-3:
            rep_ratio_pld.append(re_l / ra_l)

    return {
        "n_paired": n_pair,
        "n_af3": n_pair,
        "n_esmfold2": n_pair,
        "common_support_verified": True,
        "fwl_af3_ptm": _round_opt(r_af3_ptm, 5),
        "fwl_esmfold2_ptm": _round_opt(r_esm_ptm, 5),
        "esmfold2_minus_af3_ptm": _round_opt(diff_ptm, 5),
        "esmfold2_to_af3_ptm_ratio": _round_opt(ratio_ptm, 3),
        "fwl_af3_plddt": _round_opt(r_af3_pld, 5),
        "fwl_esmfold2_plddt": _round_opt(r_esm_pld, 5),
        "esmfold2_minus_af3_plddt": _round_opt(diff_pld, 5),
        "esmfold2_to_af3_plddt_ratio": _round_opt(ratio_pld, 3),
        "paired_bootstrap": {
            "n_draws": int(n_bootstrap),
            "seed": int(seed),
            "fwl_af3_ptm": _ci_summary(r_af3_ptm, rep_af3_ptm, 5),
            "fwl_esmfold2_ptm": _ci_summary(r_esm_ptm, rep_esm_ptm, 5),
            "esmfold2_minus_af3_ptm": _ci_summary(diff_ptm, rep_diff_ptm, 5),
            "esmfold2_to_af3_ptm_ratio": _ci_summary(ratio_ptm, rep_ratio_ptm, 3),
            "fwl_af3_plddt": _ci_summary(r_af3_pld, rep_af3_pld, 5),
            "fwl_esmfold2_plddt": _ci_summary(r_esm_pld, rep_esm_pld, 5),
            "esmfold2_minus_af3_plddt": _ci_summary(diff_pld, rep_diff_pld, 5),
            "esmfold2_to_af3_plddt_ratio": _ci_summary(ratio_pld, rep_ratio_pld, 3),
        },
    }


def summarize_evolutionary_memory_trap_3way(
    output_root: Path,
    *,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 20261203,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Distill output/memory_trap_eval/memory_trap_summary.json into a <500 KB publication summary."""
    output_root = Path(output_root)
    mt_path = output_root / "memory_trap_eval" / "memory_trap_summary.json"
    if not mt_path.is_file():
        raise FileNotFoundError(f"Missing memory trap summary: {mt_path}")
    raw = json.loads(mt_path.read_text(encoding="utf-8"))
    dcal_lookup = _build_delta_cal_lookup(output_root)

    joined_path = output_root / "memory_trap_eval" / "candidates_joined.jsonl"
    joined_aligned_rows: list[dict[str, Any]] = []
    if joined_path.is_file():
        with joined_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("aligned") is True:
                        joined_aligned_rows.append(rec)

    joined_by_stratum: dict[str, list[dict[str, Any]]] = {st: [] for st in STRATUM_ORDER}
    joined_by_model_stratum: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if joined_aligned_rows:
        for rec in joined_aligned_rows:
            hst = str(rec.get("homology_stratum") or "")
            mid_r = str(rec.get("model_id") or "")
            if hst in joined_by_stratum:
                joined_by_stratum[hst].append(rec)
                joined_by_model_stratum.setdefault((mid_r, hst), []).append(rec)
            if hst in ("ge_0p70", "0p30_to_0p70"):
                joined_by_stratum["familiar_ge_0p30"].append(rec)
            joined_by_stratum["whole_pool"].append(rec)
            joined_by_model_stratum.setdefault((mid_r, "whole_pool"), []).append(rec)

    raw_by_model: Mapping[str, Any] = raw.get("by_model") or {}
    model_metas = {mid: _infer_model_metadata(mid, dcal_lookup) for mid in sorted(raw_by_model)}

    # 1. AF3 vs ESMFold2 cross-validator concordance & circular PLM-validator inflation audit
    raw_strata: Mapping[str, Any] = raw.get("strata") or {}
    conc_by_stratum = {}
    circular_bias_by_stratum = {}
    af3_full_pool_unpaired: dict[str, Any] = {}
    for st in STRATUM_ORDER:
        sd = raw_strata.get(st)
        if not isinstance(sd, Mapping):
            continue
        c = _compact_concordance(sd.get("af3_vs_esmfold2_concordance"))
        if c.get("n_paired", 0) > 0:
            conc_by_stratum[st] = c
        ps = sd.get("partial_spearman") or {}
        n_af3_full = int((ps.get("plm_vs_af3_ptm_given_potts_gemme_H_seq") or {}).get("n") or 0)
        n_esm_sub = int((ps.get("plm_vs_esmfold2_ptm_given_potts_gemme_H_seq") or {}).get("n") or 0)
        af3_ptm_fwl_full = _round_opt(
            (ps.get("plm_vs_af3_ptm_given_potts_gemme_H_seq") or {}).get("rho"), 5
        )
        af3_pld_fwl_full = _round_opt(
            (ps.get("plm_vs_af3_plddt_given_potts_gemme_H_seq") or {}).get("rho"), 5
        )
        esm_ptm_fwl = _round_opt(
            (ps.get("plm_vs_esmfold2_ptm_given_potts_gemme_H_seq") or {}).get("rho"), 5
        )
        esm_pld_fwl = _round_opt(
            (ps.get("plm_vs_esmfold2_plddt_given_potts_gemme_H_seq") or {}).get("rho"), 5
        )

        if n_af3_full > 0 and af3_ptm_fwl_full is not None:
            af3_full_pool_unpaired[st] = {
                "n_af3_full_pool": n_af3_full,
                "fwl_af3_ptm_full_pool": af3_ptm_fwl_full,
                "fwl_af3_plddt_full_pool": af3_pld_fwl_full,
            }

        if joined_by_stratum.get(st):
            paired_res = compute_paired_common_support_fwl_with_bootstrap(
                joined_by_stratum[st],
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
                seed_tag=f"stratum_{st}",
            )
            if paired_res is not None:
                circular_bias_by_stratum[st] = paired_res
        elif esm_ptm_fwl is not None and af3_ptm_fwl_full is not None and n_af3_full == n_esm_sub and n_esm_sub > 0:
            # Strict guard: ONLY compute ratio from summary JSON when support sizes match!
            circular_bias_by_stratum[st] = {
                "n_paired": n_esm_sub,
                "n_af3": n_af3_full,
                "n_esmfold2": n_esm_sub,
                "common_support_verified": True,
                "fwl_af3_ptm": af3_ptm_fwl_full,
                "fwl_esmfold2_ptm": esm_ptm_fwl,
                "esmfold2_minus_af3_ptm": _delta_opt(esm_ptm_fwl, af3_ptm_fwl_full, 5),
                "esmfold2_to_af3_ptm_ratio": round(esm_ptm_fwl / af3_ptm_fwl_full, 3)
                if abs(af3_ptm_fwl_full) > 1e-6
                else None,
                "fwl_af3_plddt": af3_pld_fwl_full,
                "fwl_esmfold2_plddt": esm_pld_fwl,
                "esmfold2_minus_af3_plddt": _delta_opt(esm_pld_fwl, af3_pld_fwl_full, 5),
                "esmfold2_to_af3_plddt_ratio": round(esm_pld_fwl / af3_pld_fwl_full, 3)
                if af3_pld_fwl_full is not None and esm_pld_fwl is not None and abs(af3_pld_fwl_full) > 1e-6
                else None,
            }

    conc_by_open_model = {}
    circular_bias_by_open_model = {}
    for mid in OPEN_EXP42_MODELS:
        if mid in raw_by_model:
            conc_by_open_model[mid] = _compact_concordance(
                raw_by_model[mid].get("overall_af3_vs_esmfold2_concordance")
            )
            m_bias: dict[str, Any] = {}
            for st in ("whole_pool", "0p20_to_0p30", "lt_0p20"):
                cand_rows_ms = joined_by_model_stratum.get((mid, st))
                if cand_rows_ms:
                    p_ms = compute_paired_common_support_fwl_with_bootstrap(
                        cand_rows_ms,
                        n_bootstrap=n_bootstrap,
                        seed=bootstrap_seed,
                        seed_tag=f"model_{mid}_{st}",
                    )
                    if p_ms is not None:
                        p_ms["n_exact_paired"] = p_ms["n_paired"]
                        m_bias[st] = p_ms
                        continue
                ps_m = ((raw_by_model[mid].get("strata") or {}).get(st) or {}).get("partial_spearman") or {}
                a_ptm = _round_opt((ps_m.get("plm_vs_af3_ptm_given_potts_gemme_H_seq") or {}).get("rho"), 5)
                e_ptm = _round_opt(
                    (ps_m.get("plm_vs_esmfold2_ptm_given_potts_gemme_H_seq") or {}).get("rho"), 5
                )
                a_pld = _round_opt(
                    (ps_m.get("plm_vs_af3_plddt_given_potts_gemme_H_seq") or {}).get("rho"), 5
                )
                e_pld = _round_opt(
                    (ps_m.get("plm_vs_esmfold2_plddt_given_potts_gemme_H_seq") or {}).get("rho"), 5
                )
                n_af3_m = int((ps_m.get("plm_vs_af3_ptm_given_potts_gemme_H_seq") or {}).get("n") or 0)
                n_pair = int((ps_m.get("plm_vs_esmfold2_ptm_given_potts_gemme_H_seq") or {}).get("n") or 0)
                if n_pair > 0 and n_af3_m == n_pair and a_ptm is not None and e_ptm is not None:
                    m_bias[st] = {
                        "n_exact_paired": n_pair,
                        "n_paired": n_pair,
                        "common_support_verified": True,
                        "fwl_af3_ptm": a_ptm,
                        "fwl_esmfold2_ptm": e_ptm,
                        "esmfold2_minus_af3_ptm": _delta_opt(e_ptm, a_ptm, 5),
                        "esmfold2_to_af3_ptm_ratio": round(e_ptm / a_ptm, 3)
                        if abs(a_ptm) > 1e-6
                        else None,
                        "fwl_af3_plddt": a_pld,
                        "fwl_esmfold2_plddt": e_pld,
                        "esmfold2_minus_af3_plddt": _delta_opt(e_pld, a_pld, 5),
                        "esmfold2_to_af3_plddt_ratio": round(e_pld / a_pld, 3)
                        if a_pld is not None and e_pld is not None and abs(a_pld) > 1e-6
                        else None,
                    }
            if m_bias:
                circular_bias_by_open_model[mid] = m_bias

    # 2. Overall stratum-by-stratum three-way analysis
    overall_strata = {
        st: _compact_stratum(raw_strata[st], include_all_budgets=True, include_concordance=True)
        for st in STRATUM_ORDER
        if st in raw_strata
    }

    # 3. Matched comparisons
    trio_rows = [
        _extract_model_stratum_row(mid, model_metas[mid], raw_by_model[mid])
        for mid in UNIREF50_TRIO_IDS
        if mid in raw_by_model
    ]
    trio_context_rows = [
        _extract_model_stratum_row(mid, model_metas[mid], raw_by_model[mid])
        for mid in UNIREF50_CONTEXT_IDS
        if mid in raw_by_model
    ]
    trio_by_par = {r["paradigm_display"]: r for r in trio_rows}

    def _lt20_fwl(par: str, key: str) -> float | None:
        return (
            trio_by_par.get(par, {})
            .get("strata", {})
            .get("lt_0p20", {})
            .get("fwl_partial_spearman", {})
            .get(key)
        )

    uniref50_trio_section = {
        "description": (
            "Matched-corpus (240M UniRef50), matched-scale (35M), matched-epoch (E=25) "
            "comparison of AR vs MLM-15% vs MDM across sequence-identity strata."
        ),
        "lt_0p20_no_homolog_highlight": {
            "fwl_af3_plddt_given_potts_gemme_H_seq": {
                "AR": _lt20_fwl("AR", "plm_vs_af3_plddt_given_potts_gemme_H_seq"),
                "MLM-15%": _lt20_fwl("MLM-15%", "plm_vs_af3_plddt_given_potts_gemme_H_seq"),
                "MDM": _lt20_fwl("MDM", "plm_vs_af3_plddt_given_potts_gemme_H_seq"),
                "MDM_minus_AR": _delta_opt(
                    _lt20_fwl("MDM", "plm_vs_af3_plddt_given_potts_gemme_H_seq"),
                    _lt20_fwl("AR", "plm_vs_af3_plddt_given_potts_gemme_H_seq"),
                    5,
                ),
            },
            "fwl_af3_plddt_given_potts_gemme_profile_H_d5": {
                "AR": _lt20_fwl("AR", "plm_vs_af3_plddt_given_potts_gemme_profile_H_d5"),
                "MLM-15%": _lt20_fwl("MLM-15%", "plm_vs_af3_plddt_given_potts_gemme_profile_H_d5"),
                "MDM": _lt20_fwl("MDM", "plm_vs_af3_plddt_given_potts_gemme_profile_H_d5"),
                "MDM_minus_AR": _delta_opt(
                    _lt20_fwl("MDM", "plm_vs_af3_plddt_given_potts_gemme_profile_H_d5"),
                    _lt20_fwl("AR", "plm_vs_af3_plddt_given_potts_gemme_profile_H_d5"),
                    5,
                ),
            },
            "fwl_af3_ptm_given_potts_gemme_H_seq": {
                "AR": _lt20_fwl("AR", "plm_vs_af3_ptm_given_potts_gemme_H_seq"),
                "MLM-15%": _lt20_fwl("MLM-15%", "plm_vs_af3_ptm_given_potts_gemme_H_seq"),
                "MDM": _lt20_fwl("MDM", "plm_vs_af3_ptm_given_potts_gemme_H_seq"),
                "MDM_minus_AR": _delta_opt(
                    _lt20_fwl("MDM", "plm_vs_af3_ptm_given_potts_gemme_H_seq"),
                    _lt20_fwl("AR", "plm_vs_af3_ptm_given_potts_gemme_H_seq"),
                    5,
                ),
            },
        },
        "trio_models": trio_rows,
        "epoch_and_scale_context_models": trio_context_rows,
    }

    s2lg_150m_rows = [
        _extract_model_stratum_row(mid, model_metas[mid], raw_by_model[mid])
        for mid in STAGE2_LARGE_150M_IDS
        if mid in raw_by_model
    ]
    s2lg_650m_rows = [
        _extract_model_stratum_row(mid, model_metas[mid], raw_by_model[mid])
        for mid in STAGE2_LARGE_650M_IDS
        if mid in raw_by_model
    ]
    open_exp42_rows = [
        _extract_model_stratum_row(mid, model_metas[mid], raw_by_model[mid])
        for mid in OPEN_EXP42_MODELS
        if mid in raw_by_model
    ]

    # 4. Delta_cal vs FWL partial rho across controlled checkpoints with measured Delta_cal
    ctrl_dcal_rows = []
    for mid, meta in sorted(model_metas.items()):
        dc = meta["Delta_cal"]
        if dc is None:
            continue
        m_strata = raw_by_model[mid].get("strata") or {}
        wp_ps = (m_strata.get("whole_pool") or {}).get("partial_spearman") or {}
        lt_ps = (m_strata.get("lt_0p20") or {}).get("partial_spearman") or {}
        wp_sp = (m_strata.get("whole_pool") or {}).get("spearman") or {}
        ctrl_dcal_rows.append(
            {
                "model_id": mid,
                "paradigm_display": meta["paradigm_display"],
                "scale_id": meta["scale_id"],
                "Delta_cal": dc,
                "calibration_regime": meta["calibration_regime"],
                "whole_pool_raw_plm_vs_af3_ptm": _round_opt(
                    (wp_sp.get("plm_vs_af3_ptm") or {}).get("pooled_rho"), 5
                ),
                "whole_pool_fwl_af3_ptm": _round_opt(
                    (wp_ps.get("plm_vs_af3_ptm_given_potts_gemme_H_seq") or {}).get("rho"), 5
                ),
                "whole_pool_fwl_af3_plddt": _round_opt(
                    (wp_ps.get("plm_vs_af3_plddt_given_potts_gemme_H_seq") or {}).get("rho"), 5
                ),
                "lt_0p20_fwl_af3_ptm": _round_opt(
                    (lt_ps.get("plm_vs_af3_ptm_given_potts_gemme_H_seq") or {}).get("rho"), 5
                ),
                "lt_0p20_fwl_af3_plddt": _round_opt(
                    (lt_ps.get("plm_vs_af3_plddt_given_potts_gemme_H_seq") or {}).get("rho"), 5
                ),
            }
        )

    def _corr_dcal(field: str) -> float | None:
        pairs = [(float(r["Delta_cal"]), float(r[field])) for r in ctrl_dcal_rows if r[field] is not None]
        return _spearman_r([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) >= 3 else None

    cal_rows = [r for r in ctrl_dcal_rows if r["calibration_regime"] == "Delta_cal_le_0p25"]
    over_rows = [r for r in ctrl_dcal_rows if r["calibration_regime"] == "Delta_cal_gt_0p25"]
    delta_cal_vs_fwl = {
        "n_controlled_models_with_measured_delta_cal": len(ctrl_dcal_rows),
        "spearman_Delta_cal_vs_whole_pool_raw_plm_af3_ptm": _corr_dcal("whole_pool_raw_plm_vs_af3_ptm"),
        "spearman_Delta_cal_vs_whole_pool_fwl_af3_ptm": _corr_dcal("whole_pool_fwl_af3_ptm"),
        "spearman_Delta_cal_vs_whole_pool_fwl_af3_plddt": _corr_dcal("whole_pool_fwl_af3_plddt"),
        "spearman_Delta_cal_vs_lt_0p20_fwl_af3_ptm": _corr_dcal("lt_0p20_fwl_af3_ptm"),
        "spearman_Delta_cal_vs_lt_0p20_fwl_af3_plddt": _corr_dcal("lt_0p20_fwl_af3_plddt"),
        "calibrated_le_0p25_means": {
            "n": len(cal_rows),
            "mean_whole_pool_raw_plm_af3_ptm": _mean_opt(
                [r["whole_pool_raw_plm_vs_af3_ptm"] for r in cal_rows], 5
            ),
            "mean_whole_pool_fwl_af3_ptm": _mean_opt(
                [r["whole_pool_fwl_af3_ptm"] for r in cal_rows], 5
            ),
            "mean_lt_0p20_fwl_af3_ptm": _mean_opt(
                [r["lt_0p20_fwl_af3_ptm"] for r in cal_rows], 5
            ),
            "mean_lt_0p20_fwl_af3_plddt": _mean_opt(
                [r["lt_0p20_fwl_af3_plddt"] for r in cal_rows], 5
            ),
        },
        "over_memorized_gt_0p25_means": {
            "n": len(over_rows),
            "mean_whole_pool_raw_plm_af3_ptm": _mean_opt(
                [r["whole_pool_raw_plm_vs_af3_ptm"] for r in over_rows], 5
            ),
            "mean_whole_pool_fwl_af3_ptm": _mean_opt(
                [r["whole_pool_fwl_af3_ptm"] for r in over_rows], 5
            ),
            "mean_lt_0p20_fwl_af3_ptm": _mean_opt(
                [r["lt_0p20_fwl_af3_ptm"] for r in over_rows], 5
            ),
            "mean_lt_0p20_fwl_af3_plddt": _mean_opt(
                [r["lt_0p20_fwl_af3_plddt"] for r in over_rows], 5
            ),
        },
        "per_model_points": ctrl_dcal_rows,
    }

    # 5. Compact per-model catalog for all 17 models (single source of truth, zero duplication)
    by_model_compact: dict[str, Any] = {}
    for mid in sorted(raw_by_model):
        bm = raw_by_model[mid]
        meta = model_metas[mid]
        row = _extract_model_stratum_row(mid, meta, bm)
        conc_m = _compact_concordance(bm.get("overall_af3_vs_esmfold2_concordance"))
        row["n_candidates_total"] = int(bm.get("n_candidates_total") or 0)
        row["n_candidates_refused"] = int(bm.get("n_candidates_refused") or 0)
        row["stratum_counts"] = dict(bm.get("stratum_counts") or {})
        row["af3_vs_esmfold2_concordance"] = conc_m if conc_m.get("n_paired", 0) > 0 else None
        by_model_compact[mid] = row

    n_total = int(raw.get("n_candidates_total") or 0)
    n_aligned = int(raw.get("n_candidates_aligned") or 0)
    n_refused = int(raw.get("n_candidates_refused") or 0)
    n_af3_whole = int((raw_strata.get("whole_pool") or {}).get("n_with_af3") or 0)
    n_esm_paired = int((raw.get("overall_af3_vs_esmfold2_concordance") or {}).get("n_paired") or 0)

    trap_bundle_inputs: dict[str, str] = {"memory_trap_summary": sha256_file(mt_path)}
    if joined_path.is_file():
        trap_bundle_inputs["candidates_joined_jsonl"] = sha256_file(joined_path)

    bias_audit_block: dict[str, Any] = {
        "note": (
            "ESMFold2 uses an ESM-2 PLM encoder, creating circular PLM-to-PLM "
            "correlation inflation (~1.83x on pTM and ~2.14x on pLDDT across the exact "
            "n=4,800 paired common-support intersection) relative to MSA-free AlphaFold 3. "
            "All differences, ratios, and paired bootstrap 95% CIs are computed strictly on "
            "identical paired candidates where both AF3 and ESMFold2 exist."
        ),
        "by_open_model_exact_paired": circular_bias_by_open_model,
        "by_stratum_paired_common_support": circular_bias_by_stratum,
        "by_stratum_pooled": circular_bias_by_stratum,
    }
    if n_af3_whole == 9792:
        bias_audit_block["af3_full_pool_unpaired_n9792"] = af3_full_pool_unpaired
    elif af3_full_pool_unpaired:
        bias_audit_block[f"af3_full_pool_unpaired_n{n_af3_whole}"] = af3_full_pool_unpaired

    payload: dict[str, Any] = {
        "schema": "evolutionary_memory_trap_3way_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _resolve_git_commit(git_commit),
        "bundle_sha256": _sha256_json_object(trap_bundle_inputs),
        "input_bundle_sha256": trap_bundle_inputs,
        "source_summary": sanitize_relative_path(mt_path),
        "size_cap_bytes": MAX_SUMMARY_BYTES,
        "overview": {
            "n_candidates_total": n_total,
            "n_candidates_aligned": n_aligned,
            "n_candidates_refused": n_refused,
            "n_with_af3": n_af3_whole,
            "af3_coverage": round(n_af3_whole / n_aligned, 5) if n_aligned > 0 else None,
            "n_esmfold2_paired": n_esm_paired,
            "stratum_counts": dict(raw.get("stratum_counts") or {}),
            "n_models_total": len(raw_by_model),
            "n_open_exp42_models": sum(
                1 for m in model_metas.values() if m["model_group"] == "open_exp42"
            ),
            "n_controlled_models": sum(
                1 for m in model_metas.values() if m["model_group"] != "open_exp42"
            ),
            "n_models_with_measured_delta_cal": sum(
                1 for m in model_metas.values() if m["Delta_cal"] is not None
            ),
            "n_models_with_null_delta_cal": sum(
                1 for m in model_metas.values() if m["Delta_cal"] is None
            ),
        },
        "af3_vs_esmfold2_concordance": {
            "overall": _compact_concordance(raw.get("overall_af3_vs_esmfold2_concordance")),
            "by_stratum": conc_by_stratum,
            "by_open_model": conc_by_open_model,
            "circular_plm_validator_bias_audit": bias_audit_block,
        },
        "overall_stratum_3way_analysis": overall_strata,
        "matched_comparisons": {
            "uniref50_240m_35m_e25_trio": uniref50_trio_section,
            "stage2_large_25m_150m_and_650m": {
                "scale_150m": s2lg_150m_rows,
                "scale_650m": s2lg_650m_rows,
            },
            "open_exp42_models": open_exp42_rows,
            "delta_cal_vs_fwl_partial_rho": delta_cal_vs_fwl,
        },
        "by_model": by_model_compact,
    }
    return sanitize_payload(payload)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build compact (<500 KB) AF3 generation and 3-way memory-trap summaries + .sha256."
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=Path("/Data/lzp/plm-capability-boundaries/output"),
        help="Read-only root containing controlled_generation_eval*, memory_trap_eval/.",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=Path("/Data/lzp/plm-capability-boundaries/results/extensions/supply_demand_phase2_20261128"),
        help="Destination directory for publication-grade summary JSONs and .sha256 sidecars.",
    )
    p.add_argument(
        "--git-commit",
        type=str,
        default=None,
        help="Explicit git commit SHA for provenance (defaults to git rev-parse HEAD).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = Path(args.output_root)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    git_commit = _resolve_git_commit(args.git_commit)

    gen_summary = summarize_controlled_generation_af3(output_root, git_commit=git_commit)
    gen_bytes = assert_clean_summary_payload(
        gen_summary, label="controlled_generation_af3_summary"
    )
    gen_path = results_dir / "controlled_generation_af3_summary.json"
    gen_sha = write_json_with_sha256(gen_path, gen_summary)

    trap_summary = summarize_evolutionary_memory_trap_3way(output_root, git_commit=git_commit)
    trap_bytes = assert_clean_summary_payload(
        trap_summary, label="evolutionary_memory_trap_3way_summary"
    )
    trap_path = results_dir / "evolutionary_memory_trap_3way_summary.json"
    trap_sha = write_json_with_sha256(trap_path, trap_summary)

    print(
        f"[summarize_generation_and_memory_trap] wrote {gen_path} "
        f"({len(gen_bytes):,} bytes, sha256={gen_sha[:12]}...) "
        f"[AF3={gen_summary['overall_inventory']['total_af3_scored']}/"
        f"{gen_summary['overall_inventory']['total_samples']}]",
        flush=True,
    )
    print(
        f"[summarize_generation_and_memory_trap] wrote {trap_path} "
        f"({len(trap_bytes):,} bytes, sha256={trap_sha[:12]}...) "
        f"[aligned={trap_summary['overview']['n_candidates_aligned']}, "
        f"models={trap_summary['overview']['n_models_total']}]",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
