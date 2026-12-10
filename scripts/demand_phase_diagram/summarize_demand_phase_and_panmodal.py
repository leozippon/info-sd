#!/usr/bin/env python3
"""Deterministic local summarizer for Section 6.2 completed suites.

Generates four SHA-256-sealed summary JSON artifacts under
``results/extensions/supply_demand_phase2_20261128/`` (zero GPU compute):

1. ``s2_1_phase_diagram_63_summary.json`` (+ ``.sha256``):
   Unified 63-run 2D ``(D, M, objective)`` phase diagram combining ``21/21``
   ``D=5M`` runs with ``42/42`` ``D in {25M, 100M}`` runs across
   ``M in {64, 128, 256, 512, 1024, 2048, 4096}`` and ``{AR, MLM-15%, MDM}``.
2. ``s2_2_panmodal_star_and_decoupled_summary.json`` (+ ``.sha256``):
   Unified ``102/102`` real-protein pan-modal ``3D / MSA / Env`` star matrix
   (``78`` runs) and read-write decoupled continuous-vs-discrete / flow-output
   suite (``24`` runs) across ``8M`` and ``35M``.
3. ``vocab_natural_summary.json`` (+ ``.sha256``):
   Unified ``30/30`` natural iso-``P_total`` vocabulary granularity sweep across
   ``aa20``, ``dipeptide400``, ``tripeptide8000``, ``bpe1024``, ``bpe4096``.
4. ``uniref50_240m_scaling_summary.json`` (+ ``.sha256``):
   Unified ``240M`` UniRef50 scaling matrix (``n_expected=9`` across
   ``{35m, 150m, 650m} x {AR, MLM-15%, MDM}`` plus any auxiliary scales).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.supply_demand.corpus import sha256_file
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256
from src.infosd.core.notation import load_infosd_json

LOG2_20 = math.log2(20.0)
OBJ_ORDER = ("ar", "mlm_15", "mdm")
D_BUCKET_ORDER = ("5M", "25M", "100M")
M_ORDER = (64, 128, 256, 512, 1024, 2048, 4096)
SCALE_ORDER = ("0.5m", "2m", "8m", "35m", "150m", "650m")
UNIREF50_CORE_SCALES = ("35m", "150m", "650m")
VOCAB_ORDER = ("aa20", "dipeptide400", "tripeptide8000", "bpe1024", "bpe4096")

SCHEMA_PHASE63 = "s2_1_phase_diagram_63_summary"
SCHEMA_PANMODAL = "s2_2_panmodal_star_and_decoupled_summary"
SCHEMA_VOCAB_NATURAL = "vocab_natural_iso_param_summary"
SCHEMA_UNIREF50_240M = "uniref50_240m_scaling_summary"


def _resolve_git_commit(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()
    except Exception:
        return "unknown"


def _resolve_phase_diagram_bundle_sha256() -> tuple[str | None, dict[str, str]]:
    paths = {
        "5M": REPO_ROOT / "output/p2_m4096_bundle/bundle_manifest.json",
        "25M": REPO_ROOT
        / "output/canonical/s2_1_natural_seq/phase_diagram_63/d25m_bundle/bundle_manifest.json",
        "100M": REPO_ROOT
        / "output/canonical/s2_1_natural_seq/phase_diagram_63/d100m_bundle/bundle_manifest.json",
    }
    shas = {k: sha256_file(p) for k, p in paths.items() if p.is_file()}
    if not shas:
        return None, {}
    h = hashlib.sha256()
    for k in sorted(shas.keys()):
        h.update(f"{k}:{shas[k]}\n".encode("utf-8"))
    return h.hexdigest(), shas


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _round_opt(val: Any, ndigits: int = 5) -> float | None:
    f = _safe_float(val)
    return round(f, ndigits) if f is not None else None


def _mean_opt(values: Sequence[float | None], ndigits: int = 5) -> float | None:
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return None
    return round(sum(clean) / len(clean), ndigits)


def _normalize_objective(raw: str | None) -> str:
    s = str(raw or "").strip().lower()
    if s in {"ar", "causal", "clm"}:
        return "ar"
    if s in {"mlm_15", "mlm-15", "mlm-15%", "mlm15"}:
        return "mlm_15"
    if s in {"mdm", "oa_uniform", "oa-uniform", "mdm_uniform"}:
        return "mdm"
    return s or "unknown"


def _paradigm_display(obj_norm: str) -> str:
    return {"ar": "AR", "mlm_15": "MLM-15%", "mdm": "MDM"}.get(obj_norm, obj_norm)


def _infer_d_bucket(tokens: int | None, run_id: str) -> str:
    rid = run_id.lower()
    if "d100m" in rid:
        return "100M"
    if "d25m" in rid:
        return "25M"
    if "d5m" in rid or rid.startswith("p2_mdiv_"):
        return "5M"
    if tokens is None:
        return "unknown"
    if tokens >= 60_000_000:
        return "100M"
    if tokens >= 15_000_000:
        return "25M"
    return "5M"


def _infer_m_families(arm_id: str | None, run_id: str) -> int | None:
    for text in (str(arm_id or ""), run_id):
        m = re.search(r"(?:^|_)m(\d+)(?:_|$)", text.lower())
        if m:
            return int(m.group(1))
        m2 = re.search(r"^M(\d+)$", text.strip())
        if m2:
            return int(m2.group(1))
    return None


def _extract_delta_cal_strict(
    native: Mapping[str, Any],
    tcal: Mapping[str, Any] | None = None,
) -> float | None:
    """Strictly read measured Eq. (3b) Delta_cal; never proxy-fill from H_uf - H_0."""
    for src in (native, tcal or {}):
        for key in ("Delta_cal", "calibration_excess_bits", "Delta_cal_bits"):
            val = _safe_float(src.get(key))
            if val is not None:
                return val
    return None


def _extract_h_uf_cal_strict(
    native: Mapping[str, Any],
    tcal: Mapping[str, Any] | None = None,
) -> float | None:
    for src in (native, tcal or {}):
        for key in (
            "H_unseen_fold_cal",
            "H_cal",
            "calibrated_bits_per_tok",
            "H_unseen_fold_calibrated",
        ):
            val = _safe_float(src.get(key))
            if val is not None:
                return val
    return None


def _extract_stage2_milestone(m: Mapping[str, Any]) -> dict[str, Any]:
    tt_all = m.get("three_tier_bits") or {}
    native = tt_all.get("native") or {}
    tcal = tt_all.get("temperature_calibration") or {}
    h0 = _safe_float(native.get("H_0")) or LOG2_20
    h_uf = _safe_float(native.get("H_unseen_fold"))
    h_uf_cal = _extract_h_uf_cal_strict(native, tcal)
    dcal = _extract_delta_cal_strict(native, tcal)
    dh_univ_cal = (
        _safe_float(native.get("delta_h_univ_cal"))
        if native.get("delta_h_univ_cal") is not None
        else (h0 - h_uf_cal if h_uf_cal is not None else None)
    )

    ms = m.get("megascale") or {}
    ms_bs = ms.get("by_stratum") or {}
    pg_full = m.get("proteingym_full") or {}
    pg_ms = m.get("proteingym_milestone") or {}
    ct = m.get("contacts") or {}
    ct_lr = ct.get("long_range_sep_ge_24") or {}

    return {
        "epoch": int(m.get("epoch", 0)),
        "H_train": _round_opt(native.get("H_train")),
        "H_unseen_homolog": _round_opt(native.get("H_unseen_homolog")),
        "H_unseen_fold": _round_opt(h_uf),
        "H_unseen_fold_cal": _round_opt(h_uf_cal),
        "Delta_cal": _round_opt(dcal),
        "delta_h_univ": _round_opt(native.get("delta_h_univ")),
        "delta_h_univ_cal": _round_opt(dh_univ_cal),
        "delta_h_spec": _round_opt(native.get("delta_h_spec")),
        "delta_h_res": _round_opt(native.get("delta_h_res")),
        "PG_full": _round_opt(pg_full.get("assay_mean_spearman")),
        "PG_full_cluster": _round_opt(pg_full.get("cluster_mean_spearman")),
        "PG_milestone": _round_opt(pg_ms.get("assay_mean_spearman")),
        "MegaScale_overall": _round_opt(ms.get("overall_spearman_mean")),
        "MegaScale_unseen_fold": _round_opt(
            (ms_bs.get("unseen_fold_natural") or {}).get("spearman_mean")
        ),
        "LR_AUROC": _round_opt(ct_lr.get("auroc")),
        "LR_P_at_L": _round_opt(ct_lr.get("p_at_L")),
    }


def _classify_phase_regime(delta_cal: float | None, m_families: int | None) -> str:
    if delta_cal is None:
        return "unclassified_missing_delta_cal"
    if delta_cal > 0.25:
        return "over_memorized_miscalibrated"
    if delta_cal > 0.10:
        return "calibration_warning"
    if m_families is not None and m_families < 512:
        return "narrow_M_K_spec_bias"
    return "calibrated_generalizing"


def _load_json_files(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        if path.name.endswith("_summary.json") or "manifest" in path.name:
            continue
        out.append(load_infosd_json(path))
    return out


# ---------------------------------------------------------------------------
# 1. Section 2.1: 63-run 2D (D, M, objective) Phase Diagram
# ---------------------------------------------------------------------------


def summarize_phase_diagram_63(
    d5m_runs_dir: Path,
    phase_diagram_runs_dir: Path,
    *,
    true_unseen_fold_comparison_path: Path | None = None,
    git_commit: str | None = None,
    bundle_sha256: str | None = None,
) -> dict[str, Any]:
    """Combine D=5M (21 runs) + D in {25M, 100M} (42 runs) into unified 63-run 2D phase diagram."""
    comp_doc: dict[str, Any] | None = None
    comp_by_run_id: dict[str, dict[str, Any]] = {}
    if true_unseen_fold_comparison_path is not None and true_unseen_fold_comparison_path.is_file():
        comp_doc = load_infosd_json(true_unseen_fold_comparison_path)
        for c in comp_doc.get("cells") or []:
            if c.get("run_id"):
                comp_by_run_id[str(c["run_id"])] = c

    resolved_commit = _resolve_git_commit(git_commit)
    auto_bundle_sha, source_bundle_shas = _resolve_phase_diagram_bundle_sha256()
    resolved_bundle_sha = (
        bundle_sha256
        or (str(comp_doc["bundle_sha256"]) if comp_doc and comp_doc.get("bundle_sha256") else None)
        or auto_bundle_sha
    )
    if comp_doc and isinstance(comp_doc.get("source_bundle_sha256s"), dict):
        source_bundle_shas = dict(comp_doc["source_bundle_sha256s"])

    raw_receipts: list[tuple[str, dict[str, Any]]] = []
    for rec in _load_json_files(d5m_runs_dir):
        raw_receipts.append(("d5m_m4096", rec))
    for rec in _load_json_files(phase_diagram_runs_dir):
        raw_receipts.append(("phase_diagram_63", rec))

    runs_out: list[dict[str, Any]] = []
    seen_cells: set[tuple[str, int, str]] = set()
    by_cell: dict[tuple[str, int, str], dict[str, Any]] = {}

    for source_tag, rec in raw_receipts:
        run_id = str(rec.get("run_id", ""))
        obj = _normalize_objective(rec.get("objective"))
        corpus = rec.get("corpus_stats") or {}
        d_exact = corpus.get("n_train_unique_tokens")
        n_seqs = corpus.get("n_train_sequences")
        d_bucket = _infer_d_bucket(int(d_exact) if d_exact is not None else None, run_id)
        m_fam = _infer_m_families(rec.get("arm_id"), run_id)

        milestones = [_extract_stage2_milestone(m) for m in (rec.get("milestones") or [])]
        milestones.sort(key=lambda x: x["epoch"])
        final = milestones[-1] if milestones else {}

        first_redline_ep = next(
            (
                m["epoch"]
                for m in milestones
                if m["Delta_cal"] is not None and m["Delta_cal"] > 0.25
            ),
            None,
        )
        peak_dh_univ_cal = max(
            (m["delta_h_univ_cal"] for m in milestones if m["delta_h_univ_cal"] is not None),
            default=None,
        )
        peak_pg_full = max(
            (m["PG_full"] for m in milestones if m["PG_full"] is not None),
            default=None,
        )
        peak_lr_auroc = max(
            (m["LR_AUROC"] for m in milestones if m["LR_AUROC"] is not None),
            default=None,
        )

        regime = _classify_phase_regime(final.get("Delta_cal"), m_fam)
        unseen_pfam_metrics = {
            "H_unseen_pfam": final.get("H_unseen_fold"),
            "H_unseen_pfam_cal": final.get("H_unseen_fold_cal"),
            "Delta_cal": final.get("Delta_cal"),
            "delta_h_univ": final.get("delta_h_univ"),
            "delta_h_univ_cal": final.get("delta_h_univ_cal"),
            "delta_h_spec": final.get("delta_h_spec"),
            "PG_full": final.get("PG_full"),
            "PG_full_cluster": final.get("PG_full_cluster"),
            "PG_milestone": final.get("PG_milestone"),
            "MegaScale_overall": final.get("MegaScale_overall"),
            "MegaScale_unseen_fold": final.get("MegaScale_unseen_fold"),
            "LR_AUROC": final.get("LR_AUROC"),
            "LR_P_at_L": final.get("LR_P_at_L"),
        }
        comp_cell = comp_by_run_id.get(run_id)
        ckpt_persisted = (
            bool(comp_cell["checkpoint_persisted"])
            if comp_cell is not None and "checkpoint_persisted" in comp_cell
            else bool(d_bucket == "5M")
        )
        overlap_audit = comp_cell.get("holdout_overlap_audit") if comp_cell is not None else None
        true_uf_metrics = comp_cell.get("true_unseen_fold") if comp_cell is not None else None
        true_uf_delta = (
            comp_cell.get("true_unseen_fold_vs_unseen_pfam_delta")
            if comp_cell is not None
            else None
        )

        row: dict[str, Any] = {
            "run_id": run_id,
            "source_suite": source_tag,
            "scale_id": str(rec.get("scale_id") or "8m"),
            "D_bucket": d_bucket,
            "D_tokens_exact": int(d_exact) if d_exact is not None else None,
            "M_families": m_fam,
            "n_train_sequences": int(n_seqs) if n_seqs is not None else None,
            "N_over_M": _round_opt(n_seqs / m_fam, 2) if (n_seqs and m_fam) else None,
            "objective": obj,
            "objective_raw": rec.get("objective"),
            "paradigm_display": _paradigm_display(obj),
            "status": str(rec.get("status", "unknown")),
            "epoch_done": int(rec.get("epoch_done") or final.get("epoch") or 0),
            "regime": regime,
            "first_epoch_delta_cal_gt_0p25": first_redline_ep,
            "holdout_split_true_nature": "unseen_pfam_with_partial_cath_t_overlap",
            "checkpoint_persisted": ckpt_persisted,
            "holdout_overlap_audit": overlap_audit,
            "H_train": final.get("H_train"),
            "H_unseen_homolog": final.get("H_unseen_homolog"),
            "H_unseen_pfam": final.get("H_unseen_fold"),
            "H_unseen_pfam_cal": final.get("H_unseen_fold_cal"),
            "H_unseen_fold": final.get("H_unseen_fold"),
            "H_unseen_fold_cal": final.get("H_unseen_fold_cal"),
            "Delta_cal": final.get("Delta_cal"),
            "delta_h_univ": final.get("delta_h_univ"),
            "delta_h_univ_cal": final.get("delta_h_univ_cal"),
            "delta_h_spec": final.get("delta_h_spec"),
            "delta_h_res": final.get("delta_h_res"),
            "PG_full": final.get("PG_full"),
            "PG_full_cluster": final.get("PG_full_cluster"),
            "PG_milestone": final.get("PG_milestone"),
            "MegaScale_overall": final.get("MegaScale_overall"),
            "MegaScale_unseen_fold": final.get("MegaScale_unseen_fold"),
            "LR_AUROC": final.get("LR_AUROC"),
            "LR_P_at_L": final.get("LR_P_at_L"),
            "peak_delta_h_univ_cal": peak_dh_univ_cal,
            "peak_PG_full": peak_pg_full,
            "peak_LR_AUROC": peak_lr_auroc,
            "unseen_pfam_metrics": unseen_pfam_metrics,
            "true_unseen_fold": true_uf_metrics,
            "true_unseen_fold_metrics": true_uf_metrics,
            "true_unseen_fold_vs_unseen_pfam_delta": true_uf_delta,
        }
        runs_out.append(row)
        if m_fam is not None:
            cell_key = (d_bucket, m_fam, obj)
            seen_cells.add(cell_key)
            by_cell[cell_key] = row

    runs_out.sort(
        key=lambda r: (
            D_BUCKET_ORDER.index(r["D_bucket"]) if r["D_bucket"] in D_BUCKET_ORDER else 99,
            r["M_families"] if r["M_families"] is not None else 999999,
            OBJ_ORDER.index(r["objective"]) if r["objective"] in OBJ_ORDER else 99,
            r["run_id"],
        )
    )

    # Critical (D, M) boundary curves per objective
    boundary_by_objective: dict[str, Any] = {}
    for obj in OBJ_ORDER:
        by_d: dict[str, Any] = {}
        for d_b in D_BUCKET_ORDER:
            d_rows = [
                by_cell[(d_b, m, obj)]
                for m in M_ORDER
                if (d_b, m, obj) in by_cell
            ]
            cal_ms = [
                r["M_families"]
                for r in d_rows
                if r["Delta_cal"] is not None and r["Delta_cal"] <= 0.25
            ]
            warn_free_ms = [
                r["M_families"]
                for r in d_rows
                if r["Delta_cal"] is not None and r["Delta_cal"] <= 0.10
            ]
            valid_h = [r for r in d_rows if r["H_unseen_fold_cal"] is not None]
            valid_pg = [r for r in d_rows if r["PG_full"] is not None]
            valid_lr = [r for r in d_rows if r["LR_AUROC"] is not None]
            r64 = by_cell.get((d_b, 64, obj))
            r4096 = by_cell.get((d_b, 4096, obj))

            by_d[d_b] = {
                "n_M_levels_present": len(d_rows),
                "M_min_delta_cal_le_0p25": min(cal_ms) if cal_ms else None,
                "M_min_delta_cal_le_0p10": min(warn_free_ms) if warn_free_ms else None,
                "Delta_cal_min": min(
                    (r["Delta_cal"] for r in d_rows if r["Delta_cal"] is not None),
                    default=None,
                ),
                "Delta_cal_max": max(
                    (r["Delta_cal"] for r in d_rows if r["Delta_cal"] is not None),
                    default=None,
                ),
                "best_M_by_H_unseen_fold_cal": (
                    min(valid_h, key=lambda r: r["H_unseen_fold_cal"])["M_families"]
                    if valid_h
                    else None
                ),
                "best_H_unseen_fold_cal": (
                    min(r["H_unseen_fold_cal"] for r in valid_h) if valid_h else None
                ),
                "best_M_by_PG_full": (
                    max(valid_pg, key=lambda r: r["PG_full"])["M_families"]
                    if valid_pg
                    else None
                ),
                "best_PG_full": max((r["PG_full"] for r in valid_pg), default=None),
                "best_M_by_LR_AUROC": (
                    max(valid_lr, key=lambda r: r["LR_AUROC"])["M_families"]
                    if valid_lr
                    else None
                ),
                "best_LR_AUROC": max((r["LR_AUROC"] for r in valid_lr), default=None),
                "delta_h_univ_cal_gain_M64_to_M4096": (
                    _round_opt(r4096["delta_h_univ_cal"] - r64["delta_h_univ_cal"])
                    if (
                        r64
                        and r4096
                        and r64["delta_h_univ_cal"] is not None
                        and r4096["delta_h_univ_cal"] is not None
                    )
                    else None
                ),
                "PG_full_gain_M64_to_M4096": (
                    _round_opt(r4096["PG_full"] - r64["PG_full"])
                    if (r64 and r4096 and r64["PG_full"] is not None and r4096["PG_full"] is not None)
                    else None
                ),
                "by_M": {
                    f"M{r['M_families']}": {
                        "Delta_cal": r["Delta_cal"],
                        "H_unseen_fold_cal": r["H_unseen_fold_cal"],
                        "delta_h_univ_cal": r["delta_h_univ_cal"],
                        "delta_h_spec": r["delta_h_spec"],
                        "delta_h_res": r["delta_h_res"],
                        "PG_full": r["PG_full"],
                        "LR_AUROC": r["LR_AUROC"],
                        "regime": r["regime"],
                    }
                    for r in d_rows
                },
            }

        by_m: dict[str, Any] = {}
        for m in M_ORDER:
            m_rows = [
                by_cell[(d_b, m, obj)]
                for d_b in D_BUCKET_ORDER
                if (d_b, m, obj) in by_cell
            ]
            cal_ds = [
                r["D_bucket"]
                for r in m_rows
                if r["Delta_cal"] is not None and r["Delta_cal"] <= 0.25
            ]
            by_m[f"M{m}"] = {
                "D_min_delta_cal_le_0p25": cal_ds[0] if cal_ds else None,
                "Delta_cal_across_D": {r["D_bucket"]: r["Delta_cal"] for r in m_rows},
                "H_unseen_fold_cal_across_D": {
                    r["D_bucket"]: r["H_unseen_fold_cal"] for r in m_rows
                },
                "PG_full_across_D": {r["D_bucket"]: r["PG_full"] for r in m_rows},
                "LR_AUROC_across_D": {r["D_bucket"]: r["LR_AUROC"] for r in m_rows},
            }

        boundary_by_objective[obj] = {
            "paradigm_display": _paradigm_display(obj),
            "by_D": by_d,
            "by_M": by_m,
        }

    # Cross-objective phase winner grid over all 21 (D, M) cells
    phase_winners: list[dict[str, Any]] = []
    for d_b in D_BUCKET_ORDER:
        for m in M_ORDER:
            cell_objs = {
                obj: by_cell[(d_b, m, obj)]
                for obj in OBJ_ORDER
                if (d_b, m, obj) in by_cell
            }
            if not cell_objs:
                continue
            valid_h = {k: v["H_unseen_fold_cal"] for k, v in cell_objs.items() if v["H_unseen_fold_cal"] is not None}
            valid_pg = {k: v["PG_full"] for k, v in cell_objs.items() if v["PG_full"] is not None}
            valid_lr = {k: v["LR_AUROC"] for k, v in cell_objs.items() if v["LR_AUROC"] is not None}
            ar_r = cell_objs.get("ar")
            mdm_r = cell_objs.get("mdm")
            phase_winners.append(
                {
                    "D_bucket": d_b,
                    "M_families": m,
                    "winner_by_H_unseen_fold_cal": min(valid_h, key=valid_h.get) if valid_h else None,
                    "winner_by_PG_full": max(valid_pg, key=valid_pg.get) if valid_pg else None,
                    "winner_by_LR_AUROC": max(valid_lr, key=valid_lr.get) if valid_lr else None,
                    "Delta_cal_by_objective": {k: v["Delta_cal"] for k, v in cell_objs.items()},
                    "PG_full_by_objective": {k: v["PG_full"] for k, v in cell_objs.items()},
                    "LR_AUROC_by_objective": {k: v["LR_AUROC"] for k, v in cell_objs.items()},
                    "ar_minus_mdm_Delta_cal": (
                        _round_opt(ar_r["Delta_cal"] - mdm_r["Delta_cal"])
                        if (ar_r and mdm_r and ar_r["Delta_cal"] is not None and mdm_r["Delta_cal"] is not None)
                        else None
                    ),
                    "ar_minus_mdm_PG_full": (
                        _round_opt(ar_r["PG_full"] - mdm_r["PG_full"])
                        if (ar_r and mdm_r and ar_r["PG_full"] is not None and mdm_r["PG_full"] is not None)
                        else None
                    ),
                }
            )

    regime_counts: dict[str, dict[str, int]] = {}
    for obj in OBJ_ORDER:
        rc: dict[str, int] = defaultdict(int)
        for r in runs_out:
            if r["objective"] == obj:
                rc[r["regime"]] += 1
        regime_counts[obj] = dict(sorted(rc.items()))

    true_uf_summary_block: dict[str, Any] | None = None
    if comp_doc is not None:
        true_uf_summary_block = {
            "audit_manifest_sha256": comp_doc.get("audit_manifest_sha256"),
            "counts": comp_doc.get("counts"),
            "overlap_audit_overview": comp_doc.get("overlap_audit_overview"),
            "d5m_side_by_side_by_objective": comp_doc.get("d5m_side_by_side_by_objective"),
            "d5m_scaling_fits_comparison": comp_doc.get("d5m_scaling_fits_comparison"),
        }

    report: dict[str, Any] = {
        "schema": SCHEMA_PHASE63,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": resolved_commit,
        "bundle_sha256": resolved_bundle_sha,
        "source_bundle_sha256s": source_bundle_shas,
        "holdout_split_true_nature": "unseen_pfam_with_partial_cath_t_overlap",
        "counts": {
            "n_expected": 63,
            "n_runs_total": len(runs_out),
            "n_runs_complete": sum(1 for r in runs_out if r["status"] == "complete"),
            "n_unique_D_M_obj_cells": len(seen_cells),
            "n_checkpoints_persisted": sum(1 for r in runs_out if r["checkpoint_persisted"]),
            "n_true_unseen_fold_evaluated": sum(
                1 for r in runs_out if r["true_unseen_fold"] is not None
            ),
            "by_D": {
                d_b: {
                    "total": sum(1 for r in runs_out if r["D_bucket"] == d_b),
                    "complete": sum(
                        1 for r in runs_out if r["D_bucket"] == d_b and r["status"] == "complete"
                    ),
                }
                for d_b in D_BUCKET_ORDER
            },
            "regime_counts_by_objective": regime_counts,
        },
        "true_unseen_fold_evaluation": true_uf_summary_block,
        "critical_boundary_curves": boundary_by_objective,
        "phase_winner_grid": phase_winners,
        "runs": runs_out,
    }
    assert_no_forbidden_infra_strings(report, label=SCHEMA_PHASE63)
    return report


# ---------------------------------------------------------------------------
# 2. Section 2.2: 102-run Pan-Modal Star Matrix & Read-Write Decoupled Suite
# ---------------------------------------------------------------------------


def summarize_panmodal_star_and_decoupled(runs_dir: Path) -> dict[str, Any]:
    """Summarize 102 real-protein pan-modal star (78) + read-write decoupled (24) runs."""
    raw_receipts = _load_json_files(runs_dir)
    runs_out: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for rec in raw_receipts:
        rs = rec.get("run_spec") or {}
        fe = rec.get("final_eval") or {}
        tt = fe.get("three_tier") or {}
        b_uf = fe.get("b_ext_unseen_fold") or {}
        b_uh = fe.get("b_ext_unseen_homolog") or {}
        ocr = fe.get("output_chain_rule") or {}
        wd = rec.get("write_dynamics") or {}
        pb = rec.get("parameter_breakdown") or {}

        obj = _normalize_objective(rs.get("objective"))
        scale_id = str(rs.get("scale_id") or "unknown")
        in_mode = str(rs.get("panmodal_input") or "none")
        out_mode = str(rs.get("panmodal_output") or "s")
        group = str(rec.get("experiment_group") or rs.get("experiment_group") or "unknown")

        b_uf_null = _safe_float(b_uf.get("b_ext_vs_null"))
        b_uf_null_cal = _safe_float(b_uf.get("b_ext_vs_null_cal"))
        b_uf_shuf = _safe_float(b_uf.get("b_ext_vs_shuf"))
        b_uh_null = _safe_float(b_uh.get("b_ext_vs_null"))
        b_uh_shuf = _safe_float(b_uh.get("b_ext_vs_shuf"))

        row: dict[str, Any] = {
            "run_id": str(rec.get("run_id", "")),
            "experiment_group": group,
            "scale_id": scale_id,
            "objective": obj,
            "paradigm_display": _paradigm_display(obj),
            "panmodal_input": in_mode,
            "panmodal_output": out_mode,
            "cond_drop_prob": _round_opt(rs.get("cond_drop_prob"), 3),
            "status": str(rec.get("status", "unknown")),
            "epoch_done": int(fe.get("epoch") or rs.get("max_epochs") or 0),
            "P_core": pb.get("n_params_core"),
            "P_total": pb.get("n_params_total"),
            "E_gen": _round_opt(wd.get("E_gen"), 3),
            "E_mem": _round_opt(wd.get("E_mem"), 3),
            "W": _round_opt(wd.get("W"), 3),
            "H_train": _round_opt(tt.get("H_train")),
            "H_unseen_homolog": _round_opt(tt.get("H_unseen_homolog")),
            "H_unseen_fold": _round_opt(tt.get("H_unseen_fold")),
            "H_unseen_fold_cal": _round_opt(tt.get("H_unseen_fold_cal")),
            "Delta_cal": _round_opt(_extract_delta_cal_strict(tt)),
            "delta_h_univ_cal": _round_opt(tt.get("delta_h_univ_cal")),
            "delta_h_spec": _round_opt(tt.get("delta_h_spec")),
            "delta_h_res": _round_opt(tt.get("delta_h_res")),
            "unseen_fold_b_ext_null": _round_opt(b_uf_null),
            "unseen_fold_b_ext_null_cal": _round_opt(b_uf_null_cal),
            "unseen_fold_b_ext_shuf": _round_opt(b_uf_shuf),
            "unseen_fold_Delta_cal_cond": _round_opt(b_uf.get("Delta_cal_cond")),
            "unseen_fold_Delta_cal_null": _round_opt(b_uf.get("Delta_cal_null")),
            "unseen_fold_H_cond_cal": _round_opt(b_uf.get("H_cond_cal")),
            "unseen_fold_H_null_cal": _round_opt(b_uf.get("H_null_cal")),
            "unseen_homolog_b_ext_null": _round_opt(b_uh_null),
            "unseen_homolog_b_ext_shuf": _round_opt(b_uh_shuf),
            "homolog_minus_unseen_fold_b_ext_null": (
                _round_opt(b_uh_null - b_uf_null)
                if (b_uh_null is not None and b_uf_null is not None)
                else None
            ),
            "output_chain_rule": (
                {
                    "H_S_bits": _round_opt(ocr.get("H_S_bits")),
                    "H_Z1_given_S_bits": _round_opt(ocr.get("H_Z1_given_S_bits")),
                    "H_MSA_given_S_bits": _round_opt(ocr.get("H_MSA_given_S_bits")),
                    "H_Env_given_S_bits": _round_opt(ocr.get("H_Env_given_S_bits")),
                    "delta_h_S_bits": _round_opt(ocr.get("delta_h_S_bits")),
                    "delta_h_Z1_given_S_bits": _round_opt(ocr.get("delta_h_Z1_given_S_bits")),
                    "delta_h_MSA_given_S_bits": _round_opt(ocr.get("delta_h_MSA_given_S_bits")),
                    "delta_h_Env_given_S_bits_per_seq": _round_opt(
                        ocr.get("delta_h_Env_given_S_bits_per_seq")
                    ),
                    "delta_h_total_chain_bits": _round_opt(ocr.get("delta_h_total_chain_bits")),
                    "flow_geometry_recon_r2": _round_opt(ocr.get("flow_geometry_recon_r2")),
                    "flow_geometry_recon_rmse": _round_opt(ocr.get("flow_geometry_recon_rmse")),
                }
                if ocr
                else None
            ),
        }
        runs_out.append(row)
        by_key[(scale_id, obj, in_mode, out_mode)] = row

    runs_out.sort(
        key=lambda r: (
            r["experiment_group"],
            SCALE_ORDER.index(r["scale_id"]) if r["scale_id"] in SCALE_ORDER else 99,
            OBJ_ORDER.index(r["objective"]) if r["objective"] in OBJ_ORDER else 99,
            r["panmodal_input"],
            r["panmodal_output"],
        )
    )

    # 1. Input-axis b_ext summary (out == "s" across star matrix, plus pooled by panmodal_input)
    by_input_mode: dict[str, Any] = {}
    all_inputs = sorted({r["panmodal_input"] for r in runs_out if r["panmodal_input"] != "none"})
    for in_m in all_inputs:
        matched = [r for r in runs_out if r["panmodal_input"] == in_m]
        seq_out = [r for r in matched if r["panmodal_output"] == "s"]
        by_obj: dict[str, Any] = {}
        for obj in OBJ_ORDER:
            sub = [r for r in matched if r["objective"] == obj]
            if not sub:
                continue
            by_obj[obj] = {
                "n_runs": len(sub),
                "mean_unseen_fold_b_ext_null_cal": _mean_opt(
                    [r["unseen_fold_b_ext_null_cal"] for r in sub]
                ),
                "mean_unseen_fold_b_ext_null_raw": _mean_opt(
                    [r["unseen_fold_b_ext_null"] for r in sub]
                ),
                "mean_unseen_fold_b_ext_shuf": _mean_opt(
                    [r["unseen_fold_b_ext_shuf"] for r in sub]
                ),
                "mean_unseen_homolog_b_ext_null_raw": _mean_opt(
                    [r["unseen_homolog_b_ext_null"] for r in sub]
                ),
                "mean_Delta_cal_cond": _mean_opt([r["unseen_fold_Delta_cal_cond"] for r in sub]),
                "mean_Delta_cal_null": _mean_opt([r["unseen_fold_Delta_cal_null"] for r in sub]),
            }
        by_input_mode[in_m] = {
            "n_runs_total": len(matched),
            "n_runs_out_s": len(seq_out),
            "mean_unseen_fold_b_ext_null_cal": _mean_opt(
                [r["unseen_fold_b_ext_null_cal"] for r in matched]
            ),
            "mean_unseen_fold_b_ext_shuf": _mean_opt(
                [r["unseen_fold_b_ext_shuf"] for r in matched]
            ),
            "by_objective": by_obj,
        }

    # 2. Continuous vs Discrete 3D quantization recovery (3d_cont vs 3d_disc)
    cont_vs_disc_pairs: list[dict[str, Any]] = []
    for (sc, obj, in_m, out_m), r_cont in sorted(by_key.items()):
        if in_m != "3d_cont":
            continue
        r_disc = by_key.get((sc, obj, "3d_disc", out_m))
        if r_disc is None:
            continue
        c_cal = r_cont["unseen_fold_b_ext_null_cal"]
        d_cal = r_disc["unseen_fold_b_ext_null_cal"]
        c_shuf = r_cont["unseen_fold_b_ext_shuf"]
        d_shuf = r_disc["unseen_fold_b_ext_shuf"]
        c_h = r_cont["unseen_fold_H_cond_cal"]
        d_h = r_disc["unseen_fold_H_cond_cal"]
        cont_vs_disc_pairs.append(
            {
                "scale_id": sc,
                "objective": obj,
                "panmodal_output": out_m,
                "cont_run_id": r_cont["run_id"],
                "disc_run_id": r_disc["run_id"],
                "cont_b_ext_null_cal": c_cal,
                "disc_b_ext_null_cal": d_cal,
                "quantization_recovery_b_ext_null_cal": (
                    _round_opt(c_cal - d_cal) if (c_cal is not None and d_cal is not None) else None
                ),
                "cont_b_ext_shuf": c_shuf,
                "disc_b_ext_shuf": d_shuf,
                "quantization_recovery_b_ext_shuf": (
                    _round_opt(c_shuf - d_shuf)
                    if (c_shuf is not None and d_shuf is not None)
                    else None
                ),
                "cont_H_cond_cal": c_h,
                "disc_H_cond_cal": d_h,
                "delta_H_cond_cal_cont_minus_disc": (
                    _round_opt(c_h - d_h) if (c_h is not None and d_h is not None) else None
                ),
                "cont_Delta_cal": r_cont["Delta_cal"],
                "disc_Delta_cal": r_disc["Delta_cal"],
            }
        )

    # 3. Decoupled flow output vs discrete structure output (s_3d_decoupled_flow vs s_3d)
    flow_vs_disc_out_pairs: list[dict[str, Any]] = []
    for (sc, obj, in_m, out_m), r_flow in sorted(by_key.items()):
        if out_m != "s_3d_decoupled_flow":
            continue
        r_s3d = by_key.get((sc, obj, in_m, "s_3d"))
        ocr_flow = r_flow.get("output_chain_rule") or {}
        ocr_s3d = (r_s3d.get("output_chain_rule") or {}) if r_s3d else {}
        flow_vs_disc_out_pairs.append(
            {
                "scale_id": sc,
                "objective": obj,
                "panmodal_input": in_m,
                "flow_run_id": r_flow["run_id"],
                "s3d_run_id": r_s3d["run_id"] if r_s3d else None,
                "flow_geometry_recon_r2": ocr_flow.get("flow_geometry_recon_r2"),
                "flow_geometry_recon_rmse": ocr_flow.get("flow_geometry_recon_rmse"),
                "flow_Delta_cal": r_flow["Delta_cal"],
                "s3d_Delta_cal": r_s3d["Delta_cal"] if r_s3d else None,
                "delta_Delta_cal_flow_minus_s3d": (
                    _round_opt(r_flow["Delta_cal"] - r_s3d["Delta_cal"])
                    if (
                        r_s3d
                        and r_flow["Delta_cal"] is not None
                        and r_s3d["Delta_cal"] is not None
                    )
                    else None
                ),
                "flow_H_unseen_fold_cal": r_flow["H_unseen_fold_cal"],
                "s3d_H_unseen_fold_cal": r_s3d["H_unseen_fold_cal"] if r_s3d else None,
                "flow_b_ext_null_cal": r_flow["unseen_fold_b_ext_null_cal"],
                "s3d_b_ext_null_cal": r_s3d["unseen_fold_b_ext_null_cal"] if r_s3d else None,
                "flow_delta_h_Z1_given_S": ocr_flow.get("delta_h_Z1_given_S_bits"),
                "s3d_delta_h_Z1_given_S": ocr_s3d.get("delta_h_Z1_given_S_bits"),
            }
        )

    # 4. Output-track conditional bits Delta h(Y | S) vs sequence-only baseline (out=s, in=none)
    output_chain_summary: list[dict[str, Any]] = []
    for (sc, obj, in_m, out_m), r in sorted(by_key.items()):
        if out_m == "s":
            continue
        base_s = by_key.get((sc, obj, in_m, "s"))
        ocr = r.get("output_chain_rule") or {}
        output_chain_summary.append(
            {
                "scale_id": sc,
                "objective": obj,
                "panmodal_input": in_m,
                "panmodal_output": out_m,
                "run_id": r["run_id"],
                "Delta_cal": r["Delta_cal"],
                "baseline_out_s_Delta_cal": base_s["Delta_cal"] if base_s else None,
                "delta_Delta_cal_vs_out_s": (
                    _round_opt(r["Delta_cal"] - base_s["Delta_cal"])
                    if (base_s and r["Delta_cal"] is not None and base_s["Delta_cal"] is not None)
                    else None
                ),
                "delta_h_S_bits": ocr.get("delta_h_S_bits"),
                "delta_h_Z1_given_S_bits": ocr.get("delta_h_Z1_given_S_bits"),
                "delta_h_MSA_given_S_bits": ocr.get("delta_h_MSA_given_S_bits"),
                "delta_h_Env_given_S_bits_per_seq": ocr.get("delta_h_Env_given_S_bits_per_seq"),
                "delta_h_total_chain_bits": ocr.get("delta_h_total_chain_bits"),
                "flow_geometry_recon_r2": ocr.get("flow_geometry_recon_r2"),
            }
        )

    report: dict[str, Any] = {
        "schema": SCHEMA_PANMODAL,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "n_expected": 102,
            "n_runs_total": len(runs_out),
            "n_runs_complete": sum(1 for r in runs_out if r["status"] == "complete"),
            "n_panmodal_star": sum(1 for r in runs_out if r["experiment_group"] == "panmodal_star"),
            "n_panmodal_decoupled": sum(
                1 for r in runs_out if r["experiment_group"] == "panmodal_decoupled"
            ),
            "n_cont_vs_disc_pairs": len(cont_vs_disc_pairs),
            "n_flow_vs_s3d_pairs": len(flow_vs_disc_out_pairs),
        },
        "star_input_b_ext_summary": by_input_mode,
        "continuous_vs_discrete_quantization_recovery": {
            "mean_quantization_recovery_b_ext_null_cal": _mean_opt(
                [p["quantization_recovery_b_ext_null_cal"] for p in cont_vs_disc_pairs]
            ),
            "mean_quantization_recovery_b_ext_shuf": _mean_opt(
                [p["quantization_recovery_b_ext_shuf"] for p in cont_vs_disc_pairs]
            ),
            "by_objective": {
                obj: {
                    "n_pairs": sum(1 for p in cont_vs_disc_pairs if p["objective"] == obj),
                    "mean_recovery_b_ext_null_cal": _mean_opt(
                        [
                            p["quantization_recovery_b_ext_null_cal"]
                            for p in cont_vs_disc_pairs
                            if p["objective"] == obj
                        ]
                    ),
                    "mean_recovery_b_ext_shuf": _mean_opt(
                        [
                            p["quantization_recovery_b_ext_shuf"]
                            for p in cont_vs_disc_pairs
                            if p["objective"] == obj
                        ]
                    ),
                }
                for obj in OBJ_ORDER
                if any(p["objective"] == obj for p in cont_vs_disc_pairs)
            },
            "pairs": cont_vs_disc_pairs,
        },
        "decoupled_flow_vs_discrete_output": {
            "mean_flow_geometry_recon_r2": _mean_opt(
                [p["flow_geometry_recon_r2"] for p in flow_vs_disc_out_pairs]
            ),
            "mean_flow_geometry_recon_rmse": _mean_opt(
                [p["flow_geometry_recon_rmse"] for p in flow_vs_disc_out_pairs]
            ),
            "mean_delta_Delta_cal_flow_minus_s3d": _mean_opt(
                [p["delta_Delta_cal_flow_minus_s3d"] for p in flow_vs_disc_out_pairs]
            ),
            "pairs": flow_vs_disc_out_pairs,
        },
        "output_chain_rule_summary": output_chain_summary,
        "runs": runs_out,
    }
    assert_no_forbidden_infra_strings(report, label=SCHEMA_PANMODAL)
    return report


# ---------------------------------------------------------------------------
# 3. Section 1.3 / 2.1: 30-run Natural Iso-P_total Vocabulary Sweep
# ---------------------------------------------------------------------------


def _extract_probe_peak_final(
    layers: Sequence[Mapping[str, Any]],
    metric_getter: Any,
) -> tuple[float | None, float | None, float | None]:
    vals = [_safe_float(metric_getter(layer)) for layer in layers]
    clean = [v for v in vals if v is not None]
    if not clean:
        return None, None, None
    peak = max(clean)
    final = vals[-1] if vals[-1] is not None else clean[-1]
    return _round_opt(peak), _round_opt(final), _round_opt(final - peak)


def summarize_vocab_natural(runs_dir: Path) -> dict[str, Any]:
    """Summarize all 30/30 natural iso-P_total vocabulary runs vs dense AA20 baseline."""
    raw_receipts = _load_json_files(runs_dir)
    runs_out: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}

    for rec in raw_receipts:
        vocab_id = str(rec.get("vocab_mode") or "unknown")
        obj = _normalize_objective(rec.get("objective"))
        scale_id = str(rec.get("target_scale_id") or rec.get("scale_id") or "unknown")
        pc = rec.get("parameter_counts") or {}
        p_tot = pc.get("n_params_total")
        p_ne = pc.get("n_params_non_embedding")
        p_emb = pc.get("n_params_embedding")
        p_emb_frac = (
            _round_opt(p_emb / p_tot, 4)
            if (p_emb is not None and p_tot and p_tot > 0)
            else None
        )

        milestones = rec.get("milestones") or []
        last = milestones[-1] if milestones else {}
        tt = last.get("three_tier_bits_per_aa") or {}
        ms = last.get("megascale") or {}
        ms_bs = ms.get("by_stratum") or {}
        pg = last.get("proteingym_milestone") or {}

        burial_layers = (last.get("probe_burial_residue") or {}).get("layers") or []
        ct_layers = (last.get("probe_contacts_residue") or {}).get("layers") or []
        b_pk, b_fin, b_er = _extract_probe_peak_final(
            burial_layers, lambda x: x.get("pooled_r2")
        )
        c_pk, c_fin, c_er = _extract_probe_peak_final(
            ct_layers, lambda x: (x.get("long_range_sep_ge_24") or {}).get("auroc")
        )

        aa_seen = _safe_float(last.get("aa_residues_seen"))
        sw_seen = _safe_float(last.get("subword_tokens_seen"))
        comp_ratio = (
            _round_opt(aa_seen / sw_seen, 4) if (aa_seen and sw_seen and sw_seen > 0) else None
        )

        row: dict[str, Any] = {
            "run_id": str(rec.get("run_id", "")),
            "vocab_id": vocab_id,
            "objective": obj,
            "paradigm_display": _paradigm_display(obj),
            "scale_id": scale_id,
            "status": str(rec.get("status", "unknown")),
            "epoch_done": int(last.get("epoch") or rec.get("max_epochs") or 0),
            "input_vocab_size": rec.get("input_vocab_size"),
            "output_vocab_size": rec.get("output_vocab_size"),
            "P_total": p_tot,
            "P_non_emb": p_ne,
            "P_emb_frac": p_emb_frac,
            "compression_ratio_aa_per_tok": comp_ratio,
            "H_train": _round_opt(tt.get("H_train")),
            "H_unseen_homolog": _round_opt(tt.get("H_unseen_homolog")),
            "H_unseen_fold": _round_opt(tt.get("H_unseen_fold")),
            "H_unseen_fold_cal": _round_opt(_extract_h_uf_cal_strict(tt)),
            "Delta_cal": _round_opt(_extract_delta_cal_strict(tt)),
            "delta_h_univ": _round_opt(tt.get("delta_h_univ")),
            "delta_h_univ_cal": _round_opt(tt.get("delta_h_univ_cal")),
            "delta_h_spec": _round_opt(tt.get("delta_h_spec")),
            "delta_h_res": _round_opt(tt.get("delta_h_res")),
            "MegaScale_overall": _round_opt(ms.get("overall_spearman_mean")),
            "MegaScale_unseen_fold": _round_opt(
                (ms_bs.get("unseen_fold_natural") or {}).get("spearman_mean")
            ),
            "PG_milestone": _round_opt(pg.get("assay_mean_spearman")),
            "burial_peak_r2": b_pk,
            "burial_final_r2": b_fin,
            "burial_erasure": b_er,
            "contacts_lr_peak_auroc": c_pk,
            "contacts_lr_final_auroc": c_fin,
            "contacts_lr_erasure": c_er,
        }
        runs_out.append(row)
        by_key[(scale_id, obj, vocab_id)] = row

    runs_out.sort(
        key=lambda r: (
            SCALE_ORDER.index(r["scale_id"]) if r["scale_id"] in SCALE_ORDER else 99,
            OBJ_ORDER.index(r["objective"]) if r["objective"] in OBJ_ORDER else 99,
            VOCAB_ORDER.index(r["vocab_id"]) if r["vocab_id"] in VOCAB_ORDER else 99,
        )
    )

    matched_vs_aa20: list[dict[str, Any]] = []
    for (sc, obj, vid), r in sorted(by_key.items()):
        if vid == "aa20":
            continue
        base = by_key.get((sc, obj, "aa20"))
        if base is None:
            continue

        def _diff(field: str) -> float | None:
            a, b = r.get(field), base.get(field)
            return _round_opt(a - b) if (a is not None and b is not None) else None

        matched_vs_aa20.append(
            {
                "scale_id": sc,
                "objective": obj,
                "vocab_id": vid,
                "delta_H_unseen_fold_cal": _diff("H_unseen_fold_cal"),
                "delta_delta_h_univ_cal": _diff("delta_h_univ_cal"),
                "delta_Delta_cal": _diff("Delta_cal"),
                "delta_MegaScale_unseen_fold": _diff("MegaScale_unseen_fold"),
                "delta_PG_milestone": _diff("PG_milestone"),
                "delta_burial_final_r2": _diff("burial_final_r2"),
                "delta_contacts_lr_final_auroc": _diff("contacts_lr_final_auroc"),
            }
        )

    by_vocab: dict[str, Any] = {}
    for vid in VOCAB_ORDER:
        vrows = [r for r in runs_out if r["vocab_id"] == vid]
        if not vrows:
            continue
        vdeltas = [d for d in matched_vs_aa20 if d["vocab_id"] == vid]
        by_vocab[vid] = {
            "n_runs": len(vrows),
            "n_complete": sum(1 for r in vrows if r["status"] == "complete"),
            "mean_P_emb_frac": _mean_opt([r["P_emb_frac"] for r in vrows], 4),
            "mean_compression_ratio": _mean_opt(
                [r["compression_ratio_aa_per_tok"] for r in vrows], 4
            ),
            "mean_H_unseen_fold_cal": _mean_opt([r["H_unseen_fold_cal"] for r in vrows]),
            "mean_delta_h_univ_cal": _mean_opt([r["delta_h_univ_cal"] for r in vrows]),
            "mean_Delta_cal": _mean_opt([r["Delta_cal"] for r in vrows]),
            "mean_Delta_cal_mlm_mdm": _mean_opt(
                [r["Delta_cal"] for r in vrows if r["objective"] in {"mlm_15", "mdm"}]
            ),
            "mean_delta_h_univ_cal_mlm_mdm": _mean_opt(
                [r["delta_h_univ_cal"] for r in vrows if r["objective"] in {"mlm_15", "mdm"}]
            ),
            "mean_burial_final_r2": _mean_opt([r["burial_final_r2"] for r in vrows]),
            "mean_contacts_lr_final_auroc": _mean_opt(
                [r["contacts_lr_final_auroc"] for r in vrows]
            ),
            "mean_delta_vs_aa20": (
                {
                    "delta_delta_h_univ_cal": _mean_opt(
                        [d["delta_delta_h_univ_cal"] for d in vdeltas]
                    ),
                    "delta_Delta_cal": _mean_opt([d["delta_Delta_cal"] for d in vdeltas]),
                    "delta_burial_final_r2": _mean_opt(
                        [d["delta_burial_final_r2"] for d in vdeltas]
                    ),
                    "delta_contacts_lr_final_auroc": _mean_opt(
                        [d["delta_contacts_lr_final_auroc"] for d in vdeltas]
                    ),
                }
                if vdeltas
                else None
            ),
        }

    report: dict[str, Any] = {
        "schema": SCHEMA_VOCAB_NATURAL,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "n_expected": 30,
            "n_runs_total": len(runs_out),
            "n_runs_complete": sum(1 for r in runs_out if r["status"] == "complete"),
            "n_vocabs": len(by_vocab),
        },
        "by_vocab": by_vocab,
        "matched_vs_aa20_baseline": matched_vs_aa20,
        "runs": runs_out,
    }
    assert_no_forbidden_infra_strings(report, label=SCHEMA_VOCAB_NATURAL)
    return report


# ---------------------------------------------------------------------------
# 4. Section 2.1: 240M UniRef50 Scaling Summary (n_expected=9 core matrix)
# ---------------------------------------------------------------------------


def summarize_uniref50_240m(
    runs_dir: Path,
    preregistered_forecast_path: Path | None = None,
) -> dict[str, Any]:
    """Summarize 240M UniRef50 scaling runs (n_expected=9 for 35m/150m/650m x 3 objectives)."""
    raw_receipts = _load_json_files(runs_dir)
    core_runs: list[dict[str, Any]] = []
    aux_runs: list[dict[str, Any]] = []

    for rec in raw_receipts:
        scale_id = str(rec.get("scale_id") or "unknown").lower()
        obj = _normalize_objective(rec.get("objective"))
        pc = rec.get("parameter_counts") or {}
        rs = rec.get("run_spec") or {}
        milestones = [_extract_stage2_milestone(m) for m in (rec.get("milestones") or [])]
        milestones.sort(key=lambda x: x["epoch"])
        final = milestones[-1] if milestones else {}

        row: dict[str, Any] = {
            "run_id": str(rec.get("run_id", "")),
            "scale_id": scale_id,
            "objective": obj,
            "objective_raw": rec.get("objective"),
            "paradigm_display": _paradigm_display(obj),
            "is_core_scale": scale_id in UNIREF50_CORE_SCALES,
            "status": str(rec.get("status", "unknown")),
            "epoch_done": int(rec.get("epoch_done") or final.get("epoch") or 0),
            "max_epochs": rs.get("max_epochs"),
            "P_non_emb": pc.get("n_params_non_embedding"),
            "P_total": pc.get("n_params_total"),
            "H_train": final.get("H_train"),
            "H_unseen_homolog": final.get("H_unseen_homolog"),
            "H_unseen_fold": final.get("H_unseen_fold"),
            "H_unseen_fold_cal": final.get("H_unseen_fold_cal"),
            "Delta_cal": final.get("Delta_cal"),
            "delta_h_univ": final.get("delta_h_univ"),
            "delta_h_univ_cal": final.get("delta_h_univ_cal"),
            "delta_h_spec": final.get("delta_h_spec"),
            "delta_h_res": final.get("delta_h_res"),
            "PG_full": final.get("PG_full"),
            "PG_full_cluster": final.get("PG_full_cluster"),
            "PG_milestone": final.get("PG_milestone"),
            "MegaScale_overall": final.get("MegaScale_overall"),
            "MegaScale_unseen_fold": final.get("MegaScale_unseen_fold"),
            "LR_AUROC": final.get("LR_AUROC"),
            "LR_P_at_L": final.get("LR_P_at_L"),
            "n_milestones": len(milestones),
            "milestone_trajectory": [
                {
                    "epoch": m["epoch"],
                    "H_train": m["H_train"],
                    "H_unseen_fold_cal": m["H_unseen_fold_cal"],
                    "Delta_cal": m["Delta_cal"],
                    "delta_h_univ_cal": m["delta_h_univ_cal"],
                    "delta_h_res": m["delta_h_res"],
                    "PG_full": m["PG_full"],
                    "PG_milestone": m["PG_milestone"],
                    "MegaScale_unseen_fold": m["MegaScale_unseen_fold"],
                    "LR_AUROC": m["LR_AUROC"],
                }
                for m in milestones
            ],
        }
        if row["is_core_scale"]:
            core_runs.append(row)
        else:
            aux_runs.append(row)

    def _sort_key(r: Mapping[str, Any]) -> tuple[int, int, str]:
        return (
            SCALE_ORDER.index(r["scale_id"]) if r["scale_id"] in SCALE_ORDER else 99,
            OBJ_ORDER.index(r["objective"]) if r["objective"] in OBJ_ORDER else 99,
            str(r["run_id"]),
        )

    core_runs.sort(key=_sort_key)
    aux_runs.sort(key=_sort_key)

    by_scale: dict[str, Any] = {}
    for sc in UNIREF50_CORE_SCALES:
        sc_rows = [r for r in core_runs if r["scale_id"] == sc]
        by_scale[sc] = {
            "n_expected": 3,
            "n_present": len(sc_rows),
            "n_complete": sum(1 for r in sc_rows if r["status"] == "complete"),
            "by_objective": {
                r["objective"]: {
                    "status": r["status"],
                    "epoch_done": r["epoch_done"],
                    "max_epochs": r["max_epochs"],
                    "H_train": r["H_train"],
                    "H_unseen_fold_cal": r["H_unseen_fold_cal"],
                    "Delta_cal": r["Delta_cal"],
                    "delta_h_univ_cal": r["delta_h_univ_cal"],
                    "delta_h_res": r["delta_h_res"],
                    "PG_full": r["PG_full"],
                    "MegaScale_unseen_fold": r["MegaScale_unseen_fold"],
                    "LR_AUROC": r["LR_AUROC"],
                }
                for r in sc_rows
            },
        }

    prereg_info: dict[str, Any] | None = None
    if preregistered_forecast_path is not None and preregistered_forecast_path.is_file():
        pf = load_infosd_json(preregistered_forecast_path)
        prereg_info = {
            "forecast_schema": pf.get("schema"),
            "forecast_status": pf.get("status"),
            "n_predictions": len(pf.get("predictions") or []),
        }

    report: dict[str, Any] = {
        "schema": SCHEMA_UNIREF50_240M,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "n_expected": 9,
            "n_core_present": len(core_runs),
            "n_core_complete": sum(1 for r in core_runs if r["status"] == "complete"),
            "n_core_in_progress": sum(1 for r in core_runs if r["status"] != "complete"),
            "n_auxiliary_present": len(aux_runs),
        },
        "by_scale": by_scale,
        "preregistered_forecast_reference": prereg_info,
        "runs": core_runs,
        "auxiliary_runs": aux_runs,
    }
    assert_no_forbidden_infra_strings(report, label=SCHEMA_UNIREF50_240M)
    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--d5m-runs-dir",
        type=Path,
        default=REPO_ROOT / "output/p2_m4096/runs",
        help="Directory holding the 21/21 D=5M M in [64..4096] 8M run receipts.",
    )
    p.add_argument(
        "--phase-diagram-runs-dir",
        type=Path,
        default=REPO_ROOT / "output/canonical/s2_1_natural_seq/phase_diagram_63/runs",
        help="Directory holding the 42/42 D in {25M, 100M} phase-diagram run receipts.",
    )
    p.add_argument(
        "--panmodal-runs-dir",
        type=Path,
        default=REPO_ROOT / "output/canonical/s2_2_natural_multimodal/panmodal_star_and_decoupled/runs",
        help="Directory holding the 102/102 pan-modal star & decoupled run receipts.",
    )
    p.add_argument(
        "--vocab-natural-runs-dir",
        type=Path,
        default=REPO_ROOT / "output/vocab_natural/runs",
        help="Directory holding the 30/30 natural iso-P_total vocabulary run receipts.",
    )
    p.add_argument(
        "--uniref50-240m-runs-dir",
        type=Path,
        default=REPO_ROOT / "output/p2_uniref50_240m/runs",
        help="Directory holding the 240M UniRef50 scaling run receipts.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results/extensions/supply_demand_phase2_20261128",
        help="Output directory for the four summary JSONs (+ .sha256).",
    )
    p.add_argument(
        "--true-unseen-fold-comparison-json",
        type=Path,
        default=REPO_ROOT
        / "output/canonical/s2_1_natural_seq/phase_diagram_63/s2_1_true_unseen_fold_comparison_summary.json",
        help="Optional side-by-side true_unseen_fold comparison summary JSON for s2_1.",
    )
    p.add_argument(
        "--git-commit",
        type=str,
        default=None,
        help="Explicit git commit SHA (defaults to git rev-parse HEAD).",
    )
    p.add_argument(
        "--only-phase-diagram",
        action="store_true",
        help="Write only s2_1_phase_diagram_63_summary.json (+ .sha256).",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    phase_diagram_report = summarize_phase_diagram_63(
        args.d5m_runs_dir,
        args.phase_diagram_runs_dir,
        true_unseen_fold_comparison_path=args.true_unseen_fold_comparison_json,
        git_commit=args.git_commit,
    )
    outputs: list[tuple[str, dict[str, Any]]] = [
        ("s2_1_phase_diagram_63_summary.json", phase_diagram_report),
    ]
    if not args.only_phase_diagram:
        panmodal_report = summarize_panmodal_star_and_decoupled(args.panmodal_runs_dir)
        vocab_report = summarize_vocab_natural(args.vocab_natural_runs_dir)
        prereg_path = args.out_dir / "preregistered_eq4b_uniref50_240m_forecast.json"
        u50_report = summarize_uniref50_240m(
            args.uniref50_240m_runs_dir,
            preregistered_forecast_path=prereg_path if prereg_path.is_file() else None,
        )
        outputs.extend(
            [
                ("s2_2_panmodal_star_and_decoupled_summary.json", panmodal_report),
                ("vocab_natural_summary.json", vocab_report),
                ("uniref50_240m_scaling_summary.json", u50_report),
            ]
        )
    manifest: dict[str, Any] = {}
    for fname, payload in outputs:
        out_path = args.out_dir / fname
        digest = write_json_with_sha256(out_path, payload)
        manifest[fname] = {
            "path": str(out_path),
            "size_bytes": out_path.stat().st_size,
            "sha256": digest,
            "counts": payload["counts"],
        }

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
