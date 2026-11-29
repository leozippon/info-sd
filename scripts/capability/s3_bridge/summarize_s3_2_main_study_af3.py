#!/usr/bin/env python3
"""Section 3.2 Main-Study Full AlphaFold 3 Re-Evaluation: Join & Summarize Completed Shards.

Joins all completed AF3 single-sequence confidence receipts (both pre-existing caches in
``already_scored_af3_cache.jsonl`` and newly folded shard outputs under ``af3/shard_*/af3_scores*.jsonl``)
back onto every provenance row in ``provenance_index.jsonl.gz`` by exact ``sequence_sha256``.
Computes per-(rung, task), per-pool, and per-model AF3 foldability metrics and exact
AF3 vs legacy ESMFold2 concordance (Spearman rho, Pearson r, mean delta, pass-rate agreement).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.supply_demand.corpus import atomic_write_json_with_sha256
from src.capability.supply_demand.generation_eval import (
    CONFIDENT_MIN_PLDDT,
    CONFIDENT_MIN_PTM,
    REGULAR_SEQUENCE_MIN_H_BITS,
)

S3_2_SUMMARY_SCHEMA = "s3_2_main_study_af3_summary_v1"


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_corr(x: Sequence[float], y: Sequence[float]) -> tuple[float | None, float | None]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    if int(mask.sum()) < 3:
        return None, None
    if float(np.std(xa[mask])) == 0.0 or float(np.std(ya[mask])) == 0.0:
        return 0.0, 0.0
    sr = float(spearmanr(xa[mask], ya[mask]).statistic)
    pr = float(pearsonr(xa[mask], ya[mask]).statistic)
    return (sr if math.isfinite(sr) else None), (pr if math.isfinite(pr) else None)


def _load_all_af3_scores_for_bundle(bundle_dir: Path, extra_dirs: Sequence[Path] = ()) -> dict[str, dict[str, Any]]:
    by_sha: dict[str, dict[str, Any]] = {}
    candidates: list[Path] = []
    cached = bundle_dir / "already_scored_af3_cache.jsonl"
    if cached.is_file():
        candidates.append(cached)
    af3_dir = bundle_dir / "af3"
    if af3_dir.is_dir():
        candidates.extend(sorted(af3_dir.rglob("af3_scores*.jsonl")))
    for ed in extra_dirs:
        if ed.is_file():
            candidates.append(ed)
        elif ed.is_dir():
            candidates.extend(sorted(ed.rglob("af3_scores*.jsonl")))

    for fp in candidates:
        with fp.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sha = str(doc.get("sequence_sha256") or "").strip().lower()
                plddt = doc.get("plddt") if doc.get("plddt") is not None else doc.get("mean_atom_plddt")
                ptm = doc.get("ptm")
                if len(sha) != 64 or plddt is None or ptm is None:
                    continue
                plddt_f = float(plddt)
                ptm_f = float(ptm)
                if not (math.isfinite(plddt_f) and math.isfinite(ptm_f)):
                    continue
                by_sha[sha] = {
                    "plddt": plddt_f,
                    "mean_ca_plddt": float(doc["mean_ca_plddt"]) if doc.get("mean_ca_plddt") is not None else plddt_f,
                    "ptm": ptm_f,
                    "ranking_score": float(doc["ranking_score"]) if doc.get("ranking_score") is not None else ptm_f,
                    "fraction_disordered": (
                        float(doc["fraction_disordered"]) if doc.get("fraction_disordered") is not None else None
                    ),
                    "has_clash": doc.get("has_clash"),
                }
    return by_sha


def _aggregate_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(rows)
    scored = [r for r in rows if r.get("af3_plddt") is not None and r.get("af3_ptm") is not None]
    n_scored = len(scored)
    if n_scored == 0:
        return {
            "n_total": n_total,
            "n_af3_scored": 0,
            "af3_coverage": 0.0,
        }

    plddts = np.asarray([float(r["af3_plddt"]) for r in scored], dtype=np.float64)
    ptms = np.asarray([float(r["af3_ptm"]) for r in scored], dtype=np.float64)
    h_seqs = np.asarray([float(r.get("H_seq", 4.0)) for r in scored], dtype=np.float64)
    conf_pass = (plddts >= CONFIDENT_MIN_PLDDT) & (ptms >= CONFIDENT_MIN_PTM)
    reg_pass = conf_pass & (h_seqs >= REGULAR_SEQUENCE_MIN_H_BITS)

    out: dict[str, Any] = {
        "n_total": n_total,
        "n_af3_scored": n_scored,
        "af3_coverage": round(n_scored / max(1, n_total), 6),
        "af3_plddt_mean": float(np.mean(plddts)),
        "af3_plddt_median": float(np.median(plddts)),
        "af3_ptm_mean": float(np.mean(ptms)),
        "af3_ptm_median": float(np.median(ptms)),
        "af3_confident_pass_rate": float(np.mean(conf_pass)),
        "af3_regular_confident_pass_rate": float(np.mean(reg_pass)),
    }

    # Concordance against legacy ESMFold2 where both exist
    both_plddt = [
        (float(r["af3_plddt"]), float(r["legacy_esmfold_plddt"]))
        for r in scored
        if r.get("legacy_esmfold_plddt") is not None
    ]
    both_ptm = [
        (float(r["af3_ptm"]), float(r["legacy_esmfold_ptm"]))
        for r in scored
        if r.get("legacy_esmfold_ptm") is not None
    ]
    both_pass = [
        (
            bool(float(r["af3_plddt"]) >= CONFIDENT_MIN_PLDDT and float(r["af3_ptm"]) >= CONFIDENT_MIN_PTM),
            bool(
                float(r["legacy_esmfold_plddt"]) >= CONFIDENT_MIN_PLDDT
                and float(r["legacy_esmfold_ptm"]) >= CONFIDENT_MIN_PTM
            ),
        )
        for r in scored
        if r.get("legacy_esmfold_plddt") is not None and r.get("legacy_esmfold_ptm") is not None
    ]

    if both_plddt:
        ax = [a for a, _ in both_plddt]
        ex = [e for _, e in both_plddt]
        sr, pr = _safe_corr(ax, ex)
        out["esmfold2_concordance_plddt"] = {
            "n_paired": len(both_plddt),
            "spearman_rho": sr,
            "pearson_r": pr,
            "mean_af3_minus_esmfold2": float(np.mean(np.asarray(ax) - np.asarray(ex))),
            "mae": float(np.mean(np.abs(np.asarray(ax) - np.asarray(ex)))),
            "legacy_esmfold2_plddt_mean": float(np.mean(ex)),
        }
    if both_ptm:
        ax = [a for a, _ in both_ptm]
        ex = [e for _, e in both_ptm]
        sr, pr = _safe_corr(ax, ex)
        out["esmfold2_concordance_ptm"] = {
            "n_paired": len(both_ptm),
            "spearman_rho": sr,
            "pearson_r": pr,
            "mean_af3_minus_esmfold2": float(np.mean(np.asarray(ax) - np.asarray(ex))),
            "mae": float(np.mean(np.abs(np.asarray(ax) - np.asarray(ex)))),
            "legacy_esmfold2_ptm_mean": float(np.mean(ex)),
        }
    if both_pass:
        a_pass = np.asarray([a for a, _ in both_pass], dtype=bool)
        e_pass = np.asarray([e for _, e in both_pass], dtype=bool)
        out["esmfold2_pass_rate_comparison"] = {
            "n_paired": len(both_pass),
            "af3_pass_rate": float(np.mean(a_pass)),
            "legacy_esmfold2_pass_rate": float(np.mean(e_pass)),
            "exact_agreement_rate": float(np.mean(a_pass == e_pass)),
            "esmfold2_false_positive_rate_vs_af3": float(np.mean(e_pass & (~a_pass))),
            "af3_rescued_rate_over_esmfold2": float(np.mean(a_pass & (~e_pass))),
        }
    return out


def summarize_s3_2_main_study_af3(
    *,
    bundle_dir: Path,
    out_json: Path,
    results_out_json: Path | None = None,
    extra_af3_dirs: Sequence[Path] = (),
    write_joined_jsonl_gz: bool = True,
) -> dict[str, Any]:
    """Join completed AF3 scores onto provenance records and emit full Section 3.2 summary."""
    t0 = time.perf_counter()
    prov_path = bundle_dir / "provenance_index.jsonl.gz"
    if not prov_path.is_file():
        raise FileNotFoundError(f"Missing provenance index: {prov_path}")

    af3_by_sha = _load_all_af3_scores_for_bundle(bundle_dir, extra_dirs=extra_af3_dirs)

    by_rung_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_model_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_rows: list[dict[str, Any]] = []

    joined_path = bundle_dir / "provenance_joined_af3.jsonl.gz"
    joined_fh = gzip.open(joined_path, "wt", encoding="utf-8", compresslevel=6) if write_joined_jsonl_gz else None
    try:
        with gzip.open(prov_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                sha = rec["sequence_sha256"]
                hit = af3_by_sha.get(sha)
                if hit is not None:
                    rec["af3_plddt"] = hit["plddt"]
                    rec["af3_mean_ca_plddt"] = hit["mean_ca_plddt"]
                    rec["af3_ptm"] = hit["ptm"]
                    rec["af3_ranking_score"] = hit["ranking_score"]
                    rec["af3_fraction_disordered"] = hit["fraction_disordered"]
                    rec["af3_has_clash"] = hit["has_clash"]
                else:
                    rec["af3_plddt"] = None
                    rec["af3_ptm"] = None
                if joined_fh is not None:
                    joined_fh.write(json.dumps(rec, separators=(",", ":"), sort_keys=True) + "\n")
                all_rows.append(rec)
                by_rung_task[f"{rec['rung']}__{rec['task']}"].append(rec)
                by_pool[rec["pool_id"]].append(rec)
                by_model_task[f"{rec['task']}__{rec['model_id']}"].append(rec)
    finally:
        if joined_fh is not None:
            joined_fh.close()

    unique_shas = {r["sequence_sha256"] for r in all_rows}
    unique_scored = sum(1 for s in unique_shas if s in af3_by_sha)

    summary = {
        "schema": S3_2_SUMMARY_SCHEMA,
        "generated_utc": _now_utc(),
        "counts": {
            "n_total_records": len(all_rows),
            "n_records_af3_scored": sum(1 for r in all_rows if r["af3_plddt"] is not None),
            "n_unique_sequences": len(unique_shas),
            "n_unique_af3_scored": unique_scored,
            "unique_af3_coverage": round(unique_scored / max(1, len(unique_shas)), 6),
        },
        "overall": _aggregate_group(all_rows),
        "by_rung_and_task": {k: _aggregate_group(v) for k, v in sorted(by_rung_task.items())},
        "by_pool": {k: _aggregate_group(v) for k, v in sorted(by_pool.items())},
        "by_task_and_model": {k: _aggregate_group(v) for k, v in sorted(by_model_task.items())},
        "wall_sec": round(time.perf_counter() - t0, 2),
    }

    digest = atomic_write_json_with_sha256(out_json, summary)
    print(
        f"[summarize_s3_2] Done in {summary['wall_sec']:.1f}s: "
        f"unique_scored={unique_scored:,}/{len(unique_shas):,} "
        f"({100.0 * summary['counts']['unique_af3_coverage']:.2f}%) -> {out_json} (sha256={digest[:16]}...)",
        flush=True,
    )
    if results_out_json is not None:
        atomic_write_json_with_sha256(results_out_json, summary)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Summarize completed Section 3.2 Main-Study AF3 re-evaluation shards.")
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("/Data/lzp/plm-capability-boundaries/output/canonical/s3_2_main_study_af3"),
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=Path("/Data/lzp/plm-capability-boundaries/output/canonical/s3_2_main_study_af3/s3_2_main_study_af3_summary.json"),
    )
    p.add_argument("--results-out-json", type=Path, default=None)
    p.add_argument("--extra-af3-dir", type=Path, action="append", default=[])
    p.add_argument("--no-joined-jsonl", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summarize_s3_2_main_study_af3(
        bundle_dir=args.bundle_dir,
        out_json=args.out_json,
        results_out_json=args.results_out_json,
        extra_af3_dirs=args.extra_af3_dir,
        write_joined_jsonl_gz=not args.no_joined_jsonl,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
