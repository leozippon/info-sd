#!/usr/bin/env python3
"""Aggregate and summarize 1.5 Engram, 1.6 Looped, & 1.7 Residual/Routing campaign receipts."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.architectures import (
    ARCH_RUN_RECEIPT_SCHEMA,
    assert_no_forbidden_infra_strings,
)
from src.capability.supply_demand.corpus import atomic_write_json_with_sha256

SUMMARY_SCHEMA = "s1_architecture_suite_summary"
DEFAULT_CANONICAL_ROOT = Path("/Data/lzp/plm-capability-boundaries/output/canonical")


def _estimate_onset_epochs(milestones: list[dict[str, Any]], pool_type: str) -> dict[str, float | None]:
    """Estimate E_gen (50% peak universal bits) and E_mem (residual > 0.05 bits/res) from milestones."""
    if not milestones:
        return {"E_gen": None, "E_mem": None, "generalization_window_W": None}

    sorted_ms = sorted(milestones, key=lambda m: int(m.get("epoch", 0)))
    if pool_type == "pure_random":
        e_mem: float | None = None
        for m in sorted_ms:
            bpp = float(m.get("c_eff_core", 0.0) or 0.0)
            if bpp >= 0.05:
                e_mem = float(m["epoch"])
                break
        return {"E_gen": None, "E_mem": e_mem, "generalization_window_W": None}

    peak_univ = max(float(m.get("delta_h_univ_cal", m.get("delta_h_univ", 0.0)) or 0.0) for m in sorted_ms)
    e_gen: float | None = None
    if peak_univ > 0.02:
        thresh = 0.5 * peak_univ
        for m in sorted_ms:
            val = float(m.get("delta_h_univ_cal", m.get("delta_h_univ", 0.0)) or 0.0)
            if val >= thresh:
                e_gen = float(m["epoch"])
                break

    e_mem_s: float | None = None
    for m in sorted_ms:
        dh_res = float(m.get("delta_h_res", 0.0) or 0.0)
        if dh_res >= 0.05:
            e_mem_s = float(m["epoch"])
            break

    w_ratio = (
        float(e_mem_s / e_gen)
        if (e_gen is not None and e_gen > 0.0 and e_mem_s is not None)
        else None
    )
    return {"E_gen": e_gen, "E_mem": e_mem_s, "generalization_window_W": w_ratio}


def summarize_architecture_receipts(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize completed architecture receipts and compute matched deltas vs dense baselines."""
    rows: list[dict[str, Any]] = []
    dense_lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for rec in sorted(receipts, key=lambda r: str(r.get("run_id", ""))):
        if rec.get("schema") != ARCH_RUN_RECEIPT_SCHEMA or rec.get("status") != "complete":
            continue
        arch = rec.get("architecture") or {}
        run_spec = rec.get("run_spec") or {}
        arch_id = str(arch.get("arch_id", "unknown"))
        family = str(arch.get("family", "unknown"))
        scale_id = str(arch.get("scale_id", "unknown"))
        pool_type = str(rec.get("pool_type", "unknown"))
        obj = str(rec.get("objective", "unknown"))
        optimizer = str(run_spec.get("optimizer", "muon"))
        p_counts = rec.get("parameter_counts") or {}
        fe = rec.get("final_eval") or {}
        ms = list(rec.get("milestones") or [])
        onsets = _estimate_onset_epochs(ms, pool_type=pool_type)

        probes = fe.get("layerwise_probes") or {}
        mh = probes.get("multihop") or {}
        burial = probes.get("burial") or {}
        lr_ct = (
            probes.get("long_range_contacts")
            or probes.get("long_range_contacts_sep_ge_24")
            or {}
        )
        arch_diag = fe.get("arch_diagnostics") or {}
        attnres_diag = arch_diag.get("attnres")

        row: dict[str, Any] = {
            "run_id": str(rec["run_id"]),
            "pool_type": pool_type,
            "family": family,
            "arch_id": arch_id,
            "scale_id": scale_id,
            "objective": obj,
            "optimizer": optimizer,
            "paradigm_display": rec.get("paradigm_display"),
            "epochs_completed": int(rec.get("epochs_completed", 0)),
            "P_core": int(p_counts.get("n_params_core", 0)),
            "P_active_core": int(p_counts.get("n_params_active_core", 0)),
            "P_engram": int(p_counts.get("n_params_sparse_engram", 0)),
            "P_sparse_moe": int(p_counts.get("n_params_sparse_moe", 0)),
            "P_total": int(p_counts.get("n_params_non_embedding_total", 0)),
            "c_eff_core": fe.get("c_eff_core"),
            "c_eff_active_core": fe.get("c_eff_active_core"),
            "c_eff_total": fe.get("c_eff_total"),
            "H_unseen_fold": fe.get("H_unseen_fold"),
            "H_unseen_fold_cal": fe.get("H_unseen_fold_cal"),
            "Delta_cal": fe.get("Delta_cal"),
            "delta_h_univ": fe.get("delta_h_univ"),
            "delta_h_univ_cal": fe.get("delta_h_univ_cal"),
            "delta_h_spec": fe.get("delta_h_spec"),
            "delta_h_res": fe.get("delta_h_res"),
            **onsets,
            "hop3_peak_acc": (mh.get("3_hop") or {}).get("peak"),
            "hop3_final_acc": (mh.get("3_hop") or {}).get("final"),
            "burial_peak_r2": burial.get("peak"),
            "burial_final_r2": burial.get("final"),
            "burial_erasure_drop": burial.get("erasure_drop"),
            "lr_contact_peak_auroc": lr_ct.get("peak"),
            "lr_contact_final_auroc": lr_ct.get("final"),
            "lr_contact_erasure_drop": lr_ct.get("erasure_drop"),
        }
        if isinstance(attnres_diag, dict):
            ent_list = attnres_diag.get("entropy_bits_per_site") or []
            row["attnres_mode"] = attnres_diag.get("mode")
            row["attnres_mean_entropy_bits"] = (
                float(sum(float(v) for v in ent_list) / float(len(ent_list)))
                if ent_list
                else None
            )
            row["attnres_deep_lookback_mass"] = attnres_diag.get("deep_lookback_early_mid_mass")
            row["attnres_readout_entropy_bits"] = float(ent_list[-1]) if ent_list else None

        rows.append(row)
        if arch_id == "dense":
            dense_lookup[(pool_type, scale_id, obj, optimizer)] = row

    # Attach matched dense deltas
    for row in rows:
        ref = dense_lookup.get(
            (row["pool_type"], row["scale_id"], row["objective"], row["optimizer"])
        )
        if ref is None:
            ref = dense_lookup.get(
                (row["pool_type"], row["scale_id"], row["objective"], "muon")
            )
        if ref is None:
            continue
        for metric in (
            "c_eff_core",
            "c_eff_total",
            "delta_h_univ_cal",
            "Delta_cal",
            "hop3_peak_acc",
            "burial_erasure_drop",
            "lr_contact_erasure_drop",
        ):
            v = row.get(metric)
            rv = ref.get(metric)
            if isinstance(v, (int, float)) and isinstance(rv, (int, float)):
                if math.isfinite(float(v)) and math.isfinite(float(rv)):
                    row[f"vs_dense_{metric}"] = float(v) - float(rv)

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_family[r["family"]].append(r)

    summary = {
        "schema": SUMMARY_SCHEMA,
        "n_completed_runs": len(rows),
        "counts_by_family": {k: len(v) for k, v in sorted(by_family.items())},
        "runs": rows,
    }
    assert_no_forbidden_infra_strings(summary, label="architecture_suite_summary")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Summarize Supply-Side & Natural Architecture runs.")
    p.add_argument(
        "--runs-dirs",
        type=Path,
        nargs="*",
        default=None,
        help="Directories containing <run_id>.json receipts. Defaults to canonical s1_5/s1_6/s1_7.",
    )
    p.add_argument("--canonical-root", type=Path, default=DEFAULT_CANONICAL_ROOT)
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output summary JSON path (+ .sha256 sidecar).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs_dirs:
        dirs = [d.resolve() for d in args.runs_dirs]
    else:
        root = args.canonical_root.resolve()
        dirs = [
            root / "s1_5_engram" / "runs",
            root / "s1_6_looped" / "runs",
            root / "s1_7_residual_routing" / "runs",
            root / "s2_1_natural_seq" / "arch_validation_runs" / "runs",
        ]

    receipts: list[dict[str, Any]] = []
    for d in dirs:
        if not d.is_dir():
            continue
        for jf in sorted(d.glob("*.json")):
            try:
                doc = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(doc, dict) and doc.get("schema") == ARCH_RUN_RECEIPT_SCHEMA:
                receipts.append(doc)

    summary = summarize_architecture_receipts(receipts)
    out_path = (
        args.out_json.resolve()
        if args.out_json is not None
        else (args.canonical_root.resolve() / "s1_7_residual_routing" / "s1_architecture_suite_summary.json")
    )
    atomic_write_json_with_sha256(out_path, summary)
    print(
        f"[s1-arch-summary] Summarized {summary['n_completed_runs']} completed runs -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
