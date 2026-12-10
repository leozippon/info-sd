#!/usr/bin/env python3
"""Aggregate and summarize 1.5 Engram, 1.6 Looped, & 1.7 Residual/Routing campaign receipts."""
from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.architectures import ARCH_RUN_RECEIPT_SCHEMA, OPTIMIZERS
from src.infosd.core.io import assert_no_forbidden_infra_strings
from src.infosd.supply_demand.corpus import atomic_write_json_with_sha256
from src.infosd.core.notation import load_infosd_json

SUMMARY_SCHEMA = "s1_architecture_suite_summary"
DEFAULT_CANONICAL_ROOT = Path("/Data/lzp/plm-capability-boundaries/output/canonical")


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


def _compute_receipts_bundle_sha256(receipts: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for rec in sorted(receipts, key=lambda r: str(r.get("run_id", ""))):
        rid = str(rec.get("run_id", ""))
        st = str(rec.get("status", ""))
        ep = str(rec.get("epochs_completed", ""))
        tok = str(rec.get("tokens_seen", ""))
        h.update(f"{rid}:{st}:{ep}:{tok}\n".encode("utf-8"))
    return h.hexdigest()


def _estimate_onset_epochs(milestones: list[dict[str, Any]], pool_type: str) -> dict[str, float | None]:
    """Estimate E_gen, fixed-threshold E_takeoff_abs005 / W_abs005, and pure-random 5%-asymptote E_mem."""
    if not milestones:
        return {
            "E_gen": None,
            "E_mem": None,
            "E_takeoff_abs005": None,
            "W_abs005": None,
        }

    sorted_ms = sorted(milestones, key=lambda m: int(m.get("epoch", 0)))
    if pool_type == "pure_random":
        e_takeoff_abs005: float | None = None
        bpps = [float(m.get("c_eff_core", 0.0) or 0.0) for m in sorted_ms]
        for m, bpp in zip(sorted_ms, bpps):
            if bpp >= 0.05:
                e_takeoff_abs005 = float(m["epoch"])
                break
        c_max = max(bpps) if bpps else 0.0
        e_mem_rel05: float | None = None
        if c_max > 0.10:
            rel_thresh = 0.05 * c_max
            for m, bpp in zip(sorted_ms, bpps):
                if bpp >= rel_thresh:
                    e_mem_rel05 = float(m["epoch"])
                    break
        return {
            "E_gen": None,
            "E_mem": e_mem_rel05,
            "E_takeoff_abs005": e_takeoff_abs005,
            "W_abs005": None,
        }

    peak_univ = max(float(m.get("delta_h_univ_cal", m.get("delta_h_univ", 0.0)) or 0.0) for m in sorted_ms)
    e_gen: float | None = None
    if peak_univ > 0.02:
        thresh = 0.5 * peak_univ
        for m in sorted_ms:
            val = float(m.get("delta_h_univ_cal", m.get("delta_h_univ", 0.0)) or 0.0)
            if val >= thresh:
                e_gen = float(m["epoch"])
                break

    e_takeoff_s: float | None = None
    for m in sorted_ms:
        dh_res = float(m.get("delta_h_res", 0.0) or 0.0)
        if dh_res >= 0.05:
            e_takeoff_s = float(m["epoch"])
            break

    w_abs005 = (
        float(e_takeoff_s / e_gen)
        if (e_gen is not None and e_gen > 0.0 and e_takeoff_s is not None)
        else None
    )
    return {
        "E_gen": e_gen,
        "E_mem": None,
        "E_takeoff_abs005": e_takeoff_s,
        "W_abs005": w_abs005,
    }


def _dense_match_key(rec: dict[str, Any]) -> tuple[Any, ...] | None:
    spec = rec.get("run_spec") or {}
    geometry = rec.get("training_geometry") or {}
    pool_type = rec.get("pool_type")
    optimizer = spec.get("optimizer")
    if optimizer not in OPTIMIZERS:
        return None

    if pool_type == "pure_random":
        # An explicit sequence count overrides the capacity-based selection.
        selector = (
            "n_sequences_override" if spec.get("n_sequences_override") is not None else "capacity_ratio"
        )
        support = (spec.get("data_seed"), selector, spec.get(selector))
    elif pool_type == "synthetic_gt":
        support = (spec.get("d_tokens"), spec.get("m_families"))
    elif pool_type == "natural":
        support = (spec.get("arm_id"),)  # Data arm, not an architecture design identifier.
    else:
        return None

    # Dense controls can be shared across architecture campaigns. Match the realized budget,
    # not the microbatch/accumulation/world-size split used to reach it.
    required = (
        pool_type,
        (rec.get("architecture") or {}).get("scale_id"),
        rec.get("objective"),
        optimizer,
        *support,
        *(spec.get(k) for k in (
            "max_seq_len", "seed", "max_epochs", "precision", "lr_schedule", "weight_decay",
            "cooldown_fraction", "min_lr_ratio", "eval_temperature_calibration",
        )),
        *(geometry.get(k) for k in (
            "n_train_sequences", "total_train_residues", "effective_batch_size", "steps_per_epoch",
            "total_steps", "peak_lr", "warmup_steps",
        )),
        rec.get("epochs_completed"),
        rec.get("global_step"),
        rec.get("tokens_seen"),
    )
    muon_lr_scale = spec.get("muon_lr_scale") if optimizer == "muon" else None
    if optimizer == "muon" and muon_lr_scale is None:
        required += (spec.get("muon_lr"),)
    if any(v is None or v == "" for v in required):
        return None
    return (*required, muon_lr_scale, spec.get("mask_rate"))


def summarize_architecture_receipts(
    receipts: list[dict[str, Any]],
    *,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Summarize completed architecture receipts and compute deltas vs unique matched dense baselines."""
    rows: list[dict[str, Any]] = []
    keyed_rows: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    dense_lookup: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)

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
        optimizer = run_spec.get("optimizer")
        p_counts = rec.get("parameter_counts") or {}
        fe = rec.get("final_eval") or {}
        ms = list(rec.get("milestones") or [])
        onsets = _estimate_onset_epochs(ms, pool_type=pool_type)

        probes = fe.get("layerwise_probes") or {}
        mh_probes = probes.get("multihop") or {}
        mmh_probes = probes.get("masked_multihop") or {}
        hop3 = mh_probes.get("3_hop") or {}
        masked_hop3 = mmh_probes.get("3_hop") or {}
        hop3_unbiased = mh_probes.get("3_hop_unbiased") or {}
        taps = probes.get("layer_names") or []
        hop3_acc = hop3.get("accuracy_by_layer") or []
        # A peak that is already present before the first block is not evidence of a deep circuit.
        emb_acc = hop3_acc[taps.index("emb")] if len(taps) == len(hop3_acc) and "emb" in taps else None

        def _finite_or_none(val: Any) -> float | None:
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                return float(val)
            return None

        m3_layers = masked_hop3.get("accuracy_by_layer") or []
        m3_emb = _finite_or_none(masked_hop3.get("emb"))
        if m3_emb is None and len(taps) == len(m3_layers) and "emb" in taps:
            m3_emb = _finite_or_none(m3_layers[taps.index("emb")])
        m3_peak = _finite_or_none(masked_hop3.get("peak"))
        m3_final = _finite_or_none(masked_hop3.get("final"))
        m3_gain = float(m3_peak - m3_emb) if (m3_peak is not None and m3_emb is not None) else None

        unb_layers = hop3_unbiased.get("by_layer") or []
        unb_emb = _finite_or_none(hop3_unbiased.get("emb"))
        if unb_emb is None and len(taps) == len(unb_layers) and "emb" in taps:
            unb_emb = _finite_or_none(unb_layers[taps.index("emb")])
        unb_peak = _finite_or_none(hop3_unbiased.get("peak"))
        unb_final = _finite_or_none(hop3_unbiased.get("final"))
        unb_gain = _finite_or_none(hop3_unbiased.get("gain_over_emb"))
        if unb_gain is None and unb_peak is not None and unb_emb is not None:
            unb_gain = float(unb_peak - unb_emb)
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
            "hop3_embedding_acc": emb_acc,
            "hop3_peak_acc": hop3.get("peak"),
            "hop3_final_acc": hop3.get("final"),
            "masked_hop3_emb_acc": m3_emb,
            "masked_hop3_peak_acc": m3_peak,
            "masked_hop3_final_acc": m3_final,
            "masked_hop3_gain_over_emb": m3_gain,
            "hop3_unbiased_emb_acc": unb_emb,
            "hop3_unbiased_peak_acc": unb_peak,
            "hop3_unbiased_final_acc": unb_final,
            "hop3_unbiased_gain_over_emb": unb_gain,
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
        key = _dense_match_key(rec)
        if key is not None:
            keyed_rows.append((key, row))
            if arch_id == "dense":
                dense_lookup[key].append(row)

    for key, row in keyed_rows:
        candidates = dense_lookup.get(key, [])
        if len(candidates) != 1:
            continue
        ref = candidates[0]
        row["dense_baseline_run_id"] = ref["run_id"]
        for metric in (
            "c_eff_core",
            "c_eff_total",
            "delta_h_univ_cal",
            "Delta_cal",
            "hop3_peak_acc",
            "masked_hop3_peak_acc",
            "masked_hop3_final_acc",
            "hop3_unbiased_peak_acc",
            "hop3_unbiased_final_acc",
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
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _resolve_git_commit(git_commit),
        "bundle_sha256": _compute_receipts_bundle_sha256(receipts),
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
    p.add_argument("--git-commit", type=str, default=None)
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
                doc = load_infosd_json(jf)
            except Exception:
                continue
            if isinstance(doc, dict) and doc.get("schema") == ARCH_RUN_RECEIPT_SCHEMA:
                receipts.append(doc)

    summary = summarize_architecture_receipts(receipts, git_commit=args.git_commit)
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
