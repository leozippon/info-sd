#!/usr/bin/env python3
"""Summarize Multimodal 3D supply-demand runs (pure_seq vs struct_cond vs joint_to_seq) into compact JSON + .sha256."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.memory_theory.io_utils import write_json_with_sha256
from src.capability.supply_demand.analysis import _canonical_objective, _safe_float
from src.capability.supply_demand.spec import LOG2_20, assert_no_forbidden_infra_strings

SCHEMA_VERSION = "multimodal_supply_demand_phase2_summary_v1"
SCALE_ORDER = ("0.5m", "2m", "8m", "35m", "150m")
MODE_ORDER = ("pure_seq", "struct_cond", "joint_to_seq")
OBJ_ORDER = ("ar", "mlm_15", "oa_uniform")


def _round_opt(v: float | None, ndigits: int = 5) -> float | None:
    return round(float(v), ndigits) if v is not None and math.isfinite(float(v)) else None


def _extract_mm_milestone(m: Mapping[str, Any]) -> dict[str, Any]:
    tt_all = m.get("three_tier_bits") or {}
    tt = tt_all.get("native") or {}
    tcal = tt_all.get("temperature_calibration") or {}
    bext = tt_all.get("b_ext_diagnostics") or {}
    ms = m.get("megascale") or {}
    ms_bs = ms.get("by_stratum") or {}
    pg = m.get("proteingym_milestone") or {}
    ct = m.get("contacts") or {}
    ct_lr = ct.get("long_range_sep_ge_24") or {}
    s2s = m.get("seq_to_struct_readout") or {}
    s2s_lr = s2s.get("contact_head_long_range_sep_ge_24") or {}

    h_uf = _safe_float(tt.get("H_unseen_fold"))
    h_uf_cal = _safe_float(tt.get("H_unseen_fold_cal") or tcal.get("calibrated_bits_per_tok"))
    dcal = _safe_float(
        tt.get("Delta_cal")
        if tt.get("Delta_cal") is not None
        else (tcal.get("Delta_cal") if tcal.get("Delta_cal") is not None else tcal.get("calibration_excess_bits"))
    )
    if dcal is None and h_uf is not None:
        dcal = max(0.0, h_uf - LOG2_20)

    return {
        "epoch": int(m.get("epoch", 0)),
        "global_step": int(m.get("global_step", 0)),
        "tokens_seen": int(m.get("tokens_seen", 0)),
        "H_train": _round_opt(_safe_float(tt.get("H_train"))),
        "H_unseen_homolog": _round_opt(_safe_float(tt.get("H_unseen_homolog"))),
        "H_unseen_fold": _round_opt(h_uf),
        "H_unseen_fold_cal": _round_opt(h_uf_cal),
        "Delta_cal": _round_opt(dcal),
        "delta_h_univ": _round_opt(_safe_float(tt.get("delta_h_univ"))),
        "delta_h_spec": _round_opt(_safe_float(tt.get("delta_h_spec"))),
        "delta_h_res": _round_opt(_safe_float(tt.get("delta_h_res"))),
        "b_ext_unseen_fold": _round_opt(_safe_float(bext.get("b_ext_unseen_fold_bits_per_res") or bext.get("b_ext_unseen_fold"))),
        "b_ext_train": _round_opt(_safe_float(bext.get("b_ext_train_bits_per_res") or bext.get("b_ext_train"))),
        "megascale_overall": _round_opt(_safe_float(ms.get("overall_spearman_mean"))),
        "megascale_unseen_fold": _round_opt(_safe_float((ms_bs.get("unseen_fold_natural") or {}).get("spearman_mean"))),
        "megascale_de_novo": _round_opt(_safe_float((ms_bs.get("de_novo_design") or {}).get("spearman_mean"))),
        "proteingym_assay": _round_opt(_safe_float(pg.get("assay_mean_spearman"))),
        "contacts_lr_auroc": _round_opt(_safe_float(ct_lr.get("auroc"))),
        "contacts_lr_p_at_L": _round_opt(_safe_float(ct_lr.get("p_at_L"))),
        "seq2struct_3di_acc": _round_opt(_safe_float(s2s.get("three_di_accuracy"))),
        "seq2struct_3di_xent_bpr": _round_opt(_safe_float(s2s.get("three_di_xent_bits_per_res"))),
        "seq2struct_contact_lr_auroc": _round_opt(_safe_float(s2s_lr.get("auroc"))),
    }


def _peak_of(traj: Sequence[Mapping[str, Any]], key: str, *, minimize: bool = False) -> dict[str, Any]:
    pts = [p for p in traj if p.get(key) is not None and int(p["epoch"]) > 0]
    if not pts:
        return {"epoch": None, "value": None}
    best = min(pts, key=lambda p: float(p[key])) if minimize else max(pts, key=lambda p: float(p[key]))
    return {"epoch": int(best["epoch"]), "value": float(best[key])}


def _delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), 5)


def summarize_multimodal_suite(runs_dir: Path) -> dict[str, Any]:
    rdir = runs_dir / "runs" if (runs_dir / "runs").is_dir() else runs_dir
    files = sorted(f for f in rdir.glob("*.json") if not f.name.endswith(".sha256"))
    if not files:
        raise FileNotFoundError(f"No multimodal run JSONs found in {rdir}")

    runs_out: list[dict[str, Any]] = []
    by_cell: dict[tuple[str, str, str], dict[str, Any]] = {}

    for jf in files:
        doc = json.loads(jf.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping) or "milestones" not in doc:
            continue
        rs = doc.get("run_spec") or {}
        mode = str(doc.get("mode") or rs.get("mode") or "")
        obj = _canonical_objective(str(doc.get("objective") or rs.get("objective") or ""))
        scale = str(doc.get("scale_id") or rs.get("scale_id") or "")
        pcounts = doc.get("parameter_counts") or {}
        traj = [_extract_mm_milestone(m) for m in doc.get("milestones", []) if isinstance(m, Mapping)]
        traj.sort(key=lambda x: x["epoch"])
        final = traj[-1] if traj else {}

        entry = {
            "run_id": str(doc.get("run_id") or jf.stem),
            "status": str(doc.get("status", "unknown")),
            "mode": mode,
            "objective": obj,
            "scale_id": scale,
            "epoch_done": int(doc.get("epoch_done", final.get("epoch", 0))),
            "max_epochs": int(rs.get("max_epochs", 200)),
            "n_params_non_embedding": int(pcounts.get("n_params_non_embedding", 0)),
            "n_params_struct_io": int(pcounts.get("n_params_struct_io", 0)),
            "n_params_total": int(pcounts.get("n_params_total", 0)),
            "final": final,
            "peaks": {
                "delta_h_univ": _peak_of(traj, "delta_h_univ"),
                "H_unseen_fold_min": _peak_of(traj, "H_unseen_fold", minimize=True),
                "H_unseen_fold_cal_min": _peak_of(traj, "H_unseen_fold_cal", minimize=True),
                "megascale_unseen_fold": _peak_of(traj, "megascale_unseen_fold"),
                "megascale_de_novo": _peak_of(traj, "megascale_de_novo"),
                "proteingym_assay": _peak_of(traj, "proteingym_assay"),
                "contacts_lr_auroc": _peak_of(traj, "contacts_lr_auroc"),
                "seq2struct_3di_acc": _peak_of(traj, "seq2struct_3di_acc"),
                "seq2struct_contact_lr_auroc": _peak_of(traj, "seq2struct_contact_lr_auroc"),
            },
            "trajectory": traj,
        }
        runs_out.append(entry)
        by_cell[(scale, obj, mode)] = entry

    # Paired comparisons at each (scale, objective):
    # 1. Direct structural offloading b_ext(Z) = H_uf(pure_seq) - H_uf(struct_cond) at matched common epoch & peak
    # 2. Joint pretraining + pure-seq inference (joint_to_seq vs pure_seq, Z = null) at matched common epoch & peak
    paired_struct_offloading: list[dict[str, Any]] = []
    paired_joint_to_seq: list[dict[str, Any]] = []

    for sc in SCALE_ORDER:
        for obj in OBJ_ORDER:
            base = by_cell.get((sc, obj, "pure_seq"))
            if base is None:
                continue
            base_by_ep = {p["epoch"]: p for p in base["trajectory"]}

            for target_mode, sink in (("struct_cond", paired_struct_offloading), ("joint_to_seq", paired_joint_to_seq)):
                other = by_cell.get((sc, obj, target_mode))
                if other is None:
                    continue
                other_by_ep = {p["epoch"]: p for p in other["trajectory"]}
                common_eps = sorted(set(base_by_ep.keys()) & set(other_by_ep.keys()))
                common_ep = common_eps[-1] if common_eps else None
                b_m = base_by_ep[common_ep] if common_ep is not None else base["final"]
                o_m = other_by_ep[common_ep] if common_ep is not None else other["final"]

                # b_ext(Z) = H_uf(pure_seq) - H_uf(other) = delta_h_univ(other) - delta_h_univ(pure_seq)
                b_ext_raw = _delta(b_m.get("H_unseen_fold"), o_m.get("H_unseen_fold"))
                b_ext_cal = _delta(b_m.get("H_unseen_fold_cal"), o_m.get("H_unseen_fold_cal"))
                b_ext_peak_univ = _delta(
                    other["peaks"]["delta_h_univ"]["value"], base["peaks"]["delta_h_univ"]["value"]
                )
                sink.append(
                    {
                        "scale_id": sc,
                        "objective": obj,
                        "comparison": f"{target_mode}_vs_pure_seq",
                        "matched_epoch": common_ep,
                        "pure_seq_epoch_done": base["epoch_done"],
                        "other_epoch_done": other["epoch_done"],
                        "at_matched_epoch": {
                            "b_ext_raw_unseen_fold_bits_per_res": b_ext_raw,
                            "b_ext_cal_unseen_fold_bits_per_res": b_ext_cal,
                            "delta_h_univ_pure_seq": b_m.get("delta_h_univ"),
                            "delta_h_univ_other": o_m.get("delta_h_univ"),
                            "delta_h_res_pure_seq": b_m.get("delta_h_res"),
                            "delta_h_res_other": o_m.get("delta_h_res"),
                            "Delta_cal_pure_seq": b_m.get("Delta_cal"),
                            "Delta_cal_other": o_m.get("Delta_cal"),
                            "delta_Delta_cal": _delta(o_m.get("Delta_cal"), b_m.get("Delta_cal")),
                            "delta_megascale_unseen_fold": _delta(
                                o_m.get("megascale_unseen_fold"), b_m.get("megascale_unseen_fold")
                            ),
                            "delta_megascale_de_novo": _delta(
                                o_m.get("megascale_de_novo"), b_m.get("megascale_de_novo")
                            ),
                            "delta_contacts_lr_auroc": _delta(
                                o_m.get("contacts_lr_auroc"), b_m.get("contacts_lr_auroc")
                            ),
                        },
                        "at_peak_epoch": {
                            "b_ext_peak_delta_h_univ": b_ext_peak_univ,
                            "pure_seq_peak_delta_h_univ": base["peaks"]["delta_h_univ"]["value"],
                            "other_peak_delta_h_univ": other["peaks"]["delta_h_univ"]["value"],
                            "delta_peak_megascale_uf": _delta(
                                other["peaks"]["megascale_unseen_fold"]["value"],
                                base["peaks"]["megascale_unseen_fold"]["value"],
                            ),
                            "delta_peak_megascale_dn": _delta(
                                other["peaks"]["megascale_de_novo"]["value"],
                                base["peaks"]["megascale_de_novo"]["value"],
                            ),
                            "delta_peak_contacts_lr_auroc": _delta(
                                other["peaks"]["contacts_lr_auroc"]["value"],
                                base["peaks"]["contacts_lr_auroc"]["value"],
                            ),
                            "other_peak_seq2struct_3di_acc": other["peaks"]["seq2struct_3di_acc"]["value"],
                            "other_peak_seq2struct_contact_lr_auroc": other["peaks"]["seq2struct_contact_lr_auroc"]["value"],
                        },
                    }
                )

    counts_by_scale = defaultdict(lambda: {"total": 0, "complete": 0})
    for r in runs_out:
        counts_by_scale[r["scale_id"]]["total"] += 1
        if r["status"] == "complete":
            counts_by_scale[r["scale_id"]]["complete"] += 1

    # Strip full per-epoch trajectories only if needed; 39 runs x 9 milestones is ~150 KB (<500 KB!)
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "n_runs_total": len(runs_out),
            "n_runs_complete": sum(1 for r in runs_out if r["status"] == "complete"),
            "by_scale": dict(counts_by_scale),
        },
        "paired_struct_cond_vs_pure_seq": paired_struct_offloading,
        "paired_joint_to_seq_vs_pure_seq": paired_joint_to_seq,
        "runs": sorted(runs_out, key=lambda r: (SCALE_ORDER.index(r["scale_id"]) if r["scale_id"] in SCALE_ORDER else 99, r["objective"], r["mode"])),
    }
    assert_no_forbidden_infra_strings(report, label="multimodal_supply_demand_summary")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "output/multimodal_3d")
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results/extensions/supply_demand_phase2_20261128/multimodal_supply_demand_summary.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = summarize_multimodal_suite(args.runs_dir)
    write_json_with_sha256(args.out, report)
    print(
        json.dumps(
            {
                "status": "ok",
                "out": str(args.out),
                "size_kb": round(args.out.stat().st_size / 1024.0, 2),
                "counts": report["counts"],
                "n_paired_struct_cond": len(report["paired_struct_cond_vs_pure_seq"]),
                "n_paired_joint_to_seq": len(report["paired_joint_to_seq_vs_pure_seq"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
