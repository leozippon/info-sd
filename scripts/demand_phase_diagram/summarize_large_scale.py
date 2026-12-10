#!/usr/bin/env python3
"""Summarize Large-Scale 25M-token Stage-2 150M & 650M DDP runs into compact JSON + .sha256."""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.supply_demand.analysis import (
    _canonical_objective,
    _extract_milestone_point,
    _safe_float,
    interpolate_random_supply_c_t,
    load_random_supply_capacity_lookup,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256
from src.infosd.core.notation import load_infosd_json

SCHEMA_VERSION = "stage2_large_150m_650m_phase2_summary_v1"


def _round_opt(v: float | None, ndigits: int = 5) -> float | None:
    return round(float(v), ndigits) if v is not None and math.isfinite(float(v)) else None


def summarize_large_scale_suite(
    large_dir: Path,
    *,
    random_supply_summary_path: Path | None = None,
) -> dict[str, Any]:
    rdir = large_dir / "runs" if (large_dir / "runs").is_dir() else large_dir
    files = sorted(f for f in rdir.glob("*.json") if not f.name.endswith(".sha256"))
    if not files:
        raise FileNotFoundError(f"No stage2_large_25m run JSONs found in {rdir}")

    random_supply_lookup = (
        load_random_supply_capacity_lookup(random_supply_summary_path)
        if random_supply_summary_path is not None and random_supply_summary_path.is_file()
        else {}
    )

    runs_out: list[dict[str, Any]] = []
    for jf in files:
        doc = load_infosd_json(jf)
        if not isinstance(doc, Mapping) or "milestones" not in doc:
            continue
        pcounts = doc.get("parameter_counts") or {}
        cstats = doc.get("corpus_stats") or {}
        p_ne = int(pcounts.get("n_params_non_embedding", 0))
        n_toks = int(cstats.get("n_train_tokens") or cstats.get("train_tokens") or 25_000_000)
        obj = _canonical_objective(str(doc.get("objective", "")))
        traj = [_extract_milestone_point(m) for m in doc.get("milestones", []) if isinstance(m, Mapping)]
        traj.sort(key=lambda x: x["epoch"])

        compact_traj = []
        for pt in traj:
            raw_c_eff = interpolate_random_supply_c_t(random_supply_lookup, obj, float(pt["epoch"])) if random_supply_lookup and pt["epoch"] > 0 else None
            c_eff = max(0.0, float(raw_c_eff)) if raw_c_eff is not None else None
            b_supply = (c_eff * p_ne) if (c_eff is not None and p_ne > 0) else None
            compact_traj.append(
                {
                    "epoch": pt["epoch"],
                    "tokens_seen": pt["tokens_seen"],
                    "H_train": _round_opt(pt["H_train"]),
                    "H_unseen_homolog": _round_opt(pt["H_unseen_homolog"]),
                    "H_unseen_fold": _round_opt(pt["H_unseen_fold"]),
                    "H_unseen_fold_cal": _round_opt(pt["H_unseen_fold_cal"]),
                    "Delta_cal": _round_opt(pt["Delta_cal"]),
                    "delta_h_univ": _round_opt(pt["delta_h_univ"]),
                    "delta_h_spec": _round_opt(pt["delta_h_spec"]),
                    "delta_h_res": _round_opt(pt["delta_h_res"]),
                    "megascale_unseen_fold": _round_opt(pt["megascale_unseen_fold"]),
                    "megascale_de_novo": _round_opt(pt["megascale_de_novo"]),
                    "proteingym_assay": _round_opt(pt["proteingym_assay"]),
                    "contacts_lr_auroc": _round_opt(pt["contacts_lr_auroc"]),
                    "stage1_c_eff_bpp": _round_opt(c_eff),
                    "stage1_b_param_supply_mbits": _round_opt(b_supply / 1e6 if b_supply is not None else None, 3),
                }
            )

        pos = [p for p in compact_traj if p["epoch"] > 0]
        def _pk(k: str) -> dict[str, Any]:
            valid = [p for p in pos if p.get(k) is not None]
            if not valid:
                return {"epoch": None, "value": None}
            best = max(valid, key=lambda p: float(p[k]))
            return {"epoch": int(best["epoch"]), "value": best[k]}

        # Pre-blowup empirical K_useful estimate on this 25M-token corpus (require measured Delta_cal < 0.5)
        pre_blowup = [p for p in pos if p["Delta_cal"] is not None and float(p["Delta_cal"]) < 0.5]
        k_univ_bits = (max(float(p["delta_h_univ"]) for p in pre_blowup if p["delta_h_univ"] is not None) * n_toks) if any(p["delta_h_univ"] is not None for p in pre_blowup) else None
        k_spec_bits = (max(max(0.0, float(p["delta_h_spec"])) for p in pre_blowup if p["delta_h_spec"] is not None) * n_toks) if any(p["delta_h_spec"] is not None for p in pre_blowup) else None

        runs_out.append(
            {
                "run_id": str(doc.get("run_id") or jf.stem),
                "status": str(doc.get("status", "unknown")),
                "arm_id": str(doc.get("arm_id", "")),
                "scale_id": str(doc.get("scale_id", "")),
                "objective": obj,
                "n_params_non_embedding": p_ne,
                "n_train_unique_tokens": n_toks,
                "epoch_done": int(doc.get("epoch_done", compact_traj[-1]["epoch"] if compact_traj else 0)),
                "wall_time_sec": _round_opt(_safe_float(doc.get("wall_time_sec")), 1),
                "K_univ_empirical_mbits": _round_opt(k_univ_bits / 1e6 if k_univ_bits is not None else None, 3),
                "K_spec_pre_blowup_mbits": _round_opt(k_spec_bits / 1e6 if k_spec_bits is not None else None, 3),
                "final": compact_traj[-1] if compact_traj else {},
                "peaks": {
                    "delta_h_univ": _pk("delta_h_univ"),
                    "megascale_unseen_fold": _pk("megascale_unseen_fold"),
                    "megascale_de_novo": _pk("megascale_de_novo"),
                    "proteingym_assay": _pk("proteingym_assay"),
                    "contacts_lr_auroc": _pk("contacts_lr_auroc"),
                },
                "trajectory": compact_traj,
            }
        )

    runs_out.sort(key=lambda r: (r["n_params_non_embedding"], r["objective"]))
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "n_runs_total": len(runs_out),
            "n_runs_complete": sum(1 for r in runs_out if r["status"] == "complete"),
            "scales_present": sorted({r["scale_id"] for r in runs_out}),
            "objectives_present": sorted({r["objective"] for r in runs_out}),
        },
        "runs": runs_out,
    }
    assert_no_forbidden_infra_strings(report, label="large_scale_150m_650m_summary")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--large-dir", type=Path, default=REPO_ROOT / "output/stage2_large_25m")
    p.add_argument(
        "--random-supply-summary",
        type=Path,
        default=REPO_ROOT / "output/stage1_wsd/stage1_combined_wave3_summary.json",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results/extensions/supply_demand_phase2_20261128/large_scale_150m_650m_summary.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = summarize_large_scale_suite(
        args.large_dir,
        random_supply_summary_path=args.random_supply_summary if args.random_supply_summary.is_file() else None,
    )
    write_json_with_sha256(args.out, report)
    print(
        json.dumps(
            {
                "status": "ok",
                "out": str(args.out),
                "size_kb": round(args.out.stat().st_size / 1024.0, 2),
                "counts": report["counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
