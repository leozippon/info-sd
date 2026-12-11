#!/usr/bin/env python3
"""Three-objective capacity knee: AR, MLM-15% and MDM on one compact natural corpus.

Subcommands:
  - subsample-bundle  cut an existing fixed-D demand bundle down to the design's D, or with --depth-matched to
                      the depth-matched corpus's (all superfamilies and held-out sets kept; optional
                      leak-filtered unseen-fold 3D probe panel)
  - subsample-nested-corpus  cut the design's nested corpus (same superfamilies and held-out sets, fewer
                      residues) out of the compact bundle, into a bundle directory inside it
  - build-queue       write the run queue, its waves in the design's order; over the queue of a running sweep
                      it adds and reorders specs, drops them only on request and refuses to alter one
  - run-worker        lease and run the queue's specs of this worker's world size (one process per GPU for
                      the single-GPU specs, `torchrun` with 8 processes for the others); Spot-safe
  - analyze           knees, regimes, supply constants and their alignment from whatever receipts exist;
                      with Config B runs, the comparison of the two configurations
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys

import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.prospective_validation.three_objective_capacity_knee import (  # noqa: E402
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DESIGN_REL_PATH,
    EXPERIMENT,
    analyze_knee_sweep,
    build_knee_queue,
    load_knee_design,
    run_knee_worker,
    subsample_demand_bundle,
    subsample_nested_corpus,
    write_json_with_sha256,
    write_knee_queue,
)
from src.infosd.supply_demand.training import PREEMPT_EXIT_CODE  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--design-json", type=Path, default=REPO_ROOT / DESIGN_REL_PATH)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("subsample-bundle", help="Compact corpus from an existing fixed-D demand bundle")
    p.add_argument("--source-bundle-dir", type=Path, required=True)
    p.add_argument("--output-bundle-dir", type=Path, required=True)
    p.add_argument("--probe-panel-dir", type=Path, default=None, help="Directory holding unseen_fold_contacts{_meta.json,.npz}")
    p.add_argument("--with-second-corpus", action="store_true", help="Also cut the design's second M tier")
    p.add_argument(
        "--depth-matched",
        action="store_true",
        help="Cut the design's depth_matched_corpus instead of the compact one: its D, both M tiers (the smaller one"
        " carries the holdout the larger is read on) and its own subsample seed",
    )

    p = sub.add_parser("subsample-nested-corpus", help="Nested corpus from the compact bundle")
    p.add_argument("--bundle-dir", type=Path, required=True, help="The compact bundle (output of subsample-bundle)")

    p = sub.add_parser("build-queue", help="Write the run queue")
    p.add_argument("--queue-json", type=Path, required=True)
    p.add_argument("--with-second-corpus", action="store_true", help="Also queue the second M tier")
    p.add_argument("--drop-specs", action="store_true", help="Let a rebuild drop specs the existing queue holds")

    p = sub.add_parser("run-worker", help="Lease and run queue specs of this worker's world size")
    p.add_argument("--queue-json", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument(
        "--source-bundle-dir",
        type=Path,
        action="append",
        default=[],
        help="A corpus of another size, verified against the compact bundle (repeatable): the fixed-D bundle the compact"
        " one was cut from, the depth-matched corpus, or both; without one this worker leaves its specs alone",
    )
    p.add_argument("--max-runs", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--checkpoint-interval-sec", type=float, default=300.0)
    p.add_argument("--heartbeat-interval-sec", type=float, default=30.0)

    p = sub.add_parser("analyze", help="Analyse complete and running receipts")
    p.add_argument("--out-dir", type=Path, required=True, help="Sweep output directory (runs/, partial_runs/)")
    p.add_argument(
        "--analysis-json",
        type=Path,
        default=REPO_ROOT / "results" / "prospective_validation" / EXPERIMENT / "analysis.json",
    )
    p.add_argument(
        "--receipts-root",
        type=Path,
        default=REPO_ROOT,
        help="Checkout whose results/ holds the earlier supply receipts, the published sizing and the demand calibration runs",
    )
    p.add_argument(
        "--random-supply-dir",
        type=Path,
        action="append",
        default=[],
        help="A calibrate-random-supply output directory of Config A or B, finished or running (repeatable): the asymptotic supply",
    )
    p.add_argument("--bootstrap-draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    p.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    design = load_knee_design(args.design_json)
    corpus = design["corpus"]
    second_m = int(corpus["second_corpus_m_superfamilies"]) if getattr(args, "with_second_corpus", False) else None
    # Which corpus `subsample-bundle` cuts. The depth-matched one keeps both M tiers whatever
    # `--with-second-corpus` says: it trains on its own tier and is read out on the smaller tier's holdout.
    cut = (
        {
            "m_tiers": sorted({int(corpus["m_superfamilies"]), int(corpus["second_corpus_m_superfamilies"])}),
            "target_d_tokens": design["depth_matched_corpus"]["target_d_tokens"],
            "subsample_seed": design["depth_matched_corpus"]["subsample_seed"],
        }
        if getattr(args, "depth_matched", False)
        else {
            "m_tiers": [int(corpus["m_superfamilies"])] + ([second_m] if second_m is not None else []),
            "target_d_tokens": corpus["target_d_tokens"],
            "subsample_seed": corpus["subsample_seed"],
        }
    )
    try:
        if args.command in ("subsample-bundle", "subsample-nested-corpus"):
            manifest = (
                subsample_nested_corpus(args.bundle_dir, design)
                if args.command == "subsample-nested-corpus"
                else subsample_demand_bundle(
                    args.source_bundle_dir,
                    args.output_bundle_dir,
                    m_tiers=cut["m_tiers"],
                    target_d_tokens=int(cut["target_d_tokens"]),
                    seed=int(cut["subsample_seed"]),
                    n_train_eval=int(corpus["n_train_eval"]),
                    probe_panel_dir=args.probe_panel_dir,
                )
            )
            summary = {
                m: {k: tier[k] for k in ("n_superfamilies", "realized_d_tokens", "leakage_audit")} | {"n_sequences": tier["train"]["n_sequences"]}
                for m, tier in manifest["tiers"].items()
            }
            print(json.dumps({"tiers": summary, "probe_panel": manifest["probe_panel"]}, indent=2))
            return 0

        if args.command == "build-queue":
            specs = build_knee_queue(design, m_superfamilies=int(corpus["m_superfamilies"]), second_corpus_m=second_m)
            doc = write_knee_queue(specs, args.queue_json, design=design, drop_specs=bool(args.drop_specs))
            print(json.dumps({k: doc[k] for k in ("n_specs", "n_specs_by_wave_and_world_size", "dropped_run_ids")}, indent=2))
            return 0

        if args.command == "run-worker":
            res = run_knee_worker(
                args.queue_json,
                args.out_dir,
                bundle_dir=args.bundle_dir,
                source_bundle_dirs=args.source_bundle_dir,
                max_runs=args.max_runs,
                device=args.device,
                resume=not bool(args.no_resume),
                checkpoint_interval_sec=args.checkpoint_interval_sec,
                heartbeat_interval_sec=args.heartbeat_interval_sec,
                install_signal_handlers=True,
            )
            if not (dist.is_available() and dist.is_initialized() and dist.get_rank() != 0):
                print(json.dumps(res, indent=2))
            return PREEMPT_EXIT_CODE if res["status"] == "preempted" else 0

        result = analyze_knee_sweep(
            args.out_dir,
            design=design,
            receipts_root=args.receipts_root,
            random_supply_dirs=args.random_supply_dir,
            bootstrap_draws=args.bootstrap_draws,
            bootstrap_seed=args.bootstrap_seed,
        )
        write_json_with_sha256(args.analysis_json, result)
        print("\n".join(result["reading"]))
        return 0
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
