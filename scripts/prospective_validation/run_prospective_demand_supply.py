#!/usr/bin/env python3
"""CLI Orchestrator & Multi-GPU DDP Worker for Prospective InfoSD Demand & Supply Blind Validation.

Subcommands (legacy `build-exp1-bundles` / `queue-exp1-stage1` aliases remain accepted):
  Demand Diversity Matrix (fixed D = 64M, superfamily diversity M x capacity P):
    - build-demand-bundles
    - queue-demand-calibration
    - freeze-demand-predictions   (hub; calibration design from --queue-json; writes configs/...; --diagnostic for dry runs)
    - queue-demand-blind          (hub; refuses unless the frozen file is committed and clean in Git HEAD)
    - evaluate-demand-blind       (hub; applies the frozen decision rule)
    - evaluate-common-core-holdout (supplementary, inference only: scores the kept final weights of finished runs on
                                   the unseen-homolog split of M = 512 with each run's registered readout)
    - analyze-common-core-holdout (supplementary: offsets, their trend with ln P and the horizontal shift of every M
                                   against M = 512 on that holdout, beside the K_reuse law; no gate)

  Supply Data Collapse (Config B against the reference Config A on one natural corpus):
    - calibrate-random-supply     (c_j(E) trajectory against H_ref = min(unigram, calibrated held-out); keeps the
                                   weights of every trajectory epoch; exact resume)
    - queue-supply-collapse       (Config B's natural-data runs at M = 1024 from the demand design; needs no
                                   calibration output; workers run them under --allow-phase measurement)
    - evaluate-supply-collapse    (direct measurement from whatever exists: delta_pred = ln[c_B / c_A] at the
                                   latest common calibration epoch, horizontal log-shift delta_hat with its
                                   pooled-seed-noise bootstrap interval, and a plain-language reading; no gate)

  Prequential Demand Probe (one pass over every M tier at fixed D, Config A; a measurement with no gate):
    - queue-prequential-demand-probe       (the demand design's M tiers and seeds at 50m and 125m, then 8m)
    - run-prequential-demand-probe-worker  (torchrun DDP at the design's world size; per run a step log in the
                                            flagship format under step_logs/ and a receipt under runs/; a run is
                                            minutes long and restarts from step 0 if interrupted)
    - analyze-prequential-demand-probe     (K_hat per run from the flagship's estimate_prequential_demand, its
                                            dependence on M, the demand laws fitted on the calibration tiers and
                                            their predictions at the check tiers and at --m-full; no verdict)

  Prequential Estimator Suite (the single pass beside one pass per disjoint mask group and a block ladder of
  prefixes trained to their calibrated optimum; validated on a random pool and on planted families; no gate):
    - queue-prequential-estimator-suite       (--stage controls: small corpora, minutes per run on GPUs;
                                               --stage cpu_controls: synthetic corpora for one CPU process;
                                               --stage application: the ladder on the design's M tiers, all
                                               or --m-tiers; --seeds N repeats the default learner's ladders)
    - run-prequential-estimator-suite-worker  (torchrun DDP at the design's world size; a receipt per run under
                                               runs/, a step log per online run under step_logs/; a run restarts
                                               from step 0 if interrupted)
    - analyze-prequential-estimator-suite     (per corpus the block ladder per seed and across seeds and every
                                               online run, the planted families against the learner told every
                                               family, and against M the estimate at the whole stream and at
                                               equal data per superfamily with the fitted laws; no verdict)
    - tabulate-planted-code-lengths           (exact code of a planted position against its parameter count,
                                               by profile concentration and sequences per family; no training)

  Shared Multi-GPU DDP / Spot-Safe Worker:
    - run-worker --allow-phase {calibration,blind,measurement,...}
      (blind specs verify that the frozen file shipped under --repo-root hashes to the queue's SHA-256; no Git needed;
       --common-core-m 512 also scores every run on the common-core holdout right after it finishes)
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

from src.infosd.prospective_validation.demand_supply_matrix import (  # noqa: E402
    ALLOWED_PHASES,
    COMMON_CORE_M,
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_D_RAND_TOKENS,
    DEFAULT_EVAL_DRAWS,
    DEFAULT_MULTI_SEED_TIERS,
    DEFAULT_PROSPECTIVE_SEEDS,
    DEFAULT_TARGET_D_TOKENS,
    DEFAULT_TARGET_EPOCHS,
    DEMAND_BLIND_M_TIERS,
    DEMAND_CALIBRATION_M_TIERS,
    PROSPECTIVE_CAPACITY_TIERS,
    SUPPLY_CALIBRATION_EPOCHS,
    SUPPLY_CALIBRATION_SCALE_ID,
    SUPPLY_CONFIG_IDS,
    SUPPLY_POOL_TOKENS_PER_PARAM,
    analyze_common_core_holdout,
    build_fixed_d_demand_bundles,
    calibrate_pure_random_supply,
    evaluate_common_core_holdouts,
    evaluate_demand_blind,
    evaluate_supply_collapse,
    freeze_demand_predictions,
    queue_demand_blind_specs,
    queue_demand_calibration_specs,
    queue_supply_collapse_specs,
    run_prospective_worker_queue,
)
from src.infosd.prospective_validation.prequential_demand_probe import (  # noqa: E402
    analyze_prequential_demand_probe,
    build_probe_queue,
    run_probe_worker_queue,
)
from src.infosd.prospective_validation.prequential_estimator_suite import (  # noqa: E402
    PLANTED_CODE_TABLE_CONCENTRATIONS,
    PLANTED_CODE_TABLE_SEQUENCES,
    PROBE_BLOCK_HORIZON_EPOCHS,
    PROBE_CONTROL_SCALES,
    PROBE_PILOT_M,
    analyze_prequential_suite,
    build_prequential_suite_queue,
    run_prequential_suite_worker,
    tabulate_planted_code_lengths,
)
from src.infosd.supply_demand.training import PREEMPT_EXIT_CODE  # noqa: E402


def _parse_csv_ints(raw: str) -> list[int]:
    vals = [int(tok.strip()) for tok in str(raw).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected comma-separated integers, got {raw!r}")
    return vals


def _parse_csv_strs(raw: str) -> list[str]:
    vals = [tok.strip() for tok in str(raw).split(",") if tok.strip()]
    return vals


def _parse_exclusions(items: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        rid, sep, why = str(item).partition("=")
        if not sep or not rid.strip() or not why.strip() or rid.strip() in out:
            raise ValueError(f"--exclude-run-id expects distinct RUN_ID=REASON entries, got {item!r}")
        out[rid.strip()] = why.strip()
    return out


def _add_live_dir_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--live-dir",
        type=Path,
        default=None,
        help="Directory of <run_id>/live.json records giving realized world size and steps (default: live/ beside --runs-dir).",
    )


def _add_shared_queue_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--capacity-tiers",
        type=str,
        default=",".join(PROSPECTIVE_CAPACITY_TIERS),
        help="Comma-separated total parameter tiers (default: 8m,20m,50m,125m,300m).",
    )
    p.add_argument(
        "--multi-seed-tiers",
        type=str,
        default=",".join(DEFAULT_MULTI_SEED_TIERS),
        help="Comma-separated knee capacity tiers running all seeds (default: 20m,50m,125m).",
    )
    p.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_PROSPECTIVE_SEEDS),
        help="Comma-separated random seeds (first seed used for single-seed boundary tiers).",
    )
    p.add_argument(
        "--target-d-tokens",
        type=int,
        default=DEFAULT_TARGET_D_TOKENS,
        help="True non-padding residue budget D per dataset split (default: 64,000,000).",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_TARGET_EPOCHS,
        help="True-token epoch multiplier (default: 14 -> 896,000,000 realized tokens).",
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--precision", type=str, choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--eval-draws", type=int, default=DEFAULT_EVAL_DRAWS)
    p.add_argument("--eval-max-sequences", type=int, default=None)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prospective InfoSD Demand Diversity Matrix & Supply Data-Collapse Runner."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 1. build-demand-bundles (legacy alias: build-exp1-bundles)
    p_bnd = sub.add_parser(
        "build-demand-bundles",
        aliases=["build-exp1-bundles"],
        help="Build 5 fixed-D, nested-M, length-matched natural protein bundles + holdouts.",
    )
    p_bnd.add_argument("--output-bundle-dir", type=Path, required=True)
    p_bnd.add_argument("--source-bundle-dir", type=Path, default=None)
    p_bnd.add_argument("--train-npz", type=Path, default=None)
    p_bnd.add_argument(
        "--extra-train-npz",
        type=Path,
        action="append",
        default=None,
        help="Additional packed train_*.npz split(s) to merge and deduplicate into the candidate pool.",
    )
    p_bnd.add_argument("--unseen-fold-npz", type=Path, default=None)
    p_bnd.add_argument("--train-fasta", type=Path, default=None)
    p_bnd.add_argument("--cath-tsv", type=Path, default=None)
    p_bnd.add_argument("--unseen-fold-fasta", type=Path, default=None)
    p_bnd.add_argument("--target-d-tokens", type=int, default=DEFAULT_TARGET_D_TOKENS)
    p_bnd.add_argument(
        "--calibration-m-tiers",
        type=str,
        default=",".join(str(m) for m in DEMAND_CALIBRATION_M_TIERS),
    )
    p_bnd.add_argument(
        "--blind-m-tiers",
        type=str,
        default=",".join(str(m) for m in DEMAND_BLIND_M_TIERS),
    )
    p_bnd.add_argument("--token-abs-tol", type=int, default=500)
    p_bnd.add_argument("--n-length-bins", type=int, default=8)
    p_bnd.add_argument("--max-tv-distance", type=float, default=0.03)
    p_bnd.add_argument("--max-mean-len-rel-diff", type=float, default=0.02)
    p_bnd.add_argument("--min-len", type=int, default=50)
    p_bnd.add_argument("--max-len", type=int, default=1024)
    p_bnd.add_argument("--n-unseen-fold-eval", type=int, default=2048)
    p_bnd.add_argument("--n-unseen-homolog-eval", type=int, default=2048)
    p_bnd.add_argument("--n-train-eval", type=int, default=1024)
    p_bnd.add_argument("--diamond-bin", type=Path, default=None)
    p_bnd.add_argument("--seed", type=int, default=20261209)

    # 2. queue-demand-calibration (legacy alias: queue-exp1-stage1)
    p_q1 = sub.add_parser(
        "queue-demand-calibration",
        aliases=["queue-exp1-stage1"],
        help="Emit demand calibration queue (M in {512, 1024, 2048} ONLY).",
    )
    p_q1.add_argument("--queue-json", type=Path, required=True)
    p_q1.add_argument(
        "--calibration-m-tiers",
        type=str,
        default=",".join(str(m) for m in DEMAND_CALIBRATION_M_TIERS),
    )
    p_q1.add_argument(
        "--max-allowed-calibration-m",
        "--max-allowed-stage1-m",
        dest="max_allowed_calibration_m",
        type=int,
        default=2048,
    )
    _add_shared_queue_flags(p_q1)

    # 3. freeze-demand-predictions
    p_fd = sub.add_parser(
        "freeze-demand-predictions",
        help="Freeze model-free P_theta(M) blind predictions of all competing models (Git-tracked output).",
    )
    p_fd.add_argument("--runs-dir", type=Path, required=True)
    p_fd.add_argument(
        "--queue-json",
        type=Path,
        action="append",
        default=[],
        help="Calibration queue file(s) defining the expected design (repeatable; required unless --diagnostic).",
    )
    p_fd.add_argument(
        "--output-pred-json",
        type=Path,
        default=None,
        help="Default: configs/prospective_validation/frozen_demand_predictions.json (+ .sha256).",
    )
    p_fd.add_argument(
        "--blind-m-tiers",
        type=str,
        default=",".join(str(m) for m in DEMAND_BLIND_M_TIERS),
    )
    p_fd.add_argument(
        "--sizing-receipt-json",
        type=Path,
        default=None,
        help="Sealed sizing receipt with the published (K_shared, A, alpha); default: pure-sequence flagship.",
    )
    p_fd.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    p_fd.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED, help="Bootstrap RNG seed.")
    _add_live_dir_flag(p_fd)
    p_fd.add_argument(
        "--exclude-run-id",
        type=str,
        action="append",
        default=[],
        metavar="RUN_ID=REASON",
        help=(
            "Drop a run from the design (repeatable; recorded with its reason): a queued run's cell counts as missing "
            "until a replacement fills it; a completed receipt outside the queue files is only recorded."
        ),
    )
    p_fd.add_argument(
        "--diagnostic",
        action="store_true",
        help="Non-frozen dry run on whatever receipts exist (explicit non-default output; never accepted by a queue).",
    )

    # 4. queue-demand-blind (legacy alias: queue-exp1-stage2)
    p_q2 = sub.add_parser(
        "queue-demand-blind",
        help="Verify the committed frozen demand file in Git HEAD, then emit the blind queue from its design.",
    )
    p_q2.add_argument("--queue-json", type=Path, required=True)
    p_q2.add_argument("--frozen-pred-json", type=Path, default=None)
    p_q2.add_argument("--repo-root", type=Path, default=None)

    # 5. evaluate-demand-blind
    p_ed = sub.add_parser(
        "evaluate-demand-blind",
        help="Apply the frozen Exp-1 decision rule to the committed frozen file and complete blind receipts.",
    )
    p_ed.add_argument("--runs-dir", type=Path, required=True)
    p_ed.add_argument("--output-receipt-json", type=Path, required=True)
    p_ed.add_argument("--frozen-pred-json", type=Path, default=None)
    p_ed.add_argument("--repo-root", type=Path, default=None)
    _add_live_dir_flag(p_ed)

    # 6. calibrate-random-supply
    p_cr = sub.add_parser(
        "calibrate-random-supply",
        help="Measure pure-random c_j(E) (bits/param) for Configs A and B against H_ref (zero natural data).",
    )
    p_cr.add_argument("--out-dir", type=Path, required=True)
    p_cr.add_argument("--configs", type=str, default=",".join(SUPPLY_CONFIG_IDS))
    p_cr.add_argument("--calibration-scale", type=str, default=SUPPLY_CALIBRATION_SCALE_ID)
    p_cr.add_argument("--d-rand-tokens", type=int, default=DEFAULT_D_RAND_TOKENS)
    p_cr.add_argument(
        "--no-scale-pool-with-p",
        action="store_true",
        help="Disable P-proportional slice of the master random pool.",
    )
    p_cr.add_argument("--pool-tokens-per-param", type=float, default=SUPPLY_POOL_TOKENS_PER_PARAM)
    p_cr.add_argument("--epochs", type=int, default=SUPPLY_CALIBRATION_EPOCHS, help="A multiple of 10.")
    p_cr.add_argument("--seq-len", type=int, default=256)
    p_cr.add_argument("--batch-size", type=int, default=64)
    p_cr.add_argument("--grad-accum-steps", type=int, default=1)
    p_cr.add_argument("--optimizer", type=str, choices=("muon", "adamw"), default="muon")
    p_cr.add_argument("--weight-decay", type=float, default=0.0)
    p_cr.add_argument("--peak-lr-override", type=float, default=None)
    p_cr.add_argument("--precision", type=str, choices=("bf16", "fp32"), default="bf16")
    p_cr.add_argument("--eval-max-sequences", type=int, default=2048)
    p_cr.add_argument("--eval-draws", type=int, default=4)
    p_cr.add_argument("--seed", type=int, default=20261209)
    p_cr.add_argument("--device", type=str, default=None)
    p_cr.add_argument("--cache-dir", type=Path, default=None)
    p_cr.add_argument(
        "--trajectory-points",
        type=int,
        default=32,
        help="Log-spaced epochs where c_j(E) is read and the weights are kept (E/2, 0.9 E and E are always added).",
    )
    p_cr.add_argument("--checkpoint-interval-sec", type=float, default=300.0)

    # 7. queue-supply-collapse
    p_qs = sub.add_parser(
        "queue-supply-collapse",
        help="Emit Config B's natural-data runs at the reference M: the demand design's tiers, seeds and template.",
    )
    p_qs.add_argument("--queue-json", type=Path, required=True)
    p_qs.add_argument(
        "--frozen-demand-json",
        type=Path,
        default=None,
        help="Default: configs/prospective_validation/frozen_demand_predictions.json of this checkout.",
    )

    # 8. evaluate-supply-collapse
    p_es = sub.add_parser(
        "evaluate-supply-collapse",
        help="Measure delta_pred and the horizontal log-shift delta_hat from whatever epochs and receipts exist.",
    )
    p_es.add_argument(
        "--calibration-dir",
        type=Path,
        action="append",
        default=[],
        help="calibrate-random-supply output directory (repeatable): finished records and running checkpoints.",
    )
    p_es.add_argument(
        "--reference-runs-dir",
        type=Path,
        required=True,
        help="Demand calibration receipts holding Config A's curve at the reference M (live/ beside it).",
    )
    p_es.add_argument("--runs-dir", type=Path, required=True, help="Config B receipts (live/ beside it).")
    p_es.add_argument("--output-receipt-json", type=Path, required=True)
    p_es.add_argument("--frozen-demand-json", type=Path, default=None)
    p_es.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    p_es.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED, help="Bootstrap RNG seed.")

    # 9. evaluate-common-core-holdout
    p_cc = sub.add_parser(
        "evaluate-common-core-holdout",
        help="Score the kept final weights of finished runs on the common-core holdout (inference only).",
    )
    p_cc.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Worker output directory with runs/ and checkpoints/; receipts go to its common_core_holdout/.",
    )
    p_cc.add_argument("--bundle-dir", type=Path, required=True)
    p_cc.add_argument("--core-m", type=int, default=COMMON_CORE_M, help="Tier whose unseen-homolog split is the holdout.")
    p_cc.add_argument(
        "--registered-runs-dir",
        type=Path,
        default=None,
        help="For retrained runs: registered receipts of the same run ids, to record the retraining deviation.",
    )
    p_cc.add_argument(
        "--run-id",
        action="append",
        default=[],
        help="Evaluate only this run (repeatable). Default: every finished run that lacks its common-core receipt.",
    )
    p_cc.add_argument("--device", type=str, default=None)

    # 10. analyze-common-core-holdout
    p_ca = sub.add_parser(
        "analyze-common-core-holdout",
        help="Compare every M against the common-core tier on the common-core holdout, from whatever receipts exist.",
    )
    p_ca.add_argument(
        "--common-core-dir",
        type=Path,
        action="append",
        required=True,
        help="A common_core_holdout/ directory of receipts (repeatable).",
    )
    p_ca.add_argument("--output-json", type=Path, required=True)
    p_ca.add_argument("--frozen-demand-json", type=Path, default=None, help="Source of the published K_reuse law.")
    p_ca.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    p_ca.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED, help="Bootstrap RNG seed.")

    # Prequential demand probe (single-pass runs; no frozen file)
    p_pq = sub.add_parser(
        "queue-prequential-demand-probe",
        help="Queue one single-pass run per M tier, probe size and seed of the demand design.",
    )
    p_pq.add_argument("--queue-json", type=Path, required=True)
    p_pq.add_argument("--frozen-demand-json", type=Path, default=None, help="Source of the demand design (read only).")

    p_pw = sub.add_parser(
        "run-prequential-demand-probe-worker",
        help="Execute queued single-pass probe runs under torchrun DDP, writing a step log and a receipt per run.",
    )
    p_pw.add_argument("--queue-json", type=Path, required=True)
    p_pw.add_argument("--out-dir", type=Path, required=True)
    p_pw.add_argument("--bundle-dir", type=Path, required=True)
    p_pw.add_argument("--max-runs", type=int, default=None)
    p_pw.add_argument("--device", type=str, default=None)

    p_pa = sub.add_parser(
        "analyze-prequential-demand-probe",
        help="K_hat(M) per size from the finished probe runs with the flagship's estimator, and the laws fitted to it.",
    )
    p_pa.add_argument("--probe-dir", type=Path, required=True, help="Worker output directory (runs/ and step_logs/).")
    p_pa.add_argument("--output-json", type=Path, required=True)
    p_pa.add_argument("--frozen-demand-json", type=Path, default=None, help="Source of the tier roles and the published exponent.")
    p_pa.add_argument(
        "--m-full",
        type=float,
        action="append",
        default=[],
        help="Superfamily count to extrapolate the fitted laws to, at the probe's corpus size (repeatable).",
    )
    p_pa.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    p_pa.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED, help="Bootstrap RNG seed.")
    p_pa.add_argument(
        "--published-corpus-json",
        type=Path,
        default=None,
        help=(
            "The sealed receipt the frozen prediction cites (`published_prior.source_path`), read only to size the "
            "corpora the published law was calibrated on; without it the law is not read against their raw size."
        ),
    )

    # Prequential estimator suite (controls and application; no frozen file)
    p_sq = sub.add_parser(
        "queue-prequential-estimator-suite",
        help="Queue the controls or the application of the prequential estimators beside the single pass.",
    )
    p_sq.add_argument("--queue-json", type=Path, required=True)
    p_sq.add_argument("--stage", choices=(*PROBE_CONTROL_SCALES, "application"), required=True)
    p_sq.add_argument("--frozen-demand-json", type=Path, default=None, help="Source of the demand design (read only).")
    p_sq.add_argument("--m-tiers", type=int, nargs="+", default=None, help="Application: the M tiers to queue (default: every tier of the design).")
    p_sq.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Number of design seeds at which the default learner's block ladders run; every other run uses the first.",
    )
    p_sq.add_argument(
        "--large-size-m",
        type=int,
        nargs="*",
        default=[PROBE_PILOT_M],
        help="Application: M tiers whose top two rungs also train the largest size.",
    )
    p_sq.add_argument(
        "--horizon-epochs",
        type=int,
        default=PROBE_BLOCK_HORIZON_EPOCHS,
        help="Cap on a block rung's training, in epochs of its prefix; another value queues the rungs under their own ids.",
    )

    p_sw = sub.add_parser(
        "run-prequential-estimator-suite-worker",
        help="Execute queued suite runs under torchrun DDP, writing a receipt per run and a step log per online run.",
    )
    p_sw.add_argument("--queue-json", type=Path, required=True)
    p_sw.add_argument("--out-dir", type=Path, required=True)
    p_sw.add_argument("--bundle-dir", type=Path, default=None, help="Fixed-D bundle; needed by every stage but cpu_controls.")
    p_sw.add_argument("--max-runs", type=int, default=None)
    p_sw.add_argument("--device", type=str, default=None)

    p_sa = sub.add_parser(
        "analyze-prequential-estimator-suite",
        help="Read the estimators from the finished suite runs: block ladders, online runs, controls and K_hat against M.",
    )
    p_sa.add_argument("--suite-dir", type=Path, required=True, help="Worker output directory (runs/ and step_logs/).")
    p_sa.add_argument("--output-json", type=Path, required=True)
    p_sa.add_argument("--frozen-demand-json", type=Path, default=None, help="Source of the tier roles and the published exponent.")
    p_sa.add_argument(
        "--m-full",
        type=float,
        action="append",
        default=[],
        help="Superfamily count to extrapolate the fitted laws to, at the suite's corpus size (repeatable).",
    )

    p_pt = sub.add_parser(
        "tabulate-planted-code-lengths",
        help="Tabulate the exact code of a planted position against its parameter count (closed form, no training).",
    )
    p_pt.add_argument("--output-json", type=Path, required=True)
    p_pt.add_argument("--concentrations", type=float, nargs="+", default=list(PLANTED_CODE_TABLE_CONCENTRATIONS))
    p_pt.add_argument("--sequences-per-family", type=int, nargs="+", default=list(PLANTED_CODE_TABLE_SEQUENCES))

    # 11. run-worker
    p_wk = sub.add_parser(
        "run-worker",
        help="Execute queued prospective runs under multi-GPU torchrun DDP + Spot resume + blind gate.",
    )
    p_wk.add_argument("--queue-json", type=Path, required=True)
    p_wk.add_argument("--out-dir", type=Path, required=True)
    p_wk.add_argument("--bundle-dir", type=Path, required=True)
    p_wk.add_argument("--allow-phase", type=str, choices=ALLOWED_PHASES, required=True)
    p_wk.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Code bundle root holding the shipped frozen file (default: this checkout); Git is not required.",
    )
    p_wk.add_argument(
        "--skip-git-head-check",
        action="store_true",
        help="Ignored (accepted for existing launchers): workers never consult Git; blind specs always verify SHA-256.",
    )
    p_wk.add_argument("--max-runs", type=int, default=None)
    p_wk.add_argument("--device", type=str, default=None)
    p_wk.add_argument("--no-resume", action="store_true")
    p_wk.add_argument("--checkpoint-interval-sec", type=float, default=300.0)
    p_wk.add_argument("--heartbeat-interval-sec", type=float, default=30.0)
    p_wk.add_argument(
        "--common-core-m",
        type=int,
        default=None,
        help="Also score each run's final weights on the unseen-homolog split of this tier (retraining workers: 512).",
    )
    p_wk.add_argument(
        "--registered-runs-dir",
        type=Path,
        default=None,
        help="With --common-core-m: registered receipts of the same run ids, to record the retraining deviation.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cmd = str(args.subcommand)

    try:
        if cmd in ("build-demand-bundles", "build-exp1-bundles"):
            res = build_fixed_d_demand_bundles(
                args.output_bundle_dir,
                source_bundle_dir=args.source_bundle_dir,
                train_npz=args.train_npz,
                extra_train_npzs=args.extra_train_npz,
                unseen_fold_npz=args.unseen_fold_npz,
                train_fasta=args.train_fasta,
                cath_tsv=args.cath_tsv,
                unseen_fold_fasta=args.unseen_fold_fasta,
                target_d_tokens=args.target_d_tokens,
                calibration_m_tiers=_parse_csv_ints(args.calibration_m_tiers),
                blind_m_tiers=_parse_csv_ints(args.blind_m_tiers),
                token_abs_tol=args.token_abs_tol,
                n_length_bins=args.n_length_bins,
                max_tv_distance=args.max_tv_distance,
                max_mean_len_rel_diff=args.max_mean_len_rel_diff,
                min_len=args.min_len,
                max_len=args.max_len,
                n_unseen_fold_eval=args.n_unseen_fold_eval,
                n_unseen_homolog_eval=args.n_unseen_homolog_eval,
                n_train_eval=args.n_train_eval,
                diamond_bin=args.diamond_bin,
                seed=args.seed,
            )
            print(json.dumps({"status": "ok", "all_m_tiers": res["all_m_tiers"]}, indent=2))
            return 0

        if cmd in ("queue-demand-calibration", "queue-exp1-stage1"):
            res = queue_demand_calibration_specs(
                args.queue_json,
                calibration_m_tiers=_parse_csv_ints(args.calibration_m_tiers),
                capacity_tiers=_parse_csv_strs(args.capacity_tiers),
                multi_seed_tiers=_parse_csv_strs(args.multi_seed_tiers),
                seeds=_parse_csv_ints(args.seeds),
                target_d_tokens=args.target_d_tokens,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum_steps,
                precision=args.precision,
                eval_draws=args.eval_draws,
                eval_max_sequences=args.eval_max_sequences,
                max_allowed_calibration_m=args.max_allowed_calibration_m,
            )
            print(json.dumps({"status": "ok", "n_specs": res["n_specs"]}, indent=2))
            return 0

        if cmd == "freeze-demand-predictions":
            res = freeze_demand_predictions(
                args.runs_dir,
                args.output_pred_json,
                queue_jsons=args.queue_json,
                blind_m_tiers=_parse_csv_ints(args.blind_m_tiers),
                sizing_receipt_json=args.sizing_receipt_json,
                n_bootstrap=args.n_bootstrap,
                bootstrap_seed=args.seed,
                live_dir=args.live_dir,
                exclude_run_ids=_parse_exclusions(args.exclude_run_id),
                diagnostic=bool(args.diagnostic),
            )
            primary = res["statistics"][res["primary"]["observable"]][res["primary"]["theta"]]
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "schema": res["schema"],
                        "analysis_tiers": res["analysis_tiers"],
                        "primary_status": primary["status"],
                        "primary_predictions": {
                            mid: mdl["predicted_P_theta"] for mid, mdl in primary.get("models", {}).items()
                        },
                    },
                    indent=2,
                )
            )
            return 0

        if cmd == "queue-demand-blind":
            res = queue_demand_blind_specs(
                args.queue_json,
                frozen_pred_json=args.frozen_pred_json,
                repo_root=args.repo_root,
            )
            print(json.dumps({"status": "ok", "n_specs": res["n_specs"]}, indent=2))
            return 0

        if cmd == "evaluate-demand-blind":
            res = evaluate_demand_blind(
                args.runs_dir,
                args.output_receipt_json,
                frozen_pred_json=args.frozen_pred_json,
                repo_root=args.repo_root,
                live_dir=args.live_dir,
            )
            print(json.dumps({"status": "ok", "verdict": res["verdict"], "primary": res["primary"]}, indent=2))
            return 0

        if cmd == "calibrate-random-supply":
            res = calibrate_pure_random_supply(
                args.out_dir,
                configs=_parse_csv_strs(args.configs),
                calibration_scale_id=args.calibration_scale,
                d_rand_master_tokens=args.d_rand_tokens,
                scale_pool_with_p=not bool(args.no_scale_pool_with_p),
                pool_tokens_per_param=args.pool_tokens_per_param,
                epochs=args.epochs,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum_steps,
                optimizer_name=args.optimizer,
                weight_decay=args.weight_decay,
                peak_lr_override=args.peak_lr_override,
                precision=args.precision,
                eval_max_sequences=args.eval_max_sequences,
                eval_draws=args.eval_draws,
                seed=args.seed,
                device=args.device,
                cache_dir=args.cache_dir,
                trajectory_points=args.trajectory_points,
                checkpoint_interval_sec=args.checkpoint_interval_sec,
            )
            if not (dist.is_available() and dist.is_initialized() and dist.get_rank() != 0):
                sup = res["supply"]
                key_epochs = {res["epochs"] // 2, (9 * res["epochs"]) // 10, res["epochs"]}
                c_summary = {
                    k: {str(pt["epoch"]): pt["c_tot_t"] for pt in v["c_trajectory"] if pt["epoch"] in key_epochs}
                    for k, v in sup["configs"].items()
                }
                print(
                    json.dumps(
                        {
                            "status": "ok",
                            "H_ref": sup["H_ref"],
                            "H_ref_source": sup["H_ref_source"],
                            "c_tot_t_by_epoch": c_summary,
                        },
                        indent=2,
                    )
                )
            return 0

        if cmd == "queue-supply-collapse":
            res = queue_supply_collapse_specs(args.queue_json, frozen_demand_json=args.frozen_demand_json)
            print(json.dumps({"status": "ok", "phase": res["phase"], "n_specs": res["n_specs"]}, indent=2))
            return 0

        if cmd == "evaluate-supply-collapse":
            res = evaluate_supply_collapse(
                args.calibration_dir,
                args.reference_runs_dir,
                args.runs_dir,
                args.output_receipt_json,
                frozen_demand_json=args.frozen_demand_json,
                n_bootstrap=args.n_bootstrap,
                bootstrap_seed=args.seed,
            )
            print(json.dumps({k: res[k] for k in ("reading", "prediction", "shift")}, indent=2))
            return 0

        if cmd == "evaluate-common-core-holdout":
            res = evaluate_common_core_holdouts(
                args.out_dir,
                bundle_dir=args.bundle_dir,
                core_m=args.core_m,
                registered_runs_dir=args.registered_runs_dir,
                run_ids=args.run_id,
                device=args.device,
            )
            if not (dist.is_available() and dist.is_initialized() and dist.get_rank() != 0):
                print(json.dumps(res, indent=2))
            return 1 if res["refused"] else 0

        if cmd == "analyze-common-core-holdout":
            res = analyze_common_core_holdout(
                args.common_core_dir,
                args.output_json,
                frozen_demand_json=args.frozen_demand_json,
                n_bootstrap=args.n_bootstrap,
                bootstrap_seed=args.seed,
            )
            print(json.dumps({key: res[key] for key in ("reading", "n_runs_by_m", "outside_registered_design", "reload_check", "reproduction")}, indent=2))
            return 0

        if cmd == "queue-prequential-demand-probe":
            res = build_probe_queue(args.queue_json, frozen_demand_json=args.frozen_demand_json)
            print(json.dumps({key: val for key, val in res.items() if key != "specs"}, indent=2))
            return 0

        if cmd == "analyze-prequential-demand-probe":
            res = analyze_prequential_demand_probe(
                args.probe_dir,
                args.output_json,
                frozen_demand_json=args.frozen_demand_json,
                m_full=args.m_full,
                n_bootstrap=args.n_bootstrap,
                bootstrap_seed=args.seed,
                published_corpus_json=args.published_corpus_json,
            )
            print(json.dumps({"n_runs": res["n_runs"], "reading": res["reading"]}, indent=2))
            return 0

        if cmd == "run-prequential-demand-probe-worker":
            res = run_probe_worker_queue(
                args.queue_json,
                args.out_dir,
                bundle_dir=args.bundle_dir,
                max_runs=args.max_runs,
                device=args.device,
            )
            if not (dist.is_available() and dist.is_initialized() and dist.get_rank() != 0):
                print(json.dumps(res, indent=2))
            return 0

        if cmd == "queue-prequential-estimator-suite":
            res = build_prequential_suite_queue(
                args.queue_json,
                stage=args.stage,
                frozen_demand_json=args.frozen_demand_json,
                m_tiers=args.m_tiers,
                large_size_m_tiers=args.large_size_m,
                horizon_epochs=args.horizon_epochs,
                n_seeds=args.seeds,
            )
            print(json.dumps({**{key: val for key, val in res.items() if key != "runs"}, "run_ids": [r["run_spec"]["run_id"] for r in res["runs"]]}, indent=2))
            return 0

        if cmd == "analyze-prequential-estimator-suite":
            res = analyze_prequential_suite(args.suite_dir, args.output_json, frozen_demand_json=args.frozen_demand_json, m_full=args.m_full)
            print(json.dumps({"n_runs": res["n_runs"], "reading": res["reading"]}, indent=2))
            return 0

        if cmd == "tabulate-planted-code-lengths":
            res = tabulate_planted_code_lengths(args.output_json, concentrations=args.concentrations, sequences_per_family=args.sequences_per_family)
            print(json.dumps({"schema": res["schema"], "concentrations": list(res["by_concentration"])}, indent=2))
            return 0

        if cmd == "run-prequential-estimator-suite-worker":
            res = run_prequential_suite_worker(
                args.queue_json,
                args.out_dir,
                bundle_dir=args.bundle_dir,
                max_runs=args.max_runs,
                device=args.device,
            )
            if not (dist.is_available() and dist.is_initialized() and dist.get_rank() != 0):
                print(json.dumps(res, indent=2))
            return int(res["exit_code"]) if res.get("status") == "preempted" else 0

        if cmd == "run-worker":
            res = run_prospective_worker_queue(
                args.queue_json,
                args.out_dir,
                bundle_dir=args.bundle_dir,
                allow_phase=args.allow_phase,
                code_root=args.repo_root,
                max_runs=args.max_runs,
                device=args.device,
                resume=not bool(args.no_resume),
                checkpoint_interval_sec=args.checkpoint_interval_sec,
                heartbeat_interval_sec=args.heartbeat_interval_sec,
                install_signal_handlers=True,
                common_core_m=args.common_core_m,
                registered_runs_dir=args.registered_runs_dir,
            )
            if not (dist.is_available() and dist.is_initialized() and dist.get_rank() != 0):
                print(json.dumps(res, indent=2))
            if res.get("status") == "preempted":
                return int(res.get("exit_code", PREEMPT_EXIT_CODE))
            return 0

        raise ValueError(f"Unhandled subcommand {cmd!r}")
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
