#!/usr/bin/env python3
"""CLI Orchestrator & Multi-GPU DDP Worker for Prospective InfoSD Demand & Supply Blind Validation.

Subcommands (legacy `*-exp1*` / `*-exp2*` aliases remain accepted):
  Demand Diversity Matrix (Fixed-D = 64M Superfamily Diversity M x Capacity P Blind Matrix):
    - build-demand-bundles
    - queue-demand-calibration
    - freeze-demand-predictions
    - queue-demand-blind
    - evaluate-demand-blind

  Supply Data Collapse (Fixed-Corpus Varying Per-Parameter Supply c(14) Blind Test & Zero-Refit Collapse):
    - calibrate-random-supply
    - queue-supply-calibration
    - freeze-supply-predictions
    - queue-supply-blind
    - evaluate-supply-collapse

  Shared Multi-GPU DDP / Spot-Safe Worker:
    - run-worker --allow-phase {calibration,blind,...}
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
    CONFIG_A_ID,
    CONFIG_B_ID,
    CONFIG_C_MLM40_ID,
    DEFAULT_BPE_VOCAB_SIZE,
    DEFAULT_D_RAND_TOKENS,
    DEFAULT_EVAL_DRAWS,
    DEFAULT_MULTI_SEED_TIERS,
    DEFAULT_PROSPECTIVE_SEEDS,
    DEFAULT_TARGET_D_TOKENS,
    DEFAULT_TARGET_EPOCHS,
    DEMAND_BLIND_M_TIERS,
    DEMAND_CALIBRATION_M_TIERS,
    PROSPECTIVE_CAPACITY_TIERS,
    build_fixed_d_demand_bundles,
    calibrate_pure_random_supply,
    evaluate_demand_blind,
    evaluate_supply_collapse,
    freeze_demand_predictions,
    freeze_supply_predictions,
    queue_demand_blind_specs,
    queue_demand_calibration_specs,
    queue_supply_blind_specs,
    queue_supply_calibration_specs,
    run_prospective_worker_queue,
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
        help="Fit calibration M curves and write pre-registered frozen_demand_predictions.json.",
    )
    p_fd.add_argument("--runs-dir", type=Path, required=True)
    p_fd.add_argument("--output-pred-json", type=Path, required=True)
    p_fd.add_argument(
        "--calibration-m-tiers",
        type=str,
        default=",".join(str(m) for m in DEMAND_CALIBRATION_M_TIERS),
    )
    p_fd.add_argument(
        "--blind-m-tiers",
        type=str,
        default=",".join(str(m) for m in DEMAND_BLIND_M_TIERS),
    )
    p_fd.add_argument("--c-t-bpp", type=float, default=None)
    p_fd.add_argument("--n-bootstrap", type=int, default=1000)
    p_fd.add_argument("--seed", type=int, default=20261209)
    p_fd.add_argument("--repo-root", type=Path, default=None)

    # 4. queue-demand-blind (legacy alias: queue-exp1-stage2)
    p_q2 = sub.add_parser(
        "queue-demand-blind",
        aliases=["queue-exp1-stage2"],
        help="Verify Git-committed frozen_demand_predictions.json, then emit blind demand queue.",
    )
    p_q2.add_argument("--queue-json", type=Path, required=True)
    p_q2.add_argument("--frozen-pred-json", type=Path, required=True)
    p_q2.add_argument("--repo-root", type=Path, default=None)
    p_q2.add_argument("--skip-git-head-check", action="store_true")
    p_q2.add_argument(
        "--blind-m-tiers",
        type=str,
        default=",".join(str(m) for m in DEMAND_BLIND_M_TIERS),
    )
    _add_shared_queue_flags(p_q2)

    # 5. evaluate-demand-blind
    p_ed = sub.add_parser(
        "evaluate-demand-blind",
        help="Compare Git-committed demand predictions against blind M observations.",
    )
    p_ed.add_argument("--runs-dir", type=Path, required=True)
    p_ed.add_argument("--frozen-pred-json", type=Path, required=True)
    p_ed.add_argument("--output-receipt-json", type=Path, required=True)
    p_ed.add_argument("--repo-root", type=Path, default=None)
    p_ed.add_argument("--skip-git-head-check", action="store_true")

    # 6. calibrate-random-supply
    p_cr = sub.add_parser(
        "calibrate-random-supply",
        help="Measure pure-random c_j(14) (bits/param) across Configs A, B, C with zero natural data.",
    )
    p_cr.add_argument("--out-dir", type=Path, required=True)
    p_cr.add_argument(
        "--configs",
        type=str,
        default=f"{CONFIG_A_ID},{CONFIG_B_ID},{CONFIG_C_MLM40_ID}",
    )
    p_cr.add_argument("--calibration-scale", type=str, default="20m")
    p_cr.add_argument("--d-rand-tokens", type=int, default=DEFAULT_D_RAND_TOKENS)
    p_cr.add_argument(
        "--no-scale-pool-with-p",
        action="store_true",
        help="Disable P-proportional slice of the master random pool.",
    )
    p_cr.add_argument("--pool-tokens-per-param", type=float, default=0.80)
    p_cr.add_argument("--epochs", type=int, default=DEFAULT_TARGET_EPOCHS)
    p_cr.add_argument("--seq-len", type=int, default=256)
    p_cr.add_argument("--bpe-vocab-size", type=int, default=DEFAULT_BPE_VOCAB_SIZE)
    p_cr.add_argument("--config-c-mask-rate", type=float, default=None)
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

    # 7. queue-supply-calibration (legacy alias: queue-exp2-stage1)
    p_e2q1 = sub.add_parser(
        "queue-supply-calibration",
        aliases=["queue-exp2-stage1"],
        help="Emit supply calibration queue (Config A ONLY on fixed natural corpus).",
    )
    p_e2q1.add_argument("--queue-json", type=Path, required=True)
    p_e2q1.add_argument("--m-superfamilies", type=int, default=4096)
    _add_shared_queue_flags(p_e2q1)

    # 8. freeze-supply-predictions
    p_fs = sub.add_parser(
        "freeze-supply-predictions",
        help="Freeze zero-free-parameter P_hat_{90,j} = [c_A(14)/c_j(14)] P_{90,A} predictions.",
    )
    p_fs.add_argument("--runs-dir", type=Path, required=True)
    p_fs.add_argument("--random-supply-json", type=Path, required=True)
    p_fs.add_argument("--output-pred-json", type=Path, required=True)
    p_fs.add_argument("--m-superfamilies", type=int, default=4096)
    p_fs.add_argument(
        "--blind-configs",
        type=str,
        default=f"{CONFIG_B_ID},{CONFIG_C_MLM40_ID}",
    )
    p_fs.add_argument("--n-bootstrap", type=int, default=1000)
    p_fs.add_argument("--seed", type=int, default=20261209)
    p_fs.add_argument("--repo-root", type=Path, default=None)

    # 9. queue-supply-blind (legacy alias: queue-exp2-stage2)
    p_e2q2 = sub.add_parser(
        "queue-supply-blind",
        aliases=["queue-exp2-stage2"],
        help="Verify Git-committed frozen_supply_predictions.json, then emit Config B & C blind queue.",
    )
    p_e2q2.add_argument("--queue-json", type=Path, required=True)
    p_e2q2.add_argument("--frozen-pred-json", type=Path, required=True)
    p_e2q2.add_argument("--repo-root", type=Path, default=None)
    p_e2q2.add_argument("--skip-git-head-check", action="store_true")
    p_e2q2.add_argument(
        "--blind-configs",
        type=str,
        default=f"{CONFIG_B_ID},{CONFIG_C_MLM40_ID}",
    )
    p_e2q2.add_argument("--m-superfamilies", type=int, default=4096)
    p_e2q2.add_argument("--bpe-vocab-size", type=int, default=DEFAULT_BPE_VOCAB_SIZE)
    p_e2q2.add_argument("--config-c-mask-rate", type=float, default=None)
    _add_shared_queue_flags(p_e2q2)

    # 10. evaluate-supply-collapse
    p_es = sub.add_parser(
        "evaluate-supply-collapse",
        help="Evaluate blind supply P_90 predictions and zero-refit eta(14) data collapse.",
    )
    p_es.add_argument("--runs-dir", type=Path, required=True)
    p_es.add_argument("--frozen-pred-json", type=Path, required=True)
    p_es.add_argument("--output-receipt-json", type=Path, required=True)
    p_es.add_argument("--repo-root", type=Path, default=None)
    p_es.add_argument("--skip-git-head-check", action="store_true")

    # 11. run-worker
    p_wk = sub.add_parser(
        "run-worker",
        help="Execute queued prospective runs under multi-GPU torchrun DDP + Spot resume + blind gate.",
    )
    p_wk.add_argument("--queue-json", type=Path, required=True)
    p_wk.add_argument("--out-dir", type=Path, required=True)
    p_wk.add_argument("--bundle-dir", type=Path, required=True)
    p_wk.add_argument("--allow-phase", type=str, choices=ALLOWED_PHASES, required=True)
    p_wk.add_argument("--repo-root", type=Path, default=None)
    p_wk.add_argument("--skip-git-head-check", action="store_true")
    p_wk.add_argument("--max-runs", type=int, default=None)
    p_wk.add_argument("--device", type=str, default=None)
    p_wk.add_argument("--no-resume", action="store_true")
    p_wk.add_argument("--checkpoint-interval-sec", type=float, default=300.0)
    p_wk.add_argument("--heartbeat-interval-sec", type=float, default=30.0)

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
                calibration_m_tiers=_parse_csv_ints(args.calibration_m_tiers),
                blind_m_tiers=_parse_csv_ints(args.blind_m_tiers),
                c_t_bpp=args.c_t_bpp,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
                repo_root=args.repo_root,
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "alpha": res["infosd_demand_law_P90"]["alpha"],
                        "blind_predictions": res["blind_predictions"],
                    },
                    indent=2,
                )
            )
            return 0

        if cmd in ("queue-demand-blind", "queue-exp1-stage2"):
            res = queue_demand_blind_specs(
                args.queue_json,
                frozen_pred_json=args.frozen_pred_json,
                repo_root=args.repo_root,
                skip_git_head_check=bool(args.skip_git_head_check),
                blind_m_tiers=_parse_csv_ints(args.blind_m_tiers),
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
            )
            print(json.dumps({"status": "ok", "n_specs": res["n_specs"]}, indent=2))
            return 0

        if cmd == "evaluate-demand-blind":
            res = evaluate_demand_blind(
                args.runs_dir,
                args.frozen_pred_json,
                args.output_receipt_json,
                repo_root=args.repo_root,
                skip_git_head_check=bool(args.skip_git_head_check),
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "mean_infosd_rel_error_pct": res["mean_infosd_rel_error_pct"],
                        "mean_traditional_rel_error_pct": res["mean_traditional_rel_error_pct"],
                        "pi95_coverage_rate": res["pi95_coverage_rate"],
                    },
                    indent=2,
                )
            )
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
                bpe_vocab_size=args.bpe_vocab_size,
                config_c_mask_rate=args.config_c_mask_rate,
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
            )
            if not (dist.is_available() and dist.is_initialized() and dist.get_rank() != 0):
                c_summary = {k: v["c_t"] for k, v in res["configs"].items()}
                print(json.dumps({"status": "ok", "c_t": c_summary}, indent=2))
            return 0

        if cmd in ("queue-supply-calibration", "queue-exp2-stage1"):
            res = queue_supply_calibration_specs(
                args.queue_json,
                m_superfamilies=args.m_superfamilies,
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
            )
            print(json.dumps({"status": "ok", "n_specs": res["n_specs"]}, indent=2))
            return 0

        if cmd == "freeze-supply-predictions":
            res = freeze_supply_predictions(
                args.runs_dir,
                args.random_supply_json,
                args.output_pred_json,
                m_superfamilies=args.m_superfamilies,
                blind_configs=_parse_csv_strs(args.blind_configs),
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
                repo_root=args.repo_root,
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "K_reuse": res["K_reuse"],
                        "blind_predictions": res["blind_predictions"],
                    },
                    indent=2,
                )
            )
            return 0

        if cmd in ("queue-supply-blind", "queue-exp2-stage2"):
            res = queue_supply_blind_specs(
                args.queue_json,
                frozen_pred_json=args.frozen_pred_json,
                repo_root=args.repo_root,
                skip_git_head_check=bool(args.skip_git_head_check),
                blind_configs=_parse_csv_strs(args.blind_configs),
                m_superfamilies=args.m_superfamilies,
                capacity_tiers=_parse_csv_strs(args.capacity_tiers),
                multi_seed_tiers=_parse_csv_strs(args.multi_seed_tiers),
                seeds=_parse_csv_ints(args.seeds),
                target_d_tokens=args.target_d_tokens,
                epochs=args.epochs,
                bpe_vocab_size=args.bpe_vocab_size,
                config_c_mask_rate=args.config_c_mask_rate,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum_steps,
                precision=args.precision,
                eval_draws=args.eval_draws,
                eval_max_sequences=args.eval_max_sequences,
            )
            print(json.dumps({"status": "ok", "n_specs": res["n_specs"]}, indent=2))
            return 0

        if cmd == "evaluate-supply-collapse":
            res = evaluate_supply_collapse(
                args.runs_dir,
                args.frozen_pred_json,
                args.output_receipt_json,
                repo_root=args.repo_root,
                skip_git_head_check=bool(args.skip_git_head_check),
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "mean_infosd_rel_error_pct": res["mean_infosd_rel_error_pct"],
                        "zero_refit_data_collapse": res["zero_refit_data_collapse"],
                    },
                    indent=2,
                )
            )
            return 0

        if cmd == "run-worker":
            res = run_prospective_worker_queue(
                args.queue_json,
                args.out_dir,
                bundle_dir=args.bundle_dir,
                allow_phase=args.allow_phase,
                repo_root=args.repo_root,
                skip_git_head_check=bool(args.skip_git_head_check),
                max_runs=args.max_runs,
                device=args.device,
                resume=not bool(args.no_resume),
                checkpoint_interval_sec=args.checkpoint_interval_sec,
                heartbeat_interval_sec=args.heartbeat_interval_sec,
                install_signal_handlers=True,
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
