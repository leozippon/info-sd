#!/usr/bin/env python3
"""CLI for Prospective Full-Corpus Sizing Freeze & Iso-Architecture `0.5 P* / 1.0 P* / 2.0 P*` Controls.

Subcommands:
  - `freeze-flagship-sizing`: Solve prospective `P*(M_full, t)`, synthesize `0.5 P* / 1.0 P* / 2.0 P*` controls,
    and emit `frozen_flagship_sizing_predictions.json` (+ `.sha256` + `git_commit`).
  - `verify-freeze-committed`: Hard pre-launch Git-commit gate checking `frozen_flagship_sizing_predictions.json`
    is committed cleanly in `git HEAD`.
  - `emit-flagship-manifests` (`emit-stage3-manifests`): Enforce `verify_flagship_freeze_committed` and emit
    `0.5 P* / 1.0 P* / 2.0 P*` execution manifests compatible with `scripts/panmodal_arena/run_panmodal_flagship.py`.
  - `audit-control-receipts`: Audit completed `0.5 P* / 1.0 P* / 2.0 P*` receipts against sealed pre-launch predictions.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.panmodal_arena.megacorpus import enforce_cpu_only_worker_limits  # noqa: E402
from src.infosd.prospective_validation.flagship_adjacent_controls import (  # noqa: E402
    DEFAULT_FROZEN_PREDICTIONS_FILENAME,
    DEFAULT_SPARSE_MILESTONE_REAL_TOKENS,
    audit_prospective_control_receipts,
    emit_stage3_prospective_control_manifests,
    freeze_flagship_sizing_predictions,
    verify_flagship_freeze_committed,
)
from src.infosd.prospective_validation.geom_intervention import (  # noqa: E402
    write_canonical_infosd_json_with_sha256,
)

DEFAULT_CONTROLS_ROOT = Path("results/prospective_validation/flagship_controls")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prospective Full-Corpus Sizing Freeze & 0.5 P* / 1.0 P* / 2.0 P* Controls"
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 1. freeze-flagship-sizing
    p_frz = sub.add_parser(
        "freeze-flagship-sizing",
        help="Solve prospective P*(M_full, t) and emit frozen_flagship_sizing_predictions.json (+ .sha256)",
    )
    p_frz.add_argument("--sizing-json", type=Path, required=True, help="Calibrated full-corpus sizing JSON receipt")
    p_frz.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_CONTROLS_ROOT / DEFAULT_FROZEN_PREDICTIONS_FILENAME,
        help="Destination path for frozen_flagship_sizing_predictions.json",
    )
    p_frz.add_argument(
        "--sizing-regime",
        choices=("pure_sequence_b_ext_0", "panmodal_conditioned"),
        default="pure_sequence_b_ext_0",
    )
    p_frz.add_argument("--c-t-override", type=float, default=None)
    p_frz.add_argument("--b-ext-bits-override", type=float, default=None)
    p_frz.add_argument("--champion-family-override", type=str, default=None)
    p_frz.add_argument("--flagship-real-tokens", type=int, default=100_000_000_000)
    p_frz.add_argument(
        "--marginal-control-real-tokens",
        type=int,
        default=20_000_000_000,
        help="Realized non-padding token horizon (15B-25B) for the 2.0 P* diminishing-marginal-return control",
    )
    p_frz.add_argument(
        "--sparse-milestone-real-tokens",
        type=str,
        default=",".join(str(t) for t in DEFAULT_SPARSE_MILESTONE_REAL_TOKENS),
    )
    p_frz.add_argument("--target-global-real-tokens", type=int, default=1_048_576)
    p_frz.add_argument("--struct-batch-ratio", type=float, default=0.40)
    p_frz.add_argument("--pack-max-tokens", type=int, default=4096)
    p_frz.add_argument("--micro-batch-size", type=int, default=4)
    p_frz.add_argument("--max-seq-len", type=int, default=1024)
    p_frz.add_argument("--lambda-contact", type=float, default=0.05)
    p_frz.add_argument("--lambda-burial", type=float, default=0.03)
    p_frz.add_argument("--eval-arm-id", type=str, default="M2000")
    p_frz.add_argument("--tolerance", type=float, default=0.03)
    p_frz.add_argument("--repo-root", type=Path, default=None)
    p_frz.add_argument("--seed", type=int, default=20261209)

    # 2. verify-freeze-committed
    p_ver = sub.add_parser(
        "verify-freeze-committed",
        help="Verify frozen_flagship_sizing_predictions.json is committed cleanly in git HEAD",
    )
    p_ver.add_argument("--freeze-json", type=Path, required=True)
    p_ver.add_argument("--repo-root", type=Path, default=None)

    # 3. emit-flagship-manifests (alias: emit-stage3-manifests)
    p_emit = sub.add_parser(
        "emit-flagship-manifests",
        aliases=["emit-stage3-manifests"],
        help="Enforce git HEAD commit verification and emit 0.5 P* / 1.0 P* / 2.0 P* execution manifests",
    )
    p_emit.add_argument("--freeze-json", type=Path, required=True)
    p_emit.add_argument("--output-dir", type=Path, required=True)
    p_emit.add_argument("--repo-root", type=Path, default=None)

    # 4. audit-control-receipts
    p_aud = sub.add_parser(
        "audit-control-receipts",
        help="Compare completed 0.5 P* / 1.0 P* / 2.0 P* receipts against sealed pre-launch predictions",
    )
    p_aud.add_argument("--freeze-json", type=Path, required=True)
    p_aud.add_argument("--receipt-0p5", type=Path, required=True)
    p_aud.add_argument("--receipt-1p0", type=Path, required=True)
    p_aud.add_argument("--receipt-2p0", type=Path, default=None)
    p_aud.add_argument("--comparison-realized-tokens", type=int, default=None)
    p_aud.add_argument("--output-json", type=Path, required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    enforce_cpu_only_worker_limits(max_threads=4, nice_level=15)
    args = build_parser().parse_args(argv)

    if args.subcommand == "freeze-flagship-sizing":
        ms_toks = [int(x.strip()) for x in str(args.sparse_milestone_real_tokens).split(",") if x.strip()]
        doc = freeze_flagship_sizing_predictions(
            sizing_receipt_Or_path=args.sizing_json,
            output_json_path=args.output_json,
            sizing_regime=args.sizing_regime,
            c_t_override=args.c_t_override,
            b_ext_bits_override=args.b_ext_bits_override,
            champion_family_override=args.champion_family_override,
            flagship_real_tokens=int(args.flagship_real_tokens),
            marginal_control_real_tokens=int(args.marginal_control_real_tokens),
            sparse_milestone_real_tokens=ms_toks,
            target_global_real_tokens=int(args.target_global_real_tokens),
            struct_batch_ratio=float(args.struct_batch_ratio),
            pack_max_tokens=int(args.pack_max_tokens),
            micro_batch_size=int(args.micro_batch_size),
            max_seq_len=int(args.max_seq_len),
            lambda_contact=float(args.lambda_contact),
            lambda_burial=float(args.lambda_burial),
            eval_arm_id=args.eval_arm_id,
            tolerance=float(args.tolerance),
            repo_root=args.repo_root,
            seed=int(args.seed),
        )
        ctrls = doc["adjacent_scale_controls"]
        print(
            f"[freeze-flagship] Champion={doc['locked_champion_family']} | M_full={doc['M_full']:,} | "
            f"P*(M_full,t)={doc['P_star_M_t']:,.0f} | "
            f"0.5P*={ctrls['0.5_P_star']['realized_p_total']:,} | "
            f"1.0P*={ctrls['1.0_P_star']['realized_p_total']:,} | "
            f"2.0P*={ctrls['2.0_P_star']['realized_p_total']:,} -> {args.output_json}",
            flush=True,
        )
        return 0

    if args.subcommand == "verify-freeze-committed":
        ver = verify_flagship_freeze_committed(args.freeze_json, repo_root=args.repo_root)
        print(
            f"[verify-freeze] OK: {ver['git_relpath']} committed in HEAD={ver['head_commit'][:12]} "
            f"(sha256={ver['freeze_sha256'][:16]}...)",
            flush=True,
        )
        return 0

    if args.subcommand in ("emit-flagship-manifests", "emit-stage3-manifests"):
        man = emit_stage3_prospective_control_manifests(
            freeze_json_path=args.freeze_json,
            output_dir=args.output_dir,
            repo_root=args.repo_root,
        )
        print(
            f"[emit-flagship-manifests] Verified HEAD={man['freeze_committed_in_git_head'][:12]} -> "
            f"emitted 3 flagship control configs under {args.output_dir}",
            flush=True,
        )
        return 0

    if args.subcommand == "audit-control-receipts":
        rec_map = {
            "0.5_P_star": args.receipt_0p5,
            "1.0_P_star": args.receipt_1p0,
        }
        if args.receipt_2p0 is not None:
            rec_map["2.0_P_star"] = args.receipt_2p0
        audit = audit_prospective_control_receipts(
            args.freeze_json,
            rec_map,
            comparison_realized_tokens=args.comparison_realized_tokens,
        )
        write_canonical_infosd_json_with_sha256(args.output_json, audit)
        print(
            f"[audit-controls] checks={audit['hypothesis_checks']} -> {args.output_json}",
            flush=True,
        )
        return 0

    raise ValueError(f"Unknown subcommand {args.subcommand!r}")


if __name__ == "__main__":
    raise SystemExit(main())
