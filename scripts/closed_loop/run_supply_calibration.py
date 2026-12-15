"""CLI runner for supply capacity calibration across scales, objectives, and invariance ablations."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import write_json_with_sha256
from src.infosd.closed_loop.data import init_closed_loop_distributed, sanitize_json
from src.infosd.closed_loop.supply import (
    SupplyCalibrationConfig,
    VALID_LR_SCALING_MODES,
    VALID_TARGET_HEADS,
    run_supply_calibration,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--objective", default="mlm_15")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--peak-lr", type=float, default=None)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--lr-table", type=Path, default=None)
    parser.add_argument("--lr-scaling-mode", choices=list(VALID_LR_SCALING_MODES), default="smooth_width")
    parser.add_argument("--lr-mult", type=float, default=1.0)
    parser.add_argument("--target-head", choices=list(VALID_TARGET_HEADS), default="aa20")
    parser.add_argument("--cont-dim", type=int, default=1)
    parser.add_argument("--tolerance-eps", type=float, default=0.15)
    parser.add_argument("--target-bits-per-param", type=float, default=7.20)
    parser.add_argument("--fixed-steps-per-epoch", type=int, default=25)
    parser.add_argument("--steps-per-epoch", type=int, default=25)
    parser.add_argument("--max-global-batch-seqs", type=int, default=2048)
    parser.add_argument("--micro-batch-seqs", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--min-epochs-before-plateau", type=int, default=40)
    parser.add_argument("--min-c-for-plateau", type=float, default=0.05)
    parser.add_argument("--compile", "--use-compile", dest="compile", action="store_true")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    dev, is_dist, rank = init_closed_loop_distributed(timeout_minutes=30)
    try:
        cfg = SupplyCalibrationConfig(
            n_layers=args.n_layers,
            objective=args.objective,
            optimizer=args.optimizer,
            precision=args.precision,
            weight_decay=args.weight_decay,
            peak_lr=args.peak_lr,
            muon_lr=args.muon_lr,
            lr_table_path=args.lr_table,
            lr_scaling_mode=args.lr_scaling_mode,
            lr_mult=args.lr_mult,
            target_head=args.target_head,
            cont_dim=args.cont_dim,
            tolerance_eps=args.tolerance_eps,
            target_bits_per_param=args.target_bits_per_param,
            fixed_steps_per_epoch=(None if args.fixed_steps_per_epoch <= 0 else args.fixed_steps_per_epoch),
            steps_per_epoch=args.steps_per_epoch,
            max_global_batch_seqs=args.max_global_batch_seqs,
            micro_batch_seqs=args.micro_batch_seqs,
            max_epochs=args.max_epochs,
            min_epochs_before_plateau=args.min_epochs_before_plateau,
            min_c_for_plateau=args.min_c_for_plateau,
            use_compile=args.compile,
            seed=args.seed,
            checkpoint_path=args.checkpoint_path,
        )
        def _on_progress(rec: dict) -> None:
            print(
                f"[supply:{args.objective}:{args.target_head}:L{args.n_layers}] epoch={rec['epoch']} phase={rec['phase']} "
                f"L_T={rec['L_T']:.4f} c={rec['c']:.4f} c_backbone={rec['c_backbone']:.4f} (+/-{rec['c_se_3set']:.4f})",
                flush=True,
            )

        res = run_supply_calibration(cfg, device=dev, progress_callback=_on_progress)
        if rank == 0:
            write_json_with_sha256(args.output_json, sanitize_json(res))
            if args.checkpoint_path is not None:
                args.checkpoint_path.unlink(missing_ok=True)
                args.checkpoint_path.with_name(args.checkpoint_path.name + ".tmp").unlink(missing_ok=True)
    finally:
        if is_dist:
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
