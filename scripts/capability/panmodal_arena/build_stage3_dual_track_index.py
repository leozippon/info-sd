#!/usr/bin/env python3
"""Build Zero-Copy Stage-3 Dual-Track Corpus Indices (Track A Zero-Leakage & Track B Open-Comparable) + WSD Bifurcation Plan."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
from typing import Any

# Enforce strictly CPU-only execution before importing any package modules
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if importlib.util.find_spec("torch") is None:  # pragma: no cover - lightweight storage hub nodes
    for _pkg_name, _pkg_rel in (
        ("src", "src"),
        ("src.capability", "src/capability"),
        ("src.capability.panmodal_arena", "src/capability/panmodal_arena"),
    ):
        if _pkg_name not in sys.modules:
            _mod = types.ModuleType(_pkg_name)
            _mod.__path__ = [str(REPO_ROOT / _pkg_rel)]  # type: ignore[attr-defined]
            sys.modules[_pkg_name] = _mod

from src.capability.panmodal_arena.dual_track_index import (  # noqa: E402
    DualTrackCorpusIndex,
    Stage3BifurcationSpec,
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_BRANCH_MODES,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    TRACK_B_ID,
    WSD_BIFURCATION_DEFAULT_FILENAME,
    WSD_FORK_CHECKPOINT_FILENAME,
    build_track_a_zero_leakage_index,
    build_track_b_open_comparable_index,
    build_wsd_bifurcation_plan,
)
from src.capability.panmodal_arena.megacorpus import (  # noqa: E402
    assert_safe_storage_mount,
    enforce_cpu_only_worker_limits,
)
from src.capability.supply_demand.spec import assert_no_forbidden_infra_strings  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--megacorpus-root",
        type=Path,
        required=True,
        help="Root directory containing seq_shards/, struct3d_shards/, and optional *_open_complement_shards/.",
    )
    p.add_argument(
        "--complement-root",
        type=Path,
        default=None,
        help="Optional separate root holding seq_open_complement_shards/ and struct3d_open_complement_shards/.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for index & WSD bifurcation JSON manifests (defaults to --megacorpus-root).",
    )
    p.add_argument(
        "--shield-dir",
        type=Path,
        default=None,
        help="Optional shield directory (containing holdout_sha256.bin) for exact test-sequence audit.",
    )
    p.add_argument(
        "--tracks",
        choices=("both", "track_a", "track_b"),
        default="both",
        help="Which Stage-3 corpus track index(es) to build.",
    )
    p.add_argument(
        "--skip-binary-sha256",
        action="store_true",
        help="Verify manifest .sha256 sidecars and exact binary byte counts without re-hashing multi-GB .bin payloads.",
    )
    p.add_argument(
        "--require-nonempty",
        action="store_true",
        help="Fail fast if an indexed track has 0 total sequence and 3D shards.",
    )
    p.add_argument(
        "--require-nonempty-complement",
        action="store_true",
        help="Fail fast if Track B has 0 open_comparable_complement shards.",
    )

    # WSD 70%-80% plateau bifurcation plan options
    p.add_argument("--skip-bifurcation-plan", action="store_true")
    p.add_argument("--total-tokens", type=int, default=25_000_000_000)
    p.add_argument("--global-batch-tokens", type=int, default=1_048_576)
    p.add_argument("--global-batch-samples", type=int, default=256)
    p.add_argument("--warmup-fraction", type=float, default=0.02)
    p.add_argument("--bifurcation-fraction", type=float, default=0.75)
    p.add_argument("--cooldown-fraction", type=float, default=0.20)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--track-b-mode", choices=TRACK_B_BRANCH_MODES, default="fork_from_track_a_wsd_plateau")
    p.add_argument("--track-b-branch-tokens-override", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261207)

    # Storage & CPU worker safety guards
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--min-free-gib", type=float, default=80.0)
    p.add_argument("--allow-root-overlay", action="store_true")
    return p


def run_build_stage3_dual_track_index(args: argparse.Namespace) -> dict[str, Any]:
    enforce_cpu_only_worker_limits(max_threads=min(24, max(1, int(args.threads))), nice_level=15)

    root = Path(args.megacorpus_root).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir is not None else root
    assert_safe_storage_mount(
        out_dir,
        min_free_gib=float(args.min_free_gib),
        forbid_root_overlay=not bool(args.allow_root_overlay),
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    verify_sha = not bool(args.skip_binary_sha256)
    summary: dict[str, Any] = {"tracks": {}}

    track_a_idx_obj: DualTrackCorpusIndex | None = None
    track_b_idx_obj: DualTrackCorpusIndex | None = None

    if args.tracks in ("both", "track_a"):
        ta_path = out_dir / TRACK_A_DEFAULT_INDEX_FILENAME
        ta_doc = build_track_a_zero_leakage_index(
            root,
            output_path=ta_path,
            shield_dir=args.shield_dir,
            verify_binary_sha256=verify_sha,
            require_nonempty=bool(args.require_nonempty),
        )
        track_a_idx_obj = DualTrackCorpusIndex.load(ta_path, megacorpus_root=root)
        summary["tracks"][TRACK_A_ID] = {
            "index_file": ta_path.name,
            "index_sha256": track_a_idx_obj.index_sha256,
            "n_seq_shards": len(ta_doc["seq_shards"]),
            "n_struct3d_shards": len(ta_doc["struct3d_shards"]),
            "total_sequences": ta_doc["total_sequences"],
            "total_sequence_tokens": ta_doc["total_sequence_tokens"],
            "total_structures_3d": ta_doc["total_structures_3d"],
            "total_residues_3d": ta_doc["total_residues_3d"],
            "composition": ta_doc["composition"],
        }

    if args.tracks in ("both", "track_b"):
        tb_path = out_dir / TRACK_B_DEFAULT_INDEX_FILENAME
        tb_doc = build_track_b_open_comparable_index(
            root,
            output_path=tb_path,
            complement_root=args.complement_root,
            shield_dir=args.shield_dir,
            verify_binary_sha256=verify_sha,
            require_nonempty_complement=bool(args.require_nonempty_complement),
            require_nonempty=bool(args.require_nonempty),
        )
        track_b_idx_obj = DualTrackCorpusIndex.load(tb_path, megacorpus_root=root)
        summary["tracks"][TRACK_B_ID] = {
            "index_file": tb_path.name,
            "index_sha256": track_b_idx_obj.index_sha256,
            "n_seq_shards": len(tb_doc["seq_shards"]),
            "n_struct3d_shards": len(tb_doc["struct3d_shards"]),
            "total_sequences": tb_doc["total_sequences"],
            "total_sequence_tokens": tb_doc["total_sequence_tokens"],
            "total_structures_3d": tb_doc["total_structures_3d"],
            "total_residues_3d": tb_doc["total_residues_3d"],
            "composition": tb_doc["composition"],
            "deduplication_summary": tb_doc["deduplication_summary"],
        }

    if not bool(args.skip_bifurcation_plan):
        bif_path = out_dir / WSD_BIFURCATION_DEFAULT_FILENAME
        spec = Stage3BifurcationSpec(
            total_tokens=int(args.total_tokens),
            global_batch_tokens=int(args.global_batch_tokens),
            warmup_fraction=float(args.warmup_fraction),
            bifurcation_fraction=float(args.bifurcation_fraction),
            cooldown_fraction=float(args.cooldown_fraction),
            min_lr_ratio=float(args.min_lr_ratio),
            track_b_mode=str(args.track_b_mode),
            track_b_branch_tokens_override=args.track_b_branch_tokens_override,
            global_batch_samples=int(args.global_batch_samples),
            seed=int(args.seed),
            track_a_index_relpath=TRACK_A_DEFAULT_INDEX_FILENAME,
            track_b_index_relpath=TRACK_B_DEFAULT_INDEX_FILENAME,
            fork_checkpoint_filename=WSD_FORK_CHECKPOINT_FILENAME,
        )
        plan = build_wsd_bifurcation_plan(
            spec,
            track_a_index=track_a_idx_obj,
            track_b_index=track_b_idx_obj,
            output_path=bif_path,
        )
        summary["wsd_bifurcation_plan"] = {
            "plan_file": bif_path.name,
            "total_steps": plan.total_steps,
            "warmup_steps": plan.warmup_steps,
            "bifurcation_step": plan.bifurcation_step,
            "lr_multiplier_at_bifurcation": plan.lr_multiplier_at_bifurcation,
            "track_a_cooldown_steps": plan.track_a_cooldown_steps,
            "track_b_mode": spec.track_b_mode,
            "track_b_branch_steps": plan.track_b_branch_steps,
            "fork_checkpoint_filename": spec.fork_checkpoint_filename,
        }

    assert_no_forbidden_infra_strings(summary, label="build_stage3_dual_track_index_summary")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_build_stage3_dual_track_index(args)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
