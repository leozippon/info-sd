#!/usr/bin/env python3
"""Generate the P2 Item 5 Stage-1 pure-random saturation anchors manifest (JSON + SHA-256).

Covers:
  - 35M AR (R=2.0, 1200 ep, DDP-preferred)
  - 150M AR (R=1.0, 800 ep, DDP-preferred)
  - 8M MLM-15% (R=1.0, 8000 ep, DDP-preferred)
  - 8M MDM (R=1.0, 16000 ep, DDP-preferred)
  - 8M V=8000 (tripeptide8000 AR at R=1.0, 2.0, 4.0)
  - 8M Muon (AR, MLM-15%, MDM at R=1.0, 2.0)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.infosd.memory_capacity.spec import (  # noqa: E402
    C_GRID_PRIOR_BITS_PER_PARAM,
    EVAL_EPOCHS,
    SCALE_SPECS,
    RunSpec,
    canonicalize_paradigm,
    get_vocab_mode_spec,
    slugify_token,
    solve_sequence_count_for_entropy,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.core.io_utils import write_json_with_sha256  # noqa: E402

MANIFEST_SCHEMA = "plm_parametric_capacity_p2_stage1_anchors_v1"


def _eval_epochs_up_to(max_epochs: int) -> tuple[int, ...]:
    pts = [int(e) for e in EVAL_EPOCHS if 1 <= int(e) <= int(max_epochs)]
    if not pts or pts[-1] != int(max_epochs):
        pts.append(int(max_epochs))
    return tuple(sorted(set(pts)))


def _build_anchor_run(
    *,
    run_id: str,
    track: str,
    paradigm: str,
    scale_id: str,
    multiplier: float,
    max_epochs: int,
    ddp_preferred: bool,
    vocab_mode: str = "aa20",
    optimizer: str = "adamw",
    muon_lr: float = 0.02,
    weight_decay: float = 0.0,
    precision: str = "bf16",
    data_seed: int = 20261127,
    model_seed: int = 20261128,
    min_steps_per_epoch: int = 16,
    adaptive_early_stop: bool = True,
) -> RunSpec:
    spec = SCALE_SPECS[scale_id]
    vm = get_vocab_mode_spec(vocab_mode)
    canon_paradigm = canonicalize_paradigm(paradigm)
    target_bits = float(multiplier) * C_GRID_PRIOR_BITS_PER_PARAM * float(spec.exact_non_embedding_params)
    n_sequences = solve_sequence_count_for_entropy(
        target_bits,
        seq_len=vm.default_seq_len,
        vocab_size=vm.vocab_size,
    )
    eval_epochs = _eval_epochs_up_to(max_epochs)
    return RunSpec(
        run_id=run_id,
        track=track,
        paradigm=canon_paradigm,
        scale_id=scale_id,
        multiplier=float(multiplier),
        n_sequences=int(n_sequences),
        max_epochs=int(max_epochs),
        eval_epochs=eval_epochs,
        weight_decay=float(weight_decay),
        precision=precision,
        seed=int(model_seed),
        data_seed=int(data_seed),
        save_checkpoint=False,
        ddp_preferred=bool(ddp_preferred),
        estimated_tokens=int(n_sequences) * int(vm.default_seq_len) * int(max_epochs),
        lr_schedule="wsd",
        min_lr_ratio=0.05,
        min_steps_per_epoch=int(min_steps_per_epoch),
        adaptive_early_stop=bool(adaptive_early_stop),
        delete_transient_ckpt_on_complete=True,
        optimizer=optimizer,
        muon_lr=float(muon_lr),
        vocab_mode=vm.mode_id,
    )


def build_p2_stage1_anchor_runs(
    *,
    data_seed: int = 20261127,
    model_seed: int = 20261128,
    min_steps_per_epoch: int = 16,
    muon_lr: float = 0.02,
    adaptive_early_stop: bool = True,
) -> list[RunSpec]:
    """Construct the 13 P2 Item 5 Stage-1 pure-random saturation anchor RunSpecs."""
    runs: list[RunSpec] = []

    # 1. High-scale & long-horizon pure-random saturation anchors (DDP-preferred)
    saturation_specs: tuple[tuple[str, str, float, int, bool], ...] = (
        ("ar", "35m", 2.0, 1200, True),
        ("ar", "150m", 1.0, 800, True),
        ("mlm_15", "8m", 1.0, 8000, True),
        ("oa_uniform", "8m", 1.0, 16000, True),
    )
    for paradigm, scale_id, mult, max_ep, ddp_pref in saturation_specs:
        run_id = (
            f"p2_s1_anchor_{paradigm}_{slugify_token(scale_id)}"
            f"_r{slugify_token(f'{mult:.2f}')}_e{max_ep}"
        )
        runs.append(
            _build_anchor_run(
                run_id=run_id,
                track="stage1_wsd",
                paradigm=paradigm,
                scale_id=scale_id,
                multiplier=mult,
                max_epochs=max_ep,
                ddp_preferred=ddp_pref,
                data_seed=data_seed,
                model_seed=model_seed,
                min_steps_per_epoch=min_steps_per_epoch,
                adaptive_early_stop=adaptive_early_stop,
            )
        )

    # 2. 8M V=8000 (tripeptide8000) AR at R in {1.0, 2.0, 4.0}
    for mult in (1.0, 2.0, 4.0):
        run_id = f"p2_s1_vocab_tripeptide8000_ar_8m_r{slugify_token(f'{mult:.2f}')}_e1500"
        runs.append(
            _build_anchor_run(
                run_id=run_id,
                track="ablation_vocab",
                paradigm="ar",
                scale_id="8m",
                multiplier=mult,
                max_epochs=1500,
                ddp_preferred=False,
                vocab_mode="tripeptide8000",
                data_seed=data_seed,
                model_seed=model_seed,
                min_steps_per_epoch=min_steps_per_epoch,
                adaptive_early_stop=adaptive_early_stop,
            )
        )

    # 3. 8M Muon (AR, MLM-15%, MDM) at R in {1.0, 2.0}
    muon_horizons: tuple[tuple[str, int, bool], ...] = (
        ("ar", 1500, False),
        ("mlm_15", 3000, False),
        ("oa_uniform", 5000, True),
    )
    for paradigm, max_ep, ddp_pref in muon_horizons:
        for mult in (1.0, 2.0):
            run_id = (
                f"p2_s1_muon_{paradigm}_8m_r{slugify_token(f'{mult:.2f}')}_e{max_ep}"
            )
            runs.append(
                _build_anchor_run(
                    run_id=run_id,
                    track="ablation_muon",
                    paradigm=paradigm,
                    scale_id="8m",
                    multiplier=mult,
                    max_epochs=max_ep,
                    ddp_preferred=ddp_pref,
                    optimizer="muon",
                    muon_lr=muon_lr,
                    data_seed=data_seed,
                    model_seed=model_seed,
                    min_steps_per_epoch=min_steps_per_epoch,
                    adaptive_early_stop=adaptive_early_stop,
                )
            )

    seen: set[str] = set()
    for r in runs:
        if r.run_id in seen:
            raise ValueError(f"Duplicate P2 Stage-1 anchor run_id: {r.run_id!r}")
        seen.add(r.run_id)
        assert_no_forbidden_infra_strings(r.to_dict(), label=r.run_id)

    return runs


def build_manifest_payload(
    runs: list[RunSpec],
    *,
    data_seed: int,
    model_seed: int,
) -> dict[str, Any]:
    by_paradigm: dict[str, int] = {}
    by_track: dict[str, int] = {}
    for r in runs:
        by_paradigm[r.paradigm] = by_paradigm.get(r.paradigm, 0) + 1
        by_track[r.track] = by_track.get(r.track, 0) + 1

    return {
        "schema": MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_seed": int(data_seed),
        "model_seed": int(model_seed),
        "n_runs": len(runs),
        "n_single_gpu": sum(1 for r in runs if not r.ddp_preferred),
        "n_ddp_preferred": sum(1 for r in runs if r.ddp_preferred),
        "runs_by_paradigm": by_paradigm,
        "runs_by_track": by_track,
        "total_estimated_tokens": sum(int(r.estimated_tokens) for r in runs),
        "total_estimated_param_tokens": sum(
            int(r.estimated_tokens) * int(SCALE_SPECS[r.scale_id].exact_non_embedding_params)
            for r in runs
        ),
        "runs": [r.to_dict() for r in runs],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination path for the P2 Stage-1 anchors manifest JSON",
    )
    parser.add_argument("--data-seed", type=int, default=20261127)
    parser.add_argument("--model-seed", type=int, default=20261128)
    parser.add_argument("--min-steps-per-epoch", type=int, default=16)
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument(
        "--no-adaptive-early-stop",
        action="store_true",
        help="Disable two-phase WSD adaptive early stopping and run full max_epochs",
    )
    args = parser.parse_args(argv)

    runs = build_p2_stage1_anchor_runs(
        data_seed=args.data_seed,
        model_seed=args.model_seed,
        min_steps_per_epoch=args.min_steps_per_epoch,
        muon_lr=args.muon_lr,
        adaptive_early_stop=not args.no_adaptive_early_stop,
    )
    payload = build_manifest_payload(runs, data_seed=args.data_seed, model_seed=args.model_seed)
    assert_no_forbidden_infra_strings(payload, label=args.out.name)
    json.dumps(payload, sort_keys=True, allow_nan=False)
    digest = write_json_with_sha256(args.out, payload)
    print(
        f"Wrote {len(runs)} P2 Stage-1 anchor runs "
        f"(single_gpu={payload['n_single_gpu']}, ddp={payload['n_ddp_preferred']}, "
        f"by_track={payload['runs_by_track']}) -> {args.out} (sha256={digest[:16]}...)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
