#!/usr/bin/env python3
"""End-to-end smoke check of the specialization continuation path, on one real parent checkpoint.

One command walks the whole path: rebuild the parent from its checkpoint, continue training over the sealed corpus
for a tiny branch budget, run the downstream few-shot fit on synthetic labels, and write one verified receipt.
Nothing here is a scientific measurement: the labels are generated from the model's own Eq. (5) scores, so the
numbers in the receipt only answer whether every stage executes and agrees on shapes, specs and digests.

    python scripts/epistasis_specialization/run_parent_continuation_smoke_check.py \
        --parent-checkpoint <flagship checkpoint .pt> \
        --branch-tokens 200000 \
        --corpus-index <sealed track index .json> \
        --megacorpus-root <corpus root the shard rel_paths resolve against> \
        --output-dir <writable run directory>

`--branch-tokens` is the tiny absolute budget of realized non-pad tokens; it is converted to the canonical branch
fraction of the parent's `realized_tokens_seen`, which is the only way a continuation's length is expressed.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256  # noqa: E402
from src.infosd.epistasis_specialization import (  # noqa: E402
    FewShotBoltzmannEpistasisExtrapolator,
    build_parent_continuation_run_spec,
    extract_mutant_hidden_diff_features,
    load_parent_model,
    open_specialization_corpus,
    read_parent_checkpoint,
    run_epistasis_training,
    score_multimutant_eq5,
)
from src.infosd.epistasis_specialization.trainer import EPISTASIS_CHECKPOINT_SCHEMA  # noqa: E402
from src.infosd.panmodal_arena.epoch_shard_plan import SAMPLING_COMPONENTS  # noqa: E402
from src.infosd.panmodal_arena.megacorpus import decode_tokens_u8  # noqa: E402
from src.infosd.panmodal_arena.spec import AA20, VOCAB_AA  # noqa: E402
from src.infosd.synthetic_pool.evaluation import spearman_corr  # noqa: E402

SMOKE_CHECK_SCHEMA: str = "epistasis_continuation_smoke_check"
RECEIPT_SUFFIX: str = ".continuation_smoke_check.json"
# Synthetic 2-state Boltzmann labels: y = y_min + (y_max - y_min) / (1 + exp(-(a1*dE_add + a2*dE_epi - z0))).
LABEL_Y_MIN, LABEL_Y_MAX, LABEL_Z0, LABEL_A1, LABEL_A2 = -0.5, 2.5, -0.35, 1.35, 1.15


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Smoke-check the specialization continuation path end to end.")
    p.add_argument("--parent-checkpoint", type=Path, required=True, help="Flagship checkpoint to continue from.")
    p.add_argument(
        "--branch-tokens",
        type=int,
        required=True,
        help="Tiny branch budget in realized non-pad tokens, converted to a fraction of the parent's count.",
    )
    p.add_argument("--corpus-index", type=Path, required=True, help="Sealed track index document.")
    p.add_argument("--megacorpus-root", type=Path, required=True, help="Root the shard rel_paths resolve against.")
    p.add_argument("--output-dir", type=Path, required=True, help="Run directory for checkpoints and receipts.")
    p.add_argument(
        "--epoch-plan-json",
        type=Path,
        default=None,
        help="Launch spec `epoch_plan` object; without it every shard of the index stays resident.",
    )
    p.add_argument("--corpus-epoch", type=int, default=0, help="Epoch whose staged shards to read.")
    p.add_argument("--run-id", type=str, default="parent_continuation_smoke_check")
    p.add_argument("--global-batch-size", type=int, default=8)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--precision", type=str, default="bf16", choices=("bf16", "fp32"))
    p.add_argument("--device", type=str, default=None, help="Torch device; defaults to the trainer's own choice.")
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--n-mutated-sites", type=int, default=5, help="Sites the synthetic mutant panel draws from.")
    return p


def resident_epoch_plan() -> dict[str, object]:
    """The `epoch_plan` that keeps every shard of the index resident."""
    return {"staged_tokens": {name: None for name in SAMPLING_COMPONENTS}}


def load_continued_model(
    parent_checkpoint: Path,
    continuation_checkpoint: Path,
    *,
    device: torch.device,
) -> torch.nn.Module:
    """The continued model: the parent rebuilt from its checkpoint, with the continuation's weights loaded strictly."""
    model, _ = load_parent_model(parent_checkpoint, device=device)
    if not continuation_checkpoint.is_file():
        raise FileNotFoundError(f"The continuation wrote no checkpoint at {continuation_checkpoint}")
    payload = torch.load(continuation_checkpoint, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema") != EPISTASIS_CHECKPOINT_SCHEMA:
        raise RuntimeError(
            f"{continuation_checkpoint.name} is not a {EPISTASIS_CHECKPOINT_SCHEMA!r} checkpoint"
        )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.requires_grad_(True)
    model.train()
    del payload
    return model


def mutated_site_panel(wt_sequence: str, n_sites: int) -> tuple[tuple[int, ...], dict[int, str]]:
    """Evenly spread mutated sites and one deterministic substituted allele per site."""
    length = len(wt_sequence)
    if n_sites < 3 or n_sites > length:
        raise ValueError(f"n_mutated_sites must be in [3, {length}] for this sequence, got {n_sites}")
    sites = tuple(int(round(i * (length - 1) / (n_sites - 1))) for i in range(n_sites))
    if len(set(sites)) != n_sites:
        raise ValueError(f"sequence of length {length} is too short for {n_sites} distinct mutated sites")
    alleles = {p: AA20[(AA20.index(wt_sequence[p]) + 3) % VOCAB_AA] for p in sites}
    return sites, alleles


def mutant_specs(
    wt_sequence: str, subsets: Sequence[tuple[int, ...]], alleles: dict[int, str]
) -> list[tuple[tuple[int, ...], tuple[str, ...], tuple[str, ...]]]:
    return [
        (sub, tuple(wt_sequence[p] for p in sub), tuple(alleles[p] for p in sub))
        for sub in subsets
    ]


def synthetic_labels(delta_e_add: np.ndarray, delta_e_epi: np.ndarray) -> np.ndarray:
    """Fixed monotone 2-state Boltzmann labels of the model's own additive and epistatic scores."""
    z = LABEL_A1 * np.asarray(delta_e_add, dtype=np.float64) + LABEL_A2 * np.asarray(delta_e_epi, dtype=np.float64)
    return LABEL_Y_MIN + (LABEL_Y_MAX - LABEL_Y_MIN) / (1.0 + np.exp(-(z - LABEL_Z0)))


def run_downstream_fit(
    model: torch.nn.Module,
    wt_sequence: str,
    *,
    n_sites: int,
    precision: str,
    seed: int,
) -> dict[str, object]:
    """Fit the few-shot cross-order extrapolator on `k <= 2` synthetic labels and predict `k == 3`."""
    sites, alleles = mutated_site_panel(wt_sequence, n_sites)
    low = [(p,) for p in sites] + list(itertools.combinations(sites, 2))
    high = list(itertools.combinations(sites, 3))
    low_specs, high_specs = mutant_specs(wt_sequence, low, alleles), mutant_specs(wt_sequence, high, alleles)

    scored_low = score_multimutant_eq5(model, wt_sequence, low_specs, track="pure_seq", precision=precision)
    scored_high = score_multimutant_eq5(model, wt_sequence, high_specs, track="pure_seq", precision=precision)
    phi_low = extract_mutant_hidden_diff_features(model, wt_sequence, low_specs, precision=precision)
    phi_high = extract_mutant_hidden_diff_features(model, wt_sequence, high_specs, precision=precision)

    y_low = synthetic_labels(scored_low.delta_e_add, scored_low.delta_e_epi)
    y_high = synthetic_labels(scored_high.delta_e_add, scored_high.delta_e_epi)

    extrapolator = FewShotBoltzmannEpistasisExtrapolator(seed=int(seed))
    extrapolator.fit(scored_low.delta_e_add, scored_low.delta_e_epi, y_low, phi_features=phi_low)
    predicted = extrapolator.predict(scored_high.delta_e_add, scored_high.delta_e_epi, phi_features=phi_high)

    return {
        "wt_length": len(wt_sequence),
        "mutated_sites": [int(p) for p in sites],
        "n_low_order_labels": len(low),
        "n_high_order_queries": len(high),
        "label_model": "two_state_boltzmann_of_eq5_scores",
        "phi_dim": int(phi_low.shape[1]),
        "fitted_alpha_additive": float(extrapolator.alpha_1_),
        "fitted_alpha_epistatic": float(extrapolator.alpha_2_),
        "spearman_high_order": float(spearman_corr(predicted.mean, y_high)),
        "rmse_high_order": float(np.sqrt(np.mean((predicted.mean - y_high) ** 2))),
        "mean_predictive_std": float(np.mean(predicted.std)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t_start = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parent = read_parent_checkpoint(args.parent_checkpoint)
    parent_tokens = int(parent.realized_tokens_seen or 0)
    if int(args.branch_tokens) < 1 or int(args.branch_tokens) > parent_tokens:
        raise SystemExit(
            f"--branch-tokens must be in [1, {parent_tokens}], the parent's realized non-pad tokens, "
            f"got {int(args.branch_tokens)}"
        )
    fraction = float(args.branch_tokens) / float(parent_tokens)

    run_spec, parent = build_parent_continuation_run_spec(
        run_id=str(args.run_id),
        parent_checkpoint=args.parent_checkpoint,
        branch_token_fraction=fraction,
        epochs=1,
        global_batch_size=int(args.global_batch_size),
        micro_batch_size=int(args.micro_batch_size),
        precision=str(args.precision),
        seed=int(args.seed),
    )

    epoch_plan = (
        json.loads(Path(args.epoch_plan_json).read_text(encoding="utf-8"))
        if args.epoch_plan_json is not None
        else resident_epoch_plan()
    )
    corpus = open_specialization_corpus(
        args.corpus_index,
        megacorpus_root=args.megacorpus_root,
        seed=int(args.seed),
        epoch=int(args.corpus_epoch),
        epoch_plan=epoch_plan,
    )

    train_receipt = run_epistasis_training(
        run_spec,
        output_dir=out_dir,
        corpus=corpus,
        fork_checkpoint=args.parent_checkpoint,
        device=args.device,
    )

    device = torch.device(args.device) if args.device is not None else torch.device("cpu")
    model = load_continued_model(
        Path(args.parent_checkpoint),
        out_dir / "checkpoints" / f"{run_spec.run_id}.pt",
        device=device,
    )
    wt_sequence = decode_tokens_u8(corpus.dataset[0]["tokens"])
    downstream = run_downstream_fit(
        model,
        wt_sequence,
        n_sites=int(args.n_mutated_sites),
        precision=str(args.precision),
        seed=int(args.seed),
    )

    receipt = {
        "schema": SMOKE_CHECK_SCHEMA,
        "status": "complete",
        "run_id": run_spec.run_id,
        "requested_branch_tokens": int(args.branch_tokens),
        "branch_token_fraction": fraction,
        "parent": {
            "checkpoint_name": parent.name,
            "checkpoint_sha256": parent.sha256,
            "run_id": parent.run_id,
            "track": parent.track,
            "global_step": int(parent.global_step),
            "realized_tokens_seen": parent_tokens,
            "arch_family": parent.model_spec.arch_family,
            "scale_tier": parent.model_spec.scale_tier,
        },
        "corpus_provenance": corpus.provenance(),
        "continuation": {
            "status": train_receipt["status"],
            "stop_reason": train_receipt["stop_reason"],
            "global_step": int(train_receipt["global_step"]),
            "branch_token_budget": train_receipt["branch_token_budget"],
            "max_delta_cal_observed": train_receipt["max_delta_cal_observed"],
        },
        "downstream_fit": downstream,
        "wall_sec": round(time.perf_counter() - t_start, 3),
    }
    assert_no_forbidden_infra_strings(receipt, label="continuation_smoke_check")
    receipt_path = out_dir / f"{run_spec.run_id}{RECEIPT_SUFFIX}"
    write_json_with_sha256(receipt_path, receipt)
    print(f"[continuation-smoke-check] complete -> {receipt_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
