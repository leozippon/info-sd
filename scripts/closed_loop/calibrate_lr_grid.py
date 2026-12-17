"""Short-run pre-training LR grid calibrator producing calibrated_lr_table.json."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.core.io import write_json_with_sha256
from src.infosd.core.optimizers import build_infosd_optimizer, set_optimizer_lr
from src.infosd.closed_loop.backbone import (
    H_0,
    VOCAB_AA,
    ProportionalConfig,
    ProportionalTransformer,
    canonicalize_objective,
    check_ladder_lr_comparability,
    compute_width_scaled_lr,
)
from src.infosd.closed_loop.data import (
    ClosedLoopCorpus,
    _autocast_ctx,
    build_token_budgeted_batches,
    compute_closed_loop_loss,
    evaluate_corpus_nll,
    init_closed_loop_distributed,
    prepare_closed_loop_batch,
    sanitize_json,
)

DELTA_CAL_GUARDRAIL = 0.05


def _make_synthetic_calibration_corpora(
    *,
    n_train: int = 256,
    n_val: int = 64,
    seq_len: int = 128,
    n_clusters: int = 16,
    seed: int = 20261213,
) -> tuple[ClosedLoopCorpus, ClosedLoopCorpus]:
    """Build a small deterministic structured corpus when external calibration data is omitted."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    motifs = rng.integers(0, VOCAB_AA, size=(n_clusters, 16), dtype=np.uint8)

    def _draw(n_seq: int) -> ClosedLoopCorpus:
        seqs = rng.integers(0, VOCAB_AA, size=(n_seq, seq_len), dtype=np.uint8)
        cids: list[str] = []
        for i in range(n_seq):
            cid = i % n_clusters
            cids.append(f"cal_c_{cid}")
            for pos in range(0, seq_len - 16, 32):
                seqs[i, pos : pos + 16] = motifs[cid]
        return ClosedLoopCorpus.from_sequences(list(seqs), cluster_ids=cids, fold_ids=cids)

    return _draw(n_train), _draw(n_val)


def calibrate_lr_single(
    *,
    n_layers: int,
    objective: str,
    train_corpus: ClosedLoopCorpus,
    val_corpus: ClosedLoopCorpus,
    lr_mults: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
    n_steps: int = 40,
    batch_tokens: int = 16_384,
    micro_batch_seqs: int = 32,
    optimizer_name: str = "muon",
    precision: str = "bf16",
    weight_decay: float = 0.01,
    delta_cal_limit: float = DELTA_CAL_GUARDRAIL,
    seed: int = 20261213,
    device: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Run short-horizon LR multiplier sweep for one (n_layers, objective) pair."""
    canon = canonicalize_objective(objective)
    dev = torch.device(device)
    ac_ctx = _autocast_ctx(dev, precision)
    d_model = 32 * int(n_layers)

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None

    for m_val in lr_mults:
        mult = float(m_val)
        adamw_lr, muon_lr = compute_width_scaled_lr(d_model, canon, lr_mult=mult)
        m_cfg = ProportionalConfig(n_layers=int(n_layers), objective=canon, use_se3=False)
        torch.manual_seed(int(seed))
        model = ProportionalTransformer(m_cfg).to(device=dev)
        opt = build_infosd_optimizer(
            model,
            optimizer_name=optimizer_name,
            peak_lr=adamw_lr,
            muon_lr=muon_lr,
            weight_decay=weight_decay,
            device=dev,
        )

        gen = torch.Generator(device=dev)
        epoch = 0
        batches: list[np.ndarray] = []
        cursor = 0
        warmup = max(2, min(10, int(n_steps) // 5))
        diverged = False

        model.train()
        for step in range(1, int(n_steps) + 1):
            if cursor >= len(batches):
                batches = build_token_budgeted_batches(
                    train_corpus.lengths,
                    target_tokens=min(int(batch_tokens), max(128, train_corpus.total_tokens)),
                    seed=int(seed) + 77,
                    epoch=epoch,
                )
                epoch += 1
                cursor = 0
            step_idx = batches[cursor]
            cursor += 1
            lr_scale = min(1.0, float(step) / float(warmup))
            set_optimizer_lr(opt, adamw_lr * lr_scale, peak_lr=adamw_lr)

            opt.zero_grad(set_to_none=True)
            total_step_toks = float(train_corpus.lengths[step_idx].sum())
            mb = max(1, int(micro_batch_seqs))
            for c_i, c_idx in enumerate([step_idx[k : k + mb] for k in range(0, step_idx.size, mb)]):
                toks, lens, _, _ = train_corpus.collate_batch(c_idx, device=dev)
                gen.manual_seed(int(seed) + 503 * step + c_i)
                batch = prepare_closed_loop_batch(toks, lens, canon, generator=gen)
                w = float(lens.sum().item()) / max(1.0, total_step_toks)
                with ac_ctx:
                    logits = model(batch.input_ids, batch.attention_mask)
                    loss = compute_closed_loop_loss(logits, batch) * w
                if not torch.isfinite(loss):
                    diverged = True
                    break
                loss.backward()
            if diverged:
                break
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if diverged:
            trial = {
                "lr_mult": mult,
                "adamw_lr": adamw_lr,
                "muon_lr": muon_lr,
                "final_loss_bpr": float("nan"),
                "delta_cal": float("nan"),
                "stable": False,
            }
        else:
            ev = evaluate_corpus_nll(
                model,
                val_corpus,
                objective=canon,
                eval_mode="native",
                batch_size=min(64, val_corpus.n_sequences),
                precision=precision,
                n_draws=4,
                eval_seed=int(seed) + 999,
                eval_temperature_calibration=True,
                distributed=False,
            )
            l_val = float(ev["loss_bits_per_res"])
            d_cal = float(ev["delta_cal"])
            stable = (
                math.isfinite(l_val) and l_val <= H_0 + 0.1
                and math.isfinite(d_cal) and d_cal <= float(delta_cal_limit)
            )
            trial = {
                "lr_mult": mult,
                "adamw_lr": adamw_lr,
                "muon_lr": muon_lr,
                "final_loss_bpr": l_val,
                "delta_cal": d_cal,
                "stable": stable,
            }
        trials.append(trial)

        if trial["stable"] and (best_trial is None or float(trial["final_loss_bpr"]) < float(best_trial["final_loss_bpr"])):
            best_trial = trial

    if best_trial is None:
        raise RuntimeError(
            f"No stable LR trial for {canon} at L={n_layers} "
            f"(required L <= H_0 + 0.1 and delta_cal <= {delta_cal_limit})"
        )

    return {
        "n_layers": int(n_layers),
        "d_model": d_model,
        "objective": canon,
        # Every row of this table is a rung of the LR ladder that later runs resolve against, so it
        # records the same provenance a receipt does (see check_ladder_lr_comparability).
        "lr_scaling_mode": "table",
        "lr_mult_vs_width_law": float(best_trial["lr_mult"]),
        **best_trial,
        "trials": trials,
    }


def calibrate_lr_grid(
    *,
    layers: Sequence[int] = (4, 8, 13),
    objectives: Sequence[str] = ("ar", "mlm_15", "oa_uniform"),
    train_corpus: ClosedLoopCorpus | None = None,
    val_corpus: ClosedLoopCorpus | None = None,
    lr_mults: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
    n_steps: int = 40,
    batch_tokens: int = 16_384,
    micro_batch_seqs: int = 32,
    optimizer_name: str = "muon",
    precision: str = "bf16",
    weight_decay: float = 0.01,
    delta_cal_limit: float = DELTA_CAL_GUARDRAIL,
    seed: int = 20261213,
    device: torch.device | str = "cuda:0",
    output_json: Path | None = None,
    allow_non_monotone_lr_mult: bool = False,
) -> dict[str, Any]:
    """Calibrate LR multipliers over anchor layers and objectives, writing calibrated_lr_table.json.

    Each (objective, depth) multiplier is picked independently from a short-horizon sweep, so noise
    alone can make the picked sequence rise with depth. A rising multiplier is a second,
    undocumented depth dependence of the learning rate on top of the width law, and it makes every
    ladder resolved against this table incomparable, so the table is refused rather than written.
    allow_non_monotone_lr_mult writes it anyway for diagnosis and stamps lr_mult_rule
    'unconstrained'; a ladder assembled from such rows is still refused downstream.
    """
    if train_corpus is None or val_corpus is None:
        train_corpus, val_corpus = _make_synthetic_calibration_corpora(seed=seed)

    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1

    tasks: list[tuple[str, int]] = [
        (canonicalize_objective(obj), int(l_val))
        for obj in objectives
        for l_val in layers
    ]
    local_results: list[tuple[str, int, dict[str, Any]]] = []
    for t_idx in range(rank, len(tasks), world):
        canon, l_int = tasks[t_idx]
        res = calibrate_lr_single(
            n_layers=l_int,
            objective=canon,
            train_corpus=train_corpus,
            val_corpus=val_corpus,
            lr_mults=lr_mults,
            n_steps=n_steps,
            batch_tokens=batch_tokens,
            micro_batch_seqs=micro_batch_seqs,
            optimizer_name=optimizer_name,
            precision=precision,
            weight_decay=weight_decay,
            delta_cal_limit=delta_cal_limit,
            seed=seed + 13 * l_int,
            device=device,
        )
        local_results.append((canon, l_int, res))

    if is_dist:
        gathered: list[Any] = [None] * world
        dist.all_gather_object(gathered, local_results)
        all_results = [item for sub in gathered for item in sub]
    else:
        all_results = local_results

    entries: dict[str, dict[str, Any]] = {canonicalize_objective(obj): {} for obj in objectives}
    for canon, l_int, res in all_results:
        entries[canon][str(l_int)] = res

    violations: list[str] = []
    for canon, rows in entries.items():
        if not rows:
            continue
        try:
            check_ladder_lr_comparability(
                [{"source": f"{canon}:L{k}", **v} for k, v in rows.items()],
                ladder=f"calibrated_lr_table:{canon}",
                allow_monotone_multiplier=True,
            )
        except ValueError as exc:
            violations.append(str(exc))
    if violations and not allow_non_monotone_lr_mult:
        raise ValueError(
            "Refusing to write a calibrated LR table whose multipliers are not monotone in depth:\n  "
            + "\n  ".join(violations)
            + "\n  Widen --lr-mults or lengthen --n-steps so the pick is not noise-dominated, or pass "
            "--allow-non-monotone-lr-mult to record the raw grid for diagnosis only."
        )

    table = sanitize_json({
        "schema": "infosd_calibrated_lr_table",
        "optimizer": str(optimizer_name),
        "precision": str(precision),
        "weight_decay": float(weight_decay),
        "n_steps": int(n_steps),
        "lr_mults": [float(m) for m in lr_mults],
        "anchor_layers": [int(layer) for layer in layers],
        "lr_mult_rule": "unconstrained" if violations else "monotone_non_increasing",
        "lr_mult_violations": violations,
        "entries": entries,
    })
    if output_json is not None and rank == 0:
        write_json_with_sha256(output_json, table)
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-npz", type=Path, default=None)
    parser.add_argument("--val-npz", type=Path, default=None)
    parser.add_argument("--layers", type=int, nargs="+", default=[4, 8, 13])
    parser.add_argument("--objectives", nargs="+", default=["ar", "mlm_15", "oa_uniform"])
    parser.add_argument("--lr-mults", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    parser.add_argument("--n-steps", type=int, default=60)
    parser.add_argument("--batch-tokens", type=int, default=32_768)
    parser.add_argument("--micro-batch-seqs", type=int, default=32)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--allow-non-monotone-lr-mult",
        action="store_true",
        help="Write the raw grid even when the picked multipliers rise with depth (diagnosis only).",
    )
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("configs/closed_loop/calibrated_lr_table.json"),
    )
    args = parser.parse_args(argv)

    dev, is_dist, rank = init_closed_loop_distributed(timeout_minutes=30)
    try:
        tr_c = ClosedLoopCorpus.from_npz(args.train_npz) if args.train_npz is not None else None
        va_c = ClosedLoopCorpus.from_npz(args.val_npz) if args.val_npz is not None else None
        calibrate_lr_grid(
            layers=args.layers,
            objectives=args.objectives,
            train_corpus=tr_c,
            val_corpus=va_c,
            lr_mults=args.lr_mults,
            n_steps=args.n_steps,
            batch_tokens=args.batch_tokens,
            micro_batch_seqs=args.micro_batch_seqs,
            optimizer_name=args.optimizer,
            precision=args.precision,
            weight_decay=args.weight_decay,
            seed=args.seed,
            device=dev,
            output_json=args.output_json,
            allow_non_monotone_lr_mult=bool(args.allow_non_monotone_lr_mult),
        )
    finally:
        if is_dist:
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
