#!/usr/bin/env python3
"""Spot-safe worker for P2 Item 9 natural protein iso-P_total vocabulary & BPE benchmark.

Runs deterministic ``aa20``, ``dipeptide400``, ``tripeptide8000``, ``bpe1024``, and ``bpe4096``
experiments matched strictly to iso-``P_total`` (``8.0M`` / ``35.0M`` within ``<2%``), evaluating:
  - Three-tier entropies & ``Delta_cal`` strictly in ``bits / amino-acid residue``
  - MegaScale ddG & ProteinGym substitutions via exact whole-sequence ``log P(mut) - log P(wt)``
  - Residue-level 3D linear probes (``Burial R^2``, ``Long-Range Contacts``) by projecting
    each subword token's hidden state onto its exact constituent AA character spans.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.distributed_eval import (  # noqa: E402
    resolve_visible_gpu_ids,
    run_multi_gpu_job_queue,
)
from src.infosd.probing.probes import (  # noqa: E402
    evaluate_burial_layerwise_probe,
    evaluate_contact_layerwise_probe,
)
from src.infosd.supply_demand.corpus import (  # noqa: E402
    Stage2Bundle,
    atomic_write_json_with_sha256,
)
from src.infosd.supply_demand.model import VariableLengthProteinTransformer  # noqa: E402
from src.infosd.supply_demand.spec import (  # noqa: E402
    canonicalize_objective,
    choose_milestone_epochs,
    objective_display_name,
    slugify_token,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.supply_demand.training import (  # noqa: E402
    SharedLeaseManager,
    atomic_torch_save,
    build_optimizer,
    compute_lr,
    compute_peak_lr,
    compute_warmup_steps,
    set_optimizer_lr,
)
from src.infosd.supply_demand.vocab_natural import (  # noqa: E402
    VOCAB_NATURAL_MODES,
    NaturalProteinTokenizer,
    SubwordSequenceStore,
    build_natural_tokenizer,
    compute_subword_objective_loss,
    evaluate_subword_megascale_ddg,
    evaluate_subword_proteingym_substitutions,
    evaluate_subword_three_tier_bits_per_aa,
    extract_subword_residue_layerwise_hidden_states,
    match_iso_total_param_scale_spec,
    prepare_subword_objective_batch,
)

VOCAB_NATURAL_RUN_SCHEMA = "stage2_p2_vocab_natural_iso_ptotal_run_v1"


def execute_vocab_natural_run(
    *,
    bundle: Stage2Bundle | Path | str,
    out_dir: Path | str,
    arm_id: str,
    vocab_mode: str,
    scale_id: str,
    objective: str,
    max_epochs: int = 80,
    eval_epochs: tuple[int, ...] | None = None,
    batch_size: int = 64,
    grad_accum_steps: int = 2,
    weight_decay: float = 0.01,
    precision: str = "bf16",
    seed: int = 20261128,
    device: torch.device | str = "cuda:0",
    run_downstream: bool = True,
    run_3d_probes: bool = True,
    n_eval_draws: int = 16,
    max_variants_per_wt: int | None = 400,
    save_checkpoint: bool = True,
    tokenizer_override: NaturalProteinTokenizer | None = None,
) -> dict[str, Any]:
    """Execute one iso-P_total natural protein vocabulary & BPE training + eval run."""
    t0 = time.perf_counter()
    canon_obj = canonicalize_objective(objective)
    b_obj = bundle if isinstance(bundle, Stage2Bundle) else Stage2Bundle(bundle)
    out_root = Path(out_dir)
    runs_dir = out_root / "runs"
    ckpt_dir = out_root / "checkpoints"
    tok_dir = out_root / "tokenizers"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    run_id = (
        f"p2_vocab_{slugify_token(vocab_mode)}_{slugify_token(arm_id)}"
        f"_{slugify_token(canon_obj)}_{slugify_token(scale_id)}_e{int(max_epochs)}"
    )
    run_json_path = runs_dir / f"{run_id}.json"

    splits = b_obj.load_arm_splits(arm_id)
    train_seqs = [splits["train"].get_sequence(i) for i in range(splits["train"].n_sequences)]
    train_sub_seqs = [
        splits["eval_train_sub"].get_sequence(i) for i in range(splits["eval_train_sub"].n_sequences)
    ]
    hom_seqs = [
        splits["eval_unseen_homolog"].get_sequence(i)
        for i in range(splits["eval_unseen_homolog"].n_sequences)
    ]
    unf_seqs = [
        splits["eval_unseen_fold"].get_sequence(i)
        for i in range(splits["eval_unseen_fold"].n_sequences)
    ]

    # Build or load deterministic tokenizer (BPE fitted strictly on natural train split ONLY!)
    tok_cache_path = tok_dir / f"tokenizer_{slugify_token(vocab_mode)}_{slugify_token(arm_id)}.json"
    if tokenizer_override is not None:
        tokenizer = tokenizer_override
    elif tok_cache_path.is_file():
        tokenizer = NaturalProteinTokenizer.from_dict(json.loads(tok_cache_path.read_text(encoding="utf-8")))
    else:
        tokenizer = build_natural_tokenizer(vocab_mode, train_sequences=train_seqs, seed=int(seed))
        atomic_write_json_with_sha256(tok_cache_path, tokenizer.to_dict())

    # Match iso-P_total architecture (<2% tolerance on 8.0M or 35.0M)
    iso_spec, iso_meta = match_iso_total_param_scale_spec(
        scale_id,
        input_vocab_size=tokenizer.input_vocab_size,
        output_vocab_size=tokenizer.output_vocab_size,
        vocab_mode=tokenizer.mode,
    )

    train_store = SubwordSequenceStore.from_sequences(train_seqs, tokenizer)
    train_sub_store = SubwordSequenceStore.from_sequences(train_sub_seqs, tokenizer)
    hom_store = SubwordSequenceStore.from_sequences(hom_seqs, tokenizer)
    unf_store = SubwordSequenceStore.from_sequences(unf_seqs, tokenizer)

    if str(device).strip().lower() in ("", "auto"):
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device if (str(device) == "cpu" or torch.cuda.is_available()) else "cpu")
    max_tok_len = max(
        int(train_store.token_lengths.max()) if train_store.n_sequences else 16,
        int(unf_store.token_lengths.max()) if unf_store.n_sequences else 16,
        int(hom_store.token_lengths.max()) if hom_store.n_sequences else 16,
        384,
    )

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    model = VariableLengthProteinTransformer(
        iso_spec,
        canon_obj,
        max_seq_len=max_tok_len + 16,
        input_vocab_size=tokenizer.input_vocab_size,
        output_vocab_size=tokenizer.output_vocab_size,
    ).to(dev)

    actual_total = int(sum(p.numel() for p in model.parameters()))
    actual_emb = int(model.tok_emb.weight.numel() + model.lm_head.weight.numel())
    actual_non_emb = actual_total - actual_emb
    assert actual_total == iso_meta["n_params_total"], (
        f"Iso-P_total mismatch: model={actual_total} vs spec={iso_meta['n_params_total']}"
    )

    eff_bs = int(batch_size) * int(grad_accum_steps)
    n_micro = math.ceil(float(train_store.n_sequences) / float(batch_size))
    steps_per_epoch = math.ceil(float(n_micro) / float(grad_accum_steps))
    total_steps = steps_per_epoch * int(max_epochs)
    peak_lr = compute_peak_lr(iso_spec.base_lr, eff_bs)
    warmup_steps = compute_warmup_steps(total_steps)
    optimizer = build_optimizer(
        model,
        peak_lr=peak_lr,
        weight_decay=float(weight_decay),
        device=dev,
        optimizer_name="adamw",
    )

    use_autocast = precision == "bf16" and dev.type == "cuda"
    autocast_ctx: Any = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_autocast
        else contextlib.nullcontext()
    )

    eval_ep_set = set(eval_epochs if eval_epochs is not None else choose_milestone_epochs(int(max_epochs)))
    eval_ep_set.add(int(max_epochs))
    megascale_data = b_obj.load_megascale() if run_downstream else None
    proteingym_data = b_obj.load_proteingym() if run_downstream else None
    contacts_data = b_obj.load_contacts() if run_3d_probes else []

    def _save_final_checkpoint() -> None:
        if not save_checkpoint:
            return
        atomic_torch_save(
            ckpt_dir / f"{run_id}_final.pt",
            {
                "schema": VOCAB_NATURAL_RUN_SCHEMA,
                "run_id": run_id,
                "vocab_mode": tokenizer.mode,
                "tokenizer": tokenizer.to_dict(),
                "iso_scale_spec": iso_spec.to_dict(),
                "iso_param_match": iso_meta,
                "objective": canon_obj,
                "epoch": int(max_epochs),
                "model_state_dict": model.state_dict(),
            },
        )

    final_ckpt_saved = False
    milestones: list[dict[str, Any]] = []
    global_step = 0
    aa_residues_seen = 0
    subword_tokens_seen = 0

    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        rng = np.random.default_rng(int(seed) * 1_000_003 + epoch)
        perm = rng.permutation(train_store.n_sequences)
        micro_batches = [perm[s : s + int(batch_size)] for s in range(0, train_store.n_sequences, int(batch_size))]
        ep_loss_sum = 0.0
        ep_loss_steps = 0
        last_lr = peak_lr

        for step_idx in range(steps_per_epoch):
            global_step += 1
            last_lr = compute_lr(
                global_step,
                total_steps=total_steps,
                peak_lr=peak_lr,
                warmup_steps=warmup_steps,
                schedule="wsd",
            )
            set_optimizer_lr(optimizer, last_lr, peak_lr=peak_lr)

            mb_lo = step_idx * int(grad_accum_steps)
            mb_hi = min(len(micro_batches), mb_lo + int(grad_accum_steps))
            actual_accum = max(1, mb_hi - mb_lo)

            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            for mb_off, mb_i in enumerate(range(mb_lo, mb_hi)):
                tokens, tok_lens, aa_lens = train_store.collate_indices(
                    micro_batches[mb_i], device=dev, pad_to_multiple=8
                )
                mgen = torch.Generator(device=dev)
                mgen.manual_seed(int(seed) * 10_000_019 + epoch * 100_003 + step_idx * 97 + mb_off * 17)
                prep = prepare_subword_objective_batch(
                    canon_obj,
                    tokens,
                    tok_lens,
                    aa_lens,
                    tokenizer=tokenizer,
                    generator=mgen,
                )
                with autocast_ctx:
                    logits = model(prep.input_ids, prep.attention_mask, right_padded=True)
                loss = compute_subword_objective_loss(logits, prep)
                (loss / float(actual_accum)).backward()
                step_loss_val += float(loss.detach().item()) / float(actual_accum)
                aa_residues_seen += int(aa_lens.sum().item())
                subword_tokens_seen += int(tok_lens.sum().item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ep_loss_sum += step_loss_val
            ep_loss_steps += 1

        if epoch == int(max_epochs) and not final_ckpt_saved:
            # Persist trained weights BEFORE running final downstream/3D evaluation
            # so a benchmark error can never discard a completed training run.
            _save_final_checkpoint()
            final_ckpt_saved = True

        if epoch in eval_ep_set:
            is_final = epoch == int(max_epochs)
            three_tier = evaluate_subword_three_tier_bits_per_aa(
                model,
                train_sub_store=train_sub_store,
                unseen_homolog_store=hom_store,
                unseen_fold_store=unf_store,
                tokenizer=tokenizer,
                objective=canon_obj,
                batch_size=int(batch_size),
                precision=precision,
                n_draws=int(n_eval_draws),
                eval_seed=int(seed) + 7919,
            )
            m_rec: dict[str, Any] = {
                "epoch": int(epoch),
                "global_step": int(global_step),
                "aa_residues_seen": int(aa_residues_seen),
                "subword_tokens_seen": int(subword_tokens_seen),
                "lr": float(last_lr),
                "train_loss_nats_per_subword_tok": float(ep_loss_sum / max(1, ep_loss_steps)),
                "three_tier_bits_per_aa": three_tier,
            }
            if is_final and megascale_data is not None:
                m_rec["megascale"] = evaluate_subword_megascale_ddg(
                    model,
                    megascale_data,
                    tokenizer,
                    objective=canon_obj,
                    batch_size=int(batch_size),
                    precision=precision,
                    max_variants_per_wt=max_variants_per_wt,
                    mdm_draws=int(n_eval_draws),
                )
            if is_final and proteingym_data is not None:
                m_rec["proteingym_milestone"] = evaluate_subword_proteingym_substitutions(
                    model,
                    proteingym_data,
                    tokenizer,
                    objective=canon_obj,
                    milestone_only=True,
                    batch_size=int(batch_size),
                    precision=precision,
                    max_variants_per_assay=max_variants_per_wt,
                    mdm_draws=int(n_eval_draws),
                )
            if is_final and contacts_data:
                res_hidden = extract_subword_residue_layerwise_hidden_states(
                    model,
                    [str(d["sequence"]) for d in contacts_data],
                    tokenizer,
                    objective=canon_obj,
                    batch_size=min(32, int(batch_size)),
                    precision=precision,
                )
                m_rec["probe_burial_residue"] = evaluate_burial_layerwise_probe(
                    model,
                    contacts_data,
                    objective=canon_obj,
                    preextracted_hidden=res_hidden,
                    precision=precision,
                )
                m_rec["probe_contacts_residue"] = evaluate_contact_layerwise_probe(
                    model,
                    contacts_data,
                    objective=canon_obj,
                    preextracted_hidden=res_hidden,
                    precision=precision,
                    compute_zeroshot=False,
                )
            milestones.append(m_rec)

    if not final_ckpt_saved:
        _save_final_checkpoint()

    payload: dict[str, Any] = {
        "schema": VOCAB_NATURAL_RUN_SCHEMA,
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_id,
        "arm_id": arm_id,
        "vocab_mode": tokenizer.mode,
        "output_vocab_size": tokenizer.output_vocab_size,
        "input_vocab_size": tokenizer.input_vocab_size,
        "objective": canon_obj,
        "paradigm_display": objective_display_name(canon_obj),
        "target_scale_id": scale_id,
        "iso_scale_spec": iso_spec.to_dict(),
        "iso_param_match": iso_meta,
        "parameter_counts": {
            "n_params_non_embedding": actual_non_emb,
            "n_params_embedding": actual_emb,
            "n_params_total": actual_total,
        },
        "corpus_stats": {
            "n_train_sequences": train_store.n_sequences,
            "train_aa_residues": train_store.total_aa_residues,
            "train_subword_tokens": train_store.total_subword_tokens,
            "compression_aa_per_token": float(train_store.total_aa_residues)
            / float(max(1, train_store.total_subword_tokens)),
        },
        "max_epochs": int(max_epochs),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "milestones": milestones,
        "final_eval": milestones[-1] if milestones else None,
    }
    assert_no_forbidden_infra_strings(payload, label=run_id)
    atomic_write_json_with_sha256(run_json_path, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--arm-id", type=str, default="M1802_all_cath")
    p.add_argument("--vocab-modes", type=str, default=",".join(VOCAB_NATURAL_MODES))
    p.add_argument("--scales", type=str, default="8m,35m")
    p.add_argument("--objectives", type=str, default="ar,mlm_15,oa_uniform")
    p.add_argument("--max-epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum-steps", type=int, default=2)
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp32_strict"])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument(
        "--gpus",
        type=str,
        default="",
        help="Comma-separated GPU IDs for dynamic lease-stealing multi-GPU workers.",
    )
    p.add_argument(
        "--no-multi-gpu",
        action="store_true",
        help="Disable automatic multi-GPU worker spawning when >=2 GPUs are visible.",
    )
    p.add_argument(
        "--single-worker",
        action="store_true",
        help="Run a single in-process lease-stealing worker without spawning sibling GPU workers.",
    )
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument("--skip-downstream", action="store_true")
    p.add_argument("--skip-3d-probes", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir.resolve()

    vocabs = [v.strip() for v in args.vocab_modes.split(",") if v.strip()]
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    objectives = [canonicalize_objective(o.strip()) for o in args.objectives.split(",") if o.strip()]

    pending_run_ids: list[str] = []
    for sc in scales:
        for vm in vocabs:
            for obj in objectives:
                run_id = (
                    f"p2_vocab_{slugify_token(vm)}_{slugify_token(args.arm_id)}"
                    f"_{slugify_token(obj)}_{slugify_token(sc)}_e{int(args.max_epochs)}"
                )
                if not (
                    (out_dir / "runs" / f"{run_id}.json").is_file()
                    and (out_dir / "runs" / f"{run_id}.json.sha256").is_file()
                ):
                    pending_run_ids.append(run_id)

    gpu_ids = resolve_visible_gpu_ids(args.gpus or None)
    if (
        not args.single_worker
        and not args.no_multi_gpu
        and os.environ.get("PLM_DISABLE_AUTOSPAWN", "0") != "1"
        and args.device.strip().lower() in ("", "auto")
        and len(gpu_ids) >= 2
        and len(pending_run_ids) >= 2
    ):
        n_workers = min(len(gpu_ids), len(pending_run_ids))
        script_path = str(Path(__file__).resolve())
        base_cmd = [
            sys.executable,
            script_path,
            "--bundle-dir",
            str(args.bundle_dir),
            "--out-dir",
            str(out_dir),
            "--arm-id",
            str(args.arm_id),
            "--vocab-modes",
            str(args.vocab_modes),
            "--scales",
            str(args.scales),
            "--objectives",
            str(args.objectives),
            "--max-epochs",
            str(args.max_epochs),
            "--batch-size",
            str(args.batch_size),
            "--grad-accum-steps",
            str(args.grad_accum_steps),
            "--precision",
            str(args.precision),
            "--device",
            "auto",
            "--seed",
            str(args.seed),
            "--single-worker",
            "--no-multi-gpu",
        ]
        if args.skip_downstream:
            base_cmd.append("--skip-downstream")
        if args.skip_3d_probes:
            base_cmd.append("--skip-3d-probes")

        run_multi_gpu_job_queue(
            list(range(n_workers)),
            lambda _idx, _slot, _gpu_tok: base_cmd,
            gpus=gpu_ids[:n_workers],
            label="vocab-natural-workers",
        )
        return 0

    bundle = Stage2Bundle(args.bundle_dir)
    lease_mgr = SharedLeaseManager(out_dir / "leases")

    for sc in scales:
        for vm in vocabs:
            for obj in objectives:
                run_id = (
                    f"p2_vocab_{slugify_token(vm)}_{slugify_token(args.arm_id)}"
                    f"_{slugify_token(obj)}_{slugify_token(sc)}_e{int(args.max_epochs)}"
                )
                if (out_dir / "runs" / f"{run_id}.json").is_file() and (
                    out_dir / "runs" / f"{run_id}.json.sha256"
                ).is_file():
                    continue
                lease = lease_mgr.try_claim(run_id)
                if lease is None:
                    continue
                try:
                    print(
                        f"[vocab-natural] Running {run_id} (vocab={vm}, scale={sc}, obj={obj})",
                        flush=True,
                    )
                    res = execute_vocab_natural_run(
                        bundle=bundle,
                        out_dir=out_dir,
                        arm_id=args.arm_id,
                        vocab_mode=vm,
                        scale_id=sc,
                        objective=obj,
                        max_epochs=int(args.max_epochs),
                        batch_size=int(args.batch_size),
                        grad_accum_steps=int(args.grad_accum_steps),
                        precision=args.precision,
                        seed=int(args.seed),
                        device=args.device,
                        run_downstream=not args.skip_downstream,
                        run_3d_probes=not args.skip_3d_probes,
                    )
                    tt = (res.get("final_eval") or {}).get("three_tier_bits_per_aa") or {}
                    print(
                        f"[vocab-natural] Done {run_id}: H_unf={tt.get('H_unseen_fold'):.4f} "
                        f"H_cal={tt.get('H_cal'):.4f} Delta_cal={tt.get('Delta_cal'):.4f} bits/AA",
                        flush=True,
                    )
                finally:
                    lease_mgr.release(lease)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
