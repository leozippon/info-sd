"""Spot-safe training & milestone evaluation engine for S1.1-1.4 & S2.2 multimodal design.

Supports:
  - ``S1MultimodalRunSpec`` across ``s1_1_paradigms``, ``s1_2_optimizer``, ``s1_3_vocab_fusion``,
    ``s1_4_cond_dropout``, ``s1_4_star_matrix``, and ``s1_4_decoupled``
  - ``S2PanmodalRunSpec`` across ``panmodal_star`` and ``panmodal_decoupled`` on real proteins
  - Exact ``bf16`` and ``fp32_strict`` execution, ``Muon + AdamW`` hybrid optimization,
    multi-GPU DDP gradient synchronization, and Spot-safe ``_latest.pt`` checkpoint resume.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import signal
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from ..distributed_eval import (
    all_reduce_sum_f64,
    build_canonical_batches,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..memory_capacity.optimizers import build_named_optimizer, set_optimizer_lr
from ..multimodal.training import _sync_ddp_grads
from ..supply_demand.corpus import atomic_write_json_with_sha256, sha256_file
from ..supply_demand.objectives import (
    PreparedBatch,
    compute_objective_loss,
    prepare_ar_batch,
)
from ..supply_demand.training import (
    PREEMPT_EXIT_CODE,
    ActiveLease,
    SharedLeaseManager,
    atomic_torch_save,
    compute_lr,
    compute_peak_lr,
    compute_warmup_steps,
    setup_distributed,
)
from ..supply_demand.vocab_natural import SubwordSequenceStore, train_protein_bpe_tokenizer
from .decoupled_model import DecoupledMultimodalTransformer
from .evaluation import (
    DualPoolBenchmarkBundle,
    compute_three_tier_summary,
    evaluate_aa20_split_generic,
    evaluate_cross_mask_ood_suite,
    evaluate_layerwise_ridge_probes,
    evaluate_star_output_chain_rule,
    evaluate_subword_vocab_arm_split,
    evaluate_synthetic_ddg_zero_shot,
    fit_write_dynamics_trajectory,
)
from .spec import (
    BOS_TOKEN_ID,
    LN2,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    S1MultimodalRunSpec,
    S2PanmodalRunSpec,
    SCALE_SPECS,
    TRACK_ABSENT_ID,
    TRACK_MASK_ID,
    TRACK_PAD_ID,
    canonicalize_objective,
    default_mask_rate_for_objective,
    is_fixed_mask_objective,
    vram_safe_micro_batch_cap,
)
from .star_matrix import (
    ENV_VOCAB_PER_SLOT,
    MultimodalStarTransformer,
    configure_panmodal_star_flags,
    configure_synthetic_star_flags,
)
from .vocab_fusion import (
    CARTESIAN_BOS_ID,
    CARTESIAN_JOINT_MASK_ID,
    CARTESIAN_PAD_ID,
    VocabFusionTransformer,
    compute_murphy10_within_class_log_probs,
    map_aa_tokens_to_murphy10,
)

S1_RECEIPT_SCHEMA = "s1_multimodal_design_run"
S1_CKPT_SCHEMA = "s1_multimodal_design_ckpt"
S2_PANMODAL_RECEIPT_SCHEMA = "s2_panmodal_star_run"
S2_PANMODAL_CKPT_SCHEMA = "s2_panmodal_star_ckpt"

logger = logging.getLogger(__name__)


def is_design_run_completed(runs_dir: Path, run_id: str, *, expected_schema: str) -> bool:
    """Verify completed run receipt JSON + SHA-256 sidecar."""
    jp = runs_dir / f"{run_id}.json"
    sp = jp.with_name(jp.name + ".sha256")
    if not (jp.is_file() and sp.is_file()):
        return False
    parts = sp.read_text(encoding="utf-8").strip().split()
    if not parts or parts[0] != sha256_file(jp):
        return False
    try:
        doc = json.loads(jp.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        isinstance(doc, dict)
        and doc.get("schema") == expected_schema
        and doc.get("status") == "complete"
    )


@contextlib.contextmanager
def _precision_context(device: torch.device, precision: str) -> Iterator[Any]:
    """Configure CUDA autocast (bf16) or strict IEEE FP32 matmul (fp32_strict)."""
    if precision == "bf16" and device.type == "cuda":
        yield torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return
    if precision == "fp32_strict" and device.type == "cuda":
        prev_matmul = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            yield contextlib.nullcontext()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul
            torch.backends.cudnn.allow_tf32 = prev_cudnn
        return
    yield contextlib.nullcontext()


def prepare_sequence_objective_batch(
    objective: str,
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    *,
    generator: torch.Generator,
    mask_token_id: int = MASK_TOKEN_ID,
    pad_token_id: int = PAD_TOKEN_ID,
    bos_token_id: int = BOS_TOKEN_ID,
) -> PreparedBatch:
    """Prepare causal AR, fixed-rate MLM, uniform MDM, or cosine-schedule MDM batch."""
    canon = canonicalize_objective(objective)
    bsz, max_len = tokens.shape
    dev = tokens.device
    pos = torch.arange(max_len, device=dev, dtype=torch.long).unsqueeze(0)
    valid = pos < lengths.unsqueeze(1)

    if canon == "ar":
        if bos_token_id == BOS_TOKEN_ID and pad_token_id == PAD_TOKEN_ID:
            return prepare_ar_batch(tokens, lengths)
        inp = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=dev)
        inp[:, 0] = bos_token_id
        if max_len > 1:
            inp[:, 1:] = tokens[:, :-1]
            inp = torch.where(valid, inp, pad_token_id)
        targets = torch.where(valid, tokens.to(dtype=torch.long), pad_token_id)
        return PreparedBatch(
            objective="ar",
            input_ids=inp,
            attention_mask=valid,
            targets=targets,
            loss_mask=valid,
            n_loss_per_seq=lengths.to(dtype=torch.long),
            lengths=lengths.to(dtype=torch.long),
        )

    if is_fixed_mask_objective(canon):
        rate = default_mask_rate_for_objective(canon)
        m_prob = torch.full((bsz, 1), float(rate), dtype=torch.float32, device=dev)
    elif canon == "mdm_cosine":
        u = torch.rand((bsz, 1), dtype=torch.float32, device=dev, generator=generator)
        m_prob = torch.cos(u * (0.5 * math.pi)).clamp(min=0.02, max=1.0)
    else:
        # Uniform MDM (oa_uniform)
        m_prob = torch.rand((bsz, 1), dtype=torch.float32, device=dev, generator=generator).clamp(min=0.02, max=1.0)

    noise = torch.rand((bsz, max_len), dtype=torch.float32, device=dev, generator=generator)
    loss_mask = (noise < m_prob) & valid
    # Guarantee at least 1 masked token per sequence
    none_masked = (loss_mask.sum(dim=1) == 0) & (lengths > 0)
    if bool(none_masked.any().item()):
        fallback_col = torch.zeros((bsz,), dtype=torch.long, device=dev)
        loss_mask[none_masked, fallback_col[none_masked]] = True

    inp_masked = torch.where(loss_mask, mask_token_id, tokens)
    inp_masked = torch.where(valid, inp_masked, pad_token_id)
    targets = torch.where(valid, tokens.to(dtype=torch.long), pad_token_id)
    n_loss = loss_mask.sum(dim=1).to(dtype=torch.long).clamp(min=1)
    return PreparedBatch(
        objective=canon,
        input_ids=inp_masked,
        attention_mask=valid,
        targets=targets,
        loss_mask=loss_mask,
        n_loss_per_seq=n_loss,
        lengths=lengths.to(dtype=torch.long),
    )


def _build_s1_model(
    spec: S1MultimodalRunSpec,
    bundle: DualPoolBenchmarkBundle,
) -> tuple[nn.Module, dict[str, Any], torch.Tensor | None]:
    """Instantiate the exact model architecture for any S1.1-1.4 run specification."""
    max_l = max(256, int(bundle.train.aa_tokens.shape[1]) + 8)
    within_lp: torch.Tensor | None = None

    if spec.suite == "s1_3_vocab_fusion":
        bpe_tok = None
        if spec.vocab_fusion_arm == "bpe4096":
            bpe_tok = train_protein_bpe_tokenizer(
                bundle.train.decode_sequences(max_count=20_000),
                target_vocab_size=4096,
                mode="bpe4096",
                seed=spec.seed,
            )
        if spec.vocab_fusion_arm == "v10_reduced":
            within_lp = compute_murphy10_within_class_log_probs(bundle.train.aa_tokens)
        model = VocabFusionTransformer(
            arm=spec.vocab_fusion_arm,
            target_scale_id=spec.scale_id,
            objective=spec.objective,
            max_seq_len=max_l,
            bpe_tokenizer=bpe_tok,
            engram_orders=spec.engram_orders,
            engram_heads=spec.engram_heads,
            engram_d_mem=spec.engram_d_mem,
            rel_tol=0.01,
        )
        return model, model.parameter_breakdown(), within_lp

    if spec.suite == "s1_4_decoupled":
        extra_dim = 3
        if bundle.train.x_cont is not None and bundle.train.x_cont.shape[-1] >= 3:
            extra_dim = int(bundle.train.x_cont.shape[-1]) - 3
        model_dec = DecoupledMultimodalTransformer(
            spec.scale_id,
            arm=spec.decoupled_arm,
            objective=spec.objective,
            max_seq_len=max_l,
            extra_scalar_dim=extra_dim,
            has_4atom_backbone=False,
        )
        pb = model_dec.parameter_breakdown()
        pb["arm"] = spec.decoupled_arm
        return model_dec, pb, None

    # s1_1_paradigms, s1_2_optimizer, s1_4_cond_dropout, s1_4_star_matrix
    if spec.suite == "s1_4_cond_dropout":
        s_in = "z1" if spec.cond_modality == "z1" else ("x_cont" if spec.cond_modality == "x_cont" else "none")
        flags = configure_synthetic_star_flags(s_in, "s")
    elif spec.suite == "s1_4_star_matrix":
        flags = configure_synthetic_star_flags(spec.star_input, spec.star_output)
    else:
        flags = configure_synthetic_star_flags("none", "s")

    extra_dim_s = 3
    if bundle.train.x_cont is not None and bundle.train.x_cont.shape[-1] >= 3:
        extra_dim_s = int(bundle.train.x_cont.shape[-1]) - 3

    model_star = MultimodalStarTransformer(
        spec.scale_id,
        objective=spec.objective,
        max_seq_len=max_l,
        extra_scalar_dim=extra_dim_s,
        **flags,
    )
    return model_star, model_star.parameter_breakdown(), None


def _compute_generic_objective_loss(
    logits: torch.Tensor,
    prepared: PreparedBatch,
) -> torch.Tensor:
    """Compute exact fp32 objective loss in nats/token for arbitrary output vocabulary >= 2."""
    vocab_out = int(logits.shape[-1])
    if vocab_out < 2:
        raise ValueError(f"Expected output vocab >= 2, got {vocab_out}")

    safe_targets = torch.where(
        prepared.loss_mask,
        prepared.targets,
        torch.zeros_like(prepared.targets),
    )
    tok_ce = F.cross_entropy(
        logits.float().transpose(1, 2),
        safe_targets,
        reduction="none",
    )
    masked_ce = torch.where(prepared.loss_mask, tok_ce, torch.zeros_like(tok_ce))

    canon = canonicalize_objective(prepared.objective)
    if canon in ("oa_uniform", "mdm_cosine"):
        per_seq = masked_ce.sum(dim=-1) / prepared.n_loss_per_seq.to(dtype=torch.float32)
        weights = prepared.lengths.to(dtype=torch.float32)
        return (per_seq * weights).sum() / weights.sum().clamp(min=1.0)

    if canon == "ar" or is_fixed_mask_objective(canon):
        denom = prepared.loss_mask.sum().to(dtype=torch.float32).clamp(min=1.0)
        return masked_ce.sum() / denom

    raise ValueError(f"Unsupported objective {prepared.objective!r}")


def _compute_s1_step_loss(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    spec: S1MultimodalRunSpec,
    subword_batch: tuple[torch.Tensor, torch.Tensor] | None,
    generator: torch.Generator,
    autocast_ctx: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact per-batch loss across all S1.1-1.4 model classes."""
    tokens = batch["aa_tokens"]
    lengths = batch["lengths"]
    bsz, max_len = tokens.shape
    dev = tokens.device

    if isinstance(model, VocabFusionTransformer):
        arm = model.arm
        if subword_batch is not None:
            sw_tok, sw_lens = subword_batch
            prep = prepare_sequence_objective_batch(
                spec.objective,
                sw_tok,
                sw_lens,
                generator=generator,
                mask_token_id=model.mask_token_id,
                pad_token_id=model.pad_token_id,
                bos_token_id=model.bos_token_id,
            )
            with autocast_ctx:
                out = model(prep.input_ids, prep.attention_mask, right_padded=True)
            loss = _compute_generic_objective_loss(out.primary_logits, prep)
            return loss, {"loss_total": float(loss.detach().item())}

        if arm == "v10_reduced":
            c_tok = map_aa_tokens_to_murphy10(tokens)
            pos = torch.arange(max_len, device=dev).unsqueeze(0)
            c_tok = torch.where(pos < lengths.unsqueeze(1), c_tok, 12)
            prep10 = prepare_sequence_objective_batch(
                spec.objective,
                c_tok,
                lengths,
                generator=generator,
                mask_token_id=11,
                pad_token_id=12,
                bos_token_id=10,
            )
            with autocast_ctx:
                out10 = model(prep10.input_ids, prep10.attention_mask, right_padded=True)
            loss10 = _compute_generic_objective_loss(out10.primary_logits, prep10)
            return loss10, {"loss_total": float(loss10.detach().item())}

        if arm == "dual_cartesian_400":
            z1_t = batch.get("z1_tokens", torch.zeros_like(tokens)).clamp(0, 19)
            pos = torch.arange(max_len, device=dev).unsqueeze(0)
            valid = pos < lengths.unsqueeze(1)
            joint_tok = torch.where(valid, tokens.clamp(0, 19) * 20 + z1_t, CARTESIAN_PAD_ID)
            prep_c = prepare_sequence_objective_batch(
                spec.objective,
                joint_tok,
                lengths,
                generator=generator,
                mask_token_id=CARTESIAN_JOINT_MASK_ID,
                pad_token_id=CARTESIAN_PAD_ID,
                bos_token_id=CARTESIAN_BOS_ID,
            )
            with autocast_ctx:
                out_c = model(prep_c.input_ids, prep_c.attention_mask, right_padded=True)
            loss_c = _compute_generic_objective_loss(out_c.primary_logits, prep_c)
            return loss_c, {"loss_total": float(loss_c.detach().item())}

        # v20_baseline, dual_sum_esm3, dual_concat_2l, recommended_iso_ptotal, recommended_iso_pcore
        prep = prepare_sequence_objective_batch(spec.objective, tokens, lengths, generator=generator)
        valid = prep.attention_mask
        z1_in: torch.Tensor | None = None
        z1_pres: torch.Tensor | None = None
        z1_loss_mask = valid
        if model.has_z1_in and "z1_tokens" in batch:
            z1_raw = batch["z1_tokens"]
            drop_p = 0.50 if spec.pool_kind == "synthetic_gt_100m" else 0.0
            z1_pres = torch.rand((bsz,), device=dev, generator=generator) >= drop_p
            if spec.objective == "ar":
                z1_shift = torch.full_like(z1_raw, TRACK_ABSENT_ID)
                if max_len > 1:
                    z1_shift[:, 1:] = z1_raw[:, :-1]
                z1_in = torch.where(valid, z1_shift, TRACK_PAD_ID)
            else:
                z_msk = (torch.rand((bsz, max_len), device=dev, generator=generator) < 0.50) & valid
                z1_in = torch.where(z_msk, TRACK_MASK_ID, z1_raw)
                z1_in = torch.where(valid, z1_in, TRACK_PAD_ID)
                z1_loss_mask = ((~z1_pres).unsqueeze(1) | z_msk) & valid

        with autocast_ctx:
            out_v = model(prep.input_ids, valid, z1_input_ids=z1_in, z1_present=z1_pres, right_padded=True)
        l_seq = compute_objective_loss(out_v.primary_logits, prep)
        l_z1 = torch.zeros((), dtype=torch.float32, device=dev)
        if out_v.aux_z1_logits is not None and "z1_tokens" in batch and float(spec.lambda_aux_z1) > 0.0:
            z_tgt = torch.where(z1_loss_mask, batch["z1_tokens"].clamp(0, 19), torch.zeros_like(tokens))
            ce_z = F.cross_entropy(out_v.aux_z1_logits.float().transpose(1, 2), z_tgt, reduction="none")
            l_z1 = torch.where(z1_loss_mask, ce_z, torch.zeros_like(ce_z)).sum() / z1_loss_mask.sum().float().clamp(min=1.0)
        tot = l_seq + float(spec.lambda_aux_z1) * l_z1
        return tot, {"loss_total": float(tot.detach().item()), "loss_seq": float(l_seq.detach().item())}

    if isinstance(model, DecoupledMultimodalTransformer):
        prep = prepare_sequence_objective_batch(spec.objective, tokens, lengths, generator=generator)
        valid = prep.attention_mask
        drop_p = float(spec.cond_drop_prob)
        c_pres = torch.rand((bsz,), device=dev, generator=generator) >= drop_p
        z1_raw = batch.get("z1_tokens")
        z1_in_dec = z1_raw
        z_loss_m = valid
        if model.reads_discrete and z1_raw is not None:
            z_msk = (torch.rand((bsz, max_len), device=dev, generator=generator) < 0.50) & valid
            z1_in_dec = torch.where(z_msk, TRACK_MASK_ID, z1_raw)
            z_loss_m = ((~c_pres).unsqueeze(1) | z_msk) & valid
        elif model.reads_continuous:
            # Supervise output heads preferentially on dropped samples (or all valid if drop_p == 0)
            if bool((~c_pres).any().item()):
                z_loss_m = (~c_pres).unsqueeze(1) & valid

        with autocast_ctx:
            out_d = model(
                prep.input_ids,
                valid,
                z1_tokens=z1_in_dec,
                x_cont=batch.get("x_cont"),
                cond_present=c_pres,
                right_padded=True,
            )
        l_seq = compute_objective_loss(out_d.aa_logits, prep)
        l_z1 = torch.zeros((), dtype=torch.float32, device=dev)
        if out_d.z1_logits is not None and z1_raw is not None and float(spec.lambda_aux_z1) > 0.0:
            zt = torch.where(z_loss_m, z1_raw.clamp(0, 19), torch.zeros_like(z1_raw))
            cez = F.cross_entropy(out_d.z1_logits.float().transpose(1, 2), zt, reduction="none")
            l_z1 = torch.where(z_loss_m, cez, torch.zeros_like(cez)).sum() / z_loss_m.sum().float().clamp(min=1.0)

        l_flow = torch.zeros((), dtype=torch.float32, device=dev)
        if model.flow_head is not None and out_d.flow_targets is not None and float(spec.lambda_flow_x) > 0.0:
            l_flow = model.flow_head.compute_flow_matching_loss(
                out_d.hidden_last, out_d.flow_targets, z_loss_m, generator=generator
            )
        tot_d = l_seq + float(spec.lambda_aux_z1) * l_z1 + float(spec.lambda_flow_x) * l_flow
        return tot_d, {
            "loss_total": float(tot_d.detach().item()),
            "loss_seq": float(l_seq.detach().item()),
            "loss_z1": float(l_z1.detach().item()),
            "loss_flow": float(l_flow.detach().item()),
        }

    # MultimodalStarTransformer (1.1, 1.2, 1.4(i), 1.4(ii))
    assert isinstance(model, MultimodalStarTransformer)
    prep = prepare_sequence_objective_batch(spec.objective, tokens, lengths, generator=generator)
    valid = prep.attention_mask
    drop_p = float(spec.cond_drop_prob)
    c_pres = torch.rand((bsz,), device=dev, generator=generator) >= drop_p

    z1_raw = batch.get("z1_tokens")
    z2_raw = batch.get("z2_tokens")
    z1_in_s = z1_raw
    z2_in_s = z2_raw
    z1_loss_m = valid
    z2_loss_m = valid

    if model.use_z1_in and model.use_z1_out and z1_raw is not None:
        m1 = (torch.rand((bsz, max_len), device=dev, generator=generator) < 0.50) & valid
        z1_in_s = torch.where(m1, TRACK_MASK_ID, z1_raw)
        z1_loss_m = ((~c_pres).unsqueeze(1) | m1) & valid
    if model.use_z2_in and model.use_z2_out and z2_raw is not None:
        m2 = (torch.rand((bsz, max_len), device=dev, generator=generator) < 0.50) & valid
        z2_in_s = torch.where(m2, TRACK_MASK_ID, z2_raw)
        z2_loss_m = ((~c_pres).unsqueeze(1) | m2) & valid

    with autocast_ctx:
        out_s = model(
            prep.input_ids,
            valid,
            z1_in=z1_in_s,
            z1_present=c_pres,
            z2_in=z2_in_s,
            z2_present=c_pres,
            x_cont_in=batch.get("x_cont"),
            x_present=c_pres,
            chain_s_tokens=tokens,
            chain_z1_tokens=z1_raw,
            right_padded=True,
        )
    l_seq = compute_objective_loss(out_s.aa_logits, prep)
    l_z1 = torch.zeros((), dtype=torch.float32, device=dev)
    if out_s.z1_logits is not None and z1_raw is not None and float(spec.lambda_aux_z1) > 0.0:
        zt1 = torch.where(z1_loss_m, z1_raw.clamp(0, 19), torch.zeros_like(z1_raw))
        ce1 = F.cross_entropy(out_s.z1_logits.float().transpose(1, 2), zt1, reduction="none")
        l_z1 = torch.where(z1_loss_m, ce1, torch.zeros_like(ce1)).sum() / z1_loss_m.sum().float().clamp(min=1.0)

    l_z2 = torch.zeros((), dtype=torch.float32, device=dev)
    if out_s.z2_logits is not None and z2_raw is not None and float(spec.lambda_aux_z2) > 0.0:
        zt2 = torch.where(z2_loss_m, z2_raw.clamp(0, 19), torch.zeros_like(z2_raw))
        ce2 = F.cross_entropy(out_s.z2_logits.float().transpose(1, 2), zt2, reduction="none")
        l_z2 = torch.where(z2_loss_m, ce2, torch.zeros_like(ce2)).sum() / z2_loss_m.sum().float().clamp(min=1.0)

    tot_s = l_seq + float(spec.lambda_aux_z1) * l_z1 + float(spec.lambda_aux_z2) * l_z2
    return tot_s, {
        "loss_total": float(tot_s.detach().item()),
        "loss_seq": float(l_seq.detach().item()),
        "loss_z1": float(l_z1.detach().item()),
        "loss_z2": float(l_z2.detach().item()),
    }


def _evaluate_s1_milestone(
    model: nn.Module,
    bundle: DualPoolBenchmarkBundle,
    *,
    spec: S1MultimodalRunSpec,
    epoch: int,
    is_final: bool,
    within_lp: torch.Tensor | None,
    device: torch.device,
    eval_batch_size: int = 64,
    eval_draws: int = 8,
) -> dict[str, Any]:
    """Run milestone or final evaluation for any S1.1-1.4 model."""
    was_training = model.training
    model.eval()
    try:
        if isinstance(model, VocabFusionTransformer):
            tr_ev = evaluate_subword_vocab_arm_split(
                model, bundle.eval_train, objective=spec.objective, within_class_lp=within_lp, batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
            )
            hom_ev = evaluate_subword_vocab_arm_split(
                model, bundle.eval_unseen_homolog, objective=spec.objective, within_class_lp=within_lp, batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
            )
            unf_ev = evaluate_subword_vocab_arm_split(
                model, bundle.eval_unseen_fold, objective=spec.objective, within_class_lp=within_lp, batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
            )
            tt = compute_three_tier_summary(tr_ev, hom_ev, unf_ev)
            out: dict[str, Any] = {
                "epoch": int(epoch),
                "three_tier": tt,
                "unseen_fold_detail": unf_ev,
            }
            if is_final and spec.eval_layerwise_probes and model.tokenizer is None and model.arm != "dual_cartesian_400":
                def _vf_hs(inp: torch.Tensor, val: torch.Tensor) -> list[torch.Tensor]:
                    if model.arm == "v10_reduced":
                        c_in = map_aa_tokens_to_murphy10(inp.clamp(0, 19))
                        c_in = torch.where(inp == BOS_TOKEN_ID, torch.full_like(c_in, 10), c_in)
                        c_in = torch.where(inp == MASK_TOKEN_ID, torch.full_like(c_in, 11), c_in)
                        c_in = torch.where(val, c_in, torch.full_like(c_in, 12))
                        hs = model(c_in, val, right_padded=True, return_hidden_states=True).hidden_states
                    else:
                        hs = model(inp, val, right_padded=True, return_hidden_states=True).hidden_states
                    assert hs is not None
                    return hs

                out["layerwise_probes"] = evaluate_layerwise_ridge_probes(
                    _vf_hs, bundle.eval_unseen_fold, objective=spec.objective, eval_suite=bundle.eval_suite, precision=spec.precision, device=device
                )
            return out

        if isinstance(model, DecoupledMultimodalTransformer):
            def _dec_fn(inp: torch.Tensor, val: torch.Tensor, b: dict[str, torch.Tensor]) -> torch.Tensor:
                return model(
                    inp,
                    val,
                    z1_tokens=b.get("z1_tokens"),
                    x_cont=b.get("x_cont"),
                    cond_present=b["condition_active"],
                    right_padded=True,
                ).aa_logits

            has_cond = model.reads_discrete or model.reads_continuous
            primary_mode = "true" if (has_cond and float(spec.cond_drop_prob) == 0.0) else "null"
            tr_ev = evaluate_aa20_split_generic(
                _dec_fn, bundle.eval_train, objective=spec.objective, condition_mode=primary_mode, batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
            )
            hom_ev = evaluate_aa20_split_generic(
                _dec_fn, bundle.eval_unseen_homolog, objective=spec.objective, condition_mode=primary_mode, batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
            )
            unf_null = evaluate_aa20_split_generic(
                _dec_fn, bundle.eval_unseen_fold, objective=spec.objective, condition_mode="null", batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
            )
            unf_true = evaluate_aa20_split_generic(
                _dec_fn, bundle.eval_unseen_fold, objective=spec.objective, condition_mode="true", batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
            )
            unf_shuf = evaluate_aa20_split_generic(
                _dec_fn, bundle.eval_unseen_fold, objective=spec.objective, condition_mode="shuf", batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
            )
            unf_prim = unf_true if primary_mode == "true" else unf_null
            tt = compute_three_tier_summary(tr_ev, hom_ev, unf_prim)
            b_ext = {
                "H_null": unf_null["cross_entropy_bits_per_res"],
                "H_null_cal": unf_null.get("H_cal", unf_null["cross_entropy_bits_per_res"]),
                "Delta_cal_null": unf_null.get("Delta_cal", 0.0),
                "H_cond": unf_true["cross_entropy_bits_per_res"],
                "H_cond_cal": unf_true.get("H_cal", unf_true["cross_entropy_bits_per_res"]),
                "Delta_cal_cond": unf_true.get("Delta_cal", 0.0),
                "H_shuf": unf_shuf["cross_entropy_bits_per_res"],
                "b_ext_vs_null": unf_null["cross_entropy_bits_per_res"] - unf_true["cross_entropy_bits_per_res"],
                "b_ext_vs_null_cal": unf_null.get("H_cal", unf_null["cross_entropy_bits_per_res"]) - unf_true.get("H_cal", unf_true["cross_entropy_bits_per_res"]),
                "b_ext_vs_shuf": unf_shuf["cross_entropy_bits_per_res"] - unf_true["cross_entropy_bits_per_res"],
            }
            # Evaluate decoupled write heads (discrete Z_1 + continuous flow geometry R^2) on unseen_fold
            ctx_ev = resolve_eval_dist_context()
            write_metrics: dict[str, Any] = {}
            n_w = min(128, bundle.eval_unseen_fold.n_sequences)
            canon_w = build_canonical_batches(n_w, batch_size=eval_batch_size)
            my_w = stripe_canonical_batches(canon_w, rank=ctx_ev.rank, world_size=ctx_ev.world_size)
            z1_ce_sum, z1_corr_sum, val_tok_sum = 0.0, 0.0, 0.0
            has_z1_w = False
            flow_sq_err_sum, flow_y_sum, flow_y2_sum, flow_elem_count = 0.0, 0.0, 0.0, 0.0
            has_flow_w = False
            for cb_w in my_w:
                b_sub = bundle.eval_unseen_fold.collate_indices(cb_w.indices, device=device, pad_to_multiple=8)
                tok_s = b_sub["aa_tokens"]
                len_s = b_sub["lengths"]
                val_s = torch.arange(tok_s.shape[1], device=device).unsqueeze(0) < len_s.unsqueeze(1)
                inp_s = prepare_ar_batch(tok_s, len_s).input_ids if model.is_causal else tok_s
                fwd_w = model(
                    inp_s,
                    val_s,
                    z1_tokens=None,
                    x_cont=b_sub.get("x_cont"),
                    cond_present=torch.zeros((int(cb_w.indices.size),), dtype=torch.bool, device=device),
                    right_padded=True,
                )
                if fwd_w.z1_logits is not None and "z1_tokens" in b_sub:
                    has_z1_w = True
                    zt = torch.where(val_s, b_sub["z1_tokens"].clamp(0, 19), torch.zeros_like(tok_s))
                    cez = F.cross_entropy(fwd_w.z1_logits.float().transpose(1, 2), zt, reduction="none") / LN2
                    z1_ce_sum += float(torch.where(val_s, cez, torch.zeros_like(cez)).sum().item())
                    z1_corr_sum += float(((fwd_w.z1_logits.argmax(dim=-1) == zt) & val_s).sum().item())
                    val_tok_sum += float(val_s.sum().item())
                if model.flow_head is not None and fwd_w.flow_targets is not None:
                    has_flow_w = True
                    pred_f = model.flow_head.sample_euler(fwd_w.hidden_last, n_steps=16, seed=20261129 + cb_w.start)
                    tf = fwd_w.flow_targets.float()
                    mf = val_s.unsqueeze(-1).expand_as(tf)
                    tf_sel = tf[mf].to(dtype=torch.float64)
                    diff_sel = (pred_f - tf)[mf].to(dtype=torch.float64)
                    flow_sq_err_sum += float((diff_sel * diff_sel).sum().item())
                    flow_y_sum += float(tf_sel.sum().item())
                    flow_y2_sum += float((tf_sel * tf_sel).sum().item())
                    flow_elem_count += float(tf_sel.numel())

            red_w = all_reduce_sum_f64(
                [
                    z1_ce_sum,
                    z1_corr_sum,
                    val_tok_sum,
                    1.0 if has_z1_w else 0.0,
                    flow_sq_err_sum,
                    flow_y_sum,
                    flow_y2_sum,
                    flow_elem_count,
                    1.0 if has_flow_w else 0.0,
                ],
                device=device,
                is_distributed=ctx_ev.is_distributed,
            )
            if red_w[3] > 0.0 and red_w[2] > 0.0:
                h_z1 = float(red_w[0] / red_w[2])
                write_metrics["H_Z1_from_S_bits"] = h_z1
                write_metrics["delta_h_Z1_from_S_bits"] = float(math.log2(20.0) - h_z1)
                write_metrics["Z1_acc"] = float(red_w[1] / red_w[2])
            if red_w[8] > 0.0 and red_w[7] > 0.0:
                mse_f = float(red_w[4] / red_w[7])
                mean_f = float(red_w[5] / red_w[7])
                var_f = max(1e-8, float(red_w[6] / red_w[7]) - mean_f * mean_f)
                write_metrics["flow_recon_rmse"] = math.sqrt(mse_f)
                write_metrics["flow_recon_r2"] = 1.0 - mse_f / var_f

            return {
                "epoch": int(epoch),
                "three_tier": tt,
                "b_ext": b_ext,
                "decoupled_write": write_metrics,
            }

        assert isinstance(model, MultimodalStarTransformer)
        has_in = model.use_z1_in or model.use_z2_in or model.use_x_cont_in

        def _star_fn(inp: torch.Tensor, val: torch.Tensor, b: dict[str, torch.Tensor]) -> torch.Tensor:
            c_act = b["condition_active"]
            return model(
                inp,
                val,
                z1_in=b.get("z1_tokens"),
                z1_present=c_act,
                z2_in=b.get("z2_tokens"),
                z2_present=c_act,
                x_cont_in=b.get("x_cont"),
                x_present=c_act,
                right_padded=True,
            ).aa_logits

        prim_mode = "true" if (has_in and float(spec.cond_drop_prob) == 0.0) else "null"
        tr_ev = evaluate_aa20_split_generic(
            _star_fn, bundle.eval_train, objective=spec.objective, condition_mode=prim_mode, batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
        )
        hom_ev = evaluate_aa20_split_generic(
            _star_fn, bundle.eval_unseen_homolog, objective=spec.objective, condition_mode=prim_mode, batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
        )
        unf_null = evaluate_aa20_split_generic(
            _star_fn, bundle.eval_unseen_fold, objective=spec.objective, condition_mode="null", batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
        )
        unf_prim = unf_null
        b_ext_star: dict[str, Any] | None = None
        if has_in:
            unf_true = evaluate_aa20_split_generic(
                _star_fn, bundle.eval_unseen_fold, objective=spec.objective, condition_mode="true", batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
            )
            unf_shuf = evaluate_aa20_split_generic(
                _star_fn, bundle.eval_unseen_fold, objective=spec.objective, condition_mode="shuf", batch_size=eval_batch_size, precision=spec.precision, n_draws=eval_draws, device=device
            )
            if prim_mode == "true":
                unf_prim = unf_true
            b_ext_star = {
                "H_null": unf_null["cross_entropy_bits_per_res"],
                "H_null_cal": unf_null.get("H_cal", unf_null["cross_entropy_bits_per_res"]),
                "Delta_cal_null": unf_null.get("Delta_cal", 0.0),
                "H_cond": unf_true["cross_entropy_bits_per_res"],
                "H_cond_cal": unf_true.get("H_cal", unf_true["cross_entropy_bits_per_res"]),
                "Delta_cal_cond": unf_true.get("Delta_cal", 0.0),
                "H_shuf": unf_shuf["cross_entropy_bits_per_res"],
                "b_ext_vs_null": unf_null["cross_entropy_bits_per_res"] - unf_true["cross_entropy_bits_per_res"],
                "b_ext_vs_null_cal": unf_null.get("H_cal", unf_null["cross_entropy_bits_per_res"]) - unf_true.get("H_cal", unf_true["cross_entropy_bits_per_res"]),
                "b_ext_vs_shuf": unf_shuf["cross_entropy_bits_per_res"] - unf_true["cross_entropy_bits_per_res"],
            }

        tt = compute_three_tier_summary(tr_ev, hom_ev, unf_prim)
        res_m: dict[str, Any] = {"epoch": int(epoch), "three_tier": tt}
        if b_ext_star is not None:
            res_m["b_ext"] = b_ext_star

        if model.use_z1_out or model.use_z2_out:
            res_m["output_chain_rule"] = evaluate_star_output_chain_rule(
                model, bundle.eval_unseen_fold, base_s_eval=unf_null, batch_size=eval_batch_size, precision=spec.precision, device=device
            )

        if is_final:
            if spec.eval_cross_mask_ood and spec.objective != "ar":
                res_m["cross_mask_ood"] = evaluate_cross_mask_ood_suite(
                    _star_fn,
                    bundle.eval_unseen_fold,
                    objective=spec.objective,
                    condition_mode=prim_mode,
                    batch_size=eval_batch_size,
                    precision=spec.precision,
                    device=device,
                )
            if spec.eval_downstream and (bundle.ddg_seen is not None or bundle.ddg_unseen is not None):
                res_m["downstream_ddg"] = {
                    "seen_family": evaluate_synthetic_ddg_zero_shot(
                        _star_fn, bundle.ddg_seen, objective=spec.objective, precision=spec.precision, device=device
                    ),
                    "unseen_family": evaluate_synthetic_ddg_zero_shot(
                        _star_fn, bundle.ddg_unseen, objective=spec.objective, precision=spec.precision, device=device
                    ),
                }
            if spec.eval_layerwise_probes:
                def _star_hs(inp: torch.Tensor, val: torch.Tensor) -> list[torch.Tensor]:
                    hs = model(inp, val, right_padded=True, return_hidden_states=True).hidden_states
                    assert hs is not None
                    return hs

                res_m["layerwise_probes"] = evaluate_layerwise_ridge_probes(
                    _star_hs, bundle.eval_unseen_fold, objective=spec.objective, eval_suite=bundle.eval_suite, precision=spec.precision, device=device
                )
        return res_m
    finally:
        if was_training:
            model.train()


def execute_s1_multimodal_run(
    spec: S1MultimodalRunSpec,
    bundle: DualPoolBenchmarkBundle,
    out_dir: Path | str,
    *,
    device: torch.device | str | None = None,
    resume: bool = True,
    eval_draws: int = 8,
    lease_manager: SharedLeaseManager | None = None,
    active_lease: ActiveLease | None = None,
    install_signal_handlers: bool = True,
) -> dict[str, Any]:
    """Execute one S1.1-1.4 run end-to-end with Spot-safe checkpointing & SHA-256 receipt."""
    ctx = setup_distributed(device=device)
    dev = ctx.device
    out_root = Path(out_dir).resolve()
    runs_dir = out_root / "runs"
    ckpts_dir = out_root / "checkpoints"
    if ctx.rank == 0:
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpts_dir.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    torch.manual_seed(int(spec.seed))
    np.random.seed(int(spec.seed) % (2 ** 31 - 1))

    raw_model, param_info, within_lp = _build_s1_model(spec, bundle)
    raw_model = raw_model.to(dev)
    if ctx.is_distributed:
        for p in raw_model.parameters():
            dist.broadcast(p.data, src=0)

    n_train = bundle.train.n_sequences
    vram_bytes = int(torch.cuda.get_device_properties(dev).total_memory) if dev.type == "cuda" else None
    micro_bs = min(
        int(spec.batch_size),
        vram_safe_micro_batch_cap(spec.scale_id, vram_bytes, int(spec.batch_size)),
        max(1, n_train // max(1, ctx.world_size)),
    )
    eff_bs = micro_bs * int(spec.grad_accum_steps) * ctx.world_size
    steps_per_epoch = max(1, math.ceil(float(n_train) / float(eff_bs)))
    total_steps = steps_per_epoch * int(spec.max_epochs)

    scale_ref = SCALE_SPECS[spec.scale_id]
    peak_lr = compute_peak_lr(scale_ref.base_lr, eff_bs, override=spec.peak_lr_override)
    warmup_steps = compute_warmup_steps(total_steps)
    optimizer = build_named_optimizer(
        raw_model,
        optimizer_name=spec.optimizer,
        peak_lr=peak_lr,
        weight_decay=spec.weight_decay,
        device=dev,
        muon_lr=spec.muon_lr,
    )

    subword_store: SubwordSequenceStore | None = None
    if isinstance(raw_model, VocabFusionTransformer) and raw_model.tokenizer is not None:
        subword_store = SubwordSequenceStore.from_sequences(
            bundle.train.decode_sequences(), raw_model.tokenizer
        )

    latest_ckpt = ckpts_dir / f"{spec.run_id}_latest.pt"
    start_epoch = 1
    global_step = 0
    trajectory: list[dict[str, Any]] = []

    if resume and latest_ckpt.is_file():
        ckpt = torch.load(latest_ckpt, map_location=dev, weights_only=False)
        if isinstance(ckpt, dict) and ckpt.get("schema") == S1_CKPT_SCHEMA:
            raw_model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = int(ckpt.get("epoch_done", 0)) + 1
            global_step = int(ckpt.get("global_step", 0))
            trajectory = list(ckpt.get("trajectory", []))

    preempted = False
    prev_sigterm = None
    if install_signal_handlers:
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            nonlocal preempted
            preempted = True

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    t_run_start = time.perf_counter()
    last_ckpt_t = t_run_start
    last_heartbeat_t = t_run_start
    eval_set = set(spec.eval_epochs)

    try:
        for epoch in range(start_epoch, int(spec.max_epochs) + 1):
            raw_model.train()
            ep_rng = np.random.default_rng(int(spec.seed) + epoch * 1009)
            perm = ep_rng.permutation(n_train)
            gen = torch.Generator(device=dev).manual_seed(int(spec.seed) + epoch * 7919 + ctx.rank)

            cursor = 0
            optimizer.zero_grad(set_to_none=True)
            for _step in range(steps_per_epoch):
                cur_lr = compute_lr(
                    global_step + 1,
                    total_steps=total_steps,
                    peak_lr=peak_lr,
                    warmup_steps=warmup_steps,
                    schedule=spec.lr_schedule,
                    cooldown_fraction=spec.cooldown_fraction,
                    min_lr_ratio=spec.min_lr_ratio,
                )
                set_optimizer_lr(optimizer, cur_lr, peak_lr=peak_lr)

                with _precision_context(dev, spec.precision) as ac_ctx:
                    for _ga in range(int(spec.grad_accum_steps)):
                        span = micro_bs * ctx.world_size
                        if cursor + span > n_train:
                            perm = ep_rng.permutation(n_train)
                            cursor = 0
                        sl_all = perm[cursor : cursor + span]
                        cursor += span
                        rank_idx = sl_all[ctx.rank :: ctx.world_size]
                        batch = bundle.train.collate_indices(rank_idx, device=dev, pad_to_multiple=8)
                        sw_b: tuple[torch.Tensor, torch.Tensor] | None = None
                        if subword_store is not None:
                            sw_tok, sw_len, _ = subword_store.collate_indices(rank_idx, device=dev, pad_to_multiple=8)
                            sw_b = (sw_tok, sw_len)

                        loss, _ = _compute_s1_step_loss(
                            raw_model,
                            batch,
                            spec=spec,
                            subword_batch=sw_b,
                            generator=gen,
                            autocast_ctx=ac_ctx,
                        )
                        (loss / float(spec.grad_accum_steps)).backward()

                if ctx.is_distributed:
                    _sync_ddp_grads(raw_model, ctx.world_size)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if ctx.rank == 0 and lease_manager is not None and active_lease is not None:
                    now_hb = time.perf_counter()
                    if now_hb - last_heartbeat_t >= 60.0:
                        lease_manager.heartbeat(active_lease)
                        last_heartbeat_t = now_hb

                if preempted:
                    break

            if preempted:
                if ctx.rank == 0:
                    atomic_torch_save(
                        latest_ckpt,
                        {
                            "schema": S1_CKPT_SCHEMA,
                            "run_id": spec.run_id,
                            "epoch_done": epoch - 1,
                            "global_step": global_step,
                            "model_state_dict": raw_model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "trajectory": trajectory,
                        },
                    )
                return {"status": "preempted", "epoch_done": epoch - 1, "exit_code": PREEMPT_EXIT_CODE}

            if epoch in eval_set or epoch == int(spec.max_epochs):
                is_fin = epoch == int(spec.max_epochs)
                ms_ev = _evaluate_s1_milestone(
                    raw_model,
                    bundle,
                    spec=spec,
                    epoch=epoch,
                    is_final=is_fin,
                    within_lp=within_lp,
                    device=dev,
                    eval_batch_size=max(16, micro_bs),
                    eval_draws=eval_draws,
                )
                if ctx.rank == 0:
                    trajectory.append(ms_ev)
                if ctx.is_distributed:
                    dist.barrier()

            now_t = time.perf_counter()
            if ctx.rank == 0 and (now_t - last_ckpt_t >= float(spec.checkpoint_interval_sec)):
                atomic_torch_save(
                    latest_ckpt,
                    {
                        "schema": S1_CKPT_SCHEMA,
                        "run_id": spec.run_id,
                        "epoch_done": epoch,
                        "global_step": global_step,
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "trajectory": trajectory,
                    },
                )
                last_ckpt_t = now_t

        lease_ok = True
        if ctx.rank == 0 and lease_manager is not None and active_lease is not None:
            lease_ok = lease_manager.verify_ownership(active_lease)
        if ctx.is_distributed:
            ok_flag = torch.tensor([1 if lease_ok else 0], dtype=torch.int64, device=dev)
            dist.broadcast(ok_flag, src=0)
            lease_ok = bool(ok_flag.item() > 0)
        if not lease_ok:
            if ctx.rank == 0:
                logger.warning(
                    "Fencing gate aborted publish for %s: lease ownership lost (%s).",
                    spec.run_id,
                    active_lease.path if active_lease is not None else "unknown",
                )
            return {
                "schema": S1_RECEIPT_SCHEMA,
                "run_id": spec.run_id,
                "status": "aborted_lost_lease",
            }

        if ctx.rank != 0:
            return {"schema": S1_RECEIPT_SCHEMA, "status": "complete", "run_id": spec.run_id}

        if spec.save_final_checkpoint:
            atomic_torch_save(
                ckpts_dir / f"{spec.run_id}_final.pt",
                {
                    "schema": S1_CKPT_SCHEMA,
                    "run_id": spec.run_id,
                    "run_spec": spec.to_dict(),
                    "parameter_breakdown": param_info,
                    "epoch_done": int(spec.max_epochs),
                    "global_step": global_step,
                    "model_state_dict": raw_model.state_dict(),
                },
            )
            latest_ckpt.unlink(missing_ok=True)

        p_core = int(param_info.get("n_params_core", scale_ref.exact_non_embedding_params))
        p_tot = int(param_info.get("n_params_total", scale_ref.exact_total_params))
        dynamics = fit_write_dynamics_trajectory(
            trajectory,
            n_params_core=p_core,
            n_params_total=p_tot,
            n_train_tokens=bundle.train.total_tokens,
        )
        receipt: dict[str, Any] = {
            "schema": S1_RECEIPT_SCHEMA,
            "status": "complete",
            "run_id": spec.run_id,
            "suite": spec.suite,
            "pool_kind": spec.pool_kind,
            "run_spec": spec.to_dict(),
            "parameter_breakdown": param_info,
            "corpus_stats": {
                "n_train_sequences": bundle.train.n_sequences,
                "n_train_tokens": bundle.train.total_tokens,
                "metadata": bundle.metadata or {},
            },
            "write_dynamics": dynamics,
            "final_eval": trajectory[-1] if trajectory else {},
            "trajectory": trajectory,
            "wall_sec": round(time.perf_counter() - t_run_start, 3),
        }
        atomic_write_json_with_sha256(runs_dir / f"{spec.run_id}.json", receipt)
        return receipt
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


def execute_s2_panmodal_run(
    spec: S2PanmodalRunSpec,
    bundle: DualPoolBenchmarkBundle,
    out_dir: Path | str,
    *,
    device: torch.device | str | None = None,
    resume: bool = True,
    eval_draws: int = 8,
    lease_manager: SharedLeaseManager | None = None,
    active_lease: ActiveLease | None = None,
    install_signal_handlers: bool = True,
) -> dict[str, Any]:
    """Execute one S2.2 Real-Protein 3D/MSA/Env Star or Read-Write Decoupled run."""
    ctx = setup_distributed(device=device)
    dev = ctx.device
    out_root = Path(out_dir).resolve()
    runs_dir = out_root / "runs"
    ckpts_dir = out_root / "checkpoints"
    if ctx.rank == 0:
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpts_dir.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    torch.manual_seed(int(spec.seed))
    np.random.seed(int(spec.seed) % (2 ** 31 - 1))

    flags = configure_panmodal_star_flags(spec.panmodal_input, spec.panmodal_output)
    extra_sc_dim = int(bundle.train.x_cont.shape[-1]) if bundle.train.x_cont is not None else 0
    model = MultimodalStarTransformer(
        spec.scale_id,
        objective=spec.objective,
        max_seq_len=max(spec.max_seq_len, int(bundle.train.aa_tokens.shape[1]) + 8),
        extra_scalar_dim=extra_sc_dim,
        **flags,
    ).to(dev)

    if ctx.is_distributed:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    n_train = bundle.train.n_sequences
    vram_bytes = int(torch.cuda.get_device_properties(dev).total_memory) if dev.type == "cuda" else None
    micro_bs = min(
        int(spec.batch_size),
        vram_safe_micro_batch_cap(spec.scale_id, vram_bytes, int(spec.batch_size)),
        max(1, n_train // max(1, ctx.world_size)),
    )
    eff_bs = micro_bs * int(spec.grad_accum_steps) * ctx.world_size
    steps_per_epoch = max(1, math.ceil(float(n_train) / float(eff_bs)))
    total_steps = steps_per_epoch * int(spec.max_epochs)
    scale_ref = SCALE_SPECS[spec.scale_id]
    peak_lr = compute_peak_lr(scale_ref.base_lr, eff_bs)
    warmup_steps = compute_warmup_steps(total_steps)
    optimizer = build_named_optimizer(
        model,
        optimizer_name=spec.optimizer,
        peak_lr=peak_lr,
        weight_decay=spec.weight_decay,
        device=dev,
        muon_lr=spec.muon_lr,
    )

    latest_ckpt = ckpts_dir / f"{spec.run_id}_latest.pt"
    start_epoch = 1
    global_step = 0
    trajectory: list[dict[str, Any]] = []

    if resume and latest_ckpt.is_file():
        ckpt = torch.load(latest_ckpt, map_location=dev, weights_only=False)
        if isinstance(ckpt, dict) and ckpt.get("schema") == S2_PANMODAL_CKPT_SCHEMA:
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = int(ckpt.get("epoch_done", 0)) + 1
            global_step = int(ckpt.get("global_step", 0))
            trajectory = list(ckpt.get("trajectory", []))

    preempted = False
    prev_sigterm = None
    if install_signal_handlers:
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            nonlocal preempted
            preempted = True

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    t_start = time.perf_counter()
    last_ckpt_t = t_start
    last_heartbeat_t = t_start
    eval_set = set(spec.eval_epochs)

    try:
        for epoch in range(start_epoch, int(spec.max_epochs) + 1):
            model.train()
            ep_rng = np.random.default_rng(int(spec.seed) + epoch * 1009)
            perm = ep_rng.permutation(n_train)
            gen = torch.Generator(device=dev).manual_seed(int(spec.seed) + epoch * 7919 + ctx.rank)
            cursor = 0
            optimizer.zero_grad(set_to_none=True)

            for _step in range(steps_per_epoch):
                cur_lr = compute_lr(
                    global_step + 1,
                    total_steps=total_steps,
                    peak_lr=peak_lr,
                    warmup_steps=warmup_steps,
                    schedule=spec.lr_schedule,
                )
                set_optimizer_lr(optimizer, cur_lr, peak_lr=peak_lr)

                with _precision_context(dev, spec.precision) as ac_ctx:
                    for _ga in range(int(spec.grad_accum_steps)):
                        span = micro_bs * ctx.world_size
                        if cursor + span > n_train:
                            perm = ep_rng.permutation(n_train)
                            cursor = 0
                        sl_all = perm[cursor : cursor + span]
                        cursor += span
                        rank_idx = sl_all[ctx.rank :: ctx.world_size]
                        b = bundle.train.collate_indices(rank_idx, device=dev, pad_to_multiple=8)
                        tokens = b["aa_tokens"]
                        lengths = b["lengths"]
                        bsz, max_len = tokens.shape
                        prep = prepare_sequence_objective_batch(spec.objective, tokens, lengths, generator=gen)
                        valid = prep.attention_mask
                        c_keep = torch.rand((bsz,), device=dev, generator=gen) >= float(spec.cond_drop_prob)

                        z1_in = b.get("z1_tokens")
                        z1_loss_m = valid
                        if model.use_z1_in and model.use_z1_out and z1_in is not None:
                            m3d = (torch.rand((bsz, max_len), device=dev, generator=gen) < 0.50) & valid
                            z1_in = torch.where(m3d, TRACK_MASK_ID, z1_in)
                            z1_loss_m = ((~c_keep).unsqueeze(1) | m3d) & valid

                        m_pres = c_keep & b["msa_present"] if "msa_present" in b else c_keep
                        e_pres = c_keep & b["env_present"] if "env_present" in b else c_keep

                        with ac_ctx:
                            fwd = model(
                                prep.input_ids,
                                valid,
                                z1_in=z1_in,
                                z1_present=c_keep,
                                x_cont_in=b.get("x_cont"),
                                coords_ncaco=b.get("coords_ncaco"),
                                coord_mask=b.get("coord_mask"),
                                x_present=c_keep,
                                msa_feats_in=b.get("msa_feats"),
                                msa_present=m_pres,
                                env_tags_in=b.get("env_tags"),
                                env_present=e_pres,
                                chain_s_tokens=tokens,
                                right_padded=True,
                            )
                        loss = compute_objective_loss(fwd.aa_logits, prep)
                        if fwd.z1_logits is not None and "z1_tokens" in b and float(spec.lambda_aux_3d) > 0:
                            zt = torch.where(z1_loss_m, b["z1_tokens"].clamp(0, 19), torch.zeros_like(tokens))
                            ce3d = F.cross_entropy(fwd.z1_logits.float().transpose(1, 2), zt, reduction="none")
                            loss = loss + float(spec.lambda_aux_3d) * (
                                torch.where(z1_loss_m, ce3d, torch.zeros_like(ce3d)).sum() / z1_loss_m.sum().float().clamp(min=1.0)
                            )
                        if fwd.msa_logits is not None and "msa_feats" in b and float(spec.lambda_aux_msa) > 0:
                            p_t = b["msa_feats"][:, :, :20].float().clamp(min=1e-6)
                            p_t = p_t / p_t.sum(dim=-1, keepdim=True)
                            lq = F.log_softmax(fwd.msa_logits.float(), dim=-1)
                            ce_m = -(p_t * lq).sum(dim=-1)
                            loss = loss + float(spec.lambda_aux_msa) * (
                                torch.where(valid, ce_m, torch.zeros_like(ce_m)).sum() / valid.sum().float().clamp(min=1.0)
                            )
                        if fwd.env_logits is not None and "env_tags" in b and float(spec.lambda_aux_env) > 0:
                            et = b["env_tags"].clamp(0, ENV_VOCAB_PER_SLOT - 1)
                            ce_e = F.cross_entropy(fwd.env_logits.float().transpose(1, 2), et)
                            loss = loss + float(spec.lambda_aux_env) * ce_e
                        if model.flow_out_head is not None and fwd.flow_targets is not None and fwd.hidden_last is not None and float(spec.lambda_flow_3d) > 0:
                            l_fl = model.flow_out_head.compute_flow_matching_loss(
                                fwd.hidden_last, fwd.flow_targets, valid, generator=gen
                            )
                            loss = loss + float(spec.lambda_flow_3d) * l_fl

                        (loss / float(spec.grad_accum_steps)).backward()

                if ctx.is_distributed:
                    _sync_ddp_grads(model, ctx.world_size)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if ctx.rank == 0 and lease_manager is not None and active_lease is not None:
                    now_hb = time.perf_counter()
                    if now_hb - last_heartbeat_t >= 60.0:
                        lease_manager.heartbeat(active_lease)
                        last_heartbeat_t = now_hb

                if preempted:
                    break

            if preempted:
                if ctx.rank == 0:
                    atomic_torch_save(
                        latest_ckpt,
                        {
                            "schema": S2_PANMODAL_CKPT_SCHEMA,
                            "run_id": spec.run_id,
                            "epoch_done": epoch - 1,
                            "global_step": global_step,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "trajectory": trajectory,
                        },
                    )
                return {"status": "preempted", "epoch_done": epoch - 1, "exit_code": PREEMPT_EXIT_CODE}

            if epoch in eval_set or epoch == int(spec.max_epochs):
                was_tr_s2 = model.training
                model.eval()
                try:
                    has_in = spec.panmodal_input != "none"

                    def _p_fn(inp: torch.Tensor, val: torch.Tensor, b_d: dict[str, torch.Tensor]) -> torch.Tensor:
                        ca = b_d["condition_active"]
                        mp = ca & b_d["msa_present"] if "msa_present" in b_d else ca
                        ep = ca & b_d["env_present"] if "env_present" in b_d else ca
                        return model(
                            inp,
                            val,
                            z1_in=b_d.get("z1_tokens"),
                            z1_present=ca,
                            x_cont_in=b_d.get("x_cont"),
                            coords_ncaco=b_d.get("coords_ncaco"),
                            coord_mask=b_d.get("coord_mask"),
                            x_present=ca,
                            msa_feats_in=b_d.get("msa_feats"),
                            msa_present=mp,
                            env_tags_in=b_d.get("env_tags"),
                            env_present=ep,
                            right_padded=True,
                        ).aa_logits

                    ev_bs = max(16, micro_bs)
                    tr_e = evaluate_aa20_split_generic(
                        _p_fn,
                        bundle.eval_train,
                        objective=spec.objective,
                        condition_mode="null",
                        batch_size=ev_bs,
                        precision=spec.precision,
                        n_draws=eval_draws,
                        device=dev,
                        rank=ctx.rank,
                        world_size=ctx.world_size,
                    )
                    hom_null = evaluate_aa20_split_generic(
                        _p_fn,
                        bundle.eval_unseen_homolog,
                        objective=spec.objective,
                        condition_mode="null",
                        batch_size=ev_bs,
                        precision=spec.precision,
                        n_draws=eval_draws,
                        device=dev,
                        rank=ctx.rank,
                        world_size=ctx.world_size,
                    )
                    unf_null = evaluate_aa20_split_generic(
                        _p_fn,
                        bundle.eval_unseen_fold,
                        objective=spec.objective,
                        condition_mode="null",
                        batch_size=ev_bs,
                        precision=spec.precision,
                        n_draws=eval_draws,
                        device=dev,
                        rank=ctx.rank,
                        world_size=ctx.world_size,
                    )
                    tt_null = compute_three_tier_summary(tr_e, hom_null, unf_null)

                    ms_rec: dict[str, Any] = {"epoch": int(epoch), "three_tier": tt_null}
                    if has_in:
                        unf_true = evaluate_aa20_split_generic(
                            _p_fn,
                            bundle.eval_unseen_fold,
                            objective=spec.objective,
                            condition_mode="true",
                            batch_size=ev_bs,
                            precision=spec.precision,
                            n_draws=eval_draws,
                            device=dev,
                            rank=ctx.rank,
                            world_size=ctx.world_size,
                        )
                        unf_shuf = evaluate_aa20_split_generic(
                            _p_fn,
                            bundle.eval_unseen_fold,
                            objective=spec.objective,
                            condition_mode="shuf",
                            batch_size=ev_bs,
                            precision=spec.precision,
                            n_draws=eval_draws,
                            device=dev,
                            rank=ctx.rank,
                            world_size=ctx.world_size,
                        )
                        hom_true = evaluate_aa20_split_generic(
                            _p_fn,
                            bundle.eval_unseen_homolog,
                            objective=spec.objective,
                            condition_mode="true",
                            batch_size=ev_bs,
                            precision=spec.precision,
                            n_draws=eval_draws,
                            device=dev,
                            rank=ctx.rank,
                            world_size=ctx.world_size,
                        )
                        ms_rec["b_ext_unseen_fold"] = {
                            "H_null": unf_null["cross_entropy_bits_per_res"],
                            "H_null_cal": unf_null.get("H_cal", unf_null["cross_entropy_bits_per_res"]),
                            "Delta_cal_null": unf_null.get("Delta_cal", 0.0),
                            "H_cond": unf_true["cross_entropy_bits_per_res"],
                            "H_cond_cal": unf_true.get("H_cal", unf_true["cross_entropy_bits_per_res"]),
                            "Delta_cal_cond": unf_true.get("Delta_cal", 0.0),
                            "H_shuf": unf_shuf["cross_entropy_bits_per_res"],
                            "b_ext_vs_null": unf_null["cross_entropy_bits_per_res"] - unf_true["cross_entropy_bits_per_res"],
                            "b_ext_vs_null_cal": unf_null.get("H_cal", unf_null["cross_entropy_bits_per_res"]) - unf_true.get("H_cal", unf_true["cross_entropy_bits_per_res"]),
                            "b_ext_vs_shuf": unf_shuf["cross_entropy_bits_per_res"] - unf_true["cross_entropy_bits_per_res"],
                        }
                        ms_rec["b_ext_unseen_homolog"] = {
                            "H_null": hom_null["cross_entropy_bits_per_res"],
                            "H_cond": hom_true["cross_entropy_bits_per_res"],
                            "b_ext_vs_null": hom_null["cross_entropy_bits_per_res"] - hom_true["cross_entropy_bits_per_res"],
                        }
                    if spec.panmodal_output != "s":
                        ms_rec["output_chain_rule"] = evaluate_star_output_chain_rule(
                            model,
                            bundle.eval_unseen_fold,
                            base_s_eval=unf_null,
                            batch_size=ev_bs,
                            precision=spec.precision,
                            device=dev,
                            rank=ctx.rank,
                            world_size=ctx.world_size,
                        )
                    if ctx.rank == 0:
                        trajectory.append(ms_rec)
                finally:
                    if was_tr_s2:
                        model.train()
                if ctx.is_distributed:
                    dist.barrier()

            now_t = time.perf_counter()
            if ctx.rank == 0 and (now_t - last_ckpt_t >= float(spec.checkpoint_interval_sec)):
                atomic_torch_save(
                    latest_ckpt,
                    {
                        "schema": S2_PANMODAL_CKPT_SCHEMA,
                        "run_id": spec.run_id,
                        "epoch_done": epoch,
                        "global_step": global_step,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "trajectory": trajectory,
                    },
                )
                last_ckpt_t = now_t

        lease_ok = True
        if ctx.rank == 0 and lease_manager is not None and active_lease is not None:
            lease_ok = lease_manager.verify_ownership(active_lease)
        if ctx.is_distributed:
            ok_flag = torch.tensor([1 if lease_ok else 0], dtype=torch.int64, device=dev)
            dist.broadcast(ok_flag, src=0)
            lease_ok = bool(ok_flag.item() > 0)
        if not lease_ok:
            if ctx.rank == 0:
                logger.warning(
                    "Fencing gate aborted publish for %s: lease ownership lost (%s).",
                    spec.run_id,
                    active_lease.path if active_lease is not None else "unknown",
                )
            return {
                "schema": S2_PANMODAL_RECEIPT_SCHEMA,
                "run_id": spec.run_id,
                "status": "aborted_lost_lease",
            }

        if ctx.rank != 0:
            return {"schema": S2_PANMODAL_RECEIPT_SCHEMA, "status": "complete", "run_id": spec.run_id}

        pb = model.parameter_breakdown()
        if spec.save_final_checkpoint:
            atomic_torch_save(
                ckpts_dir / f"{spec.run_id}_final.pt",
                {
                    "schema": S2_PANMODAL_CKPT_SCHEMA,
                    "run_id": spec.run_id,
                    "run_spec": spec.to_dict(),
                    "parameter_breakdown": pb,
                    "epoch_done": int(spec.max_epochs),
                    "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                },
            )
            latest_ckpt.unlink(missing_ok=True)

        dynamics = fit_write_dynamics_trajectory(
            trajectory,
            n_params_core=pb["n_params_core"],
            n_params_total=pb["n_params_total"],
            n_train_tokens=bundle.train.total_tokens,
        )
        receipt = {
            "schema": S2_PANMODAL_RECEIPT_SCHEMA,
            "status": "complete",
            "run_id": spec.run_id,
            "experiment_group": spec.experiment_group,
            "run_spec": spec.to_dict(),
            "parameter_breakdown": pb,
            "corpus_stats": {
                "n_train_sequences": bundle.train.n_sequences,
                "n_train_tokens": bundle.train.total_tokens,
            },
            "write_dynamics": dynamics,
            "final_eval": trajectory[-1] if trajectory else {},
            "trajectory": trajectory,
            "wall_sec": round(time.perf_counter() - t_start, 3),
        }
        atomic_write_json_with_sha256(runs_dir / f"{spec.run_id}.json", receipt)
        return receipt
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


__all__ = [
    "S1_CKPT_SCHEMA",
    "S1_RECEIPT_SCHEMA",
    "S2_PANMODAL_CKPT_SCHEMA",
    "S2_PANMODAL_RECEIPT_SCHEMA",
    "execute_s1_multimodal_run",
    "execute_s2_panmodal_run",
    "is_design_run_completed",
    "prepare_sequence_objective_batch",
]
