"""Hybrid Muon/AdamW DDP trainer, Wide-Window Two-Stage schedule, and dual-pool + natural executor."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from ..core.io import write_json_with_sha256
from ..memory_capacity.optimizers import (
    DEFAULT_MUON_MOMENTUM,
    DEFAULT_MUON_NS_STEPS,
    MuonWithAdamW,
    set_optimizer_lr,
)
from ..multimodal.data import discretize_local_3di_fallback, encode_3di_sequence
from ..provenance import (
    collect_runtime_provenance,
    extract_recorded_config_sha256,
    verify_run_id_config_integrity,
)
from ..supply_demand.corpus import NaturalBundle, sha256_file
from ..supply_demand.training import (
    ActiveLease,
    DistributedContext,
    SharedLeaseManager,
    compute_lr,
    compute_peak_lr,
    compute_warmup_steps,
    setup_distributed,
)
from ..synthetic_pool.dataset import PureRandomPoolStore, SyntheticPoolStore
from ..synthetic_pool.evaluation import SyntheticEvalSuite
from .evaluation import (
    FamilyHomologBank,
    _collate_packed_slice,
    evaluate_natural_panmodal_milestone,
    evaluate_pure_random_track,
    evaluate_synthetic_arena_milestone,
    extract_e_gen_and_window,
    fit_hill_saturation_curve,
    unwrap_arena_model,
)
from .models import (
    PanModalArenaModel,
    SE3FlashFlowHead,
    count_arena_parameters,
    extract_doc_spans_from_doc_ids,
)
from .spec import (
    ARENA_CHECKPOINT_SCHEMA,
    ARENA_RUN_RECEIPT_SCHEMA,
    ArenaRunSpec,
    LN2,
    MASK_AA_ID,
    MASK_Z_ID,
    ONLINE_DELTA_CAL_GUARDRAIL,
    PAD_Z_ID,
    Z_VOCAB_SIZE,
    assert_no_forbidden_infra_strings,
    resolve_flash_looped_partition,
    resolve_looped_partition,
)

_BLOCK_RE = re.compile(r"(?:^|\.)blocks\.(\d+)\.")


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_arena_run_completed(
    runs_dir: Path,
    run_id: str,
    *,
    expected_config_sha256: str | None = None,
) -> bool:
    """Return True iff `<runs_dir>/<run_id>.json` exists, matches `.sha256`, and has `status == 'complete'`.

    When `expected_config_sha256` is supplied and the existing receipt records a different
    `config_sha256`, immediately raises `RuntimeError` to prevent mixing hyperparameter configs.
    """
    json_path = Path(runs_dir) / f"{run_id}.json"
    sha_path = json_path.with_name(f"{json_path.name}.sha256")
    if not (json_path.is_file() and sha_path.is_file()):
        return False
    parts = sha_path.read_text(encoding="utf-8").strip().split()
    if not parts or parts[0] != sha256_file(json_path):
        return False
    try:
        doc = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(doc, dict):
        return False
    if expected_config_sha256 is not None:
        rec_sha = extract_recorded_config_sha256(doc)
        if rec_sha is not None and rec_sha != expected_config_sha256:
            raise RuntimeError(
                f"run_id collision detected for {run_id!r}: existing receipt {json_path} records "
                f"config_sha256={rec_sha} != current config_sha256={expected_config_sha256}."
            )
    return (
        doc.get("schema") == ARENA_RUN_RECEIPT_SCHEMA
        and doc.get("status") == "complete"
    )


def _is_muon_eligible_arena_param(name: str, param: nn.Parameter) -> bool:
    """Select 2D dense trunk weights for Newton-Schulz 5 Muon; route embeddings/norms/gates/routers/Engram/heads to AdamW."""
    if param.ndim != 2:
        return False
    lname = name.lower()
    excluded = (
        "tok_emb",
        "compound_emb",
        "z1_emb",
        "null_3d_emb",
        "hom_role_emb",
        "prosst_pair_bias",
        "engram_embed",
        "compact_engram",
        "lookup",
        "attnres_queries",
        "attnres_gates",
        "loop_step_emb",
        "loop_gates",
        "loop_pass_scale",
        "router",
        "experts.",
        "w_gate",  # keep SwiGLU w_gate in Muon, exclude homolog injector sigmoid w_gate below!
        "lm_head",
        "compound_head",
        "z1_head",
        "flow_head",
        "aux_head",
        "final_burial_head",
        "se3_reader",
        "homolog_injector",
    )
    for tok in excluded:
        if tok == "w_gate":
            continue
        if tok in lname:
            return False
    return True


def build_arena_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "muon",
    peak_lr: float,
    muon_lr: float = 0.02,
    weight_decay: float = 0.01,
    engram_weight_decay: float | None = None,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, dict[str, Any]]:
    """Build hybrid Muon (Newton-Schulz 5 on 2D dense trunk) + AdamW optimizer."""
    raw = unwrap_arena_model(model)
    spec = raw.spec
    opt_key = str(optimizer_name).strip().lower()
    if engram_weight_decay is None or float(engram_weight_decay) < 0.0:
        eff_engram_wd = (
            0.01
            if ((spec.is_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate) and spec.uses_engram)
            else 0.0
        )
    else:
        eff_engram_wd = float(engram_weight_decay)

    width_scale = min(1.0, math.sqrt(512.0 / float(max(1, spec.d_model))))
    eff_muon_lr = float(muon_lr) * width_scale
    if spec.uses_flash_looped_core and spec.k_loop > 1:
        stem_l, core_l, _ = resolve_flash_looped_partition(spec.n_layers)
        core_range = (stem_l, stem_l + core_l)
        eff_muon_core_lr = eff_muon_lr / math.sqrt(float(spec.k_loop))
    elif spec.uses_looped and spec.k_loop > 1:
        stem_l, core_l, _ = resolve_looped_partition(spec.n_layers)
        core_range = (stem_l, stem_l + core_l)
        eff_muon_core_lr = eff_muon_lr / math.sqrt(float(spec.k_loop))
    else:
        core_range = (0, 0)
        eff_muon_core_lr = eff_muon_lr

    muon_stem: list[nn.Parameter] = []
    muon_core: list[nn.Parameter] = []
    engram_tables: list[nn.Parameter] = []
    adamw_decay: list[nn.Parameter] = []
    adamw_no_decay: list[nn.Parameter] = []

    no_decay_tokens = (
        "norm",
        "bias",
        "attnres_queries",
        "attnres_gates",
        "loop_step_emb",
        "loop_gates",
        "loop_pass_scale",
        "lambda_",
        "pair_scale",
        "router",
        "gate",
        "ada_mod",
        "final_ada",
        "null_3d_emb",
        "hom_role_emb",
    )

    for name, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        is_ff_gate_weight = lname.endswith(("w_gate.weight", "w_ctx_gate.weight")) and (
            "homolog_injector" not in lname
        )
        if "engram_embed" in lname:
            engram_tables.append(p)
        elif opt_key == "muon" and _is_muon_eligible_arena_param(name, p):
            m = _BLOCK_RE.search(name)
            if m is not None and core_range[0] <= int(m.group(1)) < core_range[1]:
                muon_core.append(p)
            else:
                muon_stem.append(p)
        elif p.ndim >= 2 and (is_ff_gate_weight or not any(tok in lname for tok in no_decay_tokens)):
            adamw_decay.append(p)
        else:
            adamw_no_decay.append(p)

    eff_engram_lr = float(peak_lr) * (2.5 if spec.is_round2_isd_candidate else 1.0)
    summary = {
        "optimizer": opt_key,
        "peak_adamw_lr": float(peak_lr),
        "eff_engram_lr": round(eff_engram_lr, 7),
        "eff_engram_weight_decay": round(eff_engram_wd, 6),
        "eff_muon_lr": round(eff_muon_lr, 7),
        "eff_muon_core_lr": round(eff_muon_core_lr, 7),
        "n_params_muon": int(sum(p.numel() for p in muon_stem) + sum(p.numel() for p in muon_core)),
        "n_params_engram_adamw": int(sum(p.numel() for p in engram_tables)),
        "n_params_adamw_decay": int(sum(p.numel() for p in adamw_decay)),
        "n_params_adamw_no_decay": int(sum(p.numel() for p in adamw_no_decay)),
    }

    if opt_key == "adamw":
        groups: list[dict[str, Any]] = []
        all_decay = muon_stem + muon_core + adamw_decay
        if all_decay:
            groups.append({"params": all_decay, "weight_decay": float(weight_decay), "peak_lr": float(peak_lr)})
        if engram_tables:
            groups.append(
                {
                    "params": engram_tables,
                    "weight_decay": eff_engram_wd,
                    "lr": eff_engram_lr,
                    "peak_lr": eff_engram_lr,
                }
            )
        if adamw_no_decay:
            groups.append({"params": adamw_no_decay, "weight_decay": 0.0, "peak_lr": float(peak_lr)})
        return (
            torch.optim.AdamW(
                groups,
                lr=float(peak_lr),
                betas=(0.9, 0.95),
                eps=1e-8,
                fused=(device.type == "cuda"),
            ),
            summary,
        )

    groups = []
    if muon_stem:
        groups.append(
            {
                "params": muon_stem,
                "use_muon": True,
                "lr": eff_muon_lr,
                "peak_lr": eff_muon_lr,
                "momentum": DEFAULT_MUON_MOMENTUM,
                "nesterov": True,
                "ns_steps": DEFAULT_MUON_NS_STEPS,
                "weight_decay": float(weight_decay),
            }
        )
    if muon_core:
        groups.append(
            {
                "params": muon_core,
                "use_muon": True,
                "lr": eff_muon_core_lr,
                "peak_lr": eff_muon_core_lr,
                "momentum": DEFAULT_MUON_MOMENTUM,
                "nesterov": True,
                "ns_steps": DEFAULT_MUON_NS_STEPS,
                "weight_decay": float(weight_decay),
            }
        )
    if engram_tables:
        groups.append(
            {
                "params": engram_tables,
                "use_muon": False,
                "lr": eff_engram_lr,
                "peak_lr": eff_engram_lr,
                "weight_decay": eff_engram_wd,
            }
        )
    if adamw_decay:
        groups.append(
            {
                "params": adamw_decay,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": float(weight_decay),
            }
        )
    if adamw_no_decay:
        groups.append(
            {
                "params": adamw_no_decay,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": 0.0,
            }
        )
    opt = MuonWithAdamW(
        groups,
        lr=float(peak_lr),
        muon_lr=eff_muon_lr,
        weight_decay=float(weight_decay),
    )
    return opt, summary


def resolve_step_objective_phase(
    step_1based: int,
    total_steps: int,
    *,
    objective: str,
    two_stage_mlm_fraction: float = 0.80,
) -> str:
    """Return active masking phase (`'mlm_15'`, `'mdm'`, or `'hybrid_mdm'`) for `step_1based`."""
    if objective == "mlm_15":
        return "mlm_15"
    if objective == "mdm":
        return "mdm"
    # Hybrid Wide-Window Two-Stage Schedule: first 80% in MLM-15%, final 20% in 50/50 Hybrid MLM-15% + Stratified MDM
    boundary = int(round(float(two_stage_mlm_fraction) * float(max(1, total_steps))))
    if int(step_1based) <= boundary:
        return "mlm_15"
    return "hybrid_mdm"


def sample_masked_sequence_batch(
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    phase: str,
    generator: torch.Generator | None = None,
    doc_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(masked_input_ids, seq_loss_mask, per_unit_mask_rates)` for `'mlm_15'`, `'hybrid_mdm'`, or `'mdm'`.

    When `doc_ids` (`LongTensor[B_pack, L_pack]`, `0..N_docs-1` for real tokens and `-1` for tail pad)
    is supplied, per-sequence mask rates and the at-least-1-masked-token guarantee apply strictly
    per packed document `0..N_docs-1` rather than per packed row.
    """
    bsz, seq_len = targets.shape
    dev = targets.device

    if doc_ids is not None:
        d_ids = doc_ids.to(device=dev, dtype=torch.long)
        v_mask = valid_mask.to(dtype=torch.bool) & (d_ids >= 0)
        max_doc = int(d_ids.max().item()) if d_ids.numel() > 0 else -1
        n_docs = max(0, max_doc + 1)
        if n_docs == 0:
            return (
                targets.clone(),
                torch.zeros_like(v_mask),
                torch.zeros((0,), dtype=torch.float32, device=dev),
            )

        if phase == "mlm_15":
            doc_rates = torch.full((n_docs,), 0.15, dtype=torch.float32, device=dev)
        elif phase == "hybrid_mdm":
            if n_docs <= 1:
                coin = torch.rand((1,), device=dev, generator=generator) < 0.5
                r_mdm = 0.05 + 0.90 * torch.rand((1,), device=dev, generator=generator)
                doc_rates = torch.where(coin, torch.full_like(r_mdm, 0.15), r_mdm)
            else:
                n_mlm = n_docs // 2
                n_mdm = n_docs - n_mlm
                strata = (
                    torch.arange(n_mdm, dtype=torch.float32, device=dev)
                    + torch.rand((n_mdm,), device=dev, generator=generator)
                ) / float(max(1, n_mdm))
                mdm_rates = 0.05 + 0.90 * strata
                mlm_rates = torch.full((n_mlm,), 0.15, dtype=torch.float32, device=dev)
                combined = torch.cat([mlm_rates, mdm_rates], dim=0)
                perm = torch.randperm(n_docs, device=dev, generator=generator)
                doc_rates = combined[perm]
        else:
            strata = (
                torch.arange(n_docs, dtype=torch.float32, device=dev)
                + torch.rand((n_docs,), device=dev, generator=generator)
            ) / float(max(1, n_docs))
            perm = torch.randperm(n_docs, device=dev, generator=generator)
            doc_rates = 0.05 + 0.90 * strata[perm]

        tok_rates = doc_rates[d_ids.clamp(min=0)]
        u_draw = torch.rand((bsz, seq_len), dtype=torch.float32, device=dev, generator=generator)
        loss_mask = ((u_draw < tok_rates) & v_mask).contiguous()

        valid_flat = v_mask.reshape(-1)
        if bool(valid_flat.any().item()):
            doc_flat = d_ids.reshape(-1)[valid_flat]
            doc_valid_counts = torch.bincount(doc_flat, minlength=n_docs)
            masked_doc_flat = d_ids.reshape(-1)[loss_mask.reshape(-1)]
            doc_mask_counts = torch.bincount(masked_doc_flat, minlength=n_docs)
            empty_docs = (doc_valid_counts > 0) & (doc_mask_counts == 0)
            if bool(empty_docs.any().item()):
                total_flat = bsz * seq_len
                flat_indices = torch.arange(total_flat, dtype=torch.long, device=dev)[valid_flat]
                first_idx = torch.full((n_docs,), total_flat, dtype=torch.long, device=dev)
                first_idx.scatter_reduce_(0, doc_flat, flat_indices, reduce="amin", include_self=True)
                loss_mask.view(-1)[first_idx[empty_docs]] = True

        inp = torch.where(loss_mask, torch.full_like(targets, MASK_AA_ID), targets)
        return inp, loss_mask, doc_rates

    v_mask = valid_mask.to(dtype=torch.bool)

    if phase == "mlm_15":
        rates = torch.full((bsz, 1), 0.15, dtype=torch.float32, device=dev)
    elif phase == "hybrid_mdm":
        # Hybrid Wide-Window Annealing: 50% of batch rows use MLM-15%, 50% use stratified MDM U[0.05, 0.95]
        if bsz <= 1:
            coin = torch.rand((1,), device=dev, generator=generator) < 0.5
            r_mdm = 0.05 + 0.90 * torch.rand((1,), device=dev, generator=generator)
            rates = torch.where(coin, torch.full_like(r_mdm, 0.15), r_mdm).unsqueeze(1)
        else:
            n_mlm = bsz // 2
            n_mdm = bsz - n_mlm
            strata = (
                torch.arange(n_mdm, dtype=torch.float32, device=dev)
                + torch.rand((n_mdm,), device=dev, generator=generator)
            ) / float(max(1, n_mdm))
            mdm_rates = 0.05 + 0.90 * strata
            mlm_rates = torch.full((n_mlm,), 0.15, dtype=torch.float32, device=dev)
            combined = torch.cat([mlm_rates, mdm_rates], dim=0)
            perm = torch.randperm(bsz, device=dev, generator=generator)
            rates = combined[perm].unsqueeze(1)
    else:
        # Stratified low-variance U[0.05, 0.95] sampling across batch rows
        strata = (
            torch.arange(bsz, dtype=torch.float32, device=dev)
            + torch.rand((bsz,), device=dev, generator=generator)
        ) / float(max(1, bsz))
        perm = torch.randperm(bsz, device=dev, generator=generator)
        rates = (0.05 + 0.90 * strata[perm]).unsqueeze(1)

    u_draw = torch.rand((bsz, seq_len), dtype=torch.float32, device=dev, generator=generator)
    loss_mask = (u_draw < rates) & v_mask

    # Ensure every valid sequence masks at least 1 position so zero-mask rows never waste compute
    row_has_valid = v_mask.any(dim=1)
    row_empty = (~loss_mask.any(dim=1)) & row_has_valid
    if bool(row_empty.any().item()):
        first_valid = v_mask.to(torch.int64).argmax(dim=1)
        ar = torch.arange(bsz, device=dev)
        loss_mask[ar[row_empty], first_valid[row_empty]] = True

    inp = torch.where(loss_mask, torch.full_like(targets, MASK_AA_ID), targets)
    return inp, loss_mask, rates.squeeze(1)


def _extract_packed_3d_document_tensors(
    doc_spans: Sequence[tuple[int, int, int]],
    *,
    h_final: torch.Tensor,
    h_mid: torch.Tensor | None,
    ca_coords: torch.Tensor,
    has_gt_3d: torch.Tensor,
    active_3d_input: torch.Tensor,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Unpack only the documents `d` where `has_gt_3d[b, s0:s1].any()` into compact `[N_3d_docs, L_3d_max, ...]` tensors."""
    spans_3d: list[tuple[int, int, int]] = []
    l_3d_max = 0
    for b_r, s0, s1 in doc_spans:
        ln = int(s1 - s0)
        if ln > 0 and bool(has_gt_3d[int(b_r), int(s0) : int(s1)].any().item()):
            spans_3d.append((int(b_r), int(s0), int(s1)))
            if ln > l_3d_max:
                l_3d_max = ln
    if not spans_3d or l_3d_max <= 0:
        return None, None, None, None, None

    dev = h_final.device
    h_fin_rows: list[torch.Tensor] = []
    h_mid_rows: list[torch.Tensor] = []
    ca_rows: list[torch.Tensor] = []
    gt_rows: list[torch.Tensor] = []
    act_rows: list[torch.Tensor] = []

    for b_r, s0, s1 in spans_3d:
        ln = s1 - s0
        pad_r = l_3d_max - ln
        hf_s = h_final[b_r, s0:s1, :]
        ca_s = ca_coords[b_r, s0:s1, :]
        gt_s = has_gt_3d[b_r, s0:s1]
        ac_s = active_3d_input[b_r, s0:s1]
        if pad_r > 0:
            hf_s = F.pad(hf_s, (0, 0, 0, pad_r), value=0.0)
            ca_pad = torch.full((pad_r, 3), float("nan"), dtype=ca_s.dtype, device=dev)
            ca_s = torch.cat([ca_s, ca_pad], dim=0)
            gt_s = F.pad(gt_s, (0, pad_r), value=False)
            ac_s = F.pad(ac_s, (0, pad_r), value=False)
        h_fin_rows.append(hf_s)
        ca_rows.append(ca_s)
        gt_rows.append(gt_s)
        act_rows.append(ac_s)
        if h_mid is not None:
            hm_s = h_mid[b_r, s0:s1, :]
            if pad_r > 0:
                hm_s = F.pad(hm_s, (0, 0, 0, pad_r), value=0.0)
            h_mid_rows.append(hm_s)

    h_fin_sub = torch.stack(h_fin_rows, dim=0)
    h_mid_sub = torch.stack(h_mid_rows, dim=0) if h_mid is not None else None
    ca_sub = torch.stack(ca_rows, dim=0)
    gt_sub = torch.stack(gt_rows, dim=0)
    act_sub = torch.stack(act_rows, dim=0)
    return h_mid_sub, h_fin_sub, ca_sub, gt_sub, act_sub


def compute_arena_training_loss(
    model: nn.Module,
    *,
    targets_aa: torch.Tensor,
    valid_mask: torch.Tensor,
    phase: str,
    coords_xyz: torch.Tensor | None = None,
    coords_ncaco: torch.Tensor | None = None,
    local_geom: torch.Tensor | None = None,
    z1_targets: torch.Tensor | None = None,
    homolog_ids: torch.Tensor | None = None,
    homolog_valid: torch.Tensor | None = None,
    homolog_pre_sampled: bool = False,
    doc_ids: torch.Tensor | None = None,
    pos_ids: torch.Tensor | None = None,
    doc_spans: Sequence[tuple[int, int, int]] | None = None,
    lr_scale: float = 1.0,
    in_cooldown: bool | None = None,
    precision: str = "bf16",
    is_distributed: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run forward pass and compute architecture-exact training loss across all Pan-Modal Arena families."""
    raw = unwrap_arena_model(model)
    spec = raw.spec
    dev = targets_aa.device
    eff_doc_ids = doc_ids.to(device=dev, dtype=torch.long) if doc_ids is not None else None
    if eff_doc_ids is not None:
        v_mask = valid_mask.to(dtype=torch.bool) & (eff_doc_ids >= 0)
        eff_doc_spans: list[tuple[int, int, int]] | None = (
            [(int(b_r), int(s0), int(s1)) for (b_r, s0, s1) in doc_spans]
            if doc_spans is not None
            else extract_doc_spans_from_doc_ids(eff_doc_ids)
        )
    else:
        v_mask = valid_mask.to(dtype=torch.bool)
        eff_doc_spans = (
            [(int(b_r), int(s0), int(s1)) for (b_r, s0, s1) in doc_spans]
            if doc_spans is not None
            else None
        )

    eff_lr_scale = max(0.0, min(1.0, float(lr_scale)))
    eff_in_cooldown = (
        (eff_lr_scale < 0.999)
        if in_cooldown is None
        else (bool(in_cooldown) and (eff_lr_scale < 0.999))
    )
    if spec.is_cd_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate:
        aux_scale = (eff_lr_scale * eff_lr_scale) if eff_in_cooldown else 1.0
        flow_trunk_alpha = 0.05 * aux_scale
    else:
        aux_scale = 1.0
        flow_trunk_alpha = 0.05

    inp_aa, seq_loss_mask, mask_rates = sample_masked_sequence_batch(
        targets_aa,
        v_mask,
        phase=phase,
        doc_ids=eff_doc_ids,
    )

    # For DPLM-2 / ESM-3: prepare dual-track Z_1 input with 40% chain drop + masked Z_1 target supervision
    z1_input_arg: torch.Tensor | None = z1_targets
    z1_loss_mask: torch.Tensor | None = None
    z1_explicit_sm: torch.Tensor | None = None

    if spec.arch_family == "sota_dplm2_esm3":
        bsz, seq_len = targets_aa.shape
        if z1_targets is not None:
            valid_z = v_mask & (z1_targets >= 0) & (z1_targets < Z_VOCAB_SIZE)
            if eff_doc_ids is not None:
                n_docs_z = max(1, int(mask_rates.numel()))
                doc_drop = torch.rand((n_docs_z,), device=dev) < spec.p_chain_struct_drop
                safe_doc = eff_doc_ids.clamp(min=0)
                drop_chain = doc_drop[safe_doc]
                tok_rates = (
                    mask_rates[safe_doc]
                    if int(mask_rates.numel()) > 0
                    else torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)
                )
                u_z = torch.rand((bsz, seq_len), device=dev) < tok_rates
            else:
                drop_chain = torch.rand((bsz, 1), device=dev) < spec.p_chain_struct_drop
                u_z = torch.rand((bsz, seq_len), device=dev) < mask_rates.unsqueeze(1)
            mask_z_pos = valid_z & (drop_chain | u_z)
            z_in = torch.where(mask_z_pos, torch.full_like(z1_targets, MASK_Z_ID), z1_targets)
            z_in = torch.where(valid_z | mask_z_pos, z_in, torch.full_like(z_in, MASK_Z_ID))
            z_in = torch.where(v_mask, z_in, torch.full_like(z_in, PAD_Z_ID))
            z1_input_arg = z_in
            z1_loss_mask = mask_z_pos
            z1_explicit_sm = ~mask_z_pos
        else:
            z1_input_arg = None
            z1_explicit_sm = None
    else:
        z1_explicit_sm = None

    ac_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (precision == "bf16" and dev.type == "cuda")
        else contextlib.nullcontext()
    )

    ca_for_targets = (
        coords_ncaco[:, :, 1, :]
        if (coords_ncaco is not None and coords_ncaco.shape[2] >= 2)
        else coords_xyz
    )

    flash_flow_loss: torch.Tensor | None = None
    flash_flow_val: float = 0.0
    aux_h_mid: torch.Tensor | None = None
    aux_h_final: torch.Tensor | None = None
    aux_ca: torch.Tensor | None = None
    aux_has_gt_3d: torch.Tensor | None = None
    aux_act_3d: torch.Tensor | None = None

    fwd_extra_kwargs: dict[str, Any] = {}
    if eff_doc_ids is not None or pos_ids is not None or eff_doc_spans is not None:
        fwd_extra_kwargs = {
            "doc_ids": eff_doc_ids,
            "pos_ids": pos_ids,
            "doc_spans": eff_doc_spans,
        }

    with ac_ctx:
        out = model(
            inp_aa,
            v_mask,
            coords_xyz=coords_xyz,
            coords_ncaco=coords_ncaco,
            local_geom=local_geom,
            z1_ids=z1_input_arg,
            struct_mask=z1_explicit_sm,
            homolog_ids=homolog_ids,
            homolog_valid=homolog_valid,
            homolog_pre_sampled=homolog_pre_sampled,
            **fwd_extra_kwargs,
        )
        if ca_for_targets is not None and out.has_gt_3d is not None and out.active_3d_input is not None:
            if eff_doc_spans is not None:
                aux_h_mid, aux_h_final, aux_ca, aux_has_gt_3d, aux_act_3d = _extract_packed_3d_document_tensors(
                    eff_doc_spans,
                    h_final=out.h_final,
                    h_mid=out.h_mid,
                    ca_coords=ca_for_targets,
                    has_gt_3d=out.has_gt_3d,
                    active_3d_input=out.active_3d_input,
                )
            else:
                aux_h_mid = out.h_mid
                aux_h_final = out.h_final
                aux_ca = ca_for_targets
                aux_has_gt_3d = out.has_gt_3d
                aux_act_3d = out.active_3d_input

        # Execute SE3FlashFlowHead inside BF16 autocast so its denoiser blocks hit 100% Native BF16 FlashAttention-2
        # (95%-detached bifurcated 0.05*h_mid + 0.45*h_mid.detach() + 0.50*h_final.detach() for Round-3 candidates).
        if (
            spec.uses_flash_flow_head
            and isinstance(raw.flow_head, SE3FlashFlowHead)
            and raw.aux_head is not None
            and ca_for_targets is not None
            and out.has_gt_3d is not None
            and out.active_3d_input is not None
        ):
            if aux_ca is None or aux_h_final is None or aux_has_gt_3d is None or aux_act_3d is None:
                flash_flow_loss = out.h_final.float().sum() * 0.0
                flash_flow_val = 0.0
            else:
                h_aux_cond = (
                    aux_h_mid
                    if (
                        (spec.is_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate)
                        and aux_h_mid is not None
                    )
                    else aux_h_final
                )
                if spec.is_cd_bifurcated_flash2_isd_candidate and aux_h_mid is not None:
                    alpha_f = max(0.0, min(1.0, float(flow_trunk_alpha)))
                    h_flow_in = (
                        aux_h_mid.detach()
                        if alpha_f <= 0.0
                        else (alpha_f * aux_h_mid + (1.0 - alpha_f) * aux_h_mid.detach())
                    )
                elif spec.is_bifurcated_flash2_isd_candidate and aux_h_mid is not None:
                    h_flow_in = 0.05 * aux_h_mid + 0.45 * aux_h_mid.detach() + 0.50 * aux_h_final.detach()
                else:
                    h_flow_in = aux_h_final
                cf_raw = raw.aux_head.extract_contact_factors(h_aux_cond.detach())
                cf_det = cf_raw.detach() if spec.is_cd_bifurcated_flash2_isd_candidate else cf_raw
                flash_flow_loss, flash_flow_val = raw.flow_head.compute_loss(
                    h_flow_in,
                    aux_ca,
                    has_gt_3d=aux_has_gt_3d,
                    active_3d_input=aux_act_3d,
                    contact_factors=cf_det,
                )

    # Exact float32 loss computation
    amp_dev = "cuda" if dev.type == "cuda" else "cpu"
    with torch.amp.autocast(amp_dev, enabled=False):
        if (
            spec.arch_family == "sota_prosst_saprot"
            and out.compound_logits_400 is not None
            and z1_targets is not None
        ):
            has_z_tgt = seq_loss_mask & (z1_targets >= 0) & (z1_targets < Z_VOCAB_SIZE)
            no_z_tgt = seq_loss_mask & (~has_z_tgt)
            n_tot_m = seq_loss_mask.sum().to(torch.float32).clamp(min=1.0)
            loss_seq = out.aa_logits.sum() * 0.0
            if bool(has_z_tgt.any().item()):
                comp_tgt = targets_aa[has_z_tgt] * Z_VOCAB_SIZE + z1_targets[has_z_tgt]
                loss_seq = loss_seq + F.cross_entropy(
                    out.compound_logits_400[has_z_tgt].float(), comp_tgt, reduction="sum"
                ) / n_tot_m
            if bool(no_z_tgt.any().item()):
                loss_seq = loss_seq + F.cross_entropy(
                    out.aa_logits[no_z_tgt].float(), targets_aa[no_z_tgt], reduction="sum"
                ) / n_tot_m
            # Also track pure 20-AA marginal bits/res for logging
            with torch.no_grad():
                seq_bpr = float(
                    F.cross_entropy(out.aa_logits[seq_loss_mask].float(), targets_aa[seq_loss_mask]).item() / LN2
                )
        else:
            loss_seq = F.cross_entropy(
                out.aa_logits[seq_loss_mask].float(),
                targets_aa[seq_loss_mask],
                reduction="mean",
            )
            seq_bpr = float(loss_seq.detach().item() / LN2)

        total_loss = loss_seq
        metrics: dict[str, float] = {
            "loss_seq_ce": float(loss_seq.detach().item()),
            "seq_bits_per_res": seq_bpr,
            "loss_z1_ce": 0.0,
            "loss_moe_aux": 0.0,
            "loss_flow": 0.0,
            "loss_contact": 0.0,
            "loss_burial": 0.0,
            "loss_final_burial": 0.0,
        }

        if spec.arch_family == "sota_dplm2_esm3" and out.z1_logits is not None and z1_loss_mask is not None and z1_targets is not None:
            if bool(z1_loss_mask.any().item()):
                loss_z1 = F.cross_entropy(
                    out.z1_logits[z1_loss_mask].float(),
                    z1_targets[z1_loss_mask],
                    reduction="mean",
                )
                total_loss = total_loss + loss_z1
                metrics["loss_z1_ce"] = float(loss_z1.detach().item())

        if out.moe_aux_loss is not None:
            total_loss = total_loss + out.moe_aux_loss.float()
            metrics["loss_moe_aux"] = float(out.moe_aux_loss.detach().item())

        if spec.is_isd_candidate and raw.aux_head is not None:
            if ca_for_targets is not None and out.has_gt_3d is not None and out.active_3d_input is not None:
                flow_loss = total_loss * 0.0
                flow_val = 0.0
                b_loss_final = total_loss * 0.0
                if aux_ca is None or aux_h_final is None or aux_has_gt_3d is None or aux_act_3d is None:
                    c_loss = total_loss * 0.0
                    b_loss = total_loss * 0.0
                    aux_m: dict[str, float] = {
                        "contact_bce": 0.0,
                        "burial_l1": 0.0,
                        "final_burial_l1": 0.0,
                    }
                elif raw.flow_head is None:
                    assert aux_h_mid is not None and raw.final_burial_head is not None
                    c_loss, b_loss, b_loss_final, aux_m = raw.aux_head.compute_bifurcated_loss(
                        aux_h_mid,
                        aux_h_final,
                        raw.final_burial_head,
                        aux_ca,
                        aux_has_gt_3d,
                        supervise_res_mask=(~aux_act_3d),
                        long_range_emphasis=True,
                    )
                elif spec.uses_flash_flow_head:
                    assert flash_flow_loss is not None
                    flow_loss = flash_flow_loss
                    flow_val = flash_flow_val
                    if (
                        spec.is_bifurcated_flash2_isd_candidate
                        and aux_h_mid is not None
                        and raw.final_burial_head is not None
                    ):
                        c_loss, b_loss, b_loss_final, aux_m = raw.aux_head.compute_bifurcated_loss(
                            aux_h_mid,
                            aux_h_final,
                            raw.final_burial_head,
                            aux_ca,
                            aux_has_gt_3d,
                            supervise_res_mask=(~aux_act_3d),
                            long_range_emphasis=True,
                        )
                    else:
                        # Legacy Round-2 1.0x undamped biophysical aux gradients on out.h_final
                        c_loss, b_loss, aux_m = raw.aux_head.compute_loss(
                            aux_h_final,
                            aux_ca,
                            aux_has_gt_3d,
                            supervise_res_mask=(~aux_act_3d),
                            long_range_emphasis=True,
                        )
                elif spec.uses_flowformer_head:
                    h_flow_in = 0.10 * aux_h_final + 0.90 * aux_h_final.detach()
                    c_logits_det = raw.aux_head.predict_contact_logits(aux_h_final.detach())
                    flow_loss, flow_val = raw.flow_head.compute_loss(
                        h_flow_in,
                        aux_ca,
                        has_gt_3d=aux_has_gt_3d,
                        active_3d_input=aux_act_3d,
                        contact_logits=c_logits_det,
                    )
                    pure_3d_mask = aux_has_gt_3d & (~aux_act_3d.any(dim=1, keepdim=True))
                    h_aux_in = 0.15 * aux_h_final + 0.85 * aux_h_final.detach()
                    c_loss, b_loss, aux_m = raw.aux_head.compute_loss(
                        h_aux_in,
                        aux_ca,
                        pure_3d_mask,
                    )
                else:
                    flow_loss, flow_val = raw.flow_head.compute_loss(
                        aux_h_final,
                        aux_ca,
                        has_gt_3d=aux_has_gt_3d,
                        active_3d_input=aux_act_3d,
                    )
                    c_loss, b_loss, aux_m = raw.aux_head.compute_loss(
                        aux_h_final,
                        aux_ca,
                        aux_has_gt_3d,
                    )
                total_loss = (
                    total_loss
                    + float(spec.lambda_flow) * flow_loss
                    + (float(spec.lambda_contact) * aux_scale) * c_loss
                    + (float(spec.lambda_burial) * aux_scale) * b_loss
                    + float(spec.lambda_final_burial) * b_loss_final
                )
                metrics["loss_flow"] = flow_val
                metrics["loss_contact"] = aux_m["contact_bce"]
                metrics["loss_burial"] = aux_m["burial_l1"]
                metrics["loss_final_burial"] = aux_m.get("final_burial_l1", 0.0)
                metrics["aux_cooldown_scale"] = float(aux_scale)

        if is_distributed and raw._ddp_conditional_params:
            # Touch only optional/conditional module parameters so DDP(find_unused_parameters=False) never hangs
            zero_touch = sum((p.sum() * 0.0 for p in raw._ddp_conditional_params), total_loss * 0.0)
            total_loss = total_loss + zero_touch

        metrics["loss_total"] = float(total_loss.detach().item())

    return total_loss, metrics


class _NaturalStructAndZ1Helper:
    """Loads aligned variable-length `coords_xyz` and on-the-fly/stored `z1` tokens for natural bundles."""

    def __init__(self, bundle_dir: Path, arm_id: str, n_expected: int) -> None:
        self.has_struct = np.zeros(int(n_expected), dtype=np.bool_)
        self.coords_flat: np.ndarray | None = None
        self.offsets: np.ndarray | None = None
        self.z1_flat: np.ndarray | None = None

        cand = Path(bundle_dir) / "splits" / f"struct_targets_{arm_id}.npz"
        if cand.is_file():
            with np.load(cand, allow_pickle=False) as zf:
                hs = np.asarray(zf["has_struct"], dtype=np.bool_)
                if hs.shape[0] == int(n_expected):
                    self.has_struct = hs
                    self.coords_flat = (
                        np.asarray(zf["coords_flat"], dtype=np.float16) if "coords_flat" in zf.files else None
                    )
                    self.offsets = (
                        np.asarray(zf["offsets"], dtype=np.int64) if "offsets" in zf.files else None
                    )
                    self.z1_flat = (
                        np.asarray(zf["z1_flat"], dtype=np.uint8) if "z1_flat" in zf.files else None
                    )

    def collate_batch(
        self,
        batch_indices: np.ndarray,
        padded_len: int,
        device: torch.device,
        *,
        need_z1: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.coords_flat is None or self.offsets is None:
            return None, None
        bsz = int(batch_indices.shape[0])
        buf_c = np.full((bsz, padded_len, 3), np.nan, dtype=np.float32)
        buf_z = np.full((bsz, padded_len), -1, dtype=np.int64) if need_z1 else None
        any_found = False

        for row_i, seq_i in enumerate(batch_indices.tolist()):
            idx = int(seq_i)
            if not self.has_struct[idx]:
                continue
            s0 = int(self.offsets[idx])
            s1 = int(self.offsets[idx + 1])
            ln = min(padded_len, max(0, s1 - s0))
            if ln <= 0:
                continue
            c_seq = self.coords_flat[s0 : s0 + ln].astype(np.float32)
            buf_c[row_i, :ln, :] = c_seq
            any_found = True
            if buf_z is not None:
                if self.z1_flat is not None:
                    buf_z[row_i, :ln] = self.z1_flat[s0 : s0 + ln].astype(np.int64)
                else:
                    fin = np.isfinite(c_seq).all(axis=1)
                    if int(fin.sum()) >= 4:
                        z_str = discretize_local_3di_fallback(c_seq, fin)
                        buf_z[row_i, :ln] = encode_3di_sequence(z_str).astype(np.int64)

        if not any_found:
            return None, None
        coords_t = torch.from_numpy(buf_c).to(device=device, dtype=torch.float32)
        z1_t = torch.from_numpy(buf_z).to(device=device, dtype=torch.long) if buf_z is not None else None
        return coords_t, z1_t


_STREAMING_SAVE_BUFFER_BYTES: int = 8 * 1024 * 1024


class _StreamingSha256Writer:
    """Append-only binary stream wrapper hashing every written chunk in memory with zero secondary disk read."""

    def __init__(self, raw_fh: io.BufferedWriter) -> None:
        self._fh = raw_fh
        self._hasher = hashlib.sha256()
        self._bytes_written = 0

    @property
    def bytes_written(self) -> int:
        return self._bytes_written

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def write(self, data: bytes | bytearray | memoryview) -> int:
        mv = memoryview(data).cast("B")
        n = int(self._fh.write(mv))
        if n != len(mv):
            raise OSError(f"Short write to streaming checkpoint file: wrote {n} of {len(mv)} bytes")
        self._hasher.update(mv)
        self._bytes_written += n
        return n

    def flush(self) -> None:
        self._fh.flush()

    def tell(self) -> int:
        return self._bytes_written

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if (whence == io.SEEK_CUR and int(offset) == 0) or (
            whence == io.SEEK_SET and int(offset) == self._bytes_written
        ):
            return self._bytes_written
        raise io.UnsupportedOperation("_StreamingSha256Writer is append-only to guarantee exact SHA-256")


def _atomic_write_precomputed_sha256_sidecar(target_path: Path, digest: str) -> str:
    """Atomically write `<target_path>.sha256` sidecar from an already computed `digest`."""
    sidecar = Path(f"{target_path}.sha256")
    tmp = sidecar.with_name(f".{sidecar.name}.tmp-{os.getpid()}-{time.monotonic_ns()}")
    try:
        with tmp.open("wb") as fh:
            fh.write(f"{digest}  {target_path.name}\n".encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, sidecar)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return digest


def atomic_torch_save_streaming_sha256(path: Path | str, payload: Mapping[str, Any]) -> str:
    """Atomically serialize `payload` via `torch.save` while streaming SHA-256 and writing `<path>.sha256` with zero re-read."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = target.with_name(f".{target.name}.tmp-{os.getpid()}-{time.monotonic_ns()}")
    obj = payload if isinstance(payload, dict) else dict(payload)
    try:
        with open(tmp_ckpt, "wb", buffering=_STREAMING_SAVE_BUFFER_BYTES) as raw_fh:
            writer = _StreamingSha256Writer(raw_fh)
            torch.save(obj, writer)
            writer.flush()
            os.fsync(raw_fh.fileno())
            digest = writer.hexdigest()
        os.replace(tmp_ckpt, target)
    finally:
        if tmp_ckpt.exists():
            tmp_ckpt.unlink(missing_ok=True)
    return _atomic_write_precomputed_sha256_sidecar(target, digest)


def _atomic_write_sha256_sidecar(target_path: Path) -> str:
    """Atomically write `<target_path>.sha256` sidecar containing `<sha256>  <filename>\\n`."""
    digest = sha256_file(target_path)
    return _atomic_write_precomputed_sha256_sidecar(target_path, digest)


def _is_verified_file_with_sha256(target_path: Path) -> bool:
    """Return True iff `target_path` and `<target_path>.sha256` exist and match."""
    sidecar = Path(f"{target_path}.sha256")
    if not (target_path.is_file() and sidecar.is_file()):
        return False
    parts = sidecar.read_text(encoding="utf-8").strip().split()
    return bool(parts) and parts[0] == sha256_file(target_path)


def arena_receipt_total_steps(receipt: Mapping[str, Any]) -> int:
    """Return the sealed receipt's `training_geometry.total_steps`, the step count a final checkpoint must record."""
    geometry = receipt.get("training_geometry")
    if not isinstance(geometry, Mapping) or geometry.get("total_steps") is None:
        raise RuntimeError(f"Arena receipt for {receipt.get('run_id')!r} records no training_geometry.total_steps")
    return int(geometry["total_steps"])


def read_arena_checkpoint_global_step(ckpt_path: Path | str) -> int:
    """Return the `global_step` recorded in an arena checkpoint, memory-mapping it so tensors are never read."""
    path = Path(ckpt_path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(ckpt, Mapping) or ckpt.get("schema") != ARENA_CHECKPOINT_SCHEMA or "global_step" not in ckpt:
        raise RuntimeError(f"{path.name} is not a `{ARENA_CHECKPOINT_SCHEMA}` checkpoint recording global_step")
    return int(ckpt["global_step"])


def is_arena_run_done(
    runs_dir: Path | str,
    ckpt_dir: Path | str,
    run_id: str,
    *,
    expected_config_sha256: str | None = None,
    keep_checkpoint: bool = False,
    save_wsd_plateau_checkpoint: bool = False,
) -> bool:
    """Decide whether `run_id` needs no further training; the single predicate behind run reuse and queue draining.

    A run is done iff its receipt is sealed complete, its WSD fork checkpoint (when requested) is verified, and, with
    `keep_checkpoint`, `<run_id>.ckpt.pt` records `global_step` equal to the receipt's `total_steps`. The rolling resume
    checkpoint shares that path, so a partial one marks the run as resumable rather than done.
    """
    if not is_arena_run_completed(Path(runs_dir), run_id, expected_config_sha256=expected_config_sha256):
        return False
    ckpt_root = Path(ckpt_dir)
    if save_wsd_plateau_checkpoint and not _is_verified_file_with_sha256(ckpt_root / f"{run_id}.wsd_fork.pt"):
        return False
    if not keep_checkpoint:
        return True
    ckpt_path = ckpt_root / f"{run_id}.ckpt.pt"
    if not ckpt_path.is_file():
        return False
    receipt = json.loads((Path(runs_dir) / f"{run_id}.json").read_text(encoding="utf-8"))
    return read_arena_checkpoint_global_step(ckpt_path) == arena_receipt_total_steps(receipt)


def _load_initial_model_weights(
    raw_model: nn.Module,
    init_from_checkpoint: Path | str,
    device: torch.device,
) -> None:
    """Load initial `model_state_dict` weights from a verified checkpoint file when starting fresh."""
    init_p = Path(init_from_checkpoint)
    if not init_p.is_file():
        raise FileNotFoundError(f"init_from_checkpoint does not exist: {init_p}")
    sidecar = Path(f"{init_p}.sha256")
    if sidecar.is_file():
        parts = sidecar.read_text(encoding="utf-8").strip().split()
        actual_sha = sha256_file(init_p)
        if not parts or parts[0] != actual_sha:
            raise RuntimeError(
                f"SHA-256 verification failed for init_from_checkpoint {init_p}: "
                f"expected {parts[:1]}, got {actual_sha}"
            )
    payload = torch.load(init_p, map_location=device, weights_only=False)
    state_dict = (
        payload["model_state_dict"]
        if (isinstance(payload, Mapping) and "model_state_dict" in payload)
        else payload
    )
    if not isinstance(state_dict, Mapping):
        raise RuntimeError(f"Unsupported checkpoint payload in {init_p}: {type(payload).__name__}")
    raw_model.load_state_dict(state_dict, strict=True)


def execute_arena_run(
    run_spec: ArenaRunSpec,
    *,
    output_dir: Path | str,
    pool_dir: Path | str | None = None,
    natural_bundle_dir: Path | str | None = None,
    ctx: DistributedContext | None = None,
    lease_manager: SharedLeaseManager | None = None,
    active_lease: ActiveLease | None = None,
    heartbeat_interval_sec: float = 30.0,
    checkpoint_interval_sec: float = 300.0,
    keep_checkpoint: bool = False,
    save_wsd_plateau_checkpoint: bool = False,
    wsd_plateau_fraction: float = 0.75,
    init_from_checkpoint: Path | str | None = None,
) -> dict[str, Any]:
    """Execute a complete dual-pool or natural-subset Pan-Modal Arena run across 1..64 DDP GPUs (or CPU)."""
    wsd_frac = float(wsd_plateau_fraction)
    if not (0.70 <= wsd_frac <= 0.80):
        raise ValueError(
            f"wsd_plateau_fraction must lie within WSD plateau window [0.70, 0.80], got {wsd_plateau_fraction}"
        )

    t_run_start = time.perf_counter()
    out_root = Path(output_dir)
    runs_dir = out_root / "runs"
    ckpt_dir = out_root / "checkpoints"
    live_dir = out_root / "live"
    if ctx is None:
        ctx = setup_distributed()

    if ctx.rank == 0:
        for d_p in (runs_dir, ckpt_dir, live_dir):
            d_p.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    # Check provenance & unique run_id config integrity before reusing completed receipts or checkpoints
    receipt_path = runs_dir / f"{run_spec.run_id}.json"
    ckpt_path = ckpt_dir / f"{run_spec.run_id}.ckpt.pt"
    wsd_fork_path = ckpt_dir / f"{run_spec.run_id}.wsd_fork.pt"
    live_path = live_dir / f"{run_spec.run_id}.live.json"
    prov = collect_runtime_provenance(run_spec)
    verify_run_id_config_integrity(
        run_id=run_spec.run_id,
        expected_config_sha256=prov["config_sha256"],
        receipt_paths=[receipt_path],
        checkpoint_paths=[ckpt_path, wsd_fork_path],
    )
    already_sealed_receipt = is_arena_run_completed(
        runs_dir, run_spec.run_id, expected_config_sha256=prov["config_sha256"]
    )
    if is_arena_run_done(
        runs_dir,
        ckpt_dir,
        run_spec.run_id,
        expected_config_sha256=prov["config_sha256"],
        keep_checkpoint=bool(keep_checkpoint),
        save_wsd_plateau_checkpoint=bool(save_wsd_plateau_checkpoint),
    ):
        return json.loads(receipt_path.read_text(encoding="utf-8"))

    torch.manual_seed(int(run_spec.seed) + ctx.rank)
    np.random.seed(int(run_spec.seed) + ctx.rank)

    raw_model = PanModalArenaModel(run_spec.model_spec).to(ctx.device)
    param_counts = count_arena_parameters(raw_model)

    if ctx.is_distributed:
        ddp_kwargs: dict[str, Any] = {"find_unused_parameters": False}
        if ctx.device.type == "cuda":
            ddp_kwargs["device_ids"] = [ctx.local_rank]
            ddp_kwargs["output_device"] = ctx.local_rank
        model: nn.Module = DDP(raw_model, **ddp_kwargs)
    else:
        model = raw_model

    # Load pool dataset & construct optional homolog bank
    pr_dataset = None
    pr_seqs_cached: torch.Tensor | None = None
    pr_z1_cached: torch.Tensor | None = None
    syn_store: SyntheticPoolStore | None = None
    syn_suite: SyntheticEvalSuite | None = None
    syn_slice = None
    nat_bundle: NaturalBundle | None = None
    nat_train_store = None
    nat_cath_h: list[str] = []
    nat_struct_helper: _NaturalStructAndZ1Helper | None = None
    homolog_bank: FamilyHomologBank | None = None
    need_discrete_z1 = run_spec.model_spec.arch_family in ("sota_prosst_saprot", "sota_dplm2_esm3")

    if run_spec.pool_type == "pure_random":
        pr_store = PureRandomPoolStore(pool_dir=pool_dir)
        if run_spec.pure_random_n_sequences is not None:
            n_pr = int(run_spec.pure_random_n_sequences)
        else:
            # Target bits = capacity_ratio * 0.80 bpp * P_total
            target_bits = float(run_spec.capacity_ratio) * 0.80 * float(param_counts["P_total"])
            n_pr = max(32, int(math.ceil(target_bits / (256.0 * math.log2(20.0)))))
        # Always train pure_random calibration on pure-sequence S ("single" mode, z1_ids=None)
        # so all architectures train & evaluate on the exact same pure-sequence memorization task.
        pr_dataset = pr_store.get_dataset(
            mode="single",
            n_sequences=n_pr,
            capacity_ratio=run_spec.capacity_ratio,
        )
        n_train_sequences = len(pr_dataset)
        # Pre-materialize compact fixed pure_random tensors once to eliminate per-step Python RNG overhead
        pr_rows_all = [pr_dataset.get_row_numpy(i) for i in range(n_train_sequences)]
        pr_seqs_cached = torch.from_numpy(
            np.stack([r["seq"] for r in pr_rows_all], axis=0).astype(np.int64)
        ).to(device=ctx.device, dtype=torch.long)
        pr_z1_cached = None
    elif run_spec.pool_type == "synthetic":
        syn_store = SyntheticPoolStore(pool_dir=pool_dir, mmap=True)
        syn_suite = SyntheticEvalSuite(pool_dir=syn_store.pool_dir)
        syn_slice = syn_store.get_slice(
            D_tokens=run_spec.d_tokens,
            M_families=run_spec.m_families,
            tracks=("s", "z1", "x_cont"),
        )
        n_train_sequences = len(syn_slice)
        if run_spec.model_spec.supports_homolog_conditioning:
            homolog_bank = FamilyHomologBank(
                syn_slice.sequences,
                [int(f) for f in syn_slice.family_ids.tolist()],
                max_homologs=run_spec.model_spec.max_homologs,
            )
    else:
        if natural_bundle_dir is None:
            raise ValueError("natural_bundle_dir is required when pool_type == 'natural'")
        nat_bundle = NaturalBundle(natural_bundle_dir)
        nat_train_store, nat_meta = nat_bundle.load_split(f"train_{run_spec.natural_arm_id}")
        nat_cath_h = nat_meta["cath_h"].tolist()
        n_train_sequences = int(nat_train_store.n_sequences)
        nat_struct_helper = _NaturalStructAndZ1Helper(
            nat_bundle.root, run_spec.natural_arm_id, n_train_sequences
        )
        if run_spec.model_spec.supports_homolog_conditioning:
            homolog_bank = FamilyHomologBank(
                nat_train_store,
                nat_cath_h,
                max_homologs=run_spec.model_spec.max_homologs,
            )

    # Batch & gradient accumulation geometry across DDP world_size (preserve exact global_batch_size!)
    max_per_rank_for_global = max(1, int(run_spec.global_batch_size) // max(1, ctx.world_size))
    per_rank_micro = max(
        1,
        min(int(run_spec.micro_batch_size), max_per_rank_for_global, max(1, n_train_sequences // ctx.world_size)),
    )
    step_span = per_rank_micro * ctx.world_size
    grad_accum = max(1, int(round(float(run_spec.global_batch_size) / float(max(1, step_span)))))
    eff_global_batch = step_span * grad_accum
    steps_per_epoch = max(1, n_train_sequences // eff_global_batch)
    total_steps = max(1, steps_per_epoch * int(run_spec.epochs))
    wsd_fork_step = max(1, min(total_steps, int(round(wsd_frac * float(total_steps)))))
    if keep_checkpoint and already_sealed_receipt:
        sealed_total = arena_receipt_total_steps(json.loads(receipt_path.read_text(encoding="utf-8")))
        if sealed_total != total_steps:
            raise RuntimeError(
                f"{run_spec.run_id}: sealed receipt records total_steps={sealed_total} but this launch "
                f"(world_size={ctx.world_size}) trains {total_steps} steps, so its kept checkpoint could never be final"
            )

    peak_lr = compute_peak_lr(run_spec.model_spec.base_lr, eff_global_batch)
    warmup_steps = compute_warmup_steps(total_steps)
    optimizer, opt_summary = build_arena_optimizer(
        raw_model,
        optimizer_name=run_spec.optimizer,
        peak_lr=peak_lr,
        muon_lr=run_spec.muon_lr,
        weight_decay=run_spec.weight_decay,
        engram_weight_decay=run_spec.engram_weight_decay,
        device=ctx.device,
    )

    # Resume from atomic checkpoint if present (or initialize weights from init_from_checkpoint)
    start_epoch = 1
    resume_step_in_epoch = 0
    global_step = 0
    milestones: list[dict[str, Any]] = []
    max_delta_cal_observed = 0.0
    loaded_resume = False

    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=ctx.device, weights_only=False)
        if isinstance(ckpt, dict) and ckpt.get("schema") == ARENA_CHECKPOINT_SCHEMA:
            ckpt_gstep = int(ckpt.get("global_step", 0))
            missing_past_fork = (
                bool(save_wsd_plateau_checkpoint)
                and (not _is_verified_file_with_sha256(wsd_fork_path))
                and (ckpt_gstep >= wsd_fork_step)
            )
            if not missing_past_fork:
                raw_model.load_state_dict(ckpt["model_state_dict"])
                with contextlib.suppress(Exception):
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                start_epoch = int(ckpt.get("completed_epoch", 0)) + 1
                resume_step_in_epoch = max(0, min(steps_per_epoch, int(ckpt.get("completed_step_in_epoch", 0))))
                global_step = ckpt_gstep
                milestones = list(ckpt.get("milestones") or [])
                max_delta_cal_observed = float(ckpt.get("max_delta_cal_observed", 0.0))
                loaded_resume = True

    if (not loaded_resume) and (init_from_checkpoint is not None):
        _load_initial_model_weights(raw_model, init_from_checkpoint, ctx.device)

    last_heartbeat_t = time.monotonic()
    last_ckpt_t = time.monotonic()
    milestone_set = set(run_spec.milestone_epochs)
    committed_epoch = start_epoch - 1
    committed_step_in_epoch = resume_step_in_epoch
    committed_global_step = global_step
    in_step_mutation = False
    sigterm_pending = False

    def _write_live_heartbeat(cur_epoch: int, cur_step: int, last_loss: float, phase_name: str) -> None:
        nonlocal last_heartbeat_t
        if ctx.rank != 0:
            return
        if lease_manager is not None and active_lease is not None:
            lease_manager.heartbeat(active_lease)
        payload = {
            "run_id": run_spec.run_id,
            "arch_family": run_spec.model_spec.arch_family,
            "scale_tier": run_spec.model_spec.scale_tier,
            "pool_type": run_spec.pool_type,
            "epoch": int(cur_epoch),
            "epochs_total": int(run_spec.epochs),
            "global_step": int(cur_step),
            "total_steps": int(total_steps),
            "active_phase": phase_name,
            "last_train_loss": round(float(last_loss), 5),
            "max_delta_cal_observed": round(float(max_delta_cal_observed), 6),
            "guardrail_violated": bool(max_delta_cal_observed > ONLINE_DELTA_CAL_GUARDRAIL),
            "updated_utc": _now_utc_iso(),
        }
        write_json_with_sha256(live_path, payload)
        last_heartbeat_t = time.monotonic()

    def _save_atomic_ckpt(
        completed_ep: int,
        *,
        step_in_ep: int = 0,
        g_step: int | None = None,
    ) -> None:
        nonlocal last_ckpt_t
        if ctx.rank != 0:
            return
        payload = {
            "schema": ARENA_CHECKPOINT_SCHEMA,
            "run_id": run_spec.run_id,
            "config_sha256": prov["config_sha256"],
            "provenance": prov,
            "run_spec": run_spec.to_dict(),
            "completed_epoch": int(completed_ep),
            "completed_step_in_epoch": int(step_in_ep),
            "global_step": int(global_step if g_step is None else g_step),
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "milestones": milestones,
            "max_delta_cal_observed": float(max_delta_cal_observed),
        }
        atomic_torch_save_streaming_sha256(ckpt_path, payload)
        last_ckpt_t = time.monotonic()

    def _save_atomic_wsd_fork(cur_epoch: int, cur_lr_scale: float) -> None:
        if ctx.rank == 0:
            fork_completed_ep = int(cur_epoch) if (wsd_fork_step % steps_per_epoch == 0) else int(cur_epoch - 1)
            fork_payload = {
                "schema": ARENA_CHECKPOINT_SCHEMA,
                "checkpoint_kind": "wsd_plateau_fork",
                "run_id": run_spec.run_id,
                "config_sha256": prov["config_sha256"],
                "wsd_plateau_fraction": float(wsd_frac),
                "wsd_fork_step": int(wsd_fork_step),
                "total_steps": int(total_steps),
                "lr_scale_at_fork": float(cur_lr_scale),
                "completed_epoch": int(fork_completed_ep),
                "global_step": int(global_step),
                "run_spec": run_spec.to_dict(),
                "provenance": prov,
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "milestones": list(milestones),
                "max_delta_cal_observed": float(max_delta_cal_observed),
            }
            atomic_torch_save_streaming_sha256(wsd_fork_path, fork_payload)
        if ctx.is_distributed:
            dist.barrier()

    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigterm = signal.getsignal(signal.SIGTERM) if is_main_thread else None

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal sigterm_pending
        sigterm_pending = True
        if not in_step_mutation:
            _save_atomic_ckpt(
                committed_epoch,
                step_in_ep=committed_step_in_epoch,
                g_step=committed_global_step,
            )
            raise SystemExit(143)

    if is_main_thread:
        signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        last_step_loss = 0.0
        for epoch in range(start_epoch, int(run_spec.epochs) + 1):
            model.train()
            ep_rng = np.random.Generator(np.random.PCG64([int(run_spec.seed), int(epoch), 0xA5A5A5A5]))

            if run_spec.pool_type == "natural":
                assert nat_train_store is not None
                # Length-bucketed shuffled order so variable-length padding overhead stays minimal
                noise = ep_rng.uniform(-4.0, 4.0, size=n_train_sequences)
                perm = np.argsort(-(nat_train_store.lengths.astype(np.float64) + noise))
            else:
                perm = ep_rng.permutation(n_train_sequences)

            usable = steps_per_epoch * eff_global_batch
            if usable > n_train_sequences:
                perm = np.resize(perm, usable)
            else:
                perm = perm[:usable]

            ep_start_step = resume_step_in_epoch if (epoch == start_epoch) else 0
            ptr = ep_start_step * step_span * grad_accum
            for step_in_ep in range(ep_start_step, steps_per_epoch):
                global_step += 1
                cur_lr = compute_lr(
                    global_step,
                    total_steps=total_steps,
                    peak_lr=peak_lr,
                    warmup_steps=warmup_steps,
                    schedule=run_spec.lr_schedule,
                    cooldown_fraction=run_spec.cooldown_fraction,
                )
                set_optimizer_lr(optimizer, cur_lr, peak_lr=peak_lr)
                lr_scale = float(cur_lr) / float(max(1e-12, peak_lr))
                if run_spec.lr_schedule == "wsd":
                    cd_steps = min(
                        int(round(float(run_spec.cooldown_fraction) * float(total_steps))),
                        max(0, total_steps - warmup_steps),
                    )
                    step_in_cooldown = bool(cd_steps > 0 and global_step > (total_steps - cd_steps))
                else:
                    step_in_cooldown = bool(global_step > warmup_steps and lr_scale < 0.999)
                phase = resolve_step_objective_phase(
                    global_step,
                    total_steps,
                    objective=run_spec.objective,
                    two_stage_mlm_fraction=run_spec.two_stage_mlm_fraction,
                )
                optimizer.zero_grad(set_to_none=True)
                accum_loss_val = 0.0

                for acc_i in range(grad_accum):
                    span_slice = perm[ptr : ptr + step_span]
                    ptr += step_span
                    my_idxs = span_slice[ctx.rank :: ctx.world_size]

                    coords_t: torch.Tensor | None = None
                    loc_t: torch.Tensor | None = None
                    z1_t: torch.Tensor | None = None
                    hom_ids_t: torch.Tensor | None = None
                    hom_val_t: torch.Tensor | None = None
                    hom_pre_sampled = False

                    flash_k_keep: int | None = None
                    if (
                        homolog_bank is not None
                        and run_spec.model_spec.uses_flash_cross_homolog
                        and not (
                            run_spec.model_spec.is_bifurcated_flash2_isd_candidate
                            or run_spec.model_spec.is_champion_fusion_isd_candidate
                        )
                    ):
                        hom_pre_sampled = True
                        p_h_drop = float(run_spec.model_spec.p_homolog_drop)
                        step_rng = np.random.Generator(
                            np.random.PCG64([int(run_spec.seed), int(epoch), int(global_step), int(acc_i), 0x7F4A7C15])
                        )
                        if float(step_rng.random()) >= p_h_drop:
                            flash_k_keep = int(step_rng.integers(1, max(1, int(run_spec.model_spec.max_homologs)) + 1))

                    if run_spec.pool_type == "pure_random":
                        assert pr_seqs_cached is not None
                        idx_t = torch.from_numpy(np.asarray(my_idxs, dtype=np.int64)).to(
                            device=ctx.device, dtype=torch.long
                        )
                        tgt_t = pr_seqs_cached.index_select(0, idx_t)
                        val_t = torch.ones_like(tgt_t, dtype=torch.bool)
                        if need_discrete_z1 and pr_z1_cached is not None:
                            z1_t = pr_z1_cached.index_select(0, idx_t)
                    elif run_spec.pool_type == "synthetic":
                        assert syn_slice is not None
                        seqs_np = np.asarray(syn_slice.sequences[my_idxs], dtype=np.int64)
                        tgt_t = torch.from_numpy(seqs_np).to(device=ctx.device, dtype=torch.long)
                        val_t = torch.ones_like(tgt_t, dtype=torch.bool)
                        if syn_slice.x_cont is not None and run_spec.model_spec.is_isd_candidate:
                            xc = np.asarray(syn_slice.x_cont[my_idxs], dtype=np.float32)
                            coords_t = torch.from_numpy(xc[:, :, :3]).to(device=ctx.device, dtype=torch.float32)
                            loc_t = torch.from_numpy(xc[:, :, 3:6]).to(device=ctx.device, dtype=torch.float32)
                        if syn_slice.z1 is not None and need_discrete_z1:
                            z1_t = torch.from_numpy(np.asarray(syn_slice.z1[my_idxs], dtype=np.int64)).to(
                                device=ctx.device, dtype=torch.long
                            )
                        if homolog_bank is not None and ((not hom_pre_sampled) or (flash_k_keep is not None)):
                            fids = [int(syn_slice.family_ids[int(i)]) for i in my_idxs.tolist()]
                            hom_ids_t, hom_val_t = homolog_bank.retrieve_batch(
                                fids,
                                padded_len=int(seqs_np.shape[1]),
                                device=ctx.device,
                                exclude_bank_indices=my_idxs.tolist(),
                                exclude_sequences=seqs_np,
                                canonical_item_ids=(my_idxs + global_step * 13).tolist(),
                                k_homologs=flash_k_keep,
                                seed=run_spec.seed + epoch,
                            )
                    else:
                        assert nat_train_store is not None and nat_struct_helper is not None
                        tok_np, val_np, nat_lens = _collate_packed_slice(
                            nat_train_store, my_idxs, max_len=run_spec.model_spec.max_seq_len
                        )
                        tgt_t = torch.from_numpy(tok_np).to(device=ctx.device, dtype=torch.long)
                        val_t = torch.from_numpy(val_np).to(device=ctx.device, dtype=torch.bool)
                        padded_t = int(tok_np.shape[1])
                        if run_spec.model_spec.supports_3d_conditioning:
                            coords_t, z1_t = nat_struct_helper.collate_batch(
                                my_idxs, padded_t, ctx.device, need_z1=need_discrete_z1
                            )
                        if homolog_bank is not None and ((not hom_pre_sampled) or (flash_k_keep is not None)):
                            gks = [nat_cath_h[int(i)] for i in my_idxs.tolist()]
                            excl_nat_seqs = [tok_np[r_i, :ln] for r_i, ln in enumerate(nat_lens)]
                            hom_ids_t, hom_val_t = homolog_bank.retrieve_batch(
                                gks,
                                padded_len=padded_t,
                                device=ctx.device,
                                exclude_bank_indices=my_idxs.tolist(),
                                exclude_sequences=excl_nat_seqs,
                                canonical_item_ids=(my_idxs + global_step * 13).tolist(),
                                k_homologs=flash_k_keep,
                                seed=run_spec.seed + epoch,
                            )

                    sync_ctx = (
                        model.no_sync()
                        if (ctx.is_distributed and isinstance(model, DDP) and acc_i < grad_accum - 1)
                        else contextlib.nullcontext()
                    )
                    with sync_ctx:
                        loss, step_m = compute_arena_training_loss(
                            model,
                            targets_aa=tgt_t,
                            valid_mask=val_t,
                            phase=phase,
                            coords_xyz=coords_t,
                            local_geom=loc_t,
                            z1_targets=z1_t,
                            homolog_ids=hom_ids_t,
                            homolog_valid=hom_val_t,
                            homolog_pre_sampled=hom_pre_sampled,
                            lr_scale=lr_scale,
                            in_cooldown=step_in_cooldown,
                            precision=run_spec.precision,
                            is_distributed=ctx.is_distributed,
                        )
                        (loss / float(grad_accum)).backward()
                        accum_loss_val += step_m["loss_total"] / float(grad_accum)

                in_step_mutation = True
                try:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
                    optimizer.step()
                    raw_model.step_moe_router_biases(sync_ddp=ctx.is_distributed)
                    last_step_loss = accum_loss_val
                    committed_global_step = global_step
                    if (step_in_ep + 1) >= steps_per_epoch:
                        if epoch in milestone_set:
                            committed_epoch = epoch - 1
                            committed_step_in_epoch = steps_per_epoch
                        else:
                            committed_epoch = epoch
                            committed_step_in_epoch = 0
                    else:
                        committed_epoch = epoch - 1
                        committed_step_in_epoch = step_in_ep + 1

                    if bool(save_wsd_plateau_checkpoint) and global_step == wsd_fork_step:
                        _save_atomic_wsd_fork(epoch, lr_scale)
                finally:
                    in_step_mutation = False

                if sigterm_pending:
                    _save_atomic_ckpt(
                        committed_epoch,
                        step_in_ep=committed_step_in_epoch,
                        g_step=committed_global_step,
                    )
                    raise SystemExit(143)

                now_m = time.monotonic()
                if (now_m - last_heartbeat_t) >= float(heartbeat_interval_sec):
                    _write_live_heartbeat(epoch, global_step, last_step_loss, phase)
                if (now_m - last_ckpt_t) >= float(checkpoint_interval_sec):
                    in_step_mutation = True
                    try:
                        _save_atomic_ckpt(
                            committed_epoch,
                            step_in_ep=committed_step_in_epoch,
                            g_step=committed_global_step,
                        )
                    finally:
                        in_step_mutation = False
                    if sigterm_pending:
                        raise SystemExit(143)

            # Milestone DDP evaluation across ALL ranks
            if epoch in milestone_set:
                if run_spec.pool_type == "pure_random":
                    assert pr_dataset is not None
                    pr_m = evaluate_pure_random_track(
                        raw_model,
                        pr_dataset,
                        batch_size=max(16, per_rank_micro),
                        precision=run_spec.precision,
                        max_eval_sequences=max(64, int(run_spec.max_eval_sequences)),
                        eval_seed=run_spec.seed,
                    )
                    ms_rec: dict[str, Any] = {"epoch": int(epoch), "global_step": int(global_step), **pr_m}
                elif run_spec.pool_type == "synthetic":
                    assert syn_store is not None and syn_suite is not None
                    ms_rec = evaluate_synthetic_arena_milestone(
                        raw_model,
                        syn_store,
                        syn_suite,
                        epoch=epoch,
                        m_families=run_spec.m_families,
                        max_eval_sequences=run_spec.max_eval_sequences,
                        batch_size=max(16, per_rank_micro),
                        precision=run_spec.precision,
                        train_homolog_bank=homolog_bank,
                        eval_seed=run_spec.seed,
                    )
                    ms_rec["global_step"] = int(global_step)
                    max_delta_cal_observed = max(max_delta_cal_observed, float(ms_rec["Delta_cal"]))
                else:
                    assert nat_bundle is not None
                    ms_rec = evaluate_natural_panmodal_milestone(
                        raw_model,
                        nat_bundle,
                        arm_id=run_spec.natural_arm_id,
                        epoch=epoch,
                        batch_size=max(8, per_rank_micro),
                        precision=run_spec.precision,
                        train_homolog_bank=homolog_bank,
                        eval_seed=run_spec.seed,
                    )
                    ms_rec["global_step"] = int(global_step)
                    max_delta_cal_observed = max(max_delta_cal_observed, float(ms_rec["Delta_cal"]))

                in_step_mutation = True
                try:
                    milestones.append(ms_rec)
                    committed_epoch = epoch
                    committed_step_in_epoch = 0
                    committed_global_step = global_step
                    _write_live_heartbeat(
                        epoch,
                        global_step,
                        last_step_loss,
                        resolve_step_objective_phase(
                            global_step,
                            total_steps,
                            objective=run_spec.objective,
                            two_stage_mlm_fraction=run_spec.two_stage_mlm_fraction,
                        ),
                    )
                    _save_atomic_ckpt(epoch, step_in_ep=0, g_step=global_step)
                finally:
                    in_step_mutation = False
                if sigterm_pending:
                    raise SystemExit(143)

        # Final curve extraction & receipt assembly
        hill_fit: dict[str, Any] | None = None
        window_fit: dict[str, Any] | None = None
        if run_spec.pool_type == "pure_random":
            hill_fit = fit_hill_saturation_curve(
                [float(m["epoch"]) for m in milestones],
                [float(m["c_total_bpp"]) for m in milestones],
            )
        else:
            window_fit = extract_e_gen_and_window(milestones)

        receipt: dict[str, Any] = {
            "schema": ARENA_RUN_RECEIPT_SCHEMA,
            "status": "complete",
            "run_id": run_spec.run_id,
            "pool_type": run_spec.pool_type,
            "git_commit": prov["git_commit"],
            "config_sha256": prov["config_sha256"],
            "provenance": prov,
            "run_spec": run_spec.to_dict(),
            "parameter_counts": param_counts,
            "optimizer_summary": opt_summary,
            "training_geometry": {
                "n_train_sequences": int(n_train_sequences),
                "world_size": int(ctx.world_size),
                "per_rank_micro_batch": int(per_rank_micro),
                "grad_accum_steps": int(grad_accum),
                "effective_global_batch": int(eff_global_batch),
                "steps_per_epoch": int(steps_per_epoch),
                "total_steps": int(total_steps),
            },
            "online_guardrail": {
                "threshold_bits": ONLINE_DELTA_CAL_GUARDRAIL,
                "max_delta_cal_observed": float(max_delta_cal_observed),
                "guardrail_violated": bool(max_delta_cal_observed > ONLINE_DELTA_CAL_GUARDRAIL),
            },
            "milestones": milestones,
            "final_milestone": milestones[-1] if milestones else None,
            "hill_saturation_fit": hill_fit,
            "generalization_window_fit": window_fit,
            "wall_sec": round(time.perf_counter() - t_run_start, 3),
            "completed_utc": _now_utc_iso(),
        }
        assert_no_forbidden_infra_strings(receipt, label="arena_run_receipt")

        if ctx.rank == 0:
            if lease_manager is not None and active_lease is not None and not lease_manager.verify_ownership(active_lease):
                raise RuntimeError(f"Lost lease ownership before publishing receipt for {run_spec.run_id}")
            if not already_sealed_receipt:
                write_json_with_sha256(receipt_path, receipt)
            if not keep_checkpoint and ckpt_path.exists():
                ckpt_path.unlink(missing_ok=True)
                Path(f"{ckpt_path}.sha256").unlink(missing_ok=True)
            if live_path.exists():
                live_path.unlink(missing_ok=True)
                live_path.with_name(f"{live_path.name}.sha256").unlink(missing_ok=True)

        if ctx.is_distributed:
            dist.barrier()
        return receipt
    finally:
        if is_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


__all__ = [
    "arena_receipt_total_steps",
    "atomic_torch_save_streaming_sha256",
    "build_arena_optimizer",
    "compute_arena_training_loss",
    "execute_arena_run",
    "is_arena_run_completed",
    "is_arena_run_done",
    "read_arena_checkpoint_global_step",
    "resolve_step_objective_phase",
    "sample_masked_sequence_batch",
]
