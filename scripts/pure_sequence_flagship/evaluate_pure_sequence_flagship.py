#!/usr/bin/env python3
"""Complete 7-Pillar Endgame Evaluation Suite & Provenance Ledger for S3.4 Flagship (`eq4b_977m`).

Evaluates a converged `PureSeqNextGenModel` flagship checkpoint (`B_ext(Z) = 0`, 100% pure single
sequence at inference) across all seven strictly separated capability pillars plus historical
training step/FLOPs provenance:

  1. Three-tier zero-leakage holdout entropy reduction & `Delta_cal` (`16` MLM-15% draws + `32` LOO
     probes, `B = 2,000` cluster bootstrap) + head-to-head panel against 14 open pure-sequence SOTAs.
  2. `MegaScale` proteolysis stability:
       - Zero-shot masked-marginal mutation ranking (`M` readout) across strata;
       - Frozen-representation cross-family stability SVD-Ridge transfer (`R` readout: `seen_pool` ->
         `unseen_fold_natural` & `de_novo_design`, reporting Spearman, uncalibrated transfer MSE/R^2,
         and site-crossfitted calibrated MSE).
  3. `Domainome` (`Beltran & Lehner 2025` cellular abundance aPCA, `96` family groups, `428` domains,
     `109,568` single-point substitutions):
       - Zero-shot masked-marginal log-odds ranking (`M` readout);
       - Frozen-representation 5-fold family-grouped out-of-fold SVD-Ridge transfer (`R` readout).
  4. `ProteinGym` full `217`-assay (`~163` UniProt cluster) DMS substitution benchmark (centered
     `max_seq_len` context windows for `L > 512`, additive masked-marginal log-odds for multi-mutants).
  5. Layerwise linear probes (`burial R^2`, `long-range contacts |i-j|>=24 AUROC`, `MegaScale OOD ddG`
     across all depth taps, verifying `erasure_drop ~ 0`).
  6. Unseen-fold zero-shot long-range contacts (`|i - j| >= 24` AUROC & `P@L`, `P@L/2`, `P@L/5`).
  7. De novo single-sequence generation (`T in {0.7, 1.0}`, confidence/entropy-guided cosine iterative
     unmasking + `15%`-remask Gibbs polish across `100-300 aa`) under strict three-way gating:
       - Shannon sequence entropy `H_seq >= 3.0 bits/res`,
       - Zero repeated `5-mer` gate (`distinct_5mer == 1.0` + cross-sample deduplication),
       - Strict `< 30%` `DIAMOND` (`blastp --ultra-sensitive --masking 0`) homology against training corpus,
     plus MSA-free single-sequence `AlphaFold 3` (`--norun_data_pipeline`) staging & confidence parsing
     (`pLDDT >= 70 & pTM >= 0.50`).
  8. Historical distributed step, token, and training FLOPs provenance ledger (`git_commit`,
     `bundle_manifest_sha256`, `0` forbidden infrastructure strings).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
from datetime import datetime, timezone
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.pure_sequence_flagship.evaluate_open_sota_panel import (  # noqa: E402
    _split_to_audit_records,
)
from src.infosd.architectures.evaluation import (  # noqa: E402
    evaluate_natural_layerwise_probes,
    evaluate_natural_pool,
)
from src.infosd.distributed_eval import (  # noqa: E402
    broadcast_object_from_rank0,
    build_canonical_batches,
    cleanup_standalone_eval_dist,
    gather_indexed_objects,
    gather_indexed_objects_to_rank0,
    init_standalone_eval_dist,
    lpt_partition_indices,
    maybe_autospawn_torchrun,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from src.infosd.open_model_audit.evaluators import (  # noqa: E402
    _CalibrationBuffer,
    _extract_calibration_context,
    _strip_private_arrays,
    _summarize_seq_bits,
)
from src.infosd.open_model_audit.metrics import (  # noqa: E402
    AA20,
    AA20_INDEX,
    H0_BITS,
    LN2,
    aa20_restricted_logits,
    compute_three_tier_decomposition,
    deterministic_fixed_rate_mask,
    deterministic_loo_positions,
)
from src.infosd.probing.probes import (  # noqa: E402
    DEFAULT_RIDGE_LAMBDAS,
    _safe_mean,
    _safe_r2,
    _safe_spearman,
    fit_ridge_svd_cv,
)
from src.infosd.provenance import (  # noqa: E402
    collect_runtime_provenance,
)
from src.infosd.pure_sequence_flagship import (  # noqa: E402
    BOS_TOKEN_ID,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    VOCAB_AA,
    NextGenRunSpec,
    PureSeqNextGenModel,
    compute_active_compute_equivalent_params,
    count_architecture_parameters,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402
from src.infosd.supply_demand.corpus import (  # noqa: E402
    Stage2Bundle,
    atomic_write_json_with_sha256,
    seq_sha256,
    sha256_file,
)
from src.infosd.supply_demand.evaluation import (  # noqa: E402
    _score_ar_sequences_nll_sum,
    evaluate_megascale_ddg,
    evaluate_proteingym_substitutions,
    evaluate_unseen_fold_contacts,
)
from src.infosd.supply_demand.generation_eval import (  # noqa: E402
    AF3RunnerConfig,
    CONFIDENT_MIN_PLDDT,
    CONFIDENT_MIN_PTM,
    REGULAR_SEQUENCE_MIN_H_BITS,
    compute_max_train_seq_id,
    compute_sequence_regularity_metrics,
    load_af3_receipt_cache,
    run_af3_single_sequence_batch,
    sample_unconditional_ar,
    score_sequences_native_likelihood,
    summarize_checkpoint_generation_eval,
)
from src.infosd.supply_demand.objectives import (  # noqa: E402
    decode_aa_tokens,
    encode_aa_sequence,
)
from src.infosd.core.notation import load_infosd_json  # noqa: E402

AA_STR = "".join(AA20)
AA_TO_IDX = {ch: i for i, ch in enumerate(AA20)}
ENDGAME_SUMMARY_SCHEMA = "s3_4_flagship_summary"


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _autocast_ctx(device: torch.device, dtype: torch.dtype) -> Any:
    if device.type == "cuda" and dtype == torch.bfloat16:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _resolve_git_commit(repo_root: Path = REPO_ROOT, override: str | None = None) -> str:
    return str(
        collect_runtime_provenance(
            {},
            repo_root=repo_root,
            git_commit_override=override,
        )["git_commit"]
    )


def _group_bootstrap_ci(
    values_by_group: Mapping[str, Sequence[float] | float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Compute equal-group-weighted mean and cluster-bootstrap 95% CI."""
    group_means = np.asarray(
        [
            float(np.mean(v)) if isinstance(v, Sequence) and not isinstance(v, (str, bytes)) else float(v)
            for _, v in sorted(values_by_group.items())
        ],
        dtype=np.float64,
    )
    group_means = group_means[np.isfinite(group_means)]
    n_g = int(group_means.size)
    if n_g == 0:
        return {"n_groups": 0, "group_mean": None, "ci95": [None, None]}
    pt = float(np.mean(group_means))
    if n_g == 1 or n_bootstrap <= 0:
        return {"n_groups": n_g, "group_mean": pt, "ci95": [pt, pt]}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_g, size=(int(n_bootstrap), n_g))
    draws = group_means[idx].mean(axis=1)
    return {
        "n_groups": n_g,
        "group_mean": pt,
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
    }


def _site_crossfit_calibrated_mse(
    pred: np.ndarray,
    target: np.ndarray,
    domains: Sequence[str],
    sites: Sequence[int],
    *,
    n_site_folds: int = 5,
) -> float:
    """Within-domain 5-fold site-crossfitted affine calibration MSE (strictly disjoint mutated sites)."""
    p_all = np.asarray(pred, dtype=np.float64)
    y_all = np.asarray(target, dtype=np.float64)
    dom_arr = np.asarray(domains)
    site_arr = np.asarray(sites, dtype=np.int64)
    sq_errs: list[np.ndarray] = []

    for dom_name in sorted(set(dom_arr.tolist())):
        m_d = dom_arr == dom_name
        p_d = p_all[m_d]
        y_d = y_all[m_d]
        s_d = site_arr[m_d]
        uniq_s = np.unique(s_d)
        if uniq_s.size < 2 or p_d.size < 4:
            sq_errs.append((p_d - y_d) ** 2)
            continue
        k_f = min(int(n_site_folds), int(uniq_s.size))
        site_to_fold = {int(s_val): idx % k_f for idx, s_val in enumerate(uniq_s.tolist())}
        f_assign = np.asarray([site_to_fold[int(sv)] for sv in s_d.tolist()], dtype=np.int64)
        cal_pred = np.empty_like(p_d)
        for f_i in range(k_f):
            te = f_assign == f_i
            tr = ~te
            if int(tr.sum()) < 2:
                cal_pred[te] = p_d[te]
                continue
            x_tr = p_d[tr]
            y_tr = y_d[tr]
            vx = float(np.var(x_tr))
            if vx <= 1e-12:
                slope = 0.0
                intercept = float(np.mean(y_tr))
            else:
                slope = float(np.cov(x_tr, y_tr, bias=True)[0, 1] / vx)
                intercept = float(np.mean(y_tr) - slope * np.mean(x_tr))
            cal_pred[te] = slope * p_d[te] + intercept
        sq_errs.append((cal_pred - y_d) ** 2)

    if not sq_errs:
        return float("nan")
    return float(np.mean(np.concatenate(sq_errs, axis=0)))


# --------------------------------------------------------------------------- #
# Checkpoint Loader
# --------------------------------------------------------------------------- #


def load_flagship_backbone(
    ckpt_path: Path,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[PureSeqNextGenModel, NextGenRunSpec, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    r_spec = NextGenRunSpec.from_dict(ckpt["run_spec"])
    backbone = PureSeqNextGenModel(
        r_spec.architecture,
        r_spec.objective,
        max_seq_len=max(512, int(r_spec.max_seq_len)),
        gradient_checkpointing=False,
    )
    backbone.load_state_dict(ckpt["model_state_dict"], strict=True)
    if device.type == "cuda" and dtype == torch.bfloat16:
        for name, p in backbone.named_parameters():
            if p.ndim == 2 and not any(tok in name.lower() for tok in ("attnres_", "loop_step", "loop_gate", "mhc_")):
                p.data = p.data.to(dtype=torch.bfloat16)
    backbone.eval().to(device=device)
    backbone.requires_grad_(False)
    meta = {
        "epoch": int(ckpt.get("epoch", r_spec.max_epochs)),
        "global_step": int(ckpt.get("global_step", 0)),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "wall_sec": float(ckpt.get("wall_sec", 0.0)),
    }
    return backbone, r_spec, meta


# --------------------------------------------------------------------------- #
# Pillar 1: Open-Audit-Matched Three-Tier Holdout DDP Helper (`mlm_15` & `loo`)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def _evaluate_nextgen_open_audit_split_ddp(
    backbone: PureSeqNextGenModel,
    model_id: str,
    records: Sequence[Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 64,
    n_mlm15_draws: int = 16,
    n_loo_probes: int = 32,
    eval_seed: int = 20261203,
    max_calibration_positions: int = 65_536,
    calibration_context: Mapping[str, Any] | None = None,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, dict[str, Any]]:
    """DDP-sharded AA20-renormalized holdout split evaluator (`ar_exact` for causal AR; `mlm_15` + `loo` for MLM)."""
    ctx = resolve_eval_dist_context(rank, world_size)
    aa20_temps = (calibration_context or {}).get("aa20_temperatures") or {}
    max_res = int(backbone.max_seq_len)
    ac_ctx = _autocast_ctx(device, dtype)
    aa20_t = torch.arange(VOCAB_AA, dtype=torch.long, device=device)

    if backbone.is_causal:
        if not records:
            ar_summary: dict[str, Any] = _summarize_seq_bits([], [], readout_protocol="ar_aa20")
            return {"ar_exact": ar_summary}

        indexed = sorted(enumerate(records), key=lambda kv: len(kv[1].sequence))
        canon_batches = build_canonical_batches(len(indexed), batch_size)
        my_batches = stripe_canonical_batches(canon_batches, ctx.rank, ctx.world_size)
        local_ar_pairs: list[tuple[int, tuple[float, int, np.ndarray, np.ndarray]]] = []

        for cb in my_batches:
            chunk = [indexed[int(k)] for k in cb.indices]
            lens_b = [min(len(rec.sequence), max_res) for _, rec in chunk]
            max_t = max(lens_b)
            inp = torch.full((len(chunk), max_t), PAD_TOKEN_ID, dtype=torch.long, device=device)
            valid = torch.zeros((len(chunk), max_t), dtype=torch.bool, device=device)
            encs_b: list[np.ndarray] = []
            for row_i, ((_orig_i, rec), L_i) in enumerate(zip(chunk, lens_b)):
                enc = encode_aa_sequence(rec.sequence[:L_i])
                inp[row_i, 0] = BOS_TOKEN_ID
                if L_i > 1:
                    inp[row_i, 1:L_i] = torch.from_numpy(enc[:-1]).to(device=device, dtype=torch.long)
                valid[row_i, :L_i] = True
                encs_b.append(enc)
            with ac_ctx:
                logits = backbone(inp, valid, right_padded=True).float()
            for row_i, ((orig_i, _rec), L_i, enc) in enumerate(zip(chunk, lens_b, encs_b)):
                z20 = aa20_restricted_logits(logits[row_i, :L_i, :], aa20_t)
                y_np = enc.astype(np.int64, copy=False)
                y_t = torch.as_tensor(y_np, dtype=torch.long, device=device)
                ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                local_ar_pairs.append(
                    (
                        int(orig_i),
                        (
                            float(ce_bits.mean().item()),
                            int(L_i),
                            z20.detach().cpu().numpy(),
                            y_np,
                        ),
                    )
                )

        gathered_ar = gather_indexed_objects_to_rank0(local_ar_pairs, is_distributed=ctx.is_distributed)
        ar_summary_r0: dict[str, Any] | None = None
        if ctx.is_rank0:
            cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 17)
            seq_bits: list[float] = []
            seq_lens: list[int] = []
            per_seq_z: list[np.ndarray] = []
            per_seq_y: list[np.ndarray] = []
            for _orig_i, (bit_i, L_i, z_np, y_np) in gathered_ar:
                seq_bits.append(bit_i)
                seq_lens.append(L_i)
                per_seq_z.append(z_np)
                per_seq_y.append(y_np)
                cal_buf.add(z_np, y_np)
            z_cal, y_cal, w_cal = cal_buf.finalize()
            ar_summary_r0 = _summarize_seq_bits(
                seq_bits,
                seq_lens,
                logits_20=z_cal,
                targets_20=y_cal,
                weights=w_cal,
                records=records,
                per_seq_z20=per_seq_z,
                per_seq_y20=per_seq_y,
                transferred_temperature=aa20_temps.get("ar_exact"),
                readout_protocol="ar_aa20",
                seed_tag=f"{model_id}:ar_exact",
            )
        ar_summary = broadcast_object_from_rank0(ar_summary_r0, is_distributed=ctx.is_distributed)
        return {"ar_exact": ar_summary}

    # 1. MLM-15% across all `(draw, canonical_batch)` units so all 64 GPUs stay busy
    if not records or int(n_mlm15_draws) <= 0:
        mlm_summary: dict[str, Any] = _summarize_seq_bits([], [], readout_protocol="mlm_15_aa20")
    else:
        indexed = sorted(enumerate(records), key=lambda kv: len(kv[1].sequence))
        canon_batches = build_canonical_batches(len(indexed), batch_size)
        n_cb = len(canon_batches)
        local_mlm_units: list[tuple[int, list[tuple[int, float, int, np.ndarray, np.ndarray]]]] = []

        for draw in range(int(n_mlm15_draws)):
            for cb in canon_batches:
                flat_u = draw * n_cb + int(cb.batch_idx)
                if flat_u % ctx.world_size != ctx.rank:
                    continue
                chunk = [indexed[int(k)] for k in cb.indices]
                lens_b = [min(len(rec.sequence), max_res) for _, rec in chunk]
                max_t = max(lens_b)
                inp = torch.full((len(chunk), max_t), PAD_TOKEN_ID, dtype=torch.long, device=device)
                valid = torch.zeros((len(chunk), max_t), dtype=torch.bool, device=device)
                masks_b: list[np.ndarray] = []
                for row_i, ((orig_i, rec), L_i) in enumerate(zip(chunk, lens_b)):
                    enc = encode_aa_sequence(rec.sequence[:L_i])
                    t_ids = torch.from_numpy(enc).to(device=device, dtype=torch.long)
                    m_bool = deterministic_fixed_rate_mask(
                        orig_i, L_i, draw_idx=draw, mask_rate=0.15, eval_seed=eval_seed + 100
                    )
                    m_pos = np.flatnonzero(m_bool)
                    if len(m_pos) > 0:
                        t_ids[torch.as_tensor(m_pos, dtype=torch.long, device=device)] = MASK_TOKEN_ID
                    inp[row_i, :L_i] = t_ids
                    valid[row_i, :L_i] = True
                    masks_b.append(m_bool)
                with ac_ctx:
                    logits = backbone(inp, valid, right_padded=True).float()
                unit_rows: list[tuple[int, float, int, np.ndarray, np.ndarray]] = []
                for row_i, ((orig_i, rec), L_i, m_bool) in enumerate(zip(chunk, lens_b, masks_b)):
                    pos = np.flatnonzero(m_bool)
                    tok_idx = torch.as_tensor(pos, dtype=torch.long, device=device)
                    z20 = aa20_restricted_logits(logits[row_i].index_select(0, tok_idx), aa20_t)
                    y_np = np.asarray([AA20_INDEX[rec.sequence[int(p)]] for p in pos], dtype=np.int64)
                    y_t = torch.as_tensor(y_np, dtype=torch.long, device=device)
                    ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                    unit_rows.append(
                        (
                            int(orig_i),
                            float(ce_bits.mean().item()),
                            int(L_i),
                            z20.detach().cpu().numpy(),
                            y_np,
                        )
                    )
                local_mlm_units.append((flat_u, unit_rows))

        gathered_mlm = gather_indexed_objects_to_rank0(local_mlm_units, is_distributed=ctx.is_distributed)
        mlm_summary_r0: dict[str, Any] | None = None
        if ctx.is_rank0:
            n_recs = len(records)
            draw_bits_by_seq: list[list[float]] = [[] for _ in range(n_recs)]
            z_parts_by_seq: list[list[np.ndarray]] = [[] for _ in range(n_recs)]
            y_parts_by_seq: list[list[np.ndarray]] = [[] for _ in range(n_recs)]
            lens_by_seq = [min(len(r.sequence), max_res) for r in records]
            for _flat_u, unit_rows in gathered_mlm:
                for orig_i, d_bit, _L_i, z_np, y_np in unit_rows:
                    draw_bits_by_seq[orig_i].append(d_bit)
                    z_parts_by_seq[orig_i].append(z_np)
                    y_parts_by_seq[orig_i].append(y_np)

            cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 11)
            final_bits: list[float] = []
            per_seq_z: list[np.ndarray] = []
            per_seq_y: list[np.ndarray] = []
            for orig_i in range(n_recs):
                L_i = lens_by_seq[orig_i]
                final_bits.append(float(np.mean(draw_bits_by_seq[orig_i])))
                per_seq_z.append(np.concatenate(z_parts_by_seq[orig_i], axis=0))
                per_seq_y.append(np.concatenate(y_parts_by_seq[orig_i], axis=0))
                for z_np, y_np in zip(z_parts_by_seq[orig_i], y_parts_by_seq[orig_i]):
                    w_site = np.full(
                        len(y_np), float(L_i) / float(int(n_mlm15_draws) * len(y_np)), dtype=np.float64
                    )
                    cal_buf.add(z_np, y_np, weights=w_site)
            z_cal, y_cal, w_cal = cal_buf.finalize()
            mlm_summary_r0 = _summarize_seq_bits(
                final_bits,
                lens_by_seq,
                logits_20=z_cal,
                targets_20=y_cal,
                weights=w_cal,
                records=records,
                per_seq_z20=per_seq_z,
                per_seq_y20=per_seq_y,
                transferred_temperature=aa20_temps.get("mlm_15"),
                readout_protocol="mlm_15_aa20",
                seed_tag=f"{model_id}:mlm_15",
            )
            mlm_summary_r0["n_draws"] = int(n_mlm15_draws)
        mlm_summary = broadcast_object_from_rank0(mlm_summary_r0, is_distributed=ctx.is_distributed)

    # 2. LOO probes sharded across all ranks via LPT (`L^2` attention weighting)
    if not records or int(n_loo_probes) <= 0:
        loo_summary: dict[str, Any] = _summarize_seq_bits([], [], readout_protocol="loo_aa20")
    else:
        bs = max(1, int(batch_size))
        costs_loo = [float(min(len(rec.sequence), max_res) ** 2) for rec in records]
        my_loo_ids = lpt_partition_indices(costs_loo, ctx.rank, ctx.world_size)
        local_loo_pairs: list[tuple[int, tuple[float, int, np.ndarray, np.ndarray, int]]] = []

        for orig_i in my_loo_ids:
            rec = records[orig_i]
            L_i = min(len(rec.sequence), max_res)
            enc = encode_aa_sequence(rec.sequence[:L_i])
            probes = deterministic_loo_positions(
                orig_i, L_i, n_probes=n_loo_probes, eval_seed=eval_seed + 200
            )
            row = torch.from_numpy(enc).to(device=device, dtype=torch.long)
            site_bits: list[float] = []
            z_chunks: list[np.ndarray] = []
            y_chunks: list[np.ndarray] = []
            for start in range(0, len(probes), bs):
                chunk_p = probes[start : start + bs]
                b_inp = row.unsqueeze(0).repeat(len(chunk_p), 1)
                b_valid = torch.ones((len(chunk_p), L_i), dtype=torch.bool, device=device)
                for r_i, p in enumerate(chunk_p):
                    b_inp[r_i, int(p)] = MASK_TOKEN_ID
                with ac_ctx:
                    logits = backbone(b_inp, b_valid, right_padded=True).float()
                idx_rows = torch.arange(len(chunk_p), device=device)
                idx_cols = torch.as_tensor(chunk_p, dtype=torch.long, device=device)
                z20 = aa20_restricted_logits(logits[idx_rows, idx_cols, :], aa20_t)
                y_np = np.asarray([AA20_INDEX[rec.sequence[int(p)]] for p in chunk_p], dtype=np.int64)
                y_t = torch.as_tensor(y_np, dtype=torch.long, device=device)
                ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                site_bits.extend(ce_bits.detach().cpu().tolist())
                z_chunks.append(z20.detach().cpu().numpy())
                y_chunks.append(y_np)
            local_loo_pairs.append(
                (
                    int(orig_i),
                    (
                        float(np.mean(site_bits)),
                        int(L_i),
                        np.concatenate(z_chunks, axis=0),
                        np.concatenate(y_chunks, axis=0),
                        int(len(probes)),
                    ),
                )
            )

        gathered_loo = gather_indexed_objects_to_rank0(local_loo_pairs, is_distributed=ctx.is_distributed)
        loo_summary_r0: dict[str, Any] | None = None
        if ctx.is_rank0:
            cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 53)
            seq_bits: list[float] = []
            seq_lens: list[int] = []
            per_seq_z_loo: list[np.ndarray] = []
            per_seq_y_loo: list[np.ndarray] = []
            for _orig_i, (bit_i, L_i, z_cat, y_cat, n_p_i) in gathered_loo:
                seq_bits.append(bit_i)
                seq_lens.append(L_i)
                per_seq_z_loo.append(z_cat)
                per_seq_y_loo.append(y_cat)
                w_seq = np.full(len(y_cat), float(L_i) / float(n_p_i), dtype=np.float64)
                cal_buf.add(z_cat, y_cat, weights=w_seq)
            z_cal, y_cal, w_cal = cal_buf.finalize()
            loo_summary_r0 = _summarize_seq_bits(
                seq_bits,
                seq_lens,
                logits_20=z_cal,
                targets_20=y_cal,
                weights=w_cal,
                records=records,
                per_seq_z20=per_seq_z_loo,
                per_seq_y20=per_seq_y_loo,
                transferred_temperature=aa20_temps.get("loo"),
                readout_protocol="loo_aa20",
                seed_tag=f"{model_id}:loo",
            )
            loo_summary_r0["n_probes_per_seq"] = int(n_loo_probes)
        loo_summary = broadcast_object_from_rank0(loo_summary_r0, is_distributed=ctx.is_distributed)

    return {"mlm_15": mlm_summary, "loo": loo_summary}


# --------------------------------------------------------------------------- #
# Pillar 2B: MegaScale Cross-Family Frozen-Representation Ridge Probe (`R`)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_megascale_cross_family_ridge(
    model: PureSeqNextGenModel,
    ms_payload: Mapping[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 128,
    max_variants_per_domain: int = 0,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Strict cross-family frozen-representation (`R`) probe on MegaScale stability.

    Fits 5-fold domain-grouped SVD Ridge exclusively on `seen_pool_natural` domains using frozen
    final-layer (`norm_f`) mutant-minus-wildtype residue delta features `h_mut[pos] - h_wt[pos]`,
    and evaluates zero-shot transfer onto held-out `unseen_fold_natural` and `de_novo_design` domains.
    """
    ctx = resolve_eval_dist_context(rank, world_size)
    t0 = time.perf_counter()
    domains = list(ms_payload.get("domains") or [])
    if not domains:
        return {"status": "unavailable"}

    ac_ctx = _autocast_ctx(device, dtype)

    def _extract_readout_batch(seq_arrs: Sequence[np.ndarray]) -> list[np.ndarray]:
        out_h: list[np.ndarray] = [None] * len(seq_arrs)  # type: ignore[list-item]
        order = sorted(range(len(seq_arrs)), key=lambda i: int(seq_arrs[i].size))
        for s0 in range(0, len(order), max(1, int(batch_size))):
            idxs = order[s0 : s0 + int(batch_size)]
            lens = [int(seq_arrs[i].size) for i in idxs]
            max_l = max(lens)
            if model.is_causal:
                pad_l = ((max_l + 1 + 15) // 16) * 16
                inp = torch.full((len(idxs), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
                val = torch.zeros((len(idxs), pad_l), dtype=torch.bool, device=device)
                for r_i, orig_i in enumerate(idxs):
                    arr = seq_arrs[orig_i]
                    ln = int(arr.size)
                    inp[r_i, 0] = BOS_TOKEN_ID
                    inp[r_i, 1 : 1 + ln] = torch.from_numpy(arr).to(device=device, dtype=torch.long)
                    val[r_i, : 1 + ln] = True
                with ac_ctx:
                    _, h_f = model.forward_with_readout(inp, val, right_padded=True)
                h_np = h_f.float().cpu().numpy()
                for r_i, orig_i in enumerate(idxs):
                    out_h[orig_i] = h_np[r_i, 1 : 1 + lens[r_i]]
            else:
                pad_l = ((max_l + 15) // 16) * 16
                inp = torch.full((len(idxs), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
                val = torch.zeros((len(idxs), pad_l), dtype=torch.bool, device=device)
                for r_i, orig_i in enumerate(idxs):
                    arr = seq_arrs[orig_i]
                    ln = int(arr.size)
                    inp[r_i, :ln] = torch.from_numpy(arr).to(device=device, dtype=torch.long)
                    val[r_i, :ln] = True
                with ac_ctx:
                    _, h_f = model.forward_with_readout(inp, val, right_padded=True)
                h_np = h_f.float().cpu().numpy()
                for r_i, orig_i in enumerate(idxs):
                    out_h[orig_i] = h_np[r_i, : lens[r_i]]
        return out_h

    def _collect_stratum(stratum_names: tuple[str, ...]) -> dict[str, Any]:
        sel_doms = [d for d in domains if str(d.get("stratum")) in stratum_names]
        costs = [
            float(len(d.get("variants") or []) * len(str(d.get("wildtype") or "")))
            for d in sel_doms
        ]
        my_dom_ids = lpt_partition_indices(costs, ctx.rank, ctx.world_size)
        local_rows: list[
            tuple[int, tuple[np.ndarray, np.ndarray, str, np.ndarray, np.ndarray]]
        ] = []

        for d_idx in my_dom_ids:
            dom = sel_doms[d_idx]
            wt_str = str(dom["wildtype"]).strip().upper()
            if not wt_str or any(ch not in AA_TO_IDX for ch in wt_str) or len(wt_str) > model.max_seq_len:
                continue
            wt_enc = encode_aa_sequence(wt_str)
            vars_raw = list(dom.get("variants") or [])
            if max_variants_per_domain > 0 and len(vars_raw) > max_variants_per_domain:
                stride = max(1, len(vars_raw) // int(max_variants_per_domain))
                vars_raw = vars_raw[::stride][: int(max_variants_per_domain)]
            if len(vars_raw) < 4:
                continue

            mut_seqs: list[np.ndarray] = []
            pos_l: list[int] = []
            y_l: list[float] = []
            for v in vars_raw:
                p_i = int(v[0])
                m_ch = str(v[2])
                if 0 <= p_i < len(wt_enc) and m_ch in AA_TO_IDX:
                    mc = wt_enc.copy()
                    mc[p_i] = AA_TO_IDX[m_ch]
                    mut_seqs.append(mc)
                    pos_l.append(p_i)
                    y_l.append(float(v[3]))
            if len(mut_seqs) < 4:
                continue

            all_h = _extract_readout_batch([wt_enc] + mut_seqs)
            wt_h = all_h[0]
            delta_mat = np.stack([all_h[k + 1][pos_l[k]] - wt_h[pos_l[k]] for k in range(len(mut_seqs))], axis=0)
            d_name = str(dom.get("name", f"ms_{d_idx}"))
            local_rows.append(
                (
                    int(d_idx),
                    (
                        delta_mat,
                        np.asarray(y_l, dtype=np.float64),
                        d_name,
                        np.full(len(mut_seqs), d_idx, dtype=np.int64),
                        np.asarray(pos_l, dtype=np.int64),
                    ),
                )
            )

        merged = gather_indexed_objects_to_rank0(local_rows, is_distributed=ctx.is_distributed)
        if not merged:
            return {"n_domains": 0}
        feats = [p[0] for _, p in merged]
        ys = [p[1] for _, p in merged]
        dom_ids: list[str] = []
        for _, p in merged:
            dom_ids.extend([p[2]] * int(p[1].size))
        dom_int = [p[3] for _, p in merged]
        sites = [p[4] for _, p in merged]
        return {
            "n_domains": len(feats),
            "X": np.concatenate(feats, axis=0),
            "y": np.concatenate(ys, axis=0),
            "dom_names": dom_ids,
            "groups": np.concatenate(dom_int, axis=0),
            "sites": np.concatenate(sites, axis=0),
        }

    tr_pack = _collect_stratum(("seen_pool_natural",))
    has_enough_seen = bool(
        broadcast_object_from_rank0(
            tr_pack.get("n_domains", 0) >= 2 if ctx.is_rank0 else False,
            is_distributed=ctx.is_distributed,
        )
    )
    if not has_enough_seen:
        return {"status": "insufficient_seen_domains"}

    te_packs = {
        s_tag: _collect_stratum((s_tag,))
        for s_tag in ("unseen_fold_natural", "de_novo_design")
    }

    out_res: dict[str, Any] | None = None
    if ctx.is_rank0:
        n_cv = min(5, int(len(set(tr_pack["groups"].tolist()))))
        fit = fit_ridge_svd_cv(
            tr_pack["X"],
            tr_pack["y"],
            tr_pack["groups"],
            lambdas=DEFAULT_RIDGE_LAMBDAS,
            n_cv_folds=max(2, n_cv),
            device=device,
        )
        w_vec = fit["weights"]
        b_val = float(fit["intercept"])

        out_strata: dict[str, Any] = {}
        for s_tag in ("unseen_fold_natural", "de_novo_design"):
            te_pack = te_packs[s_tag]
            if te_pack.get("n_domains", 0) == 0:
                continue
            preds = te_pack["X"].astype(np.float64) @ w_vec + b_val
            y_te = te_pack["y"]
            d_names = np.asarray(te_pack["dom_names"])
            per_dom_rho: dict[str, float] = {}
            for dn in sorted(set(d_names.tolist())):
                m_dn = d_names == dn
                if int(m_dn.sum()) >= 4:
                    per_dom_rho[dn] = _safe_spearman(preds[m_dn], y_te[m_dn])
            boot = _group_bootstrap_ci(per_dom_rho, n_bootstrap=2000)
            trans_mse = float(np.mean((preds - y_te) ** 2))
            cal_mse = _site_crossfit_calibrated_mse(preds, y_te, te_pack["dom_names"], te_pack["sites"])
            out_strata[s_tag] = {
                "n_domains": int(te_pack["n_domains"]),
                "n_variants": int(y_te.size),
                "mean_spearman": boot["group_mean"],
                "spearman_ci95": boot["ci95"],
                "transfer_mse": trans_mse,
                "transfer_r2": _safe_r2(y_te, preds),
                "calibrated_mse": cal_mse,
            }

        out_res = {
            "readout_type": "frozen_representation_ridge_R",
            "train_stratum": "seen_pool_natural",
            "n_train_domains": int(tr_pack["n_domains"]),
            "n_train_variants": int(tr_pack["y"].size),
            "selected_lambda": float(fit.get("best_lambda", 1.0)),
            "by_test_stratum": out_strata,
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
    return broadcast_object_from_rank0(out_res, is_distributed=ctx.is_distributed)


# --------------------------------------------------------------------------- #
# Pillar 3: Domainome (Beltran & Lehner 2025) Zero-Shot (`M`) & Ridge (`R`)
# --------------------------------------------------------------------------- #


def load_domainome_domains(
    cohort_json: Path | None = None,
    raw_zip: Path | None = None,
    *,
    max_domains: int = 0,
    max_variants_per_domain: int = 0,
) -> list[dict[str, Any]]:
    """Load Domainome domains from canonical 96-group `cohort.json` or raw Zenodo `.txt.zip`."""
    domains: list[dict[str, Any]] = []
    if cohort_json is not None and cohort_json.is_file():
        doc = json.loads(cohort_json.read_text(encoding="utf-8"))
        for dom in doc.get("domains", []):
            wt = str(dom["wildtype"]).strip().upper()
            if not wt or any(ch not in AA_TO_IDX for ch in wt):
                continue
            vars_clean: list[tuple[int, str, float]] = []
            for v in dom.get("variants", []):
                pos0 = int(v["position"]) - 1
                mut_aa = str(v["mutant"]).strip().upper()
                tgt = float(v["target"])
                if 0 <= pos0 < len(wt) and mut_aa in AA_TO_IDX and mut_aa != wt[pos0] and math.isfinite(tgt):
                    vars_clean.append((pos0, mut_aa, tgt))
            if max_variants_per_domain > 0 and len(vars_clean) > max_variants_per_domain:
                stride = max(1, len(vars_clean) // int(max_variants_per_domain))
                vars_clean = vars_clean[::stride][: int(max_variants_per_domain)]
            if len(vars_clean) >= 4:
                domains.append(
                    {
                        "name": str(dom["name"]),
                        "group": str(dom.get("group") or dom.get("pfam") or dom["name"]),
                        "wildtype": wt,
                        "variants": vars_clean,
                    }
                )
    elif raw_zip is not None and raw_zip.is_file():
        by_dom: dict[str, dict[str, Any]] = {}
        with zipfile.ZipFile(raw_zip, "r") as zf:
            member = zf.namelist()[0]
            with zf.open(member, "r") as raw_fh:
                reader = csv.DictReader(io.TextIOWrapper(raw_fh, encoding="utf-8"), delimiter="\t")
                for row in reader:
                    if str(row.get("STOP", "")).strip().upper() in ("TRUE", "1", "T"):
                        continue
                    dom_id = str(row["domain_ID"]).strip()
                    mut_aa = str(row["mut_aa"]).strip().upper()
                    wt_aa = str(row["wt_aa"]).strip().upper()
                    if mut_aa not in AA_TO_IDX or wt_aa not in AA_TO_IDX or mut_aa == wt_aa:
                        continue
                    try:
                        nf = float(row["normalized_fitness"])
                        pos_parent = int(float(row["position"]))
                        dom_start = int(dom_id.rsplit("_", 1)[-1])
                    except Exception:
                        continue
                    if not math.isfinite(nf):
                        continue
                    pos0 = pos_parent - dom_start
                    seq_mut = str(row["aa_seq"]).strip().upper()
                    if not (0 <= pos0 < len(seq_mut)) or any(ch not in AA_TO_IDX for ch in seq_mut):
                        continue
                    wt_seq = seq_mut[:pos0] + wt_aa + seq_mut[pos0 + 1 :]
                    ent = by_dom.get(dom_id)
                    if ent is None:
                        parts = dom_id.split("_")
                        pfam_grp = parts[1] if len(parts) >= 3 else str(row.get("uniprot_ID") or dom_id)
                        ent = {"name": dom_id, "group": pfam_grp, "wildtype": wt_seq, "variants": []}
                        by_dom[dom_id] = ent
                    if ent["wildtype"] == wt_seq:
                        ent["variants"].append((pos0, mut_aa, nf))
        for dom_id in sorted(by_dom):
            ent = by_dom[dom_id]
            vs = ent["variants"]
            if max_variants_per_domain > 0 and len(vs) > max_variants_per_domain:
                stride = max(1, len(vs) // int(max_variants_per_domain))
                vs = vs[::stride][: int(max_variants_per_domain)]
            if len(vs) >= 4:
                ent["variants"] = vs
                domains.append(ent)

    if max_domains > 0:
        domains = domains[: int(max_domains)]
    return domains


@torch.no_grad()
def evaluate_domainome_pillar(
    model: PureSeqNextGenModel,
    domains: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 256,
    eval_ridge_probe: bool = True,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate BOTH zero-shot masked-marginal (`M`) and 5-fold cross-family Ridge (`R`) on Domainome."""
    ctx = resolve_eval_dist_context(rank, world_size)
    t0 = time.perf_counter()
    valid_doms = [d for d in domains if len(str(d["wildtype"])) <= model.max_seq_len]
    if not valid_doms:
        return {"status": "unavailable", "n_domains": 0}

    ac_ctx = _autocast_ctx(device, dtype)

    # 1. Zero-shot likelihood ranking (`M` readout: exact causal delta log-p for AR; masked-marginal for MLM)
    zs_scores_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    dom_names_all: list[str] = []
    group_names_all: list[str] = []
    sites_all: list[np.ndarray] = []
    zs_rho_by_dom: dict[str, float] = {}
    zs_rhos_by_group: dict[str, list[float]] = {}

    if model.is_causal:
        zs_readout_type = "zero_shot_exact_delta_logp_M"
        prec = "bf16" if dtype == torch.bfloat16 else "fp32"
        costs_zs = [
            float((1 + len(d["variants"])) * len(str(d["wildtype"])))
            for d in valid_doms
        ]
        my_zs_ids = lpt_partition_indices(costs_zs, ctx.rank, ctx.world_size)
        local_zs_pairs: list[tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
        for d_i in my_zs_ids:
            dom = valid_doms[d_i]
            wt_enc = encode_aa_sequence(str(dom["wildtype"]))
            vars_d = dom["variants"]
            n_var = len(vars_d)
            all_seqs = np.repeat(wt_enc[None, :], n_var + 1, axis=0)
            y_d = np.empty(n_var, dtype=np.float64)
            s_d = np.empty(n_var, dtype=np.int64)
            for v_k, (p0, mut_ch, tgt) in enumerate(vars_d):
                p_int = int(p0)
                all_seqs[1 + v_k, p_int] = AA_TO_IDX[str(mut_ch)]
                y_d[v_k] = float(tgt)
                s_d[v_k] = p_int
            nlls = _score_ar_sequences_nll_sum(
                model, all_seqs, batch_size=batch_size, precision=prec
            )
            zs_d = (nlls[0] - nlls[1:]).astype(np.float64, copy=False)
            local_zs_pairs.append((int(d_i), (zs_d, y_d, s_d)))

        for d_i, (zs_d, y_d, s_d) in gather_indexed_objects(
            local_zs_pairs, is_distributed=ctx.is_distributed
        ):
            dom = valid_doms[d_i]
            d_name = str(dom["name"])
            g_name = str(dom["group"])
            rho_d = _safe_spearman(zs_d, y_d)
            zs_rho_by_dom[d_name] = rho_d
            zs_rhos_by_group.setdefault(g_name, []).append(rho_d)
            zs_scores_all.append(zs_d)
            targets_all.append(y_d)
            sites_all.append(s_d)
            dom_names_all.extend([d_name] * len(y_d))
            group_names_all.extend([g_name] * len(y_d))
    else:
        zs_readout_type = "zero_shot_masked_marginal_M"
        site_jobs: list[tuple[int, int, np.ndarray]] = []
        for d_i, dom in enumerate(valid_doms):
            wt_enc = encode_aa_sequence(str(dom["wildtype"]))
            uniq_pos = sorted({int(v[0]) for v in dom["variants"]})
            for p0 in uniq_pos:
                masked = wt_enc.copy()
                masked[p0] = MASK_TOKEN_ID
                site_jobs.append((d_i, p0, masked))

        order_sj = sorted(range(len(site_jobs)), key=lambda i: int(site_jobs[i][2].size))
        all_sj_batches = build_canonical_batches(len(order_sj), batch_size, order_idx=order_sj)
        my_sj_batches = stripe_canonical_batches(all_sj_batches, ctx.rank, ctx.world_size)
        local_sj_pairs: list[tuple[int, np.ndarray]] = []
        for cb in my_sj_batches:
            b_idx = cb.indices.tolist()
            lens = [int(site_jobs[i][2].size) for i in b_idx]
            pad_l = ((max(lens) + 15) // 16) * 16
            inp = torch.full((len(b_idx), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
            val = torch.zeros((len(b_idx), pad_l), dtype=torch.bool, device=device)
            for r_i, j_i in enumerate(b_idx):
                arr = site_jobs[j_i][2]
                ln = int(arr.size)
                inp[r_i, :ln] = torch.from_numpy(arr).to(device=device, dtype=torch.long)
                val[r_i, :ln] = True
            with ac_ctx:
                logits = model(inp, val, right_padded=True)
            lp_batch = F.log_softmax(logits.float()[..., :VOCAB_AA], dim=-1).cpu().numpy()
            for r_i, j_i in enumerate(b_idx):
                _d_i, p0, _ = site_jobs[j_i]
                local_sj_pairs.append((int(j_i), lp_batch[r_i, p0]))

        site_logprobs: dict[tuple[int, int], np.ndarray] = {}
        for j_i, lp_vec in gather_indexed_objects(local_sj_pairs, is_distributed=ctx.is_distributed):
            d_i, p0, _ = site_jobs[j_i]
            site_logprobs[(d_i, p0)] = lp_vec

        for d_i, dom in enumerate(valid_doms):
            wt_str = str(dom["wildtype"])
            d_name = str(dom["name"])
            g_name = str(dom["group"])
            zs_d = np.empty(len(dom["variants"]), dtype=np.float64)
            y_d = np.empty(len(dom["variants"]), dtype=np.float64)
            s_d = np.empty(len(dom["variants"]), dtype=np.int64)
            for v_k, (p0, mut_ch, tgt) in enumerate(dom["variants"]):
                lp_vec = site_logprobs[(d_i, int(p0))]
                wt_idx = AA_TO_IDX[wt_str[int(p0)]]
                mut_idx = AA_TO_IDX[str(mut_ch)]
                zs_d[v_k] = float(lp_vec[mut_idx] - lp_vec[wt_idx])
                y_d[v_k] = float(tgt)
                s_d[v_k] = int(p0)
            rho_d = _safe_spearman(zs_d, y_d)
            zs_rho_by_dom[d_name] = rho_d
            zs_rhos_by_group.setdefault(g_name, []).append(rho_d)
            zs_scores_all.append(zs_d)
            targets_all.append(y_d)
            sites_all.append(s_d)
            dom_names_all.extend([d_name] * len(y_d))
            group_names_all.extend([g_name] * len(y_d))

    n_uniq_groups = len({g for g, vals in zs_rhos_by_group.items() if any(math.isfinite(x) for x in vals)})

    # 2. Frozen-representation 5-fold family-grouped out-of-fold SVD Ridge (`R` readout)
    oof_pred: np.ndarray | None = None
    n_outer = 0
    if eval_ridge_probe and n_uniq_groups >= 3:
        costs_dom = [
            float((1 + len(d["variants"])) * len(str(d["wildtype"])))
            for d in valid_doms
        ]
        my_dom_ids = lpt_partition_indices(costs_dom, ctx.rank, ctx.world_size)
        local_delta_pairs: list[tuple[int, np.ndarray]] = []
        for d_i in my_dom_ids:
            dom = valid_doms[d_i]
            wt_enc = encode_aa_sequence(str(dom["wildtype"]))
            seqs_dom: list[np.ndarray] = [wt_enc]
            pos_dom: list[int] = []
            for p0, mut_ch, _ in dom["variants"]:
                mc = wt_enc.copy()
                mc[int(p0)] = AA_TO_IDX[str(mut_ch)]
                seqs_dom.append(mc)
                pos_dom.append(int(p0))

            ln = int(wt_enc.size)
            h_list: list[np.ndarray] = []
            if model.is_causal:
                pad_l = ((ln + 1 + 15) // 16) * 16
                for b0 in range(0, len(seqs_dom), max(1, int(batch_size))):
                    chunk = seqs_dom[b0 : b0 + int(batch_size)]
                    inp = torch.full((len(chunk), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
                    val = torch.zeros((len(chunk), pad_l), dtype=torch.bool, device=device)
                    val[:, : 1 + ln] = True
                    mat_np = np.stack(chunk, axis=0)
                    inp[:, 0] = BOS_TOKEN_ID
                    inp[:, 1 : 1 + ln] = torch.from_numpy(mat_np).to(device=device, dtype=torch.long)
                    with ac_ctx:
                        _, h_f = model.forward_with_readout(inp, val, right_padded=True)
                    h_list.append(h_f[:, 1 : 1 + ln, :].float().cpu().numpy())
            else:
                pad_l = ((ln + 15) // 16) * 16
                for b0 in range(0, len(seqs_dom), max(1, int(batch_size))):
                    chunk = seqs_dom[b0 : b0 + int(batch_size)]
                    inp = torch.full((len(chunk), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
                    val = torch.zeros((len(chunk), pad_l), dtype=torch.bool, device=device)
                    val[:, :ln] = True
                    mat_np = np.stack(chunk, axis=0)
                    inp[:, :ln] = torch.from_numpy(mat_np).to(device=device, dtype=torch.long)
                    with ac_ctx:
                        _, h_f = model.forward_with_readout(inp, val, right_padded=True)
                    h_list.append(h_f[:, :ln, :].float().cpu().numpy())
            h_all = np.concatenate(h_list, axis=0)
            wt_h = h_all[0]
            mut_h = h_all[1:]
            idx_v = np.arange(len(pos_dom))
            pos_arr = np.asarray(pos_dom, dtype=np.int64)
            local_delta_pairs.append((int(d_i), mut_h[idx_v, pos_arr, :] - wt_h[pos_arr, :]))

        delta_blocks = [
            blk for _, blk in gather_indexed_objects(local_delta_pairs, is_distributed=ctx.is_distributed)
        ]
        x_mat = np.concatenate(delta_blocks, axis=0)
        y_vec = np.concatenate(targets_all, axis=0)
        uniq_groups = sorted(set(group_names_all))
        n_outer = min(5, len(uniq_groups))
        grp_to_fold = {g: i % n_outer for i, g in enumerate(uniq_groups)}
        outer_fold = np.asarray([grp_to_fold[g] for g in group_names_all], dtype=np.int64)
        grp_idx_map = {g: idx for idx, g in enumerate(uniq_groups)}
        grp_int = np.asarray([grp_idx_map[g] for g in group_names_all], dtype=np.int64)

        local_fold_preds: list[tuple[int, np.ndarray]] = []
        for f_i in range(n_outer):
            if f_i % ctx.world_size != ctx.rank:
                continue
            te = outer_fold == f_i
            tr = ~te
            n_inner = min(5, len(set(grp_int[tr].tolist())))
            fit = fit_ridge_svd_cv(
                x_mat[tr],
                y_vec[tr],
                grp_int[tr],
                lambdas=DEFAULT_RIDGE_LAMBDAS,
                n_cv_folds=max(2, n_inner),
                device=device,
            )
            local_fold_preds.append(
                (f_i, x_mat[te].astype(np.float64) @ fit["weights"] + float(fit["intercept"]))
            )
        oof_pred = np.empty_like(y_vec)
        for f_i, pred_te in gather_indexed_objects(local_fold_preds, is_distributed=ctx.is_distributed):
            oof_pred[outer_fold == f_i] = pred_te

    out_dm: dict[str, Any] | None = None
    if ctx.is_rank0:
        zs_group_boot = _group_bootstrap_ci(zs_rhos_by_group, n_bootstrap=2000)
        zs_summary = {
            "readout_type": zs_readout_type,
            "n_domains": len(valid_doms),
            "n_family_groups": zs_group_boot["n_groups"],
            "n_variants": int(sum(len(y) for y in targets_all)),
            "domain_mean_spearman": _safe_mean(list(zs_rho_by_dom.values())),
            "group_mean_spearman": zs_group_boot["group_mean"],
            "group_spearman_ci95": zs_group_boot["ci95"],
        }

        ridge_summary: dict[str, Any] | None = None
        if oof_pred is not None:
            y_vec_r = np.concatenate(targets_all, axis=0)
            s_vec_r = np.concatenate(sites_all, axis=0)
            dom_arr = np.asarray(dom_names_all)
            grp_of_dom = {str(d["name"]): str(d["group"]) for d in valid_doms}
            r_rho_by_dom: dict[str, float] = {}
            r_rhos_by_group: dict[str, list[float]] = {}
            for dn in sorted(set(dom_names_all)):
                m_dn = dom_arr == dn
                rho_r = _safe_spearman(oof_pred[m_dn], y_vec_r[m_dn])
                r_rho_by_dom[dn] = rho_r
                r_rhos_by_group.setdefault(grp_of_dom[dn], []).append(rho_r)

            r_boot = _group_bootstrap_ci(r_rhos_by_group, n_bootstrap=2000)
            trans_mse = float(np.mean((oof_pred - y_vec_r) ** 2))
            cal_mse = _site_crossfit_calibrated_mse(oof_pred, y_vec_r, dom_names_all, s_vec_r)
            ridge_summary = {
                "readout_type": "frozen_representation_oof_family_ridge_R",
                "n_outer_family_folds": n_outer,
                "n_domains": len(valid_doms),
                "n_family_groups": r_boot["n_groups"],
                "n_variants": int(y_vec_r.size),
                "domain_mean_spearman": _safe_mean(list(r_rho_by_dom.values())),
                "group_mean_spearman": r_boot["group_mean"],
                "group_spearman_ci95": r_boot["ci95"],
                "transfer_mse": trans_mse,
                "transfer_r2": _safe_r2(y_vec_r, oof_pred),
                "calibrated_mse": cal_mse,
            }

        out_dm = {
            "endpoint": "Beltran & Lehner 2025 Human Domainome 1.0 cellular abundance (aPCA normalized_fitness)",
            "zero_shot_likelihood_ranking": zs_summary,
            "frozen_representation_cross_family_ridge": ridge_summary,
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
    return broadcast_object_from_rank0(out_dm, is_distributed=ctx.is_distributed)


# --------------------------------------------------------------------------- #
# Pillar 4: Full 217-Assay ProteinGym DMS Benchmark (Centered 512 Windows)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_full_217_proteingym(
    model: PureSeqNextGenModel,
    *,
    dms_ref_csv: Path | None,
    dms_dir: Path | None,
    bundle_pg: Mapping[str, Any] | None,
    device: torch.device,
    objective: str = "mlm_15",
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 128,
    max_assays: int = 0,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate all 217 ProteinGym DMS substitution assays using centered 512-AA context windows."""
    ctx = resolve_eval_dist_context(rank, world_size)
    t0 = time.perf_counter()
    eff_obj = "ar" if model.is_causal else str(objective)
    if dms_ref_csv is None or dms_dir is None or (not dms_ref_csv.is_file()) or (not dms_dir.is_dir()):
        if bundle_pg is not None:
            res = evaluate_proteingym_substitutions(
                model,
                bundle_pg,
                objective=eff_obj,
                milestone_only=False,
                batch_size=batch_size,
                precision="bf16" if dtype == torch.bfloat16 else "fp32",
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            return {"mode": "bundle_proteingym", **res, "wall_sec": round(time.perf_counter() - t0, 2)}
        return {"status": "unavailable"}

    ac_ctx = _autocast_ctx(device, dtype)
    max_win = int(model.max_seq_len)
    with dms_ref_csv.open("r", encoding="utf-8") as ref_fh:
        ref_rows = list(csv.DictReader(ref_fh))
    if max_assays > 0:
        ref_rows = ref_rows[: int(max_assays)]

    bundle_strata: dict[str, str] = {}
    if isinstance(bundle_pg, Mapping):
        for a_row in bundle_pg.get("assays", []):
            aid = str(a_row.get("assay_id") or a_row.get("DMS_id") or "")
            if aid and a_row.get("stratum"):
                bundle_strata[aid] = str(a_row["stratum"])

    costs: list[float] = []
    for row in ref_rows:
        fname = str(row["DMS_filename"]).strip()
        wt_seq = str(row["target_seq"]).strip().upper()
        csv_p = dms_dir / fname
        if not csv_p.is_file() or not wt_seq:
            costs.append(0.0)
        else:
            win_len = min(len(wt_seq), max_win)
            est_pos = min(len(wt_seq), max(16, int(csv_p.stat().st_size // 24)))
            costs.append(float(est_pos) * float(win_len * win_len))

    my_row_indices = lpt_partition_indices(costs, ctx.rank, ctx.world_size)
    local_assays: list[tuple[int, tuple[dict[str, Any], str, str, str, str, float]]] = []

    for row_idx in my_row_indices:
        row = ref_rows[row_idx]
        dms_id = str(row["DMS_id"]).strip()
        fname = str(row["DMS_filename"]).strip()
        wt_seq = str(row["target_seq"]).strip().upper()
        csv_p = dms_dir / fname
        if not csv_p.is_file() or not wt_seq or any(ch not in AA_TO_IDX for ch in wt_seq):
            continue

        parsed_muts: list[tuple[list[tuple[int, int, int]], float]] = []
        needed_positions: set[int] = set()
        seq_len = len(wt_seq)

        with csv_p.open("r", encoding="utf-8") as fh:
            for m_row in csv.DictReader(fh):
                m_str = str(m_row.get("mutant", "")).strip()
                sc_str = str(m_row.get("DMS_score", "")).strip()
                if not m_str or not sc_str:
                    continue
                try:
                    y_val = float(sc_str)
                except ValueError:
                    continue
                if not math.isfinite(y_val):
                    continue
                edits: list[tuple[int, int, int]] = []
                ok = True
                for part in m_str.split(":"):
                    part = part.strip()
                    if len(part) < 3:
                        ok = False
                        break
                    wt_ch, mut_ch = part[0].upper(), part[-1].upper()
                    try:
                        pos0 = int(part[1:-1]) - 1
                    except ValueError:
                        ok = False
                        break
                    if (
                        not (0 <= pos0 < seq_len)
                        or wt_seq[pos0] != wt_ch
                        or mut_ch not in AA_TO_IDX
                    ):
                        ok = False
                        break
                    edits.append((pos0, AA_TO_IDX[wt_ch], AA_TO_IDX[mut_ch]))
                if ok and edits:
                    for p0, _, _ in edits:
                        needed_positions.add(p0)
                    parsed_muts.append((edits, y_val))

        if len(parsed_muts) < 5 or not needed_positions:
            continue

        wt_enc = encode_aa_sequence(wt_seq)
        win_len = min(seq_len, max_win)

        if model.is_causal:
            prec = "bf16" if dtype == torch.bfloat16 else "fp32"
            preds = np.zeros(len(parsed_muts), dtype=np.float64)
            ys = np.empty(len(parsed_muts), dtype=np.float64)
            # Group mutants (or per-edit terms for ultra-wide multi-mutants) by window start `w_start`
            by_w_start: dict[int, list[tuple[int, list[tuple[int, int, int]]]]] = {}
            for idx_m, (edits, y_val) in enumerate(parsed_muts):
                ys[idx_m] = y_val
                if seq_len <= max_win:
                    by_w_start.setdefault(0, []).append((idx_m, edits))
                else:
                    p_min = min(p0 for p0, _, _ in edits)
                    p_max = max(p0 for p0, _, _ in edits)
                    if (p_max - p_min) < win_len:
                        center_p = (p_min + p_max) // 2
                        lo_w = max(0, p_max - win_len + 1)
                        hi_w = min(p_min, seq_len - win_len)
                        w_start = min(max(center_p - win_len // 2, lo_w), hi_w)
                        by_w_start.setdefault(w_start, []).append((idx_m, edits))
                    else:
                        for e_one in edits:
                            p0 = e_one[0]
                            w_start = min(max(0, p0 - max_win // 2), seq_len - max_win)
                            by_w_start.setdefault(w_start, []).append((idx_m, [e_one]))

            for w_start, group_items in sorted(by_w_start.items()):
                wt_win = wt_enc[w_start : w_start + win_len]
                batch_seqs = np.repeat(wt_win[None, :], 1 + len(group_items), axis=0)
                for k_i, (_idx_m, loc_edits) in enumerate(group_items):
                    for p0, _wt_i, mut_i in loc_edits:
                        batch_seqs[1 + k_i, p0 - w_start] = mut_i
                nlls = _score_ar_sequences_nll_sum(
                    model, batch_seqs, batch_size=batch_size, precision=prec
                )
                wt_nll = float(nlls[0])
                for k_i, (idx_m, _loc_edits) in enumerate(group_items):
                    preds[idx_m] += wt_nll - float(nlls[1 + k_i])
        else:
            sorted_pos = sorted(needed_positions)
            pad_l = ((win_len + 15) // 16) * 16

            pos_logprobs: dict[int, np.ndarray] = {}
            for s0 in range(0, len(sorted_pos), max(1, int(batch_size))):
                p_chunk = sorted_pos[s0 : s0 + int(batch_size)]
                inp = torch.full((len(p_chunk), pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device)
                val = torch.zeros((len(p_chunk), pad_l), dtype=torch.bool, device=device)
                local_offsets: list[int] = []
                for r_i, p0 in enumerate(p_chunk):
                    if seq_len <= max_win:
                        w_start = 0
                    else:
                        w_start = min(max(0, p0 - max_win // 2), seq_len - max_win)
                    sub = wt_enc[w_start : w_start + win_len].copy()
                    loc_p = p0 - w_start
                    sub[loc_p] = MASK_TOKEN_ID
                    inp[r_i, :win_len] = torch.from_numpy(sub).to(device=device, dtype=torch.long)
                    val[r_i, :win_len] = True
                    local_offsets.append(loc_p)
                with ac_ctx:
                    logits = model(inp, val, right_padded=True)
                lp_np = F.log_softmax(logits.float()[..., :VOCAB_AA], dim=-1).cpu().numpy()
                for r_i, p0 in enumerate(p_chunk):
                    pos_logprobs[p0] = lp_np[r_i, local_offsets[r_i]]

            preds = np.empty(len(parsed_muts), dtype=np.float64)
            ys = np.empty(len(parsed_muts), dtype=np.float64)
            for idx_m, (edits, y_val) in enumerate(parsed_muts):
                s_sum = 0.0
                for p0, wt_i, mut_i in edits:
                    lp = pos_logprobs[p0]
                    s_sum += float(lp[mut_i] - lp[wt_i])
                preds[idx_m] = s_sum
                ys[idx_m] = y_val

        rho = _safe_spearman(preds, ys)
        u_id = str(row.get("UniProt_ID") or dms_id).strip()
        c_type = str(row.get("coarse_selection_type") or "Other").strip()
        neff_cat = str(row.get("MSA_Neff_L_category") or "Unknown").strip()
        l_strat = bundle_strata.get(dms_id, "shielded_lt30_or_lt50")
        assay_rec = {
            "DMS_id": dms_id,
            "UniProt_ID": u_id,
            "seq_len": seq_len,
            "n_mutants_scored": len(parsed_muts),
            "coarse_selection_type": c_type,
            "MSA_Neff_L_category": neff_cat,
            "spearman": rho,
        }
        local_assays.append((int(row_idx), (assay_rec, u_id, c_type, neff_cat, l_strat, rho)))

    merged_assays = gather_indexed_objects(local_assays, is_distributed=ctx.is_distributed)
    out_pg: dict[str, Any] | None = None
    if ctx.is_rank0:
        assay_results: list[dict[str, Any]] = []
        by_uniprot: dict[str, list[float]] = {}
        by_coarse_type: dict[str, list[float]] = {}
        by_msa_depth: dict[str, list[float]] = {}
        by_leakage_stratum: dict[str, list[float]] = {}
        for _row_idx, (assay_rec, u_id, c_type, neff_cat, l_strat, rho) in merged_assays:
            by_uniprot.setdefault(u_id, []).append(rho)
            by_coarse_type.setdefault(c_type, []).append(rho)
            by_msa_depth.setdefault(neff_cat, []).append(rho)
            by_leakage_stratum.setdefault(l_strat, []).append(rho)
            assay_results.append(assay_rec)

        cluster_boot = _group_bootstrap_ci(by_uniprot, n_bootstrap=2000)
        out_pg = {
            "mode": "full_217_proteingym_centered_512",
            "n_assays_scored": len(assay_results),
            "n_uniprot_clusters": cluster_boot["n_groups"],
            "assay_mean_spearman": _safe_mean([a["spearman"] for a in assay_results]),
            "cluster_mean_spearman": cluster_boot["group_mean"],
            "cluster_spearman_ci95": cluster_boot["ci95"],
            "by_coarse_selection_type": {
                k: {"n_assays": len(v), "mean_spearman": _safe_mean(v)}
                for k, v in sorted(by_coarse_type.items())
            },
            "by_msa_neff_category": {
                k: {"n_assays": len(v), "mean_spearman": _safe_mean(v)}
                for k, v in sorted(by_msa_depth.items())
            },
            "by_leakage_stratum": {
                k: {"n_assays": len(v), "mean_spearman": _safe_mean(v)}
                for k, v in sorted(by_leakage_stratum.items())
            },
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
    return broadcast_object_from_rank0(out_pg, is_distributed=ctx.is_distributed)


# --------------------------------------------------------------------------- #
# Pillar 7: Entropy-Guided Cosine De Novo Generation + 3-Way Gate + AF3 Stage
# --------------------------------------------------------------------------- #


@torch.no_grad()
def sample_entropy_guided_cosine_mlm(
    model: PureSeqNextGenModel,
    target_lengths: Sequence[int] | np.ndarray,
    *,
    temperature: float = 0.7,
    n_unmask_steps: int = 64,
    gibbs_steps: int = 20,
    gibbs_remask_rate: float = 0.15,
    batch_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 20261206,
    rank: int | None = None,
    world_size: int | None = None,
) -> list[dict[str, Any]]:
    """Confidence/entropy-guided cosine iterative unmasking + `15%`-remask Gibbs polish."""
    ctx = resolve_eval_dist_context(rank, world_size)
    lens = np.asarray(target_lengths, dtype=np.int32)
    device = next(model.parameters()).device
    ac_ctx = _autocast_ctx(device, dtype)
    gen = torch.Generator(device=device)
    if ctx.world_size == 1:
        gen.manual_seed(int(seed))

    mode_label = f"cosine_entropy_unmask_{int(n_unmask_steps)}_gibbs_{int(gibbs_steps)}_T{temperature:g}"
    all_batches = build_canonical_batches(int(lens.size), batch_size)
    my_batches = stripe_canonical_batches(all_batches, ctx.rank, ctx.world_size)
    local_pairs: list[tuple[int, dict[str, Any]]] = []

    for cb in my_batches:
        if ctx.world_size > 1:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed) + int(cb.batch_idx) * 1_000_003)
        start = int(cb.start)
        b_lens = lens[cb.indices]
        bsz = int(b_lens.size)
        pad_l = ((int(b_lens.max()) + 15) // 16) * 16
        b_lens_t = torch.from_numpy(b_lens).to(device=device, dtype=torch.long)
        pos = torch.arange(pad_l, device=device, dtype=torch.long).unsqueeze(0)
        valid = pos < b_lens_t.unsqueeze(1)

        tokens = torch.where(
            valid,
            torch.full((bsz, pad_l), MASK_TOKEN_ID, dtype=torch.long, device=device),
            torch.full((bsz, pad_l), PAD_TOKEN_ID, dtype=torch.long, device=device),
        )

        for step_i in range(int(n_unmask_steps)):
            is_masked = (tokens == MASK_TOKEN_ID) & valid
            if not bool(is_masked.any()):
                break
            frac_rem = (
                0.0
                if step_i == int(n_unmask_steps) - 1
                else math.cos(0.5 * math.pi * float(step_i + 1) / float(n_unmask_steps))
            )
            target_rem = torch.floor(b_lens_t.float() * frac_rem).long()
            cur_masked = is_masked.sum(dim=-1)
            k_reveal = (cur_masked - target_rem).clamp(min=0)
            if step_i == int(n_unmask_steps) - 1:
                k_reveal = cur_masked
            if int(k_reveal.max().item()) == 0:
                continue

            with ac_ctx:
                logits = model(tokens, valid, right_padded=True)
            scaled = logits.float()[..., :VOCAB_AA] / float(temperature)
            probs = F.softmax(scaled, dim=-1)
            log_probs = F.log_softmax(scaled, dim=-1)
            neg_ent = (probs * log_probs).sum(dim=-1)  # higher = lower entropy / higher confidence
            jitter = 0.05 * torch.rand((bsz, pad_l), device=device, generator=gen, dtype=torch.float32)
            score = torch.where(is_masked, neg_ent + jitter, torch.full_like(neg_ent, -1.0e9))

            draws = torch.multinomial(probs.reshape(-1, VOCAB_AA), num_samples=1, generator=gen).reshape(bsz, pad_l)
            rank_desc = torch.argsort(torch.argsort(score, dim=-1, descending=True), dim=-1)
            reveal_mask = is_masked & (rank_desc < k_reveal.unsqueeze(1))
            tokens = torch.where(reveal_mask, draws, tokens)

        if gibbs_steps > 0:
            k_rem = torch.clamp(torch.round(b_lens_t.float() * float(gibbs_remask_rate)).long(), min=1)
            k_rem = torch.minimum(k_rem, b_lens_t)
            for _ in range(int(gibbs_steps)):
                g_noise = torch.rand((bsz, pad_l), device=device, generator=gen, dtype=torch.float32)
                g_prio = torch.where(valid, g_noise, torch.full_like(g_noise, 2.0))
                g_ord = torch.argsort(g_prio, dim=-1)
                remask = torch.zeros((bsz, pad_l), dtype=torch.bool, device=device)
                remask.scatter_(1, g_ord, pos < k_rem.unsqueeze(1))
                remask = remask & valid

                inp = torch.where(remask, MASK_TOKEN_ID, tokens)
                with ac_ctx:
                    logits = model(inp, valid, right_padded=True)
                probs = F.softmax(logits.float()[..., :VOCAB_AA] / float(temperature), dim=-1)
                draws = torch.multinomial(probs.reshape(-1, VOCAB_AA), num_samples=1, generator=gen).reshape(bsz, pad_l)
                tokens = torch.where(remask, draws, tokens)

        tok_np = tokens.cpu().numpy()
        for r_i in range(bsz):
            ln = int(b_lens[r_i])
            seq = decode_aa_tokens(tok_np[r_i, :ln])
            s_idx = int(start + r_i)
            local_pairs.append(
                (
                    s_idx,
                    {
                        "sample_index": s_idx,
                        "target_length": ln,
                        "length": len(seq),
                        "sequence": seq,
                        "temperature": float(temperature),
                        "decoding_mode": mode_label,
                        "n_steps": int(n_unmask_steps + gibbs_steps),
                    },
                )
            )
    return [rec for _, rec in gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)]


def _first_finite_af3_field(rec: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for k in keys:
        val = rec.get(k)
        if val is not None:
            try:
                f_val = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f_val):
                return f_val
    return None


def attach_and_summarize_af3_by_temperature(
    all_samples: list[dict[str, Any]],
    af3_cache: Mapping[str, Mapping[str, Any]],
    *,
    temperatures: Sequence[float],
    checkpoint_meta: Mapping[str, Any],
    min_plddt: float = CONFIDENT_MIN_PLDDT,
    min_ptm: float = CONFIDENT_MIN_PTM,
    min_entropy_bits: float = REGULAR_SEQUENCE_MIN_H_BITS,
) -> dict[str, Any]:
    """Attach AF3 confidence fields (`plddt`, `mean_ca_plddt`, `ptm`) and summarize per temperature."""
    for s_rec in all_samples:
        sc = af3_cache.get(s_rec["seq_id"])
        if sc is not None:
            s_rec["af3_plddt"] = _first_finite_af3_field(
                sc, ("plddt", "mean_atom_plddt", "plddt_mean", "af3_plddt")
            )
            s_rec["af3_ca_plddt"] = _first_finite_af3_field(
                sc, ("mean_ca_plddt", "ca_plddt", "af3_ca_plddt")
            )
            s_rec["af3_ptm"] = _first_finite_af3_field(sc, ("ptm", "af3_ptm"))

    by_temp_summary: dict[str, Any] = {}
    for temp in temperatures:
        sub = [s for s in all_samples if abs(float(s["temperature"]) - float(temp)) < 1e-6]
        if not sub:
            continue
        t_key = f"T={temp:g}"
        gen_sum = summarize_checkpoint_generation_eval(
            sub,
            checkpoint_meta=checkpoint_meta,
            min_plddt=min_plddt,
            min_ptm=min_ptm,
            min_entropy_bits=min_entropy_bits,
        )
        gen_sum["no_repeated_5mer_rate"] = float(np.mean([bool(s["no_repeated_5mer"]) for s in sub]))
        gen_sum["strict_three_gate_pass_rate"] = float(
            np.mean([bool(s["passes_strict_pre_af3_gate"]) for s in sub])
        )
        gen_sum["exact_train_memorization_ge_0p90_rate"] = float(
            np.mean([float(s["max_train_seq_id"]) >= 0.90 for s in sub])
        )

        gated_sub = [s for s in sub if bool(s.get("passes_strict_pre_af3_gate", False))]
        gated_scored = [
            s
            for s in gated_sub
            if s.get("af3_plddt") is not None and s.get("af3_ptm") is not None
        ]
        n_gated_scored = len(gated_scored)
        gen_sum["gated_af3_scored_n"] = int(n_gated_scored)
        if n_gated_scored > 0:
            g_plddt = np.asarray([float(s["af3_plddt"]) for s in gated_scored], dtype=np.float64)
            g_ptm = np.asarray([float(s["af3_ptm"]) for s in gated_scored], dtype=np.float64)
            g_ca_vals = [float(s["af3_ca_plddt"]) for s in gated_scored if s.get("af3_ca_plddt") is not None]
            plddt_ok = g_plddt >= float(min_plddt)
            ptm_ok = g_ptm >= float(min_ptm)
            dual_ok = plddt_ok & ptm_ok
            ca_plddt_ge_70 = sum(
                1
                for s in gated_scored
                if s.get("af3_ca_plddt") is not None and float(s["af3_ca_plddt"]) >= float(min_plddt)
            )
            ca_dual_ok = sum(
                1
                for s in gated_scored
                if s.get("af3_ca_plddt") is not None
                and float(s["af3_ca_plddt"]) >= float(min_plddt)
                and float(s["af3_ptm"]) >= float(min_ptm)
            )
            dual_cnt = int(np.sum(dual_ok))
            gen_sum["gated_af3_mean_plddt"] = float(np.mean(g_plddt))
            gen_sum["gated_af3_mean_ca_plddt"] = float(np.mean(g_ca_vals)) if g_ca_vals else None
            gen_sum["gated_af3_mean_ptm"] = float(np.mean(g_ptm))
            gen_sum["gated_af3_plddt_ge_70_count"] = int(np.sum(plddt_ok))
            gen_sum["gated_af3_ca_plddt_ge_70_count"] = int(ca_plddt_ge_70)
            gen_sum["gated_af3_ptm_ge_0p50_count"] = int(np.sum(ptm_ok))
            gen_sum["gated_af3_dual_pass_count"] = dual_cnt
            gen_sum["gated_af3_ca_dual_pass_count"] = int(ca_dual_ok)
            gen_sum["gated_af3_dual_pass_rate_among_gated"] = float(dual_cnt / len(gated_scored))
            gen_sum["unconditional_strict_novel_af3_dual_yield"] = float(dual_cnt / len(sub))
        else:
            gen_sum["gated_af3_mean_plddt"] = None
            gen_sum["gated_af3_mean_ca_plddt"] = None
            gen_sum["gated_af3_mean_ptm"] = None
            gen_sum["gated_af3_plddt_ge_70_count"] = 0
            gen_sum["gated_af3_ca_plddt_ge_70_count"] = 0
            gen_sum["gated_af3_ptm_ge_0p50_count"] = 0
            gen_sum["gated_af3_dual_pass_count"] = 0
            gen_sum["gated_af3_ca_dual_pass_count"] = 0
            gen_sum["gated_af3_dual_pass_rate_among_gated"] = 0.0 if len(gated_sub) == 0 else None
            gen_sum["unconditional_strict_novel_af3_dual_yield"] = 0.0 if len(gated_sub) == 0 else None

        by_temp_summary[t_key] = gen_sum
    return by_temp_summary


def should_reuse_cached_final_eval(
    existing_receipt: Mapping[str, Any] | None,
    *,
    checkpoint_sha256: str,
) -> bool:
    """Return True iff `existing_receipt` carries a `final_eval` matching `checkpoint_sha256`."""
    if existing_receipt is None or not isinstance(existing_receipt.get("final_eval"), Mapping):
        return False
    rec_ckpt_sha = str(existing_receipt.get("checkpoint_sha256") or "").strip()
    return bool(checkpoint_sha256) and (rec_ckpt_sha == str(checkpoint_sha256).strip())


def evaluate_denovo_generation_pillar(
    model: PureSeqNextGenModel,
    r_spec: NextGenRunSpec,
    bundle: Stage2Bundle,
    *,
    arm_id: str,
    af3_work_dir: Path,
    diamond_cache_dir: Path,
    diamond_bin: Path | None = None,
    temperatures: Sequence[float] = (0.7, 1.0),
    n_samples_per_temp: int = 256,
    min_len: int = 100,
    max_len: int = 300,
    n_unmask_steps: int = 64,
    gibbs_steps: int = 20,
    batch_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    diamond_threads: int = 16,
    execute_af3: bool = False,
    delta_cal_bits: float | None = None,
    seed: int = 20261206,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Generate de novo candidates, apply strict `<30%` DIAMOND + `H>=3.0` + no-repeat-5mer gates, & stage/parse AF3."""
    ctx = resolve_eval_dist_context(rank, world_size)
    device = next(model.parameters()).device
    t0 = time.perf_counter()
    train_store = bundle.load_arm_splits(arm_id)["train"]
    if ctx.is_rank0:
        af3_work_dir.mkdir(parents=True, exist_ok=True)
    candidates_jsonl = af3_work_dir / "candidates_all.jsonl"
    gated_jsonl = af3_work_dir / "candidates_strict_gate_passed.jsonl"

    has_cached = bool(
        broadcast_object_from_rank0(
            candidates_jsonl.is_file() if ctx.is_rank0 else False,
            is_distributed=ctx.is_distributed,
        )
    )

    all_samples: list[dict[str, Any]] = []
    if has_cached:
        if ctx.is_rank0:
            with candidates_jsonl.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.strip():
                        all_samples.append(json.loads(ln))
        all_samples = broadcast_object_from_rank0(all_samples, is_distributed=ctx.is_distributed)
    else:
        for t_idx, temp in enumerate(temperatures):
            arr_l = np.asarray(train_store.lengths, dtype=np.int32)
            lo_l = min(int(min_len), int(arr_l.max()))
            hi_l = max(lo_l, min(int(max_len), int(arr_l.max())))
            elig_l = arr_l[(arr_l >= lo_l) & (arr_l <= hi_l)]
            if elig_l.size == 0:
                elig_l = arr_l
            rng_l = np.random.default_rng(int(seed) + 1009 * t_idx)
            t_lens = elig_l[rng_l.integers(0, int(elig_l.size), size=int(n_samples_per_temp))].astype(np.int32, copy=True)
            if model.is_causal:
                raw_t = sample_unconditional_ar(
                    model,
                    t_lens,
                    temperature=float(temp),
                    batch_size=batch_size,
                    precision="bf16" if dtype == torch.bfloat16 else "fp32",
                    seed=int(seed) + 2027 * t_idx,
                    rank=ctx.rank,
                    world_size=ctx.world_size,
                )
            else:
                raw_t = sample_entropy_guided_cosine_mlm(
                    model,
                    t_lens,
                    temperature=float(temp),
                    n_unmask_steps=n_unmask_steps,
                    gibbs_steps=gibbs_steps,
                    batch_size=batch_size,
                    dtype=dtype,
                    seed=int(seed) + 2027 * t_idx,
                    rank=ctx.rank,
                    world_size=ctx.world_size,
                )
            liks_t = score_sequences_native_likelihood(
                model,
                [r["sequence"] for r in raw_t],
                objective=r_spec.objective,
                batch_size=batch_size,
                precision="bf16" if dtype == torch.bfloat16 else "fp32",
                eval_seed=int(seed) + 3037 * t_idx,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            if ctx.is_rank0:
                t_tag = f"t{str(temp).replace('.', 'p')}"
                for rec, lk in zip(raw_t, liks_t):
                    seq = rec["sequence"]
                    reg = compute_sequence_regularity_metrics(seq, min_entropy_bits=REGULAR_SEQUENCE_MIN_H_BITS)
                    sid = f"s3_4_eq4b_{t_tag}_{int(rec['sample_index']):04d}"
                    all_samples.append(
                        {
                            "seq_id": sid,
                            "checkpoint_id": r_spec.run_id,
                            "run_id": r_spec.run_id,
                            "arm_id": arm_id,
                            "objective": r_spec.objective,
                            "scale_id": r_spec.architecture.scale_id,
                            "epoch": int(r_spec.max_epochs),
                            "temperature": float(temp),
                            "decoding_mode": rec["decoding_mode"],
                            "sample_index": int(rec["sample_index"]),
                            "target_length": int(rec["target_length"]),
                            "length": int(reg["length"]),
                            "sequence": seq,
                            "sequence_sha256": seq_sha256(seq),
                            "native_nll_bits_per_res": float(lk["native_nll_bits_per_res"]),
                            "native_loglik_bits_per_res": float(lk["native_loglik_bits_per_res"]),
                            "H_seq": float(reg["H_seq"]),
                            "distinct_5mer": float(reg["distinct_5mer"]),
                            "no_repeated_5mer": bool(float(reg["distinct_5mer"]) >= 1.0 - 1e-9),
                            "homopolymer_frac": float(reg["homopolymer_frac"]),
                            "is_regular_sequence": bool(reg["is_regular_sequence"]),
                        }
                    )

        # Compute exact `<30%` DIAMOND homology against training corpus once on rank 0
        if ctx.is_rank0:
            sim_hits = compute_max_train_seq_id(
                [s["sequence"] for s in all_samples],
                train_store,
                corpus_tag=arm_id,
                cache_dir=diamond_cache_dir,
                diamond_bin=diamond_bin,
                threads=diamond_threads,
                sw_corpus_max_sequences=2000,
            )
            seen_5mers_global: set[str] = set()
            seen_seq_shas: set[str] = set()
            for s_rec, hit in zip(all_samples, sim_hits):
                s_rec["max_train_seq_id"] = float(hit["max_train_seq_id"])
                s_rec["nearest_train_evalue"] = hit.get("evalue")
                s_rec["homology_method"] = hit.get("method")
                seq = s_rec["sequence"]
                is_unique_seq = s_rec["sequence_sha256"] not in seen_seq_shas
                seen_seq_shas.add(s_rec["sequence_sha256"])
                s_5mers = {seq[i : i + 5] for i in range(max(0, len(seq) - 4))}
                cross_5mer_overlap = (
                    float(len(s_5mers & seen_5mers_global)) / float(max(1, len(s_5mers)))
                    if s_5mers
                    else 0.0
                )
                is_cross_dedup = is_unique_seq and (cross_5mer_overlap < 0.20)
                if is_cross_dedup:
                    seen_5mers_global.update(s_5mers)
                s_rec["cross_sample_5mer_overlap"] = round(cross_5mer_overlap, 5)
                s_rec["passes_strict_pre_af3_gate"] = bool(
                    s_rec["is_regular_sequence"]
                    and s_rec["no_repeated_5mer"]
                    and is_cross_dedup
                    and float(s_rec["max_train_seq_id"]) < 0.30
                )

            with candidates_jsonl.open("w", encoding="utf-8") as fh:
                for s_rec in all_samples:
                    fh.write(json.dumps(s_rec, sort_keys=True) + "\n")

        all_samples = broadcast_object_from_rank0(all_samples, is_distributed=ctx.is_distributed)

    gated_samples = [s for s in all_samples if bool(s.get("passes_strict_pre_af3_gate", False))]
    if ctx.is_rank0:
        with gated_jsonl.open("w", encoding="utf-8") as fh:
            for s_rec in gated_samples:
                fh.write(json.dumps(s_rec, sort_keys=True) + "\n")
    if ctx.is_distributed:
        dist.barrier()

    # Stage MSA-free single-sequence AF3 JSON inputs (and optionally execute across all ranks/GPUs)
    af3_items = gated_samples if gated_samples else all_samples
    if execute_af3:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        run_af3_single_sequence_batch(
            af3_items,
            work_dir=af3_work_dir,
            config=AF3RunnerConfig(
                buckets=(128, 256, 384),
                gpu_device=(ctx.local_rank if device.type == "cuda" else None),
            ),
            worker_rank=ctx.rank,
            num_workers=ctx.world_size,
            execute_af3=True,
        )
        if ctx.is_distributed:
            dist.barrier()
        af3_cache_r0: dict[str, dict[str, Any]] = {}
        if ctx.is_rank0:
            for p_sc in sorted(af3_work_dir.glob("af3_scores*.jsonl")):
                af3_cache_r0.update(load_af3_receipt_cache(p_sc))
        af3_cache = broadcast_object_from_rank0(af3_cache_r0, is_distributed=ctx.is_distributed)
    else:
        af3_cache_r0 = {}
        if ctx.is_rank0:
            for p_sc in sorted(af3_work_dir.glob("af3_scores*.jsonl")):
                af3_cache_r0.update(load_af3_receipt_cache(p_sc))
            af3_cache_r0.update(
                run_af3_single_sequence_batch(
                    af3_items,
                    work_dir=af3_work_dir,
                    config=AF3RunnerConfig(buckets=(128, 256, 384)),
                    worker_rank=0,
                    num_workers=1,
                    execute_af3=False,
                )
            )
        af3_cache = broadcast_object_from_rank0(af3_cache_r0, is_distributed=ctx.is_distributed)

    by_temp_summary = attach_and_summarize_af3_by_temperature(
        all_samples,
        af3_cache,
        temperatures=temperatures,
        checkpoint_meta={
            "checkpoint_id": r_spec.run_id,
            "run_id": r_spec.run_id,
            "arm_id": arm_id,
            "objective": r_spec.objective,
            "scale_id": r_spec.architecture.scale_id,
            "epoch": int(r_spec.max_epochs),
            "Delta_cal": delta_cal_bits,
        },
        min_plddt=CONFIDENT_MIN_PLDDT,
        min_ptm=CONFIDENT_MIN_PTM,
        min_entropy_bits=REGULAR_SEQUENCE_MIN_H_BITS,
    )

    return {
        "n_total_candidates": len(all_samples),
        "n_strict_gate_passed_staged_for_af3": len(gated_samples),
        "n_af3_scored": len(af3_cache),
        "af3_staging_ready": True,
        "gates_applied": {
            "min_shannon_entropy_bits": REGULAR_SEQUENCE_MIN_H_BITS,
            "require_no_repeated_5mer": True,
            "max_cross_sample_5mer_overlap": 0.20,
            "max_diamond_train_seq_identity": 0.30,
            "af3_min_plddt": CONFIDENT_MIN_PLDDT,
            "af3_min_ptm": CONFIDENT_MIN_PTM,
        },
        "by_temperature": by_temp_summary,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- #
# Part 8: Historical Distributed Step, Token & FLOPs Provenance Ledger
# --------------------------------------------------------------------------- #


def build_historical_step_and_flops_ledger(
    r_spec: NextGenRunSpec,
    *,
    tokens_seen: int,
    phase1_ws64_steps: int = 4300,
    phase2_ws56_steps: int = 2478,
    mean_seq_len: float = 184.786,
    git_commit: str = "unknown",
    bundle_manifest_sha256: str = "",
) -> dict[str, Any]:
    """Build exact historical multi-phase step, token, and FLOPs provenance ledger."""
    p_core = int(r_spec.architecture.scale.exact_non_embedding_params)
    p_active = int(compute_active_compute_equivalent_params(r_spec.architecture))
    n_layers_base = int(r_spec.architecture.scale.n_layers)
    d_model = int(r_spec.architecture.scale.d_model)
    if r_spec.architecture.looped.enabled:
        stem = int(r_spec.architecture.looped.stem_layers or 4)
        readout = int(r_spec.architecture.looped.readout_layers or 4)
        core = max(0, n_layers_base - stem - readout)
        n_layers_eff = stem + int(r_spec.architecture.looped.k_loop) * core + readout
    else:
        n_layers_eff = n_layers_base

    tok = int(tokens_seen)
    # Standard 6 * N_active * D dense matmul FLOPs (Engram table lookup is O(1) sparse gather/scatter)
    flops_6nd = 6.0 * float(p_active) * float(tok)
    # Quadratic self-attention term: 12 * L_eff * d_model * L_seq * D
    flops_attn = 12.0 * float(n_layers_eff) * float(d_model) * float(mean_seq_len) * float(tok)
    flops_total = flops_6nd + flops_attn

    total_actual_steps = int(phase1_ws64_steps) + int(phase2_ws56_steps)
    return {
        "git_commit": str(git_commit),
        "bundle_manifest_sha256": str(bundle_manifest_sha256),
        "epochs_completed": int(r_spec.max_epochs),
        "tokens_seen_exact": tok,
        "historical_gradient_steps_total": total_actual_steps,
        "distributed_execution_phases": [
            {
                "phase": 1,
                "world_size_gpus": 64,
                "micro_batch_per_gpu": int(r_spec.batch_size),
                "grad_accum_steps": int(r_spec.grad_accum_steps),
                "effective_sequences_per_step": 64 * int(r_spec.batch_size) * int(r_spec.grad_accum_steps),
                "steps_per_epoch_nominal": 462,
                "optimizer_steps_executed": int(phase1_ws64_steps),
            },
            {
                "phase": 2,
                "world_size_gpus": 56,
                "micro_batch_per_gpu": int(r_spec.batch_size),
                "grad_accum_steps": int(r_spec.grad_accum_steps),
                "effective_sequences_per_step": 56 * int(r_spec.batch_size) * int(r_spec.grad_accum_steps),
                "steps_per_epoch_nominal": 528,
                "optimizer_steps_executed": int(phase2_ws56_steps),
            },
        ],
        "compute_accounting": {
            "P_core_non_embedding": p_core,
            "P_active_compute_equivalent": p_active,
            "effective_depth_layers": n_layers_eff,
            "mean_sequence_length_residues": float(mean_seq_len),
            "flops_6N_active_D": flops_6nd,
            "flops_quadratic_attention": flops_attn,
            "flops_total_training": flops_total,
            "flops_total_exaflops": flops_total / 1.0e18,
            "sparse_engram_lookup_flops_note": "O(1) sparse hash gather/scatter; excluded from dense matmul 6ND FLOPs",
        },
    }


# --------------------------------------------------------------------------- #
# Main Orchestrator
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-path", type=Path, required=True)
    p.add_argument("--run-receipt-json", type=Path, default=None)
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--arm-id", type=str, default="s3_4_expanded_balanced_full")
    p.add_argument(
        "--domainome-cohort-json",
        type=Path,
        default=REPO_ROOT / "results/R1/external_confirmation_20260924/cohort.json",
    )
    p.add_argument(
        "--domainome-raw-zip",
        type=Path,
        default=REPO_ROOT / "data/domainome_beltran2025/Supplementary_Table_2_fitness_scores_normalized_domainranks.txt.zip",
    )
    p.add_argument(
        "--proteingym-ref-csv",
        type=Path,
        default=REPO_ROOT / "data/proteingym_raw/DMS_substitutions.csv",
    )
    p.add_argument(
        "--proteingym-dms-dir",
        type=Path,
        default=REPO_ROOT / "data/proteingym/DMS_ProteinGym_substitutions",
    )
    p.add_argument(
        "--open-sota-panel-json",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage2_natural_subsets/s3_4_open_sota_panel.json",
    )
    p.add_argument(
        "--af3-work-dir",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage3_flagship/af3_de_novo_staging",
    )
    p.add_argument(
        "--diamond-cache-dir",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage3_flagship/diamond_cache",
    )
    p.add_argument("--diamond-bin", type=Path, default=None)
    p.add_argument("--diamond-threads", type=int, default=16)
    p.add_argument(
        "--out-summary-json",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage3_flagship/s3_4_flagship_summary.json",
    )
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--gpus", type=str, default=None)
    p.add_argument("--no-multi-gpu", action="store_true")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-mlm15-draws", type=int, default=16)
    p.add_argument("--n-loo-probes", type=int, default=32)
    p.add_argument("--max-holdout-seqs", type=int, default=512)
    p.add_argument("--n-gen-per-temp", type=int, default=256)
    p.add_argument("--gen-min-len", type=int, default=100)
    p.add_argument("--gen-max-len", type=int, default=300)
    p.add_argument("--gen-unmask-steps", type=int, default=64)
    p.add_argument("--gen-gibbs-steps", type=int, default=20)
    p.add_argument("--run-af3", action="store_true")
    p.add_argument("--phase1-ws64-steps", type=int, default=4300)
    p.add_argument("--phase2-ws56-steps", type=int, default=2478)
    p.add_argument("--git-commit", type=str, default=None)
    p.add_argument("--max-domainome-domains", type=int, default=0)
    p.add_argument("--max-proteingym-assays", type=int, default=0)
    return p.parse_args()


def main() -> None:
    spawn_rc = maybe_autospawn_torchrun(script_path=Path(__file__).resolve())
    if spawn_rc is not None:
        if spawn_rc != 0:
            raise SystemExit(spawn_rc)
        return

    t0 = time.perf_counter()
    args = parse_args()
    ctx, dev, owns_pg = init_standalone_eval_dist(preferred_device=args.device, timeout_minutes=20)
    try:
        torch_dt = torch.bfloat16 if args.dtype in ("bf16", "bfloat16") and dev.type == "cuda" else torch.float32

        bundle_dir = args.bundle_dir.resolve()
        bundle = Stage2Bundle(bundle_dir)
        manifest_path = bundle_dir / "bundle_manifest.json"
        manifest_sha = sha256_file(manifest_path) if manifest_path.is_file() else ""
        manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        mean_len_corpus = float(
            (((manifest_doc.get("arms") or {}).get(args.arm_id) or {}).get("train") or {}).get("mean_length", 184.786)
        )

        ckpt_resolved = args.ckpt_path.resolve()
        ckpt_sha256 = str(
            broadcast_object_from_rank0(
                sha256_file(ckpt_resolved) if ctx.is_rank0 else "",
                is_distributed=ctx.is_distributed,
            )
        )
        backbone, r_spec, ckpt_meta = load_flagship_backbone(
            ckpt_resolved,
            device=dev,
            dtype=torch_dt,
        )
        param_counts = count_architecture_parameters(backbone)
        param_counts["n_params_active_compute_equiv"] = compute_active_compute_equivalent_params(r_spec.architecture)

        existing_receipt: dict[str, Any] | None = None
        if ctx.is_rank0 and args.run_receipt_json is not None and args.run_receipt_json.is_file():
            existing_receipt = load_infosd_json(args.run_receipt_json)
        existing_receipt = broadcast_object_from_rank0(
            existing_receipt, is_distributed=ctx.is_distributed
        )

        # Reuse `evaluate_natural_pool` ONLY when receipt carries a matching `checkpoint_sha256`
        reused_cached_final_eval = should_reuse_cached_final_eval(
            existing_receipt, checkpoint_sha256=ckpt_sha256
        )
        if reused_cached_final_eval and existing_receipt is not None:
            nat_eval = dict(existing_receipt["final_eval"])
            tokens_seen = int(existing_receipt.get("tokens_seen") or nat_eval.get("tokens_seen") or ckpt_meta["tokens_seen"])
        else:
            nat_eval = evaluate_natural_pool(
                backbone,
                bundle,
                args.arm_id,
                objective=r_spec.objective,
                batch_size=args.batch_size,
                precision="bf16" if torch_dt == torch.bfloat16 else "fp32",
                eval_temperature_calibration=True,
                eval_downstream=True,
                eval_proteingym_full=True,
                eval_layerwise_probes=True,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            tokens_seen = int(ckpt_meta["tokens_seen"])

        if "layerwise_probes" not in nat_eval or not nat_eval["layerwise_probes"]:
            nat_eval["layerwise_probes"] = evaluate_natural_layerwise_probes(
                backbone,
                bundle,
                objective=r_spec.objective,
                batch_size=min(64, args.batch_size),
                precision="bf16" if torch_dt == torch.bfloat16 else "fp32",
                rank=ctx.rank,
                world_size=ctx.world_size,
            )

        # Pillar 1: Open-Audit-Matched Three-Tier Holdout Panel (`16` MLM-15% draws + `32` LOO probes)
        seen_recs = _split_to_audit_records(
            bundle, f"eval_train_sub_{args.arm_id}", split_tag="seen_train_sub", limit=args.max_holdout_seqs
        )
        hom_recs = _split_to_audit_records(
            bundle, f"eval_unseen_homolog_{args.arm_id}", split_tag="unseen_homolog", limit=args.max_holdout_seqs
        )
        uf_recs = _split_to_audit_records(
            bundle, "eval_unseen_fold", split_tag="unseen_fold", limit=args.max_holdout_seqs
        )
        seen_res = _evaluate_nextgen_open_audit_split_ddp(
            backbone,
            r_spec.run_id,
            seen_recs,
            device=dev,
            dtype=torch_dt,
            batch_size=min(64, args.batch_size),
            n_mlm15_draws=args.n_mlm15_draws,
            n_loo_probes=args.n_loo_probes,
            eval_seed=20261203,
            calibration_context=None,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        cal_ctx = _extract_calibration_context(seen_res)
        hom_res = _evaluate_nextgen_open_audit_split_ddp(
            backbone,
            r_spec.run_id,
            hom_recs,
            device=dev,
            dtype=torch_dt,
            batch_size=min(64, args.batch_size),
            n_mlm15_draws=args.n_mlm15_draws,
            n_loo_probes=args.n_loo_probes,
            eval_seed=20261205,
            calibration_context=cal_ctx,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        uf_res = _evaluate_nextgen_open_audit_split_ddp(
            backbone,
            r_spec.run_id,
            uf_recs,
            device=dev,
            dtype=torch_dt,
            batch_size=min(64, args.batch_size),
            n_mlm15_draws=args.n_mlm15_draws,
            n_loo_probes=args.n_loo_probes,
            eval_seed=20261207,
            calibration_context=cal_ctx,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
        open_audit_3t: dict[str, Any] = {}
        for r_name in ("ar_exact", "mlm_15", "loo"):
            if r_name in seen_res and r_name in hom_res and r_name in uf_res:
                s_st, h_st, u_st = seen_res[r_name], hom_res[r_name], uf_res[r_name]
                open_audit_3t[r_name] = compute_three_tier_decomposition(
                    float(s_st["bits_per_res"]),
                    float(h_st["bits_per_res"]),
                    float(u_st["bits_per_res"]),
                    h_seen_cal=s_st.get("calibrated_bits_per_res"),
                    h_unseen_homolog_cal=h_st.get("calibrated_bits_per_res"),
                    h_unseen_fold_cal=u_st.get("calibrated_bits_per_res"),
                )

        open_sota_ref = None
        if ctx.is_rank0 and args.open_sota_panel_json is not None and args.open_sota_panel_json.is_file():
            sota_doc = json.loads(args.open_sota_panel_json.read_text(encoding="utf-8"))
            open_sota_ref = sota_doc.get("open_pure_sequence_sota_reference_panel")
        open_sota_ref = broadcast_object_from_rank0(
            open_sota_ref, is_distributed=ctx.is_distributed
        )

        # Pillar 2: MegaScale Zero-Shot (`M`) + Cross-Family Frozen-Representation Ridge (`R`)
        ms_payload = bundle.load_megascale() or {}
        ms_zeroshot = (nat_eval.get("downstream") or {}).get("megascale_ddg") or (
            evaluate_megascale_ddg(
                backbone,
                ms_payload,
                objective=r_spec.objective,
                batch_size=args.batch_size,
                precision="bf16" if torch_dt == torch.bfloat16 else "fp32",
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            if ms_payload
            else None
        )
        ms_ridge = evaluate_megascale_cross_family_ridge(
            backbone,
            ms_payload,
            device=dev,
            dtype=torch_dt,
            batch_size=args.batch_size,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )

        # Pillar 3: Domainome (`Beltran & Lehner 2025`) Zero-Shot (`M`) + Cross-Family Ridge (`R`)
        dm_domains = load_domainome_domains(
            args.domainome_cohort_json,
            args.domainome_raw_zip,
            max_domains=args.max_domainome_domains,
        )
        domainome_res = evaluate_domainome_pillar(
            backbone,
            dm_domains,
            device=dev,
            dtype=torch_dt,
            batch_size=min(256, args.batch_size * 2),
            eval_ridge_probe=True,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )

        # Pillar 4: Full 217-Assay ProteinGym DMS Benchmark
        proteingym_217 = evaluate_full_217_proteingym(
            backbone,
            dms_ref_csv=args.proteingym_ref_csv,
            dms_dir=args.proteingym_dms_dir,
            bundle_pg=bundle.load_proteingym(),
            device=dev,
            objective=r_spec.objective,
            dtype=torch_dt,
            batch_size=args.batch_size,
            max_assays=args.max_proteingym_assays,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )

        # Pillar 5 & 6: Layerwise Probes & Unseen-Fold Long-Range Contacts (`|i-j| >= 24`)
        layerwise_probes = nat_eval.get("layerwise_probes")
        uf_contacts = (nat_eval.get("downstream") or {}).get("unseen_fold_contacts") or (
            evaluate_unseen_fold_contacts(
                backbone,
                bundle.load_contacts(),
                objective=r_spec.objective,
                batch_size=args.batch_size,
                precision="bf16" if torch_dt == torch.bfloat16 else "fp32",
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        )

        # Pillar 7: De Novo Single-Sequence Generation + Strict 3-Way Gate + AF3 Staging/Scoring
        denovo_gen = evaluate_denovo_generation_pillar(
            backbone,
            r_spec,
            bundle,
            arm_id=args.arm_id,
            af3_work_dir=args.af3_work_dir.resolve(),
            diamond_cache_dir=args.diamond_cache_dir.resolve(),
            diamond_bin=args.diamond_bin,
            temperatures=(0.7, 1.0),
            n_samples_per_temp=args.n_gen_per_temp,
            min_len=args.gen_min_len,
            max_len=args.gen_max_len,
            n_unmask_steps=args.gen_unmask_steps,
            gibbs_steps=args.gen_gibbs_steps,
            batch_size=min(64, args.batch_size),
            dtype=torch_dt,
            diamond_threads=args.diamond_threads,
            execute_af3=args.run_af3,
            delta_cal_bits=float(nat_eval.get("Delta_cal", 0.0)),
            rank=ctx.rank,
            world_size=ctx.world_size,
        )

        if ctx.is_rank0:
            # Part 8: Historical Distributed Step, Token & FLOPs Provenance Ledger
            prov = collect_runtime_provenance(
                r_spec,
                repo_root=REPO_ROOT,
                git_commit_override=args.git_commit,
            )
            git_sha = str(prov["git_commit"])
            ledger = build_historical_step_and_flops_ledger(
                r_spec,
                tokens_seen=tokens_seen,
                phase1_ws64_steps=args.phase1_ws64_steps,
                phase2_ws56_steps=args.phase2_ws56_steps,
                mean_seq_len=mean_len_corpus,
                git_commit=git_sha,
                bundle_manifest_sha256=manifest_sha,
            )

            # Stamp provenance ledger & checkpoint SHA-256 into the flagship run receipt JSON if provided
            if existing_receipt is not None and args.run_receipt_json is not None:
                existing_receipt["historical_training_ledger"] = ledger
                existing_receipt["git_commit"] = git_sha
                existing_receipt["config_sha256"] = prov["config_sha256"]
                existing_receipt["provenance"] = prov
                existing_receipt["checkpoint_sha256"] = ckpt_sha256
                existing_receipt["bundle_manifest_sha256"] = manifest_sha
                if not reused_cached_final_eval:
                    existing_receipt["final_eval"] = nat_eval
                assert_no_forbidden_infra_strings(existing_receipt, label="flagship_run_receipt")
                atomic_write_json_with_sha256(args.run_receipt_json.resolve(), existing_receipt)

            summary = _strip_private_arrays(
                {
                    "schema": ENDGAME_SUMMARY_SCHEMA,
                    "created_utc": _now_utc(),
                    "run_id": r_spec.run_id,
                    "objective": r_spec.objective,
                    "corpus_arm_id": args.arm_id,
                    "checkpoint_sha256": ckpt_sha256,
                    "git_commit": git_sha,
                    "config_sha256": prov["config_sha256"],
                    "provenance": prov,
                    "B_ext_inference_bits": 0.0,
                    "parameter_counts": param_counts,
                    "historical_training_ledger": ledger,
                    "pillar_1_three_tier_and_open_sota_panel": {
                        "H0_bits_aa20": H0_BITS,
                        "native_per_split_calibrated": {
                            "H_unseen_fold": nat_eval.get("H_unseen_fold"),
                            "H_unseen_fold_cal": nat_eval.get("H_unseen_fold_cal"),
                            "Delta_cal": nat_eval.get("Delta_cal"),
                            "optimal_temperature": nat_eval.get("optimal_temperature"),
                            "delta_h_univ_cal": nat_eval.get("delta_h_univ_cal"),
                            "delta_h_spec": nat_eval.get("delta_h_spec"),
                            "delta_h_res": nat_eval.get("delta_h_res"),
                            "three_tier_bits": nat_eval.get("three_tier_bits"),
                        },
                        "open_audit_protocol_eval": {
                            "n_mlm15_draws": int(args.n_mlm15_draws),
                            "n_loo_probes": int(args.n_loo_probes),
                            "splits": {
                                "eval_train_sub": seen_res,
                                "eval_unseen_homolog": hom_res,
                                "eval_unseen_fold": uf_res,
                            },
                            "three_tier": open_audit_3t,
                        },
                        "open_pure_sequence_sota_reference_panel": open_sota_ref,
                    },
                    "pillar_2_megascale_stability": {
                        "zero_shot_likelihood_ranking": ms_zeroshot,
                        "frozen_representation_cross_family_ridge": ms_ridge,
                    },
                    "pillar_3_domainome_abundance": domainome_res,
                    "pillar_4_proteingym_dms_217": proteingym_217,
                    "pillar_5_layerwise_linear_probes": layerwise_probes,
                    "pillar_6_unseen_fold_long_range_contacts": uf_contacts,
                    "pillar_7_denovo_single_sequence_generation_af3": denovo_gen,
                    "eval_wall_sec": round(time.perf_counter() - t0, 2),
                }
            )
            assert_no_forbidden_infra_strings(summary, label="s3_4_flagship_summary.json")
            atomic_write_json_with_sha256(args.out_summary_json.resolve(), summary)
            print(
                f"[s3.4-endgame] Wrote {args.out_summary_json} (+ .sha256) in {summary['eval_wall_sec']}s "
                f"(world_size={ctx.world_size}) | "
                f"dh_univ_cal={nat_eval.get('delta_h_univ_cal')}, Delta_cal={nat_eval.get('Delta_cal')}, "
                f"Domainome(M/R)=({(domainome_res.get('zero_shot_likelihood_ranking') or {}).get('group_mean_spearman')}, "
                f"{(domainome_res.get('frozen_representation_cross_family_ridge') or {}).get('group_mean_spearman')}), "
                f"ProteinGym217={proteingym_217.get('cluster_mean_spearman')}, "
                f"DeNovoGatePassed={denovo_gen.get('n_strict_gate_passed_staged_for_af3')}/{denovo_gen.get('n_total_candidates')}",
                flush=True,
            )
    finally:
        cleanup_standalone_eval_dist(owns_pg)


if __name__ == "__main__":
    main()
