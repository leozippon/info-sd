"""Single-pass prequential demand probe on the fixed-D nested bundles of the demand-diversity matrix.

Each run makes one pass over a tier's training set, every sequence exactly once, with Config A under `MLM-15%`
at a constant learning rate after a short warm-up. For every optimizer step it logs the number of masked residues
scored, `n_s`, and their summed code length in bits, `b_s`, on that batch before the batch's update. Every
sequence is new when it is scored, so the stream is a prequential code under the masked objective and the bits
absorbed up to step `t` are `K_hat(t) = sum_{s<=t} b_s - level(t) * sum_{s<=t} n_s`.

The step log has the format of the flagship trainer's, and the analysis reads it with
`panmodal_arena.prequential_demand.read_step_log` and `estimate_prequential_demand`, so the probe and the
flagship's first pass are computed by one function. A measurement: no frozen file, no gate, no verdict. A
prequential code length belongs to its learner, so batch, learning rate and warm-up are recorded in each receipt.
"""
from __future__ import annotations

from collections.abc import Mapping
import contextlib
from dataclasses import replace
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..architectures.spec import LN2
from ..memory_capacity.optimizers import set_optimizer_lr
from ..provenance import collect_runtime_provenance
from ..supply_demand.corpus import sha256_file
from ..supply_demand.objectives import PackedSequenceStore, compute_objective_loss, prepare_mlm15_batch
from ..supply_demand.training import ActiveLease, DistributedContext, SharedLeaseManager, setup_distributed
from .demand_supply_matrix import (
    CODE_ROOT,
    COMMON_CORE_M,
    COMMON_CORE_METRICS,
    CONFIG_A_ID,
    EXPERIMENT_PREQUENTIAL_PROBE,
    FROZEN_DEMAND_PREDICTION_SCHEMA,
    FROZEN_DEMAND_REL_PATH,
    PHASE_MEASUREMENT,
    ProspectiveNaturalBundle,
    ProspectiveRunSpec,
    _build_epoch_length_sorted_microbatches,
    _build_natural_run_model,
    _build_natural_run_optimizer,
    _cell_training_fields,
    _eval_autocast_ctx,
    _now_utc,
    _registered_run_readout,
    _require_schema,
    atomic_write_canonical_infosd_json,
    canonicalize_experiment_name,
    count_prospective_parameters,
)

PROBE_QUEUE_SCHEMA: str = "infosd_prequential_demand_probe_queue"
PROBE_RUN_RECEIPT_SCHEMA: str = "infosd_prequential_demand_probe_run"
# Capacity tiers in queue order: the two sizes with capacity to spare first, the small size last
PROBE_SCALE_GROUPS: tuple[tuple[str, ...], ...] = (("50m", "125m"), ("8m",))
# Learning rate: linear warm-up over this share of the pass's steps, then the peak rate to the end (no decay)
PROBE_LR_SCHEDULE: str = "constant"
PROBE_WARMUP_PASS_FRACTION: float = 0.05
# In-pass evaluations after these shares of the pass's steps (the last is the end of the pass); the earlier ones
# use fewer masking draws than the registered readout, the last uses the run spec's
PROBE_EVALUATION_PASS_FRACTIONS: tuple[float, ...] = tuple(2.0**-k for k in range(7, -1, -1))
PROBE_INTERMEDIATE_EVAL_DRAWS: int = 4
PROBE_GRAD_CLIP_MAX_NORM: float = 1.0
# Phase tag of a step record whose masked residues are coded under MLM-15% (`FIRST_PASS_PHASE` of the reader)
PROBE_STEP_PHASE: str = "mlm_15"
PROBE_EVALUATION_KEYS: tuple[str, ...] = (
    "L_T",
    "L_H",
    "L_F",
    "L_T_cal",
    "L_H_cal",
    "L_F_cal",
    "T_F_star",
    "Delta_cal",
    "delta_h_shared_cal",
    "delta_h_family",
    "delta_h_individual",
)


def probe_run_id(m_superfamilies: int, scale_id: str, seed: int) -> str:
    return f"prequential_probe_m{int(m_superfamilies)}_{scale_id}_seed{int(seed)}"


def probe_receipt_path(out_dir: Path | str, run_id: str) -> Path:
    return Path(out_dir).resolve() / "runs" / f"{run_id}.json"


def probe_step_log_dir(out_dir: Path | str) -> Path:
    return Path(out_dir).resolve() / "step_logs"


def probe_step_log_path(out_dir: Path | str, run_id: str) -> Path:
    """The run's one step-log segment, named as the flagship reader's `step_log_segment_path` names a segment
    that starts at step 0 (an interrupted run restarts from step 0 and rewrites it)."""
    return probe_step_log_dir(out_dir) / f"{run_id}.from_step_{0:09d}.jsonl"


def probe_evaluation_steps(n_steps: int) -> list[int]:
    """Steps after which a run is evaluated: `PROBE_EVALUATION_PASS_FRACTIONS` of the pass, the last at its end."""
    return sorted({max(1, int(round(f * int(n_steps)))) for f in PROBE_EVALUATION_PASS_FRACTIONS})


def build_probe_queue(
    queue_json: Path | str,
    *,
    frozen_demand_json: Path | str | None = None,
) -> dict[str, Any]:
    """Queue the probe on every M tier of the demand design, with the design's seeds and per-tier training
    settings (read from the committed demand predictions, which are not modified).

    A probe run differs from the design's run of the same tier and seed only in its length (one pass) and its
    learning-rate schedule (`PROBE_LR_SCHEDULE`). Order: seed, then M, then size, with the sizes of
    `PROBE_SCALE_GROUPS` group by group, so one seed of every M at the large sizes finishes first.
    """
    demand_path = Path(frozen_demand_json) if frozen_demand_json is not None else CODE_ROOT / FROZEN_DEMAND_REL_PATH
    demand = _require_schema(json.loads(demand_path.read_text(encoding="utf-8")), demand_path, FROZEN_DEMAND_PREDICTION_SCHEMA)
    design = demand["blind_design"]
    fit_m, check_m = [int(m) for m in demand["calibration_m_tiers"]], [int(m) for m in design["m_tiers"]]
    specs: list[ProspectiveRunSpec] = []
    for group in PROBE_SCALE_GROUPS:
        seeds = sorted({int(sd) for scale in group for sd in design["seeds_by_tier"][scale]})
        for seed in seeds:
            for m_val in (*fit_m, *check_m):
                for scale in group:
                    if seed not in design["seeds_by_tier"][scale]:
                        continue
                    fields = {
                        **_cell_training_fields(design, scale),
                        "epochs": 1,
                        "target_realized_tokens": int(design["global"]["target_d_tokens"]),
                        "lr_schedule": PROBE_LR_SCHEDULE,
                    }
                    specs.append(
                        ProspectiveRunSpec(
                            run_id=probe_run_id(m_val, scale, seed),
                            experiment=EXPERIMENT_PREQUENTIAL_PROBE,
                            phase=PHASE_MEASUREMENT,
                            m_superfamilies=m_val,
                            seed=seed,
                            **fields,
                        )
                    )
    payload = {
        "schema": PROBE_QUEUE_SCHEMA,
        "experiment": EXPERIMENT_PREQUENTIAL_PROBE,
        "created_at_utc": _now_utc(),
        "world_size": int(design["canonical_world_size"]),
        "common_core_m_superfamilies": COMMON_CORE_M,
        "fit_m_tiers": fit_m,
        "check_m_tiers": check_m,
        "n_specs": len(specs),
        "specs": [sp.to_dict() for sp in specs],
    }
    atomic_write_canonical_infosd_json(Path(queue_json).resolve(), payload)
    return payload


def _probe_evaluation(
    run_spec: ProspectiveRunSpec,
    backbone: nn.Module,
    stores: Mapping[str, PackedSequenceStore],
    core_holdout: PackedSequenceStore | None,
    ctx: DistributedContext,
    *,
    n_draws: int,
) -> dict[str, Any]:
    """The registered readout on the run's own splits and, with `core_holdout`, with the common-core tier's
    unseen homologs in place of the run's own (as `evaluate_common_core_holdout` scores them)."""
    spec = replace(run_spec, eval_draws=int(n_draws))
    own = _registered_run_readout(spec, backbone, stores, tokenizer=None, ctx=ctx)
    core = (
        own
        if core_holdout is None
        else _registered_run_readout(spec, backbone, {**stores, "unseen_homolog": core_holdout}, tokenizer=None, ctx=ctx)
    )
    return {
        "n_draws": int(n_draws),
        **{key: float(own[key]) for key in PROBE_EVALUATION_KEYS},
        "common_core": {key: float(core[key]) for key in COMMON_CORE_METRICS},
    }


def execute_probe_run(
    run_spec: ProspectiveRunSpec,
    out_dir: Path | str,
    *,
    bundle: ProspectiveNaturalBundle,
    ctx: DistributedContext,
    common_core_m: int = COMMON_CORE_M,
    lease_manager: SharedLeaseManager | None = None,
    active_lease: ActiveLease | None = None,
    heartbeat_interval_sec: float = 30.0,
) -> dict[str, Any]:
    """Train one probe run for a single pass, writing its step log and, at the end, its receipt.

    The model and the optimizer are built as the natural-data run of the same tier builds them; the data order of
    the pass and the masks follow the run seed as in that run's first epoch. Nothing is checkpointed: a pass is
    minutes long, and an interrupted run starts again from step 0.
    """
    if (
        canonicalize_experiment_name(run_spec.experiment) != EXPERIMENT_PREQUENTIAL_PROBE
        or run_spec.config_id != CONFIG_A_ID
        or run_spec.lr_schedule != PROBE_LR_SCHEDULE
        or int(run_spec.epochs) != 1
        or int(run_spec.grad_accum_steps) != 1
    ):
        raise ValueError(
            f"{run_spec.run_id!r} is not a probe run: expected experiment {EXPERIMENT_PREQUENTIAL_PROBE!r}, "
            f"{CONFIG_A_ID!r}, lr_schedule {PROBE_LR_SCHEDULE!r}, one epoch and no gradient accumulation"
        )
    out_root = Path(out_dir).resolve()
    receipt_path = probe_receipt_path(out_root, run_spec.run_id)
    step_log_path = probe_step_log_path(out_root, run_spec.run_id)
    if ctx.rank == 0:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        step_log_path.parent.mkdir(parents=True, exist_ok=True)

    prov = collect_runtime_provenance(run_spec)
    m_val, seed = int(run_spec.m_superfamilies), int(run_spec.seed)
    stores = bundle.load_tier_stores(m_val, eval_max_sequences=run_spec.eval_max_sequences)
    core_holdout = (
        None
        if m_val == int(common_core_m)
        else bundle.load_tier_stores(common_core_m, eval_max_sequences=run_spec.eval_max_sequences)["unseen_homolog"]
    )
    train = stores["train"]
    lengths = train.lengths

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    backbone, arch_spec, arch_meta = _build_natural_run_model(run_spec, train, tokenizer=None, device=ctx.device)
    counts = count_prospective_parameters(backbone)
    optimizer, opt_meta, peak_lr = _build_natural_run_optimizer(
        run_spec, backbone, arch_spec, world_size=ctx.world_size, device=ctx.device
    )
    train_model: nn.Module = backbone
    if ctx.is_distributed:
        ddp_kw = {"device_ids": [ctx.local_rank], "output_device": ctx.local_rank} if ctx.device.type == "cuda" else {}
        train_model = DDP(backbone, **ddp_kw)
    backbone.train()
    dropout_active = any(isinstance(mod, nn.Dropout) and mod.p > 0.0 for mod in backbone.modules())

    # The pass: the first epoch of the natural-data run's batching, every sequence in exactly one batch
    micro_bs = max(1, int(run_spec.batch_size))
    steps = _build_epoch_length_sorted_microbatches(
        lengths, micro_batch_size=micro_bs, world_size=ctx.world_size, seed=seed, epoch_1based=1
    )
    order = np.concatenate([idx for rank_slices in steps for idx in rank_slices])
    if not np.array_equal(np.sort(order), np.arange(train.n_sequences)):
        raise RuntimeError(f"The pass of {run_spec.run_id!r} does not hold every training sequence exactly once")
    n_steps = len(steps)
    warmup_steps = max(1, int(round(PROBE_WARMUP_PASS_FRACTION * n_steps)))
    evaluation_steps = probe_evaluation_steps(n_steps)

    step_log = None
    if ctx.rank == 0:
        step_log = step_log_path.open("w", encoding="utf-8")
        step_log.write(json.dumps({
            "record": "segment_header",
            "run_id": run_spec.run_id,
            "arch_family": run_spec.config_id,
            "scale_tier": run_spec.scale_id,
            "git_commit": prov["git_commit"],
            "config_sha256": prov["config_sha256"],
            "start_global_step": 0,
            "start_realized_tokens": 0,
            "world_size": int(ctx.world_size),
            # The flagship reader's roles beside this repository's counts: all parameters, the dense trunk
            # without embeddings, and the parameters every token uses
            "parameter_counts": {
                **counts,
                "P_total": int(counts["n_params_total"]),
                "P_trunk": int(counts["n_params_active_core"]),
                "P_active": int(counts["n_params_total"] - counts["n_params_sparse_engram"] - counts["n_params_sparse_moe"]),
            },
            "peak_lr": float(peak_lr),
            "index": f"train_M{m_val}.npz",
            "index_sha256": sha256_file(bundle.splits_dir / f"train_M{m_val}.npz"),
            "total_sequences": int(train.n_sequences),
            "total_sequence_tokens": int(train.total_tokens),
            "sampler_seed": seed,
            "global_batch_items": micro_bs * int(ctx.world_size),
            "n_seq_per_global_batch": micro_bs * int(ctx.world_size),
            "n_3d_per_global_batch": 0,
            "steps_per_sampler_epoch": n_steps,
            "sampler_epoch": 0,
            "started_utc": _now_utc(),
        }) + "\n")

    ac_ctx = _eval_autocast_ctx(ctx.device, run_spec.precision)
    t_start = time.perf_counter()
    last_heartbeat = t_start
    realized_tokens_seen, coded_total, bits_total, eval_wall_sec = 0, 0, 0.0, 0.0
    evaluations: list[dict[str, Any]] = []
    optimizer.zero_grad(set_to_none=True)
    try:
        for step, rank_slices in enumerate(steps, start=1):
            step_t0 = time.monotonic()
            mine = rank_slices[ctx.rank]
            # A rank without sequences in the last step runs a zero-weight forward so the ranks stay in step
            idle = mine.size == 0
            n_active = sum(1 for idx in rank_slices if idx.size > 0)
            gen = torch.Generator(device=ctx.device)
            gen.manual_seed(seed + 1_000_003 + 97 * (step - 1) + ctx.rank)
            tokens, tok_lengths = train.collate_indices(
                np.zeros(1, dtype=np.int64) if idle else mine, device=ctx.device, pad_to_multiple=8
            )
            batch = prepare_mlm15_batch(
                tokens, tok_lengths, mask_fraction=float(run_spec.training_mask_rate), objective="mlm_15", generator=gen
            )
            with ac_ctx:
                logits = train_model(batch.input_ids, batch.attention_mask, right_padded=True)
            loss = compute_objective_loss(logits, batch)  # nats per masked residue, before this batch's update
            n_coded = 0.0 if idle else float(batch.loss_mask.sum().item())
            code = torch.tensor(
                [n_coded, n_coded * float(loss.detach().double().item()) / LN2], dtype=torch.float64, device=ctx.device
            )
            (loss * (0.0 if idle else float(ctx.world_size) / float(n_active))).backward()
            if ctx.is_distributed:
                dist.all_reduce(code, op=dist.ReduceOp.SUM)
            step_coded, step_bits = int(round(code[0].item())), float(code[1].item())
            if not math.isfinite(step_bits):
                raise FloatingPointError(f"Non-finite code length at step {step} of {run_spec.run_id!r}")

            lr_multiplier = min(1.0, float(step) / float(warmup_steps))
            set_optimizer_lr(optimizer, peak_lr * lr_multiplier, peak_lr=peak_lr)
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=PROBE_GRAD_CLIP_MAX_NORM)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step_tokens = int(sum(int(lengths[idx].sum()) for idx in rank_slices))
            realized_tokens_seen += step_tokens
            coded_total += step_coded
            bits_total += step_bits
            if step_log is not None:
                step_log.write(json.dumps({
                    "global_step": step,
                    "realized_tokens_seen": realized_tokens_seen,
                    "step_tokens": step_tokens,
                    "sampler_epoch": 0,
                    "phase": PROBE_STEP_PHASE,
                    "lr_multiplier": lr_multiplier,
                    "loss_total": step_bits * LN2 / step_coded,
                    "seq_doc_coded_tokens": step_coded,
                    "seq_doc_code_bits": step_bits,
                    "struct_doc_coded_tokens": 0,
                    "struct_doc_code_bits": 0.0,
                    "step_wall_sec": round(time.monotonic() - step_t0, 4),
                    "unix_time": round(time.time(), 3),
                }) + "\n")

            if step in evaluation_steps:
                eval_t0 = time.perf_counter()
                n_draws = int(run_spec.eval_draws) if step == n_steps else min(PROBE_INTERMEDIATE_EVAL_DRAWS, int(run_spec.eval_draws))
                evaluations.append({
                    "global_step": step,
                    "realized_tokens_seen": realized_tokens_seen,
                    **_probe_evaluation(run_spec, backbone, stores, core_holdout, ctx, n_draws=n_draws),
                })
                eval_wall_sec += time.perf_counter() - eval_t0
            now = time.perf_counter()
            if ctx.rank == 0 and lease_manager is not None and active_lease is not None and (
                step in evaluation_steps or now - last_heartbeat >= float(heartbeat_interval_sec)
            ):
                lease_manager.heartbeat(active_lease)
                last_heartbeat = now
    finally:
        if step_log is not None:
            step_log.close()

    if ctx.rank != 0:
        return {"run_id": run_spec.run_id, "status": "complete"}
    receipt: dict[str, Any] = {
        "schema": PROBE_RUN_RECEIPT_SCHEMA,
        "status": "complete",
        "completed_at_utc": _now_utc(),
        "run_id": run_spec.run_id,
        "experiment": EXPERIMENT_PREQUENTIAL_PROBE,
        "config_id": run_spec.config_id,
        "scale_id": run_spec.scale_id,
        "seed": seed,
        "m_superfamilies": m_val,
        "realized_dataset_d_tokens": int(train.total_tokens),
        "n_training_sequences": int(train.n_sequences),
        "single_pass": {
            "n_steps": n_steps,
            "realized_tokens_seen": realized_tokens_seen,
            "coded_tokens": coded_total,
            "code_bits": bits_total,
            "mean_bits_per_coded_token": bits_total / coded_total,
            "prequential_loss": (
                "bits per masked residue of each batch in its training forward pass, before that batch's update; "
                + ("dropout is active in that pass" if dropout_active else "the model has no active dropout")
            ),
        },
        "learner": {
            "optimizer": run_spec.optimizer,
            "optimizer_meta": opt_meta,
            "global_batch_sequences": micro_bs * int(ctx.world_size),
            "world_size": int(ctx.world_size),
            "mean_step_tokens": realized_tokens_seen / n_steps,
            "peak_lr": float(peak_lr),
            "muon_lr": float(run_spec.muon_lr),
            "weight_decay": float(run_spec.weight_decay),
            "lr_schedule": "linear warm-up over warmup_steps, then constant at the peak rate",
            "warmup_steps": warmup_steps,
            "grad_clip_max_norm": PROBE_GRAD_CLIP_MAX_NORM,
            "training_mask_rate": float(run_spec.training_mask_rate),
            "precision": run_spec.precision,
        },
        "parameter_counts": counts,
        "architecture_meta": arch_meta,
        "run_spec": run_spec.to_dict(),
        "provenance": prov,
        "step_log": {"file": step_log_path.name, "sha256": sha256_file(step_log_path)},
        "common_core_m_superfamilies": int(common_core_m),
        "evaluations": evaluations,
        "wall_sec": round(time.perf_counter() - t_start, 3),
        "evaluation_wall_sec": round(eval_wall_sec, 3),
    }
    if lease_manager is not None and active_lease is not None and not lease_manager.verify_ownership(active_lease):
        raise RuntimeError(f"Lost lease ownership before publishing {run_spec.run_id!r}")
    atomic_write_canonical_infosd_json(receipt_path, receipt)
    return receipt


def run_probe_worker_queue(
    queue_json: Path | str,
    out_dir: Path | str,
    *,
    bundle_dir: Path | str,
    max_runs: int | None = None,
    device: torch.device | str | None = None,
    heartbeat_interval_sec: float = 30.0,
) -> dict[str, Any]:
    """Claim and execute the queue's pending probe runs; several workers may share `out_dir`.

    The world size must be the queue's: the global batch, and with it the learner whose code length is
    measured, follows from it.
    """
    q_path = Path(queue_json).resolve()
    queue = _require_schema(json.loads(q_path.read_text(encoding="utf-8")), q_path, PROBE_QUEUE_SCHEMA)
    specs = [ProspectiveRunSpec.from_dict(item) for item in queue["specs"]]
    out_root = Path(out_dir).resolve()
    ctx = setup_distributed(device=device)
    if int(ctx.world_size) != int(queue["world_size"]):
        raise RuntimeError(f"The probe queue is for world size {queue['world_size']}, this worker has {ctx.world_size}")
    bundle = ProspectiveNaturalBundle(bundle_dir)
    lease_mgr = SharedLeaseManager(out_root / "leases") if ctx.rank == 0 else None

    completed: list[str] = []
    skipped: list[str] = []
    for sp in specs:
        if max_runs is not None and len(completed) >= int(max_runs):
            break
        # Rank 0 decides for every rank: 0 = run by another worker, 1 = claimed, 2 = already complete
        state, lease = 0, None
        if lease_mgr is not None:
            if probe_receipt_path(out_root, sp.run_id).is_file():
                state = 2
            else:
                lease = lease_mgr.try_claim(sp.run_id)
                state = 1 if lease is not None else 0
        if ctx.is_distributed:
            flag = torch.tensor([state], dtype=torch.int64, device=ctx.device)
            dist.broadcast(flag, src=0)
            state = int(flag.item())
        if state == 2:
            skipped.append(sp.run_id)
        if state != 1:
            continue
        try:
            execute_probe_run(
                sp,
                out_root,
                bundle=bundle,
                ctx=ctx,
                common_core_m=int(queue["common_core_m_superfamilies"]),
                lease_manager=lease_mgr,
                active_lease=lease,
                heartbeat_interval_sec=heartbeat_interval_sec,
            )
            if ctx.is_distributed:
                dist.barrier()
            completed.append(sp.run_id)
        finally:
            if lease is not None and lease.path.is_file():
                with contextlib.suppress(OSError):
                    lease.path.unlink()
    return {"status": "ok", "completed_run_ids": completed, "already_complete_run_ids": skipped}


__all__ = [
    "PROBE_EVALUATION_PASS_FRACTIONS",
    "PROBE_INTERMEDIATE_EVAL_DRAWS",
    "PROBE_LR_SCHEDULE",
    "PROBE_QUEUE_SCHEMA",
    "PROBE_RUN_RECEIPT_SCHEMA",
    "PROBE_SCALE_GROUPS",
    "PROBE_WARMUP_PASS_FRACTION",
    "build_probe_queue",
    "execute_probe_run",
    "probe_evaluation_steps",
    "probe_receipt_path",
    "probe_run_id",
    "probe_step_log_dir",
    "probe_step_log_path",
    "run_probe_worker_queue",
]
