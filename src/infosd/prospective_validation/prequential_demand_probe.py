"""Single-pass prequential demand probe on the fixed-D nested bundles of the demand-diversity matrix.

Each run makes one pass over a tier's training set, every sequence exactly once, with Config A under `MLM-15%`
at a constant learning rate after a short warm-up. For every optimizer step it logs the number of masked residues
scored, `n_s`, and their summed code length in bits, `b_s`, on that batch before the batch's update. Every
sequence is new when it is scored, so the stream is a prequential code under the masked objective and the bits
absorbed up to step `t` are `K_hat(t) = sum_{s<=t} b_s - level(t) * sum_{s<=t} n_s`.

The step log has the format of the flagship trainer's, and the analysis reads it with
`panmodal_arena.prequential_demand.read_step_log` and `estimate_prequential_demand`, so the probe and the
flagship's first pass are computed by one function, in the one estimator module. A measurement: no frozen file, no gate, no verdict. A
prequential code length belongs to its learner, so batch, learning rate and warm-up are recorded in each receipt.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import contextlib
from dataclasses import dataclass, replace
from functools import partial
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
from ..core.io import write_json_with_sha256
from ..memory_capacity.optimizers import set_optimizer_lr
from ..panmodal_arena import prequential_demand
from ..provenance import collect_runtime_provenance
from ..supply_demand.corpus import sha256_file
from ..supply_demand.objectives import PackedSequenceStore, PreparedBatch, compute_objective_loss, prepare_mlm15_batch
from ..supply_demand.training import ActiveLease, DistributedContext, SharedLeaseManager, setup_distributed
from .demand_supply_matrix import (
    CODE_ROOT,
    COMMON_CORE_M,
    COMMON_CORE_METRICS,
    CONFIG_A_ID,
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    EXPERIMENT_PREQUENTIAL_PROBE,
    FROZEN_DEMAND_PREDICTION_SCHEMA,
    FROZEN_DEMAND_REL_PATH,
    MIN_VALID_BOOTSTRAP_FRACTION,
    PHASE_MEASUREMENT,
    POOLED_SCALE_BOOTSTRAP_NOTE,
    ProspectiveNaturalBundle,
    ProspectiveRunSpec,
    _build_epoch_length_sorted_microbatches,
    _build_natural_run_model,
    _build_natural_run_optimizer,
    _cell_training_fields,
    _curve_seed_sd,
    _eval_autocast_ctx,
    _now_utc,
    _pi95,
    _registered_run_readout,
    _require_schema,
    _tier_mean_draws,
    canonicalize_experiment_name,
    count_prospective_parameters,
    resolve_git_head_commit,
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
    """The run's one step-log segment, starting at step 0 (an interrupted run restarts there and rewrites it)."""
    return prequential_demand.step_log_segment_path(probe_step_log_dir(out_dir), run_id, 0)


def _pass_step(n_steps: int, fraction: float) -> int:
    return max(1, int(round(float(fraction) * int(n_steps))))


def probe_evaluation_steps(n_steps: int) -> list[int]:
    """Steps after which a run is evaluated: `PROBE_EVALUATION_PASS_FRACTIONS` of the pass, the last at its end."""
    return sorted({_pass_step(n_steps, f) for f in PROBE_EVALUATION_PASS_FRACTIONS})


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
    write_json_with_sha256(Path(queue_json).resolve(), payload)
    return payload


@dataclass
class _Learner:
    backbone: nn.Module
    train_model: nn.Module
    optimizer: torch.optim.Optimizer
    optimizer_meta: dict[str, Any]
    peak_lr: float
    parameter_counts: dict[str, int]
    architecture_meta: dict[str, Any]


def _require_probe_spec(run_spec: ProspectiveRunSpec) -> None:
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


def _build_learner(run_spec: ProspectiveRunSpec, train: PackedSequenceStore, ctx: DistributedContext) -> _Learner:
    """Model and optimizer as the natural-data run of the same tier builds them, initialized from the run seed."""
    seed = int(run_spec.seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    backbone, arch_spec, arch_meta = _build_natural_run_model(run_spec, train, tokenizer=None, device=ctx.device)
    optimizer, opt_meta, peak_lr = _build_natural_run_optimizer(
        run_spec, backbone, arch_spec, world_size=ctx.world_size, device=ctx.device
    )
    train_model: nn.Module = backbone
    if ctx.is_distributed:
        ddp_kw = {"device_ids": [ctx.local_rank], "output_device": ctx.local_rank} if ctx.device.type == "cuda" else {}
        train_model = DDP(backbone, **ddp_kw)
    backbone.train()
    return _Learner(backbone, train_model, optimizer, opt_meta, float(peak_lr), count_prospective_parameters(backbone), arch_meta)


def _learner_record(run_spec: ProspectiveRunSpec, learner: _Learner, ctx: DistributedContext, **schedule: Any) -> dict[str, Any]:
    return {
        "optimizer": run_spec.optimizer,
        "optimizer_meta": learner.optimizer_meta,
        "global_batch_sequences": max(1, int(run_spec.batch_size)) * int(ctx.world_size),
        "world_size": int(ctx.world_size),
        "peak_lr": learner.peak_lr,
        "muon_lr": float(run_spec.muon_lr),
        "weight_decay": float(run_spec.weight_decay),
        "grad_clip_max_norm": PROBE_GRAD_CLIP_MAX_NORM,
        "training_mask_rate": float(run_spec.training_mask_rate),
        "precision": run_spec.precision,
        **schedule,
    }


def _epoch_batches(
    run_spec: ProspectiveRunSpec, train: PackedSequenceStore, ctx: DistributedContext, epoch_1based: int
) -> list[list[np.ndarray]]:
    """The optimizer steps of one pass over `train`, each a list of per-rank sequence indices, as a natural-data
    run batches that epoch: every sequence in exactly one batch."""
    return _build_epoch_length_sorted_microbatches(
        train.lengths,
        micro_batch_size=max(1, int(run_spec.batch_size)),
        world_size=ctx.world_size,
        seed=int(run_spec.seed),
        epoch_1based=epoch_1based,
    )


# A step's masked batch from `(tokens, lengths, sequence indices, pass index, generator)`
PrepareBatch = Callable[[torch.Tensor, torch.Tensor, np.ndarray, int, torch.Generator], PreparedBatch]


def _random_mask_batch(run_spec: ProspectiveRunSpec) -> PrepareBatch:
    """The training objective's batch: a fresh random mask at the run's mask rate."""

    def prepare(tokens: torch.Tensor, lengths: torch.Tensor, _indices: np.ndarray, _pass: int, gen: torch.Generator) -> PreparedBatch:
        return prepare_mlm15_batch(tokens, lengths, mask_fraction=float(run_spec.training_mask_rate), objective="mlm_15", generator=gen)

    return prepare


def _train_steps(
    run_spec: ProspectiveRunSpec,
    learner: _Learner,
    train: PackedSequenceStore,
    ctx: DistributedContext,
    *,
    passes: Iterable[list[list[np.ndarray]]],
    prepare: PrepareBatch,
    warmup_steps: int,
    lr_scale: float = 1.0,
    start_step: int = 0,
) -> Iterator[dict[str, Any]]:
    """Train through `passes`, yielding after every optimizer step what that step scored before its update: the
    masked residues of its batch over all ranks and their code length in bits. The learning rate rises linearly
    over `warmup_steps` and then stays at `lr_scale` times the peak rate. A resumed run passes the steps it has
    already taken as `start_step`: they are skipped without training, so the masks and the learning rate, which
    are functions of the step's position, continue unchanged."""
    seed = int(run_spec.seed)
    ac_ctx = _eval_autocast_ctx(ctx.device, run_spec.precision)
    step = 0
    learner.optimizer.zero_grad(set_to_none=True)
    for pass_index, steps in enumerate(passes):
        for step_in_pass, rank_slices in enumerate(steps, start=1):
            step += 1
            if step <= start_step:
                continue
            step_t0 = time.monotonic()
            mine = rank_slices[ctx.rank]
            # A rank without sequences in the last step runs a zero-weight forward so the ranks stay in step
            idle = mine.size == 0
            indices = np.zeros(1, dtype=np.int64) if idle else mine
            n_active = sum(1 for idx in rank_slices if idx.size > 0)
            gen = torch.Generator(device=ctx.device)
            gen.manual_seed(seed + 1_000_003 * (pass_index + 1) + 97 * (step_in_pass - 1) + ctx.rank)
            tokens, tok_lengths = train.collate_indices(indices, device=ctx.device, pad_to_multiple=8)
            batch = prepare(tokens, tok_lengths, indices, pass_index, gen)
            with ac_ctx:
                logits = learner.train_model(batch.input_ids, batch.attention_mask, right_padded=True)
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
            set_optimizer_lr(learner.optimizer, learner.peak_lr * float(lr_scale) * lr_multiplier, peak_lr=learner.peak_lr)
            torch.nn.utils.clip_grad_norm_(learner.backbone.parameters(), max_norm=PROBE_GRAD_CLIP_MAX_NORM)
            learner.optimizer.step()
            learner.optimizer.zero_grad(set_to_none=True)
            yield {
                "global_step": step,
                "pass": pass_index,
                "step_in_pass": step_in_pass,
                "step_tokens": int(sum(int(train.lengths[idx].sum()) for idx in rank_slices)),
                "coded_tokens": step_coded,
                "code_bits": step_bits,
                "lr_multiplier": lr_multiplier,
                "step_wall_sec": round(time.monotonic() - step_t0, 4),
            }


def _heartbeat(lease_manager: SharedLeaseManager | None, active_lease: ActiveLease | None) -> None:
    if lease_manager is not None and active_lease is not None:
        lease_manager.heartbeat(active_lease)


def _publish(
    receipt_path: Path, receipt: dict[str, Any], lease_manager: SharedLeaseManager | None, active_lease: ActiveLease | None
) -> None:
    if lease_manager is not None and active_lease is not None and not lease_manager.verify_ownership(active_lease):
        raise RuntimeError(f"Lost lease ownership before publishing {receipt['run_id']!r}")
    write_json_with_sha256(receipt_path, receipt)


def _run_online_stream(
    run_spec: ProspectiveRunSpec,
    out_root: Path,
    ctx: DistributedContext,
    train: PackedSequenceStore,
    *,
    index: tuple[str, str],
    n_passes: int,
    prepare: PrepareBatch,
    evaluation_steps: Callable[[int], Sequence[int]],
    evaluate: Callable[[_Learner, Mapping[str, Any]], dict[str, Any]],
    lease_manager: SharedLeaseManager | None,
    active_lease: ActiveLease | None,
    heartbeat_interval_sec: float,
) -> dict[str, Any]:
    """Code `train` online, writing the step log in the flagship's format, and return the parts of a receipt.

    The stream is `n_passes` passes over `train` in one order, the first epoch of the natural-data run's batching;
    `prepare` says which residues a pass hides, and each step's hidden residues are scored before the update that
    learns from them. `evaluation_steps` maps the steps of a pass to the global steps after which `evaluate` is
    called with the learner and the step (`final` marks the last step). `index` names the training set and gives
    its digest. Nothing is checkpointed: an interrupted run starts again from step 0.
    """
    step_log_path = probe_step_log_path(out_root, run_spec.run_id)
    if ctx.rank == 0:
        probe_receipt_path(out_root, run_spec.run_id).parent.mkdir(parents=True, exist_ok=True)
        step_log_path.parent.mkdir(parents=True, exist_ok=True)
    prov = collect_runtime_provenance(run_spec)
    learner = _build_learner(run_spec, train, ctx)
    counts = learner.parameter_counts
    dropout_active = any(isinstance(mod, nn.Dropout) and mod.p > 0.0 for mod in learner.backbone.modules())

    steps = _epoch_batches(run_spec, train, ctx, 1)
    order = np.concatenate([idx for rank_slices in steps for idx in rank_slices])
    if not np.array_equal(np.sort(order), np.arange(train.n_sequences)):
        raise RuntimeError(f"A pass of {run_spec.run_id!r} does not hold every training sequence exactly once")
    steps_per_pass = len(steps)
    n_steps = steps_per_pass * int(n_passes)
    warmup_steps = max(1, int(round(PROBE_WARMUP_PASS_FRACTION * steps_per_pass)))
    due = set(evaluation_steps(steps_per_pass))
    global_batch = max(1, int(run_spec.batch_size)) * int(ctx.world_size)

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
            "peak_lr": learner.peak_lr,
            "index": index[0],
            "index_sha256": index[1],
            "total_sequences": int(train.n_sequences),
            "total_sequence_tokens": int(train.total_tokens),
            "sampler_seed": int(run_spec.seed),
            "global_batch_items": global_batch,
            "n_seq_per_global_batch": global_batch,
            "n_3d_per_global_batch": 0,
            "steps_per_sampler_epoch": steps_per_pass,
            "sampler_epoch": 0,
            "started_utc": _now_utc(),
        }) + "\n")

    t_start = time.perf_counter()
    last_heartbeat = t_start
    realized_tokens_seen, coded_total, bits_total, eval_wall_sec = 0, 0, 0.0, 0.0
    evaluations: list[dict[str, Any]] = []
    try:
        for st in _train_steps(
            run_spec, learner, train, ctx, passes=[steps] * int(n_passes), prepare=prepare, warmup_steps=warmup_steps
        ):
            step = int(st["global_step"])
            realized_tokens_seen += st["step_tokens"]
            coded_total += st["coded_tokens"]
            bits_total += st["code_bits"]
            if step_log is not None:
                step_log.write(json.dumps({
                    "global_step": step,
                    "realized_tokens_seen": realized_tokens_seen,
                    "step_tokens": st["step_tokens"],
                    "sampler_epoch": st["pass"],
                    "phase": prequential_demand.FIRST_PASS_PHASE,
                    "lr_multiplier": st["lr_multiplier"],
                    "loss_total": st["code_bits"] * LN2 / st["coded_tokens"],
                    "seq_doc_coded_tokens": st["coded_tokens"],
                    "seq_doc_code_bits": st["code_bits"],
                    "struct_doc_coded_tokens": 0,
                    "struct_doc_code_bits": 0.0,
                    "step_wall_sec": st["step_wall_sec"],
                    "unix_time": round(time.time(), 3),
                }) + "\n")
            if step in due:
                eval_t0 = time.perf_counter()
                evaluations.append({
                    "global_step": step,
                    "realized_tokens_seen": realized_tokens_seen,
                    **evaluate(learner, {**st, "steps_per_pass": steps_per_pass, "final": step == n_steps}),
                })
                eval_wall_sec += time.perf_counter() - eval_t0
            now = time.perf_counter()
            if ctx.rank == 0 and (step in due or now - last_heartbeat >= float(heartbeat_interval_sec)):
                _heartbeat(lease_manager, active_lease)
                last_heartbeat = now
    finally:
        if step_log is not None:
            step_log.close()

    return {
        "stream": {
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
        "learner": _learner_record(
            run_spec,
            learner,
            ctx,
            mean_step_tokens=realized_tokens_seen / n_steps,
            lr_schedule="linear warm-up over warmup_steps, then constant at the peak rate",
            warmup_steps=warmup_steps,
        ),
        "parameter_counts": counts,
        "architecture_meta": learner.architecture_meta,
        "run_spec": run_spec.to_dict(),
        "provenance": prov,
        "step_log": {"file": step_log_path.name, "sha256": sha256_file(step_log_path)} if ctx.rank == 0 else None,
        "evaluations": evaluations,
        "wall_sec": round(time.perf_counter() - t_start, 3),
        "evaluation_wall_sec": round(eval_wall_sec, 3),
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
    """Train one probe run for a single pass over its tier, writing its step log and, at the end, its receipt.

    The model and the optimizer are built as the natural-data run of the same tier builds them; the data order of
    the pass and the masks follow the run seed as in that run's first epoch. Along the pass the registered readout
    is taken on the run's own splits and with the common-core tier's unseen homologs in place of its own (as
    `evaluate_common_core_holdout` scores them), with fewer masking draws before the end of the pass.
    """
    _require_probe_spec(run_spec)
    out_root = Path(out_dir).resolve()
    m_val = int(run_spec.m_superfamilies)
    stores = bundle.load_tier_stores(m_val, eval_max_sequences=run_spec.eval_max_sequences)
    core_stores = (
        None
        if m_val == int(common_core_m)
        else {**stores, "unseen_homolog": bundle.load_tier_stores(common_core_m, eval_max_sequences=run_spec.eval_max_sequences)["unseen_homolog"]}
    )
    train = stores["train"]

    def evaluate(learner: _Learner, st: Mapping[str, Any]) -> dict[str, Any]:
        n_draws = int(run_spec.eval_draws) if st["final"] else min(PROBE_INTERMEDIATE_EVAL_DRAWS, int(run_spec.eval_draws))
        spec = replace(run_spec, eval_draws=n_draws)
        own = _registered_run_readout(spec, learner.backbone, stores, tokenizer=None, ctx=ctx)
        core = own if core_stores is None else _registered_run_readout(spec, learner.backbone, core_stores, tokenizer=None, ctx=ctx)
        return {
            "n_draws": n_draws,
            **{key: float(own[key]) for key in PROBE_EVALUATION_KEYS},
            "common_core": {key: float(core[key]) for key in COMMON_CORE_METRICS},
        }

    index_file = bundle.splits_dir / f"train_M{m_val}.npz"
    parts = _run_online_stream(
        run_spec,
        out_root,
        ctx,
        train,
        index=(index_file.name, sha256_file(index_file) if ctx.rank == 0 else ""),
        n_passes=1,
        prepare=_random_mask_batch(run_spec),
        evaluation_steps=probe_evaluation_steps,
        evaluate=evaluate,
        lease_manager=lease_manager,
        active_lease=active_lease,
        heartbeat_interval_sec=heartbeat_interval_sec,
    )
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
        "seed": int(run_spec.seed),
        "m_superfamilies": m_val,
        "realized_dataset_d_tokens": int(train.total_tokens),
        "n_training_sequences": int(train.n_sequences),
        "single_pass": parts.pop("stream"),
        "common_core_m_superfamilies": int(common_core_m),
        **parts,
    }
    _publish(probe_receipt_path(out_root, run_spec.run_id), receipt, lease_manager, active_lease)
    return receipt


def _work_through(
    runs: Sequence[tuple[str, Callable[[SharedLeaseManager | None, ActiveLease | None], Any]]],
    out_root: Path,
    ctx: DistributedContext,
    max_runs: int | None,
) -> dict[str, Any]:
    """Claim and execute the pending `(run id, execute)` items in order; several workers may share `out_root`.
    An item that returns `"status": "preempted"` (it has checkpointed) ends the pass with that status."""
    lease_mgr = SharedLeaseManager(out_root / "leases") if ctx.rank == 0 else None
    completed: list[str] = []
    skipped: list[str] = []
    for run_id, execute in runs:
        if max_runs is not None and len(completed) >= int(max_runs):
            break
        # Rank 0 decides for every rank: 0 = run by another worker, 1 = claimed, 2 = already complete
        state, lease = 0, None
        if lease_mgr is not None:
            if probe_receipt_path(out_root, run_id).is_file():
                state = 2
            else:
                lease = lease_mgr.try_claim(run_id)
                state = 1 if lease is not None else 0
        if ctx.is_distributed:
            flag = torch.tensor([state], dtype=torch.int64, device=ctx.device)
            dist.broadcast(flag, src=0)
            state = int(flag.item())
        if state == 2:
            skipped.append(run_id)
        if state != 1:
            continue
        try:
            result = execute(lease_mgr, lease)
            if ctx.is_distributed:
                dist.barrier()
            if isinstance(result, Mapping) and result.get("status") == "preempted":
                return {"status": "preempted", "exit_code": int(result["exit_code"]), "preempted_run_id": run_id, "completed_run_ids": completed}
            completed.append(run_id)
        finally:
            if lease is not None and lease.path.is_file():
                with contextlib.suppress(OSError):
                    lease.path.unlink()
    return {"status": "ok", "completed_run_ids": completed, "already_complete_run_ids": skipped}


def _queue_and_context(
    queue_json: Path | str, schema: str, device: torch.device | str | None
) -> tuple[dict[str, Any], DistributedContext]:
    """A queue and the worker's context. The world size must be the queue's: the global batch, and with it the
    learner whose code length is measured, follows from it."""
    q_path = Path(queue_json).resolve()
    queue = _require_schema(json.loads(q_path.read_text(encoding="utf-8")), q_path, schema)
    ctx = setup_distributed(device=device)
    if int(ctx.world_size) != int(queue["world_size"]):
        raise RuntimeError(f"The probe queue is for world size {queue['world_size']}, this worker has {ctx.world_size}")
    return queue, ctx


def run_probe_worker_queue(
    queue_json: Path | str,
    out_dir: Path | str,
    *,
    bundle_dir: Path | str,
    max_runs: int | None = None,
    device: torch.device | str | None = None,
    heartbeat_interval_sec: float = 30.0,
) -> dict[str, Any]:
    """Claim and execute the pending runs of the single-pass queue (`build_probe_queue`)."""
    queue, ctx = _queue_and_context(queue_json, PROBE_QUEUE_SCHEMA, device)
    out_root = Path(out_dir).resolve()
    bundle = ProspectiveNaturalBundle(bundle_dir)

    def task(sp: ProspectiveRunSpec) -> Callable[[SharedLeaseManager | None, ActiveLease | None], Any]:
        return lambda lease_mgr, lease: execute_probe_run(
            sp,
            out_root,
            bundle=bundle,
            ctx=ctx,
            common_core_m=int(queue["common_core_m_superfamilies"]),
            lease_manager=lease_mgr,
            active_lease=lease,
            heartbeat_interval_sec=heartbeat_interval_sec,
        )

    specs = [ProspectiveRunSpec.from_dict(item) for item in queue["specs"]]
    return _work_through([(sp.run_id, task(sp)) for sp in specs], out_root, ctx, max_runs)


# --------------------------------------------------------------------------- #
# Analysis: K_hat per run from the flagship's estimator, its dependence on M, and the demand laws fitted to it
# --------------------------------------------------------------------------- #

PROBE_ANALYSIS_SCHEMA: str = "infosd_prequential_demand_probe_analysis"
# Trailing windows, in optimizer steps, for the estimator's online level (a pass of the design has about 600 steps)
PROBE_LEVEL_WINDOW_STEPS: tuple[int, ...] = (8, 16, 32, 64)
PROBE_REFERENCE_WINDOW_STEPS: int = 32
# K_hat counts as plateaued when the last doubling of the data adds less than this share to it
PROBE_PLATEAU_MAX_GROWTH: float = 0.10
ONE_MEASUREMENT_TWO_READINGS_NOTE: str = (
    "The family-count slope at fixed total data and the per-family slope along the same runs are one measurement, "
    "not two. With a fixed total corpus the sequences per family go as n = D / M, so the per-family function "
    "f(n) = K_hat / M has slope 1 - s in log n, where s is the slope of log K_hat on log M, identically and at "
    "every capacity; `identity_residual` is what is left of that identity once each tier's realised training "
    "residues are used, and it is zero exactly when every tier holds the same total corpus. So a reading of the "
    "family-count axis as flat and a reading of the per-family axis as linear are the same number stated twice: "
    "whoever accepts the retraction of one has retracted the other, and reporting both as findings double-counts "
    "one measurement. Both also carry the same contamination with opposite sign. If an estimator returns a "
    "fraction phi of the truth and phi falls with depth, the measured slope is s_true - dlog phi / dlog n, which "
    "moves s down and 1 - s up, so a declining estimator efficiency produces this whole signature with no fact "
    "about family structure behind it. Neither reading can be set against the published exponent in any case: "
    "that exponent was fitted on arms holding exactly 32 sequences per family, whose corpora grow linearly with "
    "M, while these tiers divide one fixed corpus, so the two hold different quantities constant."
)

PROBE_PRIMARY_LEVEL: str = "online_window"
PROBE_LEVELS: dict[str, str] = {
    "online_window": "mean of the run's own prequential loss over the trailing reference window of steps",
    "L_H": "held-out loss on the run's own unseen homologs after the same step (uncalibrated, as the stream is coded)",
}
PROBE_DEMAND_LAWS: dict[str, str] = {
    "three_parameter": (
        "K_shared + A M^alpha through the three calibration tier means: exactly determined (zero degrees of "
        "freedom), so it reproduces those means whatever they are"
    ),
    "published_alpha": "K_shared + A M^alpha with alpha fixed at the published value: least squares, one degree of freedom",
    "pure_power_law": "A M^alpha: least squares on ln K_hat, one degree of freedom",
}
PROBE_MEASUREMENT_NOTE: str = (
    "K_hat is the code length a learner paid above its own level at the end of the pass. It belongs to that learner "
    "(batch, learning rate, warm-up) and counts the masked residues that were scored, about 15% of the corpus. "
    "Where the loss is still falling at the end of the pass K_hat has no limit and its value is set by D. At fixed "
    "D the data per superfamily falls as 1/M, so K_hat(M) mixes the number of superfamilies with how far each "
    "one's learning got: an exponent fitted here is not the exponent of K_family = A M^alpha at saturation. An "
    "extrapolation in M keeps D, the learner and one pass as in the probe; the estimate along the pass "
    "(`along_pass`) is the same learner's reading on a prefix of the corpus."
)
PROBE_FAMILY_COUNT_NOTE: str = (
    "The total single-pass code length rises with M at fixed D: the same residues carry more superfamilies, so the "
    "stream is harder to code. That rise is a lower bound on the family term of a demand law. One pass under-learns "
    "family structure -- K_hat is still rising at the end of the pass (`plateau`) -- so more passes over the same "
    "families would pay more for them, never less. The rise is the family-count effect only where it exceeds both "
    "scales of noise reported beside it: the seed spread at the smallest tier and the difference between the probe's "
    "two capacities at a matched tier."
)
PROBE_TOTAL_CODE_NOTE: str = (
    "The single-pass code length is not a description length of the corpus. It codes only the masked residues that "
    "were scored (`coded_fraction`, about 15%), each one conditioned on the residues left visible, so it is a "
    "conditional code for that subset and bounds no description of the whole corpus: "
    "`published_K_reuse_over_single_pass_code` is reported for scale, not as a bound. What does bound demand from "
    "above is the corpus's raw size, `residues * log2(symbols)`, which no description length exceeds; with "
    "K = K_reuse + K_individual and both terms non-negative it gives K_reuse <= raw size "
    "(`published_K_reuse_over_raw_size`). Demand's own target is the reusable part of the code, not the total, which "
    "also holds K_individual, so bounding demand by the total is valid but loose by the ratio of the total to K_hat. "
    "From one pass K_hat is itself a lower bound on the reusable part, its level not being converged. The probe "
    "therefore bounds demand from below and the raw size bounds it from above; neither makes the total code the "
    "upper bound. A reusable demand that contains no data volume at all cannot be the description length of any "
    "particular corpus, and the published K_reuse contains none: it is a function of M alone. At fixed M a small "
    "enough D therefore carries it past the raw size of the very corpus it claims to describe, which no "
    "description length can do, and `published_law_against_its_own_corpora` is where that happens."
)
# The family count is the independent variable of the whole demand law, so where it comes from is part of the
# law. The sealed receipt breaks it down, and the components are not one kind of object: the corpus builder
# groups metagenomic sequences by a prefix of the record id, which is the assembly the protein came from, and
# counts those groups beside curated families. Such a group is not a protein family, so the count it
# contributes is not a family count, and `M` is not measuring what the law says it measures.
FAMILY_COUNT_CURATED_COMPONENTS: tuple[str, ...] = ("cath_h_superfamilies", "pfam_interpro_substantive_families")
FAMILY_COUNT_ASSEMBLY_GROUP_COMPONENTS: tuple[str, ...] = ("novel_omg_substantive_groups",)
RELABELLING_IS_INVALID_NOTE: str = (
    "Once the assembly groups in each calibration arm are counted, the arms cannot simply be re-plotted at "
    "their curated family counts. The contamination is not an error in the independent variable alone. Each "
    "arm's gain was measured on a model trained on a corpus that contained the assembly groups' sequences, so "
    "it is a gain over the mixed corpus and its curated part is not separable after the fact: both coordinates "
    "of every arm are affected, not just the abscissa. Nor is there slack to absorb a correction, because "
    "`alpha` and `A` are exactly the two-point slope through the outer arms and the law still misses the middle "
    "arm, so the fit has no residual degrees of freedom. Re-fitting therefore requires new training runs on "
    "curated-only subsets, not a re-analysis of these receipts, which hold three aggregate rows and no family "
    "identifiers at all."
)
FLAT_DATA_VOLUME_SLOPE_NOTE: str = (
    "What to read if the deciding measurement returns a flat slope, so that neither group count nor data "
    "volume is found to carry content.\n"
    "That outcome would not leave the demand side empty. It would leave a measured decomposition without a "
    "predictive scaling law: how much of a corpus's content is reusable can be stated, as saved traffic "
    "against individually stored content on held-out data, with no supply constant and no family semantics in "
    "either term, while how that quantity grows with anything would remain unpredicted. Those are different "
    "conclusions and the second is a defensible place to stand. That decomposition is measured elsewhere in "
    "this project and not here, so no figure for it is quoted in this receipt.\n"
    "The axis to try next is diversity in sequence space rather than in label space: the number of distinct "
    "clusters at a stated identity threshold, or the corpus's effective entropy. Both are computed from the "
    "sequences themselves, need no annotation, and are therefore immune to the contamination that destroyed "
    "the label axis, which is the specific reason to prefer them over any further attempt to count families."
)
PROBE_TIER_UNITS_NOTE: str = (
    "This result counts families, and the tiers it counts are not families: they are 98 to 99 per cent "
    "metagenomic assembly groups by count, and 97.6 to 99.4 per cent by training residues, with essentially no "
    "curated family in them. That is not the population the law was fitted on, whose arms are about half "
    "curated families. So evaluating the law at these tiers applies it outside the population it was fitted "
    "on, and the ratio between what it asserts and what is measured here is not a test of the law on its own "
    "terms. An earlier reading of this analysis claimed the two sides shared one set of units and were "
    "therefore internally consistent; the composition measurement withdrew that, and the ratio must not be "
    "quoted as a refutation.\n"
    "What the measurement does establish stands on its own: over a corpus of fixed size, total code length is "
    "nearly independent of how many groups the corpus is partitioned into. That bears on whether data volume "
    "rather than group count is the axis carrying content, and it is reported for that reason. The refutations "
    "in `refutations_without_family_semantics` are untouched by any of this, which is why they are stated "
    "first and why the refutation does not depend on this result."
)
DEMAND_AXIS_NOTE: str = (
    "Family count demonstrably does not carry content, and data volume is the axis that could. These two "
    "halves rest on very different evidence and must not be stated as one claim.\n"
    "The negative half is settled, and the order it is stated in is part of the argument. Three results need "
    "no family semantics at all and so cannot be touched by how families were counted "
    "(`refutations_without_family_semantics`): the published demand exceeds the raw size of every corpus it "
    "was calibrated on, which counts residues and involves no family notion; the M-independent shared term "
    "alone exceeds two of those three corpora, which compares two numbers; and the exponent is exactly the "
    "two-point slope through the outer arms while still missing the middle arm, which is arithmetic on the "
    "receipt. Together those are a complete refutation, and none of them depends on the contamination.\n"
    "Only then the result that does count families, which is measured on tiers that are almost entirely "
    "assembly groups and so is not a test of the law "
    "(`results_in_units_the_law_was_not_fitted_on`). Last, the axis itself is retired for this corpus: about half of "
    "each calibration arm and a third of the full-corpus count are metagenomic assembly groups "
    "(`family_count_provenance`), and the arms cannot be corrected by relabelling, because each arm's gain was "
    "measured over the mixed corpus (`relabelling_is_invalid_because`). An exponent that barely moves when "
    "both abscissae are divided by nearly the same factor is not a law surviving correction; it is a two-point "
    "slope being scale-free, which is the same degeneracy that makes it meaningless.\n"
    "The positive half is not established. Code length has been measured here at one data volume only, five "
    "times over at fixed corpus size, so that data volume carries content is a conjecture and not a result. It "
    "is decided by nested corpora at three data volumes scored on one reserved holdout no corpus trains on, "
    "which has not run. Nothing in this receipt supports strengthening the positive half ahead of that "
    "measurement, and `data_volume_carries_content` stays null until it is made."
)
FAMILY_COUNT_PROVENANCE_NOTE: str = (
    "`M_full` is the sum of the annotated components of the corpus's family breakdown, and a third of it is "
    "not families: `novel_omg_substantive_groups` counts metagenomic sequences grouped by a prefix of the "
    "record id, which identifies the assembly a sequence came from rather than any protein family. A count of "
    "assemblies does not belong on the same axis as a count of curated families, so `m_curated_families_only` "
    "counts only the components that are curated (CATH H superfamilies and Pfam/InterPro families) and "
    "`K_reuse_law_at_curated_families_only_bits` is the law read there. This "
    "rescaling assumes the fitted `A` and `alpha` still hold, which they need not: the calibration arms were "
    "drawn from the same mixed pool, so if they also contain assembly groups then the exponent is an "
    "elasticity across a mixed population and refitting, not rescaling, is what is required. Whether they do "
    "is not decidable from this receipt; it needs the arms' own family identifiers."
)
PUBLISHED_CORPUS_CROSSING_NOTE: str = (
    "The published demand for each corpus it was calibrated on, against that corpus's raw size. This is the "
    "refutation that needs no estimator and no probe: a description length of a corpus cannot exceed the residues "
    "the corpus holds, and on its own calibration corpora this one does. The basis is what the source reports for "
    "each corpus, its shared term plus that corpus's own family term (`K_reuse_reported_bits`), because the crossing "
    "is least arguable stated against the numbers the corpora were actually given; the law at the same family count "
    "is printed beside it as `K_reuse_law_bits`. The two agree at the outer arms and differ at the middle one, and "
    "`law.determined_by_arms` says why: the exponent and the coefficient are the slope through the outer two arms, "
    "so the law reproduces those two exactly and was never fitted to the third (`law.law_residual_at_arms`). An "
    "exponent fixed by two points is not evidence about a code length. The corpus sizes and the reported demands "
    "come from the sealed receipt the frozen prediction cites, read only and only when its digest is the one the "
    "frozen prediction recorded; without that receipt the crossing is not reported, because neither the sizes nor "
    "the per-corpus demands are in the frozen prediction itself."
)


def _probe_run_reading(
    receipt: Mapping[str, Any],
    step_log_dir: Path,
    *,
    level_window_steps: Sequence[int],
    reference_window_steps: int,
) -> dict[str, Any]:
    """`K_hat` of one finished run at the end and the middle of its pass, for each level, and along the pass."""
    run_id = str(receipt["run_id"])
    n_steps = int(receipt["single_pass"]["n_steps"])
    if sha256_file(step_log_dir / str(receipt["step_log"]["file"])) != receipt["step_log"]["sha256"]:
        raise RuntimeError(f"The step log of {run_id!r} is not the one its receipt records")
    log = prequential_demand.read_step_log(step_log_dir, run_id)
    if log.n_steps != n_steps:
        raise RuntimeError(f"The step log of {run_id!r} holds {log.n_steps} steps, its receipt {n_steps}")
    estimate = prequential_demand.estimate_prequential_demand(
        log,
        receipt["evaluations"],
        first_pass_steps=n_steps,
        window_steps=level_window_steps,
        reference_window_steps=reference_window_steps,
        grid_every_steps=1,
    )
    points = {int(p["global_step"]): p for p in estimate["curve"]}
    evaluations = {int(e["global_step"]): e for e in receipt["evaluations"]}
    reference = str(int(reference_window_steps))
    half_step = _pass_step(n_steps, 0.5)
    if not {half_step, n_steps} <= set(evaluations) or reference not in points[half_step]["K_hat_bits"]:
        raise RuntimeError(
            f"{run_id!r} has no reading at the middle of its pass (step {half_step}) for a reference window of {reference} steps"
        )

    def k_hat(step: int) -> dict[str, float | None]:
        point = points[step]
        return {"online_window": point["K_hat_bits"].get(reference), "L_H": point["K_hat_bits_at_level_L_H"]}

    end, final = points[n_steps], evaluations[n_steps]
    online_level = float(end["online_level_bits_per_coded_token"][reference])
    return {
        "run_id": run_id,
        "m_superfamilies": int(receipt["m_superfamilies"]),
        "scale_id": str(receipt["scale_id"]),
        "seed": int(receipt["seed"]),
        "P_total": int(estimate["parameter_counts"]["P_total"]),
        "n_steps": n_steps,
        "training_tokens": int(end["realized_tokens_seen"]),
        "coded_tokens": int(end["seq_doc_coded_tokens_cum"]),
        "coded_tokens_at_half_pass": int(points[half_step]["seq_doc_coded_tokens_cum"]),
        "mean_bits_per_coded_token": float(end["mean_bits_per_coded_token"]),
        "code_bits": float(end["mean_bits_per_coded_token"]) * float(end["seq_doc_coded_tokens_cum"]),
        "output_vocab_size": int(receipt["architecture_meta"]["output_vocab_size"]),
        "K_hat_bits": k_hat(n_steps),
        "K_hat_bits_at_half_pass": k_hat(half_step),
        "K_hat_bits_by_window_steps": dict(end["K_hat_bits"]),
        "end_of_pass": {
            "online_level": online_level,
            "L_H": float(end["L_H"]),
            "L_F": float(end["L_F"]),
            "L_H_minus_online_level": float(end["L_H"]) - online_level,
            "common_core_L_H": float(final["common_core"]["L_H"]),
            "delta_h_family": float(final["delta_h_family"]),
        },
        "along_pass": [
            {
                "global_step": step,
                "realized_tokens_seen": int(points[step]["realized_tokens_seen"]),
                "coded_tokens": int(points[step]["seq_doc_coded_tokens_cum"]),
                "K_hat_bits": k_hat(step),
                "L_H": float(points[step]["L_H"]),
                "L_F": float(points[step]["L_F"]),
                "common_core_L_H": float(evaluations[step]["common_core"]["L_H"]),
            }
            for step in sorted(evaluations)
        ],
        "learner": {
            key: receipt["learner"][key] for key in ("global_batch_sequences", "mean_step_tokens", "peak_lr", "warmup_steps")
        },
    }


def _level_observables(reading: Mapping[str, Any], level: str) -> dict[str, float]:
    """Per-run quantities of one level: `K_hat` at the end of the pass in bits and per coded residue, the share of
    it already there at the middle of the pass, and its slope over the second half of the pass."""
    k_end, k_half = float(reading["K_hat_bits"][level]), float(reading["K_hat_bits_at_half_pass"][level])
    n_end, n_half = float(reading["coded_tokens"]), float(reading["coded_tokens_at_half_pass"])
    return {
        "K_hat_bits": k_end,
        "K_hat_bits_per_coded_residue": k_end / n_end,
        "K_hat_half_pass_over_full_pass": k_half / k_end,
        "end_slope_bits_per_coded_residue": (k_end - k_half) / (n_end - n_half),
    }


def _total_code_over_m(
    m_tiers: Sequence[int],
    summarize: Callable[..., tuple[dict[str, Any], np.ndarray, np.ndarray | None]],
    published_k_reuse: Mapping[int, float],
) -> dict[str, Any]:
    """One size's total single-pass code length over M: the curve, the rise across the tiers it holds against the
    published law's rise over the same tiers (`PROBE_FAMILY_COUNT_NOTE`), and the published demand beside the code
    length it is set against (`PROBE_TOTAL_CODE_NOTE`)."""
    code, means, draws = summarize(lambda r: r["code_bits"])
    per_residue, _, _ = summarize(lambda r: r["code_bits"] / float(r["coded_tokens"]))
    lo, hi = 0, len(m_tiers) - 1
    interval = _pi95(draws[:, hi] - draws[:, lo]) if draws is not None and hi > lo else None
    difference = float(means[hi] - means[lo])
    smallest = code["by_m"][str(m_tiers[lo])]["values"]
    published = {int(m): float(published_k_reuse[int(m)]) for m in m_tiers if int(m) in published_k_reuse}
    ends = {int(m_tiers[lo]), int(m_tiers[hi])}
    published_rise = published[int(m_tiers[hi])] - published[int(m_tiers[lo])] if ends <= set(published) else None
    return {
        "code_bits": code,
        "code_bits_per_coded_residue": per_residue,
        "family_count_effect": {
            "tiers": [int(m_tiers[lo]), int(m_tiers[hi])],
            "bound": "lower",
            "difference_bits": difference,
            "interval95": interval,
            "resolved": bool(interval[0] > 0.0) if interval is not None else None,
            "monotonic_in_m": bool(np.all(np.diff(means) > 0.0)) if hi > lo else None,
            "seed_spread_bits_at_smallest_tier": float(max(smallest) - min(smallest)) if len(smallest) > 1 else None,
            "published_difference_bits": published_rise,
            "published_over_measured": (
                published_rise / difference if published_rise is not None and difference > 0.0 else None
            ),
        },
        "published_comparison": {
            str(int(m)): {
                "single_pass_code_bits": float(means[i]),
                "published_K_reuse_bits": published[int(m)],
                "published_K_reuse_over_single_pass_code": published[int(m)] / float(means[i]),
            }
            for i, m in enumerate(m_tiers)
            if int(m) in published
        },
    }


def _published_demand_against_its_own_corpora(
    demand: Mapping[str, Any], published_corpus_json: Path | str | None, bits_per_residue: float
) -> dict[str, Any] | None:
    """`PUBLISHED_CORPUS_CROSSING_NOTE`: the published demand for each corpus it was calibrated on, against that
    corpus's raw size.

    The basis is what the source reports for each corpus, its own shared term plus its own family term
    (`K_reuse_reported_bits`), because the crossing is least arguable stated against the numbers the corpora were
    given. The law at the same family count is printed beside it (`K_reuse_law_bits`): the two agree at the outer
    arms and not at the middle one, because the law's exponent is the slope between the outer two and was never
    fitted to the third.
    """
    if published_corpus_json is None:
        return None
    path, prior = Path(published_corpus_json).resolve(), demand["published_prior"]
    digest = sha256_file(path)
    if digest != str(prior["source_sha256"]):
        raise RuntimeError(f"{path} is not the receipt the published prior cites: its sha256 is {digest}")
    source = json.loads(path.read_text(encoding="utf-8"))
    extrapolation, corpus = source["superfamily_demand_extrapolation"], source["stage1c_expanded_zero_leakage_corpus"]
    shared = float(extrapolation["K_univ_bits"])
    k_shared, a_bits, alpha = float(prior["K_shared_bits"]), float(prior["A_bits"]), float(prior["alpha"])
    rows = {int(r["m_superfamilies"]): r for r in source["stage2_subset_saturation_rows"]}
    reported = {m: shared + float(r["k_spec_subset_bits"]) for m, r in rows.items()}
    sizes = {m: int(r["subset_tokens"]) for m, r in rows.items()}
    full_m = int(corpus["m_full_effective_families"])
    reported[full_m] = float(extrapolation["K_useful_full_bits"])
    sizes[full_m] = int(corpus["full_total_tokens"])

    by_corpus: dict[str, Any] = {}
    for m_val in sorted(sizes):
        raw = float(sizes[m_val]) * float(bits_per_residue)
        law = k_shared + a_bits * float(m_val) ** alpha
        by_corpus[str(m_val)] = {
            "m_superfamilies": m_val,
            "residues": sizes[m_val],
            "raw_size_bits": raw,
            "K_reuse_reported_bits": reported[m_val],
            "K_reuse_reported_over_raw_size": reported[m_val] / raw,
            "K_reuse_law_bits": law,
            "K_reuse_law_over_raw_size": law / raw,
            "shared_term_over_raw_size": shared / raw,
            "exceeds_raw_size": bool(reported[m_val] > raw),
        }
    # The exponent and the coefficient are the slope through the outer two arms exactly, so the law reproduces
    # those two and owes the middle one nothing; `law_residual_at_arms` is what that costs at each arm.
    arms = sorted(rows)
    outer = (arms[0], arms[-1]) if len(arms) >= 2 else None
    return {
        "note": PUBLISHED_CORPUS_CROSSING_NOTE,
        "source_sha256": digest,
        "basis": "reported",
        "shared_term_bits": shared,
        "law": {
            "K_shared_bits": k_shared,
            "A_bits": a_bits,
            "alpha": alpha,
            "determined_by_arms": list(outer) if outer is not None else None,
            "law_residual_at_arms": {
                str(m): by_corpus[str(m)]["K_reuse_law_bits"] / by_corpus[str(m)]["K_reuse_reported_bits"] - 1.0
                for m in arms
            },
        },
        "bits_per_residue_raw": float(bits_per_residue),
        "by_corpus": by_corpus,
        "sizing_numerator": _sizing_numerator(by_corpus, full_m),
        "family_count_provenance": _family_count_provenance(source, full_m, k_shared, a_bits, alpha),
        "demand_axis": {
            "note": DEMAND_AXIS_NOTE,
            # First: untouched by how families were counted, so stated before anything that counts families.
            # Pointers, not restatements, so each fact keeps one home in this document.
            "refutations_without_family_semantics": {
                "exceeds_the_raw_size_of_its_own_corpora": "by_corpus.<M>.K_reuse_reported_over_raw_size",
                "shared_term_alone_exceeds_two_of_them": "by_corpus.<M>.shared_term_over_raw_size",
                "exponent_is_a_two_point_slope_missing_its_third_point": (
                    "law.determined_by_arms with law.law_residual_at_arms"
                ),
            },
            # Second, and labelled: measured on tiers that are almost entirely assembly groups, which is not
            # the population the law was fitted on, so it is not a test of the law
            "results_in_units_the_law_was_not_fitted_on": {
                "family_count_effect": "by_scale.<size>.total_code.family_count_effect",
                "why": PROBE_TIER_UNITS_NOTE,
                "is_a_test_of_the_published_law": False,
            },
            "family_count_carries_content": False,
            "data_volume_carries_content": None,
            "data_volume_decided_by": (
                "nested corpora at three data volumes, each scored on one reserved holdout no corpus trains on"
            ),
            "data_volumes_measured_here": 1,
            "if_data_volume_is_flat": {
                "next_axis": (
                    "diversity in sequence space: distinct clusters at a stated identity threshold, or the "
                    "corpus's effective entropy"
                ),
                "note": FLAT_DATA_VOLUME_SLOPE_NOTE,
            },
            "family_axis_retired_for_this_corpus": True,
        },
    }


def _family_count_provenance(
    source: Mapping[str, Any], full_m: int, k_shared: float, a_bits: float, alpha: float
) -> dict[str, Any]:
    """`FAMILY_COUNT_PROVENANCE_NOTE`: where the full corpus's family count comes from, component by component.

    Reported only when the components of the receipt's own breakdown account for the count exactly, and only
    when every component in that sum is one this classification knows; an unknown component is an error,
    because a count whose parts cannot be named cannot be said to be a count of families.
    """
    corpus = source["stage1c_expanded_zero_leakage_corpus"]
    breakdown = {str(k): int(v) for k, v in corpus["family_breakdown"].items()}
    known = FAMILY_COUNT_CURATED_COMPONENTS + FAMILY_COUNT_ASSEMBLY_GROUP_COMPONENTS
    counted = {k: v for k, v in breakdown.items() if k in known}
    if sum(counted.values()) != int(full_m):
        raise RuntimeError(
            f"The family components this classification knows sum to {sum(counted.values())}, not the "
            f"corpus's own family count {int(full_m)}; the breakdown is {sorted(breakdown)}"
        )
    layer1 = sum(v for k, v in counted.items() if k in FAMILY_COUNT_CURATED_COMPONENTS)
    return {
        "note": FAMILY_COUNT_PROVENANCE_NOTE,
        "m_superfamilies": int(full_m),
        "components": dict(sorted(counted.items())),
        "components_not_counted": {k: v for k, v in sorted(breakdown.items()) if k not in known},
        "curated_family_components": list(FAMILY_COUNT_CURATED_COMPONENTS),
        "assembly_group_components": list(FAMILY_COUNT_ASSEMBLY_GROUP_COMPONENTS),
        "m_curated_families_only": int(layer1),
        "assembly_group_share_of_m": 1.0 - layer1 / float(full_m),
        "K_reuse_law_bits": k_shared + a_bits * float(full_m) ** alpha,
        "K_reuse_law_at_curated_families_only_bits": k_shared + a_bits * float(layer1) ** alpha,
        "arms_contain_assembly_groups": None,
        "relabelling_is_invalid_because": RELABELLING_IS_INVALID_NOTE,
        "published_sizing_read_at_each_count": _sizing_at_each_count(
            source, k_shared + a_bits * float(full_m) ** alpha, k_shared + a_bits * float(layer1) ** alpha
        ),
    }


def _sizing_at_each_count(
    source: Mapping[str, Any], published_bits: float, curated_bits: float
) -> dict[str, Any]:
    """The published model size, and that size read at the curated-only family count.

    This reads the sealed receipt's own sizing expression and its own supply figure, to say what the published
    number becomes under a corrected count; it is not a prediction. Supply is a function of capacity and
    horizon, so no size here follows from a measured supply, and the numerator of that expression is not a
    code length (`sizing_numerator`). Quoting either value as a predicted model size would repeat the error
    this analysis documents.

    The receipt sizes twice, analytically and then discretized to a realizable architecture. The curated-count
    value is on the analytical basis, so compare it with `P_core_as_published_analytical`; the realized
    counterpart is the published realized size times `ratio_curated_to_published`.
    """
    sizing = source["eq4b_optimal_sizing"]
    c_eff = float(sizing["c_eff_at_E_star_bpp"])
    return {
        "c_eff_bits_per_param_as_published": c_eff,
        "B_ext_bits_as_published": float(sizing["B_ext_bits"]),
        "P_core_as_published_realized": int(sizing["P_core_star_realized"]),
        "P_core_as_published_analytical": float(sizing["P_core_star_analytical"]),
        "P_core_at_curated_families_only": int(round(curated_bits / c_eff)),
        "ratio_curated_to_published": curated_bits / published_bits,
        "P_core_at_curated_families_only_realized_basis": int(
            round(float(sizing["P_core_star_realized"]) * curated_bits / published_bits)
        ),
        "is_a_prediction": False,
    }


def _sizing_numerator(by_corpus: Mapping[str, Any], full_m: int) -> dict[str, Any]:
    """What the sizing rule's demand numerator can be bounded to for the full corpus.

    Sizing needs a numerator in bits and a supply per parameter; the supply is a function of capacity and horizon,
    not a constant, so no model size is quoted here. The numerator is bounded above by the corpus's raw size and
    is not bounded below by anything measured: the probe's reusable part is a lower bound whose own value is set
    by D (`plateau`), so carrying it to a corpus many times larger would be the extrapolation this work refutes.
    """
    full = by_corpus[str(int(full_m))]
    return {
        "m_superfamilies": int(full_m),
        "published_bits": full["K_reuse_reported_bits"],
        "raw_size_ceiling_bits": full["raw_size_bits"],
        "ceiling_over_published": full["raw_size_bits"] / full["K_reuse_reported_bits"],
        "measured_lower_bound_bits": None,
        "lower_bound_unavailable_because": (
            "The probe's reusable part is a lower bound that has not plateaued, so its value is set by the probe's "
            "own D and does not carry to a corpus of a different size; no span of the numerator, and so no span of a "
            "model size, is reproducible from it."
        ),
        "published_is_a_code_length": False,
    }


def _corpus_raw_size(readings: Sequence[Mapping[str, Any]], published_k_reuse: Mapping[int, float]) -> dict[str, Any]:
    """Per tier, the bound no description length of that corpus crosses, and the published K_reuse against it.

    Every run of a tier passes over the same corpus, so its residue and coded-residue counts are one value each;
    a tier whose runs disagree is not one corpus and is refused rather than averaged.
    """
    symbols = sorted({int(r["output_vocab_size"]) for r in readings})
    if len(symbols) != 1:
        raise RuntimeError(f"Probe runs scored different output alphabets {symbols}; they share no raw-size bound")
    by_m: dict[str, Any] = {}
    for m in sorted({int(r["m_superfamilies"]) for r in readings}):
        runs = [r for r in readings if int(r["m_superfamilies"]) == m]
        residues = sorted({int(r["training_tokens"]) for r in runs})
        coded = sorted({int(r["coded_tokens"]) for r in runs})
        if len(residues) != 1 or len(coded) != 1:
            raise RuntimeError(
                f"The M={m} probe runs passed over {residues} residues and coded {coded} of them; not one corpus"
            )
        raw = float(residues[0]) * math.log2(float(symbols[0]))
        row: dict[str, Any] = {
            "residues": residues[0],
            "coded_residues": coded[0],
            "coded_fraction": coded[0] / residues[0],
            "raw_size_bits": raw,
        }
        if m in published_k_reuse:
            row["published_K_reuse_bits"] = float(published_k_reuse[m])
            row["published_K_reuse_over_raw_size"] = float(published_k_reuse[m]) / raw
            row["published_K_reuse_exceeds_raw_size"] = bool(float(published_k_reuse[m]) > raw)
        by_m[str(m)] = row
    return {"symbols": symbols[0], "bits_per_residue_raw": math.log2(float(symbols[0])), "by_m": by_m}


def _summarize_over_m(
    m_tiers: Sequence[int],
    cell_runs: Sequence[Sequence[Mapping[str, Any]]],
    value: Any,
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None]:
    """One per-run quantity as a curve over M: `(summary, tier means, draws of the tier means)`, the draws by
    `POOLED_SCALE_BOOTSTRAP_NOTE` with one seed noise for the curve (`None` without a replicated tier)."""
    cells = [np.asarray([float(value(run)) for run in runs], dtype=np.float64) for runs in cell_runs]
    draws = _tier_mean_draws(cells, n_draws=n_draws, rng=rng)
    summary = {
        "seed_sd": _curve_seed_sd(cells),
        "by_m": {
            str(m): {
                "mean": float(v.mean()),
                "interval95": _pi95(draws[:, i]) if draws is not None else None,
                "n_seeds": int(v.size),
                "values": [float(x) for x in v],
            }
            for i, (m, v) in enumerate(zip(m_tiers, cells))
        },
    }
    return summary, np.asarray([float(v.mean()) for v in cells]), draws


def _demand_law_parameters(
    m_fit: np.ndarray, k_fit: np.ndarray, published_alpha: float
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """`(K_shared, A, alpha)` of every law of `PROBE_DEMAND_LAWS` for tier means `k_fit[..., 3]` at three tiers in
    geometric progression; NaN where a law has no solution (differences of opposite sign or equal for the exact
    law, a non-positive mean for the power law)."""
    if m_fit.shape != (3,) or not math.isclose(m_fit[1] / m_fit[0], m_fit[2] / m_fit[1]):
        raise ValueError(f"The demand laws are fitted on three M tiers in geometric progression, got {m_fit.tolist()}")
    k_fit = np.asarray(k_fit, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        d_low, d_high = k_fit[..., 1] - k_fit[..., 0], k_fit[..., 2] - k_fit[..., 1]
        growth = d_high / d_low  # = (M2 / M1)^alpha
        solvable = np.isfinite(growth) & (growth > 0.0) & (growth != 1.0)
        alpha = np.where(solvable, np.log(np.where(solvable, growth, np.nan)) / math.log(m_fit[1] / m_fit[0]), np.nan)
        a_exact = d_low / (m_fit[0] ** alpha * (growth - 1.0))
        exact = (k_fit[..., 0] - a_exact * m_fit[0] ** alpha, a_exact, alpha)

        design = np.stack([np.ones(3), m_fit ** float(published_alpha)], axis=1)
        coef = k_fit @ np.linalg.pinv(design).T
        fixed = (coef[..., 0], coef[..., 1], np.full(coef.shape[:-1], float(published_alpha)))

        positive = (k_fit > 0.0).all(axis=-1)
        log_coef = np.log(np.where(positive[..., None], k_fit, np.nan)) @ np.linalg.pinv(np.stack([np.ones(3), np.log(m_fit)], axis=1)).T
        power = (np.zeros(log_coef.shape[:-1]), np.exp(log_coef[..., 0]), log_coef[..., 1])
    return {"three_parameter": exact, "published_alpha": fixed, "pure_power_law": power}


def _demand_law_value(k_shared: Any, a_bits: Any, alpha: Any, m_superfamilies: Any) -> Any:
    return k_shared + a_bits * np.power(np.asarray(m_superfamilies, dtype=np.float64), alpha)


def extrapolate_prequential_demand(fit: Mapping[str, Any], m_full: float) -> float | None:
    """`K_preq(M_full)` of one fitted law of the analysis (an entry of `fits`), for a corpus of `M_full`
    superfamilies at the probe's size D, coded in one pass by the probe's learner; `None` without a solution."""
    if fit["alpha"] is None:
        return None
    return float(_demand_law_value(fit["K_shared_bits"], fit["A_bits"], fit["alpha"], m_full))


def _interval_if(identified: bool, draws: np.ndarray) -> list[float] | None:
    kept = draws[np.isfinite(draws)]
    return _pi95(kept) if identified and kept.size else None


def _demand_law_fits(
    m_tiers: Sequence[int],
    k_means: np.ndarray,
    k_draws: np.ndarray | None,
    *,
    fit_m: Sequence[int],
    check_m: Sequence[int],
    m_full: Sequence[float],
    published_alpha: float,
) -> dict[str, Any] | None:
    """Every law fitted to the calibration tier means, with seed noise propagated through the fit by refitting
    every bootstrap draw, its predictions beside the measured means at the check tiers, and at `m_full`."""
    if not set(fit_m) <= set(m_tiers):
        return None
    col = {int(m): i for i, m in enumerate(m_tiers)}
    fit_cols = [col[int(m)] for m in fit_m]
    m_arr = np.asarray(fit_m, dtype=np.float64)
    point = _demand_law_parameters(m_arr, k_means[fit_cols], published_alpha)
    drawn = _demand_law_parameters(m_arr, k_draws[:, fit_cols], published_alpha) if k_draws is not None else None
    fits: dict[str, Any] = {}
    for law, description in PROBE_DEMAND_LAWS.items():
        k_shared, a_bits, alpha = (float(v) for v in point[law])
        solved = math.isfinite(alpha) and math.isfinite(a_bits)
        fit: dict[str, Any] = {
            "law": description,
            "K_shared_bits": k_shared if solved else None,
            "A_bits": a_bits if solved else None,
            "alpha": alpha if solved else None,
            "law_consistent": bool(a_bits > 0.0 and alpha > 0.0 and k_shared >= 0.0) if solved else None,
            "fit_residual_rms_bits": (
                float(np.sqrt(np.mean((_demand_law_value(k_shared, a_bits, alpha, m_arr) - k_means[fit_cols]) ** 2)))
                if solved
                else None
            ),
        }
        identified = False
        if drawn is not None:
            d_shared, d_a, d_alpha = drawn[law]
            ok = np.isfinite(d_alpha) & np.isfinite(d_a)
            identified = solved and float(ok.mean()) >= MIN_VALID_BOOTSTRAP_FRACTION
            fit.update({
                "solvable_draw_fraction": float(ok.mean()),
                "law_consistent_draw_fraction": float(np.mean(ok & (d_a > 0.0) & (d_alpha > 0.0) & (d_shared >= 0.0))),
                "interval95": {
                    "K_shared_bits": _interval_if(identified, d_shared),
                    "A_bits": _interval_if(identified, d_a),
                    "alpha": _interval_if(identified, d_alpha),
                },
            })
        fit["identified"] = identified
        fit["check"] = {}
        for m_val in check_m:
            predicted = float(_demand_law_value(k_shared, a_bits, alpha, m_val)) if solved else None
            row: dict[str, Any] = {"predicted_bits": predicted, "predicted_interval95": None}
            if drawn is not None:
                d_pred = _demand_law_value(*drawn[law], m_val)
                row["predicted_interval95"] = _interval_if(identified, d_pred)
            if int(m_val) in col:
                measured = float(k_means[col[int(m_val)]])
                row["measured_bits"] = measured
                row["measured_minus_predicted_bits"] = (measured - predicted) if solved else None
                if drawn is not None:
                    row["measured_interval95"] = _pi95(k_draws[:, col[int(m_val)]])
                    gap = _interval_if(identified, k_draws[:, col[int(m_val)]] - d_pred)
                    row["difference_interval95"] = gap
                    row["difference_covers_zero"] = bool(gap[0] <= 0.0 <= gap[1]) if gap is not None else None
            fit["check"][str(int(m_val))] = row
        fit["at_m_full"] = {
            f"{float(m):g}": {
                "predicted_bits": extrapolate_prequential_demand(fit, m),
                "interval95": _interval_if(identified, _demand_law_value(*drawn[law], m)) if drawn is not None else None,
            }
            for m in m_full
        }
        fits[law] = fit
    return fits


def _one_measurement_two_readings(
    m_tiers: Sequence[int],
    cell_runs: Sequence[Sequence[Mapping[str, Any]]],
    level: str,
    *,
    rng: np.random.Generator,
    n_draws: int,
) -> dict[str, Any] | None:
    """The reusable part's slope in M across these tiers, the per-family function's slope along the same runs, and
    the residual by which the two fail to be one number, with a permutation null of the family-count slope taken
    within each seed, where the tiers are exchangeable under the null that the reusable part does not move with M.
    `ONE_MEASUREMENT_TWO_READINGS_NOTE` states what the pair of readings is worth; it is carried in the result so
    that neither can be read without it."""
    cells: dict[int, dict[int, tuple[float, float]]] = {}
    for m_val, cell in zip(m_tiers, cell_runs):
        for run in cell:
            k_hat = float(_level_observables(run, level)["K_hat_bits"])
            if k_hat > 0.0:
                cells.setdefault(int(run["seed"]), {})[int(m_val)] = (k_hat, float(run["training_tokens"]))
    usable = {seed: cell for seed, cell in sorted(cells.items()) if len(cell) > 1}
    if not usable:
        return None

    def slope_in_m(cell: Mapping[int, tuple[float, float]], order: Sequence[int]) -> float:
        tiers = np.asarray(sorted(cell), dtype=np.float64)
        k_hat = np.asarray([cell[int(m)][0] for m in order], dtype=np.float64)
        return float(np.polyfit(np.log2(tiers), np.log2(k_hat), 1)[0])

    def per_family_slope(cell: Mapping[int, tuple[float, float]]) -> float:
        tiers = np.asarray(sorted(cell), dtype=np.float64)
        k_hat = np.asarray([cell[int(m)][0] for m in sorted(cell)], dtype=np.float64)
        residues = np.asarray([cell[int(m)][1] for m in sorted(cell)], dtype=np.float64)
        return float(np.polyfit(np.log2(residues / tiers), np.log2(k_hat / tiers), 1)[0])

    in_m = [slope_in_m(cell, sorted(cell)) for cell in usable.values()]
    per_family = [per_family_slope(cell) for cell in usable.values()]
    mean_in_m, mean_per_family = float(np.mean(in_m)), float(np.mean(per_family))
    null = np.asarray(
        [
            float(np.mean([slope_in_m(cell, [int(m) for m in rng.permutation(sorted(cell))]) for cell in usable.values()]))
            for _ in range(int(n_draws))
        ]
    )
    residues_by_m: dict[str, float] = {}
    for cell in usable.values():
        for m_val, (_, residues) in cell.items():
            residues_by_m.setdefault(str(m_val), residues)
    return {
        "note": ONE_MEASUREMENT_TWO_READINGS_NOTE,
        "level": level,
        "n_seeds": len(usable),
        "m_tiers": sorted({int(m) for cell in usable.values() for m in cell}),
        "slope_in_m": {
            "mean": mean_in_m,
            "sd": float(np.std(in_m, ddof=1)) if len(in_m) > 1 else None,
            "by_seed": {str(seed): value for seed, value in zip(usable, in_m)},
        },
        "per_family_slope_in_log_depth": {
            "mean": mean_per_family,
            "sd": float(np.std(per_family, ddof=1)) if len(per_family) > 1 else None,
            "by_seed": {str(seed): value for seed, value in zip(usable, per_family)},
        },
        "identity_residual": mean_per_family - (1.0 - mean_in_m),
        "training_residues_by_m": residues_by_m,
        "permutation_null_within_seed": {
            "n_draws": int(n_draws),
            "sd": float(null.std(ddof=1)) if null.size > 1 else None,
            "p_two_sided": float((np.abs(null) >= abs(mean_in_m)).mean()) if null.size else None,
        },
    }


def analyze_prequential_demand_probe(
    probe_dir: Path | str,
    output_json: Path | str,
    *,
    frozen_demand_json: Path | str | None = None,
    m_full: Sequence[float] = (),
    level_window_steps: Sequence[int] = PROBE_LEVEL_WINDOW_STEPS,
    reference_window_steps: int = PROBE_REFERENCE_WINDOW_STEPS,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    published_corpus_json: Path | str | None = None,
) -> dict[str, Any]:
    """Read the probe from whatever finished runs `probe_dir` holds (`runs/`, `step_logs/`).

    Per run, `K_hat` comes from the flagship's `estimate_prequential_demand` on the run's step log, at the end
    and the middle of the pass, with the level taken from the run's own stream (`PROBE_PRIMARY_LEVEL`) and from
    its unseen homologs. Per size and level: `K_hat(M)` with intervals (`POOLED_SCALE_BOOTSTRAP_NOTE`, one seed
    noise per curve over M), whether it has plateaued, whether it depends on M over the calibration tiers, the
    laws of `PROBE_DEMAND_LAWS` fitted on the calibration tiers with their predictions beside the measured check
    tiers and at each `m_full`, and the agreement between sizes. A measurement without a verdict; the demand
    predictions are read for the tier roles and the published exponent only.
    """
    demand_path = Path(frozen_demand_json) if frozen_demand_json is not None else CODE_ROOT / FROZEN_DEMAND_REL_PATH
    demand = _require_schema(json.loads(demand_path.read_text(encoding="utf-8")), demand_path, FROZEN_DEMAND_PREDICTION_SCHEMA)
    fit_m = [int(m) for m in demand["calibration_m_tiers"]]
    check_m = [int(m) for m in demand["blind_design"]["m_tiers"]]
    published_alpha = float(demand["published_prior"]["alpha"])
    published_k_reuse = {int(m): float(k) for m, k in demand["published_prior"]["K_reuse_by_m_bits"].items()}

    root = Path(probe_dir).resolve()
    receipts = [
        _require_schema(json.loads(path.read_text(encoding="utf-8")), path, PROBE_RUN_RECEIPT_SCHEMA)
        for path in sorted((root / "runs").glob("*.json"))
    ]
    if not receipts:
        raise RuntimeError(f"No probe receipts in {root / 'runs'}")
    readings = [
        _probe_run_reading(
            rec, probe_step_log_dir(root), level_window_steps=level_window_steps, reference_window_steps=reference_window_steps
        )
        for rec in receipts
    ]
    batches = {r["learner"]["global_batch_sequences"] for r in readings}
    if len(batches) != 1:
        raise RuntimeError(f"Probe runs were trained with different global batches {sorted(batches)}; their code lengths are not comparable")

    rng = np.random.default_rng(int(bootstrap_seed))
    scales = sorted({r["scale_id"] for r in readings}, key=lambda s: min(r["P_total"] for r in readings if r["scale_id"] == s))
    by_scale: dict[str, Any] = {}
    k_draws_by_scale: dict[str, tuple[list[int], np.ndarray, np.ndarray | None]] = {}
    reading: list[str] = []
    for scale in scales:
        runs = sorted((r for r in readings if r["scale_id"] == scale), key=lambda r: (r["m_superfamilies"], r["seed"]))
        m_tiers = sorted({r["m_superfamilies"] for r in runs})
        cell_runs = [[r for r in runs if r["m_superfamilies"] == m] for m in m_tiers]
        summarize = partial(_summarize_over_m, m_tiers, cell_runs, n_draws=n_bootstrap, rng=rng)

        levels: dict[str, Any] = {}
        for level in PROBE_LEVELS:
            block: dict[str, Any] = {}
            for name in ("K_hat_bits", "K_hat_bits_per_coded_residue", "K_hat_half_pass_over_full_pass", "end_slope_bits_per_coded_residue"):
                block[name], means, draws = summarize(lambda r, name=name, level=level: _level_observables(r, level)[name])
                if name == "K_hat_bits":
                    k_means, k_draws = means, draws
                elif name == "K_hat_half_pass_over_full_pass":
                    with np.errstate(divide="ignore"):
                        growth = 1.0 / means - 1.0
            block["plateau"] = {
                "growth_over_last_doubling_by_m": {str(m): float(g) for m, g in zip(m_tiers, growth)},
                "max_growth_for_a_plateau": PROBE_PLATEAU_MAX_GROWTH,
                "plateaued": bool(np.all((growth >= 0.0) & (growth < PROBE_PLATEAU_MAX_GROWTH))),
            }
            m_dependence = None
            if {fit_m[0], fit_m[-1]} <= set(m_tiers):
                lo, hi = m_tiers.index(fit_m[0]), m_tiers.index(fit_m[-1])
                interval = _pi95(k_draws[:, hi] - k_draws[:, lo]) if k_draws is not None else None
                m_dependence = {
                    "tiers": [fit_m[0], fit_m[-1]],
                    "difference_bits": float(k_means[hi] - k_means[lo]),
                    "interval95": interval,
                    "resolved": bool(interval[0] > 0.0 or interval[1] < 0.0) if interval is not None else None,
                }
            block["m_dependence_over_calibration_tiers"] = m_dependence
            block["fits"] = _demand_law_fits(
                m_tiers, k_means, k_draws, fit_m=fit_m, check_m=check_m, m_full=m_full, published_alpha=published_alpha
            )
            levels[level] = block
            if level == PROBE_PRIMARY_LEVEL:
                k_draws_by_scale[scale] = (m_tiers, k_means, k_draws)
                per_res = [block["K_hat_bits_per_coded_residue"]["by_m"][str(m)]["mean"] for m in m_tiers]
                slope = [block["end_slope_bits_per_coded_residue"]["by_m"][str(m)]["mean"] for m in m_tiers]
                reading.append(
                    f"{scale}: K_hat at the end of the pass is {k_means.min():.4g} to {k_means.max():.4g} bits over M = "
                    f"{m_tiers[0]}..{m_tiers[-1]} ({min(per_res):.4f} to {max(per_res):.4f} bits per coded residue). The last "
                    f"doubling of the data added {growth.min():.0%} to {growth.max():.0%} to it (100% for a loss falling "
                    f"like -b ln t, 0% at a plateau), at an end slope of {min(slope):.4f} to {max(slope):.4f} bits per coded "
                    f"residue: {'plateaued' if block['plateau']['plateaued'] else 'not plateaued, so its value is set by D'}."
                )
                if m_dependence is not None and m_dependence["resolved"] is not None:
                    reading.append(
                        f"{scale}: K_hat(M={fit_m[-1]}) - K_hat(M={fit_m[0]}) = {m_dependence['difference_bits']:+.4g} bits, 95% "
                        f"[{m_dependence['interval95'][0]:+.4g}, {m_dependence['interval95'][1]:+.4g}]: "
                        + ("a dependence on M is resolved." if m_dependence["resolved"] else "no dependence on M is resolved, so a law fitted to these tiers fits seed noise.")
                    )
                exact = block["fits"]["three_parameter"] if block["fits"] is not None else None
                if exact is not None:
                    if exact["alpha"] is None or not exact["identified"]:
                        reading.append(
                            f"{scale}: the three-parameter law is not identified (its exact solution exists for "
                            f"{exact.get('solvable_draw_fraction', float('nan')):.0%} of the draws of the three tier means)."
                        )
                    else:
                        checks = "; ".join(
                            f"M={m}: predicted {row['predicted_bits']:.4g}, measured {row['measured_bits']:.4g}"
                            + ("" if row.get("difference_covers_zero") is None else (" (agree)" if row["difference_covers_zero"] else " (differ)"))
                            for m, row in exact["check"].items()
                            if "measured_bits" in row
                        )
                        reading.append(
                            f"{scale}: three-parameter law alpha = {exact['alpha']:.3f}, 95% [{exact['interval95']['alpha'][0]:.3f}, "
                            f"{exact['interval95']['alpha'][1]:.3f}] (published {published_alpha:.3f})" + (f"; {checks}." if checks else ".")
                        )
        end_of_pass = {
            name: summarize(lambda r, name=name: r["end_of_pass"][name])[0]
            for name in ("online_level", "L_H", "L_F", "L_H_minus_online_level", "common_core_L_H", "delta_h_family")
        }
        total_code = _total_code_over_m(m_tiers, summarize, published_k_reuse)
        # The measured reusable part against the published demand. K_hat belongs to a level taken over a window
        # of steps and moves with it, so the window is named wherever the ratio is quoted.
        reusable = {
            "level": PROBE_PRIMARY_LEVEL,
            "reference_window_steps": int(reference_window_steps),
            "window_steps_available": [int(w) for w in level_window_steps],
            "bound": "lower",
            "by_m": {
                str(m): {
                    "K_hat_bits": float(k),
                    "published_K_reuse_bits": published_k_reuse[int(m)],
                    "published_over_K_hat": published_k_reuse[int(m)] / float(k),
                }
                for m, k in zip(m_tiers, k_draws_by_scale[scale][1])
                if int(m) in published_k_reuse
            },
        }
        if reusable["by_m"]:
            over = [row["published_over_K_hat"] for row in reusable["by_m"].values()]
            hats = [row["K_hat_bits"] for row in reusable["by_m"].values()]
            reading.append(
                f"{scale}: the measured reusable part is {min(hats) / 1.0e6:.3f} to {max(hats) / 1.0e6:.3f} Mbit at "
                f"the {reusable['reference_window_steps']}-step reference window, {min(over):.0f} to {max(over):.0f} "
                "times under the published demand over the same tiers. It is a lower bound and it moves with the "
                "window, so the window belongs with the ratio."
            )
        two_readings = _one_measurement_two_readings(
            m_tiers, cell_runs, PROBE_PRIMARY_LEVEL, rng=rng, n_draws=n_bootstrap
        )
        if two_readings is not None:
            null = two_readings["permutation_null_within_seed"]
            reading.append(
                f"{scale}: the reusable part slopes {two_readings['slope_in_m']['mean']:+.4f} in log M over tiers "
                f"{two_readings['m_tiers'][0]} to {two_readings['m_tiers'][-1]}, and the per-family function slopes "
                f"{two_readings['per_family_slope_in_log_depth']['mean']:+.4f} in log depth along the same runs. These "
                f"are one measurement, not two: the identity 1 - s leaves a residual of {two_readings['identity_residual']:+.2e}. "
                + (
                    f"The family-count slope's permutation null within seed has p = {null['p_two_sided']:.4g} over "
                    f"{two_readings['n_seeds']} seeds."
                    if null["p_two_sided"] is not None
                    else ""
                )
            )
        by_scale[scale] = {
            "P_total": int(runs[0]["P_total"]),
            "one_measurement_two_readings": two_readings,
            "m_tiers": m_tiers,
            "n_runs_by_m": {str(m): len(cell) for m, cell in zip(m_tiers, cell_runs)},
            "learner": {
                "global_batch_sequences": int(runs[0]["learner"]["global_batch_sequences"]),
                "mean_step_tokens": float(np.mean([r["learner"]["mean_step_tokens"] for r in runs])),
                "peak_lr": sorted({float(r["learner"]["peak_lr"]) for r in runs}),
                "warmup_steps": sorted({int(r["learner"]["warmup_steps"]) for r in runs}),
            },
            "levels": levels,
            "end_of_pass": end_of_pass,
            "total_code": total_code,
            "reusable_part_against_published": reusable,
        }
        fc, code_means = total_code["family_count_effect"], [
            total_code["code_bits"]["by_m"][str(m)]["mean"] for m in m_tiers
        ]
        reading.append(
            f"{scale}: the total single-pass code length is {min(code_means) / 1.0e6:.3f} to "
            f"{max(code_means) / 1.0e6:.3f} Mbit over M = {m_tiers[0]}..{m_tiers[-1]}, "
            + ("monotone" if fc["monotonic_in_m"] else "not monotone")
            + f" in M, rising by {fc['difference_bits'] / 1.0e3:+.1f} kbit"
            + (
                ""
                if fc["interval95"] is None
                else f", 95% [{fc['interval95'][0] / 1.0e3:+.1f}, {fc['interval95'][1] / 1.0e3:+.1f}] kbit"
            )
            + (
                ""
                if fc["seed_spread_bits_at_smallest_tier"] is None
                else f", against a seed spread of {fc['seed_spread_bits_at_smallest_tier'] / 1.0e3:.1f} kbit at M = {m_tiers[0]}"
            )
            + (
                "."
                if fc["published_over_measured"] is None
                else (
                    f". The published law rises by {fc['published_difference_bits'] / 1.0e6:.1f} Mbit over the same "
                    f"tiers, {fc['published_over_measured']:,.0f} times the measured rise, which is a lower bound."
                )
            )
        )

    size_agreement: list[dict[str, Any]] = []
    for small, large in zip(scales, scales[1:]):
        (m_s, means_s, draws_s), (m_l, means_l, draws_l) = k_draws_by_scale[small], k_draws_by_scale[large]
        rows: dict[str, Any] = {}
        for m_val in sorted(set(m_s) & set(m_l)):
            i, j = m_s.index(m_val), m_l.index(m_val)
            interval = _pi95(draws_l[:, j] / draws_s[:, i] - 1.0) if draws_s is not None and draws_l is not None else None
            rows[str(m_val)] = {
                "relative_difference": float(means_l[j] / means_s[i] - 1.0),
                "interval95": interval,
                "covers_zero": bool(interval[0] <= 0.0 <= interval[1]) if interval is not None else None,
            }
        size_agreement.append({"smaller": small, "larger": large, "level": PROBE_PRIMARY_LEVEL, "by_m": rows})
        if rows:
            rel = [row["relative_difference"] for row in rows.values()]
            agree = [row["covers_zero"] for row in rows.values() if row["covers_zero"] is not None]
            reading.append(
                f"{large} against {small}: K_hat differs by {min(rel):+.0%} to {max(rel):+.0%} over M"
                + (f"; zero is inside the interval at {sum(agree)} of {len(agree)} tiers." if agree else ".")
            )
    capacity_difference: dict[str, Any] = {}
    for small, large in zip(scales, scales[1:]):
        small_by_m = by_scale[small]["total_code"]["code_bits"]["by_m"]
        large_by_m = by_scale[large]["total_code"]["code_bits"]["by_m"]
        rows = {
            m: float(large_by_m[m]["mean"] - small_by_m[m]["mean"]) for m in sorted(set(small_by_m) & set(large_by_m), key=int)
        }
        capacity_difference[f"{large}_minus_{small}"] = rows
        if rows:
            size = [abs(v) for v in rows.values()]
            reading.append(
                f"{large} against {small}: the total code length differs by {min(size) / 1.0e3:.1f} to "
                f"{max(size) / 1.0e3:.1f} kbit at a matched tier, the scale of noise a family-count rise has to clear."
            )
    ratios = [
        row["published_K_reuse_over_single_pass_code"]
        for block in by_scale.values()
        for row in block["total_code"]["published_comparison"].values()
    ]
    if ratios:
        reading.append(
            f"The published K_reuse is {min(ratios):.2f} to {max(ratios):.2f} times the total single-pass code "
            "length, over every tier and size. The pass codes only the masked residues, so that is the ratio of a "
            "claimed description length to a conditional code for 15% of the corpus, and not a bound on demand."
        )
    raw_size = _corpus_raw_size(readings, published_k_reuse)
    own_corpora = _published_demand_against_its_own_corpora(demand, published_corpus_json, raw_size["bits_per_residue_raw"])
    if own_corpora is not None:
        crossed = {m: row for m, row in own_corpora["by_corpus"].items() if row["exceeds_raw_size"]}
        if crossed:
            ordered = sorted(crossed.items(), key=lambda kv: int(kv[0]))
            ratios = ", ".join(f"{row['K_reuse_reported_over_raw_size']:.2f}" for _, row in ordered)
            by_law = ", ".join(f"{row['K_reuse_law_over_raw_size']:.2f}" for _, row in ordered)
            shared = [m for m, row in crossed.items() if row["shared_term_over_raw_size"] > 1.0]
            reading.append(
                f"The published law exceeds the raw size of the corpora it was calibrated on: at M = "
                f"{', '.join(sorted(crossed, key=int))} it claims {ratios} times the residues those corpora hold. A "
                "reusable demand that contains no data volume at all cannot be the description length of any "
                "particular corpus, and this one is a function of M alone."
                + (
                    f" The M-independent shared term alone, with no family contribution whatsoever, already exceeds "
                    f"the corpora at M = {', '.join(sorted(shared, key=int))}."
                    if shared
                    else ""
                )
                + f" Those are the values reported for each corpus; the law at the same family counts gives {by_law}."
            )
    crossed = {m: row for m, row in raw_size["by_m"].items() if row.get("published_K_reuse_exceeds_raw_size")}
    shares = [row["published_K_reuse_over_raw_size"] for row in raw_size["by_m"].values() if "published_K_reuse_over_raw_size" in row]
    if shares:
        reading.append(
            f"The tier corpus holds {raw_size['by_m'][str(min(int(m) for m in raw_size['by_m']))]['residues'] / 1.0e6:.1f}M "
            f"residues over {raw_size['symbols']} symbols, a raw size of "
            f"{raw_size['by_m'][str(min(int(m) for m in raw_size['by_m']))]['raw_size_bits'] / 1.0e6:.1f} Mbit that no "
            f"description length of it can exceed. The published K_reuse is {min(shares):.0%} to {max(shares):.0%} of "
            + (
                f"it and crosses it at M = {', '.join(sorted(crossed, key=int))}."
                if crossed
                else "it and crosses it at no tier of the probe, whose corpus is far larger than the flagship's."
            )
        )
    reading.append(PROBE_FAMILY_COUNT_NOTE)
    reading.append(PROBE_TOTAL_CODE_NOTE)
    reading.append(PROBE_MEASUREMENT_NOTE)

    fit_runs = [r for r in readings if r["m_superfamilies"] in fit_m]
    payload: dict[str, Any] = {
        "schema": PROBE_ANALYSIS_SCHEMA,
        "analyzed_at_utc": _now_utc(),
        "analyzed_at_git_commit": resolve_git_head_commit(CODE_ROOT),
        "estimator": {
            "function": "infosd.panmodal_arena.prequential_demand.estimate_prequential_demand",
            "schema": prequential_demand.PREQUENTIAL_DEMAND_SCHEMA,
            "level_window_steps": [int(w) for w in level_window_steps],
            "reference_window_steps": int(reference_window_steps),
            "grid_every_steps": 1,
        },
        "levels": PROBE_LEVELS,
        "primary_level": PROBE_PRIMARY_LEVEL,
        "fit_m_tiers": fit_m,
        "check_m_tiers": check_m,
        "published_alpha": published_alpha,
        "demand_laws": PROBE_DEMAND_LAWS,
        "bootstrap": {"n_draws": int(n_bootstrap), "rng_seed": int(bootstrap_seed), "method": POOLED_SCALE_BOOTSTRAP_NOTE},
        "extrapolation_assumes": {
            "m_full": [float(m) for m in m_full],
            "training_tokens_d": float(np.mean([r["training_tokens"] for r in fit_runs])) if fit_runs else None,
            "coded_tokens": float(np.mean([r["coded_tokens"] for r in fit_runs])) if fit_runs else None,
            "passes": 1,
            "statement": (
                "K_preq(M_full) is the law's value for a corpus of M_full superfamilies with the probe's D training "
                "tokens (D / M_full per superfamily), coded in one pass by the size's learner (`by_scale.<size>.learner`). "
                "D was not varied."
            ),
        },
        "n_runs": len(readings),
        "by_scale": by_scale,
        "size_agreement": size_agreement,
        "total_code": {
            "family_count_note": PROBE_FAMILY_COUNT_NOTE,
            "bound_note": PROBE_TOTAL_CODE_NOTE,
            "published_K_reuse_by_m_bits": {str(m): k for m, k in sorted(published_k_reuse.items())},
            "probe_capacity_difference_bits": capacity_difference,
            "corpus_raw_size": raw_size,
            "published_demand_against_its_own_corpora": own_corpora,
        },
        "reading": reading,
        "runs": sorted(readings, key=lambda r: r["run_id"]),
    }
    write_json_with_sha256(Path(output_json).resolve(), payload)
    return payload


__all__ = [
    "PROBE_ANALYSIS_SCHEMA",
    "PROBE_DEMAND_LAWS",
    "PROBE_EVALUATION_PASS_FRACTIONS",
    "PROBE_FAMILY_COUNT_NOTE",
    "PROBE_INTERMEDIATE_EVAL_DRAWS",
    "PROBE_LEVELS",
    "PROBE_LEVEL_WINDOW_STEPS",
    "PROBE_LR_SCHEDULE",
    "PROBE_MEASUREMENT_NOTE",
    "PROBE_PLATEAU_MAX_GROWTH",
    "PROBE_PRIMARY_LEVEL",
    "PROBE_QUEUE_SCHEMA",
    "PROBE_REFERENCE_WINDOW_STEPS",
    "PROBE_RUN_RECEIPT_SCHEMA",
    "PROBE_SCALE_GROUPS",
    "PROBE_TOTAL_CODE_NOTE",
    "PROBE_WARMUP_PASS_FRACTION",
    "PUBLISHED_CORPUS_CROSSING_NOTE",
    "analyze_prequential_demand_probe",
    "build_probe_queue",
    "execute_probe_run",
    "extrapolate_prequential_demand",
    "probe_evaluation_steps",
    "probe_receipt_path",
    "probe_run_id",
    "probe_step_log_dir",
    "probe_step_log_path",
    "run_probe_worker_queue",
]
