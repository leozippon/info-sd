"""Unified Muon+AdamW trainer, DDP/Spot-lease engine, and checkpointing for 1.5-1.7 & 2.1."""
from __future__ import annotations

import contextlib
import json
import logging
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..memory_capacity.data import generate_iid_aa_dataset
from ..memory_capacity.optimizers import (
    DEFAULT_MUON_LR,
    DEFAULT_MUON_MOMENTUM,
    DEFAULT_MUON_NS_STEPS,
    MuonWithAdamW,
    set_optimizer_lr,
)
from ..supply_demand.corpus import Stage2Bundle, atomic_write_json_with_sha256, sha256_file
from ..supply_demand.objectives import (
    PackedSequenceStore,
    compute_objective_loss,
    prepare_objective_batch,
)
from ..supply_demand.spec import (
    should_enable_gradient_checkpointing,
    vram_safe_micro_batch_cap,
)
from ..supply_demand.training import (
    PREEMPT_EXIT_CODE,
    ActiveLease,
    DistributedContext,
    SharedLeaseManager,
    atomic_torch_save,
    compute_lr,
    compute_peak_lr,
    compute_warmup_steps,
    setup_distributed,
)
from .backbone import ArchitectureTransformer, count_architecture_parameters
from .evaluation import (
    SyntheticPoolSlice,
    evaluate_natural_pool,
    evaluate_pure_random_capacity,
    evaluate_synthetic_pool,
    load_synthetic_pool_slice,
)
from .spec import (
    INPUT_VOCAB_SIZE,
    LN2,
    OPTIMIZERS,
    VOCAB_AA,
    ArchitectureRunSpec,
    assert_no_forbidden_infra_strings,
    objective_display_name,
)

ARCH_RUN_RECEIPT_SCHEMA = "architecture_suite_run"
ARCH_CHECKPOINT_SCHEMA = "architecture_suite_ckpt"

logger = logging.getLogger(__name__)


def is_excluded_from_muon_arch(param_name: str, param: torch.Tensor) -> bool:
    """Return True if parameter should be optimized by AdamW rather than Newton-Schulz Muon."""
    if param.ndim != 2:
        return True
    lname = param_name.lower()
    excluded_substrings = (
        "tok_emb",
        "lm_head",
        "engram_embed",
        "embed",
        "w_router",
        "router",
        "mhc_",
        "loop_step",
        "loop_gate",
        "attnres_",
    )
    return any(tok in lname for tok in excluded_substrings)


def build_architecture_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "muon",
    peak_lr: float,
    weight_decay: float = 0.01,
    engram_weight_decay: float = 0.0,
    device: torch.device,
    muon_lr: float = DEFAULT_MUON_LR,
    muon_lr_scale: float | None = None,
) -> tuple[torch.optim.Optimizer, dict[str, int]]:
    """Build hybrid `Muon + AdamW` or `AdamW` optimizer with strict sparse Engram separation.

    - Dense 2D hidden matrices (attention QKV/O/Gate, SwiGLU FFN, MoE expert SwiGLU, Engram dense
      value/gate projections): ``Muon`` (Newton-Schulz 5) when ``optimizer_name == 'muon'``.
    - Sparse ``Engram`` lookup tables (``engram_embed_tables``): ``AdamW`` with ``engram_weight_decay``
      (default ``0.0`` so unqueried hash buckets never decay).
    - Token/readout embeddings (``tok_emb``, ``lm_head``): ``AdamW`` with ``weight_decay``.
    - 1D norms/gains, ``mHC`` Birkhoff logits, ``Looped`` step weights/gates, ``Value Residual``
      mixing weights, and ``MoE`` router weights: ``AdamW`` with ``weight_decay = 0.0``.
    """
    opt_key = str(optimizer_name).strip().lower()
    if opt_key not in OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer {optimizer_name!r}; expected {OPTIMIZERS}")

    engram_params: list[nn.Parameter] = []
    muon_params: list[nn.Parameter] = []
    adamw_decay_params: list[nn.Parameter] = []
    adamw_no_decay_params: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if "engram_embed" in lname:
            engram_params.append(param)
        elif opt_key == "muon" and not is_excluded_from_muon_arch(name, param):
            muon_params.append(param)
        elif param.ndim >= 2 and not any(
            tok in lname
            for tok in ("mhc_", "loop_step", "loop_gate", "w_router", "router", "attnres_")
        ):
            adamw_decay_params.append(param)
        else:
            adamw_no_decay_params.append(param)

    split_summary = {
        "n_params_muon": int(sum(p.numel() for p in muon_params)),
        "n_params_adamw_engram": int(sum(p.numel() for p in engram_params)),
        "n_params_adamw_decay": int(sum(p.numel() for p in adamw_decay_params)),
        "n_params_adamw_no_decay": int(sum(p.numel() for p in adamw_no_decay_params)),
    }

    if opt_key == "adamw":
        groups: list[dict[str, Any]] = []
        if adamw_decay_params:
            groups.append(
                {"params": adamw_decay_params, "weight_decay": float(weight_decay), "peak_lr": float(peak_lr)}
            )
        if engram_params:
            groups.append(
                {"params": engram_params, "weight_decay": float(engram_weight_decay), "peak_lr": float(peak_lr)}
            )
        if adamw_no_decay_params:
            groups.append(
                {"params": adamw_no_decay_params, "weight_decay": 0.0, "peak_lr": float(peak_lr)}
            )
        return (
            torch.optim.AdamW(
                groups,
                lr=float(peak_lr),
                betas=(0.9, 0.95),
                eps=1e-8,
                fused=(device.type == "cuda"),
            ),
            split_summary,
        )

    eff_muon_lr = (
        float(peak_lr) * float(muon_lr_scale)
        if muon_lr_scale is not None
        else float(muon_lr)
    )
    groups = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "use_muon": True,
                "lr": eff_muon_lr,
                "peak_lr": eff_muon_lr,
                "momentum": DEFAULT_MUON_MOMENTUM,
                "nesterov": True,
                "ns_steps": DEFAULT_MUON_NS_STEPS,
                "weight_decay": float(weight_decay),
            }
        )
    if engram_params:
        groups.append(
            {
                "params": engram_params,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": float(engram_weight_decay),
            }
        )
    if adamw_decay_params:
        groups.append(
            {
                "params": adamw_decay_params,
                "use_muon": False,
                "lr": float(peak_lr),
                "peak_lr": float(peak_lr),
                "weight_decay": float(weight_decay),
            }
        )
    if adamw_no_decay_params:
        groups.append(
            {
                "params": adamw_no_decay_params,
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
    return opt, split_summary


def is_arch_run_completed(runs_dir: Path, run_id: str) -> bool:
    """Verify completed architecture run receipt JSON and its .sha256 sidecar."""
    json_path = runs_dir / f"{run_id}.json"
    sha_path = json_path.with_name(json_path.name + ".sha256")
    if not (json_path.is_file() and sha_path.is_file()):
        return False
    parts = sha_path.read_text(encoding="utf-8").strip().split()
    if not parts or parts[0] != sha256_file(json_path):
        return False
    try:
        doc = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        isinstance(doc, dict)
        and doc.get("schema") == ARCH_RUN_RECEIPT_SCHEMA
        and doc.get("status") == "complete"
    )


def _fixed_sequences_to_store(seqs: np.ndarray) -> PackedSequenceStore:
    u8 = np.ascontiguousarray(seqs, dtype=np.uint8)
    n_seq, seq_len = u8.shape
    lengths = np.full(n_seq, seq_len, dtype=np.int32)
    offsets = np.arange(0, (n_seq + 1) * seq_len, seq_len, dtype=np.int64)
    return PackedSequenceStore(tokens_flat=u8.reshape(-1), offsets=offsets, lengths=lengths)


def execute_architecture_run(
    run_spec: ArchitectureRunSpec,
    out_dir: Path | str,
    *,
    synthetic_pool_dir: Path | str | None = None,
    natural_bundle: Stage2Bundle | None = None,
    data_cache_dir: Path | str | None = None,
    device: torch.device | str | None = None,
    use_compile: bool = False,
    resume: bool = True,
    lease_manager: SharedLeaseManager | None = None,
    active_lease: ActiveLease | None = None,
    install_signal_handlers: bool = False,
) -> dict[str, Any]:
    """Execute one complete or resumed Supply/Natural Architecture training & evaluation run."""
    ctx: DistributedContext = setup_distributed(device=device)
    out_root = Path(out_dir).resolve()
    runs_dir = out_root / "runs"
    ckpt_dir = out_root / "checkpoints"
    if ctx.rank == 0:
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if ctx.is_distributed:
        dist.barrier()

    if is_arch_run_completed(runs_dir, run_spec.run_id):
        receipt_path = runs_dir / f"{run_spec.run_id}.json"
        return json.loads(receipt_path.read_text(encoding="utf-8"))

    # 1. Load training & evaluation data for the selected pool_type
    pure_random_seqs: np.ndarray | None = None
    synth_slice: SyntheticPoolSlice | None = None
    train_store: PackedSequenceStore

    if run_spec.pool_type == "pure_random":
        n_seq = run_spec.resolved_pure_random_n_sequences()
        try:
            from src.capability.synthetic_pool import PureRandomPoolStore  # type: ignore[import-not-found]

            pr_ds = PureRandomPoolStore().get_dataset(
                scale_id=run_spec.architecture.scale_id,
                capacity_ratio=run_spec.capacity_ratio,
                mode="single",
            )
            if run_spec.n_sequences_override is None and hasattr(pr_ds, "sequences"):
                pure_random_seqs = np.ascontiguousarray(pr_ds.sequences, dtype=np.uint8)
        except Exception:
            pure_random_seqs = None
        if pure_random_seqs is None:
            pure_random_seqs = generate_iid_aa_dataset(
                n_seq,
                seq_len=run_spec.max_seq_len,
                vocab_size=VOCAB_AA,
                data_seed=run_spec.data_seed,
                data_cache_dir=data_cache_dir,
                verify_unique=True,
            )
        train_store = _fixed_sequences_to_store(pure_random_seqs)
    elif run_spec.pool_type == "synthetic_gt":
        synth_slice = load_synthetic_pool_slice(
            synthetic_pool_dir,
            d_tokens=run_spec.d_tokens,
            m_families=run_spec.m_families,
        )
        train_store = _fixed_sequences_to_store(synth_slice.train_sequences)
    elif run_spec.pool_type == "natural":
        if natural_bundle is None:
            raise ValueError("natural_bundle is required when pool_type == 'natural'")
        train_store = natural_bundle.load_arm_splits(run_spec.arm_id)["train"]
    else:
        raise ValueError(f"Unsupported pool_type {run_spec.pool_type!r}")

    # 2. Construct model, DDP wrapper, and hybrid Muon+AdamW optimizer
    torch.manual_seed(int(run_spec.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(run_spec.seed))

    total_vram = (
        int(torch.cuda.get_device_properties(ctx.device).total_memory)
        if ctx.device.type == "cuda"
        else None
    )
    use_grad_ckpt = should_enable_gradient_checkpointing(
        run_spec.architecture.scale_id,
        total_vram,
        requested=run_spec.gradient_checkpointing,
    )

    arch_model = ArchitectureTransformer(
        run_spec.architecture,
        run_spec.objective,
        max_seq_len=max(int(run_spec.max_seq_len), int(train_store.lengths.max())),
        input_vocab_size=INPUT_VOCAB_SIZE,
        output_vocab_size=VOCAB_AA,
        gradient_checkpointing=use_grad_ckpt,
    ).to(device=ctx.device)

    param_counts = count_architecture_parameters(arch_model)

    micro_bs = vram_safe_micro_batch_cap(
        run_spec.architecture.scale_id,
        total_vram,
        int(run_spec.batch_size),
    )
    grad_accum = max(1, int(run_spec.grad_accum_steps))
    eff_bs = micro_bs * grad_accum * ctx.world_size
    steps_per_epoch = max(1, train_store.n_sequences // max(1, eff_bs))
    total_steps = steps_per_epoch * int(run_spec.max_epochs)

    peak_lr = compute_peak_lr(
        arch_model.spec.base_lr,
        eff_bs,
        override=run_spec.peak_lr_override,
    )
    warmup_steps = compute_warmup_steps(total_steps, override=run_spec.warmup_steps_override)

    optimizer, opt_split = build_architecture_optimizer(
        arch_model,
        optimizer_name=run_spec.optimizer,
        peak_lr=peak_lr,
        weight_decay=run_spec.weight_decay,
        engram_weight_decay=run_spec.architecture.engram.weight_decay,
        device=ctx.device,
        muon_lr=run_spec.muon_lr,
        muon_lr_scale=run_spec.muon_lr_scale,
    )

    train_module: nn.Module = arch_model
    if use_compile and ctx.device.type == "cuda":
        train_module = torch.compile(train_module)  # type: ignore[assignment]
    if ctx.is_distributed:
        ddp_kwargs: dict[str, Any] = (
            {"device_ids": [ctx.local_rank], "output_device": ctx.local_rank}
            if ctx.device.type == "cuda"
            else {}
        )
        train_module = DDP(train_module, **ddp_kwargs)

    eval_epoch_set = set(run_spec.eval_epochs)
    save_milestone_set = set(run_spec.save_milestone_epochs)

    # 3. Resume from _latest.pt if present
    latest_ckpt_path = ckpt_dir / f"{run_spec.run_id}_latest.pt"
    start_epoch = 1
    start_step_in_epoch = 0
    global_step = 0
    tokens_seen = 0
    elapsed_prev_sec = 0.0
    milestones: list[dict[str, Any]] = []
    resume_epoch_loss_sum = 0.0
    resume_epoch_loss_steps = 0
    last_train_loss_bits: float | None = None

    if resume and latest_ckpt_path.is_file():
        ckpt = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
        arch_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 1))
        start_step_in_epoch = int(ckpt.get("step_in_epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        elapsed_prev_sec = float(ckpt.get("wall_sec", 0.0))
        milestones = list(ckpt.get("milestones", []))
        resume_epoch_loss_sum = float(ckpt.get("epoch_loss_sum", 0.0))
        resume_epoch_loss_steps = int(ckpt.get("epoch_loss_steps", 0))
        if ckpt.get("last_train_loss_bits") is not None:
            last_train_loss_bits = float(ckpt["last_train_loss_bits"])
        ckpt_eval_done = bool(ckpt.get("epoch_eval_done", False))
        ckpt_evaluated_epochs = {int(m["epoch"]) for m in milestones if "epoch" in m}
        if start_step_in_epoch >= steps_per_epoch:
            needs_ep_eval = (
                not ckpt_eval_done
                and (start_epoch in eval_epoch_set or start_epoch == int(run_spec.max_epochs))
                and start_epoch not in ckpt_evaluated_epochs
            )
            needs_ms_ckpt = (not ckpt_eval_done) and (start_epoch in save_milestone_set)
            if needs_ep_eval or needs_ms_ckpt:
                start_step_in_epoch = steps_per_epoch
            else:
                start_epoch += 1
                start_step_in_epoch = 0
                resume_epoch_loss_sum = 0.0
                resume_epoch_loss_steps = 0

    preempt_requested = False
    prev_sigterm: Any = None
    prev_sigint: Any = None

    def _on_signal(signum: int, frame: Any) -> None:
        nonlocal preempt_requested
        preempt_requested = True

    if install_signal_handlers:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
        prev_sigint = signal.signal(signal.SIGINT, _on_signal)

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if run_spec.precision == "bf16" and ctx.device.type == "cuda"
        else contextlib.nullcontext()
    )

    t_run_start = time.perf_counter()
    last_ckpt_time = t_run_start
    last_heartbeat_time = t_run_start

    def _save_ckpt(
        path: Path,
        ep: int,
        step_ep: int,
        *,
        epoch_eval_done: bool = False,
        ep_loss_sum: float = 0.0,
        ep_loss_steps: int = 0,
        last_loss_bits: float | None = None,
    ) -> None:
        if ctx.rank != 0:
            return
        payload = {
            "schema": ARCH_CHECKPOINT_SCHEMA,
            "run_id": run_spec.run_id,
            "run_spec": run_spec.to_dict(),
            "epoch": int(ep),
            "step_in_epoch": int(step_ep),
            "epoch_done": int(ep - 1),
            "epoch_eval_done": bool(epoch_eval_done),
            "epoch_loss_sum": float(ep_loss_sum),
            "epoch_loss_steps": int(ep_loss_steps),
            "last_train_loss_bits": None if last_loss_bits is None else float(last_loss_bits),
            "global_step": int(global_step),
            "tokens_seen": int(tokens_seen),
            "wall_sec": float(elapsed_prev_sec + (time.perf_counter() - t_run_start)),
            "milestones": milestones,
            "model_state_dict": arch_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        atomic_torch_save(path, payload)

    probe_milestone_set = set(run_spec.probe_milestone_epochs)

    def _run_evaluation(epoch_num: int, *, is_final: bool, train_loss_bits: float) -> dict[str, Any]:
        eval_probes = (
            (is_final and bool(run_spec.eval_layerwise_probes_at_final))
            or bool(run_spec.eval_layerwise_probes_at_milestones)
            or (int(epoch_num) in probe_milestone_set)
        )
        eval_ds = True if is_final else bool(run_spec.eval_downstream_at_milestones)

        if run_spec.pool_type == "pure_random":
            assert pure_random_seqs is not None
            ev = evaluate_pure_random_capacity(
                arch_model,
                pure_random_seqs,
                objective=run_spec.objective,
                batch_size=micro_bs,
                precision=run_spec.precision,
                mask_rate=run_spec.mask_rate,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        elif run_spec.pool_type == "synthetic_gt":
            assert synth_slice is not None
            ev = evaluate_synthetic_pool(
                arch_model,
                synth_slice,
                objective=run_spec.objective,
                batch_size=micro_bs,
                precision=run_spec.precision,
                mask_rate=run_spec.mask_rate,
                eval_temperature_calibration=run_spec.eval_temperature_calibration,
                eval_ddg=eval_ds,
                eval_layerwise_probes=eval_probes,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        else:
            assert natural_bundle is not None
            ev = evaluate_natural_pool(
                arch_model,
                natural_bundle,
                run_spec.arm_id,
                objective=run_spec.objective,
                batch_size=micro_bs,
                precision=run_spec.precision,
                mask_rate=run_spec.mask_rate,
                eval_temperature_calibration=run_spec.eval_temperature_calibration,
                eval_downstream=eval_ds,
                eval_proteingym_full=is_final,
                eval_layerwise_probes=eval_probes,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
        return {
            "epoch": int(epoch_num),
            "global_step": int(global_step),
            "tokens_seen": int(tokens_seen),
            "train_loss_bits_per_tok": float(train_loss_bits),
            "wall_sec": float(elapsed_prev_sec + (time.perf_counter() - t_run_start)),
            "arch_diagnostics": arch_model.architecture_diagnostics(),
            **ev,
        }

    evaluated_epochs = {int(m["epoch"]) for m in milestones if "epoch" in m}

    try:
        for epoch in range(start_epoch, int(run_spec.max_epochs) + 1):
            train_module.train()
            rng_ep = np.random.Generator(np.random.PCG64([int(run_spec.seed), int(epoch), 0x9E3779B9]))
            perm = rng_ep.permutation(train_store.n_sequences)

            if epoch == start_epoch and start_step_in_epoch > 0:
                first_step = start_step_in_epoch
                epoch_loss_sum = resume_epoch_loss_sum
                epoch_loss_steps = resume_epoch_loss_steps
            else:
                first_step = 0
                epoch_loss_sum = 0.0
                epoch_loss_steps = 0

            for step_in_ep in range(first_step, steps_per_epoch):
                global_step += 1
                cur_lr = compute_lr(
                    global_step,
                    total_steps=total_steps,
                    peak_lr=peak_lr,
                    warmup_steps=warmup_steps,
                    schedule=run_spec.lr_schedule,
                    cooldown_fraction=run_spec.cooldown_fraction,
                    min_lr_ratio=run_spec.min_lr_ratio,
                )
                set_optimizer_lr(optimizer, cur_lr, peak_lr=peak_lr)
                optimizer.zero_grad(set_to_none=True)

                step_base = step_in_ep * eff_bs
                step_loss_accum = 0.0
                step_tokens_local = 0

                for accum_idx in range(grad_accum):
                    rank_slot = accum_idx * ctx.world_size + ctx.rank
                    idx_start = step_base + rank_slot * micro_bs
                    idx_end = min(train_store.n_sequences, idx_start + micro_bs)
                    if idx_end <= idx_start:
                        batch_indices = perm[:micro_bs]
                    else:
                        batch_indices = perm[idx_start:idx_end]

                    batch_tokens, lengths = train_store.collate_indices(
                        batch_indices,
                        device=ctx.device,
                        pad_to_multiple=8,
                    )
                    gen = torch.Generator(device=ctx.device)
                    gen.manual_seed(
                        (int(run_spec.seed) * 1_000_003 + global_step * 97 + accum_idx * 13 + ctx.rank)
                        & 0x7FFFFFFFFFFFFFFF
                    )
                    prepared = prepare_objective_batch(
                        run_spec.objective,
                        batch_tokens,
                        lengths,
                        mask_fraction=run_spec.mask_rate,
                        generator=gen,
                    )

                    sync_ctx = (
                        train_module.no_sync()  # type: ignore[attr-defined]
                        if (ctx.is_distributed and accum_idx < grad_accum - 1)
                        else contextlib.nullcontext()
                    )
                    with sync_ctx:
                        with autocast_ctx:
                            logits = train_module(
                                prepared.input_ids,
                                prepared.attention_mask,
                                right_padded=True,
                            )
                            loss_nats = compute_objective_loss(logits, prepared)
                        (loss_nats / float(grad_accum)).backward()

                    step_loss_accum += float(loss_nats.detach().item()) / float(grad_accum)
                    step_tokens_local += int(lengths.sum().item())

                torch.nn.utils.clip_grad_norm_(arch_model.parameters(), max_norm=1.0)
                optimizer.step()
                arch_model.step_moe_router_biases(sync_ddp=ctx.is_distributed)

                if ctx.is_distributed:
                    tok_t = torch.tensor([step_tokens_local], device=ctx.device, dtype=torch.int64)
                    dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
                    tokens_seen += int(tok_t.item())
                else:
                    tokens_seen += step_tokens_local

                step_loss_bits = step_loss_accum / LN2
                epoch_loss_sum += step_loss_bits
                epoch_loss_steps += 1
                last_train_loss_bits = step_loss_bits

                now = time.perf_counter()
                if ctx.rank == 0 and lease_manager is not None and active_lease is not None:
                    if (now - last_heartbeat_time) >= 30.0:
                        lease_manager.heartbeat(active_lease)
                        last_heartbeat_time = now

                if (now - last_ckpt_time) >= float(run_spec.checkpoint_interval_sec):
                    _save_ckpt(
                        latest_ckpt_path,
                        epoch,
                        step_in_ep + 1,
                        epoch_eval_done=False,
                        ep_loss_sum=epoch_loss_sum,
                        ep_loss_steps=epoch_loss_steps,
                        last_loss_bits=last_train_loss_bits,
                    )
                    last_ckpt_time = now

                if ctx.is_distributed:
                    p_flag = torch.tensor(
                        [1 if preempt_requested else 0], device=ctx.device, dtype=torch.int64
                    )
                    dist.all_reduce(p_flag, op=dist.ReduceOp.MAX)
                    preempt_requested = bool(p_flag.item() > 0)

                if preempt_requested:
                    _save_ckpt(
                        latest_ckpt_path,
                        epoch,
                        step_in_ep + 1,
                        epoch_eval_done=False,
                        ep_loss_sum=epoch_loss_sum,
                        ep_loss_steps=epoch_loss_steps,
                        last_loss_bits=last_train_loss_bits,
                    )
                    if ctx.is_distributed:
                        dist.barrier()
                    return {
                        "schema": ARCH_RUN_RECEIPT_SCHEMA,
                        "run_id": run_spec.run_id,
                        "status": "preempted",
                        "epoch_done": epoch - 1,
                        "step_in_epoch": step_in_ep + 1,
                        "global_step": global_step,
                    }

            if epoch_loss_steps > 0:
                mean_ep_loss_bits = epoch_loss_sum / float(epoch_loss_steps)
                last_train_loss_bits = mean_ep_loss_bits
            elif last_train_loss_bits is not None:
                mean_ep_loss_bits = float(last_train_loss_bits)
            else:
                mean_ep_loss_bits = float("nan")
            is_final_ep = epoch == int(run_spec.max_epochs)

            if (epoch in eval_epoch_set or is_final_ep) and epoch not in evaluated_epochs:
                if ctx.rank == 0 and lease_manager is not None and active_lease is not None:
                    lease_manager.heartbeat(active_lease)
                    last_heartbeat_time = time.perf_counter()
                ms_entry = _run_evaluation(
                    epoch,
                    is_final=is_final_ep,
                    train_loss_bits=mean_ep_loss_bits,
                )
                if ctx.rank == 0:
                    milestones.append(ms_entry)
                    if lease_manager is not None and active_lease is not None:
                        lease_manager.heartbeat(active_lease)
                        last_heartbeat_time = time.perf_counter()
                evaluated_epochs.add(epoch)
                if ctx.is_distributed:
                    dist.barrier()
                _save_ckpt(
                    latest_ckpt_path,
                    epoch + 1,
                    0,
                    epoch_eval_done=True,
                    last_loss_bits=last_train_loss_bits,
                )
                last_ckpt_time = time.perf_counter()

            if epoch in save_milestone_set:
                _save_ckpt(
                    ckpt_dir / f"{run_spec.run_id}_e{epoch:04d}.pt",
                    epoch + 1,
                    0,
                    epoch_eval_done=True,
                    last_loss_bits=last_train_loss_bits,
                )

        lease_ok = True
        if ctx.rank == 0 and lease_manager is not None and active_lease is not None:
            lease_ok = lease_manager.verify_ownership(active_lease)
        if ctx.is_distributed:
            ok_flag = torch.tensor([1 if lease_ok else 0], device=ctx.device, dtype=torch.int64)
            dist.broadcast(ok_flag, src=0)
            lease_ok = bool(ok_flag.item() > 0)
        if not lease_ok:
            if ctx.rank == 0:
                logger.warning(
                    "Fencing gate aborted publish for %s: lease ownership lost (%s).",
                    run_spec.run_id,
                    active_lease.path if active_lease is not None else "unknown",
                )
            return {
                "schema": ARCH_RUN_RECEIPT_SCHEMA,
                "run_id": run_spec.run_id,
                "status": "aborted_lost_lease",
            }

        if run_spec.save_final_checkpoint:
            _save_ckpt(
                ckpt_dir / f"{run_spec.run_id}_final.pt",
                int(run_spec.max_epochs) + 1,
                0,
                epoch_eval_done=True,
                last_loss_bits=last_train_loss_bits,
            )

        total_wall_sec = float(elapsed_prev_sec + (time.perf_counter() - t_run_start))
        receipt: dict[str, Any] = {}
        if ctx.rank == 0:
            final_eval = milestones[-1] if milestones else {}
            receipt = {
                "schema": ARCH_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": run_spec.run_id,
                "pool_type": run_spec.pool_type,
                "objective": run_spec.objective,
                "paradigm_display": objective_display_name(run_spec.objective),
                "architecture": run_spec.architecture.to_dict(),
                "run_spec": run_spec.to_dict(),
                "parameter_counts": param_counts,
                "optimizer_split": opt_split,
                "training_geometry": {
                    "world_size": ctx.world_size,
                    "micro_batch_size": micro_bs,
                    "grad_accum_steps": grad_accum,
                    "effective_batch_size": eff_bs,
                    "steps_per_epoch": steps_per_epoch,
                    "total_steps": total_steps,
                    "peak_lr": peak_lr,
                    "warmup_steps": warmup_steps,
                    "n_train_sequences": int(train_store.n_sequences),
                    "total_train_residues": int(train_store.total_tokens),
                },
                "epochs_completed": int(run_spec.max_epochs),
                "global_step": int(global_step),
                "tokens_seen": int(tokens_seen),
                "wall_sec": total_wall_sec,
                "milestones": milestones,
                "final_eval": final_eval,
            }
            assert_no_forbidden_infra_strings(receipt, label=run_spec.run_id)
            atomic_write_json_with_sha256(runs_dir / f"{run_spec.run_id}.json", receipt)
            if latest_ckpt_path.is_file():
                latest_ckpt_path.unlink(missing_ok=True)

        if ctx.is_distributed:
            dist.barrier()
            if ctx.rank != 0:
                receipt = json.loads((runs_dir / f"{run_spec.run_id}.json").read_text(encoding="utf-8"))
        return receipt
    finally:
        if install_signal_handlers:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)


__all__ = [
    "ARCH_CHECKPOINT_SCHEMA",
    "ARCH_RUN_RECEIPT_SCHEMA",
    "ActiveLease",
    "PREEMPT_EXIT_CODE",
    "SharedLeaseManager",
    "build_architecture_optimizer",
    "execute_architecture_run",
    "is_arch_run_completed",
    "is_excluded_from_muon_arch",
    "setup_distributed",
]
