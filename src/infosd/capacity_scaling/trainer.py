"""Token-budget training and resumable milestone receipts."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ..core.io import sha256_file, write_json_with_sha256
from ..core.optimizers import build_infosd_optimizer, compute_width_scaled_lr, set_optimizer_lr
from .backbones import build_backbone, count_backbone_parameters
from .data import (
    H_0,
    LN2,
    MAX_TRAIN_EVAL_SEQS,
    VOCAB_SIZE,
    load_dataset_bundle,
    make_batch,
    merge_batches,
    plan_batches,
    train_eval_sets,
    train_unigram_logp,
    use_packed_batches,
)
from .evaluator import (
    LOG_TAU_BOUNDS,
    _winning_snapshot,
    cache_split_logits,
    eligible_pool_steps,
    evaluate_milestone_three_tier,
    select_cross_fitted_trajectory_optimum,
)

MIN_COMPILE_PARAMETERS = 3_000_000


def compute_adaptive_schedule(
    total_train_tokens,
    *,
    min_batch_tokens=2048,
    max_batch_tokens=262144,
    s_min=None,
    min_lr_scale=0.35,
    cooldown_frac: float | None = None,
    s_max=None,
    max_epochs=96.0,
    n_milestones=18,
    random_objective=None,
    target_exposures=1500.0,
):
    if not 0 < min_lr_scale <= 1:
        raise ValueError("min_lr_scale must be in (0, 1]")
    if cooldown_frac is not None and not 0 < cooldown_frac <= 1:
        raise ValueError("cooldown_frac must be in (0, 1]")
    d = total_train_tokens
    random_pool = random_objective is not None
    if s_min is None:
        s_min = 1600 if random_pool else 20000
        if s_max is not None:
            s_min = min(s_min, s_max)
    if d <= 0 or not 0 < min_batch_tokens <= max_batch_tokens or s_min < 1 or n_milestones < 2 or max_epochs <= 0:
        raise ValueError("Invalid schedule")
    if s_max is not None and s_max < s_min:
        raise ValueError("Invalid step bounds")
    if random_pool:
        batch = min(max_batch_tokens, max(min_batch_tokens, 2 ** math.floor(math.log2(d / 16))))
        site_frac = 0.15 if random_objective == "mlm_15" else 1.0
        steps = min(s_max or 120000, max(s_min, math.ceil(target_exposures * d / (batch * site_frac))))
        first = min(steps, max(1, _warmup_steps(steps) // 4))
        milestones = sorted({0, steps, *np.geomspace(first, steps, n_milestones - 1).round().astype(int).tolist()})
    else:
        # The exposure target can extend the budget, never shorten convergence.
        floor = min(512, min_batch_tokens) if d < 8192 else min_batch_tokens
        target = round(min(d / 4, 2048 * (d / 65536) ** 0.58))
        batch = min(max_batch_tokens, max(floor, target))
        epochs = max(36.0, max_epochs * (max(d, 65536) / 65536) ** -0.11)
        steps = max(s_min, min(40000, round(epochs * d / batch)), math.ceil(36 * d / batch))
        if s_max is not None:
            steps = min(s_max, steps)
        fractions = np.r_[[0.03, 0.06, 0.10, 0.15, 0.22, 0.30, 0.40, 0.50], np.linspace(0.55, 1, 10)]
        if n_milestones != len(fractions):
            fractions = np.linspace(0.03, 1, n_milestones)
        milestones = sorted(set(np.maximum(1, np.rint(fractions * steps).astype(int)).tolist()))
    return dict(
        B_tok=batch, lr_scale=max(min_lr_scale, math.sqrt(batch / 65536.0)), S_total=steps,
        milestones=milestones, cooldown_frac=cooldown_frac,
        lr_schedule="constant" if random_pool else "cosine" if cooldown_frac is None else "wsd",
    )


def _warmup_steps(total):
    return max(1, round(0.05 * total))


def wsd_multiplier(step, total, *, constant_after_warmup=False, cooldown_frac: float = 0.25):
    warmup = _warmup_steps(total)
    if step <= warmup:
        return step / warmup
    if constant_after_warmup:
        return 1.0
    return min(1.0, 0.1 + 0.9 * (total - step) / (cooldown_frac * total))


def cosine_multiplier(step, total):
    warmup = _warmup_steps(total)
    if step <= warmup:
        return step / warmup
    progress = (step - warmup) / (total - warmup)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def valid_receipt(path, *, payload: bytes | None = None):
    """Check the seal against the file or the exact bytes already read by a scanner."""
    path = Path(path)
    try:
        digest, name = Path(str(path) + ".sha256").read_text().strip().split(maxsplit=1)
        actual = sha256_file(path) if payload is None else hashlib.sha256(payload).hexdigest()
        return name == path.name and actual == digest
    except (FileNotFoundError, ValueError):
        return False


def _rng_state(device):
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def _atomic_torch_save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)


def _prune_snapshots(directory, steps):
    if directory.is_dir():
        keep = {directory / f"{step}.pt" for step in steps}
        for path in (*directory.glob("*.pt"), *directory.glob(".*.pt.*")):
            if path not in keep:
                path.unlink(missing_ok=True)
        if not keep:
            directory.rmdir()


def _training_config(config):
    ignored = {"gpus_per_task", "gpu_slots", "priority", "checkpoint_interval", "timed_checkpoint_sec",
               "eval_benchmarks", "save_final_checkpoint", "benchmark_sidecar_path",
               "final_checkpoint_path"}
    # Old manifests requested compilation even on the smallest rungs.
    if config.get("P_total", math.inf) < MIN_COMPILE_PARAMETERS:
        ignored.add("compile")
    return {"selection_tier": "H", **{key: value for key, value in config.items() if key not in ignored}}


def _compatible_extra_holdout_F(saved_config, requested_config):
    saved = saved_config.get("extra_holdout_F_paths") or {}
    requested = requested_config.get("extra_holdout_F_paths") or {}
    return all(
        track in requested and list(map(Path, paths)) == list(map(Path, requested[track]))
        for track, paths in saved.items()
    )


def _compatible_training_config(saved, requested):
    if not _compatible_extra_holdout_F(saved, requested):
        return False
    # Only new read-only panels and their minimum-fold guard may differ between otherwise identical runs.
    saved = _training_config(saved)
    requested = _training_config(requested)
    for item in (saved, requested):
        item.pop("extra_holdout_F_paths", None)
        if isinstance(item.get("loader"), dict):
            loader = {k: v for k, v in item["loader"].items() if k != "min_extra_holdout_sequences"}
            if loader:
                item["loader"] = loader
            else:
                item.pop("loader", None)
    return saved == requested


def save_checkpoint(path, model, optimizer, config, **progress):
    rng = _rng_state(next(model.parameters()).device)
    states = [rng]
    if dist.is_initialized():
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, rng)
        if dist.get_rank():
            return
    path = Path(path)
    directory = path.with_suffix(".snapshots")
    snapshots = progress.pop("snapshots", {})
    files = {step: directory / f"{step}.pt" for step in sorted(snapshots)}
    for step, file in files.items():
        # A retry may have left a snapshot at the current step before committing its checkpoint.
        if step == progress["step"] or not file.exists():
            _atomic_torch_save(file, snapshots[step])
    progress["snapshot_steps"] = list(files)
    _atomic_torch_save(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                  config=config, rng=states, progress=progress))
    _prune_snapshots(directory, files)


def load_checkpoint(path, model, optimizer, config):
    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved_tier = state["config"].get("selection_tier", "H")
    requested_tier = config.get("selection_tier", "H")
    if saved_tier != requested_tier:
        legacy = "legacy " if "selection_tier" not in state["config"] else ""
        raise ValueError(
            f"Checkpoint selection_tier mismatch: {legacy}{saved_tier}-selected checkpoint "
            f"cannot be resumed under {requested_tier}-selection"
        )
    world = dist.get_world_size() if dist.is_initialized() else 1
    old_world = len(state["rng"])
    # The single rank can replay the saved global microbatch groups in order.
    # Rank-local dropout streams require the original process group.
    can_consolidate = (
        old_world > 1 and world == 1 and config.get("arch") == "dense_transformer"
        and config.get("objective") == "mlm_15" and model.config.dropout == 0
    )
    if not _compatible_training_config(state["config"], config) or not (old_world == world or can_consolidate):
        raise ValueError("Checkpoint config or world size mismatch")
    progress = state["progress"]
    progress.setdefault("batch_world", old_world)
    directory = path.with_suffix(".snapshots")
    # A crash can leave uncommitted weights at a step that will be replayed.
    # A later timed checkpoint may otherwise reuse those files as current winners.
    if not dist.is_initialized() or dist.get_rank() == 0:
        _prune_snapshots(directory, progress.get("snapshot_steps", ()))
    if "snapshot_steps" in progress:
        progress["snapshots"] = {
            step: torch.load(directory / f"{step}.pt", map_location="cpu", weights_only=True)
            for step in progress.pop("snapshot_steps")
        }
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    py, numpy, cpu, cuda = state["rng"][dist.get_rank() if dist.is_initialized() else 0]
    random.setstate(py)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    device = next(model.parameters()).device
    if cuda is not None and device.type == "cuda":
        torch.cuda.set_rng_state(cuda, device)
    return progress


def _batch_scale(device):
    if (device is not None and device.type == "cuda"
            and torch.cuda.get_device_properties(device).total_memory >= 75 * 1024**3):
        return 2
    return 1


def _micro_batch_tokens(budget: int, world: int, d_model: int, device=None) -> int:
    cap = 65536 if d_model <= 512 else 32768 if d_model <= 768 else 16384
    return min(max(1, budget // world), cap * _batch_scale(device))


def _updates(split, budget, world, seed, *, max_micro_tokens=None):
    """Accumulate compact microbatches into global optimizer steps."""
    per_rank = max(1, budget // world)
    if max_micro_tokens is not None:
        per_rank = min(per_rank, max_micro_tokens)
    plans = plan_batches(split, per_rank, seed=seed)
    if len(plans) < world:
        raise ValueError("Fewer training microbatches than ranks")
    groups = []
    start = total = 0
    for end, plan in enumerate(plans):
        if end - start >= world and total + 0.5 * plan.tokens >= budget:
            groups.append(plans[start:end])
            start, total = end, 0
        total += plan.tokens
    if len(plans) - start >= world:
        groups.append(plans[start:])
    else:
        groups[-1].extend(plans[start:])
    return groups


def _training_batches(split, plans, objective, *, packed, merge_limit):
    """Merge after random masking so the sampled sites and per-update denominator stay fixed."""
    i = 0
    while i < len(plans):
        plan = plans[i]
        batch = make_batch(split, plan, objective, packed=packed)
        i += 1
        if (i < len(plans) and plan.tokens + plans[i].tokens <= merge_limit
                and (packed or plan.padded_width == plans[i].padded_width)):
            batch = merge_batches(batch, make_batch(split, plans[i], objective, packed=packed))
            i += 1
        yield batch, i == len(plans)


# Bits per residue just under the uniform prior H_0 = log2(20). A loss above it has not ignited.
UNIGNITED_LOSS = 4.25
# Gap in bits per residue under which the homolog and training losses show no gain over unseen families.
ZERO_CLUSTER_GAIN = 0.02
MIN_IGNITION_STEPS = 20_000


def _regime_stop(trajectory, total, *, selection_tier="H", vocab_size=VOCAB_SIZE, log_tau_bounds=LOG_TAU_BOUNDS):
    """Stop on two memorization rebounds or on a three-milestone plateau of an ignited model."""
    if len(trajectory) < 4 or trajectory[-1]["step"] < 0.20 * total:
        return False
    pool_key = f"L_{selection_tier}_pool_cal"
    best = select_cross_fitted_trajectory_optimum(
        trajectory[:-2], selection_tier=selection_tier, vocab_size=vocab_size, log_tau_bounds=log_tau_bounds
    )
    if best["calibration_status"] != "ok":
        return False
    best_pool = np.mean([r[pool_key] for r in best["selected_folds"]])

    def means(key):
        return np.array([np.mean([r[key] for r in point["folds"]]) for point in trajectory[-3:]])

    pool, train = means(pool_key), means("L_T_test")
    # On the uniform plateau flat losses and their noise are a saddle point, not convergence or memorization.
    threshold = math.log2(vocab_size) - (H_0 - UNIGNITED_LOSS)
    if train[-1] > threshold or pool[-1] > threshold:
        return False
    step = trajectory[-1]["step"]
    rebound = (pool > best_pool + 0.02) & ((means(f"delta_cal_{selection_tier}_pool") > 0.08) | (pool - train > 0.25))
    pool_span, train_span = np.ptp(pool), np.ptp(train)
    plateau = step >= 0.50 * total and pool_span < 0.003 and train_span < 0.005
    # A model level with its unseen-family loss has learned the global structure only. Cluster
    # structure can ignite late, so that plateau has to outlast the ignition budget.
    ignition_budget = max(MIN_IGNITION_STEPS, int(0.85 * total))
    sustained_gain = True
    if selection_tier == "H":
        unseen = means("L_F_pool_cal")
        zero_gain = (unseen - pool < ZERO_CLUSTER_GAIN) & (unseen - train < ZERO_CLUSTER_GAIN)
        sustained_gain = not zero_gain.any()
        if zero_gain[-1] and step < ignition_budget:
            plateau = False
    # On long runs with sustained gain, project both recent loss ranges over the remaining steps.
    # A slow drift can still matter early in the schedule or while the model is igniting.
    if step >= max(25_000, ignition_budget) and sustained_gain:
        remaining_windows = (total - step) / (step - trajectory[-3]["step"])
        plateau = plateau or (pool_span * remaining_windows < 0.005 and train_span * remaining_windows < 0.020)
    return bool(rebound[-2:].all() or plateau)


def _empirical_entropy(tokens_flat, vocab_size=VOCAB_SIZE):
    counts = torch.bincount(tokens_flat.long(), minlength=vocab_size).float()
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * p.log2()).sum())


def _prepare_random_pool(bundle, task, parameters, seed):
    train = bundle.train
    entropy = _empirical_entropy(train.tokens_flat, train.vocab_size)
    headroom_bpp = float(task.get("headroom_bpp", 16.0 if task["objective"] == "mlm_15" else 48.0))
    target_tokens = math.ceil(headroom_bpp * parameters / max(entropy, 1e-6))
    if target_tokens >= train.total_tokens:
        return entropy
    k_seq = max(3, int(torch.searchsorted(train.offsets, target_tokens)))
    bundle.train = train.prefix(k_seq)
    max_seqs = task.get("loader", {}).get("max_train_eval_seqs", MAX_TRAIN_EVAL_SEQS)
    cap = task.get("loader", {}).get("max_eval_seqs_per_fold", MAX_TRAIN_EVAL_SEQS)
    bundle.train_eval_sets = train_eval_sets(bundle.train, min(max_seqs, cap), seed)
    bundle.cluster_counts = np.unique(bundle.train.cluster_ids, return_counts=True)[1]
    bundle.audit["train"] = bundle.train.counts()
    return _empirical_entropy(bundle.train.tokens_flat, train.vocab_size)


def _require_3di(split, label):
    if split.struct_3di_flat is None or not (split.struct_3di_flat < VOCAB_SIZE).any():
        raise ValueError(f"Missing valid 3Di tokens in {label}")


def _random_point(model, bundle, batch_tokens, step, density, H_0_emp):
    def mean_loss(splits):
        losses = []
        for split in splits:
            logits, targets = cache_split_logits(model, split, model.config.objective, batch_tokens)
            losses.append(float(torch.nn.functional.cross_entropy(logits.float(), targets) / LN2))
        return float(np.mean(losses))

    loss = mean_loss(bundle.train_eval_sets)
    point = dict(step=step, L_T=loss, c_used=density * max(0.0, H_0_emp - loss))
    if bundle.holdout_H:
        point["L_H_random"] = mean_loss(bundle.holdout_H)
    return point


def _plateau(trajectory, density, headroom_factor, H_0_emp, warmup, plateau_rel_tol=0.015):
    tail = [row["c_used"] for row in trajectory[-3:]]
    headroom = density * H_0_emp
    value = tail[-1]
    stable = (
        len(tail) == 3
        and trajectory[-3]["step"] > warmup
        and value > 0
        and max(tail) - min(tail) <= plateau_rel_tol * value
    )
    enough = headroom >= headroom_factor * value
    return dict(
        trajectory[-1],
        H_0_emp=H_0_emp,
        headroom=headroom,
        headroom_verified=enough,
        plateau=stable,
        c_inf=value if stable and enough else None,
    )


def _winning_steps(trajectory, *, selection_tier="H", **selection):
    """Keep each fold's best step even when another fold has no eligible step yet."""
    keep = set()
    for fold in range(3):
        candidates = eligible_pool_steps(trajectory, fold, selection_tier=selection_tier, **selection)
        if candidates:
            keep.add(min(candidates, key=lambda pair: pair[1][f"L_{selection_tier}_pool_cal"])[0])
    return keep


def _retain_candidates(model, screening, snapshots, **selection):
    """Pool eligibility only depends on the prefix, so only a new step can displace a winner."""
    current = screening[-1]["step"]
    keep = _winning_steps(screening, **selection)
    for step in snapshots.keys() - keep:
        del snapshots[step]
    if current in keep:
        snapshots[current] = {
            name: tensor.to(device="cpu", dtype=torch.bfloat16, copy=True)
            for name, tensor in model.state_dict().items()
        }


def run_capacity_scaling(task, *, device="cpu", selection_tier="H", vocab_size=VOCAB_SIZE):
    """Run a manifest task. Only rank zero publishes the receipt."""
    task = json.loads(json.dumps(task, default=str))
    if selection_tier != "H":
        task["selection_tier"] = selection_tier
    if vocab_size != VOCAB_SIZE:
        task["vocab_size"] = vocab_size
    output = Path(task["output_path"])
    device = torch.device(device)
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    if valid_receipt(output):
        receipt = json.loads(output.read_text())
        if not _compatible_training_config(receipt["config"], task):
            raise ValueError("Completed receipt config mismatch")
        return receipt
    checkpoint = Path(task.get("checkpoint_path", output.with_suffix(".pt")))
    final_checkpoint = Path(task.get("final_checkpoint_path", checkpoint.with_suffix(".final.pt")))
    if task.get("save_final_checkpoint") and final_checkpoint.resolve() in (checkpoint.resolve(), output.resolve()):
        raise ValueError("Final checkpoint requires a separate path from the resumable checkpoint and receipt")
    seed = task.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    random_pool = task.get("is_random_pool", False)
    options = task.get("model", {}).copy()
    loader = task.get("loader", {}).copy()
    for key in ("vocab_size", "prior_vocab_size", "selection_tier", "extra_holdout_F_paths",
                "require_disjoint_F_clusters", "allow_empty_H"):
        if key in task:
            loader[key] = task[key]
        elif key in options:
            loader[key] = options[key]
    bundle = load_dataset_bundle(
        task["train_path"], task.get("holdout_H_paths", []), task.get("holdout_F_paths", []),
        is_random_pool=random_pool, seed=seed, device=device, **loader,
    )
    # Snapshot retention depends on the effective tier, even for tasks that omit it.
    effective_tier = loader.get("selection_tier", "H")
    if not random_pool and np.all(bundle.cluster_counts == 1):
        effective_tier = "F"
    log_tau_bounds = task.get("log_tau_bounds", LOG_TAU_BOUNDS)
    selection = dict(selection_tier=effective_tier, vocab_size=bundle.train.vocab_size, log_tau_bounds=log_tau_bounds)
    checkpoint_config = dict(task, selection_tier=effective_tier)
    options.update(vocab_size=bundle.train.vocab_size, prior_vocab_size=bundle.train.prior_vocab_size)
    model = build_backbone(task["arch"], task["rung"], task["objective"], **options).to(device)
    if task.get("base_prior_path"):
        from .explicit_priors import load_frozen_base_prior

        prior = load_frozen_base_prior(task["base_prior_path"], expected_sha256=task.get("base_prior_sha256"))
        model.set_base_prior(prior.to(device))
    counts = count_backbone_parameters(model)
    if random_pool:
        H_0_emp = _prepare_random_pool(bundle, task, counts["P_total"], seed)
    if model.config.use_input_3di or model.config.use_aux_3di:
        _require_3di(bundle.train, "train")
    if model.config.use_input_3di and not random_pool:
        for tier, splits in (("H", bundle.holdout_H), ("F", bundle.holdout_F)):
            for i, split in enumerate(splits):
                _require_3di(split, f"holdout_{tier}_set{i}")
    d = bundle.train.total_tokens
    if task.get("D", d) != d or task.get("P_total", counts["P_total"]) != counts["P_total"]:
        raise ValueError("Task size differs from staged data or measured parameter count")
    schedule = compute_adaptive_schedule(
        d, random_objective=task["objective"] if random_pool else None, **task.get("schedule", {})
    )
    budget, total = schedule["B_tok"], schedule["S_total"]
    density = d / counts["P_total"]
    peak, muon_peak = compute_width_scaled_lr(model.config.d_model, lr_mult=schedule["lr_scale"])
    optimizer = build_infosd_optimizer(
        model,
        device=device,
        optimizer_name=task.get("optimizer", "muon"),
        d_model=model.config.d_model,
        lr_mult=schedule["lr_scale"],
        weight_decay=task.get("weight_decay", 0.01),
    )
    network = model
    if task.get("compile", False) and device.type == "cuda" and counts["P_total"] >= MIN_COMPILE_PARAMETERS:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        network = torch.compile(model, dynamic=True)
    if world > 1:
        network = DistributedDataParallel(
            network, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False
        )
    torch.manual_seed(seed + rank)
    screen = not random_pool and task["objective"] == "mlm_15"
    export = task.get("save_final_checkpoint") or task.get("eval_benchmarks")
    retain_snapshots = screen or (not random_pool and export)
    resuming = checkpoint.exists()
    if resuming:
        state = load_checkpoint(checkpoint, model, optimizer, checkpoint_config)
        if retain_snapshots:
            snapshots = state.setdefault("snapshots", {})
            if state["trajectory"] and not _winning_steps(state["trajectory"], **selection).issubset(snapshots):
                raise ValueError("Checkpoint missing retained snapshot for eligible winning step; restart run cleanly")
    else:
        state = dict(step=0, epoch=0, cursor=0, trajectory=[], snapshots={}, stopped=False, batch_world=world)
        if rank == 0:
            _prune_snapshots(checkpoint.with_suffix(".snapshots"), ())
    batch_world = state["batch_world"]
    # Plan and shuffle at the original cap on every device. Changing that cap also
    # changes the optimizer groups and the meaning of an in-epoch checkpoint cursor.
    plan_budget = _micro_batch_tokens(budget, batch_world, counts["d_model"])
    micro_budget = _micro_batch_tokens(budget, batch_world, counts["d_model"], device)
    if resuming:
        micro_budget = min(micro_budget, state.get("micro_budget", plan_budget))
    state["micro_budget"] = micro_budget
    packed = use_packed_batches(device, model.config.arch)
    # MoE balancing and auxiliary 3Di normalization depend on batch boundaries.
    can_merge = model.config.arch != "sparse_moe" and not model.config.use_aux_3di and not model.config.dropout
    merge_limit = micro_budget if can_merge and micro_budget > plan_budget else 0
    eval_budget = plan_budget * _batch_scale(device)
    evaluation = dict(batch_tokens=eval_budget, log_tau_bounds=log_tau_bounds)
    trajectory = state["trajectory"]
    if random_pool:
        plateau_args = dict(
            density=density,
            headroom_factor=task.get("headroom_factor", 10.0),
            H_0_emp=H_0_emp,
            warmup=_warmup_steps(total),
            plateau_rel_tol=task.get("plateau_rel_tol", 0.015),
        )
    interval = task.get("checkpoint_interval", 0)
    checkpoint_seconds = task.get("timed_checkpoint_sec", 900)
    if interval < 0 or checkpoint_seconds < 0:
        raise ValueError("Checkpoint intervals must be nonnegative")
    last_saved_step, last_saved_at = state["step"], time.monotonic()
    groups = None
    while True:
        step = state["step"]
        milestone = step in schedule["milestones"] and (not trajectory or trajectory[-1]["step"] != step)
        if milestone:
            if random_pool:
                point = _random_point(
                    model, bundle, batch_tokens=eval_budget, step=step, density=density, H_0_emp=H_0_emp
                )
            else:
                point = evaluate_milestone_three_tier(model, bundle, step=step, mask_passes=(0,), **evaluation)
            trajectory.append(point)
            if task.get("early_stop", False) and step < total:
                if random_pool:
                    plateau = _plateau(trajectory, **plateau_args)
                    state["stopped"] = step >= 0.25 * total and plateau["c_inf"] is not None
                else:
                    state["stopped"] = _regime_stop(trajectory, total, **selection)
            if retain_snapshots:
                _retain_candidates(model, trajectory, state["snapshots"], **selection)
        done = step == total or state["stopped"]
        due = interval and step - last_saved_step >= interval
        # Limit clock synchronization across ranks. Only rank zero decides when time is up.
        if (not due and checkpoint_seconds and step > last_saved_step
                and (world == 1 or step % 100 == 0 or done)):
            due = time.monotonic() - last_saved_at >= checkpoint_seconds
            if world > 1:
                decision = torch.tensor(due, device=device)
                dist.broadcast(decision, src=0)
                due = decision.item()
        # Even a short run needs a recovery point before publishing separate artifacts.
        if due or (done and export and not resuming and last_saved_step == 0):
            save_checkpoint(checkpoint, model, optimizer, checkpoint_config, **state)
            last_saved_step, last_saved_at = step, time.monotonic()
        if done:
            break
        if groups is None:
            groups = _updates(bundle.train, budget, batch_world, seed + state["epoch"],
                              max_micro_tokens=plan_budget)
        group = groups[state["cursor"]]
        local = group[rank::world]
        denominator = sum(plan.training_sites(task["objective"]) for plan in group)
        if schedule["lr_schedule"] == "cosine":
            multiplier = cosine_multiplier(step + 1, total)
        else:
            multiplier = wsd_multiplier(
                step + 1, total, constant_after_warmup=random_pool, cooldown_frac=schedule["cooldown_frac"]
            )
        set_optimizer_lr(optimizer, peak * multiplier, peak_lr=peak)
        optimizer.zero_grad(set_to_none=True)
        batches = _training_batches(bundle.train, local, task["objective"], packed=packed, merge_limit=merge_limit)
        for batch, last in batches:
            sync = network.no_sync() if world > 1 and not last else nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = network(batch.input_ids, targets=batch.targets, **batch.model_args())
                    loss = loss * (world * len(batch.loss_indices) / denominator)
                loss.backward()
        optimizer.step()
        state["step"] += 1
        state["cursor"] += 1
        if state["cursor"] == len(groups):
            state["epoch"] += 1
            state["cursor"] = 0
            groups = None
    screening_trajectory = []
    if screen:
        screening_trajectory, trajectory = trajectory, []
        winners = select_cross_fitted_trajectory_optimum(screening_trajectory, **selection)["selected_folds"]
        for step in sorted({row["step"] for row in winners}):
            model.load_state_dict(state["snapshots"][step])
            trajectory.append(evaluate_milestone_three_tier(model, bundle, step=step, **evaluation))
    metrics = (
        _plateau(trajectory, **plateau_args)
        if random_pool
        else select_cross_fitted_trajectory_optimum(trajectory, **selection)
    )
    if "benchmark" in task:
        depth, frequency = np.unique(bundle.cluster_counts, return_counts=True)
        cluster_counts = dict(zip(map(str, depth), map(int, frequency), strict=True))
    else:
        cluster_counts = bundle.cluster_counts.tolist()
    receipt = dict(
        config=task,
        selection_tier=effective_tier,
        dataset=task["dataset"],
        arch=task["arch"],
        rung=task["rung"],
        objective=task["objective"],
        D=d,
        seed=seed,
        seed_idx=task.get("seed_idx", 0),
        cluster_counts=cluster_counts,
        audit=bundle.audit,
        schedule=schedule,
        adamw_peak_lr=peak,
        muon_peak_lr=muon_peak,
        trajectory=trajectory,
        screening_trajectory=screening_trajectory,
        steps_completed=state["step"],
        early_stopped=state["stopped"],
        **counts,
        **metrics,
    )
    if model.base_prior is not None:
        receipt["base_prior_meta"] = model.base_prior.meta
    if metrics.get("calibration_status") == "refused_miscalibrated":
        receipt.update(winning_step=None, temperature=None)
    if export:
        winning_step, temperature = _winning_snapshot(metrics, trajectory, effective_tier, log_tau_bounds=log_tau_bounds)
        if winning_step is not None:
            if winning_step not in state["snapshots"]:
                raise ValueError("Winning snapshot unavailable in resumed checkpoint")
            model.load_state_dict(state["snapshots"][winning_step])
        status = "ok" if winning_step is not None else "refused_miscalibrated"
        receipt.update(calibration_status=status, winning_step=winning_step, temperature=temperature)
        frozen = dict(calibration_status=status, winning_step=winning_step, temperature=temperature,
                      train_sha256=sha256_file(task["train_path"]), train_unigram_logp=train_unigram_logp(bundle.train))
        benchmarks = task.get("eval_benchmarks")
        if benchmarks and winning_step is None:
            receipt["benchmark_eval"] = dict(status=status, winning_step=None, temperature=None)
        elif benchmarks:
            from .denovo_showdown import evaluate_showdown

            sidecar = task.get("benchmark_sidecar_path", output.with_suffix(".benchmarks.npz"))
            summary = evaluate_showdown(model, task, dict(sidecar_path=sidecar) | benchmarks, **frozen)
            if rank == 0:
                receipt["benchmark_eval"] = summary
        if rank == 0 and task.get("save_final_checkpoint"):
            final = dict(model=model.state_dict(), config=task, selection_tier=effective_tier, **frozen,
                         metrics={k: v for k, v in metrics.items() if k != "selected_folds"})
            _atomic_torch_save(final_checkpoint, final)
            receipt["final_checkpoint_path"] = str(final_checkpoint)
    if rank == 0:
        write_json_with_sha256(output, receipt)
        checkpoint.unlink(missing_ok=True)
        _prune_snapshots(checkpoint.with_suffix(".snapshots"), set())
    if world > 1:
        dist.barrier()
    return receipt
