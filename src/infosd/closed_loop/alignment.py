"""Supply-demand alignment and training dynamics runner."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..core.io import write_json_with_sha256
from ..core.optimizers import build_infosd_optimizer, set_optimizer_lr
from .backbone import (
    H_0,
    ProportionalConfig,
    ProportionalTransformer,
    canonicalize_objective,
    canonicalize_struct_mode,
    count_proportional_parameters,
    default_micro_batch_seqs,
    resolve_calibrated_lrs,
    width_law_lr_multiplier,
)
from .data import (
    ClosedLoopCorpus,
    _autocast_ctx,
    build_token_budgeted_batches,
    compute_closed_loop_loss,
    ddp_sync_context,
    evaluate_holdout_sets_nll,
    expected_loss_tokens_for_lengths,
    micro_batch_loss_weight,
    prepare_closed_loop_batch,
    sanitize_json,
)
from .probes import (
    build_kmer_train_index,
    evaluate_geometric_linear_probes,
    evaluate_low_temp_generation,
    evaluate_mutation_ranking_probes,
)
from .supply import SUPPLY_STATUS_SCHEMA

ALIGNMENT_GROUPS: dict[str, dict[str, Any]] = {
    "m64_ar": {"m_clusters": 64, "objective": "ar", "use_se3": False, "default_struct_mode": "none"},
    "m64_mlm15": {"m_clusters": 64, "objective": "mlm_15", "use_se3": False, "default_struct_mode": "none"},
    "m64_mdm": {"m_clusters": 64, "objective": "oa_uniform", "use_se3": False, "default_struct_mode": "none"},
    "m1024_ar": {"m_clusters": 1024, "objective": "ar", "use_se3": False, "default_struct_mode": "none"},
    "m1024_mlm15": {"m_clusters": 1024, "objective": "mlm_15", "use_se3": False, "default_struct_mode": "none"},
    "m64_se3_mlm15": {"m_clusters": 64, "objective": "mlm_15", "use_se3": True, "default_struct_mode": "se3_jitter"},
}

ALIGNMENT_CHECKPOINT_EPOCHS: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 150.0)
PREFIX_LADDER_CHECKPOINT_EPOCHS: tuple[float, ...] = (
    0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 100.0, 125.0, 150.0,
)
ALIGNMENT_PROBE_EPOCHS: tuple[int, ...] = (0, 1, 2, 5, 10, 20, 40, 80, 150)


def default_cooldown_start_epoch(total_epochs: int) -> float:
    """Default WSD cooldown start scaled proportionally to total_epochs (125.0 at 150 epochs)."""
    if int(total_epochs) == 150:
        return 125.0
    return round(float(total_epochs) * (125.0 / 150.0), 4)


def scale_alignment_checkpoint_epochs(total_epochs: int) -> tuple[float, ...]:
    """Scale dense early + plateau + post-cooldown checkpoint schedule cleanly for any total_epochs."""
    if int(total_epochs) == 150:
        return ALIGNMENT_CHECKPOINT_EPOCHS
    ratio = float(total_epochs) / 150.0
    scaled = {round(float(e) * ratio, 4) for e in ALIGNMENT_CHECKPOINT_EPOCHS}
    scaled.add(0.0)
    scaled.add(float(total_epochs))
    return tuple(sorted(scaled))


def scale_prefix_ladder_checkpoint_epochs(total_epochs: int) -> tuple[float, ...]:
    """Scale dense 16-point prefix-ladder checkpoint schedule proportionally to total_epochs."""
    if int(total_epochs) == 150:
        return PREFIX_LADDER_CHECKPOINT_EPOCHS
    ratio = float(total_epochs) / 150.0
    scaled = {round(float(e) * ratio, 4) for e in PREFIX_LADDER_CHECKPOINT_EPOCHS}
    scaled.add(0.0)
    scaled.add(float(total_epochs))
    return tuple(sorted(scaled))


def resolve_prefix_node_budget(
    actual_tokens: int,
    *,
    base_tokens_per_step: int = 65_536,
    base_epochs: int = 150,
    min_total_steps: int = 2400,
    base_lr_mult: float = 1.0,
) -> dict[str, Any]:
    """Auto-scale per-step batch, sqrt-batch LR factor, and epoch floor for a prefix node u_k.

    Preserves base_tokens_per_step, base_lr_mult, and base_epochs identically at full corpus D
    whenever u_K // 16 >= base_tokens_per_step and base_epochs * steps_per_epoch >= min_total_steps.
    """
    u_k = max(1, int(actual_tokens))
    base_tps = max(1, int(base_tokens_per_step))
    base_ep = max(1, int(base_epochs))
    min_steps = max(0, int(min_total_steps))
    eff_tps = min(base_tps, max(2048, int(u_k // 16)))
    if eff_tps < base_tps:
        lr_scale = max(0.35, math.sqrt(float(eff_tps) / float(base_tps)))
    else:
        lr_scale = 1.0
    eff_lr_mult = float(base_lr_mult) * float(lr_scale)
    est_steps_per_epoch = max(1.0, float(u_k) / float(eff_tps))
    eff_total_epochs = (
        max(base_ep, int(math.ceil(float(min_steps) / est_steps_per_epoch)))
        if min_steps > 0
        else base_ep
    )
    return {
        "target_tokens_per_step": int(eff_tps),
        "lr_mult": float(eff_lr_mult),
        "lr_scale_factor": float(lr_scale),
        "total_epochs": int(eff_total_epochs),
        "est_steps_per_epoch": float(est_steps_per_epoch),
        "est_total_steps": int(round(eff_total_epochs * est_steps_per_epoch)),
        "min_total_steps": int(min_steps),
    }


PRE_TAKEOFF_C_FLOOR: float = 1e-4


def compute_theoretical_p_star(
    *,
    k_reuse_bits: float,
    c_inf_bits_per_param: float,
    supply_status: Mapping[str, Any],
    p_model: float | None = None,
    c_eff_150ep_bits_per_param: float | None = None,
    c_at_epoch_150_bits_per_param: float | None = None,
) -> dict[str, Any]:
    """Compute pre-registered closed-form Eq. (2) P* = K_reuse / c and eta = cP / K_reuse.

    ``supply_status`` must be the stamp returned by
    :func:`~src.infosd.closed_loop.supply.require_comparable_supply_ladder` for the ladder the
    ``c`` came from. That function refuses an unconverged or low-headroom measurement, so P* and
    eta cannot be computed from a capacity that is only a budget-limited lower bound unless the
    explicit provisional opt-in was taken; when it was, the stamp is carried into the output so the
    downstream receipt records that it was sized against a provisional value.
    """
    if str(supply_status.get("schema", "")) != SUPPLY_STATUS_SCHEMA:
        raise ValueError(
            f"compute_theoretical_p_star requires a verified supply status stamped "
            f"{SUPPLY_STATUS_SCHEMA!r} (from require_comparable_supply_ladder); got "
            f"schema={supply_status.get('schema')!r}. P* and eta are sizing decisions and must not "
            f"be computed from an unverified c."
        )
    if float(c_inf_bits_per_param) <= 0.0:
        raise ValueError(f"c_inf must be positive, got {c_inf_bits_per_param}")
    k_dem = max(0.0, float(k_reuse_bits))
    p_star_inf = k_dem / float(c_inf_bits_per_param)

    c_150 = float(c_eff_150ep_bits_per_param) if c_eff_150ep_bits_per_param is not None else None
    c_ep150 = float(c_at_epoch_150_bits_per_param) if c_at_epoch_150_bits_per_param is not None else None
    if c_150 is None:
        c_150_status = "unavailable"
        p_star_150: float | None = None
    elif c_150 <= PRE_TAKEOFF_C_FLOOR:
        c_150_status = "pre_takeoff"
        p_star_150 = None
    else:
        c_150_status = "measured"
        p_star_150 = float(k_dem / c_150)

    out: dict[str, Any] = {
        "K_reuse": k_dem,
        "c_inf": float(c_inf_bits_per_param),
        "P_star": float(p_star_inf),
        "P_star_c_inf": float(p_star_inf),
        "c_eff_150ep": c_150,
        "c_at_epoch_150": c_ep150,
        "c_150_status": c_150_status,
        "P_star_c_150": p_star_150,
        "c_inf_status": str(supply_status["capacity_status"]),
        "c_inf_provisional": bool(supply_status["provisional"]),
        "supply_status": dict(supply_status),
    }
    if p_model is not None:
        p_f = float(p_model)
        eta_inf = (float(c_inf_bits_per_param) * p_f / k_dem) if k_dem > 0.0 else float("inf")
        out["P"] = p_f
        out["eta"] = eta_inf
        out["eta_c_inf"] = eta_inf
        if c_150 is None:
            out["eta_c_150"] = None
        else:
            out["eta_c_150"] = (c_150 * p_f / k_dem) if k_dem > 0.0 else float("inf")
    return out


def compute_alignment_lr(
    epoch_float: float,
    *,
    peak_lr: float,
    warmup_epochs: float = 0.1,
    cooldown_start_epoch: float = 125.0,
    total_epochs: float = 150.0,
) -> float:
    """WSD LR schedule: linear warmup to E=0.1, constant through E=125, cosine cooldown E=125..150."""
    e = float(epoch_float)
    if e < warmup_epochs and warmup_epochs > 0.0:
        return float(peak_lr) * max(0.0, e / warmup_epochs)
    if e <= cooldown_start_epoch:
        return float(peak_lr)
    span = max(1e-9, total_epochs - cooldown_start_epoch)
    prog = min(1.0, max(0.0, (e - cooldown_start_epoch) / span))
    return float(peak_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))


@dataclass(frozen=True)
class AlignmentRunConfig:
    """Locked supply-demand alignment run configuration."""

    group_name: str
    n_layers: int
    objective_override: str | None = None
    precision: str = "bf16"
    optimizer: str = "muon"
    peak_lr: float | None = None
    muon_lr: float | None = None
    lr_table_path: str | Path | None = None
    lr_mult: float = 1.0
    weight_decay: float = 0.0
    struct_mode_override: str | None = None
    se3_dropout_prob: float = 0.0
    se3_noise_std_angstrom: float = 0.15
    allow_synthetic_ca_quantization: bool = False
    target_tokens_per_step: int = 65_536
    micro_batch_seqs: int = 64
    eval_batch_size: int = 64
    total_epochs: int = 150
    warmup_epochs: float = 0.1
    cooldown_start_epoch: float | None = None
    train_eval_subsample: int = 1024
    probe_max_geom_domains: int = 256
    gen_n_samples: int = 64
    gen_temperature: float = 0.5
    seed: int = 20261213
    checkpoint_epochs: tuple[float, ...] | None = None
    probe_epochs: tuple[int, ...] = ALIGNMENT_PROBE_EPOCHS
    skip_probes: bool = False
    use_compile: bool = False
    early_stop_post_emem: bool = False
    early_stop_min_steps: int = 3000
    prefix_ladder_meta: dict[str, Any] | None = None


def _require_homolog_calibration(l_h_cal: float | None, delta_cal_h: float | None) -> None:
    if l_h_cal is None or delta_cal_h is None or not (
        math.isfinite(l_h_cal) and math.isfinite(delta_cal_h)
    ):
        raise ValueError("Alignment checkpoints require finite L_H_cal and delta_cal_H")


def _evaluate_three_tier_metrics(
    model: nn.Module,
    *,
    t_eval_corpus: ClosedLoopCorpus,
    h_sets: Sequence[ClosedLoopCorpus],
    f_sets: Sequence[ClosedLoopCorpus],
    objective: str,
    precision: str,
    batch_size: int,
    active_3d: bool,
    seed: int,
) -> dict[str, Any]:
    ev_t = evaluate_holdout_sets_nll(
        model,
        [t_eval_corpus],
        objective=objective,
        eval_mode="native",
        batch_size=batch_size,
        precision=precision,
        n_draws=16,
        eval_seed=seed + 11,
        active_3d=active_3d,
        eval_temperature_calibration=False,
    )
    ev_h = evaluate_holdout_sets_nll(
        model,
        h_sets,
        objective=objective,
        eval_mode="native",
        batch_size=batch_size,
        precision=precision,
        n_draws=16,
        eval_seed=seed + 22,
        active_3d=active_3d,
        eval_temperature_calibration=True,
    )
    ev_f = evaluate_holdout_sets_nll(
        model,
        f_sets,
        objective=objective,
        eval_mode="native",
        batch_size=batch_size,
        precision=precision,
        n_draws=16,
        eval_seed=seed + 33,
        active_3d=active_3d,
        eval_temperature_calibration=True,
    )
    l_t = float(ev_t["loss_bits_per_res"])
    l_h = float(ev_h["loss_bits_per_res"])
    _require_homolog_calibration(ev_h.get("L_cal"), ev_h.get("delta_cal"))
    l_h_cal = float(ev_h["L_cal"])
    delta_cal_h = float(ev_h["delta_cal"])
    tau_star_h = float(ev_h["tau_star"])
    l_f = float(ev_f["loss_bits_per_res"])
    l_f_cal = float(ev_f["L_cal"])
    delta_cal = float(ev_f["delta_cal"])
    tau_star = float(ev_f["tau_star"])

    return {
        "H_0": H_0,
        "L_T": l_t,
        "L_H": l_h,
        "L_H_per_set": list(ev_h["loss_bits_per_res_per_set"]),
        "L_H_se_3set": float(ev_h["loss_bits_per_res_se_3set"]),
        "L_H_cal": l_h_cal,
        "L_H_cal_per_set": list(ev_h["L_cal_per_set"]),
        "L_H_cal_se_3set": float(ev_h["L_cal_se_3set"]),
        "tau_star_H": tau_star_h,
        "delta_cal_H": delta_cal_h,
        "delta_cal_H_per_set": list(ev_h["delta_cal_per_set"]),
        "L_F": l_f,
        "L_F_per_set": list(ev_f["loss_bits_per_res_per_set"]),
        "L_F_se_3set": float(ev_f["loss_bits_per_res_se_3set"]),
        "L_F_cal": l_f_cal,
        "L_F_cal_per_set": list(ev_f["L_cal_per_set"]),
        "L_F_cal_se_3set": float(ev_f["L_cal_se_3set"]),
        "tau_star": tau_star,
        "delta_cal": delta_cal,
        "delta_cal_per_set": list(ev_f["delta_cal_per_set"]),
        "delta_cal_se_3set": float(ev_f["delta_cal_se_3set"]),
        "delta_h_global": H_0 - l_f,
        "delta_h_global_cal": H_0 - l_f_cal,
        "delta_h_cluster": l_f_cal - l_h_cal,
        "delta_h_cluster_cal": l_f_cal - l_h_cal,
        "delta_h_instance": max(0.0, l_h_cal - l_t),
        "delta_h_instance_cal": max(0.0, l_h_cal - l_t),
        "delta_h_reuse": H_0 - l_h_cal,
        "delta_h_reuse_cal": H_0 - l_h_cal,
    }


def run_alignment_experiment(
    cfg: AlignmentRunConfig,
    *,
    train_corpus: ClosedLoopCorpus,
    h_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus],
    f_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus],
    p_star_info: Mapping[str, Any] | None = None,
    megascale_payload: Mapping[str, Any] | None = None,
    proteingym_payload: Mapping[str, Any] | None = None,
    output_json: Path | None = None,
    resume_ckpt_path: Path | None = None,
    device: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Execute one supply-demand alignment run across checkpoints and synchronous probe checkpoints."""
    # P* and eta reach this run's receipt and every downstream figure, so a pre-registered P* that
    # was not produced through the verified-supply gate is refused before any compute is spent.
    if p_star_info and p_star_info.get("c_inf") is not None:
        status_doc = p_star_info.get("supply_status") or {}
        if str(status_doc.get("schema", "")) != SUPPLY_STATUS_SCHEMA:
            raise ValueError(
                f"Pre-registered P* for group {cfg.group_name!r} carries c_inf="
                f"{p_star_info.get('c_inf')} with no {SUPPLY_STATUS_SCHEMA!r} stamp; it predates the "
                f"supply convergence gate and must be regenerated with --compute-p-star-only before "
                f"it can size an alignment run."
            )
    if cfg.group_name in ALIGNMENT_GROUPS:
        g_spec = ALIGNMENT_GROUPS[cfg.group_name]
        objective = canonicalize_objective(cfg.objective_override or g_spec["objective"])
        m_clusters_val = int(g_spec["m_clusters"])
        default_sm = str(g_spec.get("default_struct_mode", "se3_jitter" if g_spec.get("use_se3") else "none"))
    else:
        if not cfg.group_name or not str(cfg.group_name).strip():
            raise ValueError("group_name must be non-empty")
        objective = canonicalize_objective(cfg.objective_override or "mlm_15")
        m_clusters_val = int(np.unique(train_corpus.cluster_ids).size)
        default_sm = "none"
    struct_mode = (
        canonicalize_struct_mode(cfg.struct_mode_override)
        if cfg.struct_mode_override is not None
        else default_sm
    )
    has_struct = struct_mode != "none"
    eff_cooldown_start = (
        float(cfg.cooldown_start_epoch)
        if cfg.cooldown_start_epoch is not None
        else default_cooldown_start_epoch(int(cfg.total_epochs))
    )
    eff_ckpt_epochs = (
        tuple(float(e) for e in cfg.checkpoint_epochs)
        if cfg.checkpoint_epochs is not None
        else scale_alignment_checkpoint_epochs(int(cfg.total_epochs))
    )

    h_sets = [h_corpus] if isinstance(h_corpus, ClosedLoopCorpus) else list(h_corpus)
    f_sets = [f_corpus] if isinstance(f_corpus, ClosedLoopCorpus) else list(f_corpus)
    if struct_mode == "discrete_3di":
        allow_q = bool(cfg.allow_synthetic_ca_quantization)
        train_corpus = train_corpus.ensure_struct_3di(allow_synthetic_ca_quantization=allow_q)
        h_sets = [c.ensure_struct_3di(allow_synthetic_ca_quantization=allow_q) for c in h_sets]
        f_sets = [c.ensure_struct_3di(allow_synthetic_ca_quantization=allow_q) for c in f_sets]

    dev = torch.device(device)
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1
    ac_ctx = _autocast_ctx(dev, cfg.precision)

    eff_adamw_lr, eff_muon_lr = resolve_calibrated_lrs(
        cfg.n_layers,
        objective,
        lr_table_path=cfg.lr_table_path,
        peak_lr_override=cfg.peak_lr,
        muon_lr_override=cfg.muon_lr,
        lr_mult=cfg.lr_mult,
    )
    # Which depth-to-LR rule actually applied, so a ladder assembled from these receipts can be
    # checked for comparability (check_ladder_lr_comparability) instead of assumed comparable.
    eff_lr_scaling_mode = (
        "table"
        if cfg.lr_table_path is not None
        else "smooth_width"
    )

    m_cfg = ProportionalConfig(
        n_layers=cfg.n_layers,
        objective=objective,
        struct_mode=struct_mode,
        use_se3=(struct_mode == "se3_jitter"),
        se3_dropout_prob=cfg.se3_dropout_prob,
        se3_noise_std_angstrom=cfg.se3_noise_std_angstrom,
    )
    torch.manual_seed(cfg.seed)
    base_model = ProportionalTransformer(m_cfg).to(device=dev)
    p_info = count_proportional_parameters(base_model)
    p_total = int(p_info["n_params_total"])
    p_core = int(p_info["n_params_core"])

    compiled_base: nn.Module = base_model
    if cfg.use_compile and hasattr(torch, "compile"):
        compiled_base = torch.compile(base_model)  # type: ignore[assignment]
    if is_dist:
        model: nn.Module = DDP(
            compiled_base,
            device_ids=[dev.index] if dev.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=bool(has_struct),
        )
    else:
        model = compiled_base

    opt = build_infosd_optimizer(
        model,
        optimizer_name=cfg.optimizer,
        peak_lr=eff_adamw_lr,
        muon_lr=eff_muon_lr,
        weight_decay=cfg.weight_decay,
        device=dev,
    )

    rng_sub = np.random.Generator(np.random.PCG64(cfg.seed + 42))
    n_t_sub = min(int(cfg.train_eval_subsample), train_corpus.n_sequences)
    t_sub_idx = np.sort(rng_sub.permutation(train_corpus.n_sequences)[:n_t_sub])
    t_eval_corpus = train_corpus.subset(t_sub_idx)
    train_kmer_idx = build_kmer_train_index(train_corpus, k=5) if (not cfg.skip_probes and rank == 0) else None
    eff_mb_seqs = max(1, min(int(cfg.micro_batch_seqs), default_micro_batch_seqs(cfg.n_layers)))
    eff_eval_bs = max(1, min(int(cfg.eval_batch_size), default_micro_batch_seqs(cfg.n_layers)))

    start_epoch = 0
    global_step = 0
    checkpoints: list[dict[str, Any]] = []
    done_epoch_keys: set[str] = set()

    if resume_ckpt_path is not None and resume_ckpt_path.is_file():
        ckpt = torch.load(resume_ckpt_path, map_location=dev, weights_only=False)
        base_model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt["epoch"])
        global_step = int(ckpt["global_step"])
        checkpoints = list(ckpt["checkpoints"])
        for checkpoint in checkpoints:
            _require_homolog_calibration(checkpoint.get("L_H_cal"), checkpoint.get("delta_cal_H"))
        done_epoch_keys = {f"{float(c['epoch']):.4f}" for c in checkpoints}

    def _run_checkpoint_eval(ep_val: float) -> None:
        ep_key = f"{float(ep_val):.4f}"
        if ep_key in done_epoch_keys:
            return
        primary = _evaluate_three_tier_metrics(
            model,
            t_eval_corpus=t_eval_corpus,
            h_sets=h_sets,
            f_sets=f_sets,
            objective=objective,
            precision=cfg.precision,
            batch_size=eff_eval_bs,
            active_3d=has_struct,
            seed=cfg.seed,
        )
        rec: dict[str, Any] = {
            "epoch": float(ep_val),
            "global_step": int(global_step),
            "c_instance": float(train_corpus.total_tokens) * float(primary["delta_h_instance"]) / float(p_total),
            **primary,
        }
        if has_struct:
            rec["no_3d"] = _evaluate_three_tier_metrics(
                model,
                t_eval_corpus=t_eval_corpus,
                h_sets=h_sets,
                f_sets=f_sets,
                objective=objective,
                precision=cfg.precision,
                batch_size=eff_eval_bs,
                active_3d=False,
                seed=cfg.seed,
            )

        is_probe_epoch = any(abs(float(ep_val) - float(pe)) < 1e-6 for pe in cfg.probe_epochs)
        if is_probe_epoch and not cfg.skip_probes:
            is_final = abs(float(ep_val) - float(cfg.total_epochs)) < 1e-6
            mut_res = evaluate_mutation_ranking_probes(
                base_model,
                objective=objective,
                megascale_payload=megascale_payload,
                proteingym_payload=proteingym_payload,
                max_megascale_domains=None if is_final else 40,
                max_proteingym_assays=None if is_final else 24,
                max_variants_per_domain=512 if is_final else 256,
                milestone_only=True,
                batch_size=eff_eval_bs,
                precision=cfg.precision,
            )
            if rank == 0:
                geom_res = evaluate_geometric_linear_probes(
                    base_model,
                    f_sets[0],
                    objective=objective,
                    max_domains=cfg.probe_max_geom_domains,
                    active_3d=has_struct,
                    precision=cfg.precision,
                    seed=cfg.seed + 55,
                )
                assert train_kmer_idx is not None
                gen_res = evaluate_low_temp_generation(
                    base_model,
                    objective=objective,
                    train_index=train_kmer_idx,
                    n_samples=cfg.gen_n_samples,
                    temperature=cfg.gen_temperature,
                    precision=cfg.precision,
                    seed=cfg.seed + 100 + int(round(ep_val)),
                )
                rec["probes"] = {
                    "mutation_ranking": mut_res,
                    "geometric_linear_probes": geom_res,
                    "generation": gen_res,
                }
        if is_dist:
            dist.barrier()
        checkpoints.append(rec)
        done_epoch_keys.add(ep_key)

    def _save_resume(ep_done: int) -> None:
        if resume_ckpt_path is None or rank != 0:
            return
        resume_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = resume_ckpt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch": ep_done,
                "global_step": global_step,
                "model_state": base_model.state_dict(),
                "optimizer_state": opt.state_dict(),
                "checkpoints": checkpoints,
            },
            tmp,
        )
        tmp.replace(resume_ckpt_path)

    if start_epoch == 0 and any(abs(float(ce) - 0.0) < 1e-6 for ce in eff_ckpt_epochs):
        _run_checkpoint_eval(0.0)

    gen = torch.Generator(device=dev)
    # Build fractional-epoch targets inside every epoch (handles scaled schedules such as 0.4, 1.3333, 2.6667, etc.)
    frac_targets_by_epoch: dict[int, list[float]] = {}
    int_ckpt_epochs: set[int] = set()
    for ce in eff_ckpt_epochs:
        ce_f = float(ce)
        if ce_f <= 0.0:
            continue
        if abs(ce_f - round(ce_f)) < 1e-4:
            int_ckpt_epochs.add(int(round(ce_f)))
        else:
            ep_idx = int(math.floor(ce_f)) + 1
            if 1 <= ep_idx <= int(cfg.total_epochs):
                frac_targets_by_epoch.setdefault(ep_idx, []).append(ce_f)

    best_l_h_cal = min(
        (float(c["L_H_cal"]) for c in checkpoints if c.get("L_H_cal") is not None),
        default=float("inf"),
    )
    early_stopped_post_emem = False

    def _should_early_stop_post_emem(ep_val: float) -> bool:
        nonlocal best_l_h_cal
        if not checkpoints:
            return False
        cur = checkpoints[-1]
        cur_lh = float(cur["L_H_cal"])
        cur_dcal_h = float(cur["delta_cal_H"])
        prev_best = best_l_h_cal
        if cur_lh < best_l_h_cal:
            best_l_h_cal = cur_lh
        if not cfg.early_stop_post_emem:
            return False
        if (
            float(ep_val) >= 0.20 * float(cfg.total_epochs)
            and int(global_step) >= int(cfg.early_stop_min_steps)
            and len(checkpoints) >= 3
            and math.isfinite(prev_best)
            and cur_lh >= (prev_best + 0.025)
            and cur_dcal_h >= 0.12
        ):
            return True
        return False

    for epoch in range(start_epoch + 1, int(cfg.total_epochs) + 1):
        batches = build_token_budgeted_batches(
            train_corpus.lengths,
            target_tokens=cfg.target_tokens_per_step,
            seed=cfg.seed + 7000,
            epoch=epoch,
        )
        n_steps_ep = max(1, len(batches))
        sub_step_map: dict[int, float] = {}
        for e_sub in sorted(frac_targets_by_epoch.get(epoch, [])):
            frac_in_ep = e_sub - float(epoch - 1)
            s_target = max(1, min(n_steps_ep - 1, int(round(frac_in_ep * float(n_steps_ep)))))
            sub_step_map[s_target] = e_sub

        model.train()
        for s_idx, step_indices in enumerate(batches, start=1):
            global_step += 1
            ep_progress = float(epoch - 1) + float(s_idx) / float(n_steps_ep)
            lr_scale = compute_alignment_lr(
                ep_progress,
                peak_lr=1.0,
                warmup_epochs=cfg.warmup_epochs,
                cooldown_start_epoch=eff_cooldown_start,
                total_epochs=float(cfg.total_epochs),
            )
            set_optimizer_lr(opt, eff_adamw_lr * lr_scale, peak_lr=eff_adamw_lr)
            for g in opt.param_groups:
                if g.get("use_muon", False):
                    g["lr"] = eff_muon_lr * lr_scale

            opt.zero_grad(set_to_none=True)
            total_step_denom = expected_loss_tokens_for_lengths(train_corpus.lengths[step_indices], objective)
            my_idx = step_indices[rank::world]
            if my_idx.size > 0:
                mb_chunks = [my_idx[k : k + eff_mb_seqs] for k in range(0, my_idx.size, eff_mb_seqs)]
                for c_i, c_idx in enumerate(mb_chunks):
                    is_last = c_i == (len(mb_chunks) - 1)
                    toks, lens, ca, cm, s3di = train_corpus.collate_batch_with_3di(c_idx, device=dev)
                    gen.manual_seed(cfg.seed + 10_007 * global_step + 29 * rank + c_i)
                    batch = prepare_closed_loop_batch(
                        toks, lens, objective, ca_coords=ca, coord_mask=cm, struct_3di=s3di, generator=gen
                    )
                    w = micro_batch_loss_weight(batch, total_step_denom, world, lengths_np=train_corpus.lengths[c_idx])
                    with ddp_sync_context(model, is_last):
                        with ac_ctx:
                            logits = model(
                                batch.input_ids,
                                batch.attention_mask,
                                ca_coords=batch.ca_coords,
                                coord_mask=batch.coord_mask,
                                struct_3di=batch.struct_3di,
                            )
                            loss = compute_closed_loop_loss(logits, batch) * w
                        loss.backward()
            else:
                toks, lens, ca, cm, s3di = train_corpus.collate_batch_with_3di(step_indices[:1], device=dev)
                batch = prepare_closed_loop_batch(toks, lens, objective, ca_coords=ca, coord_mask=cm, struct_3di=s3di)
                with ac_ctx:
                    logits = model(
                        batch.input_ids,
                        batch.attention_mask,
                        ca_coords=batch.ca_coords,
                        coord_mask=batch.coord_mask,
                        struct_3di=batch.struct_3di,
                    )
                    loss = compute_closed_loop_loss(logits, batch) * 0.0
                loss.backward()

            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
            opt.step()

            if s_idx in sub_step_map:
                ep_sub = sub_step_map[s_idx]
                _run_checkpoint_eval(ep_sub)
                if _should_early_stop_post_emem(ep_sub):
                    early_stopped_post_emem = True
                    break
                model.train()

        if early_stopped_post_emem:
            break

        if epoch in int_ckpt_epochs or epoch == int(cfg.total_epochs):
            _run_checkpoint_eval(float(epoch))
            _save_resume(epoch)
            if _should_early_stop_post_emem(float(epoch)):
                early_stopped_post_emem = True
                break

    # Late-stage convergence plateau check
    late_loss_slope = 0.0
    late_h_slope = 0.0
    if len(checkpoints) >= 2:
        c_prev, c_last = checkpoints[-2], checkpoints[-1]
        dep = max(1e-6, float(c_last["epoch"]) - float(c_prev["epoch"]))
        late_loss_slope = (float(c_last["L_T"]) - float(c_prev["L_T"])) / dep
        late_h_slope = (float(c_last["L_H"]) - float(c_prev["L_H"])) / dep
    converged_plateau = bool(len(checkpoints) >= 2 and abs(late_loss_slope) < 2e-3)

    p_star_val = (
        float(p_star_info.get("P_star_c_inf", p_star_info.get("P_star")))
        if p_star_info and (p_star_info.get("P_star_c_inf") is not None or p_star_info.get("P_star") is not None)
        else None
    )
    c_inf_val = float(p_star_info["c_inf"]) if p_star_info and p_star_info.get("c_inf") is not None else None
    c_150_val = float(p_star_info["c_eff_150ep"]) if p_star_info and p_star_info.get("c_eff_150ep") is not None else None
    c_ep150_val = float(p_star_info["c_at_epoch_150"]) if p_star_info and p_star_info.get("c_at_epoch_150") is not None else None
    c_150_status = str(p_star_info.get("c_150_status", "unavailable")) if p_star_info else "unavailable"
    p_star_150_val = float(p_star_info["P_star_c_150"]) if p_star_info and p_star_info.get("P_star_c_150") is not None else None
    k_reuse_val = float(p_star_info["K_reuse"]) if p_star_info and p_star_info.get("K_reuse") is not None else None
    eta_val = (
        (float(p_total) / float(p_star_val))
        if (p_star_val is not None and p_star_val > 0.0)
        else None
    )
    if c_150_val is not None and k_reuse_val is not None:
        eta_150_val: float | None = (c_150_val * float(p_total) / k_reuse_val) if k_reuse_val > 0.0 else float("inf")
    elif p_star_150_val is not None and p_star_150_val > 0.0:
        eta_150_val = float(p_total) / float(p_star_150_val)
    else:
        eta_150_val = None

    receipt: dict[str, Any] = sanitize_json({
        "experiment": "supply_demand_alignment_dynamics",
        "group_name": cfg.group_name,
        "objective": objective,
        "use_se3": has_struct,
        "struct_mode": struct_mode,
        "se3_dropout_prob": float(cfg.se3_dropout_prob),
        "weight_decay": float(cfg.weight_decay),
        "peak_lr": eff_adamw_lr,
        "muon_lr": eff_muon_lr,
        "lr_mult": float(cfg.lr_mult),
        "lr_scaling_mode": eff_lr_scaling_mode,
        "lr_mult_vs_width_law": width_law_lr_multiplier(eff_adamw_lr, int(cfg.n_layers), objective),
        "m_clusters": m_clusters_val,
        "n_layers": int(cfg.n_layers),
        "d_model": int(m_cfg.d_model),
        "n_heads": int(m_cfg.n_heads),
        "d_ff": int(m_cfg.d_ff),
        "P": p_total,
        "P_core": p_core,
        "D": int(train_corpus.total_tokens),
        "n_train_sequences": int(train_corpus.n_sequences),
        "n_holdout_sets_H": len(h_sets),
        "n_holdout_sets_F": len(f_sets),
        "K_reuse": k_reuse_val,
        "c_inf": c_inf_val,
        "c_inf_status": (p_star_info.get("c_inf_status") if c_inf_val is not None else None),
        "c_inf_provisional": (
            bool(p_star_info.get("c_inf_provisional")) if (c_inf_val is not None and p_star_info) else None
        ),
        "supply_status": (
            dict(p_star_info["supply_status"]) if (c_inf_val is not None and p_star_info) else None
        ),
        "P_star": p_star_val,
        "P_star_c_inf": p_star_val,
        "eta": eta_val,
        "eta_c_inf": eta_val,
        "c_eff_150ep": c_150_val,
        "c_at_epoch_150": c_ep150_val,
        "c_150_status": c_150_status,
        "P_star_c_150": p_star_150_val,
        "eta_c_150": eta_150_val,
        "total_epochs": int(cfg.total_epochs),
        "target_tokens_per_step": int(cfg.target_tokens_per_step),
        "cooldown_start_epoch": eff_cooldown_start,
        "checkpoint_epochs": list(eff_ckpt_epochs),
        "use_compile": bool(cfg.use_compile),
        "early_stopped_post_emem": bool(early_stopped_post_emem),
        "best_L_H_cal": float(best_l_h_cal) if math.isfinite(best_l_h_cal) else None,
        "late_loss_slope": late_loss_slope,
        "late_holdout_loss_slope": late_h_slope,
        "converged_plateau": converged_plateau,
        "checkpoints": checkpoints,
    })
    if cfg.prefix_ladder_meta is not None:
        receipt["prefix_ladder"] = sanitize_json(dict(cfg.prefix_ladder_meta))

    if rank == 0:
        if output_json is not None:
            write_json_with_sha256(output_json, receipt)
        if resume_ckpt_path is not None and resume_ckpt_path.exists():
            resume_ckpt_path.unlink()
    if is_dist:
        dist.barrier()
    return receipt
