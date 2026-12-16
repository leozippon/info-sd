"""Supply calibration runner: unsaturated V=20 random pool, WSD plateau detection, c_inf readout."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from ..core.optimizers import set_optimizer_lr
from .backbone import (
    H_0,
    LN2,
    VOCAB_AA,
    ProportionalConfig,
    ProportionalTransformer,
    canonicalize_objective,
    compute_width_scaled_lr,
    count_proportional_parameters,
    default_micro_batch_seqs,
    resolve_calibrated_lrs,
)
from .data import (
    ClosedLoopCorpus,
    _autocast_ctx,
    _mean_and_se,
    compute_closed_loop_loss,
    evaluate_holdout_sets_nll,
    gaussian_tolerance_h0_bits,
    gaussian_tolerance_nll_bits,
    prepare_closed_loop_batch,
    sanitize_json,
)
from .prequential import _ddp_sync_ctx, build_closed_loop_optimizer

VALID_TARGET_HEADS: tuple[str, ...] = (
    "aa20",
    "struct_3di_20",
    "vq_4096_trainable",
    "vq_4096_frozen",
    "cont_geom_eps",
)
VALID_LR_SCALING_MODES: tuple[str, ...] = ("smooth_width", "table")


def default_max_epochs_for_objective(objective: str) -> int:
    canon = canonicalize_objective(objective)
    if canon == "oa_uniform":
        return 40_000
    if canon == "mlm_15":
        return 25_000
    return 8_000


def default_peak_lr_for_d_model(d_model: int) -> float:
    adamw_lr, _ = compute_width_scaled_lr(d_model, "mlm_15")
    return float(adamw_lr)


@dataclass(frozen=True)
class SupplyCalibrationConfig:
    """Configuration for unsaturated random-pool supply calibration across homogeneous and heterogeneous heads."""

    n_layers: int = 8
    objective: str = "mlm_15"
    optimizer: str = "muon"
    precision: str = "bf16"
    weight_decay: float = 0.0
    peak_lr: float | None = None
    muon_lr: float | None = None
    lr_table_path: str | Path | None = None
    lr_scaling_mode: str = "smooth_width"  # 'smooth_width' or 'table'
    lr_mult: float = 1.0
    target_head: str = "aa20"  # 'aa20', 'struct_3di_20', 'vq_4096_trainable', 'vq_4096_frozen', 'cont_geom_eps'
    cont_dim: int = 1
    tolerance_eps: float = 0.15
    target_bits_per_param: float = 7.20
    seq_len: int = 256
    fixed_steps_per_epoch: int | None = 25
    steps_per_epoch: int = 25
    max_global_batch_seqs: int = 2048
    micro_batch_seqs: int | None = None
    warmup_epochs: int = 4
    min_epochs_before_plateau: int = 40
    min_c_for_plateau: float = 0.05
    max_epochs: int | None = None
    plateau_rel_tol: float = 0.015
    plateau_abs_tol_bpp: float = 0.02
    plateau_consecutive_checks: int = 2
    cooldown_fraction: float = 0.10
    use_compile: bool = False
    eval_max_seqs: int = 2048
    seed: int = 20261213
    checkpoint_path: str | Path | None = None
    checkpoint_every_epochs: int = 500


def _head_prior_entropy_bits(target_head: str, *, cont_dim: int = 1, tolerance_eps: float = 0.15) -> float:
    head = str(target_head).strip().lower()
    if head in ("aa20", "struct_3di_20"):
        return H_0
    if head in ("vq_4096_trainable", "vq_4096_frozen"):
        return math.log2(4096.0)
    if head == "cont_geom_eps":
        return gaussian_tolerance_h0_bits(1.0, float(tolerance_eps), dim=int(cont_dim))
    raise ValueError(f"Unsupported target_head={target_head!r}; expected one of {VALID_TARGET_HEADS}")


def generate_unsaturated_random_pool(
    p_total: int,
    *,
    target_bits_per_param: float = 7.20,
    seq_len: int = 256,
    min_sequences: int = 25,
    h0_bits_per_token: float = H_0,
    seed: int = 20261213,
) -> ClosedLoopCorpus:
    """Generate unsaturated uniform V=20 random sequence pool with D * H_{0,q} / P >= target_bits_per_param."""
    n_seqs = max(
        int(min_sequences),
        int(math.ceil(float(target_bits_per_param) * float(p_total) / (float(seq_len) * max(1e-6, float(h0_bits_per_token))))),
    )
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    seqs = rng.integers(0, VOCAB_AA, size=(n_seqs, int(seq_len)), dtype=np.uint8)
    lens = np.full(n_seqs, int(seq_len), dtype=np.int32)
    offsets = np.arange(0, (n_seqs + 1) * int(seq_len), int(seq_len), dtype=np.int64)
    cids = np.asarray([f"rand_{i}" for i in range(n_seqs)], dtype=str)
    return ClosedLoopCorpus(
        tokens_flat=seqs.reshape(-1),
        offsets=offsets,
        lengths=lens,
        cluster_ids=cids,
        fold_ids=cids,
        seq_ids=cids,
    )


ALIGNMENT_MATCHED_STEPS: int = 37_500  # 150 epochs * 250 steps/epoch in alignment dynamics


def extract_budget_matched_c(
    doc_or_trajectory: Any,
    *,
    steps_per_epoch: int = 25,
    converged_plateau: bool = False,
    target_steps: int = ALIGNMENT_MATCHED_STEPS,
    target_epoch: float = 150.0,
) -> dict[str, float | None]:
    """Extract step-matched c_eff_150ep (37,500 steps) and epoch-matched c_at_epoch_150 from a supply receipt or trajectory."""
    if isinstance(doc_or_trajectory, dict):
        traj = list(doc_or_trajectory.get("trajectory") or [])
        steps_per_ep = max(1, int(doc_or_trajectory.get("steps_per_epoch", steps_per_epoch)))
        conv = bool(doc_or_trajectory.get("converged_plateau", converged_plateau))
        c_eff_saved = doc_or_trajectory.get("c_eff_150ep")
        c_ep150_saved = doc_or_trajectory.get("c_at_epoch_150")
    else:
        traj = list(doc_or_trajectory or [])
        steps_per_ep = max(1, int(steps_per_epoch))
        conv = bool(converged_plateau)
        c_eff_saved = None
        c_ep150_saved = None

    c_eff: float | None = float(c_eff_saved) if c_eff_saved is not None else None
    c_ep150: float | None = float(c_ep150_saved) if c_ep150_saved is not None else None
    if traj and (c_eff is None or c_ep150 is None):
        pts = sorted(
            (
                float(r["epoch"]),
                float(r.get("global_step", int(r["epoch"]) * steps_per_ep)),
                float(r["c"]),
            )
            for r in traj
            if "epoch" in r and "c" in r
        )
        if pts:
            eps = np.asarray([p[0] for p in pts], dtype=np.float64)
            stps = np.asarray([p[1] for p in pts], dtype=np.float64)
            cs = np.asarray([p[2] for p in pts], dtype=np.float64)
            if c_eff is None:
                if float(target_steps) <= float(stps[-1]):
                    c_eff = float(np.interp(float(target_steps), stps, cs))
                elif conv:
                    c_eff = float(cs[-1])
            if c_ep150 is None:
                if float(target_epoch) <= float(eps[-1]):
                    c_ep150 = float(np.interp(float(target_epoch), eps, cs))
                elif conv:
                    c_ep150 = float(cs[-1])
    return {"c_eff_150ep": c_eff, "c_at_epoch_150": c_ep150}


def _build_eval_milestones(max_epochs: int, steps_per_epoch: int = 25) -> set[int]:
    milestones: set[int] = set()
    e = 1
    while e <= max_epochs:
        milestones.add(e)
        e *= 2
    ep_matched = max(1, int(round(float(ALIGNMENT_MATCHED_STEPS) / float(max(1, steps_per_epoch)))))
    for extra in (ep_matched, 150, 300, 600, 1200, 1500, 2500, 3000, 6000, 12_000, 20_000, 24_000, 30_000, 40_000):
        if extra <= max_epochs:
            milestones.add(extra)
    milestones.add(max_epochs)
    return milestones


def _resolve_supply_lrs(cfg: SupplyCalibrationConfig, canon: str) -> tuple[float, float]:
    mode = str(cfg.lr_scaling_mode).strip().lower()
    if mode not in VALID_LR_SCALING_MODES:
        raise ValueError(f"Unsupported lr_scaling_mode={cfg.lr_scaling_mode!r}; expected one of {VALID_LR_SCALING_MODES}")
    if mode == "smooth_width":
        adamw_lr, muon_lr = compute_width_scaled_lr(32 * int(cfg.n_layers), canon, lr_mult=float(cfg.lr_mult))
        if cfg.peak_lr is not None:
            adamw_lr = float(cfg.peak_lr)
        if cfg.muon_lr is not None:
            muon_lr = float(cfg.muon_lr)
        return float(adamw_lr), float(muon_lr)
    return resolve_calibrated_lrs(
        cfg.n_layers,
        canon,
        lr_table_path=cfg.lr_table_path,
        peak_lr_override=cfg.peak_lr,
        muon_lr_override=cfg.muon_lr,
        lr_mult=cfg.lr_mult,
    )


def _lookup_c_at_half_epoch(trajectory: list[dict[str, Any]], epoch: int) -> float | None:
    """Return recorded c(E/2) (interpolated across trajectory epochs) for strict log-doubling plateau check."""
    if not trajectory or epoch < 2:
        return None
    half_ep = 0.5 * float(epoch)
    pts = [(float(r["epoch"]), float(r["c"])) for r in trajectory if "epoch" in r and "c" in r]
    if not pts or pts[0][0] > half_ep:
        return None
    eps = np.asarray([p[0] for p in pts], dtype=np.float64)
    cs = np.asarray([p[1] for p in pts], dtype=np.float64)
    return float(np.interp(half_ep, eps, cs))


def run_supply_calibration(
    cfg: SupplyCalibrationConfig,
    *,
    device: torch.device | str = "cuda:0",
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Train proportional backbone on unsaturated uniform random pool with WSD plateau cooldown."""
    dev = torch.device(device)
    canon = canonicalize_objective(cfg.objective)
    head = str(cfg.target_head).strip().lower()
    if head not in VALID_TARGET_HEADS:
        raise ValueError(f"Unsupported target_head={cfg.target_head!r}; expected one of {VALID_TARGET_HEADS}")
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1
    ac_ctx = _autocast_ctx(dev, cfg.precision)

    is_vq = head in ("vq_4096_trainable", "vq_4096_frozen")
    is_cont = head == "cont_geom_eps"
    out_vocab = 4096 if is_vq else VOCAB_AA
    cont_dim = int(cfg.cont_dim) if is_cont else 0
    if is_cont and cont_dim < 1:
        raise ValueError(f"cont_dim must be >= 1 for target_head='cont_geom_eps', got {cont_dim}")
    h0_head = _head_prior_entropy_bits(head, cont_dim=max(1, cont_dim), tolerance_eps=float(cfg.tolerance_eps))

    m_cfg = ProportionalConfig(
        n_layers=cfg.n_layers,
        objective=canon,
        use_se3=False,
        max_seq_len=cfg.seq_len,
        output_vocab_size=out_vocab,
        freeze_output_head=(head == "vq_4096_frozen"),
        continuous_out_dim=cont_dim,
    )
    eff_peak_lr, eff_muon_lr = _resolve_supply_lrs(cfg, canon)
    eff_max_epochs = int(cfg.max_epochs) if cfg.max_epochs is not None else default_max_epochs_for_objective(canon)

    torch.manual_seed(cfg.seed)
    base_model = ProportionalTransformer(m_cfg).to(device=dev)
    p_info = count_proportional_parameters(base_model)
    p_total = int(p_info["n_params_total"])
    p_core = int(p_info["n_params_core"])
    p_trainable = int(p_info["n_params_trainable"])

    min_pool_seqs = max(
        25,
        int(cfg.fixed_steps_per_epoch) if cfg.fixed_steps_per_epoch is not None else int(cfg.steps_per_epoch),
    )
    corpus = generate_unsaturated_random_pool(
        p_total,
        target_bits_per_param=cfg.target_bits_per_param,
        seq_len=cfg.seq_len,
        min_sequences=min_pool_seqs,
        h0_bits_per_token=h0_head,
        seed=cfg.seed + 71,
    )
    n_seqs = corpus.n_sequences
    d_tokens = corpus.total_tokens

    # Independent random high-cardinality VQ targets or continuous Gaussian targets when heterogeneous head is active
    rng_tgt = np.random.Generator(np.random.PCG64(int(cfg.seed) + 131))
    vq_targets_all: np.ndarray | None = (
        rng_tgt.integers(0, out_vocab, size=(n_seqs, int(cfg.seq_len)), dtype=np.int32) if is_vq else None
    )
    cont_targets_all: np.ndarray | None = (
        rng_tgt.standard_normal(size=(n_seqs, int(cfg.seq_len), cont_dim)).astype(np.float32) if is_cont else None
    )

    eval_n = min(n_seqs, int(cfg.eval_max_seqs))
    eval_idx = np.arange(eval_n, dtype=np.int64)
    if eval_n >= 3:
        eval_idx_parts = [np.asarray(part, dtype=np.int64) for part in np.array_split(eval_idx, 3)]
        eval_sets = [corpus.subset(part) for part in eval_idx_parts]
    else:
        eval_idx_parts = [eval_idx]
        eval_sets = [corpus.subset(eval_idx)]

    if cfg.use_compile and hasattr(torch, "compile"):
        base_model = torch.compile(base_model)  # type: ignore[assignment]
    if is_dist:
        model: nn.Module = DDP(
            base_model,
            device_ids=[dev.index] if dev.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=is_cont,
        )
    else:
        model = base_model

    opt = build_closed_loop_optimizer(
        model,
        optimizer_name=cfg.optimizer,
        peak_lr=eff_peak_lr,
        muon_lr=eff_muon_lr,
        weight_decay=cfg.weight_decay,
        device=dev,
    )

    mb_seqs = int(cfg.micro_batch_seqs) if cfg.micro_batch_seqs is not None else default_micro_batch_seqs(cfg.n_layers)
    if cfg.fixed_steps_per_epoch is not None:
        steps_per_ep = max(1, int(cfg.fixed_steps_per_epoch))
    else:
        steps_per_ep = max(
            1,
            int(cfg.steps_per_epoch),
            int(math.ceil(float(n_seqs) / float(max(16, int(cfg.max_global_batch_seqs))))),
        )
    warmup_steps = max(1, int(cfg.warmup_epochs) * steps_per_ep)
    gen = torch.Generator(device=dev)
    eval_milestones = _build_eval_milestones(eff_max_epochs, steps_per_ep)
    mandatory_cd_start = (
        max(1, int(round((1.0 - float(cfg.cooldown_fraction)) * float(eff_max_epochs))))
        if eff_max_epochs >= 20
        else None
    )
    if mandatory_cd_start is not None:
        eval_milestones.add(mandatory_cd_start)

    trajectory: list[dict[str, Any]] = []
    best_loss: float = float("inf")
    e_mem_0p02: int | None = None
    e_mem_0p05: int | None = None
    prev_check_c: float | None = None
    consecutive_low_gain = 0
    early_plateau_triggered = False
    cooldown_start_epoch: int | None = None
    cooldown_end_epoch: int | None = None
    global_step = 0
    epoch = 0

    def _unwrap_model(m: nn.Module) -> nn.Module:
        cur = m.module if hasattr(m, "module") else m
        if hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
        return cur

    ckpt_path = Path(cfg.checkpoint_path) if cfg.checkpoint_path is not None else None

    def _save_resume_checkpoint(ep: int) -> None:
        if ckpt_path is None or rank != 0:
            return
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        mc_cur = extract_budget_matched_c(trajectory, steps_per_epoch=steps_per_ep, converged_plateau=False)
        state = {
            "meta": {
                "n_layers": int(cfg.n_layers),
                "objective": canon,
                "target_head": head,
                "optimizer": str(cfg.optimizer),
                "seed": int(cfg.seed),
                "steps_per_epoch": int(steps_per_ep),
            },
            "epoch": int(ep),
            "global_step": int(global_step),
            "model": {k: v.detach().cpu() for k, v in _unwrap_model(model).state_dict().items()},
            "optimizer": opt.state_dict(),
            "best_loss": float(best_loss),
            "plateau_count": int(consecutive_low_gain),
            "early_plateau_triggered": bool(early_plateau_triggered),
            "prev_check_c": prev_check_c,
            "e_mem_0p02": e_mem_0p02,
            "e_mem_0p05": e_mem_0p05,
            "cooldown_start_epoch": cooldown_start_epoch,
            "cooldown_end_epoch": cooldown_end_epoch,
            "history": list(trajectory),
            "c_eff_150ep": mc_cur["c_eff_150ep"],
        }
        tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")
        torch.save(state, tmp_path)
        os.replace(tmp_path, ckpt_path)

    # Seamless Spot-preemption resume if checkpoint_path exists
    has_ckpt = ckpt_path is not None and ckpt_path.is_file()
    if is_dist:
        flag_box = [has_ckpt]
        dist.broadcast_object_list(flag_box, src=0)
        has_ckpt = bool(flag_box[0])
    if has_ckpt and ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta = ckpt.get("meta") or {}
        if meta and (
            meta.get("n_layers") != int(cfg.n_layers)
            or meta.get("objective") != canon
            or meta.get("target_head", "aa20") != head
            or meta.get("optimizer") != str(cfg.optimizer)
            or meta.get("seed") != int(cfg.seed)
        ):
            raise ValueError(
                f"Supply resume checkpoint {ckpt_path} metadata {meta} does not match config "
                f"(n_layers={cfg.n_layers}, objective={canon}, target_head={head}, optimizer={cfg.optimizer}, seed={cfg.seed})"
            )
        raw_m = _unwrap_model(model)
        raw_m.load_state_dict(ckpt["model"])
        if is_dist:
            for p in raw_m.parameters():
                dist.broadcast(p.data, src=0)
            for b in raw_m.buffers():
                dist.broadcast(b.data, src=0)
        opt.load_state_dict(ckpt["optimizer"])
        for st in opt.state.values():
            if isinstance(st, dict):
                for k_st, v_st in list(st.items()):
                    if isinstance(v_st, torch.Tensor):
                        st[k_st] = v_st.to(device=dev)
        epoch = int(ckpt["epoch"])
        global_step = int(ckpt.get("global_step", epoch * steps_per_ep))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        consecutive_low_gain = int(ckpt.get("plateau_count", 0))
        early_plateau_triggered = bool(ckpt.get("early_plateau_triggered", False))
        prev_check_c = ckpt.get("prev_check_c")
        e_mem_0p02 = ckpt.get("e_mem_0p02")
        e_mem_0p05 = ckpt.get("e_mem_0p05")
        cooldown_start_epoch = ckpt.get("cooldown_start_epoch")
        cooldown_end_epoch = ckpt.get("cooldown_end_epoch")
        trajectory = list(ckpt.get("history") or [])
        if rank == 0:
            print(
                f"[supply:{canon}:{head}:L{cfg.n_layers}] resumed from {ckpt_path} at epoch={epoch} "
                f"(global_step={global_step}, history={len(trajectory)}, plateau_count={consecutive_low_gain})",
                flush=True,
            )

    @torch.no_grad()
    def _eval_heterogeneous_sets() -> dict[str, Any]:
        raw_m = _unwrap_model(model)
        was_t = raw_m.training
        raw_m.eval()
        per_set_loss: list[float] = []
        per_set_mse: list[float] = []
        ev_bs = min(mb_seqs, 64)
        ev_gen = torch.Generator(device=dev)
        try:
            for s_idx, idx_part in enumerate(eval_idx_parts):
                num_sum = 0.0
                den_sum = 0.0
                my_part = idx_part[rank::world]
                for st_i in range(0, my_part.size, ev_bs):
                    sub_i = my_part[st_i : st_i + ev_bs]
                    toks, lens, _, _ = corpus.collate_batch(sub_i, device=dev, pad_to_multiple=1)
                    ev_gen.manual_seed(cfg.seed + 999 + 10007 * s_idx + st_i)
                    batch = prepare_closed_loop_batch(toks, lens, canon, generator=ev_gen)
                    if is_vq:
                        assert vq_targets_all is not None
                        tgt_v = torch.from_numpy(vq_targets_all[sub_i]).to(device=dev, dtype=torch.long)
                        with ac_ctx:
                            logits = raw_m(batch.input_ids, batch.attention_mask)
                        ce = F.cross_entropy(logits.float().transpose(1, 2), tgt_v, reduction="none") / LN2
                        num_sum += float(torch.where(batch.loss_mask, ce, torch.zeros_like(ce)).sum().item())
                        den_sum += float(batch.loss_mask.sum().item())
                    else:
                        assert cont_targets_all is not None
                        tgt_c = torch.from_numpy(cont_targets_all[sub_i]).to(device=dev, dtype=torch.float32)
                        with ac_ctx:
                            pred = raw_m.forward_continuous(batch.input_ids, batch.attention_mask)
                        sq = (pred.float() - tgt_c) ** 2
                        msk_e = batch.loss_mask.unsqueeze(-1).expand_as(sq)
                        num_sum += float(torch.where(msk_e, sq, torch.zeros_like(sq)).sum().item())
                        den_sum += float(msk_e.sum().item())
                if is_dist:
                    t_r = torch.tensor([num_sum, den_sum], dtype=torch.float64, device=dev)
                    dist.all_reduce(t_r, op=dist.ReduceOp.SUM)
                    num_sum, den_sum = float(t_r[0].item()), float(t_r[1].item())
                metric = num_sum / max(1.0, den_sum)
                if is_cont:
                    per_set_mse.append(metric)
                    per_set_loss.append(gaussian_tolerance_nll_bits(metric, float(cfg.tolerance_eps), dim=cont_dim))
                else:
                    per_set_loss.append(metric)
        finally:
            if was_t:
                raw_m.train()
        m_l, se_l = _mean_and_se(per_set_loss)
        out_ev: dict[str, Any] = {
            "loss_bits_per_res": m_l,
            "loss_bits_per_res_per_set": per_set_loss,
            "loss_bits_per_res_se_3set": se_l,
        }
        if is_cont:
            m_mse, _ = _mean_and_se(per_set_mse)
            out_ev["mse_T"] = m_mse
        return out_ev

    def _eval_and_record(ep: int, phase: str) -> float:
        nonlocal best_loss, e_mem_0p02, e_mem_0p05
        if is_vq or is_cont:
            ev = _eval_heterogeneous_sets()
        else:
            ev = evaluate_holdout_sets_nll(
                model,
                eval_sets,
                objective=canon,
                eval_mode="native",
                batch_size=min(mb_seqs, 64),
                precision=cfg.precision,
                n_draws=16,
                eval_seed=cfg.seed + 999,
            )
        l_t = float(ev["loss_bits_per_res"])
        if l_t < best_loss:
            best_loss = l_t
        l_t_per_set = list(ev["loss_bits_per_res_per_set"])
        c_val = float(d_tokens) * max(0.0, h0_head - l_t) / float(p_total)
        c_per_set = [float(d_tokens) * max(0.0, h0_head - lv) / float(p_total) for lv in l_t_per_set]
        _, c_se_3set = _mean_and_se(c_per_set)
        c_core = float(d_tokens) * max(0.0, h0_head - l_t) / float(p_core)
        c_train = float(d_tokens) * max(0.0, h0_head - l_t) / float(max(1, p_trainable))
        if e_mem_0p02 is None and c_val >= 0.02:
            e_mem_0p02 = ep
        if e_mem_0p05 is None and c_val >= 0.05:
            e_mem_0p05 = ep
        rec: dict[str, Any] = {
            "epoch": int(ep),
            "global_step": int(global_step),
            "phase": phase,
            "L_T": l_t,
            "L_T_per_set": l_t_per_set,
            "L_T_se_3set": float(ev["loss_bits_per_res_se_3set"]),
            "c": c_val,
            "c_per_set": c_per_set,
            "c_se_3set": c_se_3set,
            "c_core": c_core,
            "c_backbone": c_core,
            "c_trainable": c_train,
        }
        if is_cont and "mse_T" in ev:
            rec["mse_T"] = float(ev["mse_T"])
        trajectory.append(rec)
        if progress_callback is not None and rank == 0:
            progress_callback(rec)
        return c_val

    if not trajectory:
        _eval_and_record(0, "init")

    while epoch < (cooldown_end_epoch if cooldown_end_epoch is not None else eff_max_epochs):
        epoch += 1
        model.train()
        rng = np.random.Generator(np.random.PCG64([cfg.seed, epoch]))
        perm = rng.permutation(n_seqs)
        step_splits = np.array_split(perm, steps_per_ep)

        for s_i, step_idx in enumerate(step_splits):
            if step_idx.size == 0:
                continue
            global_step += 1
            if cooldown_start_epoch is not None and cooldown_end_epoch is not None:
                tot_cd_steps = max(1, (cooldown_end_epoch - cooldown_start_epoch) * steps_per_ep)
                cd_progress = min(
                    1.0,
                    float((epoch - cooldown_start_epoch - 1) * steps_per_ep + s_i + 1) / float(tot_cd_steps),
                )
                lr_scale = 0.5 * (1.0 + math.cos(math.pi * cd_progress))
            else:
                lr_scale = min(1.0, float(global_step) / float(warmup_steps))
            set_optimizer_lr(opt, eff_peak_lr * lr_scale, peak_lr=eff_peak_lr)
            for g in opt.param_groups:
                if g.get("use_muon", False):
                    g["lr"] = eff_muon_lr * lr_scale

            opt.zero_grad(set_to_none=True)
            total_step_seqs = float(step_idx.size)
            my_idx = step_idx[rank::world]
            if my_idx.size > 0:
                mb_chunks = [my_idx[k : k + mb_seqs] for k in range(0, my_idx.size, mb_seqs)]
                for c_i, mb_idx in enumerate(mb_chunks):
                    is_last = c_i == (len(mb_chunks) - 1)
                    toks, lens, _, _ = corpus.collate_batch(mb_idx, device=dev, pad_to_multiple=(1 if (is_vq or is_cont) else 8))
                    gen.manual_seed(cfg.seed + 3001 * global_step + 19 * rank + c_i)
                    batch = prepare_closed_loop_batch(toks, lens, canon, generator=gen)
                    w = float(world) * float(mb_idx.size) / max(1.0, total_step_seqs)
                    with _ddp_sync_ctx(model, is_last):
                        with ac_ctx:
                            if is_vq:
                                assert vq_targets_all is not None
                                tgt_v = torch.from_numpy(vq_targets_all[mb_idx]).to(device=dev, dtype=torch.long)
                                logits = model(batch.input_ids, batch.attention_mask)
                                ce = F.cross_entropy(logits.float().transpose(1, 2), tgt_v, reduction="none")
                                loss = (torch.where(batch.loss_mask, ce, torch.zeros_like(ce)).sum() / batch.loss_mask.float().sum().clamp(min=1.0)) * w
                            elif is_cont:
                                assert cont_targets_all is not None
                                tgt_c = torch.from_numpy(cont_targets_all[mb_idx]).to(device=dev, dtype=torch.float32)
                                pred = model(batch.input_ids, batch.attention_mask, return_continuous=True)
                                sq = (pred.float() - tgt_c) ** 2
                                msk_e = batch.loss_mask.unsqueeze(-1).expand_as(sq)
                                loss = (torch.where(msk_e, sq, torch.zeros_like(sq)).sum() / msk_e.float().sum().clamp(min=1.0)) * w
                            else:
                                logits = model(batch.input_ids, batch.attention_mask)
                                loss = compute_closed_loop_loss(logits, batch) * w
                        loss.backward()
            else:
                toks, lens, _, _ = corpus.collate_batch(step_idx[:1], device=dev, pad_to_multiple=(1 if (is_vq or is_cont) else 8))
                batch = prepare_closed_loop_batch(toks, lens, canon)
                with ac_ctx:
                    if is_cont:
                        pred = model(batch.input_ids, batch.attention_mask, return_continuous=True)
                        loss = (pred.float() ** 2).mean() * 0.0
                    else:
                        logits = model(batch.input_ids, batch.attention_mask)
                        loss = (logits.float() ** 2).mean() * 0.0
                loss.backward()

            raw = model.module if hasattr(model, "module") else model
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            opt.step()

        if cooldown_end_epoch is not None and epoch >= cooldown_end_epoch:
            _eval_and_record(epoch, "cooldown_final")
            break

        if cooldown_start_epoch is None and epoch in eval_milestones:
            c_cur = _eval_and_record(epoch, "constant_lr")
            min_plat_ep = max(
                int(cfg.min_epochs_before_plateau),
                2 * int(e_mem_0p05) if e_mem_0p05 is not None else int(cfg.min_epochs_before_plateau),
            )
            c_half = _lookup_c_at_half_epoch(trajectory[:-1], epoch)
            if (
                e_mem_0p05 is not None
                and epoch >= min_plat_ep
                and c_cur >= float(cfg.min_c_for_plateau)
                and c_half is not None
            ):
                doubling_abs_gain = c_cur - c_half
                doubling_rel_gain = doubling_abs_gain / max(c_cur, 1e-6)
                mono_ok = (
                    c_cur >= c_half - 0.5 * float(cfg.plateau_abs_tol_bpp)
                    and c_cur >= (float(prev_check_c) if prev_check_c is not None else 0.0) - 0.5 * float(cfg.plateau_abs_tol_bpp)
                )
                if (
                    mono_ok
                    and abs(doubling_rel_gain) <= float(cfg.plateau_rel_tol)
                    and abs(doubling_abs_gain) <= float(cfg.plateau_abs_tol_bpp)
                ):
                    consecutive_low_gain += 1
                else:
                    consecutive_low_gain = 0
                if consecutive_low_gain >= cfg.plateau_consecutive_checks:
                    early_plateau_triggered = True
                    cooldown_start_epoch = epoch
                    cooldown_epochs = max(5, int(round(cfg.cooldown_fraction * float(epoch))))
                    cooldown_end_epoch = epoch + cooldown_epochs
            if cooldown_start_epoch is None and mandatory_cd_start is not None and epoch >= mandatory_cd_start:
                cooldown_start_epoch = epoch
                cooldown_epochs = max(5, eff_max_epochs - epoch)
                cooldown_end_epoch = epoch + cooldown_epochs
            prev_check_c = c_cur
            _save_resume_checkpoint(epoch)
        elif (
            ckpt_path is not None
            and int(cfg.checkpoint_every_epochs) > 0
            and epoch % int(cfg.checkpoint_every_epochs) == 0
        ):
            _save_resume_checkpoint(epoch)

    if not trajectory or trajectory[-1]["epoch"] != epoch:
        _eval_and_record(epoch, "final")

    final_rec = trajectory[-1]
    final_c = float(final_rec["c"])
    late_loss_slope = 0.0
    late_c_rel_gain = 0.0
    c_half_final = _lookup_c_at_half_epoch(trajectory[:-1], int(final_rec["epoch"]))
    if len(trajectory) >= 3:
        prev_rec = trajectory[-2]
        dep = max(1, int(final_rec["epoch"]) - int(prev_rec["epoch"]))
        late_loss_slope = (float(final_rec["L_T"]) - float(prev_rec["L_T"])) / float(dep)
        ref_c = c_half_final if c_half_final is not None else float(prev_rec["c"])
        late_c_rel_gain = (final_c - ref_c) / max(abs(final_c), 1e-6)
    converged_plateau = bool(
        c_half_final is not None
        and final_c >= float(cfg.min_c_for_plateau)
        and final_c >= c_half_final - float(cfg.plateau_abs_tol_bpp)
        and abs(late_c_rel_gain) <= float(cfg.plateau_rel_tol)
    )
    capacity_status = "converged_plateau" if converged_plateau else "budget_limited"

    matched_c = extract_budget_matched_c(
        trajectory,
        steps_per_epoch=steps_per_ep,
        converged_plateau=converged_plateau,
    )

    return sanitize_json({
        "experiment": "supply_capacity_calibration",
        "objective": canon,
        "target_head": head,
        "cont_dim": cont_dim,
        "tolerance_eps": float(cfg.tolerance_eps) if is_cont else None,
        "optimizer": str(cfg.optimizer),
        "precision": str(cfg.precision),
        "weight_decay": float(cfg.weight_decay),
        "lr_scaling_mode": str(cfg.lr_scaling_mode),
        "peak_lr": eff_peak_lr,
        "muon_lr": eff_muon_lr,
        "lr_mult": float(cfg.lr_mult),
        "fixed_steps_per_epoch": cfg.fixed_steps_per_epoch,
        "steps_per_epoch": int(steps_per_ep),
        "alignment_matched_steps": ALIGNMENT_MATCHED_STEPS,
        "max_epochs_budget": int(eff_max_epochs),
        "target_bits_per_param": float(cfg.target_bits_per_param),
        "n_layers": int(cfg.n_layers),
        "P": p_total,
        "P_core": p_core,
        "P_backbone": p_core,
        "P_trainable": p_trainable,
        "D": int(d_tokens),
        "n_sequences": int(n_seqs),
        "seq_len": int(cfg.seq_len),
        "H_0": h0_head,
        "D_H0_over_P": float(d_tokens) * h0_head / float(p_total),
        "L_T": float(final_rec["L_T"]),
        "L_T_per_set": final_rec["L_T_per_set"],
        "L_T_se_3set": float(final_rec["L_T_se_3set"]),
        "c_inf": final_c,
        "c_inf_per_set": final_rec["c_per_set"],
        "c_inf_se_3set": float(final_rec["c_se_3set"]),
        "c_inf_core": float(final_rec["c_core"]),
        "c_inf_backbone": float(final_rec["c_backbone"]),
        "c_inf_trainable": float(final_rec["c_trainable"]),
        "c_eff_150ep": matched_c["c_eff_150ep"],
        "c_at_epoch_150": matched_c["c_at_epoch_150"],
        "E_mem": e_mem_0p05,
        "E_mem_0p02": e_mem_0p02,
        "E_mem_0p05": e_mem_0p05,
        "cooldown_start_epoch": cooldown_start_epoch,
        "final_epoch": int(final_rec["epoch"]),
        "late_loss_slope": late_loss_slope,
        "late_c_rel_gain": late_c_rel_gain,
        "early_plateau_triggered": early_plateau_triggered,
        "converged_plateau": converged_plateau,
        "capacity_status": capacity_status,
        "trajectory": trajectory,
    })
