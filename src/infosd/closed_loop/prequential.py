"""Prequential MDL demand estimators (Table 5.3): block_step_ladder, disjoint_mask_7pass, single_pass_online."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..core.optimizers import MuonWithAdamW, set_optimizer_lr
from .backbone import (
    H_0,
    LN2,
    ProportionalConfig,
    ProportionalTransformer,
    canonicalize_objective,
    canonicalize_struct_mode,
    default_micro_batch_seqs,
    resolve_calibrated_lrs,
)
from .data import (
    ClosedLoopCorpus,
    DISJOINT_PASSES,
    _autocast_ctx,
    _mean_and_se,
    _sample_uniform_subset_mask,
    build_deranged_3d_indices,
    build_token_budgeted_batches,
    compute_closed_loop_loss,
    compute_disjoint_mask_groups,
    compute_empirical_unigram_entropy_bits,
    discretize_continuous_target_2eps,
    evaluate_holdout_sets_nll,
    expected_loss_tokens_for_lengths,
    extract_corpus_subordinate_targets,
    gaussian_tolerance_h0_bits,
    gaussian_tolerance_nll_bits,
    micro_batch_loss_weight,
    prepare_closed_loop_batch,
)
from .backbone import PAD_TOKEN_ID, SPECIAL_TOKEN_ID, VOCAB_AA

DELTA_CAL_GUARDRAIL: float = 0.05


def build_closed_loop_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "muon",
    peak_lr: float = 1e-3,
    muon_lr: float = 0.02,
    weight_decay: float = 0.0,
    device: torch.device,
) -> torch.optim.Optimizer:
    """Build Muon (2D hidden matrices) + AdamW (embeddings, norms, head, SE3 gate/attn)."""
    raw_model = model.module if hasattr(model, "module") else model
    opt_key = str(optimizer_name).strip().lower()
    if opt_key == "adamw":
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for p in raw_model.parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": float(weight_decay), "peak_lr": float(peak_lr)},
                {"params": no_decay, "weight_decay": 0.0, "peak_lr": float(peak_lr)},
            ],
            lr=float(peak_lr),
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=(device.type == "cuda"),
        )

    muon_params: list[nn.Parameter] = []
    adamw_decay: list[nn.Parameter] = []
    adamw_no_decay: list[nn.Parameter] = []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        is_excluded = (
            p.ndim != 2
            or "tok_emb" in lname
            or "lm_head" in lname
            or "se3_" in lname
            or "nbr_attn" in lname
            or "struct_3di" in lname
            or "cond_seq" in lname
            or "joint_3di" in lname
            or "cont_head" in lname
            or min(p.shape) < 4
        )
        if not is_excluded:
            muon_params.append(p)
        elif p.ndim >= 2:
            adamw_decay.append(p)
        else:
            adamw_no_decay.append(p)

    groups: list[dict[str, Any]] = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "use_muon": True,
                "lr": float(muon_lr),
                "peak_lr": float(muon_lr),
                "momentum": 0.95,
                "nesterov": True,
                "ns_steps": 5,
                "weight_decay": float(weight_decay),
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
    return MuonWithAdamW(
        groups,
        lr=float(peak_lr),
        muon_lr=float(muon_lr),
        weight_decay=float(weight_decay),
    )


@dataclass(frozen=True)
class PrequentialConfig:
    """Configuration for prequential MDL demand estimators."""

    n_layers: int = 13
    objective: str = "mlm_15"
    mode_3d: str = "seq_only"  # 'seq_only', 'discrete_3di', 'deranged_3di', 'se3_jitter', 'deranged_se3'
    target_mode: str = "seq"  # 'seq', 'struct_3di', 'joint_seq_3di', 'burial', 'ca_dist_profile'
    condition_mode: str | None = None  # 'none', 'seq', 'discrete_3di', 'se3_jitter', 'deranged_3di', 'deranged_se3'
    deranged_mode: str = "static_epoch"  # 'static_epoch', 'dynamic_step'
    tolerance_eps: tuple[float, ...] = (0.15,)
    se3_dropout_prob: float = 0.0
    se3_noise_std_angstrom: float = 0.15
    allow_synthetic_ca_quantization: bool = False
    precision: str = "bf16"
    optimizer: str = "muon"
    peak_lr: float | None = None
    muon_lr: float | None = None
    lr_table_path: str | Path | None = None
    lr_mult: float = 1.0
    weight_decay: float = 0.0
    batch_tokens: int | None = None
    micro_batch_seqs: int = 64
    eval_batch_size: int = 64
    delta_cal_limit: float = DELTA_CAL_GUARDRAIL
    delta_cal_hard_cap: float = DELTA_CAL_GUARDRAIL
    cal_overfit_tol: float = 0.015
    reserved_fraction: float = 0.10
    max_reserved_sequences: int = 2048
    seed: int = 20261213
    # Block-step ladder params
    n_rungs: int = 8
    min_rung_tokens: int = 4_096
    rung_epochs: int = 300
    rung_min_steps: int = 800
    rung_max_steps: int = 30_000
    rung_eval_every: int = 200
    # Disjoint 7-pass params
    n_chunks: int = 16
    min_first_chunk_tokens: int = 4_096
    chunk_new_epochs: int = 80
    chunk_prefix_epochs: int = 40
    chunk_min_steps: int = 400
    chunk_max_steps: int = 10_000
    final_replay_epochs: int | None = None
    final_replay_max_steps: int | None = None
    chunk_eval_every: int = 200
    chunk_plateau_tol: float = 0.0004
    cooldown_fraction: float = 0.50
    plateau_consecutive: int = 3
    n_bootstrap: int = 200
    checkpoint_path: str | Path | None = None


def recommend_probe_layers(d_tokens: int) -> int:
    """Select data-matched probe depth L to avoid under-capacity on large corpora and overfitting on small corpora."""
    d = int(d_tokens)
    if d < 1_000_000:
        return 8
    if d < 2_500_000:
        return 10
    if d < 5_500_000:
        return 13
    return 16


def _compute_rung_step_budget(
    u_actual: int,
    eff_rung_batch: int,
    cfg: PrequentialConfig,
) -> tuple[int, int]:
    """Compute uniform high step ceiling (steps_est, min_steps) for medium/large rungs to eliminate step-cliff bias."""
    if int(u_actual) >= 250_000:
        steps_est = int(cfg.rung_max_steps)
        min_steps = min(steps_est // 2, 4_000)
    else:
        raw_steps = max(
            4_000,
            int(math.ceil(float(int(u_actual) * max(int(cfg.rung_epochs), 300)) / float(max(1, int(eff_rung_batch))))),
        )
        steps_est = max(int(cfg.rung_min_steps), min(int(cfg.rung_max_steps), raw_steps))
        min_steps = min(steps_est // 3, 600)
    return steps_est, min_steps


def _compute_chunk_step_budget(
    cum_tokens: int,
    c_toks: int,
    eff_batch: int,
    *,
    is_final_chunk: bool,
    cfg: PrequentialConfig,
) -> tuple[int, int, int]:
    """Compute symmetric (target_steps, eff_eval, eff_min) for disjoint_mask_7pass without a final-chunk step cliff."""
    min_ck_ev = min(10, max(1, int(cfg.chunk_eval_every)))
    eff_prefix_epochs = (
        int(cfg.final_replay_epochs)
        if (is_final_chunk and cfg.final_replay_epochs is not None)
        else int(cfg.chunk_prefix_epochs)
    )
    eff_max_steps = (
        int(cfg.final_replay_max_steps)
        if (is_final_chunk and cfg.final_replay_max_steps is not None)
        else int(cfg.chunk_max_steps)
    )
    replay_toks = max(int(c_toks) * int(cfg.chunk_new_epochs), int(cum_tokens) * eff_prefix_epochs)
    target_steps = max(
        int(cfg.chunk_min_steps),
        min(eff_max_steps, int(math.ceil(float(replay_toks) / float(max(1, int(eff_batch)))))),
    )
    eff_eval = max(min_ck_ev, min(int(cfg.chunk_eval_every), max(min_ck_ev, target_steps // 20)))
    eff_min = min(max(10, target_steps // 4), max(1, target_steps - eff_eval))
    return target_steps, eff_eval, eff_min


def _clone_opt_state_cpu(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Deep-copy optimizer state_dict onto CPU so model rollbacks also restore matching momentum buffers."""
    raw = optimizer.state_dict()
    out_state: dict[Any, Any] = {}
    for pid, st in raw["state"].items():
        out_state[pid] = {
            k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
            for k, v in st.items()
        }
    return {"state": out_state, "param_groups": [dict(g) for g in raw["param_groups"]]}


def _load_opt_state_to_device(
    optimizer: torch.optim.Optimizer,
    saved: dict[str, Any] | None,
    device: torch.device,
) -> None:
    """Restore a CPU-cloned optimizer state_dict onto ``device``."""
    if saved is None:
        return
    to_load_state: dict[Any, Any] = {}
    for pid, st in saved["state"].items():
        to_load_state[pid] = {
            k: (v.to(device=device).clone() if isinstance(v, torch.Tensor) else v)
            for k, v in st.items()
        }
    optimizer.load_state_dict({"state": to_load_state, "param_groups": [dict(g) for g in saved["param_groups"]]})


def _save_prequential_checkpoint(path: Path | str | None, payload: dict[str, Any]) -> None:
    """Atomically save a chunk/rung checkpoint on rank 0 (tmp -> os.replace) with DDP barrier."""
    if path is None:
        return
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    if rank == 0:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, p)
    if is_dist:
        dist.barrier()


def _load_prequential_checkpoint(path: Path | str | None, *, expected_tag: str) -> dict[str, Any] | None:
    """Load an existing chunk/rung checkpoint on rank 0 and DDP-broadcast to all ranks."""
    if path is None:
        return None
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    box: list[dict[str, Any] | None] = [None]
    if rank == 0:
        p = Path(path)
        if p.is_file():
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and ckpt.get("checkpoint_tag") == expected_tag:
                box[0] = ckpt
    if is_dist:
        dist.broadcast_object_list(box, src=0)
    return box[0]


def _resolve_mode_3d(mode_3d: str) -> tuple[str, str, bool]:
    """Return (normalized_mode_3d, struct_mode, is_deranged)."""
    key = str(mode_3d).strip().lower()
    if key in ("seq_only", "none"):
        return "seq_only", "none", False
    if key == "discrete_3di":
        return "discrete_3di", "discrete_3di", False
    if key == "deranged_3di":
        return "deranged_3di", "discrete_3di", True
    if key in ("se3_jitter", "real_3d"):
        return ("se3_jitter" if key == "se3_jitter" else "real_3d"), "se3_jitter", False
    if key in ("deranged_se3", "deranged_3d"):
        return ("deranged_se3" if key == "deranged_se3" else "deranged_3d"), "se3_jitter", True
    raise ValueError(f"Unknown prequential mode_3d={mode_3d!r}")


VALID_TARGET_MODES: tuple[str, ...] = ("seq", "struct_3di", "joint_seq_3di", "burial", "ca_dist_profile")
VALID_DERANGED_MODES: tuple[str, ...] = ("static_epoch", "dynamic_step")


def _resolve_target_and_condition(cfg: PrequentialConfig) -> tuple[str, str, str, bool, bool, str]:
    """Resolve (target_mode, condition_mode, struct_mode, is_deranged, cond_seq, deranged_mode)."""
    t_mode = str(cfg.target_mode).strip().lower()
    if t_mode not in VALID_TARGET_MODES:
        raise ValueError(f"Unknown target_mode={cfg.target_mode!r}; expected one of {VALID_TARGET_MODES}")
    d_mode = str(cfg.deranged_mode).strip().lower()
    if d_mode not in VALID_DERANGED_MODES:
        raise ValueError(f"Unknown deranged_mode={cfg.deranged_mode!r}; expected one of {VALID_DERANGED_MODES}")

    if cfg.condition_mode is None:
        m_norm, struct_mode, is_deranged = _resolve_mode_3d(cfg.mode_3d)
        c_mode = "none" if m_norm == "seq_only" else m_norm
        cond_seq = False
    else:
        c_key = str(cfg.condition_mode).strip().lower()
        if c_key in ("none", "seq_only"):
            c_mode, struct_mode, is_deranged, cond_seq = "none", "none", False, False
        elif c_key == "seq":
            c_mode, struct_mode, is_deranged, cond_seq = "seq", "none", False, True
        else:
            m_norm, struct_mode, is_deranged = _resolve_mode_3d(c_key)
            c_mode, cond_seq = m_norm, False

    if t_mode == "seq":
        if cond_seq:
            raise ValueError("condition_mode='seq' is invalid when target_mode='seq'")
    elif t_mode == "struct_3di":
        if c_mode not in ("none", "seq"):
            raise ValueError(f"target_mode='struct_3di' supports condition_mode in ('none', 'seq'), got {c_mode!r}")
    elif t_mode == "joint_seq_3di":
        if c_mode != "none":
            raise ValueError(f"target_mode='joint_seq_3di' requires condition_mode='none', got {c_mode!r}")
    else:  # burial, ca_dist_profile
        if c_mode not in ("none", "seq"):
            raise ValueError(f"Subordinate target_mode={t_mode!r} supports condition_mode in ('none', 'seq'), got {c_mode!r}")
    return t_mode, c_mode, struct_mode, is_deranged, cond_seq, d_mode


def _sample_dynamic_step_donors(
    lengths: np.ndarray,
    cluster_ids: np.ndarray,
    batch_indices: np.ndarray,
    by_len: dict[int, np.ndarray],
    all_idx: np.ndarray,
    has_multi_cluster: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample fresh cross-cluster length-matched 3D donor indices for a single step in O(batch_size)."""
    donors = np.empty(all_idx.size, dtype=np.int64)
    for idx_val in batch_indices.tolist():
        i = int(idx_val)
        l_i = int(lengths[i])
        c_i = cluster_ids[i]
        same_len = by_len[l_i]
        cands = same_len[cluster_ids[same_len] != c_i] if has_multi_cluster else same_len[same_len != i]
        if cands.size == 0:
            other = all_idx[cluster_ids != c_i] if has_multi_cluster else all_idx[all_idx != i]
            diffs = np.abs(lengths[other].astype(np.int64) - l_i)
            cands = other[diffs == int(diffs.min())]
        donors[i] = int(cands[int(rng.integers(0, cands.size))])
    return donors


def _resolve_prequential_lrs(cfg: PrequentialConfig) -> tuple[float, float]:
    adamw_lr, muon_lr = resolve_calibrated_lrs(
        cfg.n_layers,
        cfg.objective,
        lr_table_path=cfg.lr_table_path,
        peak_lr_override=cfg.peak_lr,
        muon_lr_override=cfg.muon_lr,
        lr_mult=cfg.lr_mult,
    )
    return adamw_lr, muon_lr


def _resolve_batch_tokens(d_tokens: int, requested: int | None) -> int:
    if requested is not None:
        return min(int(requested), max(128, int(d_tokens)))
    if int(d_tokens) >= 2_000_000:
        return 65_536
    if int(d_tokens) >= 500_000:
        return 32_768
    return min(16_384, max(128, int(d_tokens)))


def _ddp_sync_ctx(model: nn.Module, is_last_micro_batch: bool) -> Any:
    if not is_last_micro_batch and isinstance(model, DDP):
        return model.no_sync()
    return contextlib.nullcontext()


def _build_geometric_chunk_edges(
    lengths: np.ndarray,
    *,
    n_chunks: int,
    min_first_tokens: int = 4_096,
) -> np.ndarray:
    """Partition sequence stream [0, N) into <= n_chunks contiguous non-empty geometric prefix chunks."""
    n_seq = int(lengths.size)
    if n_seq < 1:
        raise ValueError("Cannot partition empty sequence stream")
    min_seqs = 4 if n_seq >= 8 else (2 if n_seq >= 4 else 1)
    k_eff = min(int(n_chunks), max(1, n_seq // min_seqs))
    if k_eff <= 1:
        return np.array([0, n_seq], dtype=np.int64)

    mean_len = max(1.0, float(lengths.sum()) / float(n_seq))
    first_seqs = max(min_seqs, min(n_seq // k_eff, int(round(float(min_first_tokens) / mean_len))))
    raw = np.geomspace(float(first_seqs), float(n_seq), num=k_eff)

    edges = np.empty(k_eff + 1, dtype=np.int64)
    edges[0] = 0
    edges[-1] = n_seq
    for k in range(1, k_eff):
        lo = int(edges[k - 1]) + min_seqs
        hi = n_seq - (k_eff - k) * min_seqs
        edges[k] = min(hi, max(lo, int(round(float(raw[k - 1])))))
    return edges


def _split_stream_and_reserved(
    corpus: ClosedLoopCorpus,
    cfg: PrequentialConfig,
    *,
    reserved_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
) -> tuple[ClosedLoopCorpus, list[ClosedLoopCorpus], np.ndarray | None, list[np.ndarray | None]]:
    """Shuffle corpus across clusters; normalize 1..3 reserved corpora and attach 3Di/cond_seq/derangements."""
    t_mode, _, struct_mode, is_deranged, cond_seq, _ = _resolve_target_and_condition(cfg)
    allow_quant = bool(cfg.allow_synthetic_ca_quantization)

    def _prepare_view(c: ClosedLoopCorpus) -> ClosedLoopCorpus:
        if t_mode == "struct_3di":
            return c.as_struct_3di_target(
                condition_on_seq=cond_seq,
                allow_synthetic_ca_quantization=allow_quant,
            )
        if struct_mode == "discrete_3di" or t_mode == "joint_seq_3di":
            return c.ensure_struct_3di(allow_synthetic_ca_quantization=allow_quant)
        return c

    work_corpus = _prepare_view(corpus)

    rng = np.random.Generator(np.random.PCG64(cfg.seed))
    perm = rng.permutation(work_corpus.n_sequences)
    if reserved_corpus is not None:
        stream_corpus = work_corpus.subset(perm)
        raw_res = [reserved_corpus] if isinstance(reserved_corpus, ClosedLoopCorpus) else list(reserved_corpus)
        res_list = [_prepare_view(r) for r in raw_res]
    else:
        n_res = min(
            int(cfg.max_reserved_sequences),
            max(16, int(round(float(cfg.reserved_fraction) * work_corpus.n_sequences))),
        )
        if n_res >= work_corpus.n_sequences - 16:
            n_res = max(6, work_corpus.n_sequences // 5)
        stream_corpus = work_corpus.subset(perm[:-n_res])
        res_tail = perm[-n_res:]
        if res_tail.size >= 6:
            res_list = [work_corpus.subset(part) for part in np.array_split(res_tail, 3)]
        else:
            res_list = [work_corpus.subset(res_tail)]

    donor_stream: np.ndarray | None = None
    donor_res_list: list[np.ndarray | None] = [None for _ in res_list]
    if is_deranged:
        donor_stream = build_deranged_3d_indices(
            stream_corpus.lengths, stream_corpus.cluster_ids, seed=cfg.seed + 11
        )
        donor_res_list = [
            build_deranged_3d_indices(rc.lengths, rc.cluster_ids, seed=cfg.seed + 22 + s_i)
            for s_i, rc in enumerate(res_list)
        ]
    return stream_corpus, res_list, donor_stream, donor_res_list


def _make_probe_model(
    cfg: PrequentialConfig,
    device: torch.device,
    *,
    dual_head_3di: bool = False,
    output_vocab_size: int = VOCAB_AA,
    continuous_out_dim: int = 0,
    cond_seq_override: bool | None = None,
) -> tuple[ProportionalTransformer, nn.Module]:
    _, _, struct_mode, _, cond_seq, _ = _resolve_target_and_condition(cfg)
    eff_cond_seq = cond_seq if cond_seq_override is None else bool(cond_seq_override)
    m_cfg = ProportionalConfig(
        n_layers=cfg.n_layers,
        objective=cfg.objective,
        struct_mode=canonicalize_struct_mode(struct_mode),
        use_se3=(struct_mode == "se3_jitter"),
        se3_dropout_prob=cfg.se3_dropout_prob,
        se3_noise_std_angstrom=cfg.se3_noise_std_angstrom,
        cond_seq=eff_cond_seq,
        dual_head_3di=bool(dual_head_3di),
        output_vocab_size=int(output_vocab_size),
        continuous_out_dim=int(continuous_out_dim),
    )
    torch.manual_seed(cfg.seed)
    base = ProportionalTransformer(m_cfg).to(device=device)
    if dist.is_available() and dist.is_initialized():
        wrapped: nn.Module = DDP(
            base,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=(struct_mode != "none" or eff_cond_seq or dual_head_3di or continuous_out_dim > 0),
        )
    else:
        wrapped = base
    return base, wrapped


def _train_steps_on_subset(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    corpus: ClosedLoopCorpus,
    subset_indices: np.ndarray,
    *,
    n_steps: int,
    batch_tokens: int,
    cfg: PrequentialConfig,
    device: torch.device,
    donor_3d: np.ndarray | None,
    step_offset: int = 0,
    warmup_steps: int = 20,
    res_corpora: Sequence[ClosedLoopCorpus] | None = None,
    donor_res_list: Sequence[np.ndarray | None] | None = None,
    eval_every: int = 200,
    plateau_tol: float = 0.0004,
    min_steps: int = 0,
    track_best_cal: bool = False,
    cooldown_fraction: float = 0.50,
    plateau_consecutive: int = 3,
) -> dict[str, Any]:
    """Train on ``subset_indices`` with DDP, 50% cosine cooldown, 4-epoch plateau guard, and calibrated best tracking."""
    canon = canonicalize_objective(cfg.objective)
    _, _, struct_mode, is_deranged, _, deranged_mode = _resolve_target_and_condition(cfg)
    eff_adamw_lr, eff_muon_lr = _resolve_prequential_lrs(cfg)
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1
    ac_ctx = _autocast_ctx(device, cfg.precision)
    use_dynamic_derange = bool(is_deranged and deranged_mode == "dynamic_step" and corpus.n_sequences >= 2)
    dyn_by_len: dict[int, np.ndarray] = {}
    dyn_all_idx = np.arange(corpus.n_sequences, dtype=np.int64)
    dyn_has_multi = False
    if use_dynamic_derange:
        dyn_has_multi = np.unique(corpus.cluster_ids).size > 1
        for l_val in np.unique(corpus.lengths):
            dyn_by_len[int(l_val)] = np.flatnonzero(corpus.lengths == l_val)

    sub_lens = corpus.lengths[subset_indices]
    sub_tokens = float(sub_lens.sum())
    if sub_tokens >= 4.0 * float(batch_tokens):
        eff_batch_tokens = int(batch_tokens)
    elif sub_tokens < 2048.0:
        eff_batch_tokens = min(int(batch_tokens), max(1, int(sub_tokens)))
    else:
        eff_batch_tokens = min(int(batch_tokens), max(2048, int(sub_tokens) // 4))

    steps_per_epoch = max(1, int(math.ceil(sub_tokens / float(max(1, eff_batch_tokens)))))
    n_steps_i = int(n_steps)
    if eval_every > 0:
        if steps_per_epoch < int(eval_every):
            eff_eval_every = max(2, min(int(eval_every), 2 * steps_per_epoch))
        else:
            eff_eval_every = int(eval_every)
    else:
        eff_eval_every = 0
    plateau_step_span = max(max(1, eff_eval_every), 4 * steps_per_epoch)

    epoch_idx = 0
    batches_epoch: list[np.ndarray] = []
    b_cursor = 0
    gen = torch.Generator(device=device)

    best_loss = float("inf")
    best_cal_loss = float("inf")
    best_delta_cal = 0.0
    best_tau_star = 1.0
    best_per_set: list[float] | None = None
    best_cal_per_set: list[float] | None = None
    best_se_3set = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    best_opt_state: dict[str, Any] | None = None
    best_per_seq: list[np.ndarray] | None = None
    prev_eval_score: float | None = None
    last_plateau_check_step: int | None = None
    consec_plateau = 0
    steps_run = 0
    raw_model = model.module if hasattr(model, "module") else model
    init_state: dict[str, torch.Tensor] | None = (
        {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        if (track_best_cal and res_corpora is not None and len(res_corpora) > 0)
        else None
    )
    init_opt_state: dict[str, Any] | None = (
        _clone_opt_state_cpu(optimizer)
        if (track_best_cal and res_corpora is not None and len(res_corpora) > 0)
        else None
    )

    end_step = n_steps_i
    cd_frac = max(0.0, min(0.8, float(cooldown_fraction)))
    eff_dcal_cap = max(float(cfg.delta_cal_limit), float(cfg.delta_cal_hard_cap))
    active_cd_start: int | None = (
        max(int(warmup_steps) + 1, int(round((1.0 - cd_frac) * float(n_steps_i))))
        if (cd_frac > 0.0 and n_steps_i >= 20)
        else None
    )
    active_cd_len = max(1, end_step - active_cd_start) if active_cd_start is not None else 1
    in_plateau_cooldown = False

    model.train()
    step = 0
    while step < end_step:
        step += 1
        if b_cursor >= len(batches_epoch):
            local_batches = build_token_budgeted_batches(
                sub_lens,
                target_tokens=int(eff_batch_tokens),
                seed=cfg.seed + 101 + step_offset,
                epoch=epoch_idx,
            )
            batches_epoch = [subset_indices[b] for b in local_batches]
            epoch_idx += 1
            b_cursor = 0

        step_indices = batches_epoch[b_cursor]
        b_cursor += 1
        total_step_denom = expected_loss_tokens_for_lengths(corpus.lengths[step_indices], canon)
        my_indices = step_indices[rank::world]

        cur_step = step_offset + step
        if cur_step <= warmup_steps:
            lr_scale = min(1.0, float(cur_step) / float(max(1, warmup_steps)))
        elif active_cd_start is not None and step >= active_cd_start:
            prog = min(1.0, float(step - active_cd_start) / float(max(1, active_cd_len)))
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            lr_scale = 1.0
        set_optimizer_lr(optimizer, eff_adamw_lr * lr_scale, peak_lr=eff_adamw_lr)
        for g in optimizer.param_groups:
            if g.get("use_muon", False):
                g["lr"] = eff_muon_lr * lr_scale

        optimizer.zero_grad(set_to_none=True)
        step_donor_3d = donor_3d
        if use_dynamic_derange:
            dyn_rng = np.random.Generator(np.random.PCG64(cfg.seed + 7919 * cur_step))
            step_donor_3d = _sample_dynamic_step_donors(
                corpus.lengths,
                corpus.cluster_ids,
                step_indices,
                dyn_by_len,
                dyn_all_idx,
                dyn_has_multi,
                dyn_rng,
            )
        if my_indices.size > 0:
            mb = max(1, min(int(cfg.micro_batch_seqs), default_micro_batch_seqs(cfg.n_layers)))
            chunks = [my_indices[s : s + mb] for s in range(0, my_indices.size, mb)]
            for c_i, c_idx in enumerate(chunks):
                is_last = c_i == (len(chunks) - 1)
                toks, lens, ca, cm, s3di = corpus.collate_batch_with_3di(
                    c_idx, device=device, donor_indices_3d=step_donor_3d
                )
                cseq = corpus.collate_cond_seq(c_idx, device=device)
                gen.manual_seed(cfg.seed + 1009 * cur_step + 37 * rank + c_i)
                batch = prepare_closed_loop_batch(
                    toks, lens, canon, ca_coords=ca, coord_mask=cm, struct_3di=s3di, generator=gen
                )
                weight = micro_batch_loss_weight(batch, total_step_denom, world, lengths_np=corpus.lengths[c_idx])
                with _ddp_sync_ctx(model, is_last):
                    with ac_ctx:
                        logits = model(
                            batch.input_ids,
                            batch.attention_mask,
                            ca_coords=batch.ca_coords,
                            coord_mask=batch.coord_mask,
                            struct_3di=batch.struct_3di,
                            cond_seq_ids=cseq,
                        )
                        loss = compute_closed_loop_loss(logits, batch) * weight
                    loss.backward()
        else:
            toks, lens, ca, cm, s3di = corpus.collate_batch_with_3di(
                step_indices[:1], device=device, donor_indices_3d=step_donor_3d
            )
            cseq = corpus.collate_cond_seq(step_indices[:1], device=device)
            batch = prepare_closed_loop_batch(toks, lens, canon, ca_coords=ca, coord_mask=cm, struct_3di=s3di)
            with ac_ctx:
                logits = model(
                    batch.input_ids,
                    batch.attention_mask,
                    ca_coords=batch.ca_coords,
                    coord_mask=batch.coord_mask,
                    struct_3di=batch.struct_3di,
                    cond_seq_ids=cseq,
                )
                loss = compute_closed_loop_loss(logits, batch) * 0.0
            loss.backward()

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()
        steps_run = step

        if (
            res_corpora is not None
            and len(res_corpora) > 0
            and eff_eval_every > 0
            and (step % eff_eval_every == 0 or step == end_step)
        ):
            ev_mode = "ar" if canon == "ar" else "7pass"
            eff_ev_bs = min(int(cfg.eval_batch_size), default_micro_batch_seqs(cfg.n_layers))
            ev = evaluate_holdout_sets_nll(
                model,
                res_corpora,
                objective=canon,
                eval_mode=ev_mode,
                batch_size=eff_ev_bs,
                precision=cfg.precision,
                eval_seed=cfg.seed + 777,
                donor_indices_list=donor_res_list,
                active_3d=(struct_mode != "none"),
                eval_temperature_calibration=True,
                return_per_sequence=track_best_cal,
            )
            model.train()
            l_res = float(ev["loss_bits_per_res"])
            d_cal = float(ev["delta_cal"])
            l_cal = float(ev["L_cal"])
            tau_star = float(ev["tau_star"])

            if track_best_cal and d_cal <= eff_dcal_cap and l_cal < best_cal_loss:
                best_loss = l_res
                best_cal_loss = l_cal
                best_delta_cal = d_cal
                best_tau_star = tau_star
                best_per_set = list(ev["loss_bits_per_res_per_set"])
                best_cal_per_set = list(ev["L_cal_per_set"])
                best_se_3set = float(ev["loss_bits_per_res_se_3set"])
                best_per_seq = ev.get("per_sequence_bits_per_res_list")
                best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                best_opt_state = _clone_opt_state_cpu(optimizer)

            if step >= max(1, warmup_steps):
                if track_best_cal:
                    in_cd_now = in_plateau_cooldown or (active_cd_start is not None and step >= active_cd_start)
                    if d_cal > eff_dcal_cap:
                        if not in_cd_now and cd_frac > 0.0 and step < n_steps_i:
                            burst = min(
                                max(eff_eval_every * 4, 800),
                                max(eff_eval_every * 2, int(round(0.25 * float(step)))),
                            )
                            active_cd_start = step
                            end_step = min(n_steps_i, step + burst)
                            active_cd_len = max(1, end_step - active_cd_start)
                            in_plateau_cooldown = True
                        elif in_cd_now and d_cal > max(0.10, 2.0 * eff_dcal_cap):
                            break
                        elif not in_cd_now:
                            break
                    if (
                        in_cd_now
                        and best_cal_loss < float("inf")
                        and (l_cal - best_cal_loss) > float(cfg.cal_overfit_tol)
                    ):
                        break
                elif d_cal > cfg.delta_cal_limit:
                    break
            score_cur = l_cal if track_best_cal else l_res
            if step >= min_steps and not in_plateau_cooldown and (active_cd_start is None or step < active_cd_start):
                if last_plateau_check_step is None:
                    prev_eval_score = score_cur
                    last_plateau_check_step = step
                elif (step - last_plateau_check_step) >= plateau_step_span:
                    elapsed_epochs = max(1.0, float(step - last_plateau_check_step) / float(max(1, steps_per_epoch)))
                    if prev_eval_score is not None and ((prev_eval_score - score_cur) / elapsed_epochs) < plateau_tol:
                        consec_plateau += 1
                    else:
                        consec_plateau = 0
                    prev_eval_score = score_cur
                    last_plateau_check_step = step
                    if consec_plateau >= max(1, int(plateau_consecutive)):
                        if cd_frac > 0.0 and step < n_steps_i:
                            burst = max(eff_eval_every, int(round(cd_frac * float(step))))
                            active_cd_start = step
                            end_step = min(n_steps_i, step + burst)
                            active_cd_len = max(1, end_step - active_cd_start)
                            in_plateau_cooldown = True
                        else:
                            break

    if track_best_cal and res_corpora is not None and len(res_corpora) > 0 and best_state is None and init_state is not None:
        raw_model.load_state_dict(init_state)
        _load_opt_state_to_device(optimizer, init_opt_state, device)
        if is_dist:
            for p in raw_model.parameters():
                dist.broadcast(p.data, src=0)
        ev_mode = "ar" if canon == "ar" else "7pass"
        eff_ev_bs = min(int(cfg.eval_batch_size), default_micro_batch_seqs(cfg.n_layers))
        ev_init = evaluate_holdout_sets_nll(
            model,
            res_corpora,
            objective=canon,
            eval_mode=ev_mode,
            batch_size=eff_ev_bs,
            precision=cfg.precision,
            eval_seed=cfg.seed + 777,
            donor_indices_list=donor_res_list,
            active_3d=(struct_mode != "none"),
            eval_temperature_calibration=True,
            return_per_sequence=True,
        )
        best_loss = float(ev_init["loss_bits_per_res"])
        best_cal_loss = float(ev_init["L_cal"])
        best_delta_cal = float(ev_init["delta_cal"])
        best_tau_star = float(ev_init["tau_star"])
        best_per_set = list(ev_init["loss_bits_per_res_per_set"])
        best_cal_per_set = list(ev_init["L_cal_per_set"])
        best_se_3set = float(ev_init["loss_bits_per_res_se_3set"])
        best_per_seq = ev_init.get("per_sequence_bits_per_res_list")
        best_state = init_state
        best_opt_state = init_opt_state

    return {
        "steps_run": steps_run,
        "best_loss": best_loss,
        "best_cal_loss": best_cal_loss,
        "best_delta_cal": best_delta_cal,
        "best_tau_star": best_tau_star,
        "best_per_set": best_per_set,
        "best_cal_per_set": best_cal_per_set,
        "best_se_3set": best_se_3set,
        "best_state": best_state,
        "best_opt_state": best_opt_state,
        "best_per_seq": best_per_seq,
    }


def _integrate_trapezoidal_bits(
    u: np.ndarray,
    l_vals: np.ndarray,
    l_end: float,
    *,
    eps_res: float = 0.0,
) -> float:
    """Integrate Eq. (6): int_0^D max(0, L(u) - L(D) - eps_res) du in bits."""
    excess = np.maximum(0.0, l_vals - float(l_end) - float(eps_res))
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(excess, u))
    return float(np.trapz(excess, u))


def _integrate_trapezoidal_gated_bits(
    u: np.ndarray,
    y_diff: np.ndarray,
    gate: np.ndarray,
) -> float:
    """Integrate (gate * y_diff) over u via trapezoid rule so K_global + K_cluster == K_reuse exactly."""
    integrand = np.where(gate, y_diff, 0.0)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(integrand, u))
    return float(np.trapz(integrand, u))


def recompute_7pass_nodal_trapezoid_from_receipt(doc: dict[str, Any]) -> dict[str, Any]:
    """Recompute exact nodal-trapezoid (K_reuse, K_global, K_cluster) from a saved 7-pass receipt without GPU re-run."""
    chunks = doc.get("chunks") or []
    if not chunks:
        raise ValueError("Receipt contains no chunks for nodal trapezoidal quadrature")
    spans = np.asarray([float(c["chunk_tokens"]) for c in chunks], dtype=np.float64)
    u_nodes = np.concatenate([[0.0], np.cumsum(spans)])
    d_total = float(u_nodes[-1])

    if "L_H_cal_bits_per_res_per_set" in chunks[0]:
        lh_mat = np.asarray([c["L_H_cal_bits_per_res_per_set"] for c in chunks], dtype=np.float64)
        lh_fin = [float(x) for x in doc["L_D_cal_per_set"]]
    elif "L_H_cal_bits_per_res" in chunks[0]:
        lh_mat = np.asarray([[float(c["L_H_cal_bits_per_res"])] for c in chunks], dtype=np.float64)
        lh_fin = [float(doc.get("L_D_cal", doc["L_D"]))]
    else:
        raise ValueError("Receipt chunks missing L_H_cal_bits_per_res(_per_set) nodal trajectory")

    n_res = min(int(lh_mat.shape[1]), len(lh_fin))
    k_trap_per: list[float] = []
    k_left_per: list[float] = []
    for s_i in range(n_res):
        lh_nodes = np.append(lh_mat[:, s_i], lh_fin[s_i])
        lh_diff_nodes = lh_nodes - lh_fin[s_i]
        g_0 = lh_diff_nodes > 0.0
        k_trap_per.append(_integrate_trapezoidal_gated_bits(u_nodes, lh_diff_nodes, g_0))
        lh_diff_left = lh_mat[:, s_i] - lh_fin[s_i]
        k_left_per.append(float(np.sum(spans * np.where(lh_diff_left > 0.0, lh_diff_left, 0.0))))

    k_trap_m, k_trap_se = _mean_and_se(k_trap_per)
    k_left_m, k_left_se = _mean_and_se(k_left_per)
    out: dict[str, Any] = {
        "D_tokens": int(round(d_total)),
        "K_reuse_trapz": float(k_trap_m),
        "K_reuse_trapz_per_set": k_trap_per,
        "K_reuse_trapz_se_3set": float(k_trap_se),
        "K_reuse_trapz_bits_per_res": float(k_trap_m) / max(1.0, d_total),
        "K_reuse_left_riemann": float(k_left_m),
        "K_reuse_left_riemann_per_set": k_left_per,
        "K_reuse_left_riemann_se_3set": float(k_left_se),
    }

    has_f_per_set = all("L_F_cal_bits_per_res_per_set" in c for c in chunks) and ("L_F_cal_per_set" in doc)
    has_f_scalar = all("L_F_cal_bits_per_res" in c for c in chunks) and ("L_F_cal" in doc)
    if has_f_per_set or has_f_scalar:
        if has_f_per_set:
            lf_mat = np.asarray([c["L_F_cal_bits_per_res_per_set"] for c in chunks], dtype=np.float64)
            lf_fin = [float(x) for x in doc["L_F_cal_per_set"]]
        else:
            lf_mat = np.asarray([[float(c["L_F_cal_bits_per_res"])] for c in chunks], dtype=np.float64)
            lf_fin = [float(doc["L_F_cal"])]
        n_pair = min(n_res, int(lf_mat.shape[1]), len(lf_fin))
        kg_per: list[float] = []
        kc_per: list[float] = []
        kg_r001_per: list[float] = []
        kc_r001_per: list[float] = []
        for s_i in range(n_pair):
            lh_nodes = np.append(lh_mat[:, s_i], lh_fin[s_i])
            lf_nodes = np.append(lf_mat[:, s_i], lf_fin[s_i])
            lh_diff_nodes = lh_nodes - lh_fin[s_i]
            lf_diff_nodes = lf_nodes - lf_fin[s_i]
            cl_diff_nodes = lh_diff_nodes - lf_diff_nodes
            g_0 = lh_diff_nodes > 0.0
            g_r001 = lh_diff_nodes > DEFAULT_EPS_RES_CUTOFF
            kg_per.append(_integrate_trapezoidal_gated_bits(u_nodes, lf_diff_nodes, g_0))
            kc_per.append(_integrate_trapezoidal_gated_bits(u_nodes, cl_diff_nodes, g_0))
            kg_r001_per.append(_integrate_trapezoidal_gated_bits(u_nodes, lf_diff_nodes, g_r001))
            kc_r001_per.append(_integrate_trapezoidal_gated_bits(u_nodes, cl_diff_nodes, g_r001))
        kg_m, kg_se = _mean_and_se(kg_per)
        kc_m, kc_se = _mean_and_se(kc_per)
        kg_r_m, kg_r_se = _mean_and_se(kg_r001_per)
        kc_r_m, kc_r_se = _mean_and_se(kc_r001_per)
        out.update(
            {
                "K_global_trapz": float(kg_m),
                "K_global_trapz_per_set": kg_per,
                "K_global_trapz_se_3set": float(kg_se),
                "K_cluster_trapz": float(kc_m),
                "K_cluster_trapz_per_set": kc_per,
                "K_cluster_trapz_se_3set": float(kc_se),
                "K_reuse_decomposed_trapz": float(kg_m + kc_m),
                "closure_error_bits": abs(float(kg_m + kc_m) - float(k_trap_m)),
                "K_global_trapz_res001": float(kg_r_m),
                "K_global_trapz_res001_se_3set": float(kg_r_se),
                "K_cluster_trapz_res001": float(kc_r_m),
                "K_cluster_trapz_res001_se_3set": float(kc_r_se),
                "K_reuse_decomposed_trapz_res001": float(kg_r_m + kc_r_m),
            }
        )
    return out


DEFAULT_EPS_RES_CUTOFF: float = 0.001


def run_block_step_ladder(
    corpus: ClosedLoopCorpus,
    cfg: PrequentialConfig,
    *,
    reserved_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    f_holdout_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    device: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Table 5.3 block_step_ladder estimator with Delta_cal <= 0.05 checkpoint selection & 3-set SE."""
    t_mode, c_mode, struct_mode, _, cond_seq, d_mode = _resolve_target_and_condition(cfg)
    if t_mode == "joint_seq_3di":
        return run_joint_seq_3di_prequential(
            corpus,
            cfg,
            estimator="block_step_ladder",
            reserved_corpus=reserved_corpus,
            f_holdout_corpus=f_holdout_corpus,
            device=device,
        )
    if t_mode in ("burial", "ca_dist_profile"):
        return run_subordinate_prequential(
            corpus,
            cfg,
            estimator="block_step_ladder",
            reserved_corpus=reserved_corpus,
            f_holdout_corpus=f_holdout_corpus,
            device=device,
        )
    dev = torch.device(device)
    canon = canonicalize_objective(cfg.objective)
    eff_adamw_lr, eff_muon_lr = _resolve_prequential_lrs(cfg)
    stream, res_sets, donor_stream, donor_res_list = _split_stream_and_reserved(
        corpus, cfg, reserved_corpus=reserved_corpus
    )
    if f_holdout_corpus is not None:
        raw_f = [f_holdout_corpus] if isinstance(f_holdout_corpus, ClosedLoopCorpus) else list(f_holdout_corpus)
        f_sets: list[ClosedLoopCorpus] | None = [
            f.as_struct_3di_target(
                condition_on_seq=cond_seq,
                allow_synthetic_ca_quantization=bool(cfg.allow_synthetic_ca_quantization),
            )
            if t_mode == "struct_3di"
            else (
                f.ensure_struct_3di(allow_synthetic_ca_quantization=bool(cfg.allow_synthetic_ca_quantization))
                if struct_mode == "discrete_3di"
                else f
            )
            for f in raw_f
        ]
    else:
        f_sets = None

    cum_toks = np.cumsum(stream.lengths.astype(np.int64))
    d_total = int(cum_toks[-1])
    base_batch_tokens = _resolve_batch_tokens(d_total, cfg.batch_tokens)

    eff_min_rung = min(int(cfg.min_rung_tokens), max(256, d_total // max(2, int(cfg.n_rungs))))
    min_u = min(d_total, max(eff_min_rung, int(cum_toks[0])))

    if cfg.n_rungs <= 1 or min_u >= d_total:
        rung_toks = [d_total]
    else:
        raw_rungs = np.geomspace(float(min_u), float(d_total), num=int(cfg.n_rungs))
        rung_toks = sorted({min(d_total, max(min_u, int(round(x)))) for x in raw_rungs})
        if rung_toks[-1] != d_total:
            rung_toks.append(d_total)

    ev_mode = "ar" if canon == "ar" else "7pass"
    n_res_sets = len(res_sets)
    rung_records: list[dict[str, Any]] = []
    per_seq_matrix_set0: list[np.ndarray] = []
    u_points: list[float] = [0.0]
    l_points: list[float] = [H_0]
    l_cal_points: list[float] = [H_0]
    l_points_per_set: list[list[float]] = [[H_0] for _ in range(n_res_sets)]
    l_cal_points_per_set: list[list[float]] = [[H_0] for _ in range(n_res_sets)]
    n_f_sets = len(f_sets) if f_sets is not None else 0
    lf_cal_points_per_set: list[list[float]] = [[H_0] for _ in range(n_f_sets)]
    dh_cl_points_per_set: list[list[float]] = [[0.0] for _ in range(min(n_f_sets, n_res_sets))]
    use_cal_primary = True
    eff_ev_bs = min(int(cfg.eval_batch_size), default_micro_batch_seqs(cfg.n_layers))

    _, init_wrapped = _make_probe_model(cfg, dev)
    ev0 = evaluate_holdout_sets_nll(
        init_wrapped,
        res_sets,
        objective=canon,
        eval_mode=ev_mode,
        batch_size=eff_ev_bs,
        precision=cfg.precision,
        eval_seed=cfg.seed + 777,
        donor_indices_list=donor_res_list,
        active_3d=(struct_mode != "none"),
        eval_temperature_calibration=True,
        return_per_sequence=True,
    )
    ev_f0 = (
        evaluate_holdout_sets_nll(
            init_wrapped,
            f_sets,
            objective=canon,
            eval_mode=ev_mode,
            batch_size=eff_ev_bs,
            precision=cfg.precision,
            eval_seed=cfg.seed + 888,
            active_3d=(struct_mode != "none"),
            eval_temperature_calibration=True,
        )
        if f_sets is not None
        else None
    )
    per_seq_0_set0 = np.asarray(ev0["per_sequence_bits_per_res_list"][0], dtype=np.float64)
    final_raw_model: ProportionalTransformer | None = None
    start_rung = 0

    ckpt_bsl = _load_prequential_checkpoint(cfg.checkpoint_path, expected_tag="block_step_ladder")
    if (
        ckpt_bsl is not None
        and list(ckpt_bsl.get("rung_toks", [])) == list(rung_toks)
        and int(ckpt_bsl.get("d_total", -1)) == int(d_total)
    ):
        start_rung = int(ckpt_bsl.get("next_rung_idx", 0))
        rung_records = list(ckpt_bsl["rung_records"])
        per_seq_matrix_set0 = [np.asarray(a, dtype=np.float64) for a in ckpt_bsl["per_seq_matrix_set0"]]
        u_points = list(ckpt_bsl["u_points"])
        l_points = list(ckpt_bsl["l_points"])
        l_cal_points = list(ckpt_bsl["l_cal_points"])
        l_points_per_set = [list(x) for x in ckpt_bsl["l_points_per_set"]]
        l_cal_points_per_set = [list(x) for x in ckpt_bsl["l_cal_points_per_set"]]
        lf_cal_points_per_set = [list(x) for x in ckpt_bsl["lf_cal_points_per_set"]]
        dh_cl_points_per_set = [list(x) for x in ckpt_bsl["dh_cl_points_per_set"]]
        if ckpt_bsl.get("final_model_state") is not None and start_rung >= len(rung_toks):
            final_raw_model, _ = _make_probe_model(cfg, dev)
            final_raw_model.load_state_dict(ckpt_bsl["final_model_state"])
            if dist.is_available() and dist.is_initialized():
                for p in final_raw_model.parameters():
                    dist.broadcast(p.data, src=0)

    for r_i in range(start_rung, len(rung_toks)):
        u_target = rung_toks[r_i]
        n_pref = int(np.searchsorted(cum_toks, u_target, side="right"))
        n_pref = max(1, min(stream.n_sequences, n_pref))
        u_actual = int(cum_toks[n_pref - 1])
        pref_idx = np.arange(n_pref, dtype=np.int64)

        eff_rung_batch = min(base_batch_tokens, max(256, int(u_actual)))
        steps_est, rung_min_st = _compute_rung_step_budget(u_actual, eff_rung_batch, cfg)
        min_rung_ev = min(10, max(1, int(cfg.rung_eval_every)))
        eff_eval_every = max(min_rung_ev, min(int(cfg.rung_eval_every), max(min_rung_ev, steps_est // 20)))
        raw_model, wrapped = _make_probe_model(cfg, dev)
        opt = build_closed_loop_optimizer(
            wrapped,
            optimizer_name=cfg.optimizer,
            peak_lr=eff_adamw_lr,
            muon_lr=eff_muon_lr,
            weight_decay=cfg.weight_decay,
            device=dev,
        )
        tr = _train_steps_on_subset(
            wrapped,
            opt,
            stream,
            pref_idx,
            n_steps=steps_est,
            batch_tokens=eff_rung_batch,
            cfg=cfg,
            device=dev,
            donor_3d=donor_stream,
            warmup_steps=min(20, max(2, steps_est // 10)),
            res_corpora=res_sets,
            donor_res_list=donor_res_list,
            eval_every=eff_eval_every,
            plateau_tol=cfg.chunk_plateau_tol,
            min_steps=rung_min_st,
            track_best_cal=True,
            cooldown_fraction=cfg.cooldown_fraction,
            plateau_consecutive=cfg.plateau_consecutive,
        )
        if tr["best_per_seq"] is None:
            l_raw_sel = float(ev0["loss_bits_per_res"])
            l_cal_sel = float(ev0["L_cal"])
            d_cal_sel = float(ev0["delta_cal"])
            tau_sel = float(ev0["tau_star"])
            l_raw_per_set = list(ev0["loss_bits_per_res_per_set"])
            l_cal_per_set = list(ev0["L_cal_per_set"])
            ps_sel_set0 = per_seq_0_set0.copy()
        else:
            l_raw_sel = float(tr["best_loss"])
            l_cal_sel = float(tr["best_cal_loss"])
            d_cal_sel = float(tr["best_delta_cal"])
            tau_sel = float(tr["best_tau_star"])
            l_raw_per_set = list(tr["best_per_set"])
            l_cal_per_set = list(tr["best_cal_per_set"])
            ps_sel_set0 = np.asarray(tr["best_per_seq"][0], dtype=np.float64)
            if tr["best_state"] is not None:
                raw_model.load_state_dict(tr["best_state"])
                if dist.is_available() and dist.is_initialized():
                    for p in raw_model.parameters():
                        dist.broadcast(p.data, src=0)
                if use_cal_primary and abs(tau_sel - 1.0) > 1e-4:
                    ev_cal_r = evaluate_holdout_sets_nll(
                        wrapped,
                        [res_sets[0]],
                        objective=canon,
                        eval_mode=ev_mode,
                        batch_size=eff_ev_bs,
                        precision=cfg.precision,
                        eval_seed=cfg.seed + 777,
                        donor_indices_list=[donor_res_list[0]] if donor_res_list is not None else None,
                        active_3d=(struct_mode != "none"),
                        eval_temperature_calibration=False,
                        return_per_sequence=True,
                        temperature=tau_sel,
                    )
                    ps_sel_set0 = np.asarray(ev_cal_r["per_sequence_bits_per_res_list"][0], dtype=np.float64)
        if r_i == len(rung_toks) - 1:
            final_raw_model = raw_model

        ev_f_rung = None
        if f_sets is not None:
            if tr["best_per_seq"] is None and ev_f0 is not None:
                ev_f_rung = ev_f0
            else:
                ev_f_rung = evaluate_holdout_sets_nll(
                    wrapped,
                    f_sets,
                    objective=canon,
                    eval_mode=ev_mode,
                    batch_size=eff_ev_bs,
                    precision=cfg.precision,
                    eval_seed=cfg.seed + 888,
                    active_3d=(struct_mode != "none"),
                    eval_temperature_calibration=True,
                )
            lf_r_per = list(ev_f_rung["L_cal_per_set"])
            for s_i in range(n_f_sets):
                lf_cal_points_per_set[s_i].append(float(lf_r_per[s_i]))
            for s_i in range(min(n_f_sets, n_res_sets)):
                dh_cl_points_per_set[s_i].append(float(lf_r_per[s_i]) - float(l_cal_per_set[s_i]))

        l_sel = l_cal_sel if use_cal_primary else l_raw_sel
        l_per_set = l_cal_per_set if use_cal_primary else l_raw_per_set

        if not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0:
            f_str = f" L_F_cal={ev_f_rung['L_cal']:.4f}" if ev_f_rung is not None else ""
            print(
                f"[prequential:bsl] rung {r_i + 1}/{len(rung_toks)} u={u_actual:,} steps={tr['steps_run']} "
                f"L_res={l_raw_sel:.4f} L_cal={l_cal_sel:.4f}{f_str} tau={tau_sel:.3f} delta_cal={d_cal_sel:.4f}",
                flush=True,
            )
        u_points.append(float(u_actual))
        l_points.append(l_sel)
        l_cal_points.append(l_cal_sel)
        for s_i in range(n_res_sets):
            l_points_per_set[s_i].append(float(l_per_set[s_i]))
            l_cal_points_per_set[s_i].append(float(l_cal_per_set[s_i]))
        per_seq_matrix_set0.append(ps_sel_set0)
        rung_rec: dict[str, Any] = {
            "rung_index": r_i,
            "u_tokens": int(u_actual),
            "n_sequences": int(n_pref),
            "steps_run": int(tr["steps_run"]),
            "L_res_bits_per_res": l_raw_sel,
            "L_res_bits_per_res_per_set": l_raw_per_set,
            "L_res_cal_bits_per_res": l_cal_sel,
            "L_res_cal_bits_per_res_per_set": l_cal_per_set,
            "tau_star": tau_sel,
            "delta_cal": d_cal_sel,
        }
        if ev_f_rung is not None:
            rung_rec["L_F_bits_per_res"] = float(ev_f_rung["loss_bits_per_res"])
            rung_rec["L_F_cal_bits_per_res"] = float(ev_f_rung["L_cal"])
            rung_rec["L_F_cal_bits_per_res_per_set"] = list(ev_f_rung["L_cal_per_set"])
            rung_rec["delta_h_cluster_cal"] = float(ev_f_rung["L_cal"]) - l_cal_sel
        rung_records.append(rung_rec)
        _save_prequential_checkpoint(
            cfg.checkpoint_path,
            {
                "checkpoint_tag": "block_step_ladder",
                "d_total": int(d_total),
                "rung_toks": list(rung_toks),
                "next_rung_idx": r_i + 1,
                "rung_records": rung_records,
                "per_seq_matrix_set0": per_seq_matrix_set0,
                "u_points": u_points,
                "l_points": l_points,
                "l_cal_points": l_cal_points,
                "l_points_per_set": l_points_per_set,
                "l_cal_points_per_set": l_cal_points_per_set,
                "lf_cal_points_per_set": lf_cal_points_per_set,
                "dh_cl_points_per_set": dh_cl_points_per_set,
                "final_model_state": (
                    {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                    if r_i == len(rung_toks) - 1
                    else None
                ),
            },
        )

    u_arr = np.asarray(u_points, dtype=np.float64)
    l_arr = np.asarray(l_points, dtype=np.float64)
    l_d = float(l_arr[-1])
    k_per_set = [
        _integrate_trapezoidal_bits(u_arr, np.asarray(l_points_per_set[s_i], dtype=np.float64), float(l_points_per_set[s_i][-1]))
        for s_i in range(n_res_sets)
    ]
    k_reuse_bits, k_se_3set = _mean_and_se(k_per_set)
    k_cal_per_set = [
        _integrate_trapezoidal_bits(u_arr, np.asarray(l_cal_points_per_set[s_i], dtype=np.float64), float(l_cal_points_per_set[s_i][-1]))
        for s_i in range(n_res_sets)
    ]
    k_reuse_cal, _ = _mean_and_se(k_cal_per_set)
    l_d_per_set = [float(l_points_per_set[s_i][-1]) for s_i in range(n_res_sets)]
    _, l_d_se_3set = _mean_and_se(l_d_per_set)
    l_d_cal = float(l_cal_points[-1])
    l_d_raw = float(rung_records[-1]["L_res_bits_per_res"]) if rung_records else l_d

    res0 = res_sets[0]
    res_lens = res0.lengths.astype(np.float64)
    ps_all = np.vstack([np.full(res0.n_sequences, H_0, dtype=np.float64)] + per_seq_matrix_set0)
    rng_b = np.random.Generator(np.random.PCG64(cfg.seed + 505))
    boot_vals = np.empty(int(cfg.n_bootstrap), dtype=np.float64)
    n_res_seq = res0.n_sequences
    for b in range(int(cfg.n_bootstrap)):
        pick = rng_b.integers(0, n_res_seq, size=n_res_seq)
        w = res_lens[pick]
        l_b = (ps_all[:, pick] @ w) / max(1.0, float(w.sum()))
        boot_vals[b] = _integrate_trapezoidal_bits(u_arr, l_b, float(l_b[-1]))

    out: dict[str, Any] = {
        "estimator": "block_step_ladder",
        "objective": canon,
        "target_mode": t_mode,
        "condition_mode": c_mode,
        "deranged_mode": d_mode,
        "mode_3d": cfg.mode_3d,
        "struct_mode": struct_mode,
        "n_layers": int(cfg.n_layers),
        "D_tokens": int(d_total),
        "n_stream_sequences": int(stream.n_sequences),
        "n_reserved_sequences": int(sum(r.n_sequences for r in res_sets)),
        "n_holdout_sets": n_res_sets,
        "external_reserved": reserved_corpus is not None,
        "H_0": H_0,
        "H_0_empirical": compute_empirical_unigram_entropy_bits(stream.tokens_flat, vocab_size=VOCAB_AA),
        "L_D": l_d,
        "L_D_raw": l_d_raw,
        "L_D_cal": l_d_cal,
        "L_D_per_set": l_d_per_set,
        "L_D_se_3set": l_d_se_3set,
        "K_reuse": float(k_reuse_bits),
        "K_reuse_cal": float(k_reuse_cal),
        "K_reuse_per_set": k_per_set,
        "K_reuse_se_3set": k_se_3set,
        "K_reuse_se": float(np.std(boot_vals, ddof=1)) if cfg.n_bootstrap > 1 else 0.0,
        "K_reuse_bits_per_res": float(k_reuse_bits) / float(max(1, d_total)),
        "rungs": rung_records,
    }
    if f_sets is not None and final_raw_model is not None:
        ev_f = evaluate_holdout_sets_nll(
            final_raw_model,
            f_sets,
            objective=canon,
            eval_mode=ev_mode,
            batch_size=eff_ev_bs,
            precision=cfg.precision,
            eval_seed=cfg.seed + 888,
            active_3d=(struct_mode != "none"),
            eval_temperature_calibration=True,
        )
        out["L_F"] = float(ev_f["loss_bits_per_res"])
        out["L_F_per_set"] = list(ev_f["loss_bits_per_res_per_set"])
        out["L_F_se_3set"] = float(ev_f["loss_bits_per_res_se_3set"])
        out["L_F_cal"] = float(ev_f["L_cal"])
        out["L_F_cal_per_set"] = list(ev_f["L_cal_per_set"])
        out["delta_h_global"] = H_0 - float(ev_f["loss_bits_per_res"])
        out["delta_h_global_cal"] = H_0 - float(ev_f["L_cal"])
        out["delta_h_cluster_cal"] = float(ev_f["L_cal"]) - l_d_cal

        # Single-trajectory algebraic closure: K_global + K_cluster == K_reuse via shared gate w_s(u) = 1[L_H(u) - L_H(D) > 0]
        n_pair_sets = min(n_f_sets, n_res_sets)
        kg_per: list[float] = []
        kc_per: list[float] = []
        kg_r001_per: list[float] = []
        kc_r001_per: list[float] = []
        for s_i in range(n_pair_sets):
            lh_arr_s = np.asarray(l_cal_points_per_set[s_i], dtype=np.float64)
            lf_arr_s = np.asarray(lf_cal_points_per_set[s_i], dtype=np.float64)
            lh_diff_s = lh_arr_s - float(lh_arr_s[-1])
            lf_diff_s = lf_arr_s - float(lf_arr_s[-1])
            cl_diff_s = lh_diff_s - lf_diff_s  # == dh_cluster(D) - dh_cluster(u) identically
            gate_0 = lh_diff_s > 0.0
            gate_r001 = lh_diff_s > DEFAULT_EPS_RES_CUTOFF
            kg_per.append(_integrate_trapezoidal_gated_bits(u_arr, lf_diff_s, gate_0))
            kc_per.append(_integrate_trapezoidal_gated_bits(u_arr, cl_diff_s, gate_0))
            kg_r001_per.append(_integrate_trapezoidal_gated_bits(u_arr, lf_diff_s, gate_r001))
            kc_r001_per.append(_integrate_trapezoidal_gated_bits(u_arr, cl_diff_s, gate_r001))
        kg_mean, kg_se = _mean_and_se(kg_per)
        kg_r001_mean, kg_r001_se = _mean_and_se(kg_r001_per)
        kc_mean, kc_se = _mean_and_se(kc_per)
        kc_r001_mean, kc_r001_se = _mean_and_se(kc_r001_per)
        out["eps_res_cutoff"] = DEFAULT_EPS_RES_CUTOFF
        out["K_global"] = kg_mean
        out["K_global_per_set"] = kg_per
        out["K_global_se_3set"] = kg_se
        out["K_cluster"] = kc_mean
        out["K_cluster_per_set"] = kc_per
        out["K_cluster_se_3set"] = kc_se
        out["K_reuse_decomposed"] = kg_mean + kc_mean
        out["K_global_res001"] = kg_r001_mean
        out["K_global_res001_se_3set"] = kg_r001_se
        out["K_cluster_res001"] = kc_r001_mean
        out["K_cluster_res001_se_3set"] = kc_r001_se
        out["K_reuse_decomposed_res001"] = kg_r001_mean + kc_r001_mean
    return out


def run_disjoint_mask_7pass(
    corpus: ClosedLoopCorpus,
    cfg: PrequentialConfig,
    *,
    reserved_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    f_holdout_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    device: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Table 5.3 disjoint_mask_7pass estimator on one continuous warm-started trajectory."""
    t_mode, c_mode, struct_mode, is_deranged, cond_seq, d_mode = _resolve_target_and_condition(cfg)
    if t_mode == "joint_seq_3di":
        return run_joint_seq_3di_prequential(
            corpus,
            cfg,
            estimator="disjoint_mask_7pass",
            reserved_corpus=reserved_corpus,
            f_holdout_corpus=f_holdout_corpus,
            device=device,
        )
    if t_mode in ("burial", "ca_dist_profile"):
        return run_subordinate_prequential(
            corpus,
            cfg,
            estimator="disjoint_mask_7pass",
            reserved_corpus=reserved_corpus,
            f_holdout_corpus=f_holdout_corpus,
            device=device,
        )
    dev = torch.device(device)
    canon = canonicalize_objective(cfg.objective)
    eff_adamw_lr, eff_muon_lr = _resolve_prequential_lrs(cfg)
    stream, res_sets, donor_stream, donor_res_list = _split_stream_and_reserved(
        corpus, cfg, reserved_corpus=reserved_corpus
    )
    if f_holdout_corpus is not None:
        raw_f = [f_holdout_corpus] if isinstance(f_holdout_corpus, ClosedLoopCorpus) else list(f_holdout_corpus)
        f_sets: list[ClosedLoopCorpus] | None = [
            f.as_struct_3di_target(
                condition_on_seq=cond_seq,
                allow_synthetic_ca_quantization=bool(cfg.allow_synthetic_ca_quantization),
            )
            if t_mode == "struct_3di"
            else (
                f.ensure_struct_3di(allow_synthetic_ca_quantization=bool(cfg.allow_synthetic_ca_quantization))
                if struct_mode == "discrete_3di"
                else f
            )
            for f in raw_f
        ]
    else:
        f_sets = None

    d_stream_total = int(stream.total_tokens)
    base_batch_tokens = _resolve_batch_tokens(d_stream_total, cfg.batch_tokens)

    edges = _build_geometric_chunk_edges(
        stream.lengths,
        n_chunks=int(cfg.n_chunks),
        min_first_tokens=int(cfg.min_first_chunk_tokens),
    )
    chunks = [np.arange(int(edges[k]), int(edges[k + 1]), dtype=np.int64) for k in range(edges.size - 1)]

    ev_mode = "ar" if canon == "ar" else "7pass"
    eff_ev_bs = min(int(cfg.eval_batch_size), default_micro_batch_seqs(cfg.n_layers))
    raw_model, wrapped = _make_probe_model(cfg, dev)
    opt = build_closed_loop_optimizer(
        wrapped,
        optimizer_name=cfg.optimizer,
        peak_lr=eff_adamw_lr,
        muon_lr=eff_muon_lr,
        weight_decay=cfg.weight_decay,
        device=dev,
    )

    chunk_records: list[dict[str, Any]] = []
    chunk_per_seq: list[tuple[np.ndarray, np.ndarray]] = []
    chunk_token_spans: list[float] = []
    u_mid_points: list[float] = []
    l_chunk_points: list[float] = []
    lf_chunk_cal_per_set: list[list[float]] = []
    lh_chunk_cal_per_set: list[list[float]] = []
    cum_tokens = 0
    step_cursor = 0
    cur_tau_star = 1.0
    start_chunk = 0

    ckpt_7p = _load_prequential_checkpoint(cfg.checkpoint_path, expected_tag="disjoint_mask_7pass")
    if (
        ckpt_7p is not None
        and int(ckpt_7p.get("n_chunks_total", -1)) == len(chunks)
        and int(ckpt_7p.get("d_stream_total", -1)) == int(d_stream_total)
    ):
        raw_model.load_state_dict(ckpt_7p["model_state"])
        if dist.is_available() and dist.is_initialized():
            for p in raw_model.parameters():
                dist.broadcast(p.data, src=0)
        _load_opt_state_to_device(opt, ckpt_7p.get("optimizer_state"), dev)
        start_chunk = int(ckpt_7p.get("next_chunk_idx", 0))
        cum_tokens = int(ckpt_7p["cum_tokens"])
        step_cursor = int(ckpt_7p["step_cursor"])
        cur_tau_star = float(ckpt_7p["cur_tau_star"])
        prev_res_l_cal_per_set = list(ckpt_7p["prev_res_l_cal_per_set"])
        chunk_records = list(ckpt_7p["chunk_records"])
        chunk_per_seq = [
            (np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
            for a, b in ckpt_7p["chunk_per_seq"]
        ]
        chunk_token_spans = list(ckpt_7p["chunk_token_spans"])
        u_mid_points = list(ckpt_7p["u_mid_points"])
        l_chunk_points = list(ckpt_7p["l_chunk_points"])
        lf_chunk_cal_per_set = [list(x) for x in ckpt_7p["lf_chunk_cal_per_set"]]
        lh_chunk_cal_per_set = [list(x) for x in ckpt_7p["lh_chunk_cal_per_set"]]
    else:
        ev_res_init = evaluate_holdout_sets_nll(
            wrapped,
            res_sets,
            objective=canon,
            eval_mode=ev_mode,
            batch_size=eff_ev_bs,
            precision=cfg.precision,
            eval_seed=cfg.seed + 777,
            donor_indices_list=donor_res_list,
            active_3d=(struct_mode != "none"),
            eval_temperature_calibration=True,
        )
        prev_res_l_cal_per_set = list(ev_res_init["L_cal_per_set"])

    for k in range(start_chunk, len(chunks)):
        c_idx = chunks[k]
        c_sub = stream.subset(c_idx)
        d_sub = (
            build_deranged_3d_indices(c_sub.lengths, c_sub.cluster_ids, seed=cfg.seed + 300 + k)
            if is_deranged
            else None
        )
        chunk_eval_tau = float(cur_tau_star)
        ev_c = evaluate_holdout_sets_nll(
            wrapped,
            [c_sub],
            objective=canon,
            eval_mode=ev_mode,
            batch_size=eff_ev_bs,
            precision=cfg.precision,
            eval_seed=cfg.seed + 900 + k,
            donor_indices_list=[d_sub] if d_sub is not None else None,
            active_3d=(struct_mode != "none"),
            eval_temperature_calibration=False,
            return_per_sequence=True,
            temperature=chunk_eval_tau,
        )
        ev_fk = (
            evaluate_holdout_sets_nll(
                wrapped,
                f_sets,
                objective=canon,
                eval_mode=ev_mode,
                batch_size=eff_ev_bs,
                precision=cfg.precision,
                eval_seed=cfg.seed + 888,
                active_3d=(struct_mode != "none"),
                eval_temperature_calibration=True,
                temperature=chunk_eval_tau,
            )
            if f_sets is not None
            else None
        )
        lh_chunk_cal_per_set.append(list(prev_res_l_cal_per_set))
        if ev_fk is not None:
            lf_chunk_cal_per_set.append(list(ev_fk["L_cal_per_set"]))
        c_toks = int(c_sub.total_tokens)
        l_ck = float(ev_c["loss_bits_per_res"])
        u_left = float(cum_tokens)
        u_mid = u_left + 0.5 * float(c_toks)
        cum_tokens += c_toks

        chunk_token_spans.append(float(c_toks))
        u_mid_points.append(u_mid)
        l_chunk_points.append(l_ck)
        chunk_per_seq.append((c_sub.lengths.astype(np.float64), np.asarray(ev_c["per_sequence_bits_per_res"], dtype=np.float64)))

        prefix_idx = np.arange(0, int(edges[k + 1]), dtype=np.int64)
        eff_batch = min(base_batch_tokens, max(256, cum_tokens // 4 if cum_tokens >= 1024 else cum_tokens))
        is_final_chunk = k == (len(chunks) - 1)
        target_steps, eff_eval, eff_min = _compute_chunk_step_budget(
            cum_tokens,
            c_toks,
            eff_batch,
            is_final_chunk=is_final_chunk,
            cfg=cfg,
        )

        pre_replay_state = {key: val.detach().cpu().clone() for key, val in raw_model.state_dict().items()}
        pre_replay_opt_state = _clone_opt_state_cpu(opt)
        tr = _train_steps_on_subset(
            wrapped,
            opt,
            stream,
            prefix_idx,
            n_steps=target_steps,
            batch_tokens=eff_batch,
            cfg=cfg,
            device=dev,
            donor_3d=donor_stream,
            step_offset=step_cursor,
            warmup_steps=min(20, max(2, target_steps // 5)),
            res_corpora=res_sets,
            donor_res_list=donor_res_list,
            eval_every=eff_eval,
            plateau_tol=cfg.chunk_plateau_tol,
            min_steps=eff_min,
            track_best_cal=True,
            cooldown_fraction=cfg.cooldown_fraction,
            plateau_consecutive=cfg.plateau_consecutive,
        )
        if tr["best_state"] is not None:
            raw_model.load_state_dict(tr["best_state"])
            _load_opt_state_to_device(opt, tr.get("best_opt_state"), dev)
            cur_tau_star = float(tr["best_tau_star"])
            if tr["best_cal_per_set"] is not None:
                prev_res_l_cal_per_set = list(tr["best_cal_per_set"])
            used_best_cal = True
        else:
            raw_model.load_state_dict(pre_replay_state)
            _load_opt_state_to_device(opt, pre_replay_opt_state, dev)
            used_best_cal = False
        if dist.is_available() and dist.is_initialized():
            for p in raw_model.parameters():
                dist.broadcast(p.data, src=0)
        if not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0:
            f_str = f" L_F_cal={ev_fk['L_cal']:.4f}" if ev_fk is not None else ""
            print(
                f"[prequential:7pass] chunk {k + 1}/{len(chunks)} u={int(round(u_left)):,}..{cum_tokens:,} "
                f"L_chunk={l_ck:.4f}{f_str} (tau={chunk_eval_tau:.3f}) replay_steps={tr['steps_run']} "
                f"best_L_cal={tr['best_cal_loss'] if used_best_cal else float('nan'):.4f} "
                f"best_tau={cur_tau_star:.3f}",
                flush=True,
            )
        step_cursor += int(tr["steps_run"])
        lh_k_mean = float(np.mean(lh_chunk_cal_per_set[-1]))
        chunk_rec: dict[str, Any] = {
            "chunk_index": k,
            "u_start_tokens": int(round(u_left)),
            "u_mid_tokens": float(u_mid),
            "chunk_tokens": c_toks,
            "cumulative_tokens": cum_tokens,
            "replay_steps": int(tr["steps_run"]),
            "chunk_eval_tau": chunk_eval_tau,
            "L_chunk_bits_per_res": l_ck,
            "L_H_cal_bits_per_res": lh_k_mean,
            "L_H_cal_bits_per_res_per_set": list(lh_chunk_cal_per_set[-1]),
            "replay_best_L_res": float(tr["best_loss"]) if used_best_cal else None,
            "replay_best_L_cal": float(tr["best_cal_loss"]) if used_best_cal else None,
            "replay_best_delta_cal": float(tr["best_delta_cal"]) if used_best_cal else None,
            "replay_best_tau_star": float(tr["best_tau_star"]) if used_best_cal else None,
        }
        if ev_fk is not None:
            chunk_rec["L_F_cal_bits_per_res"] = float(ev_fk["L_cal"])
            chunk_rec["L_F_cal_bits_per_res_per_set"] = list(ev_fk["L_cal_per_set"])
            chunk_rec["delta_h_cluster_cal"] = float(ev_fk["L_cal"]) - lh_k_mean
        chunk_records.append(chunk_rec)
        _save_prequential_checkpoint(
            cfg.checkpoint_path,
            {
                "checkpoint_tag": "disjoint_mask_7pass",
                "n_chunks_total": len(chunks),
                "d_stream_total": int(d_stream_total),
                "next_chunk_idx": k + 1,
                "model_state": {mk: mv.detach().cpu().clone() for mk, mv in raw_model.state_dict().items()},
                "optimizer_state": _clone_opt_state_cpu(opt),
                "cum_tokens": int(cum_tokens),
                "step_cursor": int(step_cursor),
                "cur_tau_star": float(cur_tau_star),
                "prev_res_l_cal_per_set": list(prev_res_l_cal_per_set),
                "chunk_records": chunk_records,
                "chunk_per_seq": chunk_per_seq,
                "chunk_token_spans": chunk_token_spans,
                "u_mid_points": u_mid_points,
                "l_chunk_points": l_chunk_points,
                "lf_chunk_cal_per_set": lf_chunk_cal_per_set,
                "lh_chunk_cal_per_set": lh_chunk_cal_per_set,
            },
        )

    ev_final_raw = evaluate_holdout_sets_nll(
        wrapped,
        res_sets,
        objective=canon,
        eval_mode=ev_mode,
        batch_size=eff_ev_bs,
        precision=cfg.precision,
        eval_seed=cfg.seed + 777,
        donor_indices_list=donor_res_list,
        active_3d=(struct_mode != "none"),
        eval_temperature_calibration=True,
        return_per_sequence=True,
    )
    if abs(cur_tau_star - 1.0) > 1e-4:
        ev_final_scored = evaluate_holdout_sets_nll(
            wrapped,
            res_sets,
            objective=canon,
            eval_mode=ev_mode,
            batch_size=eff_ev_bs,
            precision=cfg.precision,
            eval_seed=cfg.seed + 777,
            donor_indices_list=donor_res_list,
            active_3d=(struct_mode != "none"),
            eval_temperature_calibration=False,
            return_per_sequence=True,
            temperature=cur_tau_star,
        )
    else:
        ev_final_scored = ev_final_raw

    l_d = float(ev_final_scored["loss_bits_per_res"])
    l_d_per_set = list(ev_final_scored["loss_bits_per_res_per_set"])
    l_d_se_3set = float(ev_final_scored["loss_bits_per_res_se_3set"])
    d_total = cum_tokens

    spans_arr = np.asarray(chunk_token_spans, dtype=np.float64)
    u_nodes = np.concatenate([[0.0], np.cumsum(spans_arr)])
    l_ck_arr = np.asarray(l_chunk_points, dtype=np.float64)
    lh_mat = np.asarray(lh_chunk_cal_per_set, dtype=np.float64)  # [n_chunks, n_res_sets]
    lh_fin_per = list(ev_final_raw["L_cal_per_set"])

    # Primary K_reuse via nodal trapezoidal quadrature on (u_0..u_K = D) so K_reuse == K_global + K_cluster closes
    # to machine precision while eliminating the 2x left-endpoint geometric tail bias.
    k_per_set: list[float] = []
    k_left_per_set: list[float] = []
    for s_i in range(len(res_sets)):
        lh_nodes_s = np.append(lh_mat[:, s_i], float(lh_fin_per[s_i]))
        lh_diff_nodes = lh_nodes_s - float(lh_fin_per[s_i])
        g_0 = lh_diff_nodes > 0.0
        k_per_set.append(_integrate_trapezoidal_gated_bits(u_nodes, lh_diff_nodes, g_0))
        lh_diff_left = lh_mat[:, s_i] - float(lh_fin_per[s_i])
        k_left_per_set.append(float(np.sum(spans_arr * np.where(lh_diff_left > 0.0, lh_diff_left, 0.0))))
    k_reuse_bits, k_se_3set = _mean_and_se(k_per_set)
    k_left_bits, k_left_se_3set = _mean_and_se(k_left_per_set)

    # Diagnostic raw stream-chunk excess integral (sum_k Delta_u_k * max(0, L_chunk_k - L_D))
    k_stream_per_set = [
        float(np.sum(spans_arr * np.maximum(0.0, l_ck_arr - float(l_ds))))
        for l_ds in l_d_per_set
    ]
    k_stream_bits, k_stream_se_3set = _mean_and_se(k_stream_per_set)

    u_mid_grid = np.asarray([0.0] + u_mid_points + [float(d_total)], dtype=np.float64)
    k_mid_trap_per_set = [
        _integrate_trapezoidal_bits(
            u_mid_grid,
            np.asarray([H_0] + l_chunk_points + [float(l_ds)], dtype=np.float64),
            float(l_ds),
        )
        for l_ds in l_d_per_set
    ]
    k_mid_trap, _ = _mean_and_se(k_mid_trap_per_set)

    rng_b = np.random.Generator(np.random.PCG64(cfg.seed + 606))
    res_lens = res_sets[0].lengths.astype(np.float64)
    res_ps = np.asarray(ev_final_scored["per_sequence_bits_per_res_list"][0], dtype=np.float64)
    boot_vals = np.empty(int(cfg.n_bootstrap), dtype=np.float64)
    for b in range(int(cfg.n_bootstrap)):
        p_res = rng_b.integers(0, res_ps.size, size=res_ps.size)
        l_d_b = float(np.sum(res_lens[p_res] * res_ps[p_res]) / max(1.0, float(np.sum(res_lens[p_res]))))
        l_pts_b = np.empty(len(chunk_per_seq), dtype=np.float64)
        for c_i, (c_len, c_ps) in enumerate(chunk_per_seq):
            p_c = rng_b.integers(0, c_ps.size, size=c_ps.size)
            l_pts_b[c_i] = float(np.sum(c_len[p_c] * c_ps[p_c]) / max(1.0, float(np.sum(c_len[p_c]))))
        boot_vals[b] = float(np.sum(spans_arr * np.maximum(0.0, l_pts_b - l_d_b)))

    out: dict[str, Any] = {
        "estimator": "disjoint_mask_7pass",
        "objective": canon,
        "target_mode": t_mode,
        "condition_mode": c_mode,
        "deranged_mode": d_mode,
        "mode_3d": cfg.mode_3d,
        "struct_mode": struct_mode,
        "n_layers": int(cfg.n_layers),
        "D_tokens": int(d_total),
        "n_stream_sequences": int(stream.n_sequences),
        "n_reserved_sequences": int(sum(r.n_sequences for r in res_sets)),
        "n_holdout_sets": len(res_sets),
        "external_reserved": reserved_corpus is not None,
        "H_0": H_0,
        "H_0_empirical": compute_empirical_unigram_entropy_bits(stream.tokens_flat, vocab_size=VOCAB_AA),
        "L_D": l_d,
        "L_D_raw": float(ev_final_raw["loss_bits_per_res"]),
        "L_D_per_set": l_d_per_set,
        "L_D_se_3set": l_d_se_3set,
        "L_D_cal": float(ev_final_raw["L_cal"]),
        "L_D_cal_per_set": list(ev_final_raw["L_cal_per_set"]),
        "tau_star_final": float(cur_tau_star),
        "delta_cal_final": float(ev_final_raw["delta_cal"]),
        "delta_cal_per_set": list(ev_final_raw["delta_cal_per_set"]),
        "K_reuse": float(k_reuse_bits),
        "K_reuse_per_set": k_per_set,
        "K_reuse_se_3set": k_se_3set,
        "K_reuse_se": float(np.std(boot_vals, ddof=1)) if cfg.n_bootstrap > 1 else 0.0,
        "K_reuse_bits_per_res": float(k_reuse_bits) / float(max(1, d_total)),
        "K_reuse_left_riemann": float(k_left_bits),
        "K_reuse_left_riemann_per_set": k_left_per_set,
        "K_reuse_left_riemann_se_3set": float(k_left_se_3set),
        "K_reuse_stream_chunks": float(k_stream_bits),
        "K_reuse_stream_chunks_per_set": k_stream_per_set,
        "K_reuse_stream_chunks_se_3set": float(k_stream_se_3set),
        "K_reuse_midpoint_trapezoid": float(k_mid_trap),
        "chunks": chunk_records,
    }
    if f_sets is not None:
        ev_f = evaluate_holdout_sets_nll(
            wrapped,
            f_sets,
            objective=canon,
            eval_mode=ev_mode,
            batch_size=eff_ev_bs,
            precision=cfg.precision,
            eval_seed=cfg.seed + 888,
            active_3d=(struct_mode != "none"),
            eval_temperature_calibration=True,
        )
        out["L_F"] = float(ev_f["loss_bits_per_res"])
        out["L_F_per_set"] = list(ev_f["loss_bits_per_res_per_set"])
        out["L_F_se_3set"] = float(ev_f["loss_bits_per_res_se_3set"])
        out["L_F_cal"] = float(ev_f["L_cal"])
        out["L_F_cal_per_set"] = list(ev_f["L_cal_per_set"])
        out["delta_h_global"] = H_0 - float(ev_f["loss_bits_per_res"])
        out["delta_h_global_cal"] = H_0 - float(ev_f["L_cal"])
        out["delta_h_cluster_cal"] = float(ev_f["L_cal"]) - float(ev_final_raw["L_cal"])

        # Single-trajectory nodal trapezoidal algebraic closure: K_global + K_cluster == K_reuse to 1e-12 bits
        n_f_sets_7 = len(f_sets)
        n_pair_7 = min(n_f_sets_7, len(res_sets))
        lf_fin_per = list(ev_f["L_cal_per_set"])
        lf_mat = np.asarray(lf_chunk_cal_per_set, dtype=np.float64)  # [n_chunks, n_f_sets]

        kg_per_7: list[float] = []
        kc_per_7: list[float] = []
        kg_r001_per_7: list[float] = []
        kc_r001_per_7: list[float] = []
        for s_i in range(n_pair_7):
            lh_nodes_s = np.append(lh_mat[:, s_i], float(lh_fin_per[s_i]))
            lf_nodes_s = np.append(lf_mat[:, s_i], float(lf_fin_per[s_i]))
            lh_diff_nodes = lh_nodes_s - float(lh_fin_per[s_i])
            lf_diff_nodes = lf_nodes_s - float(lf_fin_per[s_i])
            cl_diff_nodes = lh_diff_nodes - lf_diff_nodes  # == dh_cluster(D) - dh_cluster(u_k) identically
            g_0 = lh_diff_nodes > 0.0
            g_r001 = lh_diff_nodes > DEFAULT_EPS_RES_CUTOFF
            kg_per_7.append(_integrate_trapezoidal_gated_bits(u_nodes, lf_diff_nodes, g_0))
            kc_per_7.append(_integrate_trapezoidal_gated_bits(u_nodes, cl_diff_nodes, g_0))
            kg_r001_per_7.append(_integrate_trapezoidal_gated_bits(u_nodes, lf_diff_nodes, g_r001))
            kc_r001_per_7.append(_integrate_trapezoidal_gated_bits(u_nodes, cl_diff_nodes, g_r001))

        kg_m7, kg_se7 = _mean_and_se(kg_per_7)
        kg_r001_m7, kg_r001_se7 = _mean_and_se(kg_r001_per_7)
        kc_m7, kc_se7 = _mean_and_se(kc_per_7)
        kc_r001_m7, kc_r001_se7 = _mean_and_se(kc_r001_per_7)
        out["eps_res_cutoff"] = DEFAULT_EPS_RES_CUTOFF
        out["K_global"] = kg_m7
        out["K_global_per_set"] = kg_per_7
        out["K_global_se_3set"] = kg_se7
        out["K_cluster"] = kc_m7
        out["K_cluster_per_set"] = kc_per_7
        out["K_cluster_se_3set"] = kc_se7
        out["K_reuse_decomposed"] = kg_m7 + kc_m7
        out["K_global_res001"] = kg_r001_m7
        out["K_global_res001_se_3set"] = kg_r001_se7
        out["K_cluster_res001"] = kc_r001_m7
        out["K_cluster_res001_se_3set"] = kc_r001_se7
        out["K_reuse_decomposed_res001"] = kg_r001_m7 + kc_r001_m7
    return out


def run_single_pass_online(
    corpus: ClosedLoopCorpus,
    cfg: PrequentialConfig,
    *,
    reserved_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    device: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Table 5.3 single_pass_online lower-bound estimator (E <= 1 pre-update step losses)."""
    t_mode, c_mode, struct_mode, is_deranged, _, d_mode = _resolve_target_and_condition(cfg)
    if t_mode == "joint_seq_3di":
        return run_joint_seq_3di_prequential(
            corpus,
            cfg,
            estimator="single_pass_online",
            reserved_corpus=reserved_corpus,
            device=device,
        )
    if t_mode in ("burial", "ca_dist_profile"):
        return run_subordinate_prequential(
            corpus,
            cfg,
            estimator="single_pass_online",
            reserved_corpus=reserved_corpus,
            device=device,
        )
    dev = torch.device(device)
    canon = canonicalize_objective(cfg.objective)
    eff_adamw_lr, eff_muon_lr = _resolve_prequential_lrs(cfg)
    stream, res_sets, donor_stream, donor_res_list = _split_stream_and_reserved(
        corpus, cfg, reserved_corpus=reserved_corpus
    )

    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1
    ac_ctx = _autocast_ctx(dev, cfg.precision)

    raw_model, wrapped = _make_probe_model(cfg, dev)
    opt = build_closed_loop_optimizer(
        wrapped,
        optimizer_name=cfg.optimizer,
        peak_lr=eff_adamw_lr,
        muon_lr=eff_muon_lr,
        weight_decay=cfg.weight_decay,
        device=dev,
    )

    eff_batch = _resolve_batch_tokens(stream.total_tokens, cfg.batch_tokens)
    batches = build_token_budgeted_batches(
        stream.lengths, target_tokens=eff_batch, seed=cfg.seed + 303, epoch=0
    )
    gen = torch.Generator(device=dev)
    step_losses: list[float] = []
    step_tokens: list[int] = []
    wrapped.train()

    for s_idx, b_indices in enumerate(batches):
        my_idx = b_indices[rank::world]
        lr_scale = min(1.0, float(s_idx + 1) / 20.0)
        set_optimizer_lr(opt, eff_adamw_lr * lr_scale, peak_lr=eff_adamw_lr)
        for g in opt.param_groups:
            if g.get("use_muon", False):
                g["lr"] = eff_muon_lr * lr_scale
        opt.zero_grad(set_to_none=True)

        total_b_toks = int(stream.lengths[b_indices].sum())
        total_b_denom = expected_loss_tokens_for_lengths(stream.lengths[b_indices], canon)
        local_loss_bpr_num = torch.zeros((), dtype=torch.float64, device=dev)
        local_denom = torch.zeros((), dtype=torch.float64, device=dev)
        if my_idx.size > 0:
            mb = max(1, min(int(cfg.micro_batch_seqs), default_micro_batch_seqs(cfg.n_layers)))
            mb_chunks = [my_idx[s : s + mb] for s in range(0, my_idx.size, mb)]
            for c_i, c_idx in enumerate(mb_chunks):
                is_last = c_i == (len(mb_chunks) - 1)
                toks, lens, ca, cm, s3di = stream.collate_batch_with_3di(c_idx, device=dev, donor_indices_3d=donor_stream)
                cseq = stream.collate_cond_seq(c_idx, device=dev)
                gen.manual_seed(cfg.seed + 2027 * (s_idx + 1) + 17 * rank + c_i)
                batch = prepare_closed_loop_batch(toks, lens, canon, ca_coords=ca, coord_mask=cm, struct_3di=s3di, generator=gen)
                w = micro_batch_loss_weight(batch, total_b_denom, world, lengths_np=stream.lengths[c_idx])
                c_denom_t = batch.loss_mask.sum(dtype=torch.float64) if canon == "mlm_15" else lens.sum(dtype=torch.float64)
                with _ddp_sync_ctx(wrapped, is_last):
                    with ac_ctx:
                        logits = wrapped(
                            batch.input_ids,
                            batch.attention_mask,
                            ca_coords=batch.ca_coords,
                            coord_mask=batch.coord_mask,
                            struct_3di=batch.struct_3di,
                            cond_seq_ids=cseq,
                        )
                        loss_nats = compute_closed_loop_loss(logits, batch)
                    (loss_nats * w).backward()
                local_loss_bpr_num = local_loss_bpr_num + (loss_nats.detach().to(torch.float64) / LN2) * c_denom_t
                local_denom = local_denom + c_denom_t
        else:
            toks, lens, ca, cm, s3di = stream.collate_batch_with_3di(b_indices[:1], device=dev, donor_indices_3d=donor_stream)
            cseq = stream.collate_cond_seq(b_indices[:1], device=dev)
            batch = prepare_closed_loop_batch(toks, lens, canon, ca_coords=ca, coord_mask=cm, struct_3di=s3di)
            with ac_ctx:
                logits = wrapped(
                    batch.input_ids,
                    batch.attention_mask,
                    ca_coords=batch.ca_coords,
                    coord_mask=batch.coord_mask,
                    struct_3di=batch.struct_3di,
                    cond_seq_ids=cseq,
                )
                loss_nats = compute_closed_loop_loss(logits, batch) * 0.0
            loss_nats.backward()

        t_red = torch.stack([local_loss_bpr_num, local_denom])
        if is_dist:
            dist.all_reduce(t_red, op=dist.ReduceOp.SUM)
        step_bpr = float(t_red[0].item()) / max(1.0, float(t_red[1].item()))

        step_losses.append(step_bpr)
        step_tokens.append(total_b_toks)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()

    ev_mode = "ar" if canon == "ar" else "7pass"
    ev_end = evaluate_holdout_sets_nll(
        wrapped,
        res_sets,
        objective=canon,
        eval_mode=ev_mode,
        batch_size=cfg.eval_batch_size,
        precision=cfg.precision,
        eval_seed=cfg.seed + 777,
        donor_indices_list=donor_res_list,
        active_3d=(struct_mode != "none"),
        eval_temperature_calibration=True,
    )
    l_d = float(ev_end["loss_bits_per_res"])
    l_d_per_set = list(ev_end["loss_bits_per_res_per_set"])
    d_total = int(sum(step_tokens))
    k_per_set = [float(sum(t * max(0.0, l_s - l_ds) for t, l_s in zip(step_tokens, step_losses))) for l_ds in l_d_per_set]
    k_lb, k_se_3set = _mean_and_se(k_per_set)

    return {
        "estimator": "single_pass_online",
        "objective": canon,
        "target_mode": t_mode,
        "condition_mode": c_mode,
        "deranged_mode": d_mode,
        "mode_3d": cfg.mode_3d,
        "struct_mode": struct_mode,
        "n_layers": int(cfg.n_layers),
        "D_tokens": d_total,
        "n_holdout_sets": len(res_sets),
        "external_reserved": reserved_corpus is not None,
        "H_0": H_0,
        "H_0_empirical": compute_empirical_unigram_entropy_bits(stream.tokens_flat, vocab_size=VOCAB_AA),
        "L_D": l_d,
        "L_D_per_set": l_d_per_set,
        "L_D_se_3set": float(ev_end["loss_bits_per_res_se_3set"]),
        "K_reuse": k_lb,
        "K_reuse_per_set": k_per_set,
        "K_reuse_se_3set": k_se_3set,
        "K_reuse_bits_per_res": k_lb / float(max(1, d_total)),
    }


@torch.no_grad()
def _eval_joint_seq_3di_sets(
    model: nn.Module,
    corpora: Sequence[ClosedLoopCorpus],
    *,
    objective: str,
    batch_size: int,
    precision: str,
    eval_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate dual-head (S, X_3di) per-residue cross-entropy in bits via 7-pass disjoint masking or AR (DDP-safe)."""
    import torch.nn.functional as F

    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()
    canon = canonicalize_objective(objective)
    ac_ctx = _autocast_ctx(device, precision)
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1
    seq_losses: list[float] = []
    s3di_losses: list[float] = []
    tot_losses: list[float] = []
    try:
        for s_idx, corp in enumerate(corpora):
            order_idx = np.argsort(corp.lengths, kind="mergesort")
            batches = [order_idx[st : st + batch_size] for st in range(0, corp.n_sequences, batch_size)]
            seq_bits_sum = 0.0
            seq_cnt_sum = 0.0
            s3di_bits_sum = 0.0
            s3di_cnt_sum = 0.0
            for b_i in range(rank, len(batches), world):
                idx_arr = batches[b_i]
                toks, lens, _, _, s3di = corp.collate_batch_with_3di(idx_arr, device=device)
                assert s3di is not None
                _, max_len = toks.shape
                pos = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
                valid = pos < lens.unsqueeze(1)
                valid_s = valid & (toks < VOCAB_AA)
                valid_x = valid & (s3di < VOCAB_AA)
                if canon == "ar":
                    b_s = prepare_closed_loop_batch(toks, lens, "ar")
                    b_x = prepare_closed_loop_batch(s3di, lens, "ar")
                    with ac_ctx:
                        lg_s, lg_x = raw_model.forward_joint(b_s.input_ids, b_x.input_ids, valid)
                    ce_s = F.cross_entropy(
                        lg_s.transpose(1, 2),
                        torch.where(b_s.loss_mask, b_s.targets, torch.zeros_like(b_s.targets)),
                        reduction="none",
                    ) / LN2
                    ce_x = F.cross_entropy(
                        lg_x.transpose(1, 2),
                        torch.where(b_x.loss_mask, b_x.targets, torch.zeros_like(b_x.targets)),
                        reduction="none",
                    ) / LN2
                    seq_bits_sum += float(torch.where(b_s.loss_mask, ce_s, torch.zeros_like(ce_s)).sum().item())
                    seq_cnt_sum += float(b_s.loss_mask.sum().item())
                    s3di_bits_sum += float(torch.where(b_x.loss_mask, ce_x, torch.zeros_like(ce_x)).sum().item())
                    s3di_cnt_sum += float(b_x.loss_mask.sum().item())
                else:
                    groups_np = compute_disjoint_mask_groups(
                        idx_arr, corp.lengths[idx_arr], max_len, n_groups=DISJOINT_PASSES, seed=eval_seed + 10007 * s_idx
                    )
                    groups_t = torch.from_numpy(groups_np).to(device=device, dtype=torch.long)
                    base_s = torch.where(valid_s, toks, torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID))
                    base_x = torch.where(valid_x, s3di, torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID))
                    for g in range(DISJOINT_PASSES):
                        ms = (groups_t == g) & valid_s
                        mx = (groups_t == g) & valid_x
                        if not (bool(ms.any()) or bool(mx.any())):
                            continue
                        inp_s = torch.where(ms, SPECIAL_TOKEN_ID, base_s)
                        inp_x = torch.where(mx, SPECIAL_TOKEN_ID, base_x)
                        with ac_ctx:
                            lg_s, lg_x = raw_model.forward_joint(inp_s, inp_x, valid)
                        ce_s = F.cross_entropy(
                            lg_s.transpose(1, 2),
                            torch.where(ms, toks, torch.zeros_like(toks)),
                            reduction="none",
                        ) / LN2
                        ce_x = F.cross_entropy(
                            lg_x.transpose(1, 2),
                            torch.where(mx, s3di, torch.zeros_like(s3di)),
                            reduction="none",
                        ) / LN2
                        seq_bits_sum += float(torch.where(ms, ce_s, torch.zeros_like(ce_s)).sum().item())
                        seq_cnt_sum += float(ms.sum().item())
                        s3di_bits_sum += float(torch.where(mx, ce_x, torch.zeros_like(ce_x)).sum().item())
                        s3di_cnt_sum += float(mx.sum().item())
            if is_dist:
                red = torch.tensor([seq_bits_sum, seq_cnt_sum, s3di_bits_sum, s3di_cnt_sum], dtype=torch.float64, device=device)
                dist.all_reduce(red, op=dist.ReduceOp.SUM)
                seq_bits_sum, seq_cnt_sum, s3di_bits_sum, s3di_cnt_sum = [float(x) for x in red.tolist()]
            ls = seq_bits_sum / max(1.0, seq_cnt_sum)
            lx = s3di_bits_sum / max(1.0, s3di_cnt_sum)
            seq_losses.append(ls)
            s3di_losses.append(lx)
            tot_losses.append(ls + lx)
    finally:
        if was_training:
            raw_model.train()
    mean_s, se_s = _mean_and_se(seq_losses)
    mean_x, se_x = _mean_and_se(s3di_losses)
    mean_t, se_t = _mean_and_se(tot_losses)
    return {
        "L_seq": mean_s,
        "L_seq_per_set": seq_losses,
        "L_seq_se_3set": se_s,
        "L_struct_3di": mean_x,
        "L_struct_3di_per_set": s3di_losses,
        "L_struct_3di_se_3set": se_x,
        "L_total": mean_t,
        "L_total_per_set": tot_losses,
        "L_total_se_3set": se_t,
    }


def _train_prefix_with_val_guard(
    *,
    wrapped: nn.Module,
    raw_model: ProportionalTransformer,
    opt: torch.optim.Optimizer,
    stream: ClosedLoopCorpus,
    train_idx: np.ndarray,
    target_steps: int,
    eff_batch: int,
    eff_eval: int,
    eff_min: int,
    step_cursor: int,
    cfg: PrequentialConfig,
    eff_adamw_lr: float,
    eff_muon_lr: float,
    use_val_guard: bool,
    step_fn: Any,
    eval_fn: Any,
    overfit_tol: float,
    fixed_batches: list[np.ndarray] | None = None,
) -> tuple[int, float | None]:
    """DDP-safe prefix replay loop with 50% cosine cooldown, 4-epoch plateau check, and model+optimizer best restore."""
    is_dist = dist.is_available() and dist.is_initialized()
    dev = next(raw_model.parameters()).device
    sub_lens = stream.lengths[train_idx]
    sub_tokens = float(sub_lens.sum())
    steps_per_ep = max(1, int(math.ceil(sub_tokens / float(max(1, eff_batch)))))
    eff_eval_every = (
        max(2, min(int(eff_eval), 2 * steps_per_ep)) if (use_val_guard and int(eff_eval) > 0 and steps_per_ep < int(eff_eval))
        else (int(eff_eval) if use_val_guard else 0)
    )
    plateau_step_span = max(max(1, eff_eval_every), 4 * steps_per_ep)
    end_step = len(fixed_batches) if fixed_batches is not None else int(target_steps)
    warmup_st = min(20, max(2, end_step // 5))
    cd_frac = max(0.0, min(0.8, float(cfg.cooldown_fraction))) if use_val_guard else 0.0
    active_cd_start: int | None = (
        max(warmup_st + 1, int(round((1.0 - cd_frac) * float(end_step))))
        if (cd_frac > 0.0 and end_step >= 20)
        else None
    )
    active_cd_len = max(1, end_step - active_cd_start) if active_cd_start is not None else 1
    in_plateau_cd = False

    pre_state: dict[str, torch.Tensor] | None = (
        {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()} if use_val_guard else None
    )
    pre_opt_state: dict[str, Any] | None = _clone_opt_state_cpu(opt) if use_val_guard else None
    best_val: float = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_opt_state: dict[str, Any] | None = None
    prev_val: float | None = None
    last_plat_step: int | None = None
    consec_plat = 0

    b_cursor = 0
    ep_i = 0
    batches_ep: list[np.ndarray] = list(fixed_batches) if fixed_batches is not None else []
    wrapped.train()
    st = 0
    while st < end_step:
        st += 1
        if b_cursor >= len(batches_ep):
            loc_b = build_token_budgeted_batches(
                sub_lens, target_tokens=eff_batch, seed=cfg.seed + 101 + step_cursor, epoch=ep_i
            )
            batches_ep = [train_idx[b] for b in loc_b]
            ep_i += 1
            b_cursor = 0
        step_idx = batches_ep[b_cursor]
        b_cursor += 1
        cur_step = step_cursor + st
        if cur_step <= warmup_st:
            lr_scale = min(1.0, float(cur_step) / float(max(1, warmup_st)))
        elif active_cd_start is not None and st >= active_cd_start:
            prog = min(1.0, float(st - active_cd_start) / float(max(1, active_cd_len)))
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            lr_scale = 1.0
        set_optimizer_lr(opt, eff_adamw_lr * lr_scale, peak_lr=eff_adamw_lr)
        for g in opt.param_groups:
            if g.get("use_muon", False):
                g["lr"] = eff_muon_lr * lr_scale

        opt.zero_grad(set_to_none=True)
        step_fn(step_idx, cur_step)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()

        if use_val_guard and eff_eval_every > 0 and (st % eff_eval_every == 0 or st == end_step):
            val_loss = float(eval_fn())
            wrapped.train()
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                best_opt_state = _clone_opt_state_cpu(opt)
            in_cd_now = in_plateau_cd or (active_cd_start is not None and st >= active_cd_start)
            if in_cd_now and best_val < float("inf") and (val_loss - best_val) > float(overfit_tol):
                break
            if st >= int(eff_min) and not in_plateau_cd and (active_cd_start is None or st < active_cd_start):
                if last_plat_step is None:
                    prev_val = val_loss
                    last_plat_step = st
                elif (st - last_plat_step) >= plateau_step_span:
                    elapsed_epochs = max(1.0, float(st - last_plat_step) / float(max(1, steps_per_ep)))
                    if prev_val is not None and ((prev_val - val_loss) / elapsed_epochs) < float(cfg.chunk_plateau_tol):
                        consec_plat += 1
                    else:
                        consec_plat = 0
                    prev_val = val_loss
                    last_plat_step = st
                    if consec_plat >= max(1, int(cfg.plateau_consecutive)):
                        if cd_frac > 0.0 and st < end_step:
                            burst = max(eff_eval_every, int(round(cd_frac * float(st))))
                            active_cd_start = st
                            end_step = min(end_step, st + burst)
                            active_cd_len = max(1, end_step - active_cd_start)
                            in_plateau_cd = True
                        else:
                            break

    if use_val_guard:
        if best_state is not None:
            raw_model.load_state_dict(best_state)
            _load_opt_state_to_device(opt, best_opt_state, dev)
        elif pre_state is not None:
            raw_model.load_state_dict(pre_state)
            _load_opt_state_to_device(opt, pre_opt_state, dev)
        if is_dist and (best_state is not None or pre_state is not None):
            for p in raw_model.parameters():
                dist.broadcast(p.data, src=0)
    return st, (best_val if best_val < float("inf") else None)


def run_joint_seq_3di_prequential(
    corpus: ClosedLoopCorpus,
    cfg: PrequentialConfig,
    *,
    estimator: str = "disjoint_mask_7pass",
    reserved_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    f_holdout_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    device: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Dual-head joint (S, X_3di) prequential demand estimator measuring K(S, X) = K_seq + K_3di (DDP + val-guarded)."""
    dev = torch.device(device)
    canon = canonicalize_objective(cfg.objective)
    eff_adamw_lr, eff_muon_lr = _resolve_prequential_lrs(cfg)
    stream, res_sets, _, _ = _split_stream_and_reserved(corpus, cfg, reserved_corpus=reserved_corpus)
    d_total = int(stream.total_tokens)
    base_batch_tokens = _resolve_batch_tokens(d_total, cfg.batch_tokens)
    edges = _build_geometric_chunk_edges(
        stream.lengths, n_chunks=int(cfg.n_chunks), min_first_tokens=int(cfg.min_first_chunk_tokens)
    )
    chunks = [np.arange(int(edges[k]), int(edges[k + 1]), dtype=np.int64) for k in range(edges.size - 1)]

    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1
    raw_model, wrapped = _make_probe_model(cfg, dev, dual_head_3di=True)
    opt = build_closed_loop_optimizer(
        wrapped,
        optimizer_name=cfg.optimizer,
        peak_lr=eff_adamw_lr,
        muon_lr=eff_muon_lr,
        weight_decay=cfg.weight_decay,
        device=dev,
    )
    ac_ctx = _autocast_ctx(dev, cfg.precision)
    eff_ev_bs = min(int(cfg.eval_batch_size), default_micro_batch_seqs(cfg.n_layers))
    mb = max(1, min(int(cfg.micro_batch_seqs), default_micro_batch_seqs(cfg.n_layers)))
    gen = torch.Generator(device=dev)

    def _joint_step_fn(step_idx: np.ndarray, cur_step: int) -> None:
        total_step_denom = expected_loss_tokens_for_lengths(stream.lengths[step_idx], canon)
        my_idx = step_idx[rank::world]
        if my_idx.size > 0:
            mb_chunks = [my_idx[s : s + mb] for s in range(0, my_idx.size, mb)]
            for c_i, mb_i in enumerate(mb_chunks):
                is_last = c_i == (len(mb_chunks) - 1)
                toks, lens, _, _, s3di = stream.collate_batch_with_3di(mb_i, device=dev)
                assert s3di is not None
                # Synchronous dual-head masking: identical seed masks the exact same residue positions in S and 3Di
                mb_seed = cfg.seed + 1009 * cur_step + 37 * rank + c_i
                gen.manual_seed(mb_seed)
                b_s = prepare_closed_loop_batch(toks, lens, canon, generator=gen)
                gen.manual_seed(mb_seed)
                b_x = prepare_closed_loop_batch(s3di, lens, canon, generator=gen)
                w = micro_batch_loss_weight(b_s, total_step_denom, world, lengths_np=stream.lengths[mb_i])
                with _ddp_sync_ctx(wrapped, is_last):
                    with ac_ctx:
                        lg_s, lg_x = wrapped(
                            b_s.input_ids,
                            b_s.attention_mask,
                            joint_3di_input_ids=b_x.input_ids,
                            return_joint=True,
                        )
                        loss = (compute_closed_loop_loss(lg_s, b_s) + compute_closed_loop_loss(lg_x, b_x)) * w
                    loss.backward()
        else:
            toks, lens, _, _, s3di = stream.collate_batch_with_3di(step_idx[:1], device=dev)
            assert s3di is not None
            fb_seed = cfg.seed + 1009 * cur_step + 37 * rank
            gen.manual_seed(fb_seed)
            b_s = prepare_closed_loop_batch(toks, lens, canon, generator=gen)
            gen.manual_seed(fb_seed)
            b_x = prepare_closed_loop_batch(s3di, lens, canon, generator=gen)
            with ac_ctx:
                lg_s, lg_x = wrapped(
                    b_s.input_ids,
                    b_s.attention_mask,
                    joint_3di_input_ids=b_x.input_ids,
                    return_joint=True,
                )
                loss = (compute_closed_loop_loss(lg_s, b_s) + compute_closed_loop_loss(lg_x, b_x)) * 0.0
            loss.backward()

    def _joint_val_fn() -> float:
        ev_v = _eval_joint_seq_3di_sets(
            wrapped, res_sets, objective=canon, batch_size=eff_ev_bs, precision=cfg.precision, eval_seed=cfg.seed + 777, device=dev
        )
        return float(ev_v["L_total"])

    chunk_spans: list[float] = []
    l_seq_ck: list[float] = []
    l_3di_ck: list[float] = []
    l_seq_res_ck: list[list[float]] = []
    l_3di_res_ck: list[list[float]] = []
    chunk_records: list[dict[str, Any]] = []
    cum_tokens = 0
    step_cursor = 0
    start_chunk = 0
    ckpt_tag = f"joint_seq_3di:{estimator}"

    ckpt_j = _load_prequential_checkpoint(cfg.checkpoint_path, expected_tag=ckpt_tag)
    if (
        ckpt_j is not None
        and int(ckpt_j.get("n_chunks_total", -1)) == len(chunks)
        and int(ckpt_j.get("d_total", -1)) == int(d_total)
    ):
        raw_model.load_state_dict(ckpt_j["model_state"])
        if is_dist:
            for p in raw_model.parameters():
                dist.broadcast(p.data, src=0)
        _load_opt_state_to_device(opt, ckpt_j.get("optimizer_state"), dev)
        start_chunk = int(ckpt_j.get("next_chunk_idx", 0))
        chunk_spans = list(ckpt_j["chunk_spans"])
        l_seq_ck = list(ckpt_j["l_seq_ck"])
        l_3di_ck = list(ckpt_j["l_3di_ck"])
        l_seq_res_ck = [list(x) for x in ckpt_j.get("l_seq_res_ck", [])]
        l_3di_res_ck = [list(x) for x in ckpt_j.get("l_3di_res_ck", [])]
        chunk_records = list(ckpt_j["chunk_records"])
        cum_tokens = int(ckpt_j["cum_tokens"])
        step_cursor = int(ckpt_j["step_cursor"])
        prev_res_seq_per = list(ckpt_j.get("prev_res_seq_per", [H_0] * len(res_sets)))
        prev_res_3di_per = list(ckpt_j.get("prev_res_3di_per", [H_0] * len(res_sets)))
    else:
        ev_res_0 = _eval_joint_seq_3di_sets(
            wrapped, res_sets, objective=canon, batch_size=eff_ev_bs, precision=cfg.precision, eval_seed=cfg.seed + 777, device=dev
        )
        prev_res_seq_per = list(ev_res_0["L_seq_per_set"])
        prev_res_3di_per = list(ev_res_0["L_struct_3di_per_set"])

    for k in range(start_chunk, len(chunks)):
        c_idx = chunks[k]
        c_sub = stream.subset(c_idx)
        ev_c = _eval_joint_seq_3di_sets(
            wrapped, [c_sub], objective=canon, batch_size=eff_ev_bs, precision=cfg.precision, eval_seed=cfg.seed + 900 + k, device=dev
        )
        l_seq_res_ck.append(list(prev_res_seq_per))
        l_3di_res_ck.append(list(prev_res_3di_per))
        c_toks = int(c_sub.total_tokens)
        u_left = cum_tokens
        cum_tokens += c_toks
        chunk_spans.append(float(c_toks))
        l_seq_ck.append(float(ev_c["L_seq"]))
        l_3di_ck.append(float(ev_c["L_struct_3di"]))

        prefix_idx = np.arange(0, int(edges[k + 1]), dtype=np.int64)
        eff_batch = min(base_batch_tokens, max(256, cum_tokens // 4 if cum_tokens >= 1024 else cum_tokens))
        is_final = k == (len(chunks) - 1)
        fixed_b: list[np.ndarray] | None = None
        if estimator == "single_pass_online":
            loc_b = build_token_budgeted_batches(
                stream.lengths[c_idx], target_tokens=eff_batch, seed=cfg.seed + 101 + step_cursor, epoch=0
            )
            fixed_b = [c_idx[b] for b in loc_b]
            target_steps = len(fixed_b)
            eff_eval, eff_min = 0, 0
            train_idx = c_idx
            use_guard = False
        else:
            target_steps, eff_eval, eff_min = _compute_chunk_step_budget(
                cum_tokens, c_toks, eff_batch, is_final_chunk=is_final, cfg=cfg
            )
            train_idx = prefix_idx
            use_guard = True

        steps_run, best_val = _train_prefix_with_val_guard(
            wrapped=wrapped,
            raw_model=raw_model,
            opt=opt,
            stream=stream,
            train_idx=train_idx,
            target_steps=target_steps,
            eff_batch=eff_batch,
            eff_eval=eff_eval,
            eff_min=eff_min,
            step_cursor=step_cursor,
            cfg=cfg,
            eff_adamw_lr=eff_adamw_lr,
            eff_muon_lr=eff_muon_lr,
            use_val_guard=use_guard,
            step_fn=_joint_step_fn,
            eval_fn=_joint_val_fn,
            overfit_tol=2.0 * float(cfg.cal_overfit_tol),
            fixed_batches=fixed_b,
        )
        step_cursor += steps_run
        ev_res_post = _eval_joint_seq_3di_sets(
            wrapped, res_sets, objective=canon, batch_size=eff_ev_bs, precision=cfg.precision, eval_seed=cfg.seed + 777, device=dev
        )
        prev_res_seq_per = list(ev_res_post["L_seq_per_set"])
        prev_res_3di_per = list(ev_res_post["L_struct_3di_per_set"])
        res_seq_node_mean = float(np.mean(l_seq_res_ck[-1]))
        res_3di_node_mean = float(np.mean(l_3di_res_ck[-1]))
        chunk_records.append(
            {
                "chunk_index": k,
                "u_start_tokens": u_left,
                "chunk_tokens": c_toks,
                "cumulative_tokens": cum_tokens,
                "replay_steps": steps_run,
                "replay_best_L_total": best_val,
                "L_seq_chunk": float(ev_c["L_seq"]),
                "L_struct_3di_chunk": float(ev_c["L_struct_3di"]),
                "L_total_chunk": float(ev_c["L_total"]),
                "L_seq_res": res_seq_node_mean,
                "L_seq_res_per_set": list(l_seq_res_ck[-1]),
                "L_struct_3di_res": res_3di_node_mean,
                "L_struct_3di_res_per_set": list(l_3di_res_ck[-1]),
                "L_total_res": res_seq_node_mean + res_3di_node_mean,
            }
        )
        _save_prequential_checkpoint(
            cfg.checkpoint_path,
            {
                "checkpoint_tag": ckpt_tag,
                "n_chunks_total": len(chunks),
                "d_total": int(d_total),
                "next_chunk_idx": k + 1,
                "model_state": {mk: mv.detach().cpu().clone() for mk, mv in raw_model.state_dict().items()},
                "optimizer_state": _clone_opt_state_cpu(opt),
                "chunk_spans": chunk_spans,
                "l_seq_ck": l_seq_ck,
                "l_3di_ck": l_3di_ck,
                "l_seq_res_ck": l_seq_res_ck,
                "l_3di_res_ck": l_3di_res_ck,
                "prev_res_seq_per": prev_res_seq_per,
                "prev_res_3di_per": prev_res_3di_per,
                "chunk_records": chunk_records,
                "cum_tokens": int(cum_tokens),
                "step_cursor": int(step_cursor),
            },
        )

    ev_end = _eval_joint_seq_3di_sets(
        wrapped, res_sets, objective=canon, batch_size=eff_ev_bs, precision=cfg.precision, eval_seed=cfg.seed + 777, device=dev
    )
    spans = np.asarray(chunk_spans, dtype=np.float64)
    u_nodes = np.concatenate([[0.0], np.cumsum(spans)])
    ls_arr = np.asarray(l_seq_ck, dtype=np.float64)
    lx_arr = np.asarray(l_3di_ck, dtype=np.float64)
    ls_res_mat = np.asarray(l_seq_res_ck, dtype=np.float64)  # [n_chunks, n_res_sets]
    lx_res_mat = np.asarray(l_3di_res_ck, dtype=np.float64)  # [n_chunks, n_res_sets]

    # Primary nodal-trapezoid reserved-set K_reuse with shared total gate so K_reuse == K_reuse_seq + K_reuse_struct_3di
    k_seq_per: list[float] = []
    k_3di_per: list[float] = []
    k_tot_per: list[float] = []
    for s_i in range(len(res_sets)):
        ls_fin = float(ev_end["L_seq_per_set"][s_i])
        lx_fin = float(ev_end["L_struct_3di_per_set"][s_i])
        ls_diff = np.append(ls_res_mat[:, s_i], ls_fin) - ls_fin
        lx_diff = np.append(lx_res_mat[:, s_i], lx_fin) - lx_fin
        ltot_diff = ls_diff + lx_diff
        g_tot = ltot_diff > 0.0
        ks_v = _integrate_trapezoidal_gated_bits(u_nodes, ls_diff, g_tot)
        kx_v = _integrate_trapezoidal_gated_bits(u_nodes, lx_diff, g_tot)
        k_seq_per.append(ks_v)
        k_3di_per.append(kx_v)
        k_tot_per.append(ks_v + kx_v)
    k_seq_m, k_seq_se = _mean_and_se(k_seq_per)
    k_3di_m, k_3di_se = _mean_and_se(k_3di_per)
    k_tot_m, k_tot_se = _mean_and_se(k_tot_per)

    # Diagnostic stream-chunk excess integrals on the exact same footing as single-target 7-pass
    k_seq_str_per = [float(np.sum(spans * np.maximum(0.0, ls_arr - float(ld)))) for ld in ev_end["L_seq_per_set"]]
    k_3di_str_per = [float(np.sum(spans * np.maximum(0.0, lx_arr - float(ld)))) for ld in ev_end["L_struct_3di_per_set"]]
    k_tot_str_per = [ks + kx for ks, kx in zip(k_seq_str_per, k_3di_str_per)]
    k_seq_str_m, _ = _mean_and_se(k_seq_str_per)
    k_3di_str_m, _ = _mean_and_se(k_3di_str_per)
    k_tot_str_m, k_tot_str_se = _mean_and_se(k_tot_str_per)

    out: dict[str, Any] = {
        "estimator": estimator,
        "objective": canon,
        "target_mode": "joint_seq_3di",
        "condition_mode": "none",
        "deranged_mode": cfg.deranged_mode,
        "mode_3d": cfg.mode_3d,
        "struct_mode": "none",
        "n_layers": int(cfg.n_layers),
        "D_tokens": int(cum_tokens),
        "n_stream_sequences": int(stream.n_sequences),
        "n_reserved_sequences": int(sum(r.n_sequences for r in res_sets)),
        "n_holdout_sets": len(res_sets),
        "H_0": 2.0 * H_0,
        "H_0_seq": H_0,
        "H_0_struct_3di": H_0,
        "H_0_struct_3di_empirical": compute_empirical_unigram_entropy_bits(
            stream.struct_3di_flat if stream.struct_3di_flat is not None else np.zeros(0, dtype=np.uint8),
            vocab_size=VOCAB_AA,
        ),
        "L_D": float(ev_end["L_total"]),
        "L_D_seq": float(ev_end["L_seq"]),
        "L_D_struct_3di": float(ev_end["L_struct_3di"]),
        "L_D_per_set": ev_end["L_total_per_set"],
        "L_D_se_3set": float(ev_end["L_total_se_3set"]),
        "K_reuse": float(k_tot_m),
        "K_reuse_per_set": k_tot_per,
        "K_reuse_se_3set": float(k_tot_se),
        "K_reuse_seq": float(k_seq_m),
        "K_reuse_seq_per_set": k_seq_per,
        "K_reuse_seq_se_3set": float(k_seq_se),
        "K_reuse_struct_3di": float(k_3di_m),
        "K_reuse_struct_3di_per_set": k_3di_per,
        "K_reuse_struct_3di_se_3set": float(k_3di_se),
        "K_reuse_bits_per_res": float(k_tot_m) / float(max(1, cum_tokens)),
        "K_reuse_stream_chunks": float(k_tot_str_m),
        "K_reuse_stream_chunks_per_set": k_tot_str_per,
        "K_reuse_stream_chunks_se_3set": float(k_tot_str_se),
        "K_reuse_seq_stream_chunks": float(k_seq_str_m),
        "K_reuse_struct_3di_stream_chunks": float(k_3di_str_m),
        "chunks": chunk_records,
    }
    if f_holdout_corpus is not None:
        raw_f = [f_holdout_corpus] if isinstance(f_holdout_corpus, ClosedLoopCorpus) else list(f_holdout_corpus)
        f_sets = [f.ensure_struct_3di(allow_synthetic_ca_quantization=bool(cfg.allow_synthetic_ca_quantization)) for f in raw_f]
        ev_f = _eval_joint_seq_3di_sets(
            wrapped, f_sets, objective=canon, batch_size=eff_ev_bs, precision=cfg.precision, eval_seed=cfg.seed + 888, device=dev
        )
        out["L_F"] = float(ev_f["L_total"])
        out["L_F_seq"] = float(ev_f["L_seq"])
        out["L_F_struct_3di"] = float(ev_f["L_struct_3di"])
    return out


def _collate_subordinate_targets(
    corpus: ClosedLoopCorpus,
    vals_flat: np.ndarray,
    valid_flat: np.ndarray,
    indices: np.ndarray,
    *,
    device: torch.device,
    pad_to_multiple: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate sequence tokens, lengths, continuous targets [B, S], and valid mask [B, S]."""
    tok_t, len_t, _, _ = corpus.collate_batch(indices, device=device, pad_to_multiple=pad_to_multiple)
    bsz, padded = tok_t.shape
    v_buf = np.zeros((bsz, padded), dtype=np.float32)
    m_buf = np.zeros((bsz, padded), dtype=np.bool_)
    for row_i, seq_i in enumerate(indices.tolist()):
        s, e = int(corpus.offsets[seq_i]), int(corpus.offsets[seq_i + 1])
        v_buf[row_i, : e - s] = vals_flat[s:e]
        m_buf[row_i, : e - s] = valid_flat[s:e]
    return (
        tok_t,
        len_t,
        torch.from_numpy(v_buf).to(device=device),
        torch.from_numpy(m_buf).to(device=device),
    )


def run_subordinate_prequential(
    corpus: ClosedLoopCorpus,
    cfg: PrequentialConfig,
    *,
    estimator: str = "disjoint_mask_7pass",
    reserved_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    f_holdout_corpus: ClosedLoopCorpus | Sequence[ClosedLoopCorpus] | None = None,
    device: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Subordinate target prequential estimator (burial / ca_dist_profile) reporting Method A (discrete 2*eps) & Method B (Gaussian NLL), DDP + val-guarded."""
    import torch.nn.functional as F

    t_mode, c_mode, _, _, cond_seq, d_mode = _resolve_target_and_condition(cfg)
    dev = torch.device(device)
    canon = canonicalize_objective(cfg.objective)
    eff_adamw_lr, eff_muon_lr = _resolve_prequential_lrs(cfg)
    stream, res_sets, _, _ = _split_stream_and_reserved(corpus, cfg, reserved_corpus=reserved_corpus)
    eps_list = tuple(float(e) for e in cfg.tolerance_eps)
    if not eps_list:
        eps_list = (0.15,)

    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world = dist.get_world_size() if is_dist else 1

    stream_vals, stream_valid = extract_corpus_subordinate_targets(stream, t_mode)
    res_targets = [extract_corpus_subordinate_targets(r, t_mode) for r in res_sets]
    valid_vals = stream_vals[stream_valid]
    sigma0_sq = float(np.var(valid_vals)) if valid_vals.size > 1 else 0.05
    seq_valid_counts = np.array(
        [int(stream_valid[int(stream.offsets[i]) : int(stream.offsets[i + 1])].sum()) for i in range(stream.n_sequences)],
        dtype=np.int64,
    )

    d_total = int(stream.total_tokens)
    base_batch_tokens = _resolve_batch_tokens(d_total, cfg.batch_tokens)
    edges = _build_geometric_chunk_edges(
        stream.lengths, n_chunks=int(cfg.n_chunks), min_first_tokens=int(cfg.min_first_chunk_tokens)
    )
    chunks = [np.arange(int(edges[k]), int(edges[k + 1]), dtype=np.int64) for k in range(edges.size - 1)]
    ac_ctx = _autocast_ctx(dev, cfg.precision)
    eff_ev_bs = min(int(cfg.eval_batch_size), default_micro_batch_seqs(cfg.n_layers))
    mb = max(1, min(int(cfg.micro_batch_seqs), default_micro_batch_seqs(cfg.n_layers)))

    # --- Method B: Single continuous regressor -> MSE(u) -> analytical L_eps(u) across all eps ---
    raw_b, wrapped_b = _make_probe_model(cfg, dev, continuous_out_dim=1, cond_seq_override=cond_seq)
    opt_b = build_closed_loop_optimizer(
        wrapped_b,
        optimizer_name=cfg.optimizer,
        peak_lr=eff_adamw_lr,
        muon_lr=eff_muon_lr,
        weight_decay=cfg.weight_decay,
        device=dev,
    )

    @torch.no_grad()
    def _eval_mse(model_m: ProportionalTransformer, corp: ClosedLoopCorpus, v_f: np.ndarray, m_f: np.ndarray) -> float:
        was_t = model_m.training
        model_m.eval()
        se_sum = 0.0
        cnt_sum = 0.0
        order_i = np.argsort(corp.lengths, kind="mergesort")
        batches = [order_i[st : st + eff_ev_bs] for st in range(0, corp.n_sequences, eff_ev_bs)]
        try:
            for b_i in range(rank, len(batches), world):
                idx_a = batches[b_i]
                tok_t, len_t, tgt_t, msk_t = _collate_subordinate_targets(corp, v_f, m_f, idx_a, device=dev)
                pos = torch.arange(tok_t.shape[1], device=dev).unsqueeze(0)
                valid = pos < len_t.unsqueeze(1)
                inp = torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID)
                cseq_in = tok_t if cond_seq else None
                with ac_ctx:
                    pred = model_m.forward_continuous(inp, valid, cond_seq_ids=cseq_in).squeeze(-1)
                diff2 = (pred.float() - tgt_t.float()) ** 2
                se_sum += float(torch.where(msk_t, diff2, torch.zeros_like(diff2)).sum().item())
                cnt_sum += float(msk_t.sum().item())
        finally:
            if was_t:
                model_m.train()
        if is_dist:
            red = torch.tensor([se_sum, cnt_sum], dtype=torch.float64, device=dev)
            dist.all_reduce(red, op=dist.ReduceOp.SUM)
            se_sum, cnt_sum = float(red[0].item()), float(red[1].item())
        return se_sum / max(1.0, cnt_sum)

    def _cont_step_fn(step_idx: np.ndarray, _cur_step: int) -> None:
        total_step_valid = float(max(1, int(seq_valid_counts[step_idx].sum())))
        my_idx = step_idx[rank::world]
        if my_idx.size > 0:
            mb_chunks = [my_idx[s : s + mb] for s in range(0, my_idx.size, mb)]
            for c_i, mb_i in enumerate(mb_chunks):
                is_last = c_i == (len(mb_chunks) - 1)
                tok_t, len_t, tgt_t, msk_t = _collate_subordinate_targets(stream, stream_vals, stream_valid, mb_i, device=dev)
                pos = torch.arange(tok_t.shape[1], device=dev).unsqueeze(0)
                valid = pos < len_t.unsqueeze(1)
                inp = torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID)
                cseq_in = tok_t if cond_seq else None
                mb_valid = float(int(seq_valid_counts[mb_i].sum()))
                w = float(world) * mb_valid / total_step_valid
                with _ddp_sync_ctx(wrapped_b, is_last):
                    with ac_ctx:
                        pred = wrapped_b(inp, valid, cond_seq_ids=cseq_in, return_continuous=True).squeeze(-1)
                        diff2 = torch.where(msk_t, (pred.float() - tgt_t.float()) ** 2, torch.zeros_like(tgt_t))
                        loss = (diff2.sum() / msk_t.float().sum().clamp(min=1.0)) * w
                    loss.backward()
        else:
            tok_t, len_t, _, _ = _collate_subordinate_targets(stream, stream_vals, stream_valid, step_idx[:1], device=dev)
            pos = torch.arange(tok_t.shape[1], device=dev).unsqueeze(0)
            valid = pos < len_t.unsqueeze(1)
            inp = torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID)
            cseq_in = tok_t if cond_seq else None
            with ac_ctx:
                pred = wrapped_b(inp, valid, cond_seq_ids=cseq_in, return_continuous=True)
                loss = (pred.float() ** 2).mean() * 0.0
            loss.backward()

    def _cont_val_fn() -> float:
        mses = [_eval_mse(raw_b, r_c, r_v, r_m) for r_c, (r_v, r_m) in zip(res_sets, res_targets)]
        return float(np.mean(mses))

    ckpt_tag_sub = f"subordinate:{t_mode}:{estimator}"
    ckpt_sub = _load_prequential_checkpoint(cfg.checkpoint_path, expected_tag=ckpt_tag_sub)
    valid_ckpt = (
        ckpt_sub is not None
        and int(ckpt_sub.get("n_chunks_total", -1)) == len(chunks)
        and int(ckpt_sub.get("d_total", -1)) == int(d_total)
        and list(ckpt_sub.get("eps_list", [])) == list(eps_list)
    )

    chunk_spans: list[float] = []
    mse_chunks: list[float] = []
    cum_tokens = 0
    step_cursor = 0
    start_b_chunk = 0
    method_b_done = False
    method_b_by_eps: dict[str, Any] = {}
    method_a_by_eps: dict[str, Any] = {}
    if valid_ckpt and ckpt_sub is not None:
        method_b_done = bool(ckpt_sub.get("method_b_done", False))
        chunk_spans = list(ckpt_sub.get("chunk_spans", []))
        mse_chunks = list(ckpt_sub.get("mse_chunks", []))
        cum_tokens = int(ckpt_sub.get("cum_tokens", 0))
        step_cursor = int(ckpt_sub.get("step_cursor", 0))
        start_b_chunk = int(ckpt_sub.get("method_b_next_chunk", 0))
        method_b_by_eps = dict(ckpt_sub.get("method_b_by_eps", {}))
        method_a_by_eps = dict(ckpt_sub.get("method_a_by_eps", {}))
        if not method_b_done and ckpt_sub.get("method_b_model_state") is not None:
            raw_b.load_state_dict(ckpt_sub["method_b_model_state"])
            if is_dist:
                for p in raw_b.parameters():
                    dist.broadcast(p.data, src=0)
            _load_opt_state_to_device(opt_b, ckpt_sub.get("method_b_opt_state"), dev)

    if not method_b_done:
        for k in range(start_b_chunk, len(chunks)):
            c_idx = chunks[k]
            c_sub = stream.subset(c_idx)
            c_v, c_m = extract_corpus_subordinate_targets(c_sub, t_mode)
            mse_chunks.append(_eval_mse(raw_b, c_sub, c_v, c_m))
            c_toks = int(c_sub.total_tokens)
            cum_tokens += c_toks
            chunk_spans.append(float(c_toks))

            train_idx = c_idx if estimator == "single_pass_online" else np.arange(0, int(edges[k + 1]), dtype=np.int64)
            eff_batch = min(base_batch_tokens, max(256, cum_tokens // 4 if cum_tokens >= 1024 else cum_tokens))
            is_final = k == (len(chunks) - 1)
            fixed_b_sub: list[np.ndarray] | None = None
            if estimator == "single_pass_online":
                loc_b = build_token_budgeted_batches(
                    stream.lengths[c_idx], target_tokens=eff_batch, seed=cfg.seed + 101 + step_cursor, epoch=0
                )
                fixed_b_sub = [c_idx[b] for b in loc_b]
                target_steps = len(fixed_b_sub)
                eff_eval, eff_min, use_guard = 0, 0, False
            else:
                target_steps, eff_eval, eff_min = _compute_chunk_step_budget(
                    cum_tokens, c_toks, eff_batch, is_final_chunk=is_final, cfg=cfg
                )
                use_guard = True

            steps_run, _ = _train_prefix_with_val_guard(
                wrapped=wrapped_b,
                raw_model=raw_b,
                opt=opt_b,
                stream=stream,
                train_idx=train_idx,
                target_steps=target_steps,
                eff_batch=eff_batch,
                eff_eval=eff_eval,
                eff_min=eff_min,
                step_cursor=step_cursor,
                cfg=cfg,
                eff_adamw_lr=eff_adamw_lr,
                eff_muon_lr=eff_muon_lr,
                use_val_guard=use_guard,
                step_fn=_cont_step_fn,
                eval_fn=_cont_val_fn,
                overfit_tol=max(0.005, 0.25 * sigma0_sq),
                fixed_batches=fixed_b_sub,
            )
            step_cursor += steps_run
            _save_prequential_checkpoint(
                cfg.checkpoint_path,
                {
                    "checkpoint_tag": ckpt_tag_sub,
                    "n_chunks_total": len(chunks),
                    "d_total": int(d_total),
                    "eps_list": list(eps_list),
                    "method_b_done": False,
                    "method_b_next_chunk": k + 1,
                    "method_b_model_state": {mk: mv.detach().cpu().clone() for mk, mv in raw_b.state_dict().items()},
                    "method_b_opt_state": _clone_opt_state_cpu(opt_b),
                    "chunk_spans": chunk_spans,
                    "mse_chunks": mse_chunks,
                    "cum_tokens": int(cum_tokens),
                    "step_cursor": int(step_cursor),
                    "method_b_by_eps": method_b_by_eps,
                    "method_a_by_eps": method_a_by_eps,
                },
            )

        mse_res_per_set = [_eval_mse(raw_b, r_c, r_v, r_m) for r_c, (r_v, r_m) in zip(res_sets, res_targets)]
        mse_res_mean, mse_res_se = _mean_and_se(mse_res_per_set)
        spans_arr = np.asarray(chunk_spans, dtype=np.float64)

        for eps in eps_list:
            h0_b = gaussian_tolerance_h0_bits(sigma0_sq, eps, dim=1)
            l_ck_b = np.asarray([gaussian_tolerance_nll_bits(m, eps, dim=1) for m in mse_chunks], dtype=np.float64)
            l_res_per = [gaussian_tolerance_nll_bits(m, eps, dim=1) for m in mse_res_per_set]
            k_per = [float(np.sum(spans_arr * np.maximum(0.0, l_ck_b - float(ld)))) for ld in l_res_per]
            k_m, k_se = _mean_and_se(k_per)
            ld_m, ld_se = _mean_and_se(l_res_per)
            method_b_by_eps[f"{eps:g}"] = {
                "eps": eps,
                "H_0_eps": h0_b,
                "L_D_eps": ld_m,
                "L_D_eps_per_set": l_res_per,
                "L_D_eps_se_3set": ld_se,
                "K_reuse": k_m,
                "K_reuse_per_set": k_per,
                "K_reuse_se_3set": k_se,
                "K_reuse_bits_per_res": k_m / float(max(1, cum_tokens)),
                "mse_chunks": mse_chunks,
                "mse_reserved_mean": mse_res_mean,
                "mse_reserved_se_3set": mse_res_se,
            }
        method_b_done = True
        _save_prequential_checkpoint(
            cfg.checkpoint_path,
            {
                "checkpoint_tag": ckpt_tag_sub,
                "n_chunks_total": len(chunks),
                "d_total": int(d_total),
                "eps_list": list(eps_list),
                "method_b_done": True,
                "method_b_next_chunk": len(chunks),
                "chunk_spans": chunk_spans,
                "mse_chunks": mse_chunks,
                "cum_tokens": int(cum_tokens),
                "step_cursor": int(step_cursor),
                "method_b_by_eps": method_b_by_eps,
                "method_a_by_eps": method_a_by_eps,
            },
        )
    else:
        spans_arr = np.asarray(chunk_spans, dtype=np.float64)

    # --- Method A: Exact discrete 2*eps-bin cross-entropy in bits for every eps ---
    for eps in eps_list:
        eps_key = f"{eps:g}"
        if eps_key in method_a_by_eps:
            continue
        s_bins, n_bins = discretize_continuous_target_2eps(stream_vals, eps, vmin=0.0, vmax=1.0)
        r_bins_list = [discretize_continuous_target_2eps(rv, eps, vmin=0.0, vmax=1.0)[0] for rv, _ in res_targets]
        h0_unif = math.log2(float(n_bins))
        h0_emp = compute_empirical_unigram_entropy_bits(s_bins[stream_valid], vocab_size=n_bins)

        raw_a, wrapped_a = _make_probe_model(cfg, dev, output_vocab_size=n_bins, cond_seq_override=cond_seq)
        opt_a = build_closed_loop_optimizer(
            wrapped_a,
            optimizer_name=cfg.optimizer,
            peak_lr=eff_adamw_lr,
            muon_lr=eff_muon_lr,
            weight_decay=cfg.weight_decay,
            device=dev,
        )

        @torch.no_grad()
        def _eval_disc_ce(model_m: ProportionalTransformer, corp: ClosedLoopCorpus, b_f: np.ndarray, m_f: np.ndarray) -> float:
            was_t = model_m.training
            model_m.eval()
            bits_sum = 0.0
            cnt_sum = 0.0
            order_i = np.argsort(corp.lengths, kind="mergesort")
            batches = [order_i[st : st + eff_ev_bs] for st in range(0, corp.n_sequences, eff_ev_bs)]
            try:
                for b_i in range(rank, len(batches), world):
                    idx_a = batches[b_i]
                    tok_t, len_t, _, _ = corp.collate_batch(idx_a, device=dev)
                    bsz_l, padded_l = tok_t.shape
                    b_buf = np.zeros((bsz_l, padded_l), dtype=np.int64)
                    m_buf = np.zeros((bsz_l, padded_l), dtype=np.bool_)
                    for r_i, s_i in enumerate(idx_a.tolist()):
                        s0, e0 = int(corp.offsets[s_i]), int(corp.offsets[s_i + 1])
                        b_buf[r_i, : e0 - s0] = b_f[s0:e0]
                        m_buf[r_i, : e0 - s0] = m_f[s0:e0]
                    tgt_b = torch.from_numpy(b_buf).to(device=dev)
                    msk_b = torch.from_numpy(m_buf).to(device=dev)
                    pos = torch.arange(padded_l, device=dev).unsqueeze(0)
                    valid = pos < len_t.unsqueeze(1)
                    inp = torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID)
                    cseq_in = tok_t if cond_seq else None
                    with ac_ctx:
                        logits = model_m(inp, valid, cond_seq_ids=cseq_in)
                    ce = F.cross_entropy(logits.float().transpose(1, 2), tgt_b, reduction="none") / LN2
                    bits_sum += float(torch.where(msk_b, ce, torch.zeros_like(ce)).sum().item())
                    cnt_sum += float(msk_b.sum().item())
            finally:
                if was_t:
                    model_m.train()
            if is_dist:
                red = torch.tensor([bits_sum, cnt_sum], dtype=torch.float64, device=dev)
                dist.all_reduce(red, op=dist.ReduceOp.SUM)
                bits_sum, cnt_sum = float(red[0].item()), float(red[1].item())
            return bits_sum / max(1.0, cnt_sum)

        def _disc_step_fn(step_idx: np.ndarray, _cur_step: int) -> None:
            total_step_valid = float(max(1, int(seq_valid_counts[step_idx].sum())))
            my_idx = step_idx[rank::world]
            if my_idx.size > 0:
                mb_chunks = [my_idx[s : s + mb] for s in range(0, my_idx.size, mb)]
                for c_i, mb_i in enumerate(mb_chunks):
                    is_last = c_i == (len(mb_chunks) - 1)
                    tok_t, len_t, _, _ = stream.collate_batch(mb_i, device=dev)
                    bsz_l, padded_l = tok_t.shape
                    b_buf = np.zeros((bsz_l, padded_l), dtype=np.int64)
                    m_buf = np.zeros((bsz_l, padded_l), dtype=np.bool_)
                    for r_i, s_i in enumerate(mb_i.tolist()):
                        s0, e0 = int(stream.offsets[s_i]), int(stream.offsets[s_i + 1])
                        b_buf[r_i, : e0 - s0] = s_bins[s0:e0]
                        m_buf[r_i, : e0 - s0] = stream_valid[s0:e0]
                    tgt_b = torch.from_numpy(b_buf).to(device=dev)
                    msk_b = torch.from_numpy(m_buf).to(device=dev)
                    pos = torch.arange(padded_l, device=dev).unsqueeze(0)
                    valid = pos < len_t.unsqueeze(1)
                    inp = torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID)
                    cseq_in = tok_t if cond_seq else None
                    mb_valid = float(int(seq_valid_counts[mb_i].sum()))
                    w = float(world) * mb_valid / total_step_valid
                    with _ddp_sync_ctx(wrapped_a, is_last):
                        with ac_ctx:
                            logits = wrapped_a(inp, valid, cond_seq_ids=cseq_in)
                            ce = F.cross_entropy(logits.float().transpose(1, 2), tgt_b, reduction="none")
                            loss = (torch.where(msk_b, ce, torch.zeros_like(ce)).sum() / msk_b.float().sum().clamp(min=1.0)) * w
                        loss.backward()
            else:
                tok_t, len_t, _, _ = stream.collate_batch(step_idx[:1], device=dev)
                pos = torch.arange(tok_t.shape[1], device=dev).unsqueeze(0)
                valid = pos < len_t.unsqueeze(1)
                inp = torch.where(valid, SPECIAL_TOKEN_ID, PAD_TOKEN_ID)
                cseq_in = tok_t if cond_seq else None
                with ac_ctx:
                    logits = wrapped_a(inp, valid, cond_seq_ids=cseq_in)
                    loss = (logits.float() ** 2).mean() * 0.0
                loss.backward()

        def _disc_val_fn() -> float:
            vals = [_eval_disc_ce(raw_a, r_c, r_b, r_m) for r_c, r_b, (_, r_m) in zip(res_sets, r_bins_list, res_targets)]
            return float(np.mean(vals))

        l_disc_ck: list[float] = []
        cum_a = 0
        st_cur_a = 0
        start_a_chunk = 0
        if (
            valid_ckpt
            and ckpt_sub is not None
            and ckpt_sub.get("method_a_active_eps_key") == eps_key
            and ckpt_sub.get("method_a_model_state") is not None
        ):
            raw_a.load_state_dict(ckpt_sub["method_a_model_state"])
            if is_dist:
                for p in raw_a.parameters():
                    dist.broadcast(p.data, src=0)
            _load_opt_state_to_device(opt_a, ckpt_sub.get("method_a_opt_state"), dev)
            l_disc_ck = list(ckpt_sub.get("method_a_l_disc_ck", []))
            cum_a = int(ckpt_sub.get("method_a_cum_a", 0))
            st_cur_a = int(ckpt_sub.get("method_a_st_cur_a", 0))
            start_a_chunk = int(ckpt_sub.get("method_a_next_chunk", 0))

        for k in range(start_a_chunk, len(chunks)):
            c_idx = chunks[k]
            c_sub = stream.subset(c_idx)
            c_v, c_m = extract_corpus_subordinate_targets(c_sub, t_mode)
            c_b, _ = discretize_continuous_target_2eps(c_v, eps, vmin=0.0, vmax=1.0)
            l_disc_ck.append(_eval_disc_ce(raw_a, c_sub, c_b, c_m))
            c_toks = int(c_sub.total_tokens)
            cum_a += c_toks
            train_idx = c_idx if estimator == "single_pass_online" else np.arange(0, int(edges[k + 1]), dtype=np.int64)
            eff_batch = min(base_batch_tokens, max(256, cum_a // 4 if cum_a >= 1024 else cum_a))
            is_final = k == (len(chunks) - 1)
            fixed_a_sub: list[np.ndarray] | None = None
            if estimator == "single_pass_online":
                loc_b = build_token_budgeted_batches(
                    stream.lengths[c_idx], target_tokens=eff_batch, seed=cfg.seed + 101 + st_cur_a, epoch=0
                )
                fixed_a_sub = [c_idx[b] for b in loc_b]
                target_steps = len(fixed_a_sub)
                eff_eval, eff_min, use_guard = 0, 0, False
            else:
                target_steps, eff_eval, eff_min = _compute_chunk_step_budget(
                    cum_a, c_toks, eff_batch, is_final_chunk=is_final, cfg=cfg
                )
                use_guard = True

            steps_run_a, _ = _train_prefix_with_val_guard(
                wrapped=wrapped_a,
                raw_model=raw_a,
                opt=opt_a,
                stream=stream,
                train_idx=train_idx,
                target_steps=target_steps,
                eff_batch=eff_batch,
                eff_eval=eff_eval,
                eff_min=eff_min,
                step_cursor=st_cur_a,
                cfg=cfg,
                eff_adamw_lr=eff_adamw_lr,
                eff_muon_lr=eff_muon_lr,
                use_val_guard=use_guard,
                step_fn=_disc_step_fn,
                eval_fn=_disc_val_fn,
                overfit_tol=float(cfg.cal_overfit_tol),
                fixed_batches=fixed_a_sub,
            )
            st_cur_a += steps_run_a
            _save_prequential_checkpoint(
                cfg.checkpoint_path,
                {
                    "checkpoint_tag": ckpt_tag_sub,
                    "n_chunks_total": len(chunks),
                    "d_total": int(d_total),
                    "eps_list": list(eps_list),
                    "method_b_done": True,
                    "method_b_next_chunk": len(chunks),
                    "chunk_spans": chunk_spans,
                    "mse_chunks": mse_chunks,
                    "cum_tokens": int(cum_tokens),
                    "step_cursor": int(step_cursor),
                    "method_b_by_eps": method_b_by_eps,
                    "method_a_by_eps": method_a_by_eps,
                    "method_a_active_eps_key": eps_key,
                    "method_a_next_chunk": k + 1,
                    "method_a_model_state": {mk: mv.detach().cpu().clone() for mk, mv in raw_a.state_dict().items()},
                    "method_a_opt_state": _clone_opt_state_cpu(opt_a),
                    "method_a_l_disc_ck": l_disc_ck,
                    "method_a_cum_a": int(cum_a),
                    "method_a_st_cur_a": int(st_cur_a),
                },
            )

        ld_disc_per = [_eval_disc_ce(raw_a, r_c, r_b, r_m) for r_c, r_b, (_, r_m) in zip(res_sets, r_bins_list, res_targets)]
        l_ck_arr = np.asarray(l_disc_ck, dtype=np.float64)
        k_per_a = [float(np.sum(spans_arr * np.maximum(0.0, l_ck_arr - float(ld)))) for ld in ld_disc_per]
        k_ma, k_sea = _mean_and_se(k_per_a)
        ld_ma, ld_sea = _mean_and_se(ld_disc_per)
        method_a_by_eps[eps_key] = {
            "eps": eps,
            "n_bins": n_bins,
            "H_0_uniform": h0_unif,
            "H_0_empirical": h0_emp,
            "L_D": ld_ma,
            "L_D_per_set": ld_disc_per,
            "L_D_se_3set": ld_sea,
            "K_reuse": k_ma,
            "K_reuse_per_set": k_per_a,
            "K_reuse_se_3set": k_sea,
            "K_reuse_bits_per_res": k_ma / float(max(1, cum_tokens)),
            "L_chunks": l_disc_ck,
        }
        _save_prequential_checkpoint(
            cfg.checkpoint_path,
            {
                "checkpoint_tag": ckpt_tag_sub,
                "n_chunks_total": len(chunks),
                "d_total": int(d_total),
                "eps_list": list(eps_list),
                "method_b_done": True,
                "method_b_next_chunk": len(chunks),
                "chunk_spans": chunk_spans,
                "mse_chunks": mse_chunks,
                "cum_tokens": int(cum_tokens),
                "step_cursor": int(step_cursor),
                "method_b_by_eps": method_b_by_eps,
                "method_a_by_eps": method_a_by_eps,
                "method_a_active_eps_key": None,
            },
        )

    primary_key = f"{eps_list[0]:g}"
    prim_b = method_b_by_eps[primary_key]
    return {
        "estimator": estimator,
        "objective": canon,
        "target_mode": t_mode,
        "condition_mode": c_mode,
        "deranged_mode": d_mode,
        "mode_3d": cfg.mode_3d,
        "struct_mode": "none",
        "n_layers": int(cfg.n_layers),
        "D_tokens": int(cum_tokens),
        "n_stream_sequences": int(stream.n_sequences),
        "n_reserved_sequences": int(sum(r.n_sequences for r in res_sets)),
        "n_holdout_sets": len(res_sets),
        "tolerance_eps_list": list(eps_list),
        "prior_variance_sigma0_sq": sigma0_sq,
        "H_0": float(prim_b["H_0_eps"]),
        "L_D": float(prim_b["L_D_eps"]),
        "L_D_per_set": prim_b["L_D_eps_per_set"],
        "L_D_se_3set": float(prim_b["L_D_eps_se_3set"]),
        "K_reuse": float(prim_b["K_reuse"]),
        "K_reuse_per_set": prim_b["K_reuse_per_set"],
        "K_reuse_se_3set": float(prim_b["K_reuse_se_3set"]),
        "K_reuse_bits_per_res": float(prim_b["K_reuse_bits_per_res"]),
        "method_a_discrete_by_eps": method_a_by_eps,
        "method_b_gaussian_by_eps": method_b_by_eps,
    }
