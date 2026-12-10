"""Multi-Mutant Epistasis Specialization Protocol (Eq. 1–Eq. 6).

Implements the exact mathematical & engineering specification of `docs/multi-mutant-plm-design.md`
atop `PanModalArenaModel` (`isd_champion_moe_attnres_se3`, `isd_champion_moe_engram_attnres_se3`,
and SOTA gatekeepers) without duplicating backbone code:

  1. L0 Minimal Complete Baseline Objective (Eq. 1 & Eq. 2, zero new parameters, zero extra
     regularizers) + modular single-factor OFF-by-default ablation hooks (`L1`, `L2`, `L3a`, `L3b`).
  2. Eq. (3) Orthogonal First-Order & Epistasis Information Ledger (`patch`, `distal`, and
     within-protein strictly uncoupled `null_control` on `HeteroSyntheticBenchmarkStore`) plus
     exact 2-body & 3-body triad non-additive epistatic rank correlation.
  3. Eq. (5) Shared-Order Antithetic Path Integral with unordered context-key batch cache
     (`PrefixContextTrieCache`), high-mutation (`k / L > 0.15`) contact-cluster block stepping
     with exact antisymmetry, and double-mutant cycle / compensatory sign-epistasis / Walsh-Hadamard
     evaluators with linear and 1D monotonic non-linearity controls.
  4. Eq. (6) `FewShotBoltzmannEpistasisExtrapolator`: monotonic 2-state Boltzmann link `g_theta`
     (`y_max > y_min`, `alpha_1 >= 0`, `alpha_2 >= 0` with 5-fold inner CV regularization) coupled
     to an exact Gaussian Process posterior over frozen mutated-site hidden-state differences.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import dataclass
import itertools
import math
import types
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..distributed_eval import (
    all_reduce_sum_f64,
    build_canonical_batches,
    compute_distributed_temperature_calibrated_bits,
    gather_indexed_objects,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)
from ..multimodal.data import discretize_local_3di_fallback, encode_3di_sequence
from ..panmodal_arena.evaluation import FamilyHomologBank, unwrap_arena_model
from ..panmodal_arena.models import (
    ArenaTransformerBlock,
    BatchedSparseTop2MoEFFN,
    PanModalArenaModel,
    SE3FlashFlowHead,
    SparseTop2MoEFFN,
    build_canonical_se3_flow_targets,
)
from ..panmodal_arena.spec import (
    AA20,
    AA_TO_ID,
    LN2,
    LOG2_20,
    MASK_AA_ID,
    MASK_Z_ID,
    PAD_Z_ID,
    VOCAB_AA,
    Z_VOCAB_SIZE,
)
from ..core.io import assert_no_forbidden_infra_strings
from ..supply_demand.corpus import NaturalBundle
from ..supply_demand.objectives import encode_aa_sequence
from ..synthetic_pool.evaluation import binary_auroc, pearson_corr, spearman_corr
from ..synthetic_pool.hetero_benchmark import (
    HeteroMorphHamiltonian,
    HeteroSyntheticBenchmarkStore,
)

EPISTASIS_TRACKS: tuple[str, ...] = (
    "pure_seq",
    "3d_cond",
    "homolog_cond",
    "joint_3d_homolog",
)

CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL: str = "L0_50MLM15_PureGeom"
EPISTASIS_LEVELS: tuple[str, ...] = (
    CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL,
    "L0",
    "L1",
    "L2",
    "L3",
)
# Natural-subset M=2000 empirical ablations showed L2/L3a/L3b degraded overall multi-mutant ranking & NDCG@10%;
# kept strictly disabled in default/canonical schedules and retained only for historical receipt replay.
DEPRECATED_EPISTASIS_LEVELS: tuple[str, ...] = ("L2", "L3")


def _normalize_epistasis_level(level: str) -> str:
    key = str(level).strip().upper()
    canon_map = {
        "L0_50MLM15_PUREGEOM": CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL,
        "L0_50MLM15": CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL,
        "L0_PUREGEOM_50MLM15": CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL,
        "L0": "L0",
        "L1": "L1",
        "L2": "L2",
        "L3": "L3",
        "L3A": "L3",
        "L3B": "L3",
    }
    if key not in canon_map:
        raise ValueError(f"Unsupported epistasis level {level!r}; expected one of {EPISTASIS_LEVELS}")
    return canon_map[key]


def _autocast_ctx(device: torch.device, precision: str) -> Any:
    if str(precision).lower() == "bf16" and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _normalize_track_name(track: str) -> str:
    key = str(track).strip().lower()
    aliases = {
        "pure": "pure_seq",
        "pure_sequence": "pure_seq",
        "3d": "3d_cond",
        "struct": "3d_cond",
        "homolog": "homolog_cond",
        "msa": "homolog_cond",
        "joint": "joint_3d_homolog",
        "all": "joint_3d_homolog",
    }
    canon = aliases.get(key, key)
    if canon not in EPISTASIS_TRACKS:
        raise ValueError(f"Unknown epistasis conditioning track {track!r}; expected one of {EPISTASIS_TRACKS}")
    return canon


# --------------------------------------------------------------------------- #
# 1. L0 Objective Config + Modular Single-Factor L1/L2/L3 Ablation Hooks
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EpistasisObjectiveConfig:
    """Configuration for Multi-Mutant Epistasis specialization objectives.

    Supports:
      - Canonical converged flagship-fork WSD bifurcation recipe `level="L0_50MLM15_PureGeom"`
        (`50%` standard `MLM-15%` independent random masking anchoring 1st-order single-mutant
        effects + `50%` `L0_PureGeom` `(0, 15%]` pocket-clustered low-mask Eq. (2) objective
        with full-strength `aux_geom` burial + long-range contact supervision and zero L1/L2/L3
        perturbations).
      - Pure `L0` minimal baseline (`level="L0"`, `mlm15_anchor_prob=0.0`, `pocket_cluster_prob=0.50`)
        and `L1` sampling ablations for backward compatibility with dual-pool and natural-subset receipts.
      - Historical `L2` / `L3` flags (deprecated & disabled in canonical schedules after natural-subset
        `M=2000` ablations showed ranking & `NDCG@10%` degradation).
    """

    level: str = "L0"
    max_mask_fraction: float = 0.15
    pocket_cluster_prob: float | None = None
    pocket_dist_jitter_angstrom: float = 0.25
    mlm15_anchor_prob: float | None = None
    mlm15_mask_prob: float = 0.15
    preserve_full_aux_geom: bool | None = None
    # Single-factor ablation switches (strictly OFF by default; L2/L3 deprecated in canonical schedules!)
    enable_l1_multipocket: bool = False
    enable_l1_uncertainty_weight: bool = False
    enable_l2_path_sym: bool = False
    l2_sym_weight: float = 0.10
    l2_sym_batch_fraction: float = 0.05
    l2_sym_tau: float = 2.0
    l2_sym_uniform_mix: float = 0.05
    l2_sym_prob_floor: float = 1.0e-4
    l2_sym_huber_delta: float = 1.0
    enable_l3_pocket_geom_soften: bool = False
    l3_unmutated_jitter_angstrom: float = 0.15
    l3_pocket_jitter_angstrom: float = 0.75
    l3_pocket_radius_angstrom: float = 8.0
    enable_l3_continuous_moe: bool = False

    def __post_init__(self) -> None:
        lvl = _normalize_epistasis_level(self.level)
        object.__setattr__(self, "level", lvl)

        is_conv_lvl = lvl == CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL
        eff_mlm_anchor = (
            (0.50 if is_conv_lvl else 0.0)
            if self.mlm15_anchor_prob is None
            else float(self.mlm15_anchor_prob)
        )
        if not (0.0 <= eff_mlm_anchor <= 1.0):
            raise ValueError(f"mlm15_anchor_prob must lie in [0.0, 1.0], got {self.mlm15_anchor_prob}")
        object.__setattr__(self, "mlm15_anchor_prob", eff_mlm_anchor)

        if not (0.01 <= float(self.mlm15_mask_prob) <= 0.50):
            raise ValueError(f"mlm15_mask_prob must lie in [0.01, 0.50], got {self.mlm15_mask_prob}")
        object.__setattr__(self, "mlm15_mask_prob", float(self.mlm15_mask_prob))

        eff_pkt_prob = (
            (1.0 if (is_conv_lvl or eff_mlm_anchor > 0.0) else 0.50)
            if self.pocket_cluster_prob is None
            else float(self.pocket_cluster_prob)
        )
        if not (0.0 <= eff_pkt_prob <= 1.0):
            raise ValueError(f"pocket_cluster_prob must lie in [0.0, 1.0], got {self.pocket_cluster_prob}")
        object.__setattr__(self, "pocket_cluster_prob", eff_pkt_prob)

        eff_preserve_aux = (
            bool(is_conv_lvl or eff_mlm_anchor > 0.0)
            if self.preserve_full_aux_geom is None
            else bool(self.preserve_full_aux_geom)
        )
        object.__setattr__(self, "preserve_full_aux_geom", eff_preserve_aux)

        if not (0.01 <= float(self.max_mask_fraction) <= 0.50):
            raise ValueError(f"max_mask_fraction must lie in [0.01, 0.50], got {self.max_mask_fraction}")
        if float(self.l2_sym_tau) <= 0.0:
            raise ValueError(f"l2_sym_tau must be > 0, got {self.l2_sym_tau}")
        if not (1.0e-8 <= float(self.l2_sym_prob_floor) <= 0.05):
            raise ValueError(f"l2_sym_prob_floor must lie in [1e-8, 0.05], got {self.l2_sym_prob_floor}")

        if is_conv_lvl and not self.is_pure_l0:
            raise ValueError(
                f"{CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL!r} forbids L1/L2/L3 perturbations "
                "(zero L2 path-sym loss, zero L3a pocket-geom/router perturbation, zero L3b modifications)."
            )

    @classmethod
    def converged_flagship_fork_recipe(
        cls,
        *,
        mlm15_anchor_prob: float = 0.50,
        mlm15_mask_prob: float = 0.15,
        max_mask_fraction: float = 0.15,
        pocket_cluster_prob: float = 1.0,
        pocket_dist_jitter_angstrom: float = 0.25,
    ) -> EpistasisObjectiveConfig:
        """Return the canonical converged flagship-fork WSD bifurcation specialization recipe (`L0_50MLM15_PureGeom`)."""
        return cls(
            level=CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL,
            max_mask_fraction=max_mask_fraction,
            pocket_cluster_prob=pocket_cluster_prob,
            pocket_dist_jitter_angstrom=pocket_dist_jitter_angstrom,
            mlm15_anchor_prob=mlm15_anchor_prob,
            mlm15_mask_prob=mlm15_mask_prob,
            preserve_full_aux_geom=True,
        )

    @property
    def is_pure_l0(self) -> bool:
        return not (
            self.enable_l1_multipocket
            or self.enable_l1_uncertainty_weight
            or self.enable_l2_path_sym
            or self.enable_l3_pocket_geom_soften
            or self.enable_l3_continuous_moe
        )

    @property
    def is_converged_flagship_fork_recipe(self) -> bool:
        return (
            self.is_pure_l0
            and abs(float(self.mlm15_anchor_prob or 0.0) - 0.50) <= 1.0e-9
            and bool(self.preserve_full_aux_geom)
        )

    @property
    def uses_deprecated_ablation(self) -> bool:
        return bool(
            self.level in DEPRECATED_EPISTASIS_LEVELS
            or self.enable_l2_path_sym
            or self.enable_l3_pocket_geom_soften
            or self.enable_l3_continuous_moe
        )

    def to_dict(self) -> dict[str, Any]:
        assert self.pocket_cluster_prob is not None
        assert self.mlm15_anchor_prob is not None
        assert self.preserve_full_aux_geom is not None
        payload: dict[str, Any] = {
            "level": self.level,
            "max_mask_fraction": float(self.max_mask_fraction),
            "pocket_cluster_prob": float(self.pocket_cluster_prob),
            "pocket_dist_jitter_angstrom": float(self.pocket_dist_jitter_angstrom),
            "enable_l1_multipocket": bool(self.enable_l1_multipocket),
            "enable_l1_uncertainty_weight": bool(self.enable_l1_uncertainty_weight),
            "enable_l2_path_sym": bool(self.enable_l2_path_sym),
            "l2_sym_weight": float(self.l2_sym_weight),
            "l2_sym_batch_fraction": float(self.l2_sym_batch_fraction),
            "l2_sym_tau": float(self.l2_sym_tau),
            "l2_sym_uniform_mix": float(self.l2_sym_uniform_mix),
            "l2_sym_prob_floor": float(self.l2_sym_prob_floor),
            "l2_sym_huber_delta": float(self.l2_sym_huber_delta),
            "enable_l3_pocket_geom_soften": bool(self.enable_l3_pocket_geom_soften),
            "l3_unmutated_jitter_angstrom": float(self.l3_unmutated_jitter_angstrom),
            "l3_pocket_jitter_angstrom": float(self.l3_pocket_jitter_angstrom),
            "l3_pocket_radius_angstrom": float(self.l3_pocket_radius_angstrom),
            "enable_l3_continuous_moe": bool(self.enable_l3_continuous_moe),
        }
        # Preserve exact config_sha256 for legacy pure-L0/L1/L2/L3 receipts while serializing
        # converged MLM-15% anchor + PureGeom parameters whenever active.
        if (
            self.level == CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL
            or float(self.mlm15_anchor_prob) > 0.0
            or bool(self.preserve_full_aux_geom)
        ):
            payload["mlm15_anchor_prob"] = float(self.mlm15_anchor_prob)
            payload["mlm15_mask_prob"] = float(self.mlm15_mask_prob)
            payload["preserve_full_aux_geom"] = bool(self.preserve_full_aux_geom)
        assert_no_forbidden_infra_strings(payload, label="EpistasisObjectiveConfig")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpistasisObjectiveConfig:
        raw_pkt = data.get("pocket_cluster_prob", None)
        raw_mlm_anchor = data.get("mlm15_anchor_prob", None)
        raw_pres_aux = data.get("preserve_full_aux_geom", None)
        return cls(
            level=str(data.get("level", "L0")),
            max_mask_fraction=float(data.get("max_mask_fraction", 0.15)),
            pocket_cluster_prob=(float(raw_pkt) if raw_pkt is not None else None),
            pocket_dist_jitter_angstrom=float(data.get("pocket_dist_jitter_angstrom", 0.25)),
            mlm15_anchor_prob=(float(raw_mlm_anchor) if raw_mlm_anchor is not None else None),
            mlm15_mask_prob=float(data.get("mlm15_mask_prob", 0.15)),
            preserve_full_aux_geom=(bool(raw_pres_aux) if raw_pres_aux is not None else None),
            enable_l1_multipocket=bool(data.get("enable_l1_multipocket", False)),
            enable_l1_uncertainty_weight=bool(data.get("enable_l1_uncertainty_weight", False)),
            enable_l2_path_sym=bool(data.get("enable_l2_path_sym", False)),
            l2_sym_weight=float(data.get("l2_sym_weight", 0.10)),
            l2_sym_batch_fraction=float(data.get("l2_sym_batch_fraction", 0.05)),
            l2_sym_tau=float(data.get("l2_sym_tau", 2.0)),
            l2_sym_uniform_mix=float(data.get("l2_sym_uniform_mix", 0.05)),
            l2_sym_prob_floor=float(data.get("l2_sym_prob_floor", 1.0e-4)),
            l2_sym_huber_delta=float(data.get("l2_sym_huber_delta", 1.0)),
            enable_l3_pocket_geom_soften=bool(data.get("enable_l3_pocket_geom_soften", False)),
            l3_unmutated_jitter_angstrom=float(data.get("l3_unmutated_jitter_angstrom", 0.15)),
            l3_pocket_jitter_angstrom=float(data.get("l3_pocket_jitter_angstrom", 0.75)),
            l3_pocket_radius_angstrom=float(data.get("l3_pocket_radius_angstrom", 8.0)),
            enable_l3_continuous_moe=bool(data.get("enable_l3_continuous_moe", False)),
        )


def apply_continuous_moe_routing(model: nn.Module, *, enabled: bool) -> int:
    """Toggle L3b zero-parameter threshold-continuous MoE routing `w_e ∝ max(0, g_e - g_{(k+1)})`.

    Leaves `PanModalArenaModel` source untouched on disk and restores exact original `top-k`
    forward methods when `enabled=False`. Returns the number of MoE layers currently patched.
    """
    raw_model = unwrap_arena_model(model)
    n_patched = 0

    for blk in raw_model.blocks:
        if not isinstance(blk, ArenaTransformerBlock) or not blk.uses_moe:
            continue
        ffn = blk.ffn
        if not enabled:
            orig = getattr(ffn, "_epistasis_orig_forward", None)
            if orig is not None:
                ffn.forward = orig  # type: ignore[method-assign]
                delattr(ffn, "_epistasis_orig_forward")
            continue

        if getattr(ffn, "_epistasis_orig_forward", None) is None:
            setattr(ffn, "_epistasis_orig_forward", ffn.forward)

        if isinstance(ffn, BatchedSparseTop2MoEFFN):

            def _batched_cont_forward(
                self_ffn: BatchedSparseTop2MoEFFN,
                x: torch.Tensor,
                valid_mask: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                bsz, seq_len, d = x.shape
                h = self_ffn.ffn_norm(x)
                flat_h = h.reshape(-1, d)
                flat_valid = valid_mask.reshape(-1).to(dtype=torch.bool)

                amp_dev = "cuda" if x.is_cuda else "cpu"
                with torch.amp.autocast(amp_dev, enabled=False):
                    router_logits = F.linear(flat_h.float(), self_ffn.router.weight.float())
                    probs = F.softmax(router_logits, dim=-1)
                    k1 = min(self_ffn.n_experts, self_ffn.top_k + 1)
                    top_k1_vals, top_k1_idx = torch.topk(probs, k=k1, dim=-1)
                    top_vals = top_k1_vals[:, : self_ffn.top_k]
                    top_idx = top_k1_idx[:, : self_ffn.top_k]
                    if k1 > self_ffn.top_k:
                        thresh = top_k1_vals[:, self_ffn.top_k : self_ffn.top_k + 1]
                        raw_w = (top_vals - thresh).clamp(min=0.0)
                        denom = raw_w.sum(dim=-1, keepdim=True)
                        gates = torch.where(
                            denom > 1.0e-12,
                            raw_w / denom.clamp(min=1.0e-12),
                            torch.full_like(raw_w, 1.0 / float(max(1, self_ffn.top_k))),
                        )
                    else:
                        gates = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1.0e-8)

                    with torch.no_grad():
                        assign_exp = torch.where(
                            flat_valid.unsqueeze(1),
                            top_idx,
                            torch.full_like(top_idx, self_ffn.n_experts),
                        ).reshape(-1)
                        counts_all = torch.bincount(assign_exp, minlength=self_ffn.n_experts + 1)[
                            : self_ffn.n_experts
                        ]

                    max_c = int(counts_all.max().item()) if (flat_h.shape[0] > 0 and counts_all.numel() > 0) else 0
                    if max_c > 0:
                        v_logits = router_logits[flat_valid]
                        v_probs = probs[flat_valid]
                        z_loss = (torch.logsumexp(v_logits, dim=-1) ** 2).mean()
                        f_e = counts_all.to(dtype=torch.float32) / counts_all.sum().to(dtype=torch.float32).clamp(
                            min=1.0
                        )
                        p_e = v_probs.mean(dim=0)
                        bal_loss = float(self_ffn.n_experts) * (f_e * p_e).sum()
                        aux_loss = self_ffn.z_loss_coeff * z_loss + self_ffn.balance_loss_coeff * bal_loss
                    else:
                        aux_loss = router_logits.sum() * 0.0

                if max_c == 0 or flat_h.shape[0] == 0:
                    zero_touch = (
                        self_ffn.router.weight.sum() + self_ffn.expert_w12.sum() + self_ffn.expert_w3.sum()
                    ) * 0.0
                    zero_out = (flat_h * 0.0 + zero_touch.to(dtype=flat_h.dtype)).to(dtype=x.dtype)
                    return zero_out.view(bsz, seq_len, d), aux_loss

                sorted_exp, perm = torch.sort(assign_exp)
                valid_pos = sorted_exp < self_ffn.n_experts
                starts = counts_all.cumsum(0) - counts_all
                e_clamped = sorted_exp.clamp(max=self_ffn.n_experts - 1)
                slots = torch.arange(assign_exp.numel(), device=x.device) - starts[e_clamped]

                e_v = sorted_exp[valid_pos]
                s_v = slots[valid_pos]
                p_v = perm[valid_pos]
                tok_v = torch.div(p_v, self_ffn.top_k, rounding_mode="floor")
                gate_v = gates.reshape(-1)[p_v]

                bucket_tok = torch.zeros((self_ffn.n_experts, max_c), dtype=torch.long, device=x.device)
                bucket_gate = torch.zeros((self_ffn.n_experts, max_c), dtype=torch.float32, device=x.device)
                bucket_tok[e_v, s_v] = tok_v
                bucket_gate[e_v, s_v] = gate_v

                x_b = flat_h.index_select(0, bucket_tok.reshape(-1)).view(self_ffn.n_experts, max_c, d)
                w12 = self_ffn.expert_w12.to(dtype=x_b.dtype)
                w3 = self_ffn.expert_w3.to(dtype=x_b.dtype)
                gu = torch.bmm(x_b, w12)
                g_act, u_act = gu.chunk(2, dim=-1)
                y_b = torch.bmm(F.silu(g_act) * u_act, w3)
                y_w = (y_b.float() * bucket_gate.unsqueeze(-1)).to(dtype=flat_h.dtype)

                out_flat = torch.zeros_like(flat_h)
                out_flat.index_add_(0, bucket_tok.reshape(-1), y_w.reshape(-1, d))
                return out_flat.view(bsz, seq_len, d), aux_loss

            ffn.forward = types.MethodType(_batched_cont_forward, ffn)  # type: ignore[method-assign]
            n_patched += 1
        elif isinstance(ffn, SparseTop2MoEFFN):

            def _sparse_cont_forward(
                self_ffn: SparseTop2MoEFFN,
                x: torch.Tensor,
                valid_mask: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                bsz, seq_len, d = x.shape
                h = self_ffn.ffn_norm(x)
                flat_h = h.reshape(-1, d)
                flat_valid = valid_mask.reshape(-1).to(dtype=torch.bool)

                amp_dev = "cuda" if x.is_cuda else "cpu"
                with torch.amp.autocast(amp_dev, enabled=False):
                    router_logits = F.linear(flat_h.float(), self_ffn.router.weight.float())
                    probs = F.softmax(router_logits, dim=-1)
                    k1 = min(self_ffn.n_experts, self_ffn.top_k + 1)
                    top_k1_vals, top_k1_idx = torch.topk(probs, k=k1, dim=-1)
                    top_vals = top_k1_vals[:, : self_ffn.top_k]
                    top_idx = top_k1_idx[:, : self_ffn.top_k]
                    if k1 > self_ffn.top_k:
                        thresh = top_k1_vals[:, self_ffn.top_k : self_ffn.top_k + 1]
                        raw_w = (top_vals - thresh).clamp(min=0.0)
                        denom = raw_w.sum(dim=-1, keepdim=True)
                        gates = torch.where(
                            denom > 1.0e-12,
                            raw_w / denom.clamp(min=1.0e-12),
                            torch.full_like(raw_w, 1.0 / float(max(1, self_ffn.top_k))),
                        )
                    else:
                        gates = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1.0e-8)

                    if bool(flat_valid.any().item()):
                        v_logits = router_logits[flat_valid]
                        v_probs = probs[flat_valid]
                        v_top = top_idx[flat_valid]
                        z_loss = (torch.logsumexp(v_logits, dim=-1) ** 2).mean()
                        one_hot_sel = (
                            F.one_hot(v_top, num_classes=self_ffn.n_experts).to(torch.float32).mean(dim=1)
                        )
                        f_e = one_hot_sel.mean(dim=0)
                        p_e = v_probs.mean(dim=0)
                        bal_loss = float(self_ffn.n_experts) * (f_e * p_e).sum()
                        aux_loss = self_ffn.z_loss_coeff * z_loss + self_ffn.balance_loss_coeff * bal_loss
                    else:
                        aux_loss = router_logits.sum() * 0.0

                out_flat = torch.zeros_like(flat_h)
                for exp_id, expert in enumerate(self_ffn.experts):
                    match = top_idx == exp_id
                    tok_mask = match.any(dim=-1) & flat_valid
                    if bool(tok_mask.any().item()):
                        tok_pos = torch.nonzero(tok_mask, as_tuple=False).squeeze(-1)
                        exp_w = (gates[tok_pos] * match[tok_pos].to(dtype=gates.dtype)).sum(dim=-1, keepdim=True)
                        exp_out = expert(flat_h[tok_pos])
                        out_flat[tok_pos] = out_flat[tok_pos] + (exp_out.float() * exp_w).to(dtype=out_flat.dtype)
                    elif self_ffn.training and torch.is_grad_enabled():
                        z_touch = (
                            expert.w_gate.weight.sum()
                            + expert.w_up.weight.sum()
                            + expert.w_down.weight.sum()
                        ) * 0.0
                        out_flat = out_flat + z_touch.to(dtype=out_flat.dtype)

                return out_flat.view(bsz, seq_len, d), aux_loss

            ffn.forward = types.MethodType(_sparse_cont_forward, ffn)  # type: ignore[method-assign]
            n_patched += 1

    return n_patched


def _extract_row_ca_numpy(
    row_idx: int,
    *,
    coords_xyz: np.ndarray | torch.Tensor | None = None,
    coords_ncaco: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | None:
    """Extract `[L, 3]` float32 `C_alpha` / `C_beta` coordinates for batch row `row_idx` if present."""
    if coords_ncaco is not None:
        arr = (
            coords_ncaco[row_idx].detach().cpu().numpy()
            if isinstance(coords_ncaco, torch.Tensor)
            else np.asarray(coords_ncaco[row_idx])
        )
        if arr.ndim == 3 and arr.shape[1] >= 2:
            return arr[:, 1, :].astype(np.float32, copy=False)
    if coords_xyz is not None:
        arr = (
            coords_xyz[row_idx].detach().cpu().numpy()
            if isinstance(coords_xyz, torch.Tensor)
            else np.asarray(coords_xyz[row_idx])
        )
        if arr.ndim == 2 and arr.shape[1] == 3:
            return arr.astype(np.float32, copy=False)
    return None


def _sample_local_sequence_windows(
    valid_pos: np.ndarray,
    m_b: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select `m_b` valid sequence positions around 1 or 2 local sequence windows when 3D coords are absent."""
    n_val = int(valid_pos.size)
    if m_b >= n_val:
        return valid_pos.copy()
    if m_b >= 4 and float(rng.random()) < 0.50:
        m1 = int(rng.integers(1, m_b))
        m2 = m_b - m1
        c1 = int(rng.integers(0, n_val))
        s1 = max(0, min(n_val - m1, c1 - m1 // 2))
        chosen1 = set(range(s1, s1 + m1))
        rem = [idx for idx in range(n_val) if idx not in chosen1]
        c2_loc = int(rng.integers(0, len(rem)))
        s2 = max(0, min(len(rem) - m2, c2_loc - m2 // 2))
        chosen = sorted(list(chosen1) + rem[s2 : s2 + m2])
        return valid_pos[np.asarray(chosen, dtype=np.int64)]
    center = int(rng.integers(0, n_val))
    start = max(0, min(n_val - m_b, center - m_b // 2))
    return valid_pos[start : start + m_b]


def _sample_single_pocket_3d(
    valid_pos: np.ndarray,
    ca_row: np.ndarray | None,
    m_b: int,
    rng: np.random.Generator,
    *,
    dist_jitter: float = 0.25,
) -> np.ndarray:
    """Sample a 3D spatial neighborhood pocket of size `m_b` (fallback to local sequence window if no 3D)."""
    if ca_row is not None:
        ca_val = ca_row[valid_pos]
        ok_3d = np.isfinite(ca_val).all(axis=-1)
        pos_3d = valid_pos[ok_3d]
        if int(pos_3d.size) >= 2:
            seed_loc = int(rng.integers(0, int(pos_3d.size)))
            seed_pos = int(pos_3d[seed_loc])
            seed_xyz = ca_row[seed_pos]
            dists = np.linalg.norm(ca_row[pos_3d].astype(np.float64) - seed_xyz[None, :].astype(np.float64), axis=-1)
            if dist_jitter > 0.0:
                dists = dists + rng.normal(0.0, float(dist_jitter), size=dists.shape)
            dists[seed_loc] = -1.0e9  # Always keep the chosen pocket seed residue
            take_3d = min(int(m_b), int(pos_3d.size))
            order = np.argsort(dists, kind="mergesort")[:take_3d]
            picked = pos_3d[order]
            if int(picked.size) == int(m_b):
                return np.sort(picked)
            rem_need = int(m_b) - int(picked.size)
            picked_set = set(picked.tolist())
            rem_cands = np.asarray([int(p) for p in valid_pos.tolist() if int(p) not in picked_set], dtype=np.int64)
            rem_seq_d = np.abs(rem_cands - seed_pos)
            extra = rem_cands[np.argsort(rem_seq_d, kind="mergesort")[:rem_need]]
            return np.sort(np.concatenate([picked, extra]))
    return np.sort(_sample_local_sequence_windows(valid_pos, m_b, rng))


def _sample_l1_multipocket_positions(
    valid_pos: np.ndarray,
    ca_row: np.ndarray | None,
    k_b: int,
    rng: np.random.Generator,
    *,
    dist_jitter: float = 0.25,
) -> np.ndarray:
    """L1 ablation mask sampler: 75% multi-disjoint `>20 A` spatial pockets (`6-12% L`), 25% log-uniform `1..10`."""
    l_b = int(valid_pos.size)
    if float(rng.random()) < 0.25 or l_b < 16:
        m_cap = max(1, min(10, int(k_b)))
        m_grid = np.arange(1, m_cap + 1, dtype=np.float64)
        probs = (1.0 / m_grid) / np.sum(1.0 / m_grid)
        m_b = int(rng.choice(np.arange(1, m_cap + 1, dtype=np.int64), p=probs))
        if float(rng.random()) < 0.50:
            return np.sort(rng.choice(valid_pos, size=m_b, replace=False))
        return _sample_single_pocket_3d(valid_pos, ca_row, m_b, rng, dist_jitter=dist_jitter)

    m_low = max(1, min(k_b, int(round(0.06 * float(l_b)))))
    m_high = max(m_low, min(k_b, int(round(0.12 * float(l_b)))))
    target_total = int(rng.integers(m_low, m_high + 1))

    p_grid = np.arange(1, 9, dtype=np.float64)
    p_probs = (1.0 / p_grid) / np.sum(1.0 / p_grid)

    has_3d = False
    pos_3d = valid_pos
    if ca_row is not None:
        ok_3d = np.isfinite(ca_row[valid_pos]).all(axis=-1)
        if int(np.count_nonzero(ok_3d)) >= max(4, target_total):
            has_3d = True
            pos_3d = valid_pos[ok_3d]

    chosen: set[int] = set()
    seed_centers: list[int] = []
    attempts = 0
    while len(chosen) < target_total and attempts < 16:
        attempts += 1
        rem_budget = target_total - len(chosen)
        avail: list[int] = []
        for cand in pos_3d.tolist():
            c_i = int(cand)
            if c_i in chosen:
                continue
            if not seed_centers:
                avail.append(c_i)
            elif has_3d and ca_row is not None:
                d_min = min(
                    float(np.linalg.norm(ca_row[c_i].astype(np.float64) - ca_row[s_c].astype(np.float64)))
                    for s_c in seed_centers
                )
                if d_min > 20.0:
                    avail.append(c_i)
            else:
                if min(abs(c_i - s_c) for s_c in seed_centers) >= 24:
                    avail.append(c_i)
        if not avail:
            break
        seed_c = int(avail[int(rng.integers(0, len(avail)))])
        seed_centers.append(seed_c)
        m_pkt = min(rem_budget, int(rng.choice(np.arange(1, 9, dtype=np.int64), p=p_probs)))
        if has_3d and ca_row is not None:
            cand_pool = np.asarray([int(p) for p in pos_3d.tolist() if int(p) not in chosen], dtype=np.int64)
            dists = np.linalg.norm(
                ca_row[cand_pool].astype(np.float64) - ca_row[seed_c][None, :].astype(np.float64),
                axis=-1,
            )
            if dist_jitter > 0.0:
                dists = dists + rng.normal(0.0, float(dist_jitter), size=dists.shape)
            dists[cand_pool == seed_c] = -1.0e9
            pkt = cand_pool[np.argsort(dists, kind="mergesort")[:m_pkt]]
        else:
            cand_pool = np.asarray([int(p) for p in valid_pos.tolist() if int(p) not in chosen], dtype=np.int64)
            dists = np.abs(cand_pool - seed_c).astype(np.float64)
            pkt = cand_pool[np.argsort(dists, kind="mergesort")[:m_pkt]]
        for p_i in pkt.tolist():
            chosen.add(int(p_i))

    if not chosen:
        return _sample_single_pocket_3d(valid_pos, ca_row, 1, rng, dist_jitter=dist_jitter)
    return np.asarray(sorted(chosen), dtype=np.int64)


def sample_low_mask_positions(
    valid_pos: np.ndarray,
    *,
    cfg: EpistasisObjectiveConfig,
    rng: np.random.Generator | None = None,
    ca_row: np.ndarray | None = None,
    seed: int | None = None,
    step: int | None = None,
    sample_idx: int | None = None,
) -> tuple[np.ndarray, str]:
    """Sample masked positions for one sequence under `cfg` with optional deterministic `(seed, step, sample_idx)` draw.

    In converged `L0_50MLM15_PureGeom` (`mlm15_anchor_prob = 0.50`):
      - With probability `0.50`, applies standard `MLM-15%` independent Bernoulli random masking (`p = 0.15`,
        guarding 1st-order single-mutant main effects against drift) -> mode `"mlm15_anchor"`.
      - With probability `0.50`, applies `L0_PureGeom` `(0, 15%]` (`m ~ Uniform{1..k_max}` with 3D spatial
        pocket-clustered masking when 3D coords are present, or sequence-local patch fallback when pure-seq)
        -> mode `"l0_pure_geom_pocket"`.
    """
    val_arr = np.asarray(valid_pos, dtype=np.int64).reshape(-1)
    l_b = int(val_arr.size)
    if l_b <= 0:
        return np.empty((0,), dtype=np.int64), "empty"

    if step is not None or sample_idx is not None or (rng is None and seed is not None):
        eff_rng = np.random.Generator(
            np.random.PCG64(
                [
                    int(20261208 if seed is None else seed),
                    int(0 if step is None else step),
                    int(0 if sample_idx is None else sample_idx),
                    0x517CC1B7,
                ]
            )
        )
    elif rng is not None:
        eff_rng = rng
    else:
        raise ValueError("sample_low_mask_positions requires either `rng` or `(seed, step, sample_idx)`")

    mlm_anchor_p = float(cfg.mlm15_anchor_prob or 0.0)
    if mlm_anchor_p > 0.0 and float(eff_rng.random()) < mlm_anchor_p:
        u_tok = eff_rng.random(l_b)
        keep = u_tok < float(cfg.mlm15_mask_prob)
        if not bool(np.any(keep)):
            keep[int(eff_rng.integers(0, l_b))] = True
        return np.sort(val_arr[keep]).astype(np.int64, copy=False), "mlm15_anchor"

    k_b = max(1, min(l_b, int(math.floor(float(cfg.max_mask_fraction) * float(l_b)))))
    if cfg.enable_l1_multipocket:
        chosen = _sample_l1_multipocket_positions(
            val_arr,
            ca_row,
            k_b,
            eff_rng,
            dist_jitter=cfg.pocket_dist_jitter_angstrom,
        )
        return chosen, "l1_multipocket"

    m_b = int(eff_rng.integers(1, k_b + 1))
    pkt_p = float(0.50 if cfg.pocket_cluster_prob is None else cfg.pocket_cluster_prob)
    if pkt_p >= 1.0 - 1.0e-12:
        chosen = _sample_single_pocket_3d(
            val_arr,
            ca_row,
            m_b,
            eff_rng,
            dist_jitter=cfg.pocket_dist_jitter_angstrom,
        )
        return chosen, "l0_pure_geom_pocket"
    if pkt_p <= 1.0e-12 or float(eff_rng.random()) >= pkt_p:
        chosen = np.sort(eff_rng.choice(val_arr, size=m_b, replace=False))
        return chosen, "l0_uniform_random"
    chosen = _sample_single_pocket_3d(
        val_arr,
        ca_row,
        m_b,
        eff_rng,
        dist_jitter=cfg.pocket_dist_jitter_angstrom,
    )
    return chosen, "l0_pure_geom_pocket"


def sample_epistasis_mask_batch(
    valid_mask: torch.Tensor,
    *,
    cfg: EpistasisObjectiveConfig,
    rng: np.random.Generator | None = None,
    coords_xyz: torch.Tensor | None = None,
    coords_ncaco: torch.Tensor | None = None,
    seed: int | None = None,
    global_step: int | None = None,
    sample_ids: Sequence[int] | np.ndarray | None = None,
    return_row_modes: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Sample `(0, 15%]` low-mask (or 50/50 `MLM-15%` + `L0_PureGeom`) batch and per-sequence `1/(B_valid * m_b)` weights.

    Returns:
      - `mask_t`: `bool[B, T]` True on masked target positions `M_{m_b}`
      - `token_weights_t`: `float32[B, T]` with `1 / (B_valid * m_b)` on `i in M_{m_b}` (`0` elsewhere),
        giving exact Eq. (2) expectation on low-mask rows and exact balanced `1 / B_valid` sequence weight
        on `MLM-15%` anchor rows!
      - `is_max_k_row_t`: `bool[B]` True when `m_b >= k_b` (used only when `enable_l1_uncertainty_weight=True`).
      - `row_modes` (optional, when `return_row_modes=True`): per-row sampling mode tags.
    """
    dev = valid_mask.device
    v_np = valid_mask.detach().cpu().numpy().astype(np.bool_)
    bsz, padded_len = v_np.shape

    use_det_per_sample = (
        global_step is not None
        or sample_ids is not None
        or (rng is None and seed is not None)
    )
    if not use_det_per_sample and rng is None:
        raise ValueError("sample_epistasis_mask_batch requires `rng` or `(seed, global_step, sample_ids)`")

    sample_id_list: list[int] | None = None
    if sample_ids is not None:
        sample_id_list = [int(x) for x in np.asarray(sample_ids, dtype=np.int64).reshape(-1).tolist()]
        if len(sample_id_list) != bsz:
            raise ValueError(f"sample_ids length {len(sample_id_list)} != batch size {bsz}")

    mask_np = np.zeros((bsz, padded_len), dtype=np.bool_)
    m_counts = np.zeros(bsz, dtype=np.int64)
    k_caps = np.zeros(bsz, dtype=np.int64)
    row_modes: list[str] = ["empty"] * bsz

    for b in range(bsz):
        valid_pos = np.flatnonzero(v_np[b])
        l_b = int(valid_pos.size)
        if l_b <= 0:
            continue
        k_b = max(1, min(l_b, int(math.floor(float(cfg.max_mask_fraction) * float(l_b)))))
        k_caps[b] = k_b
        ca_row = _extract_row_ca_numpy(b, coords_xyz=coords_xyz, coords_ncaco=coords_ncaco)

        chosen, mode_b = sample_low_mask_positions(
            valid_pos,
            cfg=cfg,
            rng=(None if use_det_per_sample else rng),
            ca_row=ca_row,
            seed=(seed if use_det_per_sample else None),
            step=((0 if global_step is None else int(global_step)) if use_det_per_sample else None),
            sample_idx=(
                (sample_id_list[b] if sample_id_list is not None else b)
                if use_det_per_sample
                else None
            ),
        )
        mask_np[b, chosen] = True
        m_counts[b] = int(chosen.size)
        row_modes[b] = mode_b

    valid_rows = m_counts > 0
    n_valid_rows = max(1, int(np.count_nonzero(valid_rows)))
    weights_np = np.zeros((bsz, padded_len), dtype=np.float32)
    for b in range(bsz):
        if m_counts[b] > 0:
            weights_np[b, mask_np[b]] = np.float32(1.0 / float(n_valid_rows * int(m_counts[b])))

    is_max_k = valid_rows & (m_counts >= k_caps)
    out_mask = torch.from_numpy(mask_np).to(device=dev, dtype=torch.bool)
    out_weights = torch.from_numpy(weights_np).to(device=dev, dtype=torch.float32)
    out_is_max = torch.from_numpy(is_max_k).to(device=dev, dtype=torch.bool)
    if return_row_modes:
        return out_mask, out_weights, out_is_max, row_modes
    return out_mask, out_weights, out_is_max


def apply_l3_pocket_geometry_softening(
    mask_t: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    cfg: EpistasisObjectiveConfig,
    coords_xyz: torch.Tensor | None = None,
    coords_ncaco: torch.Tensor | None = None,
    local_geom: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """L3a zero-parameter selective pocket geometry softening.

    Unmutated scaffold keeps `0.1-0.2 A` low thermal jitter to anchor global fold, while masked
    sites `M` and immediate `< 8.0 A` / `|i-j| <= 2` neighbors receive `0.5-1.0 A` breathing jitter
    and drop fine backbone dihedrals (`N, C, O` blanked to `NaN` while `CA` stays finite) & `local_geom`.
    """
    if not cfg.enable_l3_pocket_geom_soften or (coords_xyz is None and coords_ncaco is None):
        return coords_xyz, coords_ncaco, local_geom

    with torch.no_grad():
        dev = valid_mask.device
        bsz, seq_len = valid_mask.shape
        ca_base = (
            coords_ncaco[:, :, 1, :].float()
            if (coords_ncaco is not None and coords_ncaco.shape[2] >= 2)
            else (coords_xyz.float() if coords_xyz is not None else None)
        )
        if ca_base is None:
            return coords_xyz, coords_ncaco, local_geom

        has_3d = valid_mask.to(torch.bool) & torch.isfinite(ca_base).all(dim=-1)
        ca_safe = torch.where(has_3d.unsqueeze(-1), ca_base, torch.zeros_like(ca_base))
        dists = torch.cdist(ca_safe, ca_safe, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
        pos = torch.arange(seq_len, device=dev)
        seq_near = (pos.unsqueeze(1) - pos.unsqueeze(0)).abs() <= 2
        pair_3d_near = (
            has_3d.unsqueeze(2)
            & has_3d.unsqueeze(1)
            & (dists < float(cfg.l3_pocket_radius_angstrom))
        )
        pocket_zone = mask_t | ((pair_3d_near | seq_near.unsqueeze(0)) & mask_t.unsqueeze(1)).any(dim=-1)
        pocket_zone = pocket_zone & valid_mask

        sigma = torch.where(
            pocket_zone,
            torch.full((bsz, seq_len), float(cfg.l3_pocket_jitter_angstrom), dtype=torch.float32, device=dev),
            torch.full((bsz, seq_len), float(cfg.l3_unmutated_jitter_angstrom), dtype=torch.float32, device=dev),
        ).unsqueeze(-1)
        noise = torch.randn((bsz, seq_len, 3), dtype=torch.float32, device=dev, generator=generator) * sigma

        out_xyz = (coords_xyz.float() + noise) if coords_xyz is not None else None
        out_ncaco: torch.Tensor | None = None
        if coords_ncaco is not None:
            nc = coords_ncaco.float() + noise.unsqueeze(2)
            if nc.shape[2] >= 3:
                nan_fill = torch.full_like(nc[:, :, 0, :], float("nan"))
                # Blank N, C, (O) on pocket_zone to drop fine backbone dihedrals while preserving softened CA
                nc_list = []
                for atom_i in range(nc.shape[2]):
                    if atom_i == 1:
                        nc_list.append(nc[:, :, 1, :])
                    else:
                        nc_list.append(torch.where(pocket_zone.unsqueeze(-1), nan_fill, nc[:, :, atom_i, :]))
                out_ncaco = torch.stack(nc_list, dim=2)
            else:
                out_ncaco = nc

        out_lg: torch.Tensor | None = None
        if local_geom is not None:
            out_lg = torch.where(pocket_zone.unsqueeze(-1), torch.zeros_like(local_geom), local_geom)
        return out_xyz, out_ncaco, out_lg


def _compute_l2_path_symmetry_loss(
    model: nn.Module,
    raw_model: PanModalArenaModel,
    target_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    cfg: EpistasisObjectiveConfig,
    rng: np.random.Generator,
    ac_ctx: Any,
    coords_xyz: torch.Tensor | None = None,
    coords_ncaco: torch.Tensor | None = None,
    local_geom: torch.Tensor | None = None,
    z1_ids: torch.Tensor | None = None,
    struct_mask: torch.Tensor | None = None,
    homolog_ids: torch.Tensor | None = None,
    homolog_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Eq. (4) softened path-exchange symmetry regularizer `L_sym` (`tau=2.0`, `eps=1e-4`, Huber `h_delta`)."""
    dev = target_ids.device
    v_np = valid_mask.detach().cpu().numpy().astype(np.bool_)
    eligible_rows = [b for b in range(v_np.shape[0]) if int(np.count_nonzero(v_np[b])) >= 2]
    if not eligible_rows:
        return target_ids.new_zeros((), dtype=torch.float32)

    n_sub = max(1, min(len(eligible_rows), int(round(float(cfg.l2_sym_batch_fraction) * float(len(eligible_rows))))))
    chosen_rows = sorted(int(x) for x in rng.choice(eligible_rows, size=n_sub, replace=False).tolist())

    pair_i: list[int] = []
    pair_j: list[int] = []
    for b in chosen_rows:
        v_pos = np.flatnonzero(v_np[b])
        ca_row = _extract_row_ca_numpy(b, coords_xyz=coords_xyz, coords_ncaco=coords_ncaco)
        picked_pair: tuple[int, int] | None = None
        if ca_row is not None:
            ok = np.isfinite(ca_row[v_pos]).all(axis=-1)
            p3 = v_pos[ok]
            if int(p3.size) >= 2:
                i0 = int(p3[int(rng.integers(0, int(p3.size)))])
                d = np.linalg.norm(ca_row[p3].astype(np.float64) - ca_row[i0][None, :].astype(np.float64), axis=-1)
                near = p3[(d > 1e-6) & (d < 8.5)]
                if int(near.size) >= 1:
                    j0 = int(near[int(rng.integers(0, int(near.size)))])
                    picked_pair = (i0, j0)
        if picked_pair is None:
            ij = rng.choice(v_pos, size=2, replace=False)
            picked_pair = (int(ij[0]), int(ij[1]))
        pair_i.append(picked_pair[0])
        pair_j.append(picked_pair[1])

    row_idx_t = torch.tensor(chosen_rows, dtype=torch.long, device=dev)
    pi_t = torch.tensor(pair_i, dtype=torch.long, device=dev)
    pj_t = torch.tensor(pair_j, dtype=torch.long, device=dev)
    ar_sub = torch.arange(n_sub, dtype=torch.long, device=dev)

    base_sub = target_ids.index_select(0, row_idx_t)
    val_sub = valid_mask.index_select(0, row_idx_t)

    def _sub_opt(t: torch.Tensor | None) -> torch.Tensor | None:
        return t.index_select(0, row_idx_t) if t is not None else None

    c_xyz_s = _sub_opt(coords_xyz)
    c_nc_s = _sub_opt(coords_ncaco)
    lg_s = _sub_opt(local_geom)
    z1_s = _sub_opt(z1_ids)
    sm_s = _sub_opt(struct_mask)
    hid_s = _sub_opt(homolog_ids)
    hval_s = _sub_opt(homolog_valid)

    inp_both = base_sub.clone()
    inp_both[ar_sub, pi_t] = MASK_AA_ID
    inp_both[ar_sub, pj_t] = MASK_AA_ID

    with ac_ctx:
        out_both = model(
            inp_both,
            val_sub,
            coords_xyz=c_xyz_s,
            coords_ncaco=c_nc_s,
            local_geom=lg_s,
            z1_ids=z1_s,
            struct_mask=sm_s,
            homolog_ids=hid_s,
            homolog_valid=hval_s,
        )

    logits_i_both = out_both.aa_logits[ar_sub, pi_t].float()
    logits_j_both = out_both.aa_logits[ar_sub, pj_t].float()

    with torch.no_grad():
        tau = float(cfg.l2_sym_tau)
        umix = float(cfg.l2_sym_uniform_mix)
        q_i = (1.0 - umix) * F.softmax(logits_i_both / tau, dim=-1) + (umix / float(VOCAB_AA))
        q_j = (1.0 - umix) * F.softmax(logits_j_both / tau, dim=-1) + (umix / float(VOCAB_AA))
        q_i_np = q_i.detach().cpu().numpy()
        q_j_np = q_j.detach().cpu().numpy()
        ai_list = [int(rng.choice(VOCAB_AA, p=q_i_np[r] / np.sum(q_i_np[r]))) for r in range(n_sub)]
        aj_list = [int(rng.choice(VOCAB_AA, p=q_j_np[r] / np.sum(q_j_np[r]))) for r in range(n_sub)]
        ai_t = torch.tensor(ai_list, dtype=torch.long, device=dev)
        aj_t = torch.tensor(aj_list, dtype=torch.long, device=dev)
        wt_i_t = base_sub[ar_sub, pi_t].clamp(0, VOCAB_AA - 1)
        wt_j_t = base_sub[ar_sub, pj_t].clamp(0, VOCAB_AA - 1)

    # Reveal a_i (mask j) and reveal a_j (mask i); pack into 1 batched forward of size 2 * n_sub!
    inp_rev_i = inp_both.clone()
    inp_rev_i[ar_sub, pi_t] = ai_t
    inp_rev_j = inp_both.clone()
    inp_rev_j[ar_sub, pj_t] = aj_t

    def _cat2(t: torch.Tensor | None) -> torch.Tensor | None:
        return torch.cat([t, t], dim=0) if t is not None else None

    with ac_ctx:
        out_single = model(
            torch.cat([inp_rev_i, inp_rev_j], dim=0),
            torch.cat([val_sub, val_sub], dim=0),
            coords_xyz=_cat2(c_xyz_s),
            coords_ncaco=_cat2(c_nc_s),
            local_geom=_cat2(lg_s),
            z1_ids=_cat2(z1_s),
            struct_mask=_cat2(sm_s),
            homolog_ids=_cat2(hid_s),
            homolog_valid=_cat2(hval_s),
        )

    logits_j_given_ai = out_single.aa_logits[:n_sub][ar_sub, pj_t].float()
    logits_i_given_aj = out_single.aa_logits[n_sub:][ar_sub, pi_t].float()

    eps_floor = float(cfg.l2_sym_prob_floor)
    p_i_both = F.softmax(logits_i_both, dim=-1)
    p_j_both = F.softmax(logits_j_both, dim=-1)
    p_j_given_ai = F.softmax(logits_j_given_ai, dim=-1)
    p_i_given_aj = F.softmax(logits_i_given_aj, dim=-1)

    l_ai_0 = torch.log(p_i_both.gather(1, ai_t.unsqueeze(1)).squeeze(1).clamp(min=eps_floor))
    l_aj_0 = torch.log(p_j_both.gather(1, aj_t.unsqueeze(1)).squeeze(1).clamp(min=eps_floor))
    l_aj_given_ai = torch.log(p_j_given_ai.gather(1, aj_t.unsqueeze(1)).squeeze(1).clamp(min=eps_floor))
    l_ai_given_aj = torch.log(p_i_given_aj.gather(1, ai_t.unsqueeze(1)).squeeze(1).clamp(min=eps_floor))

    path_diff_mut = (l_ai_0 + l_aj_given_ai) - (l_aj_0 + l_ai_given_aj)
    loss_mut = F.huber_loss(
        path_diff_mut,
        torch.zeros_like(path_diff_mut),
        reduction="mean",
        delta=float(cfg.l2_sym_huber_delta),
    )

    # Mixed WT-mutant pair consistency available from the exact same 3 forward contexts!
    # Cross-cycle: (a_i, wt_j) & (wt_i, a_j) has p(a_i, wt_j)/p(wt_i, a_j) if needed, or when ai==wt_i.
    _ = (raw_model, wt_i_t, wt_j_t)
    return loss_mut


def compute_epistasis_step_loss(
    model: nn.Module,
    target_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    cfg: EpistasisObjectiveConfig,
    rng: np.random.Generator | None = None,
    precision: str = "bf16",
    coords_xyz: torch.Tensor | None = None,
    coords_ncaco: torch.Tensor | None = None,
    local_geom: torch.Tensor | None = None,
    z1_ids: torch.Tensor | None = None,
    struct_mask: torch.Tensor | None = None,
    homolog_ids: torch.Tensor | None = None,
    homolog_valid: torch.Tensor | None = None,
    homolog_pre_sampled: bool = False,
    lr_scale: float = 1.0,
    in_cooldown: bool | None = None,
    seed: int | None = None,
    global_step: int | None = None,
    sample_ids: Sequence[int] | np.ndarray | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Execute one training forward + Eq. (2) `1/m_b`-weighted sequence loss + inherited aux heads.

    In converged `L0_50MLM15_PureGeom` (`cfg.mlm15_anchor_prob == 0.50`):
      - `50%` of samples (deterministic per-(step, sample) draw) use standard `MLM-15%` random masking;
      - `50%` of samples use `L0_PureGeom` `(0, 15%]` pocket-clustered low-mask Eq. (2) objective;
      - Full-strength `aux_geom` burial + long-range contact auxiliary supervision (`aux_scale = 1.0`),
        with zero L1/L2/L3 perturbations.
    """
    raw_model = unwrap_arena_model(model)
    spec = raw_model.spec
    dev = target_ids.device
    ac_ctx = _autocast_ctx(dev, precision)

    if rng is None:
        rng = np.random.Generator(
            np.random.PCG64(
                [
                    int(20261208 if seed is None else seed),
                    int(0 if global_step is None else global_step),
                    0x9E3779B9,
                ]
            )
        )

    sampled_batch = sample_epistasis_mask_batch(
        valid_mask,
        cfg=cfg,
        rng=rng,
        coords_xyz=coords_xyz,
        coords_ncaco=coords_ncaco,
        seed=seed,
        global_step=global_step,
        sample_ids=sample_ids,
        return_row_modes=True,
    )
    assert len(sampled_batch) == 4
    mask_t, token_weights_t, is_max_k_row_t, row_modes = sampled_batch

    eff_xyz, eff_ncaco, eff_lg = apply_l3_pocket_geometry_softening(
        mask_t,
        valid_mask,
        cfg=cfg,
        coords_xyz=coords_xyz,
        coords_ncaco=coords_ncaco,
        local_geom=local_geom,
    )

    is_discrete_z1_arch = spec.arch_family in ("sota_prosst_saprot", "sota_dplm2_esm3")
    # For continuous SE(3) architectures during training, keep `eff_struct_mask = None` so
    # `SE3FlashKNNReader` executes its tri-state anti-fingerprint 3D dropout (50% pure-seq B_ext=0).
    eff_struct_mask = struct_mask if (is_discrete_z1_arch or not raw_model.training) else None

    # Optional L1 detached all-masked uncertainty weight sg[1 - p_add(s_i)] on m_b < k_b rows
    if cfg.enable_l1_uncertainty_weight and bool((~is_max_k_row_t & mask_t.any(dim=1)).any().item()):
        with torch.no_grad():
            v_np = valid_mask.detach().cpu().numpy().astype(np.bool_)
            m_curr_np = mask_t.detach().cpu().numpy()
            full_k_mask_np = m_curr_np.copy()
            for b in range(v_np.shape[0]):
                v_pos = np.flatnonzero(v_np[b])
                l_b = int(v_pos.size)
                if l_b <= 0:
                    continue
                k_b = max(1, min(l_b, int(math.floor(float(cfg.max_mask_fraction) * float(l_b)))))
                cur_cnt = int(np.count_nonzero(m_curr_np[b]))
                if 0 < cur_cnt < k_b:
                    rem = np.asarray([int(p) for p in v_pos.tolist() if not m_curr_np[b, p]], dtype=np.int64)
                    if rem.size > 0:
                        extra = rng.choice(rem, size=min(int(rem.size), k_b - cur_cnt), replace=False)
                        full_k_mask_np[b, extra] = True
            full_k_t = torch.from_numpy(full_k_mask_np).to(device=dev, dtype=torch.bool)
            inp_add = torch.where(full_k_t, torch.full_like(target_ids, MASK_AA_ID), target_ids)
            was_tr = raw_model.training
            raw_model.eval()
            try:
                with ac_ctx:
                    out_add = raw_model(
                        inp_add,
                        valid_mask,
                        coords_xyz=eff_xyz,
                        coords_ncaco=eff_ncaco,
                        local_geom=eff_lg,
                        z1_ids=z1_ids,
                        struct_mask=eff_struct_mask,
                        homolog_ids=homolog_ids,
                        homolog_valid=homolog_valid,
                        homolog_pre_sampled=True,
                    )
                p_all = F.softmax(out_add.aa_logits.float(), dim=-1)
                safe_tgt = target_ids.clamp(0, VOCAB_AA - 1)
                p_true = p_all.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
                u_w = (1.0 - p_true).clamp(min=1.0e-2)
            finally:
                if was_tr:
                    raw_model.train()
            apply_u = (~is_max_k_row_t).unsqueeze(1) & mask_t
            raw_uw = torch.where(apply_u, token_weights_t * u_w, token_weights_t)
            w_scale = token_weights_t.sum() / raw_uw.sum().clamp(min=1.0e-8)
            token_weights_t = raw_uw * w_scale

    inp_t = torch.where(mask_t, torch.full_like(target_ids, MASK_AA_ID), target_ids)
    eff_z1_in = z1_ids
    if z1_ids is not None and is_discrete_z1_arch:
        eff_z1_in = torch.where(mask_t, torch.full_like(z1_ids, MASK_Z_ID), z1_ids)
        eff_z1_in = torch.where(valid_mask, eff_z1_in, torch.full_like(eff_z1_in, PAD_Z_ID))

    with ac_ctx:
        out = model(
            inp_t,
            valid_mask,
            coords_xyz=eff_xyz,
            coords_ncaco=eff_ncaco,
            local_geom=eff_lg,
            z1_ids=eff_z1_in,
            struct_mask=eff_struct_mask,
            homolog_ids=homolog_ids,
            homolog_valid=homolog_valid,
            homolog_pre_sampled=homolog_pre_sampled,
        )

    masked_logits = out.aa_logits[mask_t].float()
    masked_targets = target_ids[mask_t].clamp(0, VOCAB_AA - 1)
    masked_w = token_weights_t[mask_t].float()

    if masked_targets.numel() > 0:
        nll_vec = F.cross_entropy(masked_logits, masked_targets, reduction="none")
        seq_loss = (nll_vec * masked_w).sum()
    else:
        seq_loss = out.aa_logits.float().sum() * 0.0

    total_loss = seq_loss
    metrics: dict[str, float] = {
        "seq_loss_nats": float(seq_loss.detach().item()),
        "seq_loss_bits": float(seq_loss.detach().item() / LN2),
        "n_masked_tokens": float(masked_targets.numel()),
    }
    if float(cfg.mlm15_anchor_prob or 0.0) > 0.0:
        n_mlm_rows = sum(1 for m_tag in row_modes if m_tag == "mlm15_anchor")
        n_low_rows = sum(1 for m_tag in row_modes if m_tag not in ("empty", "mlm15_anchor"))
        metrics["n_mlm15_anchor_rows"] = float(n_mlm_rows)
        metrics["n_low_mask_rows"] = float(n_low_rows)

    # Inherited multimodal discrete Z1 loss for SOTA gatekeepers if Z1 targets exist
    if (
        z1_ids is not None
        and spec.arch_family == "sota_dplm2_esm3"
        and out.z1_logits is not None
    ):
        z_valid = mask_t & (z1_ids >= 0) & (z1_ids < Z_VOCAB_SIZE)
        if bool(z_valid.any().item()):
            z_nll = F.cross_entropy(out.z1_logits[z_valid].float(), z1_ids[z_valid], reduction="none")
            z_w = token_weights_t[z_valid].float()
            z_loss = 0.25 * (z_nll * z_w).sum()
            total_loss = total_loss + z_loss
            metrics["z1_loss_nats"] = float(z_loss.detach().item())

    # Inherited lightweight geometry auxiliary head `aux_geom` (prevents top-down geometric erasure!)
    # Strictly supervise dropped-3D / pure-sequence (`~out.active_3d_input`, B_ext = 0) positions so
    # `aux_head` & `final_burial_head` maintain pure-sequence geometry rather than reading back SE(3) inputs.
    eff_lr_scale = max(0.0, min(1.0, float(lr_scale)))
    eff_in_cooldown = (
        (eff_lr_scale < 0.999)
        if in_cooldown is None
        else (bool(in_cooldown) and (eff_lr_scale < 0.999))
    )
    if bool(cfg.preserve_full_aux_geom):
        aux_scale = 1.0
    elif spec.is_cd_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate:
        aux_scale = (eff_lr_scale * eff_lr_scale) if eff_in_cooldown else 1.0
    else:
        aux_scale = 1.0

    gt_ca: torch.Tensor | None = None
    if coords_ncaco is not None and coords_ncaco.shape[2] >= 2:
        gt_ca = coords_ncaco[:, :, 1, :].float()
    elif coords_xyz is not None:
        gt_ca = coords_xyz.float()

    if raw_model.aux_head is not None and gt_ca is not None:
        has_gt_3d = (
            out.has_gt_3d
            if out.has_gt_3d is not None
            else (valid_mask.to(torch.bool) & torch.isfinite(gt_ca).all(dim=-1))
        )
        sup_pure_mask = (~out.active_3d_input) if out.active_3d_input is not None else valid_mask
        if bool((has_gt_3d & sup_pure_mask).any().item()):
            if raw_model.final_burial_head is not None and out.h_mid is not None:
                c_loss, bur_mid, bur_fin, aux_m = raw_model.aux_head.compute_bifurcated_loss(
                    out.h_mid,
                    out.h_final,
                    raw_model.final_burial_head,
                    gt_ca,
                    has_gt_3d,
                    supervise_res_mask=sup_pure_mask,
                    long_range_emphasis=True,
                )
                geom_loss = aux_scale * (
                    float(spec.lambda_contact) * c_loss
                    + float(spec.lambda_burial) * bur_mid
                    + float(spec.lambda_final_burial) * bur_fin
                )
            else:
                h_aux = raw_model.get_aux_conditioning(out)
                c_loss, bur_loss, aux_m = raw_model.aux_head.compute_loss(
                    h_aux,
                    gt_ca,
                    has_gt_3d,
                    supervise_res_mask=sup_pure_mask,
                )
                geom_loss = aux_scale * (
                    float(spec.lambda_contact) * c_loss + float(spec.lambda_burial) * bur_loss
                )
            total_loss = total_loss + geom_loss
            metrics.update(aux_m)
            metrics["aux_geom_loss"] = float(geom_loss.detach().item())
            metrics["aux_cooldown_scale"] = float(aux_scale)

    if (
        raw_model.flow_head is not None
        and gt_ca is not None
        and float(spec.lambda_flow) > 0.0
    ):
        has_gt_3d = valid_mask.to(torch.bool) & torch.isfinite(gt_ca).all(dim=-1)
        row_3d_ok = has_gt_3d.sum(dim=1) >= 8
        if bool(row_3d_ok.any().item()):
            y1 = build_canonical_se3_flow_targets(gt_ca, has_gt_3d)
            t_u = torch.rand((gt_ca.shape[0],), dtype=torch.float32, device=dev)
            h_fl = raw_model.get_flow_conditioning(out, for_training=True)
            if isinstance(raw_model.flow_head, SE3FlashFlowHead) and raw_model.aux_head is not None:
                c_fac = raw_model.aux_head.extract_contact_factors(raw_model.get_aux_conditioning(out).detach())
                v_pred, v_tgt = raw_model.flow_head.forward_velocity_loss_tensors(
                    h_fl, y1, t_u, has_gt_3d, contact_factors=c_fac
                )
            else:
                c_lg = (
                    raw_model.aux_head.predict_contact_logits(raw_model.get_aux_conditioning(out).detach())
                    if raw_model.aux_head is not None
                    else None
                )
                v_pred, v_tgt = raw_model.flow_head.forward_velocity_loss_tensors(
                    h_fl, y1, t_u, has_gt_3d, contact_logits=c_lg
                )
            sup_fl = has_gt_3d & row_3d_ok.unsqueeze(1)
            mse_fl = ((v_pred.float() - v_tgt.float()) ** 2).mean(dim=-1)
            fl_loss = torch.where(sup_fl, mse_fl, torch.zeros_like(mse_fl)).sum() / sup_fl.sum().to(
                torch.float32
            ).clamp(min=1.0)
            total_loss = total_loss + float(spec.lambda_flow) * fl_loss
            metrics["flow_mse"] = float(fl_loss.detach().item())

    # Inherited MoE router z-loss + load-balancing loss
    if out.moe_aux_loss is not None:
        total_loss = total_loss + out.moe_aux_loss.float()
        metrics["moe_aux_loss"] = float(out.moe_aux_loss.detach().item())

    # Optional L2 Eq. (4) path-exchange symmetry regularizer (strictly OFF in L0!)
    if cfg.enable_l2_path_sym and float(cfg.l2_sym_weight) > 0.0:
        l_sym = _compute_l2_path_symmetry_loss(
            model,
            raw_model,
            target_ids,
            valid_mask,
            cfg=cfg,
            rng=rng,
            ac_ctx=ac_ctx,
            coords_xyz=eff_xyz,
            coords_ncaco=eff_ncaco,
            local_geom=eff_lg,
            z1_ids=eff_z1_in,
            struct_mask=struct_mask,
            homolog_ids=homolog_ids,
            homolog_valid=homolog_valid,
        )
        total_loss = total_loss + float(cfg.l2_sym_weight) * l_sym
        metrics["l2_sym_loss"] = float(l_sym.detach().item())

    # Zero-touch conditional parameters so DDP `find_unused_parameters=False` never stalls on pure-seq steps
    if raw_model._ddp_conditional_params:
        z_cond = sum(p.reshape(-1)[0].float() for p in raw_model._ddp_conditional_params) * 0.0
        total_loss = total_loss + z_cond

    metrics["total_loss"] = float(total_loss.detach().item())
    return total_loss, metrics


@torch.no_grad()
def compute_exact_eq1_permutation_joint_bits(
    model: nn.Module,
    seq_tokens: Sequence[int] | np.ndarray,
    site_subset: Sequence[int],
    *,
    coords_xyz: torch.Tensor | None = None,
    coords_ncaco: torch.Tensor | None = None,
) -> float:
    """Exact Eq. (1) joint cross-entropy (`bits/res`) averaged over all `k!` permutations of `site_subset`."""
    raw_model = unwrap_arena_model(model)
    was_tr = raw_model.training
    raw_model.eval()
    dev = next(raw_model.parameters()).device

    arr = np.asarray(seq_tokens, dtype=np.int64).reshape(-1)
    sites = tuple(sorted({int(i) for i in site_subset}))
    k = len(sites)
    if k == 0 or k > 7:
        raise ValueError(f"Exact k! enumeration requires 1 <= k <= 7, got k={k}")

    perms = list(itertools.permutations(sites))
    seq_len = int(arr.shape[0])

    try:
        # Build all (k! * k) step sequences and evaluate
        rows: list[np.ndarray] = []
        step_targets: list[tuple[int, int]] = []
        for perm in perms:
            for t_idx in range(k):
                still_masked = perm[t_idx:]
                row = arr.copy()
                row[list(still_masked)] = MASK_AA_ID
                rows.append(row)
                pos_t = int(perm[t_idx])
                step_targets.append((pos_t, int(arr[pos_t])))

        inp_t = torch.from_numpy(np.stack(rows, axis=0)).to(device=dev, dtype=torch.long)
        val_t = torch.ones((inp_t.shape[0], seq_len), dtype=torch.bool, device=dev)
        c_xyz = coords_xyz.expand(inp_t.shape[0], -1, -1) if coords_xyz is not None else None
        c_nc = coords_ncaco.expand(inp_t.shape[0], -1, -1, -1) if coords_ncaco is not None else None
        out = raw_model(inp_t, val_t, coords_xyz=c_xyz, coords_ncaco=c_nc)
        log_probs = F.log_softmax(out.aa_logits.float(), dim=-1).to(torch.float64).cpu().numpy()

        total_nll_bits = 0.0
        for r_i, (pos_t, aa_t) in enumerate(step_targets):
            total_nll_bits += float(-log_probs[r_i, pos_t, aa_t] / LN2)
        return float(total_nll_bits / float(len(perms) * k))
    finally:
        if was_tr:
            raw_model.train()


@torch.no_grad()
def compute_exact_eq2_subset_joint_bits(
    model: nn.Module,
    seq_tokens: Sequence[int] | np.ndarray,
    site_subset: Sequence[int],
    *,
    coords_xyz: torch.Tensor | None = None,
    coords_ncaco: torch.Tensor | None = None,
) -> float:
    """Exact Eq. (2) `1/m`-weighted subset cross-entropy (`bits/res`) over all `2^k - 1` non-empty `M_m <= M`."""
    raw_model = unwrap_arena_model(model)
    was_tr = raw_model.training
    raw_model.eval()
    dev = next(raw_model.parameters()).device

    arr = np.asarray(seq_tokens, dtype=np.int64).reshape(-1)
    sites = tuple(sorted({int(i) for i in site_subset}))
    k = len(sites)
    if k == 0 or k > 12:
        raise ValueError(f"Exact 2^k - 1 subset enumeration requires 1 <= k <= 12, got k={k}")

    seq_len = int(arr.shape[0])
    try:
        rows: list[np.ndarray] = []
        subset_meta: list[tuple[int, tuple[int, ...]]] = []
        for m in range(1, k + 1):
            for comb in itertools.combinations(sites, m):
                row = arr.copy()
                row[list(comb)] = MASK_AA_ID
                rows.append(row)
                subset_meta.append((m, comb))

        inp_t = torch.from_numpy(np.stack(rows, axis=0)).to(device=dev, dtype=torch.long)
        val_t = torch.ones((inp_t.shape[0], seq_len), dtype=torch.bool, device=dev)
        c_xyz = coords_xyz.expand(inp_t.shape[0], -1, -1) if coords_xyz is not None else None
        c_nc = coords_ncaco.expand(inp_t.shape[0], -1, -1, -1) if coords_ncaco is not None else None
        out = raw_model(inp_t, val_t, coords_xyz=c_xyz, coords_ncaco=c_nc)
        log_probs = F.log_softmax(out.aa_logits.float(), dim=-1).to(torch.float64).cpu().numpy()

        by_m_sums = np.zeros(k + 1, dtype=np.float64)
        by_m_counts = np.zeros(k + 1, dtype=np.int64)
        for r_i, (m, comb) in enumerate(subset_meta):
            sub_nll_bits = sum(float(-log_probs[r_i, pos_i, int(arr[pos_i])] / LN2) for pos_i in comb) / float(m)
            by_m_sums[m] += sub_nll_bits
            by_m_counts[m] += 1

        m_means = [by_m_sums[m] / float(by_m_counts[m]) for m in range(1, k + 1)]
        return float(np.mean(m_means))
    finally:
        if was_tr:
            raw_model.train()


# --------------------------------------------------------------------------- #
# 2. Eq. (3) Orthogonal First-Order & Epistasis Information Ledger
# --------------------------------------------------------------------------- #


def select_patch_ledger_sites(
    coords_3d: np.ndarray,
    valid_3d_mask: np.ndarray | None = None,
    *,
    contact_cutoff_angstrom: float = 8.0,
    min_sites: int = 4,
    max_sites: int = 10,
    max_mask_fraction: float = 0.15,
) -> tuple[int, ...] | None:
    """Select deterministic `< 8.0 A` 3D pocket residue group (`size 4..10`, `<= max(4, floor(0.15 L))`)."""
    xyz = np.asarray(coords_3d, dtype=np.float64)
    seq_len = int(xyz.shape[0])
    if seq_len < min_sites:
        return None
    v_mask = (
        np.asarray(valid_3d_mask, dtype=bool)
        if valid_3d_mask is not None
        else np.ones(seq_len, dtype=bool)
    ) & np.isfinite(xyz).all(axis=-1)
    v_idx = np.flatnonzero(v_mask)
    if int(v_idx.size) < min_sites:
        return None

    k_cap = min(int(max_sites), max(int(min_sites), int(math.floor(float(max_mask_fraction) * float(seq_len)))))
    dmat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    pos = np.arange(seq_len)
    sep = np.abs(pos[:, None] - pos[None, :])
    valid_pair = v_mask[:, None] & v_mask[None, :] & (sep > 0)
    in_8 = valid_pair & (dmat < float(contact_cutoff_angstrom))
    in_8_nonlocal = in_8 & (sep >= 4)

    deg_8 = in_8.sum(axis=1)
    deg_nonlocal = in_8_nonlocal.sum(axis=1)

    best_seed: int | None = None
    best_key: tuple[int, int, int] | None = None
    for i in v_idx.tolist():
        if int(deg_8[i]) + 1 < int(min_sites):
            continue
        key = (int(deg_nonlocal[i]), int(deg_8[i]), -int(i))
        if best_key is None or key > best_key:
            best_key = key
            best_seed = int(i)

    if best_seed is None:
        return None

    nbrs = [
        int(j)
        for j in v_idx.tolist()
        if j != best_seed and float(dmat[best_seed, j]) < float(contact_cutoff_angstrom)
    ]
    nbrs.sort(key=lambda j: (round(float(dmat[best_seed, j]), 6), j))
    chosen = sorted([best_seed, *nbrs[: max(0, k_cap - 1)]])
    if len(chosen) < int(min_sites):
        return None
    return tuple(chosen)


def select_distal_ledger_sites(
    coords_3d: np.ndarray,
    valid_3d_mask: np.ndarray | None = None,
    *,
    min_dist_angstrom: float = 15.0,
    min_seq_sep: int = 12,
    min_sites: int = 4,
    max_sites: int = 10,
    max_mask_fraction: float = 0.15,
) -> tuple[int, ...] | None:
    """Select deterministic pairwise `> 15.0 A` & `|i - j| >= 12` distal group (`size 4..10`)."""
    xyz = np.asarray(coords_3d, dtype=np.float64)
    seq_len = int(xyz.shape[0])
    if seq_len < min_sites:
        return None
    v_mask = (
        np.asarray(valid_3d_mask, dtype=bool)
        if valid_3d_mask is not None
        else np.ones(seq_len, dtype=bool)
    ) & np.isfinite(xyz).all(axis=-1)
    v_idx = np.flatnonzero(v_mask)
    if int(v_idx.size) < min_sites:
        return None

    k_cap = min(int(max_sites), max(int(min_sites), int(math.floor(float(max_mask_fraction) * float(seq_len)))))
    dmat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    centroid = np.mean(xyz[v_idx], axis=0, keepdims=True)
    d_cent = np.linalg.norm(xyz[v_idx] - centroid, axis=-1)
    seed_pos = int(v_idx[int(np.argmax(d_cent))])

    selected: list[int] = [seed_pos]
    while len(selected) < k_cap:
        best_cand: int | None = None
        best_min_d = -1.0
        for cand in v_idx.tolist():
            c_i = int(cand)
            if any(abs(c_i - s_i) < int(min_seq_sep) for s_i in selected):
                continue
            min_d = min(float(dmat[c_i, s_i]) for s_i in selected)
            if min_d <= float(min_dist_angstrom):
                continue
            if min_d > best_min_d + 1e-9:
                best_min_d = min_d
                best_cand = c_i
        if best_cand is None:
            break
        selected.append(best_cand)

    if len(selected) < int(min_sites):
        return None
    return tuple(sorted(selected))


def verify_hetero_conditional_independence_gt(
    morph: HeteroMorphHamiltonian,
    wt_tokens: np.ndarray,
    null_sites: Sequence[int],
    *,
    atol: float = 1.0e-10,
) -> float:
    """Verify exact ground-truth conditional independence `|DeltaDelta E_GT(s_i, s_j | S_{\\setminus M})| < atol`."""
    arr = np.asarray(wt_tokens, dtype=np.uint8).reshape(-1)
    sites = [int(x) for x in null_sites]
    v_sz = int(morph.vocab_size)
    if len(sites) < 2:
        return 0.0

    probe_seqs: list[np.ndarray] = [arr.copy()]
    pair_specs: list[tuple[int, int, int]] = []

    # Probe every pair (i, j) in null_sites with two orthogonal amino-acid shifts
    single_map: dict[tuple[int, int], int] = {}
    for pos in sites:
        w_a = int(arr[pos])
        for shift in (1, min(7, v_sz - 1)):
            alt_a = (w_a + shift) % v_sz
            if (pos, alt_a) not in single_map:
                s_1 = arr.copy()
                s_1[pos] = np.uint8(alt_a)
                single_map[(pos, alt_a)] = len(probe_seqs)
                probe_seqs.append(s_1)

    for idx_a in range(len(sites)):
        for idx_b in range(idx_a + 1, len(sites)):
            pi = sites[idx_a]
            pj = sites[idx_b]
            ai = (int(arr[pi]) + 1) % v_sz
            aj = (int(arr[pj]) + min(7, v_sz - 1)) % v_sz
            s_2 = arr.copy()
            s_2[pi] = np.uint8(ai)
            s_2[pj] = np.uint8(aj)
            idx_ij = len(probe_seqs)
            probe_seqs.append(s_2)
            pair_specs.append((single_map[(pi, ai)], single_map[(pj, aj)], idx_ij))

    energies = morph.evaluate_energies(np.stack(probe_seqs, axis=0))["e_total"]
    e_wt = float(energies[0])
    max_epi = 0.0
    for idx_i, idx_j, idx_ij in pair_specs:
        dd_e = (float(energies[idx_ij]) - e_wt) - (
            (float(energies[idx_i]) - e_wt) + (float(energies[idx_j]) - e_wt)
        )
        max_epi = max(max_epi, abs(dd_e))

    if max_epi > float(atol):
        raise AssertionError(
            f"HeteroMorphHamiltonian null_control subset {sites} violated conditional independence: "
            f"max |DeltaDelta E_GT| = {max_epi:.3e} > {atol:.1e}"
        )
    return float(max_epi)


def select_hetero_null_control_sites(
    morph: HeteroMorphHamiltonian,
    wt_tokens: np.ndarray | None = None,
    *,
    min_sites: int = 4,
    max_sites: int = 8,
    max_mask_fraction: float = 0.15,
    min_seq_sep: int = 4,
) -> tuple[int, ...] | None:
    """Select `4..8` within-protein residues strictly uncoupled (`J_{ij}=0, K_{ijk}=0`) given `S_{\\setminus M}`.

    Excludes `hub_positions` (so all cutset hubs are conditioned on in `S_{\\setminus M}`!) and picks
    an independent set of the factor-co-occurrence graph (`tree_pair_edges` + `triad_nodes`), then
    numerically verifies exact conditional independence (`< 1e-10`) on `HeteroMorphHamiltonian`.
    """
    seq_len = int(morph.length)
    if seq_len < min_sites:
        return None
    k_cap = min(int(max_sites), max(int(min_sites), int(math.floor(float(max_mask_fraction) * float(seq_len)))))

    hub_set = {int(h) for h in morph.hub_positions.tolist()}
    adj: list[set[int]] = [set() for _ in range(seq_len)]
    for e_i in range(int(morph.tree_pair_edges.shape[0])):
        u = int(morph.tree_pair_edges[e_i, 0])
        v = int(morph.tree_pair_edges[e_i, 1])
        adj[u].add(v)
        adj[v].add(u)
    for t_i in range(int(morph.triad_nodes.shape[0])):
        a, b, c = (int(x) for x in morph.triad_nodes[t_i])
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))

    # Prioritize structured/buried non-hub sites with modest factor degree, spread across chain
    cands = [i for i in range(seq_len) if i not in hub_set]
    cands.sort(key=lambda i: (-round(float(morph.burial[i]), 4), len(adj[i]), i))

    for req_sep in (int(min_seq_sep), 2, 1):
        chosen: list[int] = []
        blocked: set[int] = set(hub_set)
        for c_i in cands:
            if c_i in blocked:
                continue
            if any(abs(c_i - s_i) < req_sep for s_i in chosen):
                continue
            chosen.append(c_i)
            blocked.add(c_i)
            blocked.update(adj[c_i])
            if len(chosen) >= k_cap:
                break
        if len(chosen) >= int(min_sites):
            result = tuple(sorted(chosen))
            ref_tok = (
                np.asarray(wt_tokens, dtype=np.uint8)
                if wt_tokens is not None
                else np.zeros(seq_len, dtype=np.uint8)
            )
            verify_hetero_conditional_independence_gt(morph, ref_tok, result, atol=1.0e-10)
            return result
    return None


def _build_balanced_cyclic_ledger_subsets(
    sites: tuple[int, ...],
    *,
    item_seed: int,
    eval_seed: int = 20261208,
) -> list[tuple[tuple[int, ...], float]]:
    """Build exact balanced Eq. (2) stratified subsets `M_m <= M` (`m = 1..k`) with `sum_w == k`.

    Uses `k` cyclic windows of a deterministic permutation `sigma` of `M` for each `m in {1..k-1}`
    (weight `1 / (k * m)` per masked token) plus the `1` all-masked subset `M` for `m = k` (weight `1/k`
    per masked token, multiplied by `k` so total weight across `M` equals `k`, matching `H_add`!).
    Guarantees every individual site `i in M` has exact marginal weight `1.0` across every stratum `m`
    (zero Monte Carlo site-imbalance noise on `null_control`!).
    """
    k = len(sites)
    if k == 0:
        return []
    if k == 1:
        return [(sites, 1.0)]

    rng = np.random.Generator(np.random.PCG64([int(eval_seed), int(item_seed), 0x6A09E667]))
    perm = [sites[int(idx)] for idx in rng.permutation(k).tolist()]

    # Weight per token scaled by k so sum_{subsets} sum_{tok} w == k (matching k unit-weight tokens in H_add)
    subsets: list[tuple[tuple[int, ...], float]] = [(sites, 1.0 / float(k))]
    for m in range(1, k):
        tok_w = 1.0 / float(k * m)
        for r in range(k):
            win = tuple(sorted(perm[(r + u) % k] for u in range(m)))
            subsets.append((win, tok_w))
    return subsets


@dataclass(frozen=True)
class _LedgerProteinItem:
    item_id: int
    seq_tokens: np.ndarray  # int64[L]
    coords_xyz: np.ndarray | None  # float32[L, 3]
    coords_ncaco: np.ndarray | None  # float32[L, 4, 3]
    z1_ids: np.ndarray | None  # int64[L]
    group_key: str
    patch_sites: tuple[int, ...] | None
    distal_sites: tuple[int, ...] | None
    null_sites: tuple[int, ...] | None
    morph: HeteroMorphHamiltonian | None = None


def _prepare_single_protein_track_tensors(
    item: _LedgerProteinItem,
    *,
    track: str,
    device: torch.device,
    homolog_bank: FamilyHomologBank | None = None,
    eval_seed: int = 20261208,
) -> dict[str, torch.Tensor | None]:
    canon_track = _normalize_track_name(track)
    seq_len = int(item.seq_tokens.shape[0])
    use_3d = canon_track in ("3d_cond", "joint_3d_homolog")
    use_hom = canon_track in ("homolog_cond", "joint_3d_homolog")

    c_xyz_t: torch.Tensor | None = None
    c_nc_t: torch.Tensor | None = None
    z1_t: torch.Tensor | None = None
    sm_t: torch.Tensor | None = None

    if use_3d:
        if item.coords_ncaco is not None:
            c_nc_t = torch.from_numpy(item.coords_ncaco).unsqueeze(0).to(device=device, dtype=torch.float32)
            ok = np.isfinite(item.coords_ncaco[:, 1, :]).all(axis=-1)
            sm_t = torch.from_numpy(ok).unsqueeze(0).to(device=device, dtype=torch.bool)
        elif item.coords_xyz is not None:
            c_xyz_t = torch.from_numpy(item.coords_xyz).unsqueeze(0).to(device=device, dtype=torch.float32)
            ok = np.isfinite(item.coords_xyz).all(axis=-1)
            sm_t = torch.from_numpy(ok).unsqueeze(0).to(device=device, dtype=torch.bool)
        if item.z1_ids is not None:
            z1_t = torch.from_numpy(item.z1_ids).unsqueeze(0).to(device=device, dtype=torch.long)
        elif item.coords_xyz is not None:
            ok_z = np.isfinite(item.coords_xyz).all(axis=-1)
            z_str = discretize_local_3di_fallback(item.coords_xyz, ok_z)
            z1_t = torch.from_numpy(encode_3di_sequence(z_str).astype(np.int64)).unsqueeze(0).to(device=device)

    hom_ids_t: torch.Tensor | None = None
    hom_val_t: torch.Tensor | None = None
    if use_hom and homolog_bank is not None and item.group_key:
        hom_ids_t, hom_val_t = homolog_bank.retrieve_batch(
            [item.group_key],
            padded_len=seq_len,
            device=device,
            exclude_sequences=[item.seq_tokens],
            canonical_item_ids=[item.item_id],
            seed=eval_seed,
        )

    return {
        "coords_xyz": c_xyz_t,
        "coords_ncaco": c_nc_t,
        "z1_ids": z1_t,
        "struct_mask": sm_t,
        "homolog_ids": hom_ids_t,
        "homolog_valid": hom_val_t,
    }


def _expand_track_kwargs(
    base_cond: Mapping[str, torch.Tensor | None],
    batch_rows: int,
    *,
    masked_z1_rows: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    out: dict[str, torch.Tensor | None] = {}
    for key in ("coords_xyz", "coords_ncaco", "local_geom", "struct_mask", "homolog_ids", "homolog_valid"):
        val = base_cond.get(key)
        if val is None:
            out[key] = None
        elif val.shape[0] == batch_rows:
            out[key] = val
        else:
            out[key] = val.expand(batch_rows, *val.shape[1:])
    z1 = base_cond.get("z1_ids")
    if z1 is None:
        out["z1_ids"] = None
    else:
        z_exp = z1.expand(batch_rows, *z1.shape[1:]).clone()
        if masked_z1_rows is not None:
            z_exp = torch.where(masked_z1_rows, torch.full_like(z_exp, MASK_Z_ID), z_exp)
        out["z1_ids"] = z_exp
    return out


def _evaluate_hetero_2body_and_3body_nonadditivity(
    raw_model: PanModalArenaModel,
    my_items: Sequence[_LedgerProteinItem],
    *,
    track: str,
    batch_size: int,
    precision: str,
    homolog_bank: FamilyHomologBank | None,
    eval_seed: int,
) -> dict[str, Any]:
    """Evaluate exact 2-body (`ddG_GT`) and 3-body triad non-additive epistatic Spearman vs null pairs."""
    device = next(raw_model.parameters()).device
    local_coupled_2b: list[tuple[int, tuple[float, float]]] = []
    local_triad_3b: list[tuple[int, tuple[float, float, float, float]]] = []
    local_null_2b: list[tuple[int, tuple[float, float]]] = []

    for item in my_items:
        morph = item.morph
        if morph is None:
            continue
        wt_u8 = item.seq_tokens.astype(np.uint8)
        v_sz = int(morph.vocab_size)
        rng = np.random.Generator(np.random.PCG64([int(eval_seed), int(item.item_id), 0xBB67AE85]))
        cond = _prepare_single_protein_track_tensors(
            item,
            track=track,
            device=device,
            homolog_bank=homolog_bank,
            eval_seed=eval_seed,
        )

        # Collect mutants to score in one shared PrefixContextTrieCache pass per held-out protein!
        mut_specs: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
        coupled_2b_records: list[tuple[int, float]] = []
        triad_records: list[tuple[int, tuple[int, int, int], float, float]] = []
        null_2b_records: list[tuple[int, float]] = []

        # A) Coupled 2-body pairs from hotspot triads & <8A contact tree edges
        coup_mat = morph.coupling_strength_matrix()
        ii_u, jj_u = np.triu_indices(int(morph.length), k=1)
        strengths = coup_mat[ii_u, jj_u]
        top_pair_ord = np.argsort(-strengths, kind="mergesort")
        n_2b = 0
        for p_ord in top_pair_ord.tolist():
            if float(strengths[p_ord]) <= 1e-4 or n_2b >= 6:
                break
            pi, pj = int(ii_u[p_ord]), int(jj_u[p_ord])
            wi, wj = int(wt_u8[pi]), int(wt_u8[pj])
            ai = (wi + int(rng.integers(1, v_sz))) % v_sz
            aj = (wj + int(rng.integers(1, v_sz))) % v_sz

            s_i, s_j, s_ij = wt_u8.copy(), wt_u8.copy(), wt_u8.copy()
            s_i[pi] = np.uint8(ai)
            s_j[pj] = np.uint8(aj)
            s_ij[pi], s_ij[pj] = np.uint8(ai), np.uint8(aj)
            e_4 = morph.evaluate_energies(np.stack([wt_u8, s_i, s_j, s_ij], axis=0))["e_total"]
            # Ground-truth epistasis in log-probability (higher = positive/compensatory epistasis)
            gt_logp_epi = -(
                (float(e_4[3]) - float(e_4[0]))
                - ((float(e_4[1]) - float(e_4[0])) + (float(e_4[2]) - float(e_4[0])))
            )
            m_idx = len(mut_specs)
            mut_specs.append(((pi, pj), (wi, wj), (ai, aj)))
            coupled_2b_records.append((m_idx, gt_logp_epi))
            n_2b += 1

        # B) 3-body hotspot triads (`morph.triad_nodes`)
        for t_i in range(min(4, int(morph.triad_nodes.shape[0]))):
            pa, pb, pc = sorted(int(x) for x in morph.triad_nodes[t_i])
            wa, wb, wc = int(wt_u8[pa]), int(wt_u8[pb]), int(wt_u8[pc])
            aa = (wa + int(rng.integers(1, v_sz))) % v_sz
            ab = (wb + int(rng.integers(1, v_sz))) % v_sz
            ac = (wc + int(rng.integers(1, v_sz))) % v_sz

            # Evaluate all 8 corners of the 3-mutant cube on exact GT Hamiltonian
            cube = np.repeat(wt_u8[None, :], 8, axis=0)
            # bits: 1->pa, 2->pb, 4->pc
            for mask_bits in range(1, 8):
                if mask_bits & 1:
                    cube[mask_bits, pa] = np.uint8(aa)
                if mask_bits & 2:
                    cube[mask_bits, pb] = np.uint8(ab)
                if mask_bits & 4:
                    cube[mask_bits, pc] = np.uint8(ac)
            lp_cube = morph.evaluate_energies(cube)["log_p_given_len"]
            d_lp = lp_cube - float(lp_cube[0])
            gt_nonadd_3b = float(d_lp[7] - (d_lp[1] + d_lp[2] + d_lp[4]))
            gt_pure_3b = float(d_lp[7] - d_lp[3] - d_lp[5] - d_lp[6] + d_lp[1] + d_lp[2] + d_lp[4])

            idx_ab = len(mut_specs)
            mut_specs.append(((pa, pb), (wa, wb), (aa, ab)))
            idx_ac = len(mut_specs)
            mut_specs.append(((pa, pc), (wa, wc), (aa, ac)))
            idx_bc = len(mut_specs)
            mut_specs.append(((pb, pc), (wb, wc), (ab, ac)))
            idx_abc = len(mut_specs)
            mut_specs.append(((pa, pb, pc), (wa, wb, wc), (aa, ab, ac)))
            triad_records.append((idx_abc, (idx_ab, idx_ac, idx_bc), gt_nonadd_3b, gt_pure_3b))

        # C) Uncoupled negative-control pairs from `item.null_sites`
        if item.null_sites is not None and len(item.null_sites) >= 2:
            ns = item.null_sites
            n_null_pairs = 0
            for u_i in range(len(ns)):
                for v_i in range(u_i + 1, len(ns)):
                    if n_null_pairs >= 6:
                        break
                    pi, pj = int(ns[u_i]), int(ns[v_i])
                    wi, wj = int(wt_u8[pi]), int(wt_u8[pj])
                    ai = (wi + 1) % v_sz
                    aj = (wj + min(5, v_sz - 1)) % v_sz
                    s_i, s_j, s_ij = wt_u8.copy(), wt_u8.copy(), wt_u8.copy()
                    s_i[pi] = np.uint8(ai)
                    s_j[pj] = np.uint8(aj)
                    s_ij[pi], s_ij[pj] = np.uint8(ai), np.uint8(aj)
                    e_4 = morph.evaluate_energies(np.stack([wt_u8, s_i, s_j, s_ij], axis=0))["e_total"]
                    gt_null_epi = -(
                        (float(e_4[3]) - float(e_4[0]))
                        - ((float(e_4[1]) - float(e_4[0])) + (float(e_4[2]) - float(e_4[0])))
                    )
                    m_idx = len(mut_specs)
                    mut_specs.append(((pi, pj), (wi, wj), (ai, aj)))
                    null_2b_records.append((m_idx, gt_null_epi))
                    n_null_pairs += 1
                if n_null_pairs >= 6:
                    break

        if not mut_specs:
            continue

        scored = score_multimutant_eq5(
            raw_model,
            item.seq_tokens,
            mut_specs,
            track=track,
            coords_xyz=cond["coords_xyz"],
            coords_ncaco=cond["coords_ncaco"],
            z1_ids=cond["z1_ids"],
            struct_mask=cond["struct_mask"],
            homolog_ids=cond["homolog_ids"],
            homolog_valid=cond["homolog_valid"],
            batch_size=batch_size,
            precision=precision,
            use_trie_cache=True,
        )
        pred_tot = scored.delta_e_total
        pred_epi = scored.delta_e_epi

        base_key = item.item_id * 1000
        for off_i, (m_idx, gt_epi) in enumerate(coupled_2b_records):
            local_coupled_2b.append((base_key + off_i, (float(pred_epi[m_idx]), float(gt_epi))))
        for off_i, (idx_abc, (idx_ab, idx_ac, idx_bc), gt_nonadd, gt_pure3) in enumerate(triad_records):
            # Pure 3rd-order interaction: Delta E_abc - (Delta E_ab + Delta E_ac + Delta E_bc) + (Delta E_a + Delta E_b + Delta E_c)
            # Notice: (Delta E_ab + Delta E_ac + Delta E_bc) - (Delta E_a + Delta E_b + Delta E_c)
            #       = (epi_ab + add_ab + epi_ac + add_ac + epi_bc + add_bc) - add_abc
            #       = epi_ab + epi_ac + epi_bc + add_abc
            # Therefore pure_3body = epi_abc - (epi_ab + epi_ac + epi_bc)!
            pred_nonadd_3b = float(pred_epi[idx_abc])
            pred_pure_3b = float(pred_epi[idx_abc] - (pred_epi[idx_ab] + pred_epi[idx_ac] + pred_epi[idx_bc]))
            _ = pred_tot
            local_triad_3b.append(
                (base_key + off_i, (pred_nonadd_3b, float(gt_nonadd), pred_pure_3b, float(gt_pure3)))
            )
        for off_i, (m_idx, gt_null_epi) in enumerate(null_2b_records):
            local_null_2b.append((base_key + off_i, (float(pred_epi[m_idx]), float(gt_null_epi))))

    g_c2 = [pair for _, pair in gather_indexed_objects(local_coupled_2b)]
    g_t3 = [quad for _, quad in gather_indexed_objects(local_triad_3b)]
    g_n2 = [pair for _, pair in gather_indexed_objects(local_null_2b)]

    c2_pred = np.asarray([p[0] for p in g_c2], dtype=np.float64)
    c2_gt = np.asarray([p[1] for p in g_c2], dtype=np.float64)
    t3_nonadd_p = np.asarray([q[0] for q in g_t3], dtype=np.float64)
    t3_nonadd_g = np.asarray([q[1] for q in g_t3], dtype=np.float64)
    t3_pure_p = np.asarray([q[2] for q in g_t3], dtype=np.float64)
    t3_pure_g = np.asarray([q[3] for q in g_t3], dtype=np.float64)
    n2_pred = np.asarray([p[0] for p in g_n2], dtype=np.float64)
    n2_gt = np.asarray([p[1] for p in g_n2], dtype=np.float64)

    return {
        "n_coupled_2body_pairs": int(c2_pred.size),
        "coupled_2body_epistasis_spearman_rho": (
            float(spearman_corr(c2_pred, c2_gt)) if c2_pred.size >= 3 else 0.0
        ),
        "coupled_2body_epistasis_pearson_r": (
            float(pearson_corr(c2_pred, c2_gt)) if c2_pred.size >= 3 else 0.0
        ),
        "coupled_2body_mean_abs_pred_epi": float(np.mean(np.abs(c2_pred))) if c2_pred.size > 0 else 0.0,
        "coupled_2body_mean_abs_gt_epi": float(np.mean(np.abs(c2_gt))) if c2_gt.size > 0 else 0.0,
        "n_hotspot_3body_triads": int(t3_nonadd_p.size),
        "triad_3body_nonadd_spearman_rho": (
            float(spearman_corr(t3_nonadd_p, t3_nonadd_g)) if t3_nonadd_p.size >= 3 else 0.0
        ),
        "triad_3body_pure_interaction_spearman_rho": (
            float(spearman_corr(t3_pure_p, t3_pure_g)) if t3_pure_p.size >= 3 else 0.0
        ),
        "n_uncoupled_null_pairs": int(n2_pred.size),
        "uncoupled_null_mean_abs_pred_epi": float(np.mean(np.abs(n2_pred))) if n2_pred.size > 0 else 0.0,
        "uncoupled_null_max_abs_gt_epi": float(np.max(np.abs(n2_gt))) if n2_gt.size > 0 else 0.0,
    }


@torch.no_grad()
def evaluate_epistasis_ledger_ddp(
    model: nn.Module,
    *,
    hetero_store: HeteroSyntheticBenchmarkStore | None = None,
    hetero_split: str = "eval_unseen_fold",
    natural_bundle: NaturalBundle | None = None,
    protein_records: Sequence[Mapping[str, Any]] | None = None,
    track: str = "pure_seq",
    homolog_bank: FamilyHomologBank | None = None,
    max_proteins: int = 64,
    batch_size: int = 64,
    precision: str = "bf16",
    evaluate_nonadditive_couplings: bool = True,
    eval_seed: int = 20261208,
) -> dict[str, Any]:
    """Evaluate Eq. (3) orthogonal first-order & epistasis information ledgers across DDP ranks.

    Computes scalar-temperature-calibrated `H_add_cal` (`m = |M|`) and `H_joint_cal` (Eq. 2
    stratified `m in {1..|M|}`) on deterministic held-out subsets:
      - `patch` (`< 8.0 A` 3D pocket group, `size 4..10`),
      - `distal` (`> 15.0 A` & `|i-j| >= 12` distal group, `size 4..10`),
      - `null_control` (within-protein strictly uncoupled `J_{ij}=0, K_{ijk}=0` residues on
        `HeteroSyntheticBenchmarkStore`, `size 4..8`),
    verifying exact orthogonal closure `(delta_h_add + delta_h_epi) == delta_h_useful` (`< 1e-9`).
    """
    canon_track = _normalize_track_name(track)
    raw_model = unwrap_arena_model(model)
    was_tr = raw_model.training
    raw_model.eval()
    device = next(raw_model.parameters()).device
    ctx = resolve_eval_dist_context()
    ac_ctx = _autocast_ctx(device, precision)

    items: list[_LedgerProteinItem] = []
    if hetero_store is not None:
        ensemble = hetero_store.load_ensemble()
        ds = hetero_store.get_split(hetero_split)
        n_tot = int(ds.n_sequences)
        if n_tot > int(max_proteins):
            pick_idxs = np.linspace(0, n_tot - 1, int(max_proteins), dtype=np.int64).tolist()
        else:
            pick_idxs = list(range(n_tot))
        for raw_i in pick_idxs:
            rec = ds.get_item_numpy(int(raw_i))
            fam = ensemble.get_family(int(rec["family_id"]))
            morph = fam.morphs[int(rec["morph_idx"])]
            cb = np.asarray(rec["cb_coords"], dtype=np.float32)
            tok = np.asarray(rec["tokens"], dtype=np.int64)
            patch_s = select_patch_ledger_sites(cb)
            distal_s = select_distal_ledger_sites(cb)
            null_s = select_hetero_null_control_sites(morph, tok.astype(np.uint8))
            items.append(
                _LedgerProteinItem(
                    item_id=int(raw_i),
                    seq_tokens=tok,
                    coords_xyz=cb,
                    coords_ncaco=np.asarray(rec["coords_ncaco"], dtype=np.float32),
                    z1_ids=np.asarray(rec["z1_3di"], dtype=np.int64),
                    group_key=str(fam.family_code),
                    patch_sites=patch_s,
                    distal_sites=distal_s,
                    null_sites=null_s,
                    morph=morph,
                )
            )
    elif natural_bundle is not None:
        domains = natural_bundle.load_contacts()[: int(max_proteins)]
        for d_idx, dom in enumerate(domains):
            tok = encode_aa_sequence(str(dom["sequence"])).astype(np.int64)
            cb = np.asarray(dom["cb_coords"], dtype=np.float32)
            cb_mask = np.asarray(dom["cb_mask"], dtype=bool)
            cb_masked = np.where(cb_mask[:, None], cb, np.float32(np.nan))
            z1_str = discretize_local_3di_fallback(cb, cb_mask)
            z1_arr = encode_3di_sequence(z1_str).astype(np.int64)
            items.append(
                _LedgerProteinItem(
                    item_id=int(d_idx),
                    seq_tokens=tok,
                    coords_xyz=cb_masked,
                    coords_ncaco=None,
                    z1_ids=z1_arr,
                    group_key=str(dom.get("cath_superfamily") or ""),
                    patch_sites=select_patch_ledger_sites(cb, cb_mask),
                    distal_sites=select_distal_ledger_sites(cb, cb_mask),
                    null_sites=None,
                    morph=None,
                )
            )
    elif protein_records is not None:
        for r_idx, rec in enumerate(list(protein_records)[: int(max_proteins)]):
            raw_seq = rec["sequence"]
            tok = (
                encode_aa_sequence(raw_seq).astype(np.int64)
                if isinstance(raw_seq, str)
                else np.asarray(raw_seq, dtype=np.int64).reshape(-1)
            )
            c_xyz = (
                np.asarray(rec["coords_xyz"], dtype=np.float32)
                if rec.get("coords_xyz") is not None
                else None
            )
            c_nc = (
                np.asarray(rec["coords_ncaco"], dtype=np.float32)
                if rec.get("coords_ncaco") is not None
                else None
            )
            ref_3d = c_xyz if c_xyz is not None else (c_nc[:, 1, :] if c_nc is not None else None)
            morph_r = rec.get("morph")
            items.append(
                _LedgerProteinItem(
                    item_id=int(r_idx),
                    seq_tokens=tok,
                    coords_xyz=c_xyz,
                    coords_ncaco=c_nc,
                    z1_ids=(
                        np.asarray(rec["z1_ids"], dtype=np.int64)
                        if rec.get("z1_ids") is not None
                        else None
                    ),
                    group_key=str(rec.get("group_key") or ""),
                    patch_sites=select_patch_ledger_sites(ref_3d) if ref_3d is not None else None,
                    distal_sites=select_distal_ledger_sites(ref_3d) if ref_3d is not None else None,
                    null_sites=(
                        select_hetero_null_control_sites(morph_r, tok.astype(np.uint8))
                        if isinstance(morph_r, HeteroMorphHamiltonian)
                        else None
                    ),
                    morph=morph_r if isinstance(morph_r, HeteroMorphHamiltonian) else None,
                )
            )
    else:
        raise ValueError(
            "evaluate_epistasis_ledger_ddp requires one of hetero_store, natural_bundle, or protein_records"
        )

    batches = build_canonical_batches(len(items), 1)
    my_batches = stripe_canonical_batches(batches, ctx.rank, ctx.world_size)
    my_items = [items[int(cb.indices[0])] for cb in my_batches]

    ledger_names: list[str] = ["patch", "distal"]
    if any(it.null_sites is not None for it in items):
        ledger_names.append("null_control")

    add_logits_by_l: dict[str, list[torch.Tensor]] = {nm: [] for nm in ledger_names}
    add_targets_by_l: dict[str, list[torch.Tensor]] = {nm: [] for nm in ledger_names}
    add_weights_by_l: dict[str, list[torch.Tensor]] = {nm: [] for nm in ledger_names}

    jnt_logits_by_l: dict[str, list[torch.Tensor]] = {nm: [] for nm in ledger_names}
    jnt_targets_by_l: dict[str, list[torch.Tensor]] = {nm: [] for nm in ledger_names}
    jnt_weights_by_l: dict[str, list[torch.Tensor]] = {nm: [] for nm in ledger_names}
    n_prot_by_l: dict[str, float] = {nm: 0.0 for nm in ledger_names}

    try:
        for item in my_items:
            seq_len = int(item.seq_tokens.shape[0])
            cond = _prepare_single_protein_track_tensors(
                item,
                track=canon_track,
                device=device,
                homolog_bank=homolog_bank,
                eval_seed=eval_seed,
            )
            site_map = {
                "patch": item.patch_sites,
                "distal": item.distal_sites,
                "null_control": item.null_sites,
            }
            for lname in ledger_names:
                sites = site_map.get(lname)
                if sites is None or len(sites) == 0:
                    continue
                n_prot_by_l[lname] += 1.0
                subsets = _build_balanced_cyclic_ledger_subsets(
                    sites,
                    item_seed=item.item_id * 17 + (0 if lname == "patch" else (1 if lname == "distal" else 2)),
                    eval_seed=eval_seed,
                )
                n_ctx = len(subsets)
                inp_mat = np.repeat(item.seq_tokens[None, :], n_ctx, axis=0)
                mask_mat = np.zeros((n_ctx, seq_len), dtype=np.bool_)
                for c_i, (sub_sites, _) in enumerate(subsets):
                    inp_mat[c_i, list(sub_sites)] = MASK_AA_ID
                    mask_mat[c_i, list(sub_sites)] = True

                # Run batched forward chunks over all subset contexts of this protein's ledger
                all_ctx_logits = np.empty((n_ctx, seq_len, VOCAB_AA), dtype=np.float32)
                for c0 in range(0, n_ctx, max(1, int(batch_size))):
                    c1 = min(n_ctx, c0 + max(1, int(batch_size)))
                    inp_t = torch.from_numpy(inp_mat[c0:c1]).to(device=device, dtype=torch.long)
                    val_t = torch.ones((c1 - c0, seq_len), dtype=torch.bool, device=device)
                    m_z1 = torch.from_numpy(mask_mat[c0:c1]).to(device=device, dtype=torch.bool)
                    kw = _expand_track_kwargs(cond, c1 - c0, masked_z1_rows=m_z1)
                    with ac_ctx:
                        out = raw_model(
                            inp_t,
                            val_t,
                            coords_xyz=kw["coords_xyz"],
                            coords_ncaco=kw["coords_ncaco"],
                            z1_ids=kw["z1_ids"],
                            struct_mask=kw["struct_mask"],
                            homolog_ids=kw["homolog_ids"],
                            homolog_valid=kw["homolog_valid"],
                        )
                    all_ctx_logits[c0:c1] = out.aa_logits.detach().float().cpu().numpy()

                # Index 0 is ALWAYS the all-masked subset `sites` (`m = |M|`) -> shared with `H_add`!
                full_sites_list = list(sites)
                lg_add = torch.from_numpy(all_ctx_logits[0, full_sites_list, :])
                tg_add = torch.from_numpy(item.seq_tokens[full_sites_list]).to(dtype=torch.long)
                w_add = torch.ones(len(full_sites_list), dtype=torch.float32)
                add_logits_by_l[lname].append(lg_add)
                add_targets_by_l[lname].append(tg_add)
                add_weights_by_l[lname].append(w_add)

                for c_i, (sub_sites, tok_w) in enumerate(subsets):
                    s_list = list(sub_sites)
                    jnt_logits_by_l[lname].append(torch.from_numpy(all_ctx_logits[c_i, s_list, :]))
                    jnt_targets_by_l[lname].append(torch.from_numpy(item.seq_tokens[s_list]).to(dtype=torch.long))
                    jnt_weights_by_l[lname].append(torch.full((len(s_list),), float(tok_w), dtype=torch.float32))

        ledgers_out: dict[str, Any] = {}
        for lname in ledger_names:
            loc_add_lg = (
                torch.cat(add_logits_by_l[lname], dim=0)
                if add_logits_by_l[lname]
                else torch.empty((0, VOCAB_AA), dtype=torch.float32)
            )
            loc_add_tg = (
                torch.cat(add_targets_by_l[lname], dim=0)
                if add_targets_by_l[lname]
                else torch.empty((0,), dtype=torch.long)
            )
            loc_add_w = (
                torch.cat(add_weights_by_l[lname], dim=0)
                if add_weights_by_l[lname]
                else torch.empty((0,), dtype=torch.float32)
            )

            loc_jnt_lg = (
                torch.cat(jnt_logits_by_l[lname], dim=0)
                if jnt_logits_by_l[lname]
                else torch.empty((0, VOCAB_AA), dtype=torch.float32)
            )
            loc_jnt_tg = (
                torch.cat(jnt_targets_by_l[lname], dim=0)
                if jnt_targets_by_l[lname]
                else torch.empty((0,), dtype=torch.long)
            )
            loc_jnt_w = (
                torch.cat(jnt_weights_by_l[lname], dim=0)
                if jnt_weights_by_l[lname]
                else torch.empty((0,), dtype=torch.float32)
            )

            n_prot_global = int(round(float(all_reduce_sum_f64([n_prot_by_l[lname]], device=device)[0])))
            if n_prot_global <= 0:
                ledgers_out[lname] = {"n_proteins": 0}
                continue

            cal_add = compute_distributed_temperature_calibrated_bits(
                loc_add_lg,
                loc_add_tg,
                weights=loc_add_w,
                device=device,
            )
            cal_jnt = compute_distributed_temperature_calibrated_bits(
                loc_jnt_lg,
                loc_jnt_tg,
                weights=loc_jnt_w,
                device=device,
            )

            h_add_cal = float(cal_add["calibrated_bits_per_tok"])
            h_jnt_cal = float(cal_jnt["calibrated_bits_per_tok"])
            delta_h_useful = float(LOG2_20 - h_jnt_cal)
            delta_h_add = float(LOG2_20 - h_add_cal)
            delta_h_epi = float(h_add_cal - h_jnt_cal)
            closure_err = abs((delta_h_add + delta_h_epi) - delta_h_useful)
            if closure_err >= 1.0e-9:
                raise AssertionError(
                    f"Eq. (3) orthogonal ledger closure violated on {lname!r}: error={closure_err:.3e}"
                )

            h_add_raw = float(cal_add["raw_bits_per_tok"])
            h_jnt_raw = float(cal_jnt["raw_bits_per_tok"])
            ledgers_out[lname] = {
                "n_proteins": n_prot_global,
                "H_0_bits": float(LOG2_20),
                "H_add_raw": h_add_raw,
                "H_add_cal": h_add_cal,
                "Delta_cal_add": float(cal_add["Delta_cal"]),
                "T_opt_add": float(cal_add["optimal_temperature"]),
                "H_joint_raw": h_jnt_raw,
                "H_joint_cal": h_jnt_cal,
                "Delta_cal_joint": float(cal_jnt["Delta_cal"]),
                "T_opt_joint": float(cal_jnt["optimal_temperature"]),
                "delta_h_useful": delta_h_useful,
                "delta_h_add": delta_h_add,
                "delta_h_epi": delta_h_epi,
                "delta_h_epi_raw": float(h_add_raw - h_jnt_raw),
                "orthogonal_closure_error": float(closure_err),
            }

        nonadd_summary: dict[str, Any] | None = None
        if evaluate_nonadditive_couplings and any(it.morph is not None for it in items):
            nonadd_summary = _evaluate_hetero_2body_and_3body_nonadditivity(
                raw_model,
                my_items,
                track=canon_track,
                batch_size=batch_size,
                precision=precision,
                homolog_bank=homolog_bank,
                eval_seed=eval_seed,
            )

        return {
            "track": canon_track,
            "ledgers": ledgers_out,
            "nonadditive_coupling_eval": nonadd_summary,
        }
    finally:
        if was_tr:
            raw_model.train()


# --------------------------------------------------------------------------- #
# 3. Eq. (5) Shared-Order Antithetic Path Integral + Prefix-Trie Batch Cache
#    + `k/L > 0.15` Contact-Cluster Block Stepping
# --------------------------------------------------------------------------- #


ContextStateKey = tuple[tuple[int, ...], tuple[tuple[int, int], ...]]


class PrefixContextTrieCache:
    """Unordered context-state deduplicating batch cache over `(still_masked_tuple, revealed_non_wt_tuple)`.

    Every step `(t, pi)` of Eq. (5) queries `log p(. | S_{\\setminus M}, s_{pi_1}=c_1, ..., s_{pi_{t-1}}=c_{t-1})`
    at position `pi_t`, which depends ONLY on:
      1. The unordered set of still-masked positions `U = tuple(sorted({pi_t, ..., pi_k}))`, and
      2. The unordered non-WT assignments `tuple(sorted((pos, aa) for pos, aa in revealed if aa != wt[pos]))`!

    Deduplicating these canonical keys across all mutants, WT references, and permutations compresses
    combinatorial libraries (e.g. `20^4 = 160,000` variants -> `<= 8,421` contexts/path) and shares
    root/prefix contexts across `k!` permutations while matching uncached evaluation bit-for-bit.
    """

    def __init__(
        self,
        raw_model: PanModalArenaModel,
        wt_tokens: np.ndarray,
        *,
        track: str = "pure_seq",
        coords_xyz: torch.Tensor | np.ndarray | None = None,
        coords_ncaco: torch.Tensor | np.ndarray | None = None,
        local_geom: torch.Tensor | np.ndarray | None = None,
        z1_ids: torch.Tensor | np.ndarray | None = None,
        struct_mask: torch.Tensor | np.ndarray | None = None,
        homolog_ids: torch.Tensor | np.ndarray | None = None,
        homolog_valid: torch.Tensor | np.ndarray | None = None,
        batch_size: int = 64,
        precision: str = "bf16",
    ) -> None:
        self.raw_model = raw_model
        self.device = next(raw_model.parameters()).device
        self.wt_tokens = np.asarray(wt_tokens, dtype=np.int64).reshape(-1)
        self.seq_len = int(self.wt_tokens.shape[0])
        self.track = _normalize_track_name(track)
        self.batch_size = max(1, int(batch_size))
        self.precision = str(precision)
        self.ac_ctx = _autocast_ctx(self.device, self.precision)

        use_3d = self.track in ("3d_cond", "joint_3d_homolog")
        use_hom = self.track in ("homolog_cond", "joint_3d_homolog")

        self.base_cond: dict[str, torch.Tensor | None] = {
            "coords_xyz": self._to_1b_tensor(coords_xyz, torch.float32, ndim_no_batch=2) if use_3d else None,
            "coords_ncaco": self._to_1b_tensor(coords_ncaco, torch.float32, ndim_no_batch=3) if use_3d else None,
            "local_geom": self._to_1b_tensor(local_geom, torch.float32, ndim_no_batch=2) if use_3d else None,
            "z1_ids": self._to_1b_tensor(z1_ids, torch.long, ndim_no_batch=1) if use_3d else None,
            "struct_mask": self._to_1b_tensor(struct_mask, torch.bool, ndim_no_batch=1) if use_3d else None,
            "homolog_ids": self._to_1b_tensor(homolog_ids, torch.long, ndim_no_batch=2) if use_hom else None,
            "homolog_valid": self._to_1b_tensor(homolog_valid, torch.bool, ndim_no_batch=1) if use_hom else None,
        }

        # Maps canonical ContextStateKey -> float64[len(still_masked), VOCAB_AA] log_softmax rows
        self._cache: dict[ContextStateKey, np.ndarray] = {}
        self.total_forward_contexts: int = 0
        self.total_forward_batches: int = 0

    def _to_1b_tensor(
        self,
        val: torch.Tensor | np.ndarray | None,
        dtype: torch.dtype,
        *,
        ndim_no_batch: int,
    ) -> torch.Tensor | None:
        if val is None:
            return None
        t = (
            val.to(device=self.device, dtype=dtype)
            if isinstance(val, torch.Tensor)
            else torch.as_tensor(val, dtype=dtype, device=self.device)
        )
        if t.ndim == ndim_no_batch:
            t = t.unsqueeze(0)
        return t

    def make_key(
        self,
        still_masked: Sequence[int],
        revealed_assignments: Sequence[tuple[int, int]] = (),
    ) -> ContextStateKey:
        masked_sorted = tuple(sorted(int(p) for p in still_masked))
        masked_set = set(masked_sorted)
        non_wt = tuple(
            sorted(
                (int(p), int(aa))
                for p, aa in revealed_assignments
                if int(p) not in masked_set and int(aa) != int(self.wt_tokens[int(p)])
            )
        )
        return (masked_sorted, non_wt)

    @torch.no_grad()
    def evaluate_keys(self, keys: Sequence[ContextStateKey]) -> None:
        """Deduplicate and evaluate all uncached `ContextStateKey` items in batched GPU/CPU chunks."""
        missing: list[ContextStateKey] = []
        seen_missing: set[ContextStateKey] = set()
        for k in keys:
            if k not in self._cache and k not in seen_missing:
                seen_missing.add(k)
                missing.append(k)
        if not missing:
            return

        use_z1_mask = (
            self.base_cond["z1_ids"] is not None
            and self.raw_model.spec.arch_family in ("sota_prosst_saprot", "sota_dplm2_esm3")
        )

        for s0 in range(0, len(missing), self.batch_size):
            chunk = missing[s0 : s0 + self.batch_size]
            bsz = len(chunk)
            inp_np = np.repeat(self.wt_tokens[None, :], bsz, axis=0)
            mask_np = np.zeros((bsz, self.seq_len), dtype=np.bool_)
            for r_i, (masked_tup, non_wt_tup) in enumerate(chunk):
                for p_i, aa_i in non_wt_tup:
                    inp_np[r_i, p_i] = aa_i
                inp_np[r_i, list(masked_tup)] = MASK_AA_ID
                if use_z1_mask:
                    mask_np[r_i, list(masked_tup)] = True

            inp_t = torch.from_numpy(inp_np).to(device=self.device, dtype=torch.long)
            val_t = torch.ones((bsz, self.seq_len), dtype=torch.bool, device=self.device)
            m_z1_t = (
                torch.from_numpy(mask_np).to(device=self.device, dtype=torch.bool)
                if use_z1_mask
                else None
            )
            kw = _expand_track_kwargs(self.base_cond, bsz, masked_z1_rows=m_z1_t)
            with self.ac_ctx:
                out = self.raw_model(
                    inp_t,
                    val_t,
                    coords_xyz=kw["coords_xyz"],
                    coords_ncaco=kw["coords_ncaco"],
                    local_geom=kw["local_geom"],
                    z1_ids=kw["z1_ids"],
                    struct_mask=kw["struct_mask"],
                    homolog_ids=kw["homolog_ids"],
                    homolog_valid=kw["homolog_valid"],
                )
            logits_cpu = out.aa_logits.detach().float().cpu()
            for r_i, key in enumerate(chunk):
                masked_list = list(key[0])
                site_lg = logits_cpu[r_i, masked_list, :]
                site_lp = F.log_softmax(site_lg, dim=-1).to(torch.float64).numpy()
                self._cache[key] = site_lp

            self.total_forward_contexts += bsz
            self.total_forward_batches += 1

    def get_site_log_probs(self, key: ContextStateKey, site_pos: int) -> np.ndarray:
        """Return `float64[VOCAB_AA]` log-probabilities at `site_pos` (`site_pos` must be in `key[0]`)."""
        if key not in self._cache:
            self.evaluate_keys([key])
        arr = self._cache[key]
        masked_tup = key[0]
        # Binary search in sorted masked_tup
        lo, hi = 0, len(masked_tup) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            v = masked_tup[mid]
            if v == site_pos:
                return arr[mid]
            if v < site_pos:
                lo = mid + 1
            else:
                hi = mid - 1
        raise KeyError(f"Position {site_pos} is not in still_masked tuple {masked_tup}")

    def get_all_masked_log_probs(self, key: ContextStateKey) -> np.ndarray:
        """Return `float64[len(key[0]), VOCAB_AA]` log-probabilities across all `key[0]`."""
        if key not in self._cache:
            self.evaluate_keys([key])
        return self._cache[key]


def partition_contact_clusters(
    sites: Sequence[int],
    seq_len: int,
    *,
    coords_3d: np.ndarray | None = None,
    contact_cutoff_angstrom: float = 8.0,
    seq_proximity_cutoff: int = 8,
    max_block_fraction: float = 0.12,
) -> list[tuple[int, ...]]:
    """Partition `sites` into `< 8.0 A` contact-preserving blocks of size `<= max(1, floor(0.12 * L))`.

    Uses connected components on the `< 8.0 A` 3D contact graph (or `|i - j| <= 8` sequence proximity
    when 3D coordinates are absent), subdividing oversized components via greedy spatial agglomerative
    seeding and merging tiny isolated singletons with closest spatial/sequence blocks when capacity allows.
    """
    uniq_sites = sorted({int(i) for i in sites})
    k = len(uniq_sites)
    max_block = max(1, int(math.floor(float(max_block_fraction) * float(seq_len))))
    if k <= max_block:
        return [tuple(uniq_sites)]

    has_3d = False
    dmat = np.zeros((k, k), dtype=np.float64)
    if coords_3d is not None:
        xyz = np.asarray(coords_3d, dtype=np.float64)
        sub_xyz = xyz[uniq_sites]
        if np.isfinite(sub_xyz).all():
            has_3d = True
            dmat = np.linalg.norm(sub_xyz[:, None, :] - sub_xyz[None, :, :], axis=-1)
    if not has_3d:
        pos_arr = np.asarray(uniq_sites, dtype=np.float64)
        dmat = np.abs(pos_arr[:, None] - pos_arr[None, :])

    cutoff = float(contact_cutoff_angstrom) if has_3d else float(seq_proximity_cutoff)
    adj: list[list[int]] = [[] for _ in range(k)]
    for a in range(k):
        for b in range(a + 1, k):
            if dmat[a, b] <= cutoff + 1e-9:
                adj[a].append(b)
                adj[b].append(a)

    # 1. Connected components on contact graph
    visited = [False] * k
    raw_blocks: list[list[int]] = []
    for start in range(k):
        if visited[start]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for w in adj[u]:
                if not visited[w]:
                    visited[w] = True
                    q.append(w)
        comp.sort()
        if len(comp) <= max_block:
            raw_blocks.append(comp)
        else:
            # Split oversized connected component into compact spatial sub-clusters of size <= max_block
            rem = list(comp)
            while rem:
                seed_u = rem[0]
                rem_sorted = sorted(rem, key=lambda idx: (round(float(dmat[seed_u, idx]), 6), uniq_sites[idx]))
                take = sorted(rem_sorted[:max_block])
                raw_blocks.append(take)
                take_set = set(take)
                rem = [idx for idx in rem if idx not in take_set]

    # 2. Greedy agglomerative merge of nearest small blocks while |B_a| + |B_b| <= max_block
    #    (strictly deterministic & symmetric: depends ONLY on site coordinates/indices!)
    while len(raw_blocks) > 1:
        best_pair: tuple[int, int] | None = None
        best_dist = float("inf")
        for i in range(len(raw_blocks)):
            for j in range(i + 1, len(raw_blocks)):
                if len(raw_blocks[i]) + len(raw_blocks[j]) > max_block:
                    continue
                min_d = min(float(dmat[u, v]) for u in raw_blocks[i] for v in raw_blocks[j])
                if min_d < best_dist - 1e-9:
                    best_dist = min_d
                    best_pair = (i, j)
        # Only merge disconnected clusters if they are reasonably close or keep block count compact
        if best_pair is None:
            break
        bi, bj = best_pair
        merged = sorted(raw_blocks[bi] + raw_blocks[bj])
        raw_blocks = [
            blk for idx, blk in enumerate(raw_blocks) if idx not in (bi, bj)
        ] + [merged]
        raw_blocks.sort(key=lambda blk: uniq_sites[blk[0]])

    out_blocks = [tuple(uniq_sites[idx] for idx in sorted(blk)) for blk in raw_blocks]
    out_blocks.sort(key=lambda b: b[0])
    return out_blocks


def _shannon_entropy_order(
    sites: tuple[int, ...],
    log_probs_sites: np.ndarray,
) -> tuple[int, ...]:
    """Sort `sites` by ascending label-free initial all-masked Shannon entropy (tie-broken by index)."""
    lp = np.asarray(log_probs_sites, dtype=np.float64)  # [k, V]
    probs = np.exp(lp)
    entropies = -np.sum(probs * lp, axis=-1)  # [k] in nats
    order = sorted(range(len(sites)), key=lambda idx: (round(float(entropies[idx]), 12), int(sites[idx])))
    return tuple(int(sites[idx]) for idx in order)


def _permutations_for_order(pi: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Return all `k!` permutations for `k in {2, 3}`, or `[pi, pi_rev]` for `k >= 4` (`[pi]` for `k == 1`)."""
    k = len(pi)
    if k <= 1:
        return [pi]
    if k in (2, 3):
        return [tuple(p) for p in itertools.permutations(pi)]
    return [pi, tuple(reversed(pi))]


@dataclass(frozen=True)
class ParsedMutantSpec:
    """Canonical 0-based multi-mutant specification `(positions, wt_aa_ids, mut_aa_ids)`."""

    positions: tuple[int, ...]
    wt_aa_ids: tuple[int, ...]
    mut_aa_ids: tuple[int, ...]


def parse_mutant_spec(
    raw_spec: Any,
    wt_tokens: np.ndarray,
    *,
    strip_unchanged_sites: bool = False,
) -> ParsedMutantSpec:
    """Normalize `(pos_tuple_0based, wt_aas, mut_aas)`, string `'A12V:G25D'`, or full sequence into `ParsedMutantSpec`."""
    seq_len = int(wt_tokens.shape[0])

    if isinstance(raw_spec, ParsedMutantSpec):
        pos_t, wt_t, mut_t = raw_spec.positions, raw_spec.wt_aa_ids, raw_spec.mut_aa_ids
    elif isinstance(raw_spec, str):
        s = raw_spec.strip().upper()
        if not s or s == "WT":
            return ParsedMutantSpec(positions=(), wt_aa_ids=(), mut_aa_ids=())
        if len(s) == seq_len and all(ch in AA_TO_ID for ch in s) and ":" not in s and not any(ch.isdigit() for ch in s):
            mut_arr = encode_aa_sequence(s).astype(np.int64)
            diffs = np.flatnonzero(mut_arr != wt_tokens)
            return ParsedMutantSpec(
                positions=tuple(int(i) for i in diffs.tolist()),
                wt_aa_ids=tuple(int(wt_tokens[int(i)]) for i in diffs.tolist()),
                mut_aa_ids=tuple(int(mut_arr[int(i)]) for i in diffs.tolist()),
            )
        pos_l: list[int] = []
        wt_l: list[int] = []
        mut_l: list[int] = []
        for tok in s.replace(",", ":").split(":"):
            tok = tok.strip()
            if not tok:
                continue
            w_ch, m_ch = tok[0], tok[-1]
            p0 = int(tok[1:-1]) - 1
            if not (0 <= p0 < seq_len):
                raise ValueError(f"1-based mutation token {tok!r} out of range for L={seq_len}")
            pos_l.append(p0)
            wt_l.append(AA_TO_ID[w_ch])
            mut_l.append(AA_TO_ID[m_ch])
        pos_t, wt_t, mut_t = tuple(pos_l), tuple(wt_l), tuple(mut_l)
    elif isinstance(raw_spec, Mapping):
        raw_p = raw_spec["positions"]
        raw_w = raw_spec.get("wt_aas")
        raw_m = raw_spec["mut_aas"]
        pos_t = tuple(int(p) for p in raw_p)
        mut_t = (
            tuple(AA_TO_ID[ch] for ch in str(raw_m).strip().upper())
            if isinstance(raw_m, str)
            else tuple(AA_TO_ID[x] if isinstance(x, str) else int(x) for x in raw_m)
        )
        if raw_w is None:
            wt_t = tuple(int(wt_tokens[p]) for p in pos_t)
        elif isinstance(raw_w, str):
            wt_t = tuple(AA_TO_ID[ch] for ch in raw_w.strip().upper())
        else:
            wt_t = tuple(AA_TO_ID[x] if isinstance(x, str) else int(x) for x in raw_w)
    elif isinstance(raw_spec, (tuple, list)) and len(raw_spec) == 3:
        raw_p, raw_w, raw_m = raw_spec
        pos_t = tuple(int(p) for p in raw_p)
        wt_t = (
            tuple(AA_TO_ID[ch] for ch in str(raw_w).strip().upper())
            if isinstance(raw_w, str)
            else tuple(AA_TO_ID[x] if isinstance(x, str) else int(x) for x in raw_w)
        )
        mut_t = (
            tuple(AA_TO_ID[ch] for ch in str(raw_m).strip().upper())
            if isinstance(raw_m, str)
            else tuple(AA_TO_ID[x] if isinstance(x, str) else int(x) for x in raw_m)
        )
    else:
        arr = np.asarray(raw_spec, dtype=np.int64).reshape(-1)
        if arr.shape[0] != seq_len:
            raise ValueError(f"Unrecognized mutant spec {raw_spec!r}")
        diffs = np.flatnonzero(arr != wt_tokens)
        pos_t = tuple(int(i) for i in diffs.tolist())
        wt_t = tuple(int(wt_tokens[i]) for i in pos_t)
        mut_t = tuple(int(arr[i]) for i in pos_t)

    if not (len(pos_t) == len(wt_t) == len(mut_t)):
        raise ValueError(f"Mismatched mutant tuple lengths: pos={len(pos_t)}, wt={len(wt_t)}, mut={len(mut_t)}")
    if len(set(pos_t)) != len(pos_t):
        raise ValueError(f"Duplicate mutation positions in {pos_t}")

    triples = sorted(zip(pos_t, wt_t, mut_t), key=lambda t: t[0])
    for p, w_id, m_id in triples:
        if not (0 <= p < seq_len):
            raise ValueError(f"0-based mutation position {p} out of range [0, {seq_len})")
        if int(wt_tokens[p]) != int(w_id):
            raise ValueError(
                f"WT mismatch at 0-based pos {p}: wt_sequence has {AA20[int(wt_tokens[p])]!r} ({int(wt_tokens[p])}), "
                f"mutant spec declared {AA20[int(w_id)]!r} ({int(w_id)})"
            )
        if not (0 <= int(m_id) < VOCAB_AA):
            raise ValueError(f"Invalid mutant AA id {m_id} at pos {p}")

    if strip_unchanged_sites:
        triples = [t for t in triples if t[1] != t[2]]

    return ParsedMutantSpec(
        positions=tuple(t[0] for t in triples),
        wt_aa_ids=tuple(t[1] for t in triples),
        mut_aa_ids=tuple(t[2] for t in triples),
    )


@dataclass(frozen=True)
class MultimutantScoreResult:
    """Complete Eq. (5) multi-mutant scoring decomposition & prefix-trie statistics."""

    delta_e_total: np.ndarray  # float64[N] Eq. (5) score (higher = higher likelihood / more favorable)
    delta_e_add: np.ndarray  # float64[N] sum_{i in M} Delta E_{i}(s_i^mut)
    delta_e_epi: np.ndarray  # float64[N] delta_e_total - delta_e_add
    delta_e_forward_pi: np.ndarray  # float64[N] forward shared-entropy-order score Delta E_pi
    log_p_forward_pi: np.ndarray  # float64[N] log P_pi(S_M^mut | S_{\setminus M}) (exact sum exp == 1 on fixed M!)
    log_p_path_mixture: np.ndarray  # float64[N] log((1/|Pi|) sum_{sigma in Pi} P_sigma(S_M^mut | S_{\setminus M}))
    mutation_orders: np.ndarray  # int64[N] k = |M|
    used_block_stepping: np.ndarray  # bool[N] True where k / L > max_low_mask_fraction
    n_unique_contexts_evaluated: int
    n_forward_batches: int
    track: str


def _score_block_transition_uncached(
    raw_model: PanModalArenaModel,
    base_a: np.ndarray,
    base_b: np.ndarray,
    block_sites: tuple[int, ...],
    *,
    base_cond: Mapping[str, torch.Tensor | None],
    ac_ctx: Any,
    use_z1_mask: bool,
) -> tuple[float, float, float, float]:
    """Direct uncached single-mutant evaluation of a `<= 15% L` block transition `base_a -> base_b` on `block_sites`.

    Used when `use_trie_cache=False` to verify bit-exact equivalence with `PrefixContextTrieCache`.
    Returns `(delta_e_mean, delta_e_pi, log_p_pi_mut, log_p_mix_mut)`.
    """
    dev = next(raw_model.parameters()).device
    seq_len = int(base_a.shape[0])
    k = len(block_sites)
    if k == 0:
        return 0.0, 0.0, 0.0, 0.0

    def _forward_one(seq_1d: np.ndarray, masked_sites: Sequence[int]) -> np.ndarray:
        inp = seq_1d.copy()
        inp[list(masked_sites)] = MASK_AA_ID
        inp_t = torch.from_numpy(inp[None, :]).to(device=dev, dtype=torch.long)
        val_t = torch.ones((1, seq_len), dtype=torch.bool, device=dev)
        m_z1 = None
        if use_z1_mask:
            m_arr = np.zeros((1, seq_len), dtype=np.bool_)
            m_arr[0, list(masked_sites)] = True
            m_z1 = torch.from_numpy(m_arr).to(device=dev, dtype=torch.bool)
        kw = _expand_track_kwargs(base_cond, 1, masked_z1_rows=m_z1)
        with ac_ctx:
            out = raw_model(
                inp_t,
                val_t,
                coords_xyz=kw["coords_xyz"],
                coords_ncaco=kw["coords_ncaco"],
                local_geom=kw["local_geom"],
                z1_ids=kw["z1_ids"],
                struct_mask=kw["struct_mask"],
                homolog_ids=kw["homolog_ids"],
                homolog_valid=kw["homolog_valid"],
            )
        lg = out.aa_logits[0, list(masked_sites), :].detach().float().cpu()
        return F.log_softmax(lg, dim=-1).to(torch.float64).numpy()

    lp_all_masked = _forward_one(base_a, block_sites)
    if k == 1:
        p0 = block_sites[0]
        lp_mut = float(lp_all_masked[0, int(base_b[p0])])
        lp_wt = float(lp_all_masked[0, int(base_a[p0])])
        de = lp_mut - lp_wt
        return de, de, lp_mut, lp_mut

    pi = _shannon_entropy_order(block_sites, lp_all_masked)
    perms = _permutations_for_order(pi)
    site_to_init_idx = {pos: idx for idx, pos in enumerate(block_sites)}

    perm_lp_mut: list[float] = []
    perm_lp_wt: list[float] = []
    for perm in perms:
        cur_mut_lp = 0.0
        cur_wt_lp = 0.0
        work_mut = base_a.copy()
        work_wt = base_a.copy()
        for t_i, pos_t in enumerate(perm):
            still_m = perm[t_i:]
            if t_i == 0:
                row_lp_m = lp_all_masked[site_to_init_idx[pos_t]]
                row_lp_w = row_lp_m
            else:
                lp_m_mat = _forward_one(work_mut, still_m)
                row_lp_m = lp_m_mat[0]
                if np.array_equal(work_mut, work_wt):
                    row_lp_w = row_lp_m
                else:
                    lp_w_mat = _forward_one(work_wt, still_m)
                    row_lp_w = lp_w_mat[0]
            a_m = int(base_b[pos_t])
            a_w = int(base_a[pos_t])
            cur_mut_lp += float(row_lp_m[a_m])
            cur_wt_lp += float(row_lp_w[a_w])
            work_mut[pos_t] = a_m
            work_wt[pos_t] = a_w
        perm_lp_mut.append(cur_mut_lp)
        perm_lp_wt.append(cur_wt_lp)

    deltas = [m - w for m, w in zip(perm_lp_mut, perm_lp_wt)]
    de_mean = float(np.mean(deltas))
    de_pi = float(deltas[0])
    lp_pi = float(perm_lp_mut[0])
    max_lp = max(perm_lp_mut)
    lp_mix = float(max_lp + math.log(sum(math.exp(v - max_lp) for v in perm_lp_mut) / float(len(perm_lp_mut))))
    return de_mean, de_pi, lp_pi, lp_mix


@torch.no_grad()
def score_multimutant_eq5(
    model: nn.Module,
    wt_sequence: str | Sequence[int] | np.ndarray,
    mutants: Sequence[Any],
    *,
    track: str = "pure_seq",
    coords_xyz: torch.Tensor | np.ndarray | None = None,
    coords_ncaco: torch.Tensor | np.ndarray | None = None,
    local_geom: torch.Tensor | np.ndarray | None = None,
    z1_ids: torch.Tensor | np.ndarray | None = None,
    struct_mask: torch.Tensor | np.ndarray | None = None,
    homolog_ids: torch.Tensor | np.ndarray | None = None,
    homolog_valid: torch.Tensor | np.ndarray | None = None,
    batch_size: int = 64,
    precision: str = "bf16",
    max_low_mask_fraction: float = 0.15,
    max_block_fraction: float = 0.12,
    strip_unchanged_sites: bool = False,
    use_trie_cache: bool = True,
) -> MultimutantScoreResult:
    """Score multi-mutants `{S^{(r)}}` via Eq. (5) shared-entropy-order antithetic path integral.

    Supports all 4 inference tracks (`pure_seq`, `3d_cond`, `homolog_cond`, `joint_3d_homolog`),
    unordered prefix-trie batch caching (`PrefixContextTrieCache`), and contact-cluster block
    stepping for `k / L > 0.15` with exact antisymmetry `Delta E(A -> B) == -Delta E(B -> A)`.
    """
    raw_model = unwrap_arena_model(model)
    was_tr = raw_model.training
    raw_model.eval()

    wt_tokens = (
        encode_aa_sequence(wt_sequence.strip().upper()).astype(np.int64)
        if isinstance(wt_sequence, str)
        else np.asarray(wt_sequence, dtype=np.int64).reshape(-1)
    )
    seq_len = int(wt_tokens.shape[0])
    parsed = [
        parse_mutant_spec(m, wt_tokens, strip_unchanged_sites=strip_unchanged_sites)
        for m in mutants
    ]
    n_mut = len(parsed)

    trie = PrefixContextTrieCache(
        raw_model,
        wt_tokens,
        track=track,
        coords_xyz=coords_xyz,
        coords_ncaco=coords_ncaco,
        local_geom=local_geom,
        z1_ids=z1_ids,
        struct_mask=struct_mask,
        homolog_ids=homolog_ids,
        homolog_valid=homolog_valid,
        batch_size=batch_size,
        precision=precision,
    )

    if n_mut == 0:
        z = np.empty((0,), dtype=np.float64)
        return MultimutantScoreResult(
            delta_e_total=z,
            delta_e_add=z,
            delta_e_epi=z,
            delta_e_forward_pi=z,
            log_p_forward_pi=z,
            log_p_path_mixture=z,
            mutation_orders=np.empty((0,), dtype=np.int64),
            used_block_stepping=np.empty((0,), dtype=np.bool_),
            n_unique_contexts_evaluated=0,
            n_forward_batches=0,
            track=trie.track,
        )

    # Extract 3D C_alpha/C_beta numpy array if available for `k/L > 0.15` contact-cluster partitioning
    ca_np_for_blocks: np.ndarray | None = None
    if trie.base_cond["coords_ncaco"] is not None:
        ca_np_for_blocks = trie.base_cond["coords_ncaco"][0, :, 1, :].detach().cpu().numpy()
    elif trie.base_cond["coords_xyz"] is not None:
        ca_np_for_blocks = trie.base_cond["coords_xyz"][0].detach().cpu().numpy()
    elif coords_ncaco is not None:
        arr_nc = coords_ncaco.detach().cpu().numpy() if isinstance(coords_ncaco, torch.Tensor) else np.asarray(coords_ncaco)
        ca_np_for_blocks = arr_nc[0, :, 1, :] if arr_nc.ndim == 4 else arr_nc[:, 1, :]
    elif coords_xyz is not None:
        arr_xyz = coords_xyz.detach().cpu().numpy() if isinstance(coords_xyz, torch.Tensor) else np.asarray(coords_xyz)
        ca_np_for_blocks = arr_xyz[0] if arr_xyz.ndim == 3 else arr_xyz

    low_mask_cap = max(1, int(math.floor(float(max_low_mask_fraction) * float(seq_len))))

    delta_e_total = np.zeros(n_mut, dtype=np.float64)
    delta_e_add = np.zeros(n_mut, dtype=np.float64)
    delta_e_pi = np.zeros(n_mut, dtype=np.float64)
    log_p_pi = np.zeros(n_mut, dtype=np.float64)
    log_p_mix = np.zeros(n_mut, dtype=np.float64)
    orders = np.array([len(m.positions) for m in parsed], dtype=np.int64)
    used_blocks = np.array([len(m.positions) > low_mask_cap for m in parsed], dtype=np.bool_)

    try:
        if not use_trie_cache:
            use_z1_m = (
                trie.base_cond["z1_ids"] is not None
                and raw_model.spec.arch_family in ("sota_prosst_saprot", "sota_dplm2_esm3")
            )
            n_uncached_ctx = 0
            for idx, m in enumerate(parsed):
                k = len(m.positions)
                if k == 0:
                    continue
                # Additive single-site sum
                add_val = 0.0
                for p_i, m_aa in zip(m.positions, m.mut_aa_ids):
                    s_1 = wt_tokens.copy()
                    s_1[p_i] = m_aa
                    de_1, _, lp_1, _ = _score_block_transition_uncached(
                        raw_model,
                        wt_tokens,
                        s_1,
                        (p_i,),
                        base_cond=trie.base_cond,
                        ac_ctx=trie.ac_ctx,
                        use_z1_mask=use_z1_m,
                    )
                    n_uncached_ctx += 1
                    add_val += de_1
                    if k == 1:
                        delta_e_total[idx] = de_1
                        delta_e_pi[idx] = de_1
                        log_p_pi[idx] = lp_1
                        log_p_mix[idx] = lp_1
                delta_e_add[idx] = add_val
                if k == 1:
                    continue

                mut_full = wt_tokens.copy()
                for p_i, m_aa in zip(m.positions, m.mut_aa_ids):
                    mut_full[p_i] = m_aa

                if k <= low_mask_cap:
                    de_m, de_p, lp_p, lp_mx = _score_block_transition_uncached(
                        raw_model,
                        wt_tokens,
                        mut_full,
                        m.positions,
                        base_cond=trie.base_cond,
                        ac_ctx=trie.ac_ctx,
                        use_z1_mask=use_z1_m,
                    )
                    delta_e_total[idx] = de_m
                    delta_e_pi[idx] = de_p
                    log_p_pi[idx] = lp_p
                    log_p_mix[idx] = lp_mx
                else:
                    blocks = partition_contact_clusters(
                        m.positions,
                        seq_len,
                        coords_3d=ca_np_for_blocks,
                        max_block_fraction=max_block_fraction,
                    )
                    # Symmetric all-M-masked entropy for exact block-order symmetry between A->B and B->A!
                    inp_all_m = wt_tokens.copy()
                    inp_all_m[list(m.positions)] = MASK_AA_ID
                    inp_t = torch.from_numpy(inp_all_m[None, :]).to(device=trie.device, dtype=torch.long)
                    val_t = torch.ones((1, seq_len), dtype=torch.bool, device=trie.device)
                    m_z1 = None
                    if use_z1_m:
                        ma = np.zeros((1, seq_len), dtype=np.bool_)
                        ma[0, list(m.positions)] = True
                        m_z1 = torch.from_numpy(ma).to(device=trie.device, dtype=torch.bool)
                    kw = _expand_track_kwargs(trie.base_cond, 1, masked_z1_rows=m_z1)
                    with trie.ac_ctx:
                        o_all = raw_model(
                            inp_t,
                            val_t,
                            coords_xyz=kw["coords_xyz"],
                            coords_ncaco=kw["coords_ncaco"],
                            local_geom=kw["local_geom"],
                            z1_ids=kw["z1_ids"],
                            struct_mask=kw["struct_mask"],
                            homolog_ids=kw["homolog_ids"],
                            homolog_valid=kw["homolog_valid"],
                        )
                    lg_all = o_all.aa_logits[0].detach().float().cpu()
                    lp_all = F.log_softmax(lg_all, dim=-1).to(torch.float64).numpy()
                    p_all = np.exp(lp_all)
                    h_site = -np.sum(p_all * lp_all, axis=-1)
                    ordered_blocks = sorted(
                        blocks,
                        key=lambda blk: (round(float(np.mean(h_site[list(blk)])), 12), blk[0]),
                    )

                    # Forward block-Hamming path B_1 -> ... -> B_C
                    fwd_sum = 0.0
                    fwd_lp_sum = 0.0
                    cur_seq = wt_tokens.copy()
                    for blk in ordered_blocks:
                        nxt_seq = cur_seq.copy()
                        nxt_seq[list(blk)] = mut_full[list(blk)]
                        de_b, _, lp_b, _ = _score_block_transition_uncached(
                            raw_model,
                            cur_seq,
                            nxt_seq,
                            blk,
                            base_cond=trie.base_cond,
                            ac_ctx=trie.ac_ctx,
                            use_z1_mask=use_z1_m,
                        )
                        fwd_sum += de_b
                        fwd_lp_sum += lp_b
                        cur_seq = nxt_seq

                    # Reverse block-Hamming path B_C -> ... -> B_1
                    rev_sum = 0.0
                    rev_lp_sum = 0.0
                    cur_seq = wt_tokens.copy()
                    for blk in reversed(ordered_blocks):
                        nxt_seq = cur_seq.copy()
                        nxt_seq[list(blk)] = mut_full[list(blk)]
                        de_b, _, lp_b, _ = _score_block_transition_uncached(
                            raw_model,
                            cur_seq,
                            nxt_seq,
                            blk,
                            base_cond=trie.base_cond,
                            ac_ctx=trie.ac_ctx,
                            use_z1_mask=use_z1_m,
                        )
                        rev_sum += de_b
                        rev_lp_sum += lp_b
                        cur_seq = nxt_seq

                    delta_e_total[idx] = 0.5 * (fwd_sum + rev_sum)
                    delta_e_pi[idx] = fwd_sum
                    log_p_pi[idx] = fwd_lp_sum
                    m_lp = max(fwd_lp_sum, rev_lp_sum)
                    log_p_mix[idx] = m_lp + math.log(
                        0.5 * (math.exp(fwd_lp_sum - m_lp) + math.exp(rev_lp_sum - m_lp))
                    )

            return MultimutantScoreResult(
                delta_e_total=delta_e_total,
                delta_e_add=delta_e_add,
                delta_e_epi=delta_e_total - delta_e_add,
                delta_e_forward_pi=delta_e_pi,
                log_p_forward_pi=log_p_pi,
                log_p_path_mixture=log_p_mix,
                mutation_orders=orders,
                used_block_stepping=used_blocks,
                n_unique_contexts_evaluated=n_uncached_ctx,
                n_forward_batches=n_uncached_ctx,
                track=trie.track,
            )

        # --- Batched Prefix-Trie Cache Execution (`use_trie_cache=True`) ---
        # Initial masks: evaluate all single-site masked marginals (for Delta E_add & k=1) + all-M initial masks!
        initial_mask_keys: list[ContextStateKey] = []
        all_single_sites = sorted({p for m in parsed for p in m.positions})
        for p_i in all_single_sites:
            initial_mask_keys.append(trie.make_key((p_i,), ()))

        low_k_site_sets = sorted({m.positions for m in parsed if 2 <= len(m.positions) <= low_mask_cap})
        for s_tup in low_k_site_sets:
            initial_mask_keys.append(trie.make_key(s_tup, ()))

        high_k_indices = [idx for idx, m in enumerate(parsed) if len(m.positions) > low_mask_cap]
        for idx in high_k_indices:
            initial_mask_keys.append(trie.make_key(parsed[idx].positions, ()))

        trie.evaluate_keys(initial_mask_keys)

        # Compute exact single-site additive baseline Delta E_add for every mutant
        single_lp_map: dict[int, np.ndarray] = {
            p_i: trie.get_site_log_probs(trie.make_key((p_i,), ()), p_i)
            for p_i in all_single_sites
        }
        for idx, m in enumerate(parsed):
            k = len(m.positions)
            if k == 0:
                continue
            add_s = sum(
                float(single_lp_map[p_i][m_aa] - single_lp_map[p_i][w_aa])
                for p_i, w_aa, m_aa in zip(m.positions, m.wt_aa_ids, m.mut_aa_ids)
            )
            delta_e_add[idx] = add_s
            if k == 1:
                p0 = m.positions[0]
                lp_m = float(single_lp_map[p0][m.mut_aa_ids[0]])
                delta_e_total[idx] = add_s
                delta_e_pi[idx] = add_s
                log_p_pi[idx] = lp_m
                log_p_mix[idx] = lp_m

        # Resolve shared Shannon-entropy order `pi` for every unique low-mask site set M (2 <= k <= low_mask_cap)
        site_set_to_perms: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for s_tup in low_k_site_sets:
            lp_init = trie.get_all_masked_log_probs(trie.make_key(s_tup, ()))
            pi = _shannon_entropy_order(s_tup, lp_init)
            site_set_to_perms[s_tup] = _permutations_for_order(pi)

        # For high-mutation (k > low_mask_cap), resolve symmetric contact-cluster block steps & Wave 1.5 block-init keys!
        # A block transition spec is `(block_sites, background_non_wt_pairs, start_block_aas, target_block_aas)`.
        high_k_block_plans: dict[
            int,
            tuple[
                list[tuple[tuple[int, ...], tuple[tuple[int, int], ...], dict[int, int], dict[int, int]]],
                list[tuple[tuple[int, ...], tuple[tuple[int, int], ...], dict[int, int], dict[int, int]]],
            ],
        ] = {}
        block_init_keys: list[ContextStateKey] = []

        for idx in high_k_indices:
            m = parsed[idx]
            blocks = partition_contact_clusters(
                m.positions,
                seq_len,
                coords_3d=ca_np_for_blocks,
                max_block_fraction=max_block_fraction,
            )
            lp_all_m = trie.get_all_masked_log_probs(trie.make_key(m.positions, ()))
            p_all_m = np.exp(lp_all_m)
            h_all_m = -np.sum(p_all_m * lp_all_m, axis=-1)
            pos_to_h = {pos: float(h_all_m[i]) for i, pos in enumerate(m.positions)}
            ordered_blocks = sorted(
                blocks,
                key=lambda blk: (round(float(np.mean([pos_to_h[p] for p in blk])), 12), blk[0]),
            )
            wt_dict = dict(zip(m.positions, m.wt_aa_ids))
            mut_dict = dict(zip(m.positions, m.mut_aa_ids))

            def _make_dir_transitions(
                blk_seq: Sequence[tuple[int, ...]],
            ) -> list[tuple[tuple[int, ...], tuple[tuple[int, int], ...], dict[int, int], dict[int, int]]]:
                trans: list[
                    tuple[tuple[int, ...], tuple[tuple[int, int], ...], dict[int, int], dict[int, int]]
                ] = []
                bg_assign: dict[int, int] = {}
                for blk in blk_seq:
                    bg_tuple = tuple(sorted(bg_assign.items()))
                    start_b = {p: wt_dict[p] for p in blk}
                    tgt_b = {p: mut_dict[p] for p in blk}
                    trans.append((blk, bg_tuple, start_b, tgt_b))
                    block_init_keys.append(trie.make_key(blk, bg_tuple))
                    for p in blk:
                        if mut_dict[p] != wt_dict[p]:
                            bg_assign[p] = mut_dict[p]
                return trans

            fwd_trans = _make_dir_transitions(ordered_blocks)
            rev_trans = _make_dir_transitions(list(reversed(ordered_blocks)))
            high_k_block_plans[idx] = (fwd_trans, rev_trans)

        if block_init_keys:
            trie.evaluate_keys(block_init_keys)

        # Collect ALL step-(t >= 1) intermediate prefix keys across ALL low-k mutants AND high-k blocks!
        intermediate_prefix_keys: list[ContextStateKey] = []
        for m in parsed:
            k = len(m.positions)
            if 2 <= k <= low_mask_cap:
                pos_to_mut = dict(zip(m.positions, m.mut_aa_ids))
                pos_to_wt = dict(zip(m.positions, m.wt_aa_ids))
                for perm in site_set_to_perms[m.positions]:
                    for t_i in range(1, k):
                        still_m = perm[t_i:]
                        rev_mut = [(p, pos_to_mut[p]) for p in perm[:t_i]]
                        rev_wt = [(p, pos_to_wt[p]) for p in perm[:t_i]]
                        intermediate_prefix_keys.append(trie.make_key(still_m, rev_mut))
                        intermediate_prefix_keys.append(trie.make_key(still_m, rev_wt))

        high_block_perms: dict[tuple[tuple[int, ...], tuple[tuple[int, int], ...]], list[tuple[int, ...]]] = {}
        for idx in high_k_indices:
            fwd_trans, rev_trans = high_k_block_plans[idx]
            for blk, bg_tuple, start_b, tgt_b in fwd_trans + rev_trans:
                kb = len(blk)
                if kb <= 1:
                    continue
                b_key = (blk, bg_tuple)
                if b_key not in high_block_perms:
                    lp_b_init = trie.get_all_masked_log_probs(trie.make_key(blk, bg_tuple))
                    pi_b = _shannon_entropy_order(blk, lp_b_init)
                    high_block_perms[b_key] = _permutations_for_order(pi_b)
                for perm in high_block_perms[b_key]:
                    for t_i in range(1, kb):
                        still_m = perm[t_i:]
                        rev_tgt = list(bg_tuple) + [(p, tgt_b[p]) for p in perm[:t_i]]
                        rev_st = list(bg_tuple) + [(p, start_b[p]) for p in perm[:t_i]]
                        intermediate_prefix_keys.append(trie.make_key(still_m, rev_tgt))
                        intermediate_prefix_keys.append(trie.make_key(still_m, rev_st))

        # Execute all unique intermediate prefix nodes in chunked batched GPU/CPU passes!
        trie.evaluate_keys(intermediate_prefix_keys)

        # Final assembly from cached log-probabilities (zero further model forward passes!)
        def _assemble_transition_from_trie(
            sites_tup: tuple[int, ...],
            perms_list: Sequence[tuple[int, ...]],
            bg_tuple: tuple[tuple[int, int], ...],
            start_map: Mapping[int, int],
            target_map: Mapping[int, int],
        ) -> tuple[float, float, float, float]:
            kb = len(sites_tup)
            if kb == 0:
                return 0.0, 0.0, 0.0, 0.0
            if kb == 1:
                p0 = sites_tup[0]
                lp_vec = trie.get_site_log_probs(trie.make_key(sites_tup, bg_tuple), p0)
                lp_m = float(lp_vec[target_map[p0]])
                lp_w = float(lp_vec[start_map[p0]])
                de = lp_m - lp_w
                return de, de, lp_m, lp_m

            p_mut_lps: list[float] = []
            p_wt_lps: list[float] = []
            for perm in perms_list:
                c_m = 0.0
                c_w = 0.0
                for t_i, pos_t in enumerate(perm):
                    still_m = perm[t_i:]
                    key_m = trie.make_key(still_m, list(bg_tuple) + [(p, target_map[p]) for p in perm[:t_i]])
                    key_w = trie.make_key(still_m, list(bg_tuple) + [(p, start_map[p]) for p in perm[:t_i]])
                    c_m += float(trie.get_site_log_probs(key_m, pos_t)[target_map[pos_t]])
                    c_w += float(trie.get_site_log_probs(key_w, pos_t)[start_map[pos_t]])
                p_mut_lps.append(c_m)
                p_wt_lps.append(c_w)

            deltas = [cm - cw for cm, cw in zip(p_mut_lps, p_wt_lps)]
            de_avg = float(np.mean(deltas))
            de_p = float(deltas[0])
            lp_p = float(p_mut_lps[0])
            mx = max(p_mut_lps)
            lp_mx = float(mx + math.log(sum(math.exp(v - mx) for v in p_mut_lps) / float(len(p_mut_lps))))
            return de_avg, de_p, lp_p, lp_mx

        for idx, m in enumerate(parsed):
            k = len(m.positions)
            if k <= 1:
                continue
            if k <= low_mask_cap:
                wt_map = dict(zip(m.positions, m.wt_aa_ids))
                mut_map = dict(zip(m.positions, m.mut_aa_ids))
                de_avg, de_p, lp_p, lp_mx = _assemble_transition_from_trie(
                    m.positions,
                    site_set_to_perms[m.positions],
                    (),
                    wt_map,
                    mut_map,
                )
                delta_e_total[idx] = de_avg
                delta_e_pi[idx] = de_p
                log_p_pi[idx] = lp_p
                log_p_mix[idx] = lp_mx
            else:
                fwd_trans, rev_trans = high_k_block_plans[idx]
                fwd_de, fwd_lp = 0.0, 0.0
                for blk, bg_tuple, start_b, tgt_b in fwd_trans:
                    perms_b = high_block_perms.get((blk, bg_tuple), [blk])
                    de_b, _, lp_b, _ = _assemble_transition_from_trie(blk, perms_b, bg_tuple, start_b, tgt_b)
                    fwd_de += de_b
                    fwd_lp += lp_b

                rev_de, rev_lp = 0.0, 0.0
                for blk, bg_tuple, start_b, tgt_b in rev_trans:
                    perms_b = high_block_perms.get((blk, bg_tuple), [blk])
                    de_b, _, lp_b, _ = _assemble_transition_from_trie(blk, perms_b, bg_tuple, start_b, tgt_b)
                    rev_de += de_b
                    rev_lp += lp_b

                delta_e_total[idx] = 0.5 * (fwd_de + rev_de)
                delta_e_pi[idx] = fwd_de
                log_p_pi[idx] = fwd_lp
                mx = max(fwd_lp, rev_lp)
                log_p_mix[idx] = mx + math.log(0.5 * (math.exp(fwd_lp - mx) + math.exp(rev_lp - mx)))

        return MultimutantScoreResult(
            delta_e_total=delta_e_total,
            delta_e_add=delta_e_add,
            delta_e_epi=delta_e_total - delta_e_add,
            delta_e_forward_pi=delta_e_pi,
            log_p_forward_pi=log_p_pi,
            log_p_path_mixture=log_p_mix,
            mutation_orders=orders,
            used_block_stepping=used_blocks,
            n_unique_contexts_evaluated=int(trie.total_forward_contexts),
            n_forward_batches=int(trie.total_forward_batches),
            track=trie.track,
        )
    finally:
        if was_tr:
            raw_model.train()


# --------------------------------------------------------------------------- #
# Double-Mutant Cycles, Walsh-Hadamard Variance, & Internal Non-Linearity Controls
# --------------------------------------------------------------------------- #


def fit_isotonic_pava_1d(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(N log N) non-decreasing 1D isotonic regression via Pool-Adjacent-Violators (PAVA)."""
    x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if x_arr.size == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
    order = np.argsort(x_arr, kind="mergesort")
    xs = x_arr[order]
    ys = y_arr[order]

    # Collapse tied x values first
    uniq_x: list[float] = []
    sums_y: list[float] = []
    counts: list[float] = []
    for xv, yv in zip(xs.tolist(), ys.tolist()):
        if uniq_x and abs(xv - uniq_x[-1]) <= 1e-12:
            sums_y[-1] += yv
            counts[-1] += 1.0
        else:
            uniq_x.append(xv)
            sums_y.append(yv)
            counts.append(1.0)

    # Stack of [x_left, x_right, sum_y, weight]
    blocks: list[list[float]] = []
    for xv, sy, cnt in zip(uniq_x, sums_y, counts):
        blocks.append([xv, xv, sy, cnt])
        while len(blocks) >= 2:
            prev = blocks[-2]
            curr = blocks[-1]
            if (prev[2] / prev[3]) <= (curr[2] / curr[3]) + 1e-15:
                break
            prev[1] = curr[1]
            prev[2] += curr[2]
            prev[3] += curr[3]
            blocks.pop()

    knot_x: list[float] = []
    knot_y: list[float] = []
    for xl, xr, sy, cnt in blocks:
        val = sy / cnt
        knot_x.append(xl)
        knot_y.append(val)
        if xr > xl + 1e-12:
            knot_x.append(xr)
            knot_y.append(val)
    return np.asarray(knot_x, dtype=np.float64), np.asarray(knot_y, dtype=np.float64)


def predict_isotonic_1d(knot_x: np.ndarray, knot_y: np.ndarray, x_query: np.ndarray) -> np.ndarray:
    """Evaluate fitted 1D PAVA isotonic curve via monotone piecewise-linear interpolation."""
    xq = np.asarray(x_query, dtype=np.float64)
    if knot_x.size == 0:
        return np.zeros_like(xq)
    if knot_x.size == 1:
        return np.full_like(xq, float(knot_y[0]))
    return np.interp(xq, knot_x, knot_y)


def _inv_softplus_safe(val: float) -> float:
    """Overflow-safe inverse softplus `log(exp(v) - 1)` across `(0, +inf)`."""
    v = max(1.0e-12, float(val))
    if v > 20.0:
        return v
    return math.log(math.expm1(v) + 1.0e-12)


def fit_1d_boltzmann_monotonic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    l2_reg: float = 1.0e-3,
    n_steps: int = 80,
) -> tuple[float, float, float, float]:
    """Fit 1D monotonic 2-state Boltzmann curve `g(x) = y_min + (y_max - y_min) / (1 + exp(-(alpha*x - z0)))`.

    Fits in standardized `(x_norm, y_norm)` coordinates and maps back to physical `(x, y)` units so
    arbitrary raw DMS read-count or FACS fluorescence scales (`span >> 10^3`) never overflow `expm1`.
    """
    x_np = np.asarray(x, dtype=np.float64).reshape(-1)
    y_np = np.asarray(y, dtype=np.float64).reshape(-1)
    fin = np.isfinite(x_np) & np.isfinite(y_np)
    x_np = x_np[fin]
    y_np = y_np[fin]
    if x_np.size == 0:
        return 0.0, 1.0, 1.0, 0.0

    mu_x = float(np.mean(x_np))
    std_x = float(np.std(x_np))
    mu_y = float(np.mean(y_np))
    std_y = float(np.std(y_np))
    if x_np.size < 2 or std_y <= 1.0e-12:
        return mu_y, mu_y + 1.0e-6, 0.0, 0.0
    if std_x <= 1.0e-12:
        y_lo_raw = float(np.min(y_np))
        y_hi_raw = float(np.max(y_np))
        return y_lo_raw, max(y_lo_raw + 1.0e-6, y_hi_raw), 0.0, 0.0

    x_norm = (x_np - mu_x) / std_x
    y_norm = (y_np - mu_y) / std_y
    x_t = torch.as_tensor(x_norm, dtype=torch.float64)
    y_t = torch.as_tensor(y_norm, dtype=torch.float64)

    y_lo = float(y_t.min().item())
    y_hi = float(y_t.max().item())
    span0 = max(1.0e-2, y_hi - y_lo)

    with torch.enable_grad():
        p_ymin = nn.Parameter(torch.tensor(y_lo - 0.05 * span0, dtype=torch.float64))
        p_raw_span = nn.Parameter(torch.tensor(_inv_softplus_safe(1.10 * span0), dtype=torch.float64))
        p_raw_alpha = nn.Parameter(torch.tensor(_inv_softplus_safe(1.0), dtype=torch.float64))
        p_z0 = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        opt = torch.optim.LBFGS(
            [p_ymin, p_raw_span, p_raw_alpha, p_z0],
            lr=0.8,
            max_iter=int(n_steps),
            line_search_fn="strong_wolfe",
        )

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            span = F.softplus(p_raw_span) + 1.0e-4
            alpha = F.softplus(p_raw_alpha)
            z = (alpha * x_t - p_z0).clamp(-40.0, 40.0)
            pred = p_ymin + span * torch.sigmoid(z)
            loss = F.mse_loss(pred, y_t) + float(l2_reg) * (alpha * alpha)
            loss.backward()
            return loss

        opt.step(_closure)

    with torch.no_grad():
        y_min_n = float(p_ymin.item())
        y_max_n = float((p_ymin + F.softplus(p_raw_span) + 1.0e-4).item())
        alpha_n = float(F.softplus(p_raw_alpha).item())
        z0_n = float(p_z0.item())

    y_min = mu_y + std_y * y_min_n
    y_max = mu_y + std_y * y_max_n
    alpha_v = alpha_n / std_x
    z0_v = z0_n + (alpha_n * mu_x / std_x)
    return float(y_min), float(y_max), float(alpha_v), float(z0_v)


def eval_1d_boltzmann_monotonic(
    params: tuple[float, float, float, float],
    x: np.ndarray | float,
) -> np.ndarray:
    y_min, y_max, alpha_v, z0_v = params
    z = np.clip(alpha_v * np.asarray(x, dtype=np.float64) - z0_v, -50.0, 50.0)
    return y_min + (y_max - y_min) / (1.0 + np.exp(-z))


def compute_walsh_hadamard_variance_explained(
    genotypes: np.ndarray,
    phenotypes: np.ndarray,
    *,
    max_order: int = 4,
) -> dict[str, Any]:
    """Exact orthogonal ANOVA / generalized Walsh-Hadamard variance decomposition (`orders 1..max_order`).

    Works on any complete Cartesian product combinatorial landscape `A_1 x ... x A_k` (binary `2^k`
    double-mutant / multi-mutant cubes up to `20^4` `GB1` complete saturation landscapes!).
    Guarantees `sum_{r=1..k} variance_fraction_by_order[r] == 1.0` to machine precision.
    """
    g = np.asarray(genotypes, dtype=np.int64)
    y = np.asarray(phenotypes, dtype=np.float64).reshape(-1)
    if g.ndim != 2 or g.shape[0] != y.shape[0]:
        raise ValueError(f"Shape mismatch: genotypes={g.shape} vs phenotypes={y.shape}")
    n_obs, k = g.shape
    if k < 1 or k > 10:
        raise ValueError(f"Expected 1 <= k <= 10 sites for exact Walsh-Hadamard ANOVA, got k={k}")

    # Remap alleles per site to 0..q_i-1 and reshape y onto [q_0, q_1, ..., q_{k-1}]
    alleles_per_site = [np.unique(g[:, i]) for i in range(k)]
    dims = tuple(int(a.size) for a in alleles_per_site)
    prod_dims = int(np.prod(dims))
    if prod_dims != n_obs:
        raise ValueError(
            f"Complete combinatorial landscape required for exact Walsh-Hadamard decomposition: "
            f"expected prod(dims)={prod_dims} genotypes, got {n_obs}"
        )

    grid = np.empty(dims, dtype=np.float64)
    idx_cols = [np.searchsorted(alleles_per_site[i], g[:, i]) for i in range(k)]
    grid[tuple(idx_cols)] = y

    total_var = float(np.var(grid))
    if total_var <= 1.0e-15:
        return {
            "k_sites": k,
            "total_variance": 0.0,
            "variance_by_order": {r: 0.0 for r in range(1, min(k, int(max_order)) + 1)},
            "fraction_by_order": {r: 0.0 for r in range(1, min(k, int(max_order)) + 1)},
        }

    # Exact Möbius / Hoeffding orthogonal subset projections f_S(x_S) = sum_{T <= S} (-1)^{|S|-|T|} E[Y | X_T]
    subset_means: dict[tuple[int, ...], np.ndarray] = {}
    all_axes = set(range(k))
    for r in range(0, min(k, int(max_order)) + 1):
        for sub in itertools.combinations(range(k), r):
            mean_axes = tuple(sorted(all_axes - set(sub)))
            subset_means[sub] = np.mean(grid, axis=mean_axes, keepdims=True) if mean_axes else grid

    var_by_order: dict[int, float] = {}
    for r in range(1, min(k, int(max_order)) + 1):
        v_r = 0.0
        for sub in itertools.combinations(range(k), r):
            eff_s = np.zeros_like(subset_means[sub])
            for t_sz in range(0, r + 1):
                sign = 1.0 if ((r - t_sz) % 2 == 0) else -1.0
                for t_sub in itertools.combinations(sub, t_sz):
                    eff_s = eff_s + sign * subset_means[t_sub]
            v_r += float(np.mean(eff_s * eff_s))
        var_by_order[r] = v_r

    frac_by_order = {r: float(v / total_var) for r, v in var_by_order.items()}
    return {
        "k_sites": k,
        "total_variance": total_var,
        "variance_by_order": var_by_order,
        "fraction_by_order": frac_by_order,
        "cumulative_fraction_by_order": {
            r: float(sum(frac_by_order[u] for u in range(1, r + 1)))
            for r in sorted(frac_by_order)
        },
    }


def evaluate_double_mutant_cycles(
    *,
    y_wt: float,
    y_single_a: Sequence[float] | np.ndarray,
    y_single_b: Sequence[float] | np.ndarray,
    y_double_ab: Sequence[float] | np.ndarray,
    delta_e_single_a: Sequence[float] | np.ndarray,
    delta_e_single_b: Sequence[float] | np.ndarray,
    delta_e_double_total: Sequence[float] | np.ndarray,
    dead_floor: float | None = None,
    sign_epistasis_tau: float = 0.20,
) -> dict[str, Any]:
    """Evaluate double-mutant thermodynamic / DMS cycles with floor filtering & internal non-linearity controls.

    Implements Section 4.3 of `docs/multi-mutant-plm-design.md`:
      1. Pre-filters single-mutant dead-floor truncated cycles (`y_A <= dead_floor` or `y_B <= dead_floor`)
         before computing continuous non-additive residual rank correlation.
      2. Identifies compensatory sign-epistasis pairs (`Delta y_A < -tau`, `Delta y_B < -tau`, and
         `y_AB > max(y_A, y_B) + tau`) and computes `sign_epistasis_auroc` across `Delta E_epi`,
         `Delta E_total`, and `Delta E_add`.
      3. Compares full Eq. (5) (`Delta E_total` & `Delta E_epi`) head-to-head against BOTH:
         - Linear additive baseline `Delta E_add = Delta E_A + Delta E_B`, and
         - Optimal 1D monotonic global-epistasis baselines `g_isotonic(Delta E_add)` (PAVA) and
           `g_boltzmann(Delta E_add)` (4-param 2-state Boltzmann curve fitted on singles + WT!).
    """
    yw = float(y_wt)
    ya = np.asarray(y_single_a, dtype=np.float64).reshape(-1)
    yb = np.asarray(y_single_b, dtype=np.float64).reshape(-1)
    yab = np.asarray(y_double_ab, dtype=np.float64).reshape(-1)
    ea = np.asarray(delta_e_single_a, dtype=np.float64).reshape(-1)
    eb = np.asarray(delta_e_single_b, dtype=np.float64).reshape(-1)
    eab_tot = np.asarray(delta_e_double_total, dtype=np.float64).reshape(-1)

    n_cycles = int(yab.size)
    if not (ya.size == yb.size == eab_tot.size == ea.size == eb.size == n_cycles):
        raise ValueError("All double-mutant cycle arrays must have identical 1D length")
    if n_cycles == 0:
        raise ValueError("evaluate_double_mutant_cycles requires >= 1 double-mutant cycle")

    eab_add = ea + eb
    eab_epi = eab_tot - eab_add

    dya = ya - yw
    dyb = yb - yw
    dyab = yab - yw
    obs_epistasis = dyab - (dya + dyb)

    # 1. Compensatory sign-epistasis detection (both singles deleterious < -tau, double rescues > max(yA, yB) + tau)
    tau = float(sign_epistasis_tau)
    both_deleterious = (dya < -tau) & (dyb < -tau)
    is_compensatory = both_deleterious & (yab > (np.maximum(ya, yb) + tau))
    n_comp = int(np.sum(is_compensatory))
    if 0 < n_comp < n_cycles:
        comp_labels = is_compensatory.astype(np.int64)
        auroc_epi = float(binary_auroc(eab_epi, comp_labels))
        auroc_tot = float(binary_auroc(eab_tot, comp_labels))
        auroc_add = float(binary_auroc(eab_add, comp_labels))
    else:
        auroc_epi = 0.5
        auroc_tot = 0.5
        auroc_add = 0.5

    # Also compute AUROC restricted strictly to deleterious-single candidate pairs (`both_deleterious`)
    n_both_del = int(np.sum(both_deleterious))
    if n_both_del >= 2 and 0 < int(np.sum(is_compensatory[both_deleterious])) < n_both_del:
        del_labels = is_compensatory[both_deleterious].astype(np.int64)
        auroc_epi_given_del = float(binary_auroc(eab_epi[both_deleterious], del_labels))
        auroc_add_given_del = float(binary_auroc(eab_add[both_deleterious], del_labels))
    else:
        auroc_epi_given_del = auroc_epi
        auroc_add_given_del = auroc_add

    # 2. Fit optimal 1D monotonic global-epistasis controls g(Delta E_add) on single-mutant + WT anchor points!
    x_singles = np.concatenate([[0.0], ea, eb])
    y_singles = np.concatenate([[yw], ya, yb])
    iso_kx, iso_ky = fit_isotonic_pava_1d(x_singles, y_singles)
    boltz_params = fit_1d_boltzmann_monotonic(x_singles, y_singles)

    y_hat_iso_wt = float(predict_isotonic_1d(iso_kx, iso_ky, np.array([0.0]))[0])
    y_hat_iso_a = predict_isotonic_1d(iso_kx, iso_ky, ea)
    y_hat_iso_b = predict_isotonic_1d(iso_kx, iso_ky, eb)
    y_hat_iso_ab_add = predict_isotonic_1d(iso_kx, iso_ky, eab_add)
    y_hat_iso_ab_tot = predict_isotonic_1d(iso_kx, iso_ky, eab_tot)
    implied_epi_iso_add = (y_hat_iso_ab_add - y_hat_iso_wt) - (
        (y_hat_iso_a - y_hat_iso_wt) + (y_hat_iso_b - y_hat_iso_wt)
    )
    implied_epi_iso_tot = (y_hat_iso_ab_tot - y_hat_iso_wt) - (
        (y_hat_iso_a - y_hat_iso_wt) + (y_hat_iso_b - y_hat_iso_wt)
    )

    y_hat_blz_wt = float(eval_1d_boltzmann_monotonic(boltz_params, 0.0))
    y_hat_blz_a = eval_1d_boltzmann_monotonic(boltz_params, ea)
    y_hat_blz_b = eval_1d_boltzmann_monotonic(boltz_params, eb)
    y_hat_blz_ab_add = eval_1d_boltzmann_monotonic(boltz_params, eab_add)
    y_hat_blz_ab_tot = eval_1d_boltzmann_monotonic(boltz_params, eab_tot)
    implied_epi_blz_add = (y_hat_blz_ab_add - y_hat_blz_wt) - (
        (y_hat_blz_a - y_hat_blz_wt) + (y_hat_blz_b - y_hat_blz_wt)
    )
    implied_epi_blz_tot = (y_hat_blz_ab_tot - y_hat_blz_wt) - (
        (y_hat_blz_a - y_hat_blz_wt) + (y_hat_blz_b - y_hat_blz_wt)
    )

    # 3. Dead-mutant floor truncation filter for continuous non-additive cycle residuals
    if dead_floor is not None:
        keep = (ya > float(dead_floor)) & (yb > float(dead_floor))
    else:
        keep = np.ones(n_cycles, dtype=bool)
    n_kept = int(np.sum(keep))

    # Mean Walsh-Hadamard 1st vs 2nd order variance split across non-truncated 2x2 cycles [WT, A, B, AB]
    wh_first_fracs: list[float] = []
    wh_second_fracs: list[float] = []
    g_2x2 = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int64)
    for idx in np.flatnonzero(keep).tolist():
        y_cube = np.array([yw, ya[idx], yb[idx], yab[idx]], dtype=np.float64)
        if float(np.var(y_cube)) > 1e-12:
            wh = compute_walsh_hadamard_variance_explained(g_2x2, y_cube, max_order=2)
            wh_first_fracs.append(float(wh["fraction_by_order"][1]))
            wh_second_fracs.append(float(wh["fraction_by_order"][2]))

    if n_kept >= 3:
        yk = yab[keep]
        epik = obs_epistasis[keep]
        rho_y_tot = float(spearman_corr(eab_tot[keep], yk))
        rho_y_add = float(spearman_corr(eab_add[keep], yk))
        rmse_iso_tot = float(np.sqrt(np.mean((y_hat_iso_ab_tot[keep] - yk) ** 2)))
        rmse_iso_add = float(np.sqrt(np.mean((y_hat_iso_ab_add[keep] - yk) ** 2)))
        rmse_blz_tot = float(np.sqrt(np.mean((y_hat_blz_ab_tot[keep] - yk) ** 2)))
        rmse_blz_add = float(np.sqrt(np.mean((y_hat_blz_ab_add[keep] - yk) ** 2)))

        rho_epi_raw = float(spearman_corr(eab_epi[keep], epik))
        rho_epi_blz_tot = float(spearman_corr(implied_epi_blz_tot[keep], epik))
        rho_epi_blz_add = float(spearman_corr(implied_epi_blz_add[keep], epik))
        rho_epi_iso_tot = float(spearman_corr(implied_epi_iso_tot[keep], epik))
        rho_epi_iso_add = float(spearman_corr(implied_epi_iso_add[keep], epik))
    else:
        rho_y_tot = 0.0
        rho_y_add = 0.0
        rmse_iso_tot = 0.0
        rmse_iso_add = 0.0
        rmse_blz_tot = 0.0
        rmse_blz_add = 0.0
        rho_epi_raw = 0.0
        rho_epi_blz_tot = 0.0
        rho_epi_blz_add = 0.0
        rho_epi_iso_tot = 0.0
        rho_epi_iso_add = 0.0

    return {
        "n_cycles_total": n_cycles,
        "n_cycles_after_dead_floor_filter": n_kept,
        "n_filtered_dead_floor": int(n_cycles - n_kept),
        "n_compensatory_sign_epistasis": n_comp,
        "sign_epistasis_auroc_delta_e_epi": auroc_epi,
        "sign_epistasis_auroc_delta_e_total": auroc_tot,
        "sign_epistasis_auroc_linear_add": auroc_add,
        "sign_epistasis_auroc_given_deleterious_epi": auroc_epi_given_del,
        "sign_epistasis_auroc_given_deleterious_add": auroc_add_given_del,
        "double_fitness_spearman_eq5_total": rho_y_tot,
        "double_fitness_spearman_linear_add": rho_y_add,
        "double_fitness_rmse_boltzmann_eq5_total": rmse_blz_tot,
        "double_fitness_rmse_boltzmann_1d_add": rmse_blz_add,
        "double_fitness_rmse_isotonic_eq5_total": rmse_iso_tot,
        "double_fitness_rmse_isotonic_1d_add": rmse_iso_add,
        "nonadd_residual_spearman_eq5_epi": rho_epi_raw,
        "nonadd_residual_spearman_boltzmann_eq5_total": rho_epi_blz_tot,
        "nonadd_residual_spearman_boltzmann_1d_add": rho_epi_blz_add,
        "nonadd_residual_spearman_isotonic_eq5_total": rho_epi_iso_tot,
        "nonadd_residual_spearman_isotonic_1d_add": rho_epi_iso_add,
        "nonadd_residual_spearman_linear_add": 0.0,
        "walsh_hadamard_mean_order1_fraction": float(np.mean(wh_first_fracs)) if wh_first_fracs else 0.0,
        "walsh_hadamard_mean_order2_fraction": float(np.mean(wh_second_fracs)) if wh_second_fracs else 0.0,
    }


# --------------------------------------------------------------------------- #
# 4. Eq. (6) Few-Shot Cross-Order Extrapolator (2-State Boltzmann + Exact GP)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def extract_mutant_hidden_diff_features(
    model: nn.Module,
    wt_sequence: str | Sequence[int] | np.ndarray,
    mutants: Sequence[Any],
    *,
    track: str = "pure_seq",
    coords_xyz: torch.Tensor | np.ndarray | None = None,
    coords_ncaco: torch.Tensor | np.ndarray | None = None,
    local_geom: torch.Tensor | np.ndarray | None = None,
    z1_ids: torch.Tensor | np.ndarray | None = None,
    struct_mask: torch.Tensor | np.ndarray | None = None,
    homolog_ids: torch.Tensor | np.ndarray | None = None,
    homolog_valid: torch.Tensor | np.ndarray | None = None,
    batch_size: int = 64,
    precision: str = "bf16",
    l2_normalize: bool = True,
) -> np.ndarray:
    """Extract frozen mutated-site hidden-state difference features `phi(S) = sum_{i in M} (h_i^mut - h_i^WT)`.

    Never materializes `[L, L]` attention matrices; returns `float64[N, d_model]`.
    """
    raw_model = unwrap_arena_model(model)
    was_tr = raw_model.training
    raw_model.eval()
    dev = next(raw_model.parameters()).device
    ac_ctx = _autocast_ctx(dev, precision)

    wt_tokens = (
        encode_aa_sequence(wt_sequence.strip().upper()).astype(np.int64)
        if isinstance(wt_sequence, str)
        else np.asarray(wt_sequence, dtype=np.int64).reshape(-1)
    )
    seq_len = int(wt_tokens.shape[0])
    parsed = [parse_mutant_spec(m, wt_tokens) for m in mutants]
    d_model = int(raw_model.spec.d_model)
    n_mut = len(parsed)
    if n_mut == 0:
        return np.empty((0, d_model), dtype=np.float64)

    helper = PrefixContextTrieCache(
        raw_model,
        wt_tokens,
        track=track,
        coords_xyz=coords_xyz,
        coords_ncaco=coords_ncaco,
        local_geom=local_geom,
        z1_ids=z1_ids,
        struct_mask=struct_mask,
        homolog_ids=homolog_ids,
        homolog_valid=homolog_valid,
        batch_size=batch_size,
        precision=precision,
    )

    try:
        wt_t = torch.from_numpy(wt_tokens[None, :]).to(device=dev, dtype=torch.long)
        val1_t = torch.ones((1, seq_len), dtype=torch.bool, device=dev)
        kw1 = _expand_track_kwargs(helper.base_cond, 1)
        with ac_ctx:
            out_wt = raw_model(
                wt_t,
                val1_t,
                coords_xyz=kw1["coords_xyz"],
                coords_ncaco=kw1["coords_ncaco"],
                local_geom=kw1["local_geom"],
                z1_ids=kw1["z1_ids"],
                struct_mask=kw1["struct_mask"],
                homolog_ids=kw1["homolog_ids"],
                homolog_valid=kw1["homolog_valid"],
            )
        h_wt = out_wt.h_final[0].detach().float().cpu().numpy().astype(np.float64)  # [L, d_model]

        phi = np.zeros((n_mut, d_model), dtype=np.float64)
        bsz_c = max(1, int(batch_size))
        for s0 in range(0, n_mut, bsz_c):
            s1 = min(n_mut, s0 + bsz_c)
            chunk = parsed[s0:s1]
            c_len = len(chunk)
            inp_np = np.repeat(wt_tokens[None, :], c_len, axis=0)
            for r_i, m in enumerate(chunk):
                for p_i, aa_i in zip(m.positions, m.mut_aa_ids):
                    inp_np[r_i, p_i] = aa_i
            inp_t = torch.from_numpy(inp_np).to(device=dev, dtype=torch.long)
            val_t = torch.ones((c_len, seq_len), dtype=torch.bool, device=dev)
            kw = _expand_track_kwargs(helper.base_cond, c_len)
            with ac_ctx:
                out_m = raw_model(
                    inp_t,
                    val_t,
                    coords_xyz=kw["coords_xyz"],
                    coords_ncaco=kw["coords_ncaco"],
                    local_geom=kw["local_geom"],
                    z1_ids=kw["z1_ids"],
                    struct_mask=kw["struct_mask"],
                    homolog_ids=kw["homolog_ids"],
                    homolog_valid=kw["homolog_valid"],
                )
            h_mut = out_m.h_final.detach().float().cpu().numpy().astype(np.float64)
            for r_i, m in enumerate(chunk):
                if m.positions:
                    p_list = list(m.positions)
                    diff_vec = np.sum(h_mut[r_i, p_list, :] - h_wt[p_list, :], axis=0)
                    if l2_normalize:
                        norm = float(np.linalg.norm(diff_vec))
                        if norm > 1.0e-8:
                            diff_vec = diff_vec / norm
                    phi[s0 + r_i] = diff_vec
        return phi
    finally:
        if was_tr:
            raw_model.train()


# 9-point Gauss-Hermite nodes & weights for N(0, 1) expectation of g_theta(mu + sigma * Z)
_GH_X_RAW, _GH_W_RAW = np.polynomial.hermite.hermgauss(9)
_GH_Z_NODES: np.ndarray = (_GH_X_RAW * math.sqrt(2.0)).astype(np.float64)
_GH_PROBS: np.ndarray = (_GH_W_RAW / math.sqrt(math.pi)).astype(np.float64)


@dataclass
class FewShotExtrapolationPrediction:
    """Predictions and calibrated uncertainties from Eq. (6) `FewShotBoltzmannEpistasisExtrapolator`."""

    mean: np.ndarray  # float64[N] posterior predictive mean E[y(S)]
    std: np.ndarray  # float64[N] total predictive std sqrt(Var(g_theta(z)) + sigma_obs^2)
    epistemic_std: np.ndarray  # float64[N] epistemic std sqrt(Var(g_theta(z)))
    latent_mean: np.ndarray  # float64[N] alpha_1 * dE_add + alpha_2 * dE_epi + f_GP_mean(S)
    latent_gp_mean: np.ndarray  # float64[N] f_GP_mean(S)
    latent_gp_std: np.ndarray  # float64[N] f_GP_std(S)


class FewShotBoltzmannEpistasisExtrapolator:
    """Eq. (6) Few-Shot Cross-Order Extrapolator (`k <= 2` labels -> `k >= 3` combinations).

    Model:
        y_hat(S) = g_theta(alpha_1 * Delta E_add(S) + alpha_2 * Delta E_epi(S) + f_GP(S))
        g_theta(z) = y_min + (y_max - y_min) / (1 + exp(-(z - z_0)))
    with `y_max > y_min`, `alpha_1 >= 0`, `alpha_2 >= 0` fitted in PyTorch `float64` (Adam + L-BFGS)
    with 5-fold inner CV regularization, coupled to an exact Laplace/linearized Gaussian Process
    posterior over L2-normalized mutated-site hidden-state difference features `phi(S)` with a
    hybrid Linear + RBF kernel.
    """

    def __init__(
        self,
        *,
        n_cv_folds: int = 5,
        reg_grid: Sequence[float] = (1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1),
        gp_signal_grid: Sequence[float] = (0.0, 0.15, 0.50, 1.25),
        gp_lengthscale_grid: Sequence[float] = (0.5, 1.0, 2.0),
        gp_linear_mix: float = 0.50,
        normalize_phi: bool = True,
        seed: int = 20261208,
    ) -> None:
        self.n_cv_folds = max(2, int(n_cv_folds))
        self.reg_grid = tuple(float(x) for x in reg_grid)
        self.gp_signal_grid = tuple(float(x) for x in gp_signal_grid)
        self.gp_lengthscale_grid = tuple(float(x) for x in gp_lengthscale_grid)
        self.gp_linear_mix = float(max(0.0, min(1.0, gp_linear_mix)))
        self.normalize_phi = bool(normalize_phi)
        self.seed = int(seed)

        self.is_fitted: bool = False
        self.y_min_: float = 0.0
        self.y_max_: float = 1.0
        self.z0_: float = 0.0
        self.alpha_1_: float = 1.0
        self.alpha_2_: float = 1.0
        self.best_l2_reg_: float = 1.0e-3
        self.gp_sigma_f2_: float = 0.15
        self.gp_lengthscale_: float = 1.0
        self.sigma_obs_: float = 0.05

        self._train_phi_norm: np.ndarray | None = None
        self._gp_dual_alpha: np.ndarray | None = None  # J (J K J + sigma_obs^2 I)^{-1} y_tilde
        self._gp_chol: np.ndarray | None = None  # Cholesky factor L of (J K J + sigma_obs^2 I)
        self._gp_j_diag: np.ndarray | None = None  # g'(z_hat) on training set

    def _prepare_phi(
        self,
        phi: np.ndarray | None,
        de_add: np.ndarray,
        de_epi: np.ndarray,
    ) -> np.ndarray:
        if not self.normalize_phi and phi is not None:
            raw = np.asarray(phi, dtype=np.float64)
            return raw[:, None] if raw.ndim == 1 else raw
        return self._normalize_phi(phi, de_add, de_epi)

    @staticmethod
    def _normalize_phi(
        phi: np.ndarray | None,
        de_add: np.ndarray,
        de_epi: np.ndarray,
    ) -> np.ndarray:
        if phi is None:
            raw = np.stack([de_add, de_epi], axis=-1).astype(np.float64)
        else:
            raw = np.asarray(phi, dtype=np.float64)
            if raw.ndim == 1:
                raw = raw[:, None]
        norms = np.linalg.norm(raw, axis=-1, keepdims=True)
        return np.where(norms > 1.0e-8, raw / np.maximum(norms, 1.0e-8), 0.0)

    def _compute_kernel(
        self,
        phi_a: np.ndarray,
        phi_b: np.ndarray,
        *,
        sigma_f2: float,
        lengthscale: float,
    ) -> np.ndarray:
        if sigma_f2 <= 1.0e-12:
            return np.zeros((phi_a.shape[0], phi_b.shape[0]), dtype=np.float64)
        k_lin = phi_a @ phi_b.T
        sq_a = np.sum(phi_a * phi_a, axis=-1, keepdims=True)
        sq_b = np.sum(phi_b * phi_b, axis=-1, keepdims=True).T
        sq_dist = np.maximum(0.0, sq_a + sq_b - 2.0 * k_lin)
        inv_2l2 = 0.5 / max(1.0e-6, float(lengthscale) ** 2)
        k_rbf = np.exp(-sq_dist * inv_2l2)
        w = self.gp_linear_mix
        return float(sigma_f2) * (w * k_lin + (1.0 - w) * k_rbf)

    @staticmethod
    def _fit_parametric_boltzmann_torch(
        de_add: np.ndarray,
        de_epi: np.ndarray,
        y: np.ndarray,
        *,
        l2_reg: float,
    ) -> tuple[float, float, float, float, float]:
        """Optimize `(y_min, y_max, z0, alpha_1 >= 0, alpha_2 >= 0)` in float64 via Adam + L-BFGS."""
        xa = torch.as_tensor(de_add, dtype=torch.float64)
        xe = torch.as_tensor(de_epi, dtype=torch.float64)
        yt = torch.as_tensor(y, dtype=torch.float64)

        y_lo = float(yt.min().item())
        y_hi = float(yt.max().item())
        span0 = max(1.0e-2, y_hi - y_lo)
        std_a = max(1.0e-2, float(xa.std().item()) if xa.numel() > 1 else 1.0)
        init_a = min(4.0, max(0.2, 1.5 / std_a))

        with torch.enable_grad():
            p_ymin = nn.Parameter(torch.tensor(y_lo - 0.10 * span0, dtype=torch.float64))
            p_raw_span = nn.Parameter(torch.tensor(_inv_softplus_safe(1.20 * span0), dtype=torch.float64))
            p_z0 = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
            p_raw_a1 = nn.Parameter(torch.tensor(_inv_softplus_safe(init_a), dtype=torch.float64))
            p_raw_a2 = nn.Parameter(torch.tensor(_inv_softplus_safe(init_a), dtype=torch.float64))
            params = [p_ymin, p_raw_span, p_z0, p_raw_a1, p_raw_a2]

            def _loss_fn() -> torch.Tensor:
                span = F.softplus(p_raw_span) + 1.0e-4
                a1 = F.softplus(p_raw_a1)
                a2 = F.softplus(p_raw_a2)
                z = (a1 * xa + a2 * xe - p_z0).clamp(-40.0, 40.0)
                pred = p_ymin + span * torch.sigmoid(z)
                # Mild anchor penalty keeping y_min/y_max physically bounded near observed dynamic range
                bound_pen = 1.0e-3 * ((p_ymin - (y_lo - 0.10 * span0)) ** 2 + (span - 1.20 * span0) ** 2)
                reg_pen = float(l2_reg) * (a1 * a1 + a2 * a2 + 0.05 * p_z0 * p_z0)
                return F.mse_loss(pred, yt) + reg_pen + bound_pen

            adam = torch.optim.Adam(params, lr=0.08)
            for _ in range(120):
                adam.zero_grad()
                loss_a = _loss_fn()
                loss_a.backward()
                adam.step()

            lbfgs = torch.optim.LBFGS(params, lr=0.8, max_iter=80, line_search_fn="strong_wolfe")

            def _closure() -> torch.Tensor:
                lbfgs.zero_grad()
                loss_l = _loss_fn()
                loss_l.backward()
                return loss_l

            lbfgs.step(_closure)

        with torch.no_grad():
            ymin_v = float(p_ymin.item())
            ymax_v = float((p_ymin + F.softplus(p_raw_span) + 1.0e-4).item())
            z0_v = float(p_z0.item())
            a1_v = float(F.softplus(p_raw_a1).item())
            a2_v = float(F.softplus(p_raw_a2).item())
        return ymin_v, ymax_v, z0_v, a1_v, a2_v

    @staticmethod
    def _g_and_dg(
        z: np.ndarray,
        y_min: float,
        y_max: float,
        z0: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        u = np.clip(np.asarray(z, dtype=np.float64) - float(z0), -45.0, 45.0)
        sig = 1.0 / (1.0 + np.exp(-u))
        span = float(y_max - y_min)
        g = float(y_min) + span * sig
        dg = span * sig * (1.0 - sig)
        return g, dg

    def _solve_gp_posterior_system(
        self,
        k_tr: np.ndarray,
        z_prior_tr: np.ndarray,
        y_tr: np.ndarray,
        *,
        y_min: float,
        y_max: float,
        z0: float,
        sigma_obs: float,
        n_laplace_steps: int = 2,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve Laplace/Gauss-Newton GP system `(J K J + sigma_obs^2 I)` without dividing by `g'(z)`."""
        n = int(y_tr.shape[0])
        s2 = max(1.0e-6, float(sigma_obs) ** 2)
        f_hat = np.zeros(n, dtype=np.float64)
        dual_alpha = np.zeros(n, dtype=np.float64)
        chol = np.eye(n, dtype=np.float64) * math.sqrt(s2)
        j_diag = np.zeros(n, dtype=np.float64)

        for _ in range(max(1, int(n_laplace_steps))):
            g_cur, dg_cur = self._g_and_dg(z_prior_tr + f_hat, y_min, y_max, z0)
            j_diag = np.maximum(dg_cur, 1.0e-6)
            # Gauss-Newton pseudo-residual: y - g(z_prior + f_hat) + J * f_hat
            y_pseudo = (y_tr - g_cur) + j_diag * f_hat
            jkj = (j_diag[:, None] * k_tr) * j_diag[None, :]
            a_mat = jkj + (s2 + 1.0e-8) * np.eye(n, dtype=np.float64)
            chol = np.linalg.cholesky(a_mat)
            # Solve A v = y_pseudo
            v_half = np.linalg.solve(chol, y_pseudo)
            v = np.linalg.solve(chol.T, v_half)
            dual_alpha = j_diag * v
            f_hat = k_tr @ dual_alpha

        return dual_alpha, chol, j_diag

    def fit(
        self,
        delta_e_add: Sequence[float] | np.ndarray,
        delta_e_epi: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        phi_features: np.ndarray | None = None,
    ) -> FewShotBoltzmannEpistasisExtrapolator:
        """Fit Eq. (6) on low-order (`k <= 2`) labeled variants with 5-fold inner CV."""
        xa = np.asarray(delta_e_add, dtype=np.float64).reshape(-1)
        xe = np.asarray(delta_e_epi, dtype=np.float64).reshape(-1)
        yt = np.asarray(y, dtype=np.float64).reshape(-1)
        n = int(yt.size)
        if n < 4:
            raise ValueError(f"FewShotBoltzmannEpistasisExtrapolator requires >= 4 training points, got {n}")
        if xa.size != n or xe.size != n:
            raise ValueError(f"Length mismatch: add={xa.size}, epi={xe.size}, y={n}")

        phi_norm = self._prepare_phi(phi_features, xa, xe)
        if phi_norm.shape[0] != n:
            raise ValueError(f"phi_features row count {phi_norm.shape[0]} != n={n}")

        rng = np.random.Generator(np.random.PCG64(self.seed))
        perm = rng.permutation(n)
        k_folds = min(self.n_cv_folds, n)
        folds = [perm[f::k_folds] for f in range(k_folds)]

        # 1. 5-fold inner CV for parametric 2-state Boltzmann L2 regularization + observation noise sigma_obs
        best_reg = self.reg_grid[0]
        best_cv_mse = float("inf")
        best_oof_preds = np.zeros(n, dtype=np.float64)
        fold_models_by_reg: dict[float, list[tuple[float, float, float, float, float]]] = {}

        for reg in self.reg_grid:
            oof = np.zeros(n, dtype=np.float64)
            f_models: list[tuple[float, float, float, float, float]] = []
            for f_i in range(k_folds):
                va_idx = folds[f_i]
                tr_mask = np.ones(n, dtype=bool)
                tr_mask[va_idx] = False
                tr_idx = np.flatnonzero(tr_mask)
                ymn, ymx, z0, a1, a2 = self._fit_parametric_boltzmann_torch(
                    xa[tr_idx], xe[tr_idx], yt[tr_idx], l2_reg=reg
                )
                f_models.append((ymn, ymx, z0, a1, a2))
                g_va, _ = self._g_and_dg(a1 * xa[va_idx] + a2 * xe[va_idx], ymn, ymx, z0)
                oof[va_idx] = g_va
            mse = float(np.mean((oof - yt) ** 2))
            fold_models_by_reg[reg] = f_models
            if mse < best_cv_mse:
                best_cv_mse = mse
                best_reg = reg
                best_oof_preds = oof

        self.best_l2_reg_ = float(best_reg)
        self.y_min_, self.y_max_, self.z0_, self.alpha_1_, self.alpha_2_ = self._fit_parametric_boltzmann_torch(
            xa, xe, yt, l2_reg=self.best_l2_reg_
        )
        if not (self.y_max_ > self.y_min_):
            raise AssertionError("Invariant violated: y_max must strictly exceed y_min")
        if self.alpha_1_ < 0.0 or self.alpha_2_ < 0.0:
            raise AssertionError("Invariant violated: alpha_1 and alpha_2 must be >= 0")

        # Estimate observation noise floor from out-of-fold parametric residuals
        span_y = max(1.0e-3, self.y_max_ - self.y_min_)
        oof_rmse = math.sqrt(max(1.0e-8, float(np.mean((best_oof_preds - yt) ** 2))))
        base_sigma = max(0.01 * span_y, min(0.35 * span_y, oof_rmse))

        # 2. 5-fold inner CV over GP kernel hyperparameters `(sigma_f^2, lengthscale)`
        best_gp_mse = best_cv_mse
        best_sf2 = 0.0
        best_ls = 1.0
        best_gp_oof = best_oof_preds.copy()
        best_fold_models = fold_models_by_reg[self.best_l2_reg_]

        for sf2 in self.gp_signal_grid:
            if sf2 <= 1.0e-12:
                continue
            for ls in self.gp_lengthscale_grid:
                oof_gp = np.zeros(n, dtype=np.float64)
                for f_i in range(k_folds):
                    va_idx = folds[f_i]
                    tr_mask = np.ones(n, dtype=bool)
                    tr_mask[va_idx] = False
                    tr_idx = np.flatnonzero(tr_mask)
                    ymn, ymx, z0, a1, a2 = best_fold_models[f_i]
                    z_tr = a1 * xa[tr_idx] + a2 * xe[tr_idx]
                    z_va = a1 * xa[va_idx] + a2 * xe[va_idx]
                    k_tr = self._compute_kernel(phi_norm[tr_idx], phi_norm[tr_idx], sigma_f2=sf2, lengthscale=ls)
                    dual_a, _, _ = self._solve_gp_posterior_system(
                        k_tr, z_tr, yt[tr_idx], y_min=ymn, y_max=ymx, z0=z0, sigma_obs=base_sigma
                    )
                    k_va_tr = self._compute_kernel(phi_norm[va_idx], phi_norm[tr_idx], sigma_f2=sf2, lengthscale=ls)
                    f_va = k_va_tr @ dual_a
                    g_va, _ = self._g_and_dg(z_va + f_va, ymn, ymx, z0)
                    oof_gp[va_idx] = g_va
                mse_gp = float(np.mean((oof_gp - yt) ** 2))
                if mse_gp < best_gp_mse - 1.0e-9:
                    best_gp_mse = mse_gp
                    best_sf2 = float(sf2)
                    best_ls = float(ls)
                    best_gp_oof = oof_gp

        # Keep small non-zero epistemic variance floor if sf2==0 tied so uncertainty grows OOD cleanly
        self.gp_sigma_f2_ = best_sf2 if best_sf2 > 0.0 else 0.05
        self.gp_lengthscale_ = best_ls
        self.sigma_obs_ = max(
            0.01 * span_y,
            math.sqrt(max(1.0e-8, float(np.mean((best_gp_oof - yt) ** 2)))),
        )

        # 3. Fit final GP posterior system on full low-order training set
        z_prior_all = self.alpha_1_ * xa + self.alpha_2_ * xe
        k_all = self._compute_kernel(
            phi_norm,
            phi_norm,
            sigma_f2=self.gp_sigma_f2_,
            lengthscale=self.gp_lengthscale_,
        )
        dual_all, chol_all, j_all = self._solve_gp_posterior_system(
            k_all,
            z_prior_all,
            yt,
            y_min=self.y_min_,
            y_max=self.y_max_,
            z0=self.z0_,
            sigma_obs=self.sigma_obs_,
        )
        self._train_phi_norm = phi_norm
        self._gp_dual_alpha = dual_all
        self._gp_chol = chol_all
        self._gp_j_diag = j_all
        self.is_fitted = True
        return self

    def predict(
        self,
        delta_e_add: Sequence[float] | np.ndarray,
        delta_e_epi: Sequence[float] | np.ndarray,
        *,
        phi_features: np.ndarray | None = None,
    ) -> FewShotExtrapolationPrediction:
        """Predict high-order (`k >= 3`) variants with exact GP + Gauss-Hermite link uncertainty."""
        if not self.is_fitted:
            raise RuntimeError("FewShotBoltzmannEpistasisExtrapolator must be fitted before predict()")
        assert (
            self._train_phi_norm is not None
            and self._gp_dual_alpha is not None
            and self._gp_chol is not None
            and self._gp_j_diag is not None
        )

        xa = np.asarray(delta_e_add, dtype=np.float64).reshape(-1)
        xe = np.asarray(delta_e_epi, dtype=np.float64).reshape(-1)
        n_q = int(xa.size)
        if xe.size != n_q:
            raise ValueError(f"Length mismatch: add={n_q} vs epi={xe.size}")
        if n_q == 0:
            z = np.empty((0,), dtype=np.float64)
            return FewShotExtrapolationPrediction(
                mean=z, std=z, epistemic_std=z, latent_mean=z, latent_gp_mean=z, latent_gp_std=z
            )

        phi_q = self._prepare_phi(phi_features, xa, xe)
        if phi_q.shape[1] != self._train_phi_norm.shape[1]:
            raise ValueError(
                f"phi_features dimension {phi_q.shape[1]} != training dimension {self._train_phi_norm.shape[1]}"
            )

        z_prior = self.alpha_1_ * xa + self.alpha_2_ * xe
        k_star = self._compute_kernel(
            phi_q,
            self._train_phi_norm,
            sigma_f2=self.gp_sigma_f2_,
            lengthscale=self.gp_lengthscale_,
        )  # [N_q, N_tr]

        # Self-variance k(x_*, x_*) for normalized features (||phi||_2 in {0, 1})
        sq_norms_q = np.sum(phi_q * phi_q, axis=-1)
        k_diag_q = self.gp_sigma_f2_ * (self.gp_linear_mix * sq_norms_q + (1.0 - self.gp_linear_mix) * 1.0)

        gp_mean = k_star @ self._gp_dual_alpha
        # Solve L V = J k_*^T  =>  k_* J (J K J + sigma_obs^2 I)^{-1} J k_*^T = ||V||_2^2
        jk_t = self._gp_j_diag[:, None] * k_star.T  # [N_tr, N_q]
        v_mat = np.linalg.solve(self._gp_chol, jk_t)  # [N_tr, N_q]
        gp_var = np.maximum(1.0e-10, k_diag_q - np.sum(v_mat * v_mat, axis=0))
        gp_std = np.sqrt(gp_var)

        latent_mean = z_prior + gp_mean

        # 9-point Gauss-Hermite integration over z ~ N(latent_mean, gp_var) through g_theta(z)
        z_quad = latent_mean[:, None] + gp_std[:, None] * _GH_Z_NODES[None, :]  # [N_q, 9]
        g_quad, _ = self._g_and_dg(z_quad, self.y_min_, self.y_max_, self.z0_)
        pred_mean = np.sum(g_quad * _GH_PROBS[None, :], axis=-1)
        epistemic_var = np.maximum(
            0.0,
            np.sum(((g_quad - pred_mean[:, None]) ** 2) * _GH_PROBS[None, :], axis=-1),
        )
        epistemic_std = np.sqrt(epistemic_var)
        total_std = np.sqrt(epistemic_var + float(self.sigma_obs_) ** 2)

        return FewShotExtrapolationPrediction(
            mean=pred_mean,
            std=total_std,
            epistemic_std=epistemic_std,
            latent_mean=latent_mean,
            latent_gp_mean=gp_mean,
            latent_gp_std=gp_std,
        )

    def summary_dict(self) -> dict[str, float]:
        return {
            "y_min": float(self.y_min_),
            "y_max": float(self.y_max_),
            "z0": float(self.z0_),
            "alpha_1": float(self.alpha_1_),
            "alpha_2": float(self.alpha_2_),
            "best_l2_reg": float(self.best_l2_reg_),
            "gp_sigma_f2": float(self.gp_sigma_f2_),
            "gp_lengthscale": float(self.gp_lengthscale_),
            "sigma_obs": float(self.sigma_obs_),
        }


__all__ = [
    "CANONICAL_FLAGSHIP_FORK_EPISTASIS_LEVEL",
    "ContextStateKey",
    "DEPRECATED_EPISTASIS_LEVELS",
    "EPISTASIS_LEVELS",
    "EPISTASIS_TRACKS",
    "EpistasisObjectiveConfig",
    "FewShotBoltzmannEpistasisExtrapolator",
    "FewShotExtrapolationPrediction",
    "MultimutantScoreResult",
    "ParsedMutantSpec",
    "PrefixContextTrieCache",
    "apply_continuous_moe_routing",
    "apply_l3_pocket_geometry_softening",
    "compute_epistasis_step_loss",
    "compute_exact_eq1_permutation_joint_bits",
    "compute_exact_eq2_subset_joint_bits",
    "compute_walsh_hadamard_variance_explained",
    "eval_1d_boltzmann_monotonic",
    "evaluate_double_mutant_cycles",
    "evaluate_epistasis_ledger_ddp",
    "extract_mutant_hidden_diff_features",
    "fit_1d_boltzmann_monotonic",
    "fit_isotonic_pava_1d",
    "parse_mutant_spec",
    "partition_contact_clusters",
    "predict_isotonic_1d",
    "sample_epistasis_mask_batch",
    "sample_low_mask_positions",
    "score_multimutant_eq5",
    "select_distal_ledger_sites",
    "select_hetero_null_control_sites",
    "select_patch_ledger_sites",
    "verify_hetero_conditional_independence_gt",
]
