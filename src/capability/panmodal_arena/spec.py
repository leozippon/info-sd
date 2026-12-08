"""Specifications, exact parameter accounting, and Iso-P_total auto-width solver for the Pan-Modal Architecture Arena."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import re
from typing import Any

from ..architectures.engram import distinct_primes_near
from ..architectures.spec import (
    AA20,
    AA_TO_ID,
    LN2,
    LOG2_20,
    VOCAB_AA,
    assert_no_forbidden_infra_strings,
    slugify_token,
)

ARENA_QUEUE_SCHEMA: str = "panmodal_arena_queue"
ARENA_RUN_RECEIPT_SCHEMA: str = "panmodal_arena_run_receipt"
ARENA_CHECKPOINT_SCHEMA: str = "panmodal_arena_checkpoint"
ARENA_SUMMARY_SCHEMA: str = "panmodal_arena_step1_summary"

# Token & track constants (aligned with architectures/engram.py anti-leakage alphabet)
MASK_AA_ID: int = 20
ALT_MASK_AA_ID: int = 21
PAD_AA_ID: int = 22
SEQ_INPUT_VOCAB_SIZE: int = 23

Z_VOCAB_SIZE: int = 20
MASK_Z_ID: int = 20
PAD_Z_ID: int = 21
Z_INPUT_VOCAB_SIZE: int = 22

PROSST_COMPOUND_ACTIVE: int = 21 * 21  # 441 = (20 AA + <MASK_AA>) x (20 Z_1 + <MASK_Z>)
PROSST_PAD_ID: int = 441
PROSST_COMPOUND_VOCAB_SIZE: int = 442
PROSST_OUTPUT_VOCAB_SIZE: int = 20 * 20  # 400 = 20 AA x 20 Z_1

# Geometric & flow constants
SE3_NODE_IN_DIM: int = 46  # 8 offsets * 4 + 6 sin/cos + 6 local_geom + 2 validity flags
SE3_RBF_KERNELS: int = 16
SE3_FLASH_NODE_IN_DIM: int = SE3_NODE_IN_DIM + SE3_RBF_KERNELS  # 62 = 46 local/frame + 16 spatial KNN RBF hist
SE3_KNN_K: int = 12
SE3_KNN_RBF_KERNELS: int = 8
SE3_KNN_EDGE_IN_DIM: int = SE3_KNN_RBF_KERNELS + 3 + 1  # 12 = 8 RBFs + 3 local-frame unit dir + 1 signed seq sep
SE3_PAIR_IN_DIM: int = 23  # 16 RBFs (2..22 A) + 3 local unit dir + 4 clamped seq sep
SE3_PAIR_HIDDEN_DIM: int = 32
FLOW_TARGET_DIM: int = 12  # 3 canonical 3D coords + 1 log-radius + 8 internal local geometry
FLOW_TIME_DIM: int = 64
FLOW_FORMER_HEADS: int = 4
AUX_CONTACT_PROJ_DIM: int = 32
AUX_BURIAL_DIM: int = 2
PROSST_PAIR_RANK: int = 8
PROSST_REL_POS_BINS: int = 65  # [-32..+32]
ITER_PAIR_RANK: int = 8
DEFAULT_HOMOLOG_K: int = 4
DEFAULT_ENGRAM_ORDERS: tuple[int, ...] = (3, 4, 5)
DEFAULT_ENGRAM_HEADS: int = 2
CHAMPION_ATTNRES_BLOCKS: int = 4
BIFURCATED_ENGRAM_FRACTION: float = 0.10
DEFAULT_ENGRAM_FRACTION: float = 0.15
LEGACY_ENGRAM_FRACTION: float = 0.18
ONLINE_DELTA_CAL_GUARDRAIL: float = 0.25

SOTA_GATEKEEPER_FAMILIES: tuple[str, ...] = (
    "sota_hyplm_esmc",
    "sota_aido_moe",
    "sota_prosst_saprot",
    "sota_dplm2_esm3",
    "sota_profluent_e1",
)

CHAMPION_ISD_CANDIDATE_FAMILIES: tuple[str, ...] = (
    "isd_champion_moe_attnres_se3",
    "isd_champion_moe_engram_attnres_se3",
)

ACTIVE_ISD_CANDIDATE_FAMILIES: tuple[str, ...] = CHAMPION_ISD_CANDIDATE_FAMILIES

ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES: tuple[str, ...] = (
    "isd_bifurcated_cd_trimodal_flash_se3_flow",
    "isd_bifurcated_cd_trimodal_looped_engram_se3_flow",
)

ROUND3_BIFURCATED_ISD_CANDIDATE_FAMILIES: tuple[str, ...] = (
    "isd_bifurcated_flash_se3_flow",
    "isd_bifurcated_trimodal_flash_se3_flow",
    "isd_bifurcated_trimodal_looped_engram_se3_flow",
)

ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES: tuple[str, ...] = (
    ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES + ROUND3_BIFURCATED_ISD_CANDIDATE_FAMILIES
)

ROUND2_FLASH_ISD_CANDIDATE_FAMILIES: tuple[str, ...] = (
    "isd_flash_se3_knn_flow",
    "isd_flash_looped_engram_se3_flow",
    "isd_flash_trimodal_se3_flow",
    "isd_flash_trimodal_looped_engram_se3_flow",
)

PRUNED_ISD_CANDIDATE_FAMILIES: tuple[str, ...] = (
    "isd_flash_se3_flow",
    "isd_looped_attnres_se3_flow",
    "isd_compact_engram_se3_flow",
    "isd_diff_pair_looped_se3_flow",
    "isd_trimodal_homolog_se3_flow",
    "isd_looped_gated_se3_flowformer",
    "isd_engram_looped_gated_se3_flowformer",
    *ROUND2_FLASH_ISD_CANDIDATE_FAMILIES,
    *ROUND3_BIFURCATED_ISD_CANDIDATE_FAMILIES,
    *ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES,
)

ISD_CANDIDATE_FAMILIES: tuple[str, ...] = ACTIVE_ISD_CANDIDATE_FAMILIES
ALL_ACTIVE_ARENA_FAMILIES: tuple[str, ...] = SOTA_GATEKEEPER_FAMILIES + ACTIVE_ISD_CANDIDATE_FAMILIES
ALL_ARENA_FAMILIES: tuple[str, ...] = ALL_ACTIVE_ARENA_FAMILIES + PRUNED_ISD_CANDIDATE_FAMILIES

ARENA_SCALE_TIERS: dict[str, int] = {
    "2m": 2_000_000,
    "8m": 8_000_000,
    "35m": 35_000_000,
    "150m": 150_000_000,
    "350m": 350_000_000,
    "650m": 650_000_000,
    "1000m": 1_000_000_000,
    "35m_iso_active": 35_000_000,
    "150m_iso_active": 150_000_000,
    "350m_iso_active": 350_000_000,
    "650m_iso_active": 650_000_000,
    "1000m_iso_active": 1_000_000_000,
}

ARENA_OBJECTIVES: tuple[str, ...] = ("mlm_15", "mdm", "two_stage")
ARENA_POOL_TYPES: tuple[str, ...] = ("pure_random", "synthetic", "natural")

_LR_ANCHORS: tuple[tuple[float, float], ...] = (
    (250_000.0, 2.2e-3),
    (2_000_000.0, 1.5e-3),
    (8_000_000.0, 1.2e-3),
    (35_000_000.0, 8.0e-4),
    (150_000_000.0, 6.0e-4),
    (350_000_000.0, 4.0e-4),
)


def interpolate_arena_base_lr(p_active: float) -> float:
    """Log-interpolate canonical base AdamW peak LR from active parameter budget."""
    p = max(_LR_ANCHORS[0][0], float(p_active))
    if p <= _LR_ANCHORS[0][0]:
        return _LR_ANCHORS[0][1]
    if p >= _LR_ANCHORS[-1][0]:
        return _LR_ANCHORS[-1][1]
    lp = math.log(p)
    for (p0, lr0), (p1, lr1) in zip(_LR_ANCHORS[:-1], _LR_ANCHORS[1:]):
        if p0 <= p <= p1:
            t = (lp - math.log(p0)) / max(1e-12, math.log(p1) - math.log(p0))
            return float(math.exp(math.log(lr0) + t * (math.log(lr1) - math.log(lr0))))
    return 8.0e-4


def default_arena_objective_for_family(arch_family: str, pool_type: str = "synthetic") -> str:
    """Return canonical default training objective for an architecture family and pool."""
    fam = canonicalize_arena_family(arch_family)
    if pool_type == "pure_random":
        return "mlm_15"
    if (
        fam in CHAMPION_ISD_CANDIDATE_FAMILIES
        or fam in ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES
        or fam in ROUND2_FLASH_ISD_CANDIDATE_FAMILIES
    ):
        return "mlm_15"
    if fam in PRUNED_ISD_CANDIDATE_FAMILIES:
        return "two_stage"
    if fam == "sota_dplm2_esm3":
        return "two_stage"
    return "mlm_15"


def canonicalize_arena_family(arch_family: str) -> str:
    """Normalize architecture family identifier (handling `sota_aido_moe_iso_active` alias cleanly)."""
    key = str(arch_family).strip().lower()
    if key == "sota_aido_moe_iso_active":
        return "sota_aido_moe"
    if key not in ALL_ARENA_FAMILIES:
        raise ValueError(
            f"Unknown arena architecture family {arch_family!r}; expected one of {ALL_ARENA_FAMILIES}"
        )
    return key


def resolve_looped_partition(n_layers: int) -> tuple[int, int, int]:
    """Return `(stem_layers, core_layers, readout_layers)` for legacy `Block-AttnRes` `Looped-k2` candidates."""
    if n_layers < 3:
        raise ValueError(f"Looped architecture requires n_layers >= 3, got {n_layers}")
    if n_layers >= 6:
        stem = 2
        readout = 2
    else:
        stem = 1
        readout = 1
    core = n_layers - stem - readout
    return stem, core, readout


def resolve_flash_looped_partition(n_layers: int) -> tuple[int, int, int]:
    """Return `(stem_layers, core_layers, readout_layers)` for BF16 Selective Looped Mid-Core Flash-2 candidates."""
    if n_layers < 3:
        raise ValueError(f"Flash selective looped architecture requires n_layers >= 3, got {n_layers}")
    if n_layers >= 6:
        stem = max(2, n_layers // 3)
        readout = max(2, n_layers // 3)
    else:
        stem = 1
        readout = 1
    core = n_layers - stem - readout
    return stem, core, readout


def resolve_cross_homolog_layers(n_layers: int) -> tuple[int, ...]:
    """Return interleaved block indices (every 3rd block: 2, 5, 8, ...) for Profluent E1 & Flash-2 Trimodal."""
    idxs = tuple(i for i in range(int(n_layers)) if i % 3 == 2)
    if not idxs:
        return (max(0, int(n_layers) - 1),)
    return idxs


def resolve_champion_macro_block_ends(n_layers: int) -> tuple[int, ...]:
    """Partition `0 .. n_layers - 1` into `CHAMPION_ATTNRES_BLOCKS` (`4`) non-empty macro-blocks."""
    n_l = int(n_layers)
    if n_l < 1:
        raise ValueError(f"Champion macro-block partition requires n_layers >= 1, got {n_layers}")
    if n_l < CHAMPION_ATTNRES_BLOCKS:
        return tuple(range(n_l))
    return tuple(((b + 1) * n_l) // CHAMPION_ATTNRES_BLOCKS - 1 for b in range(CHAMPION_ATTNRES_BLOCKS))


def resolve_champion_cross_homolog_layers(n_layers: int) -> tuple[int, ...]:
    """Return lightweight 2-layer cross-homolog placement at the ends of macro-blocks 1 and 2."""
    ends = resolve_champion_macro_block_ends(n_layers)
    if len(ends) >= 3 and ends[1] != ends[2]:
        return (ends[1], ends[2])
    if len(ends) >= 2:
        return (ends[-2],)
    return (ends[0],)


@dataclass(frozen=True)
class ArenaModelSpec:
    """Complete architectural specification for any Pan-Modal Arena model."""

    arch_family: str
    scale_tier: str
    target_p_total: int
    n_layers: int
    d_model: int
    n_heads: int
    d_ff: int
    base_lr: float = 8.0e-4
    max_seq_len: int = 1024
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    # MoE parameters (sota_aido_moe)
    moe_n_experts: int = 8
    moe_top_k: int = 2
    moe_z_loss_coeff: float = 1.0e-3
    moe_balance_loss_coeff: float = 1.0e-2
    # Looped parameters
    k_loop: int = 2
    # Compact 3,4,5-mer Engram parameters
    engram_d_mem: int = 128
    engram_target_table_params: int = 0
    engram_n_heads: int = DEFAULT_ENGRAM_HEADS
    engram_orders: tuple[int, ...] = DEFAULT_ENGRAM_ORDERS
    # Conditioning & dropout invariants
    p_chain_struct_drop: float = 0.40
    p_res_struct_drop: float = 0.30
    p_homolog_drop: float = 0.50
    max_homologs: int = DEFAULT_HOMOLOG_K
    # Loss weights for bifurcated ISD heads (resolved per cohort when left at sentinel < 0)
    lambda_flow: float = -1.0
    lambda_contact: float = -1.0
    lambda_burial: float = -1.0

    def __post_init__(self) -> None:
        fam = canonicalize_arena_family(self.arch_family)
        object.__setattr__(self, "arch_family", fam)
        is_champ = fam in CHAMPION_ISD_CANDIDATE_FAMILIES
        is_bif = fam in ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES
        if float(self.lambda_flow) < 0.0:
            default_lf = 0.0 if is_champ else (0.12 if is_bif else 0.15)
            object.__setattr__(self, "lambda_flow", default_lf)
        if float(self.lambda_contact) < 0.0:
            object.__setattr__(self, "lambda_contact", 0.05 if (is_champ or is_bif) else 0.20)
        if float(self.lambda_burial) < 0.0:
            object.__setattr__(self, "lambda_burial", 0.03 if (is_champ or is_bif) else 0.15)
        assert_no_forbidden_infra_strings(self.scale_tier, label="scale_tier")
        if self.d_model < 32 or self.d_model % 16 != 0:
            raise ValueError(f"d_model must be >= 32 and 16-aligned, got {self.d_model}")
        if self.n_heads < 2 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}) >= 2"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        if self.uses_diff_attn and (self.n_heads % 2 != 0):
            raise ValueError(f"DiffAttn requires even n_heads, got {self.n_heads}")
        if (self.uses_looped or self.uses_flash_looped_core) and self.n_layers < 3:
            raise ValueError(f"Looped candidates require n_layers >= 3, got {self.n_layers}")
        if self.is_champion_fusion_isd_candidate and self.n_layers < 1:
            raise ValueError(f"Champion Fusion candidates require n_layers >= 1, got {self.n_layers}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def is_sota_gatekeeper(self) -> bool:
        return self.arch_family in SOTA_GATEKEEPER_FAMILIES

    @property
    def is_champion_fusion_isd_candidate(self) -> bool:
        return self.arch_family in CHAMPION_ISD_CANDIDATE_FAMILIES

    @property
    def is_cd_bifurcated_flash2_isd_candidate(self) -> bool:
        return self.arch_family in ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES

    @property
    def is_bifurcated_flash2_isd_candidate(self) -> bool:
        return self.arch_family in ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES

    @property
    def is_legacy_flash2_isd_candidate(self) -> bool:
        return self.arch_family in ROUND2_FLASH_ISD_CANDIDATE_FAMILIES

    @property
    def is_flash2_isd_candidate(self) -> bool:
        return self.is_bifurcated_flash2_isd_candidate or self.is_legacy_flash2_isd_candidate

    @property
    def is_legacy_r2_isd_candidate(self) -> bool:
        return self.arch_family in (
            "isd_looped_gated_se3_flowformer",
            "isd_engram_looped_gated_se3_flowformer",
        )

    @property
    def is_round2_isd_candidate(self) -> bool:
        return self.is_legacy_flash2_isd_candidate or self.is_legacy_r2_isd_candidate

    @property
    def lambda_final_burial(self) -> float:
        return 0.02 if (self.is_bifurcated_flash2_isd_candidate or self.is_champion_fusion_isd_candidate) else 0.0

    @property
    def is_isd_candidate(self) -> bool:
        return self.arch_family in (ACTIVE_ISD_CANDIDATE_FAMILIES + PRUNED_ISD_CANDIDATE_FAMILIES)

    @property
    def uses_moe(self) -> bool:
        return self.arch_family == "sota_aido_moe" or self.is_champion_fusion_isd_candidate

    @property
    def uses_batched_moe(self) -> bool:
        return self.is_champion_fusion_isd_candidate

    @property
    def uses_aux_loss_free_moe(self) -> bool:
        return False

    @property
    def uses_champion_block_attnres(self) -> bool:
        return self.is_champion_fusion_isd_candidate

    @property
    def uses_flash_se3_knn(self) -> bool:
        return self.is_flash2_isd_candidate or self.is_champion_fusion_isd_candidate

    @property
    def uses_mid_highway(self) -> bool:
        return self.is_flash2_isd_candidate

    @property
    def uses_flash_looped_core(self) -> bool:
        return self.arch_family in (
            "isd_bifurcated_cd_trimodal_looped_engram_se3_flow",
            "isd_bifurcated_trimodal_looped_engram_se3_flow",
            "isd_flash_looped_engram_se3_flow",
            "isd_flash_trimodal_looped_engram_se3_flow",
        )

    @property
    def uses_flash_cross_homolog(self) -> bool:
        return self.arch_family in (
            *CHAMPION_ISD_CANDIDATE_FAMILIES,
            "isd_bifurcated_cd_trimodal_flash_se3_flow",
            "isd_bifurcated_cd_trimodal_looped_engram_se3_flow",
            "isd_bifurcated_trimodal_flash_se3_flow",
            "isd_bifurcated_trimodal_looped_engram_se3_flow",
            "isd_flash_trimodal_se3_flow",
            "isd_flash_trimodal_looped_engram_se3_flow",
        )

    @property
    def uses_flash_flow_head(self) -> bool:
        return self.is_flash2_isd_candidate

    @property
    def has_flow_head(self) -> bool:
        return self.is_isd_candidate and not self.is_champion_fusion_isd_candidate

    @property
    def uses_looped(self) -> bool:
        return self.is_legacy_r2_isd_candidate or self.arch_family in (
            "isd_looped_attnres_se3_flow",
            "isd_compact_engram_se3_flow",
            "isd_diff_pair_looped_se3_flow",
            "isd_trimodal_homolog_se3_flow",
        )

    @property
    def uses_attnres(self) -> bool:
        return self.uses_looped

    @property
    def uses_engram(self) -> bool:
        return self.arch_family in (
            "isd_champion_moe_engram_attnres_se3",
            "isd_bifurcated_cd_trimodal_looped_engram_se3_flow",
            "isd_bifurcated_trimodal_looped_engram_se3_flow",
            "isd_flash_looped_engram_se3_flow",
            "isd_flash_trimodal_looped_engram_se3_flow",
            "isd_engram_looped_gated_se3_flowformer",
            "isd_compact_engram_se3_flow",
        )

    @property
    def uses_diff_attn(self) -> bool:
        return self.arch_family in (
            "isd_diff_pair_looped_se3_flow",
            "isd_trimodal_homolog_se3_flow",
        )

    @property
    def uses_iter_pair_update(self) -> bool:
        return self.uses_diff_attn

    @property
    def uses_homolog_injector(self) -> bool:
        return self.is_legacy_r2_isd_candidate or (self.arch_family == "isd_trimodal_homolog_se3_flow")

    @property
    def uses_zero_gated_tristate_se3(self) -> bool:
        return self.is_legacy_r2_isd_candidate

    @property
    def uses_flowformer_head(self) -> bool:
        return self.is_legacy_r2_isd_candidate

    @property
    def supports_3d_conditioning(self) -> bool:
        return self.is_isd_candidate or self.arch_family in (
            "sota_prosst_saprot",
            "sota_dplm2_esm3",
        )

    @property
    def supports_homolog_conditioning(self) -> bool:
        return (
            self.uses_flash_cross_homolog
            or self.uses_homolog_injector
            or (self.arch_family == "sota_profluent_e1")
        )

    @property
    def knn_hidden_dim(self) -> int:
        return max(32, self.d_model // 4)

    @property
    def flow_hidden_dim(self) -> int:
        if self.is_flash2_isd_candidate:
            return min(128, max(64, (self.d_model // 4 // 32) * 32))
        if self.is_legacy_r2_isd_candidate:
            return min(160, max(64, (self.d_model // 3 // 32) * 32))
        raw = max(64, self.d_model // 2)
        return max(32, (raw // 32) * 32)

    @property
    def aux_hidden_dim(self) -> int:
        if self.is_flash2_isd_candidate or self.is_champion_fusion_isd_candidate:
            return min(128, max(64, (self.d_model // 4 // 32) * 32))
        if self.is_legacy_r2_isd_candidate:
            return min(160, max(64, (self.d_model // 3 // 32) * 32))
        raw = max(64, self.d_model // 2)
        return max(32, (raw // 32) * 32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_family": self.arch_family,
            "scale_tier": self.scale_tier,
            "target_p_total": int(self.target_p_total),
            "n_layers": int(self.n_layers),
            "d_model": int(self.d_model),
            "n_heads": int(self.n_heads),
            "d_ff": int(self.d_ff),
            "base_lr": float(self.base_lr),
            "max_seq_len": int(self.max_seq_len),
            "rope_base": float(self.rope_base),
            "norm_eps": float(self.norm_eps),
            "moe_n_experts": int(self.moe_n_experts),
            "moe_top_k": int(self.moe_top_k),
            "moe_z_loss_coeff": float(self.moe_z_loss_coeff),
            "moe_balance_loss_coeff": float(self.moe_balance_loss_coeff),
            "k_loop": int(self.k_loop),
            "engram_d_mem": int(self.engram_d_mem),
            "engram_target_table_params": int(self.engram_target_table_params),
            "engram_n_heads": int(self.engram_n_heads),
            "engram_orders": [int(x) for x in self.engram_orders],
            "p_chain_struct_drop": float(self.p_chain_struct_drop),
            "p_res_struct_drop": float(self.p_res_struct_drop),
            "p_homolog_drop": float(self.p_homolog_drop),
            "max_homologs": int(self.max_homologs),
            "lambda_flow": float(self.lambda_flow),
            "lambda_contact": float(self.lambda_contact),
            "lambda_burial": float(self.lambda_burial),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArenaModelSpec:
        fam_norm = canonicalize_arena_family(str(data["arch_family"]))
        is_champ = fam_norm in CHAMPION_ISD_CANDIDATE_FAMILIES
        is_bif = fam_norm in ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES
        default_lf = 0.0 if is_champ else (0.12 if is_bif else 0.15)
        return cls(
            arch_family=fam_norm,
            scale_tier=str(data["scale_tier"]),
            target_p_total=int(data["target_p_total"]),
            n_layers=int(data["n_layers"]),
            d_model=int(data["d_model"]),
            n_heads=int(data["n_heads"]),
            d_ff=int(data["d_ff"]),
            base_lr=float(data.get("base_lr", 8.0e-4)),
            max_seq_len=int(data.get("max_seq_len", 1024)),
            rope_base=float(data.get("rope_base", 10000.0)),
            norm_eps=float(data.get("norm_eps", 1e-6)),
            moe_n_experts=int(data.get("moe_n_experts", 8)),
            moe_top_k=int(data.get("moe_top_k", 2)),
            moe_z_loss_coeff=float(data.get("moe_z_loss_coeff", 1.0e-3)),
            moe_balance_loss_coeff=float(data.get("moe_balance_loss_coeff", 1.0e-2)),
            k_loop=int(data.get("k_loop", 2)),
            engram_d_mem=int(data.get("engram_d_mem", 128)),
            engram_target_table_params=int(data.get("engram_target_table_params", 0)),
            engram_n_heads=int(data.get("engram_n_heads", DEFAULT_ENGRAM_HEADS)),
            engram_orders=tuple(int(x) for x in data.get("engram_orders", DEFAULT_ENGRAM_ORDERS)),
            p_chain_struct_drop=float(data.get("p_chain_struct_drop", 0.40)),
            p_res_struct_drop=float(data.get("p_res_struct_drop", 0.30)),
            p_homolog_drop=float(data.get("p_homolog_drop", 0.50)),
            max_homologs=int(data.get("max_homologs", DEFAULT_HOMOLOG_K)),
            lambda_flow=float(data.get("lambda_flow", default_lf)),
            lambda_contact=float(data.get("lambda_contact", 0.05 if (is_champ or is_bif) else 0.20)),
            lambda_burial=float(data.get("lambda_burial", 0.03 if (is_champ or is_bif) else 0.15)),
        )


def _exact_engram_table_params(
    *,
    orders: tuple[int, ...],
    n_heads: int,
    d_mem: int,
    target_table_params: int,
    layer_seed_offset: int = 0,
) -> int:
    """Exact prime-hashed Engram table parameter count matching `MultiHeadPrimeEngramLookup`."""
    total_heads = len(orders) * int(n_heads)
    base_dim, rem = divmod(int(d_mem), total_heads)
    head_dims = tuple(base_dim + (1 if idx < rem else 0) for idx in range(total_heads))
    raw_buckets = max(53, int(round(float(max(1, int(target_table_params))) / float(d_mem))))
    primes = distinct_primes_near(
        raw_buckets + int(layer_seed_offset) * 2,
        total_heads,
        step_stride=6 + 2 * (int(layer_seed_offset) % 5),
    )
    return int(sum(int(primes[i]) * int(head_dims[i]) for i in range(total_heads)))


def exact_arena_param_breakdown(spec: ArenaModelSpec) -> dict[str, int]:
    """Compute exact integer parameter counts (`P_total`, `P_active`, `P_trunk`, `P_sparse_or_embed`).

    Matches `count_arena_parameters(PanModalArenaModel(spec))` to the single parameter (`diff == 0`).
    """
    d = int(spec.d_model)
    h = int(spec.n_heads)
    d_h = d // h
    n_l = int(spec.n_layers)
    d_ff = int(spec.d_ff)
    fam = spec.arch_family

    # 1. Input embeddings
    if fam == "sota_prosst_saprot":
        p_embed = PROSST_COMPOUND_VOCAB_SIZE * d
    elif fam == "sota_dplm2_esm3":
        p_embed = SEQ_INPUT_VOCAB_SIZE * d + Z_INPUT_VOCAB_SIZE * d
    else:
        p_embed = SEQ_INPUT_VOCAB_SIZE * d

    # 2. Reader / conditioning input encoders
    p_reader = 0
    if fam == "sota_prosst_saprot":
        p_reader = (
            2 * Z_INPUT_VOCAB_SIZE * (h * PROSST_PAIR_RANK)
            + PROSST_REL_POS_BINS * h
        )
    elif spec.uses_flash_se3_knn:
        d_knn = spec.knn_hidden_dim
        p_knn_blk = 2 * d * d_knn + d + (SE3_KNN_EDGE_IN_DIM + 1) * d_knn
        p_reader = (
            SE3_FLASH_NODE_IN_DIM * d
            + d * d
            + d
            + d
            + 2 * p_knn_blk
        )
    elif spec.is_isd_candidate:
        pair_heads = (h // 2) if spec.uses_diff_attn else h
        if spec.uses_zero_gated_tristate_se3:
            # node_fc1 (46*d) + node_fc2 (d*d) + node_norm (d) + se3_node_gate (d)
            # + pair_fc1 (23*32) + pair_fc2 (32*pair_heads) + se3_pair_gate (pair_heads)
            p_reader = (
                SE3_NODE_IN_DIM * d
                + d * d
                + d
                + d
                + SE3_PAIR_IN_DIM * SE3_PAIR_HIDDEN_DIM
                + SE3_PAIR_HIDDEN_DIM * pair_heads
                + pair_heads
            )
        else:
            # null_3d_emb (d) + node_fc1 (46*d) + node_fc2 (d*d) + node_norm (d) + pair_fc1 (23*32) + pair_fc2 (32*pair_heads)
            p_reader = (
                d
                + SE3_NODE_IN_DIM * d
                + d * d
                + d
                + SE3_PAIR_IN_DIM * SE3_PAIR_HIDDEN_DIM
                + SE3_PAIR_HIDDEN_DIM * pair_heads
            )

    # 3. Attention + FFN per block
    if spec.uses_diff_attn:
        p_attn_per_blk = 4 * d * d + d + 10 * d_h
    else:
        p_attn_per_blk = 4 * d * d + d + 2 * d_h

    p_moe_experts_total = 0
    p_moe_experts_active = 0
    p_moe_experts_inactive = 0

    if spec.uses_moe:
        n_exp = int(spec.moe_n_experts)
        top_k = int(spec.moe_top_k)
        p_router_norm_per_blk = d + n_exp * d
        p_exp_per_blk = n_exp * 3 * d * d_ff
        p_moe_experts_total = n_l * p_exp_per_blk
        p_moe_experts_active = n_l * (top_k * 3 * d * d_ff)
        p_moe_experts_inactive = p_moe_experts_total - p_moe_experts_active
        p_trunk_dense = n_l * (p_attn_per_blk + p_router_norm_per_blk) + d
    else:
        p_ffn_per_blk = 3 * d * d_ff + d
        p_trunk_dense = n_l * (p_attn_per_blk + p_ffn_per_blk) + d

    # 4. Architecture-specific trunk routing / homolog / looped / engram projections
    p_engram_tables = 0
    if spec.uses_mid_highway:
        p_trunk_dense += d
    if spec.is_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate:
        # mid_norm: RMSNorm(d_model) anchoring bifurcated mid-trunk representations h_mid
        p_trunk_dense += d
    if spec.uses_champion_block_attnres:
        # 4-block FP32 Macro-Block AttnRes queries (n_mb * d) + residual-anchored depth gates (n_mb * d)
        n_mb = len(resolve_champion_macro_block_ends(n_l))
        p_trunk_dense += 2 * n_mb * d

    if fam == "sota_profluent_e1" or spec.uses_flash_cross_homolog:
        x_layers = (
            resolve_champion_cross_homolog_layers(n_l)
            if spec.is_champion_fusion_isd_candidate
            else resolve_cross_homolog_layers(n_l)
        )
        n_xattn = len(x_layers)
        p_hom_ctx = int(spec.max_homologs) * d + (4 * d * d + d + 2 * d_h)
        p_xattn = n_xattn * (4 * d * d + 3 * d + 2 * d_h)
        p_trunk_dense += p_hom_ctx + p_xattn

    if spec.uses_flash_looped_core:
        _, core_l, _ = resolve_flash_looped_partition(n_l)
        k_lp = int(spec.k_loop)
        # loop_step_emb (k_lp * d) + loop_pass_scale (k_lp * core_l)
        p_trunk_dense += k_lp * d + k_lp * core_l
    elif spec.uses_looped:
        stem_l, core_l, read_l = resolve_looped_partition(n_l)
        k_lp = int(spec.k_loop)
        # Looped step embeddings + FP32 gates
        p_trunk_dense += k_lp * d + k_lp * core_l
        # Block-AttnRes FP32 query bank (one per executed sublayer + 1 final readout query)
        n_exec_sub = (
            2 * (stem_l + k_lp * core_l + read_l)
            + (1 if spec.uses_engram else 0)
            + (1 if spec.uses_homolog_injector else 0)
        )
        p_trunk_dense += (n_exec_sub + 1) * d

    if spec.uses_engram:
        d_mem = int(spec.engram_d_mem)
        p_engram_tables = _exact_engram_table_params(
            orders=spec.engram_orders,
            n_heads=spec.engram_n_heads,
            d_mem=d_mem,
            target_table_params=spec.engram_target_table_params,
            layer_seed_offset=0,
        )
        # mem_norm (d_mem) + ctx_norm (d) + w_ctx_gate (d*d_mem) + w_ctx_up (d*d_mem) + w_out (d_mem*d)
        p_trunk_dense += 3 * d * d_mem + d + d_mem

    if spec.uses_iter_pair_update:
        h_diff = h // 2
        p_trunk_dense += 2 * d * (h_diff * ITER_PAIR_RANK) + d + h_diff

    if spec.uses_homolog_injector:
        p_trunk_dense += (
            int(spec.max_homologs) * d
            + 6 * d * d
            + 4 * d
            + 2 * d_h
        )

    # 5. Output heads
    if fam == "sota_prosst_saprot":
        p_heads = PROSST_OUTPUT_VOCAB_SIZE * d
    elif fam == "sota_dplm2_esm3":
        p_heads = (VOCAB_AA + Z_VOCAB_SIZE) * d
    elif spec.is_isd_candidate:
        fh = spec.flow_hidden_dim
        ah = spec.aux_hidden_dim
        p_aa_head = VOCAB_AA * d
        if not spec.has_flow_head:
            p_flow_head = 0
        elif spec.uses_flash_flow_head:
            dh_flow = fh // FLOW_FORMER_HEADS
            p_flow_blk = 16 * fh * fh + 6 * fh + 2 * dh_flow
            n_flow_blks = 1 if spec.is_bifurcated_flash2_isd_candidate else 2
            p_flow_head = (
                d
                + d * fh
                + (2 * AUX_CONTACT_PROJ_DIM) * fh
                + (FLOW_TIME_DIM * fh + fh)
                + (FLOW_TARGET_DIM * fh + fh)
                + n_flow_blks * p_flow_blk
                + (2 * fh * fh + 2 * fh)
                + (FLOW_TARGET_DIM * fh + FLOW_TARGET_DIM)
            )
        elif spec.uses_flowformer_head:
            dh_flow = fh // FLOW_FORMER_HEADS
            p_flow_blk = 16 * fh * fh + 6 * fh + 2 * dh_flow
            p_flow_head = (
                d
                + d * fh
                + (FLOW_TIME_DIM * fh + fh)
                + (FLOW_TARGET_DIM * fh + fh)
                + 2 * p_flow_blk
                + (2 * fh * fh + 2 * fh)
                + (FLOW_TARGET_DIM * fh + FLOW_TARGET_DIM)
            )
        else:
            p_flow_head = (
                d
                + d * fh
                + (FLOW_TIME_DIM * fh + fh)
                + (FLOW_TARGET_DIM * fh + fh)
                + 2 * (5 * fh * fh + 5 * fh)
                + (2 * fh * fh + 2 * fh)
                + (FLOW_TARGET_DIM * fh + FLOW_TARGET_DIM)
            )
        p_aux_head = (
            d
            + d * ah
            + (AUX_BURIAL_DIM * ah + AUX_BURIAL_DIM)
            + 2 * d * AUX_CONTACT_PROJ_DIM
            + 1
        )
        p_final_burial = (
            (AUX_BURIAL_DIM * d + AUX_BURIAL_DIM)
            if (spec.is_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate)
            else 0
        )
        p_heads = p_aa_head + p_flow_head + p_aux_head + p_final_burial
    else:
        p_heads = VOCAB_AA * d

    p_trunk = p_trunk_dense + p_moe_experts_active
    p_sparse_or_embed = p_embed + p_engram_tables + p_moe_experts_inactive
    p_total = p_trunk_dense + p_moe_experts_total + p_embed + p_engram_tables + p_reader + p_heads
    p_active = p_total - p_engram_tables - p_moe_experts_inactive

    if spec.uses_flash_looped_core:
        _, core_l, _ = resolve_flash_looped_partition(n_l)
        per_blk = p_attn_per_blk + (3 * d * d_ff + d)
        p_compute_equiv = p_active + (int(spec.k_loop) - 1) * core_l * per_blk
    elif spec.uses_looped:
        _, core_l, _ = resolve_looped_partition(n_l)
        per_blk = p_attn_per_blk + (3 * d * d_ff + d)
        p_compute_equiv = p_active + (int(spec.k_loop) - 1) * core_l * per_blk
    else:
        p_compute_equiv = p_active

    return {
        "P_total": int(p_total),
        "P_active": int(p_active),
        "P_trunk": int(p_trunk),
        "P_sparse_or_embed": int(p_sparse_or_embed),
        "P_embed": int(p_embed),
        "P_reader": int(p_reader),
        "P_heads": int(p_heads),
        "P_engram_tables": int(p_engram_tables),
        "P_moe_experts_total": int(p_moe_experts_total),
        "P_moe_experts_active": int(p_moe_experts_active),
        "P_moe_experts_inactive": int(p_moe_experts_inactive),
        "P_compute_equiv": int(p_compute_equiv),
    }


def solve_arena_scale(
    arch_family: str,
    target_p_total: str | int,
    *,
    engram_fraction: float | None = None,
    max_seq_len: int = 1024,
) -> ArenaModelSpec:
    """Solve TensorCore-aligned `(n_layers, d_model, n_heads, d_ff)` matching `target_p_total` within ±3%.

    Supports canonical tiers `"2m"`, `"8m"`, `"35m"`, `"150m"`, `"35m_iso_active"` (specifically matching
    `P_active = 35,000,000` for Sparse MoE `sota_aido_moe` comparison), or any integer budget `>= 250,000`.
    Width `d_model` is rounded to a multiple of `64` or `32` with even `n_heads` and `head_dim in {32, 64}`
    so Flash SDPA and TensorCores run at peak throughput across all Arena architectures.
    """
    raw_fam = str(arch_family).strip().lower()
    is_iso_active = False
    if raw_fam == "sota_aido_moe_iso_active":
        fam = "sota_aido_moe"
        is_iso_active = True
    else:
        fam = canonicalize_arena_family(raw_fam)

    if isinstance(target_p_total, str):
        tier_key = target_p_total.strip().lower()
        if tier_key in ARENA_SCALE_TIERS:
            if tier_key.endswith("_iso_active"):
                is_iso_active = True
            target = int(ARENA_SCALE_TIERS[tier_key])
            scale_tier = (
                f"{int(round(target / 1_000_000.0))}m_iso_active"
                if is_iso_active
                else tier_key
            )
        else:
            m_tier = re.fullmatch(r"(\d+)m(_iso_active)?", tier_key)
            if m_tier is None:
                raise ValueError(
                    f"Unknown scale tier {target_p_total!r}; expected one of {tuple(ARENA_SCALE_TIERS)}, "
                    f"'<N>m_iso_active', or int"
                )
            n_m = int(m_tier.group(1))
            target = n_m * 1_000_000
            if target < 250_000:
                raise ValueError(f"target_p_total must be >= 250,000, got {target}")
            if m_tier.group(2) is not None:
                is_iso_active = True
            scale_tier = f"{n_m}m_iso_active" if is_iso_active else f"{n_m}m"
    else:
        target = int(target_p_total)
        if target < 250_000:
            raise ValueError(f"target_p_total must be >= 250,000, got {target}")
        scale_tier = (
            f"iso_active_{int(round(target / 1_000_000.0))}m"
            if is_iso_active
            else f"p_{int(round(target / 1_000_000.0))}m"
        )

    # Candidate (d_model, n_heads) with d_model multiple of 32/64, n_heads even, head_dim in {16, 32, 64}
    width_grid: tuple[tuple[int, int], ...] = (
        (128, 4),
        (160, 10),
        (192, 6),
        (224, 14),
        (256, 8),
        (256, 4),
        (288, 18),
        (320, 10),
        (384, 12),
        (384, 6),
        (448, 14),
        (512, 8),
        (576, 18),
        (640, 10),
        (768, 12),
        (896, 14),
        (1024, 16),
        (1152, 18),
        (1280, 20),
        (1536, 24),
        (1792, 28),
        (2048, 32),
    )

    is_champion = fam in CHAMPION_ISD_CANDIDATE_FAMILIES
    is_moe = (fam == "sota_aido_moe") or is_champion
    is_bifurcated = fam in ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES
    is_engram = fam in (
        "isd_champion_moe_engram_attnres_se3",
        "isd_bifurcated_cd_trimodal_looped_engram_se3_flow",
        "isd_bifurcated_trimodal_looped_engram_se3_flow",
        "isd_flash_looped_engram_se3_flow",
        "isd_flash_trimodal_looped_engram_se3_flow",
        "isd_engram_looped_gated_se3_flowformer",
        "isd_compact_engram_se3_flow",
    )
    if engram_fraction is not None:
        eff_engram_fraction = float(engram_fraction)
    elif is_champion or is_bifurcated:
        eff_engram_fraction = BIFURCATED_ENGRAM_FRACTION
    elif fam == "isd_compact_engram_se3_flow":
        eff_engram_fraction = LEGACY_ENGRAM_FRACTION
    else:
        eff_engram_fraction = DEFAULT_ENGRAM_FRACTION
    target_metric_key = "P_active" if (is_iso_active and is_moe) else "P_total"

    best_score: tuple[float, float, int, int, int] | None = None
    best_spec: ArenaModelSpec | None = None

    for d_model, n_heads in width_grid:
        if d_model > 1280 and target < 250_000_000:
            continue
        if is_champion:
            is_35m_band = 30_000_000 <= target <= 45_000_000
            if is_35m_band and not (448 <= d_model <= 512):
                continue
            if target > 45_000_000 and d_model < 448:
                continue
            prefer_64_pen = 0.0 if (d_model % 64 == 0) else 0.0010
            min_l = 12 if is_35m_band else 6
            max_l = 16 if is_35m_band else 24
            dff_step = 16
            if is_iso_active:
                dff_min = max(64, int(math.floor((0.50 * d_model) / dff_step)) * dff_step)
                dff_max = max(dff_min, int(math.ceil((2.00 * d_model) / dff_step)) * dff_step)
                ideal_ff_ratio = 1.25
            else:
                dff_min = max(32, int(math.floor((0.20 * d_model) / dff_step)) * dff_step)
                dff_max = max(dff_min, int(math.ceil((1.25 * d_model) / dff_step)) * dff_step)
                ideal_ff_ratio = 0.32 if is_35m_band else 0.50
        elif is_bifurcated:
            if target >= 35_000_000 and d_model < 448:
                continue
            if 30_000_000 <= target <= 45_000_000 and d_model > 512:
                continue
            prefer_64_pen = 0.0 if (d_model % 64 == 0) else 0.0010
            min_l = 13 if (30_000_000 <= target <= 45_000_000) else 6
            max_l = 15 if (30_000_000 <= target <= 45_000_000) else 24
            dff_step = 16
            dff_min = max(96, int(math.floor((1.50 * d_model) / dff_step)) * dff_step)
            dff_max = max(dff_min, int(math.ceil((3.50 * d_model) / dff_step)) * dff_step)
            ideal_ff_ratio = 2.40
        else:
            prefer_64_pen = 0.0 if (d_model % 64 == 0) else 0.0015
            min_l = 6
            max_l = 24
            if is_moe and not is_iso_active:
                # 8 experts share the total FFN parameter budget under iso-P_total
                dff_step = 16 if d_model <= 256 else 32
                dff_min = max(32, int(math.floor((0.25 * d_model) / dff_step)) * dff_step)
                dff_max = max(dff_min, int(math.ceil((1.50 * d_model) / dff_step)) * dff_step)
                ideal_ff_ratio = 0.75
            else:
                dff_step = 32 if d_model < 384 else 64
                dff_min = max(96, int(math.floor((1.50 * d_model) / dff_step)) * dff_step)
                dff_max = max(dff_min, int(math.ceil((3.50 * d_model) / dff_step)) * dff_step)
                ideal_ff_ratio = 8.0 / 3.0

        d_mem = max(64, min(256, (d_model // 2 // 32) * 32))
        eng_target = int(round(eff_engram_fraction * float(target))) if is_engram else 0

        for n_layers in range(min_l, max_l + 1):
            if is_champion:
                aspect_ref = 32.0 if target <= 200_000_000 else 72.0
            elif is_bifurcated:
                aspect_ref = 33.0
            else:
                aspect_ref = 38.0
            aspect = float(d_model) / float(n_layers)
            aspect_pen = abs(math.log(max(1e-3, aspect) / aspect_ref))

            # Evaluate p0 at d_ff=0 and p1 at d_ff=dff_step to solve optimal d_ff analytically in O(1)!
            spec_low = ArenaModelSpec(
                arch_family=fam,
                scale_tier=scale_tier,
                target_p_total=target,
                n_layers=n_layers,
                d_model=d_model,
                n_heads=n_heads,
                d_ff=dff_min,
                engram_d_mem=d_mem,
                engram_target_table_params=eng_target,
                max_seq_len=max_seq_len,
            )
            p_low = exact_arena_param_breakdown(spec_low)[target_metric_key]
            if dff_max > dff_min:
                spec_next = ArenaModelSpec(
                    arch_family=fam,
                    scale_tier=scale_tier,
                    target_p_total=target,
                    n_layers=n_layers,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=dff_min + dff_step,
                    engram_d_mem=d_mem,
                    engram_target_table_params=eng_target,
                    max_seq_len=max_seq_len,
                )
                slope = max(
                    1,
                    (exact_arena_param_breakdown(spec_next)[target_metric_key] - p_low) // dff_step,
                )
                est_dff = float(dff_min) + float(target - p_low) / float(slope)
                cands = {
                    max(dff_min, min(dff_max, int(math.floor(est_dff / dff_step)) * dff_step)),
                    max(dff_min, min(dff_max, int(math.ceil(est_dff / dff_step)) * dff_step)),
                }
            else:
                cands = {dff_min}

            for d_ff in sorted(cands):
                cand_spec = ArenaModelSpec(
                    arch_family=fam,
                    scale_tier=scale_tier,
                    target_p_total=target,
                    n_layers=n_layers,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    engram_d_mem=d_mem,
                    engram_target_table_params=eng_target,
                    max_seq_len=max_seq_len,
                )
                brk = exact_arena_param_breakdown(cand_spec)
                realized = brk[target_metric_key]
                rel_err = abs(float(realized - target)) / float(target)
                ff_pen = abs((float(d_ff) / float(d_model)) - ideal_ff_ratio)
                if is_champion:
                    tol_thresh = 0.0058 if (30_000_000 <= target <= 45_000_000) else 0.019
                    in_tol_pen = 0.0 if rel_err <= tol_thresh else (20.0 * rel_err)
                    score = in_tol_pen + rel_err + 0.006 * aspect_pen + 0.012 * ff_pen + prefer_64_pen
                elif is_bifurcated:
                    in_tol_pen = 0.0 if rel_err <= 0.0048 else (20.0 * rel_err)
                    score = in_tol_pen + rel_err + 0.006 * aspect_pen + 0.003 * ff_pen + prefer_64_pen
                else:
                    # Prioritize hitting ±3% strictly first, then balanced aspect ratio & 64-aligned d_model
                    in_tol_pen = 0.0 if rel_err <= 0.028 else (10.0 * rel_err)
                    score = in_tol_pen + rel_err + 0.005 * aspect_pen + 0.002 * ff_pen + prefer_64_pen
                key = (score, rel_err, -int(d_model % 64 == 0), n_layers, d_model)
                if best_score is None or key < best_score:
                    best_score = key
                    best_lr = round(interpolate_arena_base_lr(brk["P_active"]), 7)
                    best_spec = ArenaModelSpec(
                        arch_family=fam,
                        scale_tier=scale_tier,
                        target_p_total=brk["P_total"] if (is_iso_active and is_moe) else target,
                        n_layers=n_layers,
                        d_model=d_model,
                        n_heads=n_heads,
                        d_ff=d_ff,
                        base_lr=best_lr,
                        engram_d_mem=d_mem,
                        engram_target_table_params=eng_target,
                        max_seq_len=max_seq_len,
                    )

    assert best_spec is not None
    final_brk = exact_arena_param_breakdown(best_spec)
    final_metric = final_brk[target_metric_key]
    rel_final = abs(float(final_metric - target)) / float(target)
    if rel_final > 0.03:
        raise RuntimeError(
            f"solve_arena_scale failed ±3% tolerance for {arch_family} @ {target_p_total}: "
            f"got {target_metric_key}={final_metric:,} vs target={target:,} ({rel_final:.2%})"
        )
    return best_spec


def build_toy_arena_spec(
    arch_family: str,
    *,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 4,
    d_ff: int = 128,
    max_seq_len: int = 256,
) -> ArenaModelSpec:
    """Build tiny CPU unit-test `ArenaModelSpec` (`d_model=64`) for any Arena architecture."""
    fam = canonicalize_arena_family(arch_family)
    eng_target = (
        16_384
        if fam
        in (
            "isd_champion_moe_engram_attnres_se3",
            "isd_bifurcated_cd_trimodal_looped_engram_se3_flow",
            "isd_bifurcated_trimodal_looped_engram_se3_flow",
            "isd_flash_looped_engram_se3_flow",
            "isd_flash_trimodal_looped_engram_se3_flow",
            "isd_engram_looped_gated_se3_flowformer",
            "isd_compact_engram_se3_flow",
        )
        else 0
    )
    tmp = ArenaModelSpec(
        arch_family=fam,
        scale_tier="toy_64d",
        target_p_total=100_000,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        base_lr=1.5e-3,
        max_seq_len=max_seq_len,
        engram_d_mem=32,
        engram_target_table_params=eng_target,
    )
    brk = exact_arena_param_breakdown(tmp)
    return ArenaModelSpec(
        arch_family=fam,
        scale_tier="toy_64d",
        target_p_total=brk["P_total"],
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        base_lr=1.5e-3,
        max_seq_len=max_seq_len,
        engram_d_mem=32,
        engram_target_table_params=eng_target,
    )


@dataclass(frozen=True)
class ArenaRunSpec:
    """Serializable run specification for Step 1 (Dual-Pool) and Step 2 (Natural Pan-Modal Subsets)."""

    run_id: str
    pool_type: str  # "pure_random" | "synthetic" | "natural"
    model_spec: ArenaModelSpec
    objective: str = "mlm_15"  # "mlm_15" | "mdm" | "two_stage"
    two_stage_mlm_fraction: float = 0.80
    epochs: int = 24
    milestone_epochs: tuple[int, ...] = (2, 4, 8, 12, 16, 20, 24)
    global_batch_size: int = 128
    micro_batch_size: int = 64
    optimizer: str = "muon"  # "muon" | "adamw"
    muon_lr: float = 0.02
    weight_decay: float = 0.01
    engram_weight_decay: float = -1.0
    lr_schedule: str = "wsd"
    cooldown_fraction: float = 0.20
    precision: str = "bf16"  # "bf16" | "fp32"
    seed: int = 20261207
    # Pure-random pool knobs
    capacity_ratio: float = 1.0
    pure_random_mode: str = "all"
    pure_random_n_sequences: int | None = None
    # Synthetic 100M pool knobs
    d_tokens: int = 100_000_000
    m_families: int = 4096
    max_eval_sequences: int = 512
    # Step 2 Natural Pan-Modal Subset knobs (M in {500, 1000, 2000})
    natural_arm_id: str = "M500"
    extra_tags: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        assert_no_forbidden_infra_strings(self.run_id, label="run_id")
        if self.pool_type not in ARENA_POOL_TYPES:
            raise ValueError(f"Unsupported pool_type {self.pool_type!r}; expected {ARENA_POOL_TYPES}")
        if self.objective not in ARENA_OBJECTIVES:
            raise ValueError(f"Unsupported objective {self.objective!r}; expected {ARENA_OBJECTIVES}")
        if not (0.10 <= float(self.two_stage_mlm_fraction) <= 0.95):
            raise ValueError("two_stage_mlm_fraction must lie in [0.10, 0.95]")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if float(self.engram_weight_decay) < 0.0:
            default_ewd = (
                0.01
                if (
                    (
                        self.model_spec.is_bifurcated_flash2_isd_candidate
                        or self.model_spec.is_champion_fusion_isd_candidate
                    )
                    and self.model_spec.uses_engram
                )
                else 0.0
            )
            object.__setattr__(self, "engram_weight_decay", default_ewd)
        ms = tuple(sorted({int(e) for e in self.milestone_epochs if 1 <= int(e) <= self.epochs} | {int(self.epochs)}))
        object.__setattr__(self, "milestone_epochs", ms)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "run_id": self.run_id,
            "pool_type": self.pool_type,
            "model_spec": self.model_spec.to_dict(),
            "objective": self.objective,
            "two_stage_mlm_fraction": float(self.two_stage_mlm_fraction),
            "epochs": int(self.epochs),
            "milestone_epochs": [int(e) for e in self.milestone_epochs],
            "global_batch_size": int(self.global_batch_size),
            "micro_batch_size": int(self.micro_batch_size),
            "optimizer": self.optimizer,
            "muon_lr": float(self.muon_lr),
            "weight_decay": float(self.weight_decay),
            "engram_weight_decay": float(self.engram_weight_decay),
            "lr_schedule": self.lr_schedule,
            "cooldown_fraction": float(self.cooldown_fraction),
            "precision": self.precision,
            "seed": int(self.seed),
            "capacity_ratio": float(self.capacity_ratio),
            "pure_random_mode": self.pure_random_mode,
            "pure_random_n_sequences": (
                int(self.pure_random_n_sequences)
                if self.pure_random_n_sequences is not None
                else None
            ),
            "d_tokens": int(self.d_tokens),
            "m_families": int(self.m_families),
            "max_eval_sequences": int(self.max_eval_sequences),
            "natural_arm_id": self.natural_arm_id,
            "extra_tags": dict(self.extra_tags),
        }
        assert_no_forbidden_infra_strings(payload, label="ArenaRunSpec")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArenaRunSpec:
        mspec = ArenaModelSpec.from_dict(data["model_spec"])
        default_ewd = (
            0.01
            if ((mspec.is_bifurcated_flash2_isd_candidate or mspec.is_champion_fusion_isd_candidate) and mspec.uses_engram)
            else 0.0
        )
        return cls(
            run_id=str(data["run_id"]),
            pool_type=str(data["pool_type"]),
            model_spec=mspec,
            objective=str(data.get("objective", "mlm_15")),
            two_stage_mlm_fraction=float(data.get("two_stage_mlm_fraction", 0.80)),
            epochs=int(data.get("epochs", 24)),
            milestone_epochs=tuple(int(e) for e in data.get("milestone_epochs", (2, 4, 8, 12, 16, 20, 24))),
            global_batch_size=int(data.get("global_batch_size", 128)),
            micro_batch_size=int(data.get("micro_batch_size", 64)),
            optimizer=str(data.get("optimizer", "muon")),
            muon_lr=float(data.get("muon_lr", 0.02)),
            weight_decay=float(data.get("weight_decay", 0.01)),
            engram_weight_decay=float(data.get("engram_weight_decay", default_ewd)),
            lr_schedule=str(data.get("lr_schedule", "wsd")),
            cooldown_fraction=float(data.get("cooldown_fraction", 0.20)),
            precision=str(data.get("precision", "bf16")),
            seed=int(data.get("seed", 20261207)),
            capacity_ratio=float(data.get("capacity_ratio", 1.0)),
            pure_random_mode=str(data.get("pure_random_mode", "all")),
            pure_random_n_sequences=(
                int(data["pure_random_n_sequences"])
                if data.get("pure_random_n_sequences") is not None
                else None
            ),
            d_tokens=int(data.get("d_tokens", 100_000_000)),
            m_families=int(data.get("m_families", 4096)),
            max_eval_sequences=int(data.get("max_eval_sequences", 512)),
            natural_arm_id=str(data.get("natural_arm_id", "M500")),
            extra_tags=dict(data.get("extra_tags") or {}),
        )


def build_step1_arena_queue_specs(
    *,
    pure_random_scales: Sequence[str] = ("2m",),
    pure_random_epochs: int = 3600,
    pure_random_capacity_ratio: float = 1.5,
    pure_random_milestones: Sequence[int] = (20, 50, 100, 200, 400, 800, 1200, 1800, 2400, 3000, 3600),
    pure_random_global_batch_size: int = 256,
    pure_random_micro_batch_size: int = 128,
    synthetic_scale: str = "35m",
    synthetic_epochs: int = 24,
    synthetic_milestones: Sequence[int] = (2, 4, 8, 12, 16, 20, 24),
    d_tokens: int = 100_000_000,
    m_families: int = 4096,
    objective_override: str | None = None,
    seed: int = 20261207,
) -> list[ArenaRunSpec]:
    """Generate canonical Step-1 Dual-Pool Arena queue specs (`2M` deep-saturation pure_random + `35M` synthetic_gt_100m).

    Covers all 5 SOTA Gatekeepers + `sota_aido_moe` at `35m_iso_active` + the 2 active Round-2 ISD Candidates.
    """
    runs: list[ArenaRunSpec] = []

    # Track 1: Pure-Random deep-saturation c_inf & E_mem calibration (5 SOTA + 2 active ISD = 7 architectures)
    pr_ms = tuple(
        sorted(
            {
                int(e)
                for e in tuple(pure_random_milestones) + (int(pure_random_epochs),)
                if 1 <= int(e) <= int(pure_random_epochs)
            }
        )
    )
    is_deep_sat = int(pure_random_epochs) >= 1800
    for sc in pure_random_scales:
        for fam in ALL_ACTIVE_ARENA_FAMILIES:
            mspec = solve_arena_scale(fam, sc)
            obj = objective_override or "mlm_15"
            sat_tag = f"_sat{int(pure_random_epochs)}" if is_deep_sat else ""
            rid = slugify_token(f"step1_purerand_{sc}{sat_tag}_{fam}_{obj}")
            runs.append(
                ArenaRunSpec(
                    run_id=rid,
                    pool_type="pure_random",
                    model_spec=mspec,
                    objective=obj,
                    epochs=int(pure_random_epochs),
                    milestone_epochs=pr_ms,
                    global_batch_size=int(pure_random_global_batch_size),
                    micro_batch_size=int(pure_random_micro_batch_size),
                    capacity_ratio=float(pure_random_capacity_ratio),
                    pure_random_mode="single",
                    seed=int(seed),
                    extra_tags={
                        "arena_track": "pure_random_calibration",
                        "arch_label": fam,
                        "calibration_tier": "deep_saturation" if is_deep_sat else "standard",
                    },
                )
            )

    # Track 2: 100M Multimodal Synthetic Arena (5 SOTA + sota_aido_moe_iso_active + 2 active ISD = 8 arms)
    arena_arms: list[tuple[str, str, str]] = [
        *((fam, fam, synthetic_scale) for fam in SOTA_GATEKEEPER_FAMILIES),
        ("sota_aido_moe_iso_active", "sota_aido_moe", "35m_iso_active"),
        *((fam, fam, synthetic_scale) for fam in ACTIVE_ISD_CANDIDATE_FAMILIES),
    ]
    syn_ms = tuple(int(e) for e in synthetic_milestones)
    for arm_label, fam, sc_tier in arena_arms:
        mspec = solve_arena_scale(fam, sc_tier)
        obj = objective_override or default_arena_objective_for_family(fam, pool_type="synthetic")
        rid = slugify_token(f"step1_syn100m_{sc_tier}_{arm_label}_{obj}")
        runs.append(
            ArenaRunSpec(
                run_id=rid,
                pool_type="synthetic",
                model_spec=mspec,
                objective=obj,
                epochs=int(synthetic_epochs),
                milestone_epochs=syn_ms,
                global_batch_size=256,
                micro_batch_size=64,
                d_tokens=int(d_tokens),
                m_families=int(m_families),
                max_eval_sequences=512,
                seed=int(seed),
                extra_tags={"arena_track": "synthetic_gt_100m_arena", "arch_label": arm_label},
            )
        )

    return runs


def build_step2_natural_queue_specs(
    *,
    arch_families: Sequence[str] = ALL_ACTIVE_ARENA_FAMILIES,
    natural_arms: Sequence[str] = ("M500", "M1000", "M2000"),
    scale_tier: str = "35m",
    epochs: int = 24,
    milestone_epochs: Sequence[int] = (4, 8, 12, 16, 20, 24),
    objective_override: str | None = None,
    seed: int = 20261207,
) -> list[ArenaRunSpec]:
    """Generate Step-2 Natural Pan-Modal Subsets (`M in {500, 1000, 2000}`) queue specs."""
    runs: list[ArenaRunSpec] = []
    nat_ms = tuple(int(e) for e in milestone_epochs)
    for arm_id in natural_arms:
        for fam in arch_families:
            is_iso = str(fam).strip().lower() == "sota_aido_moe_iso_active"
            eff_tier = "35m_iso_active" if is_iso else scale_tier
            mspec = solve_arena_scale(fam, eff_tier)
            obj = objective_override or default_arena_objective_for_family(mspec.arch_family, pool_type="natural")
            rid = slugify_token(f"step2_nat_{arm_id}_{eff_tier}_{fam}_{obj}")
            runs.append(
                ArenaRunSpec(
                    run_id=rid,
                    pool_type="natural",
                    model_spec=mspec,
                    objective=obj,
                    epochs=int(epochs),
                    milestone_epochs=nat_ms,
                    global_batch_size=128,
                    micro_batch_size=32,
                    natural_arm_id=str(arm_id),
                    seed=int(seed),
                    extra_tags={"arena_track": "natural_panmodal_subsets", "arch_label": str(fam)},
                )
            )
    return runs


__all__ = [
    "AA20",
    "AA_TO_ID",
    "ACTIVE_ISD_CANDIDATE_FAMILIES",
    "ALL_ACTIVE_ARENA_FAMILIES",
    "ALL_ARENA_FAMILIES",
    "ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES",
    "ALT_MASK_AA_ID",
    "ARENA_CHECKPOINT_SCHEMA",
    "ARENA_OBJECTIVES",
    "ARENA_POOL_TYPES",
    "ARENA_QUEUE_SCHEMA",
    "ARENA_RUN_RECEIPT_SCHEMA",
    "ARENA_SCALE_TIERS",
    "ARENA_SUMMARY_SCHEMA",
    "AUX_BURIAL_DIM",
    "AUX_CONTACT_PROJ_DIM",
    "ArenaModelSpec",
    "ArenaRunSpec",
    "BIFURCATED_ENGRAM_FRACTION",
    "CHAMPION_ATTNRES_BLOCKS",
    "CHAMPION_ISD_CANDIDATE_FAMILIES",
    "DEFAULT_ENGRAM_FRACTION",
    "DEFAULT_ENGRAM_HEADS",
    "DEFAULT_ENGRAM_ORDERS",
    "DEFAULT_HOMOLOG_K",
    "FLOW_FORMER_HEADS",
    "FLOW_TARGET_DIM",
    "FLOW_TIME_DIM",
    "ISD_CANDIDATE_FAMILIES",
    "ITER_PAIR_RANK",
    "LEGACY_ENGRAM_FRACTION",
    "LN2",
    "LOG2_20",
    "MASK_AA_ID",
    "MASK_Z_ID",
    "ONLINE_DELTA_CAL_GUARDRAIL",
    "PAD_AA_ID",
    "PAD_Z_ID",
    "PROSST_COMPOUND_ACTIVE",
    "PROSST_COMPOUND_VOCAB_SIZE",
    "PROSST_OUTPUT_VOCAB_SIZE",
    "PROSST_PAD_ID",
    "PROSST_PAIR_RANK",
    "PROSST_REL_POS_BINS",
    "PRUNED_ISD_CANDIDATE_FAMILIES",
    "ROUND2_FLASH_ISD_CANDIDATE_FAMILIES",
    "ROUND3_BIFURCATED_ISD_CANDIDATE_FAMILIES",
    "ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES",
    "SE3_FLASH_NODE_IN_DIM",
    "SE3_KNN_EDGE_IN_DIM",
    "SE3_KNN_K",
    "SE3_KNN_RBF_KERNELS",
    "SE3_NODE_IN_DIM",
    "SE3_PAIR_HIDDEN_DIM",
    "SE3_PAIR_IN_DIM",
    "SE3_RBF_KERNELS",
    "SEQ_INPUT_VOCAB_SIZE",
    "SOTA_GATEKEEPER_FAMILIES",
    "VOCAB_AA",
    "Z_INPUT_VOCAB_SIZE",
    "Z_VOCAB_SIZE",
    "build_step1_arena_queue_specs",
    "build_step2_natural_queue_specs",
    "build_toy_arena_spec",
    "canonicalize_arena_family",
    "default_arena_objective_for_family",
    "exact_arena_param_breakdown",
    "interpolate_arena_base_lr",
    "resolve_champion_cross_homolog_layers",
    "resolve_champion_macro_block_ends",
    "resolve_cross_homolog_layers",
    "resolve_flash_looped_partition",
    "resolve_looped_partition",
    "solve_arena_scale",
]
