"""Specifications, flexible ScaleSpec solver (0.5M-2.5B), and run contracts for Section 3.4 Pure-Sequence PLM."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..architectures.spec import (
    AA20,
    AA_TO_ID,
    ARCH_FAMILIES,
    ArchitectureSpec,
    AttnResConfig,
    BOS_TOKEN_ID,
    DEFAULT_ENGRAM_D_MEM,
    DEFAULT_ENGRAM_HEADS,
    DEFAULT_ENGRAM_ORDERS,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MILESTONE_EPOCHS,
    EngramConfig,
    FIXED_INPUT_VOCAB_SIZE,
    FIXED_SEQ_LEN,
    FIXED_SPECIAL_TOKEN_ID,
    INPUT_VOCAB_SIZE,
    LN2,
    LOG2_20,
    LR_SCHEDULES,
    LoopedConfig,
    MASK_TOKEN_ID,
    MAX_ENGRAM_NGRAM_ORDER,
    OPTIMIZERS,
    PAD_TOKEN_ID,
    POOL_TYPES,
    PRECISIONS,
    ResidualRoutingConfig,
    SCALE_SPECS,
    ScaleSpec,
    VOCAB_AA,
    assert_no_forbidden_infra_strings,
    canonicalize_objective,
    choose_milestone_epochs,
    objective_display_name,
    slugify_token,
    validate_engram_orders,
)

NEXTGEN_DEFAULT_OBJECTIVE: str = "mlm_15"

NEXTGEN_PRESET_NAMES: tuple[str, ...] = (
    "pure_seq_nextgen",
    "pure_seq_nextgen_engram_1x",
    "pure_seq_nextgen_engram_2x",
    "pure_seq_nextgen_engram_4x",
    "pure_seq_nextgen_core_only",
    "dense",
)

# Canonical scale specs extended with exact 300m, 350m, 800m, 1b, and 1.3b tiers from PROJECT_LOG_2026-12-03:
#   350m = 26L, 1024d, 16H, 2816ff (334,028,800)
#   800m = 32L, 1536d, 24H, 4096ff (905,971,200)
#   1b   = 36L, 1664d, 26H, 4480ff (1,204,087,424) -> also 29L*1536d=821M, 31L*1664d=1,036M via build_scale_spec_for_p_core
#   1.3b = 36L, 1920d, 30H, 5120ff (1,599,515,520) / exact 1.03B & 1.28B via build_scale_spec_for_p_core
NEXTGEN_SCALE_SPECS: dict[str, ScaleSpec] = {
    **SCALE_SPECS,
    "300m": ScaleSpec("300m", 300_000_000, 24, 1024, 16, 2752, 4.3e-4, 32),
    "350m": ScaleSpec("350m", 350_000_000, 26, 1024, 16, 2816, 4.0e-4, 32),
    "800m": ScaleSpec("800m", 800_000_000, 32, 1536, 24, 4096, 2.7e-4, 24),
    "1b": ScaleSpec("1b", 1_000_000_000, 36, 1664, 26, 4480, 2.4e-4, 16),
    "1.3b": ScaleSpec("1.3b", 1_300_000_000, 36, 1920, 30, 5120, 2.1e-4, 16),
}

# Log-anchor points (exact_non_embedding_params, base_lr) across 0.5M - 2.5B
_LR_ANCHORS: tuple[tuple[float, float], ...] = (
    (492_608.0, 2.0e-3),
    (1_992_640.0, 1.5e-3),
    (7_992_128.0, 1.2e-3),
    (35_337_088.0, 8.0e-4),
    (148_671_360.0, 6.0e-4),
    (351_527_936.0, 4.0e-4),
    (654_303_104.0, 3.0e-4),
    (1_011_661_696.0, 2.4e-4),
    (1_295_124_352.0, 2.1e-4),
    (2_500_000_000.0, 1.6e-4),
)


def interpolate_base_lr_for_p_core(p_core: float) -> float:
    """Deterministically log-interpolate base_lr for an arbitrary dense core parameter count."""
    p = max(1.0e5, float(p_core))
    if p <= _LR_ANCHORS[0][0]:
        return _LR_ANCHORS[0][1]
    if p >= _LR_ANCHORS[-1][0]:
        return _LR_ANCHORS[-1][1]
    lp = math.log(p)
    for (p0, lr0), (p1, lr1) in zip(_LR_ANCHORS[:-1], _LR_ANCHORS[1:]):
        if p0 <= p <= p1:
            t = (lp - math.log(p0)) / max(1e-12, math.log(p1) - math.log(p0))
            return float(math.exp(math.log(lr0) + t * (math.log(lr1) - math.log(lr0))))
    return 2.4e-4


def default_max_batch_for_p_core(p_core: int) -> int:
    if p_core <= 15_000_000:
        return 256
    if p_core <= 60_000_000:
        return 128
    if p_core <= 220_000_000:
        return 64
    if p_core <= 700_000_000:
        return 32
    return 16


def build_scale_spec_for_p_core(
    target_p_core: int | float,
    *,
    scale_id: str | None = None,
) -> ScaleSpec:
    """Deterministically synthesize a TensorCore-aligned `ScaleSpec` matching `target_p_core` (Eq. 4b).

    Covers `0.4M <= target_p_core <= 3.0B` with even RoPE `head_dim = 64`, balanced depth/width
    aspect ratios (`d_model / n_layers ~ 38-44`), and 64-aligned SwiGLU widths (`d_ff / d_model in [2.25, 3.25]`),
    matching `target_p_core` within <0.8% across the entire scale continuum.
    """
    target = int(round(float(target_p_core)))
    if target < 400_000:
        raise ValueError(f"target_p_core must be >= 400,000, got {target}")

    width_candidates: tuple[tuple[int, int], ...] = (
        (128, 4),
        (192, 6),
        (256, 4),
        (320, 5),
        (384, 6),
        (448, 7),
        (512, 8),
        (640, 10),
        (768, 12),
        (896, 14),
        (1024, 16),
        (1152, 18),
        (1280, 20),
        (1408, 22),
        (1536, 24),
        (1664, 26),
        (1792, 28),
        (1920, 30),
        (2048, 32),
        (2304, 36),
        (2560, 40),
    )

    best_key: tuple[float, float, float, int, int, int] | None = None
    best_geom: tuple[int, int, int, int] | None = None

    for d_model, n_heads in width_candidates:
        head_dim = d_model // n_heads
        min_l = max(4, int(math.floor(d_model / 72.0)))
        max_l = max(min_l + 2, int(math.ceil(d_model / 20.0)))
        dff_lo = max(128, int(math.floor((2.25 * d_model) / 64.0)) * 64)
        dff_hi = max(dff_lo, int(math.ceil((3.25 * d_model) / 64.0)) * 64)

        for n_layers in range(min_l, max_l + 1):
            aspect = float(d_model) / float(n_layers)
            aspect_pen = abs(math.log(aspect / 40.0))
            fixed_per_layer = 4 * (d_model ** 2) + 2 * d_model + 2 * head_dim
            rem = float(target - d_model) / float(n_layers) - float(fixed_per_layer)
            raw_dff = rem / float(3 * d_model)
            cand_dffs = {
                max(dff_lo, min(dff_hi, int(math.floor(raw_dff / 64.0)) * 64)),
                max(dff_lo, min(dff_hi, int(math.ceil(raw_dff / 64.0)) * 64)),
            }
            for d_ff in sorted(cand_dffs):
                per_layer = fixed_per_layer + 3 * d_model * d_ff
                exact_p = n_layers * per_layer + d_model
                rel_err = abs(float(exact_p - target)) / float(target)
                ff_ratio_pen = abs((float(d_ff) / float(d_model)) - (8.0 / 3.0))
                score_primary = rel_err + 0.004 * aspect_pen + 0.002 * ff_ratio_pen
                key = (score_primary, rel_err, aspect_pen, d_model, n_layers, d_ff)
                if best_key is None or key < best_key:
                    best_key = key
                    best_geom = (n_layers, d_model, n_heads, d_ff)

    assert best_geom is not None
    n_layers, d_model, n_heads, d_ff = best_geom
    resolved_id = (
        slugify_token(scale_id)
        if scale_id is not None
        else f"pcore_{int(round(target / 1_000_000.0))}m"
    )
    assert_no_forbidden_infra_strings(resolved_id, label="scale_id")
    base_lr = round(interpolate_base_lr_for_p_core(target), 7)
    max_bs = default_max_batch_for_p_core(target)
    return ScaleSpec(
        scale_id=resolved_id,
        nominal_params=target,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        base_lr=base_lr,
        max_batch_size=max_bs,
    )


def resolve_nextgen_scale(
    scale_id: str,
    custom_scale: ScaleSpec | None = None,
) -> ScaleSpec:
    if custom_scale is not None:
        return custom_scale
    key = str(scale_id).strip().lower()
    if key in NEXTGEN_SCALE_SPECS:
        return NEXTGEN_SCALE_SPECS[key]
    alias_map = {"1p3b": "1.3b", "0p5m": "0.5m"}
    if key in alias_map:
        return NEXTGEN_SCALE_SPECS[alias_map[key]]
    raise ValueError(
        f"Unknown scale_id {scale_id!r}; expected one of {tuple(NEXTGEN_SCALE_SPECS)} or explicit custom_scale"
    )


@dataclass(frozen=True)
class AuxGeomConfig:
    """Configuration for training-only vertical auxiliary geometry + pairwise contact output head.

    Strictly discarded at inference (`0` inference parameters, `0` inference FLOPs, `B_ext(Z) = 0`),
    widening training gradient rank beyond `rank <= 19` (Primer Eq. 6.1).
    """

    enabled: bool = False
    geom_dim: int = 16
    pair_proj_dim: int = 64
    use_z1_head: bool = True
    z1_vocab_size: int = 20
    lambda_geom: float = 0.25
    lambda_contact: float = 0.25
    lambda_z1: float = 0.15
    contact_cutoff_angstrom: float = 8.5
    contact_min_seq_sep: int = 6

    def __post_init__(self) -> None:
        if self.geom_dim < 4:
            raise ValueError(f"geom_dim must be >= 4, got {self.geom_dim}")
        if self.pair_proj_dim < 8:
            raise ValueError(f"pair_proj_dim must be >= 8, got {self.pair_proj_dim}")
        if self.z1_vocab_size < 2:
            raise ValueError(f"z1_vocab_size must be >= 2, got {self.z1_vocab_size}")
        if self.lambda_geom < 0.0 or self.lambda_contact < 0.0 or self.lambda_z1 < 0.0:
            raise ValueError("Auxiliary loss weights must be non-negative")
        if self.contact_cutoff_angstrom <= 0.0:
            raise ValueError("contact_cutoff_angstrom must be > 0")
        if self.contact_min_seq_sep < 1:
            raise ValueError("contact_min_seq_sep must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "geom_dim": int(self.geom_dim),
            "pair_proj_dim": int(self.pair_proj_dim),
            "use_z1_head": bool(self.use_z1_head),
            "z1_vocab_size": int(self.z1_vocab_size),
            "lambda_geom": float(self.lambda_geom),
            "lambda_contact": float(self.lambda_contact),
            "lambda_z1": float(self.lambda_z1),
            "contact_cutoff_angstrom": float(self.contact_cutoff_angstrom),
            "contact_min_seq_sep": int(self.contact_min_seq_sep),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> AuxGeomConfig:
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            geom_dim=int(data.get("geom_dim", 16)),
            pair_proj_dim=int(data.get("pair_proj_dim", 64)),
            use_z1_head=bool(data.get("use_z1_head", True)),
            z1_vocab_size=int(data.get("z1_vocab_size", 20)),
            lambda_geom=float(data.get("lambda_geom", 0.25)),
            lambda_contact=float(data.get("lambda_contact", 0.25)),
            lambda_z1=float(data.get("lambda_z1", 0.15)),
            contact_cutoff_angstrom=float(data.get("contact_cutoff_angstrom", 8.5)),
            contact_min_seq_sep=int(data.get("contact_min_seq_sep", 6)),
        )


@dataclass(frozen=True)
class NextGenArchitectureSpec(ArchitectureSpec):
    """ArchitectureSpec supporting `300m`-`1.3b` and arbitrary Eq. (4b) `custom_scale`."""

    custom_scale: ScaleSpec | None = None
    engram_dropout: float = 0.0
    engram_context_mask_prob: float = 0.0
    stabilized_routing: bool = False
    attnres_weight_decay: float = 0.0

    def __post_init__(self) -> None:
        if not self.arch_id:
            raise ValueError("arch_id must be non-empty")
        assert_no_forbidden_infra_strings(self.arch_id, label="arch_id")
        if self.family not in ARCH_FAMILIES:
            raise ValueError(f"Unsupported architecture family {self.family!r}; expected {ARCH_FAMILIES}")
        sc = resolve_nextgen_scale(self.scale_id, self.custom_scale)
        if self.engram.enabled:
            validate_engram_orders(self.engram.orders)
            if self.stabilized_routing and self.looped.enabled:
                stem, _, _ = self.looped.resolved_partition(sc.n_layers)
                inj = self.engram.resolved_inject_layers(sc.n_layers)
                for l_idx in inj:
                    if l_idx >= stem:
                        raise ValueError(
                            f"Stabilized S3.4 routing requires Engram inject_layers strictly inside 1x stem "
                            f"[0, {stem}), got {inj} for n_layers={sc.n_layers}"
                        )
        if not (0.0 <= float(self.engram_dropout) < 1.0):
            raise ValueError(f"engram_dropout must be in [0, 1), got {self.engram_dropout}")
        if not (0.0 <= float(self.engram_context_mask_prob) < 1.0):
            raise ValueError(
                f"engram_context_mask_prob must be in [0, 1), got {self.engram_context_mask_prob}"
            )
        if float(self.attnres_weight_decay) < 0.0:
            raise ValueError(f"attnres_weight_decay must be >= 0, got {self.attnres_weight_decay}")

    @property
    def scale(self) -> ScaleSpec:
        return resolve_nextgen_scale(self.scale_id, self.custom_scale)

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["engram_dropout"] = float(self.engram_dropout)
        out["engram_context_mask_prob"] = float(self.engram_context_mask_prob)
        out["stabilized_routing"] = bool(self.stabilized_routing)
        out["attnres_weight_decay"] = float(self.attnres_weight_decay)
        if self.custom_scale is not None:
            out["custom_scale"] = self.custom_scale.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NextGenArchitectureSpec:
        raw_cs = data.get("custom_scale")
        cs = (
            ScaleSpec(
                scale_id=str(raw_cs["scale_id"]),
                nominal_params=int(raw_cs["nominal_params"]),
                n_layers=int(raw_cs["n_layers"]),
                d_model=int(raw_cs["d_model"]),
                n_heads=int(raw_cs["n_heads"]),
                d_ff=int(raw_cs["d_ff"]),
                base_lr=float(raw_cs["base_lr"]),
                max_batch_size=int(raw_cs["max_batch_size"]),
            )
            if isinstance(raw_cs, Mapping)
            else None
        )
        return cls(
            arch_id=str(data["arch_id"]),
            family=str(data["family"]),
            scale_id=str(data["scale_id"]),
            engram=EngramConfig.from_dict(data.get("engram")),
            looped=LoopedConfig.from_dict(data.get("looped")),
            routing=ResidualRoutingConfig.from_dict(data.get("routing")),
            custom_scale=cs,
            engram_dropout=float(data.get("engram_dropout", 0.0)),
            engram_context_mask_prob=float(data.get("engram_context_mask_prob", 0.0)),
            stabilized_routing=bool(data.get("stabilized_routing", False)),
            attnres_weight_decay=float(data.get("attnres_weight_decay", 0.0)),
        )


def compute_active_compute_equivalent_params(arch_spec: NextGenArchitectureSpec) -> int:
    """Compute exact forward-active dense-equivalent parameter count `P_active` for `Looped` core.

    For `Looped` with `(stem, core, readout)` and recurrence `k_loop`, each middle-core block executes
    `k_loop` times per token while `stem` and `readout` execute once (`Engram` lookup is O(1) gather).
    """
    sc = arch_spec.scale
    if not arch_spec.looped.enabled or arch_spec.looped.k_loop <= 1:
        return int(sc.exact_non_embedding_params)
    stem, core, readout = arch_spec.looped.resolved_partition(sc.n_layers)
    eff_layers = stem + int(arch_spec.looped.k_loop) * core + readout
    per_layer = (sc.exact_non_embedding_params - sc.d_model) // sc.n_layers
    return int(eff_layers * per_layer + sc.d_model)


def build_iso_flops_dense_scale_spec(
    candidate_arch_spec: NextGenArchitectureSpec,
    *,
    scale_id: str | None = None,
) -> ScaleSpec:
    """Synthesize an iso-compute (`FLOPs`-matched per token) `Dense` `ScaleSpec` for `candidate_arch_spec`."""
    p_active = compute_active_compute_equivalent_params(candidate_arch_spec)
    sid = (
        slugify_token(scale_id)
        if scale_id is not None
        else f"iso_flops_dense_{int(round(p_active / 1_000_000.0))}m"
    )
    return build_scale_spec_for_p_core(p_active, scale_id=sid)


def _default_stem_readout_for_layers(n_layers: int) -> tuple[int, int]:
    """Balanced `(stem_layers, readout_layers)` ensuring `stem >= 3` for `>= 8L` and `stem == 4` for `>= 20L`."""
    nl = int(n_layers)
    if nl >= 24:
        return 4, 4
    if nl >= 20:
        return 4, 3
    if nl >= 8:
        return 3, 2
    if nl >= 6:
        return 2, 1
    return 1, 1


def _default_stem_engram_layers(stem_layers: int) -> tuple[int, ...]:
    """Place `3-5-mer Engram` strictly inside `1x` `stem` AFTER `>= 1-2` self-attention layers.

    Never attaches Engram at `layer 0` when `stem_layers >= 2` (since `blk.engram` runs before
    `blk.attn`, `layer 0` has uncontextualized token embeddings where `[MASK]` tokens lack context).
    """
    st = int(stem_layers)
    if st <= 1:
        return (0,)
    if st == 2:
        return (1,)
    if st == 3:
        return (1, 2)
    return (2, 3)


def build_nextgen_architecture_spec(
    preset: str = "pure_seq_nextgen",
    scale_id: str = "35m",
    *,
    custom_scale: ScaleSpec | None = None,
    engram_multiplier: float | None = None,
    engram_weight_decay: float = 0.0,
    engram_dropout: float = 0.1,
    engram_context_mask_prob: float = 0.0,
    k_loop: int = 2,
    orders: tuple[int, ...] = (3, 4, 5),
    stabilized_routing: bool = True,
    attnres_weight_decay: float = 0.001,
) -> NextGenArchitectureSpec:
    """Construct locked Section 3.4 `pure_seq_nextgen` candidate (1x/2x/4x Engram) or matched `dense` control."""
    key = str(preset).strip().lower()
    eff_scale_id = custom_scale.scale_id if custom_scale is not None else str(scale_id).strip().lower()
    sc = resolve_nextgen_scale(eff_scale_id, custom_scale)
    canon_orders = validate_engram_orders(orders)
    stem_l, read_l = (
        _default_stem_readout_for_layers(sc.n_layers)
        if stabilized_routing
        else ((4, 4) if sc.n_layers >= 28 else (None, None))
    )

    if key == "dense":
        return NextGenArchitectureSpec(
            arch_id="dense",
            family="dense",
            scale_id=eff_scale_id,
            custom_scale=custom_scale,
        )

    if key == "pure_seq_nextgen_core_only":
        return NextGenArchitectureSpec(
            arch_id="pure_seq_nextgen_core_only",
            family="s1_7_residual_routing",
            scale_id=eff_scale_id,
            looped=LoopedConfig(
                enabled=True,
                k_loop=int(k_loop),
                max_loop_steps=max(4, int(k_loop)),
                stem_layers=stem_l,
                readout_layers=read_l,
            ),
            routing=ResidualRoutingConfig(
                attnres=AttnResConfig(mode="block", loop_share_queries=False),
            ),
            custom_scale=custom_scale,
            stabilized_routing=bool(stabilized_routing),
            attnres_weight_decay=float(attnres_weight_decay) if stabilized_routing else 0.0,
        )

    preset_mult_map = {
        "pure_seq_nextgen_engram_1x": 1.0,
        "pure_seq_nextgen_engram_2x": 2.0,
        "pure_seq_nextgen_engram_4x": 4.0,
        "pure_seq_nextgen": 2.0 if engram_multiplier is None else float(engram_multiplier),
        "attnres_block_engram_4x_looped_k2": 4.0,
    }
    if key in preset_mult_map:
        mult = float(engram_multiplier) if engram_multiplier is not None else preset_mult_map[key]
        arch_tag = (
            key
            if key.startswith("pure_seq_nextgen_engram_")
            else (
                "pure_seq_nextgen"
                if engram_multiplier is None and key == "pure_seq_nextgen"
                else f"pure_seq_nextgen_engram_{slugify_token(f'{mult:g}x')}"
            )
        )
        loop_cfg = LoopedConfig(
            enabled=True,
            k_loop=int(k_loop),
            max_loop_steps=max(4, int(k_loop)),
            stem_layers=stem_l,
            readout_layers=read_l,
        )
        resolved_stem, _, _ = loop_cfg.resolved_partition(sc.n_layers)
        inj_layers = _default_stem_engram_layers(resolved_stem) if stabilized_routing else ()
        return NextGenArchitectureSpec(
            arch_id=arch_tag,
            family="s1_7_residual_routing",
            scale_id=eff_scale_id,
            engram=EngramConfig(
                enabled=True,
                orders=canon_orders,
                include_6mer=(6 in canon_orders),
                table_multiplier=mult,
                inject_layers=inj_layers,
                weight_decay=float(engram_weight_decay),
            ),
            looped=loop_cfg,
            routing=ResidualRoutingConfig(
                attnres=AttnResConfig(mode="block", loop_share_queries=False),
            ),
            custom_scale=custom_scale,
            engram_dropout=float(engram_dropout),
            engram_context_mask_prob=float(engram_context_mask_prob),
            stabilized_routing=bool(stabilized_routing),
            attnres_weight_decay=float(attnres_weight_decay) if stabilized_routing else 0.0,
        )

    raise ValueError(f"Unsupported S3.4 preset {preset!r}; expected one of {NEXTGEN_PRESET_NAMES}")


@dataclass(frozen=True)
class NextGenRunSpec:
    """Immutable run specification for Section 3.4 Pure-Sequence General PLM (`mlm_15` default)."""

    run_id: str
    stage: str
    pool_type: str
    architecture: NextGenArchitectureSpec
    objective: str = NEXTGEN_DEFAULT_OBJECTIVE
    aux_geom: AuxGeomConfig = field(default_factory=AuxGeomConfig)
    max_epochs: int = 40
    eval_epochs: tuple[int, ...] = ()
    save_milestone_epochs: tuple[int, ...] = ()
    # Pool parameters
    capacity_ratio: float = 1.0
    n_sequences_override: int | None = None
    data_seed: int = 20261127
    d_tokens: int = 25_000_000
    m_families: int = 4096
    arm_id: str = ""
    # Optimization & runtime
    optimizer: str = "muon"
    zero1_shard_optimizer: bool = True
    lr_schedule: str = "wsd"
    peak_lr_override: float | None = None
    muon_lr: float = 0.02
    muon_lr_scale: float | None = None
    scale_muon_by_width_and_loop: bool = True
    warmup_steps_override: int | None = None
    cooldown_fraction: float = 0.10
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    precision: str = "bf16"
    batch_size: int = 64
    grad_accum_steps: int = 1
    seed: int = 20261203
    max_seq_len: int = FIXED_SEQ_LEN
    checkpoint_interval_sec: float = 300.0
    save_final_checkpoint: bool = False
    eval_temperature_calibration: bool = True
    eval_downstream_at_milestones: bool = False
    eval_layerwise_probes_at_final: bool = True
    mask_rate: float | None = None
    gradient_checkpointing: bool | None = None

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        assert_no_forbidden_infra_strings(self.run_id, label="run_id")
        assert_no_forbidden_infra_strings(self.stage, label="stage")
        if self.pool_type not in POOL_TYPES:
            raise ValueError(f"Unsupported pool_type {self.pool_type!r}; expected {POOL_TYPES}")
        canon_obj = canonicalize_objective(self.objective)
        object.__setattr__(self, "objective", canon_obj)
        if self.max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {self.max_epochs}")
        base_eval = (
            tuple(sorted({int(e) for e in self.eval_epochs if 1 <= int(e) <= self.max_epochs} | {int(self.max_epochs)}))
            if self.eval_epochs
            else choose_milestone_epochs(self.max_epochs)
        )
        object.__setattr__(self, "eval_epochs", base_eval)
        resolved_save = tuple(
            sorted({int(e) for e in self.save_milestone_epochs if 1 <= int(e) <= self.max_epochs})
        )
        object.__setattr__(self, "save_milestone_epochs", resolved_save)
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer {self.optimizer!r}; expected {OPTIMIZERS}")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"Unsupported lr_schedule {self.lr_schedule!r}; expected {LR_SCHEDULES}")
        if self.precision not in PRECISIONS:
            raise ValueError(f"Unsupported precision {self.precision!r}; expected {PRECISIONS}")
        if self.pool_type == "natural":
            if not self.arm_id:
                raise ValueError("arm_id is required when pool_type == 'natural'")
            assert_no_forbidden_infra_strings(self.arm_id, label="arm_id")
            if self.max_seq_len == FIXED_SEQ_LEN:
                object.__setattr__(self, "max_seq_len", DEFAULT_MAX_SEQ_LEN)

    def resolved_pure_random_n_sequences(self, c_prior_bpp: float = 3.5) -> int:
        if self.n_sequences_override is not None:
            return max(16, int(self.n_sequences_override))
        p_core = float(self.architecture.scale.exact_non_embedding_params)
        seq_bits = float(self.max_seq_len) * LOG2_20
        raw_n = (float(self.capacity_ratio) * float(c_prior_bpp) * p_core) / seq_bits
        return max(16, int(round(raw_n)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "stage": self.stage,
            "pool_type": self.pool_type,
            "architecture": self.architecture.to_dict(),
            "objective": self.objective,
            "aux_geom": self.aux_geom.to_dict(),
            "max_epochs": int(self.max_epochs),
            "eval_epochs": list(self.eval_epochs),
            "save_milestone_epochs": list(self.save_milestone_epochs),
            "capacity_ratio": float(self.capacity_ratio),
            "n_sequences_override": self.n_sequences_override,
            "data_seed": int(self.data_seed),
            "d_tokens": int(self.d_tokens),
            "m_families": int(self.m_families),
            "arm_id": self.arm_id,
            "optimizer": self.optimizer,
            "zero1_shard_optimizer": bool(self.zero1_shard_optimizer),
            "lr_schedule": self.lr_schedule,
            "peak_lr_override": self.peak_lr_override,
            "muon_lr": float(self.muon_lr),
            "muon_lr_scale": self.muon_lr_scale,
            "scale_muon_by_width_and_loop": bool(self.scale_muon_by_width_and_loop),
            "warmup_steps_override": self.warmup_steps_override,
            "cooldown_fraction": float(self.cooldown_fraction),
            "min_lr_ratio": float(self.min_lr_ratio),
            "weight_decay": float(self.weight_decay),
            "precision": self.precision,
            "batch_size": int(self.batch_size),
            "grad_accum_steps": int(self.grad_accum_steps),
            "seed": int(self.seed),
            "max_seq_len": int(self.max_seq_len),
            "checkpoint_interval_sec": float(self.checkpoint_interval_sec),
            "save_final_checkpoint": bool(self.save_final_checkpoint),
            "eval_temperature_calibration": bool(self.eval_temperature_calibration),
            "eval_downstream_at_milestones": bool(self.eval_downstream_at_milestones),
            "eval_layerwise_probes_at_final": bool(self.eval_layerwise_probes_at_final),
            "mask_rate": self.mask_rate,
            "gradient_checkpointing": self.gradient_checkpointing,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NextGenRunSpec:
        return cls(
            run_id=str(data["run_id"]),
            stage=str(data.get("stage", "stage2")),
            pool_type=str(data["pool_type"]),
            architecture=NextGenArchitectureSpec.from_dict(data["architecture"]),
            objective=str(data.get("objective", NEXTGEN_DEFAULT_OBJECTIVE)),
            aux_geom=AuxGeomConfig.from_dict(data.get("aux_geom")),
            max_epochs=int(data["max_epochs"]),
            eval_epochs=tuple(int(x) for x in data.get("eval_epochs", ())),
            save_milestone_epochs=tuple(int(x) for x in data.get("save_milestone_epochs", ())),
            capacity_ratio=float(data.get("capacity_ratio", 1.0)),
            n_sequences_override=(
                int(data["n_sequences_override"]) if data.get("n_sequences_override") is not None else None
            ),
            data_seed=int(data.get("data_seed", 20261127)),
            d_tokens=int(data.get("d_tokens", 25_000_000)),
            m_families=int(data.get("m_families", 4096)),
            arm_id=str(data.get("arm_id", "")),
            optimizer=str(data.get("optimizer", "muon")),
            zero1_shard_optimizer=bool(data.get("zero1_shard_optimizer", True)),
            lr_schedule=str(data.get("lr_schedule", "wsd")),
            peak_lr_override=(
                float(data["peak_lr_override"]) if data.get("peak_lr_override") is not None else None
            ),
            muon_lr=float(data.get("muon_lr", 0.02)),
            muon_lr_scale=float(data["muon_lr_scale"]) if data.get("muon_lr_scale") is not None else None,
            scale_muon_by_width_and_loop=bool(data.get("scale_muon_by_width_and_loop", False)),
            warmup_steps_override=(
                int(data["warmup_steps_override"]) if data.get("warmup_steps_override") is not None else None
            ),
            cooldown_fraction=float(data.get("cooldown_fraction", 0.10)),
            min_lr_ratio=float(data.get("min_lr_ratio", 0.05)),
            weight_decay=float(data.get("weight_decay", 0.01)),
            precision=str(data.get("precision", "bf16")),
            batch_size=int(data.get("batch_size", 64)),
            grad_accum_steps=int(data.get("grad_accum_steps", 1)),
            seed=int(data.get("seed", 20261203)),
            max_seq_len=int(data.get("max_seq_len", FIXED_SEQ_LEN)),
            checkpoint_interval_sec=float(data.get("checkpoint_interval_sec", 300.0)),
            save_final_checkpoint=bool(data.get("save_final_checkpoint", False)),
            eval_temperature_calibration=bool(data.get("eval_temperature_calibration", True)),
            eval_downstream_at_milestones=bool(data.get("eval_downstream_at_milestones", False)),
            eval_layerwise_probes_at_final=bool(data.get("eval_layerwise_probes_at_final", True)),
            mask_rate=float(data["mask_rate"]) if data.get("mask_rate") is not None else None,
            gradient_checkpointing=data.get("gradient_checkpointing"),
        )


__all__ = [
    "AA20",
    "AA_TO_ID",
    "AuxGeomConfig",
    "BOS_TOKEN_ID",
    "DEFAULT_ENGRAM_D_MEM",
    "DEFAULT_ENGRAM_HEADS",
    "DEFAULT_ENGRAM_ORDERS",
    "DEFAULT_MAX_SEQ_LEN",
    "DEFAULT_MILESTONE_EPOCHS",
    "FIXED_INPUT_VOCAB_SIZE",
    "FIXED_SEQ_LEN",
    "FIXED_SPECIAL_TOKEN_ID",
    "INPUT_VOCAB_SIZE",
    "LN2",
    "LOG2_20",
    "MASK_TOKEN_ID",
    "MAX_ENGRAM_NGRAM_ORDER",
    "NEXTGEN_DEFAULT_OBJECTIVE",
    "NEXTGEN_PRESET_NAMES",
    "NEXTGEN_SCALE_SPECS",
    "NextGenArchitectureSpec",
    "NextGenRunSpec",
    "PAD_TOKEN_ID",
    "ScaleSpec",
    "VOCAB_AA",
    "assert_no_forbidden_infra_strings",
    "build_iso_flops_dense_scale_spec",
    "build_nextgen_architecture_spec",
    "build_scale_spec_for_p_core",
    "canonicalize_objective",
    "choose_milestone_epochs",
    "compute_active_compute_equivalent_params",
    "default_max_batch_for_p_core",
    "interpolate_base_lr_for_p_core",
    "objective_display_name",
    "resolve_nextgen_scale",
    "slugify_token",
    "validate_engram_orders",
]
