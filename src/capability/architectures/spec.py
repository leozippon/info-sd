"""Specifications, parameter presets, and run contracts for Supply & Natural Architectures (1.5-1.7, 2.1)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..supply_demand.spec import (
    AA20,
    AA_TO_ID,
    ALL_OBJECTIVES,
    BOS_TOKEN_ID,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MILESTONE_EPOCHS,
    EXTENDED_SCALE_ORDER,
    FIXED_MASK_OBJECTIVE_RATES,
    FORBIDDEN_INFRA_RE,
    INPUT_VOCAB_SIZE,
    LN2,
    LOG2_20,
    LR_SCHEDULES,
    MASK_TOKEN_ID,
    OPTIMIZERS,
    PAD_TOKEN_ID,
    PRECISIONS,
    SCALE_SPECS,
    VOCAB_AA,
    ScaleSpec,
    assert_no_forbidden_infra_strings,
    canonicalize_objective,
    choose_milestone_epochs,
    default_mask_rate_for_objective,
    is_fixed_mask_objective,
    objective_display_name,
    slugify_token,
)

FIXED_SEQ_LEN: int = 256
FIXED_SPECIAL_TOKEN_ID: int = 20  # Fixed-length Stage-1 convention (<BOS> for AR, <MASK> for MLM/MDM)
FIXED_INPUT_VOCAB_SIZE: int = 21

MAX_ENGRAM_NGRAM_ORDER: int = 6  # Hard ceiling: k >= 7 strictly forbidden to prevent memorizing K_res!
DEFAULT_ENGRAM_ORDERS: tuple[int, ...] = (3, 4, 5)
DEFAULT_ENGRAM_HEADS: int = 4
DEFAULT_ENGRAM_D_MEM: int = 128

POOL_TYPES: tuple[str, ...] = ("pure_random", "synthetic_gt", "natural")
ARCH_FAMILIES: tuple[str, ...] = (
    "dense",
    "s1_5_engram",
    "s1_6_looped",
    "s1_7_residual_routing",
)
ATTN_GATE_MODES: tuple[str, ...] = ("none", "headwise", "elementwise")
ATTNRES_MODES: tuple[str, ...] = ("none", "full", "block")


def default_attnres_blocks(n_layers: int) -> int:
    """Return default Kimi Block AttnRes block count (4 for n_layers <= 8, else 8)."""
    return 4 if int(n_layers) <= 8 else 8


def validate_engram_orders(orders: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Validate Engram n-gram orders, strictly forbidding any k >= 7 per theory charter."""
    parsed = tuple(int(k) for k in orders)
    if not parsed:
        raise ValueError("Engram orders must be non-empty when Engram is enabled")
    for k in parsed:
        if k >= 7:
            raise ValueError(
                f"Engram n-gram order k={k} >= 7 is strictly forbidden (prevents memorizing K_res); "
                f"maximum allowed order is {MAX_ENGRAM_NGRAM_ORDER}."
            )
        if k < 2:
            raise ValueError(f"Engram n-gram order must be >= 2, got k={k}")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"Duplicate Engram n-gram orders are not allowed: {parsed}")
    return tuple(sorted(parsed))


def default_engram_inject_layers(n_layers: int) -> tuple[int, ...]:
    """Select deterministic early + mid-network injection layer indices (0-based)."""
    if n_layers <= 2:
        return (0,)
    early = max(0, min(n_layers - 2, max(1, n_layers // 8)))
    mid = max(early + 1, n_layers // 2)
    return (int(early), int(mid))


def default_looped_partition(n_layers: int) -> tuple[int, int, int]:
    """Partition L_layers into (stem_layers, core_layers, readout_layers) summing to n_layers."""
    if n_layers < 3:
        raise ValueError(f"Looped architecture requires n_layers >= 3, got {n_layers}")
    if n_layers <= 8:
        stem = 1
    elif n_layers <= 16:
        stem = 2  # 35m (11 layers) -> 2 stem + 7 core + 2 readout = 11
    else:
        stem = 3  # 150m (21 layers) -> 3 stem + 15 core + 3 readout = 21
    readout = stem
    core = n_layers - stem - readout
    return int(stem), int(core), int(readout)


@dataclass(frozen=True)
class EngramConfig:
    """Configuration for 1.5 Sparse Lookup (Engram) conditional memory."""

    enabled: bool = False
    orders: tuple[int, ...] = DEFAULT_ENGRAM_ORDERS
    include_6mer: bool = False
    n_heads: int = DEFAULT_ENGRAM_HEADS
    d_mem: int = DEFAULT_ENGRAM_D_MEM
    table_multiplier: float = 4.0
    inject_layers: tuple[int, ...] = ()
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        raw_orders = list(self.orders)
        if self.include_6mer and 6 not in raw_orders:
            raw_orders.append(6)
        canon_orders = validate_engram_orders(raw_orders)
        object.__setattr__(self, "orders", canon_orders)
        if self.n_heads < 1:
            raise ValueError(f"Engram n_heads must be >= 1, got {self.n_heads}")
        if self.d_mem < len(canon_orders) * self.n_heads:
            raise ValueError(
                f"d_mem ({self.d_mem}) must be >= len(orders)*n_heads "
                f"({len(canon_orders) * self.n_heads})"
            )
        if self.enabled and self.table_multiplier <= 0.0:
            raise ValueError(f"table_multiplier must be > 0, got {self.table_multiplier}")
        object.__setattr__(self, "inject_layers", tuple(int(i) for i in self.inject_layers))

    def resolved_inject_layers(self, n_layers: int) -> tuple[int, ...]:
        if self.inject_layers:
            for idx in self.inject_layers:
                if not (0 <= idx < n_layers):
                    raise ValueError(f"Engram inject layer {idx} out of range [0, {n_layers})")
            return self.inject_layers
        return default_engram_inject_layers(n_layers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "orders": list(self.orders),
            "include_6mer": bool(self.include_6mer),
            "n_heads": int(self.n_heads),
            "d_mem": int(self.d_mem),
            "table_multiplier": float(self.table_multiplier),
            "inject_layers": list(self.inject_layers),
            "weight_decay": float(self.weight_decay),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> EngramConfig:
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            orders=tuple(int(x) for x in data.get("orders", DEFAULT_ENGRAM_ORDERS)),
            include_6mer=bool(data.get("include_6mer", False)),
            n_heads=int(data.get("n_heads", DEFAULT_ENGRAM_HEADS)),
            d_mem=int(data.get("d_mem", DEFAULT_ENGRAM_D_MEM)),
            table_multiplier=float(data.get("table_multiplier", 4.0)),
            inject_layers=tuple(int(x) for x in data.get("inject_layers", ())),
            weight_decay=float(data.get("weight_decay", 0.0)),
        )


@dataclass(frozen=True)
class LoopedConfig:
    """Configuration for 1.6 Depth Reuse (Looped middle core at constant P_core)."""

    enabled: bool = False
    k_loop: int = 1
    max_loop_steps: int = 4
    stem_layers: int | None = None
    readout_layers: int | None = None

    def __post_init__(self) -> None:
        if self.k_loop < 1:
            raise ValueError(f"k_loop must be >= 1, got {self.k_loop}")
        if self.max_loop_steps < self.k_loop:
            raise ValueError(
                f"max_loop_steps ({self.max_loop_steps}) must be >= k_loop ({self.k_loop})"
            )

    def resolved_partition(self, n_layers: int) -> tuple[int, int, int]:
        def_stem, _, def_readout = default_looped_partition(n_layers)
        stem = int(self.stem_layers) if self.stem_layers is not None else def_stem
        readout = int(self.readout_layers) if self.readout_layers is not None else def_readout
        core = n_layers - stem - readout
        if stem < 1 or readout < 1 or core < 1:
            raise ValueError(
                f"Invalid looped partition (stem={stem}, core={core}, readout={readout}) "
                f"for n_layers={n_layers}"
            )
        return stem, core, readout

    def effective_depth(self, n_layers: int) -> int:
        if not self.enabled:
            return int(n_layers)
        stem, core, readout = self.resolved_partition(n_layers)
        return int(stem + self.k_loop * core + readout)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "k_loop": int(self.k_loop),
            "max_loop_steps": int(self.max_loop_steps),
            "stem_layers": self.stem_layers,
            "readout_layers": self.readout_layers,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> LoopedConfig:
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            k_loop=int(data.get("k_loop", 1)),
            max_loop_steps=int(data.get("max_loop_steps", 4)),
            stem_layers=int(data["stem_layers"]) if data.get("stem_layers") is not None else None,
            readout_layers=int(data["readout_layers"]) if data.get("readout_layers") is not None else None,
        )


@dataclass(frozen=True)
class MHCConfig:
    """Configuration for 1.7 Manifold-Constrained Hyper-Connections (Birkhoff doubly-stochastic)."""

    enabled: bool = False
    n_streams: int = 4
    sinkhorn_iters: int = 5
    diag_init: float = 3.0

    def __post_init__(self) -> None:
        if self.n_streams < 2:
            raise ValueError(f"mHC n_streams must be >= 2, got {self.n_streams}")
        if self.sinkhorn_iters < 1:
            raise ValueError(f"mHC sinkhorn_iters must be >= 1, got {self.sinkhorn_iters}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "n_streams": int(self.n_streams),
            "sinkhorn_iters": int(self.sinkhorn_iters),
            "diag_init": float(self.diag_init),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> MHCConfig:
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            n_streams=int(data.get("n_streams", 4)),
            sinkhorn_iters=int(data.get("sinkhorn_iters", 5)),
            diag_init=float(data.get("diag_init", 3.0)),
        )


@dataclass(frozen=True)
class AttnResConfig:
    """Configuration for 1.7 Kimi Attention Residuals (Full AttnRes & Block AttnRes)."""

    mode: str = "none"
    n_blocks: int | None = None
    loop_share_queries: bool = False
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        canon_mode = str(self.mode).strip().lower()
        if canon_mode not in ATTNRES_MODES:
            raise ValueError(f"Unsupported attnres mode {self.mode!r}; expected {ATTNRES_MODES}")
        object.__setattr__(self, "mode", canon_mode)
        if self.n_blocks is not None:
            nb = int(self.n_blocks)
            if nb < 1:
                raise ValueError(f"AttnRes n_blocks must be >= 1, got {nb}")
            object.__setattr__(self, "n_blocks", nb)
        if float(self.norm_eps) <= 0.0:
            raise ValueError(f"AttnRes norm_eps must be > 0, got {self.norm_eps}")

    @property
    def enabled(self) -> bool:
        return self.mode != "none"

    def resolved_n_blocks(self, n_layers: int) -> int:
        if self.n_blocks is not None:
            return int(self.n_blocks)
        return default_attnres_blocks(n_layers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "n_blocks": self.n_blocks,
            "loop_share_queries": bool(self.loop_share_queries),
            "norm_eps": float(self.norm_eps),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> AttnResConfig:
        if not data:
            return cls()
        return cls(
            mode=str(data.get("mode", "none")),
            n_blocks=int(data["n_blocks"]) if data.get("n_blocks") is not None else None,
            loop_share_queries=bool(data.get("loop_share_queries", False)),
            norm_eps=float(data.get("norm_eps", 1e-6)),
        )


@dataclass(frozen=True)
class ResidualRoutingConfig:
    """Configuration for 1.7 Residual Anti-Erasure & Fine-Grained SwiGLU MoE Routing."""

    use_value_residual: bool = False
    attn_gate_mode: str = "none"
    mhc: MHCConfig = field(default_factory=MHCConfig)
    attnres: AttnResConfig = field(default_factory=AttnResConfig)
    use_moe: bool = False
    moe_n_experts: int = 8
    moe_top_k: int = 2
    moe_d_ff_expert: int | None = None
    moe_layer_indices: tuple[int, ...] = ()
    moe_bias_update_rate: float = 1e-3

    def __post_init__(self) -> None:
        gmode = str(self.attn_gate_mode).strip().lower()
        if gmode not in ATTN_GATE_MODES:
            raise ValueError(f"Unsupported attn_gate_mode {self.attn_gate_mode!r}; expected {ATTN_GATE_MODES}")
        object.__setattr__(self, "attn_gate_mode", gmode)
        if self.moe_n_experts < 2:
            raise ValueError(f"moe_n_experts must be >= 2, got {self.moe_n_experts}")
        if not (1 <= self.moe_top_k <= self.moe_n_experts):
            raise ValueError(
                f"moe_top_k ({self.moe_top_k}) must be in [1, {self.moe_n_experts}]"
            )
        object.__setattr__(self, "moe_layer_indices", tuple(int(i) for i in self.moe_layer_indices))

    def resolved_moe_layers(self, n_layers: int) -> tuple[int, ...]:
        if not self.use_moe:
            return ()
        if self.moe_layer_indices:
            for idx in self.moe_layer_indices:
                if not (0 <= idx < n_layers):
                    raise ValueError(f"MoE layer index {idx} out of range [0, {n_layers})")
            return tuple(sorted(set(self.moe_layer_indices)))
        return tuple(range(n_layers))

    def resolved_d_ff_expert(self, dense_d_ff: int) -> int:
        if self.moe_d_ff_expert is not None:
            return int(self.moe_d_ff_expert)
        if dense_d_ff % self.moe_top_k != 0:
            raise ValueError(
                f"dense_d_ff ({dense_d_ff}) must be divisible by moe_top_k ({self.moe_top_k}) "
                f"for exact iso-active FLOPs unless moe_d_ff_expert is set explicitly."
            )
        return int(dense_d_ff // self.moe_top_k)

    def to_dict(self) -> dict[str, Any]:
        return {
            "use_value_residual": bool(self.use_value_residual),
            "attn_gate_mode": self.attn_gate_mode,
            "mhc": self.mhc.to_dict(),
            "attnres": self.attnres.to_dict(),
            "use_moe": bool(self.use_moe),
            "moe_n_experts": int(self.moe_n_experts),
            "moe_top_k": int(self.moe_top_k),
            "moe_d_ff_expert": self.moe_d_ff_expert,
            "moe_layer_indices": list(self.moe_layer_indices),
            "moe_bias_update_rate": float(self.moe_bias_update_rate),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ResidualRoutingConfig:
        if not data:
            return cls()
        return cls(
            use_value_residual=bool(data.get("use_value_residual", False)),
            attn_gate_mode=str(data.get("attn_gate_mode", "none")),
            mhc=MHCConfig.from_dict(data.get("mhc")),
            attnres=AttnResConfig.from_dict(data.get("attnres")),
            use_moe=bool(data.get("use_moe", False)),
            moe_n_experts=int(data.get("moe_n_experts", 8)),
            moe_top_k=int(data.get("moe_top_k", 2)),
            moe_d_ff_expert=(
                int(data["moe_d_ff_expert"]) if data.get("moe_d_ff_expert") is not None else None
            ),
            moe_layer_indices=tuple(int(x) for x in data.get("moe_layer_indices", ())),
            moe_bias_update_rate=float(data.get("moe_bias_update_rate", 1e-3)),
        )


@dataclass(frozen=True)
class ArchitectureSpec:
    """Complete modular architecture specification across Dense, 1.5 Engram, 1.6 Looped, and 1.7 Routing."""

    arch_id: str
    family: str
    scale_id: str
    engram: EngramConfig = field(default_factory=EngramConfig)
    looped: LoopedConfig = field(default_factory=LoopedConfig)
    routing: ResidualRoutingConfig = field(default_factory=ResidualRoutingConfig)

    def __post_init__(self) -> None:
        if not self.arch_id:
            raise ValueError("arch_id must be non-empty")
        assert_no_forbidden_infra_strings(self.arch_id, label="arch_id")
        if self.family not in ARCH_FAMILIES:
            raise ValueError(f"Unsupported architecture family {self.family!r}; expected {ARCH_FAMILIES}")
        if self.scale_id not in SCALE_SPECS:
            raise ValueError(f"Unsupported scale_id {self.scale_id!r}; expected {tuple(SCALE_SPECS)}")

    @property
    def scale(self) -> ScaleSpec:
        return SCALE_SPECS[self.scale_id]

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_id": self.arch_id,
            "family": self.family,
            "scale_id": self.scale_id,
            "engram": self.engram.to_dict(),
            "looped": self.looped.to_dict(),
            "routing": self.routing.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArchitectureSpec:
        return cls(
            arch_id=str(data["arch_id"]),
            family=str(data["family"]),
            scale_id=str(data["scale_id"]),
            engram=EngramConfig.from_dict(data.get("engram")),
            looped=LoopedConfig.from_dict(data.get("looped")),
            routing=ResidualRoutingConfig.from_dict(data.get("routing")),
        )


ARCHITECTURE_PRESET_NAMES: tuple[str, ...] = (
    "dense",
    "engram_1x",
    "engram_4x",
    "engram_8x",
    "engram_4x_6mer",
    "looped_k1",
    "looped_k2",
    "looped_k4",
    "mhc",
    "value_residual",
    "gated_attn_headwise",
    "gated_attn_elementwise",
    "moe_2x",
    "moe_4x",
    "moe_iso_total_150m",
    "moe_2x_engram_2x",
    "attnres_full",
    "attnres_block",
    "attnres_block_looped_k2_shared",
    "attnres_block_looped_k2_indep",
    "attnres_block_engram_4x",
    "attnres_block_mhc",
    "attnres_block_engram_4x_looped_k2",
    "attnres_full_engram_4x_looped_k2",
)


def _moe_middle_layers_for_multiplier(n_layers: int, n_moe_layers: int) -> tuple[int, ...]:
    """Select centered middle layers for MoE when stem/readout layers remain dense."""
    n_moe = max(1, min(int(n_layers), int(n_moe_layers)))
    start = (int(n_layers) - n_moe) // 2
    return tuple(range(start, start + n_moe))


def build_architecture_spec(
    preset: str,
    scale_id: str = "35m",
    *,
    include_6mer: bool = False,
) -> ArchitectureSpec:
    """Build a canonical ArchitectureSpec from a named preset and dense core scale_id."""
    key = str(preset).strip().lower()
    if scale_id not in SCALE_SPECS:
        raise ValueError(f"Unknown scale_id {scale_id!r}; expected {tuple(SCALE_SPECS)}")
    n_layers = SCALE_SPECS[scale_id].n_layers

    if key == "dense":
        return ArchitectureSpec(arch_id="dense", family="dense", scale_id=scale_id)

    if key in ("engram_1x", "engram_4x", "engram_8x", "engram_4x_6mer"):
        mult_map = {
            "engram_1x": 1.0,
            "engram_4x": 4.0,
            "engram_8x": 8.0,
            "engram_4x_6mer": 4.0,
        }
        use_6 = bool(include_6mer or key == "engram_4x_6mer")
        return ArchitectureSpec(
            arch_id=key if not (include_6mer and key != "engram_4x_6mer") else f"{key}_6mer",
            family="s1_5_engram",
            scale_id=scale_id,
            engram=EngramConfig(
                enabled=True,
                orders=(3, 4, 5, 6) if use_6 else (3, 4, 5),
                include_6mer=use_6,
                table_multiplier=mult_map[key],
            ),
        )

    if key in ("looped_k1", "looped_k2", "looped_k4"):
        k_val = int(key.split("_k")[1])
        return ArchitectureSpec(
            arch_id=key,
            family="s1_6_looped",
            scale_id=scale_id,
            looped=LoopedConfig(enabled=True, k_loop=k_val, max_loop_steps=4),
        )

    if key == "mhc":
        return ArchitectureSpec(
            arch_id="mhc",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            routing=ResidualRoutingConfig(mhc=MHCConfig(enabled=True, n_streams=4, sinkhorn_iters=5)),
        )

    if key == "value_residual":
        return ArchitectureSpec(
            arch_id="value_residual",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            routing=ResidualRoutingConfig(use_value_residual=True),
        )

    if key == "gated_attn_headwise":
        return ArchitectureSpec(
            arch_id="gated_attn_headwise",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            routing=ResidualRoutingConfig(attn_gate_mode="headwise"),
        )

    if key == "gated_attn_elementwise":
        return ArchitectureSpec(
            arch_id="gated_attn_elementwise",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            routing=ResidualRoutingConfig(attn_gate_mode="elementwise"),
        )

    if key == "moe_2x":
        # E=8, top_k=2 across all layers -> exact 1x active FLOPs + ~2.0x inactive expert capacity
        return ArchitectureSpec(
            arch_id="moe_2x",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            routing=ResidualRoutingConfig(
                use_moe=True,
                moe_n_experts=8,
                moe_top_k=2,
            ),
        )

    if key == "moe_4x":
        # E=16, top_k=2 across ~82% middle layers (9/11 for 35m, 5/6 for 8m, 17/21 for 150m)
        # -> exact 1x active FLOPs + ~4x inactive expert capacity (matching engram_4x total params!)
        n_moe = max(1, int(round((4.0 / 4.71) * float(n_layers))))
        return ArchitectureSpec(
            arch_id="moe_4x",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            routing=ResidualRoutingConfig(
                use_moe=True,
                moe_n_experts=16,
                moe_top_k=2,
                moe_layer_indices=_moe_middle_layers_for_multiplier(n_layers, n_moe),
            ),
        )

    if key == "moe_iso_total_150m":
        # 35m active backbone with E=16, top_k=2 on 8 middle layers -> ~156M total / 35.4M active
        n_moe = min(n_layers, 8) if scale_id == "35m" else max(1, int(round(0.73 * n_layers)))
        return ArchitectureSpec(
            arch_id="moe_iso_total_150m",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            routing=ResidualRoutingConfig(
                use_moe=True,
                moe_n_experts=16,
                moe_top_k=2,
                moe_layer_indices=_moe_middle_layers_for_multiplier(n_layers, n_moe),
            ),
        )

    if key == "moe_2x_engram_2x":
        # Iso-active FLOPs (35M active) & Iso-P_total (~5x P_core = 1x active + 2x MoE + 2x Engram)
        return ArchitectureSpec(
            arch_id="moe_2x_engram_2x",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            engram=EngramConfig(
                enabled=True,
                orders=(3, 4, 5, 6) if include_6mer else (3, 4, 5),
                include_6mer=bool(include_6mer),
                table_multiplier=2.0,
            ),
            routing=ResidualRoutingConfig(
                use_moe=True,
                moe_n_experts=8,
                moe_top_k=2,
            ),
        )

    if key == "attnres_full":
        return ArchitectureSpec(
            arch_id="attnres_full",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            routing=ResidualRoutingConfig(attnres=AttnResConfig(mode="full")),
        )

    if key == "attnres_block":
        return ArchitectureSpec(
            arch_id="attnres_block",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            routing=ResidualRoutingConfig(attnres=AttnResConfig(mode="block")),
        )

    if key == "attnres_block_looped_k2_shared":
        return ArchitectureSpec(
            arch_id="attnres_block_looped_k2_shared",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            looped=LoopedConfig(enabled=True, k_loop=2, max_loop_steps=4),
            routing=ResidualRoutingConfig(
                attnres=AttnResConfig(mode="block", loop_share_queries=True)
            ),
        )

    if key == "attnres_block_looped_k2_indep":
        return ArchitectureSpec(
            arch_id="attnres_block_looped_k2_indep",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            looped=LoopedConfig(enabled=True, k_loop=2, max_loop_steps=4),
            routing=ResidualRoutingConfig(
                attnres=AttnResConfig(mode="block", loop_share_queries=False)
            ),
        )

    if key == "attnres_block_engram_4x":
        return ArchitectureSpec(
            arch_id="attnres_block_engram_4x",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            engram=EngramConfig(
                enabled=True,
                orders=(3, 4, 5, 6) if include_6mer else (3, 4, 5),
                include_6mer=bool(include_6mer),
                table_multiplier=4.0,
            ),
            routing=ResidualRoutingConfig(attnres=AttnResConfig(mode="block")),
        )

    if key == "attnres_block_mhc":
        return ArchitectureSpec(
            arch_id="attnres_block_mhc",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            routing=ResidualRoutingConfig(
                mhc=MHCConfig(enabled=True, n_streams=4, sinkhorn_iters=5),
                attnres=AttnResConfig(mode="block"),
            ),
        )

    if key == "attnres_block_engram_4x_looped_k2":
        return ArchitectureSpec(
            arch_id="attnres_block_engram_4x_looped_k2",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            engram=EngramConfig(
                enabled=True,
                orders=(3, 4, 5, 6) if include_6mer else (3, 4, 5),
                include_6mer=bool(include_6mer),
                table_multiplier=4.0,
            ),
            looped=LoopedConfig(enabled=True, k_loop=2, max_loop_steps=4),
            routing=ResidualRoutingConfig(
                attnres=AttnResConfig(mode="block", loop_share_queries=False)
            ),
        )

    if key == "attnres_full_engram_4x_looped_k2":
        return ArchitectureSpec(
            arch_id="attnres_full_engram_4x_looped_k2",
            family="s1_7_residual_routing",
            scale_id=scale_id,
            engram=EngramConfig(
                enabled=True,
                orders=(3, 4, 5, 6) if include_6mer else (3, 4, 5),
                include_6mer=bool(include_6mer),
                table_multiplier=4.0,
            ),
            looped=LoopedConfig(enabled=True, k_loop=2, max_loop_steps=4),
            routing=ResidualRoutingConfig(
                attnres=AttnResConfig(mode="full", loop_share_queries=False)
            ),
        )

    raise ValueError(
        f"Unknown architecture preset {preset!r}; expected one of {ARCHITECTURE_PRESET_NAMES}"
    )


@dataclass(frozen=True)
class ArchitectureRunSpec:
    """Unified immutable run contract across pure_random, synthetic_gt, and natural pools."""

    run_id: str
    pool_type: str
    architecture: ArchitectureSpec
    objective: str
    max_epochs: int
    eval_epochs: tuple[int, ...] = ()
    save_milestone_epochs: tuple[int, ...] = ()
    probe_milestone_epochs: tuple[int, ...] = ()
    # Pool-specific configuration
    capacity_ratio: float = 1.0
    n_sequences_override: int | None = None
    data_seed: int = 20261127
    d_tokens: int = 25_000_000
    m_families: int = 4096
    arm_id: str = ""
    # Optimization & runtime configuration
    optimizer: str = "muon"
    lr_schedule: str = "wsd"
    peak_lr_override: float | None = None
    muon_lr: float = 0.02
    muon_lr_scale: float | None = None
    warmup_steps_override: int | None = None
    cooldown_fraction: float = 0.10
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    precision: str = "bf16"
    batch_size: int = 128
    grad_accum_steps: int = 1
    seed: int = 20261129
    max_seq_len: int = FIXED_SEQ_LEN
    checkpoint_interval_sec: float = 300.0
    save_final_checkpoint: bool = True
    eval_temperature_calibration: bool = True
    eval_downstream_at_milestones: bool = True
    eval_layerwise_probes_at_final: bool = True
    eval_layerwise_probes_at_milestones: bool = False
    mask_rate: float | None = None
    gradient_checkpointing: bool | None = None

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        assert_no_forbidden_infra_strings(self.run_id, label="run_id")
        if self.pool_type not in POOL_TYPES:
            raise ValueError(f"Unsupported pool_type {self.pool_type!r}; expected {POOL_TYPES}")
        canon_obj = canonicalize_objective(self.objective)
        object.__setattr__(self, "objective", canon_obj)
        if self.max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {self.max_epochs}")
        resolved_probe_ms = tuple(
            sorted({int(e) for e in self.probe_milestone_epochs if 1 <= int(e) <= self.max_epochs})
        )
        object.__setattr__(self, "probe_milestone_epochs", resolved_probe_ms)
        base_eval = (
            tuple(sorted({int(e) for e in self.eval_epochs if 1 <= int(e) <= self.max_epochs} | {int(self.max_epochs)}))
            if self.eval_epochs
            else choose_milestone_epochs(self.max_epochs)
        )
        resolved_eval = (
            tuple(sorted(set(base_eval) | set(resolved_probe_ms)))
            if resolved_probe_ms
            else base_eval
        )
        object.__setattr__(self, "eval_epochs", resolved_eval)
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
        """Compute pure-random sequence count N from capacity_ratio and dense core parameter budget."""
        if self.n_sequences_override is not None:
            return max(1, int(self.n_sequences_override))
        p_core = float(self.architecture.scale.exact_non_embedding_params)
        seq_bits = float(self.max_seq_len) * LOG2_20
        raw_n = (float(self.capacity_ratio) * c_prior_bpp * p_core) / seq_bits
        return max(16, int(round(raw_n)))

    @property
    def canonical_campaign_subdir(self) -> str:
        if self.pool_type == "natural":
            return "s2_1_natural_seq"
        if self.run_id.startswith("s1_7_"):
            return "s1_7_residual_routing"
        if self.architecture.family == "s1_5_engram":
            return "s1_5_engram"
        if self.architecture.family == "s1_6_looped":
            return "s1_6_looped"
        if self.architecture.family == "s1_7_residual_routing":
            return "s1_7_residual_routing"
        return "s1_5_engram"

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "pool_type": self.pool_type,
            "architecture": self.architecture.to_dict(),
            "objective": self.objective,
            "max_epochs": int(self.max_epochs),
            "eval_epochs": list(self.eval_epochs),
            "save_milestone_epochs": list(self.save_milestone_epochs),
            "probe_milestone_epochs": list(self.probe_milestone_epochs),
            "capacity_ratio": float(self.capacity_ratio),
            "n_sequences_override": self.n_sequences_override,
            "data_seed": int(self.data_seed),
            "d_tokens": int(self.d_tokens),
            "m_families": int(self.m_families),
            "arm_id": self.arm_id,
            "optimizer": self.optimizer,
            "lr_schedule": self.lr_schedule,
            "peak_lr_override": self.peak_lr_override,
            "muon_lr": float(self.muon_lr),
            "muon_lr_scale": self.muon_lr_scale,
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
            "eval_layerwise_probes_at_milestones": bool(self.eval_layerwise_probes_at_milestones),
            "mask_rate": self.mask_rate,
            "gradient_checkpointing": self.gradient_checkpointing,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArchitectureRunSpec:
        return cls(
            run_id=str(data["run_id"]),
            pool_type=str(data["pool_type"]),
            architecture=ArchitectureSpec.from_dict(data["architecture"]),
            objective=str(data["objective"]),
            max_epochs=int(data["max_epochs"]),
            eval_epochs=tuple(int(x) for x in data.get("eval_epochs", ())),
            save_milestone_epochs=tuple(int(x) for x in data.get("save_milestone_epochs", ())),
            probe_milestone_epochs=tuple(int(x) for x in data.get("probe_milestone_epochs", ())),
            capacity_ratio=float(data.get("capacity_ratio", 1.0)),
            n_sequences_override=(
                int(data["n_sequences_override"])
                if data.get("n_sequences_override") is not None
                else None
            ),
            data_seed=int(data.get("data_seed", 20261127)),
            d_tokens=int(data.get("d_tokens", 25_000_000)),
            m_families=int(data.get("m_families", 4096)),
            arm_id=str(data.get("arm_id", "")),
            optimizer=str(data.get("optimizer", "muon")),
            lr_schedule=str(data.get("lr_schedule", "wsd")),
            peak_lr_override=(
                float(data["peak_lr_override"]) if data.get("peak_lr_override") is not None else None
            ),
            muon_lr=float(data.get("muon_lr", 0.02)),
            muon_lr_scale=(
                float(data["muon_lr_scale"]) if data.get("muon_lr_scale") is not None else None
            ),
            warmup_steps_override=(
                int(data["warmup_steps_override"])
                if data.get("warmup_steps_override") is not None
                else None
            ),
            cooldown_fraction=float(data.get("cooldown_fraction", 0.10)),
            min_lr_ratio=float(data.get("min_lr_ratio", 0.05)),
            weight_decay=float(data.get("weight_decay", 0.01)),
            precision=str(data.get("precision", "bf16")),
            batch_size=int(data.get("batch_size", 128)),
            grad_accum_steps=int(data.get("grad_accum_steps", 1)),
            seed=int(data.get("seed", 20261129)),
            max_seq_len=int(data.get("max_seq_len", FIXED_SEQ_LEN)),
            checkpoint_interval_sec=float(data.get("checkpoint_interval_sec", 300.0)),
            save_final_checkpoint=bool(data.get("save_final_checkpoint", True)),
            eval_temperature_calibration=bool(data.get("eval_temperature_calibration", True)),
            eval_downstream_at_milestones=bool(data.get("eval_downstream_at_milestones", True)),
            eval_layerwise_probes_at_final=bool(data.get("eval_layerwise_probes_at_final", True)),
            eval_layerwise_probes_at_milestones=bool(
                data.get("eval_layerwise_probes_at_milestones", False)
            ),
            mask_rate=float(data["mask_rate"]) if data.get("mask_rate") is not None else None,
            gradient_checkpointing=data.get("gradient_checkpointing"),
        )


__all__ = [
    "AA20",
    "AA_TO_ID",
    "ALL_OBJECTIVES",
    "ARCH_FAMILIES",
    "ARCHITECTURE_PRESET_NAMES",
    "ATTNRES_MODES",
    "ATTN_GATE_MODES",
    "ArchitectureRunSpec",
    "ArchitectureSpec",
    "AttnResConfig",
    "BOS_TOKEN_ID",
    "DEFAULT_ENGRAM_D_MEM",
    "DEFAULT_ENGRAM_HEADS",
    "DEFAULT_ENGRAM_ORDERS",
    "DEFAULT_MAX_SEQ_LEN",
    "DEFAULT_MILESTONE_EPOCHS",
    "EXTENDED_SCALE_ORDER",
    "EngramConfig",
    "FIXED_INPUT_VOCAB_SIZE",
    "FIXED_MASK_OBJECTIVE_RATES",
    "FIXED_SEQ_LEN",
    "FIXED_SPECIAL_TOKEN_ID",
    "FORBIDDEN_INFRA_RE",
    "INPUT_VOCAB_SIZE",
    "LN2",
    "LOG2_20",
    "LR_SCHEDULES",
    "LoopedConfig",
    "MASK_TOKEN_ID",
    "MAX_ENGRAM_NGRAM_ORDER",
    "MHCConfig",
    "OPTIMIZERS",
    "PAD_TOKEN_ID",
    "POOL_TYPES",
    "PRECISIONS",
    "ResidualRoutingConfig",
    "SCALE_SPECS",
    "ScaleSpec",
    "VOCAB_AA",
    "assert_no_forbidden_infra_strings",
    "build_architecture_spec",
    "canonicalize_objective",
    "choose_milestone_epochs",
    "default_attnres_blocks",
    "default_engram_inject_layers",
    "default_looped_partition",
    "default_mask_rate_for_objective",
    "is_fixed_mask_objective",
    "objective_display_name",
    "slugify_token",
    "validate_engram_orders",
]
