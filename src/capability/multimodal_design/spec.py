"""Specifications, parameter matchers, and run contracts for S1.1-1.4 & S2.2 multimodal design.

Aligned strictly to ``docs/foundational-plm-theory.md``:
  - Supply-side calibration curves (``1.1`` paradigms & cross-mask calibration; ``1.2`` optimizer & details)
  - Strict iso-``P_total`` (``<1%`` tolerance) vocabulary & multimodal fusion (``1.3``)
  - Multimodal conditioning dropout, input x output star orthogonal matrix, and read-write
    decoupled continuous-read / dual-write architecture (``1.4``)
  - Real-protein ``3D / MSA / Env`` pan-modal star matrix & read-write decoupled validation (``2.2``)
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..supply_demand.spec import (
    AA20,
    AA_TO_ID,
    ALL_OBJECTIVES,
    BOS_TOKEN_ID,
    DEFAULT_MAX_SEQ_LEN,
    LN2,
    LOG2_20,
    LR_SCHEDULES,
    MASK_TOKEN_ID,
    OPTIMIZERS,
    PAD_TOKEN_ID,
    PRECISIONS,
    SCALE_ORDER,
    SCALE_SPECS,
    VOCAB_AA,
    ScaleSpec,
    assert_no_forbidden_infra_strings,
    canonicalize_objective,
    choose_milestone_epochs,
    default_mask_rate_for_objective,
    is_fixed_mask_objective,
    objective_display_name,
    should_enable_gradient_checkpointing,
    slugify_token,
    vram_safe_micro_batch_cap,
)

SYNTHETIC_SEQ_LEN: int = 256
VOCAB_Z_TRACK: int = 20
LOG2_10: float = math.log2(10.0)
LOG2_400: float = math.log2(400.0)

# Cross-mask-rate OOD calibration rates required by 1.1
CROSS_MASK_EVAL_RATES: tuple[float, ...] = (0.15, 0.30, 0.50, 0.70, 0.85)

# Canonical campaign suite identifiers
S1_SUITES: tuple[str, ...] = (
    "s1_1_paradigms",
    "s1_2_optimizer",
    "s1_3_vocab_fusion",
    "s1_4_cond_dropout",
    "s1_4_star_matrix",
    "s1_4_decoupled",
)

POOL_KINDS: tuple[str, ...] = (
    "synthetic_gt_100m",
    "pure_random_single",
    "pure_random_dual_indep",
    "pure_random_dual_coupled",
    "pure_random_multitrack",
)

# 1.3 Iso-P_total Vocabulary & Multimodal Fusion arms
VOCAB_FUSION_ARMS: tuple[str, ...] = (
    "v20_baseline",
    "v10_reduced",
    "v400_dipeptide",
    "v8000_tripeptide",
    "bpe4096",
    "dual_cartesian_400",
    "dual_sum_esm3",
    "dual_concat_2l",
    "recommended_iso_ptotal",
    "recommended_iso_pcore",
)

# Murphy-10 reduced amino-acid alphabet (10 physicochemical classes partitioning AA20)
MURPHY10_GROUPS: tuple[str, ...] = (
    "LVIM",
    "C",
    "A",
    "G",
    "ST",
    "P",
    "FYW",
    "EDNQ",
    "KR",
    "H",
)
AA_ID_TO_MURPHY10: tuple[int, ...] = tuple(
    next(g_idx for g_idx, grp in enumerate(MURPHY10_GROUPS) if aa in grp)
    for aa in AA20
)

# 1.4(ii) Synthetic Input x Output Star Orthogonal Matrix axes
STAR_INPUT_AXES: tuple[str, ...] = ("none", "z1", "z2", "z1_z2", "x_cont")
STAR_OUTPUT_AXES: tuple[str, ...] = ("s", "s_z1", "s_z1_z2")

# 1.4(iii) Read-Write Decoupled Multimodal Architecture modes
DECOUPLED_ARCH_ARMS: tuple[str, ...] = (
    "unified_discrete_codebook",
    "read_cont_write_disc",
    "read_disc_write_both",
    "read_write_decoupled",
)

# 2.2 Real-Protein Pan-Modal (3D / MSA / Env) Star & Decoupled axes
PANMODAL_INPUT_AXES: tuple[str, ...] = (
    "none",
    "3d_disc",
    "3d_cont",
    "msa",
    "env",
    "3d_cont_msa",
    "3d_cont_env",
    "msa_env",
    "3d_cont_msa_env",
)
PANMODAL_OUTPUT_AXES: tuple[str, ...] = (
    "s",
    "s_3d",
    "s_msa",
    "s_env",
    "s_3d_msa_env",
    "s_3d_decoupled_flow",
)

ISO_PTOTAL_TARGETS: dict[str, int] = {
    "8m": SCALE_SPECS["8m"].exact_total_params,
    "35m": SCALE_SPECS["35m"].exact_total_params,
}

# Auxiliary track special tokens (0..19 = canonical states, 20 = <MASK>, 21 = <PAD>, 22 = <ABSENT>)
TRACK_MASK_ID: int = 20
TRACK_PAD_ID: int = 21
TRACK_ABSENT_ID: int = 22
TRACK_INPUT_VOCAB_SIZE: int = 23

# Forbidden version tags guard per strict code hygiene (allow v10/v20/v400/v8000 vocab tokens)
_FORBIDDEN_VERSION_RE = re.compile(r"(?:^|_)v[123](?:_|$)", re.IGNORECASE)


def assert_clean_identifier(value: str, *, label: str = "identifier") -> None:
    if not value or not str(value).strip():
        raise ValueError(f"{label} must be non-empty")
    assert_no_forbidden_infra_strings(value, label=label)
    m = _FORBIDDEN_VERSION_RE.search(str(value))
    if m is not None:
        raise ValueError(f"{label} {value!r} contains forbidden version tag {m.group(0)!r}")


def transformer_core_params(
    *,
    n_layers: int,
    d_model: int,
    n_heads: int,
    d_ff: int,
) -> int:
    """Exact Pre-LN QK-Norm RoPE SwiGLU Transformer trunk parameter count (blocks + norm_f)."""
    head_dim = int(d_model) // int(n_heads)
    per_layer = (
        4 * (int(d_model) ** 2)
        + 3 * int(d_model) * int(d_ff)
        + 2 * int(d_model)
        + 2 * head_dim
    )
    return int(n_layers) * per_layer + int(d_model)


@dataclass(frozen=True)
class IsoTotalScaleResult:
    """Strict iso-P_total matched Transformer configuration (<1% total parameter error)."""

    target_scale_id: str
    arm_name: str
    target_total_params: int
    n_layers: int
    d_model: int
    n_heads: int
    d_ff: int
    base_lr: float
    max_batch_size: int
    p_core: int
    p_emb_head: int
    p_engram: int

    @property
    def p_total(self) -> int:
        return int(self.p_core) + int(self.p_emb_head) + int(self.p_engram)

    @property
    def rel_error(self) -> float:
        return abs(self.p_total - self.target_total_params) / float(self.target_total_params)

    @property
    def emb_fraction(self) -> float:
        return float(self.p_emb_head + self.p_engram) / float(max(1, self.p_total))

    def to_scale_spec(self) -> ScaleSpec:
        return ScaleSpec(
            scale_id=f"{self.target_scale_id}_{slugify_token(self.arm_name)}",
            nominal_params=self.target_total_params,
            n_layers=self.n_layers,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            base_lr=self.base_lr,
            max_batch_size=self.max_batch_size,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_scale_id": self.target_scale_id,
            "arm_name": self.arm_name,
            "target_total_params": int(self.target_total_params),
            "n_layers": int(self.n_layers),
            "d_model": int(self.d_model),
            "n_heads": int(self.n_heads),
            "d_ff": int(self.d_ff),
            "base_lr": float(self.base_lr),
            "max_batch_size": int(self.max_batch_size),
            "p_core": int(self.p_core),
            "p_emb_head": int(self.p_emb_head),
            "p_engram": int(self.p_engram),
            "p_total": int(self.p_total),
            "rel_error": float(self.rel_error),
            "emb_fraction": float(self.emb_fraction),
        }


def match_strict_iso_ptotal(
    target_scale_id: str,
    *,
    arm_name: str,
    emb_head_coeff_per_d: int,
    extra_fixed_emb_params: int = 0,
    engram_params: int = 0,
    engram_coeff_per_d: int = 0,
    rel_tol: float = 0.01,
) -> IsoTotalScaleResult:
    """Tune ``(d_model, n_layers, n_heads, d_ff)`` so ``P_total`` matches baseline within ``<1%``.

    Here ``p_emb_head(d) = emb_head_coeff_per_d * d + extra_fixed_emb_params`` and
    ``p_engram(d) = engram_params + engram_coeff_per_d * d``.
    """
    key = str(target_scale_id).strip().lower()
    if key not in ISO_PTOTAL_TARGETS:
        raise ValueError(f"Unsupported iso-P_total scale {target_scale_id!r}; expected {tuple(ISO_PTOTAL_TARGETS)}")
    target_total = int(ISO_PTOTAL_TARGETS[key])
    ref_spec = SCALE_SPECS[key]

    d_candidates = (
        [160, 192, 224, 256, 288, 320, 352, 384]
        if key == "8m"
        else [256, 320, 384, 448, 480, 512, 576, 640]
    )
    layer_candidates = range(2, 14) if key == "8m" else range(4, 20)

    best: tuple[float, IsoTotalScaleResult] | None = None
    for d_model in d_candidates:
        head_opts = [
            h
            for h in (d_model // 64, d_model // 48, d_model // 32, d_model // 40)
            if h >= 2 and d_model % h == 0 and (d_model // h) % 2 == 0
        ]
        if not head_opts:
            continue
        n_heads = head_opts[0]
        head_dim = d_model // n_heads
        p_emb = int(emb_head_coeff_per_d) * d_model + int(extra_fixed_emb_params)
        p_eng = int(engram_params) + int(engram_coeff_per_d) * d_model
        rem_core = target_total - p_emb - p_eng
        if rem_core <= int(0.12 * target_total):
            continue

        for n_layers in layer_candidates:
            fixed_layer = 4 * (d_model ** 2) + 2 * d_model + 2 * head_dim
            avail_ff = rem_core - d_model - n_layers * fixed_layer
            if avail_ff <= 0:
                continue
            ideal_dff = avail_ff / float(3 * n_layers * d_model)
            if not (1.25 * d_model <= ideal_dff <= 4.25 * d_model):
                continue
            d_ff = max(64, int(round(ideal_dff / 8.0)) * 8)
            p_core = transformer_core_params(
                n_layers=n_layers,
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
            )
            res = IsoTotalScaleResult(
                target_scale_id=key,
                arm_name=arm_name,
                target_total_params=target_total,
                n_layers=n_layers,
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                base_lr=ref_spec.base_lr,
                max_batch_size=ref_spec.max_batch_size,
                p_core=p_core,
                p_emb_head=p_emb,
                p_engram=p_eng,
            )
            ratio_pen = abs((d_ff / float(d_model)) - (8.0 / 3.0)) * 0.002
            depth_pen = abs(n_layers - ref_spec.n_layers) * 0.0003
            width_pen = abs(d_model - ref_spec.d_model) / float(ref_spec.d_model) * 0.001
            score = res.rel_error + ratio_pen + depth_pen + width_pen
            if best is None or score < best[0]:
                best = (score, res)

    if best is None or best[1].rel_error >= float(rel_tol):
        got_err = None if best is None else best[1].rel_error
        raise ValueError(
            f"Failed to match iso-P_total={target_total} within rel_tol={rel_tol} "
            f"for arm={arm_name!r} (best rel_error={got_err})"
        )
    return best[1]


@dataclass(frozen=True)
class S1MultimodalRunSpec:
    """Unified specification for 1.1, 1.2, 1.3, and 1.4 supply-side multimodal & calibration runs."""

    run_id: str
    suite: str
    pool_kind: str
    objective: str
    scale_id: str
    max_epochs: int
    eval_epochs: tuple[int, ...] = ()
    # Synthetic pool slice knobs
    d_tokens: int = 25_000_000
    m_families: int = 4096
    # Pure-random pool knobs
    capacity_multiplier: float = 1.0
    random_coupling_bits: float = 0.90
    # 1.2 / general optimization knobs
    optimizer: str = "adamw"
    muon_lr: float = 0.02
    precision: str = "bf16"
    weight_decay: float = 0.01
    lr_schedule: str = "wsd"
    cooldown_fraction: float = 0.10
    min_lr_ratio: float = 0.05
    peak_lr_override: float | None = None
    batch_size: int = 128
    grad_accum_steps: int = 1
    seed: int = 20261129
    # 1.3 vocab & fusion arm
    vocab_fusion_arm: str = "v20_baseline"
    engram_orders: tuple[int, ...] = (3, 4, 5)
    engram_heads: int = 4
    engram_d_mem: int = 128
    # 1.4 conditioning, star matrix, & read-write decoupled knobs
    cond_drop_prob: float = 0.0
    cond_modality: str = "none"         # "none", "z1", "x_cont"
    star_input: str = "none"            # in STAR_INPUT_AXES
    star_output: str = "s"              # in STAR_OUTPUT_AXES
    decoupled_arm: str = "read_write_decoupled"  # in DECOUPLED_ARCH_ARMS
    lambda_aux_z1: float = 1.0
    lambda_aux_z2: float = 1.0
    lambda_flow_x: float = 1.0
    # Checkpointing & diagnostics
    checkpoint_interval_sec: float = 300.0
    save_final_checkpoint: bool = True
    eval_cross_mask_ood: bool = True
    eval_downstream: bool = True
    eval_layerwise_probes: bool = True
    gradient_checkpointing: bool | None = None

    def __post_init__(self) -> None:
        assert_clean_identifier(self.run_id, label="run_id")
        if self.suite not in S1_SUITES:
            raise ValueError(f"Unsupported suite {self.suite!r}; expected {S1_SUITES}")
        if self.pool_kind not in POOL_KINDS:
            raise ValueError(f"Unsupported pool_kind {self.pool_kind!r}; expected {POOL_KINDS}")
        object.__setattr__(self, "objective", canonicalize_objective(self.objective))
        if self.scale_id not in SCALE_SPECS:
            raise ValueError(f"Unknown scale_id {self.scale_id!r}; expected {tuple(SCALE_SPECS)}")
        if self.max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {self.max_epochs}")
        opt = str(self.optimizer).strip().lower()
        if opt not in OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer {self.optimizer!r}; expected {OPTIMIZERS}")
        object.__setattr__(self, "optimizer", opt)
        if self.precision not in PRECISIONS:
            raise ValueError(f"Unsupported precision {self.precision!r}; expected {PRECISIONS}")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"Unsupported lr_schedule {self.lr_schedule!r}; expected {LR_SCHEDULES}")
        if self.vocab_fusion_arm not in VOCAB_FUSION_ARMS:
            raise ValueError(f"Unsupported vocab_fusion_arm {self.vocab_fusion_arm!r}")
        for k in self.engram_orders:
            if int(k) < 2 or int(k) >= 7:
                raise ValueError(
                    f"Engram k-mer order k={k} forbidden (must satisfy 2 <= k <= 6; k >= 7 banned to prevent K_res memorization)"
                )
        if not (0.0 <= float(self.cond_drop_prob) <= 1.0):
            raise ValueError(f"cond_drop_prob must be in [0, 1], got {self.cond_drop_prob}")
        if self.star_input not in STAR_INPUT_AXES:
            raise ValueError(f"Unsupported star_input {self.star_input!r}; expected {STAR_INPUT_AXES}")
        if self.star_output not in STAR_OUTPUT_AXES:
            raise ValueError(f"Unsupported star_output {self.star_output!r}; expected {STAR_OUTPUT_AXES}")
        if self.decoupled_arm not in DECOUPLED_ARCH_ARMS:
            raise ValueError(f"Unsupported decoupled_arm {self.decoupled_arm!r}; expected {DECOUPLED_ARCH_ARMS}")
        if self.eval_epochs:
            norm = tuple(sorted({int(e) for e in self.eval_epochs if 1 <= int(e) <= self.max_epochs}))
            if not norm or norm[-1] != self.max_epochs:
                norm = tuple(sorted({*norm, int(self.max_epochs)}))
        else:
            norm = choose_milestone_epochs(self.max_epochs)
        object.__setattr__(self, "eval_epochs", norm)

    @property
    def effective_mask_rate(self) -> float:
        return default_mask_rate_for_objective(self.objective)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "suite": self.suite,
            "pool_kind": self.pool_kind,
            "objective": self.objective,
            "scale_id": self.scale_id,
            "max_epochs": int(self.max_epochs),
            "eval_epochs": [int(e) for e in self.eval_epochs],
            "d_tokens": int(self.d_tokens),
            "m_families": int(self.m_families),
            "capacity_multiplier": float(self.capacity_multiplier),
            "random_coupling_bits": float(self.random_coupling_bits),
            "optimizer": self.optimizer,
            "muon_lr": float(self.muon_lr),
            "precision": self.precision,
            "weight_decay": float(self.weight_decay),
            "lr_schedule": self.lr_schedule,
            "cooldown_fraction": float(self.cooldown_fraction),
            "min_lr_ratio": float(self.min_lr_ratio),
            "peak_lr_override": None if self.peak_lr_override is None else float(self.peak_lr_override),
            "batch_size": int(self.batch_size),
            "grad_accum_steps": int(self.grad_accum_steps),
            "seed": int(self.seed),
            "vocab_fusion_arm": self.vocab_fusion_arm,
            "engram_orders": [int(k) for k in self.engram_orders],
            "engram_heads": int(self.engram_heads),
            "engram_d_mem": int(self.engram_d_mem),
            "cond_drop_prob": float(self.cond_drop_prob),
            "cond_modality": self.cond_modality,
            "star_input": self.star_input,
            "star_output": self.star_output,
            "decoupled_arm": self.decoupled_arm,
            "lambda_aux_z1": float(self.lambda_aux_z1),
            "lambda_aux_z2": float(self.lambda_aux_z2),
            "lambda_flow_x": float(self.lambda_flow_x),
            "checkpoint_interval_sec": float(self.checkpoint_interval_sec),
            "save_final_checkpoint": bool(self.save_final_checkpoint),
            "eval_cross_mask_ood": bool(self.eval_cross_mask_ood),
            "eval_downstream": bool(self.eval_downstream),
            "eval_layerwise_probes": bool(self.eval_layerwise_probes),
            "gradient_checkpointing": self.gradient_checkpointing,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> S1MultimodalRunSpec:
        raw_gc = data.get("gradient_checkpointing", None)
        return cls(
            run_id=str(data["run_id"]),
            suite=str(data["suite"]),
            pool_kind=str(data["pool_kind"]),
            objective=str(data["objective"]),
            scale_id=str(data["scale_id"]),
            max_epochs=int(data["max_epochs"]),
            eval_epochs=tuple(int(e) for e in data.get("eval_epochs", ())),
            d_tokens=int(data.get("d_tokens", 25_000_000)),
            m_families=int(data.get("m_families", 4096)),
            capacity_multiplier=float(data.get("capacity_multiplier", 1.0)),
            random_coupling_bits=float(data.get("random_coupling_bits", 0.90)),
            optimizer=str(data.get("optimizer", "adamw")),
            muon_lr=float(data.get("muon_lr", 0.02)),
            precision=str(data.get("precision", "bf16")),
            weight_decay=float(data.get("weight_decay", 0.01)),
            lr_schedule=str(data.get("lr_schedule", "wsd")),
            cooldown_fraction=float(data.get("cooldown_fraction", 0.10)),
            min_lr_ratio=float(data.get("min_lr_ratio", 0.05)),
            peak_lr_override=(
                None if data.get("peak_lr_override") is None else float(data["peak_lr_override"])
            ),
            batch_size=int(data.get("batch_size", 128)),
            grad_accum_steps=int(data.get("grad_accum_steps", 1)),
            seed=int(data.get("seed", 20261129)),
            vocab_fusion_arm=str(data.get("vocab_fusion_arm", "v20_baseline")),
            engram_orders=tuple(int(k) for k in data.get("engram_orders", (3, 4, 5))),
            engram_heads=int(data.get("engram_heads", 4)),
            engram_d_mem=int(data.get("engram_d_mem", 128)),
            cond_drop_prob=float(data.get("cond_drop_prob", 0.0)),
            cond_modality=str(data.get("cond_modality", "none")),
            star_input=str(data.get("star_input", "none")),
            star_output=str(data.get("star_output", "s")),
            decoupled_arm=str(data.get("decoupled_arm", "read_write_decoupled")),
            lambda_aux_z1=float(data.get("lambda_aux_z1", 1.0)),
            lambda_aux_z2=float(data.get("lambda_aux_z2", 1.0)),
            lambda_flow_x=float(data.get("lambda_flow_x", 1.0)),
            checkpoint_interval_sec=float(data.get("checkpoint_interval_sec", 300.0)),
            save_final_checkpoint=bool(data.get("save_final_checkpoint", True)),
            eval_cross_mask_ood=bool(data.get("eval_cross_mask_ood", True)),
            eval_downstream=bool(data.get("eval_downstream", True)),
            eval_layerwise_probes=bool(data.get("eval_layerwise_probes", True)),
            gradient_checkpointing=None if raw_gc is None else bool(raw_gc),
        )


@dataclass(frozen=True)
class S2PanmodalRunSpec:
    """Specification for 2.2 Real-Protein 3D / MSA / Env Star Matrix & Read-Write Decoupled runs."""

    run_id: str
    experiment_group: str  # "panmodal_star" or "panmodal_decoupled"
    objective: str
    scale_id: str
    max_epochs: int
    eval_epochs: tuple[int, ...] = ()
    panmodal_input: str = "none"
    panmodal_output: str = "s"
    cond_drop_prob: float = 0.30
    optimizer: str = "adamw"
    muon_lr: float = 0.02
    precision: str = "bf16"
    weight_decay: float = 0.01
    lr_schedule: str = "wsd"
    batch_size: int = 64
    grad_accum_steps: int = 1
    seed: int = 20261129
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    lambda_aux_3d: float = 1.0
    lambda_aux_msa: float = 0.5
    lambda_aux_env: float = 0.25
    lambda_flow_3d: float = 1.0
    checkpoint_interval_sec: float = 300.0
    save_final_checkpoint: bool = True
    eval_downstream: bool = True

    def __post_init__(self) -> None:
        assert_clean_identifier(self.run_id, label="run_id")
        if self.experiment_group not in ("panmodal_star", "panmodal_decoupled"):
            raise ValueError(f"Unsupported experiment_group {self.experiment_group!r}")
        object.__setattr__(self, "objective", canonicalize_objective(self.objective))
        if self.scale_id not in SCALE_SPECS:
            raise ValueError(f"Unknown scale_id {self.scale_id!r}")
        if self.panmodal_input not in PANMODAL_INPUT_AXES:
            raise ValueError(f"Unsupported panmodal_input {self.panmodal_input!r}; expected {PANMODAL_INPUT_AXES}")
        if self.panmodal_output not in PANMODAL_OUTPUT_AXES:
            raise ValueError(f"Unsupported panmodal_output {self.panmodal_output!r}; expected {PANMODAL_OUTPUT_AXES}")
        if not (0.0 <= float(self.cond_drop_prob) <= 1.0):
            raise ValueError(f"cond_drop_prob must be in [0, 1], got {self.cond_drop_prob}")
        if self.eval_epochs:
            norm = tuple(sorted({int(e) for e in self.eval_epochs if 1 <= int(e) <= self.max_epochs}))
            if not norm or norm[-1] != self.max_epochs:
                norm = tuple(sorted({*norm, int(self.max_epochs)}))
        else:
            norm = choose_milestone_epochs(self.max_epochs)
        object.__setattr__(self, "eval_epochs", norm)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment_group": self.experiment_group,
            "objective": self.objective,
            "scale_id": self.scale_id,
            "max_epochs": int(self.max_epochs),
            "eval_epochs": [int(e) for e in self.eval_epochs],
            "panmodal_input": self.panmodal_input,
            "panmodal_output": self.panmodal_output,
            "cond_drop_prob": float(self.cond_drop_prob),
            "optimizer": self.optimizer,
            "muon_lr": float(self.muon_lr),
            "precision": self.precision,
            "weight_decay": float(self.weight_decay),
            "lr_schedule": self.lr_schedule,
            "batch_size": int(self.batch_size),
            "grad_accum_steps": int(self.grad_accum_steps),
            "seed": int(self.seed),
            "max_seq_len": int(self.max_seq_len),
            "lambda_aux_3d": float(self.lambda_aux_3d),
            "lambda_aux_msa": float(self.lambda_aux_msa),
            "lambda_aux_env": float(self.lambda_aux_env),
            "lambda_flow_3d": float(self.lambda_flow_3d),
            "checkpoint_interval_sec": float(self.checkpoint_interval_sec),
            "save_final_checkpoint": bool(self.save_final_checkpoint),
            "eval_downstream": bool(self.eval_downstream),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> S2PanmodalRunSpec:
        return cls(
            run_id=str(data["run_id"]),
            experiment_group=str(data["experiment_group"]),
            objective=str(data["objective"]),
            scale_id=str(data["scale_id"]),
            max_epochs=int(data["max_epochs"]),
            eval_epochs=tuple(int(e) for e in data.get("eval_epochs", ())),
            panmodal_input=str(data.get("panmodal_input", "none")),
            panmodal_output=str(data.get("panmodal_output", "s")),
            cond_drop_prob=float(data.get("cond_drop_prob", 0.30)),
            optimizer=str(data.get("optimizer", "adamw")),
            muon_lr=float(data.get("muon_lr", 0.02)),
            precision=str(data.get("precision", "bf16")),
            weight_decay=float(data.get("weight_decay", 0.01)),
            lr_schedule=str(data.get("lr_schedule", "wsd")),
            batch_size=int(data.get("batch_size", 64)),
            grad_accum_steps=int(data.get("grad_accum_steps", 1)),
            seed=int(data.get("seed", 20261129)),
            max_seq_len=int(data.get("max_seq_len", DEFAULT_MAX_SEQ_LEN)),
            lambda_aux_3d=float(data.get("lambda_aux_3d", 1.0)),
            lambda_aux_msa=float(data.get("lambda_aux_msa", 0.5)),
            lambda_aux_env=float(data.get("lambda_aux_env", 0.25)),
            lambda_flow_3d=float(data.get("lambda_flow_3d", 1.0)),
            checkpoint_interval_sec=float(data.get("checkpoint_interval_sec", 300.0)),
            save_final_checkpoint=bool(data.get("save_final_checkpoint", True)),
            eval_downstream=bool(data.get("eval_downstream", True)),
        )


__all__ = [
    "AA20",
    "AA_ID_TO_MURPHY10",
    "AA_TO_ID",
    "ALL_OBJECTIVES",
    "BOS_TOKEN_ID",
    "CROSS_MASK_EVAL_RATES",
    "DECOUPLED_ARCH_ARMS",
    "DEFAULT_MAX_SEQ_LEN",
    "ISO_PTOTAL_TARGETS",
    "IsoTotalScaleResult",
    "LN2",
    "LOG2_10",
    "LOG2_20",
    "LOG2_400",
    "LR_SCHEDULES",
    "MASK_TOKEN_ID",
    "MURPHY10_GROUPS",
    "OPTIMIZERS",
    "PAD_TOKEN_ID",
    "PANMODAL_INPUT_AXES",
    "PANMODAL_OUTPUT_AXES",
    "POOL_KINDS",
    "PRECISIONS",
    "S1MultimodalRunSpec",
    "S1_SUITES",
    "S2PanmodalRunSpec",
    "SCALE_ORDER",
    "SCALE_SPECS",
    "STAR_INPUT_AXES",
    "STAR_OUTPUT_AXES",
    "SYNTHETIC_SEQ_LEN",
    "ScaleSpec",
    "TRACK_ABSENT_ID",
    "TRACK_INPUT_VOCAB_SIZE",
    "TRACK_MASK_ID",
    "TRACK_PAD_ID",
    "VOCAB_AA",
    "VOCAB_FUSION_ARMS",
    "VOCAB_Z_TRACK",
    "assert_clean_identifier",
    "assert_no_forbidden_infra_strings",
    "canonicalize_objective",
    "choose_milestone_epochs",
    "default_mask_rate_for_objective",
    "is_fixed_mask_objective",
    "match_strict_iso_ptotal",
    "objective_display_name",
    "should_enable_gradient_checkpointing",
    "slugify_token",
    "transformer_core_params",
    "vram_safe_micro_batch_cap",
]
