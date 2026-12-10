"""Prospective Full-Corpus Sizing Freeze & Iso-Architecture `0.5 P* / 1.0 P* / 2.0 P*` Controls.

Implements:
  1. Prospective Pre-Launch Freeze Generator (`freeze_flagship_sizing_predictions`):
     - Consumes the calibrated full-corpus sizing receipt (`compute_flagship_sizing.py`) containing
       measured `M_full`, nested-saturation & constant-free Prequential MDL `K_shared`, `K_family(M_full)`,
       `K_reuse`, external 3D/homolog supply `B_ext`, and finite-horizon / asymptotic `c(t)`, `c_infty`.
     - Solves prospective optimal total parameter scale:
         P*(M_full, t) = [K_shared + A * M_full^alpha - B_ext]_+ / c(t)
     - Synthesizes three strictly matched, zero-confound Champion Fusion (`8-expert Top-2 MoE + FP32 Block
       AttnRes + zero-gated SE(3) & homolog + aux_geom`) model & flagship run specifications within ±3% of
       target total parameters:
         * `0.5_P_star` (`scale_mult = 0.50`, `eta(t) ~ 0.50`): Under-Capacity Control
         * `1.0_P_star` (`scale_mult = 1.00`, `eta(t) ~ 1.00`): Prospective Optimal Flagship
         * `2.0_P_star` (`scale_mult = 2.00`, `eta(t) ~ 2.00`): Over / Marginal-Return Control across the
           first-stage `15B-25B` realized non-padding token trajectory (`20B` default).
     - Emits `frozen_flagship_sizing_predictions.json` (+ `.sha256` + `git_commit`) containing sparse
       realized-token milestone predictions (`20B, 25B, 50B, 75B, ...`).
  2. Hard Pre-Launch Git-Commit Verifier (`verify_flagship_freeze_committed`) & Flagship Manifest Emitter
     (`emit_flagship_prospective_control_manifests`):
     - Refuses to emit or launch `0.5 P* / 1.0 P* / 2.0 P*` execution manifests unless
       `frozen_flagship_sizing_predictions.json` is committed cleanly in `git HEAD` with byte-identical SHA-256.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace as dc_replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

from ..architectures.spec import slugify_token
from ..core.notation import compute_supply_demand_ledger, load_infosd_json
from ..panmodal_arena.dual_track_index import (
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    WSD_FORK_CHECKPOINT_FILENAME,
    Stage3BifurcationSpec,
)
from ..panmodal_arena.spec import (
    BIFURCATED_ENGRAM_FRACTION,
    CHAMPION_ISD_CANDIDATE_FAMILIES,
    ONLINE_DELTA_CAL_GUARDRAIL,
    ArenaModelSpec,
    canonicalize_arena_family,
    exact_arena_param_breakdown,
    interpolate_arena_base_lr,
    solve_arena_scale,
)
from ..panmodal_arena.flagship import Stage3FlagshipConfig
from ..provenance import collect_runtime_provenance
from ..supply_demand.corpus import sha256_file
from .geom_intervention import load_infosd_json_obj, write_canonical_infosd_json_with_sha256

FROZEN_FLAGSHIP_PREDICTIONS_SCHEMA: str = "infosd_frozen_flagship_sizing_predictions"
LEGACY_FROZEN_FLAGSHIP_PREDICTIONS_SCHEMA: str = "prospective_frozen_flagship_sizing_predictions"
ACCEPTED_FROZEN_FLAGSHIP_PREDICTIONS_SCHEMAS: frozenset[str] = frozenset(
    {FROZEN_FLAGSHIP_PREDICTIONS_SCHEMA, LEGACY_FROZEN_FLAGSHIP_PREDICTIONS_SCHEMA}
)

PROSPECTIVE_CONTROLS_MANIFEST_SCHEMA: str = "infosd_flagship_adjacent_controls_manifest"
STAGE3_PROSPECTIVE_CONTROLS_MANIFEST_SCHEMA: str = PROSPECTIVE_CONTROLS_MANIFEST_SCHEMA
PROSPECTIVE_CONTROLS_AUDIT_SCHEMA: str = "infosd_flagship_adjacent_controls_audit"

DEFAULT_FROZEN_PREDICTIONS_FILENAME: str = "frozen_flagship_sizing_predictions.json"

CONTROL_SPECS_ORDER: tuple[tuple[str, str, float], ...] = (
    ("0.5_P_star", "0.5 P*", 0.50),
    ("1.0_P_star", "1.0 P*", 1.00),
    ("2.0_P_star", "2.0 P*", 2.00),
)

DEFAULT_SPARSE_MILESTONE_REAL_TOKENS: tuple[int, ...] = (
    20_000_000_000,
    25_000_000_000,
    50_000_000_000,
    75_000_000_000,
    100_000_000_000,
)


class PreLaunchFreezeError(RuntimeError):
    """Raised when `frozen_flagship_sizing_predictions.json` is uncommitted, modified, or tampered."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _first_finite_float(mapping: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for k in keys:
        val = mapping.get(k)
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            return float(val)
    return None


# --------------------------------------------------------------------------- #
# 1. Extended Zero-Confound Champion Scale Solver (±3% across 250K .. 30B+)
# --------------------------------------------------------------------------- #


_EXTENDED_CHAMPION_WIDTH_GRID: tuple[tuple[int, int], ...] = (
    (64, 4),
    (96, 6),
    (128, 4),
    (160, 10),
    (192, 6),
    (224, 14),
    (256, 8),
    (288, 18),
    (320, 10),
    (384, 12),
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
    (2304, 36),
    (2560, 40),
    (2816, 44),
    (3072, 48),
    (3584, 56),
    (4096, 64),
    (4608, 72),
    (5120, 80),
)


def solve_champion_control_model_spec(
    arch_family: str,
    target_p_total: float | int,
    *,
    scale_tag: str,
    max_seq_len: int = 1024,
    lambda_contact: float = 0.05,
    lambda_burial: float = 0.03,
    p_chain_struct_drop: float = 0.40,
    p_res_struct_drop: float = 0.30,
    p_homolog_drop: float = 0.50,
    max_homologs: int = 4,
    tolerance: float = 0.03,
) -> ArenaModelSpec:
    """Solve a Champion Fusion `ArenaModelSpec` hitting `target_p_total` strictly within `±tolerance` (`±3%`).

    Preserves identical architecture modules (`8-expert Top-2 MoE + FP32 Block AttnRes + zero-gated SE(3) &
    homolog + aux_geom`), identical `aux_geom` weights, and identical conditioning dropout invariants across
    `0.5 P*`, `1.0 P*`, and `2.0 P*`.
    """
    fam = canonicalize_arena_family(arch_family)
    if fam not in CHAMPION_ISD_CANDIDATE_FAMILIES:
        raise ValueError(
            f"Flagship adjacent-scale controls require a Champion Fusion family {CHAMPION_ISD_CANDIDATE_FAMILIES}, "
            f"got {arch_family!r}"
        )
    target = int(round(float(target_p_total)))
    if target < 200_000:
        raise ValueError(f"target_p_total must be >= 200,000 for 8-expert Champion MoE, got {target:,}")

    tier_label = slugify_token(f"{scale_tag}_{max(1, int(round(target / 1_000_000.0)))}m")
    best_spec: ArenaModelSpec | None = None

    # Use canonical `solve_arena_scale` inside the standard 2M..3.4B Arena envelope first
    if 2_000_000 <= target <= 3_400_000_000:
        try:
            cand = solve_arena_scale(fam, target, max_seq_len=int(max_seq_len))
            brk_c = exact_arena_param_breakdown(cand)
            if abs(float(brk_c["P_total"] - target)) / float(target) <= float(tolerance):
                best_spec = cand
        except RuntimeError:
            best_spec = None

    if best_spec is None:
        is_engram = fam == "isd_champion_moe_engram_attnres_se3"
        best_key: tuple[float, float, int, int, int] | None = None
        min_l = 2 if target < 3_000_000 else 6
        max_l = 16 if target < 50_000_000 else (28 if target <= 3_500_000_000 else 44)
        aspect_ref = 28.0 if target < 10_000_000 else (36.0 if target <= 250_000_000 else 76.0)

        for d_model, n_heads in _EXTENDED_CHAMPION_WIDTH_GRID:
            if target < 5_000_000 and d_model > 384:
                continue
            if target > 500_000_000 and d_model < 512:
                continue
            if target > 3_500_000_000 and d_model < 1536:
                continue

            dff_step = 8 if d_model <= 128 else 16
            dff_min = max(32, int(math.floor((0.20 * d_model) / dff_step)) * dff_step)
            dff_max = max(dff_min, int(math.ceil((1.60 * d_model) / dff_step)) * dff_step)
            ideal_ff_ratio = 0.50 if target <= 3_500_000_000 else 0.75
            prefer_64_pen = 0.0 if (d_model % 64 == 0) else 0.0010
            d_mem = max(32 if d_model < 128 else 64, min(256, max(32, (d_model // 2 // 32) * 32)))
            eng_target = int(round(BIFURCATED_ENGRAM_FRACTION * float(target))) if is_engram else 0

            for n_layers in range(min_l, max_l + 1):
                aspect = float(d_model) / float(n_layers)
                aspect_pen = abs(math.log(max(1e-3, aspect) / aspect_ref))

                sp_lo = ArenaModelSpec(
                    arch_family=fam,
                    scale_tier=tier_label,
                    target_p_total=target,
                    n_layers=n_layers,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=dff_min,
                    engram_d_mem=d_mem,
                    engram_target_table_params=eng_target,
                    max_seq_len=int(max_seq_len),
                )
                p_lo = exact_arena_param_breakdown(sp_lo)["P_total"]
                if dff_max > dff_min:
                    sp_nx = dc_replace(sp_lo, d_ff=dff_min + dff_step)
                    slope = max(1, (exact_arena_param_breakdown(sp_nx)["P_total"] - p_lo) // dff_step)
                    est_dff = float(dff_min) + float(target - p_lo) / float(slope)
                    cands_dff = {
                        max(dff_min, min(dff_max, int(math.floor(est_dff / dff_step)) * dff_step)),
                        max(dff_min, min(dff_max, int(math.ceil(est_dff / dff_step)) * dff_step)),
                    }
                else:
                    cands_dff = {dff_min}

                for d_ff in sorted(cands_dff):
                    sp_c = dc_replace(sp_lo, d_ff=d_ff)
                    brk = exact_arena_param_breakdown(sp_c)
                    real_p = brk["P_total"]
                    rel_err = abs(float(real_p - target)) / float(target)
                    ff_pen = abs((float(d_ff) / float(d_model)) - ideal_ff_ratio)
                    tol_pen = 0.0 if rel_err <= (0.65 * float(tolerance)) else (25.0 * rel_err)
                    score = tol_pen + rel_err + 0.006 * aspect_pen + 0.010 * ff_pen + prefer_64_pen
                    key = (score, rel_err, -int(d_model % 64 == 0), n_layers, d_model)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_lr = round(interpolate_arena_base_lr(brk["P_active"]), 7)
                        best_spec = dc_replace(sp_c, base_lr=best_lr)

    assert best_spec is not None
    unified_spec = dc_replace(
        best_spec,
        scale_tier=tier_label,
        target_p_total=target,
        max_seq_len=int(max_seq_len),
        moe_n_experts=8,
        moe_top_k=2,
        moe_z_loss_coeff=1.0e-3,
        moe_balance_loss_coeff=1.0e-2,
        p_chain_struct_drop=float(p_chain_struct_drop),
        p_res_struct_drop=float(p_res_struct_drop),
        p_homolog_drop=float(p_homolog_drop),
        max_homologs=int(max_homologs),
        lambda_flow=0.0,
        lambda_contact=float(lambda_contact),
        lambda_burial=float(lambda_burial),
    )
    final_brk = exact_arena_param_breakdown(unified_spec)
    rel_final = abs(float(final_brk["P_total"] - target)) / float(target)
    if rel_final > float(tolerance):
        raise RuntimeError(
            f"solve_champion_control_model_spec exceeded ±{float(tolerance):.1%} tolerance for {fam} @ {target:,}: "
            f"got P_total={final_brk['P_total']:,} ({rel_final:.2%})"
        )
    return unified_spec


# --------------------------------------------------------------------------- #
# 2. Sizing Receipt Parser & Prospective Freeze Generator (`freeze-flagship-sizing`)
# --------------------------------------------------------------------------- #


def extract_canonical_sizing_inputs(
    sizing_doc_raw: Mapping[str, Any],
    *,
    sizing_regime: str = "pure_sequence_b_ext_0",
    c_t_override: float | None = None,
    b_ext_bits_override: float | None = None,
    champion_family_override: str | None = None,
) -> dict[str, Any]:
    """Extract canonical InfoSD demand (`K_shared, K_family, K_reuse, M_full, alpha`) and supply (`c_t, c_infty, B_ext`)."""
    if sizing_regime not in ("pure_sequence_b_ext_0", "panmodal_conditioned"):
        raise ValueError(
            f"sizing_regime must be 'pure_sequence_b_ext_0' or 'panmodal_conditioned', got {sizing_regime!r}"
        )
    doc = load_infosd_json_obj(sizing_doc_raw)
    raw_fam = champion_family_override or doc.get("locked_champion_family") or "isd_champion_moe_attnres_se3"
    locked_champion = canonicalize_arena_family(str(raw_fam))
    if locked_champion not in CHAMPION_ISD_CANDIDATE_FAMILIES:
        raise ValueError(f"Locked family {locked_champion!r} is not a Champion Fusion candidate")

    extrap = dict(doc.get("superfamily_demand_extrapolation") or {})
    preq = dict(doc.get("prequential_mdl_demand") or {})
    eq4 = dict(doc.get("eq4_single_shot_sizing") or {})

    m_full_val = (
        doc.get("M_full")
        or doc.get("m_full")
        or extrap.get("M_full")
        or preq.get("M_full")
        or eq4.get("m_full")
    )
    if m_full_val is None or int(m_full_val) <= 0:
        raise ValueError("Sizing receipt is missing positive M_full / m_full")
    m_full = int(m_full_val)
    m_full_source = str(doc.get("m_full_source") or extrap.get("m_full_source") or "sizing_receipt")

    k_shared = (
        _first_finite_float(doc, ("K_shared", "K_shared_bits"))
        or _first_finite_float(extrap, ("K_shared", "K_shared_bits"))
        or _first_finite_float(preq, ("K_shared", "K_shared_bits", "K_univ_preq_mdl_bits"))
    )
    k_family = (
        _first_finite_float(doc, ("K_family", "K_family_bits", "K_family_at_M_full_bits"))
        or _first_finite_float(extrap, ("K_family", "K_family_bits", "K_spec_full_bits"))
        or _first_finite_float(preq, ("K_family", "K_family_bits", "K_spec_preq_mdl_full_bits"))
    )
    k_reuse = (
        _first_finite_float(doc, ("K_reuse", "K_reuse_bits"))
        or _first_finite_float(extrap, ("K_reuse", "K_reuse_bits", "K_useful_full_bits"))
        or _first_finite_float(eq4, ("K_reuse", "K_reuse_bits", "K_useful_full_bits"))
        or _first_finite_float(preq, ("K_reuse", "K_reuse_bits", "K_useful_preq_mdl_full_bits"))
    )

    if k_shared is None and k_family is not None and k_reuse is not None:
        k_shared = max(0.0, k_reuse - k_family)
    if k_family is None and k_shared is not None and k_reuse is not None:
        k_family = max(0.0, k_reuse - k_shared)
    if k_shared is None or k_family is None:
        if k_reuse is not None and k_reuse > 0.0:
            # Fallback only if receipt recorded total K_reuse without split
            k_shared = 0.05 * k_reuse if k_shared is None else k_shared
            k_family = max(0.0, k_reuse - k_shared)
        else:
            raise ValueError("Sizing receipt is missing K_shared / K_family / K_reuse demand bits")
    k_reuse_exact = float(k_shared) + float(k_family)

    alpha_hat = (
        _first_finite_float(extrap, ("alpha_hat",))
        or _first_finite_float(preq, ("alpha_hat",))
        or _first_finite_float(doc, ("alpha_hat",))
        or 0.78
    )
    a_coeff_bits = float(k_family) / (float(m_full) ** float(alpha_hat)) if m_full > 0 else 0.0

    # Supply c_infty and finite-horizon c(t)
    supply_tbl = dict(doc.get("pure_random_sat3600_supply") or {})
    champ_sup = dict(supply_tbl.get(locked_champion) or {})
    c_infty = (
        _first_finite_float(doc, ("c_infty",))
        or _first_finite_float(eq4, ("c_infty", "c_inf_per_p_total_bpp"))
        or _first_finite_float(champ_sup, ("c_infty", "c_inf_per_p_total"))
    )
    if c_infty is None or c_infty <= 0.0:
        raise ValueError("Sizing receipt is missing positive c_infty (`bits/param`)")

    c_t_rec = _first_finite_float(doc, ("c_t",)) or _first_finite_float(eq4, ("c_t",))
    c_t = float(c_t_override) if c_t_override is not None else (float(c_t_rec) if c_t_rec is not None else float(c_infty))
    if c_t <= 0.0:
        raise ValueError(f"Effective per-parameter supply c(t) must be > 0, got {c_t}")

    # External inference supply B_ext
    cond_blk = dict(eq4.get("panmodal_conditioned_regime") or {})
    b_ext_cond = _first_finite_float(cond_blk, ("B_ext", "B_ext_bits")) or 0.0
    if b_ext_bits_override is not None:
        b_ext = float(b_ext_bits_override)
    elif sizing_regime == "panmodal_conditioned":
        b_ext = float(b_ext_cond)
    else:
        b_ext = 0.0

    nested_cv = doc.get("s3_4_saturated_subset_cross_validation") or doc.get("nested_saturation_cross_validation")
    nested_k_reuse = None
    if isinstance(nested_cv, Mapping):
        nested_k_reuse = _first_finite_float(nested_cv, ("K_reuse", "K_reuse_bits", "K_useful_full_bits"))

    return {
        "M_full": m_full,
        "m_full_source": m_full_source,
        "locked_champion_family": locked_champion,
        "sizing_regime": sizing_regime,
        "K_shared": float(k_shared),
        "K_family": float(k_family),
        "K_reuse": k_reuse_exact,
        "alpha_hat": float(alpha_hat),
        "A_family_coeff_bits": float(a_coeff_bits),
        "B_ext": float(b_ext),
        "B_ext_panmodal_conditioned_reference": float(b_ext_cond),
        "c_t": float(c_t),
        "c_infty": float(c_infty),
        "nested_saturation_cross_validation_K_reuse": nested_k_reuse,
    }


def _build_control_stage3_config(
    *,
    control_key: str,
    model_spec: ArenaModelSpec,
    planned_real_tokens: int,
    target_global_real_tokens: int,
    struct_batch_ratio: float,
    pack_max_tokens: int,
    micro_batch_size: int,
    eval_arm_id: str,
    milestone_checkpoint_every_tokens: int,
    seed: int,
    p_star_analytical: float,
    eta_t: float,
) -> Stage3FlagshipConfig:
    """Construct a zero-confound `Stage3FlagshipConfig` for `0.5 P*`, `1.0 P*`, or `2.0 P*`."""
    tot_tok = int(planned_real_tokens)
    # Ensure >= 12 optimizer steps for WSD plateau invariants even on tiny CPU unit-test token budgets
    eff_gbt = min(int(target_global_real_tokens), max(1, tot_tok // 20))
    bspec = Stage3BifurcationSpec(
        total_tokens=tot_tok,
        global_batch_tokens=eff_gbt,
        warmup_fraction=0.02,
        bifurcation_fraction=0.75,
        cooldown_fraction=0.20,
        min_lr_ratio=0.05,
        track_b_mode="fork_from_track_a_wsd_plateau",
        global_batch_samples=256,
        seed=int(seed),
        track_a_index_relpath=TRACK_A_DEFAULT_INDEX_FILENAME,
        track_b_index_relpath=TRACK_B_DEFAULT_INDEX_FILENAME,
        fork_checkpoint_filename=WSD_FORK_CHECKPOINT_FILENAME,
        open_ended_wsd_plateau=False,
    )
    rid = slugify_token(f"prospective_flagship_{control_key}_{model_spec.arch_family}_mlm_15")
    return Stage3FlagshipConfig(
        run_id=rid,
        track=TRACK_A_ID,
        model_spec=model_spec,
        bifurcation_spec=bspec,
        objective="mlm_15",
        struct_batch_ratio=float(struct_batch_ratio),
        micro_batch_size=int(micro_batch_size),
        use_sequence_packing=True,
        pack_max_tokens=int(pack_max_tokens),
        target_global_real_tokens=eff_gbt,
        open_ended_wsd_plateau=False,
        optimizer="muon",
        muon_lr=0.02,
        weight_decay=0.01,
        cooldown_schedule="cosine",
        precision="bf16",
        eval_every_steps=1000,
        eval_arm_id=str(eval_arm_id),
        eval_batch_size=32,
        homolog_mode="auto",
        max_per_family_per_epoch=64,
        dark_keep_fraction=0.35,
        length_bucket_window=64,
        checkpoint_every_steps=1000,
        milestone_checkpoint_every_tokens=max(0, int(milestone_checkpoint_every_tokens)),
        max_retained_milestone_checkpoints=8,
        seed=int(seed),
        extra_tags={
            "prospective_experiment": "flagship_adjacent_scale_controls",
            "control_key": control_key,
            "P_star_M_t_analytical": round(float(p_star_analytical), 2),
            "eta_t": round(float(eta_t), 6),
        },
    )


def freeze_flagship_sizing_predictions(
    *,
    sizing_receipt_Or_path: Mapping[str, Any] | Path | str,
    output_json_path: Path | str | None = None,
    sizing_regime: str = "pure_sequence_b_ext_0",
    c_t_override: float | None = None,
    b_ext_bits_override: float | None = None,
    champion_family_override: str | None = None,
    flagship_real_tokens: int = 100_000_000_000,
    marginal_control_real_tokens: int = 20_000_000_000,
    sparse_milestone_real_tokens: Sequence[int] = DEFAULT_SPARSE_MILESTONE_REAL_TOKENS,
    target_global_real_tokens: int = 1_048_576,
    struct_batch_ratio: float = 0.40,
    pack_max_tokens: int = 4096,
    micro_batch_size: int = 4,
    max_seq_len: int = 1024,
    lambda_contact: float = 0.05,
    lambda_burial: float = 0.03,
    eval_arm_id: str = "M2000",
    tolerance: float = 0.03,
    repo_root: Path | str | None = None,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Solve `P*(M_full, t)`, synthesize `0.5 P* / 1.0 P* / 2.0 P*` controls, and emit sealed prospective predictions."""
    if int(flagship_real_tokens) <= 0:
        raise ValueError(f"flagship_real_tokens must be > 0, got {flagship_real_tokens}")
    if int(marginal_control_real_tokens) <= 0 or int(marginal_control_real_tokens) > int(flagship_real_tokens):
        raise ValueError(
            f"marginal_control_real_tokens ({marginal_control_real_tokens}) must lie in (0, flagship_real_tokens={flagship_real_tokens}]"
        )

    source_sha256 = ""
    if isinstance(sizing_receipt_Or_path, (Path, str)):
        sp = Path(sizing_receipt_Or_path).resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"Sizing receipt JSON not found: {sp}")
        source_sha256 = sha256_file(sp)
        sidecar = Path(f"{sp}.sha256")
        if sidecar.is_file():
            parts = sidecar.read_text(encoding="utf-8").strip().split()
            if not parts or parts[0] != source_sha256:
                raise RuntimeError(f"Sizing receipt SHA-256 mismatch at {sp}: expected {parts[:1]}, got {source_sha256}")
        raw_doc = load_infosd_json(sp, include_legacy_aliases=True)
    else:
        raw_doc = sizing_receipt_Or_path

    inputs = extract_canonical_sizing_inputs(
        raw_doc,
        sizing_regime=sizing_regime,
        c_t_override=c_t_override,
        b_ext_bits_override=b_ext_bits_override,
        champion_family_override=champion_family_override,
    )

    base_ledger = compute_supply_demand_ledger(
        c_t=inputs["c_t"],
        total_params=1.0,
        k_shared_bits=inputs["K_shared"],
        k_family_bits=inputs["K_family"],
        k_individual_bits=0.0,
        b_ext_bits=inputs["B_ext"],
    )
    p_star_m_t = float(base_ledger["P_star_M_t"])
    if p_star_m_t < 400_000.0:
        raise ValueError(
            f"Prospective P*(M_full, t)={p_star_m_t:,.1f} is too small for 0.5 P* 8-expert Champion MoE control"
        )

    milestone_step = min(
        int(marginal_control_real_tokens),
        min((int(x) for x in sparse_milestone_real_tokens if int(x) > 0), default=int(marginal_control_real_tokens)),
    )

    controls_payload: dict[str, dict[str, Any]] = {}
    for ctrl_key, ctrl_label, scale_mult in CONTROL_SPECS_ORDER:
        target_p = float(scale_mult) * p_star_m_t
        mspec = solve_champion_control_model_spec(
            inputs["locked_champion_family"],
            target_p,
            scale_tag=f"ctrl_{ctrl_key.lower()}",
            max_seq_len=int(max_seq_len),
            lambda_contact=float(lambda_contact),
            lambda_burial=float(lambda_burial),
            tolerance=float(tolerance),
        )
        brk = exact_arena_param_breakdown(mspec)
        real_p_total = int(brk["P_total"])
        rel_err = abs(float(real_p_total) - target_p) / target_p

        ctrl_ledger = compute_supply_demand_ledger(
            c_t=inputs["c_t"],
            total_params=float(real_p_total),
            k_shared_bits=inputs["K_shared"],
            k_family_bits=inputs["K_family"],
            k_individual_bits=0.0,
            b_ext_bits=inputs["B_ext"],
        )
        planned_toks = int(marginal_control_real_tokens) if ctrl_key == "2.0_P_star" else int(flagship_real_tokens)
        s3_cfg = _build_control_stage3_config(
            control_key=ctrl_key,
            model_spec=mspec,
            planned_real_tokens=planned_toks,
            target_global_real_tokens=int(target_global_real_tokens),
            struct_batch_ratio=float(struct_batch_ratio),
            pack_max_tokens=int(pack_max_tokens),
            micro_batch_size=int(micro_batch_size),
            eval_arm_id=eval_arm_id,
            milestone_checkpoint_every_tokens=milestone_step,
            seed=int(seed),
            p_star_analytical=p_star_m_t,
            eta_t=float(ctrl_ledger["eta_t"]),
        )
        controls_payload[ctrl_key] = {
            "control_key": ctrl_key,
            "scale_label": ctrl_label,
            "scale_multiplier": float(scale_mult),
            "target_p_total": int(round(target_p)),
            "realized_p_total": real_p_total,
            "realized_p_active": int(brk["P_active"]),
            "relative_param_error": rel_err,
            "c_t": float(ctrl_ledger["c_t"]),
            "S_t": float(ctrl_ledger["S_t"]),
            "B_ext": float(ctrl_ledger["B_ext"]),
            "eta_t": float(ctrl_ledger["eta_t"]),
            "planned_realized_tokens": planned_toks,
            "struct_batch_ratio": float(s3_cfg.struct_batch_ratio),
            "lambda_contact": float(mspec.lambda_contact),
            "lambda_burial": float(mspec.lambda_burial),
            "lambda_final_burial": float(mspec.lambda_final_burial),
            "use_sequence_packing": bool(s3_cfg.use_sequence_packing),
            "target_global_real_tokens": int(s3_cfg.target_global_real_tokens or target_global_real_tokens),
            "model_spec": mspec.to_dict(),
            "parameter_counts": brk,
            "stage3_flagship_config": s3_cfg.to_dict(),
        }

    # Build sparse realized-token milestone predictions (including marginal_control_real_tokens + 25B, 50B, 75B, ...)
    ms_tokens_set = {
        int(t)
        for t in (*sparse_milestone_real_tokens, int(marginal_control_real_tokens), int(flagship_real_tokens))
        if 0 < int(t) <= int(flagship_real_tokens)
    }
    sorted_ms_tokens = sorted(ms_tokens_set)

    # Supply-bounded reusable capacity fraction min(1.0, eta_t) derived strictly from InfoSD Eq. (1) & Eq. (4)
    k_shared_frac = inputs["K_shared"] / max(1.0, float(base_ledger["net_reusable_demand_bits"]))
    milestone_predictions: list[dict[str, Any]] = []
    for tok_m in sorted_ms_tokens:
        has_2p0 = tok_m <= int(marginal_control_real_tokens)
        active_ctrls = ["0.5_P_star", "1.0_P_star", *(["2.0_P_star"] if has_2p0 else [])]
        eta_map = {ck: float(controls_payload[ck]["eta_t"]) for ck in active_ctrls}
        # Under InfoSD SNR dynamics, O(1) K_shared saturates first; remaining supply c(t)*P - K_shared loads K_family
        family_supply_coverage = {
            ck: min(
                1.0,
                max(0.0, float(controls_payload[ck]["eta_t"]) - k_shared_frac) / max(1.0e-6, 1.0 - k_shared_frac),
            )
            for ck in active_ctrls
        }
        milestone_predictions.append(
            {
                "realized_tokens_milestone": int(tok_m),
                "active_controls": active_ctrls,
                "eta_t_by_control": eta_map,
                "theoretical_K_family_supply_coverage": family_supply_coverage,
                "predicted_delta_h_family_ordering": (
                    "2.0_P_star >= 1.0_P_star >> 0.5_P_star" if has_2p0 else "1.0_P_star >> 0.5_P_star"
                ),
                "predicted_delta_h_reuse_ordering": (
                    "2.0_P_star >= 1.0_P_star >> 0.5_P_star" if has_2p0 else "1.0_P_star >> 0.5_P_star"
                ),
                "predicted_Delta_cal_ceiling": ONLINE_DELTA_CAL_GUARDRAIL,
                "predicted_diminishing_marginal_gain_2p0_over_1p0": (
                    {
                        "applies_at_milestone": True,
                        "criterion": (
                            "((delta_h_shared_cal + delta_h_family)[2.0_P_star] - "
                            "(delta_h_shared_cal + delta_h_family)[1.0_P_star]) / (P[2.0_P_star] - P[1.0_P_star]) "
                            "< 0.50 * ((delta_h_shared_cal + delta_h_family)[1.0_P_star] - "
                            "(delta_h_shared_cal + delta_h_family)[0.5_P_star]) / (P[1.0_P_star] - P[0.5_P_star])"
                        ),
                        "marginal_gain_per_param_ratio_upper_bound": 0.50,
                    }
                    if has_2p0
                    else None
                ),
            }
        )

    eff_repo_root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else (Path(output_json_path).resolve().parent if output_json_path is not None else Path(__file__).resolve().parents[3])
    )
    prov_cfg = {
        "M_full": inputs["M_full"],
        "locked_champion_family": inputs["locked_champion_family"],
        "sizing_regime": sizing_regime,
        "K_shared": inputs["K_shared"],
        "K_family": inputs["K_family"],
        "K_reuse": inputs["K_reuse"],
        "B_ext": inputs["B_ext"],
        "c_t": inputs["c_t"],
        "P_star_M_t": p_star_m_t,
        "flagship_real_tokens": int(flagship_real_tokens),
        "marginal_control_real_tokens": int(marginal_control_real_tokens),
        "struct_batch_ratio": float(struct_batch_ratio),
        "target_global_real_tokens": int(target_global_real_tokens),
        "source_sizing_receipt_sha256": source_sha256,
    }
    prov = collect_runtime_provenance(prov_cfg, repo_root=eff_repo_root)

    payload: dict[str, Any] = {
        "schema": FROZEN_FLAGSHIP_PREDICTIONS_SCHEMA,
        "created_utc": _now_utc(),
        "git_commit": prov["git_commit"],
        "config_sha256": prov["config_sha256"],
        "source_sizing_receipt_sha256": source_sha256,
        "provenance": prov,
        "accounting_unit": "realized_non_pad_tokens",
        "M_full": inputs["M_full"],
        "m_full_source": inputs["m_full_source"],
        "locked_champion_family": inputs["locked_champion_family"],
        "sizing_regime": inputs["sizing_regime"],
        "K_shared": inputs["K_shared"],
        "K_family": inputs["K_family"],
        "K_reuse": inputs["K_reuse"],
        "alpha_hat": inputs["alpha_hat"],
        "A_family_coeff_bits": inputs["A_family_coeff_bits"],
        "nested_saturation_cross_validation_K_reuse": inputs["nested_saturation_cross_validation_K_reuse"],
        "B_ext": inputs["B_ext"],
        "B_ext_panmodal_conditioned_reference": inputs["B_ext_panmodal_conditioned_reference"],
        "net_reusable_demand_bits": float(base_ledger["net_reusable_demand_bits"]),
        "c_t": inputs["c_t"],
        "c_infty": inputs["c_infty"],
        "P_star_M_t": p_star_m_t,
        "flagship_real_tokens": int(flagship_real_tokens),
        "marginal_control_real_tokens": int(marginal_control_real_tokens),
        "zero_confound_invariants": {
            "arch_family": inputs["locked_champion_family"],
            "moe_n_experts": 8,
            "moe_top_k": 2,
            "uses_champion_fp32_block_attnres": True,
            "uses_zero_gated_se3_knn_reader": True,
            "uses_flash_cross_homolog": True,
            "objective": "mlm_15",
            "struct_batch_ratio": float(struct_batch_ratio),
            "lambda_flow": 0.0,
            "lambda_contact": float(lambda_contact),
            "lambda_burial": float(lambda_burial),
            "lambda_final_burial": 0.02,
            "use_sequence_packing": True,
            "pack_max_tokens": int(pack_max_tokens),
            "target_global_real_tokens": int(target_global_real_tokens),
            "online_Delta_cal_guardrail": ONLINE_DELTA_CAL_GUARDRAIL,
        },
        "adjacent_scale_controls": controls_payload,
        "prospective_hypotheses": {
            "under_capacity_family_deficit": (
                "1.0 P* (eta(t) ~ 1.0) achieves strictly higher superfamily gain delta_h_family and total "
                "reusable gain (delta_h_shared_cal + delta_h_family) than under-capacity 0.5 P* (eta(t) ~ 0.5) "
                "at matched realized non-padding tokens."
            ),
            "wide_window_calibration_safety": (
                "All three controls (0.5 P*, 1.0 P*, 2.0 P*) remain calibrated with Delta_cal <= 0.25 bits/res "
                "(Delta_cal << 0.25) across the entire realized-token trajectory without final-layer burial erasure."
            ),
            "over_capacity_diminishing_marginal_return": (
                "Across the 15B-25B realized-token comparison horizon, doubling parameters above P* from 1.0 P* "
                "to 2.0 P* yields < 50% of the marginal (delta_h_shared_cal + delta_h_family) gain per added "
                "parameter and per FLOP observed from 0.5 P* to 1.0 P*."
            ),
        },
        "prospective_milestone_predictions": milestone_predictions,
    }

    if output_json_path is not None:
        write_canonical_infosd_json_with_sha256(output_json_path, payload)
    return payload


# --------------------------------------------------------------------------- #
# 3. Hard Pre-Launch Git-Commit Verifier & Stage-3 Manifest Emitter
# --------------------------------------------------------------------------- #


def verify_flagship_freeze_committed(
    freeze_json_path: Path | str,
    *,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Verify `frozen_flagship_sizing_predictions.json` (+ `.sha256`) is sealed and committed cleanly in `git HEAD`.

    Raises `PreLaunchFreezeError` if:
      - the freeze JSON or `.sha256` sidecar does not exist or fails SHA-256 verification;
      - the enclosing directory is not a Git repository or `HEAD` has no commits;
      - `frozen_flagship_sizing_predictions.json` is untracked, uncommitted, staged-only, or modified
        relative to `HEAD:<relpath>`.
    """
    fp = Path(freeze_json_path).resolve()
    if not fp.is_file():
        raise PreLaunchFreezeError(f"Missing frozen flagship predictions JSON: {fp}")
    sidecar = Path(f"{fp}.sha256")
    if not sidecar.is_file():
        raise PreLaunchFreezeError(f"Missing mandatory .sha256 sidecar for frozen predictions: {sidecar}")

    disk_sha = sha256_file(fp)
    parts = sidecar.read_text(encoding="utf-8").strip().split()
    if not parts or parts[0] != disk_sha:
        raise PreLaunchFreezeError(
            f"SHA-256 sidecar mismatch for {fp}: sidecar={parts[:1]} vs disk={disk_sha}"
        )

    try:
        doc = json.loads(fp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PreLaunchFreezeError(f"Corrupt JSON in {fp}: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") not in ACCEPTED_FROZEN_FLAGSHIP_PREDICTIONS_SCHEMAS:
        raise PreLaunchFreezeError(
            f"Invalid schema in {fp}: got {doc.get('schema') if isinstance(doc, dict) else None!r}, "
            f"expected {sorted(ACCEPTED_FROZEN_FLAGSHIP_PREDICTIONS_SCHEMAS)!r}"
        )

    git_cwd = Path(repo_root).resolve() if repo_root is not None else fp.parent
    top_proc = subprocess.run(
        ["git", "-C", str(git_cwd), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if top_proc.returncode != 0 or not top_proc.stdout.strip():
        raise PreLaunchFreezeError(
            f"Pre-launch freeze gate failed: {fp} is not inside a Git repository ({top_proc.stderr.strip()})"
        )
    git_top = Path(top_proc.stdout.strip()).resolve()

    try:
        rel_freeze = fp.relative_to(git_top).as_posix()
    except ValueError as exc:
        raise PreLaunchFreezeError(
            f"Pre-launch freeze gate failed: {fp} lies outside Git repository root {git_top}"
        ) from exc

    head_proc = subprocess.run(
        ["git", "-C", str(git_top), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if head_proc.returncode != 0 or not head_proc.stdout.strip():
        raise PreLaunchFreezeError(
            f"Pre-launch freeze gate failed: Git repository at {git_top} has no committed HEAD"
        )
    head_commit = head_proc.stdout.strip()

    blob_proc = subprocess.run(
        ["git", "-C", str(git_top), "show", f"HEAD:{rel_freeze}"],
        capture_output=True,
        text=False,
        timeout=5,
        check=False,
    )
    if blob_proc.returncode != 0:
        raise PreLaunchFreezeError(
            f"Pre-launch freeze gate refused launch: {rel_freeze!r} is NOT committed in git HEAD ({head_commit[:12]}). "
            f"Commit {fp.name} before emitting or launching Stage-3 0.5 P* / 1.0 P* / 2.0 P* manifests!"
        )

    head_blob_sha = hashlib.sha256(blob_proc.stdout).hexdigest()
    if head_blob_sha != disk_sha:
        raise PreLaunchFreezeError(
            f"Pre-launch freeze gate refused launch: on-disk {rel_freeze!r} (sha256={disk_sha[:12]}) "
            f"differs from committed git HEAD ({head_commit[:12]}) blob (sha256={head_blob_sha[:12]})!"
        )

    st_proc = subprocess.run(
        ["git", "-C", str(git_top), "status", "--porcelain=v1", "--", rel_freeze],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if st_proc.returncode != 0 or st_proc.stdout.strip():
        raise PreLaunchFreezeError(
            f"Pre-launch freeze gate refused launch: {rel_freeze!r} has uncommitted status {st_proc.stdout.strip()!r}"
        )

    return {
        "verified": True,
        "git_repository_root": str(git_top),
        "git_relpath": rel_freeze,
        "head_commit": head_commit,
        "freeze_sha256": disk_sha,
        "head_blob_sha256": head_blob_sha,
    }


def emit_stage3_prospective_control_manifests(
    *,
    freeze_json_path: Path | str,
    output_dir: Path | str,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Enforce `verify_flagship_freeze_committed` and emit Stage-3 `0.5 P* / 1.0 P* / 2.0 P*` execution manifests."""
    verification = verify_flagship_freeze_committed(freeze_json_path, repo_root=repo_root)

    fp = Path(freeze_json_path).resolve()
    freeze_doc = load_infosd_json_obj(fp)
    controls = freeze_doc["adjacent_scale_controls"]
    out_root = Path(output_dir).resolve()
    configs_dir = out_root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)

    emitted_controls: dict[str, dict[str, Any]] = {}
    for ctrl_key, ctrl_label, _ in CONTROL_SPECS_ORDER:
        c_entry = controls[ctrl_key]
        cfg_obj = Stage3FlagshipConfig.from_dict(c_entry["stage3_flagship_config"])
        slug = slugify_token(ctrl_key.lower())
        cfg_path = configs_dir / f"{slug}_stage3_config.json"
        cfg_sha = write_canonical_infosd_json_with_sha256(cfg_path, cfg_obj.to_dict())
        rel_cfg = os.path.relpath(cfg_path, out_root).replace(os.sep, "/")

        emitted_controls[ctrl_key] = {
            "control_key": ctrl_key,
            "scale_label": ctrl_label,
            "run_id": cfg_obj.run_id,
            "config_relpath": rel_cfg,
            "config_sha256": cfg_sha,
            "target_p_total": int(c_entry["target_p_total"]),
            "realized_p_total": int(c_entry["realized_p_total"]),
            "realized_p_active": int(c_entry["realized_p_active"]),
            "eta_t": float(c_entry["eta_t"]),
            "planned_realized_tokens": int(c_entry["planned_realized_tokens"]),
            "cli_entrypoint": "scripts/panmodal_arena/run_panmodal_flagship.py",
        }

    manifest = {
        "schema": PROSPECTIVE_CONTROLS_MANIFEST_SCHEMA,
        "created_utc": _now_utc(),
        "pre_launch_freeze_verified": True,
        "freeze_committed_in_git_head": verification["head_commit"],
        "freeze_git_relpath": verification["git_relpath"],
        "freeze_json_sha256": verification["freeze_sha256"],
        "M_full": int(freeze_doc["M_full"]),
        "locked_champion_family": str(freeze_doc["locked_champion_family"]),
        "P_star_M_t": float(freeze_doc["P_star_M_t"]),
        "controls": emitted_controls,
    }
    write_canonical_infosd_json_with_sha256(
        out_root / "stage3_prospective_controls_manifest.json",
        manifest,
    )
    return manifest


emit_flagship_prospective_control_manifests = emit_stage3_prospective_control_manifests


def audit_prospective_control_receipts(
    freeze_doc_or_path: Mapping[str, Any] | Path | str,
    control_receipts: Mapping[str, Mapping[str, Any] | Path | str],
    *,
    comparison_realized_tokens: int | None = None,
) -> dict[str, Any]:
    """Compare completed `0.5 P* / 1.0 P* / 2.0 P*` receipts against sealed pre-launch predictions."""
    fdoc = load_infosd_json_obj(freeze_doc_or_path)
    ctrls = fdoc["adjacent_scale_controls"]
    target_tok = int(comparison_realized_tokens or fdoc["marginal_control_real_tokens"])

    extracted: dict[str, dict[str, Any]] = {}
    for ck, raw_rec in control_receipts.items():
        rec = load_infosd_json_obj(raw_rec)
        ms_list = list(rec.get("milestones") or [])
        if ms_list:
            chosen = min(
                ms_list,
                key=lambda m: abs(int(m.get("realized_tokens_seen", 0)) - target_tok),
            )
        else:
            chosen = dict(rec.get("final_milestone") or {})
        dh_shared = float(chosen.get("delta_h_shared_cal", 0.0))
        dh_family = float(chosen.get("delta_h_family_cal", chosen.get("delta_h_family", 0.0)))
        dcal = float(chosen.get("Delta_cal", 0.0))
        p_tot = float(ctrls[ck]["realized_p_total"])
        extracted[ck] = {
            "realized_tokens_seen": int(chosen.get("realized_tokens_seen", 0)),
            "P_total": int(p_tot),
            "eta_t": float(ctrls[ck]["eta_t"]),
            "delta_h_shared_cal": dh_shared,
            "delta_h_family": dh_family,
            "delta_h_reuse": dh_shared + dh_family,
            "Delta_cal": dcal,
            "passes_Delta_cal_guardrail": bool(dcal <= ONLINE_DELTA_CAL_GUARDRAIL),
        }

    checks: dict[str, Any] = {
        "all_controls_pass_Delta_cal_guardrail": all(
            bool(v["passes_Delta_cal_guardrail"]) for v in extracted.values()
        ),
    }
    if "0.5_P_star" in extracted and "1.0_P_star" in extracted:
        r05 = extracted["0.5_P_star"]
        r10 = extracted["1.0_P_star"]
        dp_low = max(1.0, float(r10["P_total"] - r05["P_total"]))
        slope_low = (float(r10["delta_h_reuse"]) - float(r05["delta_h_reuse"])) / dp_low
        checks["delta_h_family_1p0_gt_0p5"] = bool(r10["delta_h_family"] > r05["delta_h_family"])
        checks["delta_h_reuse_1p0_gt_0p5"] = bool(r10["delta_h_reuse"] > r05["delta_h_reuse"])
        checks["marginal_reuse_gain_per_param_0p5_to_1p0"] = slope_low

        if "2.0_P_star" in extracted:
            r20 = extracted["2.0_P_star"]
            dp_high = max(1.0, float(r20["P_total"] - r10["P_total"]))
            slope_high = (float(r20["delta_h_reuse"]) - float(r10["delta_h_reuse"])) / dp_high
            ratio = (slope_high / slope_low) if slope_low > 1.0e-15 else 0.0
            checks["marginal_reuse_gain_per_param_1p0_to_2p0"] = slope_high
            checks["marginal_gain_per_param_ratio_high_over_low"] = ratio
            checks["diminishing_marginal_return_verified"] = bool(slope_high < 0.50 * slope_low)

    return {
        "schema": PROSPECTIVE_CONTROLS_AUDIT_SCHEMA,
        "created_utc": _now_utc(),
        "comparison_realized_tokens": target_tok,
        "controls_observed": extracted,
        "hypothesis_checks": checks,
    }


__all__ = [
    "ACCEPTED_FROZEN_FLAGSHIP_PREDICTIONS_SCHEMAS",
    "CONTROL_SPECS_ORDER",
    "DEFAULT_FROZEN_PREDICTIONS_FILENAME",
    "DEFAULT_SPARSE_MILESTONE_REAL_TOKENS",
    "FROZEN_FLAGSHIP_PREDICTIONS_SCHEMA",
    "LEGACY_FROZEN_FLAGSHIP_PREDICTIONS_SCHEMA",
    "PROSPECTIVE_CONTROLS_AUDIT_SCHEMA",
    "PROSPECTIVE_CONTROLS_MANIFEST_SCHEMA",
    "PreLaunchFreezeError",
    "STAGE3_PROSPECTIVE_CONTROLS_MANIFEST_SCHEMA",
    "audit_prospective_control_receipts",
    "emit_flagship_prospective_control_manifests",
    "emit_stage3_prospective_control_manifests",
    "extract_canonical_sizing_inputs",
    "freeze_flagship_sizing_predictions",
    "solve_champion_control_model_spec",
    "verify_flagship_freeze_committed",
]
