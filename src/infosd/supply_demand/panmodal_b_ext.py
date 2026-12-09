"""Pan-Modal External Supply $B_{\\mathrm{ext}}(Z)$ Evaluator (`supply_demand`).

Implements a unified, strictly 20-canonical-amino-acid ($H_0 = \\log_2 20 = 4.321928$
bits/res) measurement protocol for external conditioning supply $b_{\\mathrm{ext}}(Z)$
across all three conditioning modalities referenced in ``docs/foundational-plm-theory.md``
Eq. (1) & §2-4:

1. **Modality A — Homologous MSA Context (`MSA`, stratified by effective depth $N_{\\mathrm{eff}}$)**:
   - Exact sequence-reweighted $N_{\\mathrm{eff}} = \\sum_m 1 / |\\{m' : \\mathrm{id}(m, m') \\ge 0.80\\}|$.
   - Evaluates BOTH natural holdout $N_{\\mathrm{eff}}$ strata AND a controlled subsampled
     $N_{\\mathrm{eff}}$ ladder ($N_{\\mathrm{eff}} \\in \\{1\\text{ (query-only)}, [2,8), [8,32), [32,128), \\ge 128\\}$)
     plus a matched-depth mismatched/shuffled MSA control on the identical query sequences.
   - Supported models: ``msa-transformer-100m`` (row-0 masked-marginal ``mlm_15`` / ``mdm_16``),
     ``dayhoff-3b-msa`` (exact 20-AA causal AR NLL), ``protgpt3-msa`` (exact 20-AA causal AR NLL),
     and ``poet`` (optional hook when local PoET checkpoint/runtime is present).

2. **Modality B — Environmental & Functional Tag Context (`Env / Tag`)**:
   - Measures exact 20-AA NLL under (i) ground-truth tag $Z$, (ii) tag-omitted baseline $\\varnothing$,
     and (iii) mismatched/swapped tag $Z_{\\mathrm{shuf}}$ (extreme-opposite $T_{\\mathrm{opt}}$
     or cross-class EC derangement).
   - Supported models:
     - ``instructprotein`` (1.3B OPT with dedicated per-residue AA20 tokens ``ƤA..ƤY``):
       supports Swiss-Prot quantitative $T_{\\mathrm{opt}}$ environmental tags stratified across
       psychrophilic / mesophilic / thermophilic / hyperthermophilic regimes, and GO/function tags.
     - ``zymctrl`` (738M GPT-2 with single-char AA20 tokens): EC enzymatic class tags on
       ``open_audit_bundle`` overlap and decontaminated Swiss-Prot EC holdout.
     - Generic prefix-tag causal PLMs via ``GenericPrefixTagCausalBExtEvaluator``.
   - Explicit architectural guard for ``prime-690m`` (``AI4Protein/Prime_690M``): its verified
     ``modeling_proprime.py`` takes sequence-only 33-token ESM-2 ``input_ids`` and predicts
     OGT/$T_{\\mathrm{opt}}$ only as a supervised regression output head ($p(T_{\\mathrm{opt}} \\mid S)$),
     so input-conditioned $b_{\\mathrm{ext}}(T_{\\mathrm{opt}})$ is architecturally undefined
     and is never proxy-filled.

3. **Modality C — 3D Structural Context (`3D Structure`)**:
   - Ingests existing ``open_model_audit`` 3D structure measurements (``ESM-3``, ``SaProt``,
     ``DPLM-2``, ``ProteinMPNN``) plus controlled ``struct_cond`` reference rows from
     ``multimodal_supply_demand_summary.json``.
   - Provides deterministic 3D shuffled/mismatched control backfill ($Z_{\\mathrm{shuf}}$)
     on the identical ``paired_3d_panel`` so all three modalities report BOTH
     $b_{\\mathrm{ext}}^{\\mathrm{vs\\_empty}}(Z) = H_\\theta(S \\mid \\varnothing) - H_\\theta(S \\mid Z)$
     and $b_{\\mathrm{ext}}^{\\mathrm{vs\\_shuf}}(Z) = H_\\theta(S \\mid Z_{\\mathrm{shuf}}) - H_\\theta(S \\mid Z)$
     in both raw and Eq. (3b) temperature-calibrated ``bits/res``.
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.infosd.core.precision_policy import fp32_matmul_context
from src.infosd.distributed_eval import (
    EvalDistContext,
    gather_indexed_objects,
    lpt_partition_indices,
    resolve_eval_dist_context,
)
from src.infosd.open_model_audit.adapters.msa_utils import project_partner_to_query
from src.infosd.open_model_audit.cohort import (
    AuditSequenceRecord,
    OpenAuditBundle,
    Paired3DRecord,
    atomic_write_json_with_sha256,
    is_valid_aa20,
    seq_sha256,
)
from src.infosd.open_model_audit.metrics import (
    AA20,
    AA20_INDEX,
    AA20_SET,
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_LOO_PROBES,
    DEFAULT_MDM_STRATA,
    DEFAULT_MLM15_DRAWS,
    H0_BITS,
    LN2,
    aa20_restricted_logits,
    compute_paired_b_ext_with_bootstrap,
    compute_temperature_calibrated_bits,
    count_model_parameters,
    deterministic_fixed_rate_mask,
    deterministic_mdm_stratum_mask,
    per_position_aa20_bits_at_temperature,
)
from src.infosd.supply_demand.spec import assert_no_forbidden_infra_strings

PANMODAL_REPORT_SCHEMA = "panmodal_b_ext_report_v1"
PANMODAL_SUMMARY_SCHEMA = "panmodal_b_ext_summary_v1"
NEFF_IDENTITY_THRESHOLD = 0.80

#: Controlled subsampled $N_{\\mathrm{eff}}$ ladder brackets (matching Eq. (1) §2 protocol).
NEFF_LADDER_BINS: tuple[tuple[str, float, float | None], ...] = (
    ("neff_1_query_only", 1.0, 1.0001),
    ("neff_2_to_8", 2.0, 8.0),
    ("neff_8_to_32", 8.0, 32.0),
    ("neff_32_to_128", 32.0, 128.0),
    ("neff_ge_128", 128.0, None),
)

#: All natural $N_{\\mathrm{eff}}$ strata (including `(1, 2)` so no natural alignment is dropped).
NATURAL_NEFF_STRATA: tuple[tuple[str, float, float | None], ...] = (
    ("neff_1_query_only", 1.0, 1.0001),
    ("neff_1_to_2", 1.0001, 2.0),
    ("neff_2_to_8", 2.0, 8.0),
    ("neff_8_to_32", 8.0, 32.0),
    ("neff_32_to_128", 32.0, 128.0),
    ("neff_ge_128", 128.0, None),
)

#: Canonical optimal growth / catalytic temperature ($T_{\\mathrm{opt}}$) regimes.
THERMAL_REGIME_BINS: tuple[tuple[str, float | None, float | None], ...] = (
    ("psychrophilic", None, 20.0),
    ("mesophilic", 20.0, 45.0),
    ("thermophilic", 45.0, 75.0),
    ("hyperthermophilic", 75.0, None),
)
THERMAL_REGIME_ORDER: tuple[str, ...] = tuple(name for name, _, _ in THERMAL_REGIME_BINS)

PRIME_690M_ARCHITECTURAL_NOTE = (
    "AI4Protein/Prime_690M (ProPrimeForPretraining) accepts sequence-only 33-token ESM-2 "
    "input_ids and predicts OGT/T_opt strictly as an auxiliary regression output head "
    "(predicted_values, modeling p(T_opt | S)), NOT as an input conditioning token/feature "
    "(p(S | T_opt)). Input-conditioned b_ext(T_opt) is therefore architecturally undefined "
    "for Prime-690M and must remain null rather than proxy-filled."
)

#: Canonical homolog-count sweep $D \in \{0, 1, 4, 16, 64\}$ ($D=0 \iff M=1$ query-only).
MSA_DEPTH_SWEEP: tuple[int, ...] = (0, 1, 4, 16, 64)

DEFAULT_MODEL_ROOTS: tuple[Path, ...] = (
    *(Path(p) for p in os.environ.get("PLM_MODEL_ROOTS", "").split(":") if p.strip()),
    Path("/home/lzp/models/general_plm_20261120"),
    Path("/Data/public/models_R2"),
    Path("/Data/lzp/models/general_plm_20261120"),
)

_MODEL_DIR_ALIASES: dict[str, tuple[str, ...]] = {
    "msa-transformer-100m": ("esm-msa1b-100m", "msa-transformer-100m", "esm_msa1b_t12_100M_UR50S"),
    "dayhoff-3b-msa": ("dayhoff-3b-GR-HM-c", "Dayhoff-3b-GR-HM-c", "dayhoff-3b-msa", "Dayhoff-3b-UR90-SAM"),
    "protgpt3-msa": ("protgpt3-msa", "ProtGPT3-MSA"),
    "poet": ("poet", "PoET", "poet-2", "PoET-2"),
    "zymctrl": ("ZymCTRL", "zymctrl"),
    "instructprotein": ("InstructProtein", "instructprotein"),
}

_TOPT_RANGE_RE = re.compile(
    r"optimum\s+temperature\s+is\s+(-?\d+(?:\.\d+)?)\s*(?:-\s*(-?\d+(?:\.\d+)?)\s*)?(?:degrees\s+celsius|°c|c\b)",
    re.IGNORECASE,
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _panmodal_optional_dist_kwargs(
    fn: Callable[..., Any],
    ctx: EvalDistContext,
) -> dict[str, int]:
    params = inspect.signature(fn).parameters
    if "rank" in params and "world_size" in params:
        return {"rank": ctx.rank, "world_size": ctx.world_size}
    return {}


def nullable_float(val: Any) -> float | None:
    """Convert finite numerics to ``float`` and missing/NaN/Inf strictly to ``None`` (JSON ``null``)."""
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(device)


def _resolve_torch_dtype(dtype: str) -> tuple[str, torch.dtype]:
    d = (dtype or "float32").strip().lower()
    if d in ("fp32", "float32", "auto", "default"):
        return "float32", torch.float32
    if d in ("bf16", "bfloat16"):
        return "bfloat16", torch.bfloat16
    if d in ("fp16", "float16"):
        return "float16", torch.float16
    raise ValueError(f"Unsupported dtype {dtype!r}; expected float32, bfloat16, or float16")


def _precision_ctx(device: str, dtype_name: str):
    if dtype_name == "float32" and device.startswith("cuda"):
        return fp32_matmul_context(torch)
    return nullcontext()


def resolve_panmodal_checkpoint_dir(
    model_spec: str,
    *,
    model_root: Path | str | None = None,
) -> Path:
    """Resolve a model ID or explicit local checkpoint directory."""
    direct = Path(model_spec).expanduser()
    if direct.exists():
        return direct.resolve()
    key = model_spec.strip().lower()
    aliases = _MODEL_DIR_ALIASES.get(key, (model_spec,))
    roots: list[Path] = []
    if model_root is not None:
        roots.append(Path(model_root).expanduser())
    env_root = os.environ.get("PLM_MODEL_ROOT")
    if env_root:
        roots.append(Path(env_root).expanduser())
    roots.extend(DEFAULT_MODEL_ROOTS)
    for root in roots:
        if not root.is_dir():
            continue
        for alias in aliases:
            cand = root / alias
            if cand.exists():
                return cand.resolve()
    raise FileNotFoundError(
        f"Checkpoint for {model_spec!r} not found under {[str(r) for r in roots]} "
        f"(aliases={aliases}). Pass an explicit local directory or --model-root."
    )


# --------------------------------------------------------------------------- #
# 1. Strict 20-AA Statistical Summarizer & Pan-Modal b_ext Contrast Engine
# --------------------------------------------------------------------------- #


class _CalibrationBuffer:
    """Reservoir-capped buffer storing ``(logits_20, targets_20, weights)`` for Eq. (3b)."""

    def __init__(self, max_positions: int = 65_536, seed: int = 20261199) -> None:
        self.max_positions = max(1024, int(max_positions))
        self._rng = np.random.default_rng(int(seed))
        self._logits: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []
        self._weights: list[np.ndarray] = []

    def add(
        self,
        logits_20: np.ndarray,
        targets_20: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> None:
        z = np.asarray(logits_20, dtype=np.float32).reshape(-1, 20)
        y = np.asarray(targets_20, dtype=np.int64).reshape(-1)
        w = (
            np.ones(len(y), dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64).reshape(-1)
        )
        if len(y) == 0:
            return
        self._logits.append(z)
        self._targets.append(y)
        self._weights.append(w)

    def finalize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._logits:
            return (
                np.zeros((0, 20), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.float64),
            )
        z = np.concatenate(self._logits, axis=0)
        y = np.concatenate(self._targets, axis=0)
        w = np.concatenate(self._weights, axis=0)
        if len(y) > self.max_positions:
            idx = self._rng.choice(len(y), size=self.max_positions, replace=False)
            z, y, w = z[idx], y[idx], w[idx]
        return z, y, w


@dataclass
class ScoredSetResult:
    """Full scoring output for one condition on a fixed set of query sequences."""

    record_ids: list[str]
    seq_bits: list[float]
    seq_lengths: list[int]
    summary: dict[str, Any]
    seq_cal_bits: list[float] | None = None

    def public_summary(self) -> dict[str, Any]:
        return dict(self.summary)


def summarize_scored_sequences(
    seq_bits: Sequence[float],
    seq_lengths: Sequence[int],
    *,
    logits_20: np.ndarray | None = None,
    targets_20: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    h0_bits: float = H0_BITS,
) -> dict[str, Any]:
    """Compute residue-weighted mean bits/res, SE, and Eq. (3b) calibrated bits (strict ``null`` if absent)."""
    if not seq_bits:
        return {
            "n_sequences": 0,
            "n_residues": 0,
            "bits_per_res": None,
            "seq_mean_bits_per_res": None,
            "se_bits_per_res": None,
            "delta_h_bits_per_res": None,
            "calibrated_bits_per_res": None,
            "optimal_temperature": None,
            "delta_cal_bits": None,
        }
    b_arr = np.asarray(seq_bits, dtype=np.float64)
    l_arr = np.asarray(seq_lengths, dtype=np.float64)
    tot_res = float(l_arr.sum())
    w_mean = float(np.sum(b_arr * l_arr) / max(tot_res, 1.0))
    seq_mean = float(np.mean(b_arr))
    if len(b_arr) > 1:
        resid = l_arr * (b_arr - w_mean)
        n = float(len(b_arr))
        var_w = float((n / (n - 1.0)) * np.sum(resid**2) / (max(tot_res, 1.0) ** 2))
        se_w = math.sqrt(max(0.0, var_w))
    else:
        se_w = 0.0

    out: dict[str, Any] = {
        "n_sequences": int(len(b_arr)),
        "n_residues": int(tot_res),
        "bits_per_res": nullable_float(w_mean),
        "seq_mean_bits_per_res": nullable_float(seq_mean),
        "se_bits_per_res": nullable_float(se_w),
        "delta_h_bits_per_res": nullable_float(h0_bits - w_mean),
        "calibrated_bits_per_res": None,
        "optimal_temperature": None,
        "delta_cal_bits": None,
    }
    if logits_20 is not None and targets_20 is not None and len(targets_20) > 0:
        cal = compute_temperature_calibrated_bits(logits_20, targets_20, weights=weights)
        out["raw_calibration_check_bits_per_res"] = nullable_float(cal["raw_bits_per_res"])
        out["calibrated_bits_per_res"] = nullable_float(cal["calibrated_bits_per_res"])
        out["optimal_temperature"] = nullable_float(cal["optimal_temperature"])
        out["delta_cal_bits"] = nullable_float(cal["delta_cal_bits"])
    return out


def compute_paired_delta_se(
    base_seq_bits: Sequence[float],
    cond_seq_bits: Sequence[float],
    seq_lengths: Sequence[int],
) -> float | None:
    """Residue-weighted paired ratio-estimator SE of $d_i = h_{\\mathrm{base}, i} - h_{\\mathrm{cond}, i}$."""
    if len(base_seq_bits) != len(cond_seq_bits) or len(base_seq_bits) != len(seq_lengths):
        raise ValueError("Paired SE inputs must share identical lengths")
    if len(base_seq_bits) == 0:
        return None
    if len(base_seq_bits) == 1:
        return 0.0
    d_arr = np.asarray(base_seq_bits, dtype=np.float64) - np.asarray(cond_seq_bits, dtype=np.float64)
    l_arr = np.asarray(seq_lengths, dtype=np.float64)
    tot_res = float(l_arr.sum())
    d_mean = float(np.sum(d_arr * l_arr) / max(tot_res, 1.0))
    resid = l_arr * (d_arr - d_mean)
    n = float(len(d_arr))
    var_d = float((n / (n - 1.0)) * np.sum(resid**2) / (max(tot_res, 1.0) ** 2))
    return nullable_float(math.sqrt(max(0.0, var_d)))


def compute_panmodal_b_ext_contrast(
    cond: Mapping[str, Any] | ScoredSetResult,
    *,
    empty: Mapping[str, Any] | ScoredSetResult | None = None,
    shuffled: Mapping[str, Any] | ScoredSetResult | None = None,
    records: Sequence[Any] | None = None,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    h0_bits: float = H0_BITS,
) -> dict[str, Any]:
    """Compute unified raw + Eq. (3b) calibrated $b_{\\mathrm{ext}}^{\\mathrm{vs\\_empty}}$ and $b_{\\mathrm{ext}}^{\\mathrm{vs\\_shuf}}$.

    Strictly preserves ``None`` (JSON ``null``) whenever a baseline or Eq. (3b) calibration
    is missing — never proxy-fills ``Delta_cal`` or calibrated cross-entropy.
    """
    c_sum = cond.summary if isinstance(cond, ScoredSetResult) else cond
    e_sum = empty.summary if isinstance(empty, ScoredSetResult) else empty
    s_sum = shuffled.summary if isinstance(shuffled, ScoredSetResult) else shuffled

    h_cond_raw = nullable_float(c_sum.get("bits_per_res"))
    h_cond_cal = nullable_float(c_sum.get("calibrated_bits_per_res"))
    d_cal_cond = nullable_float(c_sum.get("delta_cal_bits"))
    t_opt_cond = nullable_float(c_sum.get("optimal_temperature"))

    h_empty_raw = nullable_float(e_sum.get("bits_per_res")) if e_sum is not None else None
    h_empty_cal = nullable_float(e_sum.get("calibrated_bits_per_res")) if e_sum is not None else None
    d_cal_empty = nullable_float(e_sum.get("delta_cal_bits")) if e_sum is not None else None
    t_opt_empty = nullable_float(e_sum.get("optimal_temperature")) if e_sum is not None else None

    h_shuf_raw = nullable_float(s_sum.get("bits_per_res")) if s_sum is not None else None
    h_shuf_cal = nullable_float(s_sum.get("calibrated_bits_per_res")) if s_sum is not None else None
    d_cal_shuf = nullable_float(s_sum.get("delta_cal_bits")) if s_sum is not None else None
    t_opt_shuf = nullable_float(s_sum.get("optimal_temperature")) if s_sum is not None else None

    b_empty_raw = (
        nullable_float(h_empty_raw - h_cond_raw)
        if (h_empty_raw is not None and h_cond_raw is not None)
        else None
    )
    b_empty_cal = (
        nullable_float(h_empty_cal - h_cond_cal)
        if (h_empty_cal is not None and h_cond_cal is not None)
        else None
    )
    b_shuf_raw = (
        nullable_float(h_shuf_raw - h_cond_raw)
        if (h_shuf_raw is not None and h_cond_raw is not None)
        else None
    )
    b_shuf_cal = (
        nullable_float(h_shuf_cal - h_cond_cal)
        if (h_shuf_cal is not None and h_cond_cal is not None)
        else None
    )
    prior_shift_raw = (
        nullable_float(h_empty_raw - h_shuf_raw)
        if (h_empty_raw is not None and h_shuf_raw is not None)
        else None
    )
    prior_shift_cal = (
        nullable_float(h_empty_cal - h_shuf_cal)
        if (h_empty_cal is not None and h_shuf_cal is not None)
        else None
    )

    se_vs_empty: float | None = None
    boot_block: dict[str, Any] = {}
    if isinstance(cond, ScoredSetResult) and isinstance(empty, ScoredSetResult):
        if cond.record_ids == empty.record_ids and len(cond.record_ids) > 0:
            se_vs_empty = compute_paired_delta_se(empty.seq_bits, cond.seq_bits, cond.seq_lengths)
            rec_objs = (
                list(records)
                if (records is not None and len(records) == len(cond.record_ids))
                else [{"record_id": rid} for rid in cond.record_ids]
            )
            w_arr = np.asarray(cond.seq_lengths, dtype=np.float64)
            c_tot = np.asarray(cond.seq_bits, dtype=np.float64) * w_arr
            e_tot = np.asarray(empty.seq_bits, dtype=np.float64) * w_arr
            c_cal_tot = (
                np.asarray(cond.seq_cal_bits, dtype=np.float64) * w_arr
                if cond.seq_cal_bits is not None
                else None
            )
            e_cal_tot = (
                np.asarray(empty.seq_cal_bits, dtype=np.float64) * w_arr
                if empty.seq_cal_bits is not None
                else None
            )
            b_emp = compute_paired_b_ext_with_bootstrap(
                rec_objs,
                c_tot,
                e_tot,
                w_arr,
                conditioned_cal_seq_bits=c_cal_tot,
                baseline_cal_seq_bits=e_cal_tot,
                h0_bits=h0_bits,
                n_draws=bootstrap_draws,
                seed=bootstrap_seed,
                seed_tag="panmodal_vs_empty",
            )
            boot_block["vs_empty"] = b_emp["bootstrap"]
            if "calibrated" in b_emp and "bootstrap" in b_emp["calibrated"]:
                boot_block["vs_empty_calibrated"] = b_emp["calibrated"]["bootstrap"]

    se_vs_shuf: float | None = None
    if isinstance(cond, ScoredSetResult) and isinstance(shuffled, ScoredSetResult):
        if cond.record_ids == shuffled.record_ids and len(cond.record_ids) > 0:
            se_vs_shuf = compute_paired_delta_se(shuffled.seq_bits, cond.seq_bits, cond.seq_lengths)
            rec_objs = (
                list(records)
                if (records is not None and len(records) == len(cond.record_ids))
                else [{"record_id": rid} for rid in cond.record_ids]
            )
            w_arr = np.asarray(cond.seq_lengths, dtype=np.float64)
            c_tot = np.asarray(cond.seq_bits, dtype=np.float64) * w_arr
            s_tot = np.asarray(shuffled.seq_bits, dtype=np.float64) * w_arr
            c_cal_tot = (
                np.asarray(cond.seq_cal_bits, dtype=np.float64) * w_arr
                if cond.seq_cal_bits is not None
                else None
            )
            s_cal_tot = (
                np.asarray(shuffled.seq_cal_bits, dtype=np.float64) * w_arr
                if shuffled.seq_cal_bits is not None
                else None
            )
            b_shf = compute_paired_b_ext_with_bootstrap(
                rec_objs,
                c_tot,
                s_tot,
                w_arr,
                conditioned_cal_seq_bits=c_cal_tot,
                baseline_cal_seq_bits=s_cal_tot,
                h0_bits=h0_bits,
                n_draws=bootstrap_draws,
                seed=bootstrap_seed,
                seed_tag="panmodal_vs_shuffled",
            )
            boot_block["vs_shuffled"] = b_shf["bootstrap"]
            if "calibrated" in b_shf and "bootstrap" in b_shf["calibrated"]:
                boot_block["vs_shuffled_calibrated"] = b_shf["calibrated"]["bootstrap"]

    total_exp_raw = nullable_float(h0_bits - h_cond_raw) if h_cond_raw is not None else None
    total_exp_cal = nullable_float(h0_bits - h_cond_cal) if h_cond_cal is not None else None

    out = {
        "H_0_bits": float(h0_bits),
        "n_sequences": int(c_sum.get("n_sequences", 0)),
        "n_residues": int(c_sum.get("n_residues", 0)),
        "H_cond_raw_bits_per_res": h_cond_raw,
        "H_cond_cal_bits_per_res": h_cond_cal,
        "Delta_cal_cond_bits": d_cal_cond,
        "T_opt_cond": t_opt_cond,
        "se_cond_bits_per_res": nullable_float(c_sum.get("se_bits_per_res")),
        "H_empty_raw_bits_per_res": h_empty_raw,
        "H_empty_cal_bits_per_res": h_empty_cal,
        "Delta_cal_empty_bits": d_cal_empty,
        "T_opt_empty": t_opt_empty,
        "H_shuf_raw_bits_per_res": h_shuf_raw,
        "H_shuf_cal_bits_per_res": h_shuf_cal,
        "Delta_cal_shuf_bits": d_cal_shuf,
        "T_opt_shuf": t_opt_shuf,
        "total_explained_raw_bits_per_res": total_exp_raw,
        "total_explained_cal_bits_per_res": total_exp_cal,
        "b_ext_vs_empty_raw_bits_per_res": b_empty_raw,
        "b_ext_vs_empty_cal_bits_per_res": b_empty_cal,
        "b_ext_vs_shuffled_raw_bits_per_res": b_shuf_raw,
        "b_ext_vs_shuffled_cal_bits_per_res": b_shuf_cal,
        "prior_shift_raw_bits_per_res": prior_shift_raw,
        "prior_shift_cal_bits_per_res": prior_shift_cal,
        "se_b_ext_vs_empty_bits_per_res": se_vs_empty,
        "se_b_ext_vs_shuffled_bits_per_res": se_vs_shuf,
    }
    if boot_block:
        out["bootstrap"] = boot_block
    return out


# --------------------------------------------------------------------------- #
# 2. Modality A — Homologous MSA Context (N_eff, Subsampling Ladder & Models)
# --------------------------------------------------------------------------- #


def compute_msa_neff(
    aligned_rows: Sequence[str],
    *,
    identity_threshold: float = NEFF_IDENTITY_THRESHOLD,
    chunk_size: int = 512,
) -> float:
    """Compute exact sequence-reweighted effective depth $N_{\\mathrm{eff}}$.

    $$N_{\\mathrm{eff}}(\\mathcal{M}) = \\sum_{m=1}^{M} \\frac{1}{|\\{m' : \\mathrm{id}(m, m') \\ge \\tau\\}|}$$

    where $\\mathrm{id}(m, m') = \\frac{1}{L} \\sum_{j=1}^{L} \\mathbb{I}[A_{m,j} = A_{m',j}]$
    over the $L$ query-aligned columns (standard plmc / MSA-Transformer convention, $\\tau = 0.80$).
    """
    m_rows = len(aligned_rows)
    if m_rows == 0:
        return 0.0
    if m_rows == 1:
        return 1.0
    seq_len = len(aligned_rows[0])
    if seq_len == 0:
        raise ValueError("MSA rows must be non-empty")
    for row in aligned_rows:
        if len(row) != seq_len:
            raise ValueError(f"Aligned MSA row length mismatch: {len(row)} != {seq_len}")

    # Encode ASCII bytes into (M, L) uint8 matrix and compute pairwise match counts in chunks.
    mat = np.frombuffer("".join(aligned_rows).encode("ascii"), dtype=np.uint8).reshape(m_rows, seq_len)
    min_matches = int(math.ceil(float(identity_threshold) * float(seq_len) - 1e-12))

    # One-hot / symbol-wise dot product is exact and fast even for M=2048, L=384.
    uniq_vals = np.unique(mat)
    # Build (M, L) match counts by chunking rows to keep peak RAM tiny.
    neighbor_counts = np.zeros(m_rows, dtype=np.int64)
    bs = max(1, int(chunk_size))
    if len(uniq_vals) <= 32 and seq_len <= 1024 and m_rows <= 4096:
        # Map unique bytes to compact indices [0..K-1] for vectorized equality checks.
        for start in range(0, m_rows, bs):
            stop = min(start + bs, m_rows)
            block = mat[start:stop]  # (B, L)
            matches = np.zeros((stop - start, m_rows), dtype=np.int32)
            for start_j in range(0, m_rows, bs):
                stop_j = min(start_j + bs, m_rows)
                eq = block[:, None, :] == mat[None, start_j:stop_j, :]
                matches[:, start_j:stop_j] = eq.sum(axis=2, dtype=np.int32)
            neighbor_counts[start:stop] = (matches >= min_matches).sum(axis=1, dtype=np.int64)
    else:
        for start in range(0, m_rows, bs):
            stop = min(start + bs, m_rows)
            block = mat[start:stop]
            for i_rel in range(stop - start):
                matches_i = (mat == block[i_rel]).sum(axis=1)
                neighbor_counts[start + i_rel] = int((matches_i >= min_matches).sum())

    # Every sequence matches itself (1 <= neighbor_counts <= m_rows), so sum(weights) >= 1.0
    # mathematically; clamp float64 rounding (e.g., 7 * (1/7) == 0.9999999999999999) to 1.0.
    weights = 1.0 / np.maximum(neighbor_counts.astype(np.float64), 1.0)
    return max(1.0, float(weights.sum()))


def assign_neff_stratum(neff: float) -> str:
    """Assign an MSA's $N_{\\mathrm{eff}}$ to its canonical stratum."""
    val = float(neff)
    if val < 1.0:
        raise ValueError(f"N_eff must be >= 1.0, got {neff}")
    for name, lo, hi in NATURAL_NEFF_STRATA:
        if val >= lo and (hi is None or val < hi):
            return name
    return "neff_ge_128"


def parse_a3m_or_fasta_msa(path: Path) -> tuple[str, list[str], list[str]]:
    """Parse an ``.a3m`` or aligned ``.fasta``/``.afa`` MSA into ``(query, aligned_homologs, raw_homologs)``.

    In A3M format, lowercase letters are insertions relative to the query (row 0) and are
    stripped when projecting onto query coordinates, while raw unaligned homolog sequences
    retain canonical AA20 letters with gaps stripped.
    """
    entries: list[tuple[str, str]] = []
    cur_hdr: str | None = None
    chunks: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_hdr is not None:
                    entries.append((cur_hdr, "".join(chunks)))
                cur_hdr = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
        if cur_hdr is not None:
            entries.append((cur_hdr, "".join(chunks)))

    if not entries:
        raise ValueError(f"Empty MSA file: {path}")

    raw_query = entries[0][1]
    # Query columns are uppercase non-gap positions in row 0.
    keep_cols = [idx for idx, ch in enumerate(raw_query) if ch.isupper() and ch != "-"]
    query = "".join(raw_query[idx] for idx in keep_cols)
    if not query or (set(query) - AA20_SET):
        raise ValueError(f"MSA query in {path} is not strict AA20 (len={len(query)})")

    is_a3m = path.suffix.lower() == ".a3m"
    aligned_homologs: list[str] = []
    raw_homologs: list[str] = []
    for _hdr, seq_raw in entries[1:]:
        if is_a3m:
            # Strip lowercase insertion characters so aligned row matches query coordinates.
            no_ins = "".join(ch for ch in seq_raw if not ch.islower())
        else:
            no_ins = seq_raw
        if len(no_ins) == len(raw_query):
            proj = "".join(no_ins[idx].upper() for idx in keep_cols)
        elif len(no_ins) == len(query):
            proj = no_ins.upper()
        else:
            clean_unaligned = "".join(ch for ch in seq_raw.upper() if ch in AA20_SET)
            if not clean_unaligned:
                continue
            proj = project_partner_to_query(query, clean_unaligned)
        # Sanitize any non-AA20 symbol in aligned row to gap '-'
        aligned_clean = "".join(ch if ch in AA20_SET else "-" for ch in proj)
        raw_clean = "".join(ch for ch in seq_raw.upper() if ch in AA20_SET)
        if not raw_clean:
            continue
        aligned_homologs.append(aligned_clean)
        raw_homologs.append(raw_clean)
    return query, aligned_homologs, raw_homologs


@dataclass(frozen=True)
class MSARecord:
    record_id: str
    sequence: str
    homologs_aligned: tuple[str, ...]
    homologs_raw: tuple[str, ...]
    neff_full: float
    natural_stratum: str
    split: str = ""
    sub_stratum: str = ""
    cath_t: str = ""
    cath_h: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "sequence": self.sequence,
            "seq_len": len(self.sequence),
            "seq_sha256": seq_sha256(self.sequence),
            "homologs_aligned": list(self.homologs_aligned),
            "homologs_raw": list(self.homologs_raw),
            "n_homologs": len(self.homologs_aligned),
            "neff_full": float(self.neff_full),
            "natural_stratum": self.natural_stratum,
            "split": self.split,
            "sub_stratum": self.sub_stratum,
            "cath_t": self.cath_t,
            "cath_h": self.cath_h,
        }


def load_msa_panel(
    source: Path | str,
    *,
    max_records: int = 0,
    max_homologs_per_query: int = 512,
    identity_threshold: float = NEFF_IDENTITY_THRESHOLD,
) -> list[MSARecord]:
    """Load an MSA panel from either a JSONL manifest or a directory of ``.a3m``/``.fasta`` files."""
    src = Path(source).expanduser().resolve()
    records: list[MSARecord] = []
    if src.is_file():
        with src.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                seq = str(row["sequence"]).strip().upper()
                if not seq or (set(seq) - AA20_SET):
                    continue
                al = tuple(str(x) for x in row.get("homologs_aligned", ())[:max_homologs_per_query])
                rw = tuple(str(x) for x in row.get("homologs_raw", ())[:max_homologs_per_query])
                if al and not rw:
                    rw = tuple("".join(c for c in s if c in AA20_SET) for s in al)
                if rw and not al:
                    al = tuple(project_partner_to_query(seq, s) for s in rw)
                neff = float(
                    row["neff_full"]
                    if row.get("neff_full") is not None
                    else compute_msa_neff([seq, *al], identity_threshold=identity_threshold)
                )
                records.append(
                    MSARecord(
                        record_id=str(row["record_id"]),
                        sequence=seq,
                        homologs_aligned=al,
                        homologs_raw=rw,
                        neff_full=neff,
                        natural_stratum=str(row.get("natural_stratum") or assign_neff_stratum(neff)),
                        split=str(row.get("split", "")),
                        sub_stratum=str(row.get("sub_stratum", "")),
                        cath_t=str(row.get("cath_t", "")),
                        cath_h=str(row.get("cath_h", "")),
                    )
                )
                if max_records > 0 and len(records) >= max_records:
                    break
        return records

    if src.is_dir():
        exts = {".a3m", ".afa", ".fasta", ".fas", ".faa"}
        files = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in exts)
        for fpath in files:
            query, al, rw = parse_a3m_or_fasta_msa(fpath)
            al = al[:max_homologs_per_query]
            rw = rw[:max_homologs_per_query]
            neff = compute_msa_neff([query, *al], identity_threshold=identity_threshold)
            records.append(
                MSARecord(
                    record_id=fpath.stem,
                    sequence=query,
                    homologs_aligned=tuple(al),
                    homologs_raw=tuple(rw),
                    neff_full=neff,
                    natural_stratum=assign_neff_stratum(neff),
                )
            )
            if max_records > 0 and len(records) >= max_records:
                break
        return records

    raise FileNotFoundError(f"MSA panel source not found: {src}")


def _project_query_msa_worker(
    args: tuple[str, tuple[str, ...], float],
) -> tuple[tuple[str, ...], float]:
    query_seq, raw_h, identity_threshold = args
    al_h = tuple(project_partner_to_query(query_seq, s) for s in raw_h)
    neff = compute_msa_neff([query_seq, *al_h], identity_threshold=identity_threshold)
    return al_h, neff


def build_msa_panel_with_diamond(
    queries: Sequence[AuditSequenceRecord | Paired3DRecord],
    *,
    diamond_bin: Path | str,
    diamond_db: Path | str,
    out_jsonl: Path | str,
    max_target_seqs: int = 256,
    evalue: float = 1e-3,
    min_pident: float = 20.0,
    max_pident: float = 99.5,
    threads: int = 8,
    identity_threshold: float = NEFF_IDENTITY_THRESHOLD,
) -> list[MSARecord]:
    """Retrieve UniRef homologs with DIAMOND, project onto query coordinates, and save JSONL panel."""
    dbin = Path(diamond_bin).expanduser().resolve()
    ddb = Path(diamond_db).expanduser().resolve()
    if not dbin.is_file():
        raise FileNotFoundError(f"DIAMOND binary not found: {dbin}")
    if not ddb.is_file():
        raise FileNotFoundError(f"DIAMOND database not found: {ddb}")

    q_by_id: dict[str, AuditSequenceRecord | Paired3DRecord] = {q.record_id: q for q in queries}
    hits_by_q: dict[str, list[tuple[float, str]]] = defaultdict(list)

    with tempfile.TemporaryDirectory(prefix="panmodal_msa_") as tmpdir:
        tmp = Path(tmpdir)
        q_faa = tmp / "queries.faa"
        out_tsv = tmp / "hits.tsv"
        with q_faa.open("w", encoding="utf-8") as fh:
            for q in queries:
                fh.write(f">{q.record_id}\n{q.sequence}\n")

        cmd = [
            str(dbin),
            "blastp",
            "--query",
            str(q_faa),
            "--db",
            str(ddb),
            "--out",
            str(out_tsv),
            "--outfmt",
            "6",
            "qseqid",
            "sseqid",
            "pident",
            "evalue",
            "bitscore",
            "full_sseq",
            "--max-target-seqs",
            str(int(max_target_seqs)),
            "--evalue",
            str(float(evalue)),
            "--threads",
            str(max(1, int(threads))),
            "--quiet",
        ]
        subprocess.run(cmd, check=True)

        seen_per_q: dict[str, set[str]] = defaultdict(set)
        with out_tsv.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 6:
                    continue
                qid, _sid, pident_s, _ev_s, bscore_s, raw_sseq = parts[:6]
                if qid not in q_by_id:
                    continue
                pident = float(pident_s)
                if pident < min_pident or pident > max_pident:
                    continue
                clean_s = "".join(ch for ch in raw_sseq.upper() if ch in AA20_SET)
                if len(clean_s) < 20 or len(clean_s) > 1024:
                    continue
                if clean_s == q_by_id[qid].sequence:
                    continue
                if clean_s in seen_per_q[qid]:
                    continue
                seen_per_q[qid].add(clean_s)
                hits_by_q[qid].append((float(bscore_s), clean_s))

    work_items: list[tuple[str, tuple[str, ...], float]] = []
    raw_by_idx: list[tuple[str, ...]] = []
    for q in queries:
        ranked = sorted(hits_by_q.get(q.record_id, ()), key=lambda x: -x[0])[:max_target_seqs]
        raw_h = tuple(s for _, s in ranked)
        raw_by_idx.append(raw_h)
        work_items.append((q.sequence, raw_h, identity_threshold))

    n_workers = max(1, int(threads))
    if n_workers > 1 and len(work_items) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(n_workers, len(work_items))) as pool:
            projected = list(pool.map(_project_query_msa_worker, work_items, chunksize=4))
    else:
        projected = [_project_query_msa_worker(item) for item in work_items]

    records: list[MSARecord] = []
    for q, raw_h, (al_h, neff) in zip(queries, raw_by_idx, projected):
        records.append(
            MSARecord(
                record_id=q.record_id,
                sequence=q.sequence,
                homologs_aligned=al_h,
                homologs_raw=raw_h,
                neff_full=neff,
                natural_stratum=assign_neff_stratum(neff),
                split=getattr(q, "split", "paired_3d_panel"),
                sub_stratum=getattr(q, "sub_stratum", getattr(q, "domain_group", "")),
                cath_t=getattr(q, "cath_t", ""),
                cath_h=getattr(q, "cath_h", ""),
            )
        )

    out_path = Path(out_jsonl).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")
    return records


def _stable_record_seed(record_id: str, base_seed: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{record_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0xFFFFFFFF


def subsample_msa_to_neff_bin(
    query: str,
    aligned_homologs: Sequence[str],
    raw_homologs: Sequence[str],
    *,
    target_lo: float,
    target_hi: float | None,
    max_rows: int = 256,
    seed: int = 20261129,
    identity_threshold: float = NEFF_IDENTITY_THRESHOLD,
) -> tuple[list[str], list[str], float] | None:
    """Deterministically subsample homologs to hit a controlled $N_{\\mathrm{eff}} \\in [\\text{lo}, \\text{hi})$ bin.

    Returns ``(sub_aligned_homologs, sub_raw_homologs, realized_neff)`` or ``None`` if the
    MSA does not reach ``target_lo`` within ``max_rows`` sequences.
    """
    if target_lo <= 1.0 and (target_hi is not None and target_hi <= 1.001):
        return [], [], 1.0
    n_avail = min(len(aligned_homologs), len(raw_homologs))
    if n_avail == 0:
        return None

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_avail).tolist()
    cap = max(1, min(int(max_rows) - 1, n_avail))
    ordered_al = [aligned_homologs[i] for i in perm[:cap]]
    ordered_rw = [raw_homologs[i] for i in perm[:cap]]

    full_neff = compute_msa_neff([query, *ordered_al], identity_threshold=identity_threshold)
    if full_neff < target_lo:
        return None
    if target_hi is None:
        return ordered_al, ordered_rw, full_neff

    # Binary search on prefix depth k in [1, cap] to land near geometric midpoint of [lo, hi).
    target_mid = math.sqrt(float(target_lo) * float(target_hi))
    lo_k, hi_k = 1, cap
    best_k: int | None = None
    best_neff: float = 1.0
    best_dist: float = float("inf")

    while lo_k <= hi_k:
        mid_k = (lo_k + hi_k) // 2
        cur_neff = compute_msa_neff([query, *ordered_al[:mid_k]], identity_threshold=identity_threshold)
        if target_lo <= cur_neff < target_hi:
            dist = abs(cur_neff - target_mid)
            if dist < best_dist:
                best_k = mid_k
                best_neff = cur_neff
                best_dist = dist
        if cur_neff < target_mid:
            lo_k = mid_k + 1
        else:
            hi_k = mid_k - 1

    if best_k is None:
        # Linear probe around the boundary in case a discrete jump skipped mid_k.
        for cand_k in range(max(1, lo_k - 4), min(cap, lo_k + 5)):
            cur_neff = compute_msa_neff([query, *ordered_al[:cand_k]], identity_threshold=identity_threshold)
            if target_lo <= cur_neff < target_hi:
                best_k = cand_k
                best_neff = cur_neff
                break
    if best_k is None:
        return None
    return ordered_al[:best_k], ordered_rw[:best_k], float(best_neff)


def _adapt_aligned_row_to_length(row: str, target_len: int) -> str:
    if len(row) == target_len:
        return row
    if len(row) > target_len:
        return row[:target_len]
    return row + ("-" * (target_len - len(row)))


def build_mismatched_msa_controls(
    records: Sequence[MSARecord],
    *,
    seed: int = 20261129,
) -> dict[str, tuple[list[str], list[str]]]:
    """Construct a deterministic non-homologous donor MSA pool for every query sequence.

    Pairs each query ``i`` with homologs from a different query ``j != i`` (preferring a
    disjoint ``cath_t`` fold when available), adapting aligned rows to ``len(query_i)`` for
    aligned-matrix models while preserving donor raw homolog sequences for causal models.
    """
    n = len(records)
    if n == 0:
        return {}
    rng = np.random.default_rng(int(seed))
    donor_pool_indices = [idx for idx, r in enumerate(records) if len(r.homologs_aligned) > 0]
    if not donor_pool_indices:
        return {r.record_id: ([], []) for r in records}

    out: dict[str, tuple[list[str], list[str]]] = {}
    for idx, rec in enumerate(records):
        disjoint = [
            j
            for j in donor_pool_indices
            if j != idx and (not rec.cath_t or not records[j].cath_t or records[j].cath_t != rec.cath_t)
        ]
        cands = disjoint if disjoint else [j for j in donor_pool_indices if j != idx]
        if not cands:
            # Degenerate single-record smoke case: permute columns of the homologs deterministically.
            al_shuf = []
            rw_shuf = []
            for h_al, h_rw in zip(rec.homologs_aligned, rec.homologs_raw):
                perm_c = rng.permutation(len(h_al))
                al_shuf.append("".join(h_al[c] for c in perm_c))
                perm_r = rng.permutation(len(h_rw))
                rw_shuf.append("".join(h_rw[c] for c in perm_r))
            out[rec.record_id] = (al_shuf, rw_shuf)
            continue
        donor_idx = int(cands[int(rng.integers(0, len(cands)))])
        donor = records[donor_idx]
        target_len = len(rec.sequence)
        al_adapted = [_adapt_aligned_row_to_length(row, target_len) for row in donor.homologs_aligned]
        rw_donor = list(donor.homologs_raw)
        out[rec.record_id] = (al_adapted, rw_donor)
    return out


class BaseMSABExtEvaluator:
    """Common strict-AA20 interface for MSA-conditioned $b_{\\mathrm{ext}}(Z)$ evaluators."""

    def __init__(
        self,
        *,
        model_id: str,
        family_kind: str,
        primary_readout: str,
        n_params_total: int,
        n_params_emb: int,
        n_params_non_emb: int,
        device: str,
        dtype: str,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.model_id = str(model_id)
        self.family_kind = str(family_kind)
        self.primary_readout = str(primary_readout)
        self.n_params_total = int(n_params_total)
        self.n_params_emb = int(n_params_emb)
        self.n_params_non_emb = int(n_params_non_emb)
        self.device = str(device)
        self.dtype = str(dtype)
        self.extra_metadata = dict(extra_metadata or {})

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "modality": "msa",
            "family_kind": self.family_kind,
            "primary_readout": self.primary_readout,
            "n_params_total": self.n_params_total,
            "n_params_emb": self.n_params_emb,
            "n_params_non_emb": self.n_params_non_emb,
            "device": self.device,
            "dtype": self.dtype,
            **self.extra_metadata,
        }

    def score_queries_with_msa(
        self,
        record_ids: Sequence[str],
        queries: Sequence[str],
        aligned_homologs_list: Sequence[Sequence[str]],
        raw_homologs_list: Sequence[Sequence[str]],
        *,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> ScoredSetResult:
        raise NotImplementedError


class MSATransformerBExtEvaluator(BaseMSABExtEvaluator):
    """Strict 20-AA masked-marginal evaluator for ``MSA-Transformer-100M`` on query row 0."""

    def __init__(
        self,
        adapter: Any,
        *,
        model_id: str = "msa-transformer-100m",
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        max_msa_depth: int = 64,
        batch_size: int = 8,
    ) -> None:
        pcounts = count_model_parameters(adapter.model)
        super().__init__(
            model_id=model_id,
            family_kind="msa_mlm",
            primary_readout="mlm_15",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            device=str(adapter.device),
            dtype=str(adapter.dtype),
            extra_metadata={
                "backend": getattr(adapter, "backend", "unknown"),
                "n_mlm15_draws": int(n_mlm15_draws),
                "max_msa_depth": int(max_msa_depth),
            },
        )
        self.adapter = adapter
        self.n_mlm15_draws = max(1, int(n_mlm15_draws))
        self.max_msa_depth = max(1, int(max_msa_depth))
        self.batch_size = max(1, int(batch_size))
        aa_ids = [int(adapter.aa_to_id[aa]) for aa in AA20]
        self._aa20_ids_t = torch.as_tensor(aa_ids, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def score_queries_with_msa(
        self,
        record_ids: Sequence[str],
        queries: Sequence[str],
        aligned_homologs_list: Sequence[Sequence[str]],
        raw_homologs_list: Sequence[Sequence[str]],
        *,
        col_align: bool = True,
        max_homologs: int | None = None,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> ScoredSetResult:
        del raw_homologs_list
        ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
        seq_lens: list[int] = [len(q) for q in queries]
        costs = [float(max(1, ln)) for ln in seq_lens]
        my_indices = lpt_partition_indices(costs, rank=ctx.rank, world_size=ctx.world_size)
        hom_cap = max(0, self.max_msa_depth - 1) if max_homologs is None else max(0, min(int(max_homologs), self.max_msa_depth - 1))

        local_rows: list[tuple[int, tuple[float, np.ndarray, np.ndarray, np.ndarray]]] = []
        with _precision_ctx(self.device, self.dtype):
            for seq_i in my_indices:
                query = queries[seq_i]
                al_homologs = aligned_homologs_list[seq_i]
                seq_len = len(query)
                selected_h = list(al_homologs)[:hom_cap]
                if not col_align and selected_h:
                    row_rng = np.random.default_rng(int(eval_seed) + 91_001 + int(seq_i))
                    selected_h = [
                        "".join(h_row[p] for p in row_rng.permutation(len(h_row)))
                        if len(h_row) > 1
                        else h_row
                        for h_row in selected_h
                    ]
                msa_rows = [query, *selected_h]
                base_tokens = self.adapter._encode_msa(msa_rows)  # (1, D, L + 1)
                draw_bits: list[float] = []
                seq_z_parts: list[np.ndarray] = []
                seq_y_parts: list[np.ndarray] = []
                seq_w_parts: list[np.ndarray] = []
                # Batch deterministic mask draws for this query together.
                for d_start in range(0, self.n_mlm15_draws, self.batch_size):
                    d_stop = min(d_start + self.batch_size, self.n_mlm15_draws)
                    b_cnt = d_stop - d_start
                    batch = base_tokens.repeat(b_cnt, 1, 1)  # (B, D, L + 1)
                    pos_list: list[np.ndarray] = []
                    for offset, draw_idx in enumerate(range(d_start, d_stop)):
                        mask = deterministic_fixed_rate_mask(
                            seq_i, seq_len, draw_idx=draw_idx, mask_rate=0.15, eval_seed=eval_seed + 100
                        )
                        pos = np.flatnonzero(mask)
                        pos_list.append(pos)
                        pos_t = torch.as_tensor(pos + 1, dtype=torch.long, device=self.device)
                        batch[offset, 0, pos_t] = self.adapter.mask_id
                    logits = self.adapter._forward_msa_logits(batch)  # (B, D, L + 1, V)
                    for offset, pos in enumerate(pos_list):
                        pos_t = torch.as_tensor(pos + 1, dtype=torch.long, device=self.device)
                        row0_logits = logits[offset, 0].index_select(0, pos_t)
                        z20 = aa20_restricted_logits(row0_logits, self._aa20_ids_t)
                        y_np = np.asarray([AA20_INDEX[query[int(p)]] for p in pos], dtype=np.int64)
                        y_t = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
                        ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                        draw_bits.append(float(ce_bits.mean().item()))
                        z_np = z20.detach().cpu().numpy()
                        w_site = np.full(
                            len(pos),
                            float(seq_len) / float(self.n_mlm15_draws * len(pos)),
                            dtype=np.float64,
                        )
                        seq_z_parts.append(z_np)
                        seq_y_parts.append(y_np)
                        seq_w_parts.append(w_site)
                    del logits
                local_rows.append(
                    (
                        seq_i,
                        (
                            float(np.mean(draw_bits)),
                            np.concatenate(seq_z_parts, axis=0),
                            np.concatenate(seq_y_parts, axis=0),
                            np.concatenate(seq_w_parts, axis=0),
                        ),
                    )
                )

        gathered = gather_indexed_objects(local_rows, is_distributed=ctx.is_distributed)
        seq_bits: list[float] = []
        per_seq_z: list[np.ndarray] = []
        per_seq_y: list[np.ndarray] = []
        cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 31)
        for _seq_i, (s_bit, s_z, s_y, s_w) in gathered:
            seq_bits.append(float(s_bit))
            per_seq_z.append(s_z)
            per_seq_y.append(s_y)
            cal.add(s_z, s_y, weights=s_w)

        z, y, w = cal.finalize()
        summary = summarize_scored_sequences(seq_bits, seq_lens, logits_20=z, targets_20=y, weights=w)
        summary["col_align"] = bool(col_align)
        opt_t = summary.get("optimal_temperature")
        seq_cal_bits: list[float] | None = None
        if opt_t is not None and math.isfinite(float(opt_t)) and per_seq_z:
            seq_cal_bits = [
                float(per_position_aa20_bits_at_temperature(zk, yk, float(opt_t)).mean())
                for zk, yk in zip(per_seq_z, per_seq_y)
            ]
        return ScoredSetResult(
            record_ids=list(record_ids),
            seq_bits=seq_bits,
            seq_lengths=seq_lens,
            summary=summary,
            seq_cal_bits=seq_cal_bits,
        )


class MultiSeqCausalBExtEvaluator(BaseMSABExtEvaluator):
    """Strict 20-AA exact autoregressive evaluator for ``Dayhoff-3B-MSA``, ``ProtGPT3-MSA``, & ``PoET``."""

    def __init__(
        self,
        *,
        model_id: str,
        model: nn.Module,
        aa20_ids: Sequence[int],
        bos_prefix_ids: Sequence[int],
        separator_ids: Sequence[int],
        aligned_bos_prefix_ids: Sequence[int] | None = None,
        aligned_separator_ids: Sequence[int] | None = None,
        gap_token_id: int | None = None,
        budget_tokens: int = 4096,
        device: str = "cpu",
        dtype: str = "float32",
        forward_fn: Any | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        pcounts = count_model_parameters(model)
        super().__init__(
            model_id=model_id,
            family_kind="multiseq_causal",
            primary_readout="ar_exact",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            device=str(device),
            dtype=str(dtype),
            extra_metadata={
                "n_non_embedding_params_total": pcounts["n_non_embedding_params_total"],
                "n_non_embedding_params_active": pcounts["n_non_embedding_params_active"],
                "budget_tokens": int(budget_tokens),
                "bos_prefix_ids": [int(x) for x in bos_prefix_ids],
                "separator_ids": [int(x) for x in separator_ids],
                "gap_token_id": int(gap_token_id) if gap_token_id is not None else None,
                **(dict(extra_metadata) if extra_metadata else {}),
            },
        )
        self.model = model
        self.aa20_ids = [int(x) for x in aa20_ids]
        self.aa_to_id = {aa: tid for aa, tid in zip(AA20, self.aa20_ids)}
        self.bos_prefix_ids = [int(x) for x in bos_prefix_ids]
        self.separator_ids = [int(x) for x in separator_ids]
        self.aligned_bos_prefix_ids = (
            [int(x) for x in aligned_bos_prefix_ids]
            if aligned_bos_prefix_ids is not None
            else list(self.bos_prefix_ids)
        )
        self.aligned_separator_ids = (
            [int(x) for x in aligned_separator_ids]
            if aligned_separator_ids is not None
            else list(self.separator_ids)
        )
        self.gap_token_id = int(gap_token_id) if gap_token_id is not None else None
        self.budget_tokens = int(budget_tokens)
        self._forward_fn = forward_fn
        self._aa20_ids_t = torch.as_tensor(self.aa20_ids, dtype=torch.long, device=self.device)

    def _forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._forward_fn is not None:
            return self._forward_fn(input_ids).float()
        out = self.model(input_ids=input_ids, use_cache=False)
        if isinstance(out, torch.Tensor):
            logits = out
        elif hasattr(out, "logits"):
            logits = out.logits
        else:
            logits = out[0]
        return logits.float()

    def _pack_homolog_prompt_and_query(
        self,
        query: str,
        raw_homologs: Sequence[str],
        *,
        aligned_homologs: Sequence[str] = (),
        col_align: bool = True,
        max_homologs: int | None = None,
        seq_idx: int = 0,
        eval_seed: int = 20261129,
    ) -> tuple[list[int], int, int, int]:
        """Pack ``bos_prefix + h_1 + sep + ... + h_k + sep + query`` inside ``budget_tokens``.

        - When ``col_align=True`` and ``gap_token_id`` is supported, encodes query-aligned
          homolog rows (preserving explicit ``'-'`` column gaps and aligned prefix tags).
        - When ``col_align=False``, encodes gap-stripped unaligned homologs (or, if the
          tokenizer lacks an explicit gap token, permutes residue order within each homolog
          to ablate positional correspondence while preserving marginal AA composition).
        """
        q_ids = [self.aa_to_id[aa] for aa in query]
        use_gapped_aligned = bool(col_align and self.gap_token_id is not None and len(aligned_homologs) > 0)
        prefix = list(self.aligned_bos_prefix_ids if use_gapped_aligned else self.bos_prefix_ids)
        sep = list(self.aligned_separator_ids if use_gapped_aligned else self.separator_ids)
        remaining = self.budget_tokens - len(prefix) - len(q_ids)
        if remaining < 0:
            raise ValueError(
                f"{self.model_id}: query length {len(q_ids)} exceeds budget_tokens={self.budget_tokens}"
            )
        k_used = 0
        if use_gapped_aligned:
            src_list = list(aligned_homologs)
            if max_homologs is not None:
                src_list = src_list[: max(0, int(max_homologs))]
            for h_al in src_list:
                toks = [
                    self.aa_to_id[ch] if ch in self.aa_to_id else int(self.gap_token_id)  # type: ignore[arg-type]
                    for ch in h_al
                    if (ch in self.aa_to_id or ch == "-")
                ]
                if not toks:
                    continue
                chunk = toks + sep
                if len(chunk) > remaining:
                    break
                prefix.extend(chunk)
                remaining -= len(chunk)
                k_used += 1
        else:
            src_list = list(raw_homologs)
            if not src_list and aligned_homologs:
                src_list = ["".join(c for c in h if c in self.aa_to_id) for h in aligned_homologs]
            if max_homologs is not None:
                src_list = src_list[: max(0, int(max_homologs))]
            row_rng = (
                np.random.default_rng(int(eval_seed) + 93_001 + int(seq_idx))
                if (not col_align and self.gap_token_id is None)
                else None
            )
            for h_seq in src_list:
                clean = [self.aa_to_id[ch] for ch in h_seq if ch in self.aa_to_id]
                if not clean:
                    continue
                if row_rng is not None and len(clean) > 1:
                    perm = row_rng.permutation(len(clean))
                    clean = [clean[p] for p in perm]
                chunk = clean + sep
                if len(chunk) > remaining:
                    break
                prefix.extend(chunk)
                remaining -= len(chunk)
                k_used += 1

        if use_gapped_aligned and len(q_ids) == len(query):
            full_ids = prefix + q_ids
        else:
            full_ids = prefix + q_ids
        q_start = len(prefix)
        q_end = len(prefix) + len(q_ids)
        return full_ids, q_start, q_end, k_used

    @torch.no_grad()
    def score_queries_with_msa(
        self,
        record_ids: Sequence[str],
        queries: Sequence[str],
        aligned_homologs_list: Sequence[Sequence[str]],
        raw_homologs_list: Sequence[Sequence[str]],
        *,
        col_align: bool = True,
        max_homologs: int | None = None,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> ScoredSetResult:
        ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
        costs = [float(max(1, len(q))) for q in queries]
        my_indices = lpt_partition_indices(costs, rank=ctx.rank, world_size=ctx.world_size)

        local_rows: list[tuple[int, tuple[float, int, int, np.ndarray, np.ndarray]]] = []
        with _precision_ctx(self.device, self.dtype):
            for seq_i in my_indices:
                query = queries[seq_i]
                al_homologs = aligned_homologs_list[seq_i]
                raw_homologs = raw_homologs_list[seq_i]
                full_ids, q_start, q_end, k_used = self._pack_homolog_prompt_and_query(
                    query,
                    raw_homologs,
                    aligned_homologs=al_homologs,
                    col_align=col_align,
                    max_homologs=max_homologs,
                    seq_idx=seq_i,
                    eval_seed=eval_seed,
                )
                if q_start == 0:
                    pred_start = 0
                    target_slice = query[1:]
                else:
                    pred_start = q_start - 1
                    target_slice = query
                pred_end = q_end - 1
                inp = torch.as_tensor([full_ids], dtype=torch.long, device=self.device)
                logits = self._forward_logits(inp)[0]  # (T, V)
                z20 = aa20_restricted_logits(logits[pred_start:pred_end], self._aa20_ids_t)
                y_np = np.asarray([AA20_INDEX[ch] for ch in target_slice], dtype=np.int64)
                y_t = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
                ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                z_np = z20.detach().cpu().numpy()
                local_rows.append(
                    (seq_i, (float(ce_bits.mean().item()), len(target_slice), int(k_used), z_np, y_np))
                )

        gathered = gather_indexed_objects(local_rows, is_distributed=ctx.is_distributed)
        seq_bits: list[float] = []
        seq_lens: list[int] = []
        k_packed_list: list[int] = []
        cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 37)
        per_seq_z: list[np.ndarray] = []
        per_seq_y: list[np.ndarray] = []
        for _seq_i, (s_bit, s_len, k_used, z_np, y_np) in gathered:
            seq_bits.append(float(s_bit))
            seq_lens.append(int(s_len))
            k_packed_list.append(int(k_used))
            per_seq_z.append(z_np)
            per_seq_y.append(y_np)
            cal.add(z_np, y_np)

        z, y, w = cal.finalize()
        summary = summarize_scored_sequences(seq_bits, seq_lens, logits_20=z, targets_20=y, weights=w)
        summary["mean_homologs_packed"] = nullable_float(float(np.mean(k_packed_list))) if k_packed_list else 0.0
        summary["col_align"] = bool(col_align)
        summary["supports_explicit_gap_token"] = bool(self.gap_token_id is not None)
        opt_t = summary.get("optimal_temperature")
        seq_cal_bits: list[float] | None = None
        if opt_t is not None and math.isfinite(float(opt_t)) and per_seq_z:
            seq_cal_bits = [
                float(per_position_aa20_bits_at_temperature(zk, yk, float(opt_t)).mean())
                for zk, yk in zip(per_seq_z, per_seq_y)
            ]
        return ScoredSetResult(
            record_ids=list(record_ids),
            seq_bits=seq_bits,
            seq_lengths=seq_lens,
            summary=summary,
            seq_cal_bits=seq_cal_bits,
        )


def evaluate_msa_depth_sweep_panel(
    evaluator: BaseMSABExtEvaluator,
    records: Sequence[MSARecord],
    *,
    depths: Sequence[int] = MSA_DEPTH_SWEEP,
    eval_seed: int = 20261129,
    max_calibration_positions: int = 65_536,
    identity_threshold: float = NEFF_IDENTITY_THRESHOLD,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate MSA context across $D \\in \\{0, 1, 4, 16, 64\\}$ for ``empty (M=1)``, ``col_align=on``, ``col_align=off``, and ``shuffled_cross_family``."""
    if not records:
        return {"n_queries": 0, "depths": {}}

    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    dist_kw = _panmodal_optional_dist_kwargs(evaluator.score_queries_with_msa, ctx)
    mismatched_pool = build_mismatched_msa_controls(records, seed=eval_seed + 501)
    rec_ids = [r.record_id for r in records]
    queries = [r.sequence for r in records]

    empty_res = evaluator.score_queries_with_msa(
        rec_ids,
        queries,
        [() for _ in records],
        [() for _ in records],
        col_align=True,
        max_homologs=0,
        eval_seed=eval_seed,
        max_calibration_positions=max_calibration_positions,
        **dist_kw,
    )

    by_depth: dict[str, Any] = {}
    for d_raw in depths:
        d = int(d_raw)
        d_key = f"D_{d}"
        if d <= 0:
            by_depth[d_key] = {
                "depth_D": 0,
                "total_rows_M": 1,
                "mean_realized_homologs": 0.0,
                "mean_realized_neff": 1.0,
                "empty_query_only": empty_res.public_summary(),
                "aligned_col_align_on": compute_panmodal_b_ext_contrast(
                    empty_res,
                    empty=empty_res,
                    shuffled=empty_res,
                    records=records,
                    bootstrap_draws=bootstrap_draws,
                    bootstrap_seed=bootstrap_seed,
                ),
            }
            continue

        al_d = [list(r.homologs_aligned[:d]) for r in records]
        rw_d = [list(r.homologs_raw[:d]) for r in records]
        shuf_al_d = [mismatched_pool[r.record_id][0][: len(al)] for r, al in zip(records, al_d)]
        shuf_rw_d = [mismatched_pool[r.record_id][1][: len(rw)] for r, rw in zip(records, rw_d)]
        neffs_d = [
            compute_msa_neff([r.sequence, *al], identity_threshold=identity_threshold)
            for r, al in zip(records, al_d)
        ]

        aligned_res = evaluator.score_queries_with_msa(
            rec_ids,
            queries,
            al_d,
            rw_d,
            col_align=True,
            max_homologs=d,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            **dist_kw,
        )
        col_off_res = evaluator.score_queries_with_msa(
            rec_ids,
            queries,
            al_d,
            rw_d,
            col_align=False,
            max_homologs=d,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            **dist_kw,
        )
        shuf_res = evaluator.score_queries_with_msa(
            rec_ids,
            queries,
            shuf_al_d,
            shuf_rw_d,
            col_align=True,
            max_homologs=d,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            **dist_kw,
        )

        aligned_contrast = compute_panmodal_b_ext_contrast(
            aligned_res,
            empty=empty_res,
            shuffled=shuf_res,
            records=records,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=bootstrap_seed,
        )
        col_off_contrast = compute_panmodal_b_ext_contrast(
            col_off_res,
            empty=empty_res,
            shuffled=shuf_res,
            records=records,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=bootstrap_seed,
        )
        # Direct paired contrast isolating pure column-alignment gain: H(col_align=off) - H(col_align=on)
        align_gain_contrast = compute_panmodal_b_ext_contrast(
            aligned_res,
            empty=col_off_res,
            shuffled=shuf_res,
            records=records,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=bootstrap_seed,
        )
        by_depth[d_key] = {
            "depth_D": d,
            "total_rows_M": d + 1,
            "mean_realized_homologs": float(np.mean([len(x) for x in al_d])),
            "mean_realized_neff": float(np.mean(neffs_d)),
            "median_realized_neff": float(np.median(neffs_d)),
            "empty_query_only": empty_res.public_summary(),
            "aligned_col_align_on": aligned_contrast,
            "unaligned_col_align_off": col_off_contrast,
            "shuffled_cross_family_msa": shuf_res.public_summary(),
            "col_align_on_vs_off_gain": align_gain_contrast,
        }

    return {
        "n_queries": len(records),
        "depths_evaluated": [int(d) for d in depths],
        "empty_M1_baseline": empty_res.public_summary(),
        "by_depth": by_depth,
    }


def evaluate_msa_b_ext_panel(
    evaluator: BaseMSABExtEvaluator,
    records: Sequence[MSARecord],
    *,
    eval_natural_strata: bool = True,
    eval_controlled_ladder: bool = True,
    max_msa_rows: int = 256,
    eval_seed: int = 20261129,
    max_calibration_positions: int = 65_536,
    identity_threshold: float = NEFF_IDENTITY_THRESHOLD,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Run complete Modality A MSA $b_{\\mathrm{ext}}(Z)$ audit (natural strata + controlled $N_{\\mathrm{eff}}$ ladder)."""
    if not records:
        raise ValueError("Cannot evaluate MSA b_ext on an empty record list")

    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    dist_kw = _panmodal_optional_dist_kwargs(evaluator.score_queries_with_msa, ctx)
    mismatched_pool = build_mismatched_msa_controls(records, seed=eval_seed + 501)

    # 1. Single-sequence query-only baseline (N_eff = 1, Z = \varnothing) computed ONCE for all queries.
    rec_ids = [r.record_id for r in records]
    queries = [r.sequence for r in records]
    empty_res = evaluator.score_queries_with_msa(
        rec_ids,
        queries,
        [() for _ in records],
        [() for _ in records],
        eval_seed=eval_seed,
        max_calibration_positions=max_calibration_positions,
        **dist_kw,
    )
    empty_bits_by_id = dict(zip(empty_res.record_ids, empty_res.seq_bits))
    empty_len_by_id = dict(zip(empty_res.record_ids, empty_res.seq_lengths))

    report: dict[str, Any] = {
        "n_queries_total": len(records),
        "neff_identity_threshold": float(identity_threshold),
        "query_only_baseline_all": empty_res.public_summary(),
    }

    # 2. Natural holdout N_eff strata (full available MSA per query vs empty vs matched-depth shuffled).
    if eval_natural_strata:
        natural_out: dict[str, Any] = {}
        # Group indices by natural_stratum plus "overall_with_homologs" (neff > 1.0001) and "overall_all".
        groups: dict[str, list[MSARecord]] = {"overall_all": list(records)}
        with_hom = [r for r in records if len(r.homologs_aligned) > 0]
        if with_hom:
            groups["overall_with_homologs"] = with_hom
        by_nat: dict[str, list[MSARecord]] = defaultdict(list)
        for r in records:
            by_nat[r.natural_stratum].append(r)
        for s_name, _lo, _hi in NATURAL_NEFF_STRATA:
            if by_nat.get(s_name):
                groups[s_name] = by_nat[s_name]

        for g_name, g_recs in groups.items():
            g_ids = [r.record_id for r in g_recs]
            g_qs = [r.sequence for r in g_recs]
            g_al = [list(r.homologs_aligned[: max(0, max_msa_rows - 1)]) for r in g_recs]
            g_rw = [list(r.homologs_raw[: max(0, max_msa_rows - 1)]) for r in g_recs]
            g_shuf_al = [mismatched_pool[r.record_id][0][: len(al)] for r, al in zip(g_recs, g_al)]
            g_shuf_rw = [mismatched_pool[r.record_id][1][: len(rw)] for r, rw in zip(g_recs, g_rw)]

            cond_res = evaluator.score_queries_with_msa(
                g_ids,
                g_qs,
                g_al,
                g_rw,
                eval_seed=eval_seed,
                max_calibration_positions=max_calibration_positions,
                **dist_kw,
            )
            shuf_res = evaluator.score_queries_with_msa(
                g_ids,
                g_qs,
                g_shuf_al,
                g_shuf_rw,
                eval_seed=eval_seed,
                max_calibration_positions=max_calibration_positions,
                **dist_kw,
            )
            # Re-score empty strictly on g_recs so Eq. (3b) calibration matches the exact stratum subset!
            emp_sub = evaluator.score_queries_with_msa(
                g_ids,
                g_qs,
                [() for _ in g_recs],
                [() for _ in g_recs],
                eval_seed=eval_seed,
                max_calibration_positions=max_calibration_positions,
                **dist_kw,
            )
            contrast = compute_panmodal_b_ext_contrast(cond_res, empty=emp_sub, shuffled=shuf_res)
            contrast["mean_neff"] = nullable_float(float(np.mean([r.neff_full for r in g_recs])))
            contrast["median_neff"] = nullable_float(float(np.median([r.neff_full for r in g_recs])))
            contrast["mean_homolog_count"] = nullable_float(float(np.mean([len(al) for al in g_al])))
            natural_out[g_name] = contrast
        report["natural_neff_strata"] = natural_out

    # 3. Controlled subsampled N_eff ladder (exact subsampling to [2,8), [8,32), [32,128), >=128).
    if eval_controlled_ladder:
        ladder_out: dict[str, Any] = {}
        # Rung 0: N_eff == 1 query-only baseline
        ladder_out["neff_1_query_only"] = {
            **compute_panmodal_b_ext_contrast(empty_res, empty=empty_res, shuffled=empty_res),
            "target_neff_range": [1.0, 1.0],
            "mean_realized_neff": 1.0,
            "median_realized_neff": 1.0,
            "mean_homolog_count": 0.0,
        }
        for bin_name, lo, hi in NEFF_LADDER_BINS:
            if bin_name == "neff_1_query_only":
                continue
            sub_ids: list[str] = []
            sub_qs: list[str] = []
            sub_al: list[list[str]] = []
            sub_rw: list[list[str]] = []
            sub_shuf_al: list[list[str]] = []
            sub_shuf_rw: list[list[str]] = []
            realized_neffs: list[float] = []

            for r in records:
                r_seed = _stable_record_seed(f"{r.record_id}:{bin_name}", eval_seed)
                sampled = subsample_msa_to_neff_bin(
                    r.sequence,
                    r.homologs_aligned,
                    r.homologs_raw,
                    target_lo=lo,
                    target_hi=hi,
                    max_rows=max_msa_rows,
                    seed=r_seed,
                    identity_threshold=identity_threshold,
                )
                if sampled is None:
                    continue
                s_al, s_rw, r_neff = sampled
                sub_ids.append(r.record_id)
                sub_qs.append(r.sequence)
                sub_al.append(s_al)
                sub_rw.append(s_rw)
                sub_shuf_al.append(mismatched_pool[r.record_id][0][: len(s_al)])
                sub_shuf_rw.append(mismatched_pool[r.record_id][1][: len(s_rw)])
                realized_neffs.append(r_neff)

            if not sub_ids:
                ladder_out[bin_name] = {
                    "n_sequences": 0,
                    "n_residues": 0,
                    "target_neff_range": [lo, hi],
                    "status": "no_queries_reaching_neff_bin",
                }
                continue

            cond_res = evaluator.score_queries_with_msa(
                sub_ids,
                sub_qs,
                sub_al,
                sub_rw,
                eval_seed=eval_seed,
                max_calibration_positions=max_calibration_positions,
                **dist_kw,
            )
            shuf_res = evaluator.score_queries_with_msa(
                sub_ids,
                sub_qs,
                sub_shuf_al,
                sub_shuf_rw,
                eval_seed=eval_seed,
                max_calibration_positions=max_calibration_positions,
                **dist_kw,
            )
            emp_sub = evaluator.score_queries_with_msa(
                sub_ids,
                sub_qs,
                [() for _ in sub_ids],
                [() for _ in sub_ids],
                eval_seed=eval_seed,
                max_calibration_positions=max_calibration_positions,
                **dist_kw,
            )
            contrast = compute_panmodal_b_ext_contrast(cond_res, empty=emp_sub, shuffled=shuf_res)
            contrast["target_neff_range"] = [lo, hi]
            contrast["mean_realized_neff"] = nullable_float(float(np.mean(realized_neffs)))
            contrast["median_realized_neff"] = nullable_float(float(np.median(realized_neffs)))
            contrast["mean_homolog_count"] = nullable_float(float(np.mean([len(x) for x in sub_al])))
            contrast["paired_empty_ref_check_bits"] = nullable_float(
                float(
                    np.average(
                        [empty_bits_by_id[rid] for rid in sub_ids],
                        weights=[empty_len_by_id[rid] for rid in sub_ids],
                    )
                )
            )
            ladder_out[bin_name] = contrast
        report["controlled_neff_ladder"] = ladder_out

    report["depth_sweep_col_align"] = evaluate_msa_depth_sweep_panel(
        evaluator,
        records,
        depths=MSA_DEPTH_SWEEP,
        eval_seed=eval_seed,
        max_calibration_positions=max_calibration_positions,
        identity_threshold=identity_threshold,
        rank=ctx.rank,
        world_size=ctx.world_size,
    )
    return report


# --------------------------------------------------------------------------- #
# 3. Modality B — Environmental (T_opt) & Functional (EC / GO) Tag Context
# --------------------------------------------------------------------------- #


def assign_thermal_regime(t_opt_celsius: float) -> str:
    """Map quantitative optimal temperature $T_{\\mathrm{opt}}$ (°C) into 4 canonical thermal regimes."""
    t = float(t_opt_celsius)
    if t < 20.0:
        return "psychrophilic"
    if t < 45.0:
        return "mesophilic"
    if t < 75.0:
        return "thermophilic"
    return "hyperthermophilic"


@dataclass(frozen=True)
class TagConditionRecord:
    record_id: str
    sequence: str
    tag_modality: str  # "env_topt_tag" | "func_ec_tag" | "func_go_text_tag"
    tag_value: str
    tag_stratum: str
    tag_shuffled_value: str
    t_opt_celsius: float | None = None
    ec_number: str = ""
    organism: str = ""
    created_date: str = ""
    accession: str = ""
    panel_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _choose_extreme_opposite_topt_tags(
    records_raw: Sequence[dict[str, Any]],
    *,
    seed: int = 20261129,
) -> list[str]:
    """Assign each protein a mismatched $T_{\\mathrm{opt}}$ tag from an extreme opposite thermal regime."""
    rng = np.random.default_rng(int(seed))
    by_regime: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records_raw:
        by_regime[str(r["tag_stratum"])].append(r)

    opposite_pref: dict[str, tuple[str, ...]] = {
        "psychrophilic": ("hyperthermophilic", "thermophilic", "mesophilic"),
        "mesophilic": ("hyperthermophilic", "psychrophilic", "thermophilic"),
        "thermophilic": ("psychrophilic", "mesophilic", "hyperthermophilic"),
        "hyperthermophilic": ("psychrophilic", "mesophilic", "thermophilic"),
    }
    shuffled: list[str] = []
    for idx, r in enumerate(records_raw):
        reg = str(r["tag_stratum"])
        chosen_pool: list[dict[str, Any]] = []
        for opp in opposite_pref.get(reg, THERMAL_REGIME_ORDER):
            if by_regime.get(opp):
                chosen_pool = by_regime[opp]
                break
        if not chosen_pool:
            chosen_pool = [x for j, x in enumerate(records_raw) if j != idx]
        if chosen_pool:
            donor = chosen_pool[int(rng.integers(0, len(chosen_pool)))]
            shuffled.append(str(donor["tag_value"]))
        else:
            # Fallback for single-record unit test: flip cold <-> hot explicitly
            t_cur = float(r.get("t_opt_celsius") or 37.0)
            t_opp = 85.0 if t_cur < 45.0 else 10.0
            opp_reg = assign_thermal_regime(t_opp)
            shuffled.append(f"{opp_reg} ({t_opp:.1f} C)")
    return shuffled


def extract_swissprot_topt_panel(
    sprot_xml_gz: Path | str,
    *,
    excluded_seq_hashes: set[str] | frozenset[str] = frozenset(),
    min_len: int = 50,
    max_len: int = 384,
    max_per_regime: int = 128,
    min_created_date: str = "",
    seed: int = 20261129,
) -> list[TagConditionRecord]:
    """Stream ``uniprot_sprot.xml.gz`` to build a decontaminated quantitative $T_{\\mathrm{opt}}$ panel."""
    xml_path = Path(sprot_xml_gz).expanduser().resolve()
    if not xml_path.is_file():
        raise FileNotFoundError(f"Swiss-Prot XML not found: {xml_path}")

    raw_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set(excluded_seq_hashes)

    # Fast line-oriented XML parser (avoids loading 9 GB uncompressed XML into RAM).
    in_entry = False
    in_temp = False
    in_seq = False
    in_org = False
    created = ""
    primary_acc = ""
    organism = ""
    topt_val: float | None = None
    seq_chunks: list[str] = []

    created_re = re.compile(r'<entry\b[^>]*created="(\d{4}-\d{2}-\d{2})"')
    acc_re = re.compile(r"<accession>([^<]+)</accession>")
    org_re = re.compile(r'<name type="scientific">([^<]+)</name>')

    def _flush_entry() -> None:
        nonlocal created, primary_acc, organism, topt_val, seq_chunks
        if topt_val is None or not primary_acc or not seq_chunks:
            return
        if min_created_date and created and created < min_created_date:
            return
        seq = "".join(seq_chunks).strip().upper()
        if not is_valid_aa20(seq, min_len=min_len, max_len=max_len):
            return
        sh = seq_sha256(seq)
        if sh in seen_hashes:
            return
        seen_hashes.add(sh)
        regime = assign_thermal_regime(topt_val)
        tag_val = f"{regime} ({topt_val:.1f} C)"
        raw_rows.append(
            {
                "record_id": f"sprot_topt_{primary_acc}",
                "sequence": seq,
                "tag_modality": "env_topt_tag",
                "tag_value": tag_val,
                "tag_stratum": regime,
                "t_opt_celsius": float(topt_val),
                "organism": organism,
                "created_date": created,
                "accession": primary_acc,
                "panel_source": "swissprot_temperatureDependence_decontaminated",
            }
        )

    opener = gzip.open if xml_path.suffix == ".gz" else open
    with opener(xml_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "<entry " in line:
                in_entry = True
                in_temp = False
                in_seq = False
                in_org = False
                m_c = created_re.search(line)
                created = m_c.group(1) if m_c else ""
                primary_acc = ""
                organism = ""
                topt_val = None
                seq_chunks = []
            elif not in_entry:
                continue
            elif "</entry>" in line:
                _flush_entry()
                in_entry = False
            elif not primary_acc and "<accession>" in line:
                m_a = acc_re.search(line)
                if m_a:
                    primary_acc = m_a.group(1).strip()
            elif "<organism" in line:
                in_org = True
            elif "</organism>" in line:
                in_org = False
            elif in_org and not organism and 'type="scientific"' in line:
                m_o = org_re.search(line)
                if m_o:
                    organism = m_o.group(1).strip()
            elif "<temperatureDependence>" in line:
                in_temp = True
            elif "</temperatureDependence>" in line:
                in_temp = False
            elif in_temp and topt_val is None:
                m_t = _TOPT_RANGE_RE.search(line)
                if m_t:
                    lo_t = float(m_t.group(1))
                    hi_t = float(m_t.group(2)) if m_t.group(2) is not None else lo_t
                    cand_t = 0.5 * (lo_t + hi_t)
                    if -10.0 <= cand_t <= 125.0:
                        topt_val = cand_t
            elif "<sequence " in line:
                in_seq = True
                after = line.split(">", 1)[1]
                if "</sequence>" in after:
                    seq_chunks.append(after.split("</sequence>", 1)[0].strip())
                    in_seq = False
                else:
                    seq_chunks.append(after.strip())
            elif in_seq:
                if "</sequence>" in line:
                    seq_chunks.append(line.split("</sequence>", 1)[0].strip())
                    in_seq = False
                else:
                    seq_chunks.append(line.strip())

    # Balanced deterministic subsampling across the 4 thermal regimes.
    rng = np.random.default_rng(int(seed))
    by_reg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        by_reg[row["tag_stratum"]].append(row)

    selected: list[dict[str, Any]] = []
    for reg in THERMAL_REGIME_ORDER:
        bucket = sorted(by_reg.get(reg, ()), key=lambda x: x["record_id"])
        if max_per_regime > 0 and len(bucket) > max_per_regime:
            idx = sorted(rng.choice(len(bucket), size=max_per_regime, replace=False).tolist())
            bucket = [bucket[i] for i in idx]
        selected.extend(bucket)

    shuffled_vals = _choose_extreme_opposite_topt_tags(selected, seed=seed + 11)
    return [
        TagConditionRecord(
            record_id=r["record_id"],
            sequence=r["sequence"],
            tag_modality="env_topt_tag",
            tag_value=r["tag_value"],
            tag_stratum=r["tag_stratum"],
            tag_shuffled_value=shuf,
            t_opt_celsius=r["t_opt_celsius"],
            organism=r["organism"],
            created_date=r["created_date"],
            accession=r["accession"],
            panel_source=r["panel_source"],
        )
        for r, shuf in zip(selected, shuffled_vals)
    ]


def extract_ec_tag_panel(
    ec_fasta: Path | str,
    *,
    bundle_records: Sequence[AuditSequenceRecord] | None = None,
    excluded_seq_hashes: set[str] | frozenset[str] = frozenset(),
    min_len: int = 50,
    max_len: int = 384,
    max_records: int = 512,
    seed: int = 20261129,
) -> list[TagConditionRecord]:
    """Build an EC-tag conditioning panel from ``ec_labeled_swissprot.fasta`` (and optional bundle overlap)."""
    fpath = Path(ec_fasta).expanduser().resolve()
    if not fpath.is_file():
        raise FileNotFoundError(f"EC FASTA not found: {fpath}")

    bundle_by_acc = {r.accession: r for r in (bundle_records or ()) if r.accession}
    bundle_by_hash = {r.seq_sha256: r for r in (bundle_records or ())}

    matched_rows: list[dict[str, Any]] = []
    extra_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    cur_acc = ""
    cur_ec = ""
    chunks: list[str] = []

    def _flush() -> None:
        if not cur_acc or not cur_ec or not chunks:
            return
        raw_line = "".join(chunks).strip()
        if "<start>" in raw_line:
            seq = raw_line.split("<start>", 1)[1].split("<end>", 1)[0].strip().upper()
        else:
            seq = raw_line.upper()
        if not is_valid_aa20(seq, min_len=min_len, max_len=max_len):
            return
        sh = seq_sha256(seq)
        if sh in seen_hashes:
            return
        top_ec = f"EC_{cur_ec.split('.', 1)[0]}"
        b_rec = bundle_by_acc.get(cur_acc) or bundle_by_hash.get(sh)
        if b_rec is not None:
            seen_hashes.add(sh)
            matched_rows.append(
                {
                    "record_id": b_rec.record_id,
                    "sequence": seq,
                    "ec_number": cur_ec,
                    "tag_stratum": top_ec,
                    "accession": cur_acc,
                    "created_date": b_rec.created_date,
                    "panel_source": f"open_audit_bundle_{b_rec.split}",
                }
            )
        elif sh not in excluded_seq_hashes:
            seen_hashes.add(sh)
            extra_rows.append(
                {
                    "record_id": f"ec_holdout_{cur_acc}",
                    "sequence": seq,
                    "ec_number": cur_ec,
                    "tag_stratum": top_ec,
                    "accession": cur_acc,
                    "created_date": "",
                    "panel_source": "ec_labeled_swissprot_nonoverlap",
                }
            )

    with fpath.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                _flush()
                hdr = line[1:].strip()
                parts = hdr.split("|")
                cur_acc = parts[0].strip()
                cur_ec = parts[1].strip() if len(parts) >= 2 else ""
                chunks = []
            else:
                chunks.append(line)
        _flush()

    rng = np.random.default_rng(int(seed))
    selected = list(matched_rows)
    if max_records > 0 and len(selected) < max_records and extra_rows:
        need = max_records - len(selected)
        extra_sorted = sorted(extra_rows, key=lambda x: x["record_id"])
        if len(extra_sorted) > need:
            idx = sorted(rng.choice(len(extra_sorted), size=need, replace=False).tolist())
            selected.extend(extra_sorted[i] for i in idx)
        else:
            selected.extend(extra_sorted)
    elif max_records > 0 and len(selected) > max_records:
        selected = selected[:max_records]

    # Deterministic cross-top-EC-class derangement for Z_shuf.
    ecs_by_top: dict[str, list[str]] = defaultdict(list)
    for r in selected:
        ecs_by_top[r["tag_stratum"]].append(r["ec_number"])
    all_tops = sorted(ecs_by_top.keys())

    out: list[TagConditionRecord] = []
    for r in selected:
        other_tops = [t for t in all_tops if t != r["tag_stratum"]]
        if other_tops:
            pick_top = other_tops[int(rng.integers(0, len(other_tops)))]
            pool = ecs_by_top[pick_top]
            shuf_ec = pool[int(rng.integers(0, len(pool)))]
        else:
            other_ecs = [x["ec_number"] for x in selected if x["ec_number"] != r["ec_number"]]
            shuf_ec = other_ecs[int(rng.integers(0, len(other_ecs)))] if other_ecs else "7.6.2.1"
        out.append(
            TagConditionRecord(
                record_id=r["record_id"],
                sequence=r["sequence"],
                tag_modality="func_ec_tag",
                tag_value=r["ec_number"],
                tag_stratum=r["tag_stratum"],
                tag_shuffled_value=shuf_ec,
                ec_number=r["ec_number"],
                created_date=r["created_date"],
                accession=r["accession"],
                panel_source=r["panel_source"],
            )
        )
    return out


def extract_swissprot_go_function_panel(
    sprot_xml_gz: Path | str,
    *,
    bundle_records: Sequence[AuditSequenceRecord] | None = None,
    excluded_seq_hashes: set[str] | frozenset[str] = frozenset(),
    min_len: int = 50,
    max_len: int = 384,
    max_records: int = 256,
    seed: int = 20261129,
) -> list[TagConditionRecord]:
    """Stream ``uniprot_sprot.xml.gz`` to extract GO/keyword functional annotations for tag & ESM-3 function conditioning."""
    xml_path = Path(sprot_xml_gz).expanduser().resolve()
    if not xml_path.is_file():
        raise FileNotFoundError(f"Swiss-Prot XML not found: {xml_path}")

    bundle_by_acc = {r.accession: r for r in (bundle_records or ()) if r.accession}
    bundle_by_hash = {r.seq_sha256: r for r in (bundle_records or ())}

    matched_rows: list[dict[str, Any]] = []
    extra_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    in_entry = False
    in_seq = False
    created = ""
    primary_acc = ""
    go_terms: list[str] = []
    keywords: list[str] = []
    seq_chunks: list[str] = []

    created_re = re.compile(r'<entry\b[^>]*created="(\d{4}-\d{2}-\d{2})"')
    acc_re = re.compile(r"<accession>([^<]+)</accession>")
    go_term_re = re.compile(r'<property\s+type="term"\s+value="([FPC]):([^"]+)"')
    kw_re = re.compile(r"<keyword\b[^>]*>([^<]+)</keyword>")

    def _flush() -> None:
        if not primary_acc or not seq_chunks or (not go_terms and not keywords):
            return
        seq = "".join(seq_chunks).strip().upper()
        if not is_valid_aa20(seq, min_len=min_len, max_len=max_len):
            return
        sh = seq_sha256(seq)
        if sh in seen_hashes:
            return
        # Prioritize molecular-function GO terms (F:), falling back to biological process / keywords.
        uniq_go = list(dict.fromkeys(go_terms))[:5]
        uniq_kw = list(dict.fromkeys(keywords))[:4]
        labels = uniq_go if uniq_go else uniq_kw
        tag_val = "; ".join(labels)
        primary_stratum = labels[0].split()[0].lower() if labels else "function"
        b_rec = bundle_by_acc.get(primary_acc) or bundle_by_hash.get(sh)
        if b_rec is not None:
            seen_hashes.add(sh)
            matched_rows.append(
                {
                    "record_id": b_rec.record_id,
                    "sequence": seq,
                    "tag_value": tag_val,
                    "tag_stratum": f"go_{primary_stratum[:24]}",
                    "accession": primary_acc,
                    "created_date": b_rec.created_date or created,
                    "panel_source": f"open_audit_bundle_{b_rec.split}",
                }
            )
        elif sh not in excluded_seq_hashes and len(extra_rows) < max(512, max_records * 4):
            seen_hashes.add(sh)
            extra_rows.append(
                {
                    "record_id": f"sprot_go_{primary_acc}",
                    "sequence": seq,
                    "tag_value": tag_val,
                    "tag_stratum": f"go_{primary_stratum[:24]}",
                    "accession": primary_acc,
                    "created_date": created,
                    "panel_source": "swissprot_go_nonoverlap",
                }
            )

    opener = gzip.open if xml_path.suffix == ".gz" else open
    with opener(xml_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "<entry " in line:
                in_entry = True
                in_seq = False
                m_c = created_re.search(line)
                created = m_c.group(1) if m_c else ""
                primary_acc = ""
                go_terms = []
                keywords = []
                seq_chunks = []
            elif not in_entry:
                continue
            elif "</entry>" in line:
                _flush()
                in_entry = False
                if (
                    max_records > 0
                    and len(matched_rows) >= max_records
                    and not bundle_by_acc
                ):
                    break
            elif not primary_acc and "<accession>" in line:
                m_a = acc_re.search(line)
                if m_a:
                    primary_acc = m_a.group(1).strip()
            elif 'type="term"' in line and 'value="' in line:
                m_g = go_term_re.search(line)
                if m_g:
                    aspect, term = m_g.group(1), m_g.group(2).strip()
                    if aspect == "F":
                        go_terms.insert(0, term)
                    else:
                        go_terms.append(term)
            elif "<keyword " in line:
                m_k = kw_re.search(line)
                if m_k:
                    kw = m_k.group(1).strip()
                    if kw.lower() not in ("reference proteome", "3d-structure", "complete proteome"):
                        keywords.append(kw)
            elif "<sequence " in line:
                in_seq = True
                after = line.split(">", 1)[1]
                if "</sequence>" in after:
                    seq_chunks.append(after.split("</sequence>", 1)[0].strip())
                    in_seq = False
                else:
                    seq_chunks.append(after.strip())
            elif in_seq:
                if "</sequence>" in line:
                    seq_chunks.append(line.split("</sequence>", 1)[0].strip())
                    in_seq = False
                else:
                    seq_chunks.append(line.strip())

    rng = np.random.default_rng(int(seed))
    selected = list(matched_rows)
    if max_records > 0 and len(selected) < max_records and extra_rows:
        need = max_records - len(selected)
        extra_sorted = sorted(extra_rows, key=lambda x: x["record_id"])
        if len(extra_sorted) > need:
            idx = sorted(rng.choice(len(extra_sorted), size=need, replace=False).tolist())
            selected.extend(extra_sorted[i] for i in idx)
        else:
            selected.extend(extra_sorted)
    elif max_records > 0 and len(selected) > max_records:
        selected = selected[:max_records]

    out: list[TagConditionRecord] = []
    n = len(selected)
    for i, r in enumerate(selected):
        others = [j for j in range(n) if j != i and selected[j]["tag_value"] != r["tag_value"]]
        if others:
            donor = selected[int(others[int(rng.integers(0, len(others)))])]
            shuf_val = donor["tag_value"]
        else:
            shuf_val = "structural constituent of ribosome; RNA binding"
        out.append(
            TagConditionRecord(
                record_id=r["record_id"],
                sequence=r["sequence"],
                tag_modality="func_go_text_tag",
                tag_value=r["tag_value"],
                tag_stratum="go_annotated",
                tag_shuffled_value=shuf_val,
                created_date=r["created_date"],
                accession=r["accession"],
                panel_source=r["panel_source"],
            )
        )
    return out


def load_tag_panel_jsonl(path: Path | str, *, max_records: int = 0) -> list[TagConditionRecord]:
    p = Path(path).expanduser().resolve()
    rows: list[TagConditionRecord] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rows.append(TagConditionRecord(**d))
            if max_records > 0 and len(rows) >= max_records:
                break
    return rows


def save_tag_panel_jsonl(path: Path | str, records: Sequence[TagConditionRecord]) -> Path:
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.to_dict(), sort_keys=True) + "\n")
    return p


class BaseTagBExtEvaluator:
    """Common strict-AA20 interface for tag/environment-conditioned $b_{\\mathrm{ext}}(Z)$ evaluators."""

    def __init__(
        self,
        *,
        model_id: str,
        modality_subtype: str,
        family_kind: str,
        primary_readout: str,
        n_params_total: int,
        n_params_emb: int,
        n_params_non_emb: int,
        device: str,
        dtype: str,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.model_id = str(model_id)
        self.modality_subtype = str(modality_subtype)
        self.family_kind = str(family_kind)
        self.primary_readout = str(primary_readout)
        self.n_params_total = int(n_params_total)
        self.n_params_emb = int(n_params_emb)
        self.n_params_non_emb = int(n_params_non_emb)
        self.device = str(device)
        self.dtype = str(dtype)
        self.extra_metadata = dict(extra_metadata or {})

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "modality": "env_or_tag",
            "modality_subtype": self.modality_subtype,
            "family_kind": self.family_kind,
            "primary_readout": self.primary_readout,
            "n_params_total": self.n_params_total,
            "n_params_emb": self.n_params_emb,
            "n_params_non_emb": self.n_params_non_emb,
            "device": self.device,
            "dtype": self.dtype,
            **self.extra_metadata,
        }

    def score_records(
        self,
        records: Sequence[TagConditionRecord],
        *,
        mode: str,  # "true" | "empty" | "shuffled"
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> ScoredSetResult:
        raise NotImplementedError


class GenericPrefixTagCausalBExtEvaluator(BaseTagBExtEvaluator):
    """Exact 20-AA causal evaluator for prefix-tag-conditioned PLMs (ZymCTRL, InstructProtein, custom)."""

    def __init__(
        self,
        *,
        model_id: str,
        modality_subtype: str,
        model: nn.Module,
        tokenizer: Any,
        aa20_ids: Sequence[int],
        encode_prefix_fn: Any,
        max_positions: int = 1024,
        device: str = "cpu",
        dtype: str = "float32",
        forward_fn: Any | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        pcounts = count_model_parameters(model)
        super().__init__(
            model_id=model_id,
            modality_subtype=modality_subtype,
            family_kind="causal_tag_conditioned",
            primary_readout="ar_exact",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            device=str(device),
            dtype=str(dtype),
            extra_metadata={"max_positions": int(max_positions), **(dict(extra_metadata) if extra_metadata else {})},
        )
        self.model = model
        self.tokenizer = tokenizer
        self.aa20_ids = [int(x) for x in aa20_ids]
        self.aa_to_id = {aa: tid for aa, tid in zip(AA20, self.aa20_ids)}
        self.encode_prefix_fn = encode_prefix_fn
        self.max_positions = int(max_positions)
        self._forward_fn = forward_fn
        self._aa20_ids_t = torch.as_tensor(self.aa20_ids, dtype=torch.long, device=self.device)

    def _forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._forward_fn is not None:
            return self._forward_fn(input_ids).float()
        out = self.model(input_ids=input_ids, use_cache=False)
        if isinstance(out, torch.Tensor):
            logits = out
        elif hasattr(out, "logits"):
            logits = out.logits
        else:
            logits = out[0]
        return logits.float()

    @torch.no_grad()
    def score_records(
        self,
        records: Sequence[TagConditionRecord],
        *,
        mode: str,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> ScoredSetResult:
        if mode not in ("true", "empty", "shuffled"):
            raise ValueError(f"Unsupported tag mode {mode!r}; expected true, empty, or shuffled")
        ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
        costs = [float(max(1, len(r.sequence))) for r in records]
        my_indices = lpt_partition_indices(costs, rank=ctx.rank, world_size=ctx.world_size)
        local_rows: list[tuple[int, tuple[str, float, int, np.ndarray, np.ndarray]]] = []

        with _precision_ctx(self.device, self.dtype):
            for seq_i in my_indices:
                rec = records[seq_i]
                prefix_ids = [int(x) for x in self.encode_prefix_fn(rec, mode)]
                q_ids = [self.aa_to_id[ch] for ch in rec.sequence]
                max_q = self.max_positions - len(prefix_ids)
                if max_q < 2:
                    raise ValueError(
                        f"{self.model_id}: prefix len {len(prefix_ids)} leaves no room in max_positions={self.max_positions}"
                    )
                if len(q_ids) > max_q:
                    q_ids = q_ids[:max_q]
                    target_seq = rec.sequence[:max_q]
                else:
                    target_seq = rec.sequence

                full_ids = prefix_ids + q_ids
                q_start = len(prefix_ids)
                q_end = len(full_ids)
                if q_start == 0:
                    pred_start = 0
                    scored_seq = target_seq[1:]
                else:
                    pred_start = q_start - 1
                    scored_seq = target_seq
                pred_end = q_end - 1

                inp = torch.as_tensor([full_ids], dtype=torch.long, device=self.device)
                logits = self._forward_logits(inp)[0]
                z20 = aa20_restricted_logits(logits[pred_start:pred_end], self._aa20_ids_t)
                y_np = np.asarray([AA20_INDEX[ch] for ch in scored_seq], dtype=np.int64)
                y_t = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
                ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2

                local_rows.append(
                    (
                        seq_i,
                        (
                            rec.record_id,
                            float(ce_bits.mean().item()),
                            len(scored_seq),
                            z20.detach().cpu().numpy(),
                            y_np,
                        ),
                    )
                )

        gathered = gather_indexed_objects(local_rows, is_distributed=ctx.is_distributed)
        seq_bits: list[float] = []
        seq_lens: list[int] = []
        rec_ids: list[str] = []
        cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 43)
        for _seq_i, (r_id, s_bit, s_len, z_np, y_np) in gathered:
            rec_ids.append(r_id)
            seq_bits.append(float(s_bit))
            seq_lens.append(int(s_len))
            cal.add(z_np, y_np)

        z, y, w = cal.finalize()
        summary = summarize_scored_sequences(seq_bits, seq_lens, logits_20=z, targets_20=y, weights=w)
        return ScoredSetResult(record_ids=rec_ids, seq_bits=seq_bits, seq_lengths=seq_lens, summary=summary)


def evaluate_tag_b_ext_panel(
    evaluator: BaseTagBExtEvaluator,
    records: Sequence[TagConditionRecord],
    *,
    eval_seed: int = 20261129,
    max_calibration_positions: int = 65_536,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate Modality B tag/environment conditioning overall and per stratum."""
    if not records:
        raise ValueError("Cannot evaluate tag b_ext on an empty record list")

    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    dist_kw = _panmodal_optional_dist_kwargs(evaluator.score_records, ctx)

    def _run_subset(sub: Sequence[TagConditionRecord]) -> dict[str, Any]:
        true_res = evaluator.score_records(
            sub,
            mode="true",
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            **dist_kw,
        )
        empty_res = evaluator.score_records(
            sub,
            mode="empty",
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            **dist_kw,
        )
        shuf_res = evaluator.score_records(
            sub,
            mode="shuffled",
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            **dist_kw,
        )
        return compute_panmodal_b_ext_contrast(true_res, empty=empty_res, shuffled=shuf_res)

    by_stratum: dict[str, list[TagConditionRecord]] = defaultdict(list)
    by_panel_src: dict[str, list[TagConditionRecord]] = defaultdict(list)
    for r in records:
        by_stratum[r.tag_stratum].append(r)
        if r.panel_source:
            by_panel_src[r.panel_source].append(r)

    strata_order = [s for s in THERMAL_REGIME_ORDER if s in by_stratum] + sorted(
        s for s in by_stratum if s not in THERMAL_REGIME_ORDER
    )

    out: dict[str, Any] = {
        "overall": _run_subset(records),
        "by_stratum": {s: _run_subset(by_stratum[s]) for s in strata_order},
    }
    if len(by_panel_src) > 1:
        out["by_panel_source"] = {src: _run_subset(by_panel_src[src]) for src in sorted(by_panel_src)}
    return out


# --------------------------------------------------------------------------- #
# 4. Modality C — 3D Structural Context Shuffled Control Backfill & Ingestion
# --------------------------------------------------------------------------- #


def _sanitize_backbone_coords_ncaco(coords: np.ndarray, seq_len: int) -> np.ndarray:
    """Ensure ``(seq_len, 4, 3)`` float32 finite ``[N, CA, C, O]`` coordinates."""
    arr = np.asarray(coords, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] < 4 or arr.shape[2] != 3:
        raise ValueError(f"Expected (L, >=4, 3) backbone coords, got {arr.shape}")
    arr = arr[:, :4, :].copy()
    if arr.shape[0] == 0:
        raise ValueError("Backbone coordinate donor must have length >= 1")
    if not np.isfinite(arr).all():
        # Replace any missing/NaN atom coordinates from ideal C-alpha helical offsets so downstream GNNs/VQ-VAEs never hit NaN.
        offsets = np.array(
            [[-1.458, 0.0, 0.0], [0.0, 0.0, 0.0], [1.525, 0.0, 0.0], [2.150, 1.060, 0.0]],
            dtype=np.float32,
        )
        for i in range(arr.shape[0]):
            ca = arr[i, 1]
            if not np.isfinite(ca).all():
                ca = np.array([float(i) * 3.8, 0.0, 0.0], dtype=np.float32)
                arr[i, 1] = ca
            for a_idx in (0, 2, 3):
                if not np.isfinite(arr[i, a_idx]).all():
                    arr[i, a_idx] = ca + offsets[a_idx]
    if arr.shape[0] >= seq_len:
        return arr[:seq_len].copy()
    # Tile non-self donor along its N->C axis (or +3.8A x-step) to reach seq_len without self-overlap.
    span_vec = arr[-1, 1] - arr[0, 1]
    norm = float(np.linalg.norm(span_vec))
    step_vec = (span_vec / norm) * (norm + 3.8) if norm > 1e-3 else np.array([3.8 * arr.shape[0], 0.0, 0.0], dtype=np.float32)
    n_tiles = int(math.ceil(float(seq_len) / float(arr.shape[0])))
    tiles = [arr + float(t_idx) * step_vec[None, None, :] for t_idx in range(n_tiles)]
    return np.concatenate(tiles, axis=0)[:seq_len].astype(np.float32, copy=True)


def _strict_derangement_indices(n: int, rng: np.random.Generator) -> list[int]:
    """Sample a strict derangement ``perm[i] != i`` for all ``i`` when ``n >= 2``."""
    if n <= 1:
        return list(range(n))
    for _ in range(64):
        perm = rng.permutation(n).tolist()
        if all(perm[i] != i for i in range(n)):
            return perm
    # Deterministic guaranteed derangement fallback via random cyclic shift in 1..n-1 on shuffled order
    order = rng.permutation(n).tolist()
    shift = int(rng.integers(1, n))
    perm_out = [0] * n
    for pos, idx in enumerate(order):
        perm_out[idx] = order[(pos + shift) % n]
    return perm_out


def build_shuffled_3d_panel(
    records: Sequence[Paired3DRecord],
    coords_by_key: Mapping[str, np.ndarray],
    *,
    seed: int = 20261129,
) -> tuple[list[Paired3DRecord], dict[str, np.ndarray]]:
    """Create deterministic strict-derangement mismatched/shuffled 3D contexts on ``paired_3d_panel``.

    - **3Di strings**: non-identity residue-position permutation preserving length and 3Di
      marginal frequency while destroying native residue-to-3Di correspondence.
    - **3D backbone coordinates**: strict cross-protein derangement (`donor_idx != idx` for
      every record whenever ``len(records) >= 2``), preferring non-homologous donors of
      length ``>= L`` and tiling/translating the longest non-self donor if ``rec`` is the
      single longest chain, guaranteeing finite ``(L, 4, 3)`` float32 geometry.
    """
    rng = np.random.default_rng(int(seed))
    n = len(records)
    fallback_derangement = _strict_derangement_indices(n, rng)
    shuf_records: list[Paired3DRecord] = []
    shuf_coords: dict[str, np.ndarray] = {}

    for idx, rec in enumerate(records):
        seq_len = len(rec.sequence)
        # 1. Deterministic residue-position permutation of 3Di string (non-identity when >1 unique symbol).
        t_chars = list(rec.three_di_seq)
        if len(t_chars) > 1:
            perm = rng.permutation(len(t_chars))
            shuf_3di = "".join(t_chars[i] for i in perm)
            if shuf_3di == rec.three_di_seq and len(set(t_chars)) > 1:
                for shift in range(1, len(t_chars)):
                    cand_3di = rec.three_di_seq[shift:] + rec.three_di_seq[:shift]
                    if cand_3di != rec.three_di_seq:
                        shuf_3di = cand_3di
                        break
        else:
            shuf_3di = rec.three_di_seq

        # 2. Strict cross-protein donor selection (d_idx != idx whenever n >= 2).
        if n >= 2:
            cross_fold_donors = [
                j
                for j in range(n)
                if j != idx
                and len(records[j].sequence) >= seq_len
                and (
                    not rec.cath_id
                    or not records[j].cath_id
                    or records[j].cath_id != rec.cath_id
                )
            ]
            eligible_donors = cross_fold_donors or [
                j for j in range(n) if j != idx and len(records[j].sequence) >= seq_len
            ]
            if eligible_donors:
                d_idx = int(eligible_donors[int(rng.integers(0, len(eligible_donors)))])
                donor_raw = np.asarray(coords_by_key[records[d_idx].coords_key], dtype=np.float32)
                max_off = max(1, int(donor_raw.shape[0]) - seq_len + 1)
                start_off = int(rng.integers(0, max_off))
                c_shuf = _sanitize_backbone_coords_ncaco(donor_raw[start_off : start_off + seq_len], seq_len)
            else:
                # Strictly non-self donor (never idx!): pick longest j != idx (or derangement partner) and tile.
                non_self = [j for j in range(n) if j != idx]
                max_donor_len = max(len(records[j].sequence) for j in non_self)
                longest_donors = [j for j in non_self if len(records[j].sequence) == max_donor_len]
                d_idx = (
                    fallback_derangement[idx]
                    if fallback_derangement[idx] in longest_donors
                    else int(longest_donors[int(rng.integers(0, len(longest_donors)))])
                )
                assert d_idx != idx
                donor_raw = np.asarray(coords_by_key[records[d_idx].coords_key], dtype=np.float32)
                c_shuf = _sanitize_backbone_coords_ncaco(donor_raw, seq_len)
            donor_id = records[d_idx].record_id
        else:
            # Single-record degenerate case (n == 1): reverse + cyclic shift.
            orig = _sanitize_backbone_coords_ncaco(coords_by_key[rec.coords_key], seq_len)
            shift = max(1, seq_len // 2)
            c_shuf = np.roll(orig[::-1].copy(), shift=shift, axis=0)
            donor_id = f"{rec.record_id}__reversed_self"

        s_key = f"{rec.coords_key}__shuf__{donor_id}"
        shuf_coords[s_key] = c_shuf
        shuf_records.append(
            Paired3DRecord(
                record_id=rec.record_id,
                domain_group=rec.domain_group,
                sequence=rec.sequence,
                seq_len=rec.seq_len,
                seq_sha256=rec.seq_sha256,
                three_di_seq=shuf_3di,
                coords_key=s_key,
                source_kind=f"{rec.source_kind}_shuffled_control",
                cath_id=rec.cath_id,
                design_series=rec.design_series,
                mean_plddt=rec.mean_plddt,
            )
        )
    return shuf_records, shuf_coords


def evaluate_3d_shuffled_backfill(
    model_spec: str,
    bundle: OpenAuditBundle,
    *,
    family: str = "auto",
    device: str = "auto",
    dtype: str = "float32",
    model_root: Path | str | None = None,
    batch_size: int = 16,
    n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
    n_loo_probes: int = DEFAULT_LOO_PROBES,
    n_mdm_strata: int = DEFAULT_MDM_STRATA,
    max_panel_per_group: int = 0,
    eval_seed: int = 20261129,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Run paired true-3D, null-3D (when supported), and shuffled-3D evaluation on ``paired_3d_panel``."""
    from src.infosd.open_model_audit.evaluators import load_open_audit_evaluator

    t0 = time.monotonic()
    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    eff_device = (
        f"cuda:{ctx.local_rank}"
        if (device == "auto" and ctx.world_size > 1 and torch.cuda.is_available())
        else device
    )
    ev = load_open_audit_evaluator(
        model_spec,
        family=family,
        device=eff_device,
        dtype=dtype,
        model_root=model_root,
    )
    if not ev.supports_3d_panel:
        raise ValueError(f"{model_spec} does not support 3D paired panel evaluation")

    panel = list(bundle.paired_3d_panel)
    if max_panel_per_group > 0:
        grouped: dict[str, list[Paired3DRecord]] = defaultdict(list)
        for r in panel:
            grouped[r.domain_group].append(r)
        panel = []
        for g in sorted(grouped):
            panel.extend(grouped[g][:max_panel_per_group])

    coords_true = {r.coords_key: bundle.load_coords(r.coords_key) for r in panel}
    shuf_panel, coords_shuf = build_shuffled_3d_panel(panel, coords_true, seed=eval_seed + 777)
    dist_kw = _panmodal_optional_dist_kwargs(ev.evaluate_3d_panel, ctx)

    true_res = ev.evaluate_3d_panel(
        panel,
        coords_true,
        batch_size=batch_size,
        n_mlm15_draws=n_mlm15_draws,
        n_loo_probes=n_loo_probes,
        n_mdm_strata=n_mdm_strata,
        eval_seed=eval_seed,
        **dist_kw,
    )
    shuf_res = ev.evaluate_3d_panel(
        shuf_panel,
        coords_shuf,
        batch_size=batch_size,
        n_mlm15_draws=n_mlm15_draws,
        n_loo_probes=n_loo_probes,
        n_mdm_strata=n_mdm_strata,
        eval_seed=eval_seed,
        **dist_kw,
    )

    def _extract_contrasts(true_node: Mapping[str, Any], shuf_node: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        # Case 1: ProteinMPNN (inverse folding only, no empty Z=\varnothing)
        if "ar_3d_perm_avg" in true_node:
            out["ar_3d_perm_avg"] = compute_panmodal_b_ext_contrast(
                true_node["ar_3d_perm_avg"], empty=None, shuffled=shuf_node["ar_3d_perm_avg"]
            )
            if "loo_3d" in true_node and "loo_3d" in shuf_node:
                out["loo_3d"] = compute_panmodal_b_ext_contrast(
                    true_node["loo_3d"], empty=None, shuffled=shuf_node["loo_3d"]
                )
            return out
        # Case 2: SaProt (full_3di & context_only_3di)
        if "conditioned_full_3di" in true_node:
            for variant_key, label in (
                ("conditioned_full_3di", "full_3di"),
                ("conditioned_context_only_3di", "context_only_3di"),
            ):
                for readout in ("mlm_15", "mdm_16", "loo"):
                    if readout in true_node[variant_key] and readout in shuf_node[variant_key]:
                        out[f"{readout}__{label}"] = compute_panmodal_b_ext_contrast(
                            true_node[variant_key][readout],
                            empty=true_node.get("unconditioned_null_Z", {}).get(readout),
                            shuffled=shuf_node[variant_key][readout],
                        )
            return out
        # Case 3: ESM-3 & DPLM-2
        if "conditioned_3d" in true_node:
            for readout in ("mlm_15", "mdm_16", "loo"):
                if readout in true_node["conditioned_3d"] and readout in shuf_node["conditioned_3d"]:
                    out[readout] = compute_panmodal_b_ext_contrast(
                        true_node["conditioned_3d"][readout],
                        empty=true_node.get("unconditioned_null_Z", {}).get(readout),
                        shuffled=shuf_node["conditioned_3d"][readout],
                    )
        return out

    contrasts: dict[str, Any] = {
        "overall": _extract_contrasts(true_res["overall"], shuf_res["overall"]),
        "by_domain_group": {
            grp: _extract_contrasts(true_res["by_domain_group"][grp], shuf_res["by_domain_group"][grp])
            for grp in sorted(true_res.get("by_domain_group", {}))
        },
    }

    model_low = model_spec.strip().lower()
    if "proteinmpnn" in model_low:
        eff_subtype = "3d_backbone_inverse_folding"
    elif "saprot" in model_low:
        eff_subtype = "3di_full_3di"
    elif "prodit" in model_low:
        eff_subtype = "3d_backbone_continuous_diffusion"
    else:
        eff_subtype = "3d_backbone_tokens"

    report = {
        "schema_version": PANMODAL_REPORT_SCHEMA,
        "created_utc": _now_utc(),
        "modality": "3d_structure",
        "modality_subtype": eff_subtype,
        "model": ev.metadata(),
        "panel_name": "open_audit_bundle_paired_3d_panel",
        "eval_config": {
            "H0_bits_aa20": H0_BITS,
            "batch_size": int(batch_size),
            "n_mlm15_draws": int(n_mlm15_draws),
            "n_mdm_strata": int(n_mdm_strata),
            "max_panel_per_group": int(max_panel_per_group),
            "eval_seed": int(eval_seed),
        },
        "results": contrasts,
        "wall_seconds": round(time.monotonic() - t0, 3),
    }
    del ev
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


# --------------------------------------------------------------------------- #
# 5. Model Loaders (MSA + Tag/Env)
# --------------------------------------------------------------------------- #


def load_msa_b_ext_evaluator(
    model_spec: str,
    *,
    device: str = "auto",
    dtype: str = "float32",
    model_root: Path | str | None = None,
    n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
    max_msa_depth: int = 64,
    budget_tokens: int = 4096,
    batch_size: int = 8,
) -> BaseMSABExtEvaluator:
    """Load an MSA-conditioned strict-AA20 evaluator (``msa-transformer-100m``, ``dayhoff-3b-msa``, ``protgpt3-msa``, ``poet``)."""
    eff_dev = _resolve_device(device)
    dtype_name, _ = _resolve_torch_dtype(dtype)
    key = model_spec.strip().lower()
    ckpt_dir = resolve_panmodal_checkpoint_dir(model_spec, model_root=model_root)

    if "msa1b" in key or "msa-transformer" in key or "msa_transformer" in key:
        from src.infosd.open_model_audit.adapters.general_adapters import _load_msa_transformer
        from src.infosd.open_model_audit.adapters.registry import get_spec

        spec = get_spec("msa-transformer-100m")
        ad = _load_msa_transformer(spec, ckpt_dir, device=eff_dev, dtype=dtype_name)
        return MSATransformerBExtEvaluator(
            ad,
            model_id="msa-transformer-100m",
            n_mlm15_draws=n_mlm15_draws,
            max_msa_depth=max_msa_depth,
            batch_size=batch_size,
        )

    if "dayhoff" in key:
        from src.infosd.open_model_audit.adapters.general_adapters import _load_dayhoff_causal
        from src.infosd.open_model_audit.adapters.registry import get_spec

        spec = get_spec("dayhoff-3b-msa")
        ad = _load_dayhoff_causal(spec, ckpt_dir, device=eff_dev, dtype=dtype_name)
        vocab = ad.tokenizer.get_vocab() if hasattr(ad.tokenizer, "get_vocab") else {}
        unk_id = getattr(ad.tokenizer, "unk_token_id", None)
        gap_id = vocab.get("-")
        if gap_id is not None and gap_id == unk_id:
            gap_id = None
        al_sep_id = vocab.get(";")
        aligned_sep = (
            [int(al_sep_id)]
            if (al_sep_id is not None and al_sep_id != unk_id and gap_id is not None)
            else ad.separator_ids
        )
        return MultiSeqCausalBExtEvaluator(
            model_id="dayhoff-3b-msa",
            model=ad.model,
            aa20_ids=[ad.aa_to_id[aa] for aa in AA20],
            bos_prefix_ids=ad.bos_prefix_ids,
            separator_ids=ad.separator_ids,
            aligned_bos_prefix_ids=ad.bos_prefix_ids,
            aligned_separator_ids=aligned_sep,
            gap_token_id=int(gap_id) if gap_id is not None else None,
            budget_tokens=budget_tokens,
            device=eff_dev,
            dtype=dtype_name,
            forward_fn=ad._forward_ids,
            extra_metadata={"checkpoint_dir": str(ckpt_dir), **getattr(ad, "_extra_provenance", {})},
        )

    if "protgpt3-msa" in key or "protgpt3_msa" in key:
        from src.infosd.open_model_audit.adapters.general_adapters import _load_protgpt3_causal
        from src.infosd.open_model_audit.adapters.registry import get_spec

        spec = get_spec("protgpt3-msa")
        ad = _load_protgpt3_causal(spec, ckpt_dir, device=eff_dev, dtype=dtype_name)
        vocab = ad.tokenizer.get_vocab() if hasattr(ad.tokenizer, "get_vocab") else {}
        unk_id = getattr(ad.tokenizer, "unk_token_id", None)
        gap_id = vocab.get("-")
        if gap_id is not None and gap_id == unk_id:
            gap_id = None
        gap_tag_id = vocab.get("<gap>")
        aligned_bos = list(ad.bos_prefix_ids)
        if gap_tag_id is not None and gap_tag_id != unk_id and gap_id is not None:
            aligned_bos = [*ad.bos_prefix_ids[:2], int(gap_tag_id)]
        return MultiSeqCausalBExtEvaluator(
            model_id="protgpt3-msa",
            model=ad.model,
            aa20_ids=[ad.aa_to_id[aa] for aa in AA20],
            bos_prefix_ids=ad.bos_prefix_ids,
            separator_ids=ad.separator_ids,
            aligned_bos_prefix_ids=aligned_bos,
            aligned_separator_ids=ad.separator_ids,
            gap_token_id=int(gap_id) if gap_id is not None else None,
            budget_tokens=budget_tokens,
            device=eff_dev,
            dtype=dtype_name,
            forward_fn=ad._forward_ids,
            extra_metadata={"checkpoint_dir": str(ckpt_dir), **getattr(ad, "_extra_provenance", {})},
        )

    if "poet" in key:
        raise NotImplementedError(
            "PoET checkpoint detected but the upstream `poet` Python package (OpenProteinAI/PoET) "
            "is not installed in this environment. Install `poet` or stage its adapter before running."
        )

    raise ValueError(
        f"Unknown MSA model_spec={model_spec!r}. Supported: msa-transformer-100m, dayhoff-3b-msa, protgpt3-msa, poet."
    )


def load_tag_b_ext_evaluator(
    model_spec: str,
    *,
    tag_modality: str = "auto",
    device: str = "auto",
    dtype: str = "float32",
    model_root: Path | str | None = None,
) -> BaseTagBExtEvaluator:
    """Load an environment- or function-tag conditioned strict-AA20 evaluator."""
    key = model_spec.strip().lower()
    if "prime" in key:
        raise ValueError(PRIME_690M_ARCHITECTURAL_NOTE)

    eff_dev = _resolve_device(device)
    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    ckpt_dir = resolve_panmodal_checkpoint_dir(model_spec, model_root=model_root)

    if "zymctrl" in key:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), local_files_only=True, dtype=torch_dt)
        model = model.eval().to(eff_dev)
        vocab = tokenizer.get_vocab()
        aa20_ids = [int(vocab[aa]) for aa in AA20]
        sep_id = int(vocab["<sep>"])
        start_id = int(vocab["<start>"])

        def _encode_zymctrl_prefix(rec: TagConditionRecord, mode: str) -> list[int]:
            if mode == "empty":
                return [sep_id, start_id]
            ec_text = rec.tag_value if mode == "true" else rec.tag_shuffled_value
            ec_ids = tokenizer.encode(ec_text, add_special_tokens=False)
            return [*ec_ids, sep_id, start_id]

        return GenericPrefixTagCausalBExtEvaluator(
            model_id="zymctrl",
            modality_subtype="func_ec_tag",
            model=model,
            tokenizer=tokenizer,
            aa20_ids=aa20_ids,
            encode_prefix_fn=_encode_zymctrl_prefix,
            max_positions=int(getattr(model.config, "n_positions", 1024)),
            device=eff_dev,
            dtype=dtype_name,
            extra_metadata={
                "checkpoint_dir": str(ckpt_dir),
                "prompt_format": "{ec}<sep><start>{seq}",
                "empty_format": "<sep><start>{seq}",
            },
        )

    if "instructprotein" in key:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), local_files_only=True, dtype=torch_dt)
        model = model.eval().to(eff_dev)
        vocab = tokenizer.get_vocab()
        aa20_ids = [int(vocab[f"Ƥ{aa}"]) for aa in AA20]
        bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 2)
        prot_start_id = int(vocab["<protein>"])
        subtype = tag_modality if tag_modality != "auto" else "env_topt_tag"

        def _encode_instructprotein_prefix(rec: TagConditionRecord, mode: str) -> list[int]:
            if mode == "empty":
                return [bos_id, prot_start_id]
            val = rec.tag_value if mode == "true" else rec.tag_shuffled_value
            if rec.tag_modality == "env_topt_tag":
                org_clause = f" from {rec.organism}" if (mode == "true" and rec.organism) else ""
                ctx = f"Design a protein with optimal growth temperature {val}{org_clause}."
            elif rec.tag_modality == "func_ec_tag":
                ctx = f"Design an enzyme with EC number {val}."
            else:
                ctx = f"Design a protein with function: {val}."
            prompt_text = f"Instruction: {ctx}\nOutput: "
            p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            return [bos_id, *p_ids, prot_start_id]

        return GenericPrefixTagCausalBExtEvaluator(
            model_id="instructprotein",
            modality_subtype=subtype,
            model=model,
            tokenizer=tokenizer,
            aa20_ids=aa20_ids,
            encode_prefix_fn=_encode_instructprotein_prefix,
            max_positions=int(getattr(model.config, "max_position_embeddings", 2048)),
            device=eff_dev,
            dtype=dtype_name,
            extra_metadata={
                "checkpoint_dir": str(ckpt_dir),
                "prompt_format": "</s>Instruction: {context}\\nOutput: <protein>ƤA..ƤY",
                "empty_format": "</s><protein>ƤA..ƤY",
            },
        )

    raise ValueError(
        f"Unknown tag-conditioned model_spec={model_spec!r}. Supported: zymctrl, instructprotein."
    )


# --------------------------------------------------------------------------- #
# 5B. ESM-3 Non-3D Conditioning Tracks (ss8_tokens, sasa_tokens, function_tokens)
# --------------------------------------------------------------------------- #


def _coords_ncaco_to_atom37(coords_ncaco: np.ndarray) -> np.ndarray:
    """Expand ``(L, 4, 3)`` ``[N, CA, C, O]`` coordinates to ``(L, 37, 3)`` atom37 layout."""
    seq_len = int(coords_ncaco.shape[0])
    atom37 = np.full((seq_len, 37, 3), np.nan, dtype=np.float32)
    atom37[:, 0, :] = coords_ncaco[:, 0, :]
    atom37[:, 1, :] = coords_ncaco[:, 1, :]
    atom37[:, 2, :] = coords_ncaco[:, 2, :]
    atom37[:, 4, :] = coords_ncaco[:, 3, :]
    return atom37


def evaluate_esm3_non3d_tracks(
    bundle: OpenAuditBundle,
    *,
    tracks: Sequence[str] = ("ss8", "sasa", "function"),
    function_records: Sequence[TagConditionRecord] | None = None,
    model_spec: str = "esm3-sm-open-v1",
    device: str = "auto",
    dtype: str = "bfloat16",
    model_root: Path | str | None = None,
    n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
    n_mdm_strata: int = DEFAULT_MDM_STRATA,
    max_panel_per_group: int = 0,
    eval_seed: int = 20261129,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate ESM-3 non-3D input tracks (``ss8``, ``sasa``, ``function``) vs empty and shuffled controls."""
    from esm.sdk.api import ESMProtein, FunctionAnnotation  # type: ignore
    from esm.utils.structure.protein_chain import ProteinChain  # type: ignore

    from src.infosd.open_model_audit.evaluators import load_open_audit_evaluator

    t0 = time.monotonic()
    ctx = resolve_eval_dist_context(rank=rank, world_size=world_size)
    eff_device = (
        f"cuda:{ctx.local_rank}"
        if (device == "auto" and ctx.world_size > 1 and torch.cuda.is_available())
        else device
    )
    ev = load_open_audit_evaluator(
        model_spec,
        family="esm3",
        device=eff_device,
        dtype=dtype,
        model_root=model_root,
    )
    esm3_model = ev.model
    esm3_device = ev.device
    esm3_autocast_ctx = ev._esm3_autocast_ctx
    mask_id = int(ev._mask_id)
    aa20_ids_t = ev._aa20_ids_t

    @torch.no_grad()
    def _score_esm3_track(
        rec_ids: Sequence[str],
        seqs: Sequence[str],
        track_name: str,
        track_tensors: Sequence[torch.Tensor | None],
        *,
        mode: str,
        n_steps: int,
    ) -> ScoredSetResult:
        seq_lens: list[int] = [len(s) for s in seqs]
        my_indices = lpt_partition_indices(
            [float(max(1, ln)) for ln in seq_lens], rank=ctx.rank, world_size=ctx.world_size
        )
        kwarg_name = {
            "ss8": "ss8_tokens",
            "sasa": "sasa_tokens",
            "function": "function_tokens",
        }[track_name]

        local_rows: list[tuple[int, tuple[float, np.ndarray, np.ndarray, np.ndarray]]] = []
        with esm3_autocast_ctx():
            for seq_i in my_indices:
                seq = seqs[seq_i]
                tr_tok = track_tensors[seq_i]
                seq_len = len(seq)
                pt_seq = esm3_model.encode(ESMProtein(sequence=seq))
                base_seq = pt_seq.sequence.to(esm3_device)
                cond_kw: dict[str, Any] = {}
                if tr_tok is not None:
                    cond_kw[kwarg_name] = tr_tok.to(esm3_device).unsqueeze(0)
                step_bits: list[float] = []
                seq_z_parts: list[np.ndarray] = []
                seq_y_parts: list[np.ndarray] = []
                seq_w_parts: list[np.ndarray] = []
                for step in range(n_steps):
                    if mode == "mlm_15":
                        m = deterministic_fixed_rate_mask(
                            seq_i, seq_len, draw_idx=step, mask_rate=0.15, eval_seed=eval_seed + 100
                        )
                    else:
                        m, _mc, _u = deterministic_mdm_stratum_mask(
                            seq_i, seq_len, stratum=step, n_strata=n_steps, eval_seed=eval_seed
                        )
                    pos = np.flatnonzero(m)
                    pos_t = torch.as_tensor(1 + pos, dtype=torch.long, device=esm3_device)
                    masked_seq = base_seq.clone()
                    masked_seq[pos_t] = mask_id
                    out = esm3_model.forward(sequence_tokens=masked_seq.unsqueeze(0), **cond_kw)
                    logits = out.sequence_logits[0].float()
                    z20 = aa20_restricted_logits(logits.index_select(0, pos_t), aa20_ids_t)
                    y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in pos], dtype=np.int64)
                    y_t = torch.as_tensor(y_np, dtype=torch.long, device=esm3_device)
                    ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                    step_bits.append(float(ce_bits.mean().item()))
                    w_site = np.full(len(pos), float(seq_len) / float(n_steps * len(pos)), dtype=np.float64)
                    seq_z_parts.append(z20.detach().cpu().numpy())
                    seq_y_parts.append(y_np)
                    seq_w_parts.append(w_site)
                local_rows.append(
                    (
                        seq_i,
                        (
                            float(np.mean(step_bits)),
                            np.concatenate(seq_z_parts, axis=0),
                            np.concatenate(seq_y_parts, axis=0),
                            np.concatenate(seq_w_parts, axis=0),
                        ),
                    )
                )

        gathered = gather_indexed_objects(local_rows, is_distributed=ctx.is_distributed)
        seq_bits: list[float] = []
        cal = _CalibrationBuffer(seed=eval_seed + 61)
        for _seq_i, (s_bit, s_z, s_y, s_w) in gathered:
            seq_bits.append(float(s_bit))
            cal.add(s_z, s_y, weights=s_w)

        z, y, w = cal.finalize()
        summary = summarize_scored_sequences(seq_bits, seq_lens, logits_20=z, targets_20=y, weights=w)
        return ScoredSetResult(record_ids=list(rec_ids), seq_bits=seq_bits, seq_lengths=seq_lens, summary=summary)

    rng = np.random.default_rng(int(eval_seed) + 888)
    track_results: dict[str, Any] = {}

    panel = list(bundle.paired_3d_panel)
    if max_panel_per_group > 0:
        grouped: dict[str, list[Paired3DRecord]] = defaultdict(list)
        for r in panel:
            grouped[r.domain_group].append(r)
        panel = []
        for g in sorted(grouped):
            panel.extend(grouped[g][:max_panel_per_group])

    for tr in tracks:
        tr_low = tr.strip().lower()
        if tr_low in ("ss8", "sasa"):
            my_p_indices = lpt_partition_indices(
                [float(max(1, len(r.sequence))) for r in panel],
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            local_enc: list[tuple[int, tuple[str, str, np.ndarray]]] = []
            for p_idx in my_p_indices:
                r = panel[p_idx]
                coords_4 = bundle.load_coords(r.coords_key)
                atom37 = _coords_ncaco_to_atom37(coords_4)
                chain = ProteinChain.from_backbone_atom_coordinates(
                    torch.from_numpy(coords_4[:, :3, :]).unsqueeze(0)
                )
                if tr_low == "ss8":
                    try:
                        ss8_str = "".join(str(c) for c in chain.dssp())
                    except FileNotFoundError:
                        import biotite.structure as bs  # type: ignore

                        sse = bs.annotate_sse(chain.atom_array_no_insertions)
                        ss_map = {"a": "H", "b": "E", "c": "C"}
                        ss8_str = "".join(ss_map.get(str(x), "C") for x in sse)
                    if len(ss8_str) != len(r.sequence):
                        del atom37
                        continue
                    pt = esm3_model.encode(ESMProtein(sequence=r.sequence, secondary_structure=ss8_str))
                    t_true_np = pt.secondary_structure.detach().cpu().numpy()
                else:
                    sasa_arr = [float(x) if np.isfinite(x) else None for x in chain.sasa()]
                    if len(sasa_arr) != len(r.sequence):
                        del atom37
                        continue
                    pt = esm3_model.encode(ESMProtein(sequence=r.sequence, sasa=sasa_arr))
                    t_true_np = pt.sasa.detach().cpu().numpy()
                local_enc.append((p_idx, (r.record_id, r.sequence, t_true_np)))
                del atom37

            gathered_enc = gather_indexed_objects(local_enc, is_distributed=ctx.is_distributed)
            rec_ids: list[str] = []
            seqs: list[str] = []
            true_toks: list[torch.Tensor] = []
            shuf_toks: list[torch.Tensor] = []
            for _p_idx, (r_id, r_seq, t_true_np) in gathered_enc:
                t_true = torch.from_numpy(t_true_np)
                # Permute interior residue tokens [1:-1], preserving BOS/EOS special tokens.
                t_shuf = t_true.clone()
                if t_shuf.shape[0] > 2:
                    perm = torch.as_tensor(rng.permutation(t_shuf.shape[0] - 2), dtype=torch.long)
                    t_shuf[1:-1] = t_true[1:-1][perm]
                rec_ids.append(r_id)
                seqs.append(r_seq)
                true_toks.append(t_true)
                shuf_toks.append(t_shuf)

            per_readout: dict[str, Any] = {}
            for r_name, n_st in (("mlm_15", int(n_mlm15_draws)), ("mdm_16", int(n_mdm_strata))):
                if n_st <= 0:
                    continue
                res_true = _score_esm3_track(rec_ids, seqs, tr_low, true_toks, mode=r_name, n_steps=n_st)
                res_empty = _score_esm3_track(
                    rec_ids, seqs, tr_low, [None] * len(rec_ids), mode=r_name, n_steps=n_st
                )
                res_shuf = _score_esm3_track(rec_ids, seqs, tr_low, shuf_toks, mode=r_name, n_steps=n_st)
                per_readout[r_name] = compute_panmodal_b_ext_contrast(
                    res_true, empty=res_empty, shuffled=res_shuf
                )
            track_results[tr_low] = {
                "panel_name": "open_audit_bundle_paired_3d_panel",
                "readouts": per_readout,
            }

        elif tr_low == "function":
            f_recs = list(function_records or ())
            if not f_recs:
                track_results["function"] = {
                    "panel_name": "none",
                    "status": "no_function_records_supplied",
                    "readouts": {},
                }
                continue
            ftok = esm3_model.tokenizers.function
            kw_vocab = set(getattr(ftok, "keyword_to_index", {}).keys())
            ipr_vocab = set(getattr(ftok, "interpro_to_index", {}).keys())

            def _map_to_esm3_labels(raw_text: str) -> list[str]:
                found: list[str] = []
                for chunk in raw_text.split(";"):
                    c = chunk.strip()
                    if not c:
                        continue
                    if c in ipr_vocab:
                        found.append(c)
                        continue
                    low = c.lower()
                    if low in kw_vocab:
                        found.append(low)
                        continue
                    words = re.findall(r"[a-z0-9]+", low)
                    for i in range(len(words) - 1):
                        bg = f"{words[i]} {words[i + 1]}"
                        if bg in kw_vocab:
                            found.append(bg)
                    for w in words:
                        if w in kw_vocab:
                            found.append(w)
                return list(dict.fromkeys(found))[:16]

            my_f_indices = lpt_partition_indices(
                [float(max(1, len(r.sequence))) for r in f_recs],
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            local_f: list[tuple[int, tuple[str, str, np.ndarray, np.ndarray]]] = []
            for f_idx in my_f_indices:
                r = f_recs[f_idx]
                seq_len = len(r.sequence)
                true_labels = _map_to_esm3_labels(r.tag_value)
                shuf_labels = _map_to_esm3_labels(r.tag_shuffled_value)
                if not true_labels or not shuf_labels:
                    continue
                fa_true = [FunctionAnnotation(label=lbl, start=1, end=seq_len) for lbl in true_labels]
                fa_shuf = [FunctionAnnotation(label=lbl, start=1, end=seq_len) for lbl in shuf_labels]
                pt_true = esm3_model.encode(ESMProtein(sequence=r.sequence, function_annotations=fa_true))
                pt_shuf = esm3_model.encode(ESMProtein(sequence=r.sequence, function_annotations=fa_shuf))
                if getattr(pt_true, "function", None) is None or getattr(pt_shuf, "function", None) is None:
                    continue
                local_f.append(
                    (
                        f_idx,
                        (
                            r.record_id,
                            r.sequence,
                            pt_true.function.detach().cpu().numpy(),
                            pt_shuf.function.detach().cpu().numpy(),
                        ),
                    )
                )

            gathered_f = gather_indexed_objects(local_f, is_distributed=ctx.is_distributed)
            rec_ids = []
            seqs = []
            true_toks = []
            shuf_toks = []
            for _f_idx, (r_id, r_seq, f_true_np, f_shuf_np) in gathered_f:
                rec_ids.append(r_id)
                seqs.append(r_seq)
                true_toks.append(torch.from_numpy(f_true_np))
                shuf_toks.append(torch.from_numpy(f_shuf_np))

            per_readout = {}
            if rec_ids:
                for r_name, n_st in (("mlm_15", int(n_mlm15_draws)), ("mdm_16", int(n_mdm_strata))):
                    if n_st <= 0:
                        continue
                    res_true = _score_esm3_track(rec_ids, seqs, "function", true_toks, mode=r_name, n_steps=n_st)
                    res_empty = _score_esm3_track(
                        rec_ids, seqs, "function", [None] * len(rec_ids), mode=r_name, n_steps=n_st
                    )
                    res_shuf = _score_esm3_track(rec_ids, seqs, "function", shuf_toks, mode=r_name, n_steps=n_st)
                    per_readout[r_name] = compute_panmodal_b_ext_contrast(
                        res_true, empty=res_empty, shuffled=res_shuf
                    )
            track_results["function"] = {
                "panel_name": "swissprot_go_function_panel",
                "readouts": per_readout,
            }

    report = {
        "schema_version": PANMODAL_REPORT_SCHEMA,
        "created_utc": _now_utc(),
        "modality": "esm3_non3d_tracks",
        "modality_subtype": "esm3_auxiliary_tracks",
        "model": ev.metadata(),
        "panel_name": "open_audit_bundle_and_swissprot_go",
        "eval_config": {
            "H0_bits_aa20": H0_BITS,
            "tracks": list(tracks),
            "n_mlm15_draws": int(n_mlm15_draws),
            "n_mdm_strata": int(n_mdm_strata),
            "max_panel_per_group": int(max_panel_per_group),
            "eval_seed": int(eval_seed),
        },
        "results": track_results,
        "wall_seconds": round(time.monotonic() - t0, 3),
    }
    del ev
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


# --------------------------------------------------------------------------- #
# 6. Unified Pan-Modal B_ext(Z) Table Builder (Joining Modalities A + B + C)
# --------------------------------------------------------------------------- #


ROW_ORIGIN_OPEN_MODEL_MEASURED = "open_model_measured"
ROW_ORIGIN_CONTROLLED_REFERENCE = "controlled_reference"
ROW_ORIGIN_ARCHITECTURALLY_UNDEFINED = "architecturally_undefined_note"


def classify_panmodal_row_origin(row: Mapping[str, Any]) -> str:
    """Deterministically classify each pan-modal row into one of three disjoint provenance classes."""
    explicit = str(row.get("row_origin") or "").strip()
    if explicit in (
        ROW_ORIGIN_OPEN_MODEL_MEASURED,
        ROW_ORIGIN_CONTROLLED_REFERENCE,
        ROW_ORIGIN_ARCHITECTURALLY_UNDEFINED,
    ):
        return explicit
    if (
        str(row.get("model_id", "")).strip().lower() == "prime-690m"
        or str(row.get("readout", "")).strip() == "architectural_audit"
        or str(row.get("modality_role", "")).strip() == "output_regression_head_only"
    ):
        return ROW_ORIGIN_ARCHITECTURALLY_UNDEFINED
    if str(row.get("modality_subtype", "")).strip() == "controlled_struct_cond_3di" or str(
        row.get("model_id", "")
    ).startswith("controlled-"):
        return ROW_ORIGIN_CONTROLLED_REFERENCE
    return ROW_ORIGIN_OPEN_MODEL_MEASURED


def build_prime_690m_architectural_row() -> dict[str, Any]:
    """Explicit 0.0-bit architectural negative entry for ``Prime-690M`` (output-head-only OGT)."""
    return {
        "row_origin": ROW_ORIGIN_ARCHITECTURALLY_UNDEFINED,
        "modality": "env_or_tag",
        "modality_subtype": "env_topt_output_head_only",
        "modality_role": "output_regression_head_only",
        "model_id": "prime-690m",
        "family_kind": "mlm_auxiliary_regression",
        "readout": "architectural_audit",
        "panel_name": "architectural_negative_control",
        "stratum": "all_topt_regimes",
        "n_sequences": 0,
        "n_residues": 0,
        "H_cond_raw": None,
        "H_cond_cal": None,
        "Delta_cal_cond": None,
        "H_empty_raw": None,
        "H_empty_cal": None,
        "H_shuf_raw": None,
        "H_shuf_cal": None,
        "b_ext_vs_empty_raw": 0.0,
        "b_ext_vs_empty_cal": 0.0,
        "b_ext_vs_shuffled_raw": 0.0,
        "b_ext_vs_shuffled_cal": 0.0,
        "prior_shift_raw": 0.0,
        "se_b_ext_vs_empty": None,
        "se_b_ext_vs_shuffled": None,
        "effective_depth_mean_neff": None,
        "source_file": "modeling_proprime.py",
        "notes": PRIME_690M_ARCHITECTURAL_NOTE,
    }


def _make_table_row(
    *,
    modality: str,
    modality_subtype: str,
    model_id: str,
    family_kind: str,
    readout: str,
    panel_name: str,
    stratum: str,
    contrast: Mapping[str, Any],
    modality_role: str = "input_conditioning",
    row_origin: str = ROW_ORIGIN_OPEN_MODEL_MEASURED,
    effective_depth_mean_neff: float | None = None,
    source_file: str = "",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "row_origin": str(row_origin),
        "modality": str(modality),
        "modality_subtype": str(modality_subtype),
        "modality_role": str(modality_role),
        "model_id": str(model_id),
        "family_kind": str(family_kind),
        "readout": str(readout),
        "panel_name": str(panel_name),
        "stratum": str(stratum),
        "n_sequences": int(contrast.get("n_sequences", 0)),
        "n_residues": int(contrast.get("n_residues", 0)),
        "H_cond_raw": nullable_float(contrast.get("H_cond_raw_bits_per_res")),
        "H_cond_cal": nullable_float(contrast.get("H_cond_cal_bits_per_res")),
        "Delta_cal_cond": nullable_float(contrast.get("Delta_cal_cond_bits")),
        "H_empty_raw": nullable_float(contrast.get("H_empty_raw_bits_per_res")),
        "H_empty_cal": nullable_float(contrast.get("H_empty_cal_bits_per_res")),
        "H_shuf_raw": nullable_float(contrast.get("H_shuf_raw_bits_per_res")),
        "H_shuf_cal": nullable_float(contrast.get("H_shuf_cal_bits_per_res")),
        "b_ext_vs_empty_raw": nullable_float(contrast.get("b_ext_vs_empty_raw_bits_per_res")),
        "b_ext_vs_empty_cal": nullable_float(contrast.get("b_ext_vs_empty_cal_bits_per_res")),
        "b_ext_vs_shuffled_raw": nullable_float(contrast.get("b_ext_vs_shuffled_raw_bits_per_res")),
        "b_ext_vs_shuffled_cal": nullable_float(contrast.get("b_ext_vs_shuffled_cal_bits_per_res")),
        "prior_shift_raw": nullable_float(contrast.get("prior_shift_raw_bits_per_res")),
        "se_b_ext_vs_empty": nullable_float(contrast.get("se_b_ext_vs_empty_bits_per_res")),
        "se_b_ext_vs_shuffled": nullable_float(contrast.get("se_b_ext_vs_shuffled_bits_per_res")),
        "effective_depth_mean_neff": nullable_float(effective_depth_mean_neff),
        "source_file": str(source_file),
        "notes": str(notes),
    }


def ingest_existing_3d_open_audits(
    open_audit_dir: Path | str | None,
    *,
    multimodal_summary_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Ingest existing 3D structure $b_{\\mathrm{ext}}(Z)$ measurements from open_model_audit & struct_cond."""
    rows: list[dict[str, Any]] = []

    if open_audit_dir is not None:
        audit_dir = Path(open_audit_dir).expanduser()
        if audit_dir.is_dir():
            for jf in sorted(audit_dir.glob("audit_*.json")):
                if jf.name == "audit_summary.json":
                    continue
                data = json.loads(jf.read_text(encoding="utf-8"))
                p3 = data.get("paired_3d_panel")
                if not isinstance(p3, Mapping):
                    continue
                meta = data.get("model", {})
                model_id = str(meta.get("model_id", jf.stem.removeprefix("audit_")))
                family_kind = str(meta.get("family_kind", "structure_conditioned"))

                scopes: list[tuple[str, Mapping[str, Any]]] = []
                if isinstance(p3.get("overall"), Mapping):
                    scopes.append(("overall", p3["overall"]))
                for grp, gnode in sorted((p3.get("by_domain_group") or {}).items()):
                    if isinstance(gnode, Mapping):
                        scopes.append((str(grp), gnode))

                for scope_name, node in scopes:
                    if "ar_3d_perm_avg" in node:
                        shuf_mpnn = (node.get("h_shuffled") or {}).get("ar_3d_perm_avg")
                        contrast = compute_panmodal_b_ext_contrast(
                            node["ar_3d_perm_avg"], empty=None, shuffled=shuf_mpnn
                        )
                        rows.append(
                            _make_table_row(
                                modality="3d_structure",
                                modality_subtype="3d_backbone_inverse_folding",
                                model_id=model_id,
                                family_kind=family_kind,
                                readout="ar_3d_perm_avg",
                                panel_name="open_audit_bundle_paired_3d_panel",
                                stratum=scope_name,
                                contrast=contrast,
                                source_file=jf.name,
                                notes=(
                                    "Inverse-folding paired true vs shuffled 3D control."
                                    if shuf_mpnn is not None
                                    else "Inverse-folding only (no Z=empty mode); backfill shuffled control for b_ext_vs_shuffled."
                                ),
                            )
                        )
                    elif "conditioned_full_3di" in node:
                        uncond = node.get("unconditioned_null_Z") or {}
                        shuf_3di_map = node.get("shuffled_3di") or {}
                        for vkey, vlabel in (
                            ("conditioned_full_3di", "full_3di"),
                            ("conditioned_context_only_3di", "context_only_3di"),
                        ):
                            c_map = node.get(vkey) or {}
                            s_map = shuf_3di_map.get(vlabel) or {}
                            for readout in ("mlm_15", "mdm_16", "loo"):
                                if readout in c_map:
                                    shuf_node = s_map.get(readout) if isinstance(s_map, Mapping) else None
                                    contrast = compute_panmodal_b_ext_contrast(
                                        c_map[readout], empty=uncond.get(readout), shuffled=shuf_node
                                    )
                                    rows.append(
                                        _make_table_row(
                                            modality="3d_structure",
                                            modality_subtype=f"3di_{vlabel}",
                                            model_id=model_id,
                                            family_kind=family_kind,
                                            readout=readout,
                                            panel_name="open_audit_bundle_paired_3d_panel",
                                            stratum=scope_name,
                                            contrast=contrast,
                                            source_file=jf.name,
                                            notes=(
                                                "Ingested from open_model_audit (paired true/empty/shuffled 3Di)."
                                                if shuf_node is not None
                                                else "Ingested from open_model_audit (vs_shuffled pending backfill)."
                                            ),
                                        )
                                    )
                    elif "conditioned_3d" in node:
                        uncond = node.get("unconditioned_null_Z") or {}
                        c_map = node.get("conditioned_3d") or {}
                        shuf_map = node.get("shuffled_3d") or {}
                        eff_sub = (
                            "3d_backbone_continuous_diffusion"
                            if "prodit" in model_id.lower()
                            else "3d_backbone_tokens"
                        )
                        for readout in ("mlm_15", "mdm_16", "loo"):
                            if readout in c_map:
                                shuf_node = shuf_map.get(readout) if isinstance(shuf_map, Mapping) else None
                                contrast = compute_panmodal_b_ext_contrast(
                                    c_map[readout], empty=uncond.get(readout), shuffled=shuf_node
                                )
                                rows.append(
                                    _make_table_row(
                                        modality="3d_structure",
                                        modality_subtype=eff_sub,
                                        model_id=model_id,
                                        family_kind=family_kind,
                                        readout=readout,
                                        panel_name="open_audit_bundle_paired_3d_panel",
                                        stratum=scope_name,
                                        contrast=contrast,
                                        source_file=jf.name,
                                        notes=(
                                            "Ingested from open_model_audit (paired true/empty/shuffled 3D)."
                                            if shuf_node is not None
                                            else "Ingested from open_model_audit (vs_shuffled pending backfill)."
                                        ),
                                    )
                                )

    if multimodal_summary_path is not None:
        mpath = Path(multimodal_summary_path).expanduser()
        if mpath.is_file():
            mdata = json.loads(mpath.read_text(encoding="utf-8"))
            clean_rescore = mdata.get("clean_rescore_e200") or {}
            for item in clean_rescore.get("paired_struct_cond_vs_pure_seq") or ():
                scale = str(item.get("scale_id", ""))
                obj = str(item.get("objective", ""))
                ep = int(item.get("epoch", 200))
                rows.append(
                    {
                        "row_origin": ROW_ORIGIN_CONTROLLED_REFERENCE,
                        "modality": "3d_structure",
                        "modality_subtype": "controlled_struct_cond_3di",
                        "modality_role": "input_conditioning",
                        "model_id": f"controlled-struct-cond-{scale}-{obj}-e{ep}",
                        "family_kind": obj,
                        "readout": obj,
                        "panel_name": "internal_foldseek_unseen_fold",
                        "stratum": "unseen_fold",
                        "n_sequences": int((mdata.get("internal_foldseek_unseen_fold") or {}).get("n_sequences", 0)),
                        "n_residues": int((mdata.get("internal_foldseek_unseen_fold") or {}).get("total_tokens", 0)),
                        "H_cond_raw": None,
                        "H_cond_cal": None,
                        "Delta_cal_cond": nullable_float(item.get("Delta_cal_other")),
                        "H_empty_raw": None,
                        "H_empty_cal": None,
                        "H_shuf_raw": None,
                        "H_shuf_cal": None,
                        "b_ext_vs_empty_raw": nullable_float(item.get("b_ext_vs_empty_raw")),
                        "b_ext_vs_empty_cal": nullable_float(item.get("b_ext_vs_empty_cal")),
                        "b_ext_vs_shuffled_raw": nullable_float(item.get("b_ext_vs_shuffled_raw")),
                        "b_ext_vs_shuffled_cal": nullable_float(item.get("b_ext_vs_shuffled_cal")),
                        "prior_shift_raw": None,
                        "se_b_ext_vs_empty": None,
                        "se_b_ext_vs_shuffled": None,
                        "effective_depth_mean_neff": None,
                        "source_file": mpath.name,
                        "notes": "Controlled struct_cond reference from multimodal_supply_demand_summary.json.",
                    }
                )
    return rows


def _resolve_panmodal_git_commit(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[3]),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "unknown"


def _resolve_panmodal_bundle_sha256(
    bundle_dir: Path | str | None,
    panmodal_out_dir: Path,
    open_audit_dir: Path | str | None,
) -> str:
    if bundle_dir is not None:
        mpath = Path(bundle_dir).expanduser() / "bundle_manifest.json"
        if mpath.is_file():
            return hashlib.sha256(mpath.read_bytes()).hexdigest()
    for cand in (
        panmodal_out_dir.parent / "open_audit_bundle" / "bundle_manifest.json",
        Path(__file__).resolve().parents[3]
        / "results/open_model_audit/uniref50_bit_absorption/open_audit_bundle/bundle_manifest.json",
    ):
        if cand.is_file():
            return hashlib.sha256(cand.read_bytes()).hexdigest()
    h = hashlib.sha256()
    if panmodal_out_dir.is_dir():
        for jf in sorted(panmodal_out_dir.glob("panmodal_*.json")):
            if jf.name != "panmodal_b_ext_summary.json":
                h.update(jf.name.encode("utf-8"))
                h.update(hashlib.sha256(jf.read_bytes()).digest())
    if open_audit_dir is not None and Path(open_audit_dir).expanduser().is_dir():
        for jf in sorted(Path(open_audit_dir).expanduser().glob("audit_*.json")):
            if jf.name != "audit_summary.json":
                h.update(jf.name.encode("utf-8"))
                h.update(hashlib.sha256(jf.read_bytes()).digest())
    return h.hexdigest()


def _aggregate_panmodal_subset(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize finite b_ext statistics over a specified row subset and per modality."""

    def _finite_stats(vals: Sequence[float | None]) -> dict[str, Any]:
        arr = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        if not arr:
            return {"n_valid": 0, "mean": None, "median": None, "min": None, "max": None}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "n_valid": int(a.size),
            "mean": round(float(a.mean()), 5),
            "median": round(float(np.median(a)), 5),
            "min": round(float(a.min()), 5),
            "max": round(float(a.max()), 5),
        }

    by_mod: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_mod[str(r["modality"])].append(r)

    mod_summaries: dict[str, Any] = {}
    for mod, mrows in sorted(by_mod.items()):
        mod_summaries[mod] = {
            "n_rows": len(mrows),
            "n_models_distinct": len({str(r["model_id"]) for r in mrows}),
            "b_ext_vs_empty_raw": _finite_stats([r.get("b_ext_vs_empty_raw") for r in mrows]),
            "b_ext_vs_empty_cal": _finite_stats([r.get("b_ext_vs_empty_cal") for r in mrows]),
            "b_ext_vs_shuffled_raw": _finite_stats([r.get("b_ext_vs_shuffled_raw") for r in mrows]),
            "b_ext_vs_shuffled_cal": _finite_stats([r.get("b_ext_vs_shuffled_cal") for r in mrows]),
        }

    return {
        "n_rows": len(rows),
        "n_models_distinct": len({str(r["model_id"]) for r in rows}),
        "modalities_present": sorted(by_mod.keys()),
        "b_ext_vs_empty_raw": _finite_stats([r.get("b_ext_vs_empty_raw") for r in rows]),
        "b_ext_vs_empty_cal": _finite_stats([r.get("b_ext_vs_empty_cal") for r in rows]),
        "b_ext_vs_shuffled_raw": _finite_stats([r.get("b_ext_vs_shuffled_raw") for r in rows]),
        "b_ext_vs_shuffled_cal": _finite_stats([r.get("b_ext_vs_shuffled_cal") for r in rows]),
        "by_modality": mod_summaries,
    }


def build_unified_panmodal_summary(
    panmodal_out_dir: Path | str,
    *,
    open_audit_dir: Path | str | None = None,
    multimodal_summary_path: Path | str | None = None,
    bundle_dir: Path | str | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Assemble the unified Pan-Modal $B_{\\mathrm{ext}}(Z)$ table across Modalities A, B, and C."""
    out_dir = Path(panmodal_out_dir).expanduser().resolve()
    table_rows: list[dict[str, Any]] = []
    backfilled_3d_keys: set[tuple[str, str, str, str]] = set()

    if out_dir.is_dir():
        for jf in sorted(out_dir.glob("panmodal_*.json")):
            if jf.name == "panmodal_b_ext_summary.json":
                continue
            data = json.loads(jf.read_text(encoding="utf-8"))
            if data.get("schema_version") != PANMODAL_REPORT_SCHEMA:
                continue
            modality = str(data.get("modality", "unknown"))
            subtype = str(data.get("modality_subtype", modality))
            meta = data.get("model") or {}
            model_id = str(meta.get("model_id", jf.stem))
            family_kind = str(meta.get("family_kind", "unknown"))
            primary_readout = str(meta.get("primary_readout", "unknown"))
            panel_name = str(data.get("panel_name", "unknown"))
            results = data.get("results") or {}

            if modality == "msa":
                for section_key, section_sub in (
                    ("natural_neff_strata", "msa_natural_strata"),
                    ("controlled_neff_ladder", "msa_controlled_neff_ladder"),
                ):
                    for stratum, contrast in (results.get(section_key) or {}).items():
                        if not isinstance(contrast, Mapping) or int(contrast.get("n_sequences", 0)) == 0:
                            continue
                        mean_neff = contrast.get("mean_realized_neff", contrast.get("mean_neff"))
                        table_rows.append(
                            _make_table_row(
                                modality="homologous_msa",
                                modality_subtype=section_sub,
                                model_id=model_id,
                                family_kind=family_kind,
                                readout=primary_readout,
                                panel_name=panel_name,
                                stratum=str(stratum),
                                contrast=contrast,
                                effective_depth_mean_neff=mean_neff,
                                source_file=jf.name,
                            )
                        )
            elif modality == "env_or_tag":
                if isinstance(results.get("overall"), Mapping):
                    table_rows.append(
                        _make_table_row(
                            modality="env_or_tag",
                            modality_subtype=subtype,
                            model_id=model_id,
                            family_kind=family_kind,
                            readout=primary_readout,
                            panel_name=panel_name,
                            stratum="overall",
                            contrast=results["overall"],
                            source_file=jf.name,
                        )
                    )
                for stratum, contrast in (results.get("by_stratum") or {}).items():
                    if isinstance(contrast, Mapping):
                        table_rows.append(
                            _make_table_row(
                                modality="env_or_tag",
                                modality_subtype=subtype,
                                model_id=model_id,
                                family_kind=family_kind,
                                readout=primary_readout,
                                panel_name=panel_name,
                                stratum=str(stratum),
                                contrast=contrast,
                                source_file=jf.name,
                            )
                        )
                for psrc, contrast in sorted((results.get("by_panel_source") or {}).items()):
                    if isinstance(contrast, Mapping):
                        table_rows.append(
                            _make_table_row(
                                modality="env_or_tag",
                                modality_subtype=subtype,
                                model_id=model_id,
                                family_kind=family_kind,
                                readout=primary_readout,
                                panel_name=panel_name,
                                stratum=f"panel_source:{psrc}",
                                contrast=contrast,
                                source_file=jf.name,
                                notes=f"Stratified by panel_source={psrc} (separating post-cutoff unseen_homolog from pre-cutoff Swiss-Prot).",
                            )
                        )
            elif modality == "esm3_non3d_tracks":
                for track_name, tnode in sorted(results.items()):
                    if not isinstance(tnode, Mapping):
                        continue
                    t_panel = str(tnode.get("panel_name", panel_name))
                    for r_name, contrast in sorted((tnode.get("readouts") or {}).items()):
                        if not isinstance(contrast, Mapping):
                            continue
                        eff_mod = "env_or_tag" if track_name == "function" else "3d_structure"
                        table_rows.append(
                            _make_table_row(
                                modality=eff_mod,
                                modality_subtype=f"esm3_{track_name}_track",
                                model_id=model_id,
                                family_kind=family_kind,
                                readout=r_name,
                                panel_name=t_panel,
                                stratum="overall",
                                contrast=contrast,
                                source_file=jf.name,
                                notes=f"ESM-3 auxiliary input track ({track_name}_tokens) vs empty and permuted/swapped control.",
                            )
                        )
            elif modality == "3d_structure":
                scopes: list[tuple[str, Mapping[str, Any]]] = []
                if isinstance(results.get("overall"), Mapping):
                    scopes.append(("overall", results["overall"]))
                for grp, gnode in sorted((results.get("by_domain_group") or {}).items()):
                    if isinstance(gnode, Mapping):
                        scopes.append((str(grp), gnode))
                for scope_name, rmap in scopes:
                    for readout_key, contrast in sorted(rmap.items()):
                        if not isinstance(contrast, Mapping):
                            continue
                        if "__" in readout_key:
                            r_name, v_sub = readout_key.split("__", 1)
                            eff_sub = f"3di_{v_sub}"
                        else:
                            r_name = readout_key
                            eff_sub = subtype
                        backfilled_3d_keys.add((model_id, eff_sub, r_name, scope_name))
                        table_rows.append(
                            _make_table_row(
                                modality="3d_structure",
                                modality_subtype=eff_sub,
                                model_id=model_id,
                                family_kind=family_kind,
                                readout=r_name,
                                panel_name=panel_name,
                                stratum=scope_name,
                                contrast=contrast,
                                source_file=jf.name,
                                notes="Direct paired true/empty/shuffled 3D evaluation.",
                            )
                        )

    # Merge existing open_model_audit 3D rows (preferring backfilled rows with vs_shuffled when present).
    ingested_3d = ingest_existing_3d_open_audits(
        open_audit_dir, multimodal_summary_path=multimodal_summary_path
    )
    for row in ingested_3d:
        key = (row["model_id"], row["modality_subtype"], row["readout"], row["stratum"])
        if key not in backfilled_3d_keys:
            table_rows.append(row)

    # Always include the explicit 0.0-bit architectural negative control row for Prime-690M.
    if not any(r["model_id"] == "prime-690m" for r in table_rows):
        table_rows.append(build_prime_690m_architectural_row())

    for r in table_rows:
        r["row_origin"] = classify_panmodal_row_origin(r)

    # Sort deterministically by modality -> subtype -> model_id -> readout -> stratum.
    mod_rank = {"3d_structure": 0, "homologous_msa": 1, "env_or_tag": 2}
    table_rows.sort(
        key=lambda r: (
            mod_rank.get(r["modality"], 99),
            r["modality_subtype"],
            r["model_id"],
            r["readout"],
            r["stratum"],
        )
    )

    open_measured_rows = [r for r in table_rows if r["row_origin"] == ROW_ORIGIN_OPEN_MODEL_MEASURED]
    controlled_ref_rows = [r for r in table_rows if r["row_origin"] == ROW_ORIGIN_CONTROLLED_REFERENCE]
    arch_undef_rows = [r for r in table_rows if r["row_origin"] == ROW_ORIGIN_ARCHITECTURALLY_UNDEFINED]
    measured_combined_rows = open_measured_rows + controlled_ref_rows

    row_origin_counts = {
        ROW_ORIGIN_OPEN_MODEL_MEASURED: len(open_measured_rows),
        ROW_ORIGIN_CONTROLLED_REFERENCE: len(controlled_ref_rows),
        ROW_ORIGIN_ARCHITECTURALLY_UNDEFINED: len(arch_undef_rows),
        "total_rows": len(table_rows),
    }

    modalities_present = sorted({r["modality"] for r in table_rows})
    summary: dict[str, Any] = {
        "schema_version": PANMODAL_SUMMARY_SCHEMA,
        "generated_utc": _now_utc(),
        "git_commit": _resolve_panmodal_git_commit(git_commit),
        "bundle_sha256": _resolve_panmodal_bundle_sha256(bundle_dir, out_dir, open_audit_dir),
        "H0_bits_aa20": H0_BITS,
        "architectural_notes": {
            "prime-690m": PRIME_690M_ARCHITECTURAL_NOTE,
        },
        "row_origin_counts": row_origin_counts,
        "counts": {
            "n_rows": len(table_rows),
            "row_origin_counts": row_origin_counts,
            "modalities_present": modalities_present,
            "n_models_distinct": len({r["model_id"] for r in table_rows}),
            "n_models_open_measured": len({r["model_id"] for r in open_measured_rows}),
        },
        "aggregations": {
            "open_model_measured": _aggregate_panmodal_subset(open_measured_rows),
            "controlled_reference": _aggregate_panmodal_subset(controlled_ref_rows),
            "combined_measured_excl_undefined": _aggregate_panmodal_subset(measured_combined_rows),
            "combined_all_rows": _aggregate_panmodal_subset(table_rows),
        },
        "rows": table_rows,
    }
    assert_no_forbidden_infra_strings(summary, label="panmodal_b_ext_summary")
    return summary


def render_panmodal_markdown_table(summary: Mapping[str, Any]) -> str:
    """Render the unified Pan-Modal $B_{\\mathrm{ext}}(Z)$ table as clean GitHub Markdown."""
    def _fmt(val: Any, digits: int = 3) -> str:
        f = nullable_float(val)
        return "null" if f is None else f"{f:.{digits}f}"

    roc = summary.get("row_origin_counts") or {}
    lines = [
        "# Pan-Modal External Supply $B_{\\mathrm{ext}}(Z)$ Table (Strict 20-AA Protocol)",
        "",
        f"Generated UTC: `{summary.get('generated_utc', '')}` | $H_0 = \\log_2 20 = {H0_BITS:.6f}$ bits/res",
        (
            f"Row origins: `open_model_measured={roc.get('open_model_measured', 0)}`, "
            f"`controlled_reference={roc.get('controlled_reference', 0)}`, "
            f"`architecturally_undefined_note={roc.get('architecturally_undefined_note', 0)}` "
            f"(`total_rows={roc.get('total_rows', len(summary.get('rows', ())))}`)"
        ),
        "",
        "| Origin | Modality | Subtype | Role | Model | Readout | Stratum | N | $N_{\\mathrm{eff}}$ | $H_{\\mathrm{cond}}^{\\mathrm{raw}}$ | $H_{\\mathrm{cond}}^{\\mathrm{cal}}$ | $\\Delta_{\\mathrm{cal}}$ | $b_{\\mathrm{ext}}^{\\mathrm{vs\\_empty}}$ (raw / cal) | $b_{\\mathrm{ext}}^{\\mathrm{vs\\_shuf}}$ (raw / cal) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary.get("rows", ()):
        b_emp = f"{_fmt(r.get('b_ext_vs_empty_raw'))} / {_fmt(r.get('b_ext_vs_empty_cal'))}"
        b_shf = f"{_fmt(r.get('b_ext_vs_shuffled_raw'))} / {_fmt(r.get('b_ext_vs_shuffled_cal'))}"
        lines.append(
            f"| {r.get('row_origin', 'open_model_measured')} | {r['modality']} | {r['modality_subtype']} | {r.get('modality_role', 'input_conditioning')} | {r['model_id']} | {r['readout']} | "
            f"{r['stratum']} | {r['n_sequences']} | {_fmt(r.get('effective_depth_mean_neff'), 1)} | "
            f"{_fmt(r.get('H_cond_raw'))} | {_fmt(r.get('H_cond_cal'))} | {_fmt(r.get('Delta_cal_cond'))} | "
            f"{b_emp} | {b_shf} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_panmodal_report(path: Path, report: Mapping[str, Any]) -> str:
    """Validate infrastructure hygiene and atomically persist a pan-modal JSON report with `.sha256`."""
    assert_no_forbidden_infra_strings(report, label=path.name)
    return atomic_write_json_with_sha256(path, report)
