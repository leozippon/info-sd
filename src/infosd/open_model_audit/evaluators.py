"""Unified 4-family open-source PLM information evaluator (`open_model_audit`).

Supports four open-source PLM families with strictly uniform 20-canonical-AA
logit renormalization ($H_0 = \\log_2 20 = 4.321928$ bits/res):

1. **Causal AR PLMs** (``CausalAROpenEvaluator``):
   ProGen2 (small/base/medium/large/xlarge with native ``'1'``/``'2'`` direction
   tags), RITA, ProtGPT3, ProGen3, Dayhoff, Tranception, and generic HF CausalLM.
2. **Masked PLMs** (``MaskedLMOpenEvaluator``):
   ESM-2 (8M-15B), ESM-1b, AMPLIFY, ESM-C, ProteinGLM-MLM, Prime-690M,
   ANKH/ProtBert/CARP, and generic HF MaskedLM — measuring ALL THREE readouts:
   in-distribution 15%-mask CE (8 draws/seq), single-site LOO (16 probes/seq),
   AND 16-stratum MDM/OA joint NELBO (plus per-stratum curve testing high-mask
   OOD breakdown!).
3. **Discrete Diffusion / Order-Agnostic PLMs** (``MDMOpenEvaluator``):
   DPLM (150M-3B), EvoDiff-OA, and Stage-1/Stage-2 MDM checkpoints — primary
   16-stratum joint NELBO + 15%-mask + 16-site LOO + Eq. (3b) $\\Delta_{\\mathrm{cal}}$.
4. **Structure-Conditioned & Multi-Track PLMs**:
   - ``ProteinMPNNOpenEvaluator`` (vanilla/soluble/CA-only): permutation-averaged
     AR joint entropy + LOO strictly over AA20 (stripping ``X``) on 3D backbones.
   - ``SaProtOpenEvaluator`` (35M/650M/1.3B): paired $H(X \\mid Z=\\varnothing)$
     (``#``-ablated) vs $H(X \\mid Z_{\\mathrm{3D}})$ (Foldseek 3Di) -> exact
     $b_{\\mathrm{ext}}(Z)$.
   - ``DPLM2OpenEvaluator`` (150M/650M/bit-650M/3B): paired ``seq_only`` vs
     ``struct_conditioned`` (StructTokenizerEncoder) -> exact $b_{\\mathrm{ext}}(Z)$.
   - ``ESM3OpenEvaluator`` (esm3-sm-open-v1): unconditioned vs 3D-conditioned
     sequence track -> exact $b_{\\mathrm{ext}}(Z)$ when the ``esm`` runtime is
     installed.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from contextlib import nullcontext
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.infosd.core.precision_policy import fp32_matmul_context
from src.infosd.distributed_eval import (
    EvalDistContext,
    broadcast_object_from_rank0,
    build_canonical_batches,
    gather_indexed_objects,
    resolve_eval_dist_context,
    stripe_canonical_batches,
)

from .cohort import AuditSequenceRecord, OpenAuditBundle, Paired3DRecord, _now_utc
from .metrics import (
    AA20,
    AA20_INDEX,
    BPE_TEMP_GRID,
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_LOO_PROBES,
    DEFAULT_MDM_STRATA,
    DEFAULT_MLM15_DRAWS,
    DEPTH_BUCKET_ORDER,
    H0_BITS,
    LN2,
    aa20_restricted_logits,
    apply_bpe_temp_grid_calibration,
    compute_horvitz_thompson_corpus_estimate,
    compute_multitrack_b_ext,
    compute_paired_b_ext_with_bootstrap,
    compute_split_cluster_bootstrap,
    compute_temperature_calibrated_bits,
    compute_three_tier_decomposition,
    count_model_parameters,
    derive_seed,
    deterministic_fixed_rate_mask,
    deterministic_loo_positions,
    deterministic_mdm_stratum_mask,
    evaluate_aa20_bits_at_temperature,
    evaluate_full_vocab_seq_bits_on_temp_grid,
    fit_bpe_temp_grid_calibration,
    per_position_aa20_bits_at_temperature,
)

AUDIT_REPORT_SCHEMA = "open_model_audit_report_v1"

DEFAULT_CAUSAL_MODEL_ROOTS: tuple[Path, ...] = (
    *(Path(p) for p in os.environ.get("PLM_MODEL_ROOTS", "").split(":") if p.strip()),
    Path("/Data/public/models_R2"),
    Path("/home/lzp/models/general_plm_20261120"),
    Path("/Data/lzp/models/general_plm_20261120"),
    Path("/Data/public"),
)

_CUIHU_MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    # Masked LMs (15)
    "esm2-8m": ("esm2-8m", "esm2_t6_8M_UR50D"),
    "esm2-35m": ("esm2-35m", "esm2_t12_35M_UR50D"),
    "esm2-150m": ("esm2-150m", "esm2_t30_150M_UR50D"),
    "esm2-650m": ("esm2-650m", "esm2_650m", "esm2_t33_650M_UR50D"),
    "esm2-3b": ("esm2-3b", "esm2_t36_3B_UR50D"),
    "esm2-15b": ("esm2-15b", "esm2_t48_15B_UR50D"),
    "esmc-300m": ("esmc-300m-hf", "ESMC-300M", "ESMC-300M-hf", "esmc-300m", "esmc_300m"),
    "esmc-600m": ("esmc-600m-hf", "ESMC-600M", "ESMC-600M-hf", "esmc-600m", "esmc_600m"),
    "esmc-6b": ("esmc-6b-hf", "ESMC-6B", "ESMC-6B-hf", "esmc-6b", "esmc_6b"),
    "amplify-120m": ("amplify-120m", "AMPLIFY_120M", "AMPLIFY-120M"),
    "amplify-350m": ("amplify-350m", "AMPLIFY_350M", "AMPLIFY-350M"),
    "proteinglm-1b-mlm": ("proteinglm-1b-mlm", "ProteinGLM-1B-MLM"),
    "proteinglm-3b-mlm": ("proteinglm-3b-mlm", "ProteinGLM-3B-MLM"),
    "proteinglm-10b-mlm": ("proteinglm-10b-mlm", "ProteinGLM-10B-MLM"),
    "prime-690m": ("Prime_690M", "prime-690m", "Prime-690M", "prime_690m"),
    # Discrete diffusion (3)
    "dplm-150m": ("dplm-150m", "dplm_150m"),
    "dplm-650m": ("dplm-650m", "dplm_650m"),
    "dplm-3b": ("dplm-3b", "dplm_3b"),
    # Protein causal AR & alignment pairs (23 + companion)
    "progen2-small": ("progen2-small", "ProGen2-small"),
    "progen2-base": ("progen2-base", "ProGen2-base"),
    "progen2-medium": ("progen2-medium", "ProGen2-medium"),
    "progen2-large": ("progen2-large", "ProGen2-large"),
    "progen2-xlarge": ("progen2-xlarge", "ProGen2-xlarge"),
    "progen2-small-mix7": ("progen2-small-mix7", "ProGen2-small-mix7"),
    "progen2-small-hugohrban": ("progen2-small-hugohrban", "ProGen2-small-hugohrban"),
    "progen3-112m": ("progen3-112m", "ProGen3-112M"),
    "progen3-219m": ("progen3-219m", "ProGen3-219M"),
    "progen3-339m": ("progen3-339m", "ProGen3-339M"),
    "progen3-762m": ("progen3-762m", "ProGen3-762M"),
    "progen3-1b": ("progen3-1b", "ProGen3-1B"),
    "progen3-3b": ("progen3-3b", "ProGen3-3B"),
    "protgpt3-112m": ("ProtGPT3-112M", "protgpt3-112m", "ProtGPT3-112M_new"),
    "protgpt3-112m-new": ("ProtGPT3-112M_new",),
    "protgpt3-1.3b": ("ProtGPT3-1.3B", "protgpt3-1.3b"),
    "protgpt3-10b": ("ProtGPT3-10B", "protgpt3-10b"),
    "protgpt3-112m-dpo": ("ProtGPT3-112M-dpo", "ProtGPT3-112M-DPO", "protgpt3-112m-dpo"),
    "protgpt3-1.3b-dpo": ("ProtGPT3-1.3B-dpo", "ProtGPT3-1.3B-DPO", "protgpt3-1.3b-dpo"),
    "protgpt3-10b-dpo": ("ProtGPT3-10B-dpo", "ProtGPT3-10B-DPO", "protgpt3-10b-dpo"),
    "proteinglm-7b-clm": ("proteinglm-7b-clm", "ProteinGLM-7B-CLM"),
    "rita-xl": ("RITA_xl", "RITA-XL", "rita-xl"),
    "dayhoff-170m": ("dayhoff-170m", "Dayhoff-170m-UR50", "Dayhoff-170M"),
    "protgpt2": ("ProtGPT2", "protgpt2"),
    "zymctrl": ("ZymCTRL", "zymctrl"),
    # Multimodal 3D, multi-track & MSA (16)
    "saprot-35m": ("saprot-35m", "SaProt_35M_AF2"),
    "saprot-650m": ("saprot-650m", "SaProt_650M_AF2"),
    "saprot-650m-pdb": ("SaProt_650M_PDB", "saprot-650m-pdb"),
    "saprot-1.3b": ("saprot-1.3b", "SaProt_1.3B_AF2", "SaProt_1.3B_AFDB_OMG_NCBI"),
    "saprot-1.3b-afdb-omg-ncbi": ("SaProt_1.3B_AFDB_OMG_NCBI",),
    "dplm2-150m": ("dplm2-150m", "dplm2_150m"),
    "dplm2-650m": ("dplm2-650m", "dplm2_650m"),
    "dplm2-bit-650m": ("dplm2-bit-650m", "dplm2_bit_650m"),
    "dplm2-3b": ("dplm2-3b", "dplm2_3b"),
    "dplm2-struct-tokenizer": ("dplm2-struct-tokenizer", "dplm2_struct_tokenizer"),
    "prodit-321m": ("prodit-321m", "prodit_321m", "prodit"),
    "prodit-576m": ("prodit-576m", "prodit_576m", "prodit"),
    "esm3-sm-open-v1": ("esm3-sm-open-v1", "esm3_sm_open_v1", "esm3-1.4b", "esm3"),
    "esm3-1.4b": ("esm3-sm-open-v1", "esm3_sm_open_v1", "esm3-1.4b", "esm3"),
    "msa-transformer-100m": ("esm-msa1b-100m", "msa-transformer-100m", "esm_msa1b_t12_100M_UR50S"),
    "protgpt3-msa": ("protgpt3-msa", "ProtGPT3-MSA"),
    "dayhoff-3b-msa": ("dayhoff-3b-GR-HM-c", "Dayhoff-3b-GR-HM-c", "dayhoff-3b-msa", "Dayhoff-3b-UR90-SAM"),
    # Joint science/protein causal & adapted LLMs (7)
    "galactica-125m": ("galactica-125m", "facebook_galactica-125m"),
    "galactica-1.3b": ("galactica-1.3b", "facebook_galactica-1.3b"),
    "galactica-6.7b": ("galactica-6.7b", "facebook_galactica-6.7b"),
    "galactica-30b": ("galactica-30b", "facebook_galactica-30b"),
    "instructprotein": ("InstructProtein", "instructprotein"),
    "prollama-stage-1": ("ProLLaMA_Stage_1", "prollama-stage-1", "ProLLaMA-Stage-1"),
    "prollama": ("ProLLaMA", "prollama"),
    # Pure-text causal controls (15)
    "bygpt5-small-en": ("bygpt5-small-en", "ByGPT5-small-en"),
    "bygpt5-base-en": ("bygpt5-base-en", "ByGPT5-base-en"),
    "bygpt5-medium-en": ("bygpt5-medium-en", "ByGPT5-medium-en"),
    "dialogpt-small": ("DialoGPT-small", "dialogpt-small"),
    "gpt2": ("gpt2", "gpt2-small"),
    "gpt2-medium": ("gpt2-medium",),
    "gpt2-large": ("gpt2-large",),
    "gpt2-xl": ("gpt2-xl",),
    "llama-3.2-3b": ("Llama-3.2-3B", "llama-3.2-3b", "Meta-Llama-3.2-3B"),
    "llama-2-7b": ("Llama-2-7b-hf", "llama-2-7b", "Llama-2-7B-hf"),
    "qwen2.5-0.5b": ("Qwen2.5-0.5B", "qwen2.5-0.5b"),
    "qwen2.5-0.5b-instruct": ("Qwen2.5-0.5B-Instruct", "qwen2.5-0.5b-instruct"),
    "qwen2.5-7b": ("Qwen2.5-7B", "qwen2.5-7b"),
    "qwen2.5-32b": ("Qwen2.5-32B", "qwen2.5-32b"),
    "qwen3-8b-base": ("Qwen3-8B-Base", "qwen3-8b-base"),
    # Optional encoder-decoder diagnostic arms
    "prot-t5-xl": ("prot_t5_xl_uniref50",),
    "prot-t5-xxl": ("prot_t5_xxl_uniref50",),
    "ankh-base": ("ankh-base", "Ankh-Base"),
    # 2025-2026 official open-source SOTA PLMs
    "hyplm-flash-650m": ("hyplm-flash-650m", "hyplm-flash", "hyplm_flash", "HyPLM-Flash-650M"),
    "hyplm-flash": ("hyplm-flash-650m", "hyplm-flash", "hyplm_flash", "HyPLM-Flash-650M"),
    "profluent-e1-150m": ("profluent-e1-150m", "E1-150m", "Profluent-E1-150M", "e1-150m"),
    "profluent-e1-300m": ("profluent-e1-300m", "E1-300m", "Profluent-E1-300M", "e1-300m"),
    "profluent-e1-600m": ("profluent-e1-600m", "E1-600m", "Profluent-E1-600M", "e1-600m"),
    "e1-150m": ("profluent-e1-150m", "E1-150m", "Profluent-E1-150M", "e1-150m"),
    "e1-300m": ("profluent-e1-300m", "E1-300m", "Profluent-E1-300M", "e1-300m"),
    "e1-600m": ("profluent-e1-600m", "E1-600m", "Profluent-E1-600M", "e1-600m"),
    "prosst-2048": ("prosst-2048", "ProSST-2048"),
    "prosst-foldseek": ("prosst-foldseek", "ProSST-Foldseek"),
    "venusrem": ("venusrem", "prosst-2048", "ProSST-2048", "VenusREM"),
    "venusplm-300m": ("venusplm-300m", "VenusPLM-300M"),
    "aido-protein-16b": ("aido-protein-16b", "AIDO.Protein-16B", "GB.Protein-16B"),
    "aido-protein-rag-16b": ("aido-protein-rag-16b", "AIDO.Protein-RAG-16B", "GB.Protein-RAG-16B"),
    "proteinmpnn": ("proteinmpnn_all", "proteinmpnn", "ProteinMPNN"),
}

_PROGEN2_NAMES: frozenset[str] = frozenset(
    {
        "progen2-small",
        "progen2-base",
        "progen2-medium",
        "progen2-large",
        "progen2-xlarge",
        "progen2-small-hugohrban",
        "progen2-small-mix7",
    }
)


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
    raise ValueError(f"Unsupported dtype {dtype!r}; use float32, bfloat16, or float16")


def _precision_ctx(device: str, dtype_name: str):
    if dtype_name == "float32" and device.startswith("cuda"):
        return fp32_matmul_context(torch)
    return nullcontext()


def _summarize_seq_bits(
    seq_bits: Sequence[float],
    seq_lengths: Sequence[int],
    *,
    logits_20: np.ndarray | None = None,
    targets_20: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    records: Sequence[Any] | None = None,
    per_seq_z20: Sequence[np.ndarray] | None = None,
    per_seq_y20: Sequence[np.ndarray] | None = None,
    transferred_temperature: float | None = None,
    readout_protocol: str = "ar_aa20",
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    seed_tag: str = "split",
) -> dict[str, Any]:
    """Aggregate residue-weighted mean bits/res, SE, Eq. (3b) calibration, and cluster bootstrap."""
    if not seq_bits:
        return {
            "readout_protocol": readout_protocol,
            "n_sequences": 0,
            "n_residues": 0,
            "bits_per_res": float("nan"),
            "seq_mean_bits_per_res": float("nan"),
            "se_bits_per_res": float("nan"),
            "delta_h_bits_per_res": float("nan"),
            "calibrated_bits_per_res": float("nan"),
            "optimal_temperature": float("nan"),
            "delta_cal_bits": float("nan"),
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
        "readout_protocol": readout_protocol,
        "n_sequences": int(len(b_arr)),
        "n_residues": int(tot_res),
        "bits_per_res": w_mean,
        "seq_mean_bits_per_res": seq_mean,
        "se_bits_per_res": se_w,
        "delta_h_bits_per_res": float(H0_BITS - w_mean),
    }

    seq_cal_total_bits: np.ndarray | None = None
    eff_t: float | None = None
    if logits_20 is not None and targets_20 is not None and len(targets_20) > 0:
        cal = compute_temperature_calibrated_bits(logits_20, targets_20, weights=weights)
        in_cohort_t = float(cal["optimal_temperature"])
        in_cohort_cal = float(cal["calibrated_bits_per_res"])
        out["raw_calibration_check_bits_per_res"] = float(cal["raw_bits_per_res"])
        out["in_cohort_optimal_temperature"] = in_cohort_t
        out["in_cohort_calibrated_bits_per_res"] = in_cohort_cal
        if transferred_temperature is not None and math.isfinite(float(transferred_temperature)):
            eff_t = float(transferred_temperature)
            cal_val = float(evaluate_aa20_bits_at_temperature(logits_20, targets_20, eff_t, weights=weights))
            out["calibrated_bits_per_res"] = cal_val
            out["optimal_temperature"] = eff_t
            out["delta_cal_bits"] = float(w_mean - cal_val)
        else:
            eff_t = in_cohort_t
            out["calibrated_bits_per_res"] = in_cohort_cal
            out["optimal_temperature"] = in_cohort_t
            out["delta_cal_bits"] = float(cal["delta_cal_bits"])
    else:
        out.update(
            {
                "calibrated_bits_per_res": float("nan"),
                "optimal_temperature": float("nan"),
                "delta_cal_bits": float("nan"),
            }
        )

    if (
        eff_t is not None
        and math.isfinite(eff_t)
        and per_seq_z20 is not None
        and per_seq_y20 is not None
        and len(per_seq_z20) == len(b_arr)
    ):
        seq_cal_rates = np.asarray(
            [
                float(per_position_aa20_bits_at_temperature(zk, yk, eff_t).mean())
                if len(yk) > 0
                else float(b_arr[idx])
                for idx, (zk, yk) in enumerate(zip(per_seq_z20, per_seq_y20))
            ],
            dtype=np.float64,
        )
        seq_cal_total_bits = seq_cal_rates * l_arr

    if records is not None and len(records) == len(b_arr) and bootstrap_draws > 0:
        boot = compute_split_cluster_bootstrap(
            records,
            b_arr * l_arr,
            l_arr,
            seq_cal_bits=seq_cal_total_bits,
            n_draws=bootstrap_draws,
            seed=bootstrap_seed,
            seed_tag=seed_tag,
        )
        out["n_clusters"] = int(boot["n_clusters"])
        boot_pub: dict[str, Any] = {"bits_per_res": boot["bits_per_res"]}
        if "calibrated_bits_per_res" in boot:
            boot_pub["calibrated_bits_per_res"] = boot["calibrated_bits_per_res"]
            boot_pub["delta_cal_bits"] = boot["delta_cal_bits"]
        out["bootstrap"] = boot_pub
        out["_replicates_raw"] = boot["_replicates_raw"]
        if "_replicates_cal" in boot:
            out["_replicates_cal"] = boot["_replicates_cal"]
        out["_seq_raw_total_bits"] = b_arr * l_arr
        if seq_cal_total_bits is not None:
            out["_seq_cal_total_bits"] = seq_cal_total_bits
        out["_seq_weights"] = l_arr

    return out


def _finalize_mdm_stratum_curve(
    stratum_weighted_sum: np.ndarray,
    stratum_res_sum: np.ndarray,
    stratum_mask_frac_sum: np.ndarray,
    *,
    stratum_cal_buffers: Sequence[_CalibrationBuffer] | None = None,
    transferred_stratum_temperatures: Sequence[float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[float]]:
    """Build standardized 16-stratum raw + per-stratum calibrated $H(r_s)$ curve and OOD jump."""
    n_strata = int(len(stratum_weighted_sum))
    curve: list[dict[str, Any]] = []
    fitted_temps: list[float] = []

    for s in range(n_strata):
        raw_s = float(stratum_weighted_sum[s] / max(stratum_res_sum[s], 1.0))
        mask_frac = float(stratum_mask_frac_sum[s] / max(stratum_res_sum[s], 1.0))
        cal_s = raw_s
        t_s = 1.0
        in_t_s = 1.0
        if stratum_cal_buffers is not None and s < len(stratum_cal_buffers):
            zs, ys, ws = stratum_cal_buffers[s].finalize()
            if len(ys) > 0:
                in_cal = compute_temperature_calibrated_bits(zs, ys, weights=ws)
                in_t_s = float(in_cal["optimal_temperature"])
                if (
                    transferred_stratum_temperatures is not None
                    and s < len(transferred_stratum_temperatures)
                    and math.isfinite(float(transferred_stratum_temperatures[s]))
                ):
                    t_s = float(transferred_stratum_temperatures[s])
                    cal_s = float(evaluate_aa20_bits_at_temperature(zs, ys, t_s, weights=ws))
                else:
                    t_s = in_t_s
                    cal_s = float(in_cal["calibrated_bits_per_res"])
        fitted_temps.append(in_t_s)
        curve.append(
            {
                "stratum": int(s),
                "stratum_1idx": int(s + 1),
                "nominal_mask_rate": float((float(s) + 0.5) / float(max(n_strata, 1))),
                "mean_mask_frac": mask_frac,
                "bits_per_res": raw_s,
                "calibrated_bits_per_res": cal_s,
                "temperature_T_s": t_s,
                "optimal_temperature": t_s,
                "delta_cal_bits": float(raw_s - cal_s),
            }
        )

    extra: dict[str, Any] = {}
    if n_strata >= 4:
        q = max(1, n_strata // 4)
        low_m = float(np.mean([c["bits_per_res"] for c in curve[:q]]))
        high_m = float(np.mean([c["bits_per_res"] for c in curve[-q:]]))
        low_c = float(np.mean([c["calibrated_bits_per_res"] for c in curve[:q]]))
        high_c = float(np.mean([c["calibrated_bits_per_res"] for c in curve[-q:]]))
        extra.update(
            {
                "low_mask_quartile_bits": low_m,
                "high_mask_quartile_bits": high_m,
                "high_mask_ood_jump_bits": float(high_m - low_m),
                "low_mask_quartile_cal_bits": low_c,
                "high_mask_quartile_cal_bits": high_c,
                "high_mask_ood_jump_cal_bits": float(high_c - low_c),
            }
        )
    return curve, extra, fitted_temps


# --------------------------------------------------------------------------- #
# Base Evaluator Interface
# --------------------------------------------------------------------------- #


class OpenModelAuditEvaluator:
    """Common interface across all open-model audit families."""

    def __init__(
        self,
        *,
        model_id: str,
        family_kind: str,
        primary_readout: str,
        n_params_total: int,
        n_params_emb: int,
        n_params_non_emb: int,
        n_non_embedding_params_total: int | None = None,
        n_non_embedding_params_active: int | None = None,
        device: str = "cpu",
        dtype: str = "float32",
        supports_sequence_splits: bool = True,
        supports_3d_panel: bool = False,
        supports_3d_ablation: bool = False,
        supports_msa_panel: bool = False,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.model_id = str(model_id)
        self.family_kind = str(family_kind)
        self.primary_readout = str(primary_readout)
        self.n_params_total = int(n_params_total)
        self.n_params_emb = int(n_params_emb)
        self.n_params_non_emb = int(n_params_non_emb)
        self.n_non_embedding_params_total = int(
            n_non_embedding_params_total if n_non_embedding_params_total is not None else n_params_non_emb
        )
        self.n_non_embedding_params_active = int(
            n_non_embedding_params_active
            if n_non_embedding_params_active is not None
            else self.n_non_embedding_params_total
        )
        self.device = str(device)
        self.dtype = str(dtype)
        self.supports_sequence_splits = bool(supports_sequence_splits)
        self.supports_3d_panel = bool(supports_3d_panel)
        self.supports_3d_ablation = bool(supports_3d_ablation)
        self.supports_msa_panel = bool(supports_msa_panel)
        self.extra_metadata = dict(extra_metadata or {})

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "family_kind": self.family_kind,
            "primary_readout": self.primary_readout,
            "n_params_total": self.n_params_total,
            "n_params_emb": self.n_params_emb,
            "n_params_non_emb": self.n_params_non_emb,
            "n_non_embedding_params_total": self.n_non_embedding_params_total,
            "n_non_embedding_params_active": self.n_non_embedding_params_active,
            "device": self.device,
            "dtype": self.dtype,
            "supports_sequence_splits": self.supports_sequence_splits,
            "supports_3d_panel": self.supports_3d_panel,
            "supports_3d_ablation": self.supports_3d_ablation,
            "supports_msa_panel": self.supports_msa_panel,
            **self.extra_metadata,
        }

    def _runtime_device(self) -> torch.device:
        mdl = getattr(self, "model", None)
        if isinstance(mdl, nn.Module):
            first_p = next(mdl.parameters(), None)
            if first_p is not None:
                return first_p.device
        return torch.device(self.device)

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Evaluate a sequence-only split; returns ``{readout_name: summary_dict}``."""
        raise NotImplementedError

    def evaluate_3d_panel(
        self,
        records: Sequence[Paired3DRecord],
        coords_by_key: Mapping[str, np.ndarray],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        seq_reference_bits: float | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate the 3D paired panel (natural vs de novo) and $b_{\\mathrm{ext}}(Z)$."""
        raise NotImplementedError

    def evaluate_msa_panel(
        self,
        msa_records: Sequence[Any],
        *,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
    ) -> dict[str, Any]:
        """Evaluate MSA depth sweep $D \\in \\{0, 1, 4, 16, 64\\}$ (empty, col_align=on/off, shuffled)."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Helper: Subsampling Cap for Calibration Buffers (Memory-Safe)
# --------------------------------------------------------------------------- #


class _CalibrationBuffer:
    """Reservoir-capped buffer storing ``(logits_20, targets_20, weights)`` for Eq. (3b)."""

    def __init__(self, max_positions: int = 65_536, seed: int = 20261199) -> None:
        self.max_positions = max(1024, int(max_positions))
        self._rng = np.random.default_rng(int(seed))
        self._logits: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []
        self._weights: list[np.ndarray] = []
        self._count = 0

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
        self._count += len(y)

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


# --------------------------------------------------------------------------- #
# 1A. Causal AR PLM Evaluator (ProGen2, RITA, ProtGPT3, ProGen3, Dayhoff, Galactica, InstructProtein)
# --------------------------------------------------------------------------- #


class CausalAROpenEvaluator(OpenModelAuditEvaluator):
    """Exact AA20-restricted causal NLL + Eq. (3b) temperature scaling (+ optional full-vocab diagnostic)."""

    def __init__(
        self,
        *,
        model_id: str,
        model: nn.Module,
        aa20_ids: Sequence[int],
        bos_prefix_ids: Sequence[int],
        eos_suffix_ids: Sequence[int] = (),
        reverse_bos_prefix_ids: Sequence[int] | None = None,
        reverse_eos_suffix_ids: Sequence[int] = (),
        score_bidirectional: bool = False,
        primary_readout: str = "ar_exact",
        enable_full_vocab_diagnostic: bool = False,
        max_positions: int = 1024,
        device: str = "cpu",
        dtype: str = "float32",
        forward_fn: Any | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        pcounts = count_model_parameters(model)
        super().__init__(
            model_id=model_id,
            family_kind="causal_ar",
            primary_readout=primary_readout,
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=device,
            dtype=dtype,
            supports_sequence_splits=True,
            supports_3d_panel=False,
            supports_3d_ablation=False,
            extra_metadata={
                "readout_protocol": "ar_aa20",
                "bos_prefix_ids": [int(x) for x in bos_prefix_ids],
                "moe_num_experts": pcounts["moe_num_experts"],
                "moe_num_experts_per_tok": pcounts["moe_num_experts_per_tok"],
                "score_bidirectional": bool(score_bidirectional and reverse_bos_prefix_ids is not None),
                **(dict(extra_metadata) if extra_metadata else {}),
            },
        )
        self.model = model
        first_p = next(model.parameters(), None)
        self._input_device = first_p.device if first_p is not None else torch.device(self.device)
        self.aa20_ids = [int(x) for x in aa20_ids]
        self.aa20_ids_t = torch.as_tensor(self.aa20_ids, dtype=torch.long, device=self._input_device)
        self.aa_to_id = {aa: tid for aa, tid in zip(AA20, self.aa20_ids)}
        self.bos_prefix_ids = [int(x) for x in bos_prefix_ids]
        self.eos_suffix_ids = [int(x) for x in eos_suffix_ids]
        self.reverse_bos_prefix_ids = (
            [int(x) for x in reverse_bos_prefix_ids] if reverse_bos_prefix_ids is not None else None
        )
        self.reverse_eos_suffix_ids = [int(x) for x in reverse_eos_suffix_ids]
        self.score_bidirectional = bool(score_bidirectional and self.reverse_bos_prefix_ids is not None)
        self.enable_full_vocab_diagnostic = bool(enable_full_vocab_diagnostic)
        self.max_positions = int(max_positions)
        self._forward_fn = forward_fn

    def _forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._forward_fn is not None:
            return self._forward_fn(input_ids).float()
        attn = torch.ones_like(input_ids)
        try:
            out = self.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        except TypeError:
            try:
                out = self.model(input_ids=input_ids, use_cache=False)
            except TypeError:
                out = self.model(input_ids=input_ids)
        logits = out.logits if hasattr(out, "logits") else out[0]
        return logits.float()

    @torch.no_grad()
    def _score_one_direction(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        reverse: bool = False,
        max_calibration_positions: int = 65_536,
        collect_full_vocab: bool = False,
        ctx: EvalDistContext | None = None,
    ) -> dict[str, Any]:
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        bos = self.reverse_bos_prefix_ids if (reverse and self.reverse_bos_prefix_ids is not None) else self.bos_prefix_ids
        eos = self.reverse_eos_suffix_ids if reverse else self.eos_suffix_ids
        dev = self._runtime_device()
        local_pairs: list[
            tuple[int, tuple[float, int, np.ndarray, np.ndarray, float, int, np.ndarray | None]]
        ] = []

        with _precision_ctx(str(dev), self.dtype):
            for orig_i in range(eff_ctx.rank, len(records), eff_ctx.world_size):
                rec = records[orig_i]
                seq = rec.sequence[::-1] if reverse else rec.sequence
                max_aa = max(2, self.max_positions - len(bos) - len(eos))
                if len(seq) > max_aa:
                    seq = seq[:max_aa]
                body_ids = [self.aa_to_id[aa] for aa in seq]
                target_20 = np.asarray([AA20_INDEX[aa] for aa in seq], dtype=np.int64)
                target_full = list(body_ids)
                ids = list(bos) + body_ids + list(eos)
                start = len(bos)
                if start < 1:
                    start = 1
                    target_20 = target_20[1:]
                    target_full = target_full[1:]
                end = len(bos) + len(body_ids)
                if end <= start:
                    continue

                inp = torch.as_tensor([ids], dtype=torch.long, device=dev)
                logits = self._forward_logits(inp)[0, start - 1 : end - 1, :]
                z20 = aa20_restricted_logits(logits, self.aa20_ids_t.to(logits.device))
                y_t = torch.as_tensor(target_20, dtype=torch.long, device=z20.device)
                nll_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                seq_bit_i = float(nll_bits.mean().item())
                seq_len_i = int(len(target_20))
                z_np = z20.detach().cpu().numpy()

                mass_sum_i = 0.0
                mass_cnt_i = 0
                grid_row_i: np.ndarray | None = None
                if collect_full_vocab:
                    lse_20 = torch.logsumexp(z20, dim=-1).to(torch.float64)
                    lse_full = torch.logsumexp(logits, dim=-1).to(torch.float64)
                    probs_20 = torch.exp(torch.clamp(lse_20 - lse_full, max=0.0))
                    mass_sum_i = float(probs_20.sum().item())
                    mass_cnt_i = int(probs_20.numel())
                    grid_row_i = evaluate_full_vocab_seq_bits_on_temp_grid(logits, target_full)

                local_pairs.append(
                    (orig_i, (seq_bit_i, seq_len_i, z_np, target_20, mass_sum_i, mass_cnt_i, grid_row_i))
                )

        gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)
        seq_bits: list[float] = []
        seq_lens: list[int] = []
        scored_recs: list[AuditSequenceRecord] = []
        per_seq_z: list[np.ndarray] = []
        per_seq_y: list[np.ndarray] = []
        aa20_mass_sum = 0.0
        aa20_mass_cnt = 0
        full_grid_rows: list[np.ndarray] = []
        cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions)

        if eff_ctx.is_rank0:
            for orig_i, (seq_bit_i, seq_len_i, z_np, target_20, mass_sum_i, mass_cnt_i, grid_row_i) in gathered:
                seq_bits.append(seq_bit_i)
                seq_lens.append(seq_len_i)
                scored_recs.append(records[orig_i])
                per_seq_z.append(z_np)
                per_seq_y.append(target_20)
                cal_buf.add(z_np, target_20)
                if collect_full_vocab and grid_row_i is not None:
                    aa20_mass_sum += mass_sum_i
                    aa20_mass_cnt += mass_cnt_i
                    full_grid_rows.append(grid_row_i)

        return {
            "seq_bits": seq_bits,
            "seq_lens": seq_lens,
            "scored_recs": scored_recs,
            "per_seq_z": per_seq_z,
            "per_seq_y": per_seq_y,
            "cal_buf": cal_buf,
            "mean_aa20_prob_mass": (aa20_mass_sum / float(aa20_mass_cnt)) if aa20_mass_cnt > 0 else None,
            "full_grid_bits": np.vstack(full_grid_rows) if full_grid_rows else np.zeros((0, len(BPE_TEMP_GRID))),
        }

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        del batch_size, n_mlm15_draws, n_loo_probes, n_mdm_strata, eval_seed
        ctx = resolve_eval_dist_context(rank, world_size)
        fwd = self._score_one_direction(
            records,
            reverse=False,
            max_calibration_positions=max_calibration_positions,
            collect_full_vocab=self.enable_full_vocab_diagnostic,
            ctx=ctx,
        )
        rev = (
            self._score_one_direction(
                records,
                reverse=True,
                max_calibration_positions=max_calibration_positions,
                ctx=ctx,
            )
            if self.score_bidirectional
            else None
        )

        out: dict[str, dict[str, Any]] | None = None
        if ctx.is_rank0:
            zf, yf, wf = fwd["cal_buf"].finalize()
            trans_t = None
            if calibration_context is not None:
                trans_t = (calibration_context.get("aa20_temperatures") or {}).get(self.primary_readout)
            prim_summary = _summarize_seq_bits(
                fwd["seq_bits"],
                fwd["seq_lens"],
                logits_20=zf,
                targets_20=yf,
                weights=wf,
                records=fwd["scored_recs"],
                per_seq_z20=fwd["per_seq_z"],
                per_seq_y20=fwd["per_seq_y"],
                transferred_temperature=trans_t,
                readout_protocol="ar_aa20",
                seed_tag=f"{self.model_id}:{self.primary_readout}",
            )
            if fwd["mean_aa20_prob_mass"] is not None:
                prim_summary["aa20_prob_mass"] = float(fwd["mean_aa20_prob_mass"])

            out = {self.primary_readout: prim_summary}
            if self.primary_readout == "ar_aa20":
                out["ar_exact"] = dict(prim_summary)

            if self.enable_full_vocab_diagnostic and fwd["full_grid_bits"].shape[0] > 0:
                grid_arr = fwd["full_grid_bits"]
                lens_arr = np.asarray(fwd["seq_lens"], dtype=np.float64)
                tot_aa = float(lens_arr.sum())
                bpe_trans_t = (
                    calibration_context.get("bpe_temperature") if calibration_context is not None else None
                )
                if bpe_trans_t is not None and math.isfinite(float(bpe_trans_t)):
                    cal_info = apply_bpe_temp_grid_calibration(grid_arr, lens_arr, float(bpe_trans_t))
                    raw_seq_tot = cal_info["per_seq_raw_bits"]
                    cal_seq_tot = cal_info["per_seq_cal_bits"]
                    opt_t_fv = float(cal_info["optimal_temperature"])
                    cal_bpr_fv = float(cal_info["calibrated_bits_per_res"])
                    dcal_fv = float(cal_info["delta_cal_bits"])
                else:
                    fit_info = fit_bpe_temp_grid_calibration(grid_arr, lens_arr)
                    opt_t_fv = float(fit_info["optimal_temperature"])
                    ap_info = apply_bpe_temp_grid_calibration(grid_arr, lens_arr, opt_t_fv)
                    raw_seq_tot = ap_info["per_seq_raw_bits"]
                    cal_seq_tot = ap_info["per_seq_cal_bits"]
                    cal_bpr_fv = float(fit_info["calibrated_bits_per_res"])
                    dcal_fv = float(fit_info["delta_cal_bits"])

                raw_bpr_fv = float(raw_seq_tot.sum() / max(tot_aa, 1.0))
                boot_fv = compute_split_cluster_bootstrap(
                    fwd["scored_recs"],
                    raw_seq_tot,
                    lens_arr,
                    seq_cal_bits=cal_seq_tot,
                    seed_tag=f"{self.model_id}:bpe_seq_bits_per_aa",
                )
                out["bpe_seq_bits_per_aa"] = {
                    "readout_protocol": "bpe_seq_bits_per_aa",
                    "n_sequences": int(len(lens_arr)),
                    "n_residues": int(tot_aa),
                    "n_scored_tokens": int(tot_aa),
                    "mean_tokens_per_aa": 1.0,
                    "native_token_nll_nats": float(raw_bpr_fv * LN2),
                    "bits_per_res": raw_bpr_fv,
                    "seq_mean_bits_per_res": float(np.mean(raw_seq_tot / np.maximum(lens_arr, 1.0))),
                    "se_bits_per_res": float(boot_fv["bits_per_res"]["bootstrap_se"]),
                    "delta_h_bits_per_res": float(H0_BITS - raw_bpr_fv),
                    "calibrated_bits_per_res": cal_bpr_fv,
                    "cal_bits_per_res": cal_bpr_fv,
                    "optimal_temperature": opt_t_fv,
                    "delta_cal_bits": dcal_fv,
                    "delta_cal_bits_per_res": dcal_fv,
                    "aa20_prob_mass": float(fwd["mean_aa20_prob_mass"]) if fwd["mean_aa20_prob_mass"] is not None else None,
                    "n_clusters": int(boot_fv["n_clusters"]),
                    "bootstrap": {
                        "bits_per_res": boot_fv["bits_per_res"],
                        "calibrated_bits_per_res": boot_fv["calibrated_bits_per_res"],
                        "delta_cal_bits": boot_fv["delta_cal_bits"],
                    },
                    "_bpe_fitted_temperature": float(opt_t_fv),
                    "_replicates_raw": boot_fv["_replicates_raw"],
                    "_replicates_cal": boot_fv["_replicates_cal"],
                }

            if rev is not None:
                zr, yr, wr = rev["cal_buf"].finalize()
                out["ar_c_to_n"] = _summarize_seq_bits(
                    rev["seq_bits"],
                    rev["seq_lens"],
                    logits_20=zr,
                    targets_20=yr,
                    weights=wr,
                    records=rev["scored_recs"],
                    per_seq_z20=rev["per_seq_z"],
                    per_seq_y20=rev["per_seq_y"],
                    readout_protocol="ar_aa20",
                    seed_tag=f"{self.model_id}:ar_c_to_n",
                )
                bidir_bits = [0.5 * (a + b) for a, b in zip(fwd["seq_bits"], rev["seq_bits"])]
                out["ar_bidirectional_avg"] = _summarize_seq_bits(
                    bidir_bits,
                    fwd["seq_lens"],
                    records=fwd["scored_recs"],
                    readout_protocol="ar_aa20",
                    seed_tag=f"{self.model_id}:ar_bidirectional_avg",
                )

        return broadcast_object_from_rank0(out, is_distributed=ctx.is_distributed)


# --------------------------------------------------------------------------- #
# 1B. Subword BPE / SentencePiece / Byte Causal Evaluator (bpe_seq_bits_per_aa)
# --------------------------------------------------------------------------- #


class SubwordBPECausalOpenEvaluator(OpenModelAuditEvaluator):
    """Exact full-vocabulary causal sequence-likelihood evaluator normalized per amino acid ($L_{\\mathrm{AA}}$).

    Supports:
      - ``protgpt2``: unscored ``"{eos}\\n"`` prefix + 60-char ``\\n``-wrapped sequence body.
      - ``prollama-stage-1`` / ``prollama``: unscored ``<s>Seq=<`` prefix + exact contiguous
        subword token span spelling ``{seq}`` (excluding trailing ``>``).
      - ``bygpt5-{small,base,medium}-en`` (FP32) & all 12 pure-text BPE LLMs: unscored BOS
        token (or EOS ``<|endoftext|>`` when ``bos_token_id`` is ``None``) + native BPE/byte
        tokens spelling ``{seq}``.

    Evaluates exact Eq. (3b) temperature calibration on a memory-safe 65-point log-spaced
    temperature grid $T \\in [0.20, 5.00]$ (``(n_seq, 65)`` float64, $< 2$ MB for 5,000 seqs),
    fitting $T^*$ on ``seen_cath_matched`` ($\\Delta_{\\mathrm{cal}} \\ge 0$) and transferring
    that exact $T^*$ across all other splits.
    """

    def __init__(
        self,
        *,
        model_id: str,
        model: nn.Module,
        tokenizer: Any,
        format_mode: str = "bos_raw",  # "bos_raw" | "protgpt2_wrapped60" | "prollama_seq_tag"
        formatting_mode: str | None = None,
        family_kind: str = "bpe_causal",
        bos_prefix_ids: Sequence[int] | None = None,
        max_positions: int = 2048,
        device: str = "cpu",
        dtype: str = "float32",
        forward_fn: Any | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        eff_fmt = formatting_mode if formatting_mode is not None else format_mode
        if eff_fmt not in ("bos_raw", "protgpt2_wrapped60", "prollama_seq_tag"):
            raise ValueError(f"Unsupported SubwordBPECausalOpenEvaluator format_mode={eff_fmt!r}")
        pcounts = count_model_parameters(model)
        super().__init__(
            model_id=model_id,
            family_kind=family_kind,
            primary_readout="bpe_seq_bits_per_aa",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=device,
            dtype=dtype,
            supports_sequence_splits=True,
            supports_3d_panel=False,
            supports_3d_ablation=False,
            extra_metadata={
                "readout_protocol": "bpe_seq_bits_per_aa",
                "format_mode": eff_fmt,
                "max_positions": int(max_positions),
                **(dict(extra_metadata) if extra_metadata else {}),
            },
        )
        self.model = model
        self.tokenizer = tokenizer
        self.format_mode = eff_fmt
        first_p = next(model.parameters(), None)
        self._input_device = first_p.device if first_p is not None else torch.device(self.device)
        self.max_positions = max(16, int(max_positions))
        self._forward_fn = forward_fn

        if bos_prefix_ids is not None:
            self.bos_prefix_ids = [int(x) for x in bos_prefix_ids]
        else:
            bos_id = getattr(tokenizer, "bos_token_id", None)
            if bos_id is None:
                bos_id = getattr(tokenizer, "eos_token_id", None)
            if bos_id is None:
                bos_id = getattr(tokenizer, "pad_token_id", None)
            self.bos_prefix_ids = [int(bos_id)] if bos_id is not None else []

    def _forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._forward_fn is not None:
            return self._forward_fn(input_ids).float()
        attn = torch.ones_like(input_ids)
        try:
            out = self.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        except TypeError:
            try:
                out = self.model(input_ids=input_ids, use_cache=False)
            except TypeError:
                out = self.model(input_ids=input_ids)
        logits = out.logits if hasattr(out, "logits") else out[0]
        return logits.float()

    def _encode_sequence_span(self, seq: str) -> tuple[list[int], int, int, int]:
        """Return ``(full_input_ids, target_start, target_end, aa_len_scored)``."""
        cur_seq = seq
        while len(cur_seq) >= 2:
            if self.format_mode == "protgpt2_wrapped60":
                eos_str = getattr(self.tokenizer, "eos_token", None) or "<|endoftext|>"
                prefix_text = f"{eos_str}\n"
                wrapped = "\n".join(cur_seq[i : i + 60] for i in range(0, len(cur_seq), 60))
                prefix_ids = [int(x) for x in self.tokenizer.encode(prefix_text, add_special_tokens=False)]
                full_ids = [int(x) for x in self.tokenizer.encode(prefix_text + wrapped, add_special_tokens=False)]
                if len(prefix_ids) >= 1 and full_ids[: len(prefix_ids)] == prefix_ids:
                    t_start = len(prefix_ids)
                else:
                    body_ids = [int(x) for x in self.tokenizer.encode(wrapped, add_special_tokens=False)]
                    full_ids = prefix_ids + body_ids
                    t_start = len(prefix_ids)
                t_end = len(full_ids)
            elif self.format_mode == "prollama_seq_tag":
                from src.infosd.open_model_audit.adapters.joint_modes import _spelled_sequence_run

                rendered = f"Seq=<{cur_seq}>"
                full_ids = [int(x) for x in self.tokenizer.encode(rendered, add_special_tokens=True)]
                bos_id = getattr(self.tokenizer, "bos_token_id", None)
                if bos_id is not None and (not full_ids or full_ids[0] != int(bos_id)):
                    full_ids = [int(bos_id), *full_ids]
                span_indices = _spelled_sequence_run(self.tokenizer, full_ids, cur_seq)
                if not span_indices:
                    raise ValueError(f"{self.model_id}: empty spelled sequence span for ProLLaMA sequence")
                t_start = int(span_indices[0])
                t_end = int(span_indices[-1]) + 1
            else:
                body_ids = [int(x) for x in self.tokenizer.encode(cur_seq, add_special_tokens=False)]
                full_ids = list(self.bos_prefix_ids) + body_ids
                t_start = len(self.bos_prefix_ids)
                t_end = len(full_ids)

            if t_start < 1 and t_end > 1:
                t_start = 1
            if t_end <= self.max_positions and len(full_ids) <= self.max_positions:
                return full_ids[:t_end], t_start, t_end, len(cur_seq)
            # Shrink sequence cleanly at AA boundary if subword/byte expansion exceeded context window.
            next_len = max(2, int(len(cur_seq) * 0.85))
            if next_len >= len(cur_seq):
                next_len = len(cur_seq) - 1
            cur_seq = cur_seq[:next_len]

        raise ValueError(f"{self.model_id}: sequence could not fit inside max_positions={self.max_positions}")

    @torch.no_grad()
    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        del batch_size, n_mlm15_draws, n_loo_probes, n_mdm_strata, eval_seed, max_calibration_positions
        ctx = resolve_eval_dist_context(rank, world_size)
        empty_out = {
            "bpe_seq_bits_per_aa": {
                "readout_protocol": "bpe_seq_bits_per_aa",
                "n_sequences": 0,
                "n_residues": 0,
                "n_scored_tokens": 0,
                "mean_tokens_per_aa": float("nan"),
                "native_token_nll_nats": float("nan"),
                "bits_per_res": float("nan"),
                "calibrated_bits_per_res": float("nan"),
                "cal_bits_per_res": float("nan"),
                "optimal_temperature": float("nan"),
                "delta_cal_bits": float("nan"),
                "delta_cal_bits_per_res": float("nan"),
            }
        }
        if not records:
            return empty_out

        dev = self._runtime_device()
        local_pairs: list[tuple[int, tuple[np.ndarray, int, int]]] = []

        with _precision_ctx(str(dev), self.dtype):
            for orig_i in range(ctx.rank, len(records), ctx.world_size):
                rec = records[orig_i]
                full_ids, t_start, t_end, aa_len = self._encode_sequence_span(rec.sequence)
                if t_end <= t_start:
                    continue
                target_ids = full_ids[t_start:t_end]
                inp = torch.as_tensor([full_ids], dtype=torch.long, device=dev)
                step_logits = self._forward_logits(inp)[0, t_start - 1 : t_end - 1, :]
                seq_grid = evaluate_full_vocab_seq_bits_on_temp_grid(step_logits, target_ids)
                local_pairs.append((orig_i, (seq_grid, int(aa_len), int(len(target_ids)))))

        gathered = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
        if not gathered:
            return empty_out

        out: dict[str, dict[str, Any]] | None = None
        if ctx.is_rank0:
            scored_recs = [records[orig_i] for orig_i, _ in gathered]
            grid_arr = np.vstack([row[0] for _, row in gathered])
            aa_arr = np.asarray([row[1] for _, row in gathered], dtype=np.float64)
            tok_arr = np.asarray([row[2] for _, row in gathered], dtype=np.float64)
            tot_aa = float(aa_arr.sum())
            tot_toks = float(tok_arr.sum())

            transferred_t = (
                calibration_context.get("bpe_temperature") if calibration_context is not None else None
            )
            in_cohort_fit = fit_bpe_temp_grid_calibration(grid_arr, aa_arr)
            if transferred_t is not None and math.isfinite(float(transferred_t)):
                eff_t = float(transferred_t)
            else:
                eff_t = float(in_cohort_fit["optimal_temperature"])

            applied = apply_bpe_temp_grid_calibration(grid_arr, aa_arr, eff_t)
            raw_seq_tot = applied["per_seq_raw_bits"]
            cal_seq_tot = applied["per_seq_cal_bits"]
            raw_bpr = float(raw_seq_tot.sum() / max(tot_aa, 1.0))
            cal_bpr = float(cal_seq_tot.sum() / max(tot_aa, 1.0))
            delta_cal = float(raw_bpr - cal_bpr)
            seq_bpr = raw_seq_tot / np.maximum(aa_arr, 1.0)

            if len(seq_bpr) > 1:
                resid = aa_arr * (seq_bpr - raw_bpr)
                n_f = float(len(seq_bpr))
                se_w = math.sqrt(max(0.0, float((n_f / (n_f - 1.0)) * np.sum(resid**2) / (max(tot_aa, 1.0) ** 2))))
            else:
                se_w = 0.0

            boot = compute_split_cluster_bootstrap(
                scored_recs,
                raw_seq_tot,
                aa_arr,
                seq_cal_bits=cal_seq_tot,
                seed_tag=f"{self.model_id}:bpe_seq_bits_per_aa",
            )
            total_nats = float(raw_seq_tot.sum() * LN2)
            native_nll_nats = total_nats / max(tot_toks, 1.0)
            mean_tok_per_aa = tot_toks / max(tot_aa, 1.0)

            summary: dict[str, Any] = {
                "readout_protocol": "bpe_seq_bits_per_aa",
                "n_sequences": int(len(scored_recs)),
                "n_residues": int(tot_aa),
                "n_scored_tokens": int(tot_toks),
                "mean_tokens_per_aa": float(mean_tok_per_aa),
                "native_token_nll_nats": float(native_nll_nats),
                "native_token_bits": float(raw_seq_tot.sum() / max(tot_toks, 1.0)),
                "bits_per_res": raw_bpr,
                "seq_mean_bits_per_res": float(np.mean(seq_bpr)),
                "se_bits_per_res": float(se_w),
                "delta_h_bits_per_res": float(H0_BITS - raw_bpr),
                "calibrated_bits_per_res": cal_bpr,
                "cal_bits_per_res": cal_bpr,
                "optimal_temperature": eff_t,
                "delta_cal_bits": delta_cal,
                "delta_cal_bits_per_res": delta_cal,
                "in_cohort_optimal_temperature": float(in_cohort_fit["optimal_temperature"]),
                "in_cohort_calibrated_bits_per_res": float(in_cohort_fit["calibrated_bits_per_res"]),
                "in_cohort_delta_cal_bits": float(in_cohort_fit["delta_cal_bits"]),
                "n_clusters": int(boot["n_clusters"]),
                "bootstrap": {
                    "bits_per_res": boot["bits_per_res"],
                    "calibrated_bits_per_res": boot["calibrated_bits_per_res"],
                    "delta_cal_bits": boot["delta_cal_bits"],
                },
                "_bpe_fitted_temperature": float(in_cohort_fit["optimal_temperature"]),
                "_replicates_raw": boot["_replicates_raw"],
                "_replicates_cal": boot["_replicates_cal"],
            }
            out = {"bpe_seq_bits_per_aa": summary}

        return broadcast_object_from_rank0(out, is_distributed=ctx.is_distributed)


# --------------------------------------------------------------------------- #
# 2 & 3. Masked LM & MDM / Discrete Diffusion Evaluator
# --------------------------------------------------------------------------- #


class MaskedLMOpenEvaluator(OpenModelAuditEvaluator):
    """Unified Masked LM & MDM evaluator computing MLM-15% (16 draws), 32-site LOO, and 16-stratum MDM NELBO."""

    def __init__(
        self,
        *,
        model_id: str,
        model: nn.Module,
        aa20_ids: Sequence[int],
        mask_id: int,
        pad_id: int,
        cls_id: int | None,
        eos_id: int | None,
        family_kind: str = "mlm",
        primary_readout: str = "mlm_15",
        max_residues: int = 1022,
        device: str = "cpu",
        dtype: str = "float32",
        additive_attention_mask: bool = False,
        forward_fn: Any | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        pcounts = count_model_parameters(model)
        super().__init__(
            model_id=model_id,
            family_kind=family_kind,
            primary_readout=primary_readout,
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=device,
            dtype=dtype,
            supports_sequence_splits=True,
            supports_3d_panel=False,
            supports_3d_ablation=False,
            extra_metadata={
                "readout_protocol": "mlm_aa20",
                **(dict(extra_metadata) if extra_metadata else {}),
            },
        )
        self.model = model
        self.aa20_ids = [int(x) for x in aa20_ids]
        self.aa20_ids_t = torch.as_tensor(self.aa20_ids, dtype=torch.long, device=self.device)
        self.aa_to_id = {aa: tid for aa, tid in zip(AA20, self.aa20_ids)}
        self.mask_id = int(mask_id)
        self.pad_id = int(pad_id)
        self.cls_id = int(cls_id) if cls_id is not None else None
        self.eos_id = int(eos_id) if eos_id is not None else None
        self.max_residues = int(max_residues)
        self.additive_attention_mask = bool(additive_attention_mask)
        self._forward_fn = forward_fn
        _, self.torch_dtype = _resolve_torch_dtype(dtype)

    def _encode_aa_tokens(self, seq: str) -> tuple[list[int], int]:
        s = seq[: self.max_residues]
        body = [self.aa_to_id[aa] for aa in s]
        ids: list[int] = []
        offset = 0
        if self.cls_id is not None:
            ids.append(self.cls_id)
            offset = 1
        ids.extend(body)
        if self.eos_id is not None:
            ids.append(self.eos_id)
        return ids, offset

    def _forward_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self._forward_fn is not None:
            return self._forward_fn(input_ids, attention_mask).float()
        kwargs: dict[str, Any] = {"input_ids": input_ids}
        if self.additive_attention_mask:
            if bool(torch.all(attention_mask == 1)):
                kwargs["attention_mask"] = None
            else:
                kwargs["attention_mask"] = torch.where(
                    attention_mask.bool(),
                    torch.zeros((), dtype=self.torch_dtype, device=input_ids.device),
                    torch.tensor(float("-inf"), dtype=self.torch_dtype, device=input_ids.device),
                )
        else:
            kwargs["attention_mask"] = attention_mask
        out = self.model(**kwargs)
        logits = out.logits if hasattr(out, "logits") else out[0]
        return logits.float()

    def _collate_masked_batch(
        self,
        items: Sequence[tuple[list[int], int, np.ndarray]],
        *,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self._runtime_device() if device is None else device
        max_t = max(len(ids) for ids, _, _ in items)
        bsz = len(items)
        inp = torch.full((bsz, max_t), self.pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((bsz, max_t), dtype=torch.long, device=dev)
        for row_i, (ids, offset, mask_bool) in enumerate(items):
            t_ids = torch.as_tensor(ids, dtype=torch.long, device=dev)
            masked_positions = np.flatnonzero(mask_bool)
            if len(masked_positions) > 0:
                t_ids[offset + torch.as_tensor(masked_positions, dtype=torch.long, device=dev)] = self.mask_id
            inp[row_i, : len(ids)] = t_ids
            attn[row_i, : len(ids)] = 1
        return inp, attn

    @torch.no_grad()
    def _eval_mlm15(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int,
        n_draws: int,
        eval_seed: int,
        max_calibration_positions: int,
        transferred_temperature: float | None = None,
        ctx: EvalDistContext | None = None,
    ) -> dict[str, Any]:
        if not records:
            return _summarize_seq_bits([], [], readout_protocol="mlm_15_aa20")
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        dev = self._runtime_device()
        aa20_t = self.aa20_ids_t.to(dev)
        indexed = sorted(enumerate(records), key=lambda kv: len(kv[1].sequence))
        canon_batches = build_canonical_batches(len(indexed), batch_size)
        my_batches = stripe_canonical_batches(canon_batches, rank=eff_ctx.rank, world_size=eff_ctx.world_size)

        local_orig_ids = sorted(
            {indexed[int(k)][0] for cb in my_batches for k in cb.indices}
        )
        encoded_map = {orig_i: self._encode_aa_tokens(records[orig_i].sequence) for orig_i in local_orig_ids}
        seq_draw_bits: dict[int, list[float]] = {orig_i: [] for orig_i in local_orig_ids}
        seq_z_parts: dict[int, list[np.ndarray]] = {orig_i: [] for orig_i in local_orig_ids}
        seq_y_parts: dict[int, list[np.ndarray]] = {orig_i: [] for orig_i in local_orig_ids}
        seq_lens = {orig_i: min(len(records[orig_i].sequence), self.max_residues) for orig_i in local_orig_ids}

        with _precision_ctx(str(dev), self.dtype):
            for draw in range(int(n_draws)):
                for cb in my_batches:
                    chunk = [indexed[int(k)] for k in cb.indices]
                    batch_items = []
                    masks = []
                    for orig_i, _rec in chunk:
                        ids, offset = encoded_map[orig_i]
                        L = seq_lens[orig_i]
                        m = deterministic_fixed_rate_mask(
                            orig_i, L, draw_idx=draw, mask_rate=0.15, eval_seed=eval_seed + 100
                        )
                        batch_items.append((ids, offset, m))
                        masks.append(m)
                    inp, attn = self._collate_masked_batch(batch_items, device=dev)
                    logits = self._forward_batch(inp, attn)
                    for row_i, ((orig_i, rec), (_, offset, _), m) in enumerate(zip(chunk, batch_items, masks)):
                        pos = np.flatnonzero(m)
                        tok_idx = torch.as_tensor(offset + pos, dtype=torch.long, device=dev)
                        z20 = aa20_restricted_logits(logits[row_i].index_select(0, tok_idx), aa20_t)
                        y_np = np.asarray([AA20_INDEX[rec.sequence[int(p)]] for p in pos], dtype=np.int64)
                        y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                        ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                        seq_draw_bits[orig_i].append(float(ce_bits.mean().item()))
                        z_np = z20.detach().cpu().numpy()
                        seq_z_parts[orig_i].append(z_np)
                        seq_y_parts[orig_i].append(y_np)

        local_pairs = [
            (
                orig_i,
                (
                    float(np.mean(seq_draw_bits[orig_i])),
                    int(seq_lens[orig_i]),
                    seq_z_parts[orig_i],
                    seq_y_parts[orig_i],
                ),
            )
            for orig_i in local_orig_ids
        ]
        gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)

        summary: dict[str, Any] | None = None
        if eff_ctx.is_rank0:
            cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 11)
            final_bits: list[float] = []
            final_lens: list[int] = []
            per_seq_z: list[np.ndarray] = []
            per_seq_y: list[np.ndarray] = []
            for _orig_i, (bit_i, L_i, z_list, y_list) in gathered:
                final_bits.append(bit_i)
                final_lens.append(L_i)
                per_seq_z.append(np.concatenate(z_list, axis=0))
                per_seq_y.append(np.concatenate(y_list, axis=0))
                for z_np, y_np in zip(z_list, y_list):
                    w_site = np.full(len(y_np), float(L_i) / float(int(n_draws) * len(y_np)), dtype=np.float64)
                    cal_buf.add(z_np, y_np, weights=w_site)
            z, y, w = cal_buf.finalize()
            summary = _summarize_seq_bits(
                final_bits,
                final_lens,
                logits_20=z,
                targets_20=y,
                weights=w,
                records=records,
                per_seq_z20=per_seq_z,
                per_seq_y20=per_seq_y,
                transferred_temperature=transferred_temperature,
                readout_protocol="mlm_15_aa20",
                seed_tag=f"{self.model_id}:mlm_15",
            )
            summary["n_draws"] = int(n_draws)

        return broadcast_object_from_rank0(summary, is_distributed=eff_ctx.is_distributed)

    @torch.no_grad()
    def _eval_mdm16(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int,
        n_strata: int,
        eval_seed: int,
        max_calibration_positions: int,
        transferred_temperature: float | None = None,
        transferred_stratum_temperatures: Sequence[float] | None = None,
        ctx: EvalDistContext | None = None,
    ) -> dict[str, Any]:
        if not records:
            return _summarize_seq_bits([], [], readout_protocol="mdm_16_aa20")
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        dev = self._runtime_device()
        aa20_t = self.aa20_ids_t.to(dev)
        indexed = sorted(enumerate(records), key=lambda kv: len(kv[1].sequence))
        canon_batches = build_canonical_batches(len(indexed), batch_size)
        my_batches = stripe_canonical_batches(canon_batches, rank=eff_ctx.rank, world_size=eff_ctx.world_size)

        local_orig_ids = sorted(
            {indexed[int(k)][0] for cb in my_batches for k in cb.indices}
        )
        encoded_map = {orig_i: self._encode_aa_tokens(records[orig_i].sequence) for orig_i in local_orig_ids}
        seq_lens = {orig_i: min(len(records[orig_i].sequence), self.max_residues) for orig_i in local_orig_ids}
        seq_stratum_bits: dict[int, list[float]] = {orig_i: [] for orig_i in local_orig_ids}
        seq_stratum_z: dict[int, list[np.ndarray]] = {orig_i: [] for orig_i in local_orig_ids}
        seq_stratum_y: dict[int, list[np.ndarray]] = {orig_i: [] for orig_i in local_orig_ids}
        seq_stratum_m: dict[int, list[int]] = {orig_i: [] for orig_i in local_orig_ids}

        with _precision_ctx(str(dev), self.dtype):
            for s in range(int(n_strata)):
                for cb in my_batches:
                    chunk = [indexed[int(k)] for k in cb.indices]
                    batch_items = []
                    masks = []
                    m_counts = []
                    for orig_i, _rec in chunk:
                        ids, offset = encoded_map[orig_i]
                        L = seq_lens[orig_i]
                        m, m_mask, _u = deterministic_mdm_stratum_mask(
                            orig_i, L, stratum=s, n_strata=n_strata, eval_seed=eval_seed
                        )
                        batch_items.append((ids, offset, m))
                        masks.append(m)
                        m_counts.append(int(m_mask))
                    inp, attn = self._collate_masked_batch(batch_items, device=dev)
                    logits = self._forward_batch(inp, attn)
                    for row_i, ((orig_i, rec), (_, offset, _), m, m_mask) in enumerate(
                        zip(chunk, batch_items, masks, m_counts)
                    ):
                        pos = np.flatnonzero(m)
                        tok_idx = torch.as_tensor(offset + pos, dtype=torch.long, device=dev)
                        z20 = aa20_restricted_logits(logits[row_i].index_select(0, tok_idx), aa20_t)
                        y_np = np.asarray([AA20_INDEX[rec.sequence[int(p)]] for p in pos], dtype=np.int64)
                        y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                        ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                        h_s = float(ce_bits.mean().item())
                        seq_stratum_bits[orig_i].append(h_s)
                        z_np = z20.detach().cpu().numpy()
                        seq_stratum_z[orig_i].append(z_np)
                        seq_stratum_y[orig_i].append(y_np)
                        seq_stratum_m[orig_i].append(int(m_mask))

        local_pairs = [
            (
                orig_i,
                (
                    seq_stratum_bits[orig_i],
                    int(seq_lens[orig_i]),
                    seq_stratum_z[orig_i],
                    seq_stratum_y[orig_i],
                    seq_stratum_m[orig_i],
                ),
            )
            for orig_i in local_orig_ids
        ]
        gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)

        summary: dict[str, Any] | None = None
        if eff_ctx.is_rank0:
            stratum_weighted_sum = np.zeros(int(n_strata), dtype=np.float64)
            stratum_res_sum = np.zeros(int(n_strata), dtype=np.float64)
            stratum_mask_frac_sum = np.zeros(int(n_strata), dtype=np.float64)
            cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 29)
            per_stratum_cap = max(2048, int(max_calibration_positions) // max(1, int(n_strata)))
            stratum_cal_bufs = [
                _CalibrationBuffer(max_positions=per_stratum_cap, seed=eval_seed + 200 + s)
                for s in range(int(n_strata))
            ]
            final_bits: list[float] = []
            final_lens: list[int] = []
            all_s_z: list[list[np.ndarray]] = []
            all_s_y: list[list[np.ndarray]] = []

            for _orig_i, (s_bits, L_i, s_z_list, s_y_list, s_m_list) in gathered:
                final_bits.append(float(np.mean(s_bits)))
                final_lens.append(int(L_i))
                all_s_z.append(s_z_list)
                all_s_y.append(s_y_list)
                for s in range(int(n_strata)):
                    h_s = float(s_bits[s])
                    z_np = s_z_list[s]
                    y_np = s_y_list[s]
                    m_mask = int(s_m_list[s])
                    stratum_weighted_sum[s] += h_s * float(L_i)
                    stratum_res_sum[s] += float(L_i)
                    stratum_mask_frac_sum[s] += (float(m_mask) / float(L_i)) * float(L_i)
                    w_site = np.full(len(y_np), float(L_i) / float(int(n_strata) * m_mask), dtype=np.float64)
                    cal_buf.add(z_np, y_np, weights=w_site)
                    stratum_cal_bufs[s].add(
                        z_np, y_np, weights=np.full(len(y_np), float(L_i) / float(m_mask), dtype=np.float64)
                    )

            z, y, w = cal_buf.finalize()
            summary = _summarize_seq_bits(
                final_bits,
                final_lens,
                logits_20=z,
                targets_20=y,
                weights=w,
                transferred_temperature=transferred_temperature,
                readout_protocol="mdm_16_aa20",
            )
            eff_t = float(summary["optimal_temperature"])
            if math.isfinite(eff_t):
                seq_cal_rates = np.asarray(
                    [
                        float(
                            np.mean(
                                [
                                    float(per_position_aa20_bits_at_temperature(zk, yk, eff_t).mean())
                                    for zk, yk in zip(all_s_z[i], all_s_y[i])
                                ]
                            )
                        )
                        for i in range(len(records))
                    ],
                    dtype=np.float64,
                )
                l_arr = np.asarray(final_lens, dtype=np.float64)
                b_arr = np.asarray(final_bits, dtype=np.float64)
                boot = compute_split_cluster_bootstrap(
                    records,
                    b_arr * l_arr,
                    l_arr,
                    seq_cal_bits=seq_cal_rates * l_arr,
                    seed_tag=f"{self.model_id}:mdm_16",
                )
                summary["n_clusters"] = int(boot["n_clusters"])
                summary["bootstrap"] = {
                    "bits_per_res": boot["bits_per_res"],
                    "calibrated_bits_per_res": boot["calibrated_bits_per_res"],
                    "delta_cal_bits": boot["delta_cal_bits"],
                }
                summary["_replicates_raw"] = boot["_replicates_raw"]
                summary["_replicates_cal"] = boot["_replicates_cal"]

            stratum_curve, extra_ood, fitted_t_s = _finalize_mdm_stratum_curve(
                stratum_weighted_sum,
                stratum_res_sum,
                stratum_mask_frac_sum,
                stratum_cal_buffers=stratum_cal_bufs,
                transferred_stratum_temperatures=transferred_stratum_temperatures,
            )
            summary["n_strata"] = int(n_strata)
            summary["stratum_curve"] = stratum_curve
            summary.update(extra_ood)
            summary["_stratum_temperatures"] = fitted_t_s

        return broadcast_object_from_rank0(summary, is_distributed=eff_ctx.is_distributed)

    @torch.no_grad()
    def _eval_loo(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int,
        n_probes: int,
        eval_seed: int,
        max_calibration_positions: int,
        transferred_temperature: float | None = None,
        ctx: EvalDistContext | None = None,
    ) -> dict[str, Any]:
        if not records:
            return _summarize_seq_bits([], [], readout_protocol="loo_aa20")
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        dev = self._runtime_device()
        aa20_t = self.aa20_ids_t.to(dev)
        bs = max(1, int(batch_size))
        local_pairs: list[tuple[int, tuple[float, int, np.ndarray, np.ndarray, int]]] = []

        with _precision_ctx(str(dev), self.dtype):
            for orig_i in range(eff_ctx.rank, len(records), eff_ctx.world_size):
                rec = records[orig_i]
                ids, offset = self._encode_aa_tokens(rec.sequence)
                L = min(len(rec.sequence), self.max_residues)
                probes = deterministic_loo_positions(orig_i, L, n_probes=n_probes, eval_seed=eval_seed + 200)
                row = torch.as_tensor(ids, dtype=torch.long, device=dev)
                site_bits: list[float] = []
                z_chunks: list[np.ndarray] = []
                y_chunks: list[np.ndarray] = []
                for start in range(0, len(probes), bs):
                    chunk = probes[start : start + bs]
                    b_inp = row.unsqueeze(0).repeat(len(chunk), 1)
                    b_attn = torch.ones_like(b_inp)
                    for r_i, p in enumerate(chunk):
                        b_inp[r_i, offset + int(p)] = self.mask_id
                    logits = self._forward_batch(b_inp, b_attn)
                    idx_rows = torch.arange(len(chunk), device=dev)
                    idx_cols = torch.as_tensor(offset + chunk, dtype=torch.long, device=dev)
                    z20 = aa20_restricted_logits(logits[idx_rows, idx_cols, :], aa20_t)
                    y_np = np.asarray([AA20_INDEX[rec.sequence[int(p)]] for p in chunk], dtype=np.int64)
                    y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                    ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                    site_bits.extend(ce_bits.detach().cpu().tolist())
                    z_np = z20.detach().cpu().numpy()
                    z_chunks.append(z_np)
                    y_chunks.append(y_np)
                local_pairs.append(
                    (
                        orig_i,
                        (
                            float(np.mean(site_bits)),
                            int(L),
                            np.concatenate(z_chunks, axis=0),
                            np.concatenate(y_chunks, axis=0),
                            int(len(probes)),
                        ),
                    )
                )

        gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)
        summary: dict[str, Any] | None = None
        if eff_ctx.is_rank0:
            cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 53)
            seq_bits: list[float] = []
            seq_lens: list[int] = []
            per_seq_z: list[np.ndarray] = []
            per_seq_y: list[np.ndarray] = []
            for _orig_i, (bit_i, L_i, z_cat, y_cat, n_p_i) in gathered:
                seq_bits.append(bit_i)
                seq_lens.append(L_i)
                per_seq_z.append(z_cat)
                per_seq_y.append(y_cat)
                w_seq = np.full(len(y_cat), float(L_i) / float(n_p_i), dtype=np.float64)
                cal_buf.add(z_cat, y_cat, weights=w_seq)

            z, y, w = cal_buf.finalize()
            summary = _summarize_seq_bits(
                seq_bits,
                seq_lens,
                logits_20=z,
                targets_20=y,
                weights=w,
                records=records,
                per_seq_z20=per_seq_z,
                per_seq_y20=per_seq_y,
                transferred_temperature=transferred_temperature,
                readout_protocol="loo_aa20",
                seed_tag=f"{self.model_id}:loo",
            )
            summary["n_probes_per_seq"] = int(n_probes)

        return broadcast_object_from_rank0(summary, is_distributed=eff_ctx.is_distributed)

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        ctx = resolve_eval_dist_context(rank, world_size)
        aa20_t = (calibration_context or {}).get("aa20_temperatures") or {}
        stratum_t = (calibration_context or {}).get("mdm_stratum_temperatures")
        return {
            "mlm_15": self._eval_mlm15(
                records,
                batch_size=batch_size,
                n_draws=n_mlm15_draws,
                eval_seed=eval_seed,
                max_calibration_positions=max_calibration_positions,
                transferred_temperature=aa20_t.get("mlm_15"),
                ctx=ctx,
            ),
            "loo": self._eval_loo(
                records,
                batch_size=batch_size,
                n_probes=n_loo_probes,
                eval_seed=eval_seed,
                max_calibration_positions=max_calibration_positions,
                transferred_temperature=aa20_t.get("loo"),
                ctx=ctx,
            ),
            "mdm_16": self._eval_mdm16(
                records,
                batch_size=batch_size,
                n_strata=n_mdm_strata,
                eval_seed=eval_seed,
                max_calibration_positions=max_calibration_positions,
                transferred_temperature=aa20_t.get("mdm_16"),
                transferred_stratum_temperatures=stratum_t,
                ctx=ctx,
            ),
        }


class MDMOpenEvaluator(MaskedLMOpenEvaluator):
    """Discrete Diffusion / Order-Agnostic PLM evaluator (DPLM, EvoDiff-OA, MDM)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("family_kind", "mdm")
        kwargs.setdefault("primary_readout", "mdm_16")
        super().__init__(**kwargs)

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        return super().evaluate_sequence_split(
            records,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            calibration_context=calibration_context,
            rank=rank,
            world_size=world_size,
        )


# --------------------------------------------------------------------------- #
# 4A. ProteinMPNN Structure-Conditioned Evaluator (+ Shuffled Derangement Control)
# --------------------------------------------------------------------------- #


class ProteinMPNNOpenEvaluator(OpenModelAuditEvaluator):
    """Evaluates ProteinMPNN strictly over canonical AA20 (stripping index 20 ``X``) with shuffled 3D control."""

    def __init__(
        self,
        adapter: Any,
        *,
        n_permutations: int = 4,
    ) -> None:
        pcounts = count_model_parameters(adapter.model)
        super().__init__(
            model_id=str(adapter.arm),
            family_kind="structure_conditioned",
            primary_readout="ar_3d_perm_avg",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=str(adapter.device),
            dtype=str(adapter.dtype),
            supports_sequence_splits=False,
            supports_3d_panel=True,
            supports_3d_ablation=False,
            extra_metadata={
                "readout_protocol": "ar_3d_aa20",
                "variant": adapter.spec.variant,
                "noise_angstrom": adapter.ckpt_noise_level,
                "ca_only": adapter.spec.ca_only,
                "n_permutations": int(n_permutations),
            },
        )
        self.adapter = adapter
        self.n_permutations = int(n_permutations)

    @torch.no_grad()
    def _eval_3d_single_condition(
        self,
        records: Sequence[Paired3DRecord],
        coords_by_key: Mapping[str, np.ndarray],
        *,
        n_loo_probes: int,
        eval_seed: int,
        tag_suffix: str = "true",
        ctx: EvalDistContext | None = None,
    ) -> dict[str, Any]:
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        if not records:
            return {
                "ar_3d_perm_avg": _summarize_seq_bits([], [], readout_protocol="ar_3d_aa20"),
                "loo_3d": _summarize_seq_bits([], [], readout_protocol="loo_3d_aa20"),
            }
        from src.infosd.open_model_audit.adapters.proteinmpnn_adapter import _canonical_permutations, _encode_mpnn_seq

        aa20_t = torch.arange(20, dtype=torch.long, device=self.device)
        local_pairs: list[
            tuple[int, tuple[float, float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]
        ] = []

        with _precision_ctx(self.device, self.dtype):
            for idx in range(eff_ctx.rank, len(records), eff_ctx.world_size):
                rec = records[idx]
                seq = rec.sequence
                L = len(seq)
                coords = coords_by_key[rec.coords_key]
                h_V_enc, h_E, E_idx, h_EXV, mask_t = self.adapter._encode_single_backbone(coords)
                S_base = torch.from_numpy(_encode_mpnn_seq(seq)).to(device=self.device, dtype=torch.long).unsqueeze(0)
                y_np = np.asarray([AA20_INDEX[aa] for aa in seq], dtype=np.int64)
                y_t = torch.as_tensor(y_np, dtype=torch.long, device=self.device)

                # 1. Permutation-averaged exact AR joint entropy strictly over AA20 (logits[..., :20]).
                # Seeded by purpose and record rather than `eval_seed + idx`, which meets the shuffled 3D panel's
                # `eval_seed + 777` at record 777. One decoding-order set per record, shared by the true and
                # shuffled conditions on purpose: it is the nuisance the paired contrast holds fixed.
                orders_np = _canonical_permutations(
                    L,
                    n_permutations=self.n_permutations,
                    seed=derive_seed(eval_seed, f"mpnn_decoding_order:{idx}"),
                )
                n_p = orders_np.shape[0]
                orders_t = torch.from_numpy(orders_np).to(device=self.device, dtype=torch.long)
                logits_ar, _ = self.adapter.model.decode_from_encoded(
                    h_V_enc.expand(n_p, -1, -1),
                    h_E.expand(n_p, -1, -1, -1),
                    E_idx.expand(n_p, -1, -1),
                    h_EXV.expand(n_p, -1, -1, -1),
                    S_base.expand(n_p, -1),
                    mask_t.expand(n_p, -1),
                    orders_t,
                )
                z20_ar = aa20_restricted_logits(logits_ar.float(), aa20_t)  # (n_p, L, 20)
                ce_ar_bits = (
                    F.cross_entropy(
                        z20_ar.reshape(-1, 20),
                        y_t.unsqueeze(0).expand(n_p, -1).reshape(-1),
                        reduction="none",
                    ).to(torch.float64)
                    / LN2
                )
                ar_bit_i = float(ce_ar_bits.mean().item())
                z_ar_np = z20_ar.reshape(-1, 20).detach().cpu().numpy()
                y_ar_np = np.tile(y_np, n_p)

                # 2. Single-site LOO (32 probes/seq by default: place each probed position LAST in decoding order)
                probes = deterministic_loo_positions(idx, L, n_probes=n_loo_probes, eval_seed=eval_seed + 300)
                base_order = np.arange(L, dtype=np.int64)
                loo_orders = np.empty((len(probes), L), dtype=np.int64)
                for r_i, p in enumerate(probes):
                    loo_orders[r_i, :-1] = base_order[base_order != int(p)]
                    loo_orders[r_i, -1] = int(p)
                loo_orders_t = torch.from_numpy(loo_orders).to(device=self.device, dtype=torch.long)
                logits_loo, _ = self.adapter.model.decode_from_encoded(
                    h_V_enc.expand(len(probes), -1, -1),
                    h_E.expand(len(probes), -1, -1, -1),
                    E_idx.expand(len(probes), -1, -1),
                    h_EXV.expand(len(probes), -1, -1, -1),
                    S_base.expand(len(probes), -1),
                    mask_t.expand(len(probes), -1),
                    loo_orders_t,
                )
                row_idx = torch.arange(len(probes), device=self.device)
                col_idx = torch.as_tensor(probes, dtype=torch.long, device=self.device)
                z20_loo = aa20_restricted_logits(logits_loo[row_idx, col_idx, :].float(), aa20_t)
                y_loo_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in probes], dtype=np.int64)
                y_loo_t = torch.as_tensor(y_loo_np, dtype=torch.long, device=self.device)
                ce_loo_bits = F.cross_entropy(z20_loo, y_loo_t, reduction="none").to(torch.float64) / LN2
                loo_bit_i = float(ce_loo_bits.mean().item())
                z_loo_np = z20_loo.detach().cpu().numpy()

                local_pairs.append(
                    (
                        idx,
                        (
                            ar_bit_i,
                            loo_bit_i,
                            int(L),
                            z_ar_np,
                            y_ar_np,
                            z_loo_np,
                            y_loo_np,
                            int(len(probes)),
                        ),
                    )
                )

        gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)
        if not eff_ctx.is_rank0:
            return {}

        ar_seq_bits: list[float] = []
        loo_seq_bits: list[float] = []
        seq_lens: list[int] = []
        ar_seq_z: list[np.ndarray] = []
        ar_seq_y: list[np.ndarray] = []
        loo_seq_z: list[np.ndarray] = []
        loo_seq_y: list[np.ndarray] = []
        ar_cal = _CalibrationBuffer(seed=eval_seed + 1)
        loo_cal = _CalibrationBuffer(seed=eval_seed + 2)

        for _idx, (ar_b, loo_b, L_i, z_ar_np, y_ar_np, z_loo_np, y_loo_np, n_p_i) in gathered:
            ar_seq_bits.append(ar_b)
            loo_seq_bits.append(loo_b)
            seq_lens.append(L_i)
            ar_seq_z.append(z_ar_np)
            ar_seq_y.append(y_ar_np)
            loo_seq_z.append(z_loo_np)
            loo_seq_y.append(y_loo_np)
            ar_cal.add(z_ar_np, y_ar_np)
            w_loo = np.full(len(y_loo_np), float(L_i) / float(n_p_i), dtype=np.float64)
            loo_cal.add(z_loo_np, y_loo_np, weights=w_loo)

        za, ya, wa = ar_cal.finalize()
        zl, yl, wl = loo_cal.finalize()
        ar_summary = _summarize_seq_bits(
            ar_seq_bits,
            seq_lens,
            logits_20=za,
            targets_20=ya,
            weights=wa,
            records=records,
            per_seq_z20=ar_seq_z,
            per_seq_y20=ar_seq_y,
            readout_protocol="ar_3d_aa20",
            seed_tag=f"{self.model_id}:ar_3d:{tag_suffix}",
        )
        loo_summary = _summarize_seq_bits(
            loo_seq_bits,
            seq_lens,
            logits_20=zl,
            targets_20=yl,
            weights=wl,
            records=records,
            per_seq_z20=loo_seq_z,
            per_seq_y20=loo_seq_y,
            readout_protocol="loo_3d_aa20",
            seed_tag=f"{self.model_id}:loo_3d:{tag_suffix}",
        )
        loo_summary["n_probes_per_seq"] = int(n_loo_probes)
        return {"ar_3d_perm_avg": ar_summary, "loo_3d": loo_summary}

    def _assemble_mpnn_node(
        self,
        records: Sequence[Paired3DRecord],
        true_cond: Mapping[str, Any],
        shuf_cond: Mapping[str, Any] | None,
        *,
        seq_reference_bits: float | None,
        scope_tag: str,
    ) -> dict[str, Any]:
        ar_true = true_cond["ar_3d_perm_avg"]
        loo_true = true_cond["loo_3d"]
        node: dict[str, Any] = {
            "ar_3d_perm_avg": ar_true,
            "loo_3d": loo_true,
            "h_true": {"ar_3d_perm_avg": ar_true, "loo_3d": loo_true},
            "b_ext_ar": compute_multitrack_b_ext(
                ar_true["bits_per_res"], h_unconditioned=None, h_seq_reference=seq_reference_bits
            ),
            "b_ext_loo": compute_multitrack_b_ext(
                loo_true["bits_per_res"], h_unconditioned=None, h_seq_reference=seq_reference_bits
            ),
        }
        if shuf_cond is not None and len(records) > 0:
            ar_shuf = shuf_cond["ar_3d_perm_avg"]
            loo_shuf = shuf_cond["loo_3d"]
            node["h_shuffled"] = {"ar_3d_perm_avg": ar_shuf, "loo_3d": loo_shuf}
            b_vs_shuf: dict[str, Any] = {}
            for r_key in ("ar_3d_perm_avg", "loo_3d"):
                t_node = true_cond[r_key]
                s_node = shuf_cond[r_key]
                b_vs_shuf[r_key] = compute_paired_b_ext_with_bootstrap(
                    records,
                    t_node["_seq_raw_total_bits"],
                    s_node["_seq_raw_total_bits"],
                    t_node["_seq_weights"],
                    conditioned_cal_seq_bits=t_node.get("_seq_cal_total_bits"),
                    baseline_cal_seq_bits=s_node.get("_seq_cal_total_bits"),
                    seed_tag=f"{self.model_id}:{scope_tag}:{r_key}:vs_shuffled",
                )
            node["b_ext_vs_shuffled"] = b_vs_shuf
        return node

    def evaluate_3d_panel(
        self,
        records: Sequence[Paired3DRecord],
        coords_by_key: Mapping[str, np.ndarray],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        seq_reference_bits: float | None = None,
        include_shuffled_control: bool = True,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, Any]:
        del batch_size, n_mlm15_draws, n_mdm_strata
        ctx = resolve_eval_dist_context(rank, world_size)

        already_shuffled = bool(records) and all(
            str(r.source_kind).endswith("_shuffled_control") for r in records
        )
        run_shuf = bool(include_shuffled_control and not already_shuffled and len(records) > 0)
        shuf_records, shuf_coords = (
            build_shuffled_3d_panel(records, coords_by_key, seed=eval_seed + 777)
            if run_shuf
            else ([], {})
        )

        true_all = self._eval_3d_single_condition(
            records, coords_by_key, n_loo_probes=n_loo_probes, eval_seed=eval_seed, tag_suffix="true_all", ctx=ctx
        )
        shuf_all = (
            self._eval_3d_single_condition(
                shuf_records,
                shuf_coords,
                n_loo_probes=n_loo_probes,
                eval_seed=eval_seed,
                tag_suffix="shuf_all",
                ctx=ctx,
            )
            if run_shuf
            else None
        )

        by_group_idx: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(records):
            by_group_idx[r.domain_group].append(idx)

        group_conds: dict[str, tuple[list[Paired3DRecord], dict[str, Any], dict[str, Any] | None]] = {}
        for grp in sorted(by_group_idx.keys()):
            idxs = by_group_idx[grp]
            g_recs = [records[i] for i in idxs]
            g_true = self._eval_3d_single_condition(
                g_recs,
                coords_by_key,
                n_loo_probes=n_loo_probes,
                eval_seed=eval_seed,
                tag_suffix=f"true_{grp}",
                ctx=ctx,
            )
            g_shuf = (
                self._eval_3d_single_condition(
                    [shuf_records[i] for i in idxs],
                    shuf_coords,
                    n_loo_probes=n_loo_probes,
                    eval_seed=eval_seed,
                    tag_suffix=f"shuf_{grp}",
                    ctx=ctx,
                )
                if run_shuf
                else None
            )
            group_conds[grp] = (g_recs, g_true, g_shuf)

        out: dict[str, Any] | None = None
        if ctx.is_rank0:
            out = {
                "overall": self._assemble_mpnn_node(
                    records, true_all, shuf_all, seq_reference_bits=seq_reference_bits, scope_tag="overall"
                ),
                "by_domain_group": {
                    grp: self._assemble_mpnn_node(
                        g_recs, g_true, g_shuf, seq_reference_bits=seq_reference_bits, scope_tag=grp
                    )
                    for grp, (g_recs, g_true, g_shuf) in group_conds.items()
                },
            }
        return broadcast_object_from_rank0(out, is_distributed=ctx.is_distributed)


# --------------------------------------------------------------------------- #
# 4B. SaProt Multi-Track (AA + Foldseek 3Di) Evaluator (+ Shuffled 3Di & OOD Curve)
# --------------------------------------------------------------------------- #


class SaProtOpenEvaluator(OpenModelAuditEvaluator):
    """Evaluates SaProt across ``#`` (`empty`), ``full_3di``, ``context_only_3di``, and ``shuffled_3di``."""

    def __init__(self, adapter: Any) -> None:
        pcounts = count_model_parameters(adapter.model)
        super().__init__(
            model_id=str(adapter.arm),
            family_kind="structure_conditioned",
            primary_readout="mlm_15",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=str(adapter.device),
            dtype=str(adapter.dtype),
            supports_sequence_splits=True,
            supports_3d_panel=True,
            supports_3d_ablation=True,
            extra_metadata={"vocab_kind": "saprot_441_aa_3di", "readout_protocol": "mlm_aa20"},
        )
        self.adapter = adapter
        self.pad_id = (
            int(adapter.tokenizer.pad_token_id)
            if getattr(adapter.tokenizer, "pad_token_id", None) is not None
            else 1
        )
        mat_21 = [list(adapter.aa_struct_ids[aa]) + [int(adapter.aa_hash_id[aa])] for aa in AA20]
        self._aa20_21_ids_t = torch.as_tensor(mat_21, dtype=torch.long, device=self.device)
        self._ids_given_3di: dict[str, torch.Tensor] = {}
        for s_char in adapter.struct_chars:
            self._ids_given_3di[s_char] = torch.as_tensor(
                [int(adapter.vocab[f"{aa}{s_char}"]) for aa in AA20],
                dtype=torch.long,
                device=self.device,
            )

    def _encode(self, sequence: str, three_di: str | None) -> tuple[list[int], int]:
        if three_di is None:
            combined = "".join(f"{aa}#" for aa in sequence)
        else:
            combined = "".join(f"{aa}{s.lower()}" for aa, s in zip(sequence, three_di))
        ids = [int(v) for v in self.adapter.tokenizer(combined)["input_ids"]]
        if len(ids) != len(sequence) + 2:
            raise ValueError(f"SaProt token length mismatch: got {len(ids)}, expected {len(sequence) + 2}")
        return ids, 1

    def _aa20_logits_from_full(self, row_logits: torch.Tensor, known_3di: str | None) -> torch.Tensor:
        """Convert full 446-vocab logits ``(V,)`` to strict 20-AA logits ``(20,)``."""
        if known_3di is not None and known_3di in self._ids_given_3di:
            idx_t = self._ids_given_3di[known_3di].to(row_logits.device)
            return row_logits.index_select(0, idx_t).float()
        full_lp = F.log_softmax(row_logits.float(), dim=-1)
        return torch.logsumexp(full_lp[self._aa20_21_ids_t.to(row_logits.device)], dim=-1)

    @torch.no_grad()
    def _eval_readouts_generic(
        self,
        records: Sequence[Any],
        seqs: Sequence[str],
        three_di_list: Sequence[str | None],
        *,
        use_target_3di_mask: bool,
        batch_size: int,
        n_mlm15_draws: int,
        n_loo_probes: int,
        n_mdm_strata: int,
        eval_seed: int,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        seed_prefix: str = "saprot",
        ctx: EvalDistContext | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not seqs:
            return {
                "mlm_15": _summarize_seq_bits([], []),
                "loo": _summarize_seq_bits([], []),
                "mdm_16": _summarize_seq_bits([], []),
            }
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        bs = max(1, int(batch_size))
        canon_batches = build_canonical_batches(len(seqs), bs)
        my_batches = stripe_canonical_batches(canon_batches, rank=eff_ctx.rank, world_size=eff_ctx.world_size)
        local_mask_ids = sorted({int(k) for cb in my_batches for k in cb.indices})
        local_loo_ids = list(range(eff_ctx.rank, len(seqs), eff_ctx.world_size))
        needed_ids = sorted(set(local_mask_ids) | set(local_loo_ids))
        encoded = {i: self._encode(seqs[i], three_di_list[i]) for i in needed_ids}
        seq_lens = [len(s) for s in seqs]
        aa20_t = (calibration_context or {}).get("aa20_temperatures") or {}
        stratum_t = (calibration_context or {}).get("mdm_stratum_temperatures")

        def _run_mask_mode(mode: str, n_steps: int) -> dict[str, Any]:
            seq_step_bits: dict[int, list[float]] = {i: [] for i in local_mask_ids}
            seq_z_parts: dict[int, list[np.ndarray]] = {i: [] for i in local_mask_ids}
            seq_y_parts: dict[int, list[np.ndarray]] = {i: [] for i in local_mask_ids}

            with _precision_ctx(self.device, self.dtype):
                for step in range(n_steps):
                    for cb in my_batches:
                        batch_seq_ids = [int(k) for k in cb.indices]
                        chunk_ids = [encoded[i][0] for i in batch_seq_ids]
                        max_t = max(len(x) for x in chunk_ids)
                        inp = torch.full((len(batch_seq_ids), max_t), self.pad_id, dtype=torch.long, device=self.device)
                        attn = torch.zeros_like(inp)
                        chunk_pos: list[np.ndarray] = []
                        chunk_known: list[list[str | None]] = []

                        for row_i, seq_i in enumerate(batch_seq_ids):
                            ids, offset = encoded[seq_i]
                            L = len(seqs[seq_i])
                            s3 = three_di_list[seq_i]
                            if mode == "mlm_15":
                                m = deterministic_fixed_rate_mask(
                                    seq_i, L, draw_idx=step, mask_rate=0.15, eval_seed=eval_seed + 100
                                )
                            else:
                                m, _m_cnt, _u = deterministic_mdm_stratum_mask(
                                    seq_i, L, stratum=step, n_strata=n_steps, eval_seed=eval_seed
                                )
                            pos = np.flatnonzero(m)
                            t_ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
                            known_list: list[str | None] = []
                            for p in pos:
                                if use_target_3di_mask and s3 is not None:
                                    sc = s3[int(p)].lower()
                                    if sc in self.adapter.hash_struct_id:
                                        t_ids[offset + int(p)] = self.adapter.hash_struct_id[sc]
                                        known_list.append(sc)
                                    else:
                                        t_ids[offset + int(p)] = self.adapter.mask_id
                                        known_list.append(None)
                                else:
                                    t_ids[offset + int(p)] = self.adapter.mask_id
                                    known_list.append(None)
                            inp[row_i, : len(ids)] = t_ids
                            attn[row_i, : len(ids)] = 1
                            chunk_pos.append(pos)
                            chunk_known.append(known_list)

                        logits = self.adapter._forward_logits(inp, attention_mask=attn)
                        for row_i, seq_i in enumerate(batch_seq_ids):
                            _, offset = encoded[seq_i]
                            pos = chunk_pos[row_i]
                            known_list = chunk_known[row_i]
                            z_rows = torch.stack(
                                [
                                    self._aa20_logits_from_full(logits[row_i, offset + int(p)], kn)
                                    for p, kn in zip(pos, known_list)
                                ],
                                dim=0,
                            )
                            y_np = np.asarray([AA20_INDEX[seqs[seq_i][int(p)]] for p in pos], dtype=np.int64)
                            y_t = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
                            ce_bits = F.cross_entropy(z_rows, y_t, reduction="none").to(torch.float64) / LN2
                            h_val = float(ce_bits.mean().item())
                            seq_step_bits[seq_i].append(h_val)
                            z_np = z_rows.detach().cpu().numpy()
                            seq_z_parts[seq_i].append(z_np)
                            seq_y_parts[seq_i].append(y_np)

            local_pairs = [
                (seq_i, (seq_step_bits[seq_i], seq_z_parts[seq_i], seq_y_parts[seq_i]))
                for seq_i in local_mask_ids
            ]
            gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)
            res: dict[str, Any] | None = None
            if eff_ctx.is_rank0:
                cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 7)
                stratum_weighted_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_res_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_mask_frac_sum = np.zeros(n_steps, dtype=np.float64)
                per_s_cap = max(2048, int(max_calibration_positions) // max(1, n_steps))
                stratum_cal_bufs = (
                    [_CalibrationBuffer(max_positions=per_s_cap, seed=eval_seed + 300 + s) for s in range(n_steps)]
                    if mode == "mdm_16"
                    else None
                )
                final_bits: list[float] = []
                all_z_parts: list[list[np.ndarray]] = []
                all_y_parts: list[list[np.ndarray]] = []
                for seq_i, (s_bits, z_list, y_list) in gathered:
                    L = seq_lens[seq_i]
                    final_bits.append(float(np.mean(s_bits)))
                    all_z_parts.append(z_list)
                    all_y_parts.append(y_list)
                    for step in range(n_steps):
                        h_val = float(s_bits[step])
                        z_np = z_list[step]
                        y_np = y_list[step]
                        if mode == "mdm_16" and stratum_cal_bufs is not None:
                            stratum_weighted_sum[step] += h_val * float(L)
                            stratum_res_sum[step] += float(L)
                            stratum_mask_frac_sum[step] += (float(len(y_np)) / float(L)) * float(L)
                            stratum_cal_bufs[step].add(
                                z_np, y_np, weights=np.full(len(y_np), float(L) / float(len(y_np)), dtype=np.float64)
                            )
                        w_site = np.full(len(y_np), float(L) / float(n_steps * len(y_np)), dtype=np.float64)
                        cal_buf.add(z_np, y_np, weights=w_site)

                z, y, w = cal_buf.finalize()
                res = _summarize_seq_bits(
                    final_bits,
                    seq_lens,
                    logits_20=z,
                    targets_20=y,
                    weights=w,
                    transferred_temperature=aa20_t.get(mode),
                    readout_protocol=f"{mode}_aa20",
                )
                eff_t = float(res["optimal_temperature"])
                if math.isfinite(eff_t):
                    seq_cal_rates = np.asarray(
                        [
                            float(
                                np.mean(
                                    [
                                        float(per_position_aa20_bits_at_temperature(zk, yk, eff_t).mean())
                                        for zk, yk in zip(all_z_parts[i], all_y_parts[i])
                                    ]
                                )
                            )
                            for i in range(len(seqs))
                        ],
                        dtype=np.float64,
                    )
                    l_arr = np.asarray(seq_lens, dtype=np.float64)
                    b_arr = np.asarray(final_bits, dtype=np.float64)
                    boot = compute_split_cluster_bootstrap(
                        records,
                        b_arr * l_arr,
                        l_arr,
                        seq_cal_bits=seq_cal_rates * l_arr,
                        seed_tag=f"{self.model_id}:{seed_prefix}:{mode}",
                    )
                    res["n_clusters"] = int(boot["n_clusters"])
                    res["bootstrap"] = {
                        "bits_per_res": boot["bits_per_res"],
                        "calibrated_bits_per_res": boot["calibrated_bits_per_res"],
                        "delta_cal_bits": boot["delta_cal_bits"],
                    }
                    res["_replicates_raw"] = boot["_replicates_raw"]
                    res["_replicates_cal"] = boot["_replicates_cal"]
                    res["_seq_raw_total_bits"] = b_arr * l_arr
                    res["_seq_cal_total_bits"] = seq_cal_rates * l_arr
                    res["_seq_weights"] = l_arr

                if mode == "mdm_16" and stratum_cal_bufs is not None:
                    curve, extra_ood, fitted_t_s = _finalize_mdm_stratum_curve(
                        stratum_weighted_sum,
                        stratum_res_sum,
                        stratum_mask_frac_sum,
                        stratum_cal_buffers=stratum_cal_bufs,
                        transferred_stratum_temperatures=stratum_t,
                    )
                    res["n_strata"] = int(n_steps)
                    res["stratum_curve"] = curve
                    res.update(extra_ood)
                    res["_stratum_temperatures"] = fitted_t_s
                else:
                    res["n_draws"] = int(n_steps)
            return broadcast_object_from_rank0(res, is_distributed=eff_ctx.is_distributed)

        # Single-site LOO
        loo_local_pairs: list[tuple[int, tuple[float, np.ndarray, np.ndarray, int]]] = []
        with _precision_ctx(self.device, self.dtype):
            for seq_i in local_loo_ids:
                seq = seqs[seq_i]
                s3 = three_di_list[seq_i]
                ids, offset = encoded[seq_i]
                L = len(seq)
                probes = deterministic_loo_positions(seq_i, L, n_probes=n_loo_probes, eval_seed=eval_seed + 200)
                row = torch.as_tensor(ids, dtype=torch.long, device=self.device)
                site_bits: list[float] = []
                z_chunks: list[np.ndarray] = []
                y_chunks: list[np.ndarray] = []
                for start in range(0, len(probes), bs):
                    chunk = probes[start : start + bs]
                    b_inp = row.unsqueeze(0).repeat(len(chunk), 1)
                    b_attn = torch.ones_like(b_inp)
                    known_list = []
                    for r_i, p in enumerate(chunk):
                        if use_target_3di_mask and s3 is not None and s3[int(p)].lower() in self.adapter.hash_struct_id:
                            sc = s3[int(p)].lower()
                            b_inp[r_i, offset + int(p)] = self.adapter.hash_struct_id[sc]
                            known_list.append(sc)
                        else:
                            b_inp[r_i, offset + int(p)] = self.adapter.mask_id
                            known_list.append(None)
                    logits = self.adapter._forward_logits(b_inp, attention_mask=b_attn)
                    z_rows = torch.stack(
                        [
                            self._aa20_logits_from_full(logits[r_i, offset + int(p)], kn)
                            for r_i, (p, kn) in enumerate(zip(chunk, known_list))
                        ],
                        dim=0,
                    )
                    y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in chunk], dtype=np.int64)
                    y_t = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
                    ce_bits = F.cross_entropy(z_rows, y_t, reduction="none").to(torch.float64) / LN2
                    site_bits.extend(ce_bits.detach().cpu().tolist())
                    z_np = z_rows.detach().cpu().numpy()
                    z_chunks.append(z_np)
                    y_chunks.append(y_np)
                loo_local_pairs.append(
                    (
                        seq_i,
                        (
                            float(np.mean(site_bits)),
                            np.concatenate(z_chunks, axis=0),
                            np.concatenate(y_chunks, axis=0),
                            int(len(probes)),
                        ),
                    )
                )

        loo_gathered = gather_indexed_objects(loo_local_pairs, is_distributed=eff_ctx.is_distributed)
        loo_res: dict[str, Any] | None = None
        if eff_ctx.is_rank0:
            loo_bits: list[float] = []
            loo_z_seq: list[np.ndarray] = []
            loo_y_seq: list[np.ndarray] = []
            loo_cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 19)
            for seq_i, (bit_i, z_cat, y_cat, n_p_i) in loo_gathered:
                L = seq_lens[seq_i]
                loo_bits.append(bit_i)
                loo_z_seq.append(z_cat)
                loo_y_seq.append(y_cat)
                w_seq = np.full(len(y_cat), float(L) / float(n_p_i), dtype=np.float64)
                loo_cal.add(z_cat, y_cat, weights=w_seq)
            zl, yl, wl = loo_cal.finalize()
            loo_res = _summarize_seq_bits(
                loo_bits,
                seq_lens,
                logits_20=zl,
                targets_20=yl,
                weights=wl,
                records=records,
                per_seq_z20=loo_z_seq,
                per_seq_y20=loo_y_seq,
                transferred_temperature=aa20_t.get("loo"),
                readout_protocol="loo_aa20",
                seed_tag=f"{self.model_id}:{seed_prefix}:loo",
            )
            loo_res["n_probes_per_seq"] = int(n_loo_probes)
        loo_res = broadcast_object_from_rank0(loo_res, is_distributed=eff_ctx.is_distributed)

        return {
            "mlm_15": _run_mask_mode("mlm_15", int(n_mlm15_draws)),
            "loo": loo_res,
            "mdm_16": _run_mask_mode("mdm_16", int(n_mdm_strata)),
        }

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        ctx = resolve_eval_dist_context(rank, world_size)
        seqs = [r.sequence for r in records]
        return self._eval_readouts_generic(
            records,
            seqs,
            [None] * len(seqs),
            use_target_3di_mask=False,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            calibration_context=calibration_context,
            seed_prefix="seq_split",
            ctx=ctx,
        )

    @staticmethod
    def _permute_3di_strings(records: Sequence[Paired3DRecord], seed: int) -> list[str]:
        rng = np.random.default_rng(int(seed))
        out: list[str] = []
        for rec in records:
            chars = list(rec.three_di_seq)
            if len(chars) > 1:
                perm = rng.permutation(len(chars))
                shuf = "".join(chars[i] for i in perm)
                if shuf == rec.three_di_seq and len(set(chars)) > 1:
                    for shift in range(1, len(chars)):
                        cand = rec.three_di_seq[shift:] + rec.three_di_seq[:shift]
                        if cand != rec.three_di_seq:
                            shuf = cand
                            break
                out.append(shuf)
            else:
                out.append(rec.three_di_seq)
        return out

    def _eval_3d_subset(
        self,
        records: Sequence[Paired3DRecord],
        *,
        shuf_tdis: Sequence[str] | None,
        batch_size: int,
        n_mlm15_draws: int,
        n_loo_probes: int,
        n_mdm_strata: int,
        eval_seed: int,
        scope_tag: str = "overall",
        ctx: EvalDistContext | None = None,
    ) -> dict[str, Any]:
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        seqs = [r.sequence for r in records]
        tdis = [r.three_di_seq for r in records]
        uncond = self._eval_readouts_generic(
            records,
            seqs,
            [None] * len(seqs),
            use_target_3di_mask=False,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            seed_prefix=f"{scope_tag}:empty",
            ctx=eff_ctx,
        )
        cond_full = self._eval_readouts_generic(
            records,
            seqs,
            tdis,
            use_target_3di_mask=True,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            seed_prefix=f"{scope_tag}:full_3di",
            ctx=eff_ctx,
        )
        cond_ctx_only = self._eval_readouts_generic(
            records,
            seqs,
            tdis,
            use_target_3di_mask=False,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            seed_prefix=f"{scope_tag}:ctx_3di",
            ctx=eff_ctx,
        )
        shuf_full: dict[str, Any] | None = None
        shuf_ctx: dict[str, Any] | None = None
        if shuf_tdis is not None:
            shuf_full = self._eval_readouts_generic(
                records,
                seqs,
                shuf_tdis,
                use_target_3di_mask=True,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                seed_prefix=f"{scope_tag}:shuf_full_3di",
                ctx=eff_ctx,
            )
            shuf_ctx = self._eval_readouts_generic(
                records,
                seqs,
                shuf_tdis,
                use_target_3di_mask=False,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                seed_prefix=f"{scope_tag}:shuf_ctx_3di",
                ctx=eff_ctx,
            )

        out_node: dict[str, Any] | None = None
        if eff_ctx.is_rank0:
            def _paired_map(cond_map: Mapping[str, Any], base_map: Mapping[str, Any], label: str) -> dict[str, Any]:
                res_map: dict[str, Any] = {}
                for k in ("mlm_15", "loo", "mdm_16"):
                    c_n = cond_map[k]
                    b_n = base_map[k]
                    if "_seq_raw_total_bits" in c_n and "_seq_raw_total_bits" in b_n:
                        res_map[k] = compute_paired_b_ext_with_bootstrap(
                            records,
                            c_n["_seq_raw_total_bits"],
                            b_n["_seq_raw_total_bits"],
                            c_n["_seq_weights"],
                            conditioned_cal_seq_bits=c_n.get("_seq_cal_total_bits"),
                            baseline_cal_seq_bits=b_n.get("_seq_cal_total_bits"),
                            seed_tag=f"{self.model_id}:{scope_tag}:{label}:{k}",
                        )
                    else:
                        res_map[k] = compute_multitrack_b_ext(c_n["bits_per_res"], h_unconditioned=b_n["bits_per_res"])
                return res_map

            b_ext_full = _paired_map(cond_full, uncond, "full_vs_empty")
            b_ext_ctx_only = _paired_map(cond_ctx_only, uncond, "ctx_vs_empty")
            out_node = {
                "unconditioned_null_Z": uncond,
                "conditioned_full_3di": cond_full,
                "conditioned_context_only_3di": cond_ctx_only,
                "b_ext_full_3di": b_ext_full,
                "b_ext_context_only_3di": b_ext_ctx_only,
                "b_ext_vs_empty": {
                    "full_3di": b_ext_full,
                    "context_only_3di": b_ext_ctx_only,
                },
            }
            if shuf_full is not None and shuf_ctx is not None:
                b_full_shuf = _paired_map(cond_full, shuf_full, "full_vs_shuf")
                b_ctx_shuf = _paired_map(cond_ctx_only, shuf_ctx, "ctx_vs_shuf")
                out_node["shuffled_3di"] = {
                    "full_3di": shuf_full,
                    "context_only_3di": shuf_ctx,
                }
                out_node["b_ext_full_3di_vs_shuffled"] = b_full_shuf
                out_node["b_ext_context_only_3di_vs_shuffled"] = b_ctx_shuf
                out_node["b_ext_vs_shuffled"] = {
                    "full_3di": b_full_shuf,
                    "context_only_3di": b_ctx_shuf,
                }
        return broadcast_object_from_rank0(out_node, is_distributed=eff_ctx.is_distributed)

    def evaluate_3d_panel(
        self,
        records: Sequence[Paired3DRecord],
        coords_by_key: Mapping[str, np.ndarray],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        seq_reference_bits: float | None = None,
        include_shuffled_control: bool = True,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, Any]:
        del coords_by_key, seq_reference_bits
        ctx = resolve_eval_dist_context(rank, world_size)
        already_shuffled = bool(records) and all(
            str(r.source_kind).endswith("_shuffled_control") for r in records
        )
        run_shuf = bool(include_shuffled_control and not already_shuffled and len(records) > 0)
        shuf_all_tdis = self._permute_3di_strings(records, eval_seed + 777) if run_shuf else None

        by_group_idx: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(records):
            by_group_idx[r.domain_group].append(idx)

        out: dict[str, Any] = {
            "overall": self._eval_3d_subset(
                records,
                shuf_tdis=shuf_all_tdis,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                scope_tag="overall",
                ctx=ctx,
            ),
            "by_domain_group": {},
        }
        for grp in sorted(by_group_idx.keys()):
            idxs = by_group_idx[grp]
            out["by_domain_group"][grp] = self._eval_3d_subset(
                [records[i] for i in idxs],
                shuf_tdis=[shuf_all_tdis[i] for i in idxs] if shuf_all_tdis is not None else None,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                scope_tag=grp,
                ctx=ctx,
            )
        return out


# --------------------------------------------------------------------------- #
# 4C. DPLM-2 Multi-Track (MDM Sequence + 3D Structure Tokenizer) Evaluator
# --------------------------------------------------------------------------- #


class DPLM2OpenEvaluator(OpenModelAuditEvaluator):
    """Evaluates DPLM-2 across ``seq_only`` ($Z=\\varnothing$), ``struct_conditioned`` ($Z_{\\mathrm{3D}}$), and ``shuffled_3d``."""

    def __init__(self, adapter_seq: Any, adapter_struct: Any | None = None) -> None:
        pcounts = count_model_parameters(adapter_seq.model)
        super().__init__(
            model_id=str(adapter_seq.arm),
            family_kind="mdm",
            primary_readout="mdm_16",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=str(adapter_seq.device),
            dtype=str(adapter_seq.dtype),
            supports_sequence_splits=True,
            supports_3d_panel=adapter_struct is not None,
            supports_3d_ablation=adapter_struct is not None,
            extra_metadata={
                "multitrack_backend": "dplm2_struct_tokenizer",
                "readout_protocol": "mdm_aa20",
            },
        )
        self.adapter_seq = adapter_seq
        self.adapter_struct = adapter_struct

    @torch.no_grad()
    def _eval_dplm2_records(
        self,
        records: Sequence[Any],
        adapter: Any,
        seqs: Sequence[str],
        coords_list: Sequence[np.ndarray | None],
        *,
        n_mlm15_draws: int,
        n_loo_probes: int,
        n_mdm_strata: int,
        eval_seed: int,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        seed_prefix: str = "dplm2",
        ctx: EvalDistContext | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not seqs:
            return {
                "mlm_15": _summarize_seq_bits([], []),
                "loo": _summarize_seq_bits([], []),
                "mdm_16": _summarize_seq_bits([], []),
            }
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        from src.infosd.open_model_audit.adapters.dplm2_adapter import (
            AA_MASK_ID,
            DPLM2_AA20_IDS,
            _encode_aa_to_ids,
        )

        aa20_t = torch.as_tensor(DPLM2_AA20_IDS, dtype=torch.long, device=self.device)
        local_seq_ids = list(range(eff_ctx.rank, len(seqs), eff_ctx.world_size))
        prepared: dict[int, tuple[torch.Tensor, int, bool]] = {}
        for seq_i in local_seq_ids:
            s = seqs[seq_i]
            c = coords_list[seq_i]
            aa_ids = _encode_aa_to_ids(s)
            s_ids, single_mod = adapter._resolve_struct_ids(len(s), coords=c)
            base_paired, half = adapter._build_paired_ids([aa_ids], [s_ids])
            prepared[seq_i] = (base_paired, half, bool(single_mod))
        seq_lens = [len(s) for s in seqs]
        aa20_temps = (calibration_context or {}).get("aa20_temperatures") or {}
        stratum_temps = (calibration_context or {}).get("mdm_stratum_temperatures")

        def _run_mask_mode(mode: str, n_steps: int) -> dict[str, Any]:
            local_pairs: list[tuple[int, tuple[list[float], list[np.ndarray], list[np.ndarray]]]] = []
            with _precision_ctx(self.device, self.dtype):
                for seq_i in local_seq_ids:
                    seq = seqs[seq_i]
                    base_paired, half, single_mod = prepared[seq_i]
                    L = len(seq)
                    pos_per_step: list[np.ndarray] = []
                    batch = base_paired.expand(n_steps, -1).clone()
                    for step in range(n_steps):
                        if mode == "mlm_15":
                            m = deterministic_fixed_rate_mask(
                                seq_i, L, draw_idx=step, mask_rate=0.15, eval_seed=eval_seed + 100
                            )
                        else:
                            m, _mc, _u = deterministic_mdm_stratum_mask(
                                seq_i, L, stratum=step, n_strata=n_steps, eval_seed=eval_seed
                            )
                        pos = np.flatnonzero(m)
                        pos_per_step.append(pos)
                        pos_t = torch.as_tensor(pos, dtype=torch.long, device=self.device)
                        batch[step, half + 1 + pos_t] = AA_MASK_ID

                    net_out = adapter._forward_paired(batch, single_modality=single_mod)
                    aa_logits_batch = adapter._extract_aa_logits(net_out, half).float()

                    s_bits: list[float] = []
                    s_z_parts: list[np.ndarray] = []
                    s_y_parts: list[np.ndarray] = []
                    for step, pos in enumerate(pos_per_step):
                        pos_t = torch.as_tensor(pos, dtype=torch.long, device=self.device)
                        z20 = aa20_restricted_logits(aa_logits_batch[step].index_select(0, 1 + pos_t), aa20_t)
                        y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in pos], dtype=np.int64)
                        y_t = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
                        ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                        s_bits.append(float(ce_bits.mean().item()))
                        s_z_parts.append(z20.detach().cpu().numpy())
                        s_y_parts.append(y_np)
                    local_pairs.append((seq_i, (s_bits, s_z_parts, s_y_parts)))

            gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)
            res: dict[str, Any] | None = None
            if eff_ctx.is_rank0:
                cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 3)
                stratum_weighted_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_res_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_mask_frac_sum = np.zeros(n_steps, dtype=np.float64)
                per_s_cap = max(2048, int(max_calibration_positions) // max(1, n_steps))
                stratum_cal_bufs = (
                    [_CalibrationBuffer(max_positions=per_s_cap, seed=eval_seed + 310 + s) for s in range(n_steps)]
                    if mode == "mdm_16"
                    else None
                )
                final_bits: list[float] = []
                all_z_parts: list[list[np.ndarray]] = []
                all_y_parts: list[list[np.ndarray]] = []
                for seq_i, (s_bits, z_list, y_list) in gathered:
                    L = seq_lens[seq_i]
                    final_bits.append(float(np.mean(s_bits)))
                    all_z_parts.append(z_list)
                    all_y_parts.append(y_list)
                    for step in range(n_steps):
                        h_val = float(s_bits[step])
                        z_np = z_list[step]
                        y_np = y_list[step]
                        if mode == "mdm_16" and stratum_cal_bufs is not None:
                            stratum_weighted_sum[step] += h_val * float(L)
                            stratum_res_sum[step] += float(L)
                            stratum_mask_frac_sum[step] += (float(len(y_np)) / float(L)) * float(L)
                            stratum_cal_bufs[step].add(
                                z_np, y_np, weights=np.full(len(y_np), float(L) / float(len(y_np)), dtype=np.float64)
                            )
                        w_site = np.full(len(y_np), float(L) / float(n_steps * len(y_np)), dtype=np.float64)
                        cal.add(z_np, y_np, weights=w_site)

                z, y, w = cal.finalize()
                res = _summarize_seq_bits(
                    final_bits,
                    seq_lens,
                    logits_20=z,
                    targets_20=y,
                    weights=w,
                    transferred_temperature=aa20_temps.get(mode),
                    readout_protocol=f"{mode}_aa20",
                )
                eff_t = float(res["optimal_temperature"])
                if math.isfinite(eff_t):
                    seq_cal_rates = np.asarray(
                        [
                            float(
                                np.mean(
                                    [
                                        float(per_position_aa20_bits_at_temperature(zk, yk, eff_t).mean())
                                        for zk, yk in zip(all_z_parts[i], all_y_parts[i])
                                    ]
                                )
                            )
                            for i in range(len(seqs))
                        ],
                        dtype=np.float64,
                    )
                    l_arr = np.asarray(seq_lens, dtype=np.float64)
                    b_arr = np.asarray(final_bits, dtype=np.float64)
                    boot = compute_split_cluster_bootstrap(
                        records,
                        b_arr * l_arr,
                        l_arr,
                        seq_cal_bits=seq_cal_rates * l_arr,
                        seed_tag=f"{self.model_id}:{seed_prefix}:{mode}",
                    )
                    res["n_clusters"] = int(boot["n_clusters"])
                    res["bootstrap"] = {
                        "bits_per_res": boot["bits_per_res"],
                        "calibrated_bits_per_res": boot["calibrated_bits_per_res"],
                        "delta_cal_bits": boot["delta_cal_bits"],
                    }
                    res["_replicates_raw"] = boot["_replicates_raw"]
                    res["_replicates_cal"] = boot["_replicates_cal"]
                    res["_seq_raw_total_bits"] = b_arr * l_arr
                    res["_seq_cal_total_bits"] = seq_cal_rates * l_arr
                    res["_seq_weights"] = l_arr

                if mode == "mdm_16" and stratum_cal_bufs is not None:
                    curve, extra_ood, fitted_t_s = _finalize_mdm_stratum_curve(
                        stratum_weighted_sum,
                        stratum_res_sum,
                        stratum_mask_frac_sum,
                        stratum_cal_buffers=stratum_cal_bufs,
                        transferred_stratum_temperatures=stratum_temps,
                    )
                    res["n_strata"] = int(n_steps)
                    res["stratum_curve"] = curve
                    res.update(extra_ood)
                    res["_stratum_temperatures"] = fitted_t_s
                else:
                    res["n_draws"] = int(n_steps)
            return broadcast_object_from_rank0(res, is_distributed=eff_ctx.is_distributed)

        loo_local_pairs: list[tuple[int, tuple[float, np.ndarray, np.ndarray, int]]] = []
        with _precision_ctx(self.device, self.dtype):
            for seq_i in local_seq_ids:
                seq = seqs[seq_i]
                base_paired, half, single_mod = prepared[seq_i]
                L = len(seq)
                probes = deterministic_loo_positions(seq_i, L, n_probes=n_loo_probes, eval_seed=eval_seed + 200)
                cur = len(probes)
                batch = base_paired.expand(cur, -1).clone()
                row_ar = torch.arange(cur, device=self.device, dtype=torch.long)
                pos_t = torch.as_tensor(probes, device=self.device, dtype=torch.long)
                batch[row_ar, half + 1 + pos_t] = AA_MASK_ID
                net_out = adapter._forward_paired(batch, single_modality=single_mod)
                aa_logits = adapter._extract_aa_logits(net_out, half)
                site_logits = aa_logits[row_ar, 1 + pos_t, :].index_select(-1, aa20_t).to(dtype=torch.float32)
                lp = F.log_softmax(site_logits, dim=-1).detach().cpu().numpy()
                y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in probes], dtype=np.int64)
                ce_bits = -lp[np.arange(len(probes)), y_np] / LN2
                loo_local_pairs.append(
                    (seq_i, (float(np.mean(ce_bits)), np.asarray(lp, dtype=np.float32), y_np, int(len(probes))))
                )

        loo_gathered = gather_indexed_objects(loo_local_pairs, is_distributed=eff_ctx.is_distributed)
        loo_res: dict[str, Any] | None = None
        if eff_ctx.is_rank0:
            loo_bits: list[float] = []
            loo_z_seq: list[np.ndarray] = []
            loo_y_seq: list[np.ndarray] = []
            loo_cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 9)
            for seq_i, (bit_i, lp_i, y_i, n_p_i) in loo_gathered:
                L = seq_lens[seq_i]
                loo_bits.append(bit_i)
                loo_z_seq.append(lp_i)
                loo_y_seq.append(y_i)
                w_loo = np.full(len(y_i), float(L) / float(n_p_i), dtype=np.float64)
                loo_cal.add(lp_i, y_i, weights=w_loo)
            zl, yl, wl = loo_cal.finalize()
            loo_res = _summarize_seq_bits(
                loo_bits,
                seq_lens,
                logits_20=zl,
                targets_20=yl,
                weights=wl,
                records=records,
                per_seq_z20=loo_z_seq,
                per_seq_y20=loo_y_seq,
                transferred_temperature=aa20_temps.get("loo"),
                readout_protocol="loo_aa20",
                seed_tag=f"{self.model_id}:{seed_prefix}:loo",
            )
            loo_res["n_probes_per_seq"] = int(n_loo_probes)
        loo_res = broadcast_object_from_rank0(loo_res, is_distributed=eff_ctx.is_distributed)

        return {
            "mlm_15": _run_mask_mode("mlm_15", int(n_mlm15_draws)),
            "loo": loo_res,
            "mdm_16": _run_mask_mode("mdm_16", int(n_mdm_strata)),
        }

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        del batch_size
        ctx = resolve_eval_dist_context(rank, world_size)
        seqs = [r.sequence for r in records]
        return self._eval_dplm2_records(
            records,
            self.adapter_seq,
            seqs,
            [None] * len(seqs),
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            calibration_context=calibration_context,
            seed_prefix="seq_split",
            ctx=ctx,
        )

    def evaluate_3d_panel(
        self,
        records: Sequence[Paired3DRecord],
        coords_by_key: Mapping[str, np.ndarray],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        seq_reference_bits: float | None = None,
        include_shuffled_control: bool = True,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, Any]:
        del batch_size, seq_reference_bits
        ctx = resolve_eval_dist_context(rank, world_size)
        if self.adapter_struct is None:
            raise RuntimeError(f"{self.model_id}: struct_conditioned adapter not loaded")

        already_shuffled = bool(records) and all(
            str(r.source_kind).endswith("_shuffled_control") for r in records
        )
        run_shuf = bool(include_shuffled_control and not already_shuffled and len(records) > 0)
        shuf_records, shuf_coords = (
            build_shuffled_3d_panel(records, coords_by_key, seed=eval_seed + 777)
            if run_shuf
            else ([], {})
        )

        def _paired(sub_recs: Sequence[Paired3DRecord], cond_m: Mapping[str, Any], base_m: Mapping[str, Any], label: str) -> dict[str, Any]:
            out_m: dict[str, Any] = {}
            for k in ("mlm_15", "loo", "mdm_16"):
                cn = cond_m[k]
                bn = base_m[k]
                if "_seq_raw_total_bits" in cn and "_seq_raw_total_bits" in bn:
                    out_m[k] = compute_paired_b_ext_with_bootstrap(
                        sub_recs,
                        cn["_seq_raw_total_bits"],
                        bn["_seq_raw_total_bits"],
                        cn["_seq_weights"],
                        conditioned_cal_seq_bits=cn.get("_seq_cal_total_bits"),
                        baseline_cal_seq_bits=bn.get("_seq_cal_total_bits"),
                        seed_tag=f"{self.model_id}:{label}:{k}",
                    )
                else:
                    out_m[k] = compute_multitrack_b_ext(cn["bits_per_res"], h_unconditioned=bn["bits_per_res"])
            return out_m

        def _subset(sub: Sequence[Paired3DRecord], shuf_sub: Sequence[Paired3DRecord] | None, scope_tag: str) -> dict[str, Any]:
            seqs = [r.sequence for r in sub]
            coords = [coords_by_key[r.coords_key] for r in sub]
            uncond = self._eval_dplm2_records(
                sub,
                self.adapter_seq,
                seqs,
                [None] * len(seqs),
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                seed_prefix=f"{scope_tag}:seq_only",
                ctx=ctx,
            )
            cond = self._eval_dplm2_records(
                sub,
                self.adapter_struct,
                seqs,
                coords,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                seed_prefix=f"{scope_tag}:struct_3d",
                ctx=ctx,
            )
            shuf_res: dict[str, Any] | None = None
            if shuf_sub is not None and len(shuf_sub) == len(sub):
                s_coords = [shuf_coords[r.coords_key] for r in shuf_sub]
                shuf_res = self._eval_dplm2_records(
                    sub,
                    self.adapter_struct,
                    seqs,
                    s_coords,
                    n_mlm15_draws=n_mlm15_draws,
                    n_loo_probes=n_loo_probes,
                    n_mdm_strata=n_mdm_strata,
                    eval_seed=eval_seed,
                    seed_prefix=f"{scope_tag}:shuffled_3d",
                    ctx=ctx,
                )
            node: dict[str, Any] | None = None
            if ctx.is_rank0:
                b_vs_empty = _paired(sub, cond, uncond, f"{scope_tag}:vs_empty")
                node = {
                    "unconditioned_null_Z": uncond,
                    "conditioned_3d": cond,
                    "b_ext": b_vs_empty,
                    "b_ext_vs_empty": b_vs_empty,
                }
                if shuf_res is not None:
                    node["shuffled_3d"] = shuf_res
                    node["b_ext_vs_shuffled"] = _paired(sub, cond, shuf_res, f"{scope_tag}:vs_shuffled")
            return broadcast_object_from_rank0(node, is_distributed=ctx.is_distributed)

        by_group_idx: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(records):
            by_group_idx[r.domain_group].append(idx)
        return {
            "overall": _subset(records, shuf_records if run_shuf else None, "overall"),
            "by_domain_group": {
                g: _subset(
                    [records[i] for i in by_group_idx[g]],
                    [shuf_records[i] for i in by_group_idx[g]] if run_shuf else None,
                    g,
                )
                for g in sorted(by_group_idx.keys())
            },
        }


# --------------------------------------------------------------------------- #
# 4C-2. ProDiT Continuous-3D + Discrete-Sequence Diffusion Evaluator
# --------------------------------------------------------------------------- #

PRODIT_RESTYPES: tuple[str, ...] = (
    "A",
    "R",
    "N",
    "D",
    "C",
    "Q",
    "E",
    "G",
    "H",
    "I",
    "L",
    "K",
    "M",
    "F",
    "P",
    "S",
    "T",
    "W",
    "Y",
    "V",
)
PRODIT_AA_TO_IDX: dict[str, int] = {aa: i for i, aa in enumerate(PRODIT_RESTYPES)}
PRODIT_MASK_IDX: int = 20
PRODIT_AA20_INDICES: tuple[int, ...] = tuple(PRODIT_AA_TO_IDX[aa] for aa in AA20)


def _prodit_esm_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _prodit_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _prodit_rotary_emb(
    x: torch.Tensor,
    pos: torch.Tensor,
    n_freqs: int,
    max_period: float = 10000.0,
    min_period: float = 1.0,
) -> torch.Tensor:
    periods = torch.exp(
        torch.linspace(
            math.log(min_period),
            math.log(max_period),
            n_freqs,
            device=pos.device,
            dtype=torch.float32,
        )
    )
    freqs = torch.cat([2.0 * math.pi / periods, 2.0 * math.pi / periods], dim=-1)
    ang = pos[..., None].float() * freqs
    cos = torch.cos(ang).to(x.dtype)
    sin = torch.sin(ang).to(x.dtype)
    return (x * cos) + (_prodit_rotate_half(x) * sin)


def _prodit_sinusoidal_embedding(
    pos: torch.Tensor,
    n_freqs: int,
    max_period: float = 1.0,
    min_period: float = 0.01,
) -> torch.Tensor:
    periods = torch.exp(
        torch.linspace(
            math.log(min_period),
            math.log(max_period),
            n_freqs,
            device=pos.device,
            dtype=torch.float32,
        )
    )
    freqs = 2.0 * math.pi / periods
    ang = pos[..., None].float() * freqs
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)


class _ProDiTEsmLMHead(nn.Module):
    """Exact ESM-style MaskedLM readout head used by ProDiT ``SequenceTrack``."""

    def __init__(self, dim: int, out_dim: int = 21) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(dim)
        self.dense = nn.Linear(dim, dim)
        self.layer_norm2 = nn.LayerNorm(dim)
        self.decoder = nn.Linear(dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm1(x)
        x = _prodit_esm_gelu(self.dense(x))
        x = self.layer_norm2(x)
        return self.decoder(x) + self.bias


class _ProDiTMHA(nn.Module):
    """Exact 1D-RoPE Q/K/V attention with QK LayerNorm and optional motif pair bias."""

    def __init__(self, dim: int, heads: int, attn_mask_bins: int = 0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.attn_mask = (
            nn.Parameter(torch.zeros(int(attn_mask_bins), int(heads)))
            if int(attn_mask_bins) > 0
            else None
        )
        self.w_q = nn.Linear(dim, dim, bias=False)
        self.w_k = nn.Linear(dim, dim, bias=False)
        self.w_v = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.LayerNorm(dim)
        self.k_norm = nn.LayerNorm(dim)
        self.w_o = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
        idx: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_norm(self.w_q(x)).view(bsz, seq_len, self.heads, -1).transpose(1, 2)
        k = self.k_norm(self.w_k(x)).view(bsz, seq_len, self.heads, -1).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.heads, -1).transpose(1, 2)

        n_freqs = q.shape[-1] // 2
        q = _prodit_rotary_emb(q, idx[:, None], n_freqs, 10000.0, 1.0)
        k = _prodit_rotary_emb(k, idx[:, None], n_freqs, 10000.0, 1.0)
        v = _prodit_rotary_emb(v, idx[:, None], n_freqs, 10000.0, 1.0)

        attn = (q.float() @ k.float().mT) / math.sqrt(dim / self.heads)
        if self.attn_mask is not None:
            attn = attn + self.attn_mask[z].permute(0, 3, 1, 2).float()
        attn = torch.where(mask.view(bsz, 1, 1, -1), attn, -float("inf"))
        attn = torch.softmax(attn, dim=-1).to(v.dtype)
        out = attn @ v
        out = _prodit_rotary_emb(out, -idx[:, None], n_freqs, 10000.0, 1.0)
        out = out.transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.w_o(out)


class _ProDiTFeedForward(nn.Module):
    def __init__(self, dim: int, ff_dim: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.LayerNorm(dim), nn.Linear(dim, ff_dim), nn.GELU(), nn.Linear(ff_dim, dim)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _ProDiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_dim: int, attn_mask_bins: int = 0) -> None:
        super().__init__()
        self.mha = _ProDiTMHA(dim, heads, attn_mask_bins=attn_mask_bins)
        self.ff = _ProDiTFeedForward(dim, ff_dim)
        self.mha_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ff_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
        x_cond: torch.Tensor,
        idx: torch.Tensor,
    ) -> torch.Tensor:
        shift_mha, scale_mha, gate_mha, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(x_cond).chunk(6, dim=-1)
        )
        x = x + gate_mha * self.mha(
            self.mha_norm(x) * (1.0 + scale_mha) + shift_mha, z, mask, idx
        )
        x = x + gate_mlp * self.ff(self.ff_norm(x) * (1.0 + scale_mlp) + shift_mlp)
        return x


class _ProDiTGOEmbedding(nn.Module):
    def __init__(self, num_go_terms: int, dim: int) -> None:
        super().__init__()
        self.go_embedding = nn.Embedding(num_go_terms, dim, padding_idx=0)


class ProDiTModel(nn.Module):
    """Self-contained PyTorch module matching ``bjing2016/ProDiT`` (321M & 576M) EMA checkpoints."""

    def __init__(
        self,
        *,
        dim: int = 768,
        heads: int = 16,
        n_blocks: int = 30,
        ff_dim: int | None = None,
        ntoks: int = 21,
        attn_mask_bins: int = 0,
        has_motif: bool = True,
        has_float_motif: bool = False,
        has_ligand_cond: bool = False,
        has_nma: bool = False,
        num_go_terms: int = 0,
        num_cath_terms: int = 0,
        sigma_min: float = 0.05,
        sigma_max: float = 160.0,
        sigma_data: float = 15.0,
        sched_p: float = 7.0,
    ) -> None:
        super().__init__()
        eff_ff = int(ff_dim) if ff_dim is not None else 4 * int(dim)
        self.dim = int(dim)
        self.heads = int(heads)
        self.n_blocks = int(n_blocks)
        self.ntoks = int(ntoks)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.sigma_data = float(sigma_data)
        self.sched_p = float(sched_p)

        self.blocks = nn.ModuleList(
            [_ProDiTBlock(self.dim, self.heads, eff_ff, attn_mask_bins) for _ in range(self.n_blocks)]
        )
        self.seq_embed = nn.Embedding(self.ntoks, self.dim)
        self.seq_out = _ProDiTEsmLMHead(self.dim, self.ntoks)
        self.trans_in = nn.Linear(3, self.dim)
        self.trans_out = nn.Sequential(nn.LayerNorm(self.dim), nn.Linear(self.dim, 3))

        if has_motif:
            self.motif_in = nn.Linear(3, self.dim)
            self.motif_cond = nn.Parameter(torch.zeros(self.dim))
        if has_float_motif:
            self.float_motif_in = nn.Linear(3, self.dim)
            self.float_motif_cond = nn.Parameter(torch.zeros(self.dim))
        if has_ligand_cond:
            self.ligand_cond = nn.Parameter(torch.zeros(self.dim))
        if has_nma:
            self.nma_in = nn.Linear(3, self.dim)
        if num_go_terms > 0:
            self.func_embed = _ProDiTGOEmbedding(int(num_go_terms), self.dim)
        if num_cath_terms > 0:
            self.cath_embed = nn.Embedding(int(num_cath_terms), self.dim)
            self.cath_embed_cond = nn.Embedding(int(num_cath_terms), self.dim)

    @classmethod
    def from_state_dict(
        cls,
        sd: Mapping[str, torch.Tensor],
        *,
        heads_default: int = 16,
        sigma_min: float = 0.05,
        sigma_max: float = 160.0,
        sigma_data: float = 15.0,
        sched_p: float = 7.0,
    ) -> "ProDiTModel":
        dim = int(sd["seq_embed.weight"].shape[1])
        ntoks = int(sd["seq_embed.weight"].shape[0])
        ff_dim = int(sd["blocks.0.ff.layers.1.weight"].shape[0])
        n_blocks = max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")) + 1
        if "blocks.0.mha.attn_mask" in sd:
            attn_mask_bins, heads = [int(s) for s in sd["blocks.0.mha.attn_mask"].shape]
        else:
            attn_mask_bins, heads = 0, int(heads_default)
        num_go = (
            int(sd["func_embed.go_embedding.weight"].shape[0])
            if "func_embed.go_embedding.weight" in sd
            else 0
        )
        num_cath = int(sd["cath_embed.weight"].shape[0]) if "cath_embed.weight" in sd else 0
        model = cls(
            dim=dim,
            heads=heads,
            n_blocks=n_blocks,
            ff_dim=ff_dim,
            ntoks=ntoks,
            attn_mask_bins=attn_mask_bins,
            has_motif="motif_in.weight" in sd,
            has_float_motif="float_motif_in.weight" in sd,
            has_ligand_cond="ligand_cond" in sd,
            has_nma="nma_in.weight" in sd,
            num_go_terms=num_go,
            num_cath_terms=num_cath,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            sigma_data=sigma_data,
            sched_p=sched_p,
        )
        model.load_state_dict(dict(sd), strict=True)
        return model

    def forward_sequence_logits(
        self,
        aatype: torch.Tensor,
        pad_mask: torch.Tensor,
        coords_ca: torch.Tensor,
        struct_noise: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ``(B, L, ntoks)`` sequence logits under ProDiT's EDM + discrete sequence diffusion."""
        bsz, seq_len = aatype.shape
        dev = aatype.device
        dt = self.seq_embed.weight.dtype

        precond = coords_ca.float() / torch.sqrt(
            self.sigma_data**2 + struct_noise.float()[..., None] ** 2
        )
        x = self.trans_in(precond.to(dt)) + self.seq_embed(aatype)
        if hasattr(self, "func_embed"):
            x = x + self.func_embed.go_embedding(
                torch.zeros((bsz, seq_len), dtype=torch.long, device=dev)
            )
        t_emb = (struct_noise.float() ** (1.0 / self.sched_p)) / (
            self.sigma_max ** (1.0 / self.sched_p)
        )
        x_cond = _prodit_sinusoidal_embedding(t_emb, self.dim // 2, 1.0, 0.01).to(dt)
        z = torch.zeros((bsz, seq_len, seq_len), dtype=torch.long, device=dev)
        idx = torch.arange(seq_len, device=dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
        bmask = pad_mask.bool()
        for blk in self.blocks:
            x = blk(x, z, bmask, x_cond, idx)
        return self.seq_out(x).float()


def _sanitize_prodit_ca_coords(coords: np.ndarray, seq_len: int) -> np.ndarray:
    """Extract centered ``(L, 3)`` C-alpha coordinates in Angstroms from ``(L, 4, 3)`` or ``(L, 3)``."""
    arr = np.asarray(coords, dtype=np.float32)
    if arr.ndim == 3:
        ca = arr[:seq_len, 1, :]
    elif arr.ndim == 2 and arr.shape[-1] == 3:
        ca = arr[:seq_len, :]
    else:
        raise ValueError(f"Unsupported coordinate shape {arr.shape!r} for ProDiT C-alpha extraction")
    if ca.shape[0] < seq_len:
        pad = np.repeat(ca[-1:, :], seq_len - ca.shape[0], axis=0) if ca.shape[0] > 0 else np.zeros((seq_len, 3), dtype=np.float32)
        ca = np.concatenate([ca, pad], axis=0)
    ca = np.nan_to_num(ca, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    com = ca.mean(axis=0, keepdims=True)
    return (ca - com).astype(np.float32, copy=False)


class ProDiTOpenEvaluator(OpenModelAuditEvaluator):
    """Evaluates ProDiT (321M / 576M) on identical weights in BOTH unconditional $S$ and continuous-3D $S \\mid Z$ modes."""

    def __init__(
        self,
        model: ProDiTModel,
        *,
        model_id: str = "prodit-321m",
        max_residues: int = 1024,
        max_batch_tokens: int = 8192,
        device: str = "cpu",
        dtype: str = "float32",
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        pcounts = count_model_parameters(model)
        super().__init__(
            model_id=model_id,
            family_kind="mdm",
            primary_readout="mdm_16",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=device,
            dtype=dtype,
            supports_sequence_splits=True,
            supports_3d_panel=True,
            supports_3d_ablation=True,
            extra_metadata={
                "multitrack_backend": "prodit_edm_continuous_3d_plus_mdm",
                "readout_protocol": "mdm_aa20",
                "sigma_min_angstrom": float(model.sigma_min),
                "sigma_max_angstrom": float(model.sigma_max),
                "sigma_data_angstrom": float(model.sigma_data),
                "edm_sched_p": float(model.sched_p),
                **(dict(extra_metadata) if extra_metadata else {}),
            },
        )
        self.model = model
        self.max_residues = int(max_residues)
        self.max_batch_tokens = max(512, int(max_batch_tokens))
        self._aa20_in_prodit_t = torch.as_tensor(
            PRODIT_AA20_INDICES, dtype=torch.long, device=self.device
        )

    def _prior_struct_batch(
        self,
        seq_i: int,
        steps: Sequence[int],
        seq_len: int,
        *,
        eval_seed: int,
        mode_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate deterministic unconditioned prior structure noise ($B_{\\mathrm{ext}}(Z)=0$)."""
        rows: list[torch.Tensor] = []
        sigma_max = float(self.model.sigma_max)
        for st in steps:
            seed_val = (
                int(eval_seed) * 1_000_003
                + int(mode_offset) * 100_003
                + int(seq_i) * 1_009
                + int(st)
            ) & 0x7FFF_FFFF_FFFF_FFFF
            gen = torch.Generator(device="cpu").manual_seed(seed_val)
            rows.append(sigma_max * torch.randn((seq_len, 3), generator=gen, dtype=torch.float32))
        coords_b = torch.stack(rows, dim=0).to(self.device)
        noise_b = torch.full((len(steps), seq_len), sigma_max, dtype=torch.float32, device=self.device)
        return coords_b, noise_b

    def _conditioned_struct_batch(
        self,
        ca_centered: np.ndarray,
        batch_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand clean centered C-alpha coordinates at ``t_struct=1`` (``struct_noise=sigma_min``)."""
        seq_len = int(ca_centered.shape[0])
        ca_t = (
            torch.from_numpy(ca_centered)
            .to(device=self.device, dtype=torch.float32)
            .unsqueeze(0)
            .expand(batch_len, -1, -1)
        )
        noise_b = torch.full(
            (batch_len, seq_len),
            float(self.model.sigma_min),
            dtype=torch.float32,
            device=self.device,
        )
        return ca_t, noise_b

    @torch.no_grad()
    def _eval_prodit_records(
        self,
        records: Sequence[Any],
        seqs: Sequence[str],
        coords_list: Sequence[np.ndarray | None],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int,
        n_loo_probes: int,
        n_mdm_strata: int,
        eval_seed: int,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        seed_prefix: str = "prodit",
        ctx: EvalDistContext | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not seqs:
            return {
                "mlm_15": _summarize_seq_bits([], []),
                "loo": _summarize_seq_bits([], []),
                "mdm_16": _summarize_seq_bits([], []),
            }
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        dev = self._runtime_device()
        aa20_prodit_t = self._aa20_in_prodit_t.to(dev)
        trunc_seqs = [s[: self.max_residues] for s in seqs]
        seq_lens = [len(s) for s in trunc_seqs]
        local_seq_ids = list(range(eff_ctx.rank, len(trunc_seqs), eff_ctx.world_size))
        encoded_aa = {
            seq_i: torch.as_tensor([PRODIT_AA_TO_IDX[aa] for aa in trunc_seqs[seq_i]], dtype=torch.long, device=dev)
            for seq_i in local_seq_ids
        }
        prepared_ca: dict[int, np.ndarray | None] = {
            seq_i: (None if coords_list[seq_i] is None else _sanitize_prodit_ca_coords(coords_list[seq_i], len(trunc_seqs[seq_i])))
            for seq_i in local_seq_ids
        }
        aa20_temps = (calibration_context or {}).get("aa20_temperatures") or {}
        stratum_temps = (calibration_context or {}).get("mdm_stratum_temperatures")

        def _eff_step_chunk(seq_len: int) -> int:
            by_tok = max(1, self.max_batch_tokens // max(1, seq_len))
            return max(1, min(int(batch_size), by_tok))

        def _run_mask_mode(mode: str, n_steps: int, mode_offset: int) -> dict[str, Any]:
            local_pairs: list[tuple[int, tuple[list[float], list[np.ndarray], list[np.ndarray]]]] = []
            with _precision_ctx(str(dev), self.dtype):
                for seq_i in local_seq_ids:
                    seq = trunc_seqs[seq_i]
                    base_aa = encoded_aa[seq_i]
                    ca_np = prepared_ca[seq_i]
                    L = len(seq)
                    step_bs = _eff_step_chunk(L)
                    pad_one = torch.ones((1, L), dtype=torch.bool, device=dev)
                    s_bits: list[float] = []
                    s_z_parts: list[np.ndarray] = []
                    s_y_parts: list[np.ndarray] = []
                    for st_start in range(0, n_steps, step_bs):
                        st_stop = min(st_start + step_bs, n_steps)
                        steps_now = list(range(st_start, st_stop))
                        b_cnt = len(steps_now)
                        aa_b = base_aa.unsqueeze(0).repeat(b_cnt, 1)
                        pos_list: list[np.ndarray] = []
                        for off, step in enumerate(steps_now):
                            if mode == "mlm_15":
                                m = deterministic_fixed_rate_mask(
                                    seq_i, L, draw_idx=step, mask_rate=0.15, eval_seed=eval_seed + 100
                                )
                            else:
                                m, _mc, _u = deterministic_mdm_stratum_mask(
                                    seq_i, L, stratum=step, n_strata=n_steps, eval_seed=eval_seed
                                )
                            pos = np.flatnonzero(m)
                            pos_list.append(pos)
                            aa_b[off, torch.as_tensor(pos, dtype=torch.long, device=dev)] = PRODIT_MASK_IDX

                        if ca_np is None:
                            coords_b, noise_b = self._prior_struct_batch(
                                seq_i, steps_now, L, eval_seed=eval_seed, mode_offset=mode_offset
                            )
                            coords_b = coords_b.to(dev)
                            noise_b = noise_b.to(dev)
                        else:
                            coords_b, noise_b = self._conditioned_struct_batch(ca_np, b_cnt)
                            coords_b = coords_b.to(dev)
                            noise_b = noise_b.to(dev)

                        logits_b = self.model.forward_sequence_logits(
                            aa_b, pad_one.expand(b_cnt, -1), coords_b, noise_b
                        )
                        for off, (_step, pos) in enumerate(zip(steps_now, pos_list)):
                            pos_t = torch.as_tensor(pos, dtype=torch.long, device=dev)
                            z20 = aa20_restricted_logits(
                                logits_b[off].index_select(0, pos_t), aa20_prodit_t
                            )
                            y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in pos], dtype=np.int64)
                            y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                            ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                            s_bits.append(float(ce_bits.mean().item()))
                            s_z_parts.append(z20.detach().cpu().numpy())
                            s_y_parts.append(y_np)
                    local_pairs.append((seq_i, (s_bits, s_z_parts, s_y_parts)))

            gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)
            res: dict[str, Any] | None = None
            if eff_ctx.is_rank0:
                cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + mode_offset)
                stratum_weighted_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_res_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_mask_frac_sum = np.zeros(n_steps, dtype=np.float64)
                per_s_cap = max(2048, int(max_calibration_positions) // max(1, n_steps))
                stratum_cal_bufs = (
                    [_CalibrationBuffer(max_positions=per_s_cap, seed=eval_seed + 370 + s) for s in range(n_steps)]
                    if mode == "mdm_16"
                    else None
                )
                final_bits: list[float] = []
                all_z_parts: list[list[np.ndarray]] = []
                all_y_parts: list[list[np.ndarray]] = []
                for seq_i, (s_bits, z_list, y_list) in gathered:
                    L = seq_lens[seq_i]
                    final_bits.append(float(np.mean(s_bits)))
                    all_z_parts.append(z_list)
                    all_y_parts.append(y_list)
                    for step in range(n_steps):
                        h_val = float(s_bits[step])
                        z_np = z_list[step]
                        y_np = y_list[step]
                        if mode == "mdm_16" and stratum_cal_bufs is not None:
                            stratum_weighted_sum[step] += h_val * float(L)
                            stratum_res_sum[step] += float(L)
                            stratum_mask_frac_sum[step] += (float(len(y_np)) / float(L)) * float(L)
                            stratum_cal_bufs[step].add(
                                z_np,
                                y_np,
                                weights=np.full(len(y_np), float(L) / float(len(y_np)), dtype=np.float64),
                            )
                        w_site = np.full(len(y_np), float(L) / float(n_steps * len(y_np)), dtype=np.float64)
                        cal.add(z_np, y_np, weights=w_site)

                z, y, w = cal.finalize()
                res = _summarize_seq_bits(
                    final_bits,
                    seq_lens,
                    logits_20=z,
                    targets_20=y,
                    weights=w,
                    transferred_temperature=aa20_temps.get(mode),
                    readout_protocol=f"{mode}_aa20",
                )
                eff_t = float(res["optimal_temperature"])
                if math.isfinite(eff_t):
                    seq_cal_rates = np.asarray(
                        [
                            float(
                                np.mean(
                                    [
                                        float(per_position_aa20_bits_at_temperature(zk, yk, eff_t).mean())
                                        for zk, yk in zip(all_z_parts[i], all_y_parts[i])
                                    ]
                                )
                            )
                            for i in range(len(trunc_seqs))
                        ],
                        dtype=np.float64,
                    )
                    l_arr = np.asarray(seq_lens, dtype=np.float64)
                    b_arr = np.asarray(final_bits, dtype=np.float64)
                    boot = compute_split_cluster_bootstrap(
                        records,
                        b_arr * l_arr,
                        l_arr,
                        seq_cal_bits=seq_cal_rates * l_arr,
                        seed_tag=f"{self.model_id}:{seed_prefix}:{mode}",
                    )
                    res["n_clusters"] = int(boot["n_clusters"])
                    res["bootstrap"] = {
                        "bits_per_res": boot["bits_per_res"],
                        "calibrated_bits_per_res": boot["calibrated_bits_per_res"],
                        "delta_cal_bits": boot["delta_cal_bits"],
                    }
                    res["_replicates_raw"] = boot["_replicates_raw"]
                    res["_replicates_cal"] = boot["_replicates_cal"]
                    res["_seq_raw_total_bits"] = b_arr * l_arr
                    res["_seq_cal_total_bits"] = seq_cal_rates * l_arr
                    res["_seq_weights"] = l_arr

                if mode == "mdm_16" and stratum_cal_bufs is not None:
                    curve, extra_ood, fitted_t_s = _finalize_mdm_stratum_curve(
                        stratum_weighted_sum,
                        stratum_res_sum,
                        stratum_mask_frac_sum,
                        stratum_cal_buffers=stratum_cal_bufs,
                        transferred_stratum_temperatures=stratum_temps,
                    )
                    res["n_strata"] = int(n_steps)
                    res["stratum_curve"] = curve
                    res.update(extra_ood)
                    res["_stratum_temperatures"] = fitted_t_s
                else:
                    res["n_draws"] = int(n_steps)
            return broadcast_object_from_rank0(res, is_distributed=eff_ctx.is_distributed)

        # Batched single-site LOO (32 probes/seq by default)
        loo_local_pairs: list[tuple[int, tuple[float, np.ndarray, np.ndarray, int]]] = []
        with _precision_ctx(str(dev), self.dtype):
            for seq_i in local_seq_ids:
                seq = trunc_seqs[seq_i]
                base_aa = encoded_aa[seq_i]
                ca_np = prepared_ca[seq_i]
                L = len(seq)
                probes = deterministic_loo_positions(seq_i, L, n_probes=n_loo_probes, eval_seed=eval_seed + 200)
                step_bs = _eff_step_chunk(L)
                pad_one = torch.ones((1, L), dtype=torch.bool, device=dev)
                site_bits: list[float] = []
                z_chunks: list[np.ndarray] = []
                y_chunks: list[np.ndarray] = []
                for p_start in range(0, len(probes), step_bs):
                    chunk = probes[p_start : p_start + step_bs]
                    b_cnt = len(chunk)
                    aa_b = base_aa.unsqueeze(0).repeat(b_cnt, 1)
                    for r_i, p in enumerate(chunk):
                        aa_b[r_i, int(p)] = PRODIT_MASK_IDX
                    if ca_np is None:
                        coords_b, noise_b = self._prior_struct_batch(
                            seq_i,
                            list(range(p_start, p_start + b_cnt)),
                            L,
                            eval_seed=eval_seed,
                            mode_offset=31,
                        )
                        coords_b = coords_b.to(dev)
                        noise_b = noise_b.to(dev)
                    else:
                        coords_b, noise_b = self._conditioned_struct_batch(ca_np, b_cnt)
                        coords_b = coords_b.to(dev)
                        noise_b = noise_b.to(dev)
                    logits_b = self.model.forward_sequence_logits(
                        aa_b, pad_one.expand(b_cnt, -1), coords_b, noise_b
                    )
                    idx_rows = torch.arange(b_cnt, device=dev)
                    idx_cols = torch.as_tensor(chunk, dtype=torch.long, device=dev)
                    z20 = aa20_restricted_logits(logits_b[idx_rows, idx_cols, :], aa20_prodit_t)
                    y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in chunk], dtype=np.int64)
                    y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                    ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                    site_bits.extend(ce_bits.detach().cpu().tolist())
                    z_np = z20.detach().cpu().numpy()
                    z_chunks.append(z_np)
                    y_chunks.append(y_np)
                loo_local_pairs.append(
                    (
                        seq_i,
                        (
                            float(np.mean(site_bits)),
                            np.concatenate(z_chunks, axis=0),
                            np.concatenate(y_chunks, axis=0),
                            int(len(probes)),
                        ),
                    )
                )

        loo_gathered = gather_indexed_objects(loo_local_pairs, is_distributed=eff_ctx.is_distributed)
        loo_res: dict[str, Any] | None = None
        if eff_ctx.is_rank0:
            loo_bits: list[float] = []
            loo_z_seq: list[np.ndarray] = []
            loo_y_seq: list[np.ndarray] = []
            loo_cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 47)
            for seq_i, (bit_i, z_cat, y_cat, n_p_i) in loo_gathered:
                L = seq_lens[seq_i]
                loo_bits.append(bit_i)
                loo_z_seq.append(z_cat)
                loo_y_seq.append(y_cat)
                w_seq = np.full(len(y_cat), float(L) / float(n_p_i), dtype=np.float64)
                loo_cal.add(z_cat, y_cat, weights=w_seq)
            zl, yl, wl = loo_cal.finalize()
            loo_res = _summarize_seq_bits(
                loo_bits,
                seq_lens,
                logits_20=zl,
                targets_20=yl,
                weights=wl,
                records=records,
                per_seq_z20=loo_z_seq,
                per_seq_y20=loo_y_seq,
                transferred_temperature=aa20_temps.get("loo"),
                readout_protocol="loo_aa20",
                seed_tag=f"{self.model_id}:{seed_prefix}:loo",
            )
            loo_res["n_probes_per_seq"] = int(n_loo_probes)
        loo_res = broadcast_object_from_rank0(loo_res, is_distributed=eff_ctx.is_distributed)
        return {
            "mlm_15": _run_mask_mode("mlm_15", int(n_mlm15_draws), mode_offset=11),
            "loo": loo_res,
            "mdm_16": _run_mask_mode("mdm_16", int(n_mdm_strata), mode_offset=23),
        }

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        ctx = resolve_eval_dist_context(rank, world_size)
        seqs = [r.sequence for r in records]
        return self._eval_prodit_records(
            records,
            seqs,
            [None] * len(seqs),
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            calibration_context=calibration_context,
            seed_prefix="seq_split",
            ctx=ctx,
        )

    def evaluate_3d_panel(
        self,
        records: Sequence[Paired3DRecord],
        coords_by_key: Mapping[str, np.ndarray],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        seq_reference_bits: float | None = None,
        include_shuffled_control: bool = True,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, Any]:
        del seq_reference_bits
        ctx = resolve_eval_dist_context(rank, world_size)

        already_shuffled = bool(records) and all(
            str(r.source_kind).endswith("_shuffled_control") for r in records
        )
        run_shuf = bool(include_shuffled_control and not already_shuffled and len(records) > 0)
        shuf_records, shuf_coords = (
            build_shuffled_3d_panel(records, coords_by_key, seed=eval_seed + 777)
            if run_shuf
            else ([], {})
        )

        def _paired(
            sub_recs: Sequence[Paired3DRecord],
            cond_m: Mapping[str, Any],
            base_m: Mapping[str, Any],
            label: str,
        ) -> dict[str, Any]:
            out_m: dict[str, Any] = {}
            for k in ("mlm_15", "loo", "mdm_16"):
                cn = cond_m[k]
                bn = base_m[k]
                if "_seq_raw_total_bits" in cn and "_seq_raw_total_bits" in bn:
                    out_m[k] = compute_paired_b_ext_with_bootstrap(
                        sub_recs,
                        cn["_seq_raw_total_bits"],
                        bn["_seq_raw_total_bits"],
                        cn["_seq_weights"],
                        conditioned_cal_seq_bits=cn.get("_seq_cal_total_bits"),
                        baseline_cal_seq_bits=bn.get("_seq_cal_total_bits"),
                        seed_tag=f"{self.model_id}:{label}:{k}",
                    )
                else:
                    out_m[k] = compute_multitrack_b_ext(cn["bits_per_res"], h_unconditioned=bn["bits_per_res"])
            return out_m

        def _subset(
            sub: Sequence[Paired3DRecord],
            shuf_sub: Sequence[Paired3DRecord] | None,
            scope_tag: str,
        ) -> dict[str, Any]:
            seqs = [r.sequence for r in sub]
            coords = [coords_by_key[r.coords_key] for r in sub]
            uncond = self._eval_prodit_records(
                sub,
                seqs,
                [None] * len(seqs),
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                seed_prefix=f"{scope_tag}:seq_only",
                ctx=ctx,
            )
            cond = self._eval_prodit_records(
                sub,
                seqs,
                coords,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                seed_prefix=f"{scope_tag}:struct_3d",
                ctx=ctx,
            )
            shuf_res: dict[str, Any] | None = None
            if shuf_sub is not None and len(shuf_sub) == len(sub):
                s_coords = [shuf_coords[r.coords_key] for r in shuf_sub]
                shuf_res = self._eval_prodit_records(
                    sub,
                    seqs,
                    s_coords,
                    batch_size=batch_size,
                    n_mlm15_draws=n_mlm15_draws,
                    n_loo_probes=n_loo_probes,
                    n_mdm_strata=n_mdm_strata,
                    eval_seed=eval_seed,
                    seed_prefix=f"{scope_tag}:shuffled_3d",
                    ctx=ctx,
                )
            panel_out: dict[str, Any] | None = None
            if ctx.is_rank0:
                b_vs_empty = _paired(sub, cond, uncond, f"{scope_tag}:vs_empty")
                panel_out = {
                    "unconditioned_null_Z": uncond,
                    "conditioned_3d": cond,
                    "b_ext": b_vs_empty,
                    "b_ext_vs_empty": b_vs_empty,
                }
                if shuf_res is not None:
                    panel_out["shuffled_3d"] = shuf_res
                    panel_out["b_ext_vs_shuffled"] = _paired(sub, cond, shuf_res, f"{scope_tag}:vs_shuffled")
            return broadcast_object_from_rank0(panel_out, is_distributed=ctx.is_distributed)

        by_group_idx: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(records):
            by_group_idx[r.domain_group].append(idx)
        return {
            "overall": _subset(records, shuf_records if run_shuf else None, "overall"),
            "by_domain_group": {
                g: _subset(
                    [records[i] for i in by_group_idx[g]],
                    [shuf_records[i] for i in by_group_idx[g]] if run_shuf else None,
                    g,
                )
                for g in sorted(by_group_idx.keys())
            },
        }


# --------------------------------------------------------------------------- #
# 4D. ESM-3 Multi-Track (Batched LOO-32, OOD Stratum Curve & Full Track Ablation)
# --------------------------------------------------------------------------- #


class ESM3OpenEvaluator(OpenModelAuditEvaluator):
    """Evaluates ESM-3 sequence track across ``seq_only``, ``3d``, ``ss8``, ``sasa``, ``function``, ``all_tracks``, and ``shuffled_3d``."""

    def __init__(self, model: Any, *, model_id: str = "esm3-sm-open-v1", device: str = "cuda:0") -> None:
        pcounts = count_model_parameters(model)
        first_param = next(model.parameters(), None)
        realised_dt = str(first_param.dtype).removeprefix("torch.") if first_param is not None else "float32"
        super().__init__(
            model_id=model_id,
            family_kind="structure_conditioned",
            primary_readout="mlm_15",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=str(device),
            dtype=realised_dt,
            supports_sequence_splits=True,
            supports_3d_panel=True,
            supports_3d_ablation=True,
            extra_metadata={"multitrack_backend": "esm3_sdk", "readout_protocol": "mlm_aa20"},
        )
        self.model = model
        seq_tok = model.tokenizers.sequence
        self._mask_id = int(seq_tok.mask_token_id)
        self._aa20_ids_t = torch.as_tensor(
            _validate_aa20_ids(
                [seq_tok.convert_tokens_to_ids(aa) for aa in AA20],
                getattr(seq_tok, "unk_token_id", None),
                model_id,
            ),
            dtype=torch.long,
            device=self.device,
        )
        try:
            sig = inspect.signature(model.forward)
            self._accepts_all_tracks = "ss8_tokens" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except Exception:
            self._accepts_all_tracks = False

    def _esm3_autocast_ctx(self):
        """Match ESM3 weight dtype during forward/encode (prevents Float vs BFloat16 in plddt_projection)."""
        first_param = next(self.model.parameters(), None)
        if first_param is None:
            return nullcontext()
        pdt = first_param.dtype
        dev_type = torch.device(self.device).type
        if pdt in (torch.bfloat16, torch.float16) and dev_type in ("cuda", "cpu"):
            if dev_type == "cpu" and pdt == torch.float16:
                return nullcontext()
            return torch.autocast(device_type=dev_type, dtype=pdt)
        return _precision_ctx(self.device, self.dtype)

    def _forward_esm3_batch(
        self,
        sequence_tokens: torch.Tensor,
        *,
        structure_tokens: torch.Tensor | None = None,
        ss8_tokens: torch.Tensor | None = None,
        sasa_tokens: torch.Tensor | None = None,
        function_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Safe batched forward pass expanding all tracks to ``(B, L, ...)`` (fixes ESM3 B>1 broadcast bug)."""
        if sequence_tokens.ndim == 1:
            sequence_tokens = sequence_tokens.unsqueeze(0)
        bsz, seq_t_len = sequence_tokens.shape
        dev = sequence_tokens.device

        def _exp_2d(tok: torch.Tensor | None, fill_val: int) -> torch.Tensor:
            if tok is None:
                return torch.full((bsz, seq_t_len), fill_val, dtype=torch.long, device=dev)
            t2 = tok.unsqueeze(0) if tok.ndim == 1 else tok
            return t2.to(device=dev, dtype=torch.long).expand(bsz, -1)

        if not self._accepts_all_tracks:
            st_arg = (
                (structure_tokens.unsqueeze(0) if structure_tokens.ndim == 1 else structure_tokens)
                .to(device=dev, dtype=torch.long)
                .expand(bsz, -1)
                if structure_tokens is not None
                else None
            )
            out = self.model.forward(sequence_tokens=sequence_tokens, structure_tokens=st_arg)
            return out.sequence_logits.float()

        try:
            from esm.utils.constants import esm3 as C  # type: ignore

            st_tok = _exp_2d(structure_tokens, int(C.STRUCTURE_MASK_TOKEN))
            ss8_tok = _exp_2d(ss8_tokens, int(C.SS8_PAD_TOKEN))
            sasa_tok = _exp_2d(sasa_tokens, int(C.SASA_PAD_TOKEN))
            if function_tokens is None:
                fn_tok = torch.full((bsz, seq_t_len, 8), int(C.INTERPRO_PAD_TOKEN), dtype=torch.long, device=dev)
            else:
                ft = function_tokens.unsqueeze(0) if function_tokens.ndim == 2 else function_tokens
                fn_tok = ft.to(device=dev, dtype=torch.long).expand(bsz, -1, -1)
            res_tok = torch.full((bsz, seq_t_len, 16), int(C.RESIDUE_PAD_TOKEN), dtype=torch.long, device=dev)
            coords_nan = torch.full((bsz, seq_t_len, 3, 3), float("nan"), dtype=torch.float32, device=dev)
            per_res = torch.zeros((bsz, seq_t_len), dtype=torch.float32, device=dev)
            avg_plddt = torch.ones((bsz, seq_t_len), dtype=torch.float32, device=dev)
            chain_id = torch.zeros((bsz, seq_t_len), dtype=torch.long, device=dev)
            out = self.model.forward(
                sequence_tokens=sequence_tokens,
                structure_tokens=st_tok,
                ss8_tokens=ss8_tok,
                sasa_tokens=sasa_tok,
                function_tokens=fn_tok,
                residue_annotation_tokens=res_tok,
                average_plddt=avg_plddt,
                per_res_plddt=per_res,
                structure_coords=coords_nan,
                chain_id=chain_id,
            )
            return out.sequence_logits.float()
        except ImportError:
            kw: dict[str, Any] = {"sequence_tokens": sequence_tokens}
            if structure_tokens is not None:
                kw["structure_tokens"] = _exp_2d(structure_tokens, 0)
            if ss8_tokens is not None:
                kw["ss8_tokens"] = _exp_2d(ss8_tokens, 0)
            if sasa_tokens is not None:
                kw["sasa_tokens"] = _exp_2d(sasa_tokens, 0)
            if function_tokens is not None:
                ft = function_tokens.unsqueeze(0) if function_tokens.ndim == 2 else function_tokens
                kw["function_tokens"] = ft.to(device=dev, dtype=torch.long).expand(bsz, -1, -1)
            out = self.model.forward(**kw)
            return out.sequence_logits.float()

    @torch.no_grad()
    def _encode_esm3_item(
        self,
        seq: str,
        coords_ncaco: np.ndarray | None,
        *,
        include_3d: bool = False,
        include_ss8: bool = False,
        include_sasa: bool = False,
        include_function: bool = False,
        function_hint: str = "",
    ) -> dict[str, torch.Tensor | None]:
        try:
            from esm.sdk.api import ESMProtein, FunctionAnnotation  # type: ignore
            from esm.utils.structure.protein_chain import ProteinChain  # type: ignore
        except ImportError:
            ESMProtein = None  # type: ignore[assignment]
            FunctionAnnotation = None  # type: ignore[assignment]
            ProteinChain = None  # type: ignore[assignment]

        if ESMProtein is None:
            pt = self.model.encode((seq, coords_ncaco if include_3d else None))
            return {
                "sequence": pt.sequence,
                "structure": getattr(pt, "structure", None) if include_3d else None,
                "ss8": getattr(pt, "secondary_structure", None) if include_ss8 else None,
                "sasa": getattr(pt, "sasa", None) if include_sasa else None,
                "function": getattr(pt, "function", None) if include_function else None,
            }

        kwargs: dict[str, Any] = {"sequence": seq}
        if include_3d and coords_ncaco is not None:
            atom37 = np.full((len(seq), 37, 3), np.nan, dtype=np.float32)
            atom37[:, 0, :] = coords_ncaco[:, 0, :]
            atom37[:, 1, :] = coords_ncaco[:, 1, :]
            atom37[:, 2, :] = coords_ncaco[:, 2, :]
            atom37[:, 4, :] = coords_ncaco[:, 3, :]
            kwargs["coordinates"] = torch.from_numpy(atom37)

        if (include_ss8 or include_sasa) and coords_ncaco is not None and ProteinChain is not None:
            chain = ProteinChain.from_backbone_atom_coordinates(
                torch.from_numpy(np.asarray(coords_ncaco[:, :3, :], dtype=np.float32)).unsqueeze(0)
            )
            if include_ss8:
                try:
                    ss8_str = "".join(str(c) for c in chain.dssp())
                except Exception:
                    try:
                        import biotite.structure as bs  # type: ignore

                        sse = bs.annotate_sse(chain.atom_array_no_insertions)
                        ss_map = {"a": "H", "b": "E", "c": "C"}
                        ss8_str = "".join(ss_map.get(str(x), "C") for x in sse)
                    except Exception:
                        ss8_str = ""
                if len(ss8_str) == len(seq):
                    kwargs["secondary_structure"] = ss8_str
            if include_sasa:
                try:
                    sasa_arr = [float(x) if np.isfinite(x) else None for x in chain.sasa()]
                    if len(sasa_arr) == len(seq):
                        kwargs["sasa"] = sasa_arr
                except Exception:
                    pass

        if include_function and FunctionAnnotation is not None:
            ftok = getattr(getattr(self.model, "tokenizers", None), "function", None)
            kw_vocab = set(getattr(ftok, "keyword_to_index", {}).keys()) if ftok is not None else set()
            ipr_vocab = set(getattr(ftok, "interpro_to_index", {}).keys()) if ftok is not None else set()
            labels: list[str] = []
            for token_cand in (function_hint, "3d-structure", "protein"):
                if not token_cand:
                    continue
                if token_cand in ipr_vocab or token_cand in kw_vocab:
                    labels.append(token_cand)
                elif token_cand.lower() in kw_vocab:
                    labels.append(token_cand.lower())
            if labels:
                kwargs["function_annotations"] = [
                    FunctionAnnotation(label=lbl, start=1, end=len(seq)) for lbl in list(dict.fromkeys(labels))[:8]
                ]

        with self._esm3_autocast_ctx():
            pt = self.model.encode(ESMProtein(**kwargs))
        return {
            "sequence": pt.sequence,
            "structure": getattr(pt, "structure", None) if include_3d else None,
            "ss8": getattr(pt, "secondary_structure", None) if include_ss8 else None,
            "sasa": getattr(pt, "sasa", None) if include_sasa else None,
            "function": getattr(pt, "function", None) if include_function else None,
        }

    @torch.no_grad()
    def _eval_esm3_encoded(
        self,
        records: Sequence[Any],
        seqs: Sequence[str],
        encoded_items: Sequence[Mapping[str, torch.Tensor | None]] | Mapping[int, Mapping[str, torch.Tensor | None]],
        *,
        batch_size: int = 8,
        n_mlm15_draws: int,
        n_loo_probes: int,
        n_mdm_strata: int,
        eval_seed: int,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        seed_prefix: str = "esm3",
        ctx: EvalDistContext | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not seqs:
            return {
                "mlm_15": _summarize_seq_bits([], []),
                "loo": _summarize_seq_bits([], []),
                "mdm_16": _summarize_seq_bits([], []),
            }
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        dev = self._runtime_device()
        aa20_t = self._aa20_ids_t.to(dev)
        seq_lens = [len(s) for s in seqs]
        bs = max(1, int(batch_size))
        aa20_temps = (calibration_context or {}).get("aa20_temperatures") or {}
        stratum_temps = (calibration_context or {}).get("mdm_stratum_temperatures")
        local_seq_ids = list(range(eff_ctx.rank, len(seqs), eff_ctx.world_size))

        def _get_item(idx: int) -> Mapping[str, torch.Tensor | None]:
            return encoded_items[idx]  # type: ignore[index]

        def _run_mode(mode: str, n_steps: int) -> dict[str, Any]:
            local_pairs: list[tuple[int, tuple[list[float], list[np.ndarray], list[np.ndarray]]]] = []
            with self._esm3_autocast_ctx():
                for seq_i in local_seq_ids:
                    seq = seqs[seq_i]
                    item = _get_item(seq_i)
                    L = len(seq)
                    base_seq = item["sequence"].to(dev)  # type: ignore[union-attr]
                    st_t = item["structure"].to(dev) if item.get("structure") is not None else None  # type: ignore[union-attr]
                    ss8_t = item["ss8"].to(dev) if item.get("ss8") is not None else None  # type: ignore[union-attr]
                    sasa_t = item["sasa"].to(dev) if item.get("sasa") is not None else None  # type: ignore[union-attr]
                    fn_t = item["function"].to(dev) if item.get("function") is not None else None  # type: ignore[union-attr]
                    s_bits: list[float] = []
                    s_z_parts: list[np.ndarray] = []
                    s_y_parts: list[np.ndarray] = []

                    for step_start in range(0, n_steps, bs):
                        step_stop = min(step_start + bs, n_steps)
                        b_cnt = step_stop - step_start
                        masked_batch = base_seq.unsqueeze(0).repeat(b_cnt, 1)
                        pos_list: list[np.ndarray] = []
                        for off, step in enumerate(range(step_start, step_stop)):
                            if mode == "mlm_15":
                                m = deterministic_fixed_rate_mask(
                                    seq_i, L, draw_idx=step, mask_rate=0.15, eval_seed=eval_seed + 100
                                )
                            else:
                                m, _mc, _u = deterministic_mdm_stratum_mask(
                                    seq_i, L, stratum=step, n_strata=n_steps, eval_seed=eval_seed
                                )
                            pos = np.flatnonzero(m)
                            pos_list.append(pos)
                            masked_batch[off, 1 + torch.as_tensor(pos, dtype=torch.long, device=dev)] = (
                                self._mask_id
                            )
                        logits_b = self._forward_esm3_batch(
                            masked_batch,
                            structure_tokens=st_t,
                            ss8_tokens=ss8_t,
                            sasa_tokens=sasa_t,
                            function_tokens=fn_t,
                        )
                        for off, (_step, pos) in enumerate(zip(range(step_start, step_stop), pos_list)):
                            tok_idx = torch.as_tensor(1 + pos, dtype=torch.long, device=dev)
                            z20 = aa20_restricted_logits(logits_b[off].index_select(0, tok_idx), aa20_t)
                            y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in pos], dtype=np.int64)
                            y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                            ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                            s_bits.append(float(ce_bits.mean().item()))
                            s_z_parts.append(z20.detach().cpu().numpy())
                            s_y_parts.append(y_np)
                    local_pairs.append((seq_i, (s_bits, s_z_parts, s_y_parts)))

            gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)
            res: dict[str, Any] | None = None
            if eff_ctx.is_rank0:
                cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 17)
                stratum_weighted_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_res_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_mask_frac_sum = np.zeros(n_steps, dtype=np.float64)
                per_s_cap = max(2048, int(max_calibration_positions) // max(1, n_steps))
                stratum_cal_bufs = (
                    [_CalibrationBuffer(max_positions=per_s_cap, seed=eval_seed + 340 + s) for s in range(n_steps)]
                    if mode == "mdm_16"
                    else None
                )
                final_bits: list[float] = []
                all_z_parts: list[list[np.ndarray]] = []
                all_y_parts: list[list[np.ndarray]] = []
                for seq_i, (s_bits, z_list, y_list) in gathered:
                    L = seq_lens[seq_i]
                    final_bits.append(float(np.mean(s_bits)))
                    all_z_parts.append(z_list)
                    all_y_parts.append(y_list)
                    for step in range(n_steps):
                        h_val = float(s_bits[step])
                        z_np = z_list[step]
                        y_np = y_list[step]
                        if mode == "mdm_16" and stratum_cal_bufs is not None:
                            stratum_weighted_sum[step] += h_val * float(L)
                            stratum_res_sum[step] += float(L)
                            stratum_mask_frac_sum[step] += (float(len(y_np)) / float(L)) * float(L)
                            stratum_cal_bufs[step].add(
                                z_np, y_np, weights=np.full(len(y_np), float(L) / float(len(y_np)), dtype=np.float64)
                            )
                        w_site = np.full(len(y_np), float(L) / float(n_steps * len(y_np)), dtype=np.float64)
                        cal.add(z_np, y_np, weights=w_site)

                z, y, w = cal.finalize()
                res = _summarize_seq_bits(
                    final_bits,
                    seq_lens,
                    logits_20=z,
                    targets_20=y,
                    weights=w,
                    transferred_temperature=aa20_temps.get(mode),
                    readout_protocol=f"{mode}_aa20",
                )
                eff_t = float(res["optimal_temperature"])
                if math.isfinite(eff_t):
                    seq_cal_rates = np.asarray(
                        [
                            float(
                                np.mean(
                                    [
                                        float(per_position_aa20_bits_at_temperature(zk, yk, eff_t).mean())
                                        for zk, yk in zip(all_z_parts[i], all_y_parts[i])
                                    ]
                                )
                            )
                            for i in range(len(seqs))
                        ],
                        dtype=np.float64,
                    )
                    l_arr = np.asarray(seq_lens, dtype=np.float64)
                    b_arr = np.asarray(final_bits, dtype=np.float64)
                    boot = compute_split_cluster_bootstrap(
                        records,
                        b_arr * l_arr,
                        l_arr,
                        seq_cal_bits=seq_cal_rates * l_arr,
                        seed_tag=f"{self.model_id}:{seed_prefix}:{mode}",
                    )
                    res["n_clusters"] = int(boot["n_clusters"])
                    res["bootstrap"] = {
                        "bits_per_res": boot["bits_per_res"],
                        "calibrated_bits_per_res": boot["calibrated_bits_per_res"],
                        "delta_cal_bits": boot["delta_cal_bits"],
                    }
                    res["_replicates_raw"] = boot["_replicates_raw"]
                    res["_replicates_cal"] = boot["_replicates_cal"]
                    res["_seq_raw_total_bits"] = b_arr * l_arr
                    res["_seq_cal_total_bits"] = seq_cal_rates * l_arr
                    res["_seq_weights"] = l_arr

                if mode == "mdm_16" and stratum_cal_bufs is not None:
                    curve, extra_ood, fitted_t_s = _finalize_mdm_stratum_curve(
                        stratum_weighted_sum,
                        stratum_res_sum,
                        stratum_mask_frac_sum,
                        stratum_cal_buffers=stratum_cal_bufs,
                        transferred_stratum_temperatures=stratum_temps,
                    )
                    res["n_strata"] = int(n_steps)
                    res["stratum_curve"] = curve
                    res.update(extra_ood)
                    res["_stratum_temperatures"] = fitted_t_s
                else:
                    res["n_draws"] = int(n_steps)
            return broadcast_object_from_rank0(res, is_distributed=eff_ctx.is_distributed)

        # Batched single-site LOO (32 probes/seq by default)
        loo_local_pairs: list[tuple[int, tuple[float, np.ndarray, np.ndarray, int]]] = []
        with self._esm3_autocast_ctx():
            for seq_i in local_seq_ids:
                seq = seqs[seq_i]
                item = _get_item(seq_i)
                L = len(seq)
                base_seq = item["sequence"].to(dev)  # type: ignore[union-attr]
                st_t = item["structure"].to(dev) if item.get("structure") is not None else None  # type: ignore[union-attr]
                ss8_t = item["ss8"].to(dev) if item.get("ss8") is not None else None  # type: ignore[union-attr]
                sasa_t = item["sasa"].to(dev) if item.get("sasa") is not None else None  # type: ignore[union-attr]
                fn_t = item["function"].to(dev) if item.get("function") is not None else None  # type: ignore[union-attr]
                probes = deterministic_loo_positions(seq_i, L, n_probes=n_loo_probes, eval_seed=eval_seed + 200)
                site_bits: list[float] = []
                z_chunks: list[np.ndarray] = []
                y_chunks: list[np.ndarray] = []
                for start in range(0, len(probes), bs):
                    chunk = probes[start : start + bs]
                    b_inp = base_seq.unsqueeze(0).repeat(len(chunk), 1)
                    for r_i, p in enumerate(chunk):
                        b_inp[r_i, 1 + int(p)] = self._mask_id
                    logits_b = self._forward_esm3_batch(
                        b_inp,
                        structure_tokens=st_t,
                        ss8_tokens=ss8_t,
                        sasa_tokens=sasa_t,
                        function_tokens=fn_t,
                    )
                    idx_rows = torch.arange(len(chunk), device=dev)
                    idx_cols = torch.as_tensor(1 + chunk, dtype=torch.long, device=dev)
                    z20 = aa20_restricted_logits(logits_b[idx_rows, idx_cols, :], aa20_t)
                    y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in chunk], dtype=np.int64)
                    y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                    ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                    site_bits.extend(ce_bits.detach().cpu().tolist())
                    z_np = z20.detach().cpu().numpy()
                    z_chunks.append(z_np)
                    y_chunks.append(y_np)
                loo_local_pairs.append(
                    (
                        seq_i,
                        (
                            float(np.mean(site_bits)),
                            np.concatenate(z_chunks, axis=0),
                            np.concatenate(y_chunks, axis=0),
                            int(len(probes)),
                        ),
                    )
                )

        loo_gathered = gather_indexed_objects(loo_local_pairs, is_distributed=eff_ctx.is_distributed)
        loo_res: dict[str, Any] | None = None
        if eff_ctx.is_rank0:
            loo_bits: list[float] = []
            loo_z_seq: list[np.ndarray] = []
            loo_y_seq: list[np.ndarray] = []
            loo_cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 41)
            for seq_i, (bit_i, z_cat, y_cat, n_p_i) in loo_gathered:
                L = seq_lens[seq_i]
                loo_bits.append(bit_i)
                loo_z_seq.append(z_cat)
                loo_y_seq.append(y_cat)
                w_seq = np.full(len(y_cat), float(L) / float(n_p_i), dtype=np.float64)
                loo_cal.add(z_cat, y_cat, weights=w_seq)
            zl, yl, wl = loo_cal.finalize()
            loo_res = _summarize_seq_bits(
                loo_bits,
                seq_lens,
                logits_20=zl,
                targets_20=yl,
                weights=wl,
                records=records,
                per_seq_z20=loo_z_seq,
                per_seq_y20=loo_y_seq,
                transferred_temperature=aa20_temps.get("loo"),
                readout_protocol="loo_aa20",
                seed_tag=f"{self.model_id}:{seed_prefix}:loo",
            )
            loo_res["n_probes_per_seq"] = int(n_loo_probes)
        loo_res = broadcast_object_from_rank0(loo_res, is_distributed=eff_ctx.is_distributed)
        return {
            "mlm_15": _run_mode("mlm_15", int(n_mlm15_draws)),
            "loo": loo_res,
            "mdm_16": _run_mode("mdm_16", int(n_mdm_strata)),
        }

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        ctx = resolve_eval_dist_context(rank, world_size)
        seqs = [r.sequence for r in records]
        local_ids = list(range(ctx.rank, len(seqs), ctx.world_size))
        enc = {i: self._encode_esm3_item(seqs[i], None) for i in local_ids}
        return self._eval_esm3_encoded(
            records,
            seqs,
            enc,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            calibration_context=calibration_context,
            seed_prefix="seq_split",
            ctx=ctx,
        )

    def evaluate_3d_panel(
        self,
        records: Sequence[Paired3DRecord],
        coords_by_key: Mapping[str, np.ndarray],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        seq_reference_bits: float | None = None,
        include_shuffled_control: bool = True,
        include_full_track_ablation: bool = True,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, Any]:
        del seq_reference_bits
        ctx = resolve_eval_dist_context(rank, world_size)

        already_shuffled = bool(records) and all(
            str(r.source_kind).endswith("_shuffled_control") for r in records
        )
        run_shuf = bool(include_shuffled_control and not already_shuffled and len(records) > 0)
        shuf_records, shuf_coords = (
            build_shuffled_3d_panel(records, coords_by_key, seed=eval_seed + 777)
            if run_shuf
            else ([], {})
        )

        def _paired(sub_recs: Sequence[Paired3DRecord], cond_m: Mapping[str, Any], base_m: Mapping[str, Any], label: str) -> dict[str, Any]:
            out_m: dict[str, Any] = {}
            for k in ("mlm_15", "loo", "mdm_16"):
                cn = cond_m[k]
                bn = base_m[k]
                if "_seq_raw_total_bits" in cn and "_seq_raw_total_bits" in bn:
                    out_m[k] = compute_paired_b_ext_with_bootstrap(
                        sub_recs,
                        cn["_seq_raw_total_bits"],
                        bn["_seq_raw_total_bits"],
                        cn["_seq_weights"],
                        conditioned_cal_seq_bits=cn.get("_seq_cal_total_bits"),
                        baseline_cal_seq_bits=bn.get("_seq_cal_total_bits"),
                        seed_tag=f"{self.model_id}:{label}:{k}",
                    )
                else:
                    out_m[k] = compute_multitrack_b_ext(cn["bits_per_res"], h_unconditioned=bn["bits_per_res"])
            return out_m

        def _sub(sub: Sequence[Paired3DRecord], shuf_sub: Sequence[Paired3DRecord] | None, scope_tag: str) -> dict[str, Any]:
            seqs = [r.sequence for r in sub]
            coords = [coords_by_key[r.coords_key] for r in sub]
            local_ids = list(range(ctx.rank, len(seqs), ctx.world_size))
            enc_seq = {i: self._encode_esm3_item(seqs[i], None) for i in local_ids}
            enc_3d = {i: self._encode_esm3_item(seqs[i], coords[i], include_3d=True) for i in local_ids}

            uncond = self._eval_esm3_encoded(
                sub, seqs, enc_seq, batch_size=batch_size, n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes, n_mdm_strata=n_mdm_strata, eval_seed=eval_seed,
                seed_prefix=f"{scope_tag}:seq_only", ctx=ctx,
            )
            cond_3d = self._eval_esm3_encoded(
                sub, seqs, enc_3d, batch_size=batch_size, n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes, n_mdm_strata=n_mdm_strata, eval_seed=eval_seed,
                seed_prefix=f"{scope_tag}:3d", ctx=ctx,
            )
            shuf_3d_res: dict[str, Any] | None = None
            if shuf_sub is not None and len(shuf_sub) == len(sub):
                s_coords = [shuf_coords[r.coords_key] for r in shuf_sub]
                enc_shuf_3d = {i: self._encode_esm3_item(seqs[i], s_coords[i], include_3d=True) for i in local_ids}
                shuf_3d_res = self._eval_esm3_encoded(
                    sub, seqs, enc_shuf_3d, batch_size=batch_size, n_mlm15_draws=n_mlm15_draws,
                    n_loo_probes=n_loo_probes, n_mdm_strata=n_mdm_strata, eval_seed=eval_seed,
                    seed_prefix=f"{scope_tag}:shuffled_3d", ctx=ctx,
                )

            extra_tracks: dict[str, dict[str, Any]] = {}
            if include_full_track_ablation and not already_shuffled and self._accepts_all_tracks:
                for track_key, kw_flags in (
                    ("ss8", {"include_ss8": True}),
                    ("sasa", {"include_sasa": True}),
                    ("function", {"include_function": True}),
                    (
                        "all_tracks",
                        {"include_3d": True, "include_ss8": True, "include_sasa": True, "include_function": True},
                    ),
                ):
                    enc_tr = {
                        i: self._encode_esm3_item(
                            sub[i].sequence,
                            coords[i],
                            function_hint=sub[i].cath_id or sub[i].design_series or "3d-structure",
                            **kw_flags,
                        )
                        for i in local_ids
                    }
                    extra_tracks[track_key] = self._eval_esm3_encoded(
                        sub, seqs, enc_tr, batch_size=batch_size, n_mlm15_draws=n_mlm15_draws,
                        n_loo_probes=n_loo_probes, n_mdm_strata=n_mdm_strata, eval_seed=eval_seed,
                        seed_prefix=f"{scope_tag}:{track_key}", ctx=ctx,
                    )

            node: dict[str, Any] | None = None
            if ctx.is_rank0:
                b_3d_empty = _paired(sub, cond_3d, uncond, f"{scope_tag}:3d_vs_empty")
                node = {
                    "unconditioned_null_Z": uncond,
                    "conditioned_3d": cond_3d,
                    "b_ext": b_3d_empty,
                    "b_ext_vs_empty": b_3d_empty,
                }
                if shuf_3d_res is not None:
                    node["shuffled_3d"] = shuf_3d_res
                    node["b_ext_vs_shuffled"] = _paired(sub, cond_3d, shuf_3d_res, f"{scope_tag}:3d_vs_shuffled")
                if extra_tracks:
                    ablation: dict[str, Any] = {
                        "seq_only": uncond,
                        "3d": cond_3d,
                        "b_ext_3d_vs_seq_only": b_3d_empty,
                    }
                    if "shuffled_3d" in node:
                        ablation["shuffled_3d"] = node["shuffled_3d"]
                        ablation["b_ext_3d_vs_shuffled_3d"] = node["b_ext_vs_shuffled"]
                    for track_key, tr_res in extra_tracks.items():
                        ablation[track_key] = tr_res
                        ablation[f"b_ext_{track_key}_vs_seq_only"] = _paired(
                            sub, tr_res, uncond, f"{scope_tag}:{track_key}_vs_seq_only"
                        )
                    node["modality_ablation"] = ablation
            return broadcast_object_from_rank0(node, is_distributed=ctx.is_distributed)

        by_group_idx: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(records):
            by_group_idx[r.domain_group].append(idx)
        return {
            "overall": _sub(records, shuf_records if run_shuf else None, "overall"),
            "by_domain_group": {
                g: _sub(
                    [records[i] for i in by_group_idx[g]],
                    [shuf_records[i] for i in by_group_idx[g]] if run_shuf else None,
                    g,
                )
                for g in sorted(by_group_idx.keys())
            },
        }


# --------------------------------------------------------------------------- #
# 4E-MSA. MSA-Transformer & Causal-MSA Evaluators (M=1 Cohorts + Depth Sweep)
# --------------------------------------------------------------------------- #


class MSATransformerOpenEvaluator(OpenModelAuditEvaluator):
    """Evaluates ``msa-transformer-100m`` at $M=1$ (query-only) on sequence splits + $D \\in \\{0,1,4,16,64\\}$ on MSA panel."""

    def __init__(self, adapter: Any, *, model_id: str = "msa-transformer-100m", max_msa_depth: int = 65) -> None:
        pcounts = count_model_parameters(adapter.model)
        super().__init__(
            model_id=model_id,
            family_kind="msa_mlm",
            primary_readout="mlm_15",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=str(adapter.device),
            dtype=str(adapter.dtype),
            supports_sequence_splits=True,
            supports_3d_panel=False,
            supports_3d_ablation=False,
            supports_msa_panel=False,
            extra_metadata={
                "backend": getattr(adapter, "backend", "unknown"),
                "readout_protocol": "mlm_aa20_m1_query_only",
                "max_msa_depth": int(max_msa_depth),
            },
        )
        self.adapter = adapter
        self.max_msa_depth = max(1, int(max_msa_depth))
        aa_ids = [int(adapter.aa_to_id[aa]) for aa in AA20]
        self._aa20_ids_t = torch.as_tensor(aa_ids, dtype=torch.long, device=self.device)
        # Reuse MaskedLMOpenEvaluator over M=1 (B, 1, L+1) sequences for exact 16/32/16 parity!
        pad_id = int(getattr(adapter, "pad_id", 1))
        cls_id = int(getattr(adapter, "cls_id", 0))

        def _m1_fwd(input_ids_2d: torch.Tensor, attention_mask_2d: torch.Tensor) -> torch.Tensor:
            del attention_mask_2d
            # Expand 2D (B, T) -> 3D (B, 1, T) single-row MSA tensor and return row-0 logits (B, T, V).
            logits_4d = adapter._forward_msa_logits(input_ids_2d.unsqueeze(1))
            return logits_4d[:, 0, :, :].float()

        self._m1_eval = MaskedLMOpenEvaluator(
            model_id=model_id,
            model=adapter.model,
            aa20_ids=aa_ids,
            mask_id=int(adapter.mask_id),
            pad_id=pad_id,
            cls_id=cls_id,
            eos_id=None,
            family_kind="msa_mlm",
            primary_readout="mlm_15",
            max_residues=1022,
            device=str(adapter.device),
            dtype=str(adapter.dtype),
            forward_fn=_m1_fwd,
        )

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        return self._m1_eval.evaluate_sequence_split(
            records,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            calibration_context=calibration_context,
            rank=rank,
            world_size=world_size,
        )

# --------------------------------------------------------------------------- #
# 4E. Prot-T5 Encoder-Decoder Sentinel LOO Evaluator & Shuffled 3D Control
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
    span_vec = arr[-1, 1] - arr[0, 1]
    norm = float(np.linalg.norm(span_vec))
    step_vec = (
        (span_vec / norm) * (norm + 3.8)
        if norm > 1e-3
        else np.array([3.8 * arr.shape[0], 0.0, 0.0], dtype=np.float32)
    )
    n_tiles = int(math.ceil(float(seq_len) / float(arr.shape[0])))
    tiles = [arr + float(t_idx) * step_vec[None, None, :] for t_idx in range(n_tiles)]
    return np.concatenate(tiles, axis=0)[:seq_len].astype(np.float32, copy=True)


def _strict_derangement_indices(n: int, rng: np.random.Generator) -> list[int]:
    if n <= 1:
        return list(range(n))
    for _ in range(64):
        perm = rng.permutation(n).tolist()
        if all(perm[i] != i for i in range(n)):
            return perm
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
    """Create deterministic strict-derangement mismatched/shuffled 3D contexts on ``paired_3d_panel``."""
    rng = np.random.default_rng(int(seed))
    n = len(records)
    fallback_derangement = _strict_derangement_indices(n, rng)
    shuf_records: list[Paired3DRecord] = []
    shuf_coords: dict[str, np.ndarray] = {}

    for idx, rec in enumerate(records):
        seq_len = len(rec.sequence)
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

        if n >= 2:
            cross_fold_donors = [
                j
                for j in range(n)
                if j != idx
                and len(records[j].sequence) >= seq_len
                and (not rec.cath_id or not records[j].cath_id or records[j].cath_id != rec.cath_id)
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
                non_self = [j for j in range(n) if j != idx]
                max_donor_len = max(len(records[j].sequence) for j in non_self)
                longest_donors = [j for j in non_self if len(records[j].sequence) == max_donor_len]
                d_idx = (
                    fallback_derangement[idx]
                    if fallback_derangement[idx] in longest_donors
                    else int(longest_donors[int(rng.integers(0, len(longest_donors)))])
                )
                donor_raw = np.asarray(coords_by_key[records[d_idx].coords_key], dtype=np.float32)
                c_shuf = _sanitize_backbone_coords_ncaco(donor_raw, seq_len)
            donor_id = records[d_idx].record_id
        else:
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


def _validate_aa20_ids(aa20_ids: Sequence[int | None], unk_id: int | None, label: str) -> list[int]:
    """Fail fast if any canonical AA20 residue lacks a distinct valid token ID."""
    resolved: list[int] = []
    for aa, tid in zip(AA20, aa20_ids):
        if tid is None or int(tid) < 0 or (unk_id is not None and int(tid) == int(unk_id)):
            raise ValueError(f"{label}: tokenizer lacks valid dedicated token ID for AA {aa!r} (got {tid!r}, unk={unk_id!r})")
        resolved.append(int(tid))
    if len(set(resolved)) != 20:
        raise ValueError(f"{label}: duplicate token IDs across AA20 residues: {resolved}")
    return resolved


class ProtT5OpenEvaluator(OpenModelAuditEvaluator):
    """Single-site sentinel ``<extra_id_0>`` LOO evaluator for ``T5ForConditionalGeneration`` (Prot-T5)."""

    def __init__(
        self,
        *,
        model_id: str,
        model: nn.Module,
        tokenizer: Any,
        aa20_ids: Sequence[int],
        sentinel_id: int,
        decoder_start_id: int,
        max_residues: int = 1022,
        device: str = "cpu",
        dtype: str = "float32",
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        pcounts = count_model_parameters(model)
        super().__init__(
            model_id=model_id,
            family_kind="mlm",
            primary_readout="loo",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=device,
            dtype=dtype,
            supports_sequence_splits=True,
            supports_3d_panel=False,
            supports_3d_ablation=False,
            extra_metadata={"architecture": "t5_seq2seq_sentinel_loo", **(dict(extra_metadata) if extra_metadata else {})},
        )
        self.model = model
        self.tokenizer = tokenizer
        self.aa20_ids = [int(x) for x in aa20_ids]
        self.aa20_ids_t = torch.as_tensor(self.aa20_ids, dtype=torch.long, device=self.device)
        self.aa_to_id = {aa: tid for aa, tid in zip(AA20, self.aa20_ids)}
        self.sentinel_id = int(sentinel_id)
        self.decoder_start_id = int(decoder_start_id)
        self.eos_id = getattr(tokenizer, "eos_token_id", None)
        self.max_residues = int(max_residues)

    @torch.no_grad()
    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        del n_mlm15_draws, n_mdm_strata
        if not records:
            return {"loo": _summarize_seq_bits([], [], readout_protocol="mlm_loo_aa20")}
        ctx = resolve_eval_dist_context(rank, world_size)
        dev = self._runtime_device()
        aa20_t = self.aa20_ids_t.to(dev)
        bs = max(1, int(batch_size))
        local_pairs: list[tuple[int, tuple[float, int, np.ndarray, np.ndarray, int]]] = []

        with _precision_ctx(str(dev), self.dtype):
            for orig_i in range(ctx.rank, len(records), ctx.world_size):
                rec = records[orig_i]
                seq = rec.sequence[: self.max_residues]
                L = len(seq)
                base_ids = [self.aa_to_id[aa] for aa in seq]
                if self.eos_id is not None:
                    base_ids.append(int(self.eos_id))
                row = torch.as_tensor(base_ids, dtype=torch.long, device=dev)
                probes = deterministic_loo_positions(orig_i, L, n_probes=n_loo_probes, eval_seed=eval_seed + 200)
                site_bits: list[float] = []
                seq_z_chunks: list[np.ndarray] = []
                seq_y_chunks: list[np.ndarray] = []
                for start in range(0, len(probes), bs):
                    chunk = probes[start : start + bs]
                    b_inp = row.unsqueeze(0).repeat(len(chunk), 1)
                    for r_i, p in enumerate(chunk):
                        b_inp[r_i, int(p)] = self.sentinel_id
                    b_attn = torch.ones_like(b_inp)
                    dec_inp = torch.tensor(
                        [[self.decoder_start_id, self.sentinel_id]] * len(chunk),
                        dtype=torch.long,
                        device=dev,
                    )
                    out = self.model(input_ids=b_inp, attention_mask=b_attn, decoder_input_ids=dec_inp)
                    step_logits = out.logits[:, 1, :].float()
                    z20 = aa20_restricted_logits(step_logits, aa20_t)
                    y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in chunk], dtype=np.int64)
                    y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                    ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                    site_bits.extend(ce_bits.detach().cpu().tolist())
                    z_np = z20.detach().cpu().numpy()
                    seq_z_chunks.append(z_np)
                    seq_y_chunks.append(y_np)
                local_pairs.append(
                    (
                        orig_i,
                        (
                            float(np.mean(site_bits)),
                            int(L),
                            np.concatenate(seq_z_chunks, axis=0),
                            np.concatenate(seq_y_chunks, axis=0),
                            int(len(probes)),
                        ),
                    )
                )

        gathered = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
        res_out: dict[str, dict[str, Any]] | None = None
        if ctx.is_rank0:
            seq_bits: list[float] = []
            seq_lens: list[int] = []
            per_seq_z: list[np.ndarray] = []
            per_seq_y: list[np.ndarray] = []
            cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 61)
            for _orig_i, (bit_i, L_i, z_cat, y_cat, n_p_i) in gathered:
                seq_bits.append(bit_i)
                seq_lens.append(L_i)
                per_seq_z.append(z_cat)
                per_seq_y.append(y_cat)
                w_seq = np.full(len(y_cat), float(L_i) / float(n_p_i), dtype=np.float64)
                cal_buf.add(z_cat, y_cat, weights=w_seq)
            z, y, w = cal_buf.finalize()
            trans_t = (
                (calibration_context.get("aa20_temperatures") or {}).get("loo")
                if calibration_context is not None
                else None
            )
            summary = _summarize_seq_bits(
                seq_bits,
                seq_lens,
                logits_20=z,
                targets_20=y,
                weights=w,
                records=records,
                per_seq_z20=per_seq_z,
                per_seq_y20=per_seq_y,
                transferred_temperature=trans_t,
                readout_protocol="mlm_loo_aa20",
                seed_tag=f"{self.model_id}:loo",
            )
            summary["n_probes_per_seq"] = int(n_loo_probes)
            res_out = {"loo": summary}

        return broadcast_object_from_rank0(res_out, is_distributed=ctx.is_distributed)


# --------------------------------------------------------------------------- #
# 5. Unified Model Loader Factory (Handles Short Names & Direct Cuihu Paths)
# --------------------------------------------------------------------------- #


def _resolve_local_dir(name_or_path: str, model_root: Path | str | None = None) -> Path:
    p = Path(name_or_path).expanduser()
    if p.is_dir():
        return p.resolve()
    roots: list[Path] = []
    if model_root is not None:
        roots.append(Path(model_root).expanduser())
    for var in ("GENERAL_PLM_MODEL_ROOT", "MODEL_ROOT", "MODEL_BASE_DIR"):
        v = os.environ.get(var, "").strip()
        if v:
            roots.append(Path(v).expanduser())
    roots.extend(DEFAULT_CAUSAL_MODEL_ROOTS)

    from src.infosd.open_model_audit.adapters.roster import resolve_open_audit_arm_id

    canon = resolve_open_audit_arm_id(name_or_path)
    candidates: list[str] = [name_or_path]
    if canon != name_or_path:
        candidates.append(canon)
    for key_cand in (name_or_path.lower(), canon.lower()):
        alias_hits = _CUIHU_MODEL_ALIASES.get(key_cand)
        if alias_hits:
            for hit in alias_hits:
                if hit not in candidates:
                    candidates.append(hit)

    for root in roots:
        for cand_name in candidates:
            cand = root / cand_name
            if cand.is_dir():
                return cand.resolve()
    raise FileNotFoundError(
        f"Could not locate local checkpoint directory for {name_or_path!r} "
        f"(checked aliases={candidates} across {len(roots)} roots)"
    )


def _read_config_json(ckpt_dir: Path) -> dict[str, Any]:
    cfg_p = ckpt_dir / "config.json"
    if cfg_p.is_file():
        try:
            return json.loads(cfg_p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _detect_family_from_dir(ckpt_dir: Path, model_spec: str) -> str:
    """Infer exact loader route from directory name, files, and ``config.json``."""
    from src.infosd.open_model_audit.adapters.roster import OPEN_AUDIT_BPE_CAUSAL_MODELS, resolve_open_audit_arm_id

    low = f"{model_spec} {ckpt_dir.name}".lower()
    cfg = _read_config_json(ckpt_dir)
    mtype = str(cfg.get("model_type", "")).lower()
    archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or ()))

    canon_spec = resolve_open_audit_arm_id(model_spec)
    canon_dir = resolve_open_audit_arm_id(ckpt_dir.name)
    if canon_spec in OPEN_AUDIT_BPE_CAUSAL_MODELS or canon_dir in OPEN_AUDIT_BPE_CAUSAL_MODELS:
        return "bpe_causal"

    if (ckpt_dir / "weight/vanilla_model_weights").is_dir() or "proteinmpnn" in low:
        return "proteinmpnn"
    if "venusrem" in model_spec.lower() or "venus-rem" in model_spec.lower() or "venus_rem" in model_spec.lower():
        return "venusrem"
    if "hyplm" in low or "hyplmengine" in archs or str(cfg.get("tokenizer", "")) == "ESM2Tokenizer":
        return "hyplm_flash"
    if (
        "profluent-e1" in low
        or "profluent_e1" in low
        or mtype == "e1"
        or "e1formaskedlm" in archs
        or any(tok in low for tok in ("e1-150m", "e1-300m", "e1-600m", "e1_150m", "e1_300m", "e1_600m"))
    ):
        return "profluent_e1"
    if "prosst" in low or mtype == "prosst" or "prosstformaskedlm" in archs:
        return "prosst"
    if (
        "aido-protein" in low
        or "aido.protein" in low
        or "gb.protein" in low
        or "gb-protein" in low
        or mtype == "fm4bio"
        or "fm4bio" in archs
    ):
        return "aido_protein"
    if "venusplm" in low or "transformerformaskedlm" in archs:
        return "venusplm_mlm"
    if "prodit" in low or (ckpt_dir / "321M.ckpt").is_file() or (ckpt_dir / "576M.ckpt").is_file():
        return "prodit"
    if "dplm2" in low or "dplm_2" in low or (int(cfg.get("vocab_size", 0)) >= 8000 and "esm" in mtype):
        return "dplm2"
    if "saprot" in low or (mtype == "esm" and int(cfg.get("vocab_size", 0)) in (441, 446)):
        return "saprot"
    if "esm3" in low:
        return "esm3"
    if "msa-transformer" in low or "msa_transformer" in low or "msa1b" in low or "esm_msa" in low:
        return "msa_transformer"
    if (
        "protgpt3-msa" in low
        or "protgpt3_msa" in low
        or "dayhoff-3b-msa" in low
        or "dayhoff_3b_msa" in low
        or "dayhoff-3b-gr-hm" in low
    ):
        return "causal_msa"
    if "esmc" in low or mtype == "esmc":
        return "esmc_hf"
    if "amplify" in low or mtype == "amplify":
        return "amplify_mlm"
    if "proteinglm" in low:
        if "clm" in low or "casuallm" in archs or "causallm" in archs or bool(cfg.get("is_causal")):
            return "proteinglm_clm"
        if "mlm" in low or "maskedlm" in archs:
            return "proteinglm_mlm"
    if "prime" in low or "proprime" in low or "proprime" in mtype:
        return "esm_mlm"
    if "dplm" in low:
        return "dplm_mdm"
    if "progen3" in low or mtype == "progen3":
        return "progen3_causal"
    if "protgpt3" in low:
        return "protgpt3_causal"
    if "dayhoff" in low or mtype == "jamba":
        return "dayhoff_causal"
    if "galactica" in low:
        return "galactica_causal"
    if "instructprotein" in low:
        return "instructprotein_causal"
    if "zymctrl" in low:
        return "zymctrl_causal"
    if any(
        tok in low
        for tok in (
            "protgpt2",
            "prollama",
            "bygpt5",
            "dialogpt",
            "llama-3",
            "llama-2",
            "llama_3",
            "llama_2",
            "qwen2",
            "qwen3",
            "gpt2-medium",
            "gpt2-large",
            "gpt2-xl",
        )
    ) or ckpt_dir.name.lower() in ("gpt2", "gpt2-small"):
        return "bpe_causal"
    if (
        "prot_t5" in low
        or "prot-t5" in low
        or ((mtype == "t5" or "t5for" in archs or "t5encoder" in archs) and "bygpt5" not in low)
    ):
        return "prot_t5"
    if (
        "progen2" in low
        or mtype == "progen"
        or "rita" in low
        or "causallm" in archs
        or mtype in ("opt", "gpt2", "llama", "mixtral", "mistral", "qwen2", "qwen3")
    ):
        return "causal_ar"
    if "esm" in low or mtype == "esm" or "maskedlm" in archs:
        return "esm_mlm"
    return "generic_mlm"


def _wrap_general_plm_adapter(
    ad: Any,
    *,
    model_id: str,
    family_override: str,
    dtype_name: str,
    device: str,
) -> OpenModelAuditEvaluator:
    spec = ad.spec
    if spec.family == "saprot" or family_override == "saprot":
        return SaProtOpenEvaluator(ad)
    if spec.is_causal:
        if spec.family == "progen3":
            def _pg3_fwd(inp: torch.Tensor) -> torch.Tensor:
                pos_ids = torch.arange(inp.shape[1], dtype=torch.long, device=inp.device).unsqueeze(0)
                seq_ids = torch.zeros_like(inp)
                return ad.handle.model(input_ids=inp, position_ids=pos_ids, sequence_ids=seq_ids, use_cache=False).logits

            sample_prefix = ad.handle.batch(["A"], reverse=False)["input_ids"][0].tolist()[:2]
            return CausalAROpenEvaluator(
                model_id=model_id,
                model=ad.model,
                aa20_ids=[ad.aa_to_id[aa] for aa in AA20],
                bos_prefix_ids=sample_prefix,
                max_positions=spec.max_residues,
                device=device,
                dtype=ad.dtype,
                forward_fn=_pg3_fwd,
                extra_metadata={"checkpoint_dir": str(ad.checkpoint_dir)},
            )
        return CausalAROpenEvaluator(
            model_id=model_id,
            model=ad.model,
            aa20_ids=ad.aa20_ids,
            bos_prefix_ids=ad.bos_prefix_ids,
            eos_suffix_ids=ad.eos_suffix_ids,
            max_positions=spec.max_residues,
            device=device,
            dtype=ad.dtype,
            forward_fn=ad._forward_ids,
            extra_metadata={"checkpoint_dir": str(ad.checkpoint_dir)},
        )

    pad_id = getattr(ad.tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = 1
    probe_ids, probe_off = ad._encode_sequence("ACDE")
    eff_cls = probe_ids[0] if probe_off == 1 else None
    eff_eos = probe_ids[-1] if len(probe_ids) > probe_off + 4 else None
    cls_cls = MDMOpenEvaluator if (spec.paradigm == "discrete_diffusion" or family_override == "mdm") else MaskedLMOpenEvaluator
    return cls_cls(
        model_id=model_id,
        model=ad.model,
        aa20_ids=ad.aa20_ids,
        mask_id=ad.mask_id,
        pad_id=int(pad_id),
        cls_id=eff_cls,
        eos_id=eff_eos,
        max_residues=spec.max_residues,
        device=device,
        dtype=dtype_name,
        additive_attention_mask=ad.additive_attention_mask,
        forward_fn=ad._forward_logits,
        extra_metadata={"checkpoint_dir": str(ad.checkpoint_dir), "paradigm": spec.paradigm},
    )


def _resolve_dplm2_struct_tokenizer(
    struct_tokenizer_path: Path | str | None,
    model_root: Path | str | None,
    ckpt_dir: Path | None,
    device: str,
) -> Any | None:
    """Auto-resolve ``dplm2-struct-tokenizer`` from explicit flag, sibling dir, or cluster roots."""
    from src.infosd.open_model_audit.adapters.dplm2_adapter import StructTokenizerEncoder

    candidates: list[Path] = []
    if struct_tokenizer_path is not None:
        sp = Path(struct_tokenizer_path).expanduser()
        candidates.extend([sp, sp / "dplm2-struct-tokenizer"])
    if ckpt_dir is not None:
        candidates.extend([ckpt_dir.parent / "dplm2-struct-tokenizer", ckpt_dir.parent])
    if model_root is not None:
        mr = Path(model_root).expanduser()
        candidates.extend([mr / "dplm2-struct-tokenizer", mr])
    try:
        resolved_st = _resolve_local_dir("dplm2-struct-tokenizer", model_root=model_root)
        candidates.append(resolved_st)
    except FileNotFoundError:
        pass

    for cand in candidates:
        if cand.is_file() and cand.name == "dplm2_struct_tokenizer.ckpt":
            return StructTokenizerEncoder.from_pretrained(cand.parent, device=device)
        if cand.is_dir() and (cand / "dplm2_struct_tokenizer.ckpt").is_file():
            return StructTokenizerEncoder.from_pretrained(cand, device=device)
        if cand.is_dir() and (cand / "dplm2-struct-tokenizer" / "dplm2_struct_tokenizer.ckpt").is_file():
            return StructTokenizerEncoder.from_pretrained(cand / "dplm2-struct-tokenizer", device=device)
    return None


def _is_large_30b_model(model_spec: str, ckpt_dir: Path) -> bool:
    low = f"{model_spec} {ckpt_dir.name}".lower()
    return any(tok in low for tok in ("30b", "32b"))


def _infer_safe_causal_max_positions(config: Any, default: int = 2048, cap: int = 4096) -> int:
    """Read context length without consulting ``config.max_length`` (which is 20 on T5/ByGPT5!)."""
    for attr in ("n_positions", "max_position_embeddings", "max_seq_len", "seq_length"):
        val = getattr(config, attr, None)
        if isinstance(val, int) and val >= 64:
            return min(int(val), int(cap))
    return int(default)


def _load_bpe_causal_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> SubwordBPECausalOpenEvaluator:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    low = f"{model_spec} {ckpt_dir.name}".lower()
    is_bygpt5 = "bygpt5" in low
    is_30b = _is_large_30b_model(model_spec, ckpt_dir)

    if is_bygpt5:
        # ByGPT5 requires float32 and trust_remote_code=True
        dtype_name, torch_dt = "float32", torch.float32
    elif is_30b and device != "cpu" and torch.cuda.is_available() and torch.cuda.device_count() >= 1:
        dtype_name, torch_dt = "bfloat16", torch.bfloat16
    else:
        dtype_name, torch_dt = _resolve_torch_dtype(dtype)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True, trust_remote_code=True)
    use_auto_map = bool(is_30b and device != "cpu" and torch.cuda.is_available() and torch.cuda.device_count() >= 1)
    load_kw: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": True,
        "torch_dtype": torch_dt,
    }
    if use_auto_map:
        load_kw["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), **load_kw).eval()
    if not use_auto_map:
        model = model.to(device)
    model.requires_grad_(False)

    if "protgpt2" in low:
        fmt_mode = "protgpt2_wrapped60"
        f_kind = "ar"
    elif "prollama" in low:
        fmt_mode = "prollama_seq_tag"
        f_kind = "joint_bpe_ar"
    else:
        fmt_mode = "bos_raw"
        f_kind = "text_bpe_control"

    max_pos = _infer_safe_causal_max_positions(getattr(model, "config", None), default=2048, cap=4096)
    return SubwordBPECausalOpenEvaluator(
        model_id=model_spec,
        model=model,
        tokenizer=tokenizer,
        formatting_mode=fmt_mode,
        family_kind=f_kind,
        max_positions=max_pos,
        device=device,
        dtype=dtype_name,
        extra_metadata={
            "checkpoint_dir": str(ckpt_dir),
            "model_class": type(model).__name__,
            "device_map_auto": use_auto_map,
        },
    )


def _load_proteinglm_clm_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> CausalAROpenEvaluator:
    """Load ``proteinglm-7b-clm`` via deepspeed-stripped ``src/infosd/models/proteinglm.py`` with prefix ``[29, 32, 34]``."""
    import inspect
    from transformers import AutoTokenizer
    from src.infosd.open_model_audit.adapters import proteinglm as pglm

    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    if dtype_name == "float32":
        loaded = pglm.load_pretrained(ckpt_dir, device=device, dtype="float32")
        model = loaded["model"]
        tokenizer = loaded["tokenizer"]
        derived_meta = loaded["derived"]
    else:
        config_cls, model_cls, pkg = pglm.load_derived_classes(ckpt_dir)
        config = config_cls.from_pretrained(str(ckpt_dir), local_files_only=True)
        pglm.require_serving_config(config)
        pglm.max_length_compatibility(config)
        model = model_cls.from_pretrained(
            str(ckpt_dir),
            config=config,
            torch_dtype=torch_dt,
            local_files_only=True,
            device_map={"": device},
        ).eval()
        model.requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True, local_files_only=True)
        derived_meta = pkg.record()

    res_map = pglm.residue_token_ids(tokenizer)
    aa20_ids = [int(res_map[aa]) for aa in AA20]
    enc_pref = tokenizer(pglm.NATIVE_PREFIX, add_special_tokens=False, return_tensors=None)["input_ids"]
    if isinstance(enc_pref, list) and enc_pref and isinstance(enc_pref[0], list):
        enc_pref = enc_pref[0]
    if [int(x) for x in enc_pref] != list(pglm.PREFIX_IDS):
        raise ValueError(
            f"{model_spec}: expected ProteinGLM-7B-CLM prefix {pglm.NATIVE_PREFIX!r} -> {list(pglm.PREFIX_IDS)}, got {enc_pref}"
        )

    accepts_use_cache = True
    try:
        sig = inspect.signature(model.forward)
        accepts_use_cache = "use_cache" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_use_cache = True

    def _pglm_fwd(inp: torch.Tensor) -> torch.Tensor:
        out = model(input_ids=inp, use_cache=False) if accepts_use_cache else model(input_ids=inp)
        return (out.logits if hasattr(out, "logits") else out[0]).float()

    return CausalAROpenEvaluator(
        model_id=model_spec,
        model=model,
        aa20_ids=aa20_ids,
        bos_prefix_ids=list(pglm.PREFIX_IDS),
        eos_suffix_ids=(),
        max_positions=int(pglm.CONTEXT_LENGTH),
        primary_readout="ar_aa20",
        device=device,
        dtype=dtype_name,
        forward_fn=_pglm_fwd,
        extra_metadata={
            "checkpoint_dir": str(ckpt_dir),
            "packing": "proteinglm_gmask_sop_eos",
            "bos_prefix_ids": list(pglm.PREFIX_IDS),
            "derived_package": derived_meta.get("package_name"),
        },
    )


def _load_instructprotein_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> CausalAROpenEvaluator:
    """Load ``instructprotein`` with dedicated tokens ``ƤA..ƤY`` (50267..50286) and unconditioned prefix ``</s><protein>`` (``[2, 50265]``)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(ckpt_dir), local_files_only=True, trust_remote_code=True, torch_dtype=torch_dt
    ).eval().to(device)
    model.requires_grad_(False)

    vocab = tokenizer.get_vocab()
    unk_id = getattr(tokenizer, "unk_token_id", None)
    raw_aa = [vocab.get(f"\u01a4{aa}", tokenizer.convert_tokens_to_ids(f"\u01a4{aa}")) for aa in AA20]
    aa20_ids = _validate_aa20_ids(raw_aa, unk_id, model_spec)
    bos_id = tokenizer.convert_tokens_to_ids("</s>")
    if bos_id is None:
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 2
    prot_id = vocab.get("<protein>", tokenizer.convert_tokens_to_ids("<protein>"))
    if prot_id is None or (unk_id is not None and int(prot_id) == int(unk_id)):
        raise ValueError(f"{model_spec}: InstructProtein tokenizer missing <protein> token")
    bos_prefix = [int(bos_id), int(prot_id)]
    max_pos = _infer_safe_causal_max_positions(getattr(model, "config", None), default=2048, cap=4096)
    return CausalAROpenEvaluator(
        model_id=model_spec,
        model=model,
        aa20_ids=aa20_ids,
        bos_prefix_ids=bos_prefix,
        eos_suffix_ids=(),
        max_positions=max_pos,
        primary_readout="ar_aa20",
        enable_full_vocab_diagnostic=True,
        device=device,
        dtype=dtype_name,
        extra_metadata={
            "checkpoint_dir": str(ckpt_dir),
            "packing": "instructprotein_unconditioned_bos_protein",
            "bos_prefix_ids": bos_prefix,
        },
    )


def _load_zymctrl_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> CausalAROpenEvaluator:
    """Load ``zymctrl`` with unconditioned baseline prefix ``<sep><start>``."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(ckpt_dir), local_files_only=True, trust_remote_code=True, torch_dtype=torch_dt
    ).eval().to(device)
    model.requires_grad_(False)
    vocab = tokenizer.get_vocab()
    unk_id = getattr(tokenizer, "unk_token_id", None)
    aa20_ids = _validate_aa20_ids([vocab.get(aa, tokenizer.convert_tokens_to_ids(aa)) for aa in AA20], unk_id, model_spec)
    sep_id = vocab.get("<sep>", tokenizer.convert_tokens_to_ids("<sep>"))
    start_id = vocab.get("<start>", tokenizer.convert_tokens_to_ids("<start>"))
    if sep_id is None or start_id is None:
        raise ValueError(f"{model_spec}: ZymCTRL tokenizer missing <sep> ({sep_id}) or <start> ({start_id})")
    bos_prefix = [int(sep_id), int(start_id)]
    max_pos = _infer_safe_causal_max_positions(getattr(model, "config", None), default=1024, cap=2048)
    return CausalAROpenEvaluator(
        model_id=model_spec,
        model=model,
        aa20_ids=aa20_ids,
        bos_prefix_ids=bos_prefix,
        eos_suffix_ids=(),
        max_positions=max_pos,
        primary_readout="ar_aa20",
        device=device,
        dtype=dtype_name,
        extra_metadata={
            "checkpoint_dir": str(ckpt_dir),
            "packing": "zymctrl_unconditioned_sep_start",
            "bos_prefix_ids": bos_prefix,
        },
    )


def _load_msa_open_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    detected_kind: str,
    device: str,
    dtype: str,
) -> OpenModelAuditEvaluator:
    from src.infosd.open_model_audit.adapters.general_adapters import _load_dayhoff_causal, _load_msa_transformer, _load_protgpt3_causal
    from src.infosd.open_model_audit.adapters.registry import get_spec

    if detected_kind == "msa_transformer":
        spec = get_spec("msa-transformer-100m")
        ad = _load_msa_transformer(spec, ckpt_dir, device=device, dtype=dtype)
        return MSATransformerOpenEvaluator(ad, model_id=model_spec)

    low = f"{model_spec} {ckpt_dir.name}".lower()
    if "dayhoff" in low:
        spec = get_spec("dayhoff-3b-msa")
        ad = _load_dayhoff_causal(spec, ckpt_dir, device=device, dtype=dtype)
        return CausalAROpenEvaluator(
            model_id=model_spec,
            model=ad.model,
            aa20_ids=[ad.aa_to_id[aa] for aa in AA20],
            bos_prefix_ids=ad.bos_prefix_ids,
            eos_suffix_ids=(),
            max_positions=4096,
            device=device,
            dtype=dtype,
            forward_fn=ad._forward_ids,
            extra_metadata={"checkpoint_dir": str(ckpt_dir), "msa_capable": True},
        )

    eff_dt = "bfloat16"
    spec = get_spec("protgpt3-msa")
    ad = _load_protgpt3_causal(spec, ckpt_dir, device=device, dtype=eff_dt)
    return CausalAROpenEvaluator(
        model_id=model_spec,
        model=ad.model,
        aa20_ids=[ad.aa_to_id[aa] for aa in AA20],
        bos_prefix_ids=ad.bos_prefix_ids,
        eos_suffix_ids=(),
        max_positions=1022,
        device=device,
        dtype=eff_dt,
        forward_fn=ad._forward_ids,
        extra_metadata={"checkpoint_dir": str(ckpt_dir), "msa_capable": True},
    )


def _resolve_progen2_or_hf_causal(
    model_spec: str,
    *,
    ckpt_dir: Path | None = None,
    device: str,
    dtype: str,
    model_root: Path | str | None = None,
    progen2_bidirectional: bool = False,
) -> CausalAROpenEvaluator:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved_dir = ckpt_dir if ckpt_dir is not None else _resolve_local_dir(model_spec, model_root=model_root)
    low = f"{model_spec} {resolved_dir.name}".lower()
    is_30b = _is_large_30b_model(model_spec, resolved_dir)
    use_auto_map = bool(is_30b and device != "cpu" and torch.cuda.is_available() and torch.cuda.device_count() >= 1)
    if "rita" in low:
        # RITA's custom attention computes softmax in float32 without casting back to v.dtype.
        dtype_name, torch_dt = "float32", torch.float32
    elif use_auto_map:
        dtype_name, torch_dt = "bfloat16", torch.bfloat16
    else:
        dtype_name, torch_dt = _resolve_torch_dtype(dtype)

    load_kw: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": True,
        "torch_dtype": torch_dt,
    }
    if use_auto_map:
        load_kw["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(str(resolved_dir), **load_kw).eval()
    if not use_auto_map:
        model = model.to(device)
    model.requires_grad_(False)

    # Support ProGen2 raw tokenizers.Tokenizer JSON without tokenizer_config.json (native N->C "1" prefix, no trailing "2")
    tok_json = resolved_dir / "tokenizer.json"
    is_progen2 = (
        resolved_dir.name.lower() in _PROGEN2_NAMES
        or "progen2" in model_spec.lower()
        or getattr(getattr(model, "config", None), "model_type", "") == "progen"
    )
    if is_progen2 and tok_json.is_file() and not (resolved_dir / "tokenizer_config.json").is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_json))
        aa20_ids = _validate_aa20_ids([tok.token_to_id(aa) for aa in AA20], None, model_spec)
        id_1 = int(tok.token_to_id("1"))
        id_2 = tok.token_to_id("2")
        return CausalAROpenEvaluator(
            model_id=model_spec,
            model=model,
            aa20_ids=aa20_ids,
            bos_prefix_ids=[id_1],
            eos_suffix_ids=(),
            reverse_bos_prefix_ids=[int(id_2)] if id_2 is not None else None,
            reverse_eos_suffix_ids=(),
            score_bidirectional=progen2_bidirectional,
            max_positions=_infer_safe_causal_max_positions(getattr(model, "config", None), default=1024, cap=2048),
            primary_readout="ar_aa20",
            device=device,
            dtype=dtype_name,
            extra_metadata={
                "checkpoint_dir": str(resolved_dir),
                "tokenizer_kind": "progen2_tokenizers_json",
                "packing": "progen2_n_to_c_1_prefix",
            },
        )

    tokenizer = AutoTokenizer.from_pretrained(str(resolved_dir), local_files_only=True, trust_remote_code=True)
    unk_id = getattr(tokenizer, "unk_token_id", None)

    # Detect Galactica protein mode ([START_AMINO] + SPL1T-TH1S-Pl3A5E verified AA20 IDs)
    start_amino_id = tokenizer.convert_tokens_to_ids("[START_AMINO]")
    end_amino_id = tokenizer.convert_tokens_to_ids("[END_AMINO]")
    has_amino_tags = (
        start_amino_id is not None
        and end_amino_id is not None
        and (unk_id is None or (int(start_amino_id) != int(unk_id) and int(end_amino_id) != int(unk_id)))
    )
    is_galactica = "galactica" in low or has_amino_tags
    is_rita = "rita" in low or getattr(getattr(model, "config", None), "model_type", "") == "rita"

    bos_prefix: list[int] = []
    eos_suffix: list[int] = []
    rev_bos: list[int] | None = None
    rev_eos: list[int] = []
    enable_fv_diag = False
    extra_meta: dict[str, Any] = {
        "checkpoint_dir": str(resolved_dir),
        "model_class": type(model).__name__,
        "device_map_auto": use_auto_map,
    }

    if is_galactica:
        if not has_amino_tags:
            raise ValueError(
                f"{model_spec}: Galactica checkpoint missing required [START_AMINO] / [END_AMINO] tokens "
                f"(got start={start_amino_id!r}, end={end_amino_id!r})"
            )
        escape_marker = "SPL1T-TH1S-Pl3A5E"
        probe_str = "[START_AMINO]" + "".join(f"{escape_marker}{aa}" for aa in AA20)
        probe_ids = [int(x) for x in tokenizer.encode(probe_str, add_special_tokens=False)]
        if len(probe_ids) == 1 + len(AA20) and probe_ids[0] == int(start_amino_id):
            aa20_ids = _validate_aa20_ids(probe_ids[1:], unk_id, model_spec)
            extra_meta["galactica_escape_verified"] = True
        else:
            # Fallback only for synthetic unit-test tokenizers lacking the Split pretokenizer
            direct_ids = [tokenizer.convert_tokens_to_ids(aa) for aa in AA20]
            aa20_ids = _validate_aa20_ids(direct_ids, unk_id, model_spec)
            extra_meta["galactica_escape_verified"] = False
        bos_prefix = [int(start_amino_id)]
        eos_suffix = []
        enable_fv_diag = True
        extra_meta["packing"] = "galactica_start_amino"
    else:
        raw_aa_ids: list[int | None] = []
        for aa in AA20:
            tid = tokenizer.convert_tokens_to_ids(aa)
            if tid is None or (unk_id is not None and int(tid) == int(unk_id)):
                enc = tokenizer.encode(aa, add_special_tokens=False)
                tid = int(enc[-1]) if len(enc) == 1 else None
            raw_aa_ids.append(tid)
        aa20_ids = _validate_aa20_ids(raw_aa_ids, unk_id, model_spec)

        if is_progen2:
            t1 = tokenizer.convert_tokens_to_ids("1")
            t2 = tokenizer.convert_tokens_to_ids("2")
            if t1 is None or (unk_id is not None and int(t1) == int(unk_id)):
                raise ValueError(f"{model_spec}: ProGen2 tokenizer missing N->C '1' token")
            bos_prefix = [int(t1)]
            eos_suffix = []
            if t2 is not None and (unk_id is None or int(t2) != int(unk_id)):
                rev_bos = [int(t2)]
            rev_eos = []
            extra_meta["packing"] = "progen2_n_to_c_1_prefix"
        elif is_rita:
            # RITA-XL: <EOS> boundary token is id 2 (never use config eos_token_id=50256 out-of-range!)
            rita_eos = tokenizer.convert_tokens_to_ids("<EOS>")
            bos_id_rita = int(rita_eos) if (rita_eos is not None and int(rita_eos) == 2) else 2
            vocab_sz = getattr(getattr(model, "config", None), "vocab_size", None)
            if isinstance(vocab_sz, int) and bos_id_rita >= vocab_sz:
                raise ValueError(f"{model_spec}: RITA bos_id {bos_id_rita} >= vocab_size {vocab_sz}")
            bos_prefix = [bos_id_rita]
            eos_suffix = []
            extra_meta["packing"] = "rita_eos_2_prefix"
        elif tokenizer.bos_token_id is not None:
            bos_prefix = [int(tokenizer.bos_token_id)]
        elif tokenizer.eos_token_id is not None:
            vocab_sz = getattr(getattr(model, "config", None), "vocab_size", None)
            if not isinstance(vocab_sz, int) or int(tokenizer.eos_token_id) < vocab_sz:
                bos_prefix = [int(tokenizer.eos_token_id)]

    max_pos = _infer_safe_causal_max_positions(getattr(model, "config", None), default=1024, cap=4096)
    return CausalAROpenEvaluator(
        model_id=model_spec,
        model=model,
        aa20_ids=aa20_ids,
        bos_prefix_ids=bos_prefix,
        eos_suffix_ids=eos_suffix,
        reverse_bos_prefix_ids=rev_bos,
        reverse_eos_suffix_ids=rev_eos,
        score_bidirectional=progen2_bidirectional and is_progen2,
        max_positions=max_pos,
        primary_readout="ar_aa20",
        enable_full_vocab_diagnostic=enable_fv_diag,
        device=device,
        dtype=dtype_name,
        extra_metadata=extra_meta,
    )


def _load_prot_t5(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> ProtT5OpenEvaluator:
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    cfg = _read_config_json(ckpt_dir)
    archs = [str(a) for a in (cfg.get("architectures") or ())]
    if any("EncoderModel" in a for a in archs) and not any("ConditionalGeneration" in a for a in archs):
        raise RuntimeError(
            f"{model_spec}: checkpoint at {ckpt_dir} is encoder-only ({archs}) with no T5 LM head/decoder; "
            "ProtT5OpenEvaluator requires T5ForConditionalGeneration weights."
        )
    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True, legacy=False)
    model, info = T5ForConditionalGeneration.from_pretrained(
        str(ckpt_dir),
        local_files_only=True,
        output_loading_info=True,
        torch_dtype=torch_dt,
    )
    missing_dec = [k for k in info.get("missing_keys", ()) if "decoder" in k or "lm_head" in k]
    if missing_dec:
        raise RuntimeError(
            f"{model_spec}: Prot-T5 checkpoint at {ckpt_dir} is missing decoder/lm_head weights "
            f"(e.g. {missing_dec[:5]}); encoder-only checkpoints cannot be evaluated for AA20 cross-entropy."
        )
    model = model.eval().to(device)
    model.requires_grad_(False)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    raw_ids: list[int | None] = []
    for aa in AA20:
        tid = tokenizer.convert_tokens_to_ids(f"\u2581{aa}")
        if tid is None or (unk_id is not None and int(tid) == int(unk_id)):
            tid = tokenizer.convert_tokens_to_ids(aa)
        raw_ids.append(tid)
    aa20_ids = _validate_aa20_ids(raw_ids, unk_id, model_spec)
    sentinel_id = tokenizer.convert_tokens_to_ids("<extra_id_0>")
    if sentinel_id is None or (unk_id is not None and int(sentinel_id) == int(unk_id)):
        raise ValueError(f"{model_spec}: Prot-T5 tokenizer missing <extra_id_0> sentinel token")
    dec_start = getattr(model.config, "decoder_start_token_id", None)
    if dec_start is None:
        dec_start = getattr(tokenizer, "pad_token_id", 0) or 0
    return ProtT5OpenEvaluator(
        model_id=model_spec,
        model=model,
        tokenizer=tokenizer,
        aa20_ids=aa20_ids,
        sentinel_id=int(sentinel_id),
        decoder_start_id=int(dec_start),
        device=device,
        dtype=dtype_name,
        extra_metadata={"checkpoint_dir": str(ckpt_dir)},
    )


def _strip_state_dict_prefix(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Unwrap nested state_dict containers and strip common wrapper prefixes cleanly."""
    while isinstance(sd, Mapping):
        if "state_dict" in sd and isinstance(sd["state_dict"], Mapping):
            sd = sd["state_dict"]  # type: ignore[assignment]
        elif "model_state_dict" in sd and isinstance(sd["model_state_dict"], Mapping):
            sd = sd["model_state_dict"]  # type: ignore[assignment]
        elif "model" in sd and isinstance(sd["model"], Mapping):
            sd = sd["model"]  # type: ignore[assignment]
        else:
            break
    out: dict[str, torch.Tensor] = {}
    wrapper_prefixes = ("module.", "_orig_mod.", "base_model.", "model.")
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = str(k)
        changed = True
        while changed:
            changed = False
            for pref in wrapper_prefixes:
                if nk.startswith(pref):
                    nk = nk[len(pref) :]
                    changed = True
        out[nk] = v
    return out


def _normalize_esmc_sdk_keys(raw_sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize EvolutionaryScale SDK & TransformerEngine ESMC key variants to canonical SDK keys.

    Handles:
    - Outer prefixes (``esmc.``, ``esm.``, ``encoder.``) wrapping SDK keys while preserving HF
      ``EsmcForMaskedLM`` layouts intact.
    - ``ESMC-6B`` TransformerEngine fused layer suffixes (``attn.layernorm_qkv.layer_norm_{weight,bias}``,
      ``attn.layernorm_qkv.{weight,bias}``, ``ffn.layer_norm_{weight,bias}``, ``ffn.fc{1,2}_{weight,bias}``),
      dropping ``*_extra_state`` FP8 metadata buffers.
    - ``lm_head.{0,2,3}.{weight,bias}`` aliased to ``sequence_head.{0,2,3}.{weight,bias}``.
    """
    sd = _strip_state_dict_prefix(raw_sd)
    # Strip optional outer ``esmc.`` / ``esm.`` / ``encoder.`` wrapper when wrapping SDK keys
    # (preserve HF keys like ``esmc.embed_tokens.weight`` / ``esmc.layers.*`` intact!)
    is_hf_layout = any(
        k in sd or k.startswith("esmc.layers.") or k.startswith("layers.")
        for k in ("esmc.embed_tokens.weight", "embed_tokens.weight")
    )
    if is_hf_layout:
        return sd

    te_suffix_map = (
        (".attn.layernorm_qkv.layer_norm_weight", ".attn.layernorm_qkv.0.weight"),
        (".attn.layernorm_qkv.layer_norm_bias", ".attn.layernorm_qkv.0.bias"),
        (".attn.layernorm_qkv.weight", ".attn.layernorm_qkv.1.weight"),
        (".attn.layernorm_qkv.bias", ".attn.layernorm_qkv.1.bias"),
        (".ffn.layer_norm_weight", ".ffn.0.weight"),
        (".ffn.layer_norm_bias", ".ffn.0.bias"),
        (".ffn.fc1_weight", ".ffn.1.weight"),
        (".ffn.fc1_bias", ".ffn.1.bias"),
        (".ffn.fc2_weight", ".ffn.3.weight"),
        (".ffn.fc2_bias", ".ffn.3.bias"),
    )

    norm: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.endswith("_extra_state"):
            continue
        nk = k
        for pref in ("esmc.", "esm.", "encoder."):
            if nk.startswith(pref):
                rest = nk[len(pref) :]
                if rest.startswith(("embed.", "transformer.", "sequence_head.", "lm_head.", "blocks.", "norm.")):
                    nk = rest
                    break
        if nk.startswith("blocks."):
            nk = "transformer." + nk
        elif nk in ("norm.weight", "norm.bias"):
            nk = "transformer." + nk
        elif nk.startswith(("lm_head.0.", "lm_head.2.", "lm_head.3.")):
            nk = "sequence_head." + nk[len("lm_head.") :]
        for te_suf, sdk_suf in te_suffix_map:
            if nk.endswith(te_suf):
                nk = nk[: -len(te_suf)] + sdk_suf
                break
        norm[nk] = v
    return norm


def _is_hf_esmc_state_dict(sd: Mapping[str, torch.Tensor]) -> bool:
    return any(
        k in sd for k in ("esmc.embed_tokens.weight", "embed_tokens.weight")
    ) or any(k.startswith(("esmc.layers.", "layers.")) for k in sd)


def convert_esmc_sdk_state_dict_to_hf(sdk_sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert raw EvolutionaryScale SDK ESMC state_dict keys into HuggingFace ``EsmcForMaskedLM`` keys."""
    sd = _normalize_esmc_sdk_keys(sdk_sd)
    if _is_hf_esmc_state_dict(sd):
        # Ensure bare ``embed_tokens.*`` / ``layers.*`` / ``norm.*`` carry the ``esmc.`` prefix
        out_hf: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith(("embed_tokens.", "layers.", "norm.")):
                out_hf["esmc." + k] = v
            else:
                out_hf[k] = v
        return out_hf
    hf: dict[str, torch.Tensor] = {}
    if "embed.weight" in sd:
        hf["esmc.embed_tokens.weight"] = sd["embed.weight"]
    if "transformer.norm.weight" in sd:
        hf["esmc.norm.weight"] = sd["transformer.norm.weight"]
    if "transformer.norm.bias" in sd:
        hf["esmc.norm.bias"] = sd["transformer.norm.bias"]
    seq_head_map = {
        "sequence_head.0.weight": "lm_head.dense.weight",
        "sequence_head.0.bias": "lm_head.dense.bias",
        "sequence_head.2.weight": "lm_head.layer_norm.weight",
        "sequence_head.2.bias": "lm_head.layer_norm.bias",
        "sequence_head.3.weight": "lm_head.decoder.weight",
        "sequence_head.3.bias": "lm_head.decoder.bias",
    }
    for sk, hk in seq_head_map.items():
        if sk in sd:
            hf[hk] = sd[sk]

    block_indices = sorted(
        {
            int(k.split(".")[2])
            for k in sd
            if k.startswith("transformer.blocks.") and len(k.split(".")) > 3 and k.split(".")[2].isdigit()
        }
    )
    for i in block_indices:
        sp = f"transformer.blocks.{i}"
        hp = f"esmc.layers.{i}"
        for s_suf, h_suf in (
            ("attn.layernorm_qkv.0.weight", "input_layernorm.weight"),
            ("attn.layernorm_qkv.0.bias", "input_layernorm.bias"),
            ("attn.out_proj.weight", "self_attn.o_proj.weight"),
            ("attn.q_ln.weight", "self_attn.q_norm.weight"),
            ("attn.k_ln.weight", "self_attn.k_norm.weight"),
            ("ffn.0.weight", "post_attention_layernorm.weight"),
            ("ffn.0.bias", "post_attention_layernorm.bias"),
            ("ffn.3.weight", "mlp.down_proj.weight"),
        ):
            if f"{sp}.{s_suf}" in sd:
                hf[f"{hp}.{h_suf}"] = sd[f"{sp}.{s_suf}"]
        qkv_k = f"{sp}.attn.layernorm_qkv.1.weight"
        if qkv_k in sd:
            q, k_w, v = sd[qkv_k].chunk(3, dim=0)
            hf[f"{hp}.self_attn.q_proj.weight"] = q
            hf[f"{hp}.self_attn.k_proj.weight"] = k_w
            hf[f"{hp}.self_attn.v_proj.weight"] = v
        ffn1_k = f"{sp}.ffn.1.weight"
        if ffn1_k in sd:
            # EvolutionaryScale SwiGLU: x1, x2 = x.chunk(2, dim=-1); F.silu(x1) * x2 -> [gate, up]
            gate, up = sd[ffn1_k].chunk(2, dim=0)
            hf[f"{hp}.mlp.gate_proj.weight"] = gate
            hf[f"{hp}.mlp.up_proj.weight"] = up
    return hf


def convert_esmc_hf_state_dict_to_sdk(hf_sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert HuggingFace ``EsmcForMaskedLM`` state_dict keys into raw EvolutionaryScale SDK ESMC keys."""
    sd = _normalize_esmc_sdk_keys(hf_sd)
    if "embed.weight" in sd:
        return dict(sd)
    # Normalize bare HF keys to ``esmc.*`` first
    sd = {
        ("esmc." + k if k.startswith(("embed_tokens.", "layers.", "norm.")) else k): v
        for k, v in sd.items()
    }
    sdk: dict[str, torch.Tensor] = {}
    if "esmc.embed_tokens.weight" in sd:
        sdk["embed.weight"] = sd["esmc.embed_tokens.weight"]
    if "esmc.norm.weight" in sd:
        sdk["transformer.norm.weight"] = sd["esmc.norm.weight"]
    if "esmc.norm.bias" in sd:
        sdk["transformer.norm.bias"] = sd["esmc.norm.bias"]
    head_map = {
        "lm_head.dense.weight": "sequence_head.0.weight",
        "lm_head.dense.bias": "sequence_head.0.bias",
        "lm_head.layer_norm.weight": "sequence_head.2.weight",
        "lm_head.layer_norm.bias": "sequence_head.2.bias",
        "lm_head.decoder.weight": "sequence_head.3.weight",
        "lm_head.decoder.bias": "sequence_head.3.bias",
    }
    for hk, sk in head_map.items():
        if hk in sd:
            sdk[sk] = sd[hk]

    layer_indices = sorted(
        {
            int(k.split(".")[2])
            for k in sd
            if k.startswith("esmc.layers.") and len(k.split(".")) > 3 and k.split(".")[2].isdigit()
        }
    )
    for i in layer_indices:
        hp = f"esmc.layers.{i}"
        sp = f"transformer.blocks.{i}"
        for h_suf, s_suf in (
            ("input_layernorm.weight", "attn.layernorm_qkv.0.weight"),
            ("input_layernorm.bias", "attn.layernorm_qkv.0.bias"),
            ("self_attn.o_proj.weight", "attn.out_proj.weight"),
            ("self_attn.q_norm.weight", "attn.q_ln.weight"),
            ("self_attn.k_norm.weight", "attn.k_ln.weight"),
            ("post_attention_layernorm.weight", "ffn.0.weight"),
            ("post_attention_layernorm.bias", "ffn.0.bias"),
            ("mlp.down_proj.weight", "ffn.3.weight"),
        ):
            if f"{hp}.{h_suf}" in sd:
                sdk[f"{sp}.{s_suf}"] = sd[f"{hp}.{h_suf}"]
        q_k, k_k, v_k = (
            f"{hp}.self_attn.q_proj.weight",
            f"{hp}.self_attn.k_proj.weight",
            f"{hp}.self_attn.v_proj.weight",
        )
        if q_k in sd and k_k in sd and v_k in sd:
            sdk[f"{sp}.attn.layernorm_qkv.1.weight"] = torch.cat([sd[q_k], sd[k_k], sd[v_k]], dim=0)
        g_k, u_k = f"{hp}.mlp.gate_proj.weight", f"{hp}.mlp.up_proj.weight"
        if g_k in sd and u_k in sd:
            sdk[f"{sp}.ffn.1.weight"] = torch.cat([sd[g_k], sd[u_k]], dim=0)
    return sdk


def _load_raw_state_dict_from_dir(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    """Load tensors from safetensors or PyTorch .pth/.pt/.bin shards inside ``ckpt_dir``."""
    search_dirs = [ckpt_dir]
    if (ckpt_dir / "data/weights").is_dir():
        search_dirs.insert(0, ckpt_dir / "data/weights")
    for sdir in search_dirs:
        st_files = sorted(sdir.glob("*.safetensors"))
        if st_files:
            from safetensors.torch import load_file

            merged: dict[str, torch.Tensor] = {}
            for sf in st_files:
                merged.update(load_file(str(sf), device="cpu"))
            return _strip_state_dict_prefix(merged)
        pt_files = sorted(
            [p for p in sdir.iterdir() if p.is_file() and p.suffix in (".pth", ".pt", ".bin") and "optimizer" not in p.name.lower()]
        )
        if pt_files:
            merged_pt: dict[str, torch.Tensor] = {}
            for pf in pt_files:
                loaded = torch.load(str(pf), map_location="cpu")
                if isinstance(loaded, Mapping):
                    merged_pt.update(_strip_state_dict_prefix(loaded))
            if merged_pt:
                return merged_pt
    raise FileNotFoundError(f"No ESMC weight files (.safetensors/.pth/.pt/.bin) found under {ckpt_dir}")


def _infer_esmc_dims(
    sdk_sd: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any] | None = None,
) -> tuple[int, int, int, int]:
    """Infer ``(d_model, n_heads, n_layers, intermediate_size)`` from SDK/HF ESMC weights or config."""
    norm_sd = _normalize_esmc_sdk_keys(sdk_sd)
    if _is_hf_esmc_state_dict(norm_sd):
        norm_sd = convert_esmc_hf_state_dict_to_sdk(norm_sd)

    d_model: int | None = None
    for cand_k in (
        "embed.weight",
        "esmc.embed_tokens.weight",
        "embed_tokens.weight",
        "transformer.norm.weight",
        "esmc.norm.weight",
        "transformer.blocks.0.attn.out_proj.weight",
        "esmc.layers.0.self_attn.o_proj.weight",
    ):
        if cand_k in norm_sd:
            t = norm_sd[cand_k]
            d_model = int(t.shape[-1])
            break
    if d_model is None and cfg and cfg.get("hidden_size"):
        d_model = int(cfg["hidden_size"])
    if d_model is None:
        sample_keys = sorted(norm_sd.keys())[:15]
        raise KeyError(
            f"Cannot infer ESMC hidden_size/d_model from state_dict (first keys: {sample_keys})"
        )

    block_ids = [
        int(k.split(".")[2])
        for k in norm_sd
        if k.startswith(("transformer.blocks.", "esmc.layers."))
        and len(k.split(".")) > 3
        and k.split(".")[2].isdigit()
    ]
    if block_ids:
        n_layers = max(block_ids) + 1
    elif cfg and cfg.get("num_hidden_layers"):
        n_layers = int(cfg["num_hidden_layers"])
    else:
        sample_keys = sorted(norm_sd.keys())[:15]
        raise KeyError(f"Cannot infer ESMC num_layers from state_dict (first keys: {sample_keys})")

    known_heads = {960: 15, 1152: 18, 2560: 40}
    if cfg and cfg.get("num_attention_heads"):
        n_heads = int(cfg["num_attention_heads"])
    else:
        n_heads = known_heads.get(d_model, max(1, d_model // 64))

    ffn1_k = "transformer.blocks.0.ffn.1.weight"
    gate_k = "esmc.layers.0.mlp.gate_proj.weight"
    if ffn1_k in norm_sd:
        intermediate = int(norm_sd[ffn1_k].shape[0] // 2)
    elif gate_k in norm_sd:
        intermediate = int(norm_sd[gate_k].shape[0])
    elif cfg and cfg.get("intermediate_size"):
        intermediate = int(cfg["intermediate_size"])
    else:
        intermediate = int(round(d_model * 8 / 3))
    return d_model, n_heads, n_layers, intermediate


def _load_esmc_unified(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
    family_override: str = "auto",
) -> OpenModelAuditEvaluator:
    """Load ESMC cleanly from either HF ``esmc-*-hf`` OR raw EvolutionaryScale SDK ``ESMC-*`` checkpoints."""
    from src.infosd.open_model_audit.adapters.general_adapters import _load_esmc_hf
    from src.infosd.open_model_audit.adapters.registry import GeneralPLMSpec

    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    cfg = _read_config_json(ckpt_dir)
    is_hf_dir = cfg.get("model_type") == "esmc" and (
        any(ckpt_dir.glob("*.safetensors")) or any(ckpt_dir.glob("*.bin"))
    )

    # 1. Fast path: native HF EsmcForMaskedLM directory under transformers>=5
    hf_err: Exception | None = None
    if is_hf_dir:
        try:
            synth_spec = GeneralPLMSpec(
                arm=model_spec,
                family="esmc",
                paradigm="masked_lm",
                loader_kind="esmc_hf",
                candidate_dirs=(ckpt_dir.name,),
                hf_repo=ckpt_dir.name,
                max_residues=2048,
                trust_remote_code=True,
            )
            ad = _load_esmc_hf(synth_spec, ckpt_dir, device=device, dtype=dtype_name)
            return _wrap_general_plm_adapter(
                ad, model_id=model_spec, family_override=family_override, dtype_name=dtype_name, device=device
            )
        except Exception as exc:
            hf_err = exc

    # 2. Load raw state dict (accepts both SDK `ESMC-*` and HF `esmc-*-hf` with any wrapper prefix!)
    raw_sd = _load_raw_state_dict_from_dir(ckpt_dir)
    sdk_sd = convert_esmc_hf_state_dict_to_sdk(raw_sd)
    hf_sd = convert_esmc_sdk_state_dict_to_hf(raw_sd)
    d_model, n_heads, n_layers, intermediate = _infer_esmc_dims(sdk_sd, cfg=cfg)

    # 2a. Try native transformers>=5 EsmcForMaskedLM with converted HF state_dict
    try:
        from transformers import EsmcConfig, EsmcForMaskedLM  # type: ignore

        e_cfg = EsmcConfig(
            vocab_size=int(hf_sd["esmc.embed_tokens.weight"].shape[0]),
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            intermediate_size=intermediate,
            max_position_embeddings=2048,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
            mask_token_id=32,
            tie_word_embeddings=False,
        )
        model = EsmcForMaskedLM(e_cfg)
        missing, unexpected = model.load_state_dict(hf_sd, strict=False)
        if missing:
            raise RuntimeError(f"EsmcForMaskedLM missing keys after SDK->HF conversion: {missing[:6]}")
        model = model.to(device=device, dtype=torch_dt).eval()
        model.requires_grad_(False)
        # Canonical ESMC token IDs (identical to ESM-2 / EsmSequenceTokenizer)
        esmc_aa_order = "LAGVSERTIDPKQNFYMHWC"
        aa_map = {aa: idx + 4 for idx, aa in enumerate(esmc_aa_order)}
        aa20_ids = _validate_aa20_ids([aa_map[aa] for aa in AA20], 3, model_spec)
        cls_cls = MDMOpenEvaluator if family_override == "mdm" else MaskedLMOpenEvaluator
        return cls_cls(
            model_id=model_spec,
            model=model,
            aa20_ids=aa20_ids,
            mask_id=32,
            pad_id=1,
            cls_id=0,
            eos_id=2,
            max_residues=2048,
            device=device,
            dtype=dtype_name,
            extra_metadata={
                "checkpoint_dir": str(ckpt_dir),
                "esmc_backend": "hf_converted_from_sdk",
                "unexpected_keys": list(unexpected),
            },
        )
    except Exception as conv_hf_err:
        # 2b. Fallback: EvolutionaryScale `esm` SDK ESMC (accepts BOTH SDK and HF->SDK converted weights!)
        try:
            from esm.models.esmc import ESMC  # type: ignore
            from esm.tokenization import get_esmc_model_tokenizers  # type: ignore

            tok = get_esmc_model_tokenizers()
            sdk_model = ESMC(
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                tokenizer=tok,
                use_flash_attn=False,
            )
            missing, unexpected = sdk_model.load_state_dict(sdk_sd, strict=False)
            if missing:
                raise RuntimeError(f"SDK ESMC missing keys: {missing[:6]}")
            sdk_model = sdk_model.to(device=device, dtype=torch_dt).eval()
            sdk_model.requires_grad_(False)
            aa20_ids = _validate_aa20_ids(
                [tok.convert_tokens_to_ids(aa) for aa in AA20],
                getattr(tok, "unk_token_id", None),
                model_spec,
            )

            def _sdk_fwd(input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
                del attention_mask
                dev_type = torch.device(device).type
                ctx = (
                    torch.autocast(device_type=dev_type, dtype=torch_dt)
                    if torch_dt in (torch.bfloat16, torch.float16) and dev_type in ("cuda", "cpu")
                    else nullcontext()
                )
                with ctx:
                    out = sdk_model(sequence_tokens=input_ids)
                return out.sequence_logits.float()

            cls_cls = MDMOpenEvaluator if family_override == "mdm" else MaskedLMOpenEvaluator
            return cls_cls(
                model_id=model_spec,
                model=sdk_model,
                aa20_ids=aa20_ids,
                mask_id=int(tok.mask_token_id),
                pad_id=int(tok.pad_token_id),
                cls_id=int(tok.cls_token_id),
                eos_id=int(tok.eos_token_id),
                max_residues=2048,
                device=device,
                dtype=dtype_name,
                forward_fn=_sdk_fwd,
                extra_metadata={
                    "checkpoint_dir": str(ckpt_dir),
                    "esmc_backend": "esm_sdk",
                    "unexpected_keys": list(unexpected),
                },
            )
        except Exception as sdk_err:
            try:
                pure_model = _PurePyTorchESMC(
                    vocab_size=int(sdk_sd["embed.weight"].shape[0]),
                    d_model=d_model,
                    n_heads=n_heads,
                    n_layers=n_layers,
                    intermediate_size=intermediate,
                    norm_bias="transformer.norm.bias" in sdk_sd,
                )
                pure_model.load_state_dict(sdk_sd, strict=True)
                pure_model = pure_model.to(device=device, dtype=torch_dt).eval()
                pure_model.requires_grad_(False)
                esmc_aa_order = "LAGVSERTIDPKQNFYMHWC"
                aa_map = {aa: idx + 4 for idx, aa in enumerate(esmc_aa_order)}
                aa20_ids = _validate_aa20_ids([aa_map[aa] for aa in AA20], 3, model_spec)
                cls_cls = MDMOpenEvaluator if family_override == "mdm" else MaskedLMOpenEvaluator
                return cls_cls(
                    model_id=model_spec,
                    model=pure_model,
                    aa20_ids=aa20_ids,
                    mask_id=32,
                    pad_id=1,
                    cls_id=0,
                    eos_id=2,
                    max_residues=2048,
                    device=device,
                    dtype=dtype_name,
                    extra_metadata={
                        "checkpoint_dir": str(ckpt_dir),
                        "esmc_backend": "pure_pytorch_sdpa",
                    },
                )
            except Exception as pure_err:
                raise RuntimeError(
                    f"{model_spec}: failed to load ESMC from {ckpt_dir} via HF ({hf_err or conv_hf_err}), "
                    f"esm SDK ({sdk_err}), and pure-PyTorch fallback ({pure_err})."
                ) from pure_err


def _load_esm3_evaluator(
    model_spec: str,
    *,
    device: str,
    dtype: str,
    model_root: Path | str | None = None,
) -> ESM3OpenEvaluator:
    """Load ESM-3 offline from a local checkpoint dir or via ``ESM3.from_pretrained`` with matched dtype."""
    try:
        from esm.models.esm3 import ESM3  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"{model_spec}: ESM-3 requires the 'esm' package (e.g. runtimes/esm3/bin/python)"
        ) from exc

    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    dev = torch.device(device)

    local_dir: Path | None = None
    try:
        cand = _resolve_local_dir(model_spec, model_root=model_root)
        if (cand / "data/weights/esm3_sm_open_v1.pth").is_file():
            local_dir = cand
    except FileNotFoundError:
        local_dir = None

    if local_dir is not None:
        import esm.utils.constants.esm3 as esm3_const  # type: ignore
        import esm.tokenization.function_tokenizer as esm3_ftok  # type: ignore
        import esm.tokenization.residue_tokenizer as esm3_rtok  # type: ignore
        from esm.models.function_decoder import FunctionTokenDecoder  # type: ignore
        from esm.models.vqvae import StructureTokenDecoder, StructureTokenEncoder  # type: ignore
        from esm.tokenization import get_esm3_model_tokenizers  # type: ignore
        from esm.utils.constants.models import ESM3_OPEN_SMALL  # type: ignore

        wdir = local_dir / "data/weights"
        # Redirect esm's internal data_root() to local_dir so tokenizers load 100% offline (zero HF download!)
        _local_data_root = lambda _model="esm3": local_dir  # noqa: E731
        esm3_const.data_root = _local_data_root
        if hasattr(esm3_ftok, "data_root"):
            esm3_ftok.data_root = _local_data_root
        if hasattr(esm3_rtok, "data_root"):
            esm3_rtok.data_root = _local_data_root
        # Also clear lru_cache / cache on any data_root reference if present
        import esm.pretrained as esm_pre  # type: ignore
        if hasattr(esm_pre, "data_root"):
            esm_pre.data_root = _local_data_root

        def _make_struct_enc(d: torch.device | str = "cpu"):
            enc = StructureTokenEncoder(d_model=1024, n_heads=1, v_heads=128, n_layers=2, d_out=128, n_codes=4096).eval()
            enc.load_state_dict(torch.load(str(wdir / "esm3_structure_encoder_v0.pth"), map_location=d))
            return enc.to(d)

        def _make_struct_dec(d: torch.device | str = "cpu"):
            dec = StructureTokenDecoder(d_model=1280, n_heads=20, n_layers=30).eval()
            dec.load_state_dict(torch.load(str(wdir / "esm3_structure_decoder_v0.pth"), map_location=d))
            return dec.to(d)

        def _make_func_dec(d: torch.device | str = "cpu"):
            fdec = FunctionTokenDecoder().eval()
            fdec.load_state_dict(torch.load(str(wdir / "esm3_function_decoder_v0.pth"), map_location=d))
            return fdec.to(d)

        with torch.device(dev):
            esm3_model = ESM3(
                d_model=1536,
                n_heads=24,
                v_heads=256,
                n_layers=48,
                structure_encoder_fn=_make_struct_enc,
                structure_decoder_fn=_make_struct_dec,
                function_decoder_fn=_make_func_dec,
                tokenizers=get_esm3_model_tokenizers(ESM3_OPEN_SMALL),
            ).eval()
        state_dict = torch.load(str(wdir / "esm3_sm_open_v1.pth"), map_location=dev)
        esm3_model.load_state_dict(state_dict)
    else:
        sdk_name = "esm3_sm_open_v1" if model_spec.lower() in ("esm3-1.4b", "esm3-sm-open-v1", "esm3") else model_spec
        esm3_model = ESM3.from_pretrained(sdk_name, device=dev).eval()

    # Respect requested dtype (bfloat16 on CUDA/CPU or float32)
    if dev.type == "cpu" and torch_dt == torch.float16:
        torch_dt = torch.float32
    esm3_model = esm3_model.to(device=dev, dtype=torch_dt).eval()
    esm3_model.requires_grad_(False)
    return ESM3OpenEvaluator(esm3_model, model_id=model_spec, device=device)


class _ProDiTSafeDummy:
    """Fallback placeholder when unpickling PyTorch Lightning / OmegaConf metadata without optional packages."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


def _resolve_prodit_ckpt_path(model_spec: str, model_root: Path | str | None = None) -> tuple[str, Path]:
    p = Path(model_spec).expanduser()
    low = model_spec.strip().lower()
    want_576 = "576" in low
    ckpt_filename = "576M.ckpt" if want_576 else "321M.ckpt"
    canon_id = "prodit-576m" if want_576 else "prodit-321m"

    if p.is_file():
        if "576" in p.name.lower():
            canon_id = "prodit-576m"
        elif "321" in p.name.lower():
            canon_id = "prodit-321m"
        return canon_id, p.resolve()
    if p.is_dir():
        cand = p / ckpt_filename
        if cand.is_file():
            return canon_id, cand.resolve()
        any_ckpts = sorted(p.glob("*.ckpt"))
        if len(any_ckpts) == 1:
            return canon_id, any_ckpts[0].resolve()

    roots: list[Path] = []
    if model_root is not None:
        mr = Path(model_root).expanduser()
        roots.extend([mr, mr / "prodit"])
    for var in ("GENERAL_PLM_MODEL_ROOT", "MODEL_ROOT", "MODEL_BASE_DIR"):
        v = os.environ.get(var, "").strip()
        if v:
            vp = Path(v).expanduser()
            roots.extend([vp, vp / "prodit"])
    for r in DEFAULT_CAUSAL_MODEL_ROOTS:
        roots.extend([r / "prodit", r / canon_id, r])

    for base in roots:
        cand = base / ckpt_filename
        if cand.is_file():
            return canon_id, cand.resolve()
    raise FileNotFoundError(
        f"{model_spec}: could not locate ProDiT checkpoint {ckpt_filename!r} across {len(roots)} candidate directories"
    )


def _load_prodit_evaluator(
    model_spec: str,
    *,
    device: str,
    dtype: str,
    model_root: Path | str | None = None,
) -> ProDiTOpenEvaluator:
    """Load ProDiT (321M or 576M) EMA weights cleanly without requiring pytorch_lightning or omegaconf."""
    import pickle

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                return _ProDiTSafeDummy

    fake_pickle = type(
        "_ProDiTPickleModule",
        (),
        {
            "Unpickler": _SafeUnpickler,
            "__name__": "pickle",
            "loads": pickle.loads,
            "load": pickle.load,
        },
    )

    canon_id, ckpt_path = _resolve_prodit_ckpt_path(model_spec, model_root=model_root)
    eff_id = model_spec if model_spec.strip().lower().startswith("prodit-") else canon_id
    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    if str(device).startswith("cpu") and torch_dt == torch.float16:
        dtype_name, torch_dt = "float32", torch.float32

    raw_ckpt = torch.load(
        str(ckpt_path), map_location="cpu", weights_only=False, pickle_module=fake_pickle
    )
    weight_source = "ema"
    if isinstance(raw_ckpt, Mapping) and isinstance(raw_ckpt.get("ema"), Mapping) and isinstance(
        raw_ckpt["ema"].get("params"), Mapping
    ):
        sd = {str(k): v for k, v in raw_ckpt["ema"]["params"].items() if isinstance(v, torch.Tensor)}
    elif isinstance(raw_ckpt, Mapping) and isinstance(raw_ckpt.get("state_dict"), Mapping):
        weight_source = "state_dict"
        sd = {
            str(k).removeprefix("model."): v
            for k, v in raw_ckpt["state_dict"].items()
            if isinstance(v, torch.Tensor)
        }
    elif isinstance(raw_ckpt, Mapping):
        weight_source = "raw_state_dict"
        sd = {
            str(k).removeprefix("model."): v
            for k, v in raw_ckpt.items()
            if isinstance(v, torch.Tensor)
        }
    else:
        raise ValueError(f"{model_spec}: unrecognized ProDiT checkpoint container {type(raw_ckpt)!r}")

    model = ProDiTModel.from_state_dict(sd).to(device=device, dtype=torch_dt).eval()
    model.requires_grad_(False)
    del raw_ckpt, sd
    return ProDiTOpenEvaluator(
        model,
        model_id=eff_id,
        device=device,
        dtype=dtype_name,
        extra_metadata={
            "checkpoint_file": ckpt_path.name,
            "weight_source": weight_source,
            "global_step_source": "upstream_prodit_release",
        },
    )


# --------------------------------------------------------------------------- #
# 2025-2026 Official Open-Source SOTA Pure-PyTorch Models & Multi-GPU Adapters
# --------------------------------------------------------------------------- #


class _SimpleMaskedLMOutput:
    """Lightweight output container matching HuggingFace ``MaskedLMOutput`` attributes."""

    __slots__ = ("logits", "hidden_states", "attentions")

    def __init__(
        self,
        logits: torch.Tensor,
        hidden_states: tuple[torch.Tensor, ...] | None = None,
        attentions: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        self.logits = logits
        self.hidden_states = hidden_states
        self.attentions = attentions


class _RMSNorm(nn.Module):
    """Exact fp32-variance RMSNorm matching HyPLM-Flash and Profluent E1."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dt = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(orig_dt) * self.weight


def _apply_split_half_rope(
    x: torch.Tensor,
    pos_ids: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """Apply split-half GPT-NeoX/LLaMA RoPE to ``x`` of shape ``(B, T, H, D)`` with ``pos_ids`` ``(B, T)``."""
    orig_dt = x.dtype
    pos_f = pos_ids.clamp_min(0).to(dtype=torch.float32)
    freqs = torch.einsum("bt,d->btd", pos_f, inv_freq.to(device=x.device, dtype=torch.float32))
    cos = torch.cos(freqs).unsqueeze(2).to(orig_dt)
    sin = torch.sin(freqs).unsqueeze(2).to(orig_dt)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class _PureESMCAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.layernorm_qkv = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 3 * self.d_model, bias=False),
        )
        self.q_ln = nn.LayerNorm(self.d_model, bias=False)
        self.k_ln = nn.LayerNorm(self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / float(self.d_head)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask_4d: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seqlen, _ = x.shape
        q, k, v = self.layernorm_qkv(x).chunk(3, dim=-1)
        q = self.q_ln(q).to(x.dtype).view(bsz, seqlen, self.n_heads, self.d_head)
        k = self.k_ln(k).to(x.dtype).view(bsz, seqlen, self.n_heads, self.d_head)
        v = v.view(bsz, seqlen, self.n_heads, self.d_head)
        pos = torch.arange(seqlen, device=x.device, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
        q = _apply_split_half_rope(q, pos, self.inv_freq).transpose(1, 2)
        k = _apply_split_half_rope(k, pos, self.inv_freq).transpose(1, 2)
        v = v.transpose(1, 2)
        if output_attentions:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.d_head**-0.5)
            if attn_mask_4d is not None:
                scores = scores.masked_fill(~attn_mask_4d, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs.to(v.dtype), v)
            attn_w: torch.Tensor | None = probs
        else:
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask_4d)
            attn_w = None
        out = ctx.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        return self.out_proj(out), attn_w


class _PureESMCBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, intermediate_size: int, scaling_factor: float) -> None:
        super().__init__()
        self.attn = _PureESMCAttn(d_model, n_heads)
        self.ffn = nn.ModuleList(
            [
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 2 * intermediate_size, bias=False),
                nn.Identity(),
                nn.Linear(intermediate_size, d_model, bias=False),
            ]
        )
        self.scaling_factor = float(scaling_factor)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask_4d: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        r1, attn_w = self.attn(x, attn_mask_4d=attn_mask_4d, output_attentions=output_attentions)
        x = x + r1 / self.scaling_factor
        h = self.ffn[1](self.ffn[0](x))
        g, u = h.chunk(2, dim=-1)
        r3 = self.ffn[3](F.silu(g) * u) / self.scaling_factor
        return x + r3, attn_w


class _PurePyTorchESMC(nn.Module):
    """Pure-PyTorch ESMC encoder + MLM head matching EvolutionaryScale SDK weights bit-for-bit."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        intermediate_size: int,
        norm_bias: bool = False,
    ) -> None:
        super().__init__()
        scale = math.sqrt(float(n_layers) / 36.0)
        self.embed = nn.Embedding(int(vocab_size), int(d_model))
        self.transformer = nn.Module()
        self.transformer.blocks = nn.ModuleList(
            [_PureESMCBlock(d_model, n_heads, intermediate_size, scale) for _ in range(int(n_layers))]
        )
        self.transformer.norm = nn.LayerNorm(int(d_model), bias=bool(norm_bias))
        self.sequence_head = nn.Sequential(
            nn.Linear(int(d_model), int(d_model), bias=True),
            nn.GELU(),
            nn.LayerNorm(int(d_model)),
            nn.Linear(int(d_model), int(vocab_size), bias=True),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
    ) -> _SimpleMaskedLMOutput:
        x = self.embed(input_ids)
        attn_4d: torch.Tensor | None = None
        if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
            valid = attention_mask.bool()
            attn_4d = valid[:, None, :, None] & valid[:, None, None, :]
        h_states: list[torch.Tensor] | None = [x] if output_hidden_states else None
        attns: list[torch.Tensor] | None = [] if output_attentions else None
        for blk in self.transformer.blocks:
            x, aw = blk(x, attn_mask_4d=attn_4d, output_attentions=output_attentions)
            if h_states is not None:
                h_states.append(x)
            if attns is not None and aw is not None:
                attns.append(aw)
        x_norm = self.transformer.norm(x)
        if h_states is not None:
            h_states[-1] = x_norm
        logits = self.sequence_head(x_norm)
        return _SimpleMaskedLMOutput(
            logits=logits,
            hidden_states=tuple(h_states) if h_states is not None else None,
            attentions=tuple(attns) if attns is not None else None,
        )


# --- 1. HyPLM-Flash (Tencent-Hunyuan/Hyra-results) ---


class _HyPLMFlashMixer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        proj_dim = self.num_heads * self.head_dim
        self.qkv = nn.Linear(self.hidden_size, 3 * proj_dim, bias=False)
        self.q_norm = _RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = _RMSNorm(self.head_dim, eps=norm_eps)
        self.out = nn.Linear(proj_dim, self.hidden_size, bias=False)
        inv_freq = 1.0 / (
            float(rope_theta) ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask_4d: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seqlen, _ = x.shape
        qkv = self.qkv(x).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q = self.q_norm(qkv[:, :, 0])
        k = self.k_norm(qkv[:, :, 1])
        v = qkv[:, :, 2]
        pos = torch.arange(seqlen, device=x.device, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
        q = _apply_split_half_rope(q, pos, self.inv_freq).transpose(1, 2)
        k = _apply_split_half_rope(k, pos, self.inv_freq).transpose(1, 2)
        v = v.transpose(1, 2)
        if output_attentions:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim**-0.5)
            if attn_mask_4d is not None:
                scores = scores.masked_fill(~attn_mask_4d, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs.to(v.dtype), v)
            attn_w: torch.Tensor | None = probs
        else:
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask_4d)
            attn_w = None
        merged = ctx.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.out(merged), attn_w


class _HyPLMFlashMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.up_gate = nn.Linear(int(hidden_size), 2 * int(intermediate_size), bias=False)
        self.down = nn.Linear(int(intermediate_size), int(hidden_size), bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.up_gate(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class _HyPLMFlashLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        intermediate_size: int,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(hidden_size, eps=norm_eps)
        self.mixer = _HyPLMFlashMixer(hidden_size, num_heads, head_dim, rope_theta=rope_theta, norm_eps=norm_eps)
        self.norm2 = _RMSNorm(hidden_size, eps=norm_eps)
        self.mlp = _HyPLMFlashMLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask_4d: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_w = self.mixer(self.norm1(x), attn_mask_4d=attn_mask_4d, output_attentions=output_attentions)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_w


class _HyPLMFlashHead(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, mlm_norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.dense = nn.Linear(int(hidden_size), int(hidden_size), bias=True)
        self.layer_norm = nn.LayerNorm(int(hidden_size), eps=float(mlm_norm_eps))
        self.decoder = nn.Linear(int(hidden_size), int(vocab_size), bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.layer_norm(F.gelu(self.dense(x))))


class HyPLMFlashForMaskedLM(nn.Module):
    """Pure-PyTorch SDPA implementation of ``HyPLMEngine`` (HyPLM-Flash-650M)."""

    def __init__(
        self,
        *,
        vocab_size: int = 33,
        num_layers: int = 32,
        hidden_size: int = 1280,
        num_heads: int = 20,
        head_dim: int | None = None,
        intermediate_size: int = 3584,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-6,
        mlm_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        eff_hdim = int(head_dim) if head_dim is not None else int(hidden_size) // int(num_heads)
        self.vocab_size = int(vocab_size)
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = eff_hdim
        self.intermediate_size = int(intermediate_size)
        self.embeddings = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = nn.ModuleList(
            [
                _HyPLMFlashLayer(
                    self.hidden_size,
                    self.num_heads,
                    self.head_dim,
                    self.intermediate_size,
                    rope_theta=rope_theta,
                    norm_eps=norm_eps,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = _RMSNorm(self.hidden_size, eps=norm_eps)
        self.lm_head = _HyPLMFlashHead(self.hidden_size, self.vocab_size, mlm_norm_eps=mlm_norm_eps)

    @classmethod
    def from_config_dict(cls, cfg: Mapping[str, Any]) -> "HyPLMFlashForMaskedLM":
        h_size = int(cfg.get("hidden_size", 1280))
        n_heads = int(cfg.get("num_heads", cfg.get("num_attention_heads", 20)))
        return cls(
            vocab_size=int(cfg.get("vocab_size", 33)),
            num_layers=int(cfg.get("num_layers", cfg.get("num_hidden_layers", 32))),
            hidden_size=h_size,
            num_heads=n_heads,
            head_dim=int(cfg.get("head_dim", h_size // n_heads)),
            intermediate_size=int(cfg.get("intermediate_size", 3584)),
            rope_theta=float(cfg.get("rope_theta", 10000.0)),
            norm_eps=float(cfg.get("norm_eps", 1e-6)),
            mlm_norm_eps=float(cfg.get("mlm_norm_eps", 1e-5)),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
    ) -> _SimpleMaskedLMOutput:
        x = self.embeddings(input_ids)
        attn_4d: torch.Tensor | None = None
        if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
            valid = attention_mask.bool()
            attn_4d = valid[:, None, :, None] & valid[:, None, None, :]
        h_states: list[torch.Tensor] | None = [x] if output_hidden_states else None
        attns: list[torch.Tensor] | None = [] if output_attentions else None
        for layer in self.layers:
            x, aw = layer(x, attn_mask_4d=attn_4d, output_attentions=output_attentions)
            if h_states is not None:
                h_states.append(x)
            if attns is not None and aw is not None:
                attns.append(aw)
        x_norm = self.final_norm(x)
        if h_states is not None:
            h_states[-1] = x_norm
        logits = self.lm_head(x_norm)
        return _SimpleMaskedLMOutput(
            logits=logits,
            hidden_states=tuple(h_states) if h_states is not None else None,
            attentions=tuple(attns) if attns is not None else None,
        )


def _load_hyplm_flash_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> MaskedLMOpenEvaluator:
    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    if str(device).startswith("cpu") and torch_dt == torch.float16:
        dtype_name, torch_dt = "float32", torch.float32
    cfg = _read_config_json(ckpt_dir)
    raw_sd = _load_raw_state_dict_from_dir(ckpt_dir)
    model = HyPLMFlashForMaskedLM.from_config_dict(cfg)
    model.load_state_dict(raw_sd, strict=True)
    model = model.to(device=device, dtype=torch_dt).eval()
    model.requires_grad_(False)
    del raw_sd

    esm2_aa_order = "LAGVSERTIDPKQNFYMHWC"
    aa_map = {aa: idx + 4 for idx, aa in enumerate(esm2_aa_order)}
    aa20_ids = _validate_aa20_ids([aa_map[aa] for aa in AA20], 3, model_spec)
    return MaskedLMOpenEvaluator(
        model_id=model_spec,
        model=model,
        aa20_ids=aa20_ids,
        mask_id=32,
        pad_id=1,
        cls_id=0,
        eos_id=2,
        family_kind="mlm",
        primary_readout="mlm_15",
        max_residues=min(int(cfg.get("max_seq_len", 2048)) - 2, 2046),
        device=device,
        dtype=dtype_name,
        extra_metadata={
            "checkpoint_dir": str(ckpt_dir),
            "architecture": "hyplm_flash",
            "backend": "pure_pytorch_sdpa",
        },
    )


# --- 2. Profluent E1 (150M / 300M / 600M: Pure-Sequence & K-Homolog Context) ---

PROFLUENT_E1_VOCAB: dict[str, int] = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<bos_glm>": 3,
    "<eos_span>": 4,
    "?": 5,
    "1": 6,
    "2": 7,
    "A": 8,
    "B": 9,
    "C": 10,
    "D": 11,
    "E": 12,
    "F": 13,
    "G": 14,
    "H": 15,
    "I": 16,
    "J": 17,
    "K": 18,
    "L": 19,
    "M": 20,
    "N": 21,
    "O": 22,
    "P": 23,
    "Q": 24,
    "R": 25,
    "S": 26,
    "T": 27,
    "U": 28,
    "V": 29,
    "W": 30,
    "X": 31,
    "Y": 32,
    "Z": 33,
}


def encode_e1_single_sequence(seq: str, vocab: Mapping[str, int] = PROFLUENT_E1_VOCAB) -> list[int]:
    """Encode a single sequence with Profluent E1's 4 boundary tokens ``[<bos>, 1, *seq, 2, <eos>]``."""
    unk = int(vocab.get("X", 31))
    return [
        int(vocab["<bos>"]),
        int(vocab["1"]),
        *[int(vocab.get(ch, unk)) for ch in seq],
        int(vocab["2"]),
        int(vocab["<eos>"]),
    ]


def prepare_e1_multiseq_batch(
    batch_wrapped_sequences: Sequence[Sequence[Sequence[int]]],
    *,
    pad_id: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Pack ``[homolog_0, ..., homolog_{K-1}, query]`` token lists for ``ProfluentE1ForMaskedLM``.

    Returns ``(input_ids, within_seq_position_ids, global_position_ids, sequence_ids, query_aa_offsets)``.
    """
    bsz = len(batch_wrapped_sequences)
    totals = [sum(len(s) for s in item) for item in batch_wrapped_sequences]
    max_t = max(totals) if totals else 0
    inp = torch.full((bsz, max_t), int(pad_id), dtype=torch.long, device=device)
    within_pos = torch.full((bsz, max_t), -1, dtype=torch.long, device=device)
    global_pos = torch.full((bsz, max_t), -1, dtype=torch.long, device=device)
    seq_ids = torch.full((bsz, max_t), -1, dtype=torch.long, device=device)
    query_aa_offsets: list[int] = []

    for b_idx, seq_list in enumerate(batch_wrapped_sequences):
        cursor = 0
        for s_idx, tok_seq in enumerate(seq_list):
            slen = len(tok_seq)
            if slen == 0:
                continue
            inp[b_idx, cursor : cursor + slen] = torch.as_tensor(list(tok_seq), dtype=torch.long, device=device)
            within_pos[b_idx, cursor : cursor + slen] = torch.arange(slen, dtype=torch.long, device=device)
            seq_ids[b_idx, cursor : cursor + slen] = int(s_idx)
            cursor += slen
        if cursor > 0:
            global_pos[b_idx, :cursor] = torch.arange(cursor, dtype=torch.long, device=device)
        last_len = len(seq_list[-1]) if seq_list else 0
        query_aa_offsets.append(int(cursor - last_len + 2))
    return inp, within_pos, global_pos, seq_ids, query_aa_offsets


class _ProfluentE1SelfAttn(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        rope_theta: float,
        clip_qkv: float | None = 8.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_attention_heads)
        self.num_kv_heads = int(num_key_value_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_groups = max(1, self.num_heads // self.num_kv_heads)
        self.clip_qkv = float(clip_qkv) if clip_qkv is not None else None
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        inv_freq = 1.0 / (
            float(rope_theta) ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask_4d: torch.Tensor,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        if self.clip_qkv is not None:
            q = q.clamp(-self.clip_qkv, self.clip_qkv)
            k = k.clamp(-self.clip_qkv, self.clip_qkv)
            v = v.clamp(-self.clip_qkv, self.clip_qkv)
        q = q.view(bsz, seqlen, self.num_heads, self.head_dim)
        k = k.view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        v = v.view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        q = _apply_split_half_rope(q, position_ids, self.inv_freq).transpose(1, 2)
        k = _apply_split_half_rope(k, position_ids, self.inv_freq).transpose(1, 2)
        v = v.transpose(1, 2)
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)
        if output_attentions:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim**-0.5)
            scores = scores.masked_fill(~attn_mask_4d, float("-inf"))
            # Guard padded rows whose entire key row is masked so softmax produces 0 instead of NaN
            all_masked = ~attn_mask_4d.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(all_masked, 0.0)
            probs = torch.softmax(scores, dim=-1).masked_fill(all_masked, 0.0)
            ctx = torch.matmul(probs.to(v.dtype), v)
            attn_w: torch.Tensor | None = probs
        else:
            # Ensure padded queries have at least self-unmasked during SDPA so no NaN arises on pad rows
            valid_row = attn_mask_4d.any(dim=-1, keepdim=True)
            eye = torch.eye(seqlen, dtype=torch.bool, device=x.device).view(1, 1, seqlen, seqlen)
            safe_mask = torch.where(valid_row, attn_mask_4d, eye)
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask)
            ctx = torch.where(valid_row, ctx, torch.zeros_like(ctx))
            attn_w = None
        merged = ctx.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.o_proj(merged), attn_w


class _ProfluentE1NormAttnNorm(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        rope_theta: float,
        rms_norm_eps: float,
        clip_qkv: float | None,
    ) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = _ProfluentE1SelfAttn(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            rope_theta=rope_theta,
            clip_qkv=clip_qkv,
        )
        self.post_attention_layernorm = _RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask_4d: torch.Tensor,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        attn_out, attn_w = self.self_attn(
            self.input_layernorm(x),
            position_ids=position_ids,
            attn_mask_4d=attn_mask_4d,
            output_attentions=output_attentions,
        )
        x = x + attn_out
        return self.post_attention_layernorm(x), x, attn_w


class _ProfluentE1SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(int(hidden_size), int(intermediate_size), bias=False)
        self.w2 = nn.Linear(int(intermediate_size), int(hidden_size), bias=False)
        self.w3 = nn.Linear(int(hidden_size), int(intermediate_size), bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _ProfluentE1FFNWrap(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.mlp = _ProfluentE1SwiGLU(hidden_size, intermediate_size)

    def forward(self, normed_x: torch.Tensor, residual_x: torch.Tensor) -> torch.Tensor:
        return residual_x + self.mlp(normed_x)


class _ProfluentE1Layer(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        is_global: bool,
        rope_theta_within_seq: float,
        rope_theta_global: float,
        rms_norm_eps: float,
        clip_qkv: float | None,
    ) -> None:
        super().__init__()
        self.is_global = bool(is_global)
        theta = float(rope_theta_global if self.is_global else rope_theta_within_seq)
        self.norm_attn_norm = _ProfluentE1NormAttnNorm(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            rope_theta=theta,
            rms_norm_eps=rms_norm_eps,
            clip_qkv=clip_qkv,
        )
        self.ffn = _ProfluentE1FFNWrap(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        *,
        within_seq_position_ids: torch.Tensor,
        global_position_ids: torch.Tensor,
        within_mask_4d: torch.Tensor,
        global_mask_4d: torch.Tensor,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        pos = global_position_ids if self.is_global else within_seq_position_ids
        mask = global_mask_4d if self.is_global else within_mask_4d
        normed, resid, attn_w = self.norm_attn_norm(
            x, position_ids=pos, attn_mask_4d=mask, output_attentions=output_attentions
        )
        return self.ffn(normed, resid), attn_w


class _ProfluentE1Backbone(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 34,
        hidden_size: int = 1280,
        intermediate_size: int = 3840,
        num_hidden_layers: int = 30,
        num_attention_heads: int = 20,
        num_key_value_heads: int = 20,
        pad_token_id: int = 0,
        max_num_sequences: int = 512,
        global_attention_every_n_layers: int = 3,
        rope_theta_within_seq: float = 10000.0,
        rope_theta_global: float = 500000.0,
        rms_norm_eps: float = 1e-5,
        clip_qkv: float | None = 8.0,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(int(vocab_size), int(hidden_size), padding_idx=int(pad_token_id))
        self.embed_seq_id = nn.Embedding(int(max_num_sequences), int(hidden_size))
        every_n = max(1, int(global_attention_every_n_layers))
        self.layers = nn.ModuleList(
            [
                _ProfluentE1Layer(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_attention_heads=num_attention_heads,
                    num_key_value_heads=num_key_value_heads,
                    is_global=((idx + 1) % every_n == 0),
                    rope_theta_within_seq=rope_theta_within_seq,
                    rope_theta_global=rope_theta_global,
                    rms_norm_eps=rms_norm_eps,
                    clip_qkv=clip_qkv,
                )
                for idx in range(int(num_hidden_layers))
            ]
        )
        self.norm = _RMSNorm(hidden_size, eps=rms_norm_eps)


class ProfluentE1ForMaskedLM(nn.Module):
    """Pure-PyTorch SDPA implementation of ``Profluent-Bio/E1-{150m,300m,600m}``."""

    def __init__(
        self,
        *,
        vocab_size: int = 34,
        hidden_size: int = 1280,
        intermediate_size: int = 3840,
        num_hidden_layers: int = 30,
        num_attention_heads: int = 20,
        num_key_value_heads: int | None = None,
        pad_token_id: int = 0,
        max_num_sequences: int = 512,
        global_attention_every_n_layers: int = 3,
        rope_theta_within_seq: float = 10000.0,
        rope_theta_global: float = 500000.0,
        rms_norm_eps: float = 1e-5,
        clip_qkv: float | None = 8.0,
    ) -> None:
        super().__init__()
        kv_heads = int(num_key_value_heads) if num_key_value_heads is not None else int(num_attention_heads)
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.pad_token_id = int(pad_token_id)
        self.model = _ProfluentE1Backbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=kv_heads,
            pad_token_id=pad_token_id,
            max_num_sequences=max_num_sequences,
            global_attention_every_n_layers=global_attention_every_n_layers,
            rope_theta_within_seq=rope_theta_within_seq,
            rope_theta_global=rope_theta_global,
            rms_norm_eps=rms_norm_eps,
            clip_qkv=clip_qkv,
        )
        self.mlm_head = nn.Sequential(
            nn.Linear(int(hidden_size), int(hidden_size), bias=True),
            nn.GELU(),
            nn.LayerNorm(int(hidden_size), eps=float(rms_norm_eps)),
            nn.Linear(int(hidden_size), int(vocab_size), bias=True),
        )

    @classmethod
    def from_config_dict(cls, cfg: Mapping[str, Any]) -> "ProfluentE1ForMaskedLM":
        h_size = int(cfg.get("hidden_size", 1280))
        n_heads = int(cfg.get("num_attention_heads", 20))
        return cls(
            vocab_size=int(cfg.get("vocab_size", 34)),
            hidden_size=h_size,
            intermediate_size=int(cfg.get("intermediate_size", 3 * h_size)),
            num_hidden_layers=int(cfg.get("num_hidden_layers", 30)),
            num_attention_heads=n_heads,
            num_key_value_heads=int(cfg.get("num_key_value_heads", n_heads)),
            pad_token_id=int(cfg.get("pad_token_id", 0)),
            max_num_sequences=int(cfg.get("max_num_sequences", 512)),
            global_attention_every_n_layers=int(cfg.get("global_attention_every_n_layers", 3)),
            rope_theta_within_seq=float(cfg.get("rope_theta_within_seq", 10000.0)),
            rope_theta_global=float(cfg.get("rope_theta_global", 500000.0)),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
            clip_qkv=float(cfg["clip_qkv"]) if cfg.get("clip_qkv") is not None else None,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        within_seq_position_ids: torch.Tensor | None = None,
        global_position_ids: torch.Tensor | None = None,
        sequence_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
    ) -> _SimpleMaskedLMOutput:
        bsz, seqlen = input_ids.shape
        if sequence_ids is None:
            if attention_mask is not None:
                valid = attention_mask.bool()
            else:
                valid = input_ids != self.pad_token_id
            sequence_ids = torch.where(
                valid,
                torch.zeros_like(input_ids),
                torch.full_like(input_ids, -1),
            )
        if within_seq_position_ids is None:
            pos_base = torch.arange(seqlen, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
            within_seq_position_ids = torch.where(sequence_ids >= 0, pos_base, torch.full_like(pos_base, -1))
        if global_position_ids is None:
            global_position_ids = within_seq_position_ids

        valid_tok = sequence_ids >= 0
        seq_q = sequence_ids[:, None, :, None]
        seq_k = sequence_ids[:, None, None, :]
        valid_pair = valid_tok[:, None, :, None] & valid_tok[:, None, None, :]
        within_mask_4d = (seq_q == seq_k) & valid_pair
        # Block-causal global attention: homolog m attends to homologs 0..m; query (last) attends to all homologs + itself
        global_mask_4d = (seq_q >= seq_k) & valid_pair

        x = self.model.embed_tokens(input_ids) + self.model.embed_seq_id(sequence_ids.clamp_min(0))
        x = torch.where(valid_tok.unsqueeze(-1), x, torch.zeros_like(x))

        h_states: list[torch.Tensor] | None = [x] if output_hidden_states else None
        attns: list[torch.Tensor] | None = [] if output_attentions else None
        for layer in self.model.layers:
            x, aw = layer(
                x,
                within_seq_position_ids=within_seq_position_ids,
                global_position_ids=global_position_ids,
                within_mask_4d=within_mask_4d,
                global_mask_4d=global_mask_4d,
                output_attentions=output_attentions,
            )
            if h_states is not None:
                h_states.append(x)
            if attns is not None and aw is not None:
                attns.append(aw)
        x_norm = self.model.norm(x)
        if h_states is not None:
            h_states[-1] = x_norm
        logits = self.mlm_head(x_norm)
        return _SimpleMaskedLMOutput(
            logits=logits,
            hidden_states=tuple(h_states) if h_states is not None else None,
            attentions=tuple(attns) if attns is not None else None,
        )


def _permute_homolog_sequences(
    homologs_per_record: Sequence[Sequence[str]],
    seed: int,
) -> list[list[str]]:
    """Permute amino-acid order within each homolog independently (length- & composition-matched null control)."""
    rng = np.random.default_rng(int(seed))
    out: list[list[str]] = []
    for hom_list in homologs_per_record:
        shuf_row: list[str] = []
        for h in hom_list:
            clean = h.replace("-", "").strip().upper()
            if len(clean) > 1:
                perm = rng.permutation(len(clean))
                cand = "".join(clean[int(i)] for i in perm)
                if cand == clean and len(set(clean)) > 1:
                    cand = clean[1:] + clean[:1]
                shuf_row.append(cand)
            else:
                shuf_row.append(clean)
        out.append(shuf_row)
    return out


class ProfluentE1OpenEvaluator(OpenModelAuditEvaluator):
    """Evaluates Profluent E1 (150M/300M/600M) in both 0-Homolog Pure-Sequence Mode and K-Homolog Context Mode."""

    def __init__(
        self,
        *,
        model_id: str,
        model: ProfluentE1ForMaskedLM,
        vocab: Mapping[str, int] = PROFLUENT_E1_VOCAB,
        max_residues: int = 1024,
        max_context_tokens: int = 8192,
        default_k_homologs: int = 4,
        device: str = "cpu",
        dtype: str = "float32",
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        pcounts = count_model_parameters(model)
        super().__init__(
            model_id=model_id,
            family_kind="mlm",
            primary_readout="mlm_15",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=device,
            dtype=dtype,
            supports_sequence_splits=True,
            supports_3d_panel=False,
            supports_3d_ablation=False,
            supports_msa_panel=False,
            extra_metadata={
                "architecture": "profluent_e1",
                "readout_protocol": "mlm_aa20_e1_pure_and_homolog",
                "default_k_homologs": int(default_k_homologs),
                **(dict(extra_metadata) if extra_metadata else {}),
            },
        )
        self.model = model
        self.vocab = {str(k): int(v) for k, v in vocab.items()}
        self.pad_id = int(self.vocab["<pad>"])
        self.bos_id = int(self.vocab["<bos>"])
        self.eos_id = int(self.vocab["<eos>"])
        self.tag1_id = int(self.vocab["1"])
        self.tag2_id = int(self.vocab["2"])
        self.mask_id = int(self.vocab["?"])
        self.aa20_ids = _validate_aa20_ids([self.vocab.get(aa) for aa in AA20], self.vocab.get("X"), model_id)
        self.aa20_ids_t = torch.as_tensor(self.aa20_ids, dtype=torch.long, device=self._runtime_device())
        self.aa_to_id = {aa: tid for aa, tid in zip(AA20, self.aa20_ids)}
        self.max_residues = int(max_residues)
        self.max_context_tokens = int(max_context_tokens)
        self.default_k_homologs = int(default_k_homologs)

        # Delegate 0-homolog Pure-Sequence evaluation cleanly while preserving exact [<bos>, 1, *seq, 2, <eos>] wrap!
        def _pure_seq_forward(inner_ids: torch.Tensor, inner_attn: torch.Tensor) -> torch.Tensor:
            bsz, inner_t = inner_ids.shape
            dev = inner_ids.device
            full_inp = torch.full((bsz, inner_t + 2), self.pad_id, dtype=torch.long, device=dev)
            within_p = torch.full((bsz, inner_t + 2), -1, dtype=torch.long, device=dev)
            seq_ids = torch.full((bsz, inner_t + 2), -1, dtype=torch.long, device=dev)
            lengths = inner_attn.sum(dim=1).tolist()
            for r_i, v_len in enumerate(lengths):
                vl = int(v_len)
                if vl <= 0:
                    continue
                tot_l = vl + 2
                full_inp[r_i, 0] = self.bos_id
                full_inp[r_i, 1 : 1 + vl] = inner_ids[r_i, :vl]
                full_inp[r_i, 1 + vl] = self.eos_id
                within_p[r_i, :tot_l] = torch.arange(tot_l, dtype=torch.long, device=dev)
                seq_ids[r_i, :tot_l] = 0
            out = self.model(
                input_ids=full_inp,
                within_seq_position_ids=within_p,
                global_position_ids=within_p,
                sequence_ids=seq_ids,
            )
            return out.logits[:, 1 : 1 + inner_t, :].float()

        self._pure_seq_eval = MaskedLMOpenEvaluator(
            model_id=model_id,
            model=model,
            aa20_ids=self.aa20_ids,
            mask_id=self.mask_id,
            pad_id=self.pad_id,
            cls_id=self.tag1_id,
            eos_id=self.tag2_id,
            family_kind="mlm",
            primary_readout="mlm_15",
            max_residues=self.max_residues,
            device=device,
            dtype=dtype,
            forward_fn=_pure_seq_forward,
        )

    def _select_homolog_tokens(self, query_len: int, homologs: Sequence[str], k_homologs: int) -> list[list[int]]:
        """Encode up to ``k_homologs`` unaligned homologs within ``max_context_tokens``."""
        if k_homologs <= 0 or not homologs:
            return []
        budget = max(query_len + 8, self.max_context_tokens) - (query_len + 4)
        selected: list[list[int]] = []
        used = 0
        for raw_h in homologs:
            if len(selected) >= int(k_homologs):
                break
            clean = "".join(ch for ch in raw_h.strip().upper() if ch != "-" and ch.isalpha())
            if not clean:
                continue
            clean = clean[: self.max_residues]
            enc = encode_e1_single_sequence(clean, self.vocab)
            if used + len(enc) > budget:
                rem = budget - used - 4
                if rem >= 16:
                    enc = encode_e1_single_sequence(clean[:rem], self.vocab)
                else:
                    break
            selected.append(enc)
            used += len(enc)
        return selected

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        return self._pure_seq_eval.evaluate_sequence_split(
            records,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            calibration_context=calibration_context,
            rank=rank,
            world_size=world_size,
        )

    @torch.no_grad()
    def _eval_e1_homolog_arm(
        self,
        records: Sequence[Any],
        seqs: Sequence[str],
        homologs_per_record: Sequence[Sequence[str]],
        *,
        k_homologs: int,
        batch_size: int,
        n_mlm15_draws: int,
        n_loo_probes: int,
        n_mdm_strata: int,
        eval_seed: int,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        seed_prefix: str = "e1_homolog",
        ctx: EvalDistContext | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not seqs:
            return {
                "mlm_15": _summarize_seq_bits([], []),
                "loo": _summarize_seq_bits([], []),
                "mdm_16": _summarize_seq_bits([], []),
            }
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        dev = self._runtime_device()
        aa20_t = self.aa20_ids_t.to(dev)
        bs = max(1, int(batch_size))
        trunc_seqs = [s[: self.max_residues] for s in seqs]
        seq_lens = [len(s) for s in trunc_seqs]
        aa20_temps = (calibration_context or {}).get("aa20_temperatures") or {}
        stratum_temps = (calibration_context or {}).get("mdm_stratum_temperatures")

        canon_batches = build_canonical_batches(len(trunc_seqs), bs)
        my_batches = stripe_canonical_batches(canon_batches, rank=eff_ctx.rank, world_size=eff_ctx.world_size)
        local_mask_ids = sorted({int(k) for cb in my_batches for k in cb.indices})
        local_loo_ids = list(range(eff_ctx.rank, len(trunc_seqs), eff_ctx.world_size))
        all_local_ids = sorted(set(local_mask_ids) | set(local_loo_ids))

        hom_enc_map: dict[int, list[list[int]]] = {
            i: self._select_homolog_tokens(seq_lens[i], homologs_per_record[i], k_homologs)
            for i in all_local_ids
        }
        query_enc_map: dict[int, list[int]] = {
            i: encode_e1_single_sequence(trunc_seqs[i], self.vocab) for i in all_local_ids
        }

        def _run_mask_mode(mode: str, n_steps: int) -> dict[str, Any]:
            seq_step_bits: dict[int, list[float]] = {i: [] for i in local_mask_ids}
            seq_z_parts: dict[int, list[np.ndarray]] = {i: [] for i in local_mask_ids}
            seq_y_parts: dict[int, list[np.ndarray]] = {i: [] for i in local_mask_ids}

            with _precision_ctx(str(dev), self.dtype):
                for step in range(n_steps):
                    for cb in my_batches:
                        batch_seq_ids = [int(k) for k in cb.indices]
                        packed_items: list[list[list[int]]] = []
                        pos_list: list[np.ndarray] = []
                        for seq_i in batch_seq_ids:
                            L = seq_lens[seq_i]
                            if mode == "mlm_15":
                                m = deterministic_fixed_rate_mask(
                                    seq_i, L, draw_idx=step, mask_rate=0.15, eval_seed=eval_seed + 100
                                )
                            else:
                                m, _mc, _u = deterministic_mdm_stratum_mask(
                                    seq_i, L, stratum=step, n_strata=n_steps, eval_seed=eval_seed
                                )
                            pos = np.flatnonzero(m)
                            q_toks = list(query_enc_map[seq_i])
                            for p in pos:
                                q_toks[2 + int(p)] = self.mask_id
                            packed_items.append([*hom_enc_map[seq_i], q_toks])
                            pos_list.append(pos)

                        inp, w_pos, g_pos, s_ids, q_offsets = prepare_e1_multiseq_batch(
                            packed_items, pad_id=self.pad_id, device=dev
                        )
                        logits = self.model(
                            input_ids=inp,
                            within_seq_position_ids=w_pos,
                            global_position_ids=g_pos,
                            sequence_ids=s_ids,
                        ).logits.float()

                        for row_i, seq_i in enumerate(batch_seq_ids):
                            pos = pos_list[row_i]
                            q_off = q_offsets[row_i]
                            tok_idx = torch.as_tensor(q_off + pos, dtype=torch.long, device=dev)
                            z20 = aa20_restricted_logits(logits[row_i].index_select(0, tok_idx), aa20_t)
                            y_np = np.asarray([AA20_INDEX[trunc_seqs[seq_i][int(p)]] for p in pos], dtype=np.int64)
                            y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                            ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                            seq_step_bits[seq_i].append(float(ce_bits.mean().item()))
                            seq_z_parts[seq_i].append(z20.detach().cpu().numpy())
                            seq_y_parts[seq_i].append(y_np)

            local_pairs = [
                (seq_i, (seq_step_bits[seq_i], seq_z_parts[seq_i], seq_y_parts[seq_i]))
                for seq_i in local_mask_ids
            ]
            gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)
            res: dict[str, Any] | None = None
            if eff_ctx.is_rank0:
                cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 17)
                stratum_weighted_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_res_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_mask_frac_sum = np.zeros(n_steps, dtype=np.float64)
                per_s_cap = max(2048, int(max_calibration_positions) // max(1, n_steps))
                stratum_cal_bufs = (
                    [_CalibrationBuffer(max_positions=per_s_cap, seed=eval_seed + 320 + s) for s in range(n_steps)]
                    if mode == "mdm_16"
                    else None
                )
                final_bits: list[float] = []
                all_z_parts: list[list[np.ndarray]] = []
                all_y_parts: list[list[np.ndarray]] = []
                for seq_i, (s_bits, z_list, y_list) in gathered:
                    L = seq_lens[seq_i]
                    final_bits.append(float(np.mean(s_bits)))
                    all_z_parts.append(z_list)
                    all_y_parts.append(y_list)
                    for step in range(n_steps):
                        h_val = float(s_bits[step])
                        z_np = z_list[step]
                        y_np = y_list[step]
                        if mode == "mdm_16" and stratum_cal_bufs is not None:
                            stratum_weighted_sum[step] += h_val * float(L)
                            stratum_res_sum[step] += float(L)
                            stratum_mask_frac_sum[step] += (float(len(y_np)) / float(L)) * float(L)
                            stratum_cal_bufs[step].add(
                                z_np, y_np, weights=np.full(len(y_np), float(L) / float(len(y_np)), dtype=np.float64)
                            )
                        w_site = np.full(len(y_np), float(L) / float(n_steps * len(y_np)), dtype=np.float64)
                        cal_buf.add(z_np, y_np, weights=w_site)
                z, y, w = cal_buf.finalize()
                res = _summarize_seq_bits(
                    final_bits,
                    seq_lens,
                    logits_20=z,
                    targets_20=y,
                    weights=w,
                    transferred_temperature=aa20_temps.get(mode),
                    readout_protocol=f"{mode}_aa20",
                )
                eff_t = float(res["optimal_temperature"])
                if math.isfinite(eff_t):
                    seq_cal_rates = np.asarray(
                        [
                            float(
                                np.mean(
                                    [
                                        float(per_position_aa20_bits_at_temperature(zk, yk, eff_t).mean())
                                        for zk, yk in zip(all_z_parts[i], all_y_parts[i])
                                    ]
                                )
                            )
                            for i in range(len(trunc_seqs))
                        ],
                        dtype=np.float64,
                    )
                    l_arr = np.asarray(seq_lens, dtype=np.float64)
                    b_arr = np.asarray(final_bits, dtype=np.float64)
                    boot = compute_split_cluster_bootstrap(
                        records,
                        b_arr * l_arr,
                        l_arr,
                        seq_cal_bits=seq_cal_rates * l_arr,
                        seed_tag=f"{self.model_id}:{seed_prefix}:{mode}",
                    )
                    res["n_clusters"] = int(boot["n_clusters"])
                    res["bootstrap"] = {
                        "bits_per_res": boot["bits_per_res"],
                        "calibrated_bits_per_res": boot["calibrated_bits_per_res"],
                        "delta_cal_bits": boot["delta_cal_bits"],
                    }
                    res["_replicates_raw"] = boot["_replicates_raw"]
                    res["_replicates_cal"] = boot["_replicates_cal"]
                    res["_seq_raw_total_bits"] = b_arr * l_arr
                    res["_seq_cal_total_bits"] = seq_cal_rates * l_arr
                    res["_seq_weights"] = l_arr
                if mode == "mdm_16" and stratum_cal_bufs is not None:
                    curve, extra_ood, fitted_t_s = _finalize_mdm_stratum_curve(
                        stratum_weighted_sum,
                        stratum_res_sum,
                        stratum_mask_frac_sum,
                        stratum_cal_buffers=stratum_cal_bufs,
                        transferred_stratum_temperatures=stratum_temps,
                    )
                    res["n_strata"] = int(n_steps)
                    res["stratum_curve"] = curve
                    res.update(extra_ood)
                    res["_stratum_temperatures"] = fitted_t_s
                else:
                    res["n_draws"] = int(n_steps)
            return broadcast_object_from_rank0(res, is_distributed=eff_ctx.is_distributed)

        loo_local_pairs: list[tuple[int, tuple[float, np.ndarray, np.ndarray, int]]] = []
        with _precision_ctx(str(dev), self.dtype):
            for seq_i in local_loo_ids:
                seq = trunc_seqs[seq_i]
                L = len(seq)
                probes = deterministic_loo_positions(seq_i, L, n_probes=n_loo_probes, eval_seed=eval_seed + 200)
                hom_toks = hom_enc_map[seq_i]
                base_q = query_enc_map[seq_i]
                site_bits: list[float] = []
                z_chunks: list[np.ndarray] = []
                y_chunks: list[np.ndarray] = []
                for start in range(0, len(probes), bs):
                    chunk = probes[start : start + bs]
                    packed_chunk: list[list[list[int]]] = []
                    for p in chunk:
                        qt = list(base_q)
                        qt[2 + int(p)] = self.mask_id
                        packed_chunk.append([*hom_toks, qt])
                    inp, w_pos, g_pos, s_ids, q_offsets = prepare_e1_multiseq_batch(
                        packed_chunk, pad_id=self.pad_id, device=dev
                    )
                    logits = self.model(
                        input_ids=inp,
                        within_seq_position_ids=w_pos,
                        global_position_ids=g_pos,
                        sequence_ids=s_ids,
                    ).logits.float()
                    rows_idx = torch.arange(len(chunk), device=dev)
                    cols_idx = torch.as_tensor(
                        [q_offsets[r_i] + int(p) for r_i, p in enumerate(chunk)], dtype=torch.long, device=dev
                    )
                    z20 = aa20_restricted_logits(logits[rows_idx, cols_idx, :], aa20_t)
                    y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in chunk], dtype=np.int64)
                    y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                    ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                    site_bits.extend(ce_bits.detach().cpu().tolist())
                    z_chunks.append(z20.detach().cpu().numpy())
                    y_chunks.append(y_np)
                loo_local_pairs.append(
                    (
                        seq_i,
                        (
                            float(np.mean(site_bits)),
                            np.concatenate(z_chunks, axis=0),
                            np.concatenate(y_chunks, axis=0),
                            int(len(probes)),
                        ),
                    )
                )

        loo_gathered = gather_indexed_objects(loo_local_pairs, is_distributed=eff_ctx.is_distributed)
        loo_res: dict[str, Any] | None = None
        if eff_ctx.is_rank0:
            loo_bits: list[float] = []
            loo_z_seq: list[np.ndarray] = []
            loo_y_seq: list[np.ndarray] = []
            loo_cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 37)
            for seq_i, (bit_i, z_cat, y_cat, n_p_i) in loo_gathered:
                L = seq_lens[seq_i]
                loo_bits.append(bit_i)
                loo_z_seq.append(z_cat)
                loo_y_seq.append(y_cat)
                w_seq = np.full(len(y_cat), float(L) / float(n_p_i), dtype=np.float64)
                loo_cal.add(z_cat, y_cat, weights=w_seq)
            zl, yl, wl = loo_cal.finalize()
            loo_res = _summarize_seq_bits(
                loo_bits,
                seq_lens,
                logits_20=zl,
                targets_20=yl,
                weights=wl,
                records=records,
                per_seq_z20=loo_z_seq,
                per_seq_y20=loo_y_seq,
                transferred_temperature=aa20_temps.get("loo"),
                readout_protocol="loo_aa20",
                seed_tag=f"{self.model_id}:{seed_prefix}:loo",
            )
            loo_res["n_probes_per_seq"] = int(n_loo_probes)
        loo_res = broadcast_object_from_rank0(loo_res, is_distributed=eff_ctx.is_distributed)
        return {
            "mlm_15": _run_mask_mode("mlm_15", int(n_mlm15_draws)),
            "loo": loo_res,
            "mdm_16": _run_mask_mode("mdm_16", int(n_mdm_strata)),
        }

    def evaluate_homolog_records(
        self,
        records: Sequence[Any],
        homologs_per_record: Sequence[Sequence[str]],
        *,
        k_homologs: int | None = None,
        batch_size: int = 8,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        include_shuffled_control: bool = True,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate paired 0-homolog vs K-homolog (default K=4) + shuffled-homolog control ($b_{\\mathrm{ext}}(Z_{\\mathrm{hom}})$)."""
        if len(records) != len(homologs_per_record):
            raise ValueError(f"records ({len(records)}) != homologs_per_record ({len(homologs_per_record)})")
        ctx = resolve_eval_dist_context(rank, world_size)
        eff_k = self.default_k_homologs if k_homologs is None else int(k_homologs)
        seqs = [str(r.sequence if hasattr(r, "sequence") else r["sequence"]) for r in records]
        empty_homs: list[list[str]] = [[] for _ in seqs]

        uncond = self._eval_e1_homolog_arm(
            records,
            seqs,
            empty_homs,
            k_homologs=0,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            seed_prefix="homolog_k0",
            ctx=ctx,
        )
        cond = self._eval_e1_homolog_arm(
            records,
            seqs,
            homologs_per_record,
            k_homologs=eff_k,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            seed_prefix=f"homolog_k{eff_k}",
            ctx=ctx,
        )
        shuf_res: dict[str, Any] | None = None
        if include_shuffled_control and eff_k > 0 and len(records) > 0:
            shuf_homs = _permute_homolog_sequences(homologs_per_record, eval_seed + 888)
            shuf_res = self._eval_e1_homolog_arm(
                records,
                seqs,
                shuf_homs,
                k_homologs=eff_k,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                seed_prefix=f"homolog_shuf_k{eff_k}",
                ctx=ctx,
            )

        out: dict[str, Any] | None = None
        if ctx.is_rank0:
            def _paired_b_ext(c_map: Mapping[str, Any], b_map: Mapping[str, Any], label: str) -> dict[str, Any]:
                res_m: dict[str, Any] = {}
                for r_key in ("mlm_15", "loo", "mdm_16"):
                    cn = c_map[r_key]
                    bn = b_map[r_key]
                    if "_seq_raw_total_bits" in cn and "_seq_raw_total_bits" in bn:
                        res_m[r_key] = compute_paired_b_ext_with_bootstrap(
                            records,
                            cn["_seq_raw_total_bits"],
                            bn["_seq_raw_total_bits"],
                            cn["_seq_weights"],
                            conditioned_cal_seq_bits=cn.get("_seq_cal_total_bits"),
                            baseline_cal_seq_bits=bn.get("_seq_cal_total_bits"),
                            seed_tag=f"{self.model_id}:{label}:{r_key}",
                        )
                    else:
                        res_m[r_key] = compute_multitrack_b_ext(cn["bits_per_res"], h_unconditioned=bn["bits_per_res"])
                return res_m

            b_vs_empty = _paired_b_ext(cond, uncond, f"hom_k{eff_k}_vs_empty")
            out = {
                "k_homologs": int(eff_k),
                "unconditioned_null_Z": uncond,
                "conditioned_homolog": cond,
                "b_ext": b_vs_empty,
                "b_ext_vs_empty": b_vs_empty,
            }
            if shuf_res is not None:
                out["shuffled_homolog"] = shuf_res
                out["b_ext_vs_shuffled"] = _paired_b_ext(cond, shuf_res, f"hom_k{eff_k}_vs_shuf")
        return broadcast_object_from_rank0(out, is_distributed=ctx.is_distributed)

    def evaluate_msa_panel(
        self,
        msa_records: Sequence[Any],
        *,
        batch_size: int = 8,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
    ) -> dict[str, Any]:
        del max_calibration_positions
        homs = [list(getattr(r, "homolog_aligned", None) or getattr(r, "homologs", ())) for r in msa_records]
        return self.evaluate_homolog_records(
            msa_records,
            homs,
            k_homologs=self.default_k_homologs,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            eval_seed=eval_seed,
        )


def _load_profluent_e1_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> ProfluentE1OpenEvaluator:
    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    if str(device).startswith("cpu") and torch_dt == torch.float16:
        dtype_name, torch_dt = "float32", torch.float32
    cfg = _read_config_json(ckpt_dir)
    raw_sd = _load_raw_state_dict_from_dir(ckpt_dir)
    # _load_raw_state_dict_from_dir strips leading "model." wrapper prefixes; restore "model." on backbone keys!
    restored_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith(("embed_tokens.", "embed_seq_id.", "layers.", "norm.")):
            restored_sd["model." + k] = v
        else:
            restored_sd[k] = v
    model = ProfluentE1ForMaskedLM.from_config_dict(cfg)
    model.load_state_dict(restored_sd, strict=True)
    model = model.to(device=device, dtype=torch_dt).eval()
    model.requires_grad_(False)
    del raw_sd, restored_sd

    vocab = dict(PROFLUENT_E1_VOCAB)
    tok_json = ckpt_dir / "tokenizer.json"
    if tok_json.is_file():
        try:
            tok_data = json.loads(tok_json.read_text(encoding="utf-8"))
            loaded_v = (tok_data.get("model") or {}).get("vocab")
            if isinstance(loaded_v, Mapping) and len(loaded_v) >= 25:
                vocab = {str(k): int(v) for k, v in loaded_v.items()}
        except Exception:
            pass
    raw_max_ctx = cfg.get("max_position_embeddings", 8192)
    eff_max_ctx = int(raw_max_ctx) if (raw_max_ctx is not None and int(raw_max_ctx) >= 64) else 8192
    return ProfluentE1OpenEvaluator(
        model_id=model_spec,
        model=model,
        vocab=vocab,
        max_residues=1024,
        max_context_tokens=min(eff_max_ctx, 8192),
        device=device,
        dtype=dtype_name,
        extra_metadata={
            "checkpoint_dir": str(ckpt_dir),
            "backend": "pure_pytorch_sdpa",
        },
    )


# --- 3. ProSST (ProSST-2048 & ProSST-Foldseek) + Pure-PyTorch GVP Structure Quantizer ---


def _prosst_norm_no_nan(
    x: torch.Tensor,
    axis: int = -1,
    keepdims: bool = False,
    eps: float = 1e-8,
    sqrt: bool = True,
) -> torch.Tensor:
    out = torch.clamp(torch.sum(torch.square(x), dim=axis, keepdim=keepdims), min=eps)
    return torch.sqrt(out) if sqrt else out


def _prosst_tuple_sum(*args: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        sum(a[0] for a in args),  # type: ignore[return-value]
        sum(a[1] for a in args),  # type: ignore[return-value]
    )


def _prosst_tuple_cat(*args: tuple[torch.Tensor, torch.Tensor], dim: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    dim %= len(args[0][0].shape)
    s_args, v_args = zip(*args)
    return torch.cat(list(s_args), dim=dim), torch.cat(list(v_args), dim=dim)


def _prosst_merge(s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    v_flat = torch.reshape(v, v.shape[:-2] + (3 * v.shape[-2],))
    return torch.cat([s, v_flat], dim=-1)


def _prosst_split(x: torch.Tensor, nv: int) -> tuple[torch.Tensor, torch.Tensor]:
    v = torch.reshape(x[..., -3 * nv :], x.shape[:-1] + (nv, 3))
    s = x[..., : -3 * nv]
    return s, v


class _ProSSTGVP(nn.Module):
    """Pure-PyTorch GVP matching ``prosst.structure.encoder.layer.GVP`` state_dict keys (``AE.pt``)."""

    def __init__(
        self,
        in_dims: tuple[int, int],
        out_dims: tuple[int, int],
        h_dim: int | None = None,
        activations: tuple[Any, Any] = (F.relu, torch.sigmoid),
        vector_gate: bool = False,
    ) -> None:
        super().__init__()
        self.si, self.vi = int(in_dims[0]), int(in_dims[1])
        self.so, self.vo = int(out_dims[0]), int(out_dims[1])
        self.vector_gate = bool(vector_gate)
        if self.vi:
            self.h_dim = int(h_dim) if h_dim is not None else max(self.vi, self.vo)
            self.wh = nn.Linear(self.vi, self.h_dim, bias=False)
            self.ws = nn.Linear(self.h_dim + self.si, self.so)
            if self.vo:
                self.wv = nn.Linear(self.h_dim, self.vo, bias=False)
                if self.vector_gate:
                    self.wsv = nn.Linear(self.so, self.vo)
        else:
            self.ws = nn.Linear(self.si, self.so)
        self.scalar_act, self.vector_act = activations
        self.dummy_param = nn.Parameter(torch.empty(0))

    def forward(self, x: Any) -> Any:
        if self.vi:
            s, v = x
            v_t = torch.transpose(v, -1, -2)
            vh = self.wh(v_t)
            vn = _prosst_norm_no_nan(vh, axis=-2)
            s = self.ws(torch.cat([s, vn], dim=-1))
            if self.vo:
                v_out = torch.transpose(self.wv(vh), -1, -2)
                if self.vector_gate:
                    gate = self.wsv(self.vector_act(s)) if self.vector_act is not None else self.wsv(s)
                    v_out = v_out * torch.sigmoid(gate).unsqueeze(-1)
                elif self.vector_act is not None:
                    v_out = v_out * self.vector_act(_prosst_norm_no_nan(v_out, axis=-1, keepdims=True))
        else:
            s = self.ws(x)
            if self.vo:
                v_out = torch.zeros(s.shape[0], self.vo, 3, device=s.device, dtype=s.dtype)
        if self.scalar_act is not None:
            s = self.scalar_act(s)
        return (s, v_out) if self.vo else s


class _ProSSTVDropout(nn.Module):
    def __init__(self, drop_rate: float) -> None:
        super().__init__()
        self.drop_rate = float(drop_rate)
        self.dummy_param = nn.Parameter(torch.empty(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _ProSSTDropout(nn.Module):
    def __init__(self, drop_rate: float) -> None:
        super().__init__()
        self.sdropout = nn.Dropout(float(drop_rate))
        self.vdropout = _ProSSTVDropout(float(drop_rate))

    def forward(self, x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return self.sdropout(x)
        s, v = x
        return self.sdropout(s), self.vdropout(v)


class _ProSSTLayerNorm(nn.Module):
    def __init__(self, dims: tuple[int, int]) -> None:
        super().__init__()
        self.s, self.v = int(dims[0]), int(dims[1])
        self.scalar_norm = nn.LayerNorm(self.s)

    def forward(self, x: Any) -> Any:
        if not self.v:
            return self.scalar_norm(x)
        s, v = x
        vn = _prosst_norm_no_nan(v, axis=-1, keepdims=True, sqrt=False)
        vn = torch.sqrt(torch.mean(vn, dim=-2, keepdim=True))
        return self.scalar_norm(s), v / vn


class _ProSSTGVPConv(nn.Module):
    """Pure-PyTorch mean-aggregating GVP message passing without ``torch_geometric``."""

    def __init__(
        self,
        in_dims: tuple[int, int],
        out_dims: tuple[int, int],
        edge_dims: tuple[int, int],
        n_layers: int = 3,
        activations: tuple[Any, Any] = (F.relu, torch.sigmoid),
        vector_gate: bool = False,
    ) -> None:
        super().__init__()
        self.si, self.vi = int(in_dims[0]), int(in_dims[1])
        self.so, self.vo = int(out_dims[0]), int(out_dims[1])
        self.se, self.ve = int(edge_dims[0]), int(edge_dims[1])
        mods: list[nn.Module] = []
        in_cat = (2 * self.si + self.se, 2 * self.vi + self.ve)
        if n_layers == 1:
            mods.append(_ProSSTGVP(in_cat, out_dims, activations=(None, None), vector_gate=vector_gate))
        else:
            mods.append(_ProSSTGVP(in_cat, out_dims, activations=activations, vector_gate=vector_gate))
            for _ in range(n_layers - 2):
                mods.append(_ProSSTGVP(out_dims, out_dims, activations=activations, vector_gate=vector_gate))
            mods.append(_ProSSTGVP(out_dims, out_dims, activations=(None, None), vector_gate=vector_gate))
        self.message_func = nn.Sequential(*mods)

    def forward(
        self,
        x: tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        edge_attr: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_s, x_v = x
        n_items = int(x_s.shape[0])
        out_width = self.so + 3 * self.vo
        if edge_index.numel() == 0:
            agg = torch.zeros((n_items, out_width), device=x_s.device, dtype=x_s.dtype)
            return _prosst_split(agg, self.vo)
        src_j = edge_index[0]
        dst_i = edge_index[1]
        msg_in = _prosst_tuple_cat((x_s[src_j], x_v[src_j]), edge_attr, (x_s[dst_i], x_v[dst_i]))
        msg_merged = _prosst_merge(*self.message_func(msg_in))
        agg = torch.zeros((n_items, out_width), device=msg_merged.device, dtype=msg_merged.dtype)
        agg.index_add_(0, dst_i, msg_merged)
        deg = torch.zeros((n_items, 1), device=msg_merged.device, dtype=msg_merged.dtype)
        deg.index_add_(0, dst_i, torch.ones((dst_i.shape[0], 1), device=msg_merged.device, dtype=msg_merged.dtype))
        agg = agg / deg.clamp_min(1.0)
        return _prosst_split(agg, self.vo)


class _ProSSTGVPConvLayer(nn.Module):
    def __init__(
        self,
        item_dims: tuple[int, int],
        edge_dims: tuple[int, int],
        n_message: int = 3,
        n_feedforward: int = 2,
        drop_rate: float = 0.1,
        activations: tuple[Any, Any] = (F.relu, torch.sigmoid),
        vector_gate: bool = False,
    ) -> None:
        super().__init__()
        self.conv = _ProSSTGVPConv(
            item_dims, item_dims, edge_dims, n_layers=n_message, activations=activations, vector_gate=vector_gate
        )
        self.norm = nn.ModuleList([_ProSSTLayerNorm(item_dims) for _ in range(2)])
        self.dropout = nn.ModuleList([_ProSSTDropout(drop_rate) for _ in range(2)])
        ff_mods: list[nn.Module] = []
        if n_feedforward == 1:
            ff_mods.append(_ProSSTGVP(item_dims, item_dims, activations=(None, None), vector_gate=vector_gate))
        else:
            hid_dims = (4 * item_dims[0], 2 * item_dims[1])
            ff_mods.append(_ProSSTGVP(item_dims, hid_dims, activations=activations, vector_gate=vector_gate))
            for _ in range(n_feedforward - 2):
                ff_mods.append(_ProSSTGVP(hid_dims, hid_dims, activations=activations, vector_gate=vector_gate))
            ff_mods.append(_ProSSTGVP(hid_dims, item_dims, activations=(None, None), vector_gate=vector_gate))
        self.ff_func = nn.Sequential(*ff_mods)

    def forward(
        self,
        x: tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        edge_attr: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dh = self.conv(x, edge_index, edge_attr)
        x = self.norm[0](_prosst_tuple_sum(x, self.dropout[0](dh)))
        dh = self.ff_func(x)
        return self.norm[1](_prosst_tuple_sum(x, self.dropout[1](dh)))


class _ProSSTAutoGraphEncoder(nn.Module):
    """Exact ``AutoGraphEncoder`` matching ``prosst/structure/static/AE.pt``."""

    def __init__(
        self,
        item_in_dim: tuple[int, int] = (20, 3),
        item_h_dim: tuple[int, int] = (256, 32),
        edge_in_dim: tuple[int, int] = (32, 1),
        edge_h_dim: tuple[int, int] = (64, 2),
        num_layers: int = 6,
        drop_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.W_v = nn.Sequential(
            _ProSSTLayerNorm(item_in_dim),
            _ProSSTGVP(item_in_dim, item_h_dim, activations=(None, None)),
        )
        self.W_e = nn.Sequential(
            _ProSSTLayerNorm(edge_in_dim),
            _ProSSTGVP(edge_in_dim, edge_h_dim, activations=(None, None)),
        )
        self.layers = nn.ModuleList(
            [_ProSSTGVPConvLayer(item_h_dim, edge_h_dim, drop_rate=drop_rate) for _ in range(int(num_layers))]
        )
        ns = int(item_h_dim[0])
        self.W_out = nn.Sequential(
            _ProSSTLayerNorm(item_h_dim),
            _ProSSTGVP(item_h_dim, (ns, 0)),
        )
        self.dense = nn.Sequential(
            nn.Linear(ns, 2 * ns),
            nn.ReLU(inplace=True),
            nn.Dropout(p=drop_rate),
            nn.Linear(2 * ns, int(item_in_dim[0])),
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def get_embedding(
        self,
        h_v: tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        h_e: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        hv = self.W_v(h_v)
        he = self.W_e(h_e)
        for layer in self.layers:
            hv = layer(hv, edge_index, he)
        return self.W_out(hv)


def _prosst_normalize_vec(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return torch.nan_to_num(torch.div(tensor, torch.norm(tensor, dim=dim, keepdim=True)))


def _prosst_rbf(dist: torch.Tensor, d_min: float = 0.0, d_max: float = 20.0, d_count: int = 16) -> torch.Tensor:
    d_mu = torch.linspace(d_min, d_max, d_count, device=dist.device, dtype=dist.dtype).view(1, -1)
    d_sigma = (d_max - d_min) / float(d_count)
    return torch.exp(-(((dist.unsqueeze(-1) - d_mu) / d_sigma) ** 2))


def _prosst_positional_embeddings(edge_index: torch.Tensor, num_embeddings: int = 16) -> torch.Tensor:
    d = (edge_index[0] - edge_index[1]).to(torch.float32)
    freq = torch.exp(
        torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=edge_index.device)
        * -(math.log(10000.0) / float(num_embeddings))
    )
    angles = d.unsqueeze(-1) * freq
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


class ProSSTStructureQuantizer:
    """Pure-PyTorch ``(L, 4, 3)`` ``[N, CA, C, O]`` -> ``0..(K-1)`` ProSST structure token quantizer."""

    def __init__(
        self,
        encoder: _ProSSTAutoGraphEncoder,
        centroids: torch.Tensor,
        *,
        max_distance: float = 10.0,
        max_subgraph_neighbors: int = 40,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.encoder = encoder.to(self.device).eval()
        self.encoder.requires_grad_(False)
        self.centroids = centroids.detach().to(device=self.device, dtype=torch.float32)
        self.vocab_size = int(self.centroids.shape[0])
        self.max_distance = float(max_distance)
        self.max_subgraph_neighbors = int(max_subgraph_neighbors)

    @classmethod
    def from_files(
        cls,
        ae_pt_path: Path | str,
        centroids_path: Path | str,
        *,
        device: str = "cpu",
        num_layers: int = 6,
        item_h_dim: tuple[int, int] = (256, 32),
        edge_h_dim: tuple[int, int] = (64, 2),
    ) -> "ProSSTStructureQuantizer":
        ae_sd = torch.load(str(ae_pt_path), map_location="cpu")
        if isinstance(ae_sd, Mapping) and "W_v.1.ws.weight" in ae_sd:
            inferred_ns = int(ae_sd["W_v.1.ws.weight"].shape[0])
            inferred_nv = int(ae_sd["W_v.1.wv.weight"].shape[0])
            inferred_es = int(ae_sd["W_e.1.ws.weight"].shape[0])
            inferred_ev = int(ae_sd["W_e.1.wv.weight"].shape[0])
            layer_ids = [
                int(k.split(".")[1])
                for k in ae_sd
                if k.startswith("layers.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
            ]
            inferred_L = max(layer_ids) + 1 if layer_ids else num_layers
            item_h_dim = (inferred_ns, inferred_nv)
            edge_h_dim = (inferred_es, inferred_ev)
            num_layers = inferred_L
        enc = _ProSSTAutoGraphEncoder(
            item_in_dim=(20, 3),
            item_h_dim=item_h_dim,
            edge_in_dim=(32, 1),
            edge_h_dim=edge_h_dim,
            num_layers=num_layers,
        )
        enc.load_state_dict(ae_sd, strict=True)

        c_path = Path(centroids_path)
        if c_path.suffix == ".npy":
            cent_np = np.load(c_path)
            centroids = torch.as_tensor(cent_np, dtype=torch.float32)
        elif c_path.suffix in (".pt", ".pth"):
            loaded_c = torch.load(str(c_path), map_location="cpu")
            centroids = (
                loaded_c["cluster_centers_"] if isinstance(loaded_c, Mapping) else torch.as_tensor(loaded_c)
            ).to(torch.float32)
        else:
            import joblib

            km = joblib.load(str(c_path))
            centers = getattr(km, "cluster_centers_", km)
            centroids = torch.as_tensor(np.asarray(centers), dtype=torch.float32)
        return cls(enc, centroids, device=device)

    @torch.no_grad()
    def quantize_coords(self, coords_ncaco: np.ndarray | torch.Tensor) -> list[int]:
        """Quantize ``(L, 4, 3)`` ``[N, CA, C, O]`` coordinates into ``L`` ProSST structure codes ``0..(K-1)``."""
        coords = (
            coords_ncaco.detach().to(device="cpu", dtype=torch.float32)
            if isinstance(coords_ncaco, torch.Tensor)
            else torch.as_tensor(coords_ncaco, dtype=torch.float32)
        )
        if coords.ndim != 3 or coords.shape[1] < 3 or coords.shape[2] != 3:
            raise ValueError(f"ProSSTStructureQuantizer expects (L, 4, 3) coords, got {tuple(coords.shape)}")
        seqlen = int(coords.shape[0])
        if seqlen == 0:
            return []

        valid_mask = torch.isfinite(coords.sum(dim=(1, 2)))
        clean_coords = coords.clone()
        clean_coords[~valid_mask] = float("inf")
        ca = clean_coords[:, 1, :]  # (L, 3)

        # Orientations & virtual sidechain unit vectors matching prosst/structure/build_graph.py
        fwd = _prosst_normalize_vec(ca[1:] - ca[:-1])
        bwd = _prosst_normalize_vec(ca[:-1] - ca[1:])
        fwd = F.pad(fwd, (0, 0, 0, 1))
        bwd = F.pad(bwd, (0, 0, 1, 0))
        orientations = torch.cat([fwd.unsqueeze(-2), bwd.unsqueeze(-2)], dim=-2)

        n_atom, origin, c_atom = clean_coords[:, 0], clean_coords[:, 1], clean_coords[:, 2]
        c_vec = _prosst_normalize_vec(c_atom - origin)
        n_vec = _prosst_normalize_vec(n_atom - origin)
        bisector = _prosst_normalize_vec(c_vec + n_vec)
        perp = _prosst_normalize_vec(torch.linalg.cross(c_vec, n_vec, dim=-1))
        sidechain = -bisector * math.sqrt(1.0 / 3.0) - perp * math.sqrt(2.0 / 3.0)
        full_v = torch.nan_to_num(torch.cat([orientations, sidechain.unsqueeze(-2)], dim=-2))  # (L, 3, 3)

        ca_np = ca.numpy()
        diff = ca_np[:, None, :] - ca_np[None, :, :]
        dist_mat = np.linalg.norm(diff, axis=-1)
        dist_mat[~np.isfinite(dist_mat)] = np.inf

        # Precompute full-graph edge features keyed by (u, v) for < max_distance
        src_all, dst_all = np.nonzero((dist_mat < self.max_distance) & (~np.eye(seqlen, dtype=bool)))
        edge_idx_all = torch.as_tensor(np.stack([src_all, dst_all], axis=0), dtype=torch.long)
        if edge_idx_all.shape[1] > 0:
            pos_emb = _prosst_positional_embeddings(edge_idx_all)
            e_vec = ca[edge_idx_all[0]] - ca[edge_idx_all[1]]
            rbf = _prosst_rbf(e_vec.norm(dim=-1), d_count=16)
            full_edge_s = torch.nan_to_num(torch.cat([rbf, pos_emb], dim=-1))
            full_edge_v = torch.nan_to_num(_prosst_normalize_vec(e_vec).unsqueeze(-2))
        else:
            full_edge_s = torch.zeros((0, 32), dtype=torch.float32)
            full_edge_v = torch.zeros((0, 1, 3), dtype=torch.float32)
        edge_lookup: dict[tuple[int, int], int] = {
            (int(u), int(v)): idx for idx, (u, v) in enumerate(zip(src_all.tolist(), dst_all.tolist()))
        }

        # Build L anchor subgraphs (k <= 40 within 10 A) and pack into one batched disjoint graph
        k_cap = min(50, seqlen)
        sorted_nbrs = np.argsort(dist_mat, axis=1)[:, :k_cap]
        batch_v_list: list[torch.Tensor] = []
        batch_es_list: list[torch.Tensor] = []
        batch_ev_list: list[torch.Tensor] = []
        batch_eidx_list: list[torch.Tensor] = []
        batch_assign_list: list[torch.Tensor] = []
        v_offset = 0

        for anchor in range(seqlen):
            cand = [int(j) for j in sorted_nbrs[anchor] if dist_mat[anchor, int(j)] < self.max_distance]
            if not cand:
                cand = [anchor]
            nbrs = sorted(cand[: self.max_subgraph_neighbors])
            m_sub = len(nbrs)
            nbr_t = torch.as_tensor(nbrs, dtype=torch.long)
            batch_v_list.append(full_v[nbr_t])
            batch_assign_list.append(torch.full((m_sub,), anchor, dtype=torch.long))

            sub_src: list[int] = []
            sub_dst: list[int] = []
            feat_ids: list[int] = []
            for loc_u, orig_u in enumerate(nbrs):
                for loc_v, orig_v in enumerate(nbrs):
                    if loc_u == loc_v:
                        continue
                    e_id = edge_lookup.get((orig_u, orig_v))
                    if e_id is not None:
                        sub_src.append(v_offset + loc_u)
                        sub_dst.append(v_offset + loc_v)
                        feat_ids.append(e_id)
            if feat_ids:
                f_idx_t = torch.as_tensor(feat_ids, dtype=torch.long)
                batch_eidx_list.append(torch.as_tensor([sub_src, sub_dst], dtype=torch.long))
                batch_es_list.append(full_edge_s[f_idx_t])
                batch_ev_list.append(full_edge_v[f_idx_t])
            v_offset += m_sub

        tot_v = v_offset
        b_node_s = torch.zeros((tot_v, 20), dtype=torch.float32, device=self.device)
        b_node_v = torch.cat(batch_v_list, dim=0).to(self.device)
        b_assign = torch.cat(batch_assign_list, dim=0).to(self.device)
        if batch_eidx_list:
            b_edge_index = torch.cat(batch_eidx_list, dim=1).to(self.device)
            b_edge_s = torch.cat(batch_es_list, dim=0).to(self.device)
            b_edge_v = torch.cat(batch_ev_list, dim=0).to(self.device)
        else:
            b_edge_index = torch.zeros((2, 0), dtype=torch.long, device=self.device)
            b_edge_s = torch.zeros((0, 32), dtype=torch.float32, device=self.device)
            b_edge_v = torch.zeros((0, 1, 3), dtype=torch.float32, device=self.device)

        emb_v = self.encoder.get_embedding((b_node_s, b_node_v), b_edge_index, (b_edge_s, b_edge_v))
        graph_emb = torch.zeros((seqlen, emb_v.shape[-1]), dtype=torch.float32, device=self.device)
        graph_emb.index_add_(0, b_assign, emb_v.float())
        counts = torch.zeros((seqlen, 1), dtype=torch.float32, device=self.device)
        counts.index_add_(0, b_assign, torch.ones((tot_v, 1), dtype=torch.float32, device=self.device))
        norm_emb = F.normalize(graph_emb / counts.clamp_min(1.0), p=2, dim=-1)
        labels = torch.cdist(norm_emb, self.centroids).argmin(dim=-1)
        return [int(x) for x in labels.detach().cpu().tolist()]


class ProSSTOpenEvaluator(OpenModelAuditEvaluator):
    """Evaluates ProSST-2048 & ProSST-Foldseek in Pure-Sequence Mode ($Z=\\varnothing$) and 3D-Conditioned Mode ($Z_{\\mathrm{3D}}$)."""

    # Canonical ProSST 25-token vocabulary: 0:<pad>, 1:<cls>, 2:<eos>, 3..22:AA20 (alphabetical!), 23:<unk>, 24:<mask>
    PAD_ID: int = 0
    CLS_ID: int = 1
    EOS_ID: int = 2
    UNK_ID: int = 23
    MASK_ID: int = 24
    AA20_IDS: tuple[int, ...] = tuple(range(3, 23))

    def __init__(
        self,
        *,
        model_id: str,
        model: nn.Module,
        structure_mode: str = "gvp_2048",  # "gvp_2048" | "foldseek_3di"
        quantizer: ProSSTStructureQuantizer | None = None,
        ss_vocab_size: int = 2051,
        max_residues: int = 1022,
        device: str = "cpu",
        dtype: str = "float32",
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if structure_mode not in ("gvp_2048", "foldseek_3di"):
            raise ValueError(f"Unsupported ProSST structure_mode={structure_mode!r}")
        has_3d = structure_mode == "foldseek_3di" or quantizer is not None
        pcounts = count_model_parameters(model)
        super().__init__(
            model_id=model_id,
            family_kind="mlm",
            primary_readout="mlm_15",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=pcounts["n_non_embedding_params_active"],
            device=device,
            dtype=dtype,
            supports_sequence_splits=True,
            supports_3d_panel=has_3d,
            supports_3d_ablation=has_3d,
            extra_metadata={
                "architecture": "prosst",
                "structure_mode": structure_mode,
                "ss_vocab_size": int(ss_vocab_size),
                "has_gvp_quantizer": quantizer is not None,
                **(dict(extra_metadata) if extra_metadata else {}),
            },
        )
        self.model = model
        self.structure_mode = structure_mode
        self.quantizer = quantizer
        self.ss_vocab_size = int(ss_vocab_size)
        self.max_residues = int(max_residues)
        self.aa20_ids = list(self.AA20_IDS)
        self.aa20_ids_t = torch.as_tensor(self.aa20_ids, dtype=torch.long, device=self._runtime_device())
        self.aa_to_id = {aa: idx + 3 for idx, aa in enumerate(AA20)}

    def encode_sequence_ids(self, seq: str) -> list[int]:
        s = seq[: self.max_residues]
        return [self.CLS_ID, *[self.aa_to_id.get(ch, self.UNK_ID) for ch in s], self.EOS_ID]

    def encode_structure_ids(
        self,
        seq_len: int,
        *,
        coords: np.ndarray | None = None,
        three_di_seq: str | None = None,
        precomputed_codes: Sequence[int] | None = None,
    ) -> list[int]:
        """Return ``[1, *shifted_ss_tokens, 2]`` (or ``[1, 0, ..., 0, 2]`` when ``Z = None``)."""
        eff_len = min(int(seq_len), self.max_residues)
        if precomputed_codes is not None:
            shifted = [min(max(int(c) + 3, 3), self.ss_vocab_size - 1) for c in list(precomputed_codes)[:eff_len]]
            return [self.CLS_ID, *shifted, self.EOS_ID]
        if self.structure_mode == "foldseek_3di":
            if three_di_seq is None:
                return [self.CLS_ID, *([self.PAD_ID] * eff_len), self.EOS_ID]
            s3 = three_di_seq[:eff_len].upper()
            shifted = [self.aa_to_id.get(ch, self.PAD_ID) for ch in s3]
            return [self.CLS_ID, *shifted, self.EOS_ID]
        if coords is None:
            return [self.CLS_ID, *([self.PAD_ID] * eff_len), self.EOS_ID]
        if self.quantizer is None:
            raise RuntimeError(
                f"{self.model_id}: ProSST-2048 3D conditioning requires quantizer/AE.pt and quantizer/2048.joblib"
            )
        codes = self.quantizer.quantize_coords(coords[:eff_len])
        shifted = [min(max(int(c) + 3, 3), self.ss_vocab_size - 1) for c in codes]
        return [self.CLS_ID, *shifted, self.EOS_ID]

    def _forward_prosst(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ss_input_ids: torch.Tensor,
        *,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
    ) -> Any:
        # Always pass explicit token_type_ids=zeros to work around unregistered position_ids in ProSSTEmbeddings!
        tok_type = torch.zeros_like(input_ids)
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "ss_input_ids": ss_input_ids,
            "token_type_ids": tok_type,
        }
        if output_hidden_states:
            kwargs["output_hidden_states"] = True
        if output_attentions:
            kwargs["output_attentions"] = True
        return self.model(**kwargs)

    @torch.no_grad()
    def _eval_prosst_arm(
        self,
        records: Sequence[Any],
        seqs: Sequence[str],
        ss_ids_per_record: Sequence[list[int]],
        *,
        batch_size: int,
        n_mlm15_draws: int,
        n_loo_probes: int,
        n_mdm_strata: int,
        eval_seed: int,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        logit_fusion_fn: Any | None = None,
        seed_prefix: str = "prosst",
        ctx: EvalDistContext | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not seqs:
            return {
                "mlm_15": _summarize_seq_bits([], []),
                "loo": _summarize_seq_bits([], []),
                "mdm_16": _summarize_seq_bits([], []),
            }
        eff_ctx = resolve_eval_dist_context() if ctx is None else ctx
        dev = self._runtime_device()
        aa20_t = self.aa20_ids_t.to(dev)
        bs = max(1, int(batch_size))
        trunc_seqs = [s[: self.max_residues] for s in seqs]
        seq_lens = [len(s) for s in trunc_seqs]
        encoded_seq = [self.encode_sequence_ids(s) for s in trunc_seqs]
        aa20_temps = (calibration_context or {}).get("aa20_temperatures") or {}
        stratum_temps = (calibration_context or {}).get("mdm_stratum_temperatures")

        canon_batches = build_canonical_batches(len(trunc_seqs), bs)
        my_batches = stripe_canonical_batches(canon_batches, rank=eff_ctx.rank, world_size=eff_ctx.world_size)
        local_mask_ids = sorted({int(k) for cb in my_batches for k in cb.indices})
        local_loo_ids = list(range(eff_ctx.rank, len(trunc_seqs), eff_ctx.world_size))

        def _run_mask_mode(mode: str, n_steps: int) -> dict[str, Any]:
            seq_step_bits: dict[int, list[float]] = {i: [] for i in local_mask_ids}
            seq_z_parts: dict[int, list[np.ndarray]] = {i: [] for i in local_mask_ids}
            seq_y_parts: dict[int, list[np.ndarray]] = {i: [] for i in local_mask_ids}

            with _precision_ctx(str(dev), self.dtype):
                for step in range(n_steps):
                    for cb in my_batches:
                        b_ids = [int(k) for k in cb.indices]
                        max_t = max(len(encoded_seq[i]) for i in b_ids)
                        inp = torch.full((len(b_ids), max_t), self.PAD_ID, dtype=torch.long, device=dev)
                        ss_inp = torch.full((len(b_ids), max_t), self.PAD_ID, dtype=torch.long, device=dev)
                        attn = torch.zeros((len(b_ids), max_t), dtype=torch.long, device=dev)
                        pos_batch: list[np.ndarray] = []

                        for r_i, seq_i in enumerate(b_ids):
                            L = seq_lens[seq_i]
                            if mode == "mlm_15":
                                m = deterministic_fixed_rate_mask(
                                    seq_i, L, draw_idx=step, mask_rate=0.15, eval_seed=eval_seed + 100
                                )
                            else:
                                m, _mc, _u = deterministic_mdm_stratum_mask(
                                    seq_i, L, stratum=step, n_strata=n_steps, eval_seed=eval_seed
                                )
                            pos = np.flatnonzero(m)
                            row_toks = torch.as_tensor(encoded_seq[seq_i], dtype=torch.long, device=dev)
                            if len(pos) > 0:
                                row_toks[1 + torch.as_tensor(pos, dtype=torch.long, device=dev)] = self.MASK_ID
                            row_ss = torch.as_tensor(ss_ids_per_record[seq_i], dtype=torch.long, device=dev)
                            inp[r_i, : len(row_toks)] = row_toks
                            ss_inp[r_i, : len(row_ss)] = row_ss
                            attn[r_i, : len(row_toks)] = 1
                            pos_batch.append(pos)

                        logits = self._forward_prosst(inp, attn, ss_inp).logits.float()
                        for r_i, seq_i in enumerate(b_ids):
                            pos = pos_batch[r_i]
                            tok_idx = torch.as_tensor(1 + pos, dtype=torch.long, device=dev)
                            z20 = aa20_restricted_logits(logits[r_i].index_select(0, tok_idx), aa20_t)
                            if logit_fusion_fn is not None:
                                z20 = logit_fusion_fn(seq_i, pos, z20)
                            y_np = np.asarray([AA20_INDEX[trunc_seqs[seq_i][int(p)]] for p in pos], dtype=np.int64)
                            y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                            ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                            seq_step_bits[seq_i].append(float(ce_bits.mean().item()))
                            seq_z_parts[seq_i].append(z20.detach().cpu().numpy())
                            seq_y_parts[seq_i].append(y_np)

            local_pairs = [
                (seq_i, (seq_step_bits[seq_i], seq_z_parts[seq_i], seq_y_parts[seq_i]))
                for seq_i in local_mask_ids
            ]
            gathered = gather_indexed_objects(local_pairs, is_distributed=eff_ctx.is_distributed)
            res: dict[str, Any] | None = None
            if eff_ctx.is_rank0:
                cal_buf = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 43)
                stratum_weighted_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_res_sum = np.zeros(n_steps, dtype=np.float64)
                stratum_mask_frac_sum = np.zeros(n_steps, dtype=np.float64)
                per_s_cap = max(2048, int(max_calibration_positions) // max(1, n_steps))
                stratum_cal_bufs = (
                    [_CalibrationBuffer(max_positions=per_s_cap, seed=eval_seed + 340 + s) for s in range(n_steps)]
                    if mode == "mdm_16"
                    else None
                )
                final_bits: list[float] = []
                all_z_parts: list[list[np.ndarray]] = []
                all_y_parts: list[list[np.ndarray]] = []
                for seq_i, (s_bits, z_list, y_list) in gathered:
                    L = seq_lens[seq_i]
                    final_bits.append(float(np.mean(s_bits)))
                    all_z_parts.append(z_list)
                    all_y_parts.append(y_list)
                    for step in range(n_steps):
                        h_val = float(s_bits[step])
                        z_np = z_list[step]
                        y_np = y_list[step]
                        if mode == "mdm_16" and stratum_cal_bufs is not None:
                            stratum_weighted_sum[step] += h_val * float(L)
                            stratum_res_sum[step] += float(L)
                            stratum_mask_frac_sum[step] += (float(len(y_np)) / float(L)) * float(L)
                            stratum_cal_bufs[step].add(
                                z_np, y_np, weights=np.full(len(y_np), float(L) / float(len(y_np)), dtype=np.float64)
                            )
                        w_site = np.full(len(y_np), float(L) / float(n_steps * len(y_np)), dtype=np.float64)
                        cal_buf.add(z_np, y_np, weights=w_site)
                z, y, w = cal_buf.finalize()
                res = _summarize_seq_bits(
                    final_bits,
                    seq_lens,
                    logits_20=z,
                    targets_20=y,
                    weights=w,
                    transferred_temperature=aa20_temps.get(mode),
                    readout_protocol=f"{mode}_aa20",
                )
                eff_t = float(res["optimal_temperature"])
                if math.isfinite(eff_t):
                    seq_cal_rates = np.asarray(
                        [
                            float(
                                np.mean(
                                    [
                                        float(per_position_aa20_bits_at_temperature(zk, yk, eff_t).mean())
                                        for zk, yk in zip(all_z_parts[i], all_y_parts[i])
                                    ]
                                )
                            )
                            for i in range(len(trunc_seqs))
                        ],
                        dtype=np.float64,
                    )
                    l_arr = np.asarray(seq_lens, dtype=np.float64)
                    b_arr = np.asarray(final_bits, dtype=np.float64)
                    boot = compute_split_cluster_bootstrap(
                        records,
                        b_arr * l_arr,
                        l_arr,
                        seq_cal_bits=seq_cal_rates * l_arr,
                        seed_tag=f"{self.model_id}:{seed_prefix}:{mode}",
                    )
                    res["n_clusters"] = int(boot["n_clusters"])
                    res["bootstrap"] = {
                        "bits_per_res": boot["bits_per_res"],
                        "calibrated_bits_per_res": boot["calibrated_bits_per_res"],
                        "delta_cal_bits": boot["delta_cal_bits"],
                    }
                    res["_replicates_raw"] = boot["_replicates_raw"]
                    res["_replicates_cal"] = boot["_replicates_cal"]
                    res["_seq_raw_total_bits"] = b_arr * l_arr
                    res["_seq_cal_total_bits"] = seq_cal_rates * l_arr
                    res["_seq_weights"] = l_arr
                if mode == "mdm_16" and stratum_cal_bufs is not None:
                    curve, extra_ood, fitted_t_s = _finalize_mdm_stratum_curve(
                        stratum_weighted_sum,
                        stratum_res_sum,
                        stratum_mask_frac_sum,
                        stratum_cal_buffers=stratum_cal_bufs,
                        transferred_stratum_temperatures=stratum_temps,
                    )
                    res["n_strata"] = int(n_steps)
                    res["stratum_curve"] = curve
                    res.update(extra_ood)
                    res["_stratum_temperatures"] = fitted_t_s
                else:
                    res["n_draws"] = int(n_steps)
            return broadcast_object_from_rank0(res, is_distributed=eff_ctx.is_distributed)

        loo_local_pairs: list[tuple[int, tuple[float, np.ndarray, np.ndarray, int]]] = []
        with _precision_ctx(str(dev), self.dtype):
            for seq_i in local_loo_ids:
                seq = trunc_seqs[seq_i]
                L = len(seq)
                probes = deterministic_loo_positions(seq_i, L, n_probes=n_loo_probes, eval_seed=eval_seed + 200)
                base_row = torch.as_tensor(encoded_seq[seq_i], dtype=torch.long, device=dev)
                ss_row = torch.as_tensor(ss_ids_per_record[seq_i], dtype=torch.long, device=dev)
                site_bits: list[float] = []
                z_chunks: list[np.ndarray] = []
                y_chunks: list[np.ndarray] = []
                for start in range(0, len(probes), bs):
                    chunk = probes[start : start + bs]
                    b_inp = base_row.unsqueeze(0).repeat(len(chunk), 1)
                    b_ss = ss_row.unsqueeze(0).repeat(len(chunk), 1)
                    b_attn = torch.ones_like(b_inp)
                    for r_i, p in enumerate(chunk):
                        b_inp[r_i, 1 + int(p)] = self.MASK_ID
                    logits = self._forward_prosst(b_inp, b_attn, b_ss).logits.float()
                    r_idx = torch.arange(len(chunk), device=dev)
                    c_idx = torch.as_tensor(1 + chunk, dtype=torch.long, device=dev)
                    z20 = aa20_restricted_logits(logits[r_idx, c_idx, :], aa20_t)
                    if logit_fusion_fn is not None:
                        z20 = logit_fusion_fn(seq_i, chunk, z20)
                    y_np = np.asarray([AA20_INDEX[seq[int(p)]] for p in chunk], dtype=np.int64)
                    y_t = torch.as_tensor(y_np, dtype=torch.long, device=dev)
                    ce_bits = F.cross_entropy(z20, y_t, reduction="none").to(torch.float64) / LN2
                    site_bits.extend(ce_bits.detach().cpu().tolist())
                    z_chunks.append(z20.detach().cpu().numpy())
                    y_chunks.append(y_np)
                loo_local_pairs.append(
                    (
                        seq_i,
                        (
                            float(np.mean(site_bits)),
                            np.concatenate(z_chunks, axis=0),
                            np.concatenate(y_chunks, axis=0),
                            int(len(probes)),
                        ),
                    )
                )

        loo_gathered = gather_indexed_objects(loo_local_pairs, is_distributed=eff_ctx.is_distributed)
        loo_res: dict[str, Any] | None = None
        if eff_ctx.is_rank0:
            loo_bits: list[float] = []
            loo_z_seq: list[np.ndarray] = []
            loo_y_seq: list[np.ndarray] = []
            loo_cal = _CalibrationBuffer(max_positions=max_calibration_positions, seed=eval_seed + 53)
            for seq_i, (bit_i, z_cat, y_cat, n_p_i) in loo_gathered:
                L = seq_lens[seq_i]
                loo_bits.append(bit_i)
                loo_z_seq.append(z_cat)
                loo_y_seq.append(y_cat)
                w_seq = np.full(len(y_cat), float(L) / float(n_p_i), dtype=np.float64)
                loo_cal.add(z_cat, y_cat, weights=w_seq)
            zl, yl, wl = loo_cal.finalize()
            loo_res = _summarize_seq_bits(
                loo_bits,
                seq_lens,
                logits_20=zl,
                targets_20=yl,
                weights=wl,
                records=records,
                per_seq_z20=loo_z_seq,
                per_seq_y20=loo_y_seq,
                transferred_temperature=aa20_temps.get("loo"),
                readout_protocol="loo_aa20",
                seed_tag=f"{self.model_id}:{seed_prefix}:loo",
            )
            loo_res["n_probes_per_seq"] = int(n_loo_probes)
        loo_res = broadcast_object_from_rank0(loo_res, is_distributed=eff_ctx.is_distributed)
        return {
            "mlm_15": _run_mask_mode("mlm_15", int(n_mlm15_draws)),
            "loo": loo_res,
            "mdm_16": _run_mask_mode("mdm_16", int(n_mdm_strata)),
        }

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        ctx = resolve_eval_dist_context(rank, world_size)
        seqs = [r.sequence for r in records]
        null_ss = [self.encode_structure_ids(len(s)) for s in seqs]
        return self._eval_prosst_arm(
            records,
            seqs,
            null_ss,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            calibration_context=calibration_context,
            seed_prefix="pure_seq",
            ctx=ctx,
        )

    def _quantize_3d_panel_distributed(
        self,
        records: Sequence[Paired3DRecord],
        coords_by_key: Mapping[str, np.ndarray],
        ctx: EvalDistContext,
    ) -> list[list[int]]:
        """Quantize 3D panel across DDP ranks and gather so every rank shares exact ``ss_input_ids``."""
        local_pairs: list[tuple[int, list[int]]] = []
        for idx in range(ctx.rank, len(records), ctx.world_size):
            r = records[idx]
            ss_ids = self.encode_structure_ids(
                len(r.sequence),
                coords=coords_by_key.get(r.coords_key),
                three_di_seq=r.three_di_seq,
            )
            local_pairs.append((idx, ss_ids))
        gathered = gather_indexed_objects(local_pairs, is_distributed=ctx.is_distributed)
        ordered = [ss for _idx, ss in gathered] if ctx.is_rank0 else None
        return broadcast_object_from_rank0(ordered, is_distributed=ctx.is_distributed)

    @staticmethod
    def _permute_ss_ids(ss_ids_list: Sequence[list[int]], seed: int) -> list[list[int]]:
        rng = np.random.default_rng(int(seed))
        out: list[list[int]] = []
        for ss in ss_ids_list:
            if len(ss) <= 3:
                out.append(list(ss))
                continue
            body = list(ss[1:-1])
            perm = rng.permutation(len(body))
            shuf_body = [body[int(i)] for i in perm]
            if shuf_body == body and len(set(body)) > 1:
                shuf_body = body[1:] + body[:1]
            out.append([ss[0], *shuf_body, ss[-1]])
        return out

    def evaluate_3d_panel(
        self,
        records: Sequence[Paired3DRecord],
        coords_by_key: Mapping[str, np.ndarray],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        seq_reference_bits: float | None = None,
        include_shuffled_control: bool = True,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, Any]:
        del seq_reference_bits
        if not self.supports_3d_panel:
            raise RuntimeError(f"{self.model_id}: 3D panel evaluation unavailable (missing ProSST quantizer)")
        ctx = resolve_eval_dist_context(rank, world_size)
        all_cond_ss = self._quantize_3d_panel_distributed(records, coords_by_key, ctx)
        all_null_ss = [self.encode_structure_ids(len(r.sequence)) for r in records]
        all_shuf_ss = (
            self._permute_ss_ids(all_cond_ss, eval_seed + 777)
            if (include_shuffled_control and len(records) > 0)
            else None
        )

        def _eval_subset(idxs: Sequence[int], scope_tag: str) -> dict[str, Any]:
            sub_recs = [records[i] for i in idxs]
            sub_seqs = [records[i].sequence for i in idxs]
            sub_null = [all_null_ss[i] for i in idxs]
            sub_cond = [all_cond_ss[i] for i in idxs]
            uncond = self._eval_prosst_arm(
                sub_recs, sub_seqs, sub_null, batch_size=batch_size, n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes, n_mdm_strata=n_mdm_strata, eval_seed=eval_seed,
                seed_prefix=f"{scope_tag}:null_Z", ctx=ctx,
            )
            cond = self._eval_prosst_arm(
                sub_recs, sub_seqs, sub_cond, batch_size=batch_size, n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes, n_mdm_strata=n_mdm_strata, eval_seed=eval_seed,
                seed_prefix=f"{scope_tag}:cond_3d", ctx=ctx,
            )
            shuf_res: dict[str, Any] | None = None
            if all_shuf_ss is not None:
                sub_shuf = [all_shuf_ss[i] for i in idxs]
                shuf_res = self._eval_prosst_arm(
                    sub_recs, sub_seqs, sub_shuf, batch_size=batch_size, n_mlm15_draws=n_mlm15_draws,
                    n_loo_probes=n_loo_probes, n_mdm_strata=n_mdm_strata, eval_seed=eval_seed,
                    seed_prefix=f"{scope_tag}:shuf_3d", ctx=ctx,
                )
            out_s: dict[str, Any] | None = None
            if ctx.is_rank0:
                def _paired(c_m: Mapping[str, Any], b_m: Mapping[str, Any], label: str) -> dict[str, Any]:
                    pm: dict[str, Any] = {}
                    for k in ("mlm_15", "loo", "mdm_16"):
                        cn, bn = c_m[k], b_m[k]
                        if "_seq_raw_total_bits" in cn and "_seq_raw_total_bits" in bn:
                            pm[k] = compute_paired_b_ext_with_bootstrap(
                                sub_recs,
                                cn["_seq_raw_total_bits"],
                                bn["_seq_raw_total_bits"],
                                cn["_seq_weights"],
                                conditioned_cal_seq_bits=cn.get("_seq_cal_total_bits"),
                                baseline_cal_seq_bits=bn.get("_seq_cal_total_bits"),
                                seed_tag=f"{self.model_id}:{scope_tag}:{label}:{k}",
                            )
                        else:
                            pm[k] = compute_multitrack_b_ext(cn["bits_per_res"], h_unconditioned=bn["bits_per_res"])
                    return pm

                b_empty = _paired(cond, uncond, "3d_vs_empty")
                out_s = {
                    "unconditioned_null_Z": uncond,
                    "conditioned_3d": cond,
                    "b_ext": b_empty,
                    "b_ext_vs_empty": b_empty,
                }
                if shuf_res is not None:
                    out_s["shuffled_3d"] = shuf_res
                    out_s["b_ext_vs_shuffled"] = _paired(cond, shuf_res, "3d_vs_shuffled")
            return broadcast_object_from_rank0(out_s, is_distributed=ctx.is_distributed)

        by_grp: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(records):
            by_grp[r.domain_group].append(idx)
        return {
            "overall": _eval_subset(list(range(len(records))), "overall"),
            "by_domain_group": {g: _eval_subset(by_grp[g], g) for g in sorted(by_grp.keys())},
        }


def _resolve_prosst_quantizer(ckpt_dir: Path, device: str) -> ProSSTStructureQuantizer | None:
    cand_dirs = [ckpt_dir / "quantizer", ckpt_dir, ckpt_dir.parent / "prosst-2048" / "quantizer"]
    for qdir in cand_dirs:
        ae_p = qdir / "AE.pt"
        if not ae_p.is_file():
            continue
        for c_name in ("2048_centroids.npy", "2048_centroids.pt", "2048.joblib"):
            cp = qdir / c_name
            if cp.is_file():
                return ProSSTStructureQuantizer.from_files(ae_p, cp, device=device)
    return None


def _load_prosst_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> ProSSTOpenEvaluator:
    from transformers import AutoModelForMaskedLM

    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    if str(device).startswith("cpu") and torch_dt == torch.float16:
        dtype_name, torch_dt = "float32", torch.float32
    cfg = _read_config_json(ckpt_dir)
    ss_vocab_size = int(cfg.get("ss_vocab_size", 2051))
    is_foldseek = "foldseek" in f"{model_spec} {ckpt_dir.name}".lower() or ss_vocab_size <= 25
    struct_mode = "foldseek_3di" if is_foldseek else "gvp_2048"
    model = AutoModelForMaskedLM.from_pretrained(
        str(ckpt_dir),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch_dt,
    ).eval().to(device)
    model.requires_grad_(False)
    quantizer = None if is_foldseek else _resolve_prosst_quantizer(ckpt_dir, device=device)
    raw_max_pos = cfg.get("max_position_embeddings")
    if raw_max_pos is not None and int(raw_max_pos) >= 64:
        prosst_pos_cap = int(raw_max_pos)
    else:
        raw_rel_pos = cfg.get("max_relative_positions", 1024)
        prosst_pos_cap = int(raw_rel_pos) if (raw_rel_pos is not None and int(raw_rel_pos) >= 64) else 1024
    return ProSSTOpenEvaluator(
        model_id=model_spec,
        model=model,
        structure_mode=struct_mode,
        quantizer=quantizer,
        ss_vocab_size=ss_vocab_size,
        max_residues=min(prosst_pos_cap - 2, 1022),
        device=device,
        dtype=dtype_name,
        extra_metadata={"checkpoint_dir": str(ckpt_dir)},
    )


# --- 4. VenusREM (AI4Protein ProSST-2048 + Official Retrieval Alignment Fusion) ---


def compute_venusrem_homolog_profile_log_probs(
    query_seq: str,
    homologs: Sequence[str],
    *,
    pseudocount: float = 1e-3,
) -> np.ndarray:
    """Compute ``(L, 20)`` float32 natural-log AA20 profile probabilities across homologs for VenusREM.

    Supports both gap-aligned MSA homolog rows (length ``L``) and unaligned homolog sequences
    (mapped onto query coordinates via best ungapped diagonal overlap).
    """
    L = len(query_seq)
    counts = np.full((L, 20), float(pseudocount), dtype=np.float64)
    q_idx = np.asarray([AA20_INDEX.get(ch, -1) for ch in query_seq], dtype=np.int64)

    for raw_h in homologs:
        h = raw_h.strip().upper()
        if not h:
            continue
        if len(h) == L:
            for pos, ch in enumerate(h):
                a_i = AA20_INDEX.get(ch, -1)
                if a_i >= 0:
                    counts[pos, a_i] += 1.0
        else:
            clean = "".join(ch for ch in h if ch in AA20_INDEX)
            if not clean:
                continue
            hlen = len(clean)
            h_arr = np.asarray([AA20_INDEX[ch] for ch in clean], dtype=np.int64)
            # Best ungapped diagonal shift maximizing exact AA matches with query
            best_score = -1
            best_shift = 0
            min_ov = min(12, L, hlen)
            for shift in range(-(hlen - min_ov), L - min_ov + 1):
                q_lo = max(0, shift)
                q_hi = min(L, shift + hlen)
                h_lo = q_lo - shift
                h_hi = h_lo + (q_hi - q_lo)
                matches = int(np.sum(q_idx[q_lo:q_hi] == h_arr[h_lo:h_hi]))
                if matches > best_score:
                    best_score = matches
                    best_shift = shift
            q_lo = max(0, best_shift)
            q_hi = min(L, best_shift + hlen)
            h_lo = q_lo - best_shift
            for off in range(q_hi - q_lo):
                counts[q_lo + off, h_arr[h_lo + off]] += 1.0

    probs = counts / counts.sum(axis=-1, keepdims=True)
    return np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32)


def fuse_venusrem_aa20_logits(
    model_aa20_logits: torch.Tensor,
    homolog_aa20_log_probs: torch.Tensor,
    *,
    alpha: float = 0.8,
) -> torch.Tensor:
    """Official VenusREM retrieval fusion normalized strictly on the 20-AA simplex."""
    w_hom = float(alpha)
    if w_hom <= 0.0:
        return F.log_softmax(model_aa20_logits.float(), dim=-1)
    lp_model = F.log_softmax(model_aa20_logits.float(), dim=-1)
    lp_hom = F.log_softmax(homolog_aa20_log_probs.to(device=lp_model.device, dtype=torch.float32), dim=-1)
    return F.log_softmax((1.0 - w_hom) * lp_model + w_hom * lp_hom, dim=-1)


class VenusREMOpenEvaluator(OpenModelAuditEvaluator):
    """Evaluates VenusREM across Pure-Sequence, 3D-Conditioned, and Homolog-Context (+ Joint 3D+Homolog) modes."""

    def __init__(
        self,
        prosst_evaluator: ProSSTOpenEvaluator,
        *,
        model_id: str = "venusrem",
        alpha: float = 0.8,
        default_k_homologs: int = 4,
        pseudocount: float = 1e-3,
    ) -> None:
        super().__init__(
            model_id=model_id,
            family_kind="mlm",
            primary_readout="mlm_15",
            n_params_total=prosst_evaluator.n_params_total,
            n_params_emb=prosst_evaluator.n_params_emb,
            n_params_non_emb=prosst_evaluator.n_params_non_emb,
            n_non_embedding_params_total=prosst_evaluator.n_non_embedding_params_total,
            n_non_embedding_params_active=prosst_evaluator.n_non_embedding_params_active,
            device=prosst_evaluator.device,
            dtype=prosst_evaluator.dtype,
            supports_sequence_splits=True,
            supports_3d_panel=prosst_evaluator.supports_3d_panel,
            supports_3d_ablation=prosst_evaluator.supports_3d_ablation,
            supports_msa_panel=True,
            extra_metadata={
                "architecture": "venusrem",
                "backbone_model": prosst_evaluator.model_id,
                "retrieval_alpha": float(alpha),
                "default_k_homologs": int(default_k_homologs),
            },
        )
        self.prosst = prosst_evaluator
        self.model = prosst_evaluator.model
        self.alpha = float(alpha)
        self.default_k_homologs = int(default_k_homologs)
        self.pseudocount = float(pseudocount)

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        return self.prosst.evaluate_sequence_split(
            records,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            calibration_context=calibration_context,
            rank=rank,
            world_size=world_size,
        )

    def evaluate_3d_panel(
        self,
        records: Sequence[Paired3DRecord],
        coords_by_key: Mapping[str, np.ndarray],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        seq_reference_bits: float | None = None,
        include_shuffled_control: bool = True,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, Any]:
        return self.prosst.evaluate_3d_panel(
            records,
            coords_by_key,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            seq_reference_bits=seq_reference_bits,
            include_shuffled_control=include_shuffled_control,
            rank=rank,
            world_size=world_size,
        )

    def evaluate_homolog_records(
        self,
        records: Sequence[Any],
        homologs_per_record: Sequence[Sequence[str]],
        *,
        coords_list: Sequence[np.ndarray | None] | None = None,
        three_di_list: Sequence[str | None] | None = None,
        k_homologs: int | None = None,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        include_shuffled_control: bool = True,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, Any]:
        ctx = resolve_eval_dist_context(rank, world_size)
        eff_k = self.default_k_homologs if k_homologs is None else int(k_homologs)
        seqs = [str(r.sequence if hasattr(r, "sequence") else r["sequence"])[: self.prosst.max_residues] for r in records]
        ss_ids_list: list[list[int]] = []
        for idx, s in enumerate(seqs):
            c_i = coords_list[idx] if coords_list is not None else None
            t3_i = three_di_list[idx] if three_di_list is not None else None
            ss_ids_list.append(self.prosst.encode_structure_ids(len(s), coords=c_i, three_di_seq=t3_i))

        uncond = self.prosst._eval_prosst_arm(
            records, seqs, ss_ids_list, batch_size=batch_size, n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes, n_mdm_strata=n_mdm_strata, eval_seed=eval_seed,
            logit_fusion_fn=None, seed_prefix="venusrem_hom0", ctx=ctx,
        )

        def _make_fuser(homs_all: Sequence[Sequence[str]]):
            prof_cache: dict[int, torch.Tensor] = {}

            def _fuse(seq_i: int, pos_arr: np.ndarray, z20: torch.Tensor) -> torch.Tensor:
                selected = [h for h in homs_all[seq_i][:eff_k] if h.strip()]
                if not selected:
                    return F.log_softmax(z20, dim=-1)
                if seq_i not in prof_cache:
                    lp_np = compute_venusrem_homolog_profile_log_probs(
                        seqs[seq_i], selected, pseudocount=self.pseudocount
                    )
                    prof_cache[seq_i] = torch.as_tensor(lp_np, dtype=torch.float32, device=z20.device)
                pos_t = torch.as_tensor(pos_arr, dtype=torch.long, device=z20.device)
                return fuse_venusrem_aa20_logits(z20, prof_cache[seq_i].index_select(0, pos_t), alpha=self.alpha)

            return _fuse

        cond = self.prosst._eval_prosst_arm(
            records, seqs, ss_ids_list, batch_size=batch_size, n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes, n_mdm_strata=n_mdm_strata, eval_seed=eval_seed,
            logit_fusion_fn=_make_fuser(homologs_per_record), seed_prefix=f"venusrem_hom{eff_k}", ctx=ctx,
        )
        shuf_res: dict[str, Any] | None = None
        if include_shuffled_control and eff_k > 0 and len(records) > 0:
            shuf_homs = _permute_homolog_sequences(homologs_per_record, eval_seed + 889)
            shuf_res = self.prosst._eval_prosst_arm(
                records, seqs, ss_ids_list, batch_size=batch_size, n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes, n_mdm_strata=n_mdm_strata, eval_seed=eval_seed,
                logit_fusion_fn=_make_fuser(shuf_homs), seed_prefix=f"venusrem_shuf{eff_k}", ctx=ctx,
            )

        out: dict[str, Any] | None = None
        if ctx.is_rank0:
            def _paired(c_m: Mapping[str, Any], b_m: Mapping[str, Any], label: str) -> dict[str, Any]:
                pm: dict[str, Any] = {}
                for k in ("mlm_15", "loo", "mdm_16"):
                    cn, bn = c_m[k], b_m[k]
                    if "_seq_raw_total_bits" in cn and "_seq_raw_total_bits" in bn:
                        pm[k] = compute_paired_b_ext_with_bootstrap(
                            records,
                            cn["_seq_raw_total_bits"],
                            bn["_seq_raw_total_bits"],
                            cn["_seq_weights"],
                            conditioned_cal_seq_bits=cn.get("_seq_cal_total_bits"),
                            baseline_cal_seq_bits=bn.get("_seq_cal_total_bits"),
                            seed_tag=f"{self.model_id}:{label}:{k}",
                        )
                    else:
                        pm[k] = compute_multitrack_b_ext(cn["bits_per_res"], h_unconditioned=bn["bits_per_res"])
                return pm

            b_empty = _paired(cond, uncond, f"hom_k{eff_k}_vs_empty")
            out = {
                "k_homologs": int(eff_k),
                "retrieval_alpha": float(self.alpha),
                "unconditioned_null_Z": uncond,
                "conditioned_homolog": cond,
                "b_ext": b_empty,
                "b_ext_vs_empty": b_empty,
            }
            if shuf_res is not None:
                out["shuffled_homolog"] = shuf_res
                out["b_ext_vs_shuffled"] = _paired(cond, shuf_res, f"hom_k{eff_k}_vs_shuf")
        return broadcast_object_from_rank0(out, is_distributed=ctx.is_distributed)

    def evaluate_msa_panel(
        self,
        msa_records: Sequence[Any],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
    ) -> dict[str, Any]:
        del max_calibration_positions
        homs = [list(getattr(r, "homolog_aligned", None) or getattr(r, "homologs", ())) for r in msa_records]
        return self.evaluate_homolog_records(
            msa_records,
            homs,
            k_homologs=self.default_k_homologs,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            eval_seed=eval_seed,
        )


def _load_venusrem_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> VenusREMOpenEvaluator:
    prosst_ev = _load_prosst_evaluator("prosst-2048", ckpt_dir, device=device, dtype=dtype)
    return VenusREMOpenEvaluator(prosst_ev, model_id=model_spec, alpha=0.8)


def _load_venusplm_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> MaskedLMOpenEvaluator:
    from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    if str(device).startswith("cpu") and torch_dt == torch.float16:
        dtype_name, torch_dt = "float32", torch.float32
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(str(ckpt_dir), local_files_only=True, trust_remote_code=True)
    # Disable flash_attention flag when running on CPU or without flash_attn so native SDPA executes cleanly
    if hasattr(cfg, "flash_attention"):
        try:
            import flash_attn  # noqa: F401
            has_fa = not str(device).startswith("cpu") and torch_dt in (torch.float16, torch.bfloat16)
        except ImportError:
            has_fa = False
        if not has_fa:
            cfg.flash_attention = False
    model = AutoModelForMaskedLM.from_pretrained(
        str(ckpt_dir), config=cfg, local_files_only=True, trust_remote_code=True, torch_dtype=torch_dt
    ).eval().to(device)
    model.requires_grad_(False)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    aa20_ids = _validate_aa20_ids([tokenizer.convert_tokens_to_ids(aa) for aa in AA20], unk_id, model_spec)
    if tokenizer.mask_token_id is None:
        raise ValueError(f"{model_spec}: VenusPLM tokenizer missing mask_token_id")
    return MaskedLMOpenEvaluator(
        model_id=model_spec,
        model=model,
        aa20_ids=aa20_ids,
        mask_id=int(tokenizer.mask_token_id),
        pad_id=int(tokenizer.pad_token_id or 0),
        cls_id=int(tokenizer.cls_token_id) if tokenizer.cls_token_id is not None else 1,
        eos_id=int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 2,
        max_residues=2048,
        device=device,
        dtype=dtype_name,
        extra_metadata={"checkpoint_dir": str(ckpt_dir), "architecture": "venusplm"},
    )


# --- 5. AIDO.Protein-16B & AIDO.Protein-RAG-16B (GenBio FM4Bio MoE) ---

AIDO_FM4BIO_VOCAB: dict[str, int] = {
    "[PAD]": 0,
    "L": 1,
    "A": 2,
    "G": 3,
    "V": 4,
    "S": 5,
    "E": 6,
    "R": 7,
    "T": 8,
    "I": 9,
    "D": 10,
    "P": 11,
    "K": 12,
    "Q": 13,
    "N": 14,
    "F": 15,
    "Y": 16,
    "M": 17,
    "H": 18,
    "W": 19,
    "C": 20,
    "X": 21,
    "B": 22,
    "U": 23,
    "Z": 24,
    "O": 25,
    ".": 26,
    "-": 27,
    "[MASK]": 28,
    "[CLS]": 33,
    "[SEP]": 34,
}


def _parse_aido_vocab(ckpt_dir: Path, *, fallback_dir: Path | None = None) -> dict[str, int]:
    vp = ckpt_dir / "vocab_protein.txt"
    if not vp.is_file() and fallback_dir is not None:
        vp = fallback_dir / "vocab_protein.txt"
    if not vp.is_file():
        return dict(AIDO_FM4BIO_VOCAB)
    out: dict[str, int] = {}
    for idx, raw_line in enumerate(vp.read_text(encoding="utf-8").splitlines()):
        tok = raw_line.rstrip("\r\n")
        if tok and tok not in out:
            out[tok] = idx
    return out if len(out) >= 29 else dict(AIDO_FM4BIO_VOCAB)


def _resolve_aido_fm4bio_code_dir(ckpt_dir: Path) -> Path | None:
    """Locate ``modeling_fm4bio.py`` in ``ckpt_dir`` or a sibling AIDO directory (e.g. for RAG-16B)."""
    if (ckpt_dir / "modeling_fm4bio.py").is_file():
        return ckpt_dir
    parent = ckpt_dir.parent
    if not parent.is_dir():
        return None
    candidates: list[Path] = [parent / "aido-protein-16b"]
    candidates.extend(sorted(p.parent for p in parent.glob("*aido*/modeling_fm4bio.py")))
    candidates.extend(sorted(p.parent for p in parent.glob("*/modeling_fm4bio.py")))
    for cand in candidates:
        if cand.is_dir() and (cand / "modeling_fm4bio.py").is_file():
            return cand
    return None


def _normalize_hidden_states_seq(
    h_states: Any,
    *,
    seq_len: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Normalize ``out.hidden_states`` (tuple/list, 4D stacked tensor, or 3D single tensor) to ``tuple[(B, T, D), ...]``."""
    if h_states is None:
        return ()
    if isinstance(h_states, torch.Tensor):
        if h_states.numel() == 0:
            return ()
        if h_states.ndim == 4:
            if (
                seq_len is not None
                and h_states.shape[0] == 1
                and h_states.shape[1] > 1
                and h_states.shape[2] == seq_len
                and h_states.shape[1] != seq_len
            ):
                return tuple(h_states[:, i, :, :] for i in range(h_states.shape[1]))
            return tuple(h_states.unbind(dim=0))
        if h_states.ndim == 3:
            return (h_states,)
        if h_states.ndim == 2:
            return (h_states.unsqueeze(0),)
        raise ValueError(f"Unsupported Tensor hidden_states rank {h_states.ndim} (shape={tuple(h_states.shape)})")
    seq_items = [h for h in h_states if isinstance(h, torch.Tensor) and h.numel() > 0]
    if not seq_items:
        return ()
    normed: list[torch.Tensor] = []
    for h in seq_items:
        if h.ndim == 3:
            normed.append(h)
        elif h.ndim == 2:
            normed.append(h.unsqueeze(0))
        elif h.ndim == 4:
            normed.extend(h.unbind(dim=0))
    return tuple(normed)


def _checkpoint_has_aido_mlm_head(ckpt_dir: Path) -> bool:
    """Inspect index JSON or safetensors/pt headers to verify whether ``output_embed.weight`` exists."""
    for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        ip = ckpt_dir / idx_name
        if ip.is_file():
            data = json.loads(ip.read_text(encoding="utf-8"))
            wmap = data.get("weight_map") or {}
            return any("output_embed" in k or "lm_head" in k or "cls.predictions" in k for k in wmap)
    st_files = sorted(ckpt_dir.glob("*.safetensors"))
    if st_files:
        import struct

        for sf in st_files:
            with sf.open("rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            if any("output_embed" in k or "lm_head" in k or "cls.predictions" in k for k in hdr if k != "__metadata__"):
                return True
        return False
    pt_files = sorted(p for p in ckpt_dir.glob("*.bin") if p.is_file()) + sorted(
        p for p in ckpt_dir.glob("*.pt") if p.is_file()
    )
    for pf in pt_files:
        sd = torch.load(str(pf), map_location="cpu")
        if isinstance(sd, Mapping):
            keys = sd.get("state_dict", sd).keys() if isinstance(sd.get("state_dict"), Mapping) else sd.keys()
            if any("output_embed" in str(k) or "lm_head" in str(k) for k in keys):
                return True
        return False
    return False


class AIDOProteinOpenEvaluator(OpenModelAuditEvaluator):
    """Evaluates GenBio ``AIDO.Protein-16B`` (MoE MLM) and ``AIDO.Protein-RAG-16B`` (MoE 3D+MSA encoder)."""

    def __init__(
        self,
        *,
        model_id: str,
        model: nn.Module,
        vocab: Mapping[str, int] = AIDO_FM4BIO_VOCAB,
        has_mlm_head: bool = True,
        max_residues: int = 2046,
        device: str = "cpu",
        dtype: str = "bfloat16",
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        cfg = getattr(model, "config", None)
        if cfg is not None and bool(getattr(cfg, "moe", False)):
            if not hasattr(cfg, "num_experts_per_tok") and hasattr(cfg, "experts_per_token"):
                cfg.num_experts_per_tok = int(cfg.experts_per_token)

        # Guarantee uniform floating-point parameter dtype so PreTrainedModel.get_extended_attention_mask
        # (self.dtype) strictly matches query/key/value linear projections inside FM4BioSelfAttention SDPA.
        float_params = [p for p in model.parameters() if p.is_floating_point()]
        param_dtypes = {p.dtype for p in float_params}
        _, req_dt = _resolve_torch_dtype(dtype)
        if len(param_dtypes) > 1:
            target_dt = (
                req_dt
                if req_dt in param_dtypes
                else (torch.bfloat16 if torch.bfloat16 in param_dtypes else float_params[0].dtype)
            )
            for p in float_params:
                if p.dtype != target_dt:
                    p.data = p.data.to(dtype=target_dt)
            for b_name, buf in model.named_buffers():
                if buf.is_floating_point() and "inv_freq" not in b_name and buf.dtype != target_dt:
                    buf.data = buf.data.to(dtype=target_dt)
        actual_dt = float_params[0].dtype if float_params else req_dt
        eff_dtype = (
            "bfloat16"
            if actual_dt == torch.bfloat16
            else ("float16" if actual_dt == torch.float16 else "float32")
        )

        pcounts = count_model_parameters(model, config=cfg)
        n_exp = int(getattr(cfg, "num_experts", pcounts["moe_num_experts"]) or 1)
        k_exp = int(
            getattr(cfg, "experts_per_token", getattr(cfg, "num_experts_per_tok", pcounts["moe_num_experts_per_tok"]))
            or 1
        )
        active_non_emb = int(pcounts["n_non_embedding_params_active"])
        # If FM4Bio uses fused expert tensors rather than ModuleList("experts"), compute exact active expert params
        if n_exp > 1 and active_non_emb == int(pcounts["n_non_embedding_params_total"]):
            expert_params = sum(
                int(p.numel())
                for name, p in model.named_parameters()
                if any(tok in name.lower() for tok in ("expert", "moe.mlp", "block_sparse_moe"))
            )
            if expert_params > 0:
                active_non_emb = int(
                    pcounts["n_non_embedding_params_total"] - expert_params + round(expert_params * (k_exp / n_exp))
                )

        is_rag = bool(getattr(cfg, "position_embedding_type", "") == "rope_2d") or "rag" in model_id.lower()
        super().__init__(
            model_id=model_id,
            family_kind="mlm",
            primary_readout="mlm_15",
            n_params_total=pcounts["n_params_total"],
            n_params_emb=pcounts["n_params_emb"],
            n_params_non_emb=pcounts["n_params_non_emb"],
            n_non_embedding_params_total=pcounts["n_non_embedding_params_total"],
            n_non_embedding_params_active=active_non_emb,
            device=device,
            dtype=eff_dtype,
            supports_sequence_splits=bool(has_mlm_head),
            supports_3d_panel=False,
            supports_3d_ablation=False,
            supports_msa_panel=False,
            extra_metadata={
                "architecture": "aido_fm4bio_moe",
                "has_mlm_head": bool(has_mlm_head),
                "supports_rag_2d_rope_representations": is_rag,
                "moe_num_experts": n_exp,
                "moe_num_experts_per_tok": k_exp,
                **(dict(extra_metadata) if extra_metadata else {}),
            },
        )
        self.model = model
        self.vocab = {str(k): int(v) for k, v in vocab.items()}
        self.has_mlm_head = bool(has_mlm_head)
        self.is_rag = is_rag
        self.pad_id = int(self.vocab.get("[PAD]", 0))
        self.mask_id = int(self.vocab.get("[MASK]", 28))
        self.sep_id = int(self.vocab.get("[SEP]", 34))
        self.unk_id = int(self.vocab.get("-", 27))
        self.aa20_ids = _validate_aa20_ids([self.vocab.get(aa) for aa in AA20], self.unk_id, model_id)
        self.aa_to_id = {aa: tid for aa, tid in zip(AA20, self.aa20_ids)}
        self.max_residues = int(max_residues)

        # FM4BioTokenizer wraps single sequences strictly as [*aa_ids, [SEP]=34] (NO leading [CLS], offset=0!)
        self._mlm_delegate: MaskedLMOpenEvaluator | None = None
        if self.has_mlm_head:
            def _fm4bio_fwd(inp: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
                eff_attn = None if (attn is None or bool(torch.all(attn == 1))) else attn
                kwargs: dict[str, Any] = {"input_ids": inp, "attention_mask": eff_attn}
                if self.is_rag:
                    bsz, seqlen = inp.shape
                    pos_1d = torch.arange(seqlen, device=inp.device, dtype=torch.long).view(1, 1, seqlen)
                    pos_2d = torch.cat([pos_1d.expand(bsz, 1, seqlen), torch.zeros((bsz, 1, seqlen), dtype=torch.long, device=inp.device)], dim=1)
                    kwargs["position_ids"] = pos_2d
                amp_dev = "cuda" if inp.is_cuda else "cpu"
                with torch.amp.autocast(amp_dev, enabled=False):
                    out = self.model(**kwargs)
                logits = out.logits if hasattr(out, "logits") else out[0]
                return logits.float()

            self._mlm_delegate = MaskedLMOpenEvaluator(
                model_id=model_id,
                model=model,
                aa20_ids=self.aa20_ids,
                mask_id=self.mask_id,
                pad_id=self.pad_id,
                cls_id=None,
                eos_id=self.sep_id,
                family_kind="mlm",
                primary_readout="mlm_15",
                max_residues=self.max_residues,
                device=device,
                dtype=eff_dtype,
                forward_fn=_fm4bio_fwd,
            )

    def evaluate_sequence_split(
        self,
        records: Sequence[AuditSequenceRecord],
        *,
        batch_size: int = 16,
        n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
        n_loo_probes: int = DEFAULT_LOO_PROBES,
        n_mdm_strata: int = DEFAULT_MDM_STRATA,
        eval_seed: int = 20261129,
        max_calibration_positions: int = 65_536,
        calibration_context: Mapping[str, Any] | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not self.has_mlm_head or self._mlm_delegate is None:
            raise RuntimeError(
                f"{self.model_id}: checkpoint is encoder-only FM4BioModel lacking MLM head weights "
                "(output_embed.weight); AA20 MLM cross-entropy cannot be evaluated without an MLM head. "
                "Use extract_representations() / extract_open_evaluator_hidden_taps() for representation probing."
            )
        return self._mlm_delegate.evaluate_sequence_split(
            records,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed,
            max_calibration_positions=max_calibration_positions,
            calibration_context=calibration_context,
            rank=rank,
            world_size=world_size,
        )

    @torch.no_grad()
    def extract_representations(
        self,
        query_seq: str,
        *,
        homologs: Sequence[str] | None = None,
        str_token_ids: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Extract per-layer ``(L, D)`` query residue representations across Pure-Seq, 3D, or Homolog-RAG context."""
        dev = self._runtime_device()
        q = query_seq[: self.max_residues]
        L = len(q)
        q_toks = [*[self.aa_to_id.get(ch, self.unk_id) for ch in q], self.sep_id]

        full_toks = list(q_toks)
        col_pos = list(range(len(q_toks)))
        row_pos = [0] * len(q_toks)

        if self.is_rag and homologs:
            for r_idx, raw_h in enumerate(homologs, start=1):
                h_clean = raw_h.strip().upper()
                if not h_clean:
                    continue
                if len(h_clean) != L:
                    h_clean = (h_clean[:L]).ljust(L, "-")
                h_ids = [*[self.vocab.get(ch, self.unk_id) for ch in h_clean], self.sep_id]
                if len(full_toks) + len(h_ids) > 12800:
                    break
                full_toks.extend(h_ids)
                col_pos.extend(range(len(h_ids)))
                row_pos.extend([r_idx] * len(h_ids))

        inp = torch.as_tensor([full_toks], dtype=torch.long, device=dev)
        kwargs: dict[str, Any] = {
            "input_ids": inp,
            "attention_mask": None,
            "output_hidden_states": True,
        }
        if self.is_rag:
            pos_2d = torch.as_tensor([[col_pos, row_pos]], dtype=torch.long, device=dev)
            kwargs["position_ids"] = pos_2d
        if str_token_ids is not None:
            # Look up structure token embeddings if model exposes embeddings.str_embeddings
            emb_mod = getattr(self.model, "embeddings", None) or getattr(
                getattr(self.model, "bert", None), "embeddings", None
            )
            str_emb_tbl = getattr(emb_mod, "str_embeddings", None) if emb_mod is not None else None
            if isinstance(str_emb_tbl, nn.Embedding):
                s_pad = [*[int(x) for x in list(str_token_ids)[:L]], 0]
                if len(s_pad) < len(full_toks):
                    s_pad.extend([0] * (len(full_toks) - len(s_pad)))
                s_idx = torch.as_tensor([s_pad[: len(full_toks)]], dtype=torch.long, device=dev)
                kwargs["inputs_str_embeds"] = str_emb_tbl(s_idx.clamp(0, str_emb_tbl.num_embeddings - 1))

        amp_dev = "cuda" if inp.is_cuda else "cpu"
        with _precision_ctx(str(dev), self.dtype), torch.amp.autocast(amp_dev, enabled=False):
            out = self.model(**kwargs)
        h_seq = _normalize_hidden_states_seq(getattr(out, "hidden_states", None), seq_len=inp.shape[1])
        if not h_seq:
            last_h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            return (last_h[0, :L, :].detach().float(),)
        return tuple(h[0, :L, :].detach().float() for h in h_seq)


def _load_aido_protein_evaluator(
    model_spec: str,
    ckpt_dir: Path,
    *,
    device: str,
    dtype: str,
) -> AIDOProteinOpenEvaluator:
    from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM

    cfg_raw = _read_config_json(ckpt_dir)
    is_large_moe = int(cfg_raw.get("num_experts", 1)) >= 4 and int(cfg_raw.get("hidden_size", 0)) >= 1536
    if dtype.strip().lower() in ("auto", "default") and is_large_moe and not str(device).startswith("cpu"):
        dtype_name, torch_dt = "bfloat16", torch.bfloat16
    else:
        dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    if str(device).startswith("cpu") and torch_dt == torch.float16:
        dtype_name, torch_dt = "float32", torch.float32

    code_dir = _resolve_aido_fm4bio_code_dir(ckpt_dir)
    has_mlm_head = _checkpoint_has_aido_mlm_head(ckpt_dir)
    vocab = _parse_aido_vocab(ckpt_dir, fallback_dir=code_dir)

    in_ddp = os.environ.get("WORLD_SIZE", "1") not in ("", "1")
    use_auto_map = bool(
        is_large_moe
        and not in_ddp
        and not str(device).startswith("cpu")
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 1
    )
    load_kw: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": True,
        "torch_dtype": torch_dt,
    }
    if use_auto_map:
        load_kw["device_map"] = "auto"

    if code_dir is not None:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        if (code_dir / "configuration_fm4bio.py").is_file():
            cfg_cls = get_class_from_dynamic_module(
                "configuration_fm4bio.FM4BioConfig", str(code_dir), local_files_only=True
            )
            cfg = cfg_cls.from_pretrained(str(ckpt_dir), local_files_only=True)
        else:
            cfg = AutoConfig.from_pretrained(str(ckpt_dir), local_files_only=True, trust_remote_code=True)
        cls_ref = "modeling_fm4bio.FM4BioForMaskedLM" if has_mlm_head else "modeling_fm4bio.FM4BioModel"
        model_cls = get_class_from_dynamic_module(cls_ref, str(code_dir), local_files_only=True)
        model = model_cls.from_pretrained(str(ckpt_dir), config=cfg, **load_kw).eval()
    elif has_mlm_head:
        model = AutoModelForMaskedLM.from_pretrained(str(ckpt_dir), **load_kw).eval()
    else:
        model = AutoModel.from_pretrained(str(ckpt_dir), **load_kw).eval()

    for p in model.parameters():
        if p.is_floating_point() and p.dtype != torch_dt:
            p.data = p.data.to(dtype=torch_dt)
    for b_name, buf in model.named_buffers():
        if buf.is_floating_point() and "inv_freq" not in b_name and buf.dtype != torch_dt:
            buf.data = buf.data.to(dtype=torch_dt)
    if not use_auto_map:
        model = model.to(device=device)
    model.requires_grad_(False)
    return AIDOProteinOpenEvaluator(
        model_id=model_spec,
        model=model,
        vocab=vocab,
        has_mlm_head=has_mlm_head,
        device=device,
        dtype=dtype_name,
        extra_metadata={
            "checkpoint_dir": str(ckpt_dir),
            "dynamic_module_dir": str(code_dir) if code_dir is not None else None,
            "device_map_auto": use_auto_map,
        },
    )


# --- 6. Universal 4-Depth Hidden-Tap & Zero-Shot Mutation Scoring Helpers ---

CANONICAL_4_TAP_NAMES: tuple[str, ...] = ("stem", "mid1", "mid2", "final")


def _select_4_canonical_layer_taps(layer_tensors: Sequence[torch.Tensor]) -> dict[str, torch.Tensor]:
    """Select 4 monotone depth taps (25%, 50%, 75%, 100%) from ``(emb, layer_1, ..., layer_N)``."""
    if not layer_tensors:
        raise ValueError("layer_tensors must be non-empty")
    blocks = list(layer_tensors[1:]) if len(layer_tensors) > 1 else list(layer_tensors)
    n_blk = len(blocks)
    raw_idxs = [
        max(0, min(n_blk - 1, int(round(frac * n_blk)) - 1))
        for frac in (0.25, 0.50, 0.75, 1.00)
    ]
    return {name: blocks[idx] for name, idx in zip(CANONICAL_4_TAP_NAMES, raw_idxs)}


@torch.no_grad()
def extract_open_evaluator_hidden_taps(
    evaluator: OpenModelAuditEvaluator,
    sequence: str,
    *,
    coords: np.ndarray | None = None,
    three_di_seq: str | None = None,
    homologs: Sequence[str] | None = None,
    k_homologs: int = 4,
) -> dict[str, Any]:
    """Extract 4 canonical depth taps ``{stem, mid1, mid2, final}`` of shape ``(L, D)`` + optional attentions.

    Supports Pure-Sequence, 3D Structure-Conditioned (``ProSST``, ``VenusREM``, ``SaProt``, ``DPLM-2``),
    and Homolog-Context (``Profluent E1``, ``AIDO.Protein-RAG``) modes.
    """
    dev = evaluator._runtime_device()

    if isinstance(evaluator, AIDOProteinOpenEvaluator):
        layers = evaluator.extract_representations(sequence, homologs=homologs)
        taps = _select_4_canonical_layer_taps(layers)
        return {"seq_len": int(taps["final"].shape[0]), "taps": taps, "attentions": None}

    if isinstance(evaluator, ProfluentE1OpenEvaluator):
        q = sequence[: evaluator.max_residues]
        L = len(q)
        hom_toks = evaluator._select_homolog_tokens(L, homologs or (), k_homologs if homologs else 0)
        q_toks = encode_e1_single_sequence(q, evaluator.vocab)
        inp, w_pos, g_pos, s_ids, q_offsets = prepare_e1_multiseq_batch(
            [[*hom_toks, q_toks]], pad_id=evaluator.pad_id, device=dev
        )
        with _precision_ctx(str(dev), evaluator.dtype):
            out = evaluator.model(
                input_ids=inp,
                within_seq_position_ids=w_pos,
                global_position_ids=g_pos,
                sequence_ids=s_ids,
                output_hidden_states=True,
            )
        q_off = q_offsets[0]
        h_e1 = _normalize_hidden_states_seq(getattr(out, "hidden_states", None), seq_len=inp.shape[1])
        layers = tuple(h[0, q_off : q_off + L, :].detach().float() for h in h_e1)
        return {"seq_len": L, "taps": _select_4_canonical_layer_taps(layers), "attentions": None}

    if isinstance(evaluator, (ProSSTOpenEvaluator, VenusREMOpenEvaluator)):
        pe = evaluator.prosst if isinstance(evaluator, VenusREMOpenEvaluator) else evaluator
        q = sequence[: pe.max_residues]
        L = len(q)
        inp = torch.as_tensor([pe.encode_sequence_ids(q)], dtype=torch.long, device=dev)
        attn = torch.ones_like(inp)
        ss_inp = torch.as_tensor(
            [pe.encode_structure_ids(L, coords=coords, three_di_seq=three_di_seq)], dtype=torch.long, device=dev
        )
        with _precision_ctx(str(dev), pe.dtype):
            out = pe._forward_prosst(inp, attn, ss_inp, output_hidden_states=True)
        h_all = _normalize_hidden_states_seq(getattr(out, "hidden_states", None), seq_len=inp.shape[1])
        layers = tuple(h[0, 1 : 1 + L, :].detach().float() for h in h_all)
        return {"seq_len": L, "taps": _select_4_canonical_layer_taps(layers), "attentions": None}

    if isinstance(evaluator, SaProtOpenEvaluator):
        max_res = int(getattr(getattr(evaluator.adapter, "spec", None), "max_residues", 1024))
        q = sequence[:max_res]
        L = len(q)
        s3 = three_di_seq[:L] if three_di_seq is not None else None
        if s3 is not None and len(s3) < L:
            s3 = s3.ljust(L, "#")
        ids, offset = evaluator._encode(q, s3)
        inp = torch.as_tensor([ids], dtype=torch.long, device=dev)
        attn = torch.ones_like(inp)
        with _precision_ctx(str(dev), evaluator.dtype):
            out = evaluator.adapter.model(input_ids=inp, attention_mask=attn, output_hidden_states=True)
        h_sp = _normalize_hidden_states_seq(getattr(out, "hidden_states", None), seq_len=inp.shape[1])
        layers = tuple(h[0, offset : offset + L, :].detach().float() for h in h_sp)
        return {"seq_len": L, "taps": _select_4_canonical_layer_taps(layers), "attentions": None}

    if isinstance(evaluator, DPLM2OpenEvaluator):
        from src.infosd.open_model_audit.adapters.dplm2_adapter import PAD_ID as DPLM2_PAD_ID, _encode_aa_to_ids

        ad = evaluator.adapter_struct if (coords is not None and evaluator.adapter_struct is not None) else evaluator.adapter_seq
        q = sequence[:1022]
        L = len(q)
        aa_ids = _encode_aa_to_ids(q)
        c_eff = coords[:L] if (coords is not None and ad is evaluator.adapter_struct) else None
        s_ids, single_mod = ad._resolve_struct_ids(L, coords=c_eff)
        paired, half = ad._build_paired_ids([aa_ids], [s_ids])
        paired = paired.to(dev)
        with _precision_ctx(str(dev), evaluator.dtype):
            if hasattr(ad, "_forward_paired"):
                net_out = ad._forward_paired(paired, single_modality=bool(single_mod), output_hidden_states=True)
                raw_hs = (
                    net_out.get("all_hidden_states")
                    if isinstance(net_out, Mapping)
                    else getattr(net_out, "hidden_states", None)
                )
                hs_seq = _normalize_hidden_states_seq(raw_hs, seq_len=paired.shape[1])
                if hs_seq:
                    layers = tuple(h[0, half + 1 : half + 1 + L, :].detach().float() for h in hs_seq)
                    return {"seq_len": L, "taps": _select_4_canonical_layer_taps(layers), "attentions": None}
            # Fallback tap on backbone transformer inside DPLM2 net
            esm_core = getattr(getattr(ad.model, "net", ad.model), "esm", None)
            if esm_core is not None:
                pad_id = int(
                    getattr(
                        ad,
                        "pad_id",
                        getattr(
                            ad.model,
                            "pad_id",
                            getattr(getattr(ad, "aa_tokenizer", None), "pad_token_id", DPLM2_PAD_ID),
                        ),
                    )
                )
                attn_mask = paired.ne(pad_id).long()
                out = esm_core(input_ids=paired, attention_mask=attn_mask, output_hidden_states=True)
                hs_seq = _normalize_hidden_states_seq(getattr(out, "hidden_states", None), seq_len=paired.shape[1])
                layers = tuple(h[0, half + 1 : half + 1 + L, :].detach().float() for h in hs_seq)
                return {"seq_len": L, "taps": _select_4_canonical_layer_taps(layers), "attentions": None}

    if isinstance(evaluator, MaskedLMOpenEvaluator):
        ids, offset = evaluator._encode_aa_tokens(sequence)
        L = min(len(sequence), evaluator.max_residues)
        inp = torch.as_tensor([ids], dtype=torch.long, device=dev)
        attn = torch.ones_like(inp)
        mdl = evaluator.model
        out_raw: Any = None
        with _precision_ctx(str(dev), evaluator.dtype):
            try:
                if evaluator.additive_attention_mask:
                    out_raw = mdl(input_ids=inp, attention_mask=None, output_hidden_states=True)
                else:
                    out_raw = mdl(input_ids=inp, attention_mask=attn, output_hidden_states=True)
                h_seq = _normalize_hidden_states_seq(getattr(out_raw, "hidden_states", None), seq_len=inp.shape[1])
            except TypeError:
                h_seq = ()
            if not h_seq:
                # Hook fallback for custom modules lacking output_hidden_states kwarg
                captured: list[torch.Tensor] = []
                sub_layers = (
                    getattr(mdl, "layers", None)
                    or getattr(getattr(mdl, "encoder", None), "layer", None)
                    or getattr(getattr(mdl, "transformer", None), "layers", None)
                    or getattr(getattr(getattr(mdl, "esm", None), "encoder", None), "layer", None)
                    or getattr(getattr(getattr(mdl, "bert", None), "encoder", None), "layer", None)
                )
                handles = [
                    blk.register_forward_hook(
                        lambda _m, _i, o: captured.append((o[0] if isinstance(o, tuple) else o).detach())
                    )
                    for blk in (sub_layers or ())
                ]
                try:
                    _ = evaluator._forward_batch(inp, attn)
                finally:
                    for hdl in handles:
                        hdl.remove()
                h_seq = _normalize_hidden_states_seq(tuple(captured), seq_len=inp.shape[1])
                if not h_seq and out_raw is not None and hasattr(out_raw, "last_hidden_state"):
                    h_seq = _normalize_hidden_states_seq(out_raw.last_hidden_state, seq_len=inp.shape[1])
        layers = tuple(h[0, offset : offset + L, :].detach().float() for h in h_seq)
        return {"seq_len": L, "taps": _select_4_canonical_layer_taps(layers), "attentions": None}

    if isinstance(evaluator, CausalAROpenEvaluator):
        max_aa = max(2, evaluator.max_positions - len(evaluator.bos_prefix_ids) - len(evaluator.eos_suffix_ids))
        q = sequence[:max_aa]
        L = len(q)
        offset = len(evaluator.bos_prefix_ids)
        ids = [*evaluator.bos_prefix_ids, *[evaluator.aa_to_id[aa] for aa in q], *evaluator.eos_suffix_ids]
        inp = torch.as_tensor([ids], dtype=torch.long, device=dev)
        with _precision_ctx(str(dev), evaluator.dtype):
            out = evaluator.model(input_ids=inp, output_hidden_states=True)
        h_ar = _normalize_hidden_states_seq(getattr(out, "hidden_states", None), seq_len=inp.shape[1])
        layers = tuple(h[0, offset : offset + L, :].detach().float() for h in h_ar)
        return {"seq_len": L, "taps": _select_4_canonical_layer_taps(layers), "attentions": None}

    raise NotImplementedError(f"{evaluator.model_id}: hidden-tap extraction not supported for {type(evaluator).__name__}")


@torch.no_grad()
def score_open_evaluator_mutations_log_odds(
    evaluator: OpenModelAuditEvaluator,
    wt_sequence: str,
    mutations: Sequence[tuple[int, str, str]],
    *,
    coords: np.ndarray | None = None,
    three_di_seq: str | None = None,
    homologs: Sequence[str] | None = None,
    k_homologs: int = 4,
    batch_size: int = 16,
) -> list[float]:
    """Compute zero-shot mutation log-odds $\\log p(a_{\\mathrm{mut}} \\mid X_{-i}, Z) - \\log p(a_{\\mathrm{wt}} \\mid X_{-i}, Z)$.

    ``mutations`` is a sequence of ``(pos_0idx, wt_aa, mut_aa)``. Evaluates unique site masks once per
    wild-type domain so 100+ single-site MegaScale mutations on one protein run in a single mini-batch!
    """
    if not mutations:
        return []
    dev = evaluator._runtime_device()
    bs = max(1, int(batch_size))
    unique_sites = sorted({int(pos) for pos, _wt, _mut in mutations if 0 <= int(pos) < len(wt_sequence)})
    site_log_probs: dict[int, np.ndarray] = {}

    if isinstance(evaluator, ProfluentE1OpenEvaluator):
        q = wt_sequence[: evaluator.max_residues]
        valid_sites = [p for p in unique_sites if p < len(q)]
        hom_toks = evaluator._select_homolog_tokens(len(q), homologs or (), k_homologs if homologs else 0)
        base_q = encode_e1_single_sequence(q, evaluator.vocab)
        aa20_t = evaluator.aa20_ids_t.to(dev)
        with _precision_ctx(str(dev), evaluator.dtype):
            for start in range(0, len(valid_sites), bs):
                chunk = valid_sites[start : start + bs]
                packed = []
                for p in chunk:
                    qt = list(base_q)
                    qt[2 + p] = evaluator.mask_id
                    packed.append([*hom_toks, qt])
                inp, w_pos, g_pos, s_ids, q_offs = prepare_e1_multiseq_batch(packed, pad_id=evaluator.pad_id, device=dev)
                logits = evaluator.model(inp, w_pos, g_pos, s_ids).logits.float()
                for r_i, p in enumerate(chunk):
                    z20 = aa20_restricted_logits(logits[r_i, q_offs[r_i] + p, :], aa20_t)
                    site_log_probs[p] = F.log_softmax(z20, dim=-1).detach().cpu().numpy()

    elif isinstance(evaluator, (ProSSTOpenEvaluator, VenusREMOpenEvaluator)):
        is_vrem = isinstance(evaluator, VenusREMOpenEvaluator)
        pe = evaluator.prosst if is_vrem else evaluator
        q = wt_sequence[: pe.max_residues]
        valid_sites = [p for p in unique_sites if p < len(q)]
        base_row = torch.as_tensor(pe.encode_sequence_ids(q), dtype=torch.long, device=dev)
        ss_row = torch.as_tensor(
            pe.encode_structure_ids(len(q), coords=coords, three_di_seq=three_di_seq), dtype=torch.long, device=dev
        )
        aa20_t = pe.aa20_ids_t.to(dev)
        hom_lp_t: torch.Tensor | None = None
        if is_vrem and homologs:
            sel_h = [h for h in homologs[:k_homologs] if h.strip()]
            if sel_h:
                hom_lp_t = torch.as_tensor(
                    compute_venusrem_homolog_profile_log_probs(q, sel_h, pseudocount=evaluator.pseudocount),
                    dtype=torch.float32,
                    device=dev,
                )
        with _precision_ctx(str(dev), pe.dtype):
            for start in range(0, len(valid_sites), bs):
                chunk = valid_sites[start : start + bs]
                b_inp = base_row.unsqueeze(0).repeat(len(chunk), 1)
                b_ss = ss_row.unsqueeze(0).repeat(len(chunk), 1)
                b_attn = torch.ones_like(b_inp)
                for r_i, p in enumerate(chunk):
                    b_inp[r_i, 1 + p] = pe.MASK_ID
                logits = pe._forward_prosst(b_inp, b_attn, b_ss).logits.float()
                for r_i, p in enumerate(chunk):
                    z20 = aa20_restricted_logits(logits[r_i, 1 + p, :], aa20_t)
                    if is_vrem and hom_lp_t is not None:
                        lp = fuse_venusrem_aa20_logits(z20, hom_lp_t[p], alpha=evaluator.alpha)
                    else:
                        lp = F.log_softmax(z20, dim=-1)
                    site_log_probs[p] = lp.detach().cpu().numpy()

    elif isinstance(evaluator, SaProtOpenEvaluator):
        max_res = int(getattr(getattr(evaluator.adapter, "spec", None), "max_residues", 1024))
        q = wt_sequence[:max_res]
        valid_sites = [p for p in unique_sites if p < len(q)]
        s3 = three_di_seq[: len(q)] if three_di_seq is not None else None
        if s3 is not None and len(s3) < len(q):
            s3 = s3.ljust(len(q), "#")
        ids, offset = evaluator._encode(q, s3)
        base_row = torch.as_tensor(ids, dtype=torch.long, device=dev)
        with _precision_ctx(str(dev), evaluator.dtype):
            for start in range(0, len(valid_sites), bs):
                chunk = valid_sites[start : start + bs]
                b_inp = base_row.unsqueeze(0).repeat(len(chunk), 1)
                b_attn = torch.ones_like(b_inp)
                known: list[str | None] = []
                for r_i, p in enumerate(chunk):
                    if s3 is not None and s3[p].lower() in evaluator.adapter.hash_struct_id:
                        sc = s3[p].lower()
                        b_inp[r_i, offset + p] = evaluator.adapter.hash_struct_id[sc]
                        known.append(sc)
                    else:
                        b_inp[r_i, offset + p] = evaluator.adapter.mask_id
                        known.append(None)
                logits = evaluator.adapter._forward_logits(b_inp, attention_mask=b_attn)
                for r_i, (p, kn) in enumerate(zip(chunk, known)):
                    z20 = evaluator._aa20_logits_from_full(logits[r_i, offset + p], kn)
                    site_log_probs[p] = F.log_softmax(z20, dim=-1).detach().cpu().numpy()

    elif isinstance(evaluator, DPLM2OpenEvaluator):
        from src.infosd.open_model_audit.adapters.dplm2_adapter import AA_MASK_ID, DPLM2_AA20_IDS, _encode_aa_to_ids

        ad = evaluator.adapter_struct if (coords is not None and evaluator.adapter_struct is not None) else evaluator.adapter_seq
        q = wt_sequence[:1022]
        valid_sites = [p for p in unique_sites if p < len(q)]
        aa_ids = _encode_aa_to_ids(q)
        c_eff = coords[: len(q)] if (coords is not None and ad is evaluator.adapter_struct) else None
        s_ids, single_mod = ad._resolve_struct_ids(len(q), coords=c_eff)
        base_paired, half = ad._build_paired_ids([aa_ids], [s_ids])
        base_paired = base_paired.to(dev)
        aa20_t = torch.as_tensor(DPLM2_AA20_IDS, dtype=torch.long, device=dev)
        with _precision_ctx(str(dev), evaluator.dtype):
            for start in range(0, len(valid_sites), bs):
                chunk = valid_sites[start : start + bs]
                batch = base_paired.expand(len(chunk), -1).clone()
                for r_i, p in enumerate(chunk):
                    batch[r_i, half + 1 + p] = AA_MASK_ID
                net_out = ad._forward_paired(batch, single_modality=single_mod)
                aa_logits = ad._extract_aa_logits(net_out, half).float()
                for r_i, p in enumerate(chunk):
                    z20 = aa20_restricted_logits(aa_logits[r_i, 1 + p, :], aa20_t)
                    site_log_probs[p] = F.log_softmax(z20, dim=-1).detach().cpu().numpy()

    elif isinstance(evaluator, (MaskedLMOpenEvaluator, AIDOProteinOpenEvaluator)):
        mlm_ev = evaluator._mlm_delegate if isinstance(evaluator, AIDOProteinOpenEvaluator) else evaluator
        if mlm_ev is None:
            raise RuntimeError(f"{evaluator.model_id}: encoder-only checkpoint lacks MLM head for zero-shot ddG")
        ids, offset = mlm_ev._encode_aa_tokens(wt_sequence)
        max_l = min(len(wt_sequence), mlm_ev.max_residues)
        valid_sites = [p for p in unique_sites if p < max_l]
        base_row = torch.as_tensor(ids, dtype=torch.long, device=dev)
        aa20_t = mlm_ev.aa20_ids_t.to(dev)
        with _precision_ctx(str(dev), mlm_ev.dtype):
            for start in range(0, len(valid_sites), bs):
                chunk = valid_sites[start : start + bs]
                b_inp = base_row.unsqueeze(0).repeat(len(chunk), 1)
                b_attn = torch.ones_like(b_inp)
                for r_i, p in enumerate(chunk):
                    b_inp[r_i, offset + p] = mlm_ev.mask_id
                logits = mlm_ev._forward_batch(b_inp, b_attn)
                for r_i, p in enumerate(chunk):
                    z20 = aa20_restricted_logits(logits[r_i, offset + p, :], aa20_t)
                    site_log_probs[p] = F.log_softmax(z20, dim=-1).detach().cpu().numpy()

    else:
        raise NotImplementedError(
            f"{evaluator.model_id}: mutation log-odds helper not implemented for {type(evaluator).__name__}"
        )

    scores: list[float] = []
    for pos, wt_aa, mut_aa in mutations:
        lp = site_log_probs.get(int(pos))
        if lp is None or wt_aa not in AA20_INDEX or mut_aa not in AA20_INDEX:
            scores.append(float("nan"))
        else:
            scores.append(float(lp[AA20_INDEX[mut_aa]] - lp[AA20_INDEX[wt_aa]]))
    return scores


def load_open_audit_evaluator(
    model_spec: str,
    *,
    family: str = "auto",
    device: str = "auto",
    dtype: str = "float32",
    model_root: Path | str | None = None,
    struct_tokenizer_path: Path | str | None = None,
    progen2_bidirectional: bool = False,
) -> OpenModelAuditEvaluator:
    """Load any supported open-source PLM or text-control checkpoint (short name or direct cluster/local path)."""
    from src.infosd.open_model_audit.adapters.roster import resolve_open_audit_arm_id

    eff_dev = _resolve_device(device)
    dtype_name, torch_dt = _resolve_torch_dtype(dtype)
    fam = (family or "auto").strip().lower()
    canon_id = resolve_open_audit_arm_id(model_spec)

    # 1. Exact registered ProteinMPNN arms
    from src.infosd.open_model_audit.adapters.proteinmpnn_adapter import PROTEINMPNN_SPECS, load_proteinmpnn_adapter

    if fam == "proteinmpnn" or canon_id in PROTEINMPNN_SPECS:
        arm_name = canon_id if canon_id in PROTEINMPNN_SPECS else "proteinmpnn-v-020"
        eff_root = model_spec if Path(model_spec).is_dir() else model_root
        adapter = load_proteinmpnn_adapter(arm_name, model_root=eff_root, device=eff_dev, dtype=dtype_name)
        return ProteinMPNNOpenEvaluator(adapter)

    # 2. Exact registered DPLM-2 arms (with automatic sibling/root dplm2-struct-tokenizer resolution)
    from src.infosd.open_model_audit.adapters.dplm2_adapter import DPLM2_SPECS, load_dplm2_adapter

    if fam == "dplm2" or canon_id in DPLM2_SPECS:
        ckpt_dplm2: Path | None = None
        if canon_id in DPLM2_SPECS and not Path(model_spec).is_dir():
            dplm2_arm = canon_id
            try:
                ckpt_dplm2 = _resolve_local_dir(dplm2_arm, model_root=model_root)
                dplm2_root: Path | str | None = ckpt_dplm2.parent
            except FileNotFoundError:
                dplm2_root = model_root
        else:
            ckpt_dplm2 = _resolve_local_dir(model_spec, model_root=model_root)
            low_n = ckpt_dplm2.name.lower().replace("_", "-")
            dplm2_arm = next((k for k in DPLM2_SPECS if k in low_n), "dplm2-150m")
            dplm2_root = ckpt_dplm2.parent
        eff_dt_d2 = "bfloat16" if (dplm2_arm == "dplm2-3b" and dtype.strip().lower() == "auto") else dtype_name
        ad_seq = load_dplm2_adapter(dplm2_arm, mode="seq_only", model_root=dplm2_root, device=eff_dev, dtype=eff_dt_d2)
        try:
            shared_st = _resolve_dplm2_struct_tokenizer(
                struct_tokenizer_path, model_root=model_root, ckpt_dir=ckpt_dplm2, device=eff_dev
            )
            ad_struct = load_dplm2_adapter(
                dplm2_arm,
                mode="struct_conditioned",
                model_root=dplm2_root,
                device=eff_dev,
                dtype=eff_dt_d2,
                struct_tokenizer=shared_st,
            )
        except Exception:
            ad_struct = None
        return DPLM2OpenEvaluator(ad_seq, ad_struct)

    # 2B-ProDiT. ProDiT continuous-3D + discrete-sequence diffusion (prodit-321m, prodit-576m, or .ckpt path)
    if fam == "prodit" or canon_id in ("prodit-321m", "prodit-576m") or "prodit" in model_spec.lower() or str(model_spec).lower().endswith(
        ("321m.ckpt", "576m.ckpt")
    ):
        return _load_prodit_evaluator(
            model_spec, device=eff_dev, dtype=dtype_name, model_root=model_root
        )

    # 2B. ESM-3 multi-track (supports esm3-sm-open-v1 and alias esm3-1.4b)
    if fam == "esm3" or "esm3" in canon_id.lower() or "esm3" in model_spec.lower():
        return _load_esm3_evaluator(
            model_spec, device=eff_dev, dtype=dtype_name, model_root=model_root
        )

    # 2C. MSA models (msa-transformer-100m, protgpt3-msa, dayhoff-3b-msa): evaluate M=1 + MSA panel
    if fam in ("msa_transformer", "causal_msa") or canon_id in ("msa-transformer-100m", "protgpt3-msa", "dayhoff-3b-msa"):
        ckpt_msa = _resolve_local_dir(model_spec, model_root=model_root)
        det_msa = "msa_transformer" if (fam == "msa_transformer" or canon_id == "msa-transformer-100m") else "causal_msa"
        return _load_msa_open_evaluator(
            model_spec, ckpt_msa, detected_kind=det_msa, device=eff_dev, dtype=dtype_name
        )

    # 3. Exact registered General-PLM registry arms (with Cuihu/H200 search roots included)
    from src.infosd.open_model_audit.adapters.general_adapters import (
        ProGen3CausalAdapter,
        _load_amplify_mlm,
        _load_dayhoff_causal,
        _load_esm_mlm,
        _load_proteinglm_mlm,
        _load_protgpt3_causal,
        _load_saprot_mlm,
        load_general_plm,
    )
    from src.infosd.open_model_audit.adapters.registry import GENERAL_PLM_REGISTRY, GeneralPLMSpec

    if canon_id in GENERAL_PLM_REGISTRY and fam in ("auto", "ar", "mlm", "mdm", "saprot", "esmc", "amplify", "proteinglm_mlm", "dplm"):
        spec = GENERAL_PLM_REGISTRY[canon_id]
        # Consistent bfloat16 across ProGen3 and ProtGPT3 base/DPO pairs!
        eff_dt = "bfloat16" if spec.family in ("progen3", "protgpt3") else dtype_name
        try:
            ad = load_general_plm(
                canon_id,
                device=eff_dev,
                dtype=eff_dt,
                model_root=model_root,
                saprot_mode="foldseek_3di",
            )
            return _wrap_general_plm_adapter(ad, model_id=model_spec, family_override=fam, dtype_name=eff_dt, device=eff_dev)
        except FileNotFoundError:
            # Fall through to Cuihu/H200 alias & subdir resolution below
            pass
        except RuntimeError:
            if spec.family != "esmc":
                raise
            # Fall through to _load_esmc_unified (SDK <-> HF converter) when transformers<5 or raw SDK weights are staged

    # 4. Resolve local / H200 / Cuihu directory & dispatch by architecture/family
    ckpt_dir = _resolve_local_dir(model_spec, model_root=model_root)
    explicit_map = {
        "ar": "causal_ar",
        "causal_ar": "causal_ar",
        "bpe_causal": "bpe_causal",
        "mlm": "esm_mlm",
        "esm_mlm": "esm_mlm",
        "esmc": "esmc_hf",
        "amplify": "amplify_mlm",
        "proteinglm_mlm": "proteinglm_mlm",
        "proteinglm_clm": "proteinglm_clm",
        "mdm": "dplm_mdm",
        "dplm": "dplm_mdm",
        "saprot": "saprot",
        "prot_t5": "prot_t5",
        "msa_transformer": "msa_transformer",
        "causal_msa": "causal_msa",
        "hyplm_flash": "hyplm_flash",
        "profluent_e1": "profluent_e1",
        "e1": "profluent_e1",
        "prosst": "prosst",
        "venusrem": "venusrem",
        "venusplm": "venusplm_mlm",
        "aido_protein": "aido_protein",
        "aido": "aido_protein",
    }
    detected = _detect_family_from_dir(ckpt_dir, model_spec) if fam == "auto" else explicit_map.get(
        fam, _detect_family_from_dir(ckpt_dir, model_spec)
    )

    if detected == "hyplm_flash":
        return _load_hyplm_flash_evaluator(model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)

    if detected == "profluent_e1":
        return _load_profluent_e1_evaluator(model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)

    if detected == "venusrem":
        return _load_venusrem_evaluator(model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)

    if detected == "prosst":
        return _load_prosst_evaluator(model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)

    if detected == "venusplm_mlm":
        return _load_venusplm_evaluator(model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)

    if detected == "aido_protein":
        return _load_aido_protein_evaluator(model_spec, ckpt_dir, device=eff_dev, dtype=dtype)

    if detected == "proteinmpnn":
        adapter = load_proteinmpnn_adapter("proteinmpnn-v-020", model_root=ckpt_dir, device=eff_dev, dtype=dtype_name)
        return ProteinMPNNOpenEvaluator(adapter)

    if detected == "dplm2":
        low_n = ckpt_dir.name.lower().replace("_", "-")
        dplm2_arm = next((k for k in DPLM2_SPECS if k in low_n), "dplm2-150m")
        ad_seq = load_dplm2_adapter(dplm2_arm, mode="seq_only", model_root=ckpt_dir.parent, device=eff_dev, dtype=dtype_name)
        try:
            shared_st = _resolve_dplm2_struct_tokenizer(
                struct_tokenizer_path, model_root=model_root, ckpt_dir=ckpt_dir, device=eff_dev
            )
            ad_struct = load_dplm2_adapter(
                dplm2_arm,
                mode="struct_conditioned",
                model_root=ckpt_dir.parent,
                device=eff_dev,
                dtype=dtype_name,
                struct_tokenizer=shared_st,
            )
        except Exception:
            ad_struct = None
        return DPLM2OpenEvaluator(ad_seq, ad_struct)

    if detected == "saprot":
        synth_spec = GeneralPLMSpec(
            arm=model_spec, family="saprot", paradigm="structure_aware_mlm", loader_kind="saprot_mlm",
            candidate_dirs=(ckpt_dir.name,), hf_repo=ckpt_dir.name, max_residues=1024,
        )
        ad = _load_saprot_mlm(synth_spec, ckpt_dir, device=eff_dev, dtype=dtype_name, saprot_mode="foldseek_3di")
        return SaProtOpenEvaluator(ad)

    if detected in ("msa_transformer", "causal_msa"):
        return _load_msa_open_evaluator(
            model_spec, ckpt_dir, detected_kind=detected, device=eff_dev, dtype=dtype_name
        )

    if detected == "bpe_causal":
        return _load_bpe_causal_evaluator(model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)

    if detected == "proteinglm_clm":
        return _load_proteinglm_clm_evaluator(model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)

    if detected == "instructprotein_causal":
        return _load_instructprotein_evaluator(model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)

    if detected == "zymctrl_causal":
        return _load_zymctrl_evaluator(model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)

    if detected == "dplm_mdm":
        synth_spec = GeneralPLMSpec(
            arm=model_spec, family="dplm", paradigm="discrete_diffusion", loader_kind="esm_mlm",
            candidate_dirs=(ckpt_dir.name,), hf_repo=ckpt_dir.name, max_residues=1024,
        )
        ad = _load_esm_mlm(synth_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)
        return _wrap_general_plm_adapter(ad, model_id=model_spec, family_override="mdm", dtype_name=dtype_name, device=eff_dev)

    if detected == "amplify_mlm":
        synth_spec = GeneralPLMSpec(
            arm=model_spec, family="amplify", paradigm="masked_lm", loader_kind="amplify_mlm",
            candidate_dirs=(ckpt_dir.name,), hf_repo=ckpt_dir.name, max_residues=2048, trust_remote_code=True,
        )
        ad = _load_amplify_mlm(synth_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)
        return _wrap_general_plm_adapter(ad, model_id=model_spec, family_override=fam, dtype_name=dtype_name, device=eff_dev)

    if detected == "esmc_hf":
        return _load_esmc_unified(
            model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name, family_override=fam
        )

    if detected == "proteinglm_mlm":
        synth_spec = GeneralPLMSpec(
            arm=model_spec, family="proteinglm_mlm", paradigm="masked_lm", loader_kind="proteinglm_mlm",
            candidate_dirs=(ckpt_dir.name,), hf_repo=ckpt_dir.name, max_residues=1024, trust_remote_code=True,
        )
        ad = _load_proteinglm_mlm(synth_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)
        return _wrap_general_plm_adapter(ad, model_id=model_spec, family_override=fam, dtype_name=dtype_name, device=eff_dev)

    if detected == "progen3_causal":
        synth_spec = GeneralPLMSpec(
            arm=model_spec, family="progen3", paradigm="causal_lm", loader_kind="progen3_causal",
            candidate_dirs=(ckpt_dir.name,), hf_repo=ckpt_dir.name, default_dtype="bfloat16", max_residues=2048, allow_fp16=True,
        )
        ad = ProGen3CausalAdapter(synth_spec, ckpt_dir, device=eff_dev, dtype="bfloat16")
        return _wrap_general_plm_adapter(ad, model_id=model_spec, family_override="ar", dtype_name="bfloat16", device=eff_dev)

    if detected == "protgpt3_causal":
        # Explicit bfloat16 + <|bos|>1 prefix across all ProtGPT3 base and DPO pairs!
        fam_pg3 = "protgpt3_msa" if "msa" in ckpt_dir.name.lower() else "protgpt3"
        synth_spec = GeneralPLMSpec(
            arm=model_spec, family=fam_pg3, paradigm="causal_lm", loader_kind="protgpt3_causal",
            candidate_dirs=(ckpt_dir.name,), hf_repo=ckpt_dir.name, default_dtype="bfloat16", max_residues=1022,
        )
        ad = _load_protgpt3_causal(synth_spec, ckpt_dir, device=eff_dev, dtype="bfloat16")
        return _wrap_general_plm_adapter(ad, model_id=model_spec, family_override="ar", dtype_name="bfloat16", device=eff_dev)

    if detected == "dayhoff_causal":
        fam_dh = "dayhoff_msa" if ("msa" in ckpt_dir.name.lower() or "hm" in ckpt_dir.name.lower()) else "dayhoff"
        synth_spec = GeneralPLMSpec(
            arm=model_spec, family=fam_dh, paradigm="causal_lm", loader_kind="dayhoff_causal",
            candidate_dirs=(ckpt_dir.name,), hf_repo=ckpt_dir.name, max_residues=8192, trust_remote_code=True,
        )
        ad = _load_dayhoff_causal(synth_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)
        return _wrap_general_plm_adapter(ad, model_id=model_spec, family_override="ar", dtype_name=dtype_name, device=eff_dev)

    if detected == "prot_t5":
        return _load_prot_t5(model_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)

    if detected in ("galactica_causal", "causal_ar"):
        return _resolve_progen2_or_hf_causal(
            model_spec,
            ckpt_dir=ckpt_dir,
            device=eff_dev,
            dtype=dtype_name,
            model_root=model_root,
            progen2_bidirectional=progen2_bidirectional,
        )

    if detected == "esm_mlm":
        synth_spec = GeneralPLMSpec(
            arm=model_spec, family="esm2", paradigm="masked_lm", loader_kind="esm_mlm",
            candidate_dirs=(ckpt_dir.name,), hf_repo=ckpt_dir.name, max_residues=1024, trust_remote_code=True,
        )
        ad = _load_esm_mlm(synth_spec, ckpt_dir, device=eff_dev, dtype=dtype_name)
        return _wrap_general_plm_adapter(ad, model_id=model_spec, family_override=fam, dtype_name=dtype_name, device=eff_dev)

    # Generic local HF MaskedLM / MDM fallback with strict fail-fast AA20 validation
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(
        str(ckpt_dir), local_files_only=True, trust_remote_code=True, torch_dtype=torch_dt
    ).eval().to(eff_dev)
    model.requires_grad_(False)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    aa20_ids = _validate_aa20_ids([tokenizer.convert_tokens_to_ids(aa) for aa in AA20], unk_id, model_spec)
    if tokenizer.mask_token_id is None:
        raise ValueError(f"{model_spec}: generic MaskedLM tokenizer declares no mask_token_id")
    mask_id = int(tokenizer.mask_token_id)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    cls_cls = MDMOpenEvaluator if fam == "mdm" else MaskedLMOpenEvaluator
    return cls_cls(
        model_id=model_spec,
        model=model,
        aa20_ids=aa20_ids,
        mask_id=mask_id,
        pad_id=pad_id,
        cls_id=tokenizer.cls_token_id,
        eos_id=tokenizer.eos_token_id,
        device=eff_dev,
        dtype=dtype_name,
        extra_metadata={"checkpoint_dir": str(ckpt_dir)},
    )


# --------------------------------------------------------------------------- #
# 6. End-to-End Audit Orchestrator
# --------------------------------------------------------------------------- #


def _slice_records(records: Sequence[Any], limit: int) -> list[Any]:
    if limit <= 0 or len(records) <= limit:
        return list(records)
    return list(records[:limit])


def _extract_calibration_context(seen_cath_res: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Extract reference temperatures fitted on ``seen_cath_matched`` for exact out-of-sample transfer."""
    aa20_temps: dict[str, float] = {}
    bpe_temp: float | None = None
    mdm_stratum_temps: list[float] | None = None

    for r_name, st in seen_cath_res.items():
        if not isinstance(st, Mapping):
            continue
        if r_name == "bpe_seq_bits_per_aa":
            cand_t = st.get("_bpe_fitted_temperature", st.get("optimal_temperature"))
            if cand_t is not None and math.isfinite(float(cand_t)):
                bpe_temp = float(cand_t)
        else:
            opt_t = st.get("optimal_temperature")
            if opt_t is not None and math.isfinite(float(opt_t)):
                aa20_temps[r_name] = float(opt_t)
        if r_name == "mdm_16":
            s_temps = st.get("_stratum_temperatures")
            if isinstance(s_temps, Sequence) and len(s_temps) > 0:
                mdm_stratum_temps = [float(t) for t in s_temps]

    ctx: dict[str, Any] = {"aa20_temperatures": aa20_temps}
    if bpe_temp is not None:
        ctx["bpe_temperature"] = bpe_temp
    if mdm_stratum_temps is not None:
        ctx["mdm_stratum_temperatures"] = mdm_stratum_temps
    return ctx


def _strip_private_arrays(obj: Any) -> Any:
    """Recursively strip transient ``_*`` numpy arrays before JSON serialization."""
    if isinstance(obj, Mapping):
        return {str(k): _strip_private_arrays(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private_arrays(v) for v in obj]
    if isinstance(obj, tuple):
        return [_strip_private_arrays(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _build_population_census_summary(bundle: OpenAuditBundle) -> dict[str, Any]:
    """Extract dynamic UniRef50 population residue & cluster totals from ``bundle``."""
    elig_res = sum(int(b.get("total_residues", 0)) for b in bundle.population_buckets_eligible.values())
    elig_cls = sum(int(b.get("n_clusters", 0)) for b in bundle.population_buckets_eligible.values())
    all_res = sum(int(b.get("total_residues", 0)) for b in bundle.population_buckets_all.values())
    all_cls = sum(int(b.get("n_clusters", 0)) for b in bundle.population_buckets_all.values())
    out: dict[str, Any] = {
        "eligible_total_residues": int(elig_res),
        "eligible_total_clusters": int(elig_cls),
        "all_total_residues": int(all_res),
        "all_total_clusters": int(all_cls),
    }
    if isinstance(bundle.manifest.get("population_census"), Mapping):
        out["manifest_census"] = dict(bundle.manifest["population_census"])
    return out


def run_audit_for_model(
    evaluator: OpenModelAuditEvaluator,
    bundle: OpenAuditBundle,
    *,
    batch_size: int = 16,
    n_mlm15_draws: int = DEFAULT_MLM15_DRAWS,
    n_loo_probes: int = DEFAULT_LOO_PROBES,
    n_mdm_strata: int = DEFAULT_MDM_STRATA,
    max_seqs_per_bucket: int = 0,
    max_seqs_per_split: int = 0,
    max_panel_per_group: int = 0,
    eval_seed: int = 20261129,
    seq_reference_bits: float | None = None,
    msa_panel_records: Sequence[Any] | None = None,
    msa_panel_path: Path | str | None = None,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Execute the full quantitative physical exam for one model on ``bundle``."""
    t0 = time.perf_counter()
    ctx = resolve_eval_dist_context(rank, world_size)
    report: dict[str, Any] = {
        "schema_version": AUDIT_REPORT_SCHEMA,
        "created_utc": _now_utc(),
        "bundle_dir": str(bundle.bundle_dir),
        "bundle_schema_version": bundle.manifest.get("schema_version"),
        "population_census": _build_population_census_summary(bundle),
        "model": evaluator.metadata(),
        "eval_config": {
            "batch_size": int(batch_size),
            "n_mlm15_draws": int(n_mlm15_draws),
            "n_loo_probes": int(n_loo_probes),
            "n_mdm_strata": int(n_mdm_strata),
            "max_seqs_per_bucket": int(max_seqs_per_bucket),
            "max_seqs_per_split": int(max_seqs_per_split),
            "max_panel_per_group": int(max_panel_per_group),
            "eval_seed": int(eval_seed),
            "bootstrap_draws": DEFAULT_BOOTSTRAP_DRAWS,
            "bootstrap_seed": DEFAULT_BOOTSTRAP_SEED,
            "H0_bits_aa20": H0_BITS,
        },
    }

    if evaluator.supports_sequence_splits:
        # 1. Evaluate seen_cath_matched FIRST to fit scalar T* (BPE / AA20) & per-stratum T*_s (MDM-16)
        seen_cath_recs = _slice_records(bundle.seen_cath_matched, max_seqs_per_split)
        seen_cath_res = (
            evaluator.evaluate_sequence_split(
                seen_cath_recs,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed + 1,
                calibration_context=None,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            if seen_cath_recs
            else {}
        )
        cal_ctx = _extract_calibration_context(seen_cath_res) if seen_cath_res else None
        report["calibration_transfer"] = {
            "source_split": "seen_cath_matched" if seen_cath_res else None,
            **(cal_ctx or {}),
        }

        # 2. Stratified depth buckets for Horvitz-Thompson corpus bits explained & apparent bits/param
        buckets_grouped = bundle.seen_by_bucket()
        bucket_eval_by_readout: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for b_name in DEPTH_BUCKET_ORDER:
            recs = _slice_records(buckets_grouped.get(b_name, []), max_seqs_per_bucket)
            if not recs:
                continue
            res_b = evaluator.evaluate_sequence_split(
                recs,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed,
                calibration_context=cal_ctx,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )
            for readout_name, stats in res_b.items():
                bucket_eval_by_readout[readout_name][b_name] = stats

        # 3. Evaluate unseen_homolog (combined + independent temporal_post2025 & validated_nonpretrain sublayers)
        hom_recs = _slice_records(bundle.unseen_homolog, max_seqs_per_split)
        hom_temp_recs = _slice_records(
            [r for r in bundle.unseen_homolog if r.sub_stratum == "temporal_post2025_homolog"],
            max_seqs_per_split,
        )
        hom_val_recs = _slice_records(
            [r for r in bundle.unseen_homolog if r.sub_stratum == "validated_nonpretrain_homolog"],
            max_seqs_per_split,
        )

        # 4. Evaluate unseen_fold with STRICT separation of primary AF3/de-novo fold split from diagnostic controls!
        primary_uf_recs = _slice_records(
            [
                r
                for r in bundle.unseen_fold
                if r.sub_stratum in ("unseen_fold_af3_length_matched", "denovo_zero_hit")
            ],
            max_seqs_per_split,
        )
        rare_ctrl_recs = _slice_records(
            [
                r
                for r in bundle.unseen_fold
                if r.sub_stratum in ("rare_seen_topology_control", "orphan_cath_fold")
            ],
            max_seqs_per_split,
        )
        mega_ctrl_recs = _slice_records(
            [r for r in bundle.unseen_fold if r.sub_stratum == "unseen_fold_megascale_miniprotein"],
            max_seqs_per_split,
        )

        def _eval_opt(sub_recs: list[AuditSequenceRecord], seed_off: int) -> dict[str, dict[str, Any]]:
            if not sub_recs:
                return {}
            return evaluator.evaluate_sequence_split(
                sub_recs,
                batch_size=batch_size,
                n_mlm15_draws=n_mlm15_draws,
                n_loo_probes=n_loo_probes,
                n_mdm_strata=n_mdm_strata,
                eval_seed=eval_seed + seed_off,
                calibration_context=cal_ctx,
                rank=ctx.rank,
                world_size=ctx.world_size,
            )

        hom_res = _eval_opt(hom_recs, 2)
        hom_temp_res = _eval_opt(hom_temp_recs, 21)
        hom_val_res = _eval_opt(hom_val_recs, 22)
        primary_uf_res = _eval_opt(primary_uf_recs, 3)
        rare_ctrl_res = _eval_opt(rare_ctrl_recs, 4)
        mega_ctrl_res = _eval_opt(mega_ctrl_recs, 41)

        # 5. Horvitz-Thompson corpus estimator & Eq. (3a)-(3b) three-tier decompositions with B=2,000 bootstrap
        ht_all: dict[str, Any] = {}
        ht_elig: dict[str, Any] = {}
        three_tier_primary: dict[str, Any] = {}
        three_tier_hom_temp: dict[str, Any] = {}
        three_tier_hom_val: dict[str, Any] = {}
        three_tier_rare_ctrl: dict[str, Any] = {}
        three_tier_mega_ctrl: dict[str, Any] = {}

        all_readouts = list(
            dict.fromkeys(
                [
                    *bucket_eval_by_readout.keys(),
                    *seen_cath_res.keys(),
                    *hom_res.keys(),
                    *primary_uf_res.keys(),
                ]
            )
        )

        for readout_name, b_map in bucket_eval_by_readout.items():
            b_boot: dict[str, dict[str, Any]] = {}
            for b_name, st in b_map.items():
                if isinstance(st.get("_replicates_raw"), np.ndarray):
                    entry_b: dict[str, Any] = {"raw": st["_replicates_raw"]}
                    if isinstance(st.get("_replicates_cal"), np.ndarray):
                        entry_b["cal"] = st["_replicates_cal"]
                    b_boot[b_name] = entry_b
            ht_all[readout_name] = compute_horvitz_thompson_corpus_estimate(
                b_map,
                bundle.population_buckets_all,
                n_params_non_emb=evaluator.n_non_embedding_params_total,
                n_non_embedding_params_active=evaluator.n_non_embedding_params_active,
                n_params_total=evaluator.n_params_total,
                bucket_bootstrap_replicates=b_boot if b_boot else None,
            )
            ht_elig[readout_name] = compute_horvitz_thompson_corpus_estimate(
                b_map,
                bundle.population_buckets_eligible,
                n_params_non_emb=evaluator.n_non_embedding_params_total,
                n_non_embedding_params_active=evaluator.n_non_embedding_params_active,
                n_params_total=evaluator.n_params_total,
                bucket_bootstrap_replicates=b_boot if b_boot else None,
            )

        def _pack_reps(st: Mapping[str, Any] | None) -> dict[str, np.ndarray] | None:
            if st is None or not isinstance(st.get("_replicates_raw"), np.ndarray):
                return None
            d: dict[str, np.ndarray] = {"raw": st["_replicates_raw"]}
            if isinstance(st.get("_replicates_cal"), np.ndarray):
                d["cal"] = st["_replicates_cal"]
            return d

        def _build_3tier_for_pair(
            r_name: str,
            h_hom_map: Mapping[str, Mapping[str, Any]],
            h_uf_map: Mapping[str, Mapping[str, Any]],
        ) -> dict[str, Any] | None:
            if r_name not in h_hom_map or r_name not in h_uf_map:
                return None
            hom_st = h_hom_map[r_name]
            uf_st = h_uf_map[r_name]
            seen_st = seen_cath_res.get(r_name)
            if seen_st is not None and seen_st.get("bits_per_res") is not None:
                h_seen = float(seen_st["bits_per_res"])
                h_seen_cal = seen_st.get("calibrated_bits_per_res")
                seen_reps = _pack_reps(seen_st)
            elif r_name in ht_all:
                h_seen = float(ht_all[r_name]["corpus_weighted_H_bits_per_res"])
                h_seen_cal = None
                seen_reps = None
            else:
                return None
            return compute_three_tier_decomposition(
                h_seen,
                float(hom_st["bits_per_res"]),
                float(uf_st["bits_per_res"]),
                h_seen_cal=h_seen_cal,
                h_unseen_homolog_cal=hom_st.get("calibrated_bits_per_res"),
                h_unseen_fold_cal=uf_st.get("calibrated_bits_per_res"),
                seen_replicates=seen_reps,
                unseen_homolog_replicates=_pack_reps(hom_st),
                unseen_fold_replicates=_pack_reps(uf_st),
            )

        for r_name in all_readouts:
            t_prim = _build_3tier_for_pair(r_name, hom_res, primary_uf_res)
            if t_prim is not None:
                three_tier_primary[r_name] = t_prim
            t_ht = _build_3tier_for_pair(r_name, hom_temp_res, primary_uf_res)
            if t_ht is not None:
                three_tier_hom_temp[r_name] = t_ht
            t_hv = _build_3tier_for_pair(r_name, hom_val_res, primary_uf_res)
            if t_hv is not None:
                three_tier_hom_val[r_name] = t_hv
            t_rc = _build_3tier_for_pair(r_name, hom_res, rare_ctrl_res)
            if t_rc is not None:
                three_tier_rare_ctrl[r_name] = t_rc
            t_mc = _build_3tier_for_pair(r_name, hom_res, mega_ctrl_res)
            if t_mc is not None:
                three_tier_mega_ctrl[r_name] = t_mc

        seq_splits_out: dict[str, Any] = {
            "seen_pretrain_buckets": dict(bucket_eval_by_readout),
            "seen_cath_matched": seen_cath_res,
            "unseen_homolog": hom_res,
            # Primary unseen_fold + backward-compatible alias pointing to the exact same primary split!
            "unseen_fold_af3_length_matched": primary_uf_res,
            "unseen_fold_denovo_zero_hit": primary_uf_res,
            # Diagnostic controls (NEVER mixed into primary unseen_fold!)
            "rare_seen_topology_control": rare_ctrl_res,
            "unseen_fold_orphan_cath": rare_ctrl_res,
        }
        if hom_temp_res:
            seq_splits_out["unseen_homolog_temporal_post2025"] = hom_temp_res
        if hom_val_res:
            seq_splits_out["unseen_homolog_validated_nonpretrain"] = hom_val_res
        if mega_ctrl_res:
            seq_splits_out["unseen_fold_megascale_miniprotein"] = mega_ctrl_res

        report["sequence_splits"] = seq_splits_out
        report["horvitz_thompson_all_uniref50"] = ht_all
        report["horvitz_thompson_eligible_uniref50"] = ht_elig
        report["three_tier_eq3a_primary"] = three_tier_primary
        report["three_tier_eq3a_denovo_unseen_fold"] = three_tier_primary
        report["three_tier_eq3a_rare_seen_topology_control"] = three_tier_rare_ctrl
        report["three_tier_eq3a_orphan_unseen_fold"] = three_tier_rare_ctrl
        if three_tier_hom_temp:
            report["three_tier_eq3a_temporal_post2025_homolog"] = three_tier_hom_temp
        if three_tier_hom_val:
            report["three_tier_eq3a_validated_nonpretrain_homolog"] = three_tier_hom_val
        if three_tier_mega_ctrl:
            report["three_tier_eq3a_megascale_miniprotein_control"] = three_tier_mega_ctrl

    if evaluator.supports_3d_panel and bundle.paired_3d_panel:
        by_grp: dict[str, list[Paired3DRecord]] = defaultdict(list)
        for rec in bundle.paired_3d_panel:
            by_grp[rec.domain_group].append(rec)
        panel_selected: list[Paired3DRecord] = []
        for g in sorted(by_grp.keys()):
            panel_selected.extend(_slice_records(by_grp[g], max_panel_per_group))
        coords_map = {r.coords_key: bundle.load_coords(r.coords_key) for r in panel_selected}
        report["paired_3d_panel"] = evaluator.evaluate_3d_panel(
            panel_selected,
            coords_map,
            batch_size=batch_size,
            n_mlm15_draws=n_mlm15_draws,
            n_loo_probes=n_loo_probes,
            n_mdm_strata=n_mdm_strata,
            eval_seed=eval_seed + 5,
            seq_reference_bits=seq_reference_bits,
            rank=ctx.rank,
            world_size=ctx.world_size,
        )

    if evaluator.supports_msa_panel:
        eff_msa_recs = list(msa_panel_records) if msa_panel_records is not None else []
        if not eff_msa_recs:
            cand_msa_paths: list[Path] = []
            if msa_panel_path is not None:
                cand_msa_paths.append(Path(msa_panel_path).expanduser())
            cand_msa_paths.append(bundle.bundle_dir / "splits" / "msa_panel.jsonl")
            for mp in cand_msa_paths:
                if mp.is_file():
                    eff_msa_recs = [
                        SimpleNamespace(**json.loads(line))
                        for line in mp.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    break
        if eff_msa_recs:
            if max_panel_per_group > 0:
                eff_msa_recs = eff_msa_recs[: max(1, int(max_panel_per_group))]
            report["msa_panel"] = evaluator.evaluate_msa_panel(
                eff_msa_recs,
                batch_size=max(1, min(int(batch_size), 16)),
                n_mlm15_draws=n_mlm15_draws,
                eval_seed=eval_seed + 7,
            )

    report["wall_seconds"] = round(time.perf_counter() - t0, 3)
    return _strip_private_arrays(report)
