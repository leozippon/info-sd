"""Canonical 65-arm cross-paradigm roster and precision-aware stage resolvers.

This module provides a single authoritative metadata registry and deterministic
artifact resolver spanning:

* The 33 pre-registered unconditional causal/joint/text arms
  (``src.infosd.interactions.pairwise_epistasis.ROSTER``), kept strictly
  unmodified.
* The 32 cross-paradigm general-PLM arms evaluated in ``general_plm_20261120``
  (29 single-sequence arms + 3 multi-sequence MSA context arms).

Every stage resolver follows the exact ``torch.float32``-preferred
deduplication rule of ``scripts/general_plm/fit_general_plm_summary.py``:
``float32/float64`` (rank 2) beats ``bfloat16`` (rank 1), breaking ties by the
newest run directory timestamp.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

_PREREGISTERED_ROSTER = ('bygpt5-base-en', 'bygpt5-medium-en', 'bygpt5-small-en', 'dialogpt-small', 'galactica-1.3b', 'galactica-125m', 'galactica-30b', 'galactica-6.7b', 'gpt2', 'gpt2-large', 'gpt2-medium', 'gpt2-xl', 'instructprotein', 'llama-2-7b', 'llama-3.2-3b', 'progen2-base', 'progen2-large', 'progen2-medium', 'progen2-small', 'progen2-xlarge', 'progen3-112m', 'progen3-3b', 'prollama', 'prollama-stage-1', 'proteinglm-7b-clm', 'protgpt2', 'protgpt3-1.3b', 'qwen2.5-0.5b', 'qwen2.5-0.5b-instruct', 'qwen2.5-32b', 'qwen2.5-7b', 'qwen3-8b-base', 'rita-xl')

REPO_ROOT = Path(__file__).resolve().parents[3]

#: Default output root for unified single-yardstick artifacts (created by runners, never on import).
UNIFIED_OUTPUT_DIR = Path("results/extensions/unified_yardstick_20261124")

#: Canonical display ordering of model paradigms for tables and figures (65-arm core).
PARADIGM_ORDER: tuple[str, ...] = (
    "causal_text",
    "causal_joint",
    "causal_adaptation",
    "causal_protein",
    "masked_lm",
    "structure_aware_mlm",
    "discrete_diffusion",
    "multiseq_msa",
)

#: Extended paradigm ordering across the full 80-arm universe (65 core + DPLM-2 + ProteinMPNN).
PARADIGM_ORDER_80: tuple[str, ...] = (
    *PARADIGM_ORDER,
    "multimodal_diffusion",
    "inverse_folding_gnn",
)

#: Extended paradigm ordering across the full 84-arm universe (80 + 4 DiMA continuous latent diffusion).
PARADIGM_ORDER_84: tuple[str, ...] = (
    *PARADIGM_ORDER_80,
    "continuous_latent_diffusion",
)

_PARADIGM_RANK: Mapping[str, int] = MappingProxyType(
    {paradigm: idx for idx, paradigm in enumerate(PARADIGM_ORDER_84)}
)

VALID_MODALITIES = frozenset(
    {"text", "joint", "protein", "protein_multimodal", "structure_to_sequence"}
)
VALID_VOCAB_TYPES = frozenset(
    {
        "bpe",
        "byte",
        "aa20",
        "aa20_bpe",
        "aa20_3di",
        "aa20_vqvae",
        "aa20_lfq8192",
        "aa20_lfq13bit",
        "aa20_backbone3d",
        "aa20_continuous_latent",
    }
)
VALID_ORIGIN_COHORTS = frozenset(
    {
        "preregistered_33",
        "expanded_32",
        "expanded_15_struct",
        "expanded_4_dima",
        "open_audit_companions",
    }
)


@dataclass(frozen=True)
class ArmMetadata:
    """Authoritative metadata for one arm in the unified 65-arm benchmark universe."""

    arm_id: str
    display_name: str
    family: str
    paradigm: str
    modality: str
    architecture: str
    params_m: float
    vocab_type: str
    is_single_sequence: bool
    has_r1_raw_readout_1024: bool
    origin_cohort: str

    def __post_init__(self) -> None:
        if self.paradigm not in _PARADIGM_RANK:
            raise ValueError(f"{self.arm_id}: unknown paradigm {self.paradigm!r}")
        if self.modality not in VALID_MODALITIES:
            raise ValueError(f"{self.arm_id}: unknown modality {self.modality!r}")
        if self.vocab_type not in VALID_VOCAB_TYPES:
            raise ValueError(f"{self.arm_id}: unknown vocab_type {self.vocab_type!r}")
        if self.origin_cohort not in VALID_ORIGIN_COHORTS:
            raise ValueError(f"{self.arm_id}: unknown origin_cohort {self.origin_cohort!r}")
        if not (self.params_m > 0.0):
            raise ValueError(f"{self.arm_id}: params_m must be positive, got {self.params_m!r}")


def _arm(
    arm_id: str,
    display_name: str,
    family: str,
    paradigm: str,
    modality: str,
    architecture: str,
    params_m: float,
    vocab_type: str,
    *,
    is_single_sequence: bool = True,
    has_r1_raw_readout_1024: bool = False,
    origin_cohort: str,
) -> ArmMetadata:
    return ArmMetadata(
        arm_id=arm_id,
        display_name=display_name,
        family=family,
        paradigm=paradigm,
        modality=modality,
        architecture=architecture,
        params_m=float(params_m),
        vocab_type=vocab_type,
        is_single_sequence=is_single_sequence,
        has_r1_raw_readout_1024=has_r1_raw_readout_1024,
        origin_cohort=origin_cohort,
    )


_ALL_METADATA_LIST: tuple[ArmMetadata, ...] = (
    # --------------------------------------------------------- causal_text (15)
    _arm("bygpt5-small-en", "ByGPT5-small", "ByGPT5", "causal_text", "text", "t5_decoder", 54.0, "byte", origin_cohort="preregistered_33"),
    _arm("bygpt5-base-en", "ByGPT5-base", "ByGPT5", "causal_text", "text", "t5_decoder", 117.0, "byte", origin_cohort="preregistered_33"),
    _arm("bygpt5-medium-en", "ByGPT5-medium", "ByGPT5", "causal_text", "text", "t5_decoder", 292.0, "byte", origin_cohort="preregistered_33"),
    _arm("dialogpt-small", "DialoGPT-small", "DialoGPT", "causal_text", "text", "gpt2", 124.0, "bpe", origin_cohort="preregistered_33"),
    _arm("gpt2", "GPT-2-small", "GPT2", "causal_text", "text", "gpt2", 124.0, "bpe", origin_cohort="preregistered_33"),
    _arm("gpt2-medium", "GPT-2-medium", "GPT2", "causal_text", "text", "gpt2", 355.0, "bpe", origin_cohort="preregistered_33"),
    _arm("gpt2-large", "GPT-2-large", "GPT2", "causal_text", "text", "gpt2", 774.0, "bpe", origin_cohort="preregistered_33"),
    _arm("gpt2-xl", "GPT-2-XL", "GPT2", "causal_text", "text", "gpt2", 1558.0, "bpe", origin_cohort="preregistered_33"),
    _arm("llama-3.2-3b", "Llama-3.2-3B", "Llama3", "causal_text", "text", "llama", 3210.0, "bpe", origin_cohort="preregistered_33"),
    _arm("llama-2-7b", "Llama-2-7B", "Llama2", "causal_text", "text", "llama", 6740.0, "bpe", origin_cohort="preregistered_33"),
    _arm("qwen2.5-0.5b", "Qwen2.5-0.5B", "Qwen2.5", "causal_text", "text", "qwen2", 494.0, "bpe", origin_cohort="preregistered_33"),
    _arm("qwen2.5-0.5b-instruct", "Qwen2.5-0.5B-Instruct", "Qwen2.5", "causal_text", "text", "qwen2", 494.0, "bpe", origin_cohort="preregistered_33"),
    _arm("qwen2.5-7b", "Qwen2.5-7B", "Qwen2.5", "causal_text", "text", "qwen2", 7620.0, "bpe", origin_cohort="preregistered_33"),
    _arm("qwen2.5-32b", "Qwen2.5-32B", "Qwen2.5", "causal_text", "text", "qwen2", 32800.0, "bpe", origin_cohort="preregistered_33"),
    _arm("qwen3-8b-base", "Qwen3-8B-Base", "Qwen3", "causal_text", "text", "qwen3", 8190.0, "bpe", origin_cohort="preregistered_33"),
    # --------------------------------------------------------- causal_joint (5)
    _arm("galactica-125m", "Galactica-125M", "Galactica", "causal_joint", "joint", "opt", 125.0, "bpe", origin_cohort="preregistered_33"),
    _arm("galactica-1.3b", "Galactica-1.3B", "Galactica", "causal_joint", "joint", "opt", 1300.0, "bpe", origin_cohort="preregistered_33"),
    _arm("galactica-6.7b", "Galactica-6.7B", "Galactica", "causal_joint", "joint", "opt", 6700.0, "bpe", origin_cohort="preregistered_33"),
    _arm("galactica-30b", "Galactica-30B", "Galactica", "causal_joint", "joint", "opt", 30000.0, "bpe", origin_cohort="preregistered_33"),
    _arm("instructprotein", "InstructProtein", "InstructProtein", "causal_joint", "joint", "opt", 1300.0, "bpe", origin_cohort="preregistered_33"),
    # ---------------------------------------------------- causal_adaptation (2)
    _arm("prollama-stage-1", "ProLLaMA-Stage-1", "ProLLaMA", "causal_adaptation", "joint", "llama", 7000.0, "aa20", origin_cohort="preregistered_33"),
    _arm("prollama", "ProLLaMA", "ProLLaMA", "causal_adaptation", "joint", "llama", 7000.0, "aa20", origin_cohort="preregistered_33"),
    # ------------------------------------------------------ causal_protein (18)
    _arm("progen2-small", "ProGen2-small", "ProGen2", "causal_protein", "protein", "progen", 151.0, "aa20", origin_cohort="preregistered_33"),
    _arm("progen2-base", "ProGen2-base", "ProGen2", "causal_protein", "protein", "progen", 764.0, "aa20", origin_cohort="preregistered_33"),
    _arm("progen2-medium", "ProGen2-medium", "ProGen2", "causal_protein", "protein", "progen", 764.0, "aa20", origin_cohort="preregistered_33"),
    _arm("progen2-large", "ProGen2-large", "ProGen2", "causal_protein", "protein", "progen", 2700.0, "aa20", origin_cohort="preregistered_33"),
    _arm("progen2-xlarge", "ProGen2-xlarge", "ProGen2", "causal_protein", "protein", "progen", 6400.0, "aa20", origin_cohort="preregistered_33"),
    _arm("progen3-112m", "ProGen3-112M", "ProGen3", "causal_protein", "protein", "progen3_moe", 112.0, "aa20", origin_cohort="preregistered_33"),
    _arm("progen3-219m", "ProGen3-219M", "ProGen3", "causal_protein", "protein", "progen3_moe", 219.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("progen3-339m", "ProGen3-339M", "ProGen3", "causal_protein", "protein", "progen3_moe", 339.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("progen3-762m", "ProGen3-762M", "ProGen3", "causal_protein", "protein", "progen3_moe", 762.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("progen3-1b", "ProGen3-1B", "ProGen3", "causal_protein", "protein", "progen3_moe", 1000.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("progen3-3b", "ProGen3-3B", "ProGen3", "causal_protein", "protein", "progen3_moe", 3000.0, "aa20", origin_cohort="preregistered_33"),
    _arm("protgpt2", "ProtGPT2", "ProtGPT2", "causal_protein", "protein", "gpt2", 738.0, "aa20_bpe", origin_cohort="preregistered_33"),
    _arm("protgpt3-112m", "ProtGPT3-112M", "ProtGPT3", "causal_protein", "protein", "mixtral_moe", 112.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("protgpt3-1.3b", "ProtGPT3-1.3B", "ProtGPT3", "causal_protein", "protein", "mixtral_moe", 1300.0, "aa20", origin_cohort="preregistered_33"),
    _arm("protgpt3-10b", "ProtGPT3-10B", "ProtGPT3", "causal_protein", "protein", "mixtral_moe", 10000.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("dayhoff-170m", "Dayhoff-170M", "Dayhoff", "causal_protein", "protein", "jamba_hybrid", 170.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("rita-xl", "RITA-XL", "RITA", "causal_protein", "protein", "rita", 1200.0, "aa20", origin_cohort="preregistered_33"),
    _arm("proteinglm-7b-clm", "ProteinGLM-7B-CLM", "ProteinGLM", "causal_protein", "protein", "glm", 7000.0, "aa20", origin_cohort="preregistered_33"),
    # ----------------------------------------------------------- masked_lm (15)
    _arm("esm2-8m", "ESM2-8M", "ESM2", "masked_lm", "protein", "esm2", 7.8, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("esm2-35m", "ESM2-35M", "ESM2", "masked_lm", "protein", "esm2", 34.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("esm2-150m", "ESM2-150M", "ESM2", "masked_lm", "protein", "esm2", 148.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("esm2-650m", "ESM2-650M", "ESM2", "masked_lm", "protein", "esm2", 651.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("esm2-3b", "ESM2-3B", "ESM2", "masked_lm", "protein", "esm2", 2840.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("esm2-15b", "ESM2-15B", "ESM2", "masked_lm", "protein", "esm2", 14900.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("esmc-300m", "ESM C-300M", "ESMC", "masked_lm", "protein", "esmc", 300.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("esmc-600m", "ESM C-600M", "ESMC", "masked_lm", "protein", "esmc", 600.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("esmc-6b", "ESM C-6B", "ESMC", "masked_lm", "protein", "esmc", 6000.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("amplify-120m", "AMPLIFY-120M", "AMPLIFY", "masked_lm", "protein", "amplify", 120.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("amplify-350m", "AMPLIFY-350M", "AMPLIFY", "masked_lm", "protein", "amplify", 350.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("proteinglm-1b-mlm", "ProteinGLM-1B-MLM", "ProteinGLM-MLM", "masked_lm", "protein", "proteinglm_mlm", 1000.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("proteinglm-3b-mlm", "ProteinGLM-3B-MLM", "ProteinGLM-MLM", "masked_lm", "protein", "proteinglm_mlm", 3000.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("proteinglm-10b-mlm", "ProteinGLM-10B-MLM", "ProteinGLM-MLM", "masked_lm", "protein", "proteinglm_mlm", 10000.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("prime-690m", "Prime-690M", "Prime", "masked_lm", "protein", "prime_mlm", 690.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    # -------------------------------------------------- structure_aware_mlm (3)
    _arm("saprot-35m", "SaProt-35M", "SaProt", "structure_aware_mlm", "protein_multimodal", "saprot", 35.0, "aa20_3di", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("saprot-650m", "SaProt-650M", "SaProt", "structure_aware_mlm", "protein_multimodal", "saprot", 650.0, "aa20_3di", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("saprot-1.3b", "SaProt-1.3B", "SaProt", "structure_aware_mlm", "protein_multimodal", "saprot", 1300.0, "aa20_3di", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    # --------------------------------------------------- discrete_diffusion (4)
    _arm("dplm-150m", "DPLM-150M", "DPLM", "discrete_diffusion", "protein", "esm2", 150.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("dplm-650m", "DPLM-650M", "DPLM", "discrete_diffusion", "protein", "esm2", 650.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("dplm-3b", "DPLM-3B", "DPLM", "discrete_diffusion", "protein", "esm2", 3000.0, "aa20", has_r1_raw_readout_1024=True, origin_cohort="expanded_32"),
    _arm("esm3-1.4b", "ESM3-1.4B", "ESM3", "discrete_diffusion", "protein_multimodal", "esm3_multimodal", 1400.0, "aa20_vqvae", has_r1_raw_readout_1024=False, origin_cohort="expanded_32"),
    # --------------------------------------------------------- multiseq_msa (3)
    _arm("msa-transformer-100m", "MSA-Transformer-100M", "MSA-Transformer", "multiseq_msa", "protein", "msa_transformer", 100.0, "aa20", is_single_sequence=False, has_r1_raw_readout_1024=False, origin_cohort="expanded_32"),
    _arm("protgpt3-msa", "ProtGPT3-MSA", "ProtGPT3-MSA", "multiseq_msa", "protein", "mixtral_moe", 1300.0, "aa20", is_single_sequence=False, has_r1_raw_readout_1024=False, origin_cohort="expanded_32"),
    _arm("dayhoff-3b-msa", "Dayhoff-3B-MSA", "Dayhoff-MSA", "multiseq_msa", "protein", "jamba_hybrid", 3000.0, "aa20", is_single_sequence=False, has_r1_raw_readout_1024=False, origin_cohort="expanded_32"),
    # ------------------------------------------------- multimodal_diffusion (4)
    _arm("dplm2-150m", "DPLM-2-150M", "DPLM-2", "multimodal_diffusion", "protein_multimodal", "dplm2_esm", 150.0, "aa20_lfq8192", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("dplm2-650m", "DPLM-2-650M", "DPLM-2", "multimodal_diffusion", "protein_multimodal", "dplm2_esm", 650.0, "aa20_lfq8192", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("dplm2-bit-650m", "DPLM-2-Bit-650M", "DPLM-2-Bit", "multimodal_diffusion", "protein_multimodal", "dplm2_bit_esm", 650.0, "aa20_lfq13bit", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("dplm2-3b", "DPLM-2-3B", "DPLM-2", "multimodal_diffusion", "protein_multimodal", "dplm2_esm", 3000.0, "aa20_lfq8192", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    # ------------------------------------------------- inverse_folding_gnn (11)
    _arm("proteinmpnn-v-002", "ProteinMPNN-v48-0.02A", "ProteinMPNN-Vanilla", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn", 1.66, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("proteinmpnn-v-010", "ProteinMPNN-v48-0.10A", "ProteinMPNN-Vanilla", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn", 1.66, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("proteinmpnn-v-020", "ProteinMPNN-v48-0.20A", "ProteinMPNN-Vanilla", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn", 1.66, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("proteinmpnn-v-030", "ProteinMPNN-v48-0.30A", "ProteinMPNN-Vanilla", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn", 1.66, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("proteinmpnn-s-002", "ProteinMPNN-Soluble-0.02A", "ProteinMPNN-Soluble", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn", 1.66, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("proteinmpnn-s-010", "ProteinMPNN-Soluble-0.10A", "ProteinMPNN-Soluble", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn", 1.66, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("proteinmpnn-s-020", "ProteinMPNN-Soluble-0.20A", "ProteinMPNN-Soluble", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn", 1.66, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("proteinmpnn-s-030", "ProteinMPNN-Soluble-0.30A", "ProteinMPNN-Soluble", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn", 1.66, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("proteinmpnn-ca-002", "ProteinMPNN-CA-0.02A", "ProteinMPNN-CA", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn_ca", 1.65, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("proteinmpnn-ca-010", "ProteinMPNN-CA-0.10A", "ProteinMPNN-CA", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn_ca", 1.65, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    _arm("proteinmpnn-ca-020", "ProteinMPNN-CA-0.20A", "ProteinMPNN-CA", "inverse_folding_gnn", "structure_to_sequence", "proteinmpnn_ca", 1.65, "aa20_backbone3d", has_r1_raw_readout_1024=True, origin_cohort="expanded_15_struct"),
    # ------------------------------------------ continuous_latent_diffusion (4)
    _arm("dima-esm2-8m", "DiMA-ESM2-8M", "DiMA", "continuous_latent_diffusion", "protein", "dima_unet_esm2", 43.0, "aa20_continuous_latent", has_r1_raw_readout_1024=True, origin_cohort="expanded_4_dima"),
    _arm("dima-saprot-35m", "DiMA-SaProt-35M", "DiMA", "continuous_latent_diffusion", "protein_multimodal", "dima_unet_saprot", 70.0, "aa20_continuous_latent", has_r1_raw_readout_1024=True, origin_cohort="expanded_4_dima"),
    _arm("dima-esm2-3b", "DiMA-ESM2-3B", "DiMA", "continuous_latent_diffusion", "protein", "dima_unet_esm2", 2875.0, "aa20_continuous_latent", has_r1_raw_readout_1024=True, origin_cohort="expanded_4_dima"),
    _arm("dima-cheap-1024", "DiMA-CHEAP-1024", "DiMA", "continuous_latent_diffusion", "protein", "dima_unet_cheap", 2880.0, "aa20_continuous_latent", has_r1_raw_readout_1024=True, origin_cohort="expanded_4_dima"),
    # --------------------------------------------- open_audit_companions (9)
    _arm("progen2-small-mix7", "ProGen2-small-mix7", "ProGen2", "causal_protein", "protein", "progen", 151.0, "aa20", origin_cohort="open_audit_companions"),
    _arm("progen2-small-hugohrban", "ProGen2-small-hugohrban", "ProGen2", "causal_protein", "protein", "progen", 151.0, "aa20", origin_cohort="open_audit_companions"),
    _arm("protgpt3-112m-dpo", "ProtGPT3-112M-DPO", "ProtGPT3", "causal_protein", "protein", "mixtral_moe", 112.0, "aa20", origin_cohort="open_audit_companions"),
    _arm("protgpt3-1.3b-dpo", "ProtGPT3-1.3B-DPO", "ProtGPT3", "causal_protein", "protein", "mixtral_moe", 1300.0, "aa20", origin_cohort="open_audit_companions"),
    _arm("protgpt3-10b-dpo", "ProtGPT3-10B-DPO", "ProtGPT3", "causal_protein", "protein", "mixtral_moe", 10000.0, "aa20", origin_cohort="open_audit_companions"),
    _arm("zymctrl", "ZymCTRL", "ZymCTRL", "causal_protein", "protein", "gpt2", 738.0, "aa20", origin_cohort="open_audit_companions"),
    _arm("saprot-650m-pdb", "SaProt-650M-PDB", "SaProt", "structure_aware_mlm", "protein_multimodal", "saprot", 650.0, "aa20_3di", origin_cohort="open_audit_companions"),
    _arm("prodit-321m", "ProDiT-321M", "ProDiT", "multimodal_diffusion", "protein_multimodal", "prodit_dit", 321.874, "aa20_backbone3d", origin_cohort="open_audit_companions"),
    _arm("prodit-576m", "ProDiT-576M", "ProDiT", "multimodal_diffusion", "protein_multimodal", "prodit_dit", 576.288, "aa20_backbone3d", origin_cohort="open_audit_companions"),
)

#: Immutable arm-id -> ArmMetadata mapping over all registered arms (84 unified + open-audit companions).
ARM_METADATA: Mapping[str, ArmMetadata] = MappingProxyType(
    {meta.arm_id: meta for meta in _ALL_METADATA_LIST}
)

if len(ARM_METADATA) != len(_ALL_METADATA_LIST):
    raise AssertionError("Duplicate arm_id in unified roster declaration")

#: Canonical aliases accepted by ``open_model_audit`` and ``get_arm_metadata``.
OPEN_AUDIT_MODEL_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "esm3-sm-open-v1": "esm3-1.4b",
        "esm3_sm_open_v1": "esm3-1.4b",
        "prollama_stage_1": "prollama-stage-1",
        "msa-transformer": "msa-transformer-100m",
        "esm_msa1b_t12_100m_ur50s": "msa-transformer-100m",
        "prodit_321m": "prodit-321m",
        "prodit_576m": "prodit-576m",
    }
)


def _paradigm_scale_key(arm_id: str) -> tuple[int, str, float, str]:
    canonical = OPEN_AUDIT_MODEL_ALIASES.get(arm_id, arm_id)
    meta = ARM_METADATA[canonical]
    return (_PARADIGM_RANK[meta.paradigm], meta.family.lower(), meta.params_m, arm_id)


#: Provenance cohorts (metadata only; disjoint by construction).
PREREGISTERED_33_ARMS: tuple[str, ...] = tuple(
    sorted(meta.arm_id for meta in _ALL_METADATA_LIST if meta.origin_cohort == "preregistered_33")
)
EXPANDED_32_ARMS: tuple[str, ...] = tuple(
    sorted(meta.arm_id for meta in _ALL_METADATA_LIST if meta.origin_cohort == "expanded_32")
)
DPLM2_4_ARMS: tuple[str, ...] = (
    "dplm2-150m",
    "dplm2-650m",
    "dplm2-bit-650m",
    "dplm2-3b",
)
PROTEINMPNN_11_ARMS: tuple[str, ...] = (
    "proteinmpnn-v-002",
    "proteinmpnn-v-010",
    "proteinmpnn-v-020",
    "proteinmpnn-v-030",
    "proteinmpnn-s-002",
    "proteinmpnn-s-010",
    "proteinmpnn-s-020",
    "proteinmpnn-s-030",
    "proteinmpnn-ca-002",
    "proteinmpnn-ca-010",
    "proteinmpnn-ca-020",
)
EXPANDED_15_STRUCT_ARMS: tuple[str, ...] = (*DPLM2_4_ARMS, *PROTEINMPNN_11_ARMS)
DIMA_4_ARMS: tuple[str, ...] = (
    "dima-esm2-8m",
    "dima-esm2-3b",
    "dima-saprot-35m",
    "dima-cheap-1024",
)
EXPANDED_19_NEW_ARMS: tuple[str, ...] = (*EXPANDED_15_STRUCT_ARMS, *DIMA_4_ARMS)

#: Core 65 unique arms ordered by (paradigm, family, parameter scale) — preserved intact.
UNIFIED_65_ARMS: tuple[str, ...] = tuple(
    sorted(
        (
            meta.arm_id
            for meta in _ALL_METADATA_LIST
            if meta.origin_cohort in ("preregistered_33", "expanded_32")
        ),
        key=_paradigm_scale_key,
    )
)
#: Core 62 unique single-sequence arms (33 pre-registered + 29 expanded).
UNIFIED_62_SINGLE_SEQUENCE_ARMS: tuple[str, ...] = tuple(
    arm_id for arm_id in UNIFIED_65_ARMS if ARM_METADATA[arm_id].is_single_sequence
)
#: The 3 multi-sequence MSA context arms (R4-only).
UNIFIED_3_MSA_CONTEXT_ARMS: tuple[str, ...] = (
    "msa-transformer-100m",
    "protgpt3-msa",
    "dayhoff-3b-msa",
)

#: Full 80 unique arms ordered by (paradigm, family, parameter scale) — preserved intact.
UNIFIED_80_ARMS: tuple[str, ...] = tuple(
    sorted(
        (
            meta.arm_id
            for meta in _ALL_METADATA_LIST
            if meta.origin_cohort in ("preregistered_33", "expanded_32", "expanded_15_struct")
        ),
        key=_paradigm_scale_key,
    )
)
#: Full 77 unique single-target arms (62 core single-sequence + 4 DPLM-2 + 11 ProteinMPNN).
UNIFIED_77_SINGLE_TARGET_ARMS: tuple[str, ...] = tuple(
    arm_id for arm_id in UNIFIED_80_ARMS if ARM_METADATA[arm_id].is_single_sequence
)

#: Full 84 unique arms ordered by (paradigm, family, parameter scale) (80 + 4 DiMA).
UNIFIED_84_ARMS: tuple[str, ...] = tuple(
    sorted(
        (
            meta.arm_id
            for meta in _ALL_METADATA_LIST
            if meta.origin_cohort
            in ("preregistered_33", "expanded_32", "expanded_15_struct", "expanded_4_dima")
        ),
        key=_paradigm_scale_key,
    )
)
#: Full 81 unique single-target arms (77 + 4 DiMA).
UNIFIED_81_SINGLE_TARGET_ARMS: tuple[str, ...] = tuple(
    arm_id for arm_id in UNIFIED_84_ARMS if ARM_METADATA[arm_id].is_single_sequence
)

#: Canonical 79 open-source model weights evaluated in ``s3_1`` (``open_model_audit``).
OPEN_AUDIT_79_MODELS: tuple[str, ...] = (
    # Masked LMs (15)
    "esm2-8m",
    "esm2-35m",
    "esm2-150m",
    "esm2-650m",
    "esm2-3b",
    "esm2-15b",
    "esmc-300m",
    "esmc-600m",
    "esmc-6b",
    "amplify-120m",
    "amplify-350m",
    "proteinglm-1b-mlm",
    "proteinglm-3b-mlm",
    "proteinglm-10b-mlm",
    "prime-690m",
    # Discrete diffusion (3)
    "dplm-150m",
    "dplm-650m",
    "dplm-3b",
    # Protein causal AR & alignment pairs (23)
    "progen2-small",
    "progen2-base",
    "progen2-medium",
    "progen2-large",
    "progen2-xlarge",
    "progen2-small-mix7",
    "progen3-112m",
    "progen3-219m",
    "progen3-339m",
    "progen3-762m",
    "progen3-1b",
    "progen3-3b",
    "protgpt3-112m",
    "protgpt3-1.3b",
    "protgpt3-10b",
    "protgpt3-112m-dpo",
    "protgpt3-1.3b-dpo",
    "protgpt3-10b-dpo",
    "proteinglm-7b-clm",
    "rita-xl",
    "dayhoff-170m",
    "protgpt2",
    "zymctrl",
    # Multimodal 3D, multi-track & MSA (16)
    "saprot-35m",
    "saprot-650m",
    "saprot-650m-pdb",
    "saprot-1.3b",
    "dplm2-150m",
    "dplm2-650m",
    "dplm2-bit-650m",
    "dplm2-3b",
    "esm3-sm-open-v1",
    "proteinmpnn-v-002",
    "proteinmpnn-v-020",
    "proteinmpnn-s-020",
    "proteinmpnn-ca-020",
    "msa-transformer-100m",
    "protgpt3-msa",
    "dayhoff-3b-msa",
    # Joint science/protein causal & adapted LLMs (7)
    "galactica-125m",
    "galactica-1.3b",
    "galactica-6.7b",
    "galactica-30b",
    "instructprotein",
    "prollama-stage-1",
    "prollama",
    # Pure-text causal controls (15)
    "bygpt5-small-en",
    "bygpt5-base-en",
    "bygpt5-medium-en",
    "dialogpt-small",
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "gpt2-xl",
    "llama-3.2-3b",
    "llama-2-7b",
    "qwen2.5-0.5b",
    "qwen2.5-0.5b-instruct",
    "qwen2.5-7b",
    "qwen2.5-32b",
    "qwen3-8b-base",
)
#: Multimodal continuous-3D + discrete-sequence diffusion ProDiT companion controls.
PRODIT_COMPANION_MODELS: tuple[str, ...] = ("prodit-321m", "prodit-576m")
#: Additional SFT / multimodal companion checkpoints supported by ``open_model_audit``.
OPEN_AUDIT_COMPANION_MODELS: tuple[str, ...] = ("progen2-small-hugohrban", *PRODIT_COMPANION_MODELS)
#: Complete ``open_model_audit`` model roster (79 canonical + registered companions).
OPEN_AUDIT_MODELS: tuple[str, ...] = (*OPEN_AUDIT_79_MODELS, *OPEN_AUDIT_COMPANION_MODELS)
assert len(OPEN_AUDIT_79_MODELS) == 79
assert len(set(OPEN_AUDIT_79_MODELS)) == 79
assert len(set(OPEN_AUDIT_MODELS)) == len(OPEN_AUDIT_MODELS)

#: Alphabetical ordering helpers for deterministic serialization & diffing.
UNIFIED_65_ARMS_ALPHA: tuple[str, ...] = tuple(sorted(UNIFIED_65_ARMS))
UNIFIED_62_SINGLE_SEQUENCE_ARMS_ALPHA: tuple[str, ...] = tuple(
    sorted(UNIFIED_62_SINGLE_SEQUENCE_ARMS)
)
UNIFIED_80_ARMS_ALPHA: tuple[str, ...] = tuple(sorted(UNIFIED_80_ARMS))
UNIFIED_77_SINGLE_TARGET_ARMS_ALPHA: tuple[str, ...] = tuple(
    sorted(UNIFIED_77_SINGLE_TARGET_ARMS)
)
UNIFIED_84_ARMS_ALPHA: tuple[str, ...] = tuple(sorted(UNIFIED_84_ARMS))
UNIFIED_81_SINGLE_TARGET_ARMS_ALPHA: tuple[str, ...] = tuple(
    sorted(UNIFIED_81_SINGLE_TARGET_ARMS)
)

# Structural invariants verified once at import time.
assert tuple(sorted(_PREREGISTERED_ROSTER)) == PREREGISTERED_33_ARMS, (
    "PREREGISTERED_33_ARMS drifted from pairwise_epistasis.ROSTER"
)
assert len(PREREGISTERED_33_ARMS) == 33
assert len(EXPANDED_32_ARMS) == 32
assert len(DPLM2_4_ARMS) == 4
assert len(PROTEINMPNN_11_ARMS) == 11
assert len(EXPANDED_15_STRUCT_ARMS) == 15
assert len(DIMA_4_ARMS) == 4
assert len(EXPANDED_19_NEW_ARMS) == 19
assert not (set(PREREGISTERED_33_ARMS) & set(EXPANDED_32_ARMS)), (
    "Pre-registered 33 and expanded 32 rosters must be strictly disjoint"
)
assert not (set(UNIFIED_65_ARMS) & set(EXPANDED_15_STRUCT_ARMS)), (
    "Core 65 and expanded 15 DPLM-2/ProteinMPNN rosters must be strictly disjoint"
)
assert not (set(UNIFIED_80_ARMS) & set(DIMA_4_ARMS)), (
    "80-arm roster and expanded 4 DiMA roster must be strictly disjoint"
)
assert len(UNIFIED_65_ARMS) == 65
assert len(UNIFIED_62_SINGLE_SEQUENCE_ARMS) == 62
assert len(UNIFIED_77_SINGLE_TARGET_ARMS) == 77
assert len(UNIFIED_80_ARMS) == 80
assert len(UNIFIED_81_SINGLE_TARGET_ARMS) == 81
assert len(UNIFIED_84_ARMS) == 84
assert set(UNIFIED_62_SINGLE_SEQUENCE_ARMS) | set(UNIFIED_3_MSA_CONTEXT_ARMS) == set(
    UNIFIED_65_ARMS
)
assert set(UNIFIED_77_SINGLE_TARGET_ARMS) | set(UNIFIED_3_MSA_CONTEXT_ARMS) == set(
    UNIFIED_80_ARMS
)
assert set(UNIFIED_81_SINGLE_TARGET_ARMS) | set(UNIFIED_3_MSA_CONTEXT_ARMS) == set(
    UNIFIED_84_ARMS
)
assert not (set(UNIFIED_62_SINGLE_SEQUENCE_ARMS) & set(UNIFIED_3_MSA_CONTEXT_ARMS))
assert not (set(UNIFIED_77_SINGLE_TARGET_ARMS) & set(UNIFIED_3_MSA_CONTEXT_ARMS))
assert not (set(UNIFIED_81_SINGLE_TARGET_ARMS) & set(UNIFIED_3_MSA_CONTEXT_ARMS))


def resolve_open_audit_arm_id(arm_id: str) -> str:
    """Resolve an ``open_model_audit`` model identifier or alias to its ``ARM_METADATA`` key."""
    key = arm_id.strip()
    if key in ARM_METADATA:
        return key
    low = key.lower()
    if low in ARM_METADATA:
        return low
    if key in OPEN_AUDIT_MODEL_ALIASES:
        return OPEN_AUDIT_MODEL_ALIASES[key]
    if low in OPEN_AUDIT_MODEL_ALIASES:
        return OPEN_AUDIT_MODEL_ALIASES[low]
    return key


def get_arm_metadata(arm_id: str) -> ArmMetadata:
    """Return authoritative ``ArmMetadata`` for ``arm_id`` (including canonical aliases) or raise KeyError."""
    resolved = resolve_open_audit_arm_id(arm_id)
    if resolved not in ARM_METADATA:
        raise KeyError(
            f"Unknown arm_id {arm_id!r}; expected a registered unified or open-audit arm."
        )
    return ARM_METADATA[resolved]


#: Subword BPE / SentencePiece / byte causal models routed to ``SubwordBPECausalOpenEvaluator``.
OPEN_AUDIT_BPE_CAUSAL_MODELS: frozenset[str] = frozenset(
    {
        "protgpt2",
        "prollama-stage-1",
        "prollama",
        "bygpt5-small-en",
        "bygpt5-base-en",
        "bygpt5-medium-en",
        "dialogpt-small",
        "gpt2",
        "gpt2-medium",
        "gpt2-large",
        "gpt2-xl",
        "llama-3.2-3b",
        "llama-2-7b",
        "qwen2.5-0.5b",
        "qwen2.5-0.5b-instruct",
        "qwen2.5-7b",
        "qwen2.5-32b",
        "qwen3-8b-base",
    }
)


def infer_open_audit_family(model_id: str) -> str:
    """Map any ``open_model_audit`` model ID (including all 79 models + companions) to its evaluator family."""
    m = model_id.strip().lower()
    canonical = OPEN_AUDIT_MODEL_ALIASES.get(m, m)
    if canonical in OPEN_AUDIT_BPE_CAUSAL_MODELS or m in OPEN_AUDIT_BPE_CAUSAL_MODELS:
        return "bpe_causal"
    if m.startswith(("protgpt3-msa", "dayhoff-3b-msa")) or canonical in ("protgpt3-msa", "dayhoff-3b-msa"):
        return "causal_msa"
    if m.startswith("msa-transformer") or "msa1b" in m or canonical == "msa-transformer-100m":
        return "msa_transformer"
    if m.startswith(("esm2-", "esm1b", "prime-")) or canonical == "prime-690m":
        return "esm_mlm"
    if m.startswith("esmc-"):
        return "esmc"
    if m.startswith("amplify-"):
        return "amplify"
    if m.startswith("proteinglm-") and m.endswith("-mlm"):
        return "proteinglm_mlm"
    if m.startswith("dplm2-"):
        return "dplm2"
    if m.startswith("prodit") or canonical.startswith("prodit"):
        return "prodit"
    if m.startswith(("dplm-", "evodiff")):
        return "dplm"
    if m.startswith("saprot-"):
        return "saprot"
    if m.startswith("proteinmpnn-"):
        return "proteinmpnn"
    if m.startswith("esm3") or canonical == "esm3-1.4b":
        return "esm3"
    if m.startswith(("bygpt5-", "dialogpt", "gpt2", "llama-", "qwen2.5-", "qwen3-", "prollama", "protgpt2")):
        return "bpe_causal"
    if m.startswith(
        (
            "progen2-",
            "progen3-",
            "protgpt3-",
            "rita",
            "dayhoff-",
            "proteinglm-7b-clm",
            "zymctrl",
            "galactica-",
            "instructprotein",
            "tranception",
        )
    ):
        return "causal_ar"
    if canonical in ARM_METADATA:
        meta = ARM_METADATA[canonical]
        if meta.paradigm in ("causal_text", "causal_adaptation") or meta.vocab_type in ("bpe", "byte", "aa20_bpe"):
            if canonical.startswith(("galactica-", "instructprotein")):
                return "causal_ar"
            return "bpe_causal"
        if meta.paradigm in ("causal_protein", "causal_joint"):
            return "causal_ar"
        if meta.paradigm == "masked_lm":
            return "esm_mlm"
    raise ValueError(
        f"Cannot auto-infer open_model_audit evaluator family for {model_id!r}; pass --family explicitly."
    )


for _oa_mid in (*OPEN_AUDIT_79_MODELS, *OPEN_AUDIT_COMPANION_MODELS):
    assert get_arm_metadata(_oa_mid).params_m > 0.0
    assert infer_open_audit_family(_oa_mid) in {
        "esm_mlm",
        "esmc",
        "amplify",
        "proteinglm_mlm",
        "dplm",
        "causal_ar",
        "bpe_causal",
        "saprot",
        "dplm2",
        "prodit",
        "esm3",
        "proteinmpnn",
        "msa_transformer",
        "causal_msa",
    }


def arms_by_paradigm(
    paradigm: str, *, include_80: bool = False, include_84: bool = False
) -> tuple[str, ...]:
    """Return arms belonging to ``paradigm`` in canonical paradigm-scale order.

    Defaults to the core 65-arm universe (matching ``PARADIGM_ORDER``); pass
    ``include_80=True`` / ``include_84=True`` (or query one of the expanded
    paradigms directly) to span the 80- or 84-arm universe.
    """
    if paradigm not in _PARADIGM_RANK:
        raise ValueError(
            f"Unknown paradigm {paradigm!r}; expected one of {list(PARADIGM_ORDER_84)}"
        )
    if include_84 or paradigm not in PARADIGM_ORDER_80:
        universe = UNIFIED_84_ARMS
    elif include_80 or paradigm not in PARADIGM_ORDER:
        universe = UNIFIED_80_ARMS
    else:
        universe = UNIFIED_65_ARMS
    return tuple(a for a in universe if ARM_METADATA[a].paradigm == paradigm)


def sort_arms(arm_ids: Iterable[str], *, by: str = "paradigm_scale") -> tuple[str, ...]:
    """Sort an iterable of unified arm ids by ``'paradigm_scale'`` or ``'alphabetical'``."""
    ids = list(arm_ids)
    for arm_id in ids:
        get_arm_metadata(arm_id)
    if by == "paradigm_scale":
        return tuple(sorted(ids, key=_paradigm_scale_key))
    if by == "alphabetical":
        return tuple(sorted(ids))
    raise ValueError(f"Unsupported sort mode {by!r}; use 'paradigm_scale' or 'alphabetical'")


# --------------------------------------------------------------------------- #
# Deterministic precision-aware stage-file resolvers for expanded_32 arms
# --------------------------------------------------------------------------- #


def _resolve_root(root: Path | str | None) -> Path:
    if root is not None:
        return Path(root)
    env_root = os.environ.get("TRANSFER_DATA_ROOT", "").strip()
    return Path(env_root) if env_root else REPO_ROOT


def dtype_rank(dtype_realised: Any) -> int:
    """Precision preference rank matching ``fit_general_plm_summary.py``:
    float32/float64 (2) > bfloat16/bf16 (1) > unknown/other (0).
    """
    val = str(dtype_realised or "").strip().lower()
    if "float32" in val or "float64" in val:
        return 2
    if "bfloat16" in val or "bf16" in val:
        return 1
    return 0


def default_scan_dirs(root: Path | str | None = None) -> tuple[Path, ...]:
    """Ordered external-baseline campaign directories (oldest -> newest) plus
    ``results/extensions/general_plm_20261120``.
    """
    base = _resolve_root(root)
    ext_base = base / "results/shared/external_baseline"
    dirs: list[Path] = []
    if ext_base.is_dir():
        dirs.extend(sorted(p for p in ext_base.glob("2026112*") if p.is_dir()))
    gen_dir = base / "results/extensions/general_plm_20261120"
    if gen_dir.is_dir():
        dirs.append(gen_dir)
    return tuple(dirs)


@dataclass(frozen=True)
class ResolvedArtifact:
    """One resolved stage artifact on disk with realised precision metadata."""

    arm_id: str
    stage: str
    path: Path
    dtype_realised: str | None = None
    sibling_json: Path | None = None
    shard_index: int | None = None
    num_shards: int | None = None


def _read_json_dtype(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(doc, dict):
        return None
    prov = doc.get("provenance")
    if isinstance(prov, dict) and prov.get("dtype_realised"):
        return str(prov["dtype_realised"])
    if doc.get("dtype_realised"):
        return str(doc["dtype_realised"])
    return None


def _prefer_candidate(
    current: ResolvedArtifact | None,
    candidate_dtype: str | None,
) -> bool:
    """Prefer higher dtype_rank (float32 > bfloat16); break ties by newer scan order."""
    if current is None:
        return True
    return dtype_rank(candidate_dtype) >= dtype_rank(current.dtype_realised)


def _find_esm3_seqonly_dir(scan_dirs: tuple[Path, ...]) -> Path:
    best: Path | None = None
    for scan_dir in scan_dirs:
        for meta_path in sorted(scan_dir.rglob("esm3_r123_seqonly.json")):
            best = meta_path.parent
    if best is None:
        raise FileNotFoundError(
            "esm3-1.4b: could not locate esm3_r123_seqonly.json in scan dirs "
            f"{[str(d) for d in scan_dirs]}"
        )
    return best


def _require_expanded_arm(arm_id: str, stage: str) -> ArmMetadata:
    meta = get_arm_metadata(arm_id)
    if meta.origin_cohort != "expanded_32":
        raise ValueError(
            f"{arm_id} belongs to {meta.origin_cohort!r}, not expanded_32; "
            f"GP stage resolver for {stage!r} applies to expanded_32 arms only."
        )
    return meta


def resolve_all_gp_r1_scores(
    *,
    root: Path | str | None = None,
    scan_dirs: Iterable[Path] | None = None,
) -> dict[str, ResolvedArtifact]:
    """Resolve all 29 single-sequence expanded_32 R1 score files in one scan.

    Returns 28 ``r1_ladder_scores_<arm>.npz`` files (deduplicated with
    float32-preferred precedence via sibling JSON) plus ``esm3-1.4b``'s
    ``r1_ladder_scores.jsonl``.
    """
    dirs = tuple(scan_dirs) if scan_dirs is not None else default_scan_dirs(root)
    resolved: dict[str, ResolvedArtifact] = {}
    for scan_dir in dirs:
        if not scan_dir.is_dir():
            continue
        for npz_path in sorted(scan_dir.rglob("r1_ladder_scores_*.npz")):
            arm_id = npz_path.stem.removeprefix("r1_ladder_scores_")
            if arm_id not in ARM_METADATA:
                continue
            sibling = npz_path.parent / f"r1_ladder_and_conditionals_{arm_id}.json"
            sibling_opt = sibling if sibling.is_file() else None
            cand_dtype = _read_json_dtype(sibling_opt)
            if _prefer_candidate(resolved.get(arm_id), cand_dtype):
                resolved[arm_id] = ResolvedArtifact(
                    arm_id=arm_id,
                    stage="r1_scores",
                    path=npz_path,
                    dtype_realised=cand_dtype,
                    sibling_json=sibling_opt,
                )
    try:
        esm3_dir = _find_esm3_seqonly_dir(dirs)
        esm3_scores = esm3_dir / "r1_ladder_scores.jsonl"
        if esm3_scores.is_file():
            meta_json = esm3_dir / "esm3_r123_seqonly.json"
            resolved["esm3-1.4b"] = ResolvedArtifact(
                arm_id="esm3-1.4b",
                stage="r1_scores",
                path=esm3_scores,
                dtype_realised=_read_json_dtype(meta_json) or "torch.float32",
                sibling_json=meta_json if meta_json.is_file() else None,
            )
    except FileNotFoundError:
        pass
    return resolved


def resolve_gp_r1_scores(
    arm_id: str,
    *,
    root: Path | str | None = None,
    scan_dirs: Iterable[Path] | None = None,
) -> ResolvedArtifact:
    """Resolve the canonical R1 per-variant score file for one expanded_32 arm."""
    meta = _require_expanded_arm(arm_id, "r1_scores")
    if not meta.is_single_sequence:
        raise ValueError(f"{arm_id} is a multi-sequence R4-only arm and has no R1 score file")
    found = resolve_all_gp_r1_scores(root=root, scan_dirs=scan_dirs).get(arm_id)
    if found is None:
        raise FileNotFoundError(f"{arm_id}: no R1 ladder score artifact found")
    return found


def resolve_all_gp_r1_readouts(
    *,
    root: Path | str | None = None,
    scan_dirs: Iterable[Path] | None = None,
) -> dict[str, ResolvedArtifact]:
    """Resolve all 28 cached ``r1_readout_blocks_<arm>.npz`` files in one scan."""
    dirs = tuple(scan_dirs) if scan_dirs is not None else default_scan_dirs(root)
    resolved: dict[str, ResolvedArtifact] = {}
    for scan_dir in dirs:
        if not scan_dir.is_dir():
            continue
        for npz_path in sorted(scan_dir.rglob("r1_readout_blocks_*.npz")):
            arm_id = npz_path.stem.removeprefix("r1_readout_blocks_")
            if arm_id not in ARM_METADATA:
                continue
            sibling = npz_path.parent / f"r1_ladder_and_conditionals_{arm_id}.json"
            sibling_opt = sibling if sibling.is_file() else None
            cand_dtype = _read_json_dtype(sibling_opt)
            if _prefer_candidate(resolved.get(arm_id), cand_dtype):
                resolved[arm_id] = ResolvedArtifact(
                    arm_id=arm_id,
                    stage="r1_readout",
                    path=npz_path,
                    dtype_realised=cand_dtype,
                    sibling_json=sibling_opt,
                )
    return resolved


def resolve_gp_r1_readout(
    arm_id: str,
    *,
    root: Path | str | None = None,
    scan_dirs: Iterable[Path] | None = None,
) -> ResolvedArtifact:
    """Resolve the cached 1024-d R1 readout ``.npz`` for one expanded_32 arm."""
    meta = _require_expanded_arm(arm_id, "r1_readout")
    if not meta.has_r1_raw_readout_1024:
        raise ValueError(
            f"{arm_id}: no per-variant 1024-d R1 readout archive exists for this arm"
        )
    found = resolve_all_gp_r1_readouts(root=root, scan_dirs=scan_dirs).get(arm_id)
    if found is None:
        raise FileNotFoundError(f"{arm_id}: no r1_readout_blocks_{arm_id}.npz found")
    return found


def resolve_gp_r1_json(
    arm_id: str,
    *,
    root: Path | str | None = None,
    scan_dirs: Iterable[Path] | None = None,
) -> ResolvedArtifact:
    """Resolve the canonical R1 ladder & conditionals JSON for one expanded_32 arm.

    For ``esm3-1.4b``, resolves ``r1_family_conditionals.jsonl`` with
    ``sibling_json`` pointing to ``esm3_1_4b_seqonly_eval.json`` (if present) or
    ``esm3_r123_seqonly.json``.
    """
    meta = _require_expanded_arm(arm_id, "r1_json")
    if not meta.is_single_sequence:
        raise ValueError(f"{arm_id} is an R4-only MSA arm and has no R1 JSON")
    dirs = tuple(scan_dirs) if scan_dirs is not None else default_scan_dirs(root)
    if arm_id == "esm3-1.4b":
        esm3_dir = _find_esm3_seqonly_dir(dirs)
        fc_jsonl = esm3_dir / "r1_family_conditionals.jsonl"
        if not fc_jsonl.is_file():
            raise FileNotFoundError(f"esm3-1.4b: missing {fc_jsonl}")
        eval_json = _resolve_root(root) / "results/extensions/general_plm_20261120/esm3_1_4b_seqonly_eval.json"
        meta_json = esm3_dir / "esm3_r123_seqonly.json"
        return ResolvedArtifact(
            arm_id=arm_id,
            stage="r1_json",
            path=fc_jsonl,
            dtype_realised=_read_json_dtype(meta_json) or "torch.float32",
            sibling_json=eval_json if eval_json.is_file() else (meta_json if meta_json.is_file() else None),
        )
    best: ResolvedArtifact | None = None
    filename = f"r1_ladder_and_conditionals_{arm_id}.json"
    for scan_dir in dirs:
        if not scan_dir.is_dir():
            continue
        for path in sorted(scan_dir.rglob(filename)):
            cand_dtype = _read_json_dtype(path)
            if _prefer_candidate(best, cand_dtype):
                best = ResolvedArtifact(
                    arm_id=arm_id,
                    stage="r1_json",
                    path=path,
                    dtype_realised=cand_dtype,
                    sibling_json=path,
                )
    if best is None:
        raise FileNotFoundError(f"{arm_id}: no {filename} found")
    return best


def resolve_gp_r2_arrays(
    arm_id: str,
    lane: str,
    *,
    root: Path | str | None = None,
    scan_dirs: Iterable[Path] | None = None,
) -> ResolvedArtifact:
    """Resolve raw R2 per-variant arrays for ``lane`` in ``('abundance', 'stability', 'phenotype')``."""
    meta = _require_expanded_arm(arm_id, f"r2_{lane}")
    if not meta.is_single_sequence:
        raise ValueError(f"{arm_id} is an R4-only MSA arm and has no R2 arrays")
    if lane not in ("abundance", "stability", "phenotype"):
        raise ValueError(f"Unknown R2 lane {lane!r}; expected 'abundance', 'stability', or 'phenotype'")
    dirs = tuple(scan_dirs) if scan_dirs is not None else default_scan_dirs(root)
    if arm_id == "esm3-1.4b":
        esm3_dir = _find_esm3_seqonly_dir(dirs)
        fname = {
            "abundance": "r2_abundance_scores.jsonl",
            "stability": "r2_stability_scores.jsonl",
            "phenotype": "r2_phenotypes_scores.jsonl",
        }[lane]
        target = esm3_dir / fname
        if not target.is_file():
            raise FileNotFoundError(f"esm3-1.4b: missing {target}")
        meta_json = esm3_dir / "esm3_r123_seqonly.json"
        return ResolvedArtifact(
            arm_id=arm_id,
            stage=f"r2_{lane}",
            path=target,
            dtype_realised=_read_json_dtype(meta_json) or "torch.float32",
            sibling_json=meta_json if meta_json.is_file() else None,
        )
    best: ResolvedArtifact | None = None
    filename = f"r2_{lane}_arrays_{arm_id}.npz"
    for scan_dir in dirs:
        if not scan_dir.is_dir():
            continue
        for npz_path in sorted(scan_dir.rglob(filename)):
            sibling = npz_path.parent / f"r2_phenotypes_and_readouts_{arm_id}.json"
            sibling_opt = sibling if sibling.is_file() else None
            cand_dtype = _read_json_dtype(sibling_opt)
            if _prefer_candidate(best, cand_dtype):
                best = ResolvedArtifact(
                    arm_id=arm_id,
                    stage=f"r2_{lane}",
                    path=npz_path,
                    dtype_realised=cand_dtype,
                    sibling_json=sibling_opt,
                )
    if best is None:
        raise FileNotFoundError(f"{arm_id}: no {filename} found")
    return best


def resolve_gp_r3_cycles(
    arm_id: str,
    *,
    root: Path | str | None = None,
    scan_dirs: Iterable[Path] | None = None,
) -> ResolvedArtifact:
    """Resolve raw R3 double-mutant cycle ``.npz`` (or ``esm3`` ``.jsonl``) with float32 precedence."""
    meta = _require_expanded_arm(arm_id, "r3_cycles")
    if not meta.is_single_sequence:
        raise ValueError(f"{arm_id} is an R4-only MSA arm and has no R3 cycle archive")
    dirs = tuple(scan_dirs) if scan_dirs is not None else default_scan_dirs(root)
    if arm_id == "esm3-1.4b":
        esm3_dir = _find_esm3_seqonly_dir(dirs)
        target = esm3_dir / "r3_cycle_epistasis.jsonl"
        if not target.is_file():
            raise FileNotFoundError(f"esm3-1.4b: missing {target}")
        meta_json = esm3_dir / "esm3_r123_seqonly.json"
        return ResolvedArtifact(
            arm_id=arm_id,
            stage="r3_cycles",
            path=target,
            dtype_realised=_read_json_dtype(meta_json) or "torch.float32",
            sibling_json=meta_json if meta_json.is_file() else None,
        )
    best: ResolvedArtifact | None = None
    filename = f"r3_pairwise_cycles_{arm_id}.npz"
    for scan_dir in dirs:
        if not scan_dir.is_dir():
            continue
        for npz_path in sorted(scan_dir.rglob(filename)):
            sibling = npz_path.parent / f"r3_pairwise_and_contacts_{arm_id}.json"
            sibling_opt = sibling if sibling.is_file() else None
            cand_dtype = _read_json_dtype(sibling_opt)
            if _prefer_candidate(best, cand_dtype):
                best = ResolvedArtifact(
                    arm_id=arm_id,
                    stage="r3_cycles",
                    path=npz_path,
                    dtype_realised=cand_dtype,
                    sibling_json=sibling_opt,
                )
    if best is None:
        raise FileNotFoundError(f"{arm_id}: no {filename} found")
    return best


def resolve_gp_r3_cycle_eval(
    arm_id: str,
    *,
    root: Path | str | None = None,
) -> ResolvedArtifact:
    """Resolve the cached CPU nested-CV R3 cycle evaluation JSON for one expanded_32 arm."""
    meta = _require_expanded_arm(arm_id, "r3_cycle_eval")
    if not meta.is_single_sequence:
        raise ValueError(f"{arm_id} is an R4-only MSA arm and has no R3 cycle evaluation")
    base = _resolve_root(root) / "results/extensions/general_plm_20261120"
    path = (
        base / "esm3_1_4b_seqonly_eval.json"
        if arm_id == "esm3-1.4b"
        else base / f"r3_cycle_eval_{arm_id}.json"
    )
    if not path.is_file():
        raise FileNotFoundError(f"{arm_id}: missing cached R3 cycle evaluation at {path}")
    return ResolvedArtifact(
        arm_id=arm_id,
        stage="r3_cycle_eval",
        path=path,
        dtype_realised=_read_json_dtype(path),
        sibling_json=path,
    )


def resolve_gp_family_distribution_shards(
    arm_id: str,
    *,
    root: Path | str | None = None,
    scan_dirs: Iterable[Path] | None = None,
) -> tuple[ResolvedArtifact, ...]:
    """Resolve deduplicated ``family_distribution`` shard JSONs for an expanded_32 arm.

    Deduplicates shards by ``(shard_index, num_shards)`` using the shared
    float32-preferred / newest-run tie-breaker (e.g., yielding the exact 4
    unique shards ``0/4..3/4`` for ``esm2-15b``).
    """
    _require_expanded_arm(arm_id, "r1_family_distribution")
    dirs = tuple(scan_dirs) if scan_dirs is not None else default_scan_dirs(root)
    by_shard: dict[tuple[int, int], ResolvedArtifact] = {}
    prefix = f"r1_family_distribution_{arm_id}"
    for scan_dir in dirs:
        if not scan_dir.is_dir():
            continue
        for path in sorted(scan_dir.rglob(f"{prefix}*.json")):
            if not (path.stem == prefix or path.stem.startswith(f"{prefix}_")):
                continue
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict) or doc.get("arm") != arm_id:
                continue
            if doc.get("schema") != "general_plm_r1_family_distribution_pll_v1":
                continue
            shard_idx = int(doc.get("shard_index", 0))
            num_shards = int(doc.get("num_shards", 1))
            key = (shard_idx, num_shards)
            cand_dtype = doc.get("provenance", {}).get("dtype_realised")
            if _prefer_candidate(by_shard.get(key), cand_dtype):
                by_shard[key] = ResolvedArtifact(
                    arm_id=arm_id,
                    stage="r1_family_distribution",
                    path=path,
                    dtype_realised=str(cand_dtype) if cand_dtype else None,
                    sibling_json=path,
                    shard_index=shard_idx,
                    num_shards=num_shards,
                )
    if not by_shard:
        raise FileNotFoundError(f"{arm_id}: no r1_family_distribution shards found")
    return tuple(by_shard[k] for k in sorted(by_shard))


def resolve_gp_r4_json(
    arm_id: str,
    *,
    budget_tokens: int = 1024,
    aligned_msa: bool = True,
    root: Path | str | None = None,
    scan_dirs: Iterable[Path] | None = None,
) -> ResolvedArtifact:
    """Resolve the canonical R4 context JSON for an expanded_32 arm (or ESM3 Route A)."""
    _require_expanded_arm(arm_id, "r4_context")
    dirs = tuple(scan_dirs) if scan_dirs is not None else default_scan_dirs(root)
    if arm_id == "esm3-1.4b":
        best_e3: ResolvedArtifact | None = None
        for scan_dir in dirs:
            if not scan_dir.is_dir():
                continue
            for path in sorted(scan_dir.rglob("esm3_r4_multimodal.json")):
                cand_dtype = _read_json_dtype(path)
                if _prefer_candidate(best_e3, cand_dtype):
                    best_e3 = ResolvedArtifact(
                        arm_id=arm_id,
                        stage="r4_route_a",
                        path=path,
                        dtype_realised=cand_dtype,
                        sibling_json=path,
                    )
        if best_e3 is None:
            raise FileNotFoundError("esm3-1.4b: no esm3_r4_multimodal.json found")
        return best_e3

    best: ResolvedArtifact | None = None
    filename = f"r4_multiseq_{arm_id}.json"
    for scan_dir in dirs:
        if not scan_dir.is_dir():
            continue
        for path in sorted(scan_dir.rglob(filename)):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict) or doc.get("arm") != arm_id:
                continue
            if int(doc.get("budget_tokens", -1)) != int(budget_tokens):
                continue
            if bool(doc.get("aligned_msa", True)) != bool(aligned_msa):
                continue
            cand_dtype = doc.get("provenance", {}).get("dtype_realised")
            if _prefer_candidate(best, cand_dtype):
                best = ResolvedArtifact(
                    arm_id=arm_id,
                    stage=f"r4_b{budget_tokens}" + ("" if aligned_msa else "_unaligned"),
                    path=path,
                    dtype_realised=str(cand_dtype) if cand_dtype else None,
                    sibling_json=path,
                )
    if best is None:
        raise FileNotFoundError(
            f"{arm_id}: no R4 JSON matching budget_tokens={budget_tokens}, aligned_msa={aligned_msa}"
        )
    return best


def resolve_gp_r5_json(
    arm_id: str,
    *,
    diffusion_mode: str = "max_confidence",
    root: Path | str | None = None,
    scan_dirs: Iterable[Path] | None = None,
) -> ResolvedArtifact:
    """Resolve the canonical R5 generation JSON for an expanded_32 arm."""
    _require_expanded_arm(arm_id, "r5_generation")
    dirs = tuple(scan_dirs) if scan_dirs is not None else default_scan_dirs(root)
    if arm_id == "esm3-1.4b":
        best_e3: ResolvedArtifact | None = None
        for scan_dir in dirs:
            if not scan_dir.is_dir():
                continue
            for path in sorted(scan_dir.rglob("esm3_r5_generation.json")):
                cand_dtype = _read_json_dtype(path)
                if _prefer_candidate(best_e3, cand_dtype):
                    best_e3 = ResolvedArtifact(
                        arm_id=arm_id,
                        stage="r5_generation",
                        path=path,
                        dtype_realised=cand_dtype,
                        sibling_json=path,
                    )
        if best_e3 is None:
            raise FileNotFoundError("esm3-1.4b: no esm3_r5_generation.json found")
        return best_e3

    best: ResolvedArtifact | None = None
    filename = f"r5_infill_and_gen_{arm_id}.json"
    for scan_dir in dirs:
        if not scan_dir.is_dir():
            continue
        for path in sorted(scan_dir.rglob(filename)):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict) or doc.get("arm") != arm_id:
                continue
            d_mode = (
                (doc.get("denovo_summary") or {}).get("diffusion_sampling_mode")
                or (doc.get("ladder_summary") or {}).get("diffusion_sampling_mode")
                or "max_confidence"
            )
            if d_mode != diffusion_mode:
                continue
            cand_dtype = doc.get("provenance", {}).get("dtype_realised")
            if _prefer_candidate(best, cand_dtype):
                best = ResolvedArtifact(
                    arm_id=arm_id,
                    stage=f"r5_{diffusion_mode}",
                    path=path,
                    dtype_realised=str(cand_dtype) if cand_dtype else None,
                    sibling_json=path,
                )
    if best is None:
        raise FileNotFoundError(
            f"{arm_id}: no R5 JSON matching diffusion_mode={diffusion_mode!r}"
        )
    return best
