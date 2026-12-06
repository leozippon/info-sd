"""CPU protocol & invariant unit tests for the upgraded Open-Model Physical Exam (s3_1)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.capability.open_model_audit.run_open_model_audit import _expand_model_list, parse_args as parse_run_args
from scripts.capability.open_model_audit.summarize_open_model_audit import summarize_open_model_audit
from src.capability.core.amino_acids import AA20
from src.capability.multimodal.track_bits import (
    DPLM2_STRUCT_CODEBOOK_SIZE,
    compute_general_temperature_calibrated_bits,
    evaluate_dplm2_structure_track,
)
from src.capability.open_model_audit.cohort import (
    AuditSequenceRecord,
    OpenAuditBundle,
    Paired3DRecord,
    atomic_write_json_with_sha256,
)
from src.capability.open_model_audit.evaluators import (
    CausalAROpenEvaluator,
    MaskedLMOpenEvaluator,
    ProteinMPNNOpenEvaluator,
    SubwordBPECausalOpenEvaluator,
    _detect_family_from_dir,
    run_audit_for_model,
)
from src.capability.open_model_audit.metrics import (
    BPE_TEMP_GRID,
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_LOO_PROBES,
    DEFAULT_MDM_STRATA,
    DEFAULT_MLM15_DRAWS,
    DEPTH_BUCKET_ORDER,
    H0_BITS,
    LN2,
    apply_bpe_temp_grid_calibration,
    compute_horvitz_thompson_corpus_estimate,
    compute_paired_b_ext_with_bootstrap,
    compute_split_cluster_bootstrap,
    count_model_parameters,
    evaluate_full_vocab_seq_bits_on_temp_grid,
    fit_bpe_temp_grid_calibration,
)
from src.capability.supply_demand.panmodal_b_ext import (
    MSARecord,
    MSATransformerBExtEvaluator,
    build_shuffled_3d_panel,
    evaluate_msa_depth_sweep_panel,
)
from src.capability.unified.dplm2_adapter import (
    AA_CLS_ID,
    AA_EOS_ID,
    AA_MASK_ID,
    PAD_ID,
    STRUCT_CLS_ID,
    STRUCT_EOS_ID,
    STRUCT_MASK_ID,
    STRUCT_VOCAB_OFFSET,
)
from src.capability.unified.roster import (
    OPEN_AUDIT_79_MODELS,
    OPEN_AUDIT_BPE_CAUSAL_MODELS,
    OPEN_AUDIT_COMPANION_MODELS,
    UNIFIED_65_ARMS,
    UNIFIED_80_ARMS,
    UNIFIED_84_ARMS,
    get_arm_metadata,
    infer_open_audit_family,
    resolve_open_audit_arm_id,
)


# --------------------------------------------------------------------------- #
# 1. Roster 79-Model Coverage, Aliases, CLI Defaults & MoE Active Parameters
# --------------------------------------------------------------------------- #


def test_roster_79_models_aliases_and_cli_defaults(tmp_path: Path) -> None:
    assert len(OPEN_AUDIT_79_MODELS) == 79
    assert len(set(OPEN_AUDIT_79_MODELS)) == 79
    # Existing frozen cohorts must stay untouched in size!
    assert len(UNIFIED_65_ARMS) == 65
    assert len(UNIFIED_80_ARMS) == 80
    assert len(UNIFIED_84_ARMS) == 84

    # Check every model in the 79-model physical exam + companions resolves metadata & family
    for mid in (*OPEN_AUDIT_79_MODELS, *OPEN_AUDIT_COMPANION_MODELS, "esm3-1.4b"):
        meta = get_arm_metadata(mid)
        fam = infer_open_audit_family(mid)
        assert meta.arm_id
        assert fam != "unknown"

    assert resolve_open_audit_arm_id("esm3-sm-open-v1") == "esm3-1.4b"
    assert get_arm_metadata("esm3-sm-open-v1").arm_id == "esm3-1.4b"
    assert len(OPEN_AUDIT_BPE_CAUSAL_MODELS) == 18  # protgpt2 + 2 prollama + 15 pure-text controls
    assert len(_expand_model_list("all")) == 79
    assert len(_expand_model_list("all_with_companions")) >= 80

    # CLI defaults must be 16 / 32 / 16
    args = parse_run_args(["--models", "esm2-8m"])
    assert args.n_mlm15_draws == DEFAULT_MLM15_DRAWS == 16
    assert args.n_loo_probes == DEFAULT_LOO_PROBES == 32
    assert args.n_mdm_strata == DEFAULT_MDM_STRATA == 16
    assert DEFAULT_BOOTSTRAP_DRAWS == 2000
    assert DEFAULT_BOOTSTRAP_SEED == 20261203

    # Directory & model_spec routing checks across new special families
    empty_dir = tmp_path / "ckpt"
    empty_dir.mkdir()
    assert _detect_family_from_dir(empty_dir, "prime-690m") == "esm_mlm"
    assert _detect_family_from_dir(empty_dir, "msa-transformer-100m") == "msa_transformer"
    assert _detect_family_from_dir(empty_dir, "protgpt3-msa") == "causal_msa"
    assert _detect_family_from_dir(empty_dir, "dayhoff-3b-msa") == "causal_msa"
    assert _detect_family_from_dir(empty_dir, "proteinglm-7b-clm") == "proteinglm_clm"
    assert _detect_family_from_dir(empty_dir, "instructprotein") == "instructprotein_causal"
    assert _detect_family_from_dir(empty_dir, "zymctrl") == "zymctrl_causal"
    for bpe_id in ("protgpt2", "prollama-stage-1", "bygpt5-small-en", "qwen2.5-32b", "llama-3.2-3b"):
        assert _detect_family_from_dir(empty_dir, bpe_id) == "bpe_causal"


class _DummyMoEModel(nn.Module):
    """Synthetic 8-expert top-2 MoE model to verify total vs active non-embedding parameter accounting."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_experts=8, num_experts_per_tok=2)
        self.embed_tokens = nn.Embedding(32, 16)
        self.self_attn = nn.Linear(16, 16, bias=False)  # 256 shared active params
        self.router = nn.Linear(16, 8, bias=False)  # 128 shared router params
        self.experts = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(8)])  # 8 * 256 = 2048 total, 2 * 256 = 512 active


def test_moe_total_vs_active_parameter_accounting_and_ht_c_app() -> None:
    moe = _DummyMoEModel()
    pc = count_model_parameters(moe)
    assert pc["n_params_emb"] == 32 * 16
    assert pc["n_non_embedding_params_total"] == 256 + 128 + 8 * 256
    assert pc["n_non_embedding_params_active"] == 256 + 128 + 2 * 256
    assert pc["n_non_embedding_params_active"] < pc["n_non_embedding_params_total"]

    bucket_eval = {
        b: {"bits_per_res": 3.321928094887362, "se_bits_per_res": 0.02, "n_sequences": 8, "n_residues": 800}
        for b in DEPTH_BUCKET_ORDER
    }
    pop_buckets = {
        b: {"n_clusters": 100, "total_residues": 20_000}
        for b in DEPTH_BUCKET_ORDER
    }
    ht = compute_horvitz_thompson_corpus_estimate(
        bucket_eval,
        pop_buckets,
        n_params_non_emb=pc["n_non_embedding_params_total"],
        n_non_embedding_params_active=pc["n_non_embedding_params_active"],
        n_params_total=pc["n_params_total"],
    )
    # 5 buckets * 20,000 residues * (H0 - (H0 - 1.0)) = 100,000 bits
    assert ht["B_total_bits"] == pytest.approx(100_000.0, rel=1e-6)
    assert ht["c_app_total_bits_per_param"] == pytest.approx(100_000.0 / pc["n_non_embedding_params_total"])
    assert ht["c_app_active_bits_per_param"] == pytest.approx(100_000.0 / pc["n_non_embedding_params_active"])
    assert ht["c_app_active_bits_per_param"] > ht["c_app_total_bits_per_param"]


# --------------------------------------------------------------------------- #
# 2. Subword BPE Sequence-Likelihood & 65-Point Log-Spaced Temperature Grid
# --------------------------------------------------------------------------- #


class _MockSubwordTokenizer:
    """Deterministic subword BPE tokenizer that merges 'AC' and 'DE' into single tokens."""

    def __init__(self, *, bos_id: int | None = 1, eos_id: int = 2, eos_token: str = "<|endoftext|>") -> None:
        self.bos_token_id = bos_id
        self.eos_token_id = eos_id
        self.eos_token = eos_token
        self.bos_token = "<s>" if bos_id is not None else None
        self.vocab: dict[str, int] = {
            "<pad>": 0,
            "<s>": 1,
            eos_token: 2,
            "\n": 3,
            "Seq=<": 4,
            ">": 5,
            "AC": 6,
            "DE": 7,
        }
        for idx, aa in enumerate(AA20):
            self.vocab[aa] = 10 + idx
        self.id_to_tok = {v: k for k, v in self.vocab.items()}

    def __len__(self) -> int:
        return 64

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        if add_special_tokens and self.bos_token_id is not None and not text.startswith("<s>"):
            ids.append(int(self.bos_token_id))
        i = 0
        while i < len(text):
            matched = False
            for tok in ("<|endoftext|>", "<s>", "Seq=<", "AC", "DE"):
                if text.startswith(tok, i):
                    ids.append(self.vocab[tok])
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(self.vocab[text[i]])
                i += 1
        return ids

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return self.id_to_tok[int(token_id)]

    def decode(self, token_ids: list[int], clean_up_tokenization_spaces: bool = False) -> str:
        del clean_up_tokenization_spaces
        return "".join(self.id_to_tok[int(t)] for t in token_ids)


class _ConstantLogitCausalLM(nn.Module):
    """Causal LM emitting a fixed uncalibrated logit vector at every step."""

    def __init__(self, logit_vec: torch.Tensor) -> None:
        super().__init__()
        self.dummy_weight = nn.Parameter(torch.ones(16, 16))
        self.register_buffer("_vec", logit_vec.float())
        self.config = SimpleNamespace(n_positions=512, vocab_size=int(logit_vec.numel()))

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
        del use_cache
        b, t = input_ids.shape
        logits = self._vec.view(1, 1, -1).expand(b, t, -1).contiguous()
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("fmt_mode", ["protgpt2_wrapped60", "prollama_seq_tag", "bos_raw"])
def test_subword_bpe_evaluator_exact_bits_per_aa_and_temp_grid(fmt_mode: str) -> None:
    vocab_size = 64
    rng = np.random.default_rng(42)
    # Construct overconfident logits so optimal T* > 1.0 and Delta_cal > 0
    base_vec = torch.as_tensor(rng.normal(0.0, 4.5, size=(vocab_size,)), dtype=torch.float32)
    model = _ConstantLogitCausalLM(base_vec)
    tok = _MockSubwordTokenizer(bos_id=(None if fmt_mode == "protgpt2_wrapped60" else 1))

    ev = SubwordBPECausalOpenEvaluator(
        model_id=f"mock-{fmt_mode}",
        model=model,
        tokenizer=tok,
        formatting_mode=fmt_mode,
        device="cpu",
        dtype="float32",
    )

    seq = "ACDEFGHIKLMNPQRSTVWY" * 4  # 80 AAs (> 60 so protgpt2 wraps with '\n'!)
    recs_seen = [
        AuditSequenceRecord(
            record_id=f"seen_{i}",
            split="seen_cath_matched",
            sub_stratum="pre2023_swissprot_cath",
            sequence=seq,
            seq_len=len(seq),
            seq_sha256=f"sha_s_{i}",
            cath_h=f"1.10.10.{10 + i}",
        )
        for i in range(4)
    ]
    res_seen = ev.evaluate_sequence_split(recs_seen)["bpe_seq_bits_per_aa"]
    assert res_seen["readout_protocol"] == "bpe_seq_bits_per_aa"
    # 'AC' and 'DE' merge -> fewer subword tokens than 80 AAs (except protgpt2 adds 1 newline token -> 73 tokens / 80 AAs < 1)
    assert res_seen["mean_tokens_per_aa"] < 1.0

    # Verify exact analytical sequence joint NLL / L_AA matches SubwordBPECausalOpenEvaluator
    full_ids, t_start, t_end, aa_len = ev._encode_sequence_span(seq)
    assert aa_len == 80
    target_ids = torch.as_tensor(full_ids[t_start:t_end], dtype=torch.long)
    step_lp = F.log_softmax(base_vec.double(), dim=-1)
    expected_seq_bits = float((-step_lp[target_ids].sum().item()) / LN2)
    assert res_seen["bits_per_res"] == pytest.approx(expected_seq_bits / 80.0, abs=1e-6)
    assert res_seen["native_token_nll_nats"] == pytest.approx(
        float(-step_lp[target_ids].mean().item()), abs=1e-6
    )
    assert res_seen["delta_cal_bits_per_res"] >= 0.0

    # Compare 65-point log-T grid calibration against exact full-logit golden-section calibration on |V|=4096
    big_v = 4096
    z_big = torch.as_tensor(rng.normal(0.0, 3.2, size=(120, big_v)), dtype=torch.float32)
    y_big = rng.integers(0, big_v, size=(120,), dtype=np.int64)
    exact_cal = compute_general_temperature_calibrated_bits(
        z_big, y_big, log_t_bounds=(math.log(0.20), math.log(5.00))
    )
    seq_grid = evaluate_full_vocab_seq_bits_on_temp_grid(z_big, y_big).reshape(1, len(BPE_TEMP_GRID))
    grid_cal = fit_bpe_temp_grid_calibration(seq_grid, [60])
    # Note: z_big has 120 tokens for 60 AAs (2 tokens/AA), so bits/AA == 2 * bits/token!
    assert grid_cal["raw_bits_per_res"] == pytest.approx(2.0 * exact_cal["raw_bits_per_res"], abs=1e-6)
    assert grid_cal["calibrated_bits_per_res"] == pytest.approx(
        2.0 * exact_cal["calibrated_bits_per_res"], abs=1e-4
    )
    assert grid_cal["delta_cal_bits"] >= 0.0

    # Verify out-of-sample T* transfer via apply_bpe_temp_grid_calibration
    transferred = apply_bpe_temp_grid_calibration(seq_grid, [60], grid_cal["optimal_temperature"])
    assert transferred["calibrated_bits_per_res"] == pytest.approx(grid_cal["calibrated_bits_per_res"], abs=1e-9)


# --------------------------------------------------------------------------- #
# 3. Bootstrap SE/CI & Paired b_ext Variance Cancellation
# --------------------------------------------------------------------------- #


def test_cluster_bootstrap_and_paired_b_ext_variance_cancellation() -> None:
    rng = np.random.default_rng(7)
    recs = [
        AuditSequenceRecord(
            record_id=f"r_{i}",
            split="unseen_fold",
            sub_stratum="unseen_fold_af3_length_matched",
            sequence="A" * 50,
            seq_len=50,
            seq_sha256=f"h_{i}",
            cath_h=f"cluster_{i // 2}",  # 2 sequences per cluster -> tests cluster-level grouping!
        )
        for i in range(40)
    ]
    # Huge protein-to-protein baseline variance, tiny noise on the paired b_ext effect (0.75 bits/res)
    cluster_base = np.repeat(rng.normal(3.2, 0.6, size=20), 2)
    cond_bpr = cluster_base - 0.75 + rng.normal(0.0, 0.015, size=40)
    uncond_bpr = cluster_base
    weights = np.full(40, 50.0, dtype=np.float64)

    split_cond = compute_split_cluster_bootstrap(recs, cond_bpr * weights, weights, seed_tag="cond")
    split_uncond = compute_split_cluster_bootstrap(recs, uncond_bpr * weights, weights, seed_tag="uncond")
    assert split_cond["n_clusters"] == 20
    assert split_cond["bits_per_res"]["ci95_low"] < split_cond["bits_per_res"]["value"] < split_cond["bits_per_res"]["ci95_high"]

    paired = compute_paired_b_ext_with_bootstrap(
        recs,
        cond_bpr * weights,
        uncond_bpr * weights,
        weights,
        seed_tag="paired_test",
    )
    indep_se = math.hypot(
        split_cond["bits_per_res"]["bootstrap_se"],
        split_uncond["bits_per_res"]["bootstrap_se"],
    )
    assert paired["b_ext_raw_bits_per_res"] == pytest.approx(float(np.mean(uncond_bpr - cond_bpr)), abs=1e-9)
    # Paired cluster resampling MUST cancel shared protein-level variance!
    assert paired["se_b_ext_raw_bits_per_res"] < 0.15 * indep_se


# --------------------------------------------------------------------------- #
# 4. Shared Sub-Stratum Routing, Strict Unseen-Fold Isolation, MDM-16 Curve & Dynamic Census
# --------------------------------------------------------------------------- #


class _TokenSelectiveMLM(nn.Module):
    """MLM that assigns distinct entropy to 'A'-rich vs 'W'-rich vs 'C'-rich sequences."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(33, 8)
        self.proj = nn.Linear(8, 33)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
        del attention_mask
        b, t = input_ids.shape
        logits = torch.zeros((b, t, 33), dtype=torch.float32)
        # Detect unmasked context composition per row:
        # 'A' = token 4 -> low entropy (favors token 4 strongly -> ~0.3 bits/res)
        # 'C' = token 5 -> medium entropy
        # 'W' = token 22 -> high entropy ( strongly favors wrong token 4 when target is W -> ~8.0 bits/res!)
        for r in range(b):
            row = input_ids[r]
            if bool((row == 4).any()):
                logits[r, :, 4] = 5.0
            elif bool((row == 5).any()):
                logits[r, :, 5] = 2.0
            else:
                # All-masked or W-rich: strongly favor token 4 so W targets (token 22) suffer huge NLL!
                logits[r, :, 4] = 4.5
        return SimpleNamespace(logits=logits)


def _build_upgraded_substratum_bundle(
    root: Path,
    *,
    eligible_residues: int = 7_777_777_777,
    all_residues: int = 19_999_999_999,
) -> OpenAuditBundle:
    splits = root / "splits"
    splits.mkdir(parents=True, exist_ok=True)

    def _write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    # Seen buckets ('A'-rich -> low H)
    seen_buckets = []
    for bi, b_name in enumerate(DEPTH_BUCKET_ORDER):
        for k in range(3):
            seq = "A" * 24
            seen_buckets.append(
                AuditSequenceRecord(
                    record_id=f"sb_{bi}_{k}",
                    split="seen_pretrain_buckets",
                    sub_stratum=b_name,
                    sequence=seq,
                    seq_len=len(seq),
                    seq_sha256=f"sb_{bi}_{k}",
                    cluster_size=2**bi,
                    depth_bucket=b_name,
                ).to_dict()
            )
    _write_jsonl(splits / "seen_pretrain_buckets.jsonl", seen_buckets)

    seen_cath = [
        AuditSequenceRecord(
            record_id=f"sc_{k}",
            split="seen_cath_matched",
            sub_stratum="pre2023_swissprot_cath",
            sequence="A" * 24,
            seq_len=24,
            seq_sha256=f"sc_{k}",
            cath_h=f"1.10.10.{k}",
        ).to_dict()
        for k in range(3)
    ]
    _write_jsonl(splits / "seen_cath_matched.jsonl", seen_cath)

    # unseen_homolog with BOTH temporal_post2025_homolog ('C'-rich) and validated_nonpretrain_homolog ('A'-rich)
    unseen_hom = [
        *[
            AuditSequenceRecord(
                record_id=f"uht_{k}",
                split="unseen_homolog",
                sub_stratum="temporal_post2025_homolog",
                sequence="C" * 24,
                seq_len=24,
                seq_sha256=f"uht_{k}",
                cath_h=f"1.10.10.{k}",
            ).to_dict()
            for k in range(3)
        ],
        *[
            AuditSequenceRecord(
                record_id=f"uhv_{k}",
                split="unseen_homolog",
                sub_stratum="validated_nonpretrain_homolog",
                sequence="A" * 24,
                seq_len=24,
                seq_sha256=f"uhv_{k}",
                cath_h=f"2.40.50.{k}",
            ).to_dict()
            for k in range(3)
        ],
    ]
    _write_jsonl(splits / "unseen_homolog.jsonl", unseen_hom)

    # unseen_fold:
    # - Primary: unseen_fold_af3_length_matched ('C'-rich -> moderate H ~ 2.45 bits/res)
    # - Control 1: rare_seen_topology_control ('A'-rich -> very low H ~ 0.14 bits/res)
    # - Control 2: unseen_fold_megascale_miniprotein ('W'-rich -> huge H ~ 10.8 bits/res!)
    unseen_fold = [
        *[
            AuditSequenceRecord(
                record_id=f"uf_af3_{k}",
                split="unseen_fold",
                sub_stratum="unseen_fold_af3_length_matched",
                sequence="C" * 24,
                seq_len=24,
                seq_sha256=f"uf_af3_{k}",
                cath_t=f"9.99.{k}",
            ).to_dict()
            for k in range(4)
        ],
        *[
            AuditSequenceRecord(
                record_id=f"uf_rare_{k}",
                split="unseen_fold",
                sub_stratum="rare_seen_topology_control",
                sequence="A" * 24,
                seq_len=24,
                seq_sha256=f"uf_rare_{k}",
                cath_t=f"3.30.{k}",
            ).to_dict()
            for k in range(4)
        ],
        *[
            AuditSequenceRecord(
                record_id=f"uf_mega_{k}",
                split="unseen_fold",
                sub_stratum="unseen_fold_megascale_miniprotein",
                sequence="W" * 24,
                seq_len=24,
                seq_sha256=f"uf_mega_{k}",
                cath_t=f"8.88.{k}",
            ).to_dict()
            for k in range(4)
        ],
    ]
    _write_jsonl(splits / "unseen_fold.jsonl", unseen_fold)
    _write_jsonl(splits / "paired_3d_panel.jsonl", [])
    np.savez_compressed(splits / "panel_3d_coords.npz")

    # Split custom dynamic population totals evenly across the 5 buckets (with exact sum!)
    elig_per = eligible_residues // 5
    all_per = all_residues // 5
    pop_elig = {}
    pop_all = {}
    for i, b in enumerate(DEPTH_BUCKET_ORDER):
        e_r = elig_per if i < 4 else (eligible_residues - 4 * elig_per)
        a_r = all_per if i < 4 else (all_residues - 4 * all_per)
        pop_elig[b] = {"n_clusters": 1000 + i, "total_residues": e_r, "mean_len": 250.0}
        pop_all[b] = {"n_clusters": 2000 + i, "total_residues": a_r, "mean_len": 300.0}

    manifest = {
        "schema_version": "open_model_audit_bundle_v1",
        "population_buckets_all": pop_all,
        "population_buckets_eligible": pop_elig,
    }
    atomic_write_json_with_sha256(root / "bundle_manifest.json", manifest)
    return OpenAuditBundle(root)


def test_substratum_isolation_mdm16_curve_and_dynamic_population_summary(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    custom_elig = 7_777_777_777
    custom_all = 19_999_999_999
    bundle = _build_upgraded_substratum_bundle(
        bundle_dir, eligible_residues=custom_elig, all_residues=custom_all
    )

    mlm_ev = MaskedLMOpenEvaluator(
        model_id="esm2-8m",
        model=_TokenSelectiveMLM(),
        aa20_ids=list(range(4, 24)),
        mask_id=32,
        pad_id=1,
        cls_id=0,
        eos_id=2,
        device="cpu",
        dtype="float32",
    )
    report = run_audit_for_model(
        mlm_ev,
        bundle,
        batch_size=4,
        n_mlm15_draws=4,
        n_loo_probes=8,
        n_mdm_strata=16,
    )

    # 1. Verify dynamic population census embedded in receipt
    assert report["population_census"]["eligible_total_residues"] == custom_elig
    assert report["population_census"]["all_total_residues"] == custom_all

    # 2. Verify STRICT isolation of primary unseen_fold from diagnostic controls!
    sp = report["sequence_splits"]
    h_af3 = sp["unseen_fold_af3_length_matched"]["mlm_15"]["bits_per_res"]
    h_rare = sp["rare_seen_topology_control"]["mlm_15"]["bits_per_res"]
    h_mega = sp["unseen_fold_megascale_miniprotein"]["mlm_15"]["bits_per_res"]
    assert h_rare < h_af3 < h_mega
    assert sp["unseen_fold_denovo_zero_hit"]["mlm_15"]["bits_per_res"] == pytest.approx(h_af3, abs=1e-12)

    t3_prim = report["three_tier_eq3a_primary"]["mlm_15"]
    assert t3_prim["H_unseen_fold_bits"] == pytest.approx(h_af3, abs=1e-12)
    assert t3_prim["delta_h_univ"] == pytest.approx(H0_BITS - h_af3, abs=1e-12)
    assert "bootstrap" in t3_prim and "delta_h_univ" in t3_prim["bootstrap"]

    # Controls & homolog sublayers are reported separately and match their exact sub-strata
    assert report["three_tier_eq3a_rare_seen_topology_control"]["mlm_15"]["H_unseen_fold_bits"] == pytest.approx(
        h_rare, abs=1e-12
    )
    assert report["three_tier_eq3a_megascale_miniprotein_control"]["mlm_15"]["H_unseen_fold_bits"] == pytest.approx(
        h_mega, abs=1e-12
    )
    assert report["three_tier_eq3a_temporal_post2025_homolog"]["mlm_15"]["H_unseen_homolog_bits"] == pytest.approx(
        sp["unseen_homolog_temporal_post2025"]["mlm_15"]["bits_per_res"], abs=1e-12
    )
    assert report["three_tier_eq3a_validated_nonpretrain_homolog"]["mlm_15"]["H_unseen_homolog_bits"] == pytest.approx(
        sp["unseen_homolog_validated_nonpretrain"]["mlm_15"]["bits_per_res"], abs=1e-12
    )

    # 3. Verify 16-stratum OOD mask-rate curve H(r_s) (raw + per-stratum calibrated transferred from seen_cath_matched)
    curve_uf = sp["unseen_fold_af3_length_matched"]["mdm_16"]["stratum_curve"]
    curve_seen = sp["seen_cath_matched"]["mdm_16"]["stratum_curve"]
    assert len(curve_uf) == 16
    assert all("calibrated_bits_per_res" in pt and "optimal_temperature" in pt for pt in curve_uf)
    for s_idx in range(16):
        assert curve_uf[s_idx]["optimal_temperature"] == pytest.approx(
            curve_seen[s_idx]["optimal_temperature"], abs=1e-9
        )

    # 4. Also verify Galactica/InstructProtein full-vocab diagnostic mode on CausalAROpenEvaluator
    gal_vec = torch.zeros(64, dtype=torch.float32)
    gal_ev = CausalAROpenEvaluator(
        model_id="galactica-125m",
        model=_ConstantLogitCausalLM(gal_vec),
        aa20_ids=list(range(10, 30)),
        bos_prefix_ids=[1],
        primary_readout="ar_aa20",
        enable_full_vocab_diagnostic=True,
        device="cpu",
        dtype="float32",
    )
    gal_report = run_audit_for_model(gal_ev, bundle, batch_size=4)
    gal_uf = gal_report["sequence_splits"]["unseen_fold_af3_length_matched"]
    assert gal_uf["ar_aa20"]["bits_per_res"] == pytest.approx(H0_BITS, abs=1e-5)
    assert gal_uf["ar_aa20"]["aa20_prob_mass"] == pytest.approx(20.0 / 64.0, abs=1e-5)
    assert gal_uf["bpe_seq_bits_per_aa"]["bits_per_res"] == pytest.approx(math.log2(64.0), abs=1e-5)

    # 5. Write receipts and verify summarize_open_model_audit uses dynamic census & preserves 16-stratum curves!
    audit_dir = tmp_path / "audit_out"
    audit_dir.mkdir()
    atomic_write_json_with_sha256(audit_dir / "audit_esm2-8m.json", report)
    atomic_write_json_with_sha256(audit_dir / "audit_galactica-125m.json", gal_report)

    summary = summarize_open_model_audit(audit_dir, bundle_dir=bundle_dir)
    dumped = json.dumps(summary, allow_nan=False)
    assert len(dumped) > 100
    assert summary["population_census"]["eligible_total_residues"] == custom_elig
    assert summary["population_census"]["all_total_residues"] == custom_all

    esm_row = next(r for r in summary["models"] if r["model_id"] == "esm2-8m")
    assert esm_row["eq3a_primary"]["H_unseen_fold_bits"] == pytest.approx(h_af3, abs=1e-4)
    assert esm_row["eq3a_rare_seen_topology_control"]["H_unseen_fold_bits"] == pytest.approx(h_rare, abs=1e-4)
    assert esm_row["eq3a_megascale_miniprotein_control"]["H_unseen_fold_bits"] == pytest.approx(h_mega, abs=1e-4)
    assert esm_row["mdm16_stratum_curves"]["unseen_fold_primary"]["n_strata"] == 16
    assert len(esm_row["mdm16_stratum_curves"]["unseen_fold_primary"]["calibrated_bits_per_res"]) == 16


# --------------------------------------------------------------------------- #
# 5. Multimodal 3D Strict Derangement, DPLM-2 LOO Track Bits, & MSA Depth Sweep
# --------------------------------------------------------------------------- #


def test_shuffled_3d_strict_derangement_and_proteinmpnn_b_ext() -> None:
    from src.capability.unified.proteinmpnn_adapter import ProteinMPNNModel

    # Include a unique longest chain (rec_3, len=36) AND NaN donor coordinates to verify strict derangement + sanitization!
    lengths = [16, 20, 24, 36]
    records = []
    coords_map = {}
    rng = np.random.default_rng(11)
    for idx, L in enumerate(lengths):
        seq = (AA20 * 2)[:L]
        key = f"c_{idx}"
        records.append(
            Paired3DRecord(
                record_id=f"dom_{idx}",
                domain_group="natural_cath_s40" if idx < 2 else "de_novo_zero_hit",
                sequence=seq,
                seq_len=L,
                seq_sha256=f"sha3d_{idx}",
                three_di_seq="D" * L,
                coords_key=key,
                source_kind="cath_s40" if idx < 2 else "denovo",
            )
        )
        arr = rng.normal(0.0, 4.0, size=(L, 4, 3)).astype(np.float32)
        if idx == 1:
            arr[2, 3, :] = np.nan  # inject NaN oxygen atom to verify finite sanitization!
        coords_map[key] = arr

    shuf_recs, shuf_coords = build_shuffled_3d_panel(records, coords_map, seed=20261203)
    assert len(shuf_recs) == len(records)
    for orig, shuf in zip(records, shuf_recs):
        # Strict derangement: NEVER self-paired even for the unique longest chain dom_3!
        assert not shuf.coords_key.endswith(f"__shuf__{orig.record_id}")
        c_arr = shuf_coords[shuf.coords_key]
        assert c_arr.shape == (orig.seq_len, 4, 3)
        assert bool(np.isfinite(c_arr).all())

    mpnn_model = ProteinMPNNModel(
        num_letters=21,
        node_features=16,
        edge_features=16,
        hidden_dim=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        k_neighbors=6,
    ).eval()

    class _FakeMPNNAdapter:
        arm = "proteinmpnn-v-020"
        device = "cpu"
        dtype = "float32"
        ckpt_noise_level = 0.2
        spec = SimpleNamespace(variant="vanilla", ca_only=False)

        def __init__(self, m: Any) -> None:
            self.model = m

        def _encode_single_backbone(self, coords: np.ndarray) -> Any:
            assert bool(np.isfinite(coords).all())
            L_c = coords.shape[0]
            X = torch.from_numpy(coords).unsqueeze(0).float()
            mask = torch.ones((1, L_c), dtype=torch.float32)
            res_idx = torch.arange(L_c, dtype=torch.long).unsqueeze(0)
            chain = torch.ones((1, L_c), dtype=torch.long)
            return (*self.model.encode_structure(X, mask, res_idx, chain), mask)

    # Pass sanitized finite coords into ProteinMPNNOpenEvaluator and verify automatic shuffled 3D b_ext!
    finite_coords = {k: np.nan_to_num(v, nan=0.0) for k, v in coords_map.items()}
    mpnn_ev = ProteinMPNNOpenEvaluator(_FakeMPNNAdapter(mpnn_model), n_permutations=2)
    res_3d = mpnn_ev.evaluate_3d_panel(records, finite_coords, n_loo_probes=8, eval_seed=99)
    for scope_node in (
        res_3d["overall"],
        res_3d["by_domain_group"]["natural_cath_s40"],
        res_3d["by_domain_group"]["de_novo_zero_hit"],
    ):
        assert "h_true" in scope_node
        assert "h_shuffled" in scope_node
        assert "b_ext_vs_shuffled" in scope_node
        assert "ar_3d_perm_avg" in scope_node["b_ext_vs_shuffled"]
        assert "loo_3d" in scope_node["b_ext_vs_shuffled"]


class _MockDPLM2StructAdapter:
    def __init__(self, *, is_bit: bool) -> None:
        self.arm = "dplm2-bit-650m" if is_bit else "dplm2-150m"
        self.spec = SimpleNamespace(is_bit=is_bit)
        self.device = "cpu"
        self.dtype = "float32"
        self.model = SimpleNamespace(codebook_embed_dim=13)

    def _precision_ctx(self):
        from contextlib import nullcontext

        return nullcontext()

    def encode_backbone(self, coords: np.ndarray) -> np.ndarray:
        L = int(coords.shape[0])
        return (np.arange(L, dtype=np.int64) % DPLM2_STRUCT_CODEBOOK_SIZE) + STRUCT_VOCAB_OFFSET

    def _build_paired_ids(self, aa_ids_list, struct_ids_list):
        L = len(aa_ids_list[0])
        half = L + 2
        out = torch.full((1, 2 * half), PAD_ID, dtype=torch.long)
        out[0, 0] = STRUCT_CLS_ID
        out[0, 1 : 1 + L] = torch.as_tensor(struct_ids_list[0], dtype=torch.long)
        out[0, 1 + L] = STRUCT_EOS_ID
        out[0, half] = AA_CLS_ID
        out[0, half + 1 : half + 1 + L] = torch.as_tensor(aa_ids_list[0], dtype=torch.long)
        out[0, half + 1 + L] = AA_EOS_ID
        return out, half

    def _forward_paired(self, input_ids: torch.Tensor, *, single_modality: bool = False):
        assert single_modality is False
        half = input_ids.shape[1] // 2
        assert int((input_ids[:, half:] == AA_MASK_ID).sum().item()) == 0
        assert int((input_ids[:, :half] == STRUCT_MASK_ID).sum().item()) > 0
        bsz, total = input_ids.shape
        if self.spec.is_bit:
            return {"struct_logits": torch.zeros((bsz, half, 26), dtype=torch.float32)}
        return {"logits": torch.zeros((bsz, total, STRUCT_VOCAB_OFFSET + DPLM2_STRUCT_CODEBOOK_SIZE + 4))}


@pytest.mark.parametrize("is_bit", [False, True])
def test_dplm2_track_bits_includes_batched_loo(is_bit: bool) -> None:
    recs = [
        Paired3DRecord(
            record_id=f"d2_{i}",
            domain_group="natural_cath_s40" if i == 0 else "de_novo_zero_hit",
            sequence=AA20[:16],
            seq_len=16,
            seq_sha256=f"d2_{i}",
            three_di_seq="D" * 16,
            coords_key=f"k_{i}",
            source_kind="test",
        )
        for i in range(2)
    ]
    coords = {f"k_{i}": np.zeros((16, 4, 3), dtype=np.float32) for i in range(2)}
    res = evaluate_dplm2_structure_track(
        _MockDPLM2StructAdapter(is_bit=is_bit),
        recs,
        coords,
        n_mdm_strata=4,
        n_mlm15_draws=2,
        n_loo_probes=6,
        loo_batch_size=3,
    )
    assert "loo" in res["overall"]
    assert res["overall"]["loo"]["n_loo_probes"] == 6
    assert res["overall"]["loo"]["H_theta_X_given_S_bits"] == pytest.approx(math.log2(8192.0), abs=1e-5)


class _MockMSATransformerAdapter:
    def __init__(self) -> None:
        self.model = nn.Linear(8, 8)
        self.device = "cpu"
        self.dtype = "float32"
        self.backend = "mock_msa"
        self.mask_id = 32
        self.cls_id = 0
        self.gap_id = 30
        self.aa_to_id = {aa: 4 + idx for idx, aa in enumerate(AA20)}
        self.batch_sizes_seen: list[int] = []

    def _encode_msa(self, aligned_rows: list[str]) -> torch.Tensor:
        L = len(aligned_rows[0])
        mat = torch.full((1, len(aligned_rows), L + 1), self.gap_id, dtype=torch.long)
        mat[:, :, 0] = self.cls_id
        for r_i, row in enumerate(aligned_rows):
            for c_i, ch in enumerate(row):
                mat[0, r_i, c_i + 1] = self.gap_id if ch == "-" else self.aa_to_id[ch]
        return mat

    def _forward_msa_logits(self, tokens_3d: torch.Tensor) -> torch.Tensor:
        b, d, t = tokens_3d.shape
        self.batch_sizes_seen.append(int(b))
        logits = torch.zeros((b, d, t, 33), dtype=torch.float32)
        # Reward column alignment: boost logit of whichever AA appears at column c in row 1!
        if d >= 2:
            homolog_tok = tokens_3d[:, 1, :]  # (B, T)
            valid = (homolog_tok >= 4) & (homolog_tok < 24)
            for bi in range(b):
                cols = torch.nonzero(valid[bi], as_tuple=False).squeeze(-1)
                if cols.numel() > 0:
                    logits[bi, 0, cols, homolog_tok[bi, cols]] = 3.5
        return logits


def test_msa_batching_fix_and_depth_sweep_col_align_ablation() -> None:
    ad = _MockMSATransformerAdapter()
    # batch_size=3 with n_mlm15_draws=5 tests chunk sizes [3, 2] (catching the old min(d_start+bs, bs) bug!)
    ev = MSATransformerBExtEvaluator(ad, n_mlm15_draws=5, max_msa_depth=65, batch_size=3)
    seq_a = "ACDEFGHIKLMNPQRSTVWY"
    seq_b = "WYVTSRQPNMLKIHGFEDCA"
    recs = [
        MSARecord(
            record_id="fam_0",
            sequence=seq_a,
            homologs_aligned=tuple([seq_a] * 8),
            homologs_raw=tuple([seq_a] * 8),
            neff_full=32.0,
            natural_stratum="neff_32_to_128",
        ),
        MSARecord(
            record_id="fam_1",
            sequence=seq_b,
            homologs_aligned=tuple([seq_b] * 8),
            homologs_raw=tuple([seq_b] * 8),
            neff_full=48.0,
            natural_stratum="neff_32_to_128",
        ),
    ]
    sweep = evaluate_msa_depth_sweep_panel(ev, recs, depths=(0, 1, 4, 16, 64))
    assert ad.batch_sizes_seen[:2] == [3, 2]
    assert sweep["depths_evaluated"] == [0, 1, 4, 16, 64]
    assert sweep["by_depth"]["D_0"]["aligned_col_align_on"]["b_ext_vs_empty_raw_bits_per_res"] == pytest.approx(
        0.0, abs=1e-9
    )

    d4 = sweep["by_depth"]["D_4"]
    # True column-aligned homologs match query column-by-column -> higher b_ext than column-permuted (col_align=off) and cross-family shuffled!
    assert d4["aligned_col_align_on"]["b_ext_vs_empty_raw_bits_per_res"] > 1.5
    assert d4["aligned_col_align_on"]["b_ext_vs_shuffled_raw_bits_per_res"] > 1.5
    assert d4["col_align_on_vs_off_gain"]["b_ext_vs_empty_raw_bits_per_res"] > 0.5


# --------------------------------------------------------------------------- #
# 6. ProDiT (321M / 576M) Continuous-3D + Sequence MDM Evaluator & Summaries
# --------------------------------------------------------------------------- #


def test_prodit_evaluator_unconditional_and_3d_conditioned_protocol(tmp_path: Path) -> None:
    from src.capability.open_model_audit.evaluators import (
        PRODIT_MASK_IDX,
        ProDiTModel,
        ProDiTOpenEvaluator,
        load_open_audit_evaluator,
    )
    from src.capability.supply_demand.panmodal_b_ext import build_unified_panmodal_summary
    from src.capability.unified.roster import OPEN_AUDIT_MODELS, PRODIT_COMPANION_MODELS

    assert PRODIT_COMPANION_MODELS == ("prodit-321m", "prodit-576m")
    for mid in PRODIT_COMPANION_MODELS:
        assert mid in OPEN_AUDIT_MODELS
        assert infer_open_audit_family(mid) == "prodit"
        assert get_arm_metadata(mid).paradigm == "multimodal_diffusion"

    # 1. Tiny synthetic zero-decoder ProDiTModel (with massive decoy logit on MASK_IDX=20)
    #    must yield exact H0_BITS = log2(20) on AA20!
    model = ProDiTModel(dim=32, heads=4, n_blocks=2, ntoks=21, attn_mask_bins=2, num_go_terms=16).eval()
    with torch.no_grad():
        model.seq_out.decoder.weight.zero_()
        model.seq_out.bias.zero_()
        model.seq_out.bias[PRODIT_MASK_IDX] = 80.0

    ckpt_file = tmp_path / "321M.ckpt"
    torch.save({"ema": {"params": model.state_dict()}}, ckpt_file)
    ev = load_open_audit_evaluator(str(ckpt_file), device="cpu", dtype="float32")
    assert isinstance(ev, ProDiTOpenEvaluator)
    assert ev.model_id == "prodit-321m"
    assert ev.primary_readout == "mdm_16"
    assert ev.supports_sequence_splits and ev.supports_3d_panel and ev.supports_3d_ablation

    bundle_dir = tmp_path / "bundle_prodit"
    bundle = _build_upgraded_substratum_bundle(bundle_dir)
    # Add 2 natural + 2 de novo 3D records to paired_3d_panel for full S | Z + shuffled control check
    p3_rows = []
    coords_pack = {}
    for idx in range(4):
        seq = (AA20 * 2)[:24]
        ck = f"pk_{idx}"
        t = np.arange(24, dtype=np.float32)
        ca = np.stack([3.8 * np.cos(t * 0.6 + idx), 3.8 * np.sin(t * 0.6 + idx), 1.5 * t], axis=-1)
        coords_pack[ck] = np.stack([ca - 0.5, ca, ca + 0.5, ca + 0.2], axis=1).astype(np.float32)
        p3_rows.append(
            Paired3DRecord(
                record_id=f"p3_{idx}",
                domain_group="natural_cath_s40" if idx < 2 else "de_novo_zero_hit",
                sequence=seq,
                seq_len=24,
                seq_sha256=f"p3sha_{idx}",
                three_di_seq="D" * 24,
                coords_key=ck,
                source_kind="test3d",
            ).to_dict()
        )
    (bundle_dir / "splits/paired_3d_panel.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in p3_rows), encoding="utf-8"
    )
    np.savez_compressed(bundle_dir / "splits/panel_3d_coords.npz", **coords_pack)
    bundle = OpenAuditBundle(bundle_dir)

    report = run_audit_for_model(
        ev,
        bundle,
        batch_size=4,
        n_mlm15_draws=2,
        n_loo_probes=4,
        n_mdm_strata=4,
    )
    uf_mdm = report["sequence_splits"]["unseen_fold_af3_length_matched"]["mdm_16"]
    assert uf_mdm["bits_per_res"] == pytest.approx(H0_BITS, abs=1e-4)
    assert len(uf_mdm["stratum_curve"]) == 4

    ov_3d = report["paired_3d_panel"]["overall"]
    assert "unconditioned_null_Z" in ov_3d
    assert "conditioned_3d" in ov_3d
    assert "shuffled_3d" in ov_3d
    assert "b_ext" in ov_3d and "mdm_16" in ov_3d["b_ext"]
    assert "b_ext_vs_shuffled" in ov_3d and "mdm_16" in ov_3d["b_ext_vs_shuffled"]
    assert ov_3d["b_ext"]["mdm_16"]["b_ext_raw_bits_per_res"] == pytest.approx(0.0, abs=1e-4)
    assert ov_3d["b_ext_vs_shuffled"]["mdm_16"]["b_ext_raw_bits_per_res"] == pytest.approx(0.0, abs=1e-4)

    audit_dir = tmp_path / "prodit_audit"
    audit_dir.mkdir()
    atomic_write_json_with_sha256(audit_dir / "audit_prodit-321m.json", report)
    summary = summarize_open_model_audit(audit_dir, bundle_dir=bundle_dir)
    prodit_row = next(r for r in summary["models"] if r["model_id"] == "prodit-321m")
    assert prodit_row["family_group"] == "ProDiT"
    assert prodit_row["paired_3d_panel"]["kind"] == "multitrack_3d_ablation"

    pan_summary = build_unified_panmodal_summary(tmp_path / "empty_panmodal", open_audit_dir=audit_dir)
    prodit_pan = [
        r for r in pan_summary["rows"] if r["model_id"] == "prodit-321m" and r["stratum"] == "overall"
    ]
    assert any(
        r["modality_subtype"] == "3d_backbone_continuous_diffusion"
        and r["readout"] == "mdm_16"
        and r["b_ext_vs_shuffled_raw"] is not None
        for r in prodit_pan
    )


@pytest.mark.skipif(
    not Path("/Data/lzp/models/general_plm_20261120/prodit/321M.ckpt").is_file(),
    reason="Real ProDiT 321M.ckpt not staged locally",
)
def test_real_prodit_321m_lysozyme_s_vs_s_given_z_smoke() -> None:
    from src.capability.open_model_audit.cohort import seq_sha256
    from src.capability.open_model_audit.evaluators import load_open_audit_evaluator

    ev = load_open_audit_evaluator("prodit-321m", device="cpu", dtype="float32")
    seq_1dpx = (
        "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTP"
        "GSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
    )
    npz_1dpx = Path("/Data/lzp/models/general_plm_20261120/prodit/ProDiT/data/pdb_npz/dp/1dpx_A.npz")
    if not npz_1dpx.is_file():
        pytest.skip("1dpx_A.npz sample structure not present")
    atom37 = np.load(npz_1dpx)["all_atom_positions"].astype(np.float32)
    coords_ncaco = np.stack([atom37[:, 0], atom37[:, 1], atom37[:, 2], atom37[:, 4]], axis=1)

    p3 = [
        Paired3DRecord(
            record_id="1dpx_A",
            domain_group="natural_cath_s40",
            sequence=seq_1dpx,
            seq_len=len(seq_1dpx),
            seq_sha256=seq_sha256(seq_1dpx),
            three_di_seq="D" * len(seq_1dpx),
            coords_key="1dpx_A",
            source_kind="pdb",
        )
    ]
    res = ev.evaluate_3d_panel(
        p3,
        {"1dpx_A": coords_ncaco},
        batch_size=2,
        n_mlm15_draws=1,
        n_loo_probes=2,
        n_mdm_strata=2,
    )
    ov = res["overall"]
    # Clean continuous 3D backbone MUST supply large positive b_ext (> 1.5 bits/res) vs both empty and shuffled!
    assert ov["b_ext"]["mdm_16"]["b_ext_raw_bits_per_res"] > 1.5
    assert ov["b_ext_vs_shuffled"]["mdm_16"]["b_ext_raw_bits_per_res"] > 1.5
