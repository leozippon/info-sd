"""Comprehensive unit and integration tests for 1.5 Engram, 1.6 Looped, 1.7 Routing, and 2.1 Validation."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.supply_calibration.run_architecture_supply_suite import (
    build_canonical_architecture_queues,
    build_attnres_expansion_queue,
)
from scripts.supply_calibration.summarize_architecture_supply_suite import (
    summarize_architecture_receipts,
)
from scripts.demand_phase_diagram.run_natural_arch_validation import (
    build_canonical_natural_arch_queue,
    build_natural_attnres_queue,
)
from src.infosd.architectures import (
    BOS_TOKEN_ID,
    ENGRAM_MASK_TOKEN_ID,
    FIXED_SPECIAL_TOKEN_ID,
    MASK_TOKEN_ID,
    SCALE_SPECS,
    VOCAB_AA,
    ArchitectureRunSpec,
    ArchitectureSpec,
    ArchitectureTransformer,
    AttnResConfig,
    EngramConfig,
    LoopedConfig,
    MultiHeadPrimeEngramLookup,
    ResidualRoutingConfig,
    build_architecture_optimizer,
    build_architecture_spec,
    build_mini_synthetic_fixture,
    count_architecture_parameters,
    default_attnres_blocks,
    evaluate_synthetic_pool,
    execute_architecture_run,
    is_arch_run_completed,
    load_synthetic_pool_slice,
    normalize_tokens_for_engram,
    sinkhorn_knopp_birkhoff,
    validate_engram_orders,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings
from src.infosd.architectures.engram import _is_prime
from src.infosd.supply_demand.objectives import prepare_objective_batch


# --------------------------------------------------------------------------- #
# 1. Baseline Exact Scale Geometry & All Objectives
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("scale_id", ["8m", "35m", "150m"])
def test_dense_baseline_exact_non_embedding_params(scale_id: str) -> None:
    model = ArchitectureTransformer("dense", "oa_uniform", scale_id=scale_id, max_seq_len=64)
    counts = count_architecture_parameters(model)
    assert counts["n_params_core"] == SCALE_SPECS[scale_id].exact_non_embedding_params
    assert counts["n_params_active_core"] == SCALE_SPECS[scale_id].exact_non_embedding_params
    assert counts["n_params_sparse_engram"] == 0
    assert counts["n_params_sparse_moe"] == 0


@pytest.mark.parametrize("objective", ["ar", "mlm_15", "mlm_30", "mlm_50", "oa_uniform", "mdm_cosine"])
def test_backbone_forward_across_all_objectives(objective: str) -> None:
    model = ArchitectureTransformer("dense", objective, scale_id="0.5m", max_seq_len=32)
    tokens = torch.randint(0, VOCAB_AA, (4, 24), dtype=torch.long)
    lengths = torch.tensor([24, 20, 16, 12], dtype=torch.long)
    prep = prepare_objective_batch(objective, tokens, lengths)
    logits = model(prep.input_ids, prep.attention_mask, right_padded=True)
    assert logits.shape == (4, 24, VOCAB_AA)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


# --------------------------------------------------------------------------- #
# 2. 1.5 Engram: Anti-Leakage (MLM/MDM & AR), Order Guard (k>=7), Prime Buckets, Muon+AdamW
# --------------------------------------------------------------------------- #


def test_engram_forbids_7mer_and_supports_optional_6mer() -> None:
    with pytest.raises(ValueError, match="strictly forbidden"):
        validate_engram_orders((3, 4, 7))
    with pytest.raises(ValueError, match="strictly forbidden"):
        EngramConfig(enabled=True, orders=(3, 5, 8))
    with pytest.raises(ValueError):
        validate_engram_orders((1, 3))

    cfg_6 = EngramConfig(enabled=True, orders=(3, 4, 5), include_6mer=True)
    assert cfg_6.orders == (3, 4, 5, 6)


def test_engram_bidirectional_strict_anti_leakage_at_masked_and_unmasked_positions() -> None:
    """Scrambling target s_t at masked positions MUST produce bit-identical Engram embeddings & logits."""
    torch.manual_seed(1234)
    model = ArchitectureTransformer("engram_1x", "oa_uniform", scale_id="0.5m", max_seq_len=32)
    model.eval()

    # Verify prime bucket counts on every head
    engram_blocks = [b.engram for b in model.blocks if b.engram is not None]
    assert len(engram_blocks) >= 1
    for eb in engram_blocks:
        primes = eb.lookup.bucket_counts
        assert len(set(primes)) == len(primes)
        assert all(_is_prime(p) for p in primes)

    # Construct base sequence batch and mask a subset of positions
    seq_a = torch.randint(0, VOCAB_AA, (3, 24), dtype=torch.long)
    masked_positions = [2, 7, 15, 22]

    seq_b = seq_a.clone()
    for pos in masked_positions:
        # Scramble ground-truth target s_t to completely different amino acids!
        seq_b[:, pos] = (seq_a[:, pos] + 7 + pos) % VOCAB_AA

    mask_bool = torch.zeros((3, 24), dtype=torch.bool)
    for pos in masked_positions:
        mask_bool[:, pos] = True

    # Test both variable-length MASK_TOKEN_ID (21) and Stage-1 FIXED_SPECIAL_TOKEN_ID (20)
    for mask_tok in (MASK_TOKEN_ID, FIXED_SPECIAL_TOKEN_ID):
        inp_a = torch.where(mask_bool, mask_tok, seq_a)
        inp_b = torch.where(mask_bool, mask_tok, seq_b)
        norm_a = normalize_tokens_for_engram(inp_a, is_causal=False)
        assert (norm_a[:, masked_positions] == ENGRAM_MASK_TOKEN_ID).all()

        for eb in engram_blocks:
            emb_a = eb.lookup_memory(inp_a)
            emb_b = eb.lookup_memory(inp_b)
            assert torch.equal(emb_a, emb_b)

        logits_a = model(inp_a)
        logits_b = model(inp_b)
        assert torch.equal(logits_a, logits_b)

    # Even stronger structural test: mutate token at single position `t_probe` WITHOUT masking it
    # and verify Engram embedding AT `t_probe` is STILL bit-for-bit identical because offset 0 is excluded!
    lookup = MultiHeadPrimeEngramLookup(
        orders=(3, 4, 5, 6),
        n_heads=4,
        d_mem=128,
        target_table_params=16_384,
        is_causal=False,
    )
    t_probe = 11
    unmasked_a = seq_a.clone()
    unmasked_b = seq_a.clone()
    unmasked_b[:, t_probe] = (unmasked_a[:, t_probe] + 13) % VOCAB_AA
    mem_unmasked_a = lookup(unmasked_a)
    mem_unmasked_b = lookup(unmasked_b)
    assert torch.equal(mem_unmasked_a[:, t_probe, :], mem_unmasked_b[:, t_probe, :])


def test_engram_ar_strict_causal_anti_leakage() -> None:
    """Under AR, scrambling s_t..s_{L-1} MUST leave Engram embeddings & logits at <= t bit-identical."""
    torch.manual_seed(4321)
    model = ArchitectureTransformer("engram_1x", "ar", scale_id="0.5m", max_seq_len=32)
    model.eval()

    seq_a = torch.randint(0, VOCAB_AA, (2, 20), dtype=torch.long)
    t_cut = 9
    seq_b = seq_a.clone()
    seq_b[:, t_cut:] = (seq_a[:, t_cut:] + 11) % VOCAB_AA  # Mutate s_{t_cut} and all future tokens!

    lengths = torch.full((2,), 20, dtype=torch.long)
    prep_a = prepare_objective_batch("ar", seq_a, lengths)
    prep_b = prepare_objective_batch("ar", seq_b, lengths)
    assert prep_a.input_ids[0, 0].item() == BOS_TOKEN_ID

    engram_blocks = [b.engram for b in model.blocks if b.engram is not None]
    for eb in engram_blocks:
        mem_a = eb.lookup_memory(prep_a.input_ids, prep_a.attention_mask)
        mem_b = eb.lookup_memory(prep_b.input_ids, prep_b.attention_mask)
        # Position t_cut predicts s_{t_cut} using strictly s_0..s_{t_cut-1} -> bit-identical for 0..t_cut!
        assert torch.equal(mem_a[:, : t_cut + 1, :], mem_b[:, : t_cut + 1, :])

    logits_a = model(prep_a.input_ids, prep_a.attention_mask, right_padded=True)
    logits_b = model(prep_b.input_ids, prep_b.attention_mask, right_padded=True)
    assert torch.allclose(logits_a[:, : t_cut + 1, :], logits_b[:, : t_cut + 1, :], atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("preset,mult", [("engram_1x", 1.0), ("engram_4x", 4.0), ("engram_8x", 8.0)])
def test_engram_table_capacity_presets_and_muon_adamw_split(preset: str, mult: float) -> None:
    model = ArchitectureTransformer(preset, "oa_uniform", scale_id="8m", max_seq_len=32)
    counts = count_architecture_parameters(model)
    p_dense = SCALE_SPECS["8m"].exact_non_embedding_params
    target_engram = mult * p_dense
    rel_err = abs(counts["n_params_sparse_engram"] - target_engram) / target_engram
    assert rel_err < 0.002
    assert counts["n_params_non_embedding_total"] == counts["n_params_core"] + counts["n_params_sparse_engram"]

    opt, split = build_architecture_optimizer(
        model,
        optimizer_name="muon",
        peak_lr=1e-3,
        weight_decay=0.01,
        device=torch.device("cpu"),
    )
    assert split["n_params_adamw_engram"] == counts["n_params_sparse_engram"]
    assert split["n_params_muon"] > 0
    total_opt_params = sum(split.values())
    assert total_opt_params == counts["n_params_total"]


# --------------------------------------------------------------------------- #
# 3. 1.6 Looped: Strictly Identical P_core Across k_loop in {1, 2, 4}
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("scale_id", ["35m", "150m"])
def test_looped_strict_iso_parameter_count_across_k1_k2_k4(scale_id: str) -> None:
    spec_k1 = build_architecture_spec("looped_k1", scale_id=scale_id)
    spec_k2 = build_architecture_spec("looped_k2", scale_id=scale_id)
    spec_k4 = build_architecture_spec("looped_k4", scale_id=scale_id)

    # Check effective depth scaling on 35m (2+7*k+2 -> 11/18/32) and 150m (3+15*k+3 -> 21/36/66)
    n_l = SCALE_SPECS[scale_id].n_layers
    assert spec_k1.looped.effective_depth(n_l) < spec_k2.looped.effective_depth(n_l)
    assert spec_k2.looped.effective_depth(n_l) < spec_k4.looped.effective_depth(n_l)

    if scale_id == "35m":
        m1 = ArchitectureTransformer(spec_k1, "oa_uniform", max_seq_len=32)
        m2 = ArchitectureTransformer(spec_k2, "oa_uniform", max_seq_len=32)
        m4 = ArchitectureTransformer(spec_k4, "oa_uniform", max_seq_len=32)
        c1 = count_architecture_parameters(m1)
        c2 = count_architecture_parameters(m2)
        c4 = count_architecture_parameters(m4)
        assert c1["n_params_core"] == c2["n_params_core"] == c4["n_params_core"]
        assert c1["n_params_total"] == c2["n_params_total"] == c4["n_params_total"]

        # Verify DDP-safe dense gradients on loop_step_weight & loop_gate_logit even for k_loop=1!
        inp = torch.randint(0, VOCAB_AA, (2, 16), dtype=torch.long)
        logits, taps = m1.forward_with_layer_taps(inp)
        logits.sum().backward()
        assert m1.loop_controller is not None
        assert m1.loop_controller.loop_step_weight.grad is not None
        assert m1.loop_controller.loop_gate_logit.grad is not None
        tap_names = [n for n, _ in taps]
        assert "loop_1" in tap_names


# --------------------------------------------------------------------------- #
# 4. 1.7 Residual Anti-Erasure (mHC, Value Residual, Gated Attention) & MoE
# --------------------------------------------------------------------------- #


def test_mhc_birkhoff_doubly_stochastic_overhead_and_symmetry_breaking() -> None:
    torch.manual_seed(77)
    logits = torch.eye(4) * 3.0 + 0.1 * torch.randn(4, 4)
    mat = sinkhorn_knopp_birkhoff(logits, n_iters=5)
    assert (mat > 0.0).all()
    assert torch.allclose(mat.sum(dim=-2), torch.ones(4), atol=1e-6)
    assert torch.allclose(mat.sum(dim=-1), torch.ones(4), atol=1e-2)
    svals = torch.linalg.svdvals(mat)
    assert float(svals.max().item()) <= 1.005

    mat_tight = sinkhorn_knopp_birkhoff(logits, n_iters=25)
    assert torch.allclose(mat_tight.sum(dim=-1), torch.ones(4), atol=1e-6)
    assert torch.allclose(mat_tight.sum(dim=-2), torch.ones(4), atol=1e-6)

    model = ArchitectureTransformer("mhc", "ar", scale_id="35m", max_seq_len=32)
    counts = count_architecture_parameters(model)
    p_ref = SCALE_SPECS["35m"].exact_non_embedding_params
    overhead_frac = (counts["n_params_core"] - p_ref) / float(p_ref)
    assert 0.0 < overhead_frac < 0.002  # Strictly < 0.2% per charter!

    small_mhc = ArchitectureTransformer("mhc", "ar", scale_id="0.5m", max_seq_len=16)
    inp = torch.randint(0, VOCAB_AA, (2, 12), dtype=torch.long)
    out = small_mhc(inp)
    out.sum().backward()
    blk0 = small_mhc.blocks[0]
    assert blk0.mhc_attn is not None
    assert (blk0.mhc_attn.alpha_in() >= 0.0).all()
    assert (blk0.mhc_attn.alpha_out() >= 0.0).all()
    grad_in = blk0.mhc_attn.mhc_alpha_in_logits.grad
    assert grad_in is not None and float(grad_in.std().item()) > 0.0


@pytest.mark.parametrize("preset", ["value_residual", "gated_attn_headwise", "gated_attn_elementwise"])
def test_value_residual_and_gated_attention_gradients(preset: str) -> None:
    model = ArchitectureTransformer(preset, "oa_uniform", scale_id="0.5m", max_seq_len=16)
    inp = torch.randint(0, VOCAB_AA, (2, 12), dtype=torch.long)
    logits = model(inp)
    logits.mean().backward()
    if preset == "value_residual":
        assert model.blocks[0].attn.val_res_logit is None
        assert model.blocks[1].attn.val_res_logit is not None
        assert model.blocks[1].attn.val_res_logit.grad is not None
    else:
        assert model.blocks[0].attn.W_attn_gate is not None
        assert model.blocks[0].attn.W_attn_gate.weight.grad is not None


def test_moe_and_moe_engram_iso_total_and_iso_active_presets() -> None:
    dense_35 = count_architecture_parameters(
        ArchitectureTransformer("dense", "oa_uniform", scale_id="35m", max_seq_len=16)
    )
    dense_150_ref = SCALE_SPECS["150m"].exact_non_embedding_params

    moe_iso150 = count_architecture_parameters(
        ArchitectureTransformer("moe_iso_total_150m", "oa_uniform", scale_id="35m", max_seq_len=16)
    )
    # Active core matches 35M within < 0.2%; total core matches 150M within ~6%
    assert abs(moe_iso150["n_params_active_core"] - dense_35["n_params_active_core"]) / dense_35["n_params_active_core"] < 0.003
    assert abs(moe_iso150["n_params_non_embedding_total"] - dense_150_ref) / dense_150_ref < 0.06

    # Iso-active FLOPs & Iso-P_total triad (~35.4M active, ~172M-178M total non-embedding)
    c_moe4 = count_architecture_parameters(
        ArchitectureTransformer("moe_4x", "oa_uniform", scale_id="35m", max_seq_len=16)
    )
    c_eng4 = count_architecture_parameters(
        ArchitectureTransformer("engram_4x", "oa_uniform", scale_id="35m", max_seq_len=16)
    )
    c_hyb = count_architecture_parameters(
        ArchitectureTransformer("moe_2x_engram_2x", "oa_uniform", scale_id="35m", max_seq_len=16)
    )
    for c in (c_moe4, c_eng4, c_hyb):
        assert abs(c["n_params_active_core"] - dense_35["n_params_active_core"]) / dense_35["n_params_active_core"] < 0.01
    assert abs(c_moe4["n_params_non_embedding_total"] - c_eng4["n_params_non_embedding_total"]) / c_eng4["n_params_non_embedding_total"] < 0.035
    assert abs(c_hyb["n_params_non_embedding_total"] - c_eng4["n_params_non_embedding_total"]) / c_eng4["n_params_non_embedding_total"] < 0.01

    # Verify router bias step update & DDP zero-touch gradient safety on tiny 1-token batch
    small_moe = ArchitectureTransformer("moe_2x_engram_2x", "oa_uniform", scale_id="0.5m", max_seq_len=16)
    small_moe.train()
    tiny_inp = torch.randint(0, VOCAB_AA, (1, 2), dtype=torch.long)  # Only 2 tokens across 8 experts!
    out = small_moe(tiny_inp)
    out.sum().backward()
    for name, p in small_moe.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient on {name}"
    small_moe.step_moe_router_biases(sync_ddp=False)
    diag = small_moe.architecture_diagnostics()
    assert "moe" in diag and diag["moe"][0]["bias_abs_max"] > 0.0


# --------------------------------------------------------------------------- #
# 5. End-to-End Dual-Pool Execution, Layerwise Probes, & Queue/Summary Contracts
# --------------------------------------------------------------------------- #


def test_end_to_end_dual_pool_training_probes_and_summary(tmp_path: Path) -> None:
    synth_dir = build_mini_synthetic_fixture(
        tmp_path / "mini_synth",
        n_families=16,
        seqs_per_family=4,
        seq_len=64,
    )
    out_rand = tmp_path / "out_rand"
    out_synth = tmp_path / "out_synth"

    spec_rand = ArchitectureRunSpec(
        run_id="canary_engram_1x_rand_mdm",
        pool_type="pure_random",
        architecture=build_architecture_spec("engram_1x", scale_id="0.5m"),
        objective="oa_uniform",
        max_epochs=2,
        eval_epochs=(1, 2),
        n_sequences_override=32,
        max_seq_len=64,
        batch_size=16,
        optimizer="muon",
        precision="fp32_strict",
        save_final_checkpoint=False,
    )
    res_rand = execute_architecture_run(spec_rand, out_rand, device="cpu")
    assert res_rand["status"] == "complete"
    assert is_arch_run_completed(out_rand / "runs", spec_rand.run_id)
    fe_rand = res_rand["final_eval"]
    assert fe_rand["P_engram"] > 0
    assert fe_rand["P_total"] == fe_rand["P_core"] + fe_rand["P_engram"]
    assert "c_eff_core" in fe_rand and "c_eff_total" in fe_rand

    spec_synth = ArchitectureRunSpec(
        run_id="canary_looped_k2_synth_ar",
        pool_type="synthetic_gt",
        architecture=build_architecture_spec("looped_k2", scale_id="0.5m"),
        objective="ar",
        max_epochs=2,
        eval_epochs=(1, 2),
        d_tokens=64 * 32,
        m_families=16,
        max_seq_len=64,
        batch_size=16,
        optimizer="muon",
        precision="fp32_strict",
        eval_layerwise_probes_at_final=True,
        save_final_checkpoint=False,
    )
    res_synth = execute_architecture_run(
        spec_synth,
        out_synth,
        synthetic_pool_dir=synth_dir,
        device="cpu",
    )
    assert res_synth["status"] == "complete"
    fe_synth = res_synth["final_eval"]
    assert math.isfinite(float(fe_synth["Delta_cal"]))
    probes = fe_synth["layerwise_probes"]
    assert "multihop" in probes and "3_hop" in probes["multihop"]
    assert "burial" in probes
    assert "long_range_contacts" in probes
    assert "synthetic_ddg_probe" in probes

    summary = summarize_architecture_receipts([res_rand, res_synth])
    assert summary["n_completed_runs"] == 2

    queues = build_canonical_architecture_queues()
    assert len(queues["s1_5_engram"]) > 0
    assert len(queues["s1_6_looped"]) > 0
    assert len(queues["s1_7_residual_routing"]) > 0
    # Ensure round-trip JSON serialization
    sample_dict = queues["s1_5_engram"][0].to_dict()
    reloaded = ArchitectureRunSpec.from_dict(json.loads(json.dumps(sample_dict)))
    assert reloaded.run_id == sample_dict["run_id"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bf16 GPU test")
@pytest.mark.parametrize(
    "preset,objective",
    [
        ("engram_4x", "oa_uniform"),
        ("looped_k4", "ar"),
        ("mhc", "oa_uniform"),
        ("value_residual", "mlm_15"),
        ("gated_attn_elementwise", "ar"),
        ("moe_2x_engram_2x", "oa_uniform"),
    ],
)
def test_cuda_bf16_and_gradient_checkpointing_across_all_architectures(
    preset: str,
    objective: str,
) -> None:
    device = torch.device("cuda:0")
    model = ArchitectureTransformer(
        preset,
        objective,
        scale_id="8m",
        max_seq_len=64,
        gradient_checkpointing=True,
    ).to(device=device)
    model.train()

    opt, _ = build_architecture_optimizer(
        model,
        optimizer_name="muon",
        peak_lr=1e-3,
        weight_decay=0.01,
        device=device,
    )
    tokens = torch.randint(0, VOCAB_AA, (4, 32), device=device, dtype=torch.long)
    lengths = torch.tensor([32, 28, 24, 20], device=device, dtype=torch.long)
    prep = prepare_objective_batch(objective, tokens, lengths)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(prep.input_ids, prep.attention_mask, right_padded=True)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    loss = logits[prep.loss_mask].pow(2).mean()
    loss.backward()
    opt.step()
    model.step_moe_router_biases(sync_ddp=False)


def test_synthetic_pool_store_and_eval_suite_contract_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact compatibility with src.infosd.synthetic_pool reader & probe contract (#418)."""
    pool_dir = tmp_path / "synthetic_gt_100m"
    pool_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(99))

    class _MockView:
        def __init__(self, n: int, seq_len: int = 32) -> None:
            self.sequences = rng.integers(0, VOCAB_AA, size=(n, seq_len), dtype=np.uint8)
            self.family_ids = np.arange(n, dtype=np.uint16) % 8

    class _MockSyntheticPoolStore:
        def __init__(self, root: Path | None = None) -> None:
            self.root = root

        def get_slice(
            self,
            D_tokens: int = 1024,
            M_families: int = 8,
            tracks: tuple[str, ...] = ("s",),
        ) -> _MockView:
            assert "s" in tracks
            return _MockView(max(8, D_tokens // 32), 32)

        def get_all_holdouts(self, M_families: int = 8, max_sequences: int = 2048) -> dict[str, _MockView]:
            return {
                "train_eval": _MockView(8, 32),
                "unseen_seq_seen_family": _MockView(8, 32),
                "unseen_family": _MockView(8, 32),
            }

    class _MockSyntheticEvalSuite:
        def __init__(self, root: Path | None = None) -> None:
            self.root = root

        def get_ddg_panel(self, split: str) -> dict[str, np.ndarray]:
            assert split in ("seen_family", "unseen_family")
            wts = rng.integers(0, VOCAB_AA, size=(4, 32), dtype=np.uint8)
            mpos = rng.integers(0, 32, size=(4, 6), dtype=np.int32)
            waa = np.take_along_axis(wts, mpos, axis=1)
            maa = ((waa.astype(np.int32) + 3) % VOCAB_AA).astype(np.uint8)
            ddg_t = rng.normal(size=(4, 6)).astype(np.float32)
            return {
                "wt_sequences": wts,
                "mut_positions": mpos,
                "wt_aa": waa,
                "mut_aa": maa,
                "ddg_true": ddg_t,
            }

        def run_layerwise_probes(self, hidden_4d: np.ndarray, split: str = "unseen_family") -> dict[str, list[float]]:
            assert split == "unseen_family"
            assert hidden_4d.ndim == 4
            n_l = hidden_4d.shape[0]
            return {
                "hop1_acc": [0.55 + 0.02 * i for i in range(n_l)],
                "hop2_acc": [0.52 + 0.02 * i for i in range(n_l)],
                "hop3_acc": [0.50 + 0.03 * i for i in range(n_l)],
                "burial_r2": [0.20 + 0.04 * i for i in range(n_l)],
                "long_range_contact_auroc": [0.60 + 0.01 * i for i in range(n_l)],
            }

    fake_mod = types.ModuleType("src.infosd.synthetic_pool")
    fake_mod.SyntheticPoolStore = _MockSyntheticPoolStore  # type: ignore[attr-defined]
    fake_mod.SyntheticEvalSuite = _MockSyntheticEvalSuite  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "src.infosd.synthetic_pool", fake_mod)

    sl = load_synthetic_pool_slice(pool_dir, d_tokens=512, m_families=8)
    assert sl.eval_suite is not None
    model = ArchitectureTransformer("looped_k2", "oa_uniform", scale_id="0.5m", max_seq_len=32)
    ev = evaluate_synthetic_pool(
        model,
        sl,
        objective="oa_uniform",
        batch_size=8,
        precision="fp32_strict",
        eval_ddg=True,
        eval_layerwise_probes=True,
    )
    assert "seen_family" in ev["synthetic_ddg_zeroshot"]
    assert "unseen_family" in ev["synthetic_ddg_zeroshot"]
    assert ev["layerwise_probes"]["multihop"]["3_hop"]["peak"] > 0.50
    assert ev["layerwise_probes"]["burial"]["peak"] > 0.20
    assert ev["layerwise_probes"]["long_range_contacts"]["peak"] > 0.60


# --------------------------------------------------------------------------- #
# 6. Kimi Attention Residuals (Full & Block AttnRes), Synergies, Diagnostics, & Queues
# --------------------------------------------------------------------------- #

ATTNRES_PRESETS: tuple[str, ...] = (
    "attnres_full",
    "attnres_block",
    "attnres_block_looped_k2_shared",
    "attnres_block_looped_k2_indep",
    "attnres_block_engram_4x",
    "attnres_block_mhc",
    "attnres_block_engram_4x_looped_k2",
    "attnres_full_engram_4x_looped_k2",
)


def test_attnres_backward_compatibility_and_non_attnres_invariance() -> None:
    """Legacy JSON payloads without `attnres` or `probe_milestone_epochs` must load cleanly."""
    assert default_attnres_blocks(6) == 4
    assert default_attnres_blocks(11) == 8
    assert default_attnres_blocks(21) == 8

    legacy_run_dict = {
        "run_id": "s1_7_mhc_synth25m_ar_35m_muon_e40",
        "pool_type": "synthetic_gt",
        "architecture": {
            "arch_id": "mhc",
            "family": "s1_7_residual_routing",
            "scale_id": "35m",
            "engram": {"enabled": False},
            "looped": {"enabled": False, "k_loop": 1, "max_loop_steps": 4},
            "routing": {
                "use_value_residual": False,
                "attn_gate_mode": "none",
                "mhc": {"enabled": True, "n_streams": 4, "sinkhorn_iters": 5, "diag_init": 3.0},
                "use_moe": False,
            },
        },
        "objective": "ar",
        "max_epochs": 40,
    }
    loaded = ArchitectureRunSpec.from_dict(legacy_run_dict)
    assert loaded.architecture.routing.attnres.mode == "none"
    assert not loaded.architecture.routing.attnres.enabled
    assert loaded.probe_milestone_epochs == ()

    for non_attnres_preset in ("dense", "engram_1x", "looped_k2", "mhc", "value_residual", "moe_2x"):
        m = ArchitectureTransformer(non_attnres_preset, "ar", scale_id="0.5m", max_seq_len=16)
        assert all("attnres_" not in k for k in m.state_dict())
        assert "attnres" not in m.architecture_diagnostics()


def test_attnres_zero_init_uniform_depth_weights_and_block_reduction_invariant() -> None:
    """Verify exact uniform 1/S_l init weights, normalized_entropy == 1.0, and Block(N=2L) == Full."""
    inp = torch.randint(0, VOCAB_AA, (3, 16), dtype=torch.long)
    valid = torch.ones((3, 16), dtype=torch.bool)
    valid[2, 12:] = False

    # 1) Zero-init uniform depth attention on both Full AttnRes and Block AttnRes
    for preset in ("attnres_full", "attnres_block"):
        torch.manual_seed(2026)
        model = ArchitectureTransformer(preset, "ar", scale_id="8m", max_seq_len=32)
        model.eval()
        model.reset_attnres_eval_stats(max_batches=4)
        with torch.no_grad():
            _ = model(inp, valid, right_padded=True)
        model.freeze_attnres_eval_stats()
        diag = model.architecture_diagnostics()["attnres"]

        if preset == "attnres_block":
            assert diag["n_blocks"] == 4
        else:
            assert diag["n_blocks"] is None

        alpha_mat = diag["mean_alpha_matrix"]
        norm_ents = diag["normalized_entropy_per_site"]
        eff_depths = diag["effective_depth_per_site"]
        assert len(alpha_mat) == diag["n_sites"] == 2 * SCALE_SPECS["8m"].n_layers + 1
        for site_i, row in enumerate(alpha_mat):
            s_l = len(row)
            expected_u = 1.0 / float(s_l)
            for val in row:
                assert abs(val - expected_u) < 2e-6
            assert abs(sum(row) - 1.0) < 1e-5
            assert abs(eff_depths[site_i] - float(s_l)) < 1e-4
            if s_l > 1:
                assert norm_ents[site_i] == pytest.approx(1.0, abs=1e-5)
            else:
                assert norm_ents[site_i] == 0.0
        assert diag["readout_alpha"] == alpha_mat[-1]

    # 2) Mathematical reduction invariant: Block AttnRes with n_blocks = 2 * n_layers == Full AttnRes!
    n_layers = SCALE_SPECS["8m"].n_layers
    spec_full = build_architecture_spec("attnres_full", scale_id="8m")
    spec_block_2l = ArchitectureSpec(
        arch_id="attnres_block",
        family="s1_7_residual_routing",
        scale_id="8m",
        routing=ResidualRoutingConfig(
            attnres=AttnResConfig(mode="block", n_blocks=2 * n_layers)
        ),
    )

    torch.manual_seed(98765)
    m_full = ArchitectureTransformer(spec_full, "oa_uniform", max_seq_len=32)
    torch.manual_seed(98765)
    m_blk_2l = ArchitectureTransformer(spec_block_2l, "oa_uniform", max_seq_len=32)

    m_full.eval()
    m_blk_2l.eval()
    with torch.no_grad():
        logits_full, taps_full = m_full.forward_with_layer_taps(inp, valid, record_taps=True)
        logits_blk, taps_blk = m_blk_2l.forward_with_layer_taps(inp, valid, record_taps=True)

    max_diff = float((logits_full - logits_blk).abs().max().item())
    assert max_diff < 1e-5
    assert [n for n, _ in taps_full] == [n for n, _ in taps_blk]
    for (_, t_f), (_, t_b) in zip(taps_full, taps_blk):
        assert torch.allclose(t_f, t_b, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("preset", ATTNRES_PRESETS)
@pytest.mark.parametrize("objective", ["ar", "mlm_15", "oa_uniform"])
def test_attnres_all_presets_forward_backward_grad_ckpt_and_ddp_touch(
    preset: str,
    objective: str,
) -> None:
    """Verify forward, taps, gradient_checkpointing=True, and DDP-safe gradients across 8x3 grid."""
    torch.manual_seed(555)
    spec = build_architecture_spec(preset, scale_id="0.5m")
    model = ArchitectureTransformer(
        spec,
        objective,
        max_seq_len=32,
        gradient_checkpointing=True,
    )
    model.train()

    tokens = torch.randint(0, VOCAB_AA, (3, 20), dtype=torch.long)
    lengths = torch.tensor([20, 16, 12], dtype=torch.long)
    prep = prepare_objective_batch(objective, tokens, lengths)

    logits, taps = model.forward_with_layer_taps(
        prep.input_ids,
        prep.attention_mask,
        right_padded=True,
        record_taps=True,
    )
    assert logits.shape == (3, 20, VOCAB_AA)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    tap_names = [n for n, _ in taps]
    assert tap_names[0] == "emb" and tap_names[-1] == "norm_f"
    if spec.looped.enabled:
        assert "loop_1" in tap_names and "loop_2" in tap_names
    else:
        assert len(tap_names) == SCALE_SPECS["0.5m"].n_layers + 2

    loss = logits[prep.loss_mask].pow(2).mean()
    loss.backward()

    attnres_nonzero_grads = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"DDP unsafe None grad on {name} ({preset}, {objective})"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"
        if "attnres_" in name and float(param.grad.abs().max().item()) > 0.0:
            attnres_nonzero_grads += 1

    assert attnres_nonzero_grads >= 2
    assert model.attnres_readout_query is not None
    assert float(model.attnres_readout_query.grad.abs().max().item()) > 0.0  # type: ignore[union-attr]
    if model.loop_controller is not None:
        assert float(model.loop_controller.loop_step_weight.grad.abs().max().item()) > 0.0  # type: ignore[union-attr]
        assert float(model.loop_controller.loop_gate_logit.grad.abs().max().item()) > 0.0  # type: ignore[union-attr]


def test_attnres_looped_step_indep_iso_p_core_and_optimizer_grouping() -> None:
    """Verify P_core invariance across k_loop for step-indep queries and AdamW wd=0 grouping."""
    specs = [
        ArchitectureSpec(
            arch_id=f"attnres_indep_k{k}",
            family="s1_7_residual_routing",
            scale_id="8m",
            looped=LoopedConfig(enabled=True, k_loop=k, max_loop_steps=4),
            routing=ResidualRoutingConfig(
                attnres=AttnResConfig(mode="block", loop_share_queries=False)
            ),
        )
        for k in (1, 2, 4)
    ]
    counts = [count_architecture_parameters(ArchitectureTransformer(s, "ar", max_seq_len=16)) for s in specs]
    assert counts[0]["n_params_core"] == counts[1]["n_params_core"] == counts[2]["n_params_core"]

    # Check both 1D (`attnres_query_*`, `attnres_readout_query`) and 2D (`attnres_loop_query_*`)
    combo_model = ArchitectureTransformer(
        "attnres_block_engram_4x_looped_k2",
        "ar",
        scale_id="0.5m",
        max_seq_len=16,
    )
    attnres_param_ids = {
        id(p) for n, p in combo_model.named_parameters() if "attnres_" in n
    }
    assert len(attnres_param_ids) > 0

    for opt_name in ("muon", "adamw"):
        opt, split = build_architecture_optimizer(
            combo_model,
            optimizer_name=opt_name,
            peak_lr=1e-3,
            weight_decay=0.01,
            device=torch.device("cpu"),
        )
        assert sum(split.values()) == sum(p.numel() for p in combo_model.parameters())
        found_ids: set[int] = set()
        for group in opt.param_groups:
            group_ids = {id(p) for p in group["params"]}
            overlap = group_ids & attnres_param_ids
            if overlap:
                assert not group.get("use_muon", False), f"attnres param placed in Muon under {opt_name}"
                assert float(group["weight_decay"]) == 0.0, f"attnres param has non-zero wd under {opt_name}"
                found_ids |= overlap
        assert found_ids == attnres_param_ids


def test_attnres_end_to_end_run_milestone_probes_and_summary(tmp_path: Path) -> None:
    """Verify end-to-end training, milestone depth-attention diagnostics, probe_milestone_epochs, and summary."""
    synth_dir = build_mini_synthetic_fixture(
        tmp_path / "mini_synth_attnres",
        n_families=16,
        seqs_per_family=4,
        seq_len=64,
    )
    out_dir = tmp_path / "out_attnres"

    spec_dense_adamw = ArchitectureRunSpec(
        run_id="s1_7_dense_synth_ar_0p5m_adamw_e3",
        pool_type="synthetic_gt",
        architecture=build_architecture_spec("dense", scale_id="0.5m"),
        objective="ar",
        max_epochs=3,
        eval_epochs=(1, 2, 3),
        d_tokens=64 * 32,
        m_families=16,
        max_seq_len=64,
        batch_size=16,
        optimizer="adamw",
        precision="fp32_strict",
        eval_layerwise_probes_at_final=True,
        eval_layerwise_probes_at_milestones=False,
        save_final_checkpoint=False,
    )
    spec_attnres_adamw = ArchitectureRunSpec(
        run_id="s1_7_attnres_block_synth_ar_0p5m_adamw_e3",
        pool_type="synthetic_gt",
        architecture=build_architecture_spec("attnres_block", scale_id="0.5m"),
        objective="ar",
        max_epochs=3,
        eval_epochs=(1, 2, 3),
        probe_milestone_epochs=(2,),
        d_tokens=64 * 32,
        m_families=16,
        max_seq_len=64,
        batch_size=16,
        optimizer="adamw",
        precision="fp32_strict",
        eval_layerwise_probes_at_final=True,
        eval_layerwise_probes_at_milestones=False,
        save_final_checkpoint=False,
    )

    res_dense = execute_architecture_run(
        spec_dense_adamw,
        out_dir,
        synthetic_pool_dir=synth_dir,
        device="cpu",
    )
    res_attnres = execute_architecture_run(
        spec_attnres_adamw,
        out_dir,
        synthetic_pool_dir=synth_dir,
        device="cpu",
    )
    assert res_dense["status"] == "complete"
    assert res_attnres["status"] == "complete"

    ms_by_ep = {int(m["epoch"]): m for m in res_attnres["milestones"]}
    assert set(ms_by_ep.keys()) == {1, 2, 3}
    # Probe milestone selective scheduling: epoch 1 skipped, epoch 2 ran, epoch 3 (final) ran!
    assert "layerwise_probes" not in ms_by_ep[1]
    assert "layerwise_probes" in ms_by_ep[2]
    assert "layerwise_probes" in ms_by_ep[3]

    for ep, ms in ms_by_ep.items():
        ar_diag = ms["arch_diagnostics"]["attnres"]
        assert ar_diag["mode"] == "block"
        assert ar_diag["n_blocks"] == 4
        assert len(ar_diag["mean_alpha_matrix"]) == ar_diag["n_sites"]
        assert len(ar_diag["entropy_bits_per_site"]) == ar_diag["n_sites"]
        assert math.isfinite(float(ar_diag["deep_lookback_early_mid_mass"]))
        assert ar_diag["readout_alpha"] == ar_diag["mean_alpha_matrix"][-1], f"ep={ep}"

    summary = summarize_architecture_receipts([res_dense, res_attnres])
    assert summary["n_completed_runs"] == 2
    by_id = {r["run_id"]: r for r in summary["runs"]}
    row_ar = by_id[spec_attnres_adamw.run_id]
    assert row_ar["optimizer"] == "adamw"
    assert row_ar["attnres_mode"] == "block"
    assert row_ar["attnres_mean_entropy_bits"] is not None
    assert row_ar["attnres_deep_lookback_mass"] is not None
    assert row_ar["attnres_readout_entropy_bits"] is not None
    assert "vs_dense_c_eff_core" in row_ar
    assert "vs_dense_delta_h_univ_cal" in row_ar


def test_attnres_expansion_and_natural_attnres_queue_builders_exact_counts_and_uniqueness() -> None:
    """Verify exact 112 + 154 S1 runs and 42 S2 natural runs with zero duplicates or infra leaks."""
    base_queues = build_canonical_architecture_queues()
    base_runs = [sp for q in base_queues.values() for sp in q]
    assert len(base_runs) == 112

    exp_runs = build_attnres_expansion_queue()
    assert len(exp_runs) == 154

    base_ids = {sp.run_id for sp in base_runs}
    exp_ids = [sp.run_id for sp in exp_runs]
    assert len(set(exp_ids)) == 154
    assert base_ids.isdisjoint(set(exp_ids))

    for sp in exp_runs:
        assert sp.canonical_campaign_subdir == "s1_7_residual_routing"
        assert sp.batch_size * sp.grad_accum_steps == 128
        d = sp.to_dict()
        assert_no_forbidden_infra_strings(d, label=sp.run_id)
        reloaded = ArchitectureRunSpec.from_dict(json.loads(json.dumps(d)))
        assert reloaded.run_id == sp.run_id
        assert reloaded.probe_milestone_epochs == sp.probe_milestone_epochs
        if sp.pool_type == "synthetic_gt" and sp.objective == "ar":
            if sp.architecture.scale_id == "35m":
                assert sp.probe_milestone_epochs == (5, 10, 20, 40)
            elif sp.architecture.scale_id == "150m":
                assert sp.probe_milestone_epochs == (5, 10, 20)

    class _DummyNaturalBundle:
        arm_ids = ("cath_s40_25m",)

    natural_base = build_canonical_natural_arch_queue(_DummyNaturalBundle())  # type: ignore[arg-type]
    natural_attnres = build_natural_attnres_queue(_DummyNaturalBundle())  # type: ignore[arg-type]
    assert len(natural_attnres) == 42
    s2_ar_ids = [sp.run_id for sp in natural_attnres]
    assert len(set(s2_ar_ids)) == 42
    assert {sp.run_id for sp in natural_base}.isdisjoint(set(s2_ar_ids))

    for sp in natural_attnres:
        assert sp.batch_size * sp.grad_accum_steps == 128
        assert_no_forbidden_infra_strings(sp.to_dict(), label=sp.run_id)
        if sp.objective == "ar":
            expected_ms = (5, 10, 20, 40) if sp.architecture.scale_id == "35m" else (5, 10, 20)
            assert sp.probe_milestone_epochs == expected_ms
        else:
            assert sp.probe_milestone_epochs == ()


def test_architecture_and_multimodal_pre_publish_lease_fencing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Stolen lease MUST prevent publishing <run_id>.json / _final.pt; valid lease owner publishes."""
    import time

    from src.infosd.architectures.training import SharedLeaseManager
    from src.infosd.multimodal_design.evaluation import build_mini_synthetic_gt_bundle_in_memory
    from src.infosd.multimodal_design.spec import MultimodalSupplyRunSpec
    from src.infosd.multimodal_design.training import execute_multimodal_supply_run

    # 1) Architecture trainer pre-publish fencing gate
    arch_out = tmp_path / "arch_fenced"
    arch_leases = SharedLeaseManager(arch_out / "leases", stale_after_sec=0.05)
    arch_spec = ArchitectureRunSpec(
        run_id="fenced_arch_run",
        pool_type="pure_random",
        architecture=build_architecture_spec("dense", scale_id="0.5m"),
        objective="ar",
        max_epochs=1,
        eval_epochs=(1,),
        n_sequences_override=16,
        max_seq_len=32,
        batch_size=8,
        optimizer="adamw",
        precision="fp32_strict",
        save_final_checkpoint=True,
    )
    stale_arch_lease = arch_leases.try_claim(arch_spec.run_id)
    assert stale_arch_lease is not None
    time.sleep(0.08)
    valid_arch_lease = arch_leases.try_claim(arch_spec.run_id)
    assert valid_arch_lease is not None
    assert arch_leases.verify_ownership(stale_arch_lease) is False

    res_aborted = execute_architecture_run(
        arch_spec,
        arch_out,
        device="cpu",
        lease_manager=arch_leases,
        active_lease=stale_arch_lease,
    )
    assert res_aborted["status"] == "aborted_lost_lease"
    assert not is_arch_run_completed(arch_out / "runs", arch_spec.run_id)
    assert not (arch_out / "runs" / f"{arch_spec.run_id}.json").exists()
    assert not (arch_out / "checkpoints" / f"{arch_spec.run_id}_final.pt").exists()
    assert "Fencing gate aborted publish" in caplog.text

    res_ok = execute_architecture_run(
        arch_spec,
        arch_out,
        device="cpu",
        lease_manager=arch_leases,
        active_lease=valid_arch_lease,
    )
    assert res_ok["status"] == "complete"
    assert is_arch_run_completed(arch_out / "runs", arch_spec.run_id)
    assert (arch_out / "checkpoints" / f"{arch_spec.run_id}_final.pt").is_file()

    # 2) Multimodal S1 trainer pre-publish fencing gate
    mm_out = tmp_path / "mm_fenced"
    mm_leases = SharedLeaseManager(mm_out / "leases", stale_after_sec=0.05)
    mm_bundle = build_mini_synthetic_gt_bundle_in_memory(n_train=16, n_eval=8, seq_len=32, m_families=4)
    mm_spec = MultimodalSupplyRunSpec(
        run_id="fenced_s1_mm_run",
        suite="s1_1_paradigms",
        pool_kind="synthetic_gt_100m",
        objective="ar",
        scale_id="0.5m",
        max_epochs=1,
        eval_epochs=(1,),
        batch_size=8,
        precision="fp32_strict",
        eval_cross_mask_ood=False,
        eval_downstream=False,
        eval_layerwise_probes=False,
        save_final_checkpoint=True,
    )
    stale_mm_lease = mm_leases.try_claim(mm_spec.run_id)
    assert stale_mm_lease is not None
    time.sleep(0.08)
    valid_mm_lease = mm_leases.try_claim(mm_spec.run_id)
    assert valid_mm_lease is not None

    mm_aborted = execute_multimodal_supply_run(
        mm_spec,
        mm_bundle,
        mm_out,
        device="cpu",
        eval_draws=2,
        lease_manager=mm_leases,
        active_lease=stale_mm_lease,
        install_signal_handlers=False,
    )
    assert mm_aborted["status"] == "aborted_lost_lease"
    assert not (mm_out / "runs" / f"{mm_spec.run_id}.json").exists()
    assert not (mm_out / "checkpoints" / f"{mm_spec.run_id}_final.pt").exists()

    mm_ok = execute_multimodal_supply_run(
        mm_spec,
        mm_bundle,
        mm_out,
        device="cpu",
        eval_draws=2,
        lease_manager=mm_leases,
        active_lease=valid_mm_lease,
        install_signal_handlers=False,
    )
    assert mm_ok["status"] == "complete"
    assert (mm_out / "runs" / f"{mm_spec.run_id}.json").is_file()
    assert (mm_out / "checkpoints" / f"{mm_spec.run_id}_final.pt").is_file()


def test_unbiased_three_hop_zero_marginal_leakage_oracle_and_checkpoint_eval(tmp_path: Path) -> None:
    """Verify zero single-site marginal leakage at `emb`, oracle multi-hop sensitivity, and ckpt evaluator."""
    from scripts.supply_calibration.eval_unbiased_multihop_on_checkpoints import (
        discover_checkpoint_paths,
        evaluate_checkpoints,
    )
    from src.infosd.architectures.evaluation import (
        _fit_oof_residualized_binary_probe,
        evaluate_synthetic_layerwise_probes,
    )

    synth_dir = build_mini_synthetic_fixture(
        tmp_path / "synth_unbiased",
        n_families=16,
        seqs_per_family=4,
        seq_len=64,
        seed=20261129,
    )
    pool_slice = load_synthetic_pool_slice(synth_dir, d_tokens=64 * 32, m_families=16)

    for obj in ("ar", "oa_uniform"):
        torch.manual_seed(101)
        model = ArchitectureTransformer("attnres_block", obj, scale_id="0.5m", max_seq_len=64)
        probes = evaluate_synthetic_layerwise_probes(
            model,
            pool_slice,
            objective=obj,
            batch_size=16,
            precision="fp32_strict",
            max_probe_seqs=32,
        )
        mh = probes["multihop"]
        assert "3_hop" in mh
        assert "3_hop_unbiased" in mh
        assert "3_hop_unbiased_xor" in mh
        unb = mh["3_hop_unbiased"]
        assert set(unb.keys()) >= {
            "by_layer",
            "emb",
            "peak",
            "final",
            "peak_layer",
            "gain_over_emb",
            "erasure_drop",
        }
        assert len(unb["by_layer"]) == len(probes["layer_names"])
        # Even though s_{i_3} in mini_synthetic_fixture deterministically encodes u_3 (<10 vs >=10),
        # `3_hop_unbiased` masks/withholds s_{i_3} and projects out single-site categories -> ~0.50 at `emb`!
        assert 0.40 <= float(unb["emb"]) <= 0.60
        assert "masked_multihop" in probes
        assert "3_hop" in probes["masked_multihop"]
        assert probes["masked_multihop"]["3_hop"]["random_baseline"] == 0.25

    # Verify `_fit_oof_residualized_binary_probe` rejects pure single-site & additive features (~0.50)
    # while recovering genuine nonlinear 3-hop parity (`> 0.98`)!
    rng = np.random.default_rng(17)
    n_samp = 512
    tok_0 = rng.integers(0, 20, size=n_samp)
    tok_1 = rng.integers(0, 20, size=n_samp)
    tok_2 = rng.integers(0, 20, size=n_samp)
    tok_loc = rng.integers(0, 20, size=n_samp)
    y_parity = ((tok_0 % 2) ^ (tok_1 % 2) ^ (tok_2 % 2)).astype(np.int64)
    folds = np.arange(n_samp, dtype=np.int64) % 4

    # (a) Pure function of local token (even if nonlinearly embedded) -> exact 0 residual -> ~0.50
    emb_table = rng.standard_normal((20, 32))
    acc_emb = _fit_oof_residualized_binary_probe(emb_table[tok_loc], y_parity, tok_loc, folds, n_folds=4)
    assert 0.45 <= acc_emb <= 0.55

    # (b) Purely additive bag-of-hops [oh(tok_0), oh(tok_1), oh(tok_2)] -> ~0.50 on 3-way XOR
    x_add = np.hstack([np.eye(20)[tok_0], np.eye(20)[tok_1], np.eye(20)[tok_2]])
    acc_add = _fit_oof_residualized_binary_probe(x_add, y_parity, tok_loc, folds, n_folds=4)
    assert 0.42 <= acc_add <= 0.58

    # (c) Contextualized multi-hop circuit representation -> > 0.98
    w_proj = rng.standard_normal((2, 32))
    x_oracle = emb_table[tok_loc] + np.eye(2)[y_parity] @ w_proj + 0.15 * rng.standard_normal((n_samp, 32))
    acc_oracle = _fit_oof_residualized_binary_probe(x_oracle, y_parity, tok_loc, folds, n_folds=4)
    assert acc_oracle > 0.98

    # Verify standalone `eval_unbiased_multihop_on_checkpoints.py` on a saved synthetic `.pt` checkpoint
    ckpt_run_root = tmp_path / "canonical" / "s1_7_residual_routing"
    spec_ckpt = ArchitectureRunSpec(
        run_id="s1_7_attnres_block_synth_ckpt_smoke",
        pool_type="synthetic_gt",
        architecture=build_architecture_spec("attnres_block", scale_id="0.5m"),
        objective="ar",
        max_epochs=1,
        eval_epochs=(1,),
        d_tokens=64 * 32,
        m_families=16,
        max_seq_len=64,
        batch_size=16,
        optimizer="adamw",
        precision="fp32_strict",
        eval_layerwise_probes_at_final=True,
        save_final_checkpoint=True,
    )
    res_ckpt = execute_architecture_run(
        spec_ckpt,
        ckpt_run_root,
        synthetic_pool_dir=synth_dir,
        device="cpu",
    )
    assert res_ckpt["status"] == "complete"
    discovered = discover_checkpoint_paths(tmp_path / "canonical")
    assert len(discovered) == 1
    eval_report = evaluate_checkpoints(
        discovered,
        synthetic_pool_dir=synth_dir,
        device="cpu",
        batch_size=16,
        max_probe_seqs=32,
    )
    assert eval_report["n_synthetic_evaluated"] == 1
    entry = eval_report["evaluations"][0]
    assert entry["run_id"] == spec_ckpt.run_id
    assert 0.40 <= float(entry["hop3_unbiased"]["emb"]) <= 0.60
    assert entry["masked_hop3"] is not None



