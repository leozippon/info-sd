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

from scripts.capability.s1_supply.run_s1_architecture_suite import (
    build_canonical_s1_architecture_queues,
)
from scripts.capability.s1_supply.summarize_s1_architecture_suite import (
    summarize_architecture_receipts,
)
from src.capability.architectures import (
    BOS_TOKEN_ID,
    ENGRAM_MASK_TOKEN_ID,
    FIXED_SPECIAL_TOKEN_ID,
    MASK_TOKEN_ID,
    SCALE_SPECS,
    VOCAB_AA,
    ArchitectureRunSpec,
    ArchitectureTransformer,
    EngramConfig,
    MultiHeadPrimeEngramLookup,
    build_architecture_optimizer,
    build_architecture_spec,
    build_mini_synthetic_fixture,
    count_architecture_parameters,
    evaluate_synthetic_pool,
    execute_architecture_run,
    is_arch_run_completed,
    load_synthetic_pool_slice,
    normalize_tokens_for_engram,
    sinkhorn_knopp_birkhoff,
    validate_engram_orders,
)
from src.capability.architectures.engram import _is_prime
from src.capability.supply_demand.objectives import prepare_objective_batch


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

    queues = build_canonical_s1_architecture_queues()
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
    """Verify exact compatibility with src.capability.synthetic_pool reader & probe contract (#418)."""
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

    fake_mod = types.ModuleType("src.capability.synthetic_pool")
    fake_mod.SyntheticPoolStore = _MockSyntheticPoolStore  # type: ignore[attr-defined]
    fake_mod.SyntheticEvalSuite = _MockSyntheticEvalSuite  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "src.capability.synthetic_pool", fake_mod)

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


