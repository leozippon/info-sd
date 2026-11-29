"""Comprehensive unit & integration tests for S1.1-1.4 & S2.2 multimodal design suite."""
from __future__ import annotations

import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest
import torch

from src.capability.multimodal_design import (
    DECOUPLED_ARCH_ARMS,
    ISO_PTOTAL_TARGETS,
    VOCAB_FUSION_ARMS,
    BypassEngramLookup,
    DecoupledMultimodalTransformer,
    MultimodalStarTransformer,
    S1MultimodalRunSpec,
    S2PanmodalRunSpec,
    SE3InvariantContinuousEncoder,
    VocabFusionTransformer,
    build_mini_synthetic_gt_bundle_in_memory,
    build_pure_random_multitrack_bundle,
    configure_panmodal_star_flags,
    configure_synthetic_star_flags,
    execute_s1_multimodal_run,
    execute_s2_panmodal_run,
)
from src.capability.supply_demand.vocab_natural import train_protein_bpe_tokenizer


def _random_so3_matrix(seed: int = 42) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.diag(np.sign(np.diag(r)))
    q = q @ d
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return torch.from_numpy(q.astype(np.float32))


def test_iso_ptotal_all_10_arms_strictly_within_1pct() -> None:
    """Verify all iso-P_total arms in 1.3 match 8M and 35M total params within <1%."""
    dummy_seqs = ["ACDEFGHIKLMNPQRSTVWY" * 8 for _ in range(32)]
    bpe_tok = train_protein_bpe_tokenizer(dummy_seqs, target_vocab_size=64, mode="bpe4096", seed=7)

    for scale_id in ("8m", "35m"):
        target_tot = ISO_PTOTAL_TARGETS[scale_id]
        for arm in VOCAB_FUSION_ARMS:
            model = VocabFusionTransformer(
                arm=arm,
                target_scale_id=scale_id,
                objective="oa_uniform",
                max_seq_len=128,
                bpe_tokenizer=bpe_tok if arm == "bpe4096" else None,
                rel_tol=0.01,
            )
            pb = model.parameter_breakdown()
            if arm == "recommended_iso_pcore":
                # iso-P_core matches baseline non-embedding core exactly + 1x Engram table
                assert pb["n_params_engram"] > 0
                assert abs(pb["n_params_engram"] - pb["n_params_core"]) / pb["n_params_core"] < 0.08
            else:
                rel_err = abs(pb["n_params_total"] - target_tot) / float(target_tot)
                assert rel_err < 0.01, f"{scale_id} {arm} exceeded 1% iso-P_total tolerance: {rel_err:.5f}"


def test_bypass_engram_strict_anti_leakage_and_k7_guard() -> None:
    """Verify k>=7 is rejected and mutating target token at t produces bit-identical Engram output at t."""
    with pytest.raises(ValueError, match="forbidden"):
        BypassEngramLookup(d_model=64, orders=(3, 7), n_heads_per_order=2, d_mem=32)

    with pytest.raises(ValueError, match="forbidden"):
        S1MultimodalRunSpec(
            run_id="bad_engram_spec",
            suite="s1_3_vocab_fusion",
            pool_kind="pure_random_single",
            objective="ar",
            scale_id="8m",
            max_epochs=2,
            engram_orders=(3, 4, 8),
        )

    # Bidirectional MLM/MDM anti-leakage check: changing input_ids[:, t] must NOT change output[:, t]
    eng_bi = BypassEngramLookup(
        d_model=64,
        orders=(3, 4, 5),
        n_heads_per_order=4,
        d_mem=64,
        target_table_params=8192,
        is_causal=False,
    )
    # Give gate non-zero weights so delta is actively added
    torch.nn.init.normal_(eng_bi.gate_proj.weight, std=0.5)
    ids_a = torch.randint(0, 20, (2, 32))
    ids_b = ids_a.clone()
    pos_t = 13
    ids_b[:, pos_t] = (ids_a[:, pos_t] + 7) % 20
    h0 = torch.randn(2, 32, 64)
    valid = torch.ones((2, 32), dtype=torch.bool)

    out_a = eng_bi(ids_a, h0, valid)
    out_b = eng_bi(ids_b, h0, valid)
    assert torch.equal(out_a[:, pos_t, :], out_b[:, pos_t, :]), "Bidirectional Engram leaked token at t!"


def test_se3_invariant_continuous_encoder_rot_trans_invariance_and_zero_gate() -> None:
    """Verify SE(3) rotation/translation invariance on both single-trace and 4-atom [N,CA,C,O] backbones."""
    R = _random_so3_matrix(seed=123)
    t_vec = torch.tensor([17.3, -9.4, 42.1], dtype=torch.float32)

    # 1. Synthetic single-trace X_cont
    enc_s = SE3InvariantContinuousEncoder(d_model=64, n_heads=4, extra_scalar_dim=3, has_4atom_backbone=False)
    torch.nn.init.normal_(enc_s.pair_rbf_proj.weight, std=0.1)
    xyz = torch.randn(2, 24, 3) * 5.0
    scalars = torch.randn(2, 24, 3)
    mask = torch.ones((2, 24), dtype=torch.bool)
    pres = torch.ones((2,), dtype=torch.bool)

    xyz_rt = torch.matmul(xyz, R.T) + t_vec
    h1, b1, f1 = enc_s(xyz, mask, pres, extra_scalars=scalars)
    h2, b2, f2 = enc_s(xyz_rt, mask, pres, extra_scalars=scalars)
    assert torch.allclose(h1, h2, atol=1e-4)
    assert torch.allclose(b1, b2, atol=1e-4)
    assert torch.allclose(f1, f2, atol=1e-4)

    # Zero-gate when geom_present == False
    h_zero, b_zero, _ = enc_s(xyz, mask, torch.zeros_like(pres), extra_scalars=scalars)
    assert float(h_zero.abs().max().item()) == 0.0
    assert float(b_zero.abs().max().item()) == 0.0

    # 2. Real-protein 4-atom [N, CA, C, O] backbone
    enc_4 = SE3InvariantContinuousEncoder(d_model=64, n_heads=4, extra_scalar_dim=2, has_4atom_backbone=True)
    torch.nn.init.normal_(enc_4.pair_rbf_proj.weight, std=0.1)
    ncaco = torch.randn(2, 20, 4, 3) * 4.0
    ncaco_rt = torch.matmul(ncaco, R.T) + t_vec
    sc2 = torch.randn(2, 20, 2)
    m2 = torch.ones((2, 20), dtype=torch.bool)
    ha, ba, fa = enc_4(ncaco[:, :, 1, :], m2, pres, extra_scalars=sc2, coords_ncaco=ncaco)
    hb, bb, fb = enc_4(ncaco_rt[:, :, 1, :], m2, pres, extra_scalars=sc2, coords_ncaco=ncaco_rt)
    assert torch.allclose(ha, hb, atol=1e-4)
    assert torch.allclose(ba, bb, atol=1e-4)
    assert torch.allclose(fa, fb, atol=1e-4)


def test_decoupled_and_star_models_forward_and_zero_leakage() -> None:
    """Verify DecoupledMultimodalTransformer & MultimodalStarTransformer zero-gate absent inputs."""
    tok = torch.randint(0, 20, (2, 24))
    val = torch.ones((2, 24), dtype=torch.bool)
    z1_a = torch.randint(0, 20, (2, 24))
    z1_b = (z1_a + 5) % 20
    xc_a = torch.randn(2, 24, 6)
    xc_b = torch.randn(2, 24, 6) * 3.0
    absent = torch.zeros((2,), dtype=torch.bool)

    for arm in DECOUPLED_ARCH_ARMS:
        m_dec = DecoupledMultimodalTransformer("0.5m", arm=arm, objective="mlm_15", max_seq_len=32)
        o1 = m_dec(tok, val, z1_tokens=z1_a, x_cont=xc_a, cond_present=absent)
        o2 = m_dec(tok, val, z1_tokens=z1_b, x_cont=xc_b, cond_present=absent)
        assert torch.equal(o1.aa_logits, o2.aa_logits), f"{arm} leaked dropped conditioning!"

    flags = configure_synthetic_star_flags("z1_z2", "s_z1_z2")
    m_star = MultimodalStarTransformer("0.5m", objective="oa_uniform", max_seq_len=32, **flags)
    s1 = m_star(tok, val, z1_in=z1_a, z1_present=absent, z2_in=z1_a, z2_present=absent, chain_s_tokens=tok, chain_z1_tokens=z1_a)
    s2 = m_star(tok, val, z1_in=z1_b, z1_present=absent, z2_in=z1_b, z2_present=absent, chain_s_tokens=tok, chain_z1_tokens=z1_a)
    assert torch.equal(s1.aa_logits, s2.aa_logits)
    assert s1.z1_logits is not None and s1.z2_logits is not None


def test_end_to_end_s1_and_s2_smoke_execution(tmp_path: Path) -> None:
    """Verify end-to-end training, evaluation, cross-mask OOD, probes, & SHA-256 receipts."""
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    mini_bundle = build_mini_synthetic_gt_bundle_in_memory(n_train=48, n_eval=24, seq_len=32, m_families=8)

    # 1. S1.1 MDM-Cosine with cross-mask OOD, ddG downstream, and layerwise probes
    spec_11 = S1MultimodalRunSpec(
        run_id="smoke_s1_1_mdm_cosine",
        suite="s1_1_paradigms",
        pool_kind="synthetic_gt_100m",
        objective="mdm_cosine",
        scale_id="0.5m",
        max_epochs=2,
        eval_epochs=(1, 2),
        batch_size=16,
    )
    r11 = execute_s1_multimodal_run(spec_11, mini_bundle, tmp_path / "s1_out", device=dev, eval_draws=2, install_signal_handlers=False)
    assert r11["status"] == "complete"
    assert "cross_mask_ood" in r11["final_eval"]
    assert r11["final_eval"]["cross_mask_ood"]["applicable"] is True
    assert "layerwise_probes" in r11["final_eval"]
    assert r11["final_eval"]["layerwise_probes"]["applicable"] is True
    assert r11["write_dynamics"]["E_gen"] is not None

    # 2. S1.4 Read-Write Decoupled smoke run
    spec_dec = S1MultimodalRunSpec(
        run_id="smoke_s1_4_decoupled",
        suite="s1_4_decoupled",
        pool_kind="synthetic_gt_100m",
        objective="oa_uniform",
        scale_id="0.5m",
        max_epochs=2,
        eval_epochs=(2,),
        cond_drop_prob=0.30,
        decoupled_arm="read_write_decoupled",
        batch_size=16,
    )
    r_dec = execute_s1_multimodal_run(spec_dec, mini_bundle, tmp_path / "s1_out", device=dev, eval_draws=2, install_signal_handlers=False)
    assert r_dec["status"] == "complete"
    assert "flow_recon_rmse" in r_dec["final_eval"]["decoupled_write"]

    # 3. S1.3 Recommended (V=20 + vertical Z_1 head + bypass Engram + Muon/AdamW split)
    rand_b = build_pure_random_multitrack_bundle(
        pool_kind="pure_random_dual_coupled", nominal_params=50_000, capacity_multiplier=0.5, seq_len=32, n_eval_seqs=16
    )
    spec_rec = S1MultimodalRunSpec(
        run_id="smoke_s1_3_recommended",
        suite="s1_3_vocab_fusion",
        pool_kind="pure_random_dual_coupled",
        objective="ar",
        scale_id="8m",
        max_epochs=1,
        eval_epochs=(1,),
        optimizer="muon",
        vocab_fusion_arm="recommended_iso_ptotal",
        batch_size=16,
        eval_cross_mask_ood=False,
        eval_downstream=False,
        eval_layerwise_probes=False,
    )
    r_rec = execute_s1_multimodal_run(spec_rec, rand_b, tmp_path / "s1_out", device=dev, eval_draws=2, install_signal_handlers=False)
    assert r_rec["status"] == "complete"
    assert r_rec["parameter_breakdown"]["total_param_rel_error"] < 0.01

    # 4. S2.2 Real-Protein Panmodal Star + Flow smoke run
    ncaco = np.random.default_rng(9).normal(size=(32, 32, 4, 3)).astype(np.float16)
    cmask = np.ones((32, 32), dtype=np.bool_)
    msa_f = np.full((32, 32, 22), 1.0 / 20.0, dtype=np.float16)
    msa_p = np.ones((32,), dtype=np.bool_)
    env_t = np.zeros((32, 4), dtype=np.uint8)
    env_p = np.ones((32,), dtype=np.bool_)
    for sp_obj in (mini_bundle.train, mini_bundle.eval_train, mini_bundle.eval_unseen_homolog, mini_bundle.eval_unseen_fold):
        n_s = sp_obj.n_sequences
        sp_obj.coords_ncaco = np.repeat(ncaco[:1], n_s, axis=0)
        sp_obj.coord_mask = np.repeat(cmask[:1], n_s, axis=0)
        sp_obj.msa_feats = np.repeat(msa_f[:1], n_s, axis=0)
        sp_obj.msa_present = np.repeat(msa_p[:1], n_s, axis=0)
        sp_obj.env_tags = np.repeat(env_t[:1], n_s, axis=0)
        sp_obj.env_present = np.repeat(env_p[:1], n_s, axis=0)

    spec_p2 = S2PanmodalRunSpec(
        run_id="smoke_s2_2_panmodal",
        experiment_group="panmodal_decoupled",
        objective="oa_uniform",
        scale_id="0.5m",
        max_epochs=1,
        eval_epochs=(1,),
        panmodal_input="3d_cont_msa_env",
        panmodal_output="s_3d_decoupled_flow",
        batch_size=16,
    )
    flags_p = configure_panmodal_star_flags(spec_p2.panmodal_input, spec_p2.panmodal_output)
    assert flags_p["use_x_cont_in"] and flags_p["use_msa_in"] and flags_p["use_env_in"] and flags_p["use_flow_out"]
    rp2 = execute_s2_panmodal_run(spec_p2, mini_bundle, tmp_path / "s2_out", device=dev, eval_draws=2, install_signal_handlers=False)
    assert rp2["status"] == "complete"
    assert "b_ext_unseen_fold" in rp2["final_eval"]
    assert math.isfinite(float(rp2["final_eval"]["output_chain_rule"]["flow_geometry_recon_rmse"]))


def test_non20_vocab_arms_lease_heartbeat_and_suite_probes(tmp_path: Path) -> None:
    """Verify non-20-AA 1.3 arms (v10, v400, dual_cartesian_400), lease heartbeat, and list probe adapter."""
    from src.capability.supply_demand.training import SharedLeaseManager

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    mini_bundle = build_mini_synthetic_gt_bundle_in_memory(n_train=32, n_eval=16, seq_len=32, m_families=4)

    class _DummySuite:
        def run_layerwise_probes(self, hs_4d: np.ndarray, split: str = "unseen_family") -> list[dict]:
            return [
                {
                    "layer": i,
                    "burial_r2": 0.2 + 0.05 * i,
                    "long_range_contact_auroc": 0.65,
                    "hop3_acc": 0.40,
                }
                for i in range(int(hs_4d.shape[0]))
            ]

    mini_bundle.eval_suite = _DummySuite()
    lm = SharedLeaseManager(tmp_path / "leases", worker_label="test_worker")

    for arm, obj, probes in [
        ("v10_reduced", "ar", True),
        ("v400_dipeptide", "oa_uniform", False),
        ("dual_cartesian_400", "mlm_15", False),
    ]:
        run_id = f"reg_{arm}_{obj}"
        lease = lm.try_claim(run_id)
        assert lease is not None
        lm.heartbeat(lease)
        spec_v = S1MultimodalRunSpec(
            run_id=run_id,
            suite="s1_3_vocab_fusion",
            pool_kind="synthetic_gt_100m",
            objective=obj,
            scale_id="8m",
            max_epochs=1,
            eval_epochs=(1,),
            vocab_fusion_arm=arm,
            batch_size=16,
            eval_cross_mask_ood=False,
            eval_downstream=False,
            eval_layerwise_probes=probes,
        )
        rv = execute_s1_multimodal_run(
            spec_v,
            mini_bundle,
            tmp_path / "s1_reg",
            device=dev,
            eval_draws=2,
            lease_manager=lm,
            active_lease=lease,
            install_signal_handlers=False,
        )
        lm.release(lease)
        assert rv["status"] == "complete"
        if probes:
            assert rv["final_eval"]["layerwise_probes"]["applicable"] is True
            assert rv["final_eval"]["layerwise_probes"]["best_hop3_acc"] == pytest.approx(0.40)


def test_real_synthetic_pool_probe_alignment_subsampled() -> None:
    """Verify 128-seq subsampled probes on 2048-seq synthetic_gt_100m align 1-to-1 (oracle burial R^2 > 0.99)."""
    from src.capability.multimodal_design.evaluation import (
        _slice_view_to_split,
        evaluate_layerwise_ridge_probes,
    )
    from src.capability.synthetic_pool import SyntheticEvalSuite, SyntheticPoolStore

    pool_dir = Path("/Data/lzp/plm-capability-boundaries/output/canonical/s1_0_frozen_pools/synthetic_gt_100m")
    if not (pool_dir / "manifest.json").exists():
        pytest.skip("Frozen synthetic_gt_100m pool not present locally")

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    store = SyntheticPoolStore(pool_dir)
    suite = SyntheticEvalSuite(pool_dir)
    unf_split = _slice_view_to_split(store.get_holdout("unseen_family", max_sequences=2048, tracks=("s",)))
    assert unf_split.n_sequences == 2048

    # Oracle hidden extractor encoding exact true burial at the exact strided indices!
    idx_128 = np.linspace(0, 2047, 128, dtype=np.int64)
    true_burial_128 = suite.get_probe_targets(
        "unseen_family", max_sequences=2048, sequence_indices=idx_128
    )["burial"]
    cursor = {"i": 0}

    def _oracle_hs(inp: torch.Tensor, _val: torch.Tensor) -> list[torch.Tensor]:
        b = int(inp.shape[0])
        L = int(inp.shape[1])
        sl = true_burial_128[cursor["i"] : cursor["i"] + b]
        cursor["i"] += b
        h = np.zeros((b, L, 8), dtype=np.float32)
        h[:, :256, 0] = sl * 10.0
        t = torch.from_numpy(h).to(inp.device)
        return [t]

    res_mm = evaluate_layerwise_ridge_probes(
        _oracle_hs,
        unf_split,
        objective="oa_uniform",
        eval_suite=suite,
        max_probe_seqs=128,
        batch_size=32,
        device=dev,
    )
    assert res_mm["applicable"] is True
    assert res_mm["best_burial_r2"] > 0.99, f"Misaligned probe indices! Got R^2={res_mm['best_burial_r2']}"
