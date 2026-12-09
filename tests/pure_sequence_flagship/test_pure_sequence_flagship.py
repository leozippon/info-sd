"""Unit tests for Section 3.4 Pure Single-Sequence Next-Gen PLM (`s3_4_nextgen`)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.architectures.evaluation import build_mini_synthetic_fixture
from src.infosd.pure_sequence_flagship import (
    AuxGeomConfig,
    CalibratedCandidateSupply,
    NEXTGEN_SCALE_SPECS,
    NextGenRunSpec,
    NextGenTrainingWrapper,
    PureSeqNextGenModel,
    TrainingOnlyAuxGeomHead,
    build_iso_flops_dense_scale_spec,
    build_nextgen_architecture_spec,
    build_scale_spec_for_p_core,
    compute_active_compute_equivalent_params,
    compute_output_gradient_rank,
    count_architecture_parameters,
    execute_nextgen_run,
    fit_superfamily_demand_and_extrapolate,
    is_nextgen_run_completed,
    solve_eq4b_optimal_sizing,
)


def test_scale_presets_and_exact_p_core_builder() -> None:
    for sid in ("0.5m", "2m", "8m", "35m", "150m", "300m", "350m", "650m", "800m", "1b", "1.3b"):
        assert sid in NEXTGEN_SCALE_SPECS
        sc = NEXTGEN_SCALE_SPECS[sid]
        assert sc.head_dim % 2 == 0
        assert sc.exact_non_embedding_params > 0

    for target_p in (42_000_000, 185_000_000, 352_000_000, 822_000_000, 1_032_000_000, 1_284_000_000):
        spec = build_scale_spec_for_p_core(target_p)
        rel_err = abs(spec.exact_non_embedding_params - target_p) / float(target_p)
        assert rel_err < 0.015, f"target={target_p}, got={spec.exact_non_embedding_params} (rel_err={rel_err:.4f})"
        assert spec.head_dim in (64, 32)
        assert spec.n_layers >= 4


def test_engram_forbids_7mer_and_separates_p_core_from_p_engram() -> None:
    with pytest.raises(ValueError, match="strictly forbidden"):
        build_nextgen_architecture_spec("pure_seq_nextgen", "8m", orders=(3, 5, 7))

    cand_2x = build_nextgen_architecture_spec(
        "pure_seq_nextgen_engram_2x",
        "8m",
        engram_dropout=0.1,
        engram_context_mask_prob=0.25,
    )
    model = PureSeqNextGenModel(cand_2x, objective="mlm_15", max_seq_len=64)
    counts = count_architecture_parameters(model)
    p_dense_ref = NEXTGEN_SCALE_SPECS["8m"].exact_non_embedding_params
    assert counts["n_params_sparse_engram"] > int(1.9 * p_dense_ref)
    assert counts["n_params_core"] < int(1.05 * p_dense_ref)

    # Iso-FLOPs Dense builder accounts for k=2 looped middle core cleanly
    p_act = compute_active_compute_equivalent_params(cand_2x)
    assert p_act > p_dense_ref
    iso_sc = build_iso_flops_dense_scale_spec(cand_2x)
    assert abs(iso_sc.exact_non_embedding_params - p_act) / float(p_act) < 0.05


def test_training_only_aux_geom_head_widens_gradient_rank_with_zero_inference_cost() -> None:
    torch.manual_seed(20261203)
    arch = build_nextgen_architecture_spec("pure_seq_nextgen", "0.5m", engram_multiplier=1.0)
    backbone = PureSeqNextGenModel(arch, objective="mlm_15", max_seq_len=64)
    aux_cfg = AuxGeomConfig(enabled=True, geom_dim=16, pair_proj_dim=64, use_z1_head=True)
    aux_head = TrainingOnlyAuxGeomHead(backbone.spec.d_model, aux_cfg)

    # PureSeqNextGenModel itself has literally 0 aux parameters inside its state_dict!
    assert not any("aux" in k or "geom" in k or "pair_q" in k for k in backbone.state_dict())

    bsz, seq_len = 6, 48
    inp = torch.randint(0, 20, (bsz, seq_len), dtype=torch.long)
    tgt = torch.randint(0, 20, (bsz, seq_len), dtype=torch.long)
    mask = torch.ones((bsz, seq_len), dtype=torch.bool)
    inp[:, ::6] = 21  # [MASK]

    # Build smooth 3D helical C_alpha trace + discrete Z1 tokens
    t_grid = torch.linspace(0.0, 12.0, seq_len).unsqueeze(0).expand(bsz, seq_len)
    coords = torch.stack(
        [2.3 * torch.cos(t_grid), 2.3 * torch.sin(t_grid), 1.5 * t_grid], dim=-1
    ) + 0.25 * torch.randn(bsz, seq_len, 3)
    z1 = torch.randint(0, 20, (bsz, seq_len), dtype=torch.long)

    rank_seq_only = compute_output_gradient_rank(backbone, None, inp, tgt, mask)
    rank_with_aux = compute_output_gradient_rank(
        backbone, aux_head, inp, tgt, mask, coords_xyz=coords, z1_targets=z1
    )

    assert rank_seq_only["numerical_rank"] <= 19, (
        f"20-AA softmax CE gradient must lie in <=19-D subspace, got {rank_seq_only}"
    )
    assert rank_with_aux["numerical_rank"] > 24, (
        f"Vertical aux geometry/contact head must widen gradient rank beyond 19, got {rank_with_aux}"
    )


def test_end_to_end_synthetic_mlm15_execution_with_and_without_aux_head(tmp_path: Path) -> None:
    pool_dir = build_mini_synthetic_fixture(
        tmp_path / "mini_synth",
        n_families=8,
        seqs_per_family=2,
        seq_len=32,
    )
    # Add continuous X_cont and Z1 tracks matching synthetic_gt_100m layout
    rng = np.random.Generator(np.random.PCG64(7))
    n_tr = 8 * 2
    np.save(pool_dir / "train_x_cont.npy", rng.standard_normal((n_tr, 32, 6)).astype(np.float16))
    np.save(pool_dir / "train_z1.npy", rng.integers(0, 20, size=(n_tr, 32), dtype=np.uint8))

    arch = build_nextgen_architecture_spec(
        "pure_seq_nextgen",
        "0.5m",
        engram_multiplier=1.0,
        engram_dropout=0.1,
        engram_context_mask_prob=0.25,
    )
    spec = NextGenRunSpec(
        run_id="test_s3_4_cand_aux_mlm15_0p5m_e1",
        stage="stage1",
        pool_type="synthetic_gt",
        architecture=arch,
        objective="mlm_15",
        aux_geom=AuxGeomConfig(enabled=True),
        max_epochs=1,
        eval_epochs=(1,),
        d_tokens=n_tr * 32,
        m_families=8,
        optimizer="muon",
        batch_size=16,
        max_seq_len=32,
        save_final_checkpoint=False,
        eval_downstream_at_milestones=False,
        eval_layerwise_probes_at_final=True,
    )
    out_dir = tmp_path / "out"
    receipt = execute_nextgen_run(spec, out_dir, synthetic_pool_dir=pool_dir, device="cpu")
    assert receipt["status"] == "complete"
    assert receipt["objective"] == "mlm_15"
    assert is_nextgen_run_completed(out_dir / "runs", spec.run_id)
    assert not list((out_dir / "checkpoints").glob("*.pt"))
    fe = receipt["final_eval"]
    assert "Delta_cal" in fe and "delta_h_univ_cal" in fe
    assert "masked_multihop" in fe["layerwise_probes"]


def test_superfamily_extrapolation_and_eq4b_sizing() -> None:
    supply = CalibratedCandidateSupply(
        arch_id="pure_seq_nextgen",
        objective="mlm_15",
        c_inf_core_bpp=0.79,
        e_gen_epochs=2.1,
        e_mem_epochs=450.0,
        w_window=450.0 / 2.1,
        exposure_epochs=(1.0, 50.0, 200.0, 450.0, 5000.0),
        c_mem_core_bpp=(0.0, 0.0005, 0.003, 0.045, 0.78),
    )
    subset_rows = [
        {"m_superfamilies": 500, "delta_h_univ_cal": 0.24, "k_spec_subset_bits": 35_000_000.0, "delta_h_spec_cal": 0.05},
        {"m_superfamilies": 1000, "delta_h_univ_cal": 0.245, "k_spec_subset_bits": 58_000_000.0, "delta_h_spec_cal": 0.045},
        {"m_superfamilies": 2000, "delta_h_univ_cal": 0.243, "k_spec_subset_bits": 96_000_000.0, "delta_h_spec_cal": 0.040},
    ]
    extrap = fit_superfamily_demand_and_extrapolate(subset_rows, m_full=42_000, n_bootstrap=500)
    assert 0.65 < extrap["alpha_hat"] < 0.80
    assert 0.75e9 < extrap["K_useful_full_bits"] < 1.15e9

    sizing = solve_eq4b_optimal_sizing(
        k_useful_full_bits=extrap["K_useful_full_bits"],
        supply=supply,
        target_epochs=14,
        engram_multiplier=2.0,
    )
    assert sizing["window_check_passed"] is True
    assert 800_000_000 <= sizing["P_core_star_realized"] <= 1_450_000_000
    assert sizing["P_core_rel_discretization_error"] < 0.015


def test_fused_attnres_checkpointing_exact_grad_equivalence() -> None:
    torch.manual_seed(20261204)
    arch = build_nextgen_architecture_spec(
        "pure_seq_nextgen",
        "0.5m",
        engram_multiplier=1.0,
        engram_dropout=0.0,
        engram_context_mask_prob=0.0,
    )
    m_ref = PureSeqNextGenModel(arch, objective="mlm_15", max_seq_len=32, gradient_checkpointing=False)
    m_ckpt = PureSeqNextGenModel(arch, objective="mlm_15", max_seq_len=32, gradient_checkpointing=True)
    m_ckpt.load_state_dict(m_ref.state_dict(), strict=True)

    aux_ref = TrainingOnlyAuxGeomHead(m_ref.spec.d_model, AuxGeomConfig(enabled=True))
    aux_ckpt = TrainingOnlyAuxGeomHead(m_ckpt.spec.d_model, AuxGeomConfig(enabled=True))
    aux_ckpt.load_state_dict(aux_ref.state_dict(), strict=True)

    w_ref = NextGenTrainingWrapper(m_ref, aux_ref)
    w_ckpt = NextGenTrainingWrapper(m_ckpt, aux_ckpt)
    w_ref.train()
    w_ckpt.train()

    inp = torch.randint(0, 20, (4, 24), dtype=torch.long)
    mask = torch.ones((4, 24), dtype=torch.bool)
    mask[:, 20:] = False
    st = {
        "has_struct_mask": torch.tensor([True, False, True, True]),
        "coords_xyz": torch.randn(4, 24, 3),
        "z1_targets": torch.randint(0, 20, (4, 24), dtype=torch.long),
        "has_z1_mask": torch.tensor([True, False, True, False]),
    }

    log_ref, aux_l_ref, _ = w_ref(inp, mask, struct_batch=st)
    log_ckpt, aux_l_ckpt, _ = w_ckpt(inp, mask, struct_batch=st)
    assert torch.allclose(log_ref, log_ckpt, atol=1e-6, rtol=1e-5)
    assert torch.allclose(aux_l_ref, aux_l_ckpt, atol=1e-6, rtol=1e-5)

    (log_ref.pow(2).mean() + aux_l_ref).backward()
    (log_ckpt.pow(2).mean() + aux_l_ckpt).backward()

    for (n1, p1), (n2, p2) in zip(w_ref.named_parameters(), w_ckpt.named_parameters(), strict=True):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"Missing grad for {n1}"
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"Grad mismatch on {n1}"

    # Verify eval forward == forward_with_layer_taps bit-for-bit under stabilized routing
    m_ref.eval()
    with torch.no_grad():
        logits_eval = m_ref(inp, mask, right_padded=True)
        logits_taps, taps = m_ref.forward_with_layer_taps(inp, mask, right_padded=True, record_taps=True)
    assert torch.allclose(logits_eval, logits_taps, atol=1e-6, rtol=1e-5)
    tap_names = [t[0] for t in taps]
    assert tap_names[0] == "emb" and tap_names[-1] == "norm_f"
    assert "loop_1" in tap_names and "loop_2" in tap_names


def test_defect_b_synth100m_alignment_and_two_level_fail_fast(tmp_path: Path) -> None:
    from src.infosd.architectures.evaluation import load_synthetic_pool_slice
    from src.infosd.pure_sequence_flagship.training import StructTargetStore

    # 1) Verify real synthetic_gt_100m (393,216 rows != round(100M / 256) = 390,625) if present on host
    real_pool = REPO_ROOT / "output/canonical/s1_0_frozen_pools/synthetic_gt_100m"
    if real_pool.is_dir() and (real_pool / "train_x_cont.npy").is_file():
        sl = load_synthetic_pool_slice(real_pool, d_tokens=100_000_000, m_families=4096)
        assert sl.train_sequences.shape[0] == 393_216
        st = StructTargetStore.from_synthetic_pool(
            real_pool,
            d_tokens=100_000_000,
            m_families=4096,
            n_expected=sl.train_sequences.shape[0],
            train_sequences=sl.train_sequences,
        )
        assert st is not None
        assert int(st.has_struct.sum()) == 393_216
        assert st.coords_xyz is not None and st.coords_xyz.shape == (393_216, 256, 3)

    # 2) Fail-fast Level 1 (pre-loop): aux_geom.enabled=True when no 3D targets exist -> RuntimeError
    pool_no_struct = build_mini_synthetic_fixture(
        tmp_path / "no_struct_synth", n_families=4, seqs_per_family=2, seq_len=32
    )
    # Remove any structure files if created by fixture
    for fn in ("train_x_cont.npy", "train_z1.npy"):
        (pool_no_struct / fn).unlink(missing_ok=True)

    arch = build_nextgen_architecture_spec("pure_seq_nextgen_engram_2x", "0.5m")
    spec_missing = NextGenRunSpec(
        run_id="test_failfast_preloop",
        stage="stage1",
        pool_type="synthetic_gt",
        architecture=arch,
        objective="mlm_15",
        aux_geom=AuxGeomConfig(enabled=True),
        max_epochs=1,
        d_tokens=8 * 32,
        m_families=4,
        batch_size=8,
        max_seq_len=32,
    )
    with pytest.raises(RuntimeError, match="Fail-fast: aux_geom.enabled=True"):
        execute_nextgen_run(spec_missing, tmp_path / "out_missing", synthetic_pool_dir=pool_no_struct, device="cpu")

    # 3) Fail-fast Level 2 (first supervised step): all-NaN coords_xyz -> aux_contact_bce == 0 -> RuntimeError
    pool_nan_coords = build_mini_synthetic_fixture(
        tmp_path / "nan_coords_synth", n_families=4, seqs_per_family=2, seq_len=32
    )
    np.save(pool_nan_coords / "train_x_cont.npy", np.full((8, 32, 6), np.nan, dtype=np.float16))
    np.save(pool_nan_coords / "train_z1.npy", np.zeros((8, 32), dtype=np.uint8))

    spec_nan = NextGenRunSpec(
        run_id="test_failfast_step1",
        stage="stage1",
        pool_type="synthetic_gt",
        architecture=arch,
        objective="mlm_15",
        aux_geom=AuxGeomConfig(enabled=True, use_z1_head=False, lambda_contact=0.25),
        max_epochs=1,
        d_tokens=8 * 32,
        m_families=4,
        batch_size=8,
        max_seq_len=32,
    )
    with pytest.raises(RuntimeError, match="Fail-fast:"):
        execute_nextgen_run(spec_nan, tmp_path / "out_nan", synthetic_pool_dir=pool_nan_coords, device="cpu")


def test_defects_a1_a4_stem_engram_stage_aligned_blocks_and_muon_scaling() -> None:
    from src.infosd.architectures.spec import EngramConfig, LoopedConfig, ResidualRoutingConfig, AttnResConfig
    from src.infosd.pure_sequence_flagship.spec import NextGenArchitectureSpec
    from src.infosd.pure_sequence_flagship.training import build_nextgen_optimizer

    # A3: Across all scales, Engram layers live strictly inside 1x stem (< stem_layers) and > 0 when stem >= 2
    for sid in ("0.5m", "2m", "8m", "35m", "150m", "350m", "800m", "1b", "1.3b"):
        arch = build_nextgen_architecture_spec("pure_seq_nextgen_engram_2x", sid)
        assert arch.stabilized_routing is True
        assert arch.attnres_weight_decay == pytest.approx(0.001)
        nl = arch.scale.n_layers
        stem, core, readout = arch.looped.resolved_partition(nl)
        inj = arch.engram.resolved_inject_layers(nl)
        assert all(0 <= idx < stem for idx in inj), f"Scale {sid}: inj={inj} not inside stem={stem}"
        if stem >= 2:
            assert all(idx >= 1 for idx in inj), f"Scale {sid}: inj={inj} must follow >= 1 attn layer"
        assert core >= (1 if sid == "0.5m" else 2) and readout >= 1

    # Rejects Engram injected inside looped core when stabilized_routing=True
    with pytest.raises(ValueError, match="strictly inside 1x stem"):
        NextGenArchitectureSpec(
            arch_id="bad_core_engram",
            family="s1_7_residual_routing",
            scale_id="150m",
            engram=EngramConfig(enabled=True, orders=(3, 4, 5), table_multiplier=2.0, inject_layers=(2, 10)),
            looped=LoopedConfig(enabled=True, k_loop=2, stem_layers=4, readout_layers=3),
            routing=ResidualRoutingConfig(attnres=AttnResConfig(mode="block")),
            stabilized_routing=True,
        )

    # A1/A2: 150M (4 + 14*2 + 3) produces 21 norm-matched stage-aligned blocks (4 stem + 7 loop1 + 7 loop2 + 3 readout)
    arch_150m = build_nextgen_architecture_spec("pure_seq_nextgen_engram_2x", "150m", engram_multiplier=0.05)
    m_150 = PureSeqNextGenModel(arch_150m, objective="mlm_15", max_seq_len=32)
    assert m_150._stage_aligned_n_blocks == 21
    assert sum(1 for b in m_150.blocks[m_150.stem_layers : m_150.stem_layers + m_150.core_layers] if b.engram is not None) == 0

    # A4: Width & shared-core Muon LR scaling + AttnRes weight decay + aux_head on AdamW
    aux_150 = TrainingOnlyAuxGeomHead(m_150.spec.d_model, AuxGeomConfig(enabled=True))
    wrap_150 = NextGenTrainingWrapper(m_150, aux_150)
    opt, meta = build_nextgen_optimizer(
        list(wrap_150.named_parameters()),
        optimizer_name="muon",
        peak_lr=6.0e-4,
        weight_decay=0.01,
        engram_weight_decay=0.0,
        attnres_weight_decay=0.01,
        device=torch.device("cpu"),
        muon_lr=0.02,
        muon_lr_scale=None,
        d_model=m_150.spec.d_model,
        k_loop=2,
        core_layer_range=(m_150.stem_layers, m_150.stem_layers + m_150.core_layers),
        scale_muon_by_width_and_loop=True,
    )
    exp_stem_lr = 0.02 * (512.0 / 768.0) ** 0.5
    exp_core_lr = exp_stem_lr / (2.0 ** 0.5)
    assert meta["eff_muon_lr"] == pytest.approx(exp_stem_lr, rel=1e-4)
    assert meta["eff_muon_core_lr"] == pytest.approx(exp_core_lr, rel=1e-4)
    muon_lrs = sorted(g["peak_lr"] for g in opt.param_groups if g.get("use_muon"))
    assert len(muon_lrs) == 2
    assert muon_lrs[0] == pytest.approx(exp_core_lr, rel=1e-4)
    assert muon_lrs[1] == pytest.approx(exp_stem_lr, rel=1e-4)


def test_stage3_flagship_7pillar_endgame_and_provenance_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end CPU verification of all 7 endgame pillars + historical step/FLOPs provenance ledger."""
    import csv
    import json
    import sys
    from scripts.pure_sequence_flagship import evaluate_stage3_flagship_endgame as eg
    from src.infosd.pure_sequence_flagship import assert_no_forbidden_infra_strings
    from src.infosd.supply_demand.corpus import atomic_write_json_with_sha256

    bundle_dir = REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle"
    if not (bundle_dir / "bundle_manifest.json").is_file():
        pytest.skip("Real s3_4_expanded_bundle not staged locally")

    torch.manual_seed(20261206)
    arch = build_nextgen_architecture_spec("pure_seq_nextgen_engram_2x", "0.5m", engram_multiplier=0.1)
    spec = NextGenRunSpec(
        run_id="s3_4_test_flagship_eq4b_mock_mlm_15_muon_e14",
        stage="stage3_flagship_64xa100",
        pool_type="natural",
        arm_id="M500",
        architecture=arch,
        objective="mlm_15",
        max_epochs=14,
        batch_size=48,
        grad_accum_steps=4,
        max_seq_len=512,
    )
    model = PureSeqNextGenModel(arch, objective="mlm_15", max_seq_len=512, gradient_checkpointing=False)
    ckpt_path = tmp_path / f"{spec.run_id}_final.pt"
    torch.save(
        {
            "schema": "s3_4_nextgen_ckpt",
            "run_id": spec.run_id,
            "run_spec": spec.to_dict(),
            "epoch": 14,
            "global_step": 6778,
            "tokens_seen": 14_689_504_200,
            "wall_sec": 36000.0,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    from src.infosd.supply_demand.corpus import sha256_file

    receipt_path = tmp_path / f"{spec.run_id}.json"
    atomic_write_json_with_sha256(
        receipt_path,
        {
            "schema": "s3_4_nextgen_run_receipt",
            "run_id": spec.run_id,
            "status": "complete",
            "objective": "mlm_15",
            "checkpoint_sha256": sha256_file(ckpt_path),
            "tokens_seen": 14_689_504_200,
            "final_eval": {
                "H_unseen_fold": 3.91,
                "H_unseen_fold_cal": 3.90,
                "Delta_cal": 0.00012,
                "optimal_temperature": 1.01,
                "delta_h_univ_cal": 0.4219,
                "delta_h_spec": 0.195,
                "delta_h_res": 0.042,
                "three_tier_bits": {"native": {"delta_h_univ": 0.41, "delta_h_spec": 0.195}},
                "downstream": {},
                "layerwise_probes": {
                    "layer_names": ["emb", "norm_f"],
                    "burial": {"peak": 0.35, "final": 0.35, "erasure_drop": 0.0},
                },
            },
        },
    )

    # Create a miniature 2-assay ProteinGym fixture including a >512-AA sequence + multi-mutant row
    pg_dir = tmp_path / "pg_dms"
    pg_dir.mkdir(parents=True, exist_ok=True)
    wt_short = "ACDEFGHIKLMNPQRSTVWY" * 4  # 80 aa
    wt_long = "ACDEFGHIKLMNPQRSTVWY" * 30  # 600 aa (> 512 context window!)
    ref_csv = tmp_path / "DMS_substitutions.csv"
    with ref_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["DMS_id", "DMS_filename", "UniProt_ID", "target_seq", "coarse_selection_type", "MSA_Neff_L_category"])
        w.writerow(["TEST_SHORT", "TEST_SHORT.csv", "UP_SHORT", wt_short, "Stability", "Medium"])
        w.writerow(["TEST_LONG", "TEST_LONG.csv", "UP_LONG", wt_long, "Activity", "Low"])
    for fn, wt_s in [("TEST_SHORT.csv", wt_short), ("TEST_LONG.csv", wt_long)]:
        with (pg_dir / fn).open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["mutant", "DMS_score"])
            for i in range(6):
                pos1 = len(wt_s) - 10 + i
                orig_ch = wt_s[pos1 - 1]
                mut_ch = "V" if orig_ch != "V" else "A"
                w.writerow([f"{orig_ch}{pos1}{mut_ch}", f"{-0.2 * (i + 1):.3f}"])
            # Multi-mutant entry
            p_a, p_b = 2, len(wt_s) - 2
            ma = "Y" if wt_s[p_a - 1] != "Y" else "A"
            mb = "W" if wt_s[p_b - 1] != "W" else "A"
            w.writerow([f"{wt_s[p_a - 1]}{p_a}{ma}:{wt_s[p_b - 1]}{p_b}{mb}", "-1.750"])

    # Create a miniature 4-group, 8-domain Domainome fixture so CPU test runs in <2s
    dm_cohort = tmp_path / "domainome_mini.json"
    dm_doms = []
    for d_i in range(8):
        wt_d = ("ACDEFGHIKLMNPQRSTVWY" * 3)[: 44 + d_i]
        v_list = []
        for k in range(8):
            pos1 = k + 2
            m_ch = "L" if wt_d[pos1 - 1] != "L" else "G"
            v_list.append({"position": pos1, "mutant": m_ch, "target": float(-0.15 * (k + 1))})
        dm_doms.append({"name": f"DOM_{d_i}", "group": f"grp_{d_i // 2}", "wildtype": wt_d, "variants": v_list})
    dm_cohort.write_text(json.dumps({"domains": dm_doms}), encoding="utf-8")

    # Also create a miniature MegaScale bundle wrapper reusing M500 splits for fast CPU Ridge check
    mini_bundle = tmp_path / "mini_bundle"
    (mini_bundle / "splits").mkdir(parents=True)
    (mini_bundle / "benchmarks").mkdir(parents=True)
    for sp_f in [
        "train_M500.npz",
        "eval_train_sub_M500.npz",
        "eval_unseen_homolog_M500.npz",
        "eval_unseen_fold.npz",
    ]:
        (mini_bundle / "splits" / sp_f).symlink_to(bundle_dir / "splits" / sp_f)
    # Build 2 compact 40-AA contact domains so categorical_jacobian_apc runs in <0.5s on CPU
    ct_seq0 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
    ct_seq1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"
    rng_ct = np.random.default_rng(20261206)
    cb0 = rng_ct.normal(0.0, 6.0, size=(40, 3)).astype(np.float32)
    cb0[30] = cb0[2] + np.array([4.5, 0.0, 0.0], dtype=np.float32)  # guaranteed sep>=24 contact (<8A)
    cb1 = rng_ct.normal(0.0, 6.0, size=(40, 3)).astype(np.float32)
    cb1[35] = cb1[5] + np.array([5.0, 0.0, 0.0], dtype=np.float32)
    (mini_bundle / "benchmarks" / "unseen_fold_contacts_meta.json").write_text(
        json.dumps(
            {
                "domains": [
                    {"domain_id": "ct0", "sequence": ct_seq0, "cath_h": "1.10.10.10"},
                    {"domain_id": "ct1", "sequence": ct_seq1, "cath_h": "2.40.50.10"},
                ]
            }
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        mini_bundle / "benchmarks" / "unseen_fold_contacts.npz",
        cb_ct0=cb0,
        mask_ct0=np.ones(40, dtype=np.bool_),
        cb_ct1=cb1,
        mask_ct1=np.ones(40, dtype=np.bool_),
    )
    import gzip as gz_mod
    ms_mini = {"domains": []}
    for s_tag in ("seen_pool_natural", "unseen_fold_natural", "de_novo_design"):
        for j in range(3):
            wt_m = ("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK"[: 42 + j])
            vs_m = [[k, wt_m[k], ("A" if wt_m[k] != "A" else "V"), float(-0.3 * (k + 1))] for k in range(6)]
            ms_mini["domains"].append({"name": f"{s_tag}_{j}", "stratum": s_tag, "wildtype": wt_m, "variants": vs_m})
    with gz_mod.open(mini_bundle / "benchmarks/megascale_ddg.json.gz", "wt", encoding="utf-8") as gzf:
        json.dump(ms_mini, gzf)
    (mini_bundle / "bundle_manifest.json").write_text(
        (bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    out_summary = tmp_path / "s3_4_flagship_summary.json"
    af3_dir = tmp_path / "af3_stage"
    dmnd_cache = tmp_path / "dmnd_cache"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_stage3_flagship_endgame.py",
            "--ckpt-path", str(ckpt_path),
            "--run-receipt-json", str(receipt_path),
            "--bundle-dir", str(mini_bundle),
            "--arm-id", "M500",
            "--domainome-cohort-json", str(dm_cohort),
            "--proteingym-ref-csv", str(ref_csv),
            "--proteingym-dms-dir", str(pg_dir),
            "--af3-work-dir", str(af3_dir),
            "--diamond-cache-dir", str(dmnd_cache),
            "--diamond-threads", "4",
            "--out-summary-json", str(out_summary),
            "--device", "cpu",
            "--dtype", "float32",
            "--batch-size", "16",
            "--n-mlm15-draws", "2",
            "--n-loo-probes", "2",
            "--max-holdout-seqs", "8",
            "--n-gen-per-temp", "4",
            "--gen-min-len", "60",
            "--gen-max-len", "90",
            "--gen-unmask-steps", "4",
            "--gen-gibbs-steps", "2",
            "--phase1-ws64-steps", "4300",
            "--phase2-ws56-steps", "2478",
        ],
    )
    eg.main()

    assert out_summary.is_file() and out_summary.with_name(out_summary.name + ".sha256").is_file()
    doc = json.loads(out_summary.read_text(encoding="utf-8"))
    assert_no_forbidden_infra_strings(doc, label="test_endgame_summary")

    # Verify Part 8 Historical Provenance Ledger on BOTH summary and stamped run receipt
    led = doc["historical_training_ledger"]
    assert led["historical_gradient_steps_total"] == 6778
    assert led["tokens_seen_exact"] == 14_689_504_200
    assert led["compute_accounting"]["flops_total_training"] > led["compute_accounting"]["flops_6N_active_D"] > 0.0
    assert len(led["git_commit"]) >= 7
    assert len(led["bundle_manifest_sha256"]) == 64
    stamped_rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert stamped_rec["historical_training_ledger"]["historical_gradient_steps_total"] == 6778

    # Verify strict M vs R separation across Pillars 2 & 3, plus Pillars 1, 4, 5, 6, 7
    assert "open_audit_protocol_eval" in doc["pillar_1_three_tier_and_open_sota_panel"]
    p2 = doc["pillar_2_megascale_stability"]
    assert p2["zero_shot_likelihood_ranking"] is not None
    assert "unseen_fold_natural" in p2["frozen_representation_cross_family_ridge"]["by_test_stratum"]
    p3 = doc["pillar_3_domainome_abundance"]
    assert p3["zero_shot_likelihood_ranking"]["n_family_groups"] == 4
    assert p3["frozen_representation_cross_family_ridge"]["n_family_groups"] == 4
    p4 = doc["pillar_4_proteingym_dms_217"]
    assert p4["n_assays_scored"] == 2
    assert doc["pillar_5_layerwise_linear_probes"]["burial"]["erasure_drop"] == 0.0
    p6 = doc["pillar_6_unseen_fold_long_range_contacts"]
    assert "long_range_sep_ge_24" in p6 and "p_at_L" in p6["long_range_sep_ge_24"]
    p7 = doc["pillar_7_denovo_single_sequence_generation_af3"]
    assert p7["n_total_candidates"] == 8
    assert "T=0.7" in p7["by_temperature"] and "T=1" in p7["by_temperature"]
    staged_jsons = list((af3_dir / "af3_inputs_rank00_of_01").glob("*.json"))
    assert len(staged_jsons) >= 1
    af3_j0 = json.loads(staged_jsons[0].read_text(encoding="utf-8"))
    assert af3_j0["dialect"] == "alphafold3"
    assert af3_j0["sequences"][0]["protein"]["unpairedMsa"] == ""



