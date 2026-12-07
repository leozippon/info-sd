"""CPU-only unit and multi-process Gloo DDP equivalence tests for the Pan-Modal Architecture Arena."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts.capability.panmodal_arena.run_step1_arena import main as run_arena_cli
from scripts.capability.panmodal_arena.summarize_step1_arena import main as summarize_arena_cli
from src.capability.panmodal_arena import (
    ACTIVE_ISD_CANDIDATE_FAMILIES,
    ALL_ACTIVE_ARENA_FAMILIES,
    ALL_ARENA_FAMILIES,
    ARENA_SUMMARY_SCHEMA,
    ISD_CANDIDATE_FAMILIES,
    PRUNED_ISD_CANDIDATE_FAMILIES,
    PanModalArenaModel,
    SE3ContinuousReader,
    SE3FlashFlowHead,
    SE3FlashKNNReader,
    SE3FlowFormerHead,
    SOTA_GATEKEEPER_FAMILIES,
    build_arena_optimizer,
    build_canonical_se3_flow_targets,
    build_toy_arena_spec,
    compute_arena_training_loss,
    count_arena_parameters,
    default_arena_objective_for_family,
    evaluate_pure_random_track,
    evaluate_synthetic_arena_milestone,
    exact_arena_param_breakdown,
    fit_hill_saturation_curve,
    resolve_step_objective_phase,
    sample_masked_sequence_batch,
    solve_arena_scale,
)
from src.capability.panmodal_arena.spec import MASK_AA_ID
from src.capability.synthetic_pool.dataset import PureRandomMultiTrackDataset, SyntheticPoolStore
from src.capability.synthetic_pool.evaluation import SyntheticEvalSuite

torch.set_num_threads(2)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _build_mini_synthetic_pool_fixture(pool_dir: Path) -> Path:
    """Create a compact deterministic `synthetic_gt_100m`-compatible directory on disk for fast CPU DDP tests."""
    syn_dir = pool_dir / "synthetic_gt_100m"
    syn_dir.mkdir(parents=True, exist_ok=True)
    real_pr = Path("/Data/lzp/plm-capability-boundaries/output/canonical/s1_0_frozen_pools/pure_random_multitrack")
    if real_pr.is_dir() and not (pool_dir / "pure_random_multitrack").exists():
        (pool_dir / "pure_random_multitrack").symlink_to(real_pr)
    rng = np.random.Generator(np.random.PCG64(20261207))

    n_seen_fams = 16
    reps = 4
    n_train = n_seen_fams * reps
    seq_len = 256

    manifest = {
        "n_seen_families": n_seen_fams,
        "seqs_per_seen_family": reps,
        "n_train_sequences": n_train,
    }
    (syn_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Build smooth 3D helical/compact scaffolds per family (0..4111)
    t_grid = np.linspace(0.0, 8.0 * np.pi, seq_len, dtype=np.float32)
    base_helix = np.stack([5.0 * np.cos(t_grid), 5.0 * np.sin(t_grid), 0.35 * t_grid], axis=-1)

    train_fids = np.tile(np.arange(n_seen_fams, dtype=np.uint16), reps)
    np.save(syn_dir / "train_sequences.npy", rng.integers(0, 20, size=(n_train, seq_len), dtype=np.uint8))
    np.save(syn_dir / "train_family_id.npy", train_fids)
    np.save(syn_dir / "train_z1.npy", rng.integers(0, 20, size=(n_train, seq_len), dtype=np.uint8))
    np.save(syn_dir / "train_z2.npy", rng.integers(0, 20, size=(n_train, seq_len), dtype=np.uint8))
    tr_xyz = base_helix[None, :, :] + rng.normal(0.0, 0.5, size=(n_train, seq_len, 3)).astype(np.float32)
    tr_loc = rng.normal(0.0, 1.0, size=(n_train, seq_len, 3)).astype(np.float32)
    np.save(syn_dir / "train_x_cont.npy", np.concatenate([tr_xyz, tr_loc], axis=-1).astype(np.float16))

    # Holdouts: 16 sequences each (`unseen_family` spans 8 families x 2 homologs in 4096..4103)
    n_eval = 16
    hold_arrays: dict[str, np.ndarray] = {}
    for split, fids in (
        ("train_eval", np.arange(n_eval, dtype=np.uint16) % n_seen_fams),
        ("unseen_seq_seen_family", np.arange(n_eval, dtype=np.uint16) % n_seen_fams),
        ("unseen_family", (4096 + (np.arange(n_eval, dtype=np.uint16) // 2)).astype(np.uint16)),
    ):
        hold_arrays[f"{split}_sequences"] = rng.integers(0, 20, size=(n_eval, seq_len), dtype=np.uint8)
        hold_arrays[f"{split}_family_id"] = fids
        hold_arrays[f"{split}_z1"] = rng.integers(0, 20, size=(n_eval, seq_len), dtype=np.uint8)
        hold_arrays[f"{split}_z2"] = rng.integers(0, 20, size=(n_eval, seq_len), dtype=np.uint8)
        xyz = base_helix[None, :, :] + rng.normal(0.0, 0.6, size=(n_eval, seq_len, 3)).astype(np.float32)
        loc = rng.normal(0.0, 1.0, size=(n_eval, seq_len, 3)).astype(np.float32)
        hold_arrays[f"{split}_x_cont"] = np.concatenate([xyz, loc], axis=-1).astype(np.float16)
    np.savez(syn_dir / "holdouts.npz", **hold_arrays)

    # Packed contact maps (4104 families x 8192 bytes) with realistic |i-j| >= 24 contacts
    n_tot_fams = 4104
    cmap_single = np.zeros((seq_len, seq_len), dtype=np.uint8)
    ii, jj = np.triu_indices(seq_len, k=24)
    sel_c = rng.choice(ii.size, size=180, replace=False)
    cmap_single[ii[sel_c], jj[sel_c]] = 1
    cmap_single[jj[sel_c], ii[sel_c]] = 1
    packed_one = np.packbits(cmap_single, axis=-1)  # [256, 32] matching real synthetic_gt_100m schema
    contacts_packed = np.repeat(packed_one[None, :, :], n_tot_fams, axis=0)

    # Balanced probe pairs [16, 16, 3]
    pos_pairs = np.stack([ii[sel_c[:8]], jj[sel_c[:8]], np.ones(8, dtype=np.int64)], axis=-1)
    neg_mask = cmap_single[ii, jj] == 0
    neg_ii, neg_jj = ii[neg_mask][:8], jj[neg_mask][:8]
    neg_pairs = np.stack([neg_ii, neg_jj, np.zeros(8, dtype=np.int64)], axis=-1)
    probe_pairs = np.repeat(np.concatenate([pos_pairs, neg_pairs], axis=0)[None, :, :], n_eval, axis=0).astype(
        np.int32
    )

    chords = np.arange(64, dtype=np.int32).reshape(16, 4) * 3
    bundle: dict[str, np.ndarray] = {
        "multihop_chords": chords,
        "contacts_packed_all_families": contacts_packed,
        "native_energy_calibration": np.linspace(1.0, 4.0, 10, dtype=np.float64),
    }
    for sp_name in ("unseen_seq_seen_family", "unseen_family"):
        bundle[f"burial_{sp_name}"] = rng.uniform(0.0, 1.0, size=(n_eval, seq_len)).astype(np.float32)
        bundle[f"contact_probe_pairs_{sp_name}"] = probe_pairs
        bundle[f"multihop_pos_labels_{sp_name}"] = rng.integers(0, 4, size=(n_eval, 16), dtype=np.uint8)
        for hk in (1, 2, 3):
            bundle[f"hop{hk}_chord_{sp_name}"] = rng.integers(0, 4, size=(n_eval, 16), dtype=np.uint8)

    # Compact 4 WT x 8 mutations ddG panels
    n_wt, n_mut = 4, 8
    for pfx in ("ddg_seen", "ddg_unseen"):
        wt_s = rng.integers(0, 20, size=(n_wt, seq_len), dtype=np.uint8)
        m_pos = np.tile(np.arange(0, n_mut * 16, 16, dtype=np.uint16), (n_wt, 1))
        w_aa = np.take_along_axis(wt_s, m_pos.astype(np.int64), axis=1)
        m_aa = ((w_aa.astype(np.uint16) + 3) % 20).astype(np.uint8)
        ddg_t = rng.normal(0.5, 1.0, size=(n_wt, n_mut)).astype(np.float32)
        bundle[f"{pfx}_wt_sequences"] = wt_s
        bundle[f"{pfx}_wt_family_ids"] = np.arange(n_wt, dtype=np.uint16)
        bundle[f"{pfx}_wt_z1"] = rng.integers(0, 20, size=(n_wt, seq_len), dtype=np.uint8)
        bundle[f"{pfx}_wt_z2"] = rng.integers(0, 20, size=(n_wt, seq_len), dtype=np.uint8)
        bundle[f"{pfx}_wt_x_cont"] = np.zeros((n_wt, seq_len, 6), dtype=np.float16)
        bundle[f"{pfx}_mut_positions"] = m_pos
        bundle[f"{pfx}_wt_aa"] = w_aa
        bundle[f"{pfx}_mut_aa"] = m_aa
        bundle[f"{pfx}_ddg_true"] = ddg_t
        bundle[f"{pfx}_ddg_true_bits"] = ddg_t
        bundle[f"{pfx}_ddg_univ"] = ddg_t

    np.savez(syn_dir / "eval_bundle.npz", **bundle)
    return syn_dir


def test_solve_arena_scale_hits_iso_p_total_within_3pct() -> None:
    """Every active & legacy architecture across `2m / 8m / 35m / 150m` matches `target_p_total` within ±3%."""
    assert len(SOTA_GATEKEEPER_FAMILIES) == 5
    assert len(ACTIVE_ISD_CANDIDATE_FAMILIES) == 4
    assert ISD_CANDIDATE_FAMILIES == ACTIVE_ISD_CANDIDATE_FAMILIES
    assert len(ALL_ACTIVE_ARENA_FAMILIES) == 9
    assert len(PRUNED_ISD_CANDIDATE_FAMILIES) == 7
    assert len(ALL_ARENA_FAMILIES) == 16

    for fam in ACTIVE_ISD_CANDIDATE_FAMILIES:
        assert default_arena_objective_for_family(fam, pool_type="synthetic") == "mlm_15"
        assert default_arena_objective_for_family(fam, pool_type="natural") == "mlm_15"

    for tier, target in (("2m", 2_000_000), ("8m", 8_000_000), ("35m", 35_000_000), ("150m", 150_000_000)):
        for fam in ALL_ARENA_FAMILIES:
            spec = solve_arena_scale(fam, tier)
            assert spec.d_model % 32 == 0
            assert spec.n_heads % 2 == 0
            brk = exact_arena_param_breakdown(spec)
            rel_err = abs(brk["P_total"] - target) / float(target)
            assert rel_err <= 0.03, f"{fam} @ {tier}: P_total={brk['P_total']} ({rel_err:.2%})"
            if fam in (
                "isd_flash_looped_engram_se3_flow",
                "isd_flash_trimodal_looped_engram_se3_flow",
                "isd_engram_looped_gated_se3_flowformer",
            ):
                eng_frac = brk["P_engram_tables"] / float(brk["P_total"])
                assert 0.13 <= eng_frac <= 0.17, f"{fam} engram_frac={eng_frac:.3f}"
            elif fam == "isd_compact_engram_se3_flow":
                eng_frac = brk["P_engram_tables"] / float(brk["P_total"])
                assert 0.14 <= eng_frac <= 0.22
            if fam in ("isd_flash_se3_knn_flow", "isd_flash_trimodal_se3_flow", "isd_looped_gated_se3_flowformer") and tier in ("35m", "150m"):
                trunk_frac = brk["P_trunk"] / float(brk["P_total"])
                assert trunk_frac >= 0.96, f"{fam} @ {tier} trunk_frac={trunk_frac:.4f} < 0.96"

    iso_act = solve_arena_scale("sota_aido_moe", "35m_iso_active")
    brk_iso = exact_arena_param_breakdown(iso_act)
    assert abs(brk_iso["P_active"] - 35_000_000) / 35_000_000.0 <= 0.03
    assert brk_iso["P_total"] > brk_iso["P_active"] * 2


def test_struct_mask_zero_equivalence_and_se3_invariance_all_models() -> None:
    """Verify exact live param counts, zero-gated init, masked-site local_geom blanking, and SE(3) invariance."""
    torch.manual_seed(2026)
    bsz, seq_len = 2, 32
    seq = torch.randint(0, 20, (bsz, seq_len))
    seq[:, 5:9] = MASK_AA_ID
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    xyz = torch.randn(bsz, seq_len, 3) * 7.5
    loc = torch.randn(bsz, seq_len, 3)
    z1 = torch.randint(0, 20, (bsz, seq_len))
    hom = torch.randint(0, 20, (bsz, 4, seq_len))
    hom_v_zero = torch.zeros((bsz, 4), dtype=torch.bool)
    hom_v_all = torch.ones((bsz, 4), dtype=torch.bool)
    zero_sm = torch.zeros((bsz, seq_len), dtype=torch.bool)

    # Proper rotation Q in SO(3) + translation c
    q_mat, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.linalg.det(q_mat) < 0:
        q_mat[:, 0] = -q_mat[:, 0]
    t_vec = torch.tensor([19.5, -31.2, 8.7])
    xyz_se3 = xyz @ q_mat.T + t_vec

    y1_orig = build_canonical_se3_flow_targets(xyz, valid)
    y1_rot = build_canonical_se3_flow_targets(xyz_se3, valid)
    assert torch.allclose(y1_orig, y1_rot, atol=1e-4)

    for fam in ALL_ARENA_FAMILIES:
        spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=6, d_ff=128)
        model = PanModalArenaModel(spec)
        live_brk = count_arena_parameters(model)
        assert live_brk["P_total"] == exact_arena_param_breakdown(spec)["P_total"]

        model.eval()
        out_pure = model(seq, valid)
        out_sm0 = model(seq, valid, coords_xyz=xyz, local_geom=loc, z1_ids=z1, struct_mask=zero_sm)
        assert torch.equal(out_pure.aa_logits, out_sm0.aa_logits), f"struct_mask=0 drift on {fam}"

        if spec.supports_homolog_conditioning:
            out_hom0 = model(seq, valid, homolog_ids=hom, homolog_valid=hom_v_zero)
            assert torch.equal(out_pure.aa_logits, out_hom0.aa_logits), f"homolog_valid=0 drift on {fam}"

        if spec.is_flash2_isd_candidate:
            assert isinstance(model.flow_head, SE3FlashFlowHead)
            assert isinstance(model.se3_reader, SE3FlashKNNReader)
            assert model.attnres_queries is None
            assert model.mid_highway_gate is not None
            # Confirm 100% Native FlashAttention-2 mask-free condition on unpadded batch
            assert model._compose_sdpa_bias(valid, None, torch.float32) is None

            # Step-0 zero-gate invariance on 3D and cross-homolog branches
            out_3d_init = model(seq, valid, coords_xyz=xyz, local_geom=loc)
            assert torch.allclose(out_pure.aa_logits, out_3d_init.aa_logits, atol=1e-6), (
                f"Step-0 Flash-2 3D gate not zero on {fam}"
            )
            if spec.uses_flash_cross_homolog:
                out_hom_init = model(seq, valid, homolog_ids=hom, homolog_valid=hom_v_all)
                assert torch.equal(out_pure.aa_logits, out_hom_init.aa_logits), (
                    f"Step-0 Flash-2 homolog gate not zero on {fam}"
                )

            # Open 3D node gate + KNN output projections to verify non-trivial SE(3) invariance & zero drop leakage
            with torch.no_grad():
                model.se3_reader.se3_node_gate.fill_(0.35)
                for knn_blk in model.se3_reader.knn_mp_layers:
                    knn_blk.w_knn_out.weight.normal_(0.0, 0.05)

            out_opened = model(seq, valid, coords_xyz=xyz, local_geom=loc)
            assert not torch.allclose(out_pure.aa_logits, out_opened.aa_logits)
            out_sm0_opened = model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=zero_sm)
            assert torch.equal(out_pure.aa_logits, out_sm0_opened.aa_logits)

            # Masked-site local_geom micro-feature blanking check (seq[:, 5:9] == MASK_AA_ID)
            loc_masked_corrupt = loc.clone()
            loc_masked_corrupt[:, 5:9, :] += 5000.0
            out_loc_corrupt = model(seq, valid, coords_xyz=xyz, local_geom=loc_masked_corrupt)
            assert torch.equal(out_opened.aa_logits, out_loc_corrupt.aa_logits), f"Masked local_geom leaked on {fam}"

        elif spec.is_legacy_r2_isd_candidate:
            assert isinstance(model.flow_head, SE3FlowFormerHead)
            assert isinstance(model.se3_reader, SE3ContinuousReader)
            assert model.se3_reader.se3_node_gate is not None
            assert model.se3_reader.se3_pair_gate is not None
            out_3d_init = model(seq, valid, coords_xyz=xyz, local_geom=loc)
            assert torch.allclose(out_pure.aa_logits, out_3d_init.aa_logits, atol=1e-6)
            out_hom_init = model(seq, valid, homolog_ids=hom, homolog_valid=hom_v_all)
            assert torch.equal(out_pure.aa_logits, out_hom_init.aa_logits)
            with torch.no_grad():
                model.se3_reader.se3_node_gate.fill_(0.35)
                model.se3_reader.se3_pair_gate.fill_(0.25)

        if spec.is_isd_candidate:
            # 1) Rigid-motion SE(3) invariance
            out_3d = model(seq, valid, coords_xyz=xyz, local_geom=loc)
            out_3d_se3 = model(seq, valid, coords_xyz=xyz_se3, local_geom=loc)
            assert torch.allclose(out_3d.aa_logits, out_3d_se3.aa_logits, atol=1e-4), f"SE(3) drift on {fam}"

            # 2) Zero coordinate leakage from dropped residue positions
            part_sm = torch.ones((bsz, seq_len), dtype=torch.bool)
            part_sm[:, 10:20] = False
            xyz_corrupted = xyz.clone()
            xyz_corrupted[:, 10:20, :] += 5000.0
            o_clean = model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=part_sm)
            o_corr = model(seq, valid, coords_xyz=xyz_corrupted, local_geom=loc, struct_mask=part_sm)
            assert torch.equal(o_clean.aa_logits, o_corr.aa_logits), f"Dropped residue leaked into reader on {fam}"


def test_one_step_hybrid_muon_training_all_active_architectures() -> None:
    """Test forward/backward + 1-step Muon+AdamW update across ALL active architectures."""
    assert resolve_step_objective_phase(8, 10, objective="two_stage", two_stage_mlm_fraction=0.80) == "mlm_15"
    assert resolve_step_objective_phase(9, 10, objective="two_stage", two_stage_mlm_fraction=0.80) == "hybrid_mdm"
    assert resolve_step_objective_phase(10, 10, objective="mlm_15") == "mlm_15"

    hyb_tgt = torch.randint(0, 20, (16, 32))
    hyb_val = torch.ones((16, 32), dtype=torch.bool)
    _, _, hyb_rates = sample_masked_sequence_batch(hyb_tgt, hyb_val, phase="hybrid_mdm")
    assert int((hyb_rates == 0.15).sum().item()) >= 8

    torch.manual_seed(99)
    bsz, seq_len = 4, 32
    tgt = torch.randint(0, 20, (bsz, seq_len))
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    valid[-1, 24:] = False
    xyz = torch.randn(bsz, seq_len, 3) * 6.0
    loc = torch.randn(bsz, seq_len, 3)
    z1 = torch.randint(0, 20, (bsz, seq_len))
    hom = torch.randint(0, 20, (bsz, 4, seq_len))
    hom_v = torch.ones((bsz, 4), dtype=torch.bool)

    for fam in ALL_ACTIVE_ARENA_FAMILIES:
        spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=6, d_ff=128)
        model = PanModalArenaModel(spec)
        opt, opt_meta = build_arena_optimizer(
            model,
            optimizer_name="muon",
            peak_lr=1.5e-3,
            muon_lr=0.01,
            device=torch.device("cpu"),
        )
        assert opt_meta["n_params_muon"] > 0

        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        opt.zero_grad(set_to_none=True)
        loss, metrics = compute_arena_training_loss(
            model,
            targets_aa=tgt,
            valid_mask=valid,
            phase="mlm_15",
            coords_xyz=xyz,
            local_geom=loc,
            z1_targets=z1,
            homolog_ids=hom[:, :2, :],
            homolog_valid=hom_v[:, :2],
            homolog_pre_sampled=spec.uses_flash_cross_homolog,
            precision="fp32",
            is_distributed=True,
        )
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        n_changed = sum(
            1 for n, p in model.named_parameters() if p.requires_grad and not torch.equal(before[n], p.detach())
        )
        assert n_changed > 0, f"No parameters updated on {fam}"
        assert metrics["loss_total"] > 0.0
        if spec.is_flash2_isd_candidate:
            assert isinstance(model.se3_reader, SE3FlashKNNReader)
            assert not torch.all(model.se3_reader.se3_node_gate == 0.0), f"se3_node_gate stuck at 0 on {fam}"
            assert any(
                not torch.all(kb.w_knn_out.weight == 0.0) for kb in model.se3_reader.knn_mp_layers
            ), f"w_knn_out stuck at 0 on {fam}"
            assert metrics["loss_flow"] > 0.0, f"SE3FlashFlowHead loss did not activate on {fam}"
            assert metrics["loss_contact"] > 0.0, f"BiophysicalAuxHead contact loss did not activate on {fam}"
            if spec.uses_flash_cross_homolog:
                assert model.cross_homolog_layers is not None
                assert any(not torch.all(xl.gate == 0.0) for xl in model.cross_homolog_layers), (
                    f"cross_homolog gate stuck at 0 on {fam}"
                )


def _gloo_ddp_eval_worker(
    rank: int,
    world_size: int,
    port: int,
    ckpt_dir_str: str,
    syn_dir_str: str,
    out_file_str: str,
) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(2)

    dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        ckpt_dir = Path(ckpt_dir_str)
        syn_dir = Path(syn_dir_str)
        pr_ds = PureRandomMultiTrackDataset(n_sequences=8, mode="single", pool_dir=None)
        store = SyntheticPoolStore(pool_dir=syn_dir, mmap=False)
        suite = SyntheticEvalSuite(pool_dir=syn_dir)

        results: dict[str, Any] = {}
        for fam in ALL_ACTIVE_ARENA_FAMILIES:
            spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=4, d_ff=128)
            model = PanModalArenaModel(spec)
            model.load_state_dict(torch.load(ckpt_dir / f"{fam}.pt", map_location="cpu", weights_only=True))
            model.eval()

            pr_res = evaluate_pure_random_track(
                model,
                pr_ds,
                batch_size=3,  # deliberately uneven batch count (3, 3, 2) across 2 ranks!
                precision="fp32",
                max_eval_sequences=8,
                mlm_num_draws=1,
                eval_seed=20261207,
            )
            syn_res = evaluate_synthetic_arena_milestone(
                model,
                store,
                suite,
                epoch=2,
                m_families=16,
                max_eval_sequences=8,
                batch_size=3,  # deliberately uneven batch count (3, 3, 2) across 2 ranks!
                precision="fp32",
                mlm_num_draws=1,
                flow_steps=4,
                eval_seed=20261207,
            )
            results[fam] = {"pure_random": pr_res, "synthetic": syn_res}

        if rank == 0:
            Path(out_file_str).write_text(json.dumps(results), encoding="utf-8")
    finally:
        dist.barrier()
        dist.destroy_process_group()


def test_world_size_1_vs_2_gloo_ddp_eval_equivalence_all_active_architectures(tmp_path: Path) -> None:
    """Verify `world_size=1` vs `world_size=2` Gloo DDP evaluation equivalence & full uf_bank across 7 active families."""
    syn_dir = _build_mini_synthetic_pool_fixture(tmp_path)
    ckpt_dir = tmp_path / "init_weights"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    pr_ds = PureRandomMultiTrackDataset(n_sequences=8, mode="single", pool_dir=None)
    store = SyntheticPoolStore(pool_dir=syn_dir, mmap=False)
    suite = SyntheticEvalSuite(pool_dir=syn_dir)

    ws1_results: dict[str, Any] = {}
    for idx, fam in enumerate(ALL_ACTIVE_ARENA_FAMILIES):
        torch.manual_seed(700 + idx)
        spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=4, d_ff=128)
        model = PanModalArenaModel(spec)
        if spec.is_flash2_isd_candidate:
            # Open zero-init gates slightly so 3D and homolog branches execute non-trivially across ranks
            with torch.no_grad():
                assert isinstance(model.se3_reader, SE3FlashKNNReader)
                model.se3_reader.se3_node_gate.normal_(0.0, 0.2)
                for kb in model.se3_reader.knn_mp_layers:
                    kb.w_knn_out.weight.normal_(0.0, 0.05)
                if spec.uses_flash_cross_homolog:
                    assert model.cross_homolog_layers is not None
                    for xl in model.cross_homolog_layers:
                        xl.o_proj.weight.normal_(0.0, 0.15)
                        xl.gate.fill_(0.8)
        elif fam == "sota_profluent_e1":
            with torch.no_grad():
                assert model.cross_homolog_layers is not None
                for xl in model.cross_homolog_layers:
                    xl.gate.normal_(0.2, 0.1)
        torch.save(model.state_dict(), ckpt_dir / f"{fam}.pt")
        model.eval()

        pr_1 = evaluate_pure_random_track(
            model,
            pr_ds,
            batch_size=3,
            precision="fp32",
            max_eval_sequences=8,
            mlm_num_draws=1,
            eval_seed=20261207,
        )
        # Note: fixture has 16 unseen_family rows (8 families x 2 homologs).
        # With max_eval_sequences=8, strided v_uf has only 1 row per family, so homolog retrieval
        # ONLY finds a valid homolog iff uf_bank uses the FULL 16-row unseen_family split!
        syn_1 = evaluate_synthetic_arena_milestone(
            model,
            store,
            suite,
            epoch=2,
            m_families=16,
            max_eval_sequences=8,
            batch_size=3,
            precision="fp32",
            mlm_num_draws=1,
            flow_steps=4,
            eval_seed=20261207,
        )
        if spec.supports_homolog_conditioning:
            assert syn_1["b_ext_homolog_cal"] is not None
            # Confirm full uf_bank actually supplied homologs (non-zero logits difference vs pure_seq)!
            assert abs(float(syn_1["H_homolog_cal"]) - float(syn_1["H_unseen_fold_cal"])) > 1e-6, (
                f"uf_bank failed to retrieve unseen-family homologs on strided view for {fam}"
            )
        ws1_results[fam] = {"pure_random": pr_1, "synthetic": syn_1}

    ws2_out = tmp_path / "ws2_results.json"
    port = _find_free_port()
    mp.spawn(
        _gloo_ddp_eval_worker,
        args=(2, port, str(ckpt_dir), str(syn_dir), str(ws2_out)),
        nprocs=2,
        join=True,
    )
    ws2_results = json.loads(ws2_out.read_text(encoding="utf-8"))

    checked_syn_keys = (
        "H_train",
        "H_unseen_homolog",
        "H_unseen_fold",
        "H_unseen_fold_cal",
        "Delta_cal",
        "delta_h_univ_cal",
        "delta_h_spec",
        "b_ext_primary_cal",
        "ddg_seen_spearman",
        "ddg_unseen_spearman",
        "lr_contact_p_at_l",
        "final_burial_r2",
        "erasure_drop",
        "final_hop3_acc",
    )
    for fam in ALL_ACTIVE_ARENA_FAMILIES:
        r1_pr = ws1_results[fam]["pure_random"]
        r2_pr = ws2_results[fam]["pure_random"]
        assert abs(r1_pr["H_train_bits_per_res"] - r2_pr["H_train_bits_per_res"]) < 1e-5, fam

        r1_syn = ws1_results[fam]["synthetic"]
        r2_syn = ws2_results[fam]["synthetic"]
        for k in checked_syn_keys:
            assert abs(float(r1_syn[k]) - float(r2_syn[k])) < 1e-5, f"{fam} mismatch on {k}: {r1_syn[k]} vs {r2_syn[k]}"
        if r1_syn["flow_pairwise_dist_r2"] is not None:
            assert abs(float(r1_syn["flow_pairwise_dist_r2"]) - float(r2_syn["flow_pairwise_dist_r2"])) < 1e-5


def test_hill_curve_fit_and_end_to_end_queue_and_summary_cli(tmp_path: Path) -> None:
    """Verify Hill `c_inf / E_mem` recovery, Step-1 Round-2 queue CLI draining, and `summarize_step1_arena.py`."""
    epochs = [10.0, 30.0, 80.0, 160.0, 320.0, 640.0, 1280.0]
    true_c_inf, true_e50, true_gamma = 0.84, 150.0, 1.8
    c_vals = [true_c_inf * (e ** true_gamma) / (true_e50 ** true_gamma + e ** true_gamma) for e in epochs]
    fit = fit_hill_saturation_curve(epochs, c_vals)
    assert fit["hill_r2"] > 0.999
    assert abs(fit["c_inf_per_p_total"] - true_c_inf) < 0.02
    expected_emem = true_e50 * ((0.05 / 0.95) ** (1.0 / true_gamma))
    assert abs(fit["e_mem_epochs"] - expected_emem) / expected_emem < 0.03

    # Build canonical Step-1 Flash-2 queue JSON via CLI
    full_q_path = tmp_path / "canonical_step1_queue.json"
    assert run_arena_cli(["--build-queue-json", str(full_q_path)]) == 0
    full_q_doc = json.loads(full_q_path.read_text(encoding="utf-8"))
    # 9 deep-saturation 2M pure_random (5 SOTA + 4 Flash-2 ISD) + 10 synthetic 35M (5 SOTA + iso_active + 4 Flash-2 ISD) = 19 runs
    assert full_q_doc["n_runs"] == 19

    # Execute a tiny 4-run mini-queue (1 SOTA + 1 Flash-2 ISD across pure_random & synthetic) and summarize
    _build_mini_synthetic_pool_fixture(tmp_path)
    out_dir = tmp_path / "arena_out"
    mini_runs = []
    for fam in ("sota_hyplm_esmc", "isd_flash_trimodal_looped_engram_se3_flow"):
        toy = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=4, d_ff=128)
        mini_runs.append(
            {
                "run_id": f"mini_pr_{fam}",
                "pool_type": "pure_random",
                "model_spec": toy.to_dict(),
                "objective": "mlm_15",
                "epochs": 2,
                "milestone_epochs": [1, 2],
                "global_batch_size": 8,
                "micro_batch_size": 8,
                "pure_random_n_sequences": 8,
                "max_eval_sequences": 8,
                "precision": "fp32",
                "extra_tags": {"arch_label": fam, "calibration_tier": "deep_saturation"},
            }
        )
        mini_runs.append(
            {
                "run_id": f"mini_syn_{fam}",
                "pool_type": "synthetic",
                "model_spec": toy.to_dict(),
                "objective": "mlm_15",
                "epochs": 2,
                "milestone_epochs": [1, 2],
                "global_batch_size": 8,
                "micro_batch_size": 8,
                "d_tokens": 8 * 256,
                "m_families": 16,
                "max_eval_sequences": 8,
                "precision": "fp32",
                "extra_tags": {"arch_label": fam},
            }
        )

    mini_q_path = tmp_path / "mini_queue.json"
    mini_q_path.write_text(
        json.dumps({"schema": "panmodal_arena_queue", "n_runs": len(mini_runs), "runs": mini_runs}),
        encoding="utf-8",
    )

    assert (
        run_arena_cli(
            [
                "--queue-json",
                str(mini_q_path),
                "--output-dir",
                str(out_dir),
                "--pool-dir",
                str(tmp_path),
                "--device",
                "cpu",
                "--single-gpu",
            ]
        )
        == 0
    )

    summary_path = out_dir / "s3_5_step1_arena_summary.json"
    assert summarize_arena_cli(["--output-dir", str(out_dir), "--summary-json", str(summary_path)]) == 0
    assert summary_path.is_file()
    assert summary_path.with_name("s3_5_step1_arena_summary.json.sha256").is_file()

    s_doc = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s_doc["schema"] == ARENA_SUMMARY_SCHEMA
    assert s_doc["counts"]["n_total_receipts"] == 4
    assert len(s_doc["overall_leaderboard"]) == 2
    assert "delta_h_univ_cal" in s_doc["isd_vs_sota_head_to_head"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
