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
    ALL_ARENA_FAMILIES,
    ARENA_SUMMARY_SCHEMA,
    ISD_CANDIDATE_FAMILIES,
    PanModalArenaModel,
    SOTA_GATEKEEPER_FAMILIES,
    build_arena_optimizer,
    build_canonical_se3_flow_targets,
    build_toy_arena_spec,
    compute_arena_training_loss,
    count_arena_parameters,
    evaluate_pure_random_track,
    evaluate_synthetic_arena_milestone,
    exact_arena_param_breakdown,
    fit_hill_saturation_curve,
    resolve_step_objective_phase,
    solve_arena_scale,
)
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
    """Every architecture across `2m / 8m / 35m / 150m` matches `target_p_total` within ±3%."""
    assert len(SOTA_GATEKEEPER_FAMILIES) == 5
    assert len(ISD_CANDIDATE_FAMILIES) == 5
    assert len(ALL_ARENA_FAMILIES) == 10

    for tier, target in (("2m", 2_000_000), ("8m", 8_000_000), ("35m", 35_000_000), ("150m", 150_000_000)):
        for fam in ALL_ARENA_FAMILIES:
            spec = solve_arena_scale(fam, tier)
            assert spec.d_model % 32 == 0
            assert spec.n_heads % 2 == 0
            brk = exact_arena_param_breakdown(spec)
            rel_err = abs(brk["P_total"] - target) / float(target)
            assert rel_err <= 0.03, f"{fam} @ {tier}: P_total={brk['P_total']} ({rel_err:.2%})"
            if fam == "isd_compact_engram_se3_flow":
                eng_frac = brk["P_engram_tables"] / float(brk["P_total"])
                assert 0.14 <= eng_frac <= 0.22

    iso_act = solve_arena_scale("sota_aido_moe", "35m_iso_active")
    brk_iso = exact_arena_param_breakdown(iso_act)
    assert abs(brk_iso["P_active"] - 35_000_000) / 35_000_000.0 <= 0.03
    assert brk_iso["P_total"] > brk_iso["P_active"] * 2


def test_struct_mask_zero_equivalence_and_se3_invariance_all_10_models() -> None:
    """Verify exact live param counts, `0%`-coord == `struct_mask=0` equality, zero drop leakage, and SE(3) invariance."""
    torch.manual_seed(2026)
    bsz, seq_len = 2, 32
    seq = torch.randint(0, 20, (bsz, seq_len))
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    xyz = torch.randn(bsz, seq_len, 3) * 7.5
    loc = torch.randn(bsz, seq_len, 3)
    z1 = torch.randint(0, 20, (bsz, seq_len))
    hom = torch.randint(0, 20, (bsz, 4, seq_len))
    hom_v_zero = torch.zeros((bsz, 4), dtype=torch.bool)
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

        if spec.is_isd_candidate:
            # 1) Rigid-motion SE(3) invariance
            out_3d = model(seq, valid, coords_xyz=xyz, local_geom=loc)
            out_3d_se3 = model(seq, valid, coords_xyz=xyz_se3, local_geom=loc)
            assert torch.allclose(out_3d.aa_logits, out_3d_se3.aa_logits, atol=1e-4)

            # 2) Zero coordinate leakage from dropped residue positions
            part_sm = torch.ones((bsz, seq_len), dtype=torch.bool)
            part_sm[:, 10:20] = False
            xyz_corrupted = xyz.clone()
            xyz_corrupted[:, 10:20, :] += 5000.0
            o_clean = model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=part_sm)
            o_corr = model(seq, valid, coords_xyz=xyz_corrupted, local_geom=loc, struct_mask=part_sm)
            assert torch.equal(o_clean.aa_logits, o_corr.aa_logits), f"Dropped residue leaked into reader on {fam}"


def test_one_step_hybrid_muon_training_all_10_architectures() -> None:
    """Test forward/backward + 1-step Muon+AdamW update across ALL 10 architectures and two-stage schedule."""
    assert resolve_step_objective_phase(8, 10, objective="two_stage", two_stage_mlm_fraction=0.80) == "mlm_15"
    assert resolve_step_objective_phase(9, 10, objective="two_stage", two_stage_mlm_fraction=0.80) == "mdm"

    torch.manual_seed(99)
    bsz, seq_len = 3, 32
    tgt = torch.randint(0, 20, (bsz, seq_len))
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    valid[-1, 24:] = False
    xyz = torch.randn(bsz, seq_len, 3) * 6.0
    loc = torch.randn(bsz, seq_len, 3)
    z1 = torch.randint(0, 20, (bsz, seq_len))
    hom = torch.randint(0, 20, (bsz, 4, seq_len))
    hom_v = torch.ones((bsz, 4), dtype=torch.bool)

    for idx, fam in enumerate(ALL_ARENA_FAMILIES):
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

        phase = "mdm" if (idx % 2 == 1) else "mlm_15"
        before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
        opt.zero_grad(set_to_none=True)
        loss, metrics = compute_arena_training_loss(
            model,
            targets_aa=tgt,
            valid_mask=valid,
            phase=phase,
            coords_xyz=xyz,
            local_geom=loc,
            z1_targets=z1,
            homolog_ids=hom,
            homolog_valid=hom_v,
            precision="fp32",
            is_distributed=True,
        )
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        after = [p.detach() for p in model.parameters() if p.requires_grad]
        n_changed = sum(1 for b, a in zip(before, after) if not torch.equal(b, a))
        assert n_changed > 0, f"No parameters updated on {fam}"
        assert metrics["loss_total"] > 0.0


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
        for fam in ALL_ARENA_FAMILIES:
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


def test_world_size_1_vs_2_gloo_ddp_eval_equivalence_all_10_architectures(tmp_path: Path) -> None:
    """Verify `world_size=1` vs `world_size=2` Gloo DDP evaluation equivalence across ALL 10 architectures."""
    syn_dir = _build_mini_synthetic_pool_fixture(tmp_path)
    ckpt_dir = tmp_path / "init_weights"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    pr_ds = PureRandomMultiTrackDataset(n_sequences=8, mode="single", pool_dir=None)
    store = SyntheticPoolStore(pool_dir=syn_dir, mmap=False)
    suite = SyntheticEvalSuite(pool_dir=syn_dir)

    ws1_results: dict[str, Any] = {}
    for idx, fam in enumerate(ALL_ARENA_FAMILIES):
        torch.manual_seed(700 + idx)
        spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=4, d_ff=128)
        model = PanModalArenaModel(spec)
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
    for fam in ALL_ARENA_FAMILIES:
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
    """Verify Hill `c_inf / E_mem` recovery, Step-1 queue CLI draining with leases, and `summarize_step1_arena.py`."""
    epochs = [10.0, 30.0, 80.0, 160.0, 320.0, 640.0, 1280.0]
    true_c_inf, true_e50, true_gamma = 0.84, 150.0, 1.8
    c_vals = [true_c_inf * (e ** true_gamma) / (true_e50 ** true_gamma + e ** true_gamma) for e in epochs]
    fit = fit_hill_saturation_curve(epochs, c_vals)
    assert fit["hill_r2"] > 0.999
    assert abs(fit["c_inf_per_p_total"] - true_c_inf) < 0.02
    expected_emem = true_e50 * ((0.05 / 0.95) ** (1.0 / true_gamma))
    assert abs(fit["e_mem_epochs"] - expected_emem) / expected_emem < 0.03

    # Build canonical Step-1 queue JSON via CLI
    full_q_path = tmp_path / "canonical_step1_queue.json"
    assert run_arena_cli(["--build-queue-json", str(full_q_path)]) == 0
    full_q_doc = json.loads(full_q_path.read_text(encoding="utf-8"))
    # 2 scales * 10 pure_random + 11 synthetic (5 SOTA + iso_active + 5 ISD) = 31 runs
    assert full_q_doc["n_runs"] == 31

    # Execute a tiny 4-run mini-queue (1 SOTA + 1 ISD across pure_random & synthetic) and summarize
    _build_mini_synthetic_pool_fixture(tmp_path)
    out_dir = tmp_path / "arena_out"
    mini_runs = []
    for fam in ("sota_hyplm_esmc", "isd_diff_pair_looped_se3_flow"):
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
                "extra_tags": {"arch_label": fam},
            }
        )
        mini_runs.append(
            {
                "run_id": f"mini_syn_{fam}",
                "pool_type": "synthetic",
                "model_spec": toy.to_dict(),
                "objective": "two_stage" if fam.startswith("isd_") else "mlm_15",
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
