"""CPU-only unit and multi-process Gloo DDP equivalence tests for the Pan-Modal Architecture Arena."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.run_panmodal_arena import main as run_arena_cli  # noqa: E402
from scripts.panmodal_arena.summarize_panmodal_arena import (  # noqa: E402
    main as summarize_arena_cli,
    summarize_arena_receipts,
)
from src.infosd.panmodal_arena import (  # noqa: E402
    ACTIVE_ISD_CANDIDATE_FAMILIES,
    ALL_ACTIVE_ARENA_FAMILIES,
    ALL_ARENA_FAMILIES,
    ARENA_RUN_RECEIPT_SCHEMA,
    ARENA_SUMMARY_SCHEMA,
    AuxLossFreeBatchedMoEFFN,
    CHAMPION_ATTNRES_BLOCKS,
    CHAMPION_ISD_CANDIDATE_FAMILIES,
    ISD_CANDIDATE_FAMILIES,
    PRUNED_ISD_CANDIDATE_FAMILIES,
    ROUND2_FLASH_ISD_CANDIDATE_FAMILIES,
    ROUND3_BIFURCATED_ISD_CANDIDATE_FAMILIES,
    ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES,
    PanModalArenaModel,
    SE3ContinuousReader,
    SE3FlashFlowHead,
    SE3FlashKNNReader,
    SE3FlowFormerHead,
    SOTA_GATEKEEPER_FAMILIES,
    build_arena_optimizer,
    build_canonical_se3_flow_targets,
    build_dual_pool_arena_queue_specs,
    build_toy_arena_spec,
    compute_arena_training_loss,
    count_arena_parameters,
    default_arena_objective_for_family,
    evaluate_pure_random_track,
    evaluate_synthetic_arena_milestone,
    exact_arena_param_breakdown,
    fit_hill_saturation_curve,
    resolve_champion_cross_homolog_layers,
    resolve_champion_macro_block_ends,
    resolve_step_objective_phase,
    sample_masked_sequence_batch,
    solve_arena_scale,
)
from src.infosd.panmodal_arena.models import (  # noqa: E402
    BatchedSparseTop2MoEFFN,
    SparseTop2MoEFFN,
)
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES,
    MASK_AA_ID,
    PAD_AA_ID,
)
from src.infosd.provenance import canonical_config_snapshot_and_sha256  # noqa: E402
from src.infosd.synthetic_pool.dataset import PureRandomMultiTrackDataset, SyntheticPoolStore  # noqa: E402
from src.infosd.synthetic_pool.evaluation import SyntheticEvalSuite  # noqa: E402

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
    """Every active & legacy architecture across `2m / 8m / 35m / 150m` matches `target_p_total` within tolerance."""
    assert len(SOTA_GATEKEEPER_FAMILIES) == 5
    assert len(ACTIVE_ISD_CANDIDATE_FAMILIES) == 2
    assert CHAMPION_ISD_CANDIDATE_FAMILIES == (
        "isd_champion_moe_attnres_se3",
        "isd_champion_moe_engram_attnres_se3",
    )
    assert ACTIVE_ISD_CANDIDATE_FAMILIES == CHAMPION_ISD_CANDIDATE_FAMILIES
    assert ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES == (
        "isd_bifurcated_cd_trimodal_flash_se3_flow",
        "isd_bifurcated_cd_trimodal_looped_engram_se3_flow",
    )
    assert ROUND3_BIFURCATED_ISD_CANDIDATE_FAMILIES == (
        "isd_bifurcated_flash_se3_flow",
        "isd_bifurcated_trimodal_flash_se3_flow",
        "isd_bifurcated_trimodal_looped_engram_se3_flow",
    )
    assert ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES == (
        ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES + ROUND3_BIFURCATED_ISD_CANDIDATE_FAMILIES
    )
    assert len(ROUND2_FLASH_ISD_CANDIDATE_FAMILIES) == 4
    assert all(f in PRUNED_ISD_CANDIDATE_FAMILIES for f in ROUND2_FLASH_ISD_CANDIDATE_FAMILIES)
    assert all(f in PRUNED_ISD_CANDIDATE_FAMILIES for f in ROUND3_BIFURCATED_ISD_CANDIDATE_FAMILIES)
    assert all(f in PRUNED_ISD_CANDIDATE_FAMILIES for f in ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES)
    assert ISD_CANDIDATE_FAMILIES == ACTIVE_ISD_CANDIDATE_FAMILIES
    assert len(ALL_ACTIVE_ARENA_FAMILIES) == 7
    assert len(PRUNED_ISD_CANDIDATE_FAMILIES) == 16
    assert len(ALL_ARENA_FAMILIES) == 23

    for fam in CHAMPION_ISD_CANDIDATE_FAMILIES + ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES + ROUND2_FLASH_ISD_CANDIDATE_FAMILIES:
        assert default_arena_objective_for_family(fam, pool_type="synthetic") == "mlm_15"
        assert default_arena_objective_for_family(fam, pool_type="natural") == "mlm_15"

    # Historical SOTA Gatekeeper dual-pool SHA-256 hashes MUST remain 100% unchanged for existing receipt reuse
    expected_sota_hashes = {
        "step1_purerand_2m_sat3600_sota_hyplm_esmc_mlm_15": "36079ea91a3c0b86971894618aee674f18fe070cfac7ba5ccd9807b0bf23b460",
        "step1_purerand_2m_sat3600_sota_aido_moe_mlm_15": "13957221e456040500194854727f47a3ecb0eddb84d6d867bc4db1a37989d35f",
        "step1_purerand_2m_sat3600_sota_prosst_saprot_mlm_15": "a8b060db7e66f012d8202f3f5037df5f2ab6bd0a6ff9c2bcd28f3312d5fe5924",
        "step1_purerand_2m_sat3600_sota_dplm2_esm3_mlm_15": "0fb76f53063a5495e3db8872fb23f57c8be9359dcf879a231ebdb3877d023402",
        "step1_purerand_2m_sat3600_sota_profluent_e1_mlm_15": "83e22db9c573f56fcd5b9c5e81b17a7b95f6d773947182f0c337844287dda622",
        "step1_syn100m_35m_sota_hyplm_esmc_mlm_15": "08205b08709317ae5befbc46d740855d0eff62de4f17f0082351f47463777ee4",
        "step1_syn100m_35m_sota_aido_moe_mlm_15": "88daec1f97b25bffbbf15f8d7f511f6881ea7b8b297d29257b5572ec67f794d3",
        "step1_syn100m_35m_sota_prosst_saprot_mlm_15": "5205ba532a455a2801e6b82575e4fc4f3d970137d6e09a86618c239ae8cc6c2a",
        "step1_syn100m_35m_sota_dplm2_esm3_two_stage": "e7da8cb78c896ae9131da8cb4fb5a13783745042ec0a6c706b7e9ffdb9f32369",
        "step1_syn100m_35m_sota_profluent_e1_mlm_15": "dc442a08d1bffe4fdad26143fecdcecd1465b76a8505ed253db1af8a6a371770",
        "step1_syn100m_35m_iso_active_sota_aido_moe_iso_active_mlm_15": "890e5cf67362d03f77542f32a9641ead63f1065ad904732425e7c4187158a096",
    }
    dual_pool_q = build_dual_pool_arena_queue_specs()
    assert len({r.run_id for r in dual_pool_q}) == len(dual_pool_q) == 15
    for r in dual_pool_q:
        if r.model_spec.arch_family in SOTA_GATEKEEPER_FAMILIES:
            _, cfg_sha = canonical_config_snapshot_and_sha256(r)
            assert cfg_sha == expected_sota_hashes[r.run_id]
        elif r.model_spec.arch_family == "isd_champion_moe_engram_attnres_se3":
            assert r.engram_weight_decay == pytest.approx(0.01)

    for tier, target in (("2m", 2_000_000), ("8m", 8_000_000), ("35m", 35_000_000), ("150m", 150_000_000)):
        for fam in ALL_ARENA_FAMILIES:
            spec = solve_arena_scale(fam, tier)
            assert spec.d_model % 32 == 0
            assert spec.n_heads % 2 == 0
            brk = exact_arena_param_breakdown(spec)
            rel_err = abs(brk["P_total"] - target) / float(target)
            if fam in CHAMPION_ISD_CANDIDATE_FAMILIES:
                tol_c = 0.006 if tier == "35m" else 0.02
                assert rel_err <= tol_c, f"{fam} @ {tier}: P_total={brk['P_total']} ({rel_err:.3%} > {tol_c:.1%})"
                assert spec.lambda_flow == pytest.approx(0.0)
                assert spec.lambda_contact == pytest.approx(0.05)
                assert spec.lambda_burial == pytest.approx(0.03)
                assert spec.lambda_final_burial == pytest.approx(0.02)
                if tier == "35m":
                    assert spec.d_model in (448, 512)
                    assert 12 <= spec.n_layers <= 16
            elif fam in ALL_BIFURCATED_ISD_CANDIDATE_FAMILIES:
                assert rel_err <= 0.005, f"{fam} @ {tier}: P_total={brk['P_total']} ({rel_err:.3%} > 0.5%)"
                assert spec.lambda_flow == pytest.approx(0.12)
                assert spec.lambda_contact == pytest.approx(0.05)
                assert spec.lambda_burial == pytest.approx(0.03)
                assert spec.lambda_final_burial == pytest.approx(0.02)
                if tier in ("35m", "150m"):
                    assert spec.d_model >= 448, f"{fam} @ {tier} d_model={spec.d_model} < 448"
                if tier == "35m":
                    assert 13 <= spec.n_layers <= 15
            else:
                assert rel_err <= 0.03, f"{fam} @ {tier}: P_total={brk['P_total']} ({rel_err:.2%})"

            if fam in (
                "isd_bifurcated_cd_trimodal_looped_engram_se3_flow",
                "isd_bifurcated_trimodal_looped_engram_se3_flow",
            ):
                eng_frac = brk["P_engram_tables"] / float(brk["P_total"])
                act_frac = brk["P_active"] / float(brk["P_total"])
                assert 0.09 <= eng_frac <= 0.11, f"{fam} @ {tier} engram_frac={eng_frac:.3f}"
                assert act_frac >= 0.89, f"{fam} @ {tier} act_frac={act_frac:.3f}"
            elif fam in (
                "isd_flash_looped_engram_se3_flow",
                "isd_flash_trimodal_looped_engram_se3_flow",
                "isd_engram_looped_gated_se3_flowformer",
            ):
                eng_frac = brk["P_engram_tables"] / float(brk["P_total"])
                assert 0.13 <= eng_frac <= 0.17, f"{fam} engram_frac={eng_frac:.3f}"
            elif fam == "isd_compact_engram_se3_flow":
                eng_frac = brk["P_engram_tables"] / float(brk["P_total"])
                assert 0.14 <= eng_frac <= 0.22
            if (
                fam
                in (
                    "isd_bifurcated_cd_trimodal_flash_se3_flow",
                    "isd_bifurcated_flash_se3_flow",
                    "isd_bifurcated_trimodal_flash_se3_flow",
                    "isd_flash_se3_knn_flow",
                    "isd_flash_trimodal_se3_flow",
                    "isd_looped_gated_se3_flowformer",
                )
                and tier in ("35m", "150m")
            ):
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

        elif spec.is_champion_fusion_isd_candidate:
            assert model.flow_head is None
            assert isinstance(model.se3_reader, SE3FlashKNNReader)
            assert model.attnres_queries is not None and model.attnres_gates is not None
            assert model.mid_highway_gate is None
            assert model._compose_sdpa_bias(valid, None, torch.float32) is None

            out_3d_init = model(seq, valid, coords_xyz=xyz, local_geom=loc)
            assert torch.allclose(out_pure.aa_logits, out_3d_init.aa_logits, atol=1e-6)
            out_hom_init = model(seq, valid, homolog_ids=hom, homolog_valid=hom_v_all)
            assert torch.equal(out_pure.aa_logits, out_hom_init.aa_logits)

            with torch.no_grad():
                model.se3_reader.se3_node_gate.fill_(0.35)
                for knn_blk in model.se3_reader.knn_mp_layers:
                    knn_blk.w_knn_out.weight.normal_(0.0, 0.05)

            out_opened = model(seq, valid, coords_xyz=xyz, local_geom=loc)
            assert not torch.allclose(out_pure.aa_logits, out_opened.aa_logits)
            out_sm0_opened = model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=zero_sm)
            assert torch.equal(out_pure.aa_logits, out_sm0_opened.aa_logits)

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
        if fam in ("isd_champion_moe_engram_attnres_se3", "isd_bifurcated_cd_trimodal_looped_engram_se3_flow"):
            assert opt_meta["eff_engram_lr"] == pytest.approx(1.5e-3)
            assert opt_meta["eff_engram_weight_decay"] == pytest.approx(0.01)

        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        opt.zero_grad(set_to_none=True)
        use_pre_sampled = spec.uses_flash_cross_homolog and not (
            spec.is_bifurcated_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate
        )
        loss, metrics = compute_arena_training_loss(
            model,
            targets_aa=tgt,
            valid_mask=valid,
            phase="mlm_15",
            coords_xyz=xyz,
            local_geom=loc,
            z1_targets=z1,
            homolog_ids=hom[:, :2, :] if use_pre_sampled else hom,
            homolog_valid=hom_v[:, :2] if use_pre_sampled else hom_v,
            homolog_pre_sampled=use_pre_sampled,
            precision="fp32",
            is_distributed=True,
        )
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.step_moe_router_biases(sync_ddp=False)

        n_changed = sum(
            1 for n, p in model.named_parameters() if p.requires_grad and not torch.equal(before[n], p.detach())
        )
        assert n_changed > 0, f"No parameters updated on {fam}"
        assert metrics["loss_total"] > 0.0
        if spec.is_champion_fusion_isd_candidate:
            assert model.flow_head is None
            assert isinstance(model.se3_reader, SE3FlashKNNReader)
            assert not torch.all(model.se3_reader.se3_node_gate == 0.0), f"se3_node_gate stuck at 0 on {fam}"
            assert any(
                not torch.all(kb.w_knn_out.weight == 0.0) for kb in model.se3_reader.knn_mp_layers
            ), f"w_knn_out stuck at 0 on {fam}"
            assert metrics["loss_flow"] == 0.0
            assert metrics["loss_moe_aux"] > 0.0
            assert metrics["loss_contact"] > 0.0
            assert metrics["loss_burial"] > 0.0
            assert metrics["loss_final_burial"] > 0.0
            assert model.final_burial_head is not None
            assert not torch.equal(
                before["final_burial_head.weight"], model.final_burial_head.weight.detach()
            )
            assert model.cross_homolog_layers is not None
            assert any(not torch.all(xl.gate == 0.0) for xl in model.cross_homolog_layers)
        elif spec.is_flash2_isd_candidate:
            assert isinstance(model.se3_reader, SE3FlashKNNReader)
            assert not torch.all(model.se3_reader.se3_node_gate == 0.0), f"se3_node_gate stuck at 0 on {fam}"
            assert any(
                not torch.all(kb.w_knn_out.weight == 0.0) for kb in model.se3_reader.knn_mp_layers
            ), f"w_knn_out stuck at 0 on {fam}"
            assert metrics["loss_flow"] > 0.0, f"SE3FlashFlowHead loss did not activate on {fam}"
            assert metrics["loss_contact"] > 0.0, f"BiophysicalAuxHead contact loss did not activate on {fam}"
            if spec.is_bifurcated_flash2_isd_candidate:
                assert metrics["loss_final_burial"] > 0.0, f"final_burial_head loss did not activate on {fam}"
                assert model.final_burial_head is not None
                assert not torch.equal(
                    before["final_burial_head.weight"], model.final_burial_head.weight.detach()
                )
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
        if spec.is_flash2_isd_candidate or spec.is_champion_fusion_isd_candidate:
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
        "delta_h_shared_cal",
        "delta_h_family",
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
    """Verify Hill `c_inf / E_mem` recovery, dual-pool queue CLI draining, and `summarize_panmodal_arena.py`."""
    epochs = [10.0, 30.0, 80.0, 160.0, 320.0, 640.0, 1280.0]
    true_c_inf, true_e50, true_gamma = 0.84, 150.0, 1.8
    c_vals = [true_c_inf * (e ** true_gamma) / (true_e50 ** true_gamma + e ** true_gamma) for e in epochs]
    fit = fit_hill_saturation_curve(epochs, c_vals)
    assert fit["hill_r2"] > 0.999
    assert abs(fit["c_inf_per_p_total"] - true_c_inf) < 0.02
    expected_emem = true_e50 * ((0.05 / 0.95) ** (1.0 / true_gamma))
    assert abs(fit["e_mem_epochs"] - expected_emem) / expected_emem < 0.03

    # Build canonical dual-pool Cooldown-Annealed Bifurcated Flash-2 Finalist queue JSON via CLI
    full_q_path = tmp_path / "canonical_dual_pool_queue.json"
    assert run_arena_cli(["--build-queue-json", str(full_q_path)]) == 0
    full_q_doc = json.loads(full_q_path.read_text(encoding="utf-8"))
    # 7 deep-saturation 2M pure_random (5 SOTA + 2 CD Bifurcated ISD) + 8 synthetic 35M (5 SOTA + iso_active + 2 CD Bifurcated ISD) = 15 runs
    assert full_q_doc["n_runs"] == 15

    # Execute a mini-queue (1 SOTA + 1 Champion Fusion ISD Finalist across pure_random & synthetic) and summarize
    _build_mini_synthetic_pool_fixture(tmp_path)
    out_dir = tmp_path / "arena_out"
    mini_runs = []
    for fam in ("sota_hyplm_esmc", "isd_champion_moe_engram_attnres_se3"):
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
    assert "delta_h_shared_cal" in s_doc["isd_vs_sota_head_to_head"]


def test_round3_bifurcated_gradients_per_row_homologs_thermal_jitter_and_summarizer() -> None:
    """Verify Round-3 bifurcated gradient isolation, per-row 0-homolog zeroing, thermal jitter, & summarizer."""
    torch.manual_seed(202612)
    bsz, seq_len = 6, 32
    seq = torch.randint(0, 20, (bsz, seq_len))
    seq[:, 4:7] = MASK_AA_ID
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    xyz = torch.randn(bsz, seq_len, 3) * 6.5
    ncaco = xyz.unsqueeze(2) + torch.tensor(
        [[[-1.4, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.2, 0.0]]],
        dtype=torch.float32,
    )
    loc = torch.randn(bsz, seq_len, 3)
    hom = torch.randint(0, 20, (bsz, 4, seq_len))
    hom[:, :, -4:] = PAD_AA_ID

    # Mixed homolog validity: rows 0, 2, 4 have 0 homologs; rows 1, 3, 5 have 1, 2, 4 homologs
    hom_v_mixed = torch.zeros((bsz, 4), dtype=torch.bool)
    hom_v_mixed[1, :1] = True
    hom_v_mixed[3, :2] = True
    hom_v_mixed[5, :4] = True

    sm_mixed_3d = torch.zeros((bsz, seq_len), dtype=torch.bool)
    sm_mixed_3d[3:, :] = True  # rows 0..2 are 0%-coord pure-seq; rows 3..5 are 100%-coord
    sm_full_3d = torch.ones((bsz, seq_len), dtype=torch.bool)

    for fam in ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES:
        spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=6, d_ff=128)
        model = PanModalArenaModel(spec)
        assert isinstance(model.flow_head, SE3FlashFlowHead)
        assert len(model.flow_head.blocks) == 1
        assert model.flow_head.dropout == pytest.approx(0.10)
        assert model.mid_norm is not None
        assert model.final_burial_head is not None
        assert model.mid_highway_gate is not None
        assert torch.allclose(model.mid_highway_gate, torch.full_like(model.mid_highway_gate, 0.15))

        # 1) Bifurcated flow_head & aux_head gradient isolation:
        #    `flow_head` and `aux_head` contact loss give 0.0 gradient into `out.h_final` and upper readout blocks,
        #    while giving non-zero gradient into `out.h_mid`!
        model.train()
        model.zero_grad(set_to_none=True)
        out_tr = model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=sm_mixed_3d)
        assert out_tr.h_mid is not None
        assert out_tr.has_gt_3d is not None and out_tr.active_3d_input is not None
        out_tr.h_mid.retain_grad()
        out_tr.h_final.retain_grad()

        h_flow_train = model.get_flow_conditioning(out_tr, for_training=True)
        h_flow_eval = model.get_flow_conditioning(out_tr, for_training=False)
        assert torch.allclose(h_flow_train, h_flow_eval, atol=1e-7)

        assert model.aux_head is not None
        cf_det = model.aux_head.extract_contact_factors(model.get_aux_conditioning(out_tr).detach())
        flow_loss, flow_val = model.flow_head.compute_loss(
            h_flow_train,
            xyz,
            has_gt_3d=out_tr.has_gt_3d,
            active_3d_input=out_tr.active_3d_input,
            contact_factors=cf_det,
        )
        assert flow_val > 0.0
        flow_loss.backward()

        assert out_tr.h_final.grad is None or float(out_tr.h_final.grad.abs().max().item()) == 0.0, (
            f"flow_head leaked gradient into h_final on {fam}"
        )
        assert out_tr.h_mid.grad is not None and float(out_tr.h_mid.grad.abs().sum().item()) > 0.0, (
            f"flow_head failed to deliver 0.05x gradient to h_mid on {fam}"
        )
        # Upper readout block (blocks[-1]) must receive 0.0 gradient from flow_loss alone
        for p_top in model.blocks[-1].parameters():
            assert p_top.grad is None or float(p_top.grad.abs().max().item()) == 0.0

        # Check aux_head contact loss isolation (`0.0` gradient into `h_final`, non-zero into `h_mid`)
        model.zero_grad(set_to_none=True)
        out_aux = model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=sm_mixed_3d)
        assert out_aux.h_mid is not None and out_aux.has_gt_3d is not None and out_aux.active_3d_input is not None
        out_aux.h_mid.retain_grad()
        out_aux.h_final.retain_grad()
        c_loss, b_mid, b_fin, _ = model.aux_head.compute_bifurcated_loss(
            out_aux.h_mid,
            out_aux.h_final,
            model.final_burial_head,
            xyz,
            out_aux.has_gt_3d,
            supervise_res_mask=(~out_aux.active_3d_input),
            long_range_emphasis=True,
        )
        assert float(b_mid.item()) > 0.0 and float(b_fin.item()) > 0.0
        c_loss.backward()
        assert out_aux.h_final.grad is None or float(out_aux.h_final.grad.abs().max().item()) == 0.0
        assert out_aux.h_mid.grad is not None and float(out_aux.h_mid.grad.abs().sum().item()) > 0.0

        # 2) Thermal jitter: exact 0.0 A deterministic in `eval()`, non-zero thermal jitter in `train()`
        assert isinstance(model.se3_reader, SE3FlashKNNReader)
        with torch.no_grad():
            model.se3_reader.se3_node_gate.fill_(0.4)
            for kb in model.se3_reader.knn_mp_layers:
                kb.w_knn_out.weight.normal_(0.0, 0.05)

        model.eval()
        o_ev1 = model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=sm_full_3d)
        o_ev2 = model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=sm_full_3d)
        assert torch.equal(o_ev1.aa_logits, o_ev2.aa_logits), f"Non-deterministic eval() on {fam}"
        o_ev_nc1 = model(seq, valid, coords_ncaco=ncaco, local_geom=loc, struct_mask=sm_full_3d)
        o_ev_nc2 = model(seq, valid, coords_ncaco=ncaco, local_geom=loc, struct_mask=sm_full_3d)
        assert torch.equal(o_ev_nc1.aa_logits, o_ev_nc2.aa_logits)

        model.train()
        n_tr1, pk1, _, _ = model.se3_reader(valid_mask=valid, coords_xyz=xyz, local_geom=loc, struct_mask=sm_full_3d)
        n_tr2, pk2, _, _ = model.se3_reader(valid_mask=valid, coords_xyz=xyz, local_geom=loc, struct_mask=sm_full_3d)
        assert n_tr1 is not None and n_tr2 is not None and pk1 is not None and pk2 is not None
        assert not torch.allclose(n_tr1, n_tr2), f"Thermal jitter did not activate in train() on {fam}"
        assert not torch.allclose(pk1.knn_edge_feat, pk2.knn_edge_feat)
        n_nc1, _, _, _ = model.se3_reader(valid_mask=valid, coords_ncaco=ncaco, struct_mask=sm_full_3d)
        n_nc2, _, _, _ = model.se3_reader(valid_mask=valid, coords_ncaco=ncaco, struct_mask=sm_full_3d)
        assert n_nc1 is not None and n_nc2 is not None and not torch.allclose(n_nc1, n_nc2)

        # 3) Per-row homolog 0-homolog exact zeroing & 0 NaNs (both eval & train backward)
        if spec.uses_flash_cross_homolog:
            assert model.cross_homolog_layers is not None
            with torch.no_grad():
                for xl in model.cross_homolog_layers:
                    xl.o_proj.weight.normal_(0.0, 0.15)
                    xl.gate.fill_(0.75)

            model.eval()
            out_pure_sub = model(seq[[0, 2, 4]], valid[[0, 2, 4]])
            out_cond_all = model(seq, valid, homolog_ids=hom, homolog_valid=hom_v_mixed)
            assert torch.isfinite(out_cond_all.aa_logits).all()
            assert torch.allclose(out_cond_all.aa_logits[[0, 2, 4]], out_pure_sub.aa_logits, atol=1e-6), (
                f"0-homolog rows leaked non-zero cross-attention residual on {fam}"
            )
            out_pure_other = model(seq[[1, 3, 5]], valid[[1, 3, 5]])
            assert not torch.allclose(out_cond_all.aa_logits[[1, 3, 5]], out_pure_other.aa_logits, atol=1e-4)

            model.train()
            model.zero_grad(set_to_none=True)
            out_tr_hom = model(
                seq,
                valid,
                homolog_ids=hom,
                homolog_valid=torch.ones((bsz, 4), dtype=torch.bool),
                homolog_pre_sampled=False,
            )
            assert torch.isfinite(out_tr_hom.aa_logits).all()
            out_tr_hom.aa_logits.sum().backward()
            for p_name, p in model.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"NaN/Inf grad in {p_name} on {fam}"
            assert any(
                xl.gate.grad is not None and float(xl.gate.grad.abs().sum().item()) > 0.0
                for xl in model.cross_homolog_layers
            )

        # 4) CompactEngram 25% token masking + 0.15 output dropout in train(), exact determinism in eval()
        if spec.uses_engram:
            assert model.compact_engram is not None
            assert model.compact_engram.token_mask_prob == pytest.approx(0.25)
            assert model.compact_engram.output_dropout == pytest.approx(0.15)
            h_dummy = torch.randn(bsz, seq_len, spec.d_model)
            model.eval()
            e_ev1 = model.compact_engram(h_dummy, seq, valid)
            e_ev2 = model.compact_engram(h_dummy, seq, valid)
            assert torch.equal(e_ev1, e_ev2)
            model.train()
            e_tr1 = model.compact_engram(h_dummy, seq, valid)
            e_tr2 = model.compact_engram(h_dummy, seq, valid)
            assert not torch.allclose(e_tr1, e_tr2)

    # 5) `summarize_panmodal_arena.py` compatibility across ALL 3 new `isd_bifurcated_*` families
    #    (plus automatic exclusion of pruned `isd_flash_*` unless `include_pruned_candidates=True`)
    mock_receipts: list[dict[str, Any]] = []
    all_test_fams = ("sota_hyplm_esmc", *ACTIVE_ISD_CANDIDATE_FAMILIES, "isd_flash_trimodal_looped_engram_se3_flow")
    for idx, fam in enumerate(all_test_fams):
        is_sota = fam == "sota_hyplm_esmc"
        mock_receipts.append(
            {
                "schema": ARENA_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": f"pr_sat_{fam}",
                "pool_type": "pure_random",
                "parameter_counts": {"P_total": 2_000_000, "P_active": 2_000_000},
                "run_spec": {"epochs": 3600, "model_spec": {"arch_family": fam, "scale_tier": "2m"}},
                "milestones": [{"epoch": ep, "c_total_bpp": 0.75 * (ep / 3600.0)} for ep in (900, 1800, 2700, 3600)],
            }
        )
        fin = {
            "epoch": 24,
            "delta_h_univ_cal": 1.25 if is_sota else (1.33 + 0.01 * idx),
            "Delta_cal": 0.002,
            "lr_contact_p_at_l": 0.11 if is_sota else (0.14 + 0.005 * idx),
            "lr_contact_auroc": 0.76 if is_sota else 0.81,
            "final_burial_r2": 0.58 if is_sota else 0.65,
            "peak_burial_r2": 0.59 if is_sota else 0.66,
            "erasure_drop": 0.01,
            "ddg_unseen_spearman": 0.67 if is_sota else 0.70,
            "ddg_seen_spearman": 0.72 if is_sota else 0.75,
            "b_ext_3d_cal": None if is_sota else 0.085,
            "b_ext_homolog_cal": 0.24 if "trimodal" in fam else None,
            "flow_pairwise_dist_r2": None if is_sota else 0.36,
            "flow_kabsch_rmsd_angstrom": None if is_sota else 4.2,
        }
        mock_receipts.append(
            {
                "schema": ARENA_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": f"syn_35m_{fam}",
                "pool_type": "synthetic",
                "wall_sec": 120.0,
                "training_geometry": {"total_steps": 300, "effective_global_batch": 256},
                "parameter_counts": {"P_total": 35_000_000, "P_active": 35_000_000},
                "online_guardrail": {"max_delta_cal_observed": 0.002, "guardrail_violated": False},
                "run_spec": {"objective": "mlm_15", "model_spec": {"arch_family": fam, "scale_tier": "35m"}},
                "milestones": [fin],
                "final_milestone": fin,
            }
        )

    summary_active = summarize_arena_receipts(mock_receipts, include_pruned_candidates=False)
    assert summary_active["counts"]["expected_isd_families"] == list(ACTIVE_ISD_CANDIDATE_FAMILIES)
    assert summary_active["counts"]["n_pruned_candidate_receipts_excluded"] == 2
    by_lbl = {r["arch_label"]: r for r in summary_active["overall_leaderboard"]}
    assert set(by_lbl.keys()) == {"sota_hyplm_esmc", *ACTIVE_ISD_CANDIDATE_FAMILIES}
    for fam in ACTIVE_ISD_CANDIDATE_FAMILIES:
        assert by_lbl[fam]["cohort"] == "isd_candidate"
        assert by_lbl[fam]["sat3600_missing"] is False
        assert by_lbl[fam]["beats_all_sota_gatekeepers_on_core_tracks"] is True

    summary_with_pruned = summarize_arena_receipts(mock_receipts, include_pruned_candidates=True)
    assert "isd_flash_trimodal_looped_engram_se3_flow" in {
        r["arch_label"] for r in summary_with_pruned["overall_leaderboard"]
    }


def test_cd_finalists_pure_h_mid_flow_and_wsd_cooldown_aux_annealing() -> None:
    """Verify Top-2 `isd_bifurcated_cd_*` finalists use pure-`h_mid` flow conditioning & WSD `lr_scale**2` cooldown annealing."""
    torch.manual_seed(20261210)
    bsz, seq_len = 4, 32
    seq = torch.randint(0, 20, (bsz, seq_len))
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    xyz = torch.randn(bsz, seq_len, 3) * 6.0
    loc = torch.randn(bsz, seq_len, 3)
    sm_mixed = torch.zeros((bsz, seq_len), dtype=torch.bool)
    sm_mixed[2:, :] = True

    # 1. Preserved Round-3 behavior: `0.5 * (h_mid + h_final)` flow conditioning & constant aux_cooldown_scale=1.0
    r3_spec = build_toy_arena_spec(
        "isd_bifurcated_trimodal_looped_engram_se3_flow", d_model=64, n_heads=4, n_layers=6, d_ff=128
    )
    assert r3_spec.is_bifurcated_flash2_isd_candidate and not r3_spec.is_cd_bifurcated_flash2_isd_candidate
    r3_model = PanModalArenaModel(r3_spec).eval()
    r3_out = r3_model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=sm_mixed)
    assert r3_out.h_mid is not None
    assert torch.allclose(
        r3_model.get_flow_conditioning(r3_out, for_training=False),
        0.5 * (r3_out.h_mid + r3_out.h_final),
        atol=1e-6,
    )
    r3_model.train()
    _, r3_m_cd = compute_arena_training_loss(
        r3_model,
        targets_aa=seq,
        valid_mask=valid,
        phase="mlm_15",
        coords_xyz=xyz,
        local_geom=loc,
        lr_scale=0.5,
        in_cooldown=True,
        precision="fp32",
    )
    assert r3_m_cd["aux_cooldown_scale"] == pytest.approx(1.0)

    # 2. New Top-2 CD Finalists: pure-`h_mid` flow conditioning + `lr_scale**2` aux/flow-trunk cooldown annealing
    for fam in ROUND4_CD_BIFURCATED_ISD_CANDIDATE_FAMILIES:
        spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=6, d_ff=128)
        assert spec.is_cd_bifurcated_flash2_isd_candidate and spec.is_bifurcated_flash2_isd_candidate
        model = PanModalArenaModel(spec)

        model.eval()
        out_ev = model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=sm_mixed)
        assert out_ev.h_mid is not None
        assert not torch.allclose(out_ev.h_mid, out_ev.h_final)
        # Pure h_mid (NEVER mixed with Pass-2/Readout h_final!)
        assert torch.equal(model.get_flow_conditioning(out_ev, for_training=False), out_ev.h_mid)

        # At cooldown stop-grad (`trunk_grad_alpha=0.0`), flow_head delivers 0.0 grad to BOTH h_final AND h_mid
        model.train()
        model.zero_grad(set_to_none=True)
        out_tr = model(seq, valid, coords_xyz=xyz, local_geom=loc, struct_mask=sm_mixed)
        assert out_tr.h_mid is not None and out_tr.has_gt_3d is not None and out_tr.active_3d_input is not None
        out_tr.h_mid.retain_grad()
        out_tr.h_final.retain_grad()
        h_flow_cd0 = model.get_flow_conditioning(out_tr, for_training=True, trunk_grad_alpha=0.0)
        assert torch.equal(h_flow_cd0, out_tr.h_mid)
        assert model.aux_head is not None and isinstance(model.flow_head, SE3FlashFlowHead)
        cf_det = model.aux_head.extract_contact_factors(model.get_aux_conditioning(out_tr).detach())
        fl_loss, _ = model.flow_head.compute_loss(
            h_flow_cd0,
            xyz,
            has_gt_3d=out_tr.has_gt_3d,
            active_3d_input=out_tr.active_3d_input,
            contact_factors=cf_det,
        )
        fl_loss.backward()
        assert out_tr.h_final.grad is None or float(out_tr.h_final.grad.abs().max().item()) == 0.0
        assert out_tr.h_mid.grad is None or float(out_tr.h_mid.grad.abs().max().item()) == 0.0
        assert any(
            p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.flow_head.parameters()
        )

        # Verify warmup (in_cooldown=False, lr_scale=0.3) keeps aux_cooldown_scale == 1.0,
        # while cooldown (in_cooldown=True, lr_scale=0.5 -> 0.25; lr_scale=0.0 -> 0.0) anneals aux & decouples trunk
        _, m_warm = compute_arena_training_loss(
            model,
            targets_aa=seq,
            valid_mask=valid,
            phase="mlm_15",
            coords_xyz=xyz,
            local_geom=loc,
            lr_scale=0.3,
            in_cooldown=False,
            precision="fp32",
        )
        assert m_warm["aux_cooldown_scale"] == pytest.approx(1.0)

        _, m_half = compute_arena_training_loss(
            model,
            targets_aa=seq,
            valid_mask=valid,
            phase="mlm_15",
            coords_xyz=xyz,
            local_geom=loc,
            lr_scale=0.5,
            in_cooldown=True,
            precision="fp32",
        )
        assert m_half["aux_cooldown_scale"] == pytest.approx(0.25)

        model.zero_grad(set_to_none=True)
        loss_cd0, m_cd0 = compute_arena_training_loss(
            model,
            targets_aa=seq,
            valid_mask=valid,
            phase="mlm_15",
            coords_xyz=xyz,
            local_geom=loc,
            lr_scale=0.0,
            in_cooldown=True,
            precision="fp32",
            is_distributed=True,
        )
        assert m_cd0["aux_cooldown_scale"] == pytest.approx(0.0)
        loss_cd0.backward()
        # At lr_scale=0.0 cooldown: aux_head receives 0.0 grad, while final_burial_head (0.02x) and flow_head (0.12x) still train!
        assert all(
            p.grad is None or float(p.grad.abs().max().item()) == 0.0 for p in model.aux_head.parameters()
        )
        assert model.final_burial_head is not None
        assert any(
            p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
            for p in model.final_burial_head.parameters()
        )
        assert any(
            p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
            for p in model.flow_head.parameters()
        )


def test_champion_fusion_exact_param_breakdown_all_tiers_and_optimizer_groups() -> None:
    """Verify `diff == 0` across all tiers, `flow_head is None`, `d_model in (448, 512)` at 35M, & optimizer routing."""
    assert CHAMPION_ATTNRES_BLOCKS == 4
    assert resolve_champion_macro_block_ends(4) == (0, 1, 2, 3)
    assert resolve_champion_macro_block_ends(14) == (2, 6, 9, 13)
    assert resolve_champion_cross_homolog_layers(14) == (6, 9)
    assert resolve_champion_macro_block_ends(2) == (0, 1)
    assert resolve_champion_cross_homolog_layers(2) == (0,)

    all_keys = (
        "P_total",
        "P_active",
        "P_trunk",
        "P_sparse_or_embed",
        "P_embed",
        "P_reader",
        "P_heads",
        "P_engram_tables",
        "P_moe_experts_total",
        "P_moe_experts_active",
        "P_moe_experts_inactive",
        "P_compute_equiv",
    )

    for fam in CHAMPION_ISD_CANDIDATE_FAMILIES:
        toy_spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=4, d_ff=128)
        toy_model = PanModalArenaModel(toy_spec)
        assert toy_model.flow_head is None
        assert toy_model.aux_head is not None
        assert toy_model.final_burial_head is not None
        assert toy_model.mid_norm is not None
        assert toy_model.mid_highway_gate is None
        assert toy_model.attnres_queries is not None and toy_model.attnres_queries.shape == (4, 64)
        assert toy_model.attnres_gates is not None and toy_model.attnres_gates.shape == (4, 64)
        assert torch.allclose(toy_model.attnres_gates[:3], torch.full((3, 64), 0.05))
        assert torch.allclose(toy_model.attnres_gates[3], torch.full((64,), 0.15))
        assert toy_model.cross_homolog_layers is not None and len(toy_model.cross_homolog_layers) == 2

        brk_toy = exact_arena_param_breakdown(toy_spec)
        live_toy = count_arena_parameters(toy_model)
        for k in all_keys:
            assert live_toy[k] == brk_toy[k], f"{fam} toy_64d drift on {k}"
        assert brk_toy["P_compute_equiv"] == brk_toy["P_active"]

        opt, opt_meta = build_arena_optimizer(
            toy_model,
            optimizer_name="muon",
            peak_lr=8.0e-4,
            muon_lr=0.02,
            weight_decay=0.01,
            device=torch.device("cpu"),
        )
        id_to_name = {id(p): n for n, p in toy_model.named_parameters()}
        group_of_name: dict[str, tuple[bool, float, float]] = {}
        for pg in opt.param_groups:
            use_m = bool(pg.get("use_muon", False))
            wd = float(pg.get("weight_decay", 0.0))
            lr_g = float(pg.get("lr", 0.0))
            for p in pg["params"]:
                group_of_name[id_to_name[id(p)]] = (use_m, wd, lr_g)

        for n, (use_m, wd, lr_g) in group_of_name.items():
            if n.endswith(("expert_w12", "expert_w3")):
                assert (not use_m) and wd == pytest.approx(0.01), f"{n} not in adamw_decay"
            elif ".attn." in n and n.endswith("_proj.weight"):
                assert use_m and wd == pytest.approx(0.01), f"{n} not in muon"
            elif n.endswith("router.weight") or n in ("attnres_queries", "attnres_gates"):
                assert (not use_m) and wd == pytest.approx(0.0), f"{n} not in adamw_no_decay"
            elif "engram_embed" in n:
                assert (not use_m) and wd == pytest.approx(0.01) and lr_g == pytest.approx(8.0e-4)

        if toy_spec.uses_engram:
            assert opt_meta["n_params_engram_adamw"] == brk_toy["P_engram_tables"] > 0
            assert opt_meta["eff_engram_weight_decay"] == pytest.approx(0.01)
            assert opt_meta["eff_engram_lr"] == pytest.approx(8.0e-4)
        else:
            assert opt_meta["n_params_engram_adamw"] == 0

        tier_targets = (
            ("2m", 2_000_000, "P_total", 0.02, False),
            ("8m", 8_000_000, "P_total", 0.02, False),
            ("35m", 35_000_000, "P_total", 0.006, False),
            ("35m_iso_active", 35_000_000, "P_active", 0.006, True),
            ("150m", 150_000_000, "P_total", 0.02, True),
            ("350m_iso_active", 350_000_000, "P_active", 0.02, True),
            ("1000m_iso_active", 1_000_000_000, "P_active", 0.02, True),
        )
        for tier, tgt_val, m_key, tol, use_meta in tier_targets:
            sp = solve_arena_scale(fam, tier)
            brk = exact_arena_param_breakdown(sp)
            if use_meta:
                with torch.device("meta"):
                    m_inst = PanModalArenaModel(sp)
            else:
                m_inst = PanModalArenaModel(sp)
            assert m_inst.flow_head is None
            live = count_arena_parameters(m_inst)
            for k in all_keys:
                assert live[k] == brk[k], f"{fam} @ {tier} drift on {k}"
            rel_err = abs(brk[m_key] - tgt_val) / float(tgt_val)
            assert rel_err <= tol, f"{fam} @ {tier}: {m_key}={brk[m_key]:,} ({rel_err:.3%} > {tol:.1%})"
            if tier in ("35m", "35m_iso_active"):
                assert sp.d_model in (448, 512)
                assert 12 <= sp.n_layers <= 16
            if tier.endswith("_iso_active"):
                assert brk["P_total"] > brk["P_active"] * 2
                if sp.uses_engram:
                    assert abs(brk["P_engram_tables"] - 0.10 * tgt_val) / float(tgt_val) <= 0.005


def test_batched_sparse_top2_moe_matches_sparse_top2_moe_forward_backward_and_aux_loss() -> None:
    """Verify `BatchedSparseTop2MoEFFN` matches `SparseTop2MoEFFN` (`ffn_out` & `aux_loss`, fwd + bwd) in FP32."""
    torch.manual_seed(20261208)
    d_model, d_ff, n_exp, top_k = 48, 64, 8, 2
    z_coeff, bal_coeff = 1.0e-3, 1.0e-2

    ref_moe = SparseTop2MoEFFN(
        d_model,
        d_ff,
        n_experts=n_exp,
        top_k=top_k,
        z_loss_coeff=z_coeff,
        balance_loss_coeff=bal_coeff,
    )
    bat_moe = BatchedSparseTop2MoEFFN(
        d_model,
        d_ff,
        n_experts=n_exp,
        top_k=top_k,
        z_loss_coeff=z_coeff,
        balance_loss_coeff=bal_coeff,
        n_layers=4,
    )
    assert AuxLossFreeBatchedMoEFFN is BatchedSparseTop2MoEFFN
    assert "router_bias" not in bat_moe.state_dict()

    # Copy identical weights (`w_gate`/`w_up` -> `expert_w12`, `w_down` -> `expert_w3`, `router`, `ffn_norm`)
    # and suppress expert 0 router weights so expert 0 receives 0 tokens (testing unrouted expert + skewed load)
    with torch.no_grad():
        ref_moe.ffn_norm.weight.uniform_(0.8, 1.2)
        ref_moe.router.weight.normal_(0.0, 0.35)
        ref_moe.router.weight[0].fill_(0.0)
        bat_moe.ffn_norm.weight.copy_(ref_moe.ffn_norm.weight)
        bat_moe.router.weight.copy_(ref_moe.router.weight)
        for exp_i in range(n_exp):
            ref_exp = ref_moe.experts[exp_i]
            ref_exp.w_gate.weight.normal_(0.0, 0.08)
            ref_exp.w_up.weight.normal_(0.0, 0.08)
            ref_exp.w_down.weight.normal_(0.0, 0.08)
            bat_moe.expert_w12[exp_i].copy_(
                torch.cat([ref_exp.w_gate.weight.T, ref_exp.w_up.weight.T], dim=-1)
            )
            bat_moe.expert_w3[exp_i].copy_(ref_exp.w_down.weight.T)

    bsz, seq_len = 3, 17
    x_raw = torch.randn(bsz, seq_len, d_model, dtype=torch.float32)
    # Shift router row 0 down via orthogonal component or ensure expert 0 isn't top-2 by shifting router[1, 0] high
    with torch.no_grad():
        # Give experts 1 and 2 strong positive alignment with direction e_0/-e_0 so expert 0 (0-vector) never wins top-2
        x_raw[..., 0] = x_raw[..., 0].abs() + 1.5
        ref_moe.router.weight[0].zero_()
        ref_moe.router.weight[0, 0] = -4.0
        bat_moe.router.weight.copy_(ref_moe.router.weight)

    x_bat = x_raw.detach().clone().requires_grad_(True)
    x_ref = x_raw.detach().clone().requires_grad_(True)
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    valid[0, 12:] = False
    valid[2, 15:] = False
    grad_out = torch.randn(bsz, seq_len, d_model, dtype=torch.float32)

    bat_moe.train()
    ref_moe.train()
    bat_moe.zero_grad(set_to_none=True)
    ref_moe.zero_grad(set_to_none=True)

    y_bat, aux_bat = bat_moe(x_bat, valid)
    y_ref, aux_ref = ref_moe(x_ref, valid)

    assert float(aux_bat.item()) > 0.0
    assert torch.allclose(y_bat, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(aux_bat, aux_ref, atol=1e-6, rtol=1e-6)

    # Joint backward through BOTH `ffn_out` and `aux_loss` (`z_loss + bal_loss`)
    ((y_bat * grad_out).sum() + 3.7 * aux_bat).backward()
    ((y_ref * grad_out).sum() + 3.7 * aux_ref).backward()

    assert x_bat.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_bat.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert bat_moe.ffn_norm.weight.grad is not None and ref_moe.ffn_norm.weight.grad is not None
    assert torch.allclose(bat_moe.ffn_norm.weight.grad, ref_moe.ffn_norm.weight.grad, atol=1e-5, rtol=1e-5)
    assert bat_moe.router.weight.grad is not None and ref_moe.router.weight.grad is not None
    assert torch.allclose(bat_moe.router.weight.grad, ref_moe.router.weight.grad, atol=1e-5, rtol=1e-5)

    assert bat_moe.expert_w12.grad is not None and bat_moe.expert_w3.grad is not None
    # Confirm expert 0 was unrouted (exact 0.0 gradient slice, yet allocated for DDP safety!)
    assert float(bat_moe.expert_w12.grad[0].abs().max().item()) == 0.0
    assert float(bat_moe.expert_w3.grad[0].abs().max().item()) == 0.0
    for exp_i in range(n_exp):
        ref_exp = ref_moe.experts[exp_i]
        g_gate_b, g_up_b = bat_moe.expert_w12.grad[exp_i].chunk(2, dim=-1)
        assert ref_exp.w_gate.weight.grad is not None
        assert ref_exp.w_up.weight.grad is not None
        assert ref_exp.w_down.weight.grad is not None
        assert torch.allclose(g_gate_b.T, ref_exp.w_gate.weight.grad, atol=1e-5, rtol=1e-5), f"w_gate grad exp {exp_i}"
        assert torch.allclose(g_up_b.T, ref_exp.w_up.weight.grad, atol=1e-5, rtol=1e-5), f"w_up grad exp {exp_i}"
        assert torch.allclose(
            bat_moe.expert_w3.grad[exp_i].T, ref_exp.w_down.weight.grad, atol=1e-5, rtol=1e-5
        ), f"w_down grad exp {exp_i}"

    # All-invalid batch (`max_c == 0`) safety check: exact zero output, zero aux_loss, & valid zero gradients
    bat_moe.zero_grad(set_to_none=True)
    x_empty_v = torch.randn(2, 8, d_model, requires_grad=True)
    y_empty, aux_empty = bat_moe(x_empty_v, torch.zeros((2, 8), dtype=torch.bool))
    assert float(aux_empty.abs().item()) == 0.0 and float(y_empty.abs().max().item()) == 0.0
    (y_empty.sum() + aux_empty).backward()
    for _, p in bat_moe.named_parameters():
        assert p.grad is not None and float(p.grad.abs().max().item()) == 0.0

    # Model-level `moe_aux_loss` accumulation across all L blocks + harmless `step_moe_router_biases` no-op
    spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", d_model=64, n_heads=4, n_layers=4, d_ff=128)
    model = PanModalArenaModel(spec)
    model.train()
    seq = torch.randint(0, 20, (4, 24))
    v_mask = torch.ones((4, 24), dtype=torch.bool)
    out = model(seq, v_mask)
    assert out.moe_aux_loss is not None and float(out.moe_aux_loss.item()) > 0.0
    model.step_moe_router_biases(sync_ddp=False)


def test_champion_fusion_pure_sequence_zero_impact_and_multimodal_conditioning() -> None:
    """Verify `B_ext = 0` (`coords_xyz=None, homolog_ids=None`) has exact `0.0` dependence on 3D/homolog weights."""
    torch.manual_seed(20261209)
    bsz, seq_len = 4, 32
    seq = torch.randint(0, 20, (bsz, seq_len))
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    xyz = torch.randn(bsz, seq_len, 3) * 6.0
    loc = torch.randn(bsz, seq_len, 3)
    hom = torch.randint(0, 20, (bsz, 4, seq_len))
    hom_v = torch.ones((bsz, 4), dtype=torch.bool)

    for fam in CHAMPION_ISD_CANDIDATE_FAMILIES:
        spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=4, d_ff=128)
        model = PanModalArenaModel(spec)
        model.eval()
        out_pure_before = model(seq, valid, coords_xyz=None, homolog_ids=None)

        # Even at initialization (zero gates), supplying 3D or homologs produces identical logits
        out_3d_step0 = model(seq, valid, coords_xyz=xyz, local_geom=loc)
        out_hom_step0 = model(seq, valid, homolog_ids=hom, homolog_valid=hom_v)
        assert torch.allclose(out_pure_before.aa_logits, out_3d_step0.aa_logits, atol=1e-6)
        assert torch.equal(out_pure_before.aa_logits, out_hom_step0.aa_logits)

        # Run 1 real training step with 3D + homolog inputs so zero-initialized gates open naturally
        model.train()
        opt, _ = build_arena_optimizer(model, optimizer_name="muon", peak_lr=2.0e-3, muon_lr=0.01, device=torch.device("cpu"))
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_arena_training_loss(
            model,
            targets_aa=seq,
            valid_mask=valid,
            phase="mlm_15",
            coords_xyz=xyz,
            local_geom=loc,
            homolog_ids=hom,
            homolog_valid=hom_v,
            precision="fp32",
        )
        loss.backward()
        opt.step()
        model.step_moe_router_biases(sync_ddp=False)

        # After 1 training step, supplying 3D or homologs in eval() produces non-zero conditioning shifts
        model.eval()
        out_pure_first = model(seq, valid, coords_xyz=None, homolog_ids=None)
        out_3d_first = model(seq, valid, coords_xyz=xyz, local_geom=loc)
        out_hom_first = model(seq, valid, homolog_ids=hom, homolog_valid=hom_v)
        assert not torch.allclose(out_pure_first.aa_logits, out_3d_first.aa_logits, atol=1e-6)
        assert not torch.allclose(out_pure_first.aa_logits, out_hom_first.aa_logits, atol=1e-6)

        # Now heavily perturb ALL `se3_reader`, `homolog_ctx`, and `cross_homolog_layers` weights:
        # Pure-sequence (`coords_xyz=None, homolog_ids=None`) MUST remain bit-for-bit `torch.equal`!
        with torch.no_grad():
            assert isinstance(model.se3_reader, SE3FlashKNNReader)
            for p in model.se3_reader.parameters():
                p.add_(torch.randn_like(p) * 5.0)
            assert model.homolog_ctx is not None and model.cross_homolog_layers is not None
            for p in model.homolog_ctx.parameters():
                p.add_(torch.randn_like(p) * 5.0)
            for p in model.cross_homolog_layers.parameters():
                p.add_(torch.randn_like(p) * 5.0)

        out_pure_after_perturb = model(seq, valid, coords_xyz=None, homolog_ids=None)
        assert torch.equal(out_pure_first.aa_logits, out_pure_after_perturb.aa_logits), (
            f"Pure-sequence logits depended on 3D/homolog weights on {fam}"
        )


def test_champion_fusion_training_loss_wsd_cooldown_and_summarizer_flow_none() -> None:
    """Verify Champion Fusion bifurcated aux losses (`loss_flow==0`, `loss_moe_aux==0`), WSD cooldown, & summarizer."""
    torch.manual_seed(20261211)
    bsz, seq_len = 6, 32
    tgt = torch.randint(0, 20, (bsz, seq_len))
    valid = torch.ones((bsz, seq_len), dtype=torch.bool)
    xyz = torch.randn(bsz, seq_len, 3) * 6.5
    loc = torch.randn(bsz, seq_len, 3)
    hom = torch.randint(0, 20, (bsz, 4, seq_len))
    hom_v = torch.ones((bsz, 4), dtype=torch.bool)

    for fam in CHAMPION_ISD_CANDIDATE_FAMILIES:
        spec = build_toy_arena_spec(fam, d_model=64, n_heads=4, n_layers=4, d_ff=128)
        model = PanModalArenaModel(spec)
        model.train()

        loss, m_full = compute_arena_training_loss(
            model,
            targets_aa=tgt,
            valid_mask=valid,
            phase="mlm_15",
            coords_xyz=xyz,
            local_geom=loc,
            homolog_ids=hom,
            homolog_valid=hom_v,
            lr_scale=1.0,
            in_cooldown=False,
            precision="fp32",
            is_distributed=True,
        )
        assert torch.isfinite(loss)
        assert m_full["loss_contact"] > 0.0
        assert m_full["loss_burial"] > 0.0
        assert m_full["loss_final_burial"] > 0.0
        assert m_full["loss_flow"] == 0.0
        assert m_full["loss_moe_aux"] > 0.0
        assert m_full["aux_cooldown_scale"] == pytest.approx(1.0)

        _, m_cd_half = compute_arena_training_loss(
            model,
            targets_aa=tgt,
            valid_mask=valid,
            phase="mlm_15",
            coords_xyz=xyz,
            local_geom=loc,
            lr_scale=0.5,
            in_cooldown=True,
            precision="fp32",
        )
        assert m_cd_half["aux_cooldown_scale"] == pytest.approx(0.25)

        model.zero_grad(set_to_none=True)
        loss_cd0, m_cd0 = compute_arena_training_loss(
            model,
            targets_aa=tgt,
            valid_mask=valid,
            phase="mlm_15",
            coords_xyz=xyz,
            local_geom=loc,
            lr_scale=0.0,
            in_cooldown=True,
            precision="fp32",
            is_distributed=True,
        )
        assert m_cd0["aux_cooldown_scale"] == pytest.approx(0.0)
        loss_cd0.backward()
        assert model.aux_head is not None and model.final_burial_head is not None
        assert all(p.grad is None or float(p.grad.abs().max().item()) == 0.0 for p in model.aux_head.parameters())
        assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.final_burial_head.parameters())

    # Verify `summarize_arena_receipts` handles `flow_pairwise_dist_r2=None` & `flow_kabsch_rmsd_angstrom=None` cleanly
    receipts_no_flow: list[dict[str, Any]] = []
    for idx, fam in enumerate(("sota_hyplm_esmc", *CHAMPION_ISD_CANDIDATE_FAMILIES)):
        is_sota = fam == "sota_hyplm_esmc"
        receipts_no_flow.append(
            {
                "schema": ARENA_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": f"pr_sat_{fam}",
                "pool_type": "pure_random",
                "parameter_counts": {"P_total": 2_000_000, "P_active": 1_300_000},
                "run_spec": {"epochs": 3600, "model_spec": {"arch_family": fam, "scale_tier": "2m"}},
                "milestones": [{"epoch": ep, "c_total_bpp": 0.72 * (ep / 3600.0)} for ep in (900, 1800, 2700, 3600)],
            }
        )
        fin_m = {
            "epoch": 24,
            "delta_h_univ_cal": 1.24 if is_sota else (1.36 + 0.01 * idx),
            "Delta_cal": 0.002,
            "lr_contact_p_at_l": 0.11 if is_sota else (0.16 + 0.005 * idx),
            "lr_contact_auroc": 0.75 if is_sota else 0.83,
            "final_burial_r2": 0.57 if is_sota else 0.67,
            "peak_burial_r2": 0.58 if is_sota else 0.675,
            "erasure_drop": 0.005,
            "ddg_unseen_spearman": 0.66 if is_sota else 0.72,
            "ddg_seen_spearman": 0.71 if is_sota else 0.76,
            "b_ext_3d_cal": None if is_sota else 0.095,
            "b_ext_homolog_cal": None if is_sota else 0.25,
            "flow_pairwise_dist_r2": None,
            "flow_kabsch_rmsd_angstrom": None,
        }
        receipts_no_flow.append(
            {
                "schema": ARENA_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": f"syn_35m_iso_{fam}",
                "pool_type": "synthetic",
                "wall_sec": 95.0,
                "training_geometry": {"total_steps": 300, "effective_global_batch": 256},
                "parameter_counts": {"P_total": 99_900_000 if not is_sota else 35_000_000, "P_active": 35_000_000},
                "online_guardrail": {"max_delta_cal_observed": 0.002, "guardrail_violated": False},
                "run_spec": {
                    "objective": "mlm_15",
                    "model_spec": {"arch_family": fam, "scale_tier": "35m" if is_sota else "35m_iso_active"},
                },
                "milestones": [fin_m],
                "final_milestone": fin_m,
            }
        )
    summary_cf = summarize_arena_receipts(receipts_no_flow, include_pruned_candidates=False)
    assert summary_cf["metric_rankings"]["flow_pairwise_dist_r2"] == []
    assert "flow_pairwise_dist_r2" not in summary_cf["isd_vs_sota_head_to_head"]
    by_cf = {r["arch_label"]: r for r in summary_cf["overall_leaderboard"]}
    for fam in CHAMPION_ISD_CANDIDATE_FAMILIES:
        assert by_cf[fam]["flow_pairwise_dist_r2"] is None
        assert by_cf[fam]["beats_all_sota_gatekeepers_on_core_tracks"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
