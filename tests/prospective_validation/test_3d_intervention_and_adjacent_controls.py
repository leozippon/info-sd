"""CPU unit tests for Experiment 3 (3D diversity & shuffled-pairing intervention) and Experiment 4 (flagship controls)."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace as dc_replace
import json
import math
import os
from pathlib import Path
import socket
import subprocess
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from scripts.prospective_validation.prepare_flagship_prospective_controls import (
    main as controls_cli_main,
)
from scripts.prospective_validation.run_3d_diversity_intervention import (
    main as structure_intervention_cli_main,
)
from src.infosd.panmodal_arena.dual_track_index import IndexedPanModalDataset
from src.infosd.panmodal_arena.megacorpus import (
    EXPERIMENTAL_PLDDT_PROVENANCE,
    StreamingCandidate3D,
    Struct3DMegacorpusShard,
    decode_tokens_u8,
    reconstruct_ncaco_from_ca_trace,
    seq_hash64,
    seq_sha256_bytes32,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
)
from src.infosd.panmodal_arena.models import PanModalArenaModel, count_arena_parameters
from src.infosd.panmodal_arena.spec import (
    LOG2_20,
    MASK_AA_ID,
    VOCAB_AA,
    ArenaModelSpec,
    build_toy_arena_spec,
)
from src.infosd.panmodal_arena.flagship import FlagshipConfig
from src.infosd.prospective_validation.flagship_adjacent_controls import (
    FROZEN_FLAGSHIP_PREDICTIONS_SCHEMA,
    PROSPECTIVE_CONTROLS_AUDIT_SCHEMA,
    PROSPECTIVE_CONTROLS_MANIFEST_SCHEMA,
    PreLaunchFreezeError,
    audit_prospective_control_receipts,
    emit_flagship_prospective_control_manifests,
    freeze_flagship_sizing_predictions,
    verify_flagship_freeze_committed,
)
from src.infosd.prospective_validation.geom_intervention import (
    ARM_PAIRED_FULL_POOL_ID,
    ARM_PAIRED_HIGH_DIV_ID,
    ARM_PAIRED_LOW_DIV_ID,
    ARM_PAIRED_MID_DIV_ID,
    ARM_PURE_SEQ_0STRUCT_ID,
    ARM_SHUFFLED_HIGH_DIV_ID,
    DEFAULT_STRUCTURE_DIVERSITY_SUMMARY_FILENAME,
    LEGACY_EXP3_ARMS_MANIFEST_FILENAME,
    LEGACY_EXP3_ARMS_MANIFEST_SCHEMA,
    LENGTH_BIN_WIDTH_RESIDUES,
    STRUCTURE_DIVERSITY_ARMS_MANIFEST_FILENAME,
    STRUCTURE_DIVERSITY_ARMS_MANIFEST_SCHEMA,
    STRUCTURE_DIVERSITY_ARM_IDS,
    STRUCTURE_DIVERSITY_ARM_RECEIPT_SCHEMA,
    STRUCTURE_DIVERSITY_SUMMARY_SCHEMA,
    StructureDiversityArmTrainConfig,
    adapt_donor_ncaco_to_target_length,
    assert_ranks_hold_identical_parameters,
    audit_ncaco_backbone_geometry,
    build_length_matched_derangement,
    canonicalize_structure_arm_id,
    compute_categorical_jacobian_apc_matrix,
    evaluate_structure_diversity_arm,
    evaluate_structure_diversity_arm_checkpoint,
    interpolate_tokens_to_reach_thresholds,
    load_structure_diversity_arms_manifest,
    lookup_structure_arm_manifest_entry,
    run_structure_diversity_arm,
    select_structure_diversity_arm_chains,
    structure_arm_run_key,
    summarize_structure_diversity_intervention,
)
from src.infosd.core.io import write_json_with_sha256
from src.infosd.supply_demand.corpus import NaturalBundle
from src.infosd.supply_demand.training import DistributedContext, setup_distributed

# Micro pool: one 190-chain 3D family + 332 singleton families; the 32 smallest families become unseen-fold holdouts,
# leaving F_pool = 301, so the 180-chain arms give F_low = 1, F_mid = round(sqrt(301)) = 17 and F_high = 180.
MICRO_MATCHED_CHAINS = 180
CPU_CTX = DistributedContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_distributed=False)


def _make_physical_hairpin_ncaco(length: int, *, fold_seed: int) -> np.ndarray:
    """Synthesize a folded beta-hairpin `[L, 4, 3]` backbone with ~3.76 A CA-CA steps and <8 A long-range contacts."""
    rng = np.random.Generator(np.random.PCG64([int(fold_seed), 0xBA6B04E]))
    n_turn = 2
    strand_a = max(4, (int(length) - n_turn) // 2)
    ca = np.zeros((int(length), 3), dtype=np.float64)
    # 60-degree turn arcs on radius R give equilateral chord = R ~ 3.74 A and strand separation 2*R ~ 7.48 A < 8 A
    radius = 3.70 + 0.04 * float(fold_seed % 3)
    step_ca = 3.78
    x_end = float(strand_a - 1) * step_ca
    for i in range(int(length)):
        if i < strand_a:
            ca[i] = np.array([float(i) * step_ca, 0.0, 0.15 * float(i % 2)], dtype=np.float64)
        elif i < strand_a + n_turn:
            t_idx = i - strand_a + 1  # 1, 2 -> angles -30 deg, +30 deg
            ang = -0.5 * math.pi + (math.pi * float(t_idx) / float(n_turn + 1))
            ca[i] = np.array(
                [x_end + radius * math.cos(ang), radius * (1.0 + math.sin(ang)), 0.20 * float(t_idx)],
                dtype=np.float64,
            )
        else:
            k = i - (strand_a + n_turn)
            ca[i] = np.array(
                [x_end - float(k) * step_ca, 2.0 * radius, 0.15 * float(k % 2)],
                dtype=np.float64,
            )
        ca[i] += rng.normal(0.0, 0.02, size=3)

    ncaco, _ = reconstruct_ncaco_from_ca_trace(ca)
    return ncaco


def _build_micro_zero_leakage_megacorpus(root: Path, *, seed: int = 20261209) -> Path:
    """Create a sealed micro zero-leakage megacorpus with a skewed 3D family distribution for fast CPU testing."""
    rng = np.random.Generator(np.random.PCG64([int(seed), 0x3ECAC020]))
    shields = {
        "l1": {"active": True, "verified": True},
        "l2_diamond": {"active": True, "verified": True},
        "l3_foldseek": {"active": True, "verified": True},
    }

    # 1. Sequence shard: 220 sequences across families 1001..1028 (disjoint from 3D family IDs), lengths 36..58
    seq_records: list[tuple[np.ndarray, int, int]] = []
    for idx in range(220):
        ln = int(rng.integers(36, 59))
        toks = rng.integers(0, VOCAB_AA, size=ln, dtype=np.uint8)
        toks[0] = np.uint8(idx % VOCAB_AA)
        toks[1] = np.uint8((idx // VOCAB_AA) % VOCAB_AA)
        toks[2] = np.uint8((idx * 7 + 3) % VOCAB_AA)
        seq_records.append((toks, 1001 + idx % 28, seq_hash64(decode_tokens_u8(toks))))
    write_sequence_megacorpus_shard(
        root / "seq_shards" / "seq_0000",
        seq_records,
        shard_id="seq_0000",
        decontamination_shields=shields,
        min_free_gib=0.01,
        forbid_root_overlay=False,
    )

    # 2. Experimental 3D shard (no confidence): family 1 holds 190 chains, families 2..333 are singletons; one shared
    # length law (38..56)
    fam_schedule = [1] * 190 + list(range(2, 334))
    chains_3d: list[tuple[StreamingCandidate3D, np.ndarray]] = []
    for idx, fid in enumerate(fam_schedule):
        ln = 38 + (idx * 7) % 19
        toks = rng.integers(0, VOCAB_AA, size=ln, dtype=np.uint8)
        toks[0] = np.uint8(idx % VOCAB_AA)
        toks[1] = np.uint8((idx // VOCAB_AA) % VOCAB_AA)
        toks[2] = np.uint8((idx // (VOCAB_AA * VOCAB_AA)) % VOCAB_AA)
        seq_str = decode_tokens_u8(toks)
        cand = StreamingCandidate3D(
            record_id=f"s3d_{idx:04d}",
            sequence=seq_str,
            tokens_u8=toks,
            coords_ncaco=_make_physical_hairpin_ncaco(ln, fold_seed=fid * 100 + idx),
            coord_mask=np.ones(ln, dtype=np.bool_),
            plddt=np.full(ln, np.nan, dtype=np.float32),
            mean_plddt=float("nan"),
            family_str=f"CATH:1.10.{fid}.10",
            family_id_u32=fid,
            seq_sha256_b32=seq_sha256_bytes32(seq_str),
            source_kind="afdb_v6",
        )
        chains_3d.append((cand, rng.integers(0, 20, size=ln, dtype=np.uint8)))
    write_struct3d_megacorpus_shard(
        root / "struct3d_shards" / "struct3d_0000",
        chains_3d,
        shard_id="struct3d_0000",
        decontamination_shields=shields,
        plddt_provenance=EXPERIMENTAL_PLDDT_PROVENANCE,
        min_free_gib=0.01,
        forbid_root_overlay=False,
    )
    return root


@pytest.fixture(scope="module")
def structure_arms(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Prepare the six structure-diversity arms once from the micro megacorpus (tiny sequence pool: short epochs)."""
    root = tmp_path_factory.mktemp("structure_diversity")
    mc_root = _build_micro_zero_leakage_megacorpus(root / "megacorpus")
    arms_out = root / "structure_arms"
    rc = structure_intervention_cli_main(
        [
            "prepare-structure-arms",
            "--megacorpus-root",
            str(mc_root),
            "--output-dir",
            str(arms_out),
            "--target-seq-real-tokens",
            "400",
            "--matched-3d-chains",
            str(MICRO_MATCHED_CHAINS),
            "--scale-tier",
            "toy_64d",
            "--total-realized-tokens",
            "600",
            "--milestone-every-realized-tokens",
            "300",
            "--derangement-window-size",
            "16",
            "--min-free-gib",
            "0.01",
        ]
    )
    assert rc == 0
    return arms_out


def _train_config(arms_dir: Path, arm_id: str, **overrides: Any) -> StructureDiversityArmTrainConfig:
    """Tiny CPU training config for `arm_id` from the prepared manifest; a 20k-token horizon keeps the LR far from zero
    (warmup ends after ~3 steps) and places the first milestone eval beyond the few steps the tests run."""
    _, manifest = load_structure_diversity_arms_manifest(arms_dir)
    meta = lookup_structure_arm_manifest_entry(manifest, arm_id)
    kwargs: dict[str, Any] = {
        "arm_id": arm_id,
        "model_spec": ArenaModelSpec.from_dict(manifest["shared_backbone"]["model_spec"]),
        "total_realized_tokens": 20_000,
        "milestone_every_realized_tokens": 20_000,
        "target_global_real_tokens": 160,
        "micro_batch_size": 2,
        "pack_max_tokens": 256,
        "struct_batch_ratio": float(meta["struct_batch_ratio"]),
        "struct_dropout_prob": float(meta["struct_dropout_prob"]),
        "aux_geom_enabled": bool(meta["aux_geom_enabled"]),
        "precision": "fp32",
        "checkpoint_every_steps": 10**6,
    }
    kwargs.update(overrides)
    return StructureDiversityArmTrainConfig(**kwargs)


# --------------------------------------------------------------------------- #
# 1. Test 3D Structure Diversity Intervention: Geometry Pipeline, Arm Selection & 6-Arm Build
# --------------------------------------------------------------------------- #


def test_donor_adaptation_keeps_own_geometry_and_stitches_valid_seams() -> None:
    """Identity/crop keep the donor's raw geometry (gaps included); only shorter donors are SE(3)-seam stitched."""
    donor_len = 45
    idx = np.arange(donor_len, dtype=np.float64)
    theta = idx * (2.0 * math.pi / 3.6)
    ca_helix = np.stack([2.3 * np.cos(theta), 2.3 * np.sin(theta), 1.5 * idx], axis=-1)
    ncaco_base, donor_mask = reconstruct_ncaco_from_ca_trace(ca_helix)
    donor_offset = (ncaco_base.astype(np.float64) + 650.0).astype(np.float32)
    donor_z1 = np.arange(donor_len, dtype=np.uint8) % 20
    rng = np.random.Generator(np.random.PCG64(20261209))

    # Paired chains are their own donor: identity branch, mean-centred float16 copy of the exact input geometry,
    # including a genuine 9 A chain break that must not be trimmed or self-tiled.
    gapped = donor_offset.astype(np.float64)
    gapped[20:] += np.array([9.0, 0.0, 0.0])
    counts: Counter[str] = Counter()
    same_crd, same_mask, same_z1 = adapt_donor_ncaco_to_target_length(
        gapped, donor_mask, donor_z1, target_length=donor_len, rng=rng, branch_counts=counts
    )
    assert counts == Counter({"identity": 1})
    assert same_crd.dtype == np.float16 and bool(same_mask.all())
    assert np.allclose(same_crd.astype(np.float64), gapped - gapped.mean(axis=(0, 1)), atol=0.02)
    assert np.array_equal(same_z1, donor_z1)

    # Longer donors are cropped to a raw contiguous window
    crop_crd, _, crop_z1 = adapt_donor_ncaco_to_target_length(
        gapped, donor_mask, donor_z1, target_length=30, rng=rng, branch_counts=counts
    )
    assert counts["crop"] == 1 and crop_crd.shape == (30, 4, 3)
    start = int(np.flatnonzero(np.all(donor_z1[np.arange(30)[None, :] + np.arange(16)[:, None]] == crop_z1, axis=1))[0])
    window = gapped[start : start + 30]
    assert np.allclose(crop_crd.astype(np.float64), window - window.mean(axis=(0, 1)), atol=0.02)

    # Shorter donors: +650 A offset tiled to L=380 through SE(3) seams stays centred with valid bonds
    adapted_crd, adapted_mask, adapted_z1 = adapt_donor_ncaco_to_target_length(
        donor_offset, donor_mask, donor_z1, target_len=380, rng=rng, branch_counts=counts
    )
    assert counts["stitch"] == 1
    assert adapted_crd.shape == (380, 4, 3) and adapted_z1.shape == (380,) and bool(adapted_mask.all())
    assert float(np.linalg.norm(adapted_crd.astype(np.float64).mean(axis=(0, 1)))) < 0.25
    audit = audit_ncaco_backbone_geometry(adapted_crd)
    assert audit["valid"] is True
    assert audit["intra_in_frac"] >= 0.99
    assert audit["pep_in_frac"] == 1.0
    assert audit["caca_in_frac"] == 1.0

    # Short 12-residue donor tiled 5x to target_len=59 (4 SE(3) seams in 58 bonds) must also have 100% valid CA-CA
    short_crd, short_mask, _ = adapt_donor_ncaco_to_target_length(
        donor_offset[:12], donor_mask[:12], donor_z1[:12], target_len=59, rng=rng
    )
    short_audit = audit_ncaco_backbone_geometry(short_crd, short_mask)
    assert short_audit["valid"] is True
    assert short_audit["pep_in_frac"] == 1.0
    assert short_audit["caca_in_frac"] == 1.0

    # 45-residue straight helix stitched 23x to L=1024 must fold compactly near origin without float16 ULP drift
    long_crd, long_mask, _ = adapt_donor_ncaco_to_target_length(
        donor_offset, donor_mask, donor_z1, target_len=1024, rng=rng
    )
    assert float(np.max(np.abs(long_crd.astype(np.float64)))) < 250.0
    long_audit = audit_ncaco_backbone_geometry(long_crd, long_mask)
    assert long_audit["valid"] is True
    assert long_audit["pep_in_frac"] == 1.0
    assert long_audit["caca_in_frac"] == 1.0


def test_structure_arm_ids_run_keys_and_stale_manifest_guard(tmp_path: Path) -> None:
    assert canonicalize_structure_arm_id(" Paired_High_Fold_Diversity ") == ARM_PAIRED_HIGH_DIV_ID
    for retired in ("paired_300k_low_fold_diversity", "paired_1m_high_fold_diversity", "arm_b"):
        with pytest.raises(ValueError, match="Unrecognized structure intervention arm_id"):
            canonicalize_structure_arm_id(retired)
    assert structure_arm_run_key(ARM_PAIRED_HIGH_DIV_ID, 20261219) == "paired_high_fold_diversity_seed20261219"

    legacy_dir = tmp_path / "legacy_arms"
    write_json_with_sha256(
        legacy_dir / LEGACY_EXP3_ARMS_MANIFEST_FILENAME,
        {"schema": LEGACY_EXP3_ARMS_MANIFEST_SCHEMA, "arms": {ARM_PURE_SEQ_0STRUCT_ID: {}, "paired_300k_low_fold_diversity": {}}},
    )
    loaded_p, loaded_doc = load_structure_diversity_arms_manifest(legacy_dir)
    assert loaded_p.name == LEGACY_EXP3_ARMS_MANIFEST_FILENAME
    with pytest.raises(ValueError, match="Stale structure diversity arms manifest"):
        lookup_structure_arm_manifest_entry(loaded_doc, ARM_PURE_SEQ_0STRUCT_ID)


def test_select_structure_diversity_arm_chains_invariants_and_fail_fast() -> None:
    # Skewed pool: 3 families x 400 chains, 40 x 30, 3,000 singletons; one length law across families
    fams = np.concatenate([np.repeat([1, 2, 3], 400), np.repeat(np.arange(10, 50), 30), np.arange(1000, 4000)])
    lens = np.random.Generator(np.random.PCG64(0)).integers(30, 330, size=fams.size)
    n = 1000
    arms, stats = select_structure_diversity_arm_chains(lens, fams, matched_chains=n, seed=7)

    bins = lens // LENGTH_BIN_WIDTH_RESIDUES
    low_hist = np.bincount(bins[arms["low"]], minlength=int(bins.max()) + 1)
    low_res = int(lens[arms["low"]].sum())
    for name in ("low", "mid", "high"):
        idx = arms[name]
        assert idx.size == n and np.unique(idx).size == n
        assert np.array_equal(np.bincount(bins[idx], minlength=int(bins.max()) + 1), low_hist)
        assert abs(int(lens[idx].sum()) - low_res) <= 0.02 * low_res
    n_fams = {k: int(np.unique(fams[arms[k]]).size) for k in ("low", "mid", "high")}
    assert set(fams[arms["low"]].tolist()) == {1, 2, 3} and stats["n_low_families"] == 3
    assert stats["n_mid_eligible_families"] == round(math.sqrt(3 * 3043))
    assert n_fams["mid"] == stats["n_mid_families"] >= 10 * n_fams["low"]
    assert n_fams["high"] == stats["n_high_families"] >= 10 * n_fams["mid"]
    assert np.intersect1d(arms["low"], arms["high"]).size <= 0.05 * n
    assert np.array_equal(arms["full_pool"], np.arange(lens.size))

    # Deterministic given the seed; another seed draws another high arm
    again, _ = select_structure_diversity_arm_chains(lens, fams, matched_chains=n, seed=7)
    assert all(np.array_equal(arms[k], again[k]) for k in arms)
    other, _ = select_structure_diversity_arm_chains(lens, fams, matched_chains=n, seed=8)
    assert not np.array_equal(np.sort(arms["high"]), np.sort(other["high"]))

    # Shuffled arm derangement of the mid arm (repeated families): bijection, zero fixed points, cross-family
    mid = arms["mid"]
    perm = build_length_matched_derangement(lens[mid], fams[mid], window_size=64, seed=11)
    assert np.array_equal(np.sort(perm), np.arange(n)) and not bool(np.any(perm == np.arange(n)))
    assert float(np.mean(fams[mid] != fams[mid[perm]])) > 0.95

    # Fail fast: pool smaller than N, flat family sizes (weak contrast), low families longer within length bins
    with pytest.raises(RuntimeError, match="sequence-unique chains"):
        select_structure_diversity_arm_chains(lens[:500], fams[:500], matched_chains=n, seed=7)
    with pytest.raises(RuntimeError, match="contrast too weak"):
        select_structure_diversity_arm_chains(lens, np.arange(lens.size) // 10, matched_chains=n, seed=7)
    with pytest.raises(RuntimeError, match="deviate"):
        select_structure_diversity_arm_chains(np.where(fams <= 3, 49, 25), fams, matched_chains=n, seed=7)


def test_prepare_structure_diversity_arms_matched_selection_and_shared_geometry(structure_arms: Path) -> None:
    manifest_path = structure_arms / STRUCTURE_DIVERSITY_ARMS_MANIFEST_FILENAME
    assert manifest_path.is_file() and Path(f"{manifest_path}.sha256").is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == STRUCTURE_DIVERSITY_ARMS_MANIFEST_SCHEMA
    arms = manifest["arms"]
    assert set(arms) == set(STRUCTURE_DIVERSITY_ARM_IDS)

    sel = manifest["arm_selection"]
    assert sel["matched_3d_chains"] == MICRO_MATCHED_CHAINS
    assert (sel["n_pool_chains"], sel["n_pool_families"]) == (490, 301)
    assert (sel["n_low_families"], sel["n_mid_eligible_families"], sel["n_mid_families"]) == (1, 17, 17)
    assert sel["n_high_families"] >= 10 * sel["n_mid_families"]
    overlap = sel["chain_overlap_counts"]
    assert overlap[ARM_PAIRED_LOW_DIV_ID][ARM_PAIRED_HIGH_DIV_ID] <= 0.05 * MICRO_MATCHED_CHAINS
    assert overlap[ARM_SHUFFLED_HIGH_DIV_ID][ARM_PAIRED_HIGH_DIV_ID] == MICRO_MATCHED_CHAINS
    assert overlap[ARM_PAIRED_FULL_POOL_ID][ARM_PAIRED_FULL_POOL_ID] == 490

    pure = arms[ARM_PURE_SEQ_0STRUCT_ID]
    assert pure["n_3d_chains"] == 0 and pure["struct_batch_ratio"] == 0.0 and pure["aux_geom_enabled"] is False

    def _shard(arm_id: str) -> Struct3DMegacorpusShard:
        return Struct3DMegacorpusShard(structure_arms / "arm_struct3d_shards" / arm_id / "struct3d_0000")

    def _bin_hist(shard: Struct3DMegacorpusShard) -> np.ndarray:
        return np.bincount(np.diff(np.asarray(shard.offsets)) // LENGTH_BIN_WIDTH_RESIDUES, minlength=4)

    matched = (ARM_PAIRED_LOW_DIV_ID, ARM_PAIRED_MID_DIV_ID, ARM_PAIRED_HIGH_DIV_ID, ARM_SHUFFLED_HIGH_DIV_ID)
    low_hist = _bin_hist(_shard(ARM_PAIRED_LOW_DIV_ID))
    for aid in matched + (ARM_PAIRED_FULL_POOL_ID,):
        rec = arms[aid]
        assert rec["realized_seq_pool_tokens"] == pure["realized_seq_pool_tokens"]
        assert rec["struct_batch_ratio"] == pytest.approx(0.25) and rec["aux_geom_enabled"] is True
        assert set(rec["length_quantiles"]) == {"p10", "p25", "p50", "p75", "p90"}
        fam = rec["family_size_summary"]
        assert 0.0 < fam["top1_family_share"] <= 1.0
        assert 1.0 <= fam["effective_n_families"] <= rec["n_distinct_3d_families"] + 1e-9
        geo = rec["geometry_pipeline"]
        assert sum(geo["branch_counts"].values()) == rec["n_3d_chains"] == _shard(aid).n_chains
        # Experimental donors carry no confidence into the arms: the kind is explicit and every pLDDT is null
        assert _shard(aid).structure_kind == "experimental" and _shard(aid).manifest["mean_plddt_avg"] is None
        assert bool(np.isnan(np.asarray(_shard(aid).mean_plddt, dtype=np.float32)).all())
        assert geo["fraction_valid_physical_geometry"] == 1.0
        if aid in matched:
            assert rec["n_3d_chains"] == MICRO_MATCHED_CHAINS
            assert np.array_equal(_bin_hist(_shard(aid)), low_hist)
        if aid != ARM_SHUFFLED_HIGH_DIV_ID:
            assert geo["branch_counts"] == {"identity": rec["n_3d_chains"]}
    assert arms[ARM_PAIRED_LOW_DIV_ID]["family_size_summary"]["top1_family_share"] == 1.0
    assert arms[ARM_PAIRED_FULL_POOL_ID]["n_3d_chains"] == 490

    # Paired chains keep their exact source geometry (mean-centred float16)
    src = Struct3DMegacorpusShard(structure_arms.parent / "megacorpus" / "struct3d_shards" / "struct3d_0000")
    src_by_sha = {bytes(src.seq_sha256[i]): i for i in range(src.n_chains)}
    sh_high = _shard(ARM_PAIRED_HIGH_DIV_ID)
    for i in range(sh_high.n_chains):
        j = src_by_sha[bytes(sh_high.seq_sha256[i])]
        raw = np.asarray(src.coords_ncaco[int(src.offsets[j]) : int(src.offsets[j + 1])], dtype=np.float64)
        got = np.asarray(sh_high.coords_ncaco[int(sh_high.offsets[i]) : int(sh_high.offsets[i + 1])], dtype=np.float64)
        assert np.allclose(got, raw - raw.mean(axis=(0, 1)), atol=0.07)

    # Shuffled arm: the high arm's sequences with deranged cross-family donor structures
    d_audit = arms[ARM_SHUFFLED_HIGH_DIV_ID]["derangement_audit"]
    assert d_audit["n_fixed_points"] == 0 and d_audit["cross_family_mismatch_rate"] == 1.0
    with np.load(structure_arms / d_audit["derangement_map_relpath"], allow_pickle=False) as zmap:
        perm = zmap["perm"]
        assert np.array_equal(np.sort(perm), np.arange(MICRO_MATCHED_CHAINS))
        assert not bool(np.any(perm == np.arange(MICRO_MATCHED_CHAINS)))
        assert {bytes(r) for r in zmap["target_seq_sha256"]} == {bytes(r) for r in zmap["donor_struct_sha256"]}
    sh_shuf = _shard(ARM_SHUFFLED_HIGH_DIV_ID)
    for i in range(MICRO_MATCHED_CHAINS):
        h0, h1 = int(sh_high.offsets[i]), int(sh_high.offsets[i + 1])
        s0, s1 = int(sh_shuf.offsets[i]), int(sh_shuf.offsets[i + 1])
        assert np.array_equal(sh_high.tokens[h0:h1], sh_shuf.tokens[s0:s1])

    ds_pure = IndexedPanModalDataset.from_index_file(structure_arms / pure["index_relpath"], megacorpus_root=structure_arms)
    ds_shuf = IndexedPanModalDataset.from_index_file(
        structure_arms / arms[ARM_SHUFFLED_HIGH_DIV_ID]["index_relpath"], megacorpus_root=structure_arms
    )
    assert ds_pure.n_3d_items == 0 and ds_pure.n_seq_items == pure["n_seq_pool_items"]
    assert ds_shuf.n_3d_items == MICRO_MATCHED_CHAINS and ds_shuf.n_seq_items == pure["n_seq_pool_items"]


# --------------------------------------------------------------------------- #
# 2. Test Pure-Sequence (B_ext = 0) Readout, Jacobian/APC & Token Crossover
# --------------------------------------------------------------------------- #


class _PlantedContactToyModel(nn.Module):
    """Minimal pure-sequence logit model with a planted epistatic coupling at `(3, 30)` (`|30 - 3| = 27 >= 24`)."""

    def __init__(self, spec: ArenaModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids: torch.Tensor, valid_mask: torch.Tensor, **_kwargs: Any) -> Any:
        bsz, seq_len = input_ids.shape
        logits = torch.zeros((bsz, seq_len, VOCAB_AA), dtype=torch.float32, device=input_ids.device)
        # Strong bidirectional sequence coupling purely between site 3 and site 30 in V=20 logits
        site_a, site_b = 3, 30
        if seq_len > site_b:
            a_unmasked = (input_ids[:, site_a] != MASK_AA_ID).float()
            b_unmasked = (input_ids[:, site_b] != MASK_AA_ID).float()
            a_tok = input_ids[:, site_a].clamp(0, VOCAB_AA - 1)
            b_tok = input_ids[:, site_b].clamp(0, VOCAB_AA - 1)
            ar = torch.arange(bsz, device=input_ids.device)
            logits[ar, site_b, a_tok] += 8.0 * a_unmasked
            logits[ar, site_a, b_tok] += 8.0 * b_unmasked

        class _Out:
            def __init__(self, lg: torch.Tensor) -> None:
                self.aa_logits = lg

        return _Out(logits)


def test_apc_categorical_jacobian_recovers_planted_long_range_contact() -> None:
    toy_spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128)
    planted = _PlantedContactToyModel(toy_spec)
    seq_len = 36
    seq_u8 = np.arange(seq_len, dtype=np.uint8) % VOCAB_AA
    valid_res = np.ones(seq_len, dtype=bool)

    for mode in ("masked", "mutated_20aa"):
        j_apc = compute_categorical_jacobian_apc_matrix(
            planted,  # type: ignore[arg-type]
            seq_u8,
            valid_res=valid_res,
            mode=mode,
            batch_size=32,
            precision="fp32",
        )
        assert j_apc.shape == (seq_len, seq_len)
        assert np.allclose(j_apc, j_apc.T, atol=1e-7)
        assert np.allclose(np.diag(j_apc), 0.0)
        # Over all long-range |i - j| >= 24 pairs, (3, 30) must be the unique top-scoring pair
        ii, jj = np.triu_indices(seq_len, k=24)
        top_flat = int(np.argmax(j_apc[ii, jj]))
        assert (int(ii[top_flat]), int(jj[top_flat])) == (3, 30)


def test_evaluate_structure_diversity_arm_pure_sequence_and_crossover_summary(structure_arms: Path, tmp_path: Path) -> None:
    bundle = NaturalBundle(structure_arms / "eval_bundle")
    toy_spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128)
    torch.manual_seed(20261209)
    model = PanModalArenaModel(toy_spec)

    ev1 = evaluate_structure_diversity_arm(
        model,
        bundle=bundle,
        eval_arm_id="STRUCT_DIV",
        realized_tokens_seen=500,
        batch_size=8,
        jacobian_batch_size=32,
        max_jacobian_domains=3,
        mlm_num_draws=1,
        precision="fp32",
    )
    assert ev1["B_ext"] == 0.0
    assert ev1["pure_sequence_eval_mode"] is True
    assert ev1["Delta_cal"] >= -1e-9
    assert ev1["delta_h_shared_cal"] == pytest.approx(LOG2_20 - ev1["H_f_cal"], abs=1e-6)
    assert ev1["delta_h_family"] == pytest.approx(ev1["H_f_cal"] - ev1["H_h_cal"], abs=1e-6)
    assert ev1["delta_h_reuse"] == pytest.approx(ev1["delta_h_shared_cal"] + ev1["delta_h_family"], abs=1e-6)
    assert ev1["delta_h_reuse"] == pytest.approx(LOG2_20 - ev1["H_h_cal"], abs=1e-6)
    assert math.isfinite(float(ev1["frozen_linear_burial_r2"]))
    assert 0.0 <= float(ev1["frozen_linear_contact_auroc"]) <= 1.0
    assert 0.0 <= float(ev1["frozen_linear_contact_p_at_l5"]) <= 1.0
    assert 0.0 <= float(ev1["jacobian_contact_auroc"]) <= 1.0
    assert 0.0 <= float(ev1["jacobian_contact_p_at_l5"]) <= 1.0
    assert 0.0 <= float(ev1["jacobian_contact_p_at_l2"]) <= 1.0

    # Verify strict B_ext = 0 pure-sequence independence from SE(3) reader & aux_geom head weights!
    with torch.no_grad():
        assert model.se3_reader is not None and model.aux_head is not None
        for p in model.se3_reader.parameters():
            p.fill_(99.0)
        for p in model.aux_head.parameters():
            p.fill_(-77.0)
    ev2 = evaluate_structure_diversity_arm(
        model,
        bundle=bundle,
        eval_arm_id="STRUCT_DIV",
        realized_tokens_seen=500,
        batch_size=8,
        jacobian_batch_size=32,
        max_jacobian_domains=3,
        mlm_num_draws=1,
        precision="fp32",
    )
    assert ev2["delta_h_shared_cal"] == pytest.approx(ev1["delta_h_shared_cal"], abs=1e-7)
    assert ev2["frozen_linear_burial_r2"] == pytest.approx(ev1["frozen_linear_burial_r2"], abs=1e-7)
    assert ev2["jacobian_contact_p_at_l5"] == pytest.approx(ev1["jacobian_contact_p_at_l5"], abs=1e-7)

    # Train pure_seq_0struct and the shuffled arm to completion via the CLI; receipts are keyed by arm and seed
    runs_root = tmp_path / "structure_train_out"
    for arm_id in (ARM_PURE_SEQ_0STRUCT_ID, ARM_SHUFFLED_HIGH_DIV_ID):
        assert (
            structure_intervention_cli_main(
                [
                    "run-structure-arm",
                    "--arms-dir",
                    str(structure_arms),
                    "--output-dir",
                    str(runs_root),
                    "--arm-id",
                    arm_id,
                    "--total-realized-tokens",
                    "300",
                    "--milestone-every-realized-tokens",
                    "150",
                    "--target-global-real-tokens",
                    "160",
                    "--micro-batch-size",
                    "4",
                    "--pack-max-tokens",
                    "256",
                    "--max-jacobian-domains",
                    "2",
                    "--precision",
                    "fp32",
                    "--device",
                    "cpu",
                    "--single-gpu",
                ]
            )
            == 0
        )
        run_key = structure_arm_run_key(arm_id, 20261209)
        raw_rec = json.loads((runs_root / "runs" / f"{run_key}.json").read_text(encoding="utf-8"))
        assert raw_rec["schema"] == STRUCTURE_DIVERSITY_ARM_RECEIPT_SCHEMA
        assert raw_rec["status"] == "complete" and raw_rec["run_key"] == run_key
        assert raw_rec["arm_id"] == arm_id
        assert raw_rec["realized_tokens_seen"] >= 300
        assert len(raw_rec["milestones"]) == 2
        fin_ms = raw_rec["final_milestone"]
        assert "delta_h_shared_cal" in fin_ms and "delta_h_univ_cal" not in fin_ms

    # Exercise evaluate_structure_diversity_arm_checkpoint / evaluate-structure-arm CLI
    ckpt_eval_json = tmp_path / "ckpt_eval.json"
    ev_ckpt = evaluate_structure_diversity_arm_checkpoint(
        runs_root / "checkpoints" / structure_arm_run_key(ARM_PURE_SEQ_0STRUCT_ID, 20261209) / "ckpt_latest.pt",
        eval_bundle_dir=structure_arms / "eval_bundle",
        output_json=ckpt_eval_json,
        eval_arm_id="STRUCT_DIV",
        scale_tier="toy_64d",
        max_seq_len=128,
        eval_batch_size=8,
        jacobian_batch_size=32,
        max_jacobian_domains=2,
        precision="fp32",
        device="cpu",
    )
    assert ckpt_eval_json.is_file() and ev_ckpt["B_ext"] == 0.0

    # Verify exact token-efficiency crossover interpolation & default structure_diversity_summary.json output
    synth_trajectories = {
        ARM_PURE_SEQ_0STRUCT_ID: [
            {"realized_tokens_seen": 500_000_000, "delta_h_shared_cal": 0.20, "Delta_cal": 0.01},
            {"realized_tokens_seen": 1_000_000_000, "delta_h_shared_cal": 0.40, "Delta_cal": 0.02},
        ],
        ARM_PAIRED_HIGH_DIV_ID: [
            {"realized_tokens_seen": 250_000_000, "delta_h_shared_cal": 0.32, "Delta_cal": 0.01},
            {"realized_tokens_seen": 500_000_000, "delta_h_shared_cal": 0.48, "Delta_cal": 0.02},
        ],
        ARM_SHUFFLED_HIGH_DIV_ID: [
            {"realized_tokens_seen": 500_000_000, "delta_h_shared_cal": 0.18, "Delta_cal": 0.02},
            {"realized_tokens_seen": 1_000_000_000, "delta_h_shared_cal": 0.35, "Delta_cal": 0.02},
        ],
    }
    cross = interpolate_tokens_to_reach_thresholds(synth_trajectories, reference_arm_id=ARM_PURE_SEQ_0STRUCT_ID)
    pure_ms = cross["arms"][ARM_PURE_SEQ_0STRUCT_ID]["milestones"]
    high_ms = cross["arms"][ARM_PAIRED_HIGH_DIV_ID]["milestones"]
    shuf_ms = cross["arms"][ARM_SHUFFLED_HIGH_DIV_ID]["milestones"]
    assert pure_ms["80pct"]["tokens_to_reach_threshold"] == pytest.approx(800_000_000.0)
    assert pure_ms["100pct"]["tokens_to_reach_threshold"] == pytest.approx(1_000_000_000.0)
    assert high_ms["80pct"]["tokens_to_reach_threshold"] == pytest.approx(250_000_000.0)
    assert high_ms["100pct"]["tokens_to_reach_threshold"] == pytest.approx(375_000_000.0)
    assert high_ms["80pct"]["token_speedup_vs_reference"] == pytest.approx(3.2)
    assert shuf_ms["100pct"]["reached"] is False and shuf_ms["100pct"]["tokens_to_reach_threshold"] is None

    assert structure_intervention_cli_main(["summarize-structure-intervention", "--runs-dir", str(runs_root / "runs")]) == 0
    default_summary = runs_root / DEFAULT_STRUCTURE_DIVERSITY_SUMMARY_FILENAME
    assert default_summary.is_file() and Path(f"{default_summary}.sha256").is_file()
    sdoc = json.loads(default_summary.read_text(encoding="utf-8"))
    assert sdoc["schema"] == STRUCTURE_DIVERSITY_SUMMARY_SCHEMA
    assert sdoc["n_arms_summarized"] == 2
    assert sdoc["controlled_contrasts"]["shuffled_3d_shuffled_high_minus_pure_seq"] is not None
    pure_rec = json.loads(
        (runs_root / "runs" / f"{structure_arm_run_key(ARM_PURE_SEQ_0STRUCT_ID, 20261209)}.json").read_text(encoding="utf-8")
    )
    with pytest.raises(ValueError, match="Duplicate receipts"):
        summarize_structure_diversity_intervention([pure_rec, pure_rec])


# --------------------------------------------------------------------------- #
# 3. Test Synchronized Training, Rank-Consistency Guard & Exact Resume
# --------------------------------------------------------------------------- #


def test_structure_arm_training_resume_matches_uninterrupted_run(structure_arms: Path, tmp_path: Path) -> None:
    cfg = _train_config(structure_arms, ARM_PAIRED_HIGH_DIV_ID)
    total_steps, split = 7, 5
    straight_rec = run_structure_diversity_arm(
        cfg, arms_dir=structure_arms, output_dir=tmp_path / "straight", ctx=CPU_CTX, stop_after_steps=total_steps
    )
    run_structure_diversity_arm(
        cfg, arms_dir=structure_arms, output_dir=tmp_path / "resumed", ctx=CPU_CTX, stop_after_steps=split
    )
    run_key = structure_arm_run_key(cfg.arm_id, cfg.seed)
    mid_ckpt = torch.load(tmp_path / "resumed" / "checkpoints" / run_key / "ckpt_latest.pt", weights_only=False)
    resumed_rec = run_structure_diversity_arm(
        cfg, arms_dir=structure_arms, output_dir=tmp_path / "resumed", ctx=CPU_CTX, stop_after_steps=total_steps - split
    )
    straight = torch.load(tmp_path / "straight" / "checkpoints" / run_key / "ckpt_latest.pt", weights_only=False)
    resumed = torch.load(tmp_path / "resumed" / "checkpoints" / run_key / "ckpt_latest.pt", weights_only=False)

    # The interruption falls mid-epoch after an epoch boundary, so resume must skip consumed batches exactly
    assert mid_ckpt["global_step"] == split and mid_ckpt["sampler_epoch"] >= 1 and mid_ckpt["epoch_step"] >= 1
    for key in ("global_step", "realized_tokens_seen", "sampler_epoch", "epoch_step", "world_size", "global_batch_size"):
        assert straight[key] == resumed[key], key
    assert straight["global_step"] == total_steps
    assert straight_rec["status"] == resumed_rec["status"] == "partial"
    assert straight_rec["realized_tokens_seen"] == resumed_rec["realized_tokens_seen"] == straight["realized_tokens_seen"]
    for name, tensor in straight["model_state_dict"].items():
        assert torch.equal(tensor, resumed["model_state_dict"][name]), name

    # A checkpoint written under a different global batch cannot be resumed exactly
    with pytest.raises(RuntimeError, match="cannot resume"):
        run_structure_diversity_arm(
            dc_replace(cfg, target_global_real_tokens=480),
            arms_dir=structure_arms,
            output_dir=tmp_path / "resumed",
            ctx=CPU_CTX,
            stop_after_steps=1,
        )


def _ddp_two_rank_worker(rank: int, port: int, arms_dir: str, out_dir: str) -> None:
    os.environ.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": "2",
            "PLM_DDP_TIMEOUT_MINUTES": "2",
        }
    )
    torch.set_num_threads(1)
    ctx = setup_distributed(device="cpu")
    try:
        # Pure-sequence (3D modules unused: zero-touch) and paired 3D arms; the guard runs at every step's checkpoint
        for arm_id in (ARM_PURE_SEQ_0STRUCT_ID, ARM_PAIRED_HIGH_DIV_ID):
            cfg = _train_config(Path(arms_dir), arm_id, micro_batch_size=1, checkpoint_every_steps=1)
            rec = run_structure_diversity_arm(cfg, arms_dir=arms_dir, output_dir=out_dir, ctx=ctx, stop_after_steps=3)
            assert rec["world_size"] == 2 and rec["final_global_step"] == 3
        torch.manual_seed(0)
        model = PanModalArenaModel(build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128))
        assert_ranks_hold_identical_parameters(model, context="identical init")
        if rank == 1:
            with torch.no_grad():
                next(model.parameters()).add_(1.0e-3)
        with pytest.raises(RuntimeError, match="Ranks hold different parameters"):
            assert_ranks_hold_identical_parameters(model, context="perturbed rank 1")
    finally:
        dist.destroy_process_group()


def test_structure_arm_ddp_two_rank_gloo_training_stays_synchronized(structure_arms: Path, tmp_path: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    mp.spawn(_ddp_two_rank_worker, args=(port, str(structure_arms), str(tmp_path)), nprocs=2, join=True)
    for arm_id in (ARM_PURE_SEQ_0STRUCT_ID, ARM_PAIRED_HIGH_DIV_ID):
        ckpt = torch.load(
            tmp_path / "checkpoints" / structure_arm_run_key(arm_id, 20261209) / "ckpt_latest.pt", weights_only=False
        )
        assert (ckpt["world_size"], ckpt["global_step"]) == (2, 3)


# --------------------------------------------------------------------------- #
# 4. Test Experiment 4: 0.5 P* / 1.0 P* / 2.0 P* Freeze & Pre-Launch Git Gate
# --------------------------------------------------------------------------- #


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )


def test_freeze_flagship_sizing_adjacent_controls_and_git_commit_gate(tmp_path: Path) -> None:
    repo_dir = tmp_path / "isolated_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)

    # 1. Production-scale sizing receipt where P* = 2.40B -> 2.0 P* = 4.80B (exercising >3.5B extended MoE grid!)
    # K_shared = 60 Mbit, K_family = 1,572 Mbit => K_reuse = 1,632 Mbit; c_infty = c_t = 0.68 bits/param; B_ext = 0
    # => P*(M_full, t) = 1,632,000,000 / 0.68 = 2,400,000,000 (2.40B total parameters!)
    sizing_path = repo_dir / "sizing_receipt.json"
    write_json_with_sha256(
        sizing_path,
        {
            "schema": "s3_5_calibration_and_sizing",
            "M_full": 48_500,
            "m_full_source": "exact_megacorpus_family_id_union",
            "locked_champion_family": "isd_champion_moe_attnres_se3",
            "K_shared": 60_000_000.0,
            "K_family": 1_572_000_000.0,
            "K_reuse": 1_632_000_000.0,
            "alpha_hat": 0.78,
            "c_infty": 0.68,
            "c_t": 0.68,
            "B_ext": 0.0,
        },
    )

    freeze_path = repo_dir / "results" / "frozen_flagship_sizing_predictions.json"
    manifests_out = repo_dir / "flagship_manifests"

    assert (
        controls_cli_main(
            [
                "freeze-flagship-sizing",
                "--sizing-json",
                str(sizing_path),
                "--output-json",
                str(freeze_path),
                "--flagship-real-tokens",
                "100000000000",
                "--marginal-control-real-tokens",
                "20000000000",
                "--struct-batch-ratio",
                "0.40",
                "--target-global-real-tokens",
                "1048576",
                "--repo-root",
                str(repo_dir),
            ]
        )
        == 0
    )
    assert freeze_path.is_file() and Path(f"{freeze_path}.sha256").is_file()
    fdoc = json.loads(freeze_path.read_text(encoding="utf-8"))
    assert fdoc["schema"] == FROZEN_FLAGSHIP_PREDICTIONS_SCHEMA

    # Strict canonical InfoSD keys ONLY (no legacy K_univ / K_useful keys)
    assert "K_shared" in fdoc and "K_family" in fdoc and "K_reuse" in fdoc
    assert "K_univ" not in fdoc and "K_useful" not in fdoc
    assert fdoc["P_star_M_t"] == pytest.approx(2_400_000_000.0)

    ctrls = fdoc["adjacent_scale_controls"]
    expected_mults = {"0.5_P_star": 0.50, "1.0_P_star": 1.00, "2.0_P_star": 2.00}
    ref_mspec = ctrls["1.0_P_star"]["model_spec"]

    for ck, mult in expected_mults.items():
        c = ctrls[ck]
        tgt = mult * 2_400_000_000.0
        rel_err = abs(float(c["realized_p_total"]) - tgt) / tgt
        assert rel_err <= 0.03
        assert c["eta_t"] == pytest.approx(mult, rel=0.035)
        # Zero-confound architectural & training invariants across all 3 scales
        ms = c["model_spec"]
        assert ms["arch_family"] == "isd_champion_moe_attnres_se3"
        assert ms["moe_n_experts"] == 8 and ms["moe_top_k"] == 2
        assert ms["lambda_flow"] == 0.0
        assert ms["lambda_contact"] == pytest.approx(ref_mspec["lambda_contact"])
        assert ms["lambda_burial"] == pytest.approx(ref_mspec["lambda_burial"])
        assert c["struct_batch_ratio"] == pytest.approx(0.40)
        assert c["use_sequence_packing"] is True
        assert c["target_global_real_tokens"] == 1_048_576
        # Validate FlagshipConfig round-trips cleanly with semantic de-numbered experiment tag
        control_cfg = FlagshipConfig.from_dict(c["flagship_config"])
        assert control_cfg.struct_batch_ratio == pytest.approx(0.40)
        assert control_cfg.extra_tags["prospective_experiment"] == "flagship_adjacent_scale_controls"

    assert ctrls["0.5_P_star"]["planned_realized_tokens"] == 100_000_000_000
    assert ctrls["1.0_P_star"]["planned_realized_tokens"] == 100_000_000_000
    assert ctrls["2.0_P_star"]["planned_realized_tokens"] == 20_000_000_000

    # Also verify live PyTorch instantiation parameter-count exactness on a micro P* = 800,000 sizing receipt
    micro_freeze = freeze_flagship_sizing_predictions(
        sizing_receipt_Or_path={
            "M_full": 500,
            "locked_champion_family": "isd_champion_moe_attnres_se3",
            "K_shared": 100_000.0,
            "K_family": 444_000.0,
            "K_reuse": 544_000.0,
            "c_infty": 0.68,
            "c_t": 0.68,
            "B_ext": 0.0,
        },
        flagship_real_tokens=100_000,
        marginal_control_real_tokens=20_000,
        target_global_real_tokens=1_000,
        repo_root=repo_dir,
    )
    for ck in ("0.5_P_star", "1.0_P_star", "2.0_P_star"):
        mc_entry = micro_freeze["adjacent_scale_controls"][ck]
        live_model = PanModalArenaModel(ArenaModelSpec.from_dict(mc_entry["model_spec"]))
        live_counts = count_arena_parameters(live_model)
        assert live_counts["P_total"] == mc_entry["realized_p_total"]

    # 2. Enforce the HARD pre-launch Git-commit gate!
    # (a) Before `git init`: must refuse
    with pytest.raises(PreLaunchFreezeError, match="not inside a Git repository"):
        emit_flagship_prospective_control_manifests(freeze_json_path=freeze_path, output_dir=manifests_out)

    # (b) After `git init` with unborn HEAD: must refuse
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@infosd.local")
    _git(repo_dir, "config", "user.name", "InfoSD Test")
    with pytest.raises(PreLaunchFreezeError, match="no committed HEAD"):
        verify_flagship_freeze_committed(freeze_path)

    # (c) Commit unrelated file; stage freeze_path (`git add`) WITHOUT committing: must STILL refuse!
    _git(repo_dir, "add", "sizing_receipt.json")
    _git(repo_dir, "commit", "-m", "Add sizing receipt only")
    _git(repo_dir, "add", str(freeze_path))
    with pytest.raises(PreLaunchFreezeError, match="NOT committed in git HEAD"):
        emit_flagship_prospective_control_manifests(freeze_json_path=freeze_path, output_dir=manifests_out)
    assert not manifests_out.exists()

    # (d) Commit `frozen_flagship_sizing_predictions.json` in `git HEAD`: gate now unlocks cleanly!
    _git(repo_dir, "add", str(freeze_path), f"{freeze_path}.sha256")
    _git(repo_dir, "commit", "-m", "Freeze prospective flagship sizing predictions")
    head_sha = _git(repo_dir, "rev-parse", "HEAD").stdout.strip()

    assert (
        controls_cli_main(
            [
                "emit-flagship-manifests",
                "--freeze-json",
                str(freeze_path),
                "--output-dir",
                str(manifests_out),
            ]
        )
        == 0
    )
    exec_manifest = json.loads((manifests_out / "flagship_prospective_controls_manifest.json").read_text(encoding="utf-8"))
    assert exec_manifest["schema"] == PROSPECTIVE_CONTROLS_MANIFEST_SCHEMA
    assert exec_manifest["pre_launch_freeze_verified"] is True
    assert exec_manifest["freeze_committed_in_git_head"] == head_sha
    for ck in ("0.5_P_star", "1.0_P_star", "2.0_P_star"):
        cfg_file = manifests_out / exec_manifest["controls"][ck]["config_relpath"]
        assert cfg_file.is_file() and Path(f"{cfg_file}.sha256").is_file()

    # (e) Post-commit tampering (even if `.sha256` sidecar is re-forged!) MUST be caught against `HEAD:<relpath>`!
    tampered = dict(fdoc)
    tampered["M_full"] = 99_999
    write_json_with_sha256(freeze_path, tampered)
    with pytest.raises(PreLaunchFreezeError, match="differs from committed git HEAD"):
        verify_flagship_freeze_committed(freeze_path)

    # Restore committed file and verify post-run prospective receipt audit helper
    _git(repo_dir, "checkout", "--", str(freeze_path), f"{freeze_path}.sha256")
    audit = audit_prospective_control_receipts(
        freeze_path,
        {
            "0.5_P_star": {
                "milestones": [
                    {
                        "realized_tokens_seen": 20_000_000_000,
                        "delta_h_shared_cal": 0.29,
                        "delta_h_family": 0.08,
                        "Delta_cal": 0.012,
                    }
                ]
            },
            "1.0_P_star": {
                "milestones": [
                    {
                        "realized_tokens_seen": 20_000_000_000,
                        "delta_h_shared_cal": 0.31,
                        "delta_h_family": 0.19,
                        "Delta_cal": 0.015,
                    }
                ]
            },
            "2.0_P_star": {
                "milestones": [
                    {
                        "realized_tokens_seen": 20_000_000_000,
                        "delta_h_shared_cal": 0.315,
                        "delta_h_family": 0.205,
                        "Delta_cal": 0.018,
                    }
                ]
            },
        },
    )
    assert audit["schema"] == PROSPECTIVE_CONTROLS_AUDIT_SCHEMA
    checks = audit["hypothesis_checks"]
    assert checks["all_controls_pass_Delta_cal_guardrail"] is True
    assert checks["delta_h_family_1p0_gt_0p5"] is True
    assert checks["delta_h_reuse_1p0_gt_0p5"] is True
    assert checks["diminishing_marginal_return_verified"] is True
