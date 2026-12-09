"""CPU unit tests for Experiment 3 (3D diversity & shuffled-pairing intervention) and Experiment 4 (flagship controls)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts.prospective_validation.prepare_flagship_prospective_controls import (
    main as controls_cli_main,
)
from scripts.prospective_validation.run_3d_diversity_intervention import (
    main as exp3_cli_main,
)
from src.infosd.panmodal_arena.dual_track_index import IndexedPanModalDataset
from src.infosd.panmodal_arena.megacorpus import (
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
from src.infosd.panmodal_arena.stage3_flagship import Stage3FlagshipConfig
from src.infosd.prospective_validation.flagship_adjacent_controls import (
    PreLaunchFreezeError,
    audit_prospective_control_receipts,
    emit_stage3_prospective_control_manifests,
    freeze_flagship_sizing_predictions,
    verify_flagship_freeze_committed,
)
from src.infosd.prospective_validation.geom_intervention import (
    ARM_A_ID,
    ARM_B_ID,
    ARM_C_ID,
    ARM_D_ID,
    ARM_E_ID,
    EXP3_ARM_IDS,
    audit_ncaco_bond_geometry,
    compute_categorical_jacobian_apc_matrix,
    evaluate_exp3_arm,
    interpolate_tokens_to_reach_thresholds,
    write_canonical_infosd_json_with_sha256,
)
from src.infosd.supply_demand.corpus import Stage2Bundle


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
    """Create a sealed micro zero-leakage megacorpus with skewed 3D family counts for fast CPU testing."""
    rng = np.random.Generator(np.random.PCG64([int(seed), 0x3ECAC020]))
    shields = {
        "l1": {"active": True, "verified": True},
        "l2_diamond": {"active": True, "verified": True},
        "l3_foldseek": {"active": True, "verified": True},
    }

    # 1. Sequence shard: 220 sequences across families 1..28, variable lengths 36..58
    seq_records: list[tuple[np.ndarray, int, int]] = []
    for idx in range(220):
        ln = int(rng.integers(36, 59))
        fid = (idx % 28) + 1
        toks = rng.integers(0, VOCAB_AA, size=ln, dtype=np.uint8)
        # Ensure unique sequence fingerprint
        toks[0] = np.uint8(idx % VOCAB_AA)
        toks[1] = np.uint8((idx // VOCAB_AA) % VOCAB_AA)
        toks[2] = np.uint8((idx * 7 + 3) % VOCAB_AA)
        seq_str = decode_tokens_u8(toks)
        seq_records.append((toks, fid, seq_hash64(seq_str)))

    write_sequence_megacorpus_shard(
        root / "seq_shards" / "seq_0000",
        seq_records,
        shard_id="seq_0000",
        decontamination_shields=shields,
        min_free_gib=0.01,
        forbid_root_overlay=False,
    )

    # 2. 3D shard: skewed family memberships!
    # Families 1..3 have 24 chains each (72 chains in just 3 families -> Arm B low diversity!);
    # Families 4..24 have 4 chains each (84 chains across 21 families -> Arm C high diversity + unseen folds!).
    fam_schedule: list[int] = [1] * 24 + [2] * 24 + [3] * 24
    for f_id in range(4, 25):
        fam_schedule.extend([f_id] * 4)

    chains_3d: list[tuple[StreamingCandidate3D, np.ndarray]] = []
    for idx, fid in enumerate(fam_schedule):
        ln = int(rng.integers(38, 56))
        toks = rng.integers(0, VOCAB_AA, size=ln, dtype=np.uint8)
        toks[0] = np.uint8((idx + 5) % VOCAB_AA)
        toks[1] = np.uint8(((idx + 5) // VOCAB_AA) % VOCAB_AA)
        toks[2] = np.uint8((idx * 11 + 9) % VOCAB_AA)
        toks[3] = np.uint8(fid % VOCAB_AA)
        seq_str = decode_tokens_u8(toks)
        crd = _make_physical_hairpin_ncaco(ln, fold_seed=fid * 100 + idx)
        msk = np.ones(ln, dtype=np.bool_)
        z1 = rng.integers(0, 20, size=ln, dtype=np.uint8)
        cand = StreamingCandidate3D(
            record_id=f"s3d_{idx:04d}",
            sequence=seq_str,
            tokens_u8=toks,
            coords_ncaco=crd,
            coord_mask=msk,
            plddt=np.full(ln, 91.5, dtype=np.float32),
            mean_plddt=91.5,
            family_str=f"CATH:1.10.{fid}.10",
            family_id_u32=fid,
            seq_sha256_b32=seq_sha256_bytes32(seq_str),
            source_kind="afdb_v6",
        )
        chains_3d.append((cand, z1))

    write_struct3d_megacorpus_shard(
        root / "struct3d_shards" / "struct3d_0000",
        chains_3d,
        shard_id="struct3d_0000",
        decontamination_shields=shields,
        min_free_gib=0.01,
        forbid_root_overlay=False,
    )
    return root


# --------------------------------------------------------------------------- #
# 1. Test Experiment 3: 5-Arm Construction, Diversity, Derangement & Geometry
# --------------------------------------------------------------------------- #


def test_prepare_exp3_arms_diversity_derangement_and_bond_geometry(tmp_path: Path) -> None:
    mc_root = _build_micro_zero_leakage_megacorpus(tmp_path / "megacorpus")
    arms_out = tmp_path / "exp3_arms"

    rc = exp3_cli_main(
        [
            "prepare-exp3-arms",
            "--megacorpus-root",
            str(mc_root),
            "--output-dir",
            str(arms_out),
            "--target-seq-real-tokens",
            "3000",
            "--medium-3d-chains",
            "48",
            "--large-3d-chains",
            "96",
            "--scale-tier",
            "toy_64d",
            "--struct-batch-ratio",
            "0.25",
            "--struct-dropout-prob",
            "0.50",
            "--total-realized-tokens",
            "6000",
            "--milestone-every-realized-tokens",
            "3000",
            "--derangement-window-size",
            "16",
            "--min-free-gib",
            "0.01",
        ]
    )
    assert rc == 0

    manifest_path = arms_out / "exp3_arms_manifest.json"
    assert manifest_path.is_file() and Path(f"{manifest_path}.sha256").is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["realized_seq_real_tokens"] >= 3000
    arms = manifest["arms"]
    assert set(arms.keys()) == set(EXP3_ARM_IDS)

    # Arm A: 0 structures, struct_batch_ratio == 0.0, aux_geom disabled, identical sequence pool
    arm_a = arms[ARM_A_ID]
    assert arm_a["n_3d_chains"] == 0
    assert arm_a["struct_batch_ratio"] == 0.0
    assert arm_a["aux_geom_enabled"] is False

    # Arms B, C, D, E share identical sequence pool, struct_batch_ratio, struct_dropout_prob, and aux_geom weights
    for aid in (ARM_B_ID, ARM_C_ID, ARM_D_ID, ARM_E_ID):
        a_rec = arms[aid]
        assert a_rec["realized_seq_pool_tokens"] == arm_a["realized_seq_pool_tokens"]
        assert a_rec["n_seq_pool_items"] == arm_a["n_seq_pool_items"]
        assert a_rec["struct_batch_ratio"] == pytest.approx(0.25)
        assert a_rec["struct_dropout_prob"] == pytest.approx(0.50)
        assert a_rec["aux_geom_enabled"] is True
        assert a_rec["lambda_contact"] == pytest.approx(0.05)
        assert a_rec["lambda_burial"] == pytest.approx(0.03)

    # Arm B (low fold diversity) has strictly fewer distinct families than Arm C (high fold diversity) at equal N=48
    arm_b = arms[ARM_B_ID]
    arm_c = arms[ARM_C_ID]
    assert arm_b["n_3d_chains"] == 48
    assert arm_c["n_3d_chains"] == 48
    assert arm_b["n_distinct_3d_families"] <= 3
    assert arm_b["n_distinct_3d_families"] < arm_c["n_distinct_3d_families"]
    assert arm_c["n_distinct_3d_families"] >= 15
    assert abs(arm_b["mean_3d_chain_length"] - arm_c["mean_3d_chain_length"]) < 3.0

    # Arm D (shuffled): exact same sequences & donor structures as Arm C, 0% self-pairing, valid finite [N, CA, C, O]
    arm_d = arms[ARM_D_ID]
    assert arm_d["n_3d_chains"] == 48
    d_audit = arm_d["derangement_audit"]
    assert d_audit["derangement_verified"] is True
    assert d_audit["n_fixed_points"] == 0
    assert d_audit["self_pairing_rate"] == 0.0
    assert d_audit["all_coords_finite"] is True
    assert d_audit["all_valid_physical_bond_geometry"] is True

    with np.load(arms_out / d_audit["derangement_map_relpath"], allow_pickle=False) as zmap:
        perm = zmap["perm"]
        assert perm.shape == (48,)
        assert set(perm.tolist()) == set(range(48))
        assert not bool(np.any(perm == np.arange(48)))
        # Donor structure SHA-256 multiset equals Arm C target sequence SHA-256 multiset
        tgt_shas = {bytes(row) for row in zmap["target_seq_sha256"]}
        donor_shas = {bytes(row) for row in zmap["donor_struct_sha256"]}
        assert tgt_shas == donor_shas

    sh_c = Struct3DMegacorpusShard(arms_out / "arm_struct3d_shards" / ARM_C_ID / "struct3d_0000")
    sh_d = Struct3DMegacorpusShard(arms_out / "arm_struct3d_shards" / ARM_D_ID / "struct3d_0000")
    assert sh_c.n_chains == sh_d.n_chains == 48
    for i in range(48):
        c0, c1 = int(sh_c.offsets[i]), int(sh_c.offsets[i + 1])
        d0, d1 = int(sh_d.offsets[i]), int(sh_d.offsets[i + 1])
        # Exact same sequence i as Arm C
        assert np.array_equal(sh_c.tokens[c0:c1], sh_d.tokens[d0:d1])
        # Valid physical [N, CA, C, O] bond geometry on every chain in Arm D (including cropped/SE(3)-stitched chains)
        crd_d = np.asarray(sh_d.coords_ncaco[d0:d1], dtype=np.float32)
        msk_d = np.asarray(sh_d.coord_mask[d0:d1], dtype=bool)
        geom = audit_ncaco_bond_geometry(crd_d, msk_d)
        assert geom["all_finite"] is True
        assert geom["valid_physical_geometry"] is True

    # Arm E scales up cleanly to 96 chains with maximum fold diversity
    arm_e = arms[ARM_E_ID]
    assert arm_e["n_3d_chains"] == 96
    assert arm_e["n_distinct_3d_families"] >= arm_c["n_distinct_3d_families"]

    # Verify IndexedPanModalDataset loads cleanly for both 0-struct Arm A and 3D Arm D
    ds_a = IndexedPanModalDataset.from_index_file(arms_out / arm_a["index_relpath"], megacorpus_root=arms_out)
    ds_d = IndexedPanModalDataset.from_index_file(arms_out / arm_d["index_relpath"], megacorpus_root=arms_out)
    assert ds_a.n_3d_items == 0 and ds_a.n_seq_items == arm_a["n_seq_pool_items"]
    assert ds_d.n_3d_items == 48 and ds_d.n_seq_items == arm_a["n_seq_pool_items"]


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


def test_evaluate_exp3_arm_pure_sequence_and_crossover_summary(tmp_path: Path) -> None:
    mc_root = _build_micro_zero_leakage_megacorpus(tmp_path / "megacorpus")
    arms_out = tmp_path / "exp3_arms"
    assert (
        exp3_cli_main(
            [
                "prepare-exp3-arms",
                "--megacorpus-root",
                str(mc_root),
                "--output-dir",
                str(arms_out),
                "--target-seq-real-tokens",
                "1200",
                "--medium-3d-chains",
                "24",
                "--large-3d-chains",
                "48",
                "--scale-tier",
                "toy_64d",
                "--total-realized-tokens",
                "600",
                "--milestone-every-realized-tokens",
                "300",
                "--min-free-gib",
                "0.01",
            ]
        )
        == 0
    )

    bundle = Stage2Bundle(arms_out / "eval_bundle")
    toy_spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128)
    torch.manual_seed(20261209)
    model = PanModalArenaModel(toy_spec)

    ev1 = evaluate_exp3_arm(
        model,
        bundle=bundle,
        eval_arm_id="EXP3",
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
    ev2 = evaluate_exp3_arm(
        model,
        bundle=bundle,
        eval_arm_id="EXP3",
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

    # Run 2 micro training steps on Arm A and Arm D via CLI to verify end-to-end trainer + receipt canonical keys
    runs_root = tmp_path / "exp3_train_out"
    for aid in (ARM_A_ID, ARM_D_ID):
        assert (
            exp3_cli_main(
                [
                    "run-exp3-arm",
                    "--arms-dir",
                    str(arms_out),
                    "--output-dir",
                    str(runs_root),
                    "--arm-id",
                    aid,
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
        raw_rec = json.loads((runs_root / "runs" / f"{aid}.json").read_text(encoding="utf-8"))
        assert raw_rec["status"] == "complete"
        assert raw_rec["realized_tokens_seen"] >= 300
        # Strictly canonical InfoSD symbols ONLY (no legacy delta_h_univ_cal or invented G_R/R_reuse keys)
        fin_ms = raw_rec["final_milestone"]
        assert "delta_h_shared_cal" in fin_ms and "delta_h_univ_cal" not in fin_ms

    # Verify exact token-efficiency crossover interpolation (`tokens_to_reach_threshold`) & summarize-exp3 CLI
    synth_trajectories = {
        ARM_A_ID: [
            {"realized_tokens_seen": 500_000_000, "delta_h_shared_cal": 0.20, "Delta_cal": 0.01},
            {"realized_tokens_seen": 1_000_000_000, "delta_h_shared_cal": 0.40, "Delta_cal": 0.02},
        ],
        ARM_C_ID: [
            {"realized_tokens_seen": 250_000_000, "delta_h_shared_cal": 0.32, "Delta_cal": 0.01},
            {"realized_tokens_seen": 500_000_000, "delta_h_shared_cal": 0.48, "Delta_cal": 0.02},
        ],
        ARM_D_ID: [
            {"realized_tokens_seen": 500_000_000, "delta_h_shared_cal": 0.18, "Delta_cal": 0.02},
            {"realized_tokens_seen": 1_000_000_000, "delta_h_shared_cal": 0.35, "Delta_cal": 0.02},
        ],
    }
    cross = interpolate_tokens_to_reach_thresholds(synth_trajectories, reference_arm_id=ARM_A_ID)
    # Arm A final = 0.40 -> 80% = 0.32, 100% = 0.40
    assert cross["arms"][ARM_A_ID]["milestones"]["80pct"]["tokens_to_reach_threshold"] == pytest.approx(800_000_000.0)
    assert cross["arms"][ARM_A_ID]["milestones"]["100pct"]["tokens_to_reach_threshold"] == pytest.approx(1_000_000_000.0)
    assert cross["arms"][ARM_C_ID]["milestones"]["80pct"]["tokens_to_reach_threshold"] == pytest.approx(250_000_000.0)
    assert cross["arms"][ARM_C_ID]["milestones"]["100pct"]["tokens_to_reach_threshold"] == pytest.approx(375_000_000.0)
    assert cross["arms"][ARM_C_ID]["milestones"]["80pct"]["token_speedup_vs_reference"] == pytest.approx(3.2)
    # Shuffled Arm D peaks at 0.35 < 0.40 -> 100pct must cleanly report reached=False, None
    assert cross["arms"][ARM_D_ID]["milestones"]["100pct"]["reached"] is False
    assert cross["arms"][ARM_D_ID]["milestones"]["100pct"]["tokens_to_reach_threshold"] is None

    summary_json = tmp_path / "exp3_summary.json"
    assert (
        exp3_cli_main(
            [
                "summarize-exp3",
                "--runs-dir",
                str(runs_root / "runs"),
                "--output-json",
                str(summary_json),
            ]
        )
        == 0
    )
    assert summary_json.is_file() and Path(f"{summary_json}.sha256").is_file()


# --------------------------------------------------------------------------- #
# 3. Test Experiment 4: 0.5 P* / 1.0 P* / 2.0 P* Freeze & Pre-Launch Git Gate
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
    write_canonical_infosd_json_with_sha256(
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
    manifests_out = repo_dir / "stage3_manifests"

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
        # Validate Stage3FlagshipConfig round-trips cleanly
        s3_cfg = Stage3FlagshipConfig.from_dict(c["stage3_flagship_config"])
        assert s3_cfg.struct_batch_ratio == pytest.approx(0.40)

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
        emit_stage3_prospective_control_manifests(freeze_json_path=freeze_path, output_dir=manifests_out)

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
        emit_stage3_prospective_control_manifests(freeze_json_path=freeze_path, output_dir=manifests_out)
    assert not manifests_out.exists()

    # (d) Commit `frozen_flagship_sizing_predictions.json` in `git HEAD`: gate now unlocks cleanly!
    _git(repo_dir, "add", str(freeze_path), f"{freeze_path}.sha256")
    _git(repo_dir, "commit", "-m", "Freeze prospective flagship sizing predictions")
    head_sha = _git(repo_dir, "rev-parse", "HEAD").stdout.strip()

    assert (
        controls_cli_main(
            [
                "emit-stage3-manifests",
                "--freeze-json",
                str(freeze_path),
                "--output-dir",
                str(manifests_out),
            ]
        )
        == 0
    )
    exec_manifest = json.loads((manifests_out / "stage3_prospective_controls_manifest.json").read_text(encoding="utf-8"))
    assert exec_manifest["pre_launch_freeze_verified"] is True
    assert exec_manifest["freeze_committed_in_git_head"] == head_sha
    for ck in ("0.5_P_star", "1.0_P_star", "2.0_P_star"):
        cfg_file = manifests_out / exec_manifest["controls"][ck]["config_relpath"]
        assert cfg_file.is_file() and Path(f"{cfg_file}.sha256").is_file()

    # (e) Post-commit tampering (even if `.sha256` sidecar is re-forged!) MUST be caught against `HEAD:<relpath>`!
    tampered = dict(fdoc)
    tampered["M_full"] = 99_999
    write_canonical_infosd_json_with_sha256(freeze_path, tampered)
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
    checks = audit["hypothesis_checks"]
    assert checks["all_controls_pass_Delta_cal_guardrail"] is True
    assert checks["delta_h_family_1p0_gt_0p5"] is True
    assert checks["delta_h_reuse_1p0_gt_0p5"] is True
    assert checks["diminishing_marginal_return_verified"] is True
