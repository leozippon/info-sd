"""Unit and realistic end-to-end tests for S3.5 constant-free Prequential MDL sizing, real M_full extraction,
20-minute DDP timeout & live heartbeat watchdog, and Eq. (3) generalization window pool provenance."""
from __future__ import annotations

import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.build_dual_track_index import (  # noqa: E402
    main as build_dual_track_index_cli,
)
import scripts.panmodal_arena.compute_flagship_sizing as flagship_sizing_module  # noqa: E402
from scripts.panmodal_arena.compute_flagship_sizing import (  # noqa: E402
    PANMODAL_SIZING_SCHEMA,
    compute_prequential_mdl_demand_bits,
    compute_panmodal_calibration_and_sizing,
    fit_prequential_mdl_superfamily_extrapolation,
    main as compute_flagship_sizing_cli,
    resolve_natural_arm_real_tokens,
    resolve_real_m_full_from_megacorpus,
)
from scripts.panmodal_arena.summarize_panmodal_arena import (  # noqa: E402
    EQ3_E_MEM_SOURCE_POOL,
    EQ3_W_DEFINITION,
    summarize_arena_receipts,
)
import src.infosd.distributed_eval as dist_eval  # noqa: E402
import src.infosd.memory_capacity.training as mc_training  # noqa: E402
from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT,
    SEQ_BASE_DIRNAME,
    SEQ_COMPLEMENT_DIRNAME,
    STRUCT3D_BASE_DIRNAME,
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    DualTrackCorpusIndex,
    build_track_a_zero_leakage_index,
)
from src.infosd.panmodal_arena.megacorpus import (  # noqa: E402
    encode_aa20_bytes,
    family_str_to_uint32,
    parse_ncaco_pdb_bytes,
    seq_hash64,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
)
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ARENA_RUN_RECEIPT_SCHEMA,
    CHAMPION_ISD_CANDIDATE_FAMILIES,
    LOG2_20,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.heartbeat_watchdog import (  # noqa: E402
    main as heartbeat_watchdog_cli,
)
from src.infosd.supply_demand.spec import AA20  # noqa: E402
import src.infosd.supply_demand.training as sd_training  # noqa: E402
from src.infosd.supply_demand.training import (  # noqa: E402
    DEFAULT_DDP_TIMEOUT_MINUTES,
    check_live_heartbeat_staleness,
)


def _make_valid_shields(*, include_l3: bool = True) -> dict[str, dict[str, Any]]:
    shields: dict[str, dict[str, Any]] = {
        "holdout_sha256.bin": {"size_bytes": 64, "sha256": "a" * 64},
        "strict_30.dmnd": {"size_bytes": 4096, "sha256": "b" * 64},
        "homolog_50.dmnd": {"size_bytes": 4096, "sha256": "c" * 64},
    }
    if include_l3:
        shields["foldseek_target_unseen_map.json"] = {"size_bytes": 128, "sha256": "d" * 64}
        shields["foldseek_target_db/shield_db"] = {"size_bytes": 8192, "sha256": "e" * 64}
        shields["foldseek_target_db/shield_db.index"] = {"size_bytes": 64, "sha256": "f" * 64}
    return shields


def _make_helical_pdb(seq: str, *, bfactor: float = 91.0) -> bytes:
    from src.infosd.supply_demand.corpus import THREE_TO_ONE

    one_to_three = {v: k for k, v in THREE_TO_ONE.items() if k != "MSE"}
    lines: list[str] = []
    serial = 1
    for i, aa in enumerate(seq):
        res3 = one_to_three[aa]
        theta = 1.745 * float(i)
        z0 = 1.5 * float(i)
        coords = (
            (2.1 * math.cos(theta - 0.4), 2.1 * math.sin(theta - 0.4), z0 - 0.5),
            (2.3 * math.cos(theta), 2.3 * math.sin(theta), z0),
            (2.1 * math.cos(theta + 0.4), 2.1 * math.sin(theta + 0.4), z0 + 0.5),
            (2.4 * math.cos(theta + 0.6), 2.4 * math.sin(theta + 0.6), z0 + 1.1),
        )
        for atom_name, elem, (x, y, z) in zip(("N ", "CA", "C ", "O "), ("N", "C", "C", "O"), coords):
            lines.append(
                f"ATOM  {serial:5d}  {atom_name:<3s} {res3:>3s} A{i + 1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfactor:6.2f}           {elem}\n"
            )
            serial += 1
    lines.append("END\n")
    return "".join(lines).encode("utf-8")


# --------------------------------------------------------------------------- #
# 1. Constant-Free Prequential / Online MDL Codelength & Direct M_full Tests
# --------------------------------------------------------------------------- #


def test_prequential_mdl_exact_closed_form_and_zero_empirical_constants() -> None:
    import ast

    src_text = Path(flagship_sizing_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    numeric_constants = {
        float(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    }
    for forbidden_num in (1.05e8, 220.0 * 72.0, 57_285.0, 350_000.0):
        assert forbidden_num not in numeric_constants, f"Found forbidden numeric constant {forbidden_num}"
    for forbidden_literal in ("1.05e8", "220.0 * 72.0", "57_285", "350_000"):
        assert forbidden_literal not in src_text, f"Found forbidden empirical literal {forbidden_literal!r}"

    d_arm = 1_000_000
    # Construct analytical milestone trajectory:
    # t=0: N=0, dh_u=0.0, dh_s=0.0
    # t=1: E=0.5 (N=500,000), dh_u=0.20, dh_s=0.04, Delta_cal=0.01
    # t=2: E=1.5 (N=1,500,000), dh_u=0.30, dh_s=0.08, Delta_cal=0.02 (calibrated plateau!)
    # t=3: E=3.0 (N=3,000,000), dh_u=0.35, dh_s=0.12, Delta_cal=0.40 (MUST BE EXCLUDED: Delta_cal > 0.25!)
    milestones = [
        {
            "epoch": 0.5,
            "realized_tokens_seen": 500_000,
            "H_unseen_fold_cal": LOG2_20 - 0.20,
            "H_unseen_homolog_at_T_uf": LOG2_20 - 0.24,
            "delta_h_univ_cal": 0.20,
            "delta_h_spec_cal": 0.04,
            "Delta_cal": 0.01,
        },
        {
            "epoch": 1.5,
            "realized_tokens_seen": 1_500_000,
            "H_unseen_fold_cal": LOG2_20 - 0.30,
            "H_unseen_homolog_at_T_uf": LOG2_20 - 0.38,
            "delta_h_univ_cal": 0.30,
            "delta_h_spec_cal": 0.08,
            "Delta_cal": 0.02,
        },
        {
            "epoch": 3.0,
            "realized_tokens_seen": 3_000_000,
            "H_unseen_fold_cal": LOG2_20 - 0.35,
            "H_unseen_homolog_at_T_uf": LOG2_20 - 0.47,
            "delta_h_univ_cal": 0.35,
            "delta_h_spec_cal": 0.12,
            "Delta_cal": 0.40,
        },
    ]
    res = compute_prequential_mdl_demand_bits(milestones, d_arm_real_tokens=d_arm)
    assert res["n_calibrated_milestones"] == 2
    assert res["delta_h_univ_cal_plateau"] == pytest.approx(0.30)
    assert res["delta_h_spec_cal_plateau"] == pytest.approx(0.08)

    # Analytical verification:
    # Full calibrated trajectory up to N=1,500,000:
    # Bin 1 [0, 500k]: dh_u mean = 0.10 -> shortfall to 0.30 is 0.20 -> 500k * 0.20 = 100,000 bits
    # Bin 2 [500k, 1500k]: dh_u mean = 0.25 -> shortfall to 0.30 is 0.05 -> 1000k * 0.05 = 50,000 bits
    # Total K_univ_preq_mdl_bits = 150,000 bits!
    assert res["K_univ_preq_mdl_bits"] == pytest.approx(150_000.0, rel=1e-9)

    # Spec full calibrated trajectory:
    # Bin 1 [0, 500k]: dh_s mean = 0.02 -> shortfall to 0.08 is 0.06 -> 500k * 0.06 = 30,000 bits
    # Bin 2 [500k, 1500k]: dh_s mean = 0.06 -> shortfall to 0.08 is 0.02 -> 1000k * 0.02 = 20,000 bits
    # Total K_spec_preq_mdl_bits = 50,000 bits!
    assert res["K_spec_preq_mdl_bits"] == pytest.approx(50_000.0, rel=1e-9)

    # Pass-1 (E <= 1.0, N <= 1,000,000) linear truncation of Bin 2 at N = 1,000,000 (frac = 0.5):
    # At N = 1,000,000: interpolated dh_u = 0.25 -> Bin 2a [500k, 1000k] mean = 0.225 -> shortfall = 0.075
    # Pass-1 univ = 100,000 + 500,000 * 0.075 = 137,500 bits!
    assert res["pass1_excess_unseen_fold_bits"] == pytest.approx(137_500.0, rel=1e-9)
    # At N = 1,000,000: interpolated dh_s = 0.06 -> Bin 2a [500k, 1000k] mean = 0.05 -> shortfall = 0.03
    # Pass-1 spec = 30,000 + 500,000 * 0.03 = 45,000 bits!
    assert res["pass1_excess_spec_gap_bits"] == pytest.approx(45_000.0, rel=1e-9)

    # Corpus two-part MDL dictionary gain cross-check: D_arm * dh_plateau
    assert res["corpus_mdl_univ_gain_bits"] == pytest.approx(300_000.0, rel=1e-9)
    assert res["corpus_mdl_spec_gain_bits"] == pytest.approx(80_000.0, rel=1e-9)

    # Negative paths: non-positive D_arm or all milestones violating Delta_cal guardrail
    with pytest.raises(ValueError, match="d_arm_real_tokens"):
        compute_prequential_mdl_demand_bits(milestones, d_arm_real_tokens=0)
    with pytest.raises(ValueError, match="No calibrated"):
        compute_prequential_mdl_demand_bits([milestones[-1]], d_arm_real_tokens=d_arm)

    # Power-law fit across M in {500, 1000, 2000} recovers exact sublinear exponent alpha = 0.75
    true_alpha = 0.75
    subset_rows = []
    for m_val in (500, 1000, 2000):
        ks_m = 2.0e6 * ((float(m_val) / 500.0) ** true_alpha)
        subset_rows.append(
            {
                "m_superfamilies": m_val,
                "d_arm_tokens_source": "bundle_split_npz_offsets",
                "prequential_mdl": {
                    "d_arm_real_tokens": m_val * 6300,
                    "delta_h_univ_cal_plateau": 0.30,
                    "delta_h_spec_cal_plateau": 0.06,
                    "K_univ_preq_mdl_bits": 8.0e6,
                    "K_spec_preq_mdl_bits": ks_m,
                    "pass1_excess_unseen_fold_bits": 1.5e6,
                    "pass1_excess_spec_gap_bits": ks_m * 0.25,
                    "corpus_mdl_univ_gain_bits": 2.0e6,
                    "corpus_mdl_spec_gain_bits": ks_m * 0.30,
                },
            }
        )
    fit = fit_prequential_mdl_superfamily_extrapolation(subset_rows, m_full=64_000, n_bootstrap=300)
    assert fit["alpha_hat"] == pytest.approx(true_alpha, abs=1e-9)
    expected_ks_full = (2.0e6 * (4.0**true_alpha)) * ((64_000.0 / 2000.0) ** true_alpha)
    assert fit["K_spec_full_bits"] == pytest.approx(expected_ks_full, rel=1e-9)
    assert fit["K_useful_full_bits"] == pytest.approx(8.0e6 + expected_ks_full, rel=1e-9)


def test_direct_m_full_resolution_and_dual_track_index_family_stamping(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(20261209))
    aa_arr = np.array(list(AA20))
    mega_root = tmp_path / "megacorpus"

    # Track A base: 3 distinct non-zero families (CATH:1.10.10.10, CATH:2.40.50.140, PF:PF00001) + unannotated "" (0)
    # Plus 1 struct3d-only family (CATH:3.30.70.100) -> union = 4 distinct non-zero families!
    seq_fams = ["CATH:1.10.10.10", "CATH:2.40.50.140", "PF:PF00001", ""]
    seq_rows: list[tuple[np.ndarray, int, int]] = []
    kept_seq_0 = ""
    for i in range(8):
        sq = "".join(aa_arr[rng.integers(0, 20, size=56 + i)].tolist())
        if i == 0:
            kept_seq_0 = sq
        tok = encode_aa20_bytes(sq)
        assert tok is not None
        seq_rows.append((tok, family_str_to_uint32(seq_fams[i % len(seq_fams)]), seq_hash64(sq)))

    write_sequence_megacorpus_shard(
        mega_root / SEQ_BASE_DIRNAME / "seq_part00_shard0000",
        seq_rows,
        shard_id="seq_part00_shard0000",
        decontamination_shields=_make_valid_shields(include_l3=False),
        min_free_gib=0.01,
        forbid_root_overlay=False,
    )

    s3d_sq = "".join(aa_arr[rng.integers(0, 20, size=60)].tolist())
    cand_3d = parse_ncaco_pdb_bytes(
        _make_helical_pdb(s3d_sq),
        record_id="AFDB_S3D_0",
        min_plddt=75.0,
        family_str="CATH:3.30.70.100",
    )
    assert cand_3d is not None
    write_struct3d_megacorpus_shard(
        mega_root / STRUCT3D_BASE_DIRNAME / "struct3d_part00_shard0000",
        [(cand_3d, np.zeros(len(s3d_sq), dtype=np.uint8))],
        shard_id="struct3d_part00_shard0000",
        decontamination_shields=_make_valid_shields(include_l3=True),
        min_free_gib=0.01,
        forbid_root_overlay=False,
    )

    # Track B complement shard: 1 duplicate sequence (carrying CATH:8.88.88.88, MUST BE DROPPED by dedup!)
    # and 1 genuinely new sequence (carrying CATH:9.90.90.10) -> Track B union = 4 + 1 = 5!
    tok_dup = encode_aa20_bytes(kept_seq_0)
    sq_new = "".join(aa_arr[rng.integers(0, 20, size=64)].tolist())
    tok_new = encode_aa20_bytes(sq_new)
    assert tok_dup is not None and tok_new is not None
    comp_dir = mega_root / SEQ_COMPLEMENT_DIRNAME / "seq_open_comp_part00_shard0000"
    write_sequence_megacorpus_shard(
        comp_dir,
        [
            (tok_dup, family_str_to_uint32("CATH:8.88.88.88"), seq_hash64(kept_seq_0)),
            (tok_new, family_str_to_uint32("CATH:9.90.90.10"), seq_hash64(sq_new)),
        ],
        shard_id="seq_open_comp_part00_shard0000",
        decontamination_shields={"holdout_sha256.bin": {"size_bytes": 64, "sha256": "a" * 64}},
        min_free_gib=0.01,
        forbid_root_overlay=False,
    )
    cm_p = comp_dir / "shard_manifest.json"
    cm_doc = json.loads(cm_p.read_text(encoding="utf-8"))
    cm_doc["corpus_track"] = CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT
    write_json_with_sha256(cm_p, cm_doc)

    # 1) Raw library index (without pre-stamped composition count) -> resolves via exact_megacorpus_family_id_union
    raw_ta_doc = build_track_a_zero_leakage_index(mega_root, verify_binary_sha256=True)
    assert "n_distinct_annotated_families" not in raw_ta_doc["composition"]
    res_union = resolve_real_m_full_from_megacorpus(track_index_doc=raw_ta_doc, megacorpus_dir=mega_root)
    assert res_union["m_full"] == 4
    assert res_union["m_full_source"] == "exact_megacorpus_family_id_union"

    # 2) Build via CLI `build_dual_track_index.py` -> stamps exact count into composition & seals .sha256
    rc = build_dual_track_index_cli(
        [
            "--megacorpus-root",
            str(mega_root),
            "--skip-bifurcation-plan",
            "--min-free-gib",
            "0.01",
            "--allow-root-overlay",
        ]
    )
    assert rc == 0
    ta_loaded = DualTrackCorpusIndex.load(mega_root / TRACK_A_DEFAULT_INDEX_FILENAME, megacorpus_root=mega_root)
    tb_loaded = DualTrackCorpusIndex.load(mega_root / TRACK_B_DEFAULT_INDEX_FILENAME, megacorpus_root=mega_root)
    assert ta_loaded.payload["composition"]["n_distinct_annotated_families"] == 4
    # Duplicate sequence carrying CATH:8.88.88.88 was dropped by dedup, so Track B has 5 (not 6!)
    assert tb_loaded.payload["composition"]["n_distinct_annotated_families"] == 5

    res_manifest = resolve_real_m_full_from_megacorpus(track_index_doc=tb_loaded.payload, megacorpus_dir=None)
    assert res_manifest == {"m_full": 5, "m_full_source": "index_manifest_composition"}

    # 3) Explicit CLI fallback when no megacorpus index/dir is provided
    res_cli = resolve_real_m_full_from_megacorpus(track_index_doc=None, megacorpus_dir=None, fallback_m_full=123_456)
    assert res_cli == {"m_full": 123_456, "m_full_source": "cli_explicit"}

    # 4) Fail fast when no source is provided
    with pytest.raises(ValueError, match="Cannot resolve M_full"):
        resolve_real_m_full_from_megacorpus(track_index_doc=None, megacorpus_dir=None, fallback_m_full=None)


# --------------------------------------------------------------------------- #
# 2. 20-Minute DDP Default Timeout & Live Heartbeat Stall Detector Tests
# --------------------------------------------------------------------------- #


def test_ddp_20_minute_default_timeout_and_env_override() -> None:
    assert DEFAULT_DDP_TIMEOUT_MINUTES == 20
    assert sd_training.DEFAULT_DDP_TIMEOUT_MINUTES == 20
    assert mc_training.DEFAULT_DDP_TIMEOUT_MINUTES == 20
    assert dist_eval.DEFAULT_EVAL_DDP_TIMEOUT_MINUTES == 20

    captured_sd: list[datetime.timedelta] = []
    with (
        patch.dict(os.environ, {"WORLD_SIZE": "2", "RANK": "0", "LOCAL_RANK": "0"}, clear=False),
        patch.object(sd_training.dist, "is_initialized", return_value=False),
        patch.object(sd_training.torch.cuda, "is_available", return_value=False),
        patch.object(
            sd_training.dist,
            "init_process_group",
            side_effect=lambda **kw: captured_sd.append(kw["timeout"]),
        ),
    ):
        os.environ.pop("PLM_DDP_TIMEOUT_MINUTES", None)
        sd_training.setup_distributed(device="cpu")
        assert captured_sd[-1] == datetime.timedelta(minutes=20)

        # Verify override below legacy 60-min clamp works cleanly via max(1, ...)
        os.environ["PLM_DDP_TIMEOUT_MINUTES"] = "5"
        sd_training.setup_distributed(device="cpu")
        assert captured_sd[-1] == datetime.timedelta(minutes=5)

    captured_eval: list[datetime.timedelta] = []
    with (
        patch.dict(os.environ, {"WORLD_SIZE": "2", "RANK": "0", "LOCAL_RANK": "0"}, clear=False),
        patch.object(dist_eval.dist, "is_initialized", return_value=False),
        patch.object(dist_eval.torch.cuda, "is_available", return_value=False),
        patch.object(
            dist_eval.dist,
            "init_process_group",
            side_effect=lambda **kw: captured_eval.append(kw["timeout"]),
        ),
    ):
        os.environ.pop("PLM_DDP_TIMEOUT_MINUTES", None)
        dist_eval.init_standalone_eval_dist(preferred_device="cpu")
        assert captured_eval[-1] == datetime.timedelta(minutes=20)

        dist_eval.init_standalone_eval_dist(preferred_device="cpu", timeout_minutes=3)
        assert captured_eval[-1] == datetime.timedelta(minutes=3)


def test_live_heartbeat_staleness_helper_cli_and_cluster_watchdog(tmp_path: Path) -> None:
    missing_p = tmp_path / "missing.live.json"
    rep_miss = check_live_heartbeat_staleness(missing_p, max_stale_sec=900.0, now_epoch_sec=2_000_000.0)
    assert rep_miss == {
        "exists": False,
        "is_stale": True,
        "age_sec": None,
        "global_step": None,
        "active_phase": None,
        "reason": "missing_live_json",
    }

    base_dt = datetime.datetime(2026, 12, 9, 12, 0, 0, tzinfo=datetime.timezone.utc)
    base_ts = base_dt.timestamp()
    live_p = tmp_path / "run_alpha.live.json"
    live_p.write_text(
        json.dumps(
            {
                "run_id": "run_alpha",
                "global_step": 4250,
                "active_phase": "mlm_15",
                "updated_utc": base_dt.isoformat(),
            }
        ),
        encoding="utf-8",
    )

    rep_fresh = check_live_heartbeat_staleness(live_p, max_stale_sec=900.0, now_epoch_sec=base_ts + 120.0)
    assert rep_fresh["exists"] is True
    assert rep_fresh["is_stale"] is False
    assert rep_fresh["age_sec"] == pytest.approx(120.0)
    assert rep_fresh["global_step"] == 4250
    assert rep_fresh["active_phase"] == "mlm_15"
    assert rep_fresh["reason"] == "fresh_updated_utc"

    rep_stale = check_live_heartbeat_staleness(live_p, max_stale_sec=900.0, now_epoch_sec=base_ts + 1501.0)
    assert rep_stale["exists"] is True
    assert rep_stale["is_stale"] is True
    assert rep_stale["age_sec"] == pytest.approx(1501.0)
    assert rep_stale["global_step"] == 4250
    assert rep_stale["active_phase"] == "mlm_15"
    assert "stale_updated_utc" in rep_stale["reason"]

    # Fallback to file st_mtime when updated_utc is absent (e.g. S3.4 _live.json format)
    mtime_p = tmp_path / "pure_seq_live.json"
    mtime_p.write_text(json.dumps({"run_id": "pure_seq_run", "global_step": 88, "train_mode": "wsd"}), encoding="utf-8")
    os.utime(mtime_p, (base_ts, base_ts))
    rep_mtime = check_live_heartbeat_staleness(mtime_p, max_stale_sec=900.0, now_epoch_sec=base_ts + 950.0)
    assert rep_mtime["is_stale"] is True
    assert rep_mtime["age_sec"] == pytest.approx(950.0)
    assert rep_mtime["global_step"] == 88
    assert rep_mtime["active_phase"] == "wsd"
    assert "stale_file_mtime" in rep_mtime["reason"]

    # CLI exit codes (--fail-on-stale)
    assert (
        heartbeat_watchdog_cli(
            ["--live-json", str(live_p), "--max-stale-sec", "900", "--now-epoch-sec", str(base_ts + 60.0), "--fail-on-stale"]
        )
        == 0
    )
    assert (
        heartbeat_watchdog_cli(
            ["--live-json", str(live_p), "--max-stale-sec", "900", "--now-epoch-sec", str(base_ts + 1600.0), "--fail-on-stale"]
        )
        == 2
    )

    # Verify scratch cluster watchdog helper (`Running` startup grace vs `>25 min` stall alert)
    watchdog_path = Path(
        "/home/lzp/.gemini/antigravity-cli/brain/f9bb5faa-b1d1-4a80-bece-33191f593689/scratch/check_cluster_heartbeat_watchdog.py"
    )
    if watchdog_path.is_file():
        spec = importlib.util.spec_from_file_location("check_cluster_heartbeat_watchdog", watchdog_path)
        assert spec is not None and spec.loader is not None
        wd_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wd_mod)

        # Within startup grace -> never flagged stalled even if live.json hasn't synced yet
        grace_res = wd_mod.evaluate_running_job_heartbeat(
            job_name="c08-s35-epi-l0-m2000",
            job_id="job-test-1",
            job_status_code=10002,
            running_elapsed_sec=600.0,
            live_json_path=missing_p,
            max_stale_sec=1500.0,
            startup_grace_sec=1500.0,
            now_epoch_sec=base_ts + 2000.0,
        )
        assert grace_res["stalled"] is False

        # Running > 25 min with > 25 min stale live.json -> flagged stalled!
        stall_res = wd_mod.evaluate_running_job_heartbeat(
            job_name="c08-s35-epi-l0-m2000",
            job_id="job-test-1",
            job_status_code=10002,
            running_elapsed_sec=2400.0,
            live_json_path=live_p,
            max_stale_sec=1500.0,
            startup_grace_sec=1500.0,
            now_epoch_sec=base_ts + 2000.0,
        )
        assert stall_res["stalled"] is True
        assert stall_res["action"] == "stall_alert"


# --------------------------------------------------------------------------- #
# 3. Eq. (3) W = E_mem / E_gen Pool Provenance & Live Pan-Modal Natural-Subset Sizing Tests
# --------------------------------------------------------------------------- #


def test_eq3_window_pool_provenance_and_live_panmodal_prequential_mdl_sizing(tmp_path: Path) -> None:
    fam_a, fam_b = CHAMPION_ISD_CANDIDATE_FAMILIES

    # Build controlled pure_random sat3600 + synthetic_gt_100m + synthetic_gt_hetero + natural M500/M1000/M2000
    dual_pool_recs: list[dict[str, Any]] = []
    natural_subset_recs: list[dict[str, Any]] = []
    hetero_recs: list[dict[str, Any]] = []

    for fam, c_asym in ((fam_a, 0.69), (fam_b, 0.63)):
        dual_pool_recs.append(
            {
                "schema": ARENA_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": f"pr_sat3600_{fam}",
                "pool_type": "pure_random",
                "parameter_counts": {"P_total": 2_000_000, "P_active": 850_000},
                "run_spec": {"epochs": 3600, "model_spec": {"arch_family": fam, "scale_tier": "2m"}},
                "milestones": [
                    {
                        "epoch": ep,
                        "c_total_bpp": float(c_asym * ((ep**1.5) / ((500.0**1.5) + (ep**1.5)))),
                    }
                    for ep in (50, 200, 500, 1000, 1800, 2700, 3600)
                ],
            }
        )
        for container, tag, dh_u in (
            (dual_pool_recs, "synthetic_gt_100m_arena", 1.36 if fam == fam_a else 1.32),
            (hetero_recs, "synthetic_gt_hetero", 1.25 if fam == fam_a else 1.21),
        ):
            m1 = {"epoch": 4, "delta_h_univ_cal": dh_u * 0.90, "Delta_cal": 0.002}
            m2 = {"epoch": 12, "delta_h_univ_cal": dh_u, "Delta_cal": 0.003, "delta_h_spec_cal": 0.20}
            container.append(
                {
                    "schema": ARENA_RUN_RECEIPT_SCHEMA,
                    "status": "complete",
                    "run_id": f"{tag}_{fam}",
                    "pool_type": "synthetic",
                    "parameter_counts": {"P_total": 95_000_000, "P_active": 35_000_000},
                    "online_guardrail": {"max_delta_cal_observed": 0.003, "guardrail_violated": False},
                    "run_spec": {
                        "epochs": 12,
                        "objective": "mlm_15",
                        "extra_tags": {"arena_track": tag},
                        "model_spec": {"arch_family": fam, "scale_tier": "35m_iso_active"},
                    },
                    "milestones": [m1, m2],
                    "final_milestone": m2,
                }
            )

        for m_val, d_tok in ((500, 3_131_043), (1000, 6_369_469), (2000, 12_659_061)):
            dh_u_n = 0.320 if fam == fam_a else 0.312
            dh_s_n = (0.070 if fam == fam_a else 0.068) * ((float(m_val) / 500.0) ** (-0.22))
            ms_nat = [
                {
                    "epoch": 4,
                    "realized_tokens_seen": 4 * d_tok,
                    "delta_h_univ_cal": dh_u_n * 0.85,
                    "delta_h_spec_cal": dh_s_n * 0.60,
                    "Delta_cal": 0.001,
                },
                {
                    "epoch": 12,
                    "realized_tokens_seen": 12 * d_tok,
                    "delta_h_univ_cal": dh_u_n,
                    "delta_h_spec_cal": dh_s_n,
                    "Delta_cal": 0.002,
                    "b_ext_3d_cal": 0.24,
                    "b_ext_homolog_cal": 0.03,
                },
            ]
            natural_subset_recs.append(
                {
                    "schema": ARENA_RUN_RECEIPT_SCHEMA,
                    "status": "complete",
                    "run_id": f"nat_m{m_val}_{fam}",
                    "pool_type": "natural",
                    "parameter_counts": {"P_total": 95_000_000, "P_active": 35_000_000},
                    "online_guardrail": {"max_delta_cal_observed": 0.002, "guardrail_violated": False},
                    "run_spec": {
                        "epochs": 12,
                        "natural_arm_id": f"M{m_val}",
                        "d_arm_real_tokens": d_tok,
                        "model_spec": {"arch_family": fam, "scale_tier": "35m_iso_active"},
                    },
                    "milestones": ms_nat,
                    "final_milestone": ms_nat[-1],
                }
            )

    # 1) Verify `summarize_arena_receipts` stamps Eq. (3) pool provenance on synthetic & natural tables
    arena_sum = summarize_arena_receipts([*dual_pool_recs, *hetero_recs, *natural_subset_recs])
    syn_by_id = {r["run_id"]: r for r in arena_sum["synthetic_arena_results"]}
    r_100m = syn_by_id[f"synthetic_gt_100m_arena_{fam_a}"]
    r_het = syn_by_id[f"synthetic_gt_hetero_{fam_a}"]
    assert r_100m["E_mem_source_pool"] == EQ3_E_MEM_SOURCE_POOL == "pure_random_sat3600"
    assert r_100m["E_gen_source_pool"] == "synthetic_gt_100m"
    assert r_100m["W_definition"] == EQ3_W_DEFINITION == "eq3_dual_pool_E_mem_pure_random_over_E_gen_structured"
    # m1 at epoch=4 is exact 0.90 * peak -> E_gen_epochs == 4.0, W_window == E_mem / 4.0!
    assert r_100m["E_gen_epochs"] == pytest.approx(4.0, rel=1e-6)
    assert r_100m["W_window"] == pytest.approx(r_100m["E_mem_epochs"] / 4.0, rel=1e-6)
    assert r_het["E_gen_source_pool"] == "synthetic_gt_hetero"

    nat_arms = arena_sum["step2_natural_subsets"][fam_a]["arms"]
    assert nat_arms["M2000"]["E_mem_source_pool"] == "pure_random_sat3600"
    assert nat_arms["M2000"]["E_gen_source_pool"] == "natural_subset_M2000"
    assert nat_arms["M2000"]["W_definition"] == "eq3_dual_pool_E_mem_pure_random_over_E_gen_structured"

    # 2) Verify `compute_panmodal_calibration_and_sizing` stamps Eq. (3) pool provenance across all 3 structured pools
    sizing_doc = compute_panmodal_calibration_and_sizing(
        dual_pool_receipts=dual_pool_recs,
        natural_subset_receipts=natural_subset_recs,
        hetero_receipts=hetero_recs,
        track_a_index_doc={
            "schema": "panmodal_stage3_track_a_zero_leakage_index",
            "track_id": TRACK_A_ID,
            "total_sequences": 1000,
            "total_sequence_tokens": 200_000,
            "total_structures_3d": 100,
            "total_residues_3d": 20_000,
            "composition": {"n_distinct_annotated_families": 80_000},
            "seq_shards": [],
            "struct3d_shards": [],
        },
        n_bootstrap=200,
    )
    assert sizing_doc["schema"] == PANMODAL_SIZING_SCHEMA
    assert sizing_doc["m_full"] == 80_000
    assert sizing_doc["m_full_source"] == "index_manifest_composition"
    cand_a = sizing_doc["champion_head_to_head"]["candidates"][fam_a]
    assert cand_a["synthetic_gt_100m_by_tier"]["35m_iso_active"]["E_gen_source_pool"] == "synthetic_gt_100m"
    assert cand_a["synthetic_gt_hetero_by_tier"]["35m_iso_active"]["E_gen_source_pool"] == "synthetic_gt_hetero"
    assert cand_a["natural_subsets_by_tier"]["35m_iso_active"]["M1000"]["E_gen_source_pool"] == "natural_subset_M1000"
    assert cand_a["natural_subsets_by_tier"]["35m_iso_active"]["M1000"]["E_mem_source_pool"] == "pure_random_sat3600"
    assert (
        cand_a["natural_subsets_by_tier"]["35m_iso_active"]["M1000"]["W_definition"]
        == "eq3_dual_pool_E_mem_pure_random_over_E_gen_structured"
    )

    # 3) Realistic end-to-end verification on actual repository dual-pool and natural-subset receipts + s3_4_expanded_bundle
    live_panmodal_root = REPO_ROOT / "results/flagship_sizing_and_pretraining/panmodal_flagship"
    live_bundle = REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle"
    if (live_panmodal_root / "step1_dual_pool/runs").is_dir() and (live_panmodal_root / "step2_natural_subsets/runs").is_dir() and live_bundle.is_dir():
        d_m500, src_m500 = resolve_natural_arm_real_tokens("M500", natural_bundle_dir=live_bundle)
        d_m1000, _ = resolve_natural_arm_real_tokens("M1000", natural_bundle_dir=live_bundle)
        d_m2000, _ = resolve_natural_arm_real_tokens("M2000", natural_bundle_dir=live_bundle)
        assert (d_m500, d_m1000, d_m2000) == (3_131_043, 6_369_469, 12_659_061)
        assert src_m500 == "bundle_split_npz_offsets"

        out_live = tmp_path / "live_panmodal_preq_sizing.json"
        rc_live = compute_flagship_sizing_cli(
            [
                "--dual-pool-runs-dir",
                str(live_panmodal_root / "step1_dual_pool/runs"),
                "--natural-subset-runs-dir",
                str(live_panmodal_root / "step2_natural_subsets/runs"),
                "--natural-bundle-dir",
                str(live_bundle),
                "--megacorpus-index-dir",
                str(live_panmodal_root / "megacorpus_indices"),
                "--output-json",
                str(out_live),
                "--n-bootstrap",
                "200",
            ]
        )
        assert rc_live == 0
        live_doc = json.loads(out_live.read_text(encoding="utf-8"))
        assert live_doc["superfamily_demand_extrapolation"]["demand_estimation_method"] == "constant_free_prequential_online_mdl"
        assert live_doc["superfamily_demand_extrapolation"]["empirical_conversion_constants_used"] is False
        assert 0.20 < live_doc["superfamily_demand_extrapolation"]["alpha_hat"] < 1.0
        assert live_doc["prequential_mdl_demand"]["K_useful_preq_mdl_full_bits"] > 0.0
        assert live_doc["s3_4_saturated_subset_cross_validation"] is not None
        assert live_doc["s3_4_saturated_subset_cross_validation"]["K_useful_full_bits"] > 0.0
