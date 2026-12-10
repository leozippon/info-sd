"""Unit and real-binary integration tests for the pre-shield panel overlap audit, shield split lists, and net backtest."""
from __future__ import annotations

import ast
import gzip
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.build_panmodal_zero_leakage_corpus import (  # noqa: E402
    build_ncaco_pdb_from_ca_trace,
    parse_ncaco_pdb_lines,
    save_fast_packed_split_npz,
)
from scripts.panmodal_arena.stream_xirang_panmodal_megacorpus import (  # noqa: E402
    prepare_consolidated_3layer_shield,
)
from scripts.pure_sequence_flagship.audit_pre_shield_panel_net_backtest import (  # noqa: E402
    SHIELDED_HOMOLOG_HOLDOUT_SPLITS,
    audit_track_a_shield_status,
    detect_exact_and_diamond_overlaps,
    load_split_with_decoded_sequences,
    resolve_diamond_binary,
    summarize_filtered_panel_bits,
    verify_sha256_sidecar,
)
from src.infosd.pure_sequence_flagship import AA20, LOG2_20  # noqa: E402
from src.infosd.supply_demand.corpus import (  # noqa: E402
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    save_packed_split_npz,
    seq_sha256,
    sha256_file,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402


def _rand_aa20_seq(rng: np.random.Generator, length: int) -> str:
    aa_arr = np.array(list(AA20))
    return "".join(aa_arr[rng.integers(0, len(AA20), size=int(length))].tolist())


def _mutate_to_identity(seq: str, identity_frac: float, rng: np.random.Generator) -> str:
    chars = list(seq)
    n = len(chars)
    n_keep = int(round(float(identity_frac) * n))
    for idx in rng.choice(n, size=max(0, n - n_keep), replace=False):
        orig = chars[int(idx)]
        alts = [ch for ch in AA20 if ch != orig]
        chars[int(idx)] = alts[int(rng.integers(0, len(alts)))]
    return "".join(chars)


def _extract_string_tuples_from_for_loops(py_path: Path) -> list[tuple[str, ...]]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: list[tuple[str, ...]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Tuple):
            if all(isinstance(elt, ast.Constant) and isinstance(elt.value, str) for elt in node.iter.elts):
                found.append(tuple(str(elt.value) for elt in node.iter.elts))  # type: ignore[attr-defined]
    return found


def test_shield_split_lists_include_m500_and_m1000_and_end_to_end_shield(tmp_path: Path) -> None:
    expected = (
        "eval_unseen_homolog_M500",
        "eval_unseen_homolog_M1000",
        "eval_unseen_homolog_M2000",
        "eval_unseen_homolog_s3_4_expanded_balanced_full",
    )
    assert SHIELDED_HOMOLOG_HOLDOUT_SPLITS == expected

    enrich_py = REPO_ROOT / "scripts/pure_sequence_flagship/enrich_full_pure_sequence_corpus.py"
    streamer_py = REPO_ROOT / "scripts/panmodal_arena/stream_xirang_panmodal_megacorpus.py"
    assert expected in _extract_string_tuples_from_for_loops(enrich_py)
    assert expected in _extract_string_tuples_from_for_loops(streamer_py)

    # End-to-end check that `prepare_consolidated_3layer_shield` ingests M500 & M1000 into holdout_sha256.bin & homolog_50.dmnd
    rng = np.random.Generator(np.random.PCG64(20261209))
    pure_seq_dir = tmp_path / "pure_seq_mini"
    (pure_seq_dir / "splits").mkdir(parents=True)
    uf_seq = _rand_aa20_seq(rng, 72)
    m500_seq = _rand_aa20_seq(rng, 76)
    m1000_seq = _rand_aa20_seq(rng, 80)

    save_fast_packed_split_npz(
        pure_seq_dir / "splits/eval_unseen_fold.npz",
        [AnnotatedSequence(seq_id="UF_0001", sequence=uf_seq, cath_h="9.90.90.10", cath_t="9.90.90")],
    )
    save_fast_packed_split_npz(
        pure_seq_dir / "splits/eval_unseen_homolog_M500.npz",
        [AnnotatedSequence(seq_id="M500_H01", sequence=m500_seq, cath_h="1.10.10.10", cath_t="1.10.10")],
    )
    save_fast_packed_split_npz(
        pure_seq_dir / "splits/eval_unseen_homolog_M1000.npz",
        [AnnotatedSequence(seq_id="M1000_H01", sequence=m1000_seq, cath_h="2.40.50.10", cath_t="2.40.50")],
    )
    write_json_with_sha256(
        pure_seq_dir / "bundle_manifest.json",
        {"schema": BUNDLE_SCHEMA, "unseen_fold_topologies": ["9.90.90"], "benchmarks": {}},
    )

    ipr_dir = tmp_path / "interpro"
    ipr_dir.mkdir()
    with gzip.open(ipr_dir / "interpro.xml.gz", "wt", encoding="utf-8") as fh:
        fh.write(
            '<interprodb><interpro id="IPR999999"><member_list>'
            '<db_xref dbkey="G3DSA:9.90.90.10"/>'
            "</member_list></interpro></interprodb>\n"
        )
    with gzip.open(ipr_dir / "protein2ipr.dat.gz", "wt", encoding="utf-8") as fh:
        fh.write("U90001\tIPR999999\tHeldOut\tG3DSA:9.90.90.10\t1\t70\n")

    wt_dir = tmp_path / "wt_3d"
    wt_dir.mkdir()
    u_sha = seq_sha256(uf_seq)
    ca_trace = np.stack(
        [np.arange(len(uf_seq)) * 3.8, np.zeros(len(uf_seq)), np.zeros(len(uf_seq))], axis=-1
    )
    _, coords_ncaco, _, _ = parse_ncaco_pdb_lines(
        build_ncaco_pdb_from_ca_trace(uf_seq, ca_trace, bfactor=90.0).splitlines()
    )
    u_npz = wt_dir / "backbones" / u_sha[:2] / f"{u_sha}.npz"
    u_npz.parent.mkdir(parents=True)
    np.savez_compressed(
        u_npz,
        coords=coords_ncaco,
        res_mask=np.ones(len(uf_seq), dtype=np.bool_),
        sequence=np.asarray(uf_seq),
    )
    write_json_with_sha256(
        wt_dir / "manifest.json",
        {
            "schema": "wt_backbones_3d_manifest_v1",
            "entries": {
                u_sha: {
                    "seq_sha256": u_sha,
                    "resolved": True,
                    "npz_relpath": f"backbones/{u_sha[:2]}/{u_sha}.npz",
                    "tags": ["r1_proteingym_217"],
                }
            },
        },
    )

    shield_dir = tmp_path / "shield_out"
    manifest = prepare_consolidated_3layer_shield(
        shield_dir=shield_dir,
        work_dir=tmp_path / "work",
        s3_4_bundle_dir=pure_seq_dir,
        diamond_bin=REPO_ROOT / "external/tools/diamond/diamond",
        foldseek_tarball_or_bin=REPO_ROOT / "external/tools/foldseek-linux-avx2.tar.gz",
        wt_backbones_3d_dir=wt_dir,
        interpro_dir=ipr_dir,
        threads=4,
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    assert manifest["layer2"]["homolog_50_by_source"]["eval_unseen_homolog_M500"] == 1
    assert manifest["layer2"]["homolog_50_by_source"]["eval_unseen_homolog_M1000"] == 1

    shield_audit = audit_track_a_shield_status(
        {
            "eval_unseen_homolog_M500": {"seq_ids": ["M500_H01"], "sequences": [m500_seq]},
            "eval_unseen_homolog_M1000": {"seq_ids": ["M1000_H01"], "sequences": [m1000_seq]},
        },
        megacorpus_dir=tmp_path,
    )
    assert shield_audit["shield_patch_verified"]["enrich_s3_4_full_corpus_patched"] is True
    assert shield_audit["shield_patch_verified"]["stream_xirang_panmodal_megacorpus_patched"] is True


def test_verify_sha256_sidecar_happy_and_negative_paths(tmp_path: Path) -> None:
    payload = tmp_path / "artifact.bin"
    payload.write_bytes(b"canonical_pure_seq_payload_bytes")
    digest = sha256_file(payload)

    # Missing sidecar -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match="sidecar"):
        verify_sha256_sidecar(payload)

    sidecar = Path(f"{payload}.sha256")
    sidecar.write_text(f"{digest}  artifact.bin\n", encoding="utf-8")
    assert verify_sha256_sidecar(payload) == digest

    # Corrupted payload -> ValueError
    payload.write_bytes(b"corrupted_pure_seq_payload_bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_sha256_sidecar(payload)

    # Malformed sidecar -> ValueError
    sidecar.write_text("not_a_sha256_hex\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed SHA-256"):
        verify_sha256_sidecar(payload)


def test_overlap_detector_exact_and_real_diamond_homology(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(424242))
    train_seqs = [_rand_aa20_seq(rng, 120) for _ in range(12)]
    train_recs = [
        AnnotatedSequence(seq_id=f"TR_{i:04d}", sequence=sq, cath_h="1.10.10.10", cath_t="1.10.10")
        for i, sq in enumerate(train_seqs)
    ]
    train_npz = tmp_path / "train.npz"
    save_packed_split_npz(train_npz, train_recs)
    train_store, train_ids, _, _ = load_split_with_decoded_sequences(train_npz)

    exact_dup_seq = train_seqs[3]
    homolog_72pct_seq = _mutate_to_identity(train_seqs[7], 0.75, rng)
    sub50_homolog_seq = _mutate_to_identity(train_seqs[9], 0.20, rng)  # < 30% clean
    clean_uf_seq = _rand_aa20_seq(rng, 115)
    leak_uf_45pct_seq = _mutate_to_identity(train_seqs[1], 0.48, rng)  # >= 30% leak on unseen_fold

    diamond_bin = resolve_diamond_binary()
    assert diamond_bin is not None

    work_dir = tmp_path / "scratch_work"
    res = detect_exact_and_diamond_overlaps(
        train_store,
        train_ids,
        {
            "eval_unseen_homolog_M500": {
                "seq_ids": ["H_CLEAN_0", "H_EXACT_1", "H_DM72_2", "H_CLEAN_3"],
                "sequences": [
                    _rand_aa20_seq(rng, 118),
                    exact_dup_seq,
                    homolog_72pct_seq,
                    sub50_homolog_seq,
                ],
                "cath_hs": ["1.10.10.10"] * 4,
            },
            "eval_unseen_homolog_M2000": {
                "seq_ids": ["M2K_0", "M2K_1"],
                "sequences": [_rand_aa20_seq(rng, 110), _rand_aa20_seq(rng, 125)],
                "cath_hs": ["2.60.40.10", "3.40.50.10"],
            },
            "eval_unseen_fold": {
                "seq_ids": ["UF_CLEAN_0", "UF_LEAK45_1"],
                "sequences": [clean_uf_seq, leak_uf_45pct_seq],
                "cath_hs": ["9.90.90.10", "9.90.90.20"],
            },
        },
        diamond_bin=diamond_bin,
        work_dir=work_dir,
        diamond_threads=4,
    )

    m500 = res["splits"]["eval_unseen_homolog_M500"]
    assert m500["n_exact_sha256_overlap"] == 1
    assert m500["n_diamond_ge_50pct_overlap"] == 2
    assert m500["n_diamond_ge_50pct_non_exact"] == 1
    assert m500["n_excluded_union"] == 2
    assert m500["n_clean_after_exclusion"] == 2
    assert m500["overlapping_exact_seq_ids"] == ["H_EXACT_1"]
    assert m500["overlapping_union_seq_ids"] == ["H_EXACT_1", "H_DM72_2"]

    m2000 = res["splits"]["eval_unseen_homolog_M2000"]
    assert m2000["n_exact_sha256_overlap"] == 0
    assert m2000["n_diamond_ge_50pct_overlap"] == 0
    assert m2000["n_excluded_union"] == 0

    uf = res["splits"]["eval_unseen_fold"]
    assert uf["n_exact_sha256_overlap"] == 0
    assert uf["n_diamond_ge_30pct_overlap"] == 1
    assert uf["overlapping_union_seq_ids"] == ["UF_LEAK45_1"]

    # Temporary DIAMOND scratch directory must be cleaned up unconditionally
    assert list(work_dir.glob("pre_shield_overlap_audit_*")) == []


def test_net_metric_filtering_and_three_tier_conservation() -> None:
    # 4 sequences: indices 0, 2 are clean homologs (uncertain logits -> higher CE);
    # index 1 is an exact overlap and index 3 is a >=50% DIAMOND overlap (confident logits -> low CE).
    z_clean_0 = torch.zeros((10, 20), dtype=torch.float32)
    z_clean_0[:, 0] = 1.2
    y_0 = torch.zeros((10,), dtype=torch.long)

    z_leak_exact_1 = torch.zeros((10, 20), dtype=torch.float32)
    z_leak_exact_1[:, 1] = 5.0
    y_1 = torch.ones((10,), dtype=torch.long)

    z_clean_2 = torch.zeros((15, 20), dtype=torch.float32)
    z_clean_2[:, 2] = 0.9
    y_2 = torch.full((15,), 2, dtype=torch.long)

    z_leak_dm_3 = torch.zeros((12, 20), dtype=torch.float32)
    z_leak_dm_3[:, 3] = 4.5
    y_3 = torch.full((12,), 3, dtype=torch.long)

    lengths = [100, 80, 150, 120]
    t_uf = 1.04
    h_uf_raw = 3.88
    h_uf_cal = 3.875
    h_tr_raw = 3.51
    h_tr_cal = 3.508

    summary = summarize_filtered_panel_bits(
        [z_clean_0, z_leak_exact_1, z_clean_2, z_leak_dm_3],
        [y_0, y_1, y_2, y_3],
        lengths,
        excluded_exact_indices={1},
        excluded_diamond_50pct_indices={1, 3},
        optimal_temperature_uf=t_uf,
        h_unseen_fold_raw=h_uf_raw,
        h_unseen_fold_cal=h_uf_cal,
        h_train_raw=h_tr_raw,
        h_train_cal=h_tr_cal,
    )

    all_b = summary["all_records"]
    net_ex_b = summary["net_excluding_exact_only"]
    net_b = summary["net_zero_overlap"]
    exc_b = summary["excluded_only"]
    dlt_b = summary["net_minus_all_delta"]

    assert all_b["n_sequences"] == 4
    assert all_b["total_residues"] == 450
    assert net_ex_b["n_sequences_clean"] == 3
    assert net_ex_b["n_excluded_exact"] == 1
    assert net_ex_b["total_residues_clean"] == 370
    assert net_ex_b["calibrated_bits_per_res"] > all_b["calibrated_bits_per_res"]
    assert net_b["n_sequences_clean"] == 2
    assert net_b["n_excluded_exact"] == 1
    assert net_b["n_excluded_diamond_50pct"] == 2
    assert net_b["n_excluded_diamond_50pct_non_exact"] == 1
    assert net_b["n_excluded_total"] == 2
    assert net_b["total_residues_clean"] == 250
    assert exc_b is not None and exc_b["total_residues"] == 200

    # Excluding memorized overlaps strictly raises H_unseen_homolog and lowers delta_h_spec_cal
    assert net_b["calibrated_bits_per_res"] > all_b["calibrated_bits_per_res"]
    assert net_b["delta_h_spec_cal"] < all_b["delta_h_spec_cal"]

    # Exact residue-weighted mixture decomposition: 450 * H_all == 250 * H_net + 200 * H_excl
    lhs = all_b["total_residues"] * all_b["calibrated_bits_per_res"]
    rhs = (
        net_b["total_residues_clean"] * net_b["calibrated_bits_per_res"]
        + exc_b["total_residues"] * exc_b["calibrated_bits_per_res"]
    )
    assert abs(lhs - rhs) < 1e-11

    # Delta sign symmetry: d(delta_h_spec_cal) == -d(H_unseen_homolog_cal)
    assert dlt_b is not None
    assert (
        abs(
            dlt_b["H_unseen_homolog_cal_net_minus_all_bits_per_res"]
            + dlt_b["delta_h_spec_cal_net_minus_all_bits_per_res"]
        )
        < 1e-12
    )

    # Three-tier Eq. (4) calibrated bit conservation
    dh_univ_cal = LOG2_20 - h_uf_cal
    assert (
        abs(
            (dh_univ_cal + net_b["delta_h_spec_cal"] + net_b["delta_h_res_cal"])
            - (LOG2_20 - h_tr_cal)
        )
        < 1e-12
    )

    with pytest.raises(ValueError, match="optimal_temperature_uf"):
        summarize_filtered_panel_bits(
            [z_clean_0],
            [y_0],
            [100],
            excluded_exact_indices=set(),
            excluded_diamond_50pct_indices=set(),
            optimal_temperature_uf=0.0,
            h_unseen_fold_raw=h_uf_raw,
            h_unseen_fold_cal=h_uf_cal,
        )


def test_canonical_backtest_receipt_integrity_and_invariants() -> None:
    import json
    from src.infosd.core.io import assert_no_forbidden_infra_strings

    receipt_path = (
        REPO_ROOT
        / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/stage3_flagship/s3_4_legacy_panel_net_backtest.json"
    )
    if not receipt_path.is_file():
        pytest.skip("Canonical pre-shield panel backtest receipt not present locally")

    verify_sha256_sidecar(receipt_path)
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert_no_forbidden_infra_strings(doc, label="s3_4_legacy_panel_net_backtest.json")

    assert doc["schema"] == "s3_4_legacy_panel_net_backtest"
    assert len(doc["git_commit"]) == 40
    assert len(doc["checkpoint_sha256"]) == 64
    assert len(doc["bundle_manifest_sha256"]) == 64

    repro = doc["anchor_splits"]["flagship_summary_reproduction_check"]
    if repro.get("reference_available"):
        assert repro["abs_diff_H_unseen_fold"] < 1e-4
        assert repro["abs_diff_H_unseen_fold_cal"] < 1e-4
        assert repro["abs_diff_optimal_temperature"] < 1e-4

    ov = doc["overlap_audit_vs_train_s3_4_expanded_balanced_full"]["splits"]
    assert ov["eval_unseen_fold"]["n_exact_sha256_overlap"] == 0
    assert ov["eval_unseen_homolog_s3_4_expanded_balanced_full"]["n_exact_sha256_overlap"] == 0
    assert ov["eval_unseen_homolog_M2000"]["n_exact_sha256_overlap"] == 0
    assert ov["eval_unseen_homolog_M500"]["n_exact_sha256_overlap"] == 6
    assert ov["eval_unseen_homolog_M1000"]["n_exact_sha256_overlap"] == 24

    for sp in SHIELDED_HOMOLOG_HOLDOUT_SPLITS:
        pb = doc["homolog_panels_zero_retrain_backtest"][sp]
        all_b = pb["all_records"]
        net_b = pb["net_zero_overlap"]
        dlt_b = pb["net_minus_all_delta"]
        assert net_b["n_sequences_clean"] + net_b["n_excluded_total"] == all_b["n_sequences"]
        assert abs(
            (net_b["calibrated_bits_per_res"] - all_b["calibrated_bits_per_res"])
            - dlt_b["H_unseen_homolog_cal_net_minus_all_bits_per_res"]
        ) < 1e-12
        assert abs(
            dlt_b["H_unseen_homolog_cal_net_minus_all_bits_per_res"]
            + dlt_b["delta_h_spec_cal_net_minus_all_bits_per_res"]
        ) < 1e-12

