"""Unit and real-binary integration tests for Stage-3 zero-copy dual-track corpus indices, complement streaming, and WSD bifurcation."""
from __future__ import annotations

import gzip
from http.server import ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.build_panmodal_zero_leakage_corpus import (  # noqa: E402
    _make_synthetic_helical_pdb_text,
    parse_ncaco_pdb_lines,
    save_fast_packed_split_npz,
)
from scripts.panmodal_arena.build_dual_track_index import (  # noqa: E402
    main as build_dual_track_cli_main,
)
from scripts.panmodal_arena.stream_xirang_panmodal_megacorpus import (  # noqa: E402
    MegacorpusHubState,
    _make_hub_handler,
    extend_shield_with_delta_targets,
    prepare_consolidated_3layer_shield,
    run_sequence_streaming_worker,
    run_shield_delta_screen,
    run_struct3d_streaming_worker,
)
from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    CONFIDENCE_TABLE_DTYPE,
    CONFIDENCE_TABLE_SCHEMA,
    CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT,
    CORPUS_TRACK_ZERO_LEAKAGE,
    DataStreamCursorState,
    DualTrackCorpusIndex,
    IndexedPanModalDataset,
    METAGENOMIC_REDUNDANCY_LIMITATION,
    ORIGIN_TRACK_A_BASE,
    STRUCT3D_FAMILY_COUNT_LIMITATION,
    ORIGIN_TRACK_B_COMPLEMENT,
    SEQ_BASE_DIRNAME,
    SEQ_COMPLEMENT_DIRNAME,
    STAGE3_TRACK_A_INDEX_SCHEMA,
    STAGE3_TRACK_B_INDEX_SCHEMA,
    STRUCT3D_BASE_DIRNAME,
    STRUCT3D_COMPLEMENT_DIRNAME,
    Stage3BifurcationSpec,
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    TRACK_B_ID,
    WSD_BIFURCATION_DEFAULT_FILENAME,
    _struct3d_duplicate_mask,
    WSD_FORK_CHECKPOINT_FILENAME,
    WSD_FORK_MANIFEST_FILENAME,
    build_track_a_zero_leakage_index,
    build_track_b_open_comparable_index,
    build_wsd_bifurcation_plan,
    load_verified_wsd_bifurcation_fork_checkpoint,
    save_atomic_wsd_bifurcation_fork_checkpoint,
    validate_open_complement_shard,
    validate_track_a_zero_leakage_shard,
    verify_staged_shard,
)
from src.infosd.panmodal_arena.megacorpus import (  # noqa: E402
    EXPERIMENTAL_PLDDT_PROVENANCE,
    SEQ_SHARD_TRAINING_FILES,
    STRUCT3D_SHARD_TRAINING_FILES,
    SequenceMegacorpusShard,
    StratifiedPanModalMegacorpusSampler,
    Struct3DMegacorpusShard,
    collect_decontamination_shield_fingerprints,
    decode_tokens_u8,
    encode_aa20_bytes,
    family_str_to_uint32,
    parse_ncaco_pdb_bytes,
    seq_hash64,
    shannon_entropy_bits_fast,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.corpus import (  # noqa: E402
    AnnotatedSequence,
    BUNDLE_SCHEMA,
    seq_sha256,
    sha256_file,
)
from src.infosd.supply_demand.spec import (  # noqa: E402
    AA20,
    assert_no_forbidden_infra_strings,
)
from tests.panmodal_arena.test_xirang_megacorpus_streamer import (  # noqa: E402
    _build_minimal_test_shield,
    _make_beta_sheet_pdb_text,
    _mutate_to_identity,
)


def _rand_seq(rng: np.random.Generator, length: int) -> str:
    aa_arr = np.array(list(AA20))
    while True:
        sq = "".join(aa_arr[rng.integers(0, 20, size=length)].tolist())
        if shannon_entropy_bits_fast(sq) >= 3.2:
            return sq


def _make_valid_shields_dict(*, include_l3: bool = True, holdout_sha256: str = "a" * 64) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {
        "holdout_sha256.bin": {"size_bytes": 64, "sha256": holdout_sha256},
        "strict_30.dmnd": {"size_bytes": 4096, "sha256": "b" * 64},
        "homolog_50.dmnd": {"size_bytes": 4096, "sha256": "c" * 64},
    }
    if include_l3:
        out["foldseek_target_unseen_map.json"] = {"size_bytes": 128, "sha256": "d" * 64}
        out["foldseek_target_db/shield_db"] = {"size_bytes": 8192, "sha256": "e" * 64}
        out["foldseek_target_db/shield_db.index"] = {"size_bytes": 64, "sha256": "f" * 64}
    return out


def _make_l1_only_shield_dict() -> dict[str, dict[str, object]]:
    return {
        "holdout_sha256.bin": {"size_bytes": 64, "sha256": "a" * 64},
    }


def _stamp_complement_track(shard_dir: Path) -> None:
    m_path = shard_dir / "shard_manifest.json"
    doc = json.loads(m_path.read_text(encoding="utf-8"))
    doc["corpus_track"] = CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT
    write_json_with_sha256(m_path, doc)


# --------------------------------------------------------------------------- #
# 1. Track A Index Assembly & Fail-Fast Rejection of Unshielded / Complement Shards
# --------------------------------------------------------------------------- #


def test_track_a_index_assembly_and_fail_fast_provenance_guards(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(20261208))
    root = tmp_path / "megacorpus_a"

    s0 = _rand_seq(rng, 60)
    s1 = _rand_seq(rng, 75)
    s3d_seq = _rand_seq(rng, 64)
    holdout_seq = _rand_seq(rng, 58)

    shield_dir = tmp_path / "shield_holdout"
    shield_dir.mkdir()
    (shield_dir / "holdout_sha256.bin").write_bytes(bytes.fromhex(seq_sha256(holdout_seq)))
    shield_holdout_sha = sha256_file(shield_dir / "holdout_sha256.bin")

    tok0 = encode_aa20_bytes(s0)
    tok1 = encode_aa20_bytes(s1)
    assert tok0 is not None and tok1 is not None

    write_sequence_megacorpus_shard(
        root / SEQ_BASE_DIRNAME / "seq_part00_shard0000",
        [
            (tok0, family_str_to_uint32("CATH:1.10.10.10"), seq_hash64(s0)),
            (tok1, family_str_to_uint32("PF:PF00001"), seq_hash64(s1)),
        ],
        shard_id="seq_part00_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=False, holdout_sha256=shield_holdout_sha),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    cand_3d = parse_ncaco_pdb_bytes(
        _make_synthetic_helical_pdb_text(s3d_seq, bfactor=89.0).encode("utf-8"),
        record_id="AFDB6_P00001",
        min_plddt=75.0,
    )
    assert cand_3d is not None
    write_struct3d_megacorpus_shard(
        root / STRUCT3D_BASE_DIRNAME / "struct3d_part00_shard0000",
        [(cand_3d, np.zeros(len(s3d_seq), dtype=np.uint8))],
        shard_id="struct3d_part00_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=True, holdout_sha256=shield_holdout_sha),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    ta_path = root / TRACK_A_DEFAULT_INDEX_FILENAME
    ta_doc = build_track_a_zero_leakage_index(
        root,
        output_path=ta_path,
        shield_dir=shield_dir,
        verify_binary_sha256=True,
        require_nonempty=True,
    )
    assert ta_doc["schema"] == STAGE3_TRACK_A_INDEX_SCHEMA
    assert ta_doc["total_sequences"] == 2
    assert ta_doc["total_sequence_tokens"] == 135
    assert ta_doc["track_a_base_tokens"] == 135
    assert ta_doc["track_b_homolog_complement_tokens"] == 0
    assert ta_doc["track_a_base_structures_3d"] == 1
    assert ta_doc["track_b_homolog_complement_structures_3d"] == 0
    assert (root / f"{TRACK_A_DEFAULT_INDEX_FILENAME}.sha256").is_file()

    # Verify `.meta.json` fallback also validates cleanly when `shard_manifest.json` is renamed to `.meta.json`
    meta_only_dir = tmp_path / "meta_only_shard"
    shutil.copytree(root / SEQ_BASE_DIRNAME / "seq_part00_shard0000", meta_only_dir)
    os.replace(meta_only_dir / "shard_manifest.json", meta_only_dir / ".meta.json")
    os.replace(meta_only_dir / "shard_manifest.json.sha256", meta_only_dir / ".meta.json.sha256")
    doc_meta, _ = validate_track_a_zero_leakage_shard(meta_only_dir, modality="sequence")
    assert doc_meta["n_sequences"] == 2

    # Fail-fast 1: Empty 0-byte `.meta.json` MUST raise RuntimeError
    (meta_only_dir / ".meta.json").write_bytes(b"")
    with pytest.raises(RuntimeError, match="Empty 0-byte"):
        validate_track_a_zero_leakage_shard(meta_only_dir, modality="sequence")

    # Fail-fast 2: Unshielded sequence shard (`decontamination_shields={}`) MUST raise RuntimeError
    unshielded_seq = tmp_path / "unshielded_seq"
    write_sequence_megacorpus_shard(
        unshielded_seq,
        [(tok0, 0, seq_hash64(s0))],
        shard_id="unshielded_seq",
        decontamination_shields={},
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    with pytest.raises(RuntimeError, match="decontamination_shields"):
        validate_track_a_zero_leakage_shard(unshielded_seq, modality="sequence")

    # Fail-fast 3: 3D shard missing Layer-3 Foldseek shield provenance MUST raise RuntimeError
    no_l3_3d = tmp_path / "no_l3_3d"
    write_struct3d_megacorpus_shard(
        no_l3_3d,
        [(cand_3d, np.zeros(len(s3d_seq), dtype=np.uint8))],
        shard_id="no_l3_3d",
        decontamination_shields=_make_valid_shields_dict(include_l3=False),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    with pytest.raises(RuntimeError, match="Layer-3 Foldseek"):
        validate_track_a_zero_leakage_shard(no_l3_3d, modality="struct3d")

    # Fail-fast 4: Shard tagged `"corpus_track": "open_comparable_complement"` placed in `seq_shards/` MUST fail fast!
    smuggled_comp = root / SEQ_BASE_DIRNAME / "seq_part99_smuggled"
    write_sequence_megacorpus_shard(
        smuggled_comp,
        [(tok0, 0, seq_hash64(s0))],
        shard_id="seq_part99_smuggled",
        decontamination_shields=_make_valid_shields_dict(include_l3=False),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    _stamp_complement_track(smuggled_comp)
    with pytest.raises(RuntimeError, match="open_comparable_complement"):
        build_track_a_zero_leakage_index(root)
    shutil.rmtree(smuggled_comp)

    # Fail-fast 5: Symlink inside `seq_shards/` pointing to an `seq_open_complement_shards/` directory MUST fail fast!
    ext_comp_dir = root / SEQ_COMPLEMENT_DIRNAME / "real_comp_shard"
    write_sequence_megacorpus_shard(
        ext_comp_dir,
        [(tok0, 0, seq_hash64(s0))],
        shard_id="real_comp_shard",
        decontamination_shields=_make_valid_shields_dict(include_l3=False),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    symlink_in_base = root / SEQ_BASE_DIRNAME / "seq_symlink_trap"
    symlink_in_base.symlink_to(ext_comp_dir)
    with pytest.raises(RuntimeError, match="open-complement shard path"):
        build_track_a_zero_leakage_index(root)
    symlink_in_base.unlink()
    shutil.rmtree(root / SEQ_COMPLEMENT_DIRNAME)

    # Fail-fast 6: Corrupted binary payload (`tokens.bin` byte flip) MUST fail SHA-256 check!
    corrupt_copy = tmp_path / "corrupt_bin_shard"
    shutil.copytree(root / SEQ_BASE_DIRNAME / "seq_part00_shard0000", corrupt_copy)
    tok_p = corrupt_copy / "tokens.bin"
    raw_tok = bytearray(tok_p.read_bytes())
    raw_tok[0] = (raw_tok[0] + 1) % 20
    tok_p.write_bytes(bytes(raw_tok))
    with pytest.raises(RuntimeError, match="Binary SHA-256 mismatch"):
        validate_track_a_zero_leakage_shard(corrupt_copy, modality="sequence", verify_binary_sha256=True)

    # Fail-fast 7: Planted exact L1 holdout sequence inside a shard MUST raise RuntimeError on holdout cross-check!
    leaked_shard = tmp_path / "leaked_holdout_shard"
    tok_leak = encode_aa20_bytes(holdout_seq)
    assert tok_leak is not None
    write_sequence_megacorpus_shard(
        leaked_shard,
        [(tok_leak, 0, seq_hash64(holdout_seq))],
        shard_id="leaked_holdout_shard",
        decontamination_shields=_make_l1_only_shield_dict(),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    _stamp_complement_track(leaked_shard)
    with pytest.raises(RuntimeError, match="CRITICAL LEAKAGE"):
        validate_open_complement_shard(
            leaked_shard,
            modality="sequence",
            holdout_sha256_b32={bytes.fromhex(seq_sha256(holdout_seq))},
        )


# --------------------------------------------------------------------------- #
# 2. Track B Zero-Copy Union, Cross-Shard Dedup, & O(log N) Random Access Lookup
# --------------------------------------------------------------------------- #


def test_track_b_zero_copy_union_dedup_and_ologn_prefix_lookup(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(424242))
    root = tmp_path / "megacorpus_dual"

    # Track A base sequences across 2 shards (5 sequences total)
    base_seqs = [_rand_seq(rng, 52 + 4 * i) for i in range(5)]
    # Track B complement sequences across 2 shards: 4 genuinely new homologs + 2 planted duplicates of base_seqs!
    comp_new_seqs = [_rand_seq(rng, 60 + 5 * i) for i in range(4)]

    def _rec(sq: str, fam: str) -> tuple[np.ndarray, int, int]:
        t = encode_aa20_bytes(sq)
        assert t is not None
        return (t, family_str_to_uint32(fam), seq_hash64(sq))

    write_sequence_megacorpus_shard(
        root / SEQ_BASE_DIRNAME / "seq_part00_shard0000",
        [_rec(base_seqs[0], "CATH:1.10.10.10"), _rec(base_seqs[1], "CATH:1.10.10.10"), _rec(base_seqs[2], "PF:PF00001")],
        shard_id="seq_part00_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=False),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    write_sequence_megacorpus_shard(
        root / SEQ_BASE_DIRNAME / "seq_part01_shard0000",
        [_rec(base_seqs[3], "PF:PF00002"), _rec(base_seqs[4], "")],
        shard_id="seq_part01_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=False),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    # Complement shard 0: [dup(base_0), comp_0, dup(base_3), comp_1] -> active indices [0, 1] map to raw indices [1, 3]!
    c_seq_0 = root / SEQ_COMPLEMENT_DIRNAME / "seq_open_comp_part00_shard0000"
    write_sequence_megacorpus_shard(
        c_seq_0,
        [
            _rec(base_seqs[0], "CATH:1.10.10.10"),
            _rec(comp_new_seqs[0], "CATH:9.90.90.10"),
            _rec(base_seqs[3], "PF:PF00002"),
            _rec(comp_new_seqs[1], "CATH:9.90.90.10"),
        ],
        shard_id="seq_open_comp_part00_shard0000",
        decontamination_shields=_make_l1_only_shield_dict(),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    _stamp_complement_track(c_seq_0)

    # Complement shard 1: [comp_2, comp_3]
    c_seq_1 = root / SEQ_COMPLEMENT_DIRNAME / "seq_open_comp_part01_shard0000"
    write_sequence_megacorpus_shard(
        c_seq_1,
        [_rec(comp_new_seqs[2], "PF:PF99999"), _rec(comp_new_seqs[3], "PF:PF99999")],
        shard_id="seq_open_comp_part01_shard0000",
        decontamination_shields=_make_l1_only_shield_dict(),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    _stamp_complement_track(c_seq_1)

    # Complement shard 2: duplicate `shard_id` colliding with base `seq_part00_shard0000` -> skipped cleanly!
    c_seq_dup_id = root / SEQ_COMPLEMENT_DIRNAME / "zz_accidental_dup_shard_id"
    write_sequence_megacorpus_shard(
        c_seq_dup_id,
        [_rec(base_seqs[0], "CATH:1.10.10.10")],
        shard_id="seq_part00_shard0000",
        decontamination_shields=_make_l1_only_shield_dict(),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    _stamp_complement_track(c_seq_dup_id)

    # Track A base 3D structures (2 chains) + Track B complement 3D structures (2 new + 1 duplicate of base_3d[0])
    base_3d_seqs = [_rand_seq(rng, 58), _rand_seq(rng, 66)]
    comp_3d_seqs = [_rand_seq(rng, 62), _rand_seq(rng, 70)]

    def _cand3d(sq: str, rid: str) -> tuple[object, np.ndarray]:
        c = parse_ncaco_pdb_bytes(
            _make_synthetic_helical_pdb_text(sq, bfactor=88.0).encode("utf-8"),
            record_id=rid,
            min_plddt=75.0,
        )
        assert c is not None
        return (c, np.zeros(len(sq), dtype=np.uint8))

    write_struct3d_megacorpus_shard(
        root / STRUCT3D_BASE_DIRNAME / "struct3d_part00_shard0000",
        [_cand3d(base_3d_seqs[0], "AFDB6_B0"), _cand3d(base_3d_seqs[1], "AFDB6_B1")],
        shard_id="struct3d_part00_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=True),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    c_3d_0 = root / STRUCT3D_COMPLEMENT_DIRNAME / "struct3d_open_comp_part00_shard0000"
    write_struct3d_megacorpus_shard(
        c_3d_0,
        [
            _cand3d(comp_3d_seqs[0], "AFDB6_C0"),
            _cand3d(base_3d_seqs[0], "AFDB6_DUP_B0"),
            _cand3d(comp_3d_seqs[1], "AFDB6_C1"),
        ],
        shard_id="struct3d_open_comp_part00_shard0000",
        decontamination_shields=_make_l1_only_shield_dict(),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    _stamp_complement_track(c_3d_0)

    # Hash the shards ahead into a record, then run the CLI (`build_dual_track_index.py`) end-to-end on CPU with it
    shard_list, record = tmp_path / "shard_list.txt", tmp_path / "binary_sha256_record.jsonl"
    rels = sorted(f"{m.parent.parent.name}/{m.parent.name}" for m in root.glob("*/*/shard_manifest.json"))
    shard_list.write_text("".join(f"{r}\n" for r in rels), encoding="utf-8")
    common = ["--megacorpus-root", str(root), "--min-free-gib", "0.05", "--allow-root-overlay"]
    rc = build_dual_track_cli_main(
        [*common, "--shard-list", str(shard_list), "--binary-sha256-record", str(record), "--record-binary-sha256-only"]
    )
    assert rc == 0 and len(record.read_text(encoding="utf-8").splitlines()) == len(rels) == 7
    rc = build_dual_track_cli_main(
        [
            "--binary-sha256-record",
            str(record),
            "--megacorpus-root",
            str(root),
            "--require-nonempty",
            "--require-nonempty-complement",
            "--total-tokens",
            "20000000",
            "--global-batch-tokens",
            "100000",
            "--bifurcation-fraction",
            "0.75",
            "--min-free-gib",
            "0.05",
            "--allow-root-overlay",
        ]
    )
    assert rc == 0

    ta_idx = DualTrackCorpusIndex.load(root / TRACK_A_DEFAULT_INDEX_FILENAME, megacorpus_root=root)
    tb_idx = DualTrackCorpusIndex.load(root / TRACK_B_DEFAULT_INDEX_FILENAME, megacorpus_root=root)

    expected_base_toks = sum(len(s) for s in base_seqs)
    expected_comp_toks = sum(len(s) for s in comp_new_seqs)
    assert ta_idx.total_sequences == 5
    assert ta_idx.total_sequence_tokens == expected_base_toks
    assert ta_idx.total_structures_3d == 2

    assert tb_idx.schema == STAGE3_TRACK_B_INDEX_SCHEMA
    assert tb_idx.total_sequences == 9
    assert tb_idx.total_sequence_tokens == expected_base_toks + expected_comp_toks
    assert tb_idx.payload["track_a_base_tokens"] == expected_base_toks
    assert tb_idx.payload["track_b_homolog_complement_tokens"] == expected_comp_toks
    assert tb_idx.payload["track_a_base_structures_3d"] == 2
    assert tb_idx.payload["track_b_homolog_complement_structures_3d"] == 2
    assert ta_idx.payload["binary_sha256_prior_record"]["n_shards"] == 7 == tb_idx.payload["binary_sha256_prior_record"]["n_shards"]
    assert tb_idx.payload["deduplication_summary"]["skipped_duplicate_seq_shard_ids"] == ["seq_part00_shard0000"]
    assert tb_idx.payload["deduplication_summary"]["n_duplicate_sequences_dropped"] == 2
    assert tb_idx.payload["deduplication_summary"]["n_duplicate_struct3d_dropped"] == 1

    # Verify O(log N_shards) sample & token lookups across all 9 deduplicated sequences and 4 deduplicated 3D chains
    expected_ordered_seqs = [*base_seqs, *comp_new_seqs]
    expected_ordered_3d = [*base_3d_seqs, *comp_3d_seqs]
    ds_b = IndexedPanModalDataset(tb_idx)
    assert ds_b.n_seq_items == 9
    assert ds_b.n_3d_items == 4

    cum_tok = 0
    for g_idx, exp_sq in enumerate(expected_ordered_seqs):
        loc = tb_idx.locate_sequence_sample(g_idx)
        expected_origin = ORIGIN_TRACK_A_BASE if g_idx < 5 else ORIGIN_TRACK_B_COMPLEMENT
        assert loc.origin_track == expected_origin
        row = ds_b[g_idx]
        assert decode_tokens_u8(row["tokens"]) == exp_sq
        tok_loc = tb_idx.locate_sequence_by_token(cum_tok)
        assert tok_loc.shard_index == loc.shard_index
        cum_tok += len(exp_sq)
    assert cum_tok == tb_idx.total_sequence_tokens

    cum_res = 0
    for g3_idx, exp_3d_sq in enumerate(expected_ordered_3d):
        loc3 = tb_idx.locate_struct3d_sample(g3_idx)
        expected_origin3 = ORIGIN_TRACK_A_BASE if g3_idx < 2 else ORIGIN_TRACK_B_COMPLEMENT
        assert loc3.origin_track == expected_origin3
        row3 = ds_b[ds_b.encode_3d_item_id(g3_idx)]
        assert row3["has_3d"] is True
        assert decode_tokens_u8(row3["tokens"]) == exp_3d_sq
        res_loc = tb_idx.locate_struct3d_by_residue(cum_res)
        assert res_loc.shard_index == loc3.shard_index
        cum_res += len(exp_3d_sq)
    assert cum_res == tb_idx.total_residues_3d

    # Verify `StratifiedPanModalMegacorpusSampler` works seamlessly on `IndexedPanModalDataset`
    # without materializing `_cached_active_seq_global_indices` (`O(N_shards)` per-shard vectorized path)
    assert ds_b._cached_active_seq_global_indices is None
    sampler = StratifiedPanModalMegacorpusSampler(
        ds_b,
        global_batch_size=10,
        p_3d_batch_ratio=0.40,
        num_replicas=2,
        rank=0,
        steps_per_epoch=3,
        max_per_family_per_epoch=1,
        seed=20261208,
    )
    batches = list(sampler)
    assert ds_b._cached_active_seq_global_indices is None
    assert len(batches) == 3
    for b in batches:
        for iid in b:
            if iid >= 0:
                assert 0 <= iid < ds_b.n_seq_items
            else:
                assert 0 <= ds_b.decode_3d_item_id(iid) < ds_b.n_3d_items
    collated = ds_b.collate_batch(batches[0], max_len=256)
    assert collated["targets_aa"].shape[0] == 5
    assert int(collated["has_3d"].sum().item()) == 2
    lazy_active = ds_b.active_seq_global_indices
    assert lazy_active is not None and lazy_active.size == ds_b.n_seq_items


# --------------------------------------------------------------------------- #
# 3. WSD 70%-80% Plateau Bifurcation Plan & Immutable Atomic Fork Checkpoint
# --------------------------------------------------------------------------- #


def test_wsd_plateau_bifurcation_math_and_immutable_fork_checkpoint(tmp_path: Path) -> None:
    # 1) Valid 70%, 75% (default), and 80% bifurcation inside constant-peak-LR WSD plateau
    for frac, exp_fork_step in ((0.70, 700), (0.75, 750), (0.80, 800)):
        plan = build_wsd_bifurcation_plan(
            total_tokens=1_000_000_000,
            global_batch_tokens=1_000_000,
            warmup_fraction=0.02,
            bifurcation_fraction=frac,
            cooldown_fraction=0.20,
            min_lr_ratio=0.05,
            track_b_mode="fork_from_track_a_wsd_plateau",
        )
        assert plan.total_steps == 1000
        assert plan.warmup_steps == 20
        assert plan.plateau_start_step == 20
        assert plan.plateau_end_step == 800
        assert plan.bifurcation_step == exp_fork_step
        assert plan.lr_multiplier_at_bifurcation == pytest.approx(1.0)
        assert plan.track_a_cooldown_steps == 200
        assert plan.track_b_branch_steps == 1000 - exp_fork_step
        assert plan.track_b_plateau_adapt_steps == 800 - exp_fork_step
        assert plan.track_b_cooldown_steps == 200
        assert plan.lr_multiplier_track_b(0) == pytest.approx(1.0)
        assert plan.lr_multiplier_track_b(plan.track_b_plateau_adapt_steps) == pytest.approx(1.0)
        assert plan.lr_multiplier_track_b(plan.track_b_branch_steps) == pytest.approx(0.05)

        plan_dict = plan.to_dict()
        assert plan_dict["is_strictly_inside_wsd_peak_plateau"] is True
        assert_no_forbidden_infra_strings(plan_dict, label="wsd_plan")

    # 2) `from_scratch_full_budget` Track B mode
    plan_scratch = build_wsd_bifurcation_plan(
        total_tokens=1_000_000_000,
        global_batch_tokens=1_000_000,
        bifurcation_fraction=0.75,
        track_b_mode="from_scratch_full_budget",
    )
    assert plan_scratch.track_b_start_step == 0
    assert plan_scratch.track_b_branch_steps == 1000
    assert plan_scratch.track_b_warmup_steps == 20
    assert plan_scratch.track_b_entry_cursor.forked_from_track_a_step is None

    # 3) Out-of-window or already-decaying bifurcation fractions MUST fail fast with ValueError
    with pytest.raises(ValueError, match="\\[0.70, 0.80\\]"):
        Stage3BifurcationSpec(total_tokens=1_000_000, global_batch_tokens=1000, bifurcation_fraction=0.65)
    with pytest.raises(ValueError, match="\\[0.70, 0.80\\]"):
        Stage3BifurcationSpec(total_tokens=1_000_000, global_batch_tokens=1000, bifurcation_fraction=0.85)
    with pytest.raises(ValueError, match="inside LR decay"):
        Stage3BifurcationSpec(
            total_tokens=1_000_000,
            global_batch_tokens=1000,
            bifurcation_fraction=0.78,
            cooldown_fraction=0.25,
        )
    with pytest.raises(ValueError, match="forbidden cluster/pod identifier"):
        Stage3BifurcationSpec(
            total_tokens=1_000_000,
            global_batch_tokens=1000,
            track_a_index_relpath="worker-0/track_a.json",
        )

    # 4) Atomic, immutable `ckpt_wsd_bifurcation_fork.pt` (+ `.sha256`) serialization & Track A -> Track B cursor handoff
    plan_fork = build_wsd_bifurcation_plan(
        total_tokens=1_000_000_000,
        global_batch_tokens=1_000_000,
        bifurcation_fraction=0.75,
        global_batch_samples=64,
        output_path=tmp_path / WSD_BIFURCATION_DEFAULT_FILENAME,
    )
    custom_a_cursor = DataStreamCursorState(
        epoch=2,
        shard_cursor=5,
        sample_offset=128,
        global_step=plan_fork.bifurcation_step,
        consumed_tokens=plan_fork.bifurcation_step * 1_000_000,
        active_track_id=TRACK_A_ID,
        active_index_relpath=TRACK_A_DEFAULT_INDEX_FILENAME,
        active_index_sha256="1" * 64,
        rng_seed=20261207,
    )
    ckpt_dir = tmp_path / "stage3_ckpts"
    dummy_weights = {"w": torch.arange(8, dtype=torch.float32)}
    fork_manifest = save_atomic_wsd_bifurcation_fork_checkpoint(
        ckpt_dir,
        {"model_state_dict": dummy_weights, "step": plan_fork.bifurcation_step},
        plan=plan_fork,
        track_a_cursor=custom_a_cursor,
    )
    assert_no_forbidden_infra_strings(fork_manifest, label="fork_manifest")
    assert (ckpt_dir / WSD_FORK_CHECKPOINT_FILENAME).is_file()
    assert (ckpt_dir / f"{WSD_FORK_CHECKPOINT_FILENAME}.sha256").is_file()
    assert (ckpt_dir / WSD_FORK_MANIFEST_FILENAME).is_file()

    # Immutability guard: accidental second write to `ckpt_wsd_bifurcation_fork.pt` MUST raise FileExistsError
    with pytest.raises(FileExistsError, match="immutable"):
        save_atomic_wsd_bifurcation_fork_checkpoint(
            ckpt_dir,
            {"model_state_dict": dummy_weights, "step": plan_fork.bifurcation_step},
            plan=plan_fork,
        )

    loaded_ckpt, b_cursor = load_verified_wsd_bifurcation_fork_checkpoint(ckpt_dir / WSD_FORK_CHECKPOINT_FILENAME)
    assert torch.equal(loaded_ckpt["model_state_dict"]["w"], dummy_weights["w"])
    assert b_cursor.active_track_id == TRACK_B_ID
    assert b_cursor.active_index_relpath == TRACK_B_DEFAULT_INDEX_FILENAME
    assert b_cursor.epoch == 3
    assert b_cursor.shard_cursor == 0
    assert b_cursor.sample_offset == 0
    assert b_cursor.forked_from_track_a_step == 750

    # Tampering with `ckpt_wsd_bifurcation_fork.pt` MUST fail SHA-256 verification on load
    ckpt_file = ckpt_dir / WSD_FORK_CHECKPOINT_FILENAME
    ckpt_file.write_bytes(ckpt_file.read_bytes() + b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256 verification failed"):
        load_verified_wsd_bifurcation_fork_checkpoint(ckpt_file)


# --------------------------------------------------------------------------- #
# 4. End-to-End `open_comparable_complement` Streaming & Dual-Track Union Verification
# --------------------------------------------------------------------------- #


def test_open_comparable_complement_streaming_rejects_l1_exact_and_admits_homologs_without_dup(
    tmp_path: Path,
) -> None:
    rng = np.random.Generator(np.random.PCG64(20261209))

    # Build a real 3-layer shield (`holdout_sha256.bin`, `strict_30.dmnd`, `homolog_50.dmnd`, Foldseek `shield_db`)
    s34_dir = tmp_path / "s3_4_base"
    (s34_dir / "splits").mkdir(parents=True)
    unseen_fold_test_seq = _rand_seq(rng, 64)
    seen_wt_test_seq = _rand_seq(rng, 68)

    save_fast_packed_split_npz(
        s34_dir / "splits/eval_unseen_fold.npz",
        [
            AnnotatedSequence(
                seq_id="UniRef50_U90001",
                sequence=unseen_fold_test_seq,
                cath_h="9.90.90.10",
                cath_t="9.90.90",
            )
        ],
    )
    save_fast_packed_split_npz(
        s34_dir / "splits/eval_unseen_homolog_M2000.npz",
        [
            AnnotatedSequence(
                seq_id="UniRef50_H80001",
                sequence=seen_wt_test_seq,
                cath_h="1.10.10.10",
                cath_t="1.10.10",
            )
        ],
    )
    write_json_with_sha256(
        s34_dir / "bundle_manifest.json",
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
        fh.write("BADACC1\tIPR999999\tHeldOut\tG3DSA:9.90.90.10\t1\t60\n")
        fh.write("CLN0001\tIPR000100\tClean\tG3DSA:1.10.10.10\t1\t60\n")

    wt_dir = tmp_path / "wt_backbones_3d"
    u_sha = seq_sha256(unseen_fold_test_seq)
    _, beta_coords, _, _ = parse_ncaco_pdb_lines(_make_beta_sheet_pdb_text(unseen_fold_test_seq).splitlines())
    u_npz = wt_dir / "backbones" / u_sha[:2] / f"{u_sha}.npz"
    u_npz.parent.mkdir(parents=True)
    np.savez_compressed(
        u_npz,
        coords=beta_coords,
        res_mask=np.ones(len(unseen_fold_test_seq), dtype=np.bool_),
        sequence=np.asarray(unseen_fold_test_seq),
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

    shield_dir = tmp_path / "shield"
    work_dir = tmp_path / "work"
    prepare_consolidated_3layer_shield(
        shield_dir=shield_dir,
        work_dir=work_dir,
        s3_4_bundle_dir=s34_dir,
        diamond_bin=REPO_ROOT / "external/tools/diamond/diamond",
        foldseek_tarball_or_bin=REPO_ROOT / "external/tools/foldseek-linux-avx2.tar.gz",
        wt_backbones_3d_dir=wt_dir,
        interpro_dir=ipr_dir,
        threads=4,
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    # Planted sequence records in shared FASTA:
    # - 2 exact L1 test sequences (`unseen_fold_test_seq`, `seen_wt_test_seq`) -> MUST be rejected in BOTH tracks!
    # - 1 L1 annotation-held-out homolog (`BADACC1`) -> rejected in Track A, ADMITTED in Track B complement!
    # - 2 L2 DIAMOND remote homologs (`~45%` & `~65%` identity) -> rejected in Track A, ADMITTED in Track B complement!
    # - 4 clean non-homolog sequences -> admitted in Track A, NOT duplicated in Track B complement!
    l1_ann_homolog_seq = _rand_seq(rng, 62)
    l2_homolog_30_seq = _mutate_to_identity(unseen_fold_test_seq, 0.45, rng)
    l2_homolog_50_seq = _mutate_to_identity(seen_wt_test_seq, 0.65, rng)
    clean_track_a_seqs = [_rand_seq(rng, 58 + 4 * i) for i in range(4)]

    u90_fasta = tmp_path / "uniref90_mixed.fasta"
    fasta_entries = [
        ("UniRef90_EXACT_UF", unseen_fold_test_seq),
        ("UniRef90_EXACT_WT", seen_wt_test_seq),
        ("UniRef90_BADACC1", l1_ann_homolog_seq),
        ("UniRef90_HOM30", l2_homolog_30_seq),
        ("UniRef90_HOM50", l2_homolog_50_seq),
        *[(f"UniRef90_CLN{i:04d}", sq) for i, sq in enumerate(clean_track_a_seqs)],
    ]
    u90_fasta.write_text("".join(f">{hid}\n{sq}\n" for hid, sq in fasta_entries), encoding="utf-8")

    # Planted 3D tarball records:
    # - 1 exact L1 test structure (`unseen_fold_test_seq`, pLDDT=94) -> MUST be rejected in BOTH tracks!
    # - 1 low-pLDDT structure (`pLDDT=63 < 75`) -> MUST be rejected in BOTH tracks!
    # - 1 L3 Foldseek structural remote homolog (`<15%` seq id, identical beta-sheet 3D backbone, pLDDT=92) ->
    #     rejected in Track A, ADMITTED in Track B complement!
    # - 1 L2 DIAMOND sequence-homolog 3D structure (`46%` seq id, helical 3D, pLDDT=89) ->
    #     rejected in Track A, ADMITTED in Track B complement!
    # - 3 clean non-homolog helical 3D structures (`pLDDT=88..90`) ->
    #     admitted in Track A, NOT duplicated in Track B complement!
    low_plddt_3d_seq = _rand_seq(rng, 60)
    l3_fold_mimic_3d_seq = _rand_seq(rng, 64)
    l2_homolog_3d_seq = _mutate_to_identity(unseen_fold_test_seq, 0.46, rng)
    clean_track_a_3d_seqs = [_rand_seq(rng, 56 + 6 * i) for i in range(3)]
    extra_open_swissprot_3d_seq = _rand_seq(rng, 70)

    tar_3d = tmp_path / "UP000000625_83333_ECOLI_v6.tar"
    with tarfile.open(tar_3d, "w:") as tf:
        members = [
            ("AF-EXACTUF-F1-model_v6.pdb.gz", _make_beta_sheet_pdb_text(unseen_fold_test_seq, bfactor=94.0)),
            ("AF-LOWPLD-F1-model_v6.pdb.gz", _make_synthetic_helical_pdb_text(low_plddt_3d_seq, bfactor=63.0)),
            ("AF-MIMIC3D-F1-model_v6.pdb.gz", _make_beta_sheet_pdb_text(l3_fold_mimic_3d_seq, bfactor=92.0)),
            ("AF-HOM2D3D-F1-model_v6.pdb.gz", _make_synthetic_helical_pdb_text(l2_homolog_3d_seq, bfactor=89.0)),
            *[
                (f"AF-CLN3D{i:02d}-F1-model_v6.pdb.gz", _make_synthetic_helical_pdb_text(sq, bfactor=88.0 + i))
                for i, sq in enumerate(clean_track_a_3d_seqs)
            ],
        ]
        for mname, pdb_txt in members:
            gz_b = gzip.compress(pdb_txt.encode("utf-8"))
            ti = tarfile.TarInfo(name=mname)
            ti.size = len(gz_b)
            tf.addfile(ti, io.BytesIO(gz_b))

    extra_open_tar = tmp_path / "swissprot_extra_open_v6.tar"
    with tarfile.open(extra_open_tar, "w:") as tf:
        gz_b = gzip.compress(_make_synthetic_helical_pdb_text(extra_open_swissprot_3d_seq, bfactor=91.0).encode("utf-8"))
        ti = tarfile.TarInfo(name="AF-SPEXTRA1-F1-model_v6.pdb.gz")
        ti.size = len(gz_b)
        tf.addfile(ti, io.BytesIO(gz_b))

    # Launch live LAN Hub server to test remote hash deduplication & track separation end-to-end
    hub_root = tmp_path / "hub_dual_megacorpus"
    hub_state = MegacorpusHubState(hub_root, min_free_gib=0.05, forbid_root_overlay=False, auth_token="dual_tok")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_hub_handler(hub_state))
    hub_url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        # Step A: Stream default `--corpus-track zero_leakage` (Track A)
        res_seq_a = run_sequence_streaming_worker(
            partition_idx=0,
            num_partitions=1,
            shield_dir=shield_dir,
            work_dir=work_dir,
            hub_url=hub_url,
            hub_token="dual_tok",
            uniref90_fasta=u90_fasta,
            diamond_batch_sequences=16,
            first_shard_target_tokens=100,
            shard_target_tokens=500,
            threads=4,
            min_free_gib=0.05,
            forbid_root_overlay=False,
        )
        assert res_seq_a["n_sequences_emitted"] == 4

        res_3d_a = run_struct3d_streaming_worker(
            partition_idx=0,
            num_partitions=1,
            shield_dir=shield_dir,
            work_dir=work_dir,
            hub_url=hub_url,
            hub_token="dual_tok",
            tarball_sources=[str(tar_3d)],
            batch_size=8,
            first_shard_batch_size=8,
            threads=4,
            min_free_gib=0.05,
            forbid_root_overlay=False,
        )
        assert res_3d_a["n_3d_chains_emitted"] == 3

        # Step B: Stream `--corpus-track open_comparable_complement` sharing the SAME `work_dir` and `hub_url`!
        res_seq_comp = run_sequence_streaming_worker(
            partition_idx=0,
            num_partitions=1,
            shield_dir=shield_dir,
            work_dir=work_dir,
            hub_url=hub_url,
            hub_token="dual_tok",
            corpus_track=CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT,
            uniref90_fasta=u90_fasta,
            first_shard_target_tokens=100,
            shard_target_tokens=500,
            threads=4,
            min_free_gib=0.05,
            forbid_root_overlay=False,
        )
        assert res_seq_comp["n_layer1_evicted"] == 2  # both exact L1 test sequences evicted!
        assert res_seq_comp["n_track_a_existing_skipped"] == 4  # all 4 Track A items skipped without duplication!
        assert res_seq_comp["n_sequences_emitted"] == 3  # BADACC1 + HOM30 + HOM50!

        res_3d_comp = run_struct3d_streaming_worker(
            partition_idx=0,
            num_partitions=1,
            shield_dir=shield_dir,
            work_dir=work_dir,
            hub_url=hub_url,
            hub_token="dual_tok",
            corpus_track=CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT,
            tarball_sources=[str(tar_3d), str(extra_open_tar)],
            batch_size=8,
            first_shard_batch_size=8,
            threads=4,
            min_free_gib=0.05,
            forbid_root_overlay=False,
        )
        assert res_3d_comp["n_track_a_existing_skipped"] == 3  # all 3 Track A 3D structures skipped!
        assert res_3d_comp["n_3d_chains_emitted"] == 3  # MIMIC3D + HOM2D3D + SPEXTRA1 (exact test & low-pLDDT rejected)!

        # Also verify standalone `complement_shield_evicted_only=True` when NO Track A shards exist yet
        standalone_root = tmp_path / "standalone_comp_only"
        res_shield_only = run_sequence_streaming_worker(
            partition_idx=0,
            num_partitions=1,
            shield_dir=shield_dir,
            work_dir=tmp_path / "work_standalone",
            dest_megacorpus_dir=standalone_root,
            corpus_track=CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT,
            complement_shield_evicted_only=True,
            uniref90_fasta=u90_fasta,
            diamond_batch_sequences=16,
            first_shard_target_tokens=100,
            shard_target_tokens=500,
            threads=4,
            min_free_gib=0.05,
            forbid_root_overlay=False,
        )
        assert res_shield_only["n_layer1_evicted"] == 2
        assert res_shield_only["n_sequences_emitted"] == 3  # ONLY BADACC1 + HOM30 + HOM50!

        # Step C: Build Track A and Track B indices on `hub_root` with cryptographic L1 `shield_dir` audit
        ta_doc = build_track_a_zero_leakage_index(
            hub_root,
            output_path=hub_root / TRACK_A_DEFAULT_INDEX_FILENAME,
            shield_dir=shield_dir,
            require_nonempty=True,
        )
        tb_doc = build_track_b_open_comparable_index(
            hub_root,
            output_path=hub_root / TRACK_B_DEFAULT_INDEX_FILENAME,
            shield_dir=shield_dir,
            require_nonempty_complement=True,
            require_nonempty=True,
        )
        assert ta_doc["total_sequences"] == 4
        assert ta_doc["total_structures_3d"] == 3
        assert tb_doc["total_sequences"] == 7
        assert tb_doc["total_structures_3d"] == 6
        assert tb_doc["deduplication_summary"]["n_duplicate_sequences_dropped"] == 0
        assert tb_doc["deduplication_summary"]["n_duplicate_struct3d_dropped"] == 0

        ds_a = IndexedPanModalDataset.from_index_file(hub_root / TRACK_A_DEFAULT_INDEX_FILENAME)
        ds_b = IndexedPanModalDataset.from_index_file(hub_root / TRACK_B_DEFAULT_INDEX_FILENAME)

        seqs_in_a = {decode_tokens_u8(ds_a[i]["tokens"]) for i in range(ds_a.n_seq_items)}
        seqs_in_b = {decode_tokens_u8(ds_b[i]["tokens"]) for i in range(ds_b.n_seq_items)}
        s3d_in_a = {decode_tokens_u8(ds_a[ds_a.encode_3d_item_id(i)]["tokens"]) for i in range(ds_a.n_3d_items)}
        s3d_in_b = {decode_tokens_u8(ds_b[ds_b.encode_3d_item_id(i)]["tokens"]) for i in range(ds_b.n_3d_items)}

        assert seqs_in_a == set(clean_track_a_seqs)
        assert seqs_in_b == set(clean_track_a_seqs) | {l1_ann_homolog_seq, l2_homolog_30_seq, l2_homolog_50_seq}
        assert unseen_fold_test_seq not in seqs_in_b
        assert seen_wt_test_seq not in seqs_in_b

        assert s3d_in_a == set(clean_track_a_3d_seqs)
        assert s3d_in_b == set(clean_track_a_3d_seqs) | {
            l3_fold_mimic_3d_seq,
            l2_homolog_3d_seq,
            extra_open_swissprot_3d_seq,
        }
        assert unseen_fold_test_seq not in s3d_in_b
        assert low_plddt_3d_seq not in s3d_in_b

        # Named FASTA sources: stop codons, MGnify `FL=0` fragments, single-source shards, exact tag toggles
        jgi_seqs = [_rand_seq(rng, 66 + 3 * i) for i in range(3)]
        jgi_fa = tmp_path / "jgi_gem_sample.faa"
        jgi_fa.write_text(
            f">GEM_PROT_0001\n{jgi_seqs[0]}*\n"  # terminal stop: stripped, admitted
            f">GEM_PROT_0002\n{jgi_seqs[1][:30]}*{jgi_seqs[1][30:]}\n"  # internal stop: rejected
            f">GEM_PROT_0003\n{jgi_seqs[2]}\n",
            encoding="utf-8",
        )
        mgy_seqs = [_rand_seq(rng, 72), _rand_seq(rng, 74)]
        mgy_fa = tmp_path / "mgy_sample.fa"
        mgy_fa.write_text(
            f">MGYP000000000001 FL=1 CR=0\n{mgy_seqs[0]}\n>MGYP000000000002 FL=0 CR=0\n{mgy_seqs[1]}\n",
            encoding="utf-8",
        )
        seq_worker_kwargs = {
            "partition_idx": 0,
            "num_partitions": 1,
            "shield_dir": shield_dir,
            "hub_url": hub_url,
            "hub_token": "dual_tok",
            "diamond_batch_sequences": 16,
            "first_shard_target_tokens": 5000,
            "shard_target_tokens": 5000,
            "threads": 4,
            "min_free_gib": 0.05,
            "forbid_root_overlay": False,
        }
        res_named = run_sequence_streaming_worker(
            work_dir=tmp_path / "work_named",
            named_seq_sources=[f"jgi_gem={jgi_fa}", f"mgnify={mgy_fa}"],
            split_fasta_fragments=True,
            **seq_worker_kwargs,
        )
        assert res_named["n_terminal_stop_stripped"] == 1
        assert res_named["n_internal_stop_rejected"] == 1
        assert res_named["n_fragment_records_excluded"] == 1
        assert res_named["n_sequences_emitted"] == 3
        named_tags = [
            json.loads(m.read_text(encoding="utf-8"))["source_tag"]
            for m in sorted((hub_root / SEQ_BASE_DIRNAME).glob("*/shard_manifest.json"))
        ]
        assert named_tags.count("jgi_gem") == 1 and named_tags.count("mgnify") == 1  # never a mixed tail shard

        ta_named = build_track_a_zero_leakage_index(hub_root, shield_dir=shield_dir, require_nonempty=True)
        assert ta_named["total_sequences"] == 7
        by_tag = ta_named["composition"]["by_source_tag"]["sequences"]
        assert by_tag["jgi_gem"]["n_sequences_active"] == 2 and by_tag["mgnify"]["n_sequences_active"] == 1
        ta_excl_jgi = build_track_a_zero_leakage_index(
            hub_root, shield_dir=shield_dir, require_nonempty=True, exclude_source_tags=["jgi_gem"]
        )
        assert ta_excl_jgi["total_sequences"] == 5
        assert "jgi_gem" not in ta_excl_jgi["composition"]["by_source_tag"]["sequences"]
        assert ta_excl_jgi["source_tag_selection"]["excluded_by_modality_and_tag"] == {  # stated, never silent
            "sequence": {"jgi_gem": {"n_shards": 1, "n_items": 2, "n_tokens": by_tag["jgi_gem"]["total_tokens_active"]}}}
        ta_jgi_only = build_track_a_zero_leakage_index(
            hub_root, shield_dir=shield_dir, include_source_tags=["jgi*"]
        )
        assert set(ta_jgi_only["composition"]["by_source_tag"]["sequences"]) == {"jgi_gem"}
        ta_no_prefix = build_track_a_zero_leakage_index(hub_root, shield_dir=shield_dir, include_source_tags=["jgi"])
        assert ta_no_prefix["total_sequences"] == 0  # plain tags match exactly, never implicitly as prefixes

        empty_src = tmp_path / "not_a_fasta.fa"
        empty_src.write_text("no records in this non-empty file\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="0 records from non-empty source"):
            run_sequence_streaming_worker(
                work_dir=tmp_path / "work_empty", named_seq_sources=[f"jgi_gem={empty_src}"], **seq_worker_kwargs
            )

        # Same-pass Track B: a Track A run over a Foldseek flat DB also publishes every shield-evicted chain (L1
        # annotation, L2, L3; never an L1 exact holdout) as complement shards, and its Track A output is unchanged
        pdb_dir = tmp_path / "same_pass_pdbs"
        pdb_dir.mkdir()
        for acc, txt in [
            ("EXACTUF", _make_beta_sheet_pdb_text(unseen_fold_test_seq, bfactor=94.0)),
            ("BADACC1", _make_synthetic_helical_pdb_text(l1_ann_homolog_seq, bfactor=90.0)),
            ("MIMIC3D", _make_beta_sheet_pdb_text(l3_fold_mimic_3d_seq, bfactor=92.0)),
            ("HOM2D3D", _make_synthetic_helical_pdb_text(l2_homolog_3d_seq, bfactor=89.0)),
            *[
                (f"CLN3D{i:02d}", _make_synthetic_helical_pdb_text(sq, bfactor=88.0))
                for i, sq in enumerate(clean_track_a_3d_seqs)
            ],
        ]:
            (pdb_dir / f"AF-{acc}-F1-model_v6.pdb").write_text(txt, encoding="utf-8")
        fs_db = tmp_path / "same_pass_db" / "mini"
        fs_db.parent.mkdir()
        subprocess.run([str(shield_dir / "bin/foldseek"), "createdb", str(pdb_dir), str(fs_db), "-v", "0"], check=True)
        s3d_kwargs = {
            "partition_idx": 0,
            "num_partitions": 1,
            "shield_dir": shield_dir,
            "foldseek_db_sources": [f"foldseek_mini={fs_db}"],
            "experimental_structures": True,
            "skip_default_ebi_tarballs": True,
            "batch_size": 8,
            "first_shard_batch_size": 8,
            "threads": 4,
            "min_free_gib": 0.05,
            "forbid_root_overlay": False,
        }
        plain_root, same_root = tmp_path / "track_a_only", tmp_path / "same_pass"
        res_plain = run_struct3d_streaming_worker(
            work_dir=tmp_path / "work_plain", dest_megacorpus_dir=plain_root, worker_tag="t_zero", **s3d_kwargs
        )
        res_same = run_struct3d_streaming_worker(
            work_dir=tmp_path / "work_same",
            dest_megacorpus_dir=same_root,
            worker_tag="t_zero",
            same_pass_complement_tag="t_open",
            **s3d_kwargs,
        )
        assert res_plain["n_3d_chains_emitted"] == res_same["n_3d_chains_emitted"] == 3
        assert res_same["n_complement_chains_emitted"] == 3
        a_plain, a_same = (
            sorted(
                (json.loads(m.read_text(encoding="utf-8")) for m in r.glob("struct3d_shards/*/shard_manifest.json")),
                key=lambda m: m["shard_id"],
            )
            for r in (plain_root, same_root)
        )
        for key in ("shard_id", "n_chains", "screened_count", "evicted_counts", "decontamination_shields"):
            assert [m[key] for m in a_plain] == [m[key] for m in a_same]
        comp_manifests = [
            json.loads(m.read_text(encoding="utf-8"))
            for m in same_root.glob("struct3d_open_complement_shards/*/shard_manifest.json")
        ]
        assert [m["shard_id"] for m in comp_manifests] == ["struct3d_open_comp_t_open_part00_shard0000"]
        tb_same_path = same_root / TRACK_B_DEFAULT_INDEX_FILENAME
        build_track_b_open_comparable_index(
            same_root, output_path=tb_same_path, shield_dir=shield_dir, require_nonempty_complement=True
        )
        ds_same = IndexedPanModalDataset.from_index_file(tb_same_path)
        s3d_same = {decode_tokens_u8(ds_same[ds_same.encode_3d_item_id(i)]["tokens"]) for i in range(ds_same.n_3d_items)}
        assert s3d_same == set(clean_track_a_3d_seqs) | {l1_ann_homolog_seq, l3_fold_mimic_3d_seq, l2_homolog_3d_seq}
        with pytest.raises(ValueError, match="same_pass_complement_tag needs a Track A run"):
            run_struct3d_streaming_worker(
                work_dir=tmp_path / "work_bad",
                dest_megacorpus_dir=tmp_path / "bad",
                tarball_sources=[str(tar_3d)],
                same_pass_complement_tag="t_open",
                **{**s3d_kwargs, "foldseek_db_sources": None},
            )

        # Verify real shield fingerprints helper still works untouched
        fps = collect_decontamination_shield_fingerprints(shield_dir, require_layer3=True)
        assert fps["holdout_sha256.bin"]["size_bytes"] == 64
        assert CORPUS_TRACK_ZERO_LEAKAGE == "zero_leakage"
    finally:
        server.shutdown()
        server.server_close()


def test_shield_extension_gates_legacy_shards_on_delta_screen_or_layer1_certification(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(20261210))
    old_shield = _build_minimal_test_shield(tmp_path)
    old_fps = collect_decontamination_shield_fingerprints(old_shield, require_layer3=True)
    s34_dir = tmp_path / "s3_4_min"

    # Delta targets: one new homolog panel (M500) + CATH 4.2 held-out chains (test/validation; train ignored)
    m500_a, m500_b = _rand_seq(rng, 90), _rand_seq(rng, 120)
    save_fast_packed_split_npz(
        s34_dir / "splits/eval_unseen_homolog_M500.npz",
        [
            AnnotatedSequence(seq_id=f"UniRef50_M5{i}", sequence=sq, cath_h="1.10.10.10", cath_t="1.10.10")
            for i, sq in enumerate((m500_a, m500_b))
        ],
    )
    cath_test_seq, cath_val_seq = _rand_seq(rng, 66), _rand_seq(rng, 100)
    cath_dir = tmp_path / "cath42_ingraham2019"
    cath_dir.mkdir()
    rows = []
    for name, sq in (("1abc.A", cath_test_seq), ("2xyz.B", cath_val_seq), ("3trn.A", _rand_seq(rng, 70))):
        _, coords, _, _ = parse_ncaco_pdb_lines(_make_synthetic_helical_pdb_text(sq).splitlines())
        bb = {atom: coords[:, k, :].astype(float).tolist() for k, atom in enumerate(("N", "CA", "C", "O"))}
        bb["N"][0] = [float("nan")] * 3
        rows.append(json.dumps({"name": name, "seq": sq, "coords": bb, "num_chains": 1, "CATH": ["1.10.10.10"]}))
    (cath_dir / "chain_set.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (cath_dir / "chain_set_splits.json").write_text(
        json.dumps({"train": ["3trn.A"], "validation": ["2xyz.B"], "test": ["1abc.A"]}), encoding="utf-8"
    )

    # Legacy Track A shards sealed against the predecessor shield
    root = tmp_path / "megacorpus_legacy"
    clean_seq = _rand_seq(rng, 80)
    legacy_seqs = [clean_seq, m500_a, _mutate_to_identity(m500_b, 0.8, rng), _mutate_to_identity(cath_val_seq, 0.6, rng)]
    write_sequence_megacorpus_shard(
        root / SEQ_BASE_DIRNAME / "seq_legacy",
        [(encode_aa20_bytes(sq), 0, seq_hash64(sq)) for sq in legacy_seqs],
        shard_id="seq_legacy",
        source_tag="uniref50",
        decontamination_shields=old_fps,
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    fold_mimic = parse_ncaco_pdb_bytes(  # same backbone as the CATH 4.2 test chain, unrelated sequence
        _make_synthetic_helical_pdb_text(_rand_seq(rng, 66), bfactor=99.0).encode("utf-8"), record_id="pdb_mimic"
    )
    clean_3d = parse_ncaco_pdb_bytes(
        _make_beta_sheet_pdb_text(_rand_seq(rng, 64), bfactor=99.0).encode("utf-8"), record_id="pdb_clean"
    )
    assert fold_mimic is not None and clean_3d is not None
    write_struct3d_megacorpus_shard(
        root / STRUCT3D_BASE_DIRNAME / "s3d_legacy",
        [(c, np.zeros(len(c.sequence), dtype=np.uint8)) for c in (fold_mimic, clean_3d)],
        shard_id="s3d_legacy",
        source_tag="pdb_cath",
        decontamination_shields=old_fps,
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    new_shield = tmp_path / "shield_extended"
    manifest = extend_shield_with_delta_targets(
        shield_dir=old_shield,
        output_shield_dir=new_shield,
        work_dir=tmp_path / "extend_work",
        delta_id="homolog_m500_cath42",
        s3_4_bundle_dirs=[s34_dir],
        homolog_splits=["eval_unseen_homolog_M500"],
        cath42_chain_set_jsonl=cath_dir / "chain_set.jsonl",
        cath42_splits_json=cath_dir / "chain_set_splits.json",
        threads=2,
    )
    lineage = manifest["lineage"][-1]
    assert lineage["predecessor_holdout_sha256"] == old_fps["holdout_sha256.bin"]["sha256"]
    assert lineage["inputs"]["cath42_ingraham2019"]["n_chains_by_split"] == {"test": 1, "validation": 1}
    assert lineage["added_holdout_exact_sha256"] == 4
    assert lineage["added_foldseek_3d_targets"] == {"cath42_ingraham2019": 2}
    collect_decontamination_shield_fingerprints(new_shield, require_layer3=True)

    with pytest.raises(RuntimeError, match="no delta-screen receipt"):
        build_track_a_zero_leakage_index(root, shield_dir=new_shield)
    ta_l1 = build_track_a_zero_leakage_index(root, shield_dir=new_shield, certify_delta_layer1_only=True)
    assert ta_l1["total_sequences"] == 3 and ta_l1["total_structures_3d"] == 2
    cert = ta_l1["shield_certification"]
    assert cert["n_items_evicted_delta_layer1_exact"] == 1
    assert cert["by_delta_id"]["homolog_m500_cath42"]["n_shards_layer1_only"] == 2
    tb = build_track_b_open_comparable_index(root, shield_dir=new_shield)  # Track B: Layer-1 exact only
    assert tb["total_sequences"] == 3

    receipts = root / "shield_delta_screens/homolog_m500_cath42"
    rec_seq = run_shield_delta_screen(
        shard_dir=root / SEQ_BASE_DIRNAME / "seq_legacy",
        shard_kind=SEQ_BASE_DIRNAME,
        shield_dir=new_shield,
        delta_id="homolog_m500_cath42",
        work_dir=tmp_path / "delta_work",
        receipt_path=receipts / SEQ_BASE_DIRNAME / "seq_legacy.json",
        threads=2,
    )
    assert rec_seq["evicted_local_indices"] == [1, 2, 3]
    rec_3d = run_shield_delta_screen(
        shard_dir=root / STRUCT3D_BASE_DIRNAME / "s3d_legacy",
        shard_kind=STRUCT3D_BASE_DIRNAME,
        shield_dir=new_shield,
        delta_id="homolog_m500_cath42",
        work_dir=tmp_path / "delta_work",
        receipt_path=receipts / STRUCT3D_BASE_DIRNAME / "s3d_legacy.json",
        threads=2,
    )
    assert rec_3d["n_evicted_l3_foldseek"] == 1 and rec_3d["evicted_local_indices"] == [0]

    ta = build_track_a_zero_leakage_index(root, shield_dir=new_shield)
    assert ta["total_sequences"] == 1 and ta["total_structures_3d"] == 1
    assert ta["composition"]["by_source_tag"]["sequences"]["uniref50"]["n_sequences_dropped_shield_delta"] == 3
    assert ta["shield_certification"]["by_delta_id"]["homolog_m500_cath42"]["n_shards_delta_screened"] == 2

    stale = json.loads((receipts / SEQ_BASE_DIRNAME / "seq_legacy.json").read_text(encoding="utf-8"))
    stale["manifest_sha256"] = "0" * 64
    write_json_with_sha256(receipts / SEQ_BASE_DIRNAME / "seq_legacy.json", stale)
    with pytest.raises(RuntimeError, match="does not match"):
        build_track_a_zero_leakage_index(root, shield_dir=new_shield)

    write_sequence_megacorpus_shard(
        root / SEQ_BASE_DIRNAME / "seq_unknown_shield",
        [(encode_aa20_bytes(clean_seq), 0, seq_hash64(clean_seq))],
        shard_id="seq_unknown_shield",
        decontamination_shields=_make_valid_shields_dict(include_l3=False),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    with pytest.raises(RuntimeError, match="nor a recorded predecessor"):
        build_track_b_open_comparable_index(root, shield_dir=new_shield)


def test_structure_confidence_is_null_for_experimental_chains_and_filtered_only_at_index_time(tmp_path: Path) -> None:
    from dataclasses import replace as dc_replace

    rng = np.random.default_rng(4242)
    root = tmp_path / "mc"

    def _cand(rid: str, mean_plddt: float) -> tuple[object, np.ndarray]:
        sq = _rand_seq(rng, 64)
        c = parse_ncaco_pdb_bytes(
            _make_synthetic_helical_pdb_text(sq, bfactor=88.0).encode("utf-8"), record_id=rid, min_plddt=0.0
        )
        assert c is not None
        return (dc_replace(c, mean_plddt=mean_plddt), np.zeros(len(sq), dtype=np.uint8))

    def _write(name: str, chains: list, *, tag: str, provenance: str | None) -> None:
        write_struct3d_megacorpus_shard(
            root / STRUCT3D_BASE_DIRNAME / name,
            chains,
            shard_id=name,
            source_tag=tag,
            plddt_provenance=provenance,
            decontamination_shields=_make_valid_shields_dict(include_l3=True),
            min_free_gib=0.05,
            forbid_root_overlay=False,
        )

    nan = float("nan")
    _write("pred", [_cand("P90", 90.0), _cand("P60", 60.0), _cand("PNULL", nan)], tag="afdb50", provenance=None)
    _write("expt", [_cand("X0", nan), _cand("X1", nan)], tag="pdb_experimental", provenance=EXPERIMENTAL_PLDDT_PROVENANCE)
    with pytest.raises(ValueError, match="confidence value"):
        _write("expt_bad", [_cand("XB", 80.0)], tag="pdb_experimental", provenance=EXPERIMENTAL_PLDDT_PROVENANCE)
    expt = Struct3DMegacorpusShard(root / STRUCT3D_BASE_DIRNAME / "expt")
    assert expt.structure_kind == "experimental" and expt.manifest["mean_plddt_avg"] is None
    assert bool(np.isnan(np.asarray(expt.mean_plddt, dtype=np.float32)).all())
    pred = Struct3DMegacorpusShard(root / STRUCT3D_BASE_DIRNAME / "pred")
    assert pred.structure_kind == "predicted" and pred.manifest["n_chains_confidence_null"] == 1

    def _active(**kw: object) -> dict[str, tuple[int, int, int]]:
        doc = build_track_a_zero_leakage_index(root, verify_binary_sha256=False, **kw)
        by_tag = doc["by_source_tag"]["structures_3d"]
        return {
            t: (r["n_chains_active"], r["n_chains_dropped_confidence"], r["n_chains_confidence_null_active"])
            for t, r in by_tag.items()
        }

    # Without a threshold every chain stays; experimental chains are never filtered and are always null
    assert _active() == {"afdb50": (3, 0, 1), "pdb_experimental": (2, 0, 2)}
    assert _active(min_plddt=70.0, null_confidence="keep") == {"afdb50": (2, 1, 1), "pdb_experimental": (2, 0, 2)}
    assert _active(min_plddt=70.0, null_confidence="drop") == {"afdb50": (1, 2, 0), "pdb_experimental": (2, 0, 2)}
    with pytest.raises(ValueError, match="null_confidence"):
        build_track_a_zero_leakage_index(root, verify_binary_sha256=False, min_plddt=70.0)

    # A sealed sequence-keyed table supplies the confidence of chains of its source tags that store none: a chain's
    # own value wins, other tags are untouched, and too little coverage stops the build before the index is written
    own60, dup, avg, unrec, miss, esm = (
        _cand(r, v) for r, v in [("T60", 60.0), ("TD", nan), ("TA", nan), ("TU", nan), ("TM", nan), ("E", nan)]
    )
    _write("pred_tab", [own60, dup, avg, unrec, miss], tag="afdb50", provenance=None)
    _write("esm", [esm], tag="esmatlas", provenance=None)
    # rows as the table builder writes them: one per sequence (exact beats cluster_average, minimum within a kind)
    rows = np.zeros(5, dtype=CONFIDENCE_TABLE_DTYPE)
    for i, ((c, _), k, v) in enumerate([(own60, 2, 99.0), (dup, 1, 68.0), (avg, 2, 75.0), (unrec, 3, 80.0), (esm, 1, 99.0)]):
        rows[i] = (np.frombuffer(c.seq_sha256_b32, dtype=np.uint8), k, v)
    rows = rows[sorted(range(rows.size), key=lambda i: bytes(rows["seq_sha256"][i]))]
    rows.tofile(tmp_path / "afdb50_confidence.bin")
    table = tmp_path / "afdb50_confidence_manifest.json"
    digest = write_json_with_sha256(
        table,
        {
            "schema": CONFIDENCE_TABLE_SCHEMA,
            "table": {"file": "afdb50_confidence.bin", "sha256": sha256_file(tmp_path / "afdb50_confidence.bin")},
            "kinds": {"1": "exact", "2": "cluster_average", "3": "cluster_average_unreconciled"},
            "cluster_flags": {"nmem_mismatched_clusters": 1, "nmem_mismatched_clusters_listing_more": 1},
        },
    )
    gated = {
        "min_plddt": 70.0,
        "null_confidence": "drop",
        "confidence_table": table,
        "confidence_table_source_tags": ["afdb50"],
    }
    with pytest.raises(RuntimeError, match="confidence gate failed, index not sealed"):  # 6 of 8 matched
        build_track_a_zero_leakage_index(root, verify_binary_sha256=False, confidence_gate_min_matched_fraction=0.8, **gated)
    doc = build_track_a_zero_leakage_index(
        root, verify_binary_sha256=False, confidence_gate_min_active_chains=2, **gated
    )
    gate = doc["structure_confidence_filter"]["confidence_table_gate"]
    assert (gate["n_matched_cluster_average"], gate["n_matched_cluster_average_unreconciled"]) == (1, 1)
    assert doc["by_source_tag"]["structures_3d"]["afdb50"]["n_chains_active"] == 3  # P90 (own), TA (75), TU (80)
    conf = doc["structure_confidence_filter"]
    assert conf["chains_by_kind_by_source_tag"]["afdb50"] == {
        "exact": {"kept": 1, "dropped": 3},
        "cluster_average": {"kept": 1, "dropped": 0},
        "cluster_average_unreconciled": {"kept": 1, "dropped": 0},
        "null": {"kept": 0, "dropped": 2},
    }
    # the strict corpus drops a confidence kind at index time, whatever the value, and records it
    strict = build_track_a_zero_leakage_index(
        root, verify_binary_sha256=False, confidence_gate_min_active_chains=2,
        drop_confidence_kinds=["cluster_average_unreconciled"], **gated,
    )
    s_conf = strict["structure_confidence_filter"]
    assert s_conf["dropped_confidence_kinds"] == ["cluster_average_unreconciled"]
    assert s_conf["chains_by_kind_by_source_tag"]["afdb50"]["cluster_average_unreconciled"] == {"kept": 0, "dropped": 1}
    assert strict["by_source_tag"]["structures_3d"]["afdb50"]["n_chains_active"] == 2
    with pytest.raises(ValueError, match="not among"):
        build_track_a_zero_leakage_index(root, verify_binary_sha256=False, drop_confidence_kinds=["exact"], **gated)
    assert conf["chains_by_kind_by_source_tag"]["esmatlas"]["null"] == {"kept": 0, "dropped": 1}  # shard emptied
    assert conf["confidence_table"]["manifest_sha256"] == digest and conf["confidence_table"]["n_rows"] == 5
    assert conf["confidence_table"]["release_facts"] == {  # the release's own facts travel into the index
        "cluster_flags": {"nmem_mismatched_clusters": 1, "nmem_mismatched_clusters_listing_more": 1}}
    assert conf["chains_by_kind"]["null"] == {"kept": 0, "dropped": 3}
    with pytest.raises(ValueError, match="only meaningful together with min_plddt"):
        build_track_a_zero_leakage_index(
            root, verify_binary_sha256=False, confidence_table=table, confidence_table_source_tags=["afdb50"]
        )
    table.with_name(f"{table.name}.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not match its .sha256 sidecar"):
        build_track_a_zero_leakage_index(root, verify_binary_sha256=False, **gated)


def test_source_cluster_ids_are_counted_per_kind_and_tag_after_dedup(tmp_path: Path) -> None:
    rng = np.random.default_rng(97)
    root = tmp_path / "mc"
    s = [_rand_seq(rng, 60 + i) for i in range(4)]

    def _rec(sq: str, cluster: int | None) -> tuple[np.ndarray, int, int, int | None]:
        t = encode_aa20_bytes(sq)
        assert t is not None
        return (t, 0, seq_hash64(sq), cluster)

    def _write(path: Path, recs: list, tag: str, **kw: object) -> None:
        write_sequence_megacorpus_shard(
            path,
            recs,
            shard_id=path.name,
            source_tag=tag,
            decontamination_shields=_make_valid_shields_dict(include_l3=False),
            min_free_gib=0.05,
            forbid_root_overlay=False,
            **kw,
        )

    members = {"source_records": "cluster_members", "source_cluster_kind": "bfd_a3m_entry"}
    _write(root / SEQ_BASE_DIRNAME / "bfd_a", [_rec(s[0], 5), _rec(s[1], 5), _rec(s[2], 7)], "bfd_metaclust", **members)
    comp = root / SEQ_COMPLEMENT_DIRNAME / "bfd_b"
    _write(comp, [_rec(s[0], 5), _rec(s[3], 9)], "bfd_metaclust_homolog_complement", **members)
    _stamp_complement_track(comp)
    with pytest.raises(ValueError, match="lack a bfd_a3m_entry id"):
        _write(tmp_path / "bad1", [_rec(s[0], None)], "bfd_metaclust", **members)
    with pytest.raises(ValueError, match="no source_cluster_kind"):
        _write(tmp_path / "bad2", [_rec(s[0], 5)], "bfd_metaclust")
    _write(tmp_path / "plain", [_rec(s[0], None)], "uniref50")
    # readers see id + 1 (cluster 0 stays distinct from "none") and zeros for a shard without source clusters
    assert SequenceMegacorpusShard(root / SEQ_BASE_DIRNAME / "bfd_a").source_cluster_ids.tolist() == [6, 6, 8]
    assert SequenceMegacorpusShard(tmp_path / "plain").source_cluster_ids.tolist() == [0]

    ta = build_track_a_zero_leakage_index(root, verify_binary_sha256=True)
    assert ta["source_clusters"] == {"bfd_a3m_entry": {"n_distinct_active": 2, "by_source_tag": {"bfd_metaclust": 2}}}
    assert ta["by_source_tag"]["sequences"]["bfd_metaclust"]["n_source_clusters_active"] == 2
    # Track B: the complement copy of s[0] is a duplicate, so only cluster 9 is new there
    tb = build_track_b_open_comparable_index(root, verify_binary_sha256=True)
    assert tb["source_clusters"]["bfd_a3m_entry"] == {
        "n_distinct_active": 3,
        "by_source_tag": {"bfd_metaclust": 2, "bfd_metaclust_homolog_complement": 1},
    }


def test_family_ids_that_are_not_layer1_families_read_as_absent(tmp_path: Path) -> None:
    """OMG's family ids are sample groups: the index declares them, counts the source family-less, states the
    metagenomic redundancy, and the dataset reads them as 0; an index whose declaration the rule no longer gives is
    refused."""
    rng = np.random.default_rng(7)
    root = tmp_path / "mc"
    for name, tag in (("omg", "omg_prot50_00003"), ("u90", "uniref90")):
        recs = []
        for i in range(2):
            t = encode_aa20_bytes(sq := _rand_seq(rng, 60 + i))
            assert t is not None
            recs.append((t, 5 + i, seq_hash64(sq)))
        write_sequence_megacorpus_shard(
            root / SEQ_BASE_DIRNAME / name, recs, shard_id=name, source_tag=tag,
            decontamination_shields=_make_valid_shields_dict(include_l3=False), min_free_gib=0.05,
            forbid_root_overlay=False,
        )
    # structure chains: an accession-prefix bucket (AF3D:<4 characters>) and a real family
    for name, fam in (("s3_bucket", "AF3D:A0A0"), ("s3_family", "CATH:1.10.10.10")):
        sq = _rand_seq(rng, 64)
        c = parse_ncaco_pdb_bytes(_make_synthetic_helical_pdb_text(sq, bfactor=88.0).encode(), record_id=name,
                                  min_plddt=0.0, family_str=fam)
        assert c is not None
        write_struct3d_megacorpus_shard(
            root / STRUCT3D_BASE_DIRNAME / name, [(c, np.zeros(len(sq), dtype=np.uint8))], shard_id=name,
            source_tag="foldseek_afdb50", decontamination_shields=_make_valid_shields_dict(include_l3=True),
            min_free_gib=0.05, forbid_root_overlay=False,
        )
    doc = build_track_a_zero_leakage_index(root, verify_binary_sha256=True)
    by_name = {e["shard_id"]: e for e in doc["seq_shards"]}
    assert [(by_name[n]["family_ids_layer1"], by_name[n]["sampling_component"]) for n in ("omg", "u90")] == [
        (False, "cluster_less"), (True, "annotated_family")]
    assert doc["by_source_tag"]["sequences"]["omg_prot50_00003"]["family_ids"].startswith("the assembly or sample")
    assert doc["known_limitations"] == [METAGENOMIC_REDUNDANCY_LIMITATION, STRUCT3D_FAMILY_COUNT_LIMITATION]
    assert doc["by_source_tag"]["structures_3d"]["foldseek_afdb50"]["n_chains_pseudo_family_active"] == 1

    ds = IndexedPanModalDataset(DualTrackCorpusIndex(doc, megacorpus_root=root, index_sha256="f" * 64))
    assert [ds.get_seq_family_id(i) for i in range(ds.n_seq_items)] == [0, 0, 5, 6]
    assert [int(sh3.family_ids[0]) for sh3 in ds.struct3d_shards] == [0, family_str_to_uint32("CATH:1.10.10.10")]
    by_name["u90"]["family_ids_layer1"] = False
    with pytest.raises(ValueError, match="rebuild the index"):
        IndexedPanModalDataset(DualTrackCorpusIndex(doc, megacorpus_root=root, index_sha256="f" * 64))

    from src.infosd.panmodal_arena.megacorpus import normalize_family_id

    assert normalize_family_id("UNCLUSTERED") == ""
    assert normalize_family_id("DARK:123") == ""
    assert normalize_family_id("CATH:1.10.10.10") == "CATH:1.10.10.10"
    with pytest.raises(ValueError, match="OMG"):
        normalize_family_id("OMG:sample_001")


def _staging_corpus(tmp_path: Path) -> tuple[Path, dict, list[str]]:
    """Three sequence sources (annotated, dark, source-clustered; one cross-shard duplicate) and two 3D shards."""
    rng = np.random.default_rng(2026)
    root = tmp_path / "mc"
    seqs = [_rand_seq(rng, 50 + i) for i in range(5)]

    def _rec(sq: str, fam: int, *cluster: int) -> tuple:
        t = encode_aa20_bytes(sq)
        assert t is not None
        return (t, fam, seq_hash64(sq), *cluster)

    def _seq(name: str, recs: list, tag: str, **kw: object) -> None:
        write_sequence_megacorpus_shard(
            root / SEQ_BASE_DIRNAME / name, recs, shard_id=name, source_tag=tag,
            decontamination_shields=_make_valid_shields_dict(include_l3=False), min_free_gib=0.05,
            forbid_root_overlay=False, **kw,
        )

    _seq("ann", [_rec(seqs[0], 3), _rec(seqs[1], 4)], "uniref90")
    _seq("clu", [_rec(seqs[3], 0, 0), _rec(seqs[4], 0, 9)], "bfd_metaclust",
         source_records="cluster_members", source_cluster_kind="bfd_a3m_entry")
    _seq("dark", [_rec(seqs[2], 0), _rec(seqs[0], 0)], "jgi_gem")  # seqs[0] repeats "ann": dropped by dedup
    for name in ("s3a", "s3b"):
        sq = _rand_seq(rng, 64)
        c = parse_ncaco_pdb_bytes(
            _make_synthetic_helical_pdb_text(sq, bfactor=88.0).encode(), record_id=name, min_plddt=0.0
        )
        assert c is not None
        write_struct3d_megacorpus_shard(
            root / STRUCT3D_BASE_DIRNAME / name, [(c, np.zeros(len(sq), dtype=np.uint8))], shard_id=name,
            source_tag="afdb50", decontamination_shields=_make_valid_shields_dict(include_l3=True),
            min_free_gib=0.05, forbid_root_overlay=False,
        )
    return root, build_track_a_zero_leakage_index(root, verify_binary_sha256=True), seqs


def _stage(root: Path, entry: dict, staged: Path) -> None:
    d = staged / entry["rel_path"]
    d.mkdir(parents=True)
    for name in ("shard_manifest.json", "shard_manifest.json.sha256", *entry["training_files"]):
        shutil.copyfile(root / entry["rel_path"] / name, d / name)


def test_select_shards_view_trains_from_staged_training_files_only(tmp_path: Path) -> None:
    root, doc, seqs = _staging_corpus(tmp_path)
    by_name = {Path(e["rel_path"]).name: e for e in doc["seq_shards"] + doc["struct3d_shards"]}
    assert {n: by_name[n]["sampling_component"] for n in ("ann", "clu", "dark")} == {
        "ann": "annotated_family", "clu": "source_cluster", "dark": "cluster_less"
    }
    assert set(by_name["ann"]["training_files"]) == set(SEQ_SHARD_TRAINING_FILES) - {"source_cluster_ids.bin"}
    assert set(by_name["clu"]["training_files"]) == set(SEQ_SHARD_TRAINING_FILES)
    assert set(by_name["s3b"]["training_files"]) == set(STRUCT3D_SHARD_TRAINING_FILES)

    staged = tmp_path / "staged"
    chosen = [by_name[n] for n in ("dark", "clu", "s3b")]
    for e in chosen:
        _stage(root, e, staged)
        verify_staged_shard(e, staged)
    index = DualTrackCorpusIndex(doc, megacorpus_root=staged, index_sha256="f" * 64)
    view = index.select_shards([by_name["dark"]["rel_path"], by_name["clu"]["rel_path"]], [by_name["s3b"]["rel_path"]])
    assert [Path(e["rel_path"]).name for e in view.seq_shards] == ["clu", "dark"]  # index order, not request order
    assert view.index_sha256 == "f" * 64 and view.total_sequences == 3 and view.total_structures_3d == 1
    assert view.total_sequence_tokens == len(seqs[2]) + len(seqs[3]) + len(seqs[4])
    assert view.payload["shard_offsets"]["seq_sample_offsets"] == [0, 2, 3]

    ds = IndexedPanModalDataset(view)  # opens only the staged shards, which hold no sequence digests
    got = {decode_tokens_u8(ds[i]["tokens"]) for i in range(ds.n_seq_items)}
    assert got == {seqs[2], seqs[3], seqs[4]}  # the duplicate stays dropped in the view
    assert ds.seq_shards[0].source_cluster_ids.tolist() == [1, 10] and ds.seq_shards[1].source_cluster_ids.tolist() == [0, 0]
    assert ds[ds.encode_3d_item_id(0)]["coords_ncaco"].shape == (64, 4, 3)
    for bad in ([by_name["clu"]["rel_path"], by_name["clu"]["rel_path"]], ["seq_shards/absent"]):
        with pytest.raises(ValueError, match="select_shards"):
            index.select_shards(bad, [])

    # an explicit shard list rebuilds an index over exactly those shards; every listed shard must exist
    listed = [by_name["dark"]["rel_path"], by_name["s3a"]["rel_path"]]
    sub = build_track_a_zero_leakage_index(root, verify_binary_sha256=False, shard_rel_paths=listed)
    assert sorted(e["rel_path"] for e in sub["seq_shards"] + sub["struct3d_shards"]) == sorted(listed)
    assert sub["total_sequences"] == 2  # seqs[0] is no longer shadowed by "ann"
    both_tracks = [*listed, "seq_open_complement_shards/comp", "struct3d_open_complement_shards/comp3d"]
    rebuilt = build_track_a_zero_leakage_index(root, verify_binary_sha256=False, shard_rel_paths=both_tracks)
    assert {**rebuilt, "created_utc": None} == {**sub, "created_utc": None}  # two builds may straddle a second
    with pytest.raises(RuntimeError, match="listed shards are not in the corpus"):
        build_track_a_zero_leakage_index(root, verify_binary_sha256=False, shard_rel_paths=[*listed, "seq_shards/x"])


def test_verify_staged_shard_rejects_tampered_files_and_a_mismatched_manifest(tmp_path: Path) -> None:
    root, doc, _ = _staging_corpus(tmp_path)
    by_name = {Path(e["rel_path"]).name: e for e in doc["seq_shards"] + doc["struct3d_shards"]}
    entry, staged = by_name["s3a"], tmp_path / "staged"
    _stage(root, entry, staged)
    d = staged / entry["rel_path"]
    verify_staged_shard(entry, staged)
    with pytest.raises(RuntimeError, match="Staged file"):  # a precomputed digest is checked like a read one
        verify_staged_shard(entry, staged, file_sha256={"coords_ncaco.bin": "0" * 64})

    raw = bytearray((d / "coords_ncaco.bin").read_bytes())
    raw[7] ^= 0xFF
    (d / "coords_ncaco.bin").write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="Staged file .*coords_ncaco.bin"):
        verify_staged_shard(entry, staged)

    shutil.rmtree(d)
    _stage(root, entry, staged)
    other = root / by_name["s3b"]["rel_path"]
    for name in ("shard_manifest.json", "shard_manifest.json.sha256"):
        shutil.copyfile(other / name, d / name)
    with pytest.raises(RuntimeError, match="Staged manifest"):
        verify_staged_shard(entry, staged)

    shutil.rmtree(d)
    _stage(root, entry, staged)
    shutil.copyfile(root / entry["rel_path"] / "seq_sha256.bin", d / "seq_sha256.bin")
    with pytest.raises(RuntimeError, match="expected exactly"):
        verify_staged_shard(entry, staged)


def test_struct3d_dedup_keeps_first_candidate_and_refuses_key_collisions(tmp_path: Path) -> None:
    """Index-time 3D dedup: the first candidate in shard order survives, a dropped chain never does, and two distinct
    hashes sharing the 8-byte key raise instead of silently dropping a distinct chain."""
    a, b, c = (np.full(32, v, dtype=np.uint8) for v in (1, 2, 3))
    a_twin_key = a.copy()
    a_twin_key[31] = 9  # same first 8 bytes as `a`, different sequence

    def run(shards: list[list[np.ndarray]], candidate: list[bool]) -> list[bool]:
        paths, starts, rows = [], [], []
        for k, digests in enumerate(shards):
            path = tmp_path / f"sha{k}.bin"
            np.stack(digests).tofile(path)
            paths.append(path)
            starts.append(len(rows))
            rows.extend(digests)
        mat = np.stack(rows)
        keys = np.ascontiguousarray(mat[:, :8]).view(">u8").ravel().astype(np.uint64)
        return _struct3d_duplicate_mask(keys, np.asarray(candidate), np.asarray(starts, dtype=np.int64), paths).tolist()

    # chain 0 (a) is dropped by a shield, so the copy of `a` in shard 1 survives; the later copies of `a` and `b` go
    assert run([[a, b], [a, c, b, a]], [False, True, True, True, True, True]) == [False, False, False, False, True, True]
    with pytest.raises(RuntimeError, match="wider key"):
        run([[a], [a_twin_key]], [True, True])



def test_shard_binaries_are_hashed_once_per_process_and_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.infosd.panmodal_arena import dual_track_index as dti

    root, doc, _ = _staging_corpus(tmp_path)
    d = tmp_path / "fresh" / "shard"  # a directory this process has not verified yet
    shutil.copytree(root / doc["seq_shards"][0]["rel_path"], d)
    calls: list[str] = []
    real = dti.sha256_file
    monkeypatch.setattr(dti, "sha256_file", lambda p: calls.append(Path(p).name) or real(p))
    dti.load_and_verify_shard_manifest(d, expected_schema=dti.MEGACORPUS_SEQ_SHARD_SCHEMA)
    first = len(calls)
    dti.load_and_verify_shard_manifest(d, expected_schema=dti.MEGACORPUS_SEQ_SHARD_SCHEMA)
    assert first > 1 and calls[first:] == ["shard_manifest.json"]  # Track B's pass re-reads only the manifest
    (d / "tokens.bin").write_bytes(b"")  # sizes are still checked on every pass
    with pytest.raises(RuntimeError, match="Binary size mismatch"):
        dti.load_and_verify_shard_manifest(d, expected_schema=dti.MEGACORPUS_SEQ_SHARD_SCHEMA)


def test_a_binary_hash_record_spares_rehashing_only_under_the_same_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.infosd.panmodal_arena import dual_track_index as dti

    root, doc, _ = _staging_corpus(tmp_path)
    rels = [e["rel_path"] for e in doc["seq_shards"] + doc["struct3d_shards"]]
    record = tmp_path / "binary_sha256_record.jsonl"
    monkeypatch.setattr(dti, "_BINARY_SHA256_VERIFIED", set())  # each reset stands for a fresh process
    assert dti.record_binary_sha256(record, root, rels)["hashed"] == len(rels)
    monkeypatch.setattr(dti, "_BINARY_SHA256_VERIFIED", set())
    assert dti.record_binary_sha256(record, root, rels) == {"hashed": 0, "already_recorded": len(rels), "excluded_by_tag": 0}
    monkeypatch.setattr(dti, "_BINARY_SHA256_VERIFIED", set())
    prov = dti.load_binary_sha256_record(record)
    assert prov["n_shards"] == len(rels) and len(record.read_text().splitlines()) == len(rels)
    calls: list[str] = []
    real = dti.sha256_file
    monkeypatch.setattr(dti, "sha256_file", lambda p: calls.append(Path(p).name) or real(p))
    dti.load_and_verify_shard_manifest(root / rels[0], expected_schema=dti.MEGACORPUS_SEQ_SHARD_SCHEMA)
    assert calls == ["shard_manifest.json"]  # a recorded shard's binaries are not hashed again
    monkeypatch.setattr(dti, "sha256_file", real)
    record.write_text(record.read_text().replace(prov["verifier_sha256"], "0" * 64, 1))
    with pytest.raises(RuntimeError, match="not written by this verification code"):
        dti.load_binary_sha256_record(record)


def test_parallel_shard_reads_build_the_same_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read threads and dedup scratch passes change nothing in the index; too little scratch fails the build."""
    from src.infosd.panmodal_arena import dual_track_index as dti

    root, _, _ = _staging_corpus(tmp_path)
    monkeypatch.setattr(dti, "_INLINE_DROPPED_CAP", 0)  # every dropped set goes to a sidecar file

    def build(threads: int, label: str = "") -> tuple[str, dict[str, bytes]]:
        out = tmp_path / f"threads{threads}{label}"
        dti.set_shard_read_threads(threads)
        try:
            docs = [
                dti.build_track_a_zero_leakage_index(root, output_path=out / "a.json"),
                dti.build_track_b_open_comparable_index(root, output_path=out / "b.json"),
            ]
        finally:
            dti.set_shard_read_threads(1)
        sidecars = {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*.bin"))}
        text = json.dumps(docs, sort_keys=True, default=str)
        return re.sub(r'"(created|built)[a-z_]*": "[^"]*"', "", text).replace(str(out), "<out>"), sidecars

    serial, parallel = build(1), build(4)
    assert serial[1] and parallel == serial
    # scratch for a few of the 64 dedup buckets at a time (16 bytes a row, 6 rows): written over several passes
    monkeypatch.setattr(dti.shutil, "disk_usage", lambda _p: SimpleNamespace(free=32))
    assert build(4, "_passes") == serial
    monkeypatch.setattr(dti.shutil, "disk_usage", lambda _p: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match="Sequence dedup needs"):
        dti.build_track_a_zero_leakage_index(root, output_path=tmp_path / "no_scratch" / "a.json")
