"""Unit and real-binary integration tests for Xirang zero-leakage pan-modal megacorpus streamer & stratified sampler."""
from __future__ import annotations

import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import threading

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.build_panmodal_zero_leakage_corpus import (  # noqa: E402
    _make_synthetic_helical_pdb_text,
    build_ncaco_pdb_from_ca_trace,
    parse_ncaco_pdb_lines,
    save_fast_packed_split_npz,
)
from scripts.panmodal_arena.stream_xirang_panmodal_megacorpus import (  # noqa: E402
    MegacorpusHubState,
    _detect_local_tar_open_mode,
    _make_hub_handler,
    _verify_tar_archive_integrity,
    download_url_parallel_ranges,
    prepare_consolidated_3layer_shield,
    run_sequence_streaming_worker,
    run_struct3d_streaming_worker,
    run_uniref90_hub_feeder,
)
from src.infosd.panmodal_arena.megacorpus import (  # noqa: E402
    CompactAccessionMap,
    CANONICAL_EBI_AFDB_V6_TARBALLS,
    Layer1ShieldIndex,
    PanModalMegacorpusDataset,
    StorageSafetyError,
    StratifiedPanModalMegacorpusSampler,
    assert_safe_storage_mount,
    assert_scratch_budget,
    decode_tokens_u8,
    encode_aa20_bytes,
    enforce_cpu_only_worker_limits,
    family_str_to_uint32,
    iter_afdb_tar_stream,
    partition_afdb_tarballs_balanced,
    seq_hash64,
    shannon_entropy_bits_fast,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.corpus import (  # noqa: E402
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    seq_sha256,
)
from src.infosd.supply_demand.spec import (  # noqa: E402
    AA20,
    assert_no_forbidden_infra_strings,
)


def _make_beta_sheet_pdb_text(sequence: str, *, bfactor: float = 91.0) -> str:
    """Create a planar anti-parallel beta-sheet 4-atom PDB structurally distinct from a 3-helix bundle."""
    L = len(sequence)
    ca = np.zeros((L, 3), dtype=np.float64)
    strand_len = 10
    for i in range(L):
        strand = i // strand_len
        pos = i % strand_len
        if strand % 2 == 1:
            pos = (strand_len - 1) - pos
        pleat = 0.55 if (i % 2 == 0) else -0.55
        ca[i] = [float(strand) * 4.7, pleat, float(pos) * 3.55]
    return build_ncaco_pdb_from_ca_trace(sequence, ca, bfactor=bfactor)


def _mutate_to_identity(seq: str, identity_frac: float, rng: np.random.Generator) -> str:
    chars = list(seq)
    L = len(chars)
    n_keep = int(round(float(identity_frac) * L))
    for idx in rng.choice(L, size=max(0, L - n_keep), replace=False):
        orig = chars[int(idx)]
        choices = [ch for ch in AA20 if ch != orig]
        chars[int(idx)] = choices[int(rng.integers(0, len(choices)))]
    return "".join(chars)


# --------------------------------------------------------------------------- #
# Test 1: Hard Storage Overlay Protection, Free-Space Guard & Thread/GPU Caps
# --------------------------------------------------------------------------- #


def test_storage_mount_guard_blocks_root_overlay_and_enforces_budgets(tmp_path: Path) -> None:
    # Simulated Xirang compute container `/proc/mounts` where `/` is a 50G overlay
    # and `/home/dataset-assist-0` is NOT mounted (falls onto `/` overlay!), while `/dev/shm` IS tmpfs.
    resolved_tmp = os.path.realpath(tmp_path)
    fake_mounts_root_overlay = (
        "overlay / overlay rw,relatime 0 0\n"
        "tmpfs /dev/shm tmpfs rw,nosuid,nodev,size=503316480k 0 0\n"
    )
    with pytest.raises(StorageSafetyError, match="root container overlay"):
        assert_safe_storage_mount(
            tmp_path / "unmounted_shared_vol/bad_write",
            min_free_gib=1.0,
            forbid_root_overlay=True,
            mounts_text=fake_mounts_root_overlay,
        )

    # When `tmp_path` resides on a dedicated high-capacity mount (`/dev/shm` or NFS shared volume), it passes
    fake_mounts_dedicated = (
        "overlay / overlay rw,relatime 0 0\n"
        f"tmpfs {resolved_tmp} tmpfs rw,relatime 0 0\n"
    )
    info = assert_safe_storage_mount(
        tmp_path / "megacorpus_work",
        min_free_gib=1.0,
        forbid_root_overlay=True,
        mounts_text=fake_mounts_dedicated,
    )
    assert info["mountpoint"] == resolved_tmp
    assert info["fstype"] == "tmpfs"

    # Impossible min_free_gib threshold must fail fast
    with pytest.raises(StorageSafetyError, match="Insufficient free space"):
        assert_safe_storage_mount(
            tmp_path / "megacorpus_work",
            min_free_gib=99_999_999.0,
            forbid_root_overlay=True,
            mounts_text=fake_mounts_dedicated,
        )

    # Scratch budget cap (`<= 120 GiB`) check
    scratch = tmp_path / "scratch_cap"
    scratch.mkdir()
    (scratch / "blob.bin").write_bytes(b"x" * 4096)
    assert assert_scratch_budget(scratch, max_used_gib=1.0) > 0.0
    with pytest.raises(StorageSafetyError, match="Scratch directory"):
        assert_scratch_budget(scratch, max_used_gib=1e-9)

    # Co-resident DDP protection: >24 threads must be rejected, and CUDA_VISIBLE_DEVICES forced empty
    with pytest.raises(ValueError, match="max_threads"):
        enforce_cpu_only_worker_limits(max_threads=32)
    lim = enforce_cpu_only_worker_limits(max_threads=24, nice_level=0)
    assert lim["cuda_visible_devices"] == ""
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


# --------------------------------------------------------------------------- #
# Test 2: Balanced EBI AFDB v6 Partitioning & Sequential Tar Streaming (`mode="r|*"`)
# --------------------------------------------------------------------------- #


def test_layer1_shield_loads_compact_accession_maps_with_dict_semantics(tmp_path: Path) -> None:
    """The Layer-1 accession lists load as compact maps: forbidden accessions leave the clean map, last label wins."""
    with gzip.open(tmp_path / "layer1_forbidden_accs.txt.gz", "wt", encoding="utf-8") as fh:
        fh.write("F99999\n\nF88888\n")
    with gzip.open(tmp_path / "layer1_clean_acc_fam.tsv.gz", "wt", encoding="utf-8") as fh:
        fh.write("P10001\tPF:PF00001\nF99999\tPF:PF00002\nP10001\tCATH:1.10.10.10\nP10002\tFORBIDDEN\n")
    (tmp_path / "holdout_sha256.bin").write_bytes(bytes(32))
    l1 = Layer1ShieldIndex.load_from_dir(tmp_path)
    assert isinstance(l1.clean_acc_to_fam, CompactAccessionMap) and len(l1.forbidden_accs) == 2
    assert "F99999" in l1.forbidden_accs and "P10001" not in l1.forbidden_accs and 7 not in l1.forbidden_accs
    assert l1.clean_acc_to_fam.get("P10001") == "CATH:1.10.10.10" and l1.clean_acc_to_fam.get("F99999", "x") == "x"
    assert l1.resolve_and_check("UniRef90_F99999", "", bytes(range(32)))[0] is False
    assert l1.resolve_and_check("UniRef90_P10002", "", bytes(range(32)))[0] is False
    assert l1.resolve_and_check("UniRef90_P10001", "", bytes(range(32))) == (True, "CATH:1.10.10.10")
    assert l1.resolve_and_check("UniRef90_P10001", "", bytes(32))[0] is False  # exact holdout hit
    unlocked = l1.clean_acc_to_fam.without(labels=("FORBIDDEN",))
    assert len(unlocked) == 1 and "P10002" not in unlocked


def test_afdb_tar_partitioning_and_streaming_pipe_filter() -> None:
    parts = partition_afdb_tarballs_balanced(CANONICAL_EBI_AFDB_V6_TARBALLS, num_partitions=8, stripe_swissprot=True)
    assert len(parts) == 8
    # Every partition puts its 1/8th stripe of swissprot_pdb_v6.tar at the FRONT ahead of 5-6 UP proteomes
    for p_idx, items in enumerate(parts):
        assert 6 <= len(items) <= 7
        assert items[0].tarball_name == "swissprot_pdb_v6.tar"
        sp_items = [w for w in items if w.tarball_name == "swissprot_pdb_v6.tar"]
        assert len(sp_items) == 1
        assert sp_items[0].member_mod_offset == p_idx
        assert sp_items[0].member_mod_stride == 8

    rng = np.random.Generator(np.random.PCG64(777))
    aa_arr = np.array(list(AA20))
    seq_good_0 = "".join(aa_arr[rng.integers(0, 20, size=64)].tolist())
    seq_good_1 = "".join(aa_arr[rng.integers(0, 20, size=72)].tolist())
    seq_low_plddt = "".join(aa_arr[rng.integers(0, 20, size=64)].tolist())
    seq_forb_acc = "".join(aa_arr[rng.integers(0, 20, size=64)].tolist())

    # Build an in-memory `.tar` containing `.pdb.gz` streams (non-seekable pipe simulation)
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:") as tf:
        for name, sq, bf in (
            ("AF-P10001-F1-model_v6.pdb.gz", seq_good_0, 88.5),
            ("AF-P10002-F1-model_v6.pdb.gz", seq_low_plddt, 71.0),  # < 75.0 -> filtered
            ("AF-F99999-F1-model_v6.pdb.gz", seq_forb_acc, 92.0),   # forbidden_acc -> evicted
            ("AF-P10003-F1-model_v6.pdb.gz", seq_good_1, 81.25),
        ):
            gz_bytes = gzip.compress(_make_synthetic_helical_pdb_text(sq, bfactor=bf).encode("utf-8"))
            ti = tarfile.TarInfo(name=name)
            ti.size = len(gz_bytes)
            tf.addfile(ti, io.BytesIO(gz_bytes))

    layer1 = Layer1ShieldIndex(
        forbidden_sigs=frozenset({"9.90.90", "G3DSA_T:9.90.90"}),
        forbidden_accs={"F99999"},
        clean_acc_to_fam={"P10001": "CATH:1.10.10.10", "P10003": "PF:PF00001"},
        holdout_sha256_b32=set(),
        holdout_hash64=set(),
    )
    st: dict[str, int] = {}
    seen_b32: set[bytes] = set()
    kept = list(
        iter_afdb_tar_stream(
            io.BytesIO(tar_buf.getvalue()),
            layer1=layer1,
            seen_sha256_b32=seen_b32,
            min_plddt=75.0,
            min_len=50,
            max_len=1024,
            stats_out=st,
        )
    )
    assert st["n_tar_members_seen"] == 4
    assert st["n_layer1_evicted"] == 1
    assert st["n_plddt_or_len_filtered"] == 1
    assert len(kept) == 2
    assert kept[0].sequence == seq_good_0
    assert kept[0].coords_ncaco.shape == (64, 4, 3)
    assert kept[0].family_str == "CATH:1.10.10.10"
    assert kept[1].sequence == seq_good_1
    assert kept[1].family_str == "PF:PF00001"


# --------------------------------------------------------------------------- #
# Test 3: End-to-End 3-Layer Shield + LAN Hub + Sequence/3D Streaming + Stratified DDP Sampler
# --------------------------------------------------------------------------- #


def test_end_to_end_shield_lan_hub_streaming_and_stratified_ddp_sampler(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(20261207))
    aa_arr = np.array(list(AA20))

    def _rand_high_entropy_seq(L: int) -> str:
        while True:
            sq = "".join(aa_arr[rng.integers(0, 20, size=L)].tolist())
            if shannon_entropy_bits_fast(sq) >= 3.2:
                return sq

    # 1. Build synthetic held-out benchmarks (`s3_4_base` + `wt_backbones_3d` + `interpro`)
    s34_dir = tmp_path / "s3_4_base"
    (s34_dir / "splits").mkdir(parents=True)
    unseen_fold_seq = _rand_high_entropy_seq(64)
    seen_wt_seq = _rand_high_entropy_seq(68)

    save_fast_packed_split_npz(
        s34_dir / "splits/eval_unseen_fold.npz",
        [AnnotatedSequence(seq_id="UniRef50_U90001", sequence=unseen_fold_seq, cath_h="9.90.90.10", cath_t="9.90.90")],
    )
    save_fast_packed_split_npz(
        s34_dir / "splits/eval_unseen_homolog_M2000.npz",
        [AnnotatedSequence(seq_id="UniRef50_H80001", sequence=seen_wt_seq, cath_h="1.10.10.10", cath_t="1.10.10")],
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
            '<db_xref dbkey="G3DSA:9.90.90.10"/><db_xref dbkey="PF99999"/>'
            "</member_list></interpro></interprodb>\n"
        )
    with gzip.open(ipr_dir / "protein2ipr.dat.gz", "wt", encoding="utf-8") as fh:
        fh.write("BADACC1\tIPR999999\tHeldOut\tG3DSA:9.90.90.10\t1\t60\n")
        fh.write("BRIDGE1\tIPR000001\tCleanA\tG3DSA:1.10.10.10\t1\t50\n")
        fh.write("BRIDGE1\tIPR000002\tCleanB\tG3DSA:2.40.50.10\t55\t110\n")
        for f_i in range(16):
            ch = f"1.10.10.{10 + f_i}"
            fh.write(f"CLN{f_i:04d}\tIPR000100\tClean\tG3DSA:{ch}\t1\t60\n")

    # Layer-3 Foldseek target: distinctive beta-sheet 3D structure for `unseen_fold_seq`
    wt_dir = tmp_path / "wt_backbones_3d"
    wt_dir.mkdir()
    u_sha = seq_sha256(unseen_fold_seq)
    _, beta_coords, _, _ = parse_ncaco_pdb_lines(_make_beta_sheet_pdb_text(unseen_fold_seq).splitlines())
    u_npz = wt_dir / "backbones" / u_sha[:2] / f"{u_sha}.npz"
    u_npz.parent.mkdir(parents=True)
    np.savez_compressed(
        u_npz,
        coords=beta_coords,
        res_mask=np.ones(len(unseen_fold_seq), dtype=np.bool_),
        sequence=np.asarray(unseen_fold_seq),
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
    shield_manifest = prepare_consolidated_3layer_shield(
        shield_dir=shield_dir,
        work_dir=work_dir,
        s3_4_bundle_dir=s34_dir,
        diamond_bin=REPO_ROOT / "external/tools/diamond/diamond",
        foldseek_tarball_or_bin=REPO_ROOT / "external/tools/foldseek-linux-avx2.tar.gz",
        wt_backbones_3d_dir=wt_dir,
        interpro_dir=ipr_dir,
        threads=4,
        min_free_gib=0.1,
        forbid_root_overlay=False,
    )
    assert shield_manifest["layer1"]["n_forbidden_accessions"] >= 2  # BADACC1 + BRIDGE1
    assert (shield_dir / "strict_30.dmnd").is_file()
    assert (shield_dir / "homolog_50.dmnd").is_file()
    assert (shield_dir / "bin/diamond").is_file()
    assert (shield_dir / "bin/foldseek").is_file()

    # 2. Launch live LAN HTTP Shard Hub Server in a background thread
    hub_root = tmp_path / "megacorpus_hub"
    hub_state = MegacorpusHubState(
        hub_root,
        min_free_gib=0.1,
        forbid_root_overlay=False,
        auth_token="unit_test_secret",
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_hub_handler(hub_state))
    port = server.server_address[1]
    hub_url = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # 3. Create synthetic sequence inputs (UniRef90 spool + OMG_prot50 parquet) with planted leaks:
        #    - 1 Layer-1 forbidden accession (`UniRef90_BADACC1`)
        #    - 1 multi-domain bridge (`UniRef90_BRIDGE1`)
        #    - 1 low-entropy homopolymer (`A` * 60, H = 0 < 2.85)
        #    - 1 Layer-2 >=30% unseen-fold homolog (`42%` identity to `unseen_fold_seq`)
        #    - 1 Layer-2 >=50% seen-WT homolog (`62%` identity to `seen_wt_seq`)
        #    - 24 clean diverse sequences across families + dark sequences
        leak_30_seq = _mutate_to_identity(unseen_fold_seq, 0.45, rng)
        leak_50_seq = _mutate_to_identity(seen_wt_seq, 0.65, rng)
        clean_seqs_expected: set[str] = set()

        spool_dir = work_dir / "u90_spool"
        spool_dir.mkdir(parents=True)
        u90_rows = [
            f"UniRef90_BADACC1\t\t{_rand_high_entropy_seq(60)}\n",
            f"UniRef90_BRIDGE1\t\t{_rand_high_entropy_seq(60)}\n",
            f"UniRef90_LOWENT1\t\t{'A' * 58 + 'CD'}\n",
            f"UniRef90_LEAK30\t\t{leak_30_seq}\n",
            f"UniRef90_LEAK50\t\t{leak_50_seq}\n",
        ]
        for i in range(16):
            sq = _rand_high_entropy_seq(54 + (i % 5) * 8)
            clean_seqs_expected.add(sq)
            u90_rows.append(f"UniRef90_CLN{i:04d}\t\t{sq}\n")
        for i in range(6):
            sq = _rand_high_entropy_seq(62 + i * 6)
            clean_seqs_expected.add(sq)
            u90_rows.append(f"UniRef90_DARK{i:04d}\t\t{sq}\n")

        with gzip.open(spool_dir / "chunk_00000.tsv.gz", "wt", encoding="utf-8") as fh:
            fh.writelines(u90_rows)
        (spool_dir / "_EOF.done").write_text("done\n", encoding="utf-8")

        omg_pq_path = tmp_path / "train-00000-of-00032.parquet"
        omg_ids = []
        omg_seqs = []
        for i in range(8):
            sq = _rand_high_entropy_seq(58 + i * 4)
            clean_seqs_expected.add(sq)
            omg_ids.append(f"MGYP00{i:02d}|contig_{i}")
            omg_seqs.append(sq)
        # Plant duplicate + low-entropy row in OMG parquet
        omg_ids.append("MGYP_DUP|contig_dup")
        omg_seqs.append(next(iter(clean_seqs_expected)))
        pq.write_table(pa.table({"id": omg_ids, "sequence": omg_seqs}), omg_pq_path)

        seq_res = run_sequence_streaming_worker(
            partition_idx=0,
            num_partitions=1,
            shield_dir=shield_dir,
            work_dir=work_dir,
            hub_url=hub_url,
            hub_token="unit_test_secret",
            uniref90_spool_dir=spool_dir,
            omg_parquet_paths=[omg_pq_path],
            diamond_batch_sequences=12,
            first_shard_target_tokens=500,
            shard_target_tokens=900,
            threads=4,
            min_free_gib=0.1,
            forbid_root_overlay=False,
        )
        assert seq_res["n_layer1_evicted"] == 2
        assert seq_res["n_low_entropy_filtered"] == 1
        assert seq_res["n_layer2_evicted"] == 2
        assert seq_res["n_duplicate_filtered"] == 1
        assert seq_res["n_sequences_emitted"] == len(clean_seqs_expected)
        assert seq_res["n_shards_emitted"] >= 2

        # Spool chunk & local uploaded shard scratch must have been cleaned up immediately
        assert not (spool_dir / "chunk_00000.tsv.gz").exists()

        # 4. Create synthetic 3D tarball with:
        #    - 12 clean helical 4-atom [N, CA, C, O] structures (`bfactor=89.0 >= 75`)
        #    - 1 Layer-3 structural fold leak: completely random <15% sequence identity,
        #      but identical beta-sheet 3D backbone to `unseen_fold_seq` (`TM >= 0.50`) -> must be evicted by Layer 3!
        tar_3d_path = tmp_path / "UP000000625_83333_ECOLI_v6.tar"
        clean_3d_seqs: list[str] = []
        structural_mimic_seq = _rand_high_entropy_seq(len(unseen_fold_seq))

        with tarfile.open(tar_3d_path, "w:") as tf:
            # Plant Layer-3 structural mimic (low seq identity, high TM-score to unseen_fold beta sheet)
            mimic_gz = gzip.compress(_make_beta_sheet_pdb_text(structural_mimic_seq, bfactor=92.0).encode("utf-8"))
            ti_m = tarfile.TarInfo(name="AF-MIMIC1-F1-model_v6.pdb.gz")
            ti_m.size = len(mimic_gz)
            tf.addfile(ti_m, io.BytesIO(mimic_gz))

            for i in range(12):
                sq3 = _rand_high_entropy_seq(56 + (i % 4) * 10)
                clean_3d_seqs.append(sq3)
                gz_b = gzip.compress(
                    _make_synthetic_helical_pdb_text(sq3, bfactor=86.0 + (i % 5), turn_rad=1.70 + 0.02 * i).encode("utf-8")
                )
                ti = tarfile.TarInfo(name=f"AF-CLN{i:04d}-F1-model_v6.pdb.gz")
                ti.size = len(gz_b)
                tf.addfile(ti, io.BytesIO(gz_b))

        s3d_res = run_struct3d_streaming_worker(
            partition_idx=0,
            num_partitions=1,
            shield_dir=shield_dir,
            work_dir=work_dir,
            hub_url=hub_url,
            hub_token="unit_test_secret",
            tarball_sources=[str(tar_3d_path)],
            batch_size=6,
            first_shard_batch_size=6,
            threads=4,
            min_free_gib=0.1,
            forbid_root_overlay=False,
        )
        assert s3d_res["n_l3_evicted"] >= 1
        assert s3d_res["n_3d_chains_emitted"] == 12
        assert s3d_res["n_shards_emitted"] == 3

        # Write a duplicate 3D shard containing the first 2 clean 3D chains to verify cross-shard `bytes32` dedup!
        dup_cand_shard = hub_root / "struct3d_shards/struct3d_dup_check"
        from src.infosd.panmodal_arena.megacorpus import Struct3DMegacorpusShard, parse_ncaco_pdb_bytes

        existing_3d_sh = Struct3DMegacorpusShard(next((hub_root / "struct3d_shards").iterdir()))
        dup_seq = decode_tokens_u8(existing_3d_sh.tokens[0 : int(existing_3d_sh.offsets[1])])
        dup_cand = parse_ncaco_pdb_bytes(
            _make_synthetic_helical_pdb_text(dup_seq, bfactor=88.0).encode("utf-8"),
            record_id="AFDB6_DUP0",
            min_plddt=75.0,
        )
        assert dup_cand is not None
        write_struct3d_megacorpus_shard(
            dup_cand_shard,
            [(dup_cand, np.zeros(len(dup_seq), dtype=np.uint8))],
            shard_id="struct3d_dup_check",
            min_free_gib=0.1,
            forbid_root_overlay=False,
        )
        prog = hub_state.refresh_progress()
        assert_no_forbidden_infra_strings(prog, label="build_progress.json")
        assert prog["struct3d_pool"]["total_chains_raw"] == 13

        # 5. Verify zero-copy `PanModalMegacorpusDataset` & `StratifiedPanModalMegacorpusSampler` (40% 3D + 60% Seq)
        dataset = PanModalMegacorpusDataset(hub_root, deduplicate_3d_across_shards=True)
        assert dataset.n_seq_items == len(clean_seqs_expected)
        assert dataset.n_3d_items == 12

        # Verify no leaked sequences exist anywhere in dataset
        emitted_all_seqs = {
            decode_tokens_u8(dataset[i]["tokens"]) for i in range(dataset.n_seq_items)
        } | {
            decode_tokens_u8(dataset[dataset.encode_3d_item_id(j)]["tokens"]) for j in range(dataset.n_3d_items)
        }
        assert unseen_fold_seq not in emitted_all_seqs
        assert leak_30_seq not in emitted_all_seqs
        assert leak_50_seq not in emitted_all_seqs
        assert structural_mimic_seq not in emitted_all_seqs

        # Test DDP `num_replicas=2` with `global_batch_size=20`, `p_3d_batch_ratio=0.40` -> exact 8 3D + 12 Seq per step
        sampler_r0 = StratifiedPanModalMegacorpusSampler(
            dataset,
            global_batch_size=20,
            p_3d_batch_ratio=0.40,
            num_replicas=2,
            rank=0,
            steps_per_epoch=6,
            max_per_family_per_epoch=2,
            length_bucket_window=3,
            seed=20261207,
        )
        sampler_r1 = StratifiedPanModalMegacorpusSampler(
            dataset,
            global_batch_size=20,
            p_3d_batch_ratio=0.40,
            num_replicas=2,
            rank=1,
            steps_per_epoch=6,
            max_per_family_per_epoch=2,
            length_bucket_window=3,
            seed=20261207,
        )
        batches_r0 = list(sampler_r0)
        batches_r1 = list(sampler_r1)
        assert len(batches_r0) == 6
        assert len(batches_r1) == 6

        for b0, b1 in zip(batches_r0, batches_r1):
            assert len(b0) == 10
            assert len(b1) == 10
            # Global batch has exact 8 (40%) 3D items and 12 (60%) sequence items, evenly split 4 + 4 across both ranks!
            n3_r0 = sum(1 for x in b0 if x < 0)
            n3_r1 = sum(1 for x in b1 if x < 0)
            assert n3_r0 + n3_r1 == 8
            assert n3_r0 == 4 and n3_r1 == 4

            collated = dataset.collate_batch(b0, max_len=256)
            assert collated["targets_aa"].shape[0] == 10
            assert int(collated["has_3d"].sum().item()) == 4
            # Verify 3D rows carry finite 4-atom [N, CA, C, O] coords and valid 0..19 3Di targets
            for r_i in range(10):
                v_len = int(collated["valid_mask"][r_i].sum().item())
                if bool(collated["has_3d"][r_i].item()):
                    assert bool(torch.isfinite(collated["coords_ncaco"][r_i, :v_len]).all().item())
                    assert bool(torch.isfinite(collated["coords_xyz"][r_i, :v_len]).all().item())
                    z_row = collated["z1_targets"][r_i, :v_len]
                    assert bool(((z_row >= 0) & (z_row < 20)).all().item())
                else:
                    assert bool(torch.isnan(collated["coords_ncaco"][r_i, :v_len]).all().item())
                    assert bool((collated["z1_targets"][r_i, :v_len] == -1).all().item())
    finally:
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------- #
# Test 4: Superfamily Balancing Caps Over-Represented Families in Sequence Pool
# --------------------------------------------------------------------------- #


def test_stratified_sampler_caps_dominant_superfamily(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(909))
    aa_arr = np.array(list(AA20))

    # Dominant family `FAM_HUGE` has 100 members; 10 rare families have 2 members each
    seq_records: list[tuple[np.ndarray, int, int]] = []
    huge_fid = family_str_to_uint32("CATH:1.10.10.10")
    for _ in range(100):
        sq = "".join(aa_arr[rng.integers(0, 20, size=60)].tolist())
        toks = encode_aa20_bytes(sq)
        assert toks is not None
        seq_records.append((toks, huge_fid, seq_hash64(sq)))

    rare_fids: set[int] = set()
    for r_idx in range(10):
        rfid = family_str_to_uint32(f"PF:PF{10000 + r_idx:05d}")
        rare_fids.add(rfid)
        for _ in range(2):
            sq = "".join(aa_arr[rng.integers(0, 20, size=60)].tolist())
            toks = encode_aa20_bytes(sq)
            assert toks is not None
            seq_records.append((toks, rfid, seq_hash64(sq)))

    write_sequence_megacorpus_shard(
        tmp_path / "seq_shards/seq_part00_shard0000",
        seq_records,
        shard_id="seq_part00_shard0000",
        min_free_gib=0.1,
        forbid_root_overlay=False,
    )
    ds = PanModalMegacorpusDataset(tmp_path)
    sampler = StratifiedPanModalMegacorpusSampler(
        ds,
        global_batch_size=11,
        p_3d_batch_ratio=0.0,
        steps_per_epoch=2,  # 22 total sequence items (= 2 capped from FAM_HUGE + 20 from 10 rare families!)
        max_per_family_per_epoch=2,
        seed=42,
    )
    drawn = [iid for batch in sampler for iid in batch]
    assert len(drawn) == 22
    drawn_fams = [ds[iid]["family_id"] for iid in drawn]
    # Without superfamily balancing, FAM_HUGE (100/120 = 83%) would take ~18/22 slots;
    # with `max_per_family_per_epoch=2`, FAM_HUGE gets strictly 2/22 slots!
    assert drawn_fams.count(huge_fid) == 2
    assert sum(1 for f in drawn_fams if f in rare_fids) == 20


# --------------------------------------------------------------------------- #
# Test 5: Truncated `.tar` Archive Fails Fast & Never Silently Writes `.done`
# --------------------------------------------------------------------------- #


def _build_minimal_test_shield(tmp_path: Path) -> Path:
    rng = np.random.Generator(np.random.PCG64(31415))
    aa_arr = np.array(list(AA20))
    unseen_seq = "".join(aa_arr[rng.integers(0, 20, size=60)].tolist())
    seen_wt_seq = "".join(aa_arr[rng.integers(0, 20, size=60)].tolist())
    s34_dir = tmp_path / "s3_4_min"
    (s34_dir / "splits").mkdir(parents=True, exist_ok=True)
    save_fast_packed_split_npz(
        s34_dir / "splits/eval_unseen_fold.npz",
        [AnnotatedSequence(seq_id="UniRef50_U90001", sequence=unseen_seq, cath_h="9.90.90.10", cath_t="9.90.90")],
    )
    save_fast_packed_split_npz(
        s34_dir / "splits/eval_unseen_homolog_M2000.npz",
        [AnnotatedSequence(seq_id="UniRef50_H80001", sequence=seen_wt_seq, cath_h="1.10.10.10", cath_t="1.10.10")],
    )
    write_json_with_sha256(
        s34_dir / "bundle_manifest.json",
        {"schema": BUNDLE_SCHEMA, "unseen_fold_topologies": ["9.90.90"], "benchmarks": {}},
    )
    wt_dir = tmp_path / "wt_backbones_min"
    u_sha = seq_sha256(unseen_seq)
    _, beta_coords, _, _ = parse_ncaco_pdb_lines(_make_beta_sheet_pdb_text(unseen_seq).splitlines())
    u_npz = wt_dir / "backbones" / u_sha[:2] / f"{u_sha}.npz"
    u_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        u_npz,
        coords=beta_coords,
        res_mask=np.ones(len(unseen_seq), dtype=np.bool_),
        sequence=np.asarray(unseen_seq),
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
    shield_dir = tmp_path / "shield_min"
    prepare_consolidated_3layer_shield(
        shield_dir=shield_dir,
        work_dir=tmp_path / "shield_work_min",
        s3_4_bundle_dir=s34_dir,
        diamond_bin=REPO_ROOT / "external/tools/diamond/diamond",
        foldseek_tarball_or_bin=REPO_ROOT / "external/tools/foldseek-linux-avx2.tar.gz",
        wt_backbones_3d_dir=wt_dir,
        threads=2,
        min_free_gib=0.1,
        forbid_root_overlay=False,
    )
    return shield_dir


def test_truncated_tar_fails_fast_and_never_marks_completed(tmp_path: Path) -> None:
    shield_dir = _build_minimal_test_shield(tmp_path)
    rng = np.random.Generator(np.random.PCG64(20261208))
    aa_arr = np.array(list(AA20))

    full_tar_buf = io.BytesIO()
    with tarfile.open(fileobj=full_tar_buf, mode="w:") as tf:
        for i in range(8):
            sq = "".join(aa_arr[rng.integers(0, 20, size=64)].tolist())
            gz_b = gzip.compress(_make_synthetic_helical_pdb_text(sq, bfactor=90.0).encode("utf-8"))
            ti = tarfile.TarInfo(name=f"AF-P2{i:04d}-F1-model_v6.pdb.gz")
            ti.size = len(gz_b)
            tf.addfile(ti, io.BytesIO(gz_b))
    full_bytes = full_tar_buf.getvalue()

    # Case A: truncated mid-member payload; Case B: truncated on an exact 512-byte boundary missing TAR EOF trailer
    cut_512 = ((len(full_bytes) // 2) // 512) * 512
    for case_tag, truncated_bytes in (
        ("mid_member", full_bytes[: len(full_bytes) // 2 + 137]),
        ("block_aligned_no_eof", full_bytes[:cut_512]),
    ):
        trunc_tar = tmp_path / f"UP000000625_{case_tag}_v6.tar"
        trunc_tar.write_bytes(truncated_bytes)
        work_dir = tmp_path / f"work_{case_tag}"
        dest_dir = tmp_path / f"dest_{case_tag}"

        with pytest.raises(RuntimeError, match="Fail-fast abort"):
            run_struct3d_streaming_worker(
                partition_idx=0,
                num_partitions=1,
                shield_dir=shield_dir,
                work_dir=work_dir,
                dest_megacorpus_dir=dest_dir,
                tarball_sources=[str(trunc_tar)],
                batch_size=2,
                first_shard_batch_size=2,
                threads=2,
                min_free_gib=0.1,
                forbid_root_overlay=False,
            )

        ckpt_dir = work_dir / "struct3d_part00/completed_sources"
        done_files = list(ckpt_dir.glob("*.done"))
        assert len(done_files) == 0
        s3d_shards = list((dest_dir / "struct3d_shards").glob("*")) if (dest_dir / "struct3d_shards").is_dir() else []
        assert len(s3d_shards) == 0


# --------------------------------------------------------------------------- #
# Test 6: Foldseek Flat DB (`Coordinate16` C_alpha + 3Di) & Full 4-Atom Priority
# --------------------------------------------------------------------------- #


def test_foldseek_flat_db_ca_reconstruction_and_4atom_dedup_priority(tmp_path: Path) -> None:
    shield_dir = _build_minimal_test_shield(tmp_path)
    foldseek_bin = shield_dir / "bin/foldseek"
    rng = np.random.Generator(np.random.PCG64(5150))
    aa_arr = np.array(list(AA20))

    seq_hi = "".join(aa_arr[rng.integers(0, 20, size=68)].tolist())
    seq_lo = "".join(aa_arr[rng.integers(0, 20, size=68)].tolist())

    pdb_src = tmp_path / "fs_src_pdbs"
    pdb_src.mkdir()
    true_4atom_txt = _make_synthetic_helical_pdb_text(seq_hi, bfactor=92.0, turn_rad=1.72)
    (pdb_src / "AF-A0A111-F1-model_v6.pdb").write_text(true_4atom_txt, encoding="utf-8")
    (pdb_src / "AF-A0A222-F1-model_v6.pdb").write_text(
        _make_synthetic_helical_pdb_text(seq_lo, bfactor=60.0),
        encoding="utf-8",
    )
    # An entry absent from the per-entry quality map is kept with a null confidence, never a defaulted value
    seq_unknown = "".join(aa_arr[rng.integers(0, 20, size=70)].tolist())
    (pdb_src / "AF-A0A333-F1-model_v6.pdb").write_text(
        _make_synthetic_helical_pdb_text(seq_unknown, bfactor=95.0),
        encoding="utf-8",
    )

    fs_db_dir = tmp_path / "fs_db_build"
    fs_db_dir.mkdir()
    subprocess.run(
        [str(foldseek_bin), "createdb", str(pdb_src), str(fs_db_dir / "afdb50_mini"), "-v", "0"],
        check=True,
    )
    fs_tar_gz = tmp_path / "afdb50_mini.tar.gz"
    with tarfile.open(fs_tar_gz, "w:gz") as tf:
        for fp in sorted(fs_db_dir.iterdir()):
            if fp.is_file():
                tf.add(fp, arcname=fp.name)

    reps_tsv_gz = tmp_path / "afdb_clu_v6_reps.tsv.gz"
    with gzip.open(reps_tsv_gz, "wt", encoding="utf-8") as fh:
        fh.write(f"A0A111\t0\t12\t{len(seq_hi)}\t{len(seq_hi)}\t91.5\t88.0\t9606\n")
        fh.write(f"A0A222\t1\t3\t{len(seq_lo)}\t{len(seq_lo)}\t61.0\t60.0\t2\n")

    dest_root = tmp_path / "megacorpus_fs"
    res = run_struct3d_streaming_worker(
        partition_idx=0,
        num_partitions=1,
        shield_dir=shield_dir,
        work_dir=tmp_path / "work_fs",
        dest_megacorpus_dir=dest_root,
        foldseek_db_sources=[str(fs_tar_gz)],
        afdb50_reps_tsv=str(reps_tsv_gz),
        skip_default_ebi_tarballs=True,
        batch_size=4,
        first_shard_batch_size=4,
        min_plddt=75.0,
        threads=2,
        min_free_gib=0.1,
        forbid_root_overlay=False,
    )
    assert res["n_3d_chains_emitted"] == 2
    assert res["n_confidence_null_kept"] == 1

    ds_ca = PanModalMegacorpusDataset(dest_root)
    assert ds_ca.n_3d_items == 2
    sh_ca = ds_ca.struct3d_shards[0]
    assert sh_ca.manifest["is_ca_reconstructed"] is True and sh_ca.manifest["structure_kind"] == "predicted"
    assert sh_ca.manifest["n_chains_confidence_null"] == 1 and sh_ca.manifest["mean_plddt_avg"] == pytest.approx(91.5)
    i_hi = int(np.flatnonzero(np.isfinite(np.asarray(sh_ca.mean_plddt, dtype=np.float32)))[0])
    ca_recon_coords = ds_ca[ds_ca.encode_3d_item_id(i_hi)]["coords_ncaco"].copy()

    # Now add a full 4-atom shard (`is_ca_reconstructed=False`) for `seq_hi` with a shifted origin (+25 A);
    # `PanModalMegacorpusDataset` deduplication must strictly prefer the full 4-atom shard over CA-reconstructed!
    from src.infosd.panmodal_arena.megacorpus import parse_ncaco_pdb_bytes

    cand_4atom = parse_ncaco_pdb_bytes(
        true_4atom_txt.encode("utf-8"),
        record_id="AFDB6_A0A111",
        min_plddt=75.0,
    )
    assert cand_4atom is not None
    assert cand_4atom.is_ca_reconstructed is False
    shifted_coords = (cand_4atom.coords_ncaco.astype(np.float32) + 25.0).astype(np.float16)
    cand_shifted = type(cand_4atom)(
        **{**cand_4atom.__dict__, "coords_ncaco": shifted_coords}
    )
    write_struct3d_megacorpus_shard(
        dest_root / "struct3d_shards/zz_full4atom_shard",
        [(cand_shifted, np.zeros(len(seq_hi), dtype=np.uint8))],
        shard_id="zz_full4atom_shard",
        source_tag="swissprot_pdb_v6",
        min_free_gib=0.1,
        forbid_root_overlay=False,
    )
    ds_merged = PanModalMegacorpusDataset(dest_root, deduplicate_3d_across_shards=True)
    assert ds_merged.n_3d_items == 2
    picked = [ds_merged[ds_merged.encode_3d_item_id(i)] for i in range(2)]
    picked_coords = next(it["coords_ncaco"] for it in picked if it["tokens"].size == len(seq_hi))
    assert not np.allclose(picked_coords, ca_recon_coords, atol=1.0)
    assert np.allclose(picked_coords, shifted_coords.astype(np.float32), atol=1e-2)


# --------------------------------------------------------------------------- #
# Test 7: Multi-Range HTTP 206 Downloader, Hub UniRef90 Feeder & Hygiene Scan
# --------------------------------------------------------------------------- #


def test_multi_range_downloader_and_hub_u90_feeder_end_to_end(tmp_path: Path) -> None:
    shield_dir = _build_minimal_test_shield(tmp_path)
    rng = np.random.Generator(np.random.PCG64(98765))
    aa_arr = np.array(list(AA20))

    u90_seqs: list[str] = []
    fasta_lines: list[str] = []
    for i in range(18):
        while True:
            sq = "".join(aa_arr[rng.integers(0, 20, size=58 + (i % 4) * 6)].tolist())
            if shannon_entropy_bits_fast(sq) >= 3.1:
                break
        u90_seqs.append(sq)
        fasta_lines.append(f">UniRef90_Q{i:05d}\n{sq[:30]}\n{sq[30:]}\n")
    u90_gz_bytes = gzip.compress("".join(fasta_lines).encode("utf-8"))

    class RangeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            total = len(u90_gz_bytes)
            rng_hdr = self.headers.get("Range", "")
            if rng_hdr.startswith("bytes="):
                s_part, e_part = rng_hdr[len("bytes=") :].split("-", 1)
                s0 = int(s_part)
                s1 = min(total - 1, int(e_part)) if e_part else total - 1
                body = u90_gz_bytes[s0 : s1 + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {s0}-{s1}/{total}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(total))
                self.end_headers()
                self.wfile.write(u90_gz_bytes)

    range_srv = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    r_port = range_srv.server_address[1]
    threading.Thread(target=range_srv.serve_forever, daemon=True).start()

    hub_root = tmp_path / "hub_u90"
    hub_state = MegacorpusHubState(hub_root, min_free_gib=0.1, forbid_root_overlay=False, auth_token="tok_u90")
    hub_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_hub_handler(hub_state))
    h_port = hub_srv.server_address[1]
    threading.Thread(target=hub_srv.serve_forever, daemon=True).start()

    try:
        u90_url = f"http://127.0.0.1:{r_port}/uniref90.fasta.gz"
        dl_test = tmp_path / "dl_u90.fasta.gz"
        download_url_parallel_ranges(u90_url, dl_test, num_connections=4, chunk_bytes=128)
        assert dl_test.read_bytes() == u90_gz_bytes

        feed_res = run_uniref90_hub_feeder(
            megacorpus_root=hub_root,
            uniref90_url=u90_url,
            num_partitions=2,
            num_connections=4,
            range_block_bytes=256,
            records_per_chunk=5,
            min_free_gib=0.1,
            forbid_root_overlay=False,
        )
        assert feed_res["total_clusters_emitted"] == 18
        assert feed_res["n_chunks_emitted"] == 4

        tot_emitted = 0
        for p_i in range(2):
            r_seq = run_sequence_streaming_worker(
                partition_idx=p_i,
                num_partitions=2,
                shield_dir=shield_dir,
                work_dir=tmp_path / "work_u90",
                hub_url=f"http://127.0.0.1:{h_port}",
                hub_token="tok_u90",
                pull_hub_u90_spool=True,
                diamond_batch_sequences=4,
                first_shard_target_tokens=100,
                shard_target_tokens=300,
                threads=2,
                min_free_gib=0.1,
                forbid_root_overlay=False,
                spool_poll_sec=0.2,
                spool_idle_timeout_sec=5.0,
            )
            tot_emitted += int(r_seq["n_sequences_emitted"])
        assert tot_emitted == 18

        prog_u90 = hub_state.refresh_progress()
        assert_no_forbidden_infra_strings(prog_u90, label="build_progress.json")

        # Verify source hygiene: zero proxy credentials / VLESS keys in any edited repository file
        for rel_p in (
            "src/infosd/panmodal_arena/megacorpus.py",
            "scripts/panmodal_arena/stream_xirang_panmodal_megacorpus.py",
            "tests/panmodal_arena/test_xirang_megacorpus_streamer.py",
        ):
            src_txt = (REPO_ROOT / rel_p).read_text(encoding="utf-8")
            assert ("vless" + "://") not in src_txt
            assert ("reality" + "Settings") not in src_txt
            assert ("xtls-rprx" + "-vision") not in src_txt
    finally:
        range_srv.shutdown()
        range_srv.server_close()
        hub_srv.shutdown()
        hub_srv.server_close()


def test_tgz_named_uncompressed_posix_tar_autodetect_and_corrupt_failfast(tmp_path: Path) -> None:
    """Upstream cath-dataset-nonredundant-S40.pdb.tgz is an uncompressed POSIX tar with `.tgz` suffix."""
    shield_dir = _build_minimal_test_shield(tmp_path)
    rng = np.random.Generator(np.random.PCG64(20261209))
    aa_arr = np.array(list(AA20))

    # 1. Build an uncompressed POSIX `.tar` named `cath-dataset-nonredundant-S40.pdb.tgz` (no `\x1f\x8b` magic!)
    cath_tgz = tmp_path / "cath-dataset-nonredundant-S40.pdb.tgz"
    with tarfile.open(cath_tgz, "w:") as tf:
        for i in range(4):
            sq = "".join(aa_arr[rng.integers(0, 20, size=60 + 4 * i)].tolist())
            pdb_bytes = _make_synthetic_helical_pdb_text(sq, bfactor=18.0).encode("utf-8")
            ti = tarfile.TarInfo(name=f"dompdb/1abcA{i:02d}")
            ti.size = len(pdb_bytes)
            tf.addfile(ti, io.BytesIO(pdb_bytes))

    raw_plain = cath_tgz.read_bytes()
    assert raw_plain[:2] != b"\x1f\x8b"
    assert _detect_local_tar_open_mode(cath_tgz) == "r:"
    _verify_tar_archive_integrity(cath_tgz)

    dest_dir = tmp_path / "dest_cath_plain_tgz"
    res = run_struct3d_streaming_worker(
        partition_idx=0,
        num_partitions=1,
        shield_dir=shield_dir,
        work_dir=tmp_path / "work_cath_plain_tgz",
        dest_megacorpus_dir=dest_dir,
        cath_s40_tgz=cath_tgz,
        skip_default_ebi_tarballs=True,
        batch_size=2,
        first_shard_batch_size=2,
        threads=2,
        min_free_gib=0.1,
        forbid_root_overlay=False,
    )
    assert res["n_3d_chains_emitted"] == 4

    # 2. Verify truly gzipped `.tgz` uses `"r:gz"` and still fails fast with RuntimeError when truncated
    good_gz_tgz = tmp_path / "real_gzipped.tgz"
    good_gz_tgz.write_bytes(gzip.compress(raw_plain))
    assert _detect_local_tar_open_mode(good_gz_tgz) == "r:gz"
    _verify_tar_archive_integrity(good_gz_tgz)

    trunc_gz_tgz = tmp_path / "truncated_gzipped.tgz"
    trunc_gz_tgz.write_bytes(good_gz_tgz.read_bytes()[:-12])
    with pytest.raises(RuntimeError, match="Truncated|Corrupt"):
        _verify_tar_archive_integrity(trunc_gz_tgz)

    # 3. Truly gzipped `.tgz` wrapping a truncated inner POSIX tar (valid gzip EOF, missing 512-byte zero trailer)
    inner_no_eof_gz = tmp_path / "inner_missing_eof.tgz"
    inner_no_eof_gz.write_bytes(gzip.compress(raw_plain[: ((len(raw_plain) // 2) // 512) * 512]))
    with pytest.raises(RuntimeError, match="512-byte zero EOF"):
        _verify_tar_archive_integrity(inner_no_eof_gz)

    # 4. Non-tar binary garbage padded with a 512-byte zero trailer must fail POSIX header validation
    bogus_plain_tgz = tmp_path / "bogus_header.tgz"
    bogus_plain_tgz.write_bytes((b"NOT_A_VALID_POSIX_TAR_HEADER" * 20)[:512] + (b"\x00" * 512))
    with pytest.raises(RuntimeError, match="Invalid POSIX tar header"):
        _verify_tar_archive_integrity(bogus_plain_tgz)



def test_hub_work_queue_lease_is_exclusive_and_expired_leases_are_reclaimed(tmp_path: Path) -> None:
    import json
    import time

    hub = MegacorpusHubState(tmp_path / "hub", min_free_gib=0.01, forbid_root_overlay=False, lease_sec=0.3)
    pending = hub.queue_root / "pending"
    for tid, prio, kind in (("task_low", 50, "named_seq_chunk"), ("task_high", 10, "struct3d_foldseek_flat")):
        doc = {"task_id": tid, "priority": prio, "kind": kind}
        (pending / f"{tid}.json").write_text(json.dumps(doc), encoding="utf-8")

    seq_only = hub.pop_task("w_seq", ["named_seq_chunk"])  # a kind filter skips higher-priority tasks of other kinds
    assert seq_only is not None and seq_only["task_id"] == "task_low"
    assert hub.ack_task("task_low", seq_only["lease_token"], {"ok": True})
    (pending / "task_low.json").write_text(
        json.dumps({"task_id": "task_low", "priority": 50, "kind": "named_seq_chunk"}), encoding="utf-8"
    )

    first = hub.pop_task("w0")
    second = hub.pop_task("w1")
    assert first is not None and second is not None
    assert [first["task_id"], second["task_id"]] == ["task_high", "task_low"]
    again = hub.pop_task("w0")  # w0 pops only when idle: a lease it took a moment ago is a pop whose response it lost
    assert again is not None and again["lease_token"] == first["lease_token"]
    assert hub.pop_task("w2") is None  # a leased task is never handed out twice
    assert not hub.ack_task("task_high", "wrong-token", {"ok": True})
    assert hub.renew_lease("task_high", first["lease_token"])

    time.sleep(0.5)
    reclaimed = hub.pop_task("w2")  # both leases expired: the orphan is reclaimed and re-leased with a new token
    assert reclaimed is not None and reclaimed["task_id"] == "task_high"
    assert reclaimed["lease_token"] != first["lease_token"] and reclaimed["n_lease_expiries"] == 1
    assert not hub.renew_lease("task_high", first["lease_token"])
    assert not hub.ack_task("task_high", first["lease_token"], {"ok": True})
    assert hub.ack_task("task_high", reclaimed["lease_token"], {"ok": True})
    assert (hub.queue_root / "done/task_high.json").is_file()


def test_chunking_streams_sources_from_the_hub_with_source_cluster_ids_and_resumes(staging_hub: Path) -> None:
    import json
    import tempfile

    from scripts.panmodal_arena.stream_xirang_panmodal_megacorpus import _iter_fasta_records
    from scripts.panmodal_arena.xirang import megacorpus_ingest_orchestrator as orch

    root, stage = staging_hub, staging_hub / "_staging/seq_sources"
    rng = np.random.default_rng(11)
    seqs = ["".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 60)) for _ in range(4)]

    def _chunk(tag: str, *extra: str, mem_gib: str = "4") -> None:
        scratch = tempfile.mkdtemp(dir=root.parent)
        args = orch.build_parser().parse_args(["chunk-fasta", "--scratch-dir", scratch, "--mem-gib", mem_gib,
                                               "--scratch-gib", "1", "--source-tag", tag, *extra])
        args.func(args)

    def _records(tag: str) -> list[tuple]:
        return [r for p in sorted(stage.glob(f"{tag}_chunk*.fa.gz")) for r in _iter_fasta_records(p, source_cluster=True)]

    # ColabFoldDB: the membership DB lists each cluster's member keys (alignment format, its fields separated by tabs
    # or, as in ColabFoldDB's _db_aln, spaces; or plain cluster format); a member without a header gets the fallback id
    _write_flat_db(stage / "cf/db_seq", {k: f"{sq}\n\0".encode() for k, sq in enumerate(seqs)}, 0)
    _write_flat_db(stage / "cf/db_seq_h", {k: (f"m{k} x\n\0" if k != 2 else "\n\0").encode() for k in range(4)}, 12)
    _write_flat_db(stage / "cf/db_aln", {10: b"0\t99\t1.0\n1 80 0.900 5.476E+08 0 23 0 23 3M\n\0", 20: b"2\n3\n\0"}, None)
    cf = ("--source-format", "mmseqs_db", "--source", "_staging/seq_sources/cf/db_seq",
          "--source-cluster-kind", "colabfold_envdb_cluster", "--records-per-chunk", "3")
    with pytest.raises(RuntimeError, match=r"needs 2\.0 GiB, more than the declared 1 GiB"):
        _chunk("cf", *cf, "--membership-db", "_staging/seq_sources/cf/db_aln", mem_gib="1")
    _chunk("cf", *cf, "--membership-db", "_staging/seq_sources/cf/db_aln")
    recs = _records("cf")
    assert [(r[0], r[2], r[3]) for r in recs] == [
        ("m0", seqs[0], 10), ("m1", seqs[1], 10), ("CF_2", seqs[2], 20), ("m3", seqs[3], 20)]
    done = json.loads((stage / ".chunked_cf.done").read_text())
    assert (done["n_records"], done["n_chunks"], done["membership"]["n_clusters"]) == (4, 2, 2)
    enqueue = orch.build_parser().parse_args(
        ["--megacorpus-root", str(root), "enqueue-seq-chunks", "--source-tag", "cf", "--source-records",
         "cluster_members", "--source-cluster-kind", "colabfold_envdb_cluster", "--priority", "70"])
    enqueue.func(enqueue)
    task = json.loads((root / "_work_queue/pending/seq_cf_zero_c0001.json").read_text())
    assert (task["chunk_rel"], task["source_cluster_kind"]) == ("_staging/seq_sources/cf_chunk0001.fa.gz",
                                                                 "colabfold_envdb_cluster")
    _write_flat_db(stage / "cf/db_aln_short", {10: b"0\n1\n\0", 20: b"2\n\0"}, None)
    with pytest.raises(RuntimeError, match="1 sequence keys have no cluster"):
        _chunk("cf_short", *cf, "--membership-db", "_staging/seq_sources/cf/db_aln_short")
    _write_flat_db(stage / "cf_rev/db_seq", {k: f"{sq}\n\0".encode() for k, sq in enumerate(seqs)}, 0, reverse_data=True)
    _write_flat_db(stage / "cf_rev/db_seq_h", {k: b"x\n\0" for k in range(4)}, 12)
    with pytest.raises(RuntimeError, match="not in key order"):
        _chunk("cf_rev", "--source-format", "mmseqs_db", "--source", "_staging/seq_sources/cf_rev/db_seq")

    # BFD: one A3M entry is one cluster, numbered by its ordinal in the ffdata, read from the tar stream
    a3m = b">r0 desc\nACDEF\n>m1\nAC-def\n\0>r1\nGHIKL\n\0"
    with tarfile.open(stage / "bfd.tar.gz", "w:gz") as tf:
        info = tarfile.TarInfo("bfd_x_a3m.ffdata")
        info.size = len(a3m)
        tf.addfile(info, io.BytesIO(a3m))
    _chunk("bfd", "--source-format", "a3m_tar", "--source", "_staging/seq_sources/bfd.tar.gz",
           "--source-cluster-kind", "bfd_a3m_entry")
    assert gzip.decompress((stage / "bfd_chunk0000.fa.gz").read_bytes()) == (
        b">r0 SC=0\nACDEF\n>m1 SC=0\nACDEF\n>r1 SC=1\nGHIKL\n")

    # FASTA: a task killed between staging its second chunk and its progress record resumes after the first chunk
    # and rewrites the second identically
    (stage / "mgy.fa.gz").write_bytes(gzip.compress("".join(f">g{i}\n{sq}\n" for i, sq in enumerate(seqs)).encode()))
    fasta = ("--source", "_staging/seq_sources/mgy.fa.gz", "--records-per-chunk", "3")
    _chunk("mgy", *fasta)
    whole = [(stage / f"mgy_chunk000{i}.fa.gz").read_bytes() for i in range(2)]
    (stage / ".chunked_mgy.done").unlink()
    (stage / "mgy_chunk0001.fa.gz").write_bytes(b"from another attempt")
    progress = json.loads((stage / ".chunking_mgy.json").read_text())
    (stage / ".chunking_mgy.json").write_text(json.dumps({**progress, "n_chunks": 1, "n_records": 3}))
    _chunk("mgy", *fasta)
    assert [(stage / f"mgy_chunk000{i}.fa.gz").read_bytes() for i in range(2)] == whole
    assert json.loads((stage / ".chunked_mgy.done").read_text())["n_records"] == 4
    (stage / ".chunked_mgy.done").unlink()
    with pytest.raises(RuntimeError, match="records other chunking"):
        _chunk("mgy", "--source", "_staging/seq_sources/mgy.fa.gz", "--records-per-chunk", "2")
    (stage / ".chunking_mgy.json").unlink()
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        _chunk("mgy", *fasta)
    with pytest.raises(ValueError, match="--membership-db is given exactly"):
        _chunk("mgy_cl", *fasta, "--membership-db", "_staging/seq_sources/cf/db_aln")


def test_worker_extracts_slice_tars_from_the_stream_and_rejects_short_or_unsafe_ones(tmp_path: Path) -> None:
    from scripts.panmodal_arena.xirang.megacorpus_ingest_worker import Hub

    def _tar(members: dict[str, bytes]) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    good = _tar({"db": b"x" * 5000, "db.index": b"0\t0\t5000\n"})
    blobs = {"/file/good.tar": good, "/file/short.tar": good[:3000], "/file/unsafe.tar": _tar({"../db": b"x"})}

    class _H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = blobs[self.path]
            self.send_response(200)
            self.send_header("Content-Length", str(len(good) if self.path == "/file/short.tar" else len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: object) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        hub = Hub(f"http://127.0.0.1:{srv.server_address[1]}", "t")
        hub.extract_tar("good.tar", tmp_path / "ok")
        assert (tmp_path / "ok/db").read_bytes() == b"x" * 5000 and sorted(p.name for p in (tmp_path / "ok").iterdir()) == ["db", "db.index"]
        with pytest.raises(Exception):
            hub.extract_tar("short.tar", tmp_path / "short")
        with pytest.raises(RuntimeError, match="Unsafe member"):
            hub.extract_tar("unsafe.tar", tmp_path / "unsafe")
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------- #
# Sidecar-only heavy staging: steps stream from a real hub and stage back to it
# --------------------------------------------------------------------------- #


@pytest.fixture
def staging_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A real MegaCorpus hub over a temporary root, found through the environment as in a GPU pod."""
    state = MegacorpusHubState(tmp_path / "root", min_free_gib=0.01, forbid_root_overlay=False, auth_token="t")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_hub_handler(state))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("MEGACORPUS_HUB_URL", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setenv("MEGACORPUS_HUB_TOKEN", "t")
    yield state.root
    srv.shutdown()


def _write_flat_db(prefix: Path, entries: dict[int, bytes], dbtype: int | None, *, reverse_data: bool = False) -> None:
    """An MMseqs2 flat DB with a key-sorted index; `reverse_data` stores the data out of key order."""
    data, offs = b"", {}
    for k in sorted(entries, reverse=reverse_data):
        offs[k] = len(data)
        data += entries[k]
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.write_bytes(data)
    Path(f"{prefix}.index").write_text("".join(f"{k}\t{offs[k]}\t{len(entries[k])}\n" for k in sorted(entries)))
    if dbtype is not None:
        Path(f"{prefix}.dbtype").write_bytes(dbtype.to_bytes(4, "little"))


def _esmatlas_fixture(root: Path, *, reverse_ca: bool = False) -> list[str]:
    """Six ESM Atlas entries of which keys 0, 3, 4, 5 pass pLDDT >= 70 and pTM >= 0.70; returns the step argv."""
    prefix = root / "_staging/pod_slices/_esm/hq"
    seqs = {k: "ACDEFGHIKL" * (k + 1) for k in range(6)}
    _write_flat_db(prefix, {k: f"{s}\n\0".encode() for k, s in seqs.items()}, 0)
    _write_flat_db(Path(f"{prefix}_ss"), {k: f"{s.lower()}\n\0".encode() for k, s in seqs.items()}, 0)
    _write_flat_db(Path(f"{prefix}_ca"), {k: bytes([k]) * 12 * len(s) for k, s in seqs.items()}, 101, reverse_data=reverse_ca)
    _write_flat_db(Path(f"{prefix}_h"), {k: f"MGYP{100 + k:012d} x\n\0".encode() for k in seqs}, 12)
    pq.write_table(
        pa.table({"id": [f"MGYP{100 + k:012d}" for k in range(6)], "ptm": [0.9, 0.5, 0.9, 0.9, 0.9, 0.8],
                  "plddt": [0.9, 0.9, 0.6, 0.9, 0.9, 0.75]}),
        root / "_staging/meta.parquet",
    )
    return ["slice-esmatlas-db", "--db-prefix", "_staging/pod_slices/_esm/hq", "--tag-prefix", "esm", "--n-slices", "2",
            "--min-len", "1", "--quality-parquet", "_staging/meta.parquet"]


def test_heavy_staging_runs_only_in_sidecar_workers_and_stages_esmatlas_slices(
    staging_hub: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    import json
    import shutil

    from scripts.panmodal_arena.xirang import megacorpus_ingest_orchestrator as orch
    from scripts.panmodal_arena.xirang import megacorpus_ingest_worker as worker

    root = staging_hub
    step = _esmatlas_fixture(root)
    orch.cmd_enqueue_heavy_staging(orch.build_parser().parse_args(
        ["--megacorpus-root", str(root), "enqueue-heavy-staging", "--task-id", "stage_esm", "--priority", "1",
         "--mem-gib", "4", "--scratch-gib", "1", *step]))
    hub = worker.Hub(os.environ["MEGACORPUS_HUB_URL"], "t")
    # a worker without an explicit kind list (CPU pods) never takes it; a sidecar heavy-staging worker does
    assert hub.post_json("/work_pop/cpu", {"kinds": worker.task_kinds_to_take("")})[1]["task"] is None
    task = hub.post_json("/work_pop/sc", {"kinds": worker.task_kinds_to_take("sidecar_heavy_staging")})[1]["task"]
    assert task["kind"] == "sidecar_heavy_staging" and task["argv"] == step

    monkeypatch.setattr(worker.resource, "getrlimit", lambda _: (8 << 30, 8 << 30))
    lease = worker.LeasedTask(hub, "sc", task, 900.0)
    small = argparse.Namespace(scratch=tmp_path / "scratch", max_scratch_gib=0.5)
    with pytest.raises(RuntimeError, match="task needs 4 GiB memory and 1 GiB scratch"):
        worker.run_task(small, hub, lease, task, tmp_path / "w.log")
    fits = argparse.Namespace(scratch=tmp_path / "scratch", max_scratch_gib=2.0)
    try:
        worker.run_task(fits, hub, lease, task, tmp_path / "w.log")
    except RuntimeError:
        print((tmp_path / "w.log").read_text())
        raise
    assert lease.ack(True) == 200

    out = root / "_staging/pod_slices"
    for s_i, keys in ((0, (0, 3)), (1, (4, 5))):
        sdir = out / f"esm_s{s_i:03d}"
        assert (sdir / f"esm_s{s_i:03d}").read_bytes() == b"".join(f"{'ACDEFGHIKL' * (k + 1)}\n\0".encode() for k in keys)
        assert (sdir / f"esm_s{s_i:03d}_ca").read_bytes() == b"".join(bytes([k]) * 120 * (k + 1) for k in keys)
        assert [ln.split("\t")[0] for ln in (sdir / f"esm_s{s_i:03d}_h.index").read_text().splitlines()] == [str(k) for k in keys]
        assert (sdir / f"esm_s{s_i:03d}_ca.dbtype").read_bytes() == (101).to_bytes(4, "little")
        assert [ln.split("\t")[0] for ln in (sdir / "entry_quality.tsv").read_text().splitlines()] == [
            f"MGYP{100 + k:012d}" for k in keys]
    assert json.loads((out / "esm_2slices.done").read_text())["n_entries"] == 4
    # a rerun after an interruption reuses the staged selection (the metadata parquet is no longer read) and restages
    # only slices without their completion marker
    (out / "esm_2slices.done").unlink()
    shutil.rmtree(out / "esm_s001")
    kept = (out / "esm_s000/esm_s000").stat().st_mtime_ns
    (root / step[step.index("--quality-parquet") + 1]).unlink()
    worker.run_task(fits, hub, lease, task, tmp_path / "w.log")
    assert (out / "esm_s000/esm_s000").stat().st_mtime_ns == kept
    assert (out / "esm_s001/esm_s001_ca").read_bytes() == b"".join(bytes([k]) * 120 * (k + 1) for k in (4, 5))
    assert json.loads((out / "esm_2slices.done").read_text())["n_entries"] == 4
    # downstream structure tasks are enqueued from the staged slices exactly as before
    orch.cmd_enqueue_foldseek_slices(orch.build_parser().parse_args(
        ["--megacorpus-root", str(root), "enqueue-foldseek-slices", "--tag-prefix", "esm", "--source-tag", "fs_esm",
         "--quality", "per_entry_quality_tsv", "--priority", "6", "--parts", "2", "--rank-priority"]))
    s3d = json.loads((root / "_work_queue/pending/s3d_esm_s001_p1of2.json").read_text())
    assert len(s3d["slice_files"]) == 12 and s3d["quality_rel"] == "_staging/pod_slices/esm_s001/entry_quality.tsv"
    assert s3d["priority"] == 6 + 3  # slice-major rank 3 of s000_p0, s000_p1, s001_p0, s001_p1


def test_operator_retire_list_names_exact_workers(staging_hub: Path) -> None:
    from scripts.panmodal_arena.xirang import megacorpus_ingest_worker as worker

    hub = worker.Hub(os.environ["MEGACORPUS_HUB_URL"], "t")
    assert not worker.retired(hub, "sc-a-1")  # no list: nobody retires
    lst = staging_hub / worker.RETIRED_WORKERS_REL
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text("sc-a-1\nsc-b-2\n", encoding="utf-8")
    assert worker.retired(hub, "sc-a-1") and not worker.retired(hub, "sc-a-10")


def test_heavy_staging_fails_fast_on_unstreamable_data_small_budgets_and_dev_box_steps(
    staging_hub: Path, tmp_path: Path
) -> None:
    from scripts.panmodal_arena.xirang import megacorpus_ingest_orchestrator as orch

    root = staging_hub
    step = _esmatlas_fixture(root, reverse_ca=True)

    def _run(mem_gib: str, scratch_gib: str) -> None:
        d = tmp_path / f"scratch_{mem_gib}_{scratch_gib}"
        d.mkdir()
        args = orch.build_parser().parse_args([*step, "--scratch-dir", str(d), "--mem-gib", mem_gib, "--scratch-gib", scratch_gib])
        args.func(args)

    with pytest.raises(RuntimeError, match="needs .* GiB, more than the declared 1e-06 GiB"):
        _run("1e-06", "1")
    with pytest.raises(RuntimeError, match="_ca data are not stored in key order"):
        _run("4", "1")
    assert not list((root / "_staging/pod_slices").glob("esm_s*"))
    _esmatlas_fixture(root)
    with pytest.raises(RuntimeError, match="meta.parquet needs .* more than the declared 1e-06 GiB"):
        _run("4", "1e-06")
    with pytest.raises(ValueError, match="'quarantine' is not a heavy staging step"):
        orch.cmd_enqueue_heavy_staging(orch.build_parser().parse_args(
            ["--megacorpus-root", str(root), "enqueue-heavy-staging", "--task-id", "x", "--priority", "1",
             "--mem-gib", "1", "--scratch-gib", "1", "quarantine", "--reason", "r"]))


def test_afdb50_confidence_table_joins_cluster_confidence_by_sequence_hash(
    staging_hub: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from scripts.panmodal_arena.xirang import megacorpus_ingest_orchestrator as orch
    from src.infosd.panmodal_arena.megacorpus import seq_sha256_bytes32

    root = staging_hub
    seq = {c: c * 60 for c in "ABCDEF"}
    entries = [  # accession, sequence as stored (one lower-cased, as the shard writer upper-cases it)
        ("P00001", seq["A"]), ("P00002", seq["B"]), ("F00004", seq["D"]), ("P00005", seq["C"]),
        ("P00006", seq["B"].lower()), ("P00007", seq["C"]), ("P00008", seq["E"]), ("P00010", seq["F"]),
    ]
    stage = root / "_staging/pod_slices"
    for i, part in enumerate((entries[:4], entries[4:])):
        name = f"afdb50_s{i:03d}"
        d = stage / name if i == 0 else tmp_path / name
        _write_flat_db(d / name, {k: f"{s}\n\0".encode() for k, (_, s) in enumerate(part)}, 0)
        _write_flat_db(d / f"{name}_h", {k: f"AF-{a}-F1-model_v4 x\n\0".encode() for k, (a, _) in enumerate(part)}, 12)
        _write_flat_db(d / f"{name}_ca", {k: b"\1" * 64 for k in range(len(part))}, 101)
        if i == 1:  # the second slice is a tar, as the AFDB50 slices may be
            with tarfile.open(stage / "afdb50_slice_001.tar", "w") as tf:
                for f in sorted(d.iterdir()):
                    tf.add(f, arcname=f.name)
    # file 2: two non-singleton clusters; file 5 flags as in AFDB-cluster v6: 1 the representative and the structural
    # members (nMem counts both), 2 a sequence member (not an AFDB50 entry), 3 an entry nMem does not count (it must
    # not get the cluster average)
    reps = "P00001\t0\t2\t60\t60\t90.0\t80.0\t9606\nP00005\t0\t3\t60\t60\t65.0\t72.0\t9606\n"
    members = [("P00001", "P00001", 1), ("P00001", "P00002", 1), ("P00001", "A0A131MBU3-12", 2), ("P00001", "F00004", 3),
               ("P00005", "P00005", 1), ("P00005", "P00006", 1), ("P00005", "P00007", 1), ("P00008", "P00008", 1)]

    def _write_inputs(rows: list[tuple[str, str, int]], reps: str = reps) -> None:
        (root / "_staging/reps.tsv.gz").write_bytes(gzip.compress(reps.encode()))
        (root / "_staging/members.tsv.gz").write_bytes(gzip.compress("".join(f"{r}\t{e}\t{f}\t9606\n" for r, e, f in rows).encode()))

    def _build(out: str) -> None:
        import tempfile

        d = tempfile.mkdtemp(dir=tmp_path)
        args = orch.build_parser().parse_args(
            ["build-afdb50-confidence-table", "--scratch-dir", d, "--mem-gib", "4", "--scratch-gib", "1",
             "--reps-tsv", "_staging/reps.tsv.gz", "--members-tsv", "_staging/members.tsv.gz",
             "--foldseek-tag-prefix", "afdb50", "--foldseek-slices",
             "_staging/pod_slices/afdb50_s000,_staging/pod_slices/afdb50_slice_001.tar", "--output-rel", out])
        args.func(args)

    _write_inputs(members)
    _build("_staging/conf")
    table = np.fromfile(root / "_staging/conf/afdb50_confidence.bin", dtype=orch.CONFIDENCE_TABLE_DTYPE)
    got = {bytes(r["seq_sha256"]): (int(r["kind"]), float(r["plddt"])) for r in table}
    assert got == {  # B: two cluster averages, the minimum; C: exact beats the cluster average
        seq_sha256_bytes32(seq["A"]): (1, 90.0), seq_sha256_bytes32(seq["B"]): (2, 72.0),
        seq_sha256_bytes32(seq["C"]): (1, 65.0)}
    assert [bytes(r["seq_sha256"]) for r in table] == sorted(got)
    man_p = root / "_staging/conf/afdb50_confidence_manifest.json"
    man = json.loads(man_p.read_text())
    assert man["table"]["sha256"] == hashlib.sha256((root / "_staging/conf/afdb50_confidence.bin").read_bytes()).hexdigest()
    assert (root / "_staging/conf/afdb50_confidence_manifest.json.sha256").read_text().split()[0] == hashlib.sha256(
        man_p.read_bytes()).hexdigest()
    assert (man["n_rows"], man["rows_per_kind"], man["coverage"]) == (
        3, {"exact": 2, "cluster_average": 1, "cluster_average_unreconciled": 0}, 5 / 8)
    assert man["afdb50_entries"] == {"n": 8, "exact": 2, "cluster_average": 3, "cluster_average_unreconciled": 0,
                                     "none": 3, "not_in_members_file": 1, "accession_listed_several_times": 0,
                                     "in_cluster_without_one_representative_row": 0, "without_header": 0}
    assert ({k: man["cluster_flags"][k] for k in ("representative", "member", "nmem_counts_representative")}
            == {"representative": 1, "member": [1], "nmem_counts_representative": True})
    with pytest.raises(RuntimeError, match="already built"):
        _build("_staging/conf")

    # an accession listed twice (two AFDB entries under it, in two clusters that both count it) gets no confidence
    _write_inputs(members + [("P00001", "P00010", 1), ("P00005", "P00010", 1)],
                  "P00001\t0\t3\t60\t60\t90.0\t80.0\t9606\nP00005\t0\t4\t60\t60\t65.0\t72.0\t9606\n")
    _build("_staging/conf_twice")
    man = json.loads((root / "_staging/conf_twice/afdb50_confidence_manifest.json").read_text())
    assert (man["afdb50_entries"]["accession_listed_several_times"], man["afdb50_entries"]["cluster_average"]) == (1, 3)
    assert (man["cluster_flags"]["member"], man["cluster_flags"]["members_file_extra_rows"]) == ([1], 1)

    # members of a cluster whose listed members differ from nMem get the distinct kind cluster_average_unreconciled
    # (its representative stays exact) while one set of flags reproduces nMem for most clusters; otherwise the coding
    # is not identified and the release is refused
    third = members + [("Q00001", "Q00001", 1), ("Q00001", "Q00002", 1), ("Q00001", "Q00003", 1)]
    reps3 = "P00001\t0\t2\t60\t60\t90.0\t80.0\t9606\nP00005\t0\t4\t60\t60\t65.0\t72.0\t9606\n"
    _write_inputs(third, reps3 + "Q00001\t0\t3\t60\t60\t80.0\t70.0\t9606\n")
    _build("_staging/conf_nmem")
    man = json.loads((root / "_staging/conf_nmem/afdb50_confidence_manifest.json").read_text())
    table = np.fromfile(root / "_staging/conf_nmem/afdb50_confidence.bin", dtype=orch.CONFIDENCE_TABLE_DTYPE)
    assert {bytes(r["seq_sha256"]): (int(r["kind"]), float(r["plddt"])) for r in table} == {  # B: reconciled wins
        seq_sha256_bytes32(seq["A"]): (1, 90.0), seq_sha256_bytes32(seq["B"]): (2, 80.0),
        seq_sha256_bytes32(seq["C"]): (1, 65.0)}
    assert (man["coverage"], man["afdb50_entries"]["cluster_average"],
            man["afdb50_entries"]["cluster_average_unreconciled"]) == (5 / 8, 1, 2)
    assert (man["cluster_flags"]["nmem_mismatched_clusters"],
            man["cluster_flags"]["nmem_mismatched_clusters_listing_more"]) == (1, 0)
    _write_inputs(third, reps3 + "Q00001\t0\t4\t60\t60\t80.0\t70.0\t9606\n")
    with pytest.raises(RuntimeError, match="not one set for most"):
        _build("_staging/conf_nmem_refused")

    # a release whose representatives' own rows carry two flags is refused rather than guessed
    _write_inputs([(r, e, 2 if e == "P00005" else f) for r, e, f in members])
    with pytest.raises(RuntimeError, match=r"own rows carry cluFlag \[1, 2\]"):
        _build("_staging/conf_other")

    # a representative file 5 does not list under its own cluster leaves that cluster without confidence (its
    # representative and members alike), counted; beyond the allowed share of representatives the release is refused
    # (a third, clean cluster of non-AFDB50 entries keeps the flag coding identifiable without P00005's cluster)
    no_own_row = [m for m in members if m[:2] != ("P00005", "P00005")] + [
        ("Q00001", "Q00001", 1), ("Q00001", "Q00002", 1), ("Q00001", "Q00003", 1)]
    _write_inputs(no_own_row, reps + "Q00001\t0\t3\t60\t60\t80.0\t70.0\t9606\n")
    with pytest.raises(RuntimeError, match="1 of 3 representatives .* lack exactly one own row"):
        _build("_staging/conf_refused")
    monkeypatch.setattr(orch, "MAX_ANOMALOUS_REPRESENTATIVE_FRACTION", 0.5)
    _build("_staging/conf_anomalous")
    man = json.loads((root / "_staging/conf_anomalous/afdb50_confidence_manifest.json").read_text())
    table = np.fromfile(root / "_staging/conf_anomalous/afdb50_confidence.bin", dtype=orch.CONFIDENCE_TABLE_DTYPE)
    assert {bytes(r["seq_sha256"]): int(r["kind"]) for r in table} == {
        seq_sha256_bytes32(seq["A"]): 1, seq_sha256_bytes32(seq["B"]): 2}  # B through P00002, not P00006
    assert (man["afdb50_entries"]["in_cluster_without_one_representative_row"],
            man["cluster_flags"]["representatives_without_one_own_row"]) == (3, 1)

    # the check-only step runs the same join on staged accessions and reports what the build reported
    acc = np.array([a.encode() for a, _ in entries], dtype="S16")
    acc.tofile(root / "_staging/afdb50_accessions.s16")
    d = tmp_path / "check_scratch"
    d.mkdir()
    args = orch.build_parser().parse_args(
        ["check-afdb50-confidence-join", "--scratch-dir", str(d), "--mem-gib", "4", "--scratch-gib", "1",
         "--accessions-rel", "_staging/afdb50_accessions.s16", "--reps-tsv", "_staging/reps.tsv.gz",
         "--members-tsv", "_staging/members.tsv.gz", "--output-rel", "_staging/conf_check"])
    args.func(args)
    check = json.loads((root / "_staging/conf_check/afdb50_confidence_join_check.json").read_text())
    assert (check["coverage"], check["cluster_flags"]) == (man["coverage"], man["cluster_flags"])
    assert check["afdb50_entries"] == {k: v for k, v in man["afdb50_entries"].items() if k != "without_header"}


def test_final_shard_list_takes_only_the_final_run_of_done_tasks_and_allowed_legacy_tags(tmp_path: Path) -> None:
    """A done task's shards are listed only when its last run wrote them; a pending task's partial shards, uploads in
    flight and legacy shards with tags not allowed stay out, each counted with its reason."""
    import json
    import time

    from scripts.panmodal_arena.xirang import megacorpus_ingest_orchestrator as orch

    root = tmp_path / "mc"
    for sub in orch.QUEUE_SUBDIRS:
        (root / "_work_queue" / sub).mkdir(parents=True)
    claim = time.time() - 100.0
    (root / "_work_queue/done/s3d_afdb50_s000_p0of64.json").write_text(json.dumps({"claimed_unix": claim}))
    (root / "_work_queue/pending/seq_mgnify_proteins_zero_c0001.json").write_text("{}")

    def shard(kind: str, name: str, tag: str, mtime: float) -> None:
        man = root / kind / name / "shard_manifest.json"
        man.parent.mkdir(parents=True)
        man.write_text(json.dumps({"source_tag": tag}))
        os.utime(man, (mtime, mtime))

    shard("struct3d_shards", "struct3d_s3d_afdb50_s000_p0of64_zero_part00_shard0000", "foldseek_afdb50", claim + 5)
    shard("struct3d_shards", "struct3d_s3d_afdb50_s000_p0of64_zero_part00_shard0001", "foldseek_afdb50", claim - 50)
    shard("seq_shards", "seq_seq_mgnify_proteins_zero_c0001_part00_shard0000", "mgnify_proteins", claim + 5)
    shard("seq_shards", "seq_part00_shard0000", "uniref90_stream", claim)
    shard("seq_shards", "seq_part01_shard0000", "omg_prot50_00001", claim)
    shard("struct3d_shards", ".struct3d_s3d_afdb50_s000_p0of64_zero_part00_shard0002.upload_1", "foldseek_afdb50", claim + 5)
    for kind in orch.SHARD_KINDS:
        (root / kind).mkdir(exist_ok=True)

    out = root / "indices_final/shard_list.txt"
    args = orch.build_parser().parse_args(
        ["--megacorpus-root", str(root), "final-shard-list", "--output", str(out), "--legacy-source-tags", "uniref90*"])
    args.func(args)
    assert out.read_text().split() == [
        "seq_shards/seq_part00_shard0000", "struct3d_shards/struct3d_s3d_afdb50_s000_p0of64_zero_part00_shard0000"]
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["task_coverage"] == {
        "s3d_afdb50": {"tasks_by_state": {"done": 1}, "done_tasks": ["s3d_afdb50_s000_p0of64"]},
        "seq_mgnify_proteins_zero": {"tasks_by_state": {"pending": 1}, "done_tasks": []},
    }
    counts = summary["counts"]
    assert counts == {
        "seq_shards|legacy:omg_prot50_00001|legacy_tag_not_allowed": 1,
        "seq_shards|legacy:uniref90_stream|listed": 1,
        "seq_shards|seq_mgnify_proteins_zero|task_pending": 1,
        "struct3d_shards|s3d_afdb50|listed": 1,
        "struct3d_shards|s3d_afdb50|written_before_final_claim": 1,
    }


def test_worker_ack_to_an_unreachable_hub_returns_instead_of_killing_the_worker() -> None:
    """A hub outage during an ack costs the task (the hub reclaims it later), never the worker process."""
    import socket

    from scripts.panmodal_arena.xirang.megacorpus_ingest_worker import Hub, LeasedTask

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # closed again before use: nothing listens there
    lease = LeasedTask(Hub(f"http://127.0.0.1:{port}", "token"), "w0", {"task_id": "t1", "lease_token": "x"}, 1.0)
    assert lease.ack(False, "subprocess failed") == 0


def test_afdb_entry_quality_is_the_mean_c_alpha_b_factor_of_first_fragments(tmp_path: Path) -> None:
    from scripts.panmodal_arena.xirang.write_afdb_entry_quality_tsv import tar_entry_plddt

    def atom(name: str, b: float) -> str:
        return f"ATOM      1 {name:<4} ALA A   1      0.000   0.000   0.000  1.00{b:6.2f}           C"

    models = {
        "AF-P00001-F1-model_v6.pdb.gz": [atom(" N", 10.0), atom(" CA", 90.0), atom(" CB", 10.0), atom(" CA", 70.0)],
        "AF-P00001-F2-model_v6.pdb.gz": [atom(" CA", 5.0)],  # a later fragment of the same accession: not written
        "AF-P00001-F1-model_v6.cif.gz": [atom(" CA", 5.0)],  # mmCIF twin: not read
    }

    def write_tar(path: Path, members: dict[str, list[str]]) -> str:
        with tarfile.open(path, "w") as tf:
            for name, lines in members.items():
                data = gzip.compress(("\n".join(lines) + "\nEND\n").encode())
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return str(path)

    assert tar_entry_plddt(write_tar(tmp_path / "ok.tar", models)) == {"AF-P00001-F1-model_v6": 80.0}
    with pytest.raises(RuntimeError, match="no C-alpha atom"):
        tar_entry_plddt(write_tar(tmp_path / "no_ca.tar", {"AF-P00002-F1-model_v6.pdb.gz": [atom(" N", 50.0)]}))
    with pytest.raises(RuntimeError, match="holds no first-fragment PDB model"):
        tar_entry_plddt(write_tar(tmp_path / "empty.tar", {"AF-P00003-F2-model_v6.pdb.gz": [atom(" CA", 50.0)]}))
