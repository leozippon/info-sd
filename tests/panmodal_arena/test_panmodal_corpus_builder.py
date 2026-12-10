"""CPU unit and synthetic mini-corpus integration tests for the zero-leakage pan-modal corpus builder."""
from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.build_panmodal_zero_leakage_corpus import (  # noqa: E402
    ATOM_ORDER,
    FULL_BALANCED_ARM,
    PAIR_3D_SUBSET_ARM,
    FoldseekShieldTarget,
    PanmodalCorpusConfig,
    ParsedBackbone3D,
    _make_synthetic_helical_pdb_text,
    build_layer1_forbidden_signatures,
    build_ncaco_pdb_from_ca_trace,
    build_panmodal_zero_leakage_corpus,
    classify_accession_annotations,
    decode_packed_store_fast,
    load_memmap_packed_sequence_store,
    parse_afdb_ncaco_pdb_gz,
    parse_ncaco_pdb_lines,
    run_diamond_layer2_shield,
    run_foldseek_layer3_shield_and_3di,
    save_fast_packed_split_npz,
    scan_afdb_source,
    stream_protein2ipr_layer1_index,
)
from src.infosd.multimodal.data import ensure_foldseek_binary  # noqa: E402
from src.infosd.supply_demand.corpus import (  # noqa: E402
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    Stage2Bundle,
    atomic_write_json_with_sha256,
    cath_topology_of,
    seq_sha256,
    sha256_file,
)
from src.infosd.supply_demand.spec import AA20  # noqa: E402
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402


def _make_distinct_beta_zigzag_pdb_text(sequence: str, *, bfactor: float = 90.0) -> str:
    """Create a peptide-bonded planar anti-parallel beta-sheet 4-atom PDB distinct from a 3-helix bundle."""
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


def _mutate_sequence_to_identity(seq: str, target_identity: float, rng: np.random.Generator) -> str:
    """Mutate `seq` deterministically to achieve an exact fraction of identical positions."""
    chars = list(seq)
    L = len(chars)
    n_keep = int(round(float(target_identity) * L))
    mutate_indices = rng.choice(L, size=max(0, L - n_keep), replace=False)
    for idx in mutate_indices:
        orig = chars[int(idx)]
        choices = [ch for ch in AA20 if ch != orig]
        chars[int(idx)] = choices[int(rng.integers(0, len(choices)))]
    return "".join(chars)


# --------------------------------------------------------------------------- #
# Test 1: 4-Atom [N, CA, C, O] + pLDDT Parser on Synthetic `.pdb.gz` & Tarballs
# --------------------------------------------------------------------------- #


def test_ncaco_4atom_and_plddt_parser_on_synthetic_pdb_gz(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(101))
    aa_arr = np.array(list(AA20))
    seq_hi = "".join(aa_arr[rng.integers(0, 20, size=60)].tolist())
    seq_lo = "".join(aa_arr[rng.integers(0, 20, size=60)].tolist())

    hi_pdb_text = _make_synthetic_helical_pdb_text(seq_hi, bfactor=84.25)
    hi_gz = tmp_path / "AF-P12345-F1-model_v6.pdb.gz"
    with gzip.open(hi_gz, "wt", encoding="utf-8") as fh:
        fh.write(hi_pdb_text)

    parsed_hi = parse_afdb_ncaco_pdb_gz(hi_gz, min_plddt=75.0, min_len=50, max_len=512)
    assert parsed_hi is not None
    assert parsed_hi.record_id == "AFDB6_P12345"
    assert parsed_hi.sequence == seq_hi
    assert parsed_hi.coords_ncaco.shape == (60, 4, 3)
    assert parsed_hi.coords_ncaco.dtype == np.float16
    assert parsed_hi.coord_mask.shape == (60,)
    assert bool(parsed_hi.coord_mask.all())
    assert pytest.approx(parsed_hi.mean_plddt, abs=1e-2) == 84.25
    assert ATOM_ORDER == ("N", "CA", "C", "O")

    # Verify exact [N, CA, C, O] atom order & covalent bond geometry (N-CA ~1.46A, CA-C ~1.52A, C-O ~1.23A)
    c_all = parsed_hi.coords_ncaco.astype(np.float32)
    assert np.allclose(c_all[0, 1], np.array([2.3, 0.0, 0.0], dtype=np.float32), atol=1e-2)
    assert np.allclose(np.linalg.norm(c_all[:, 1] - c_all[:, 0], axis=-1), 1.458, atol=0.03)
    assert np.allclose(np.linalg.norm(c_all[:, 2] - c_all[:, 1], axis=-1), 1.518, atol=0.03)
    assert np.allclose(np.linalg.norm(c_all[:, 3] - c_all[:, 2], axis=-1), 1.230, atol=0.03)

    # Low-pLDDT (< 75.0) AFDB structure must be strictly filtered out
    lo_gz = tmp_path / "AF-Q99999-F1-model_v6.pdb.gz"
    with gzip.open(lo_gz, "wt", encoding="utf-8") as fh:
        fh.write(_make_synthetic_helical_pdb_text(seq_lo, bfactor=74.40))
    assert parse_afdb_ncaco_pdb_gz(lo_gz, min_plddt=75.0, min_len=50, max_len=512) is None

    # Verify missing carbonyl O reconstruction when N, CA, C are finite
    lines_no_o = [ln for ln in hi_pdb_text.splitlines() if not (ln.startswith("ATOM  ") and ln[12:16].strip() == "O")]
    seq_rec, coords_rec, mask_rec, _ = parse_ncaco_pdb_lines(lines_no_o)
    assert seq_rec == seq_hi
    assert bool(mask_rec.all())
    assert bool(np.isfinite(coords_rec[:, 3, :]).all())
    co_bonds = np.linalg.norm(coords_rec[:, 3, :] - coords_rec[:, 2, :], axis=-1)
    assert np.allclose(co_bonds, 1.23, atol=0.05)

    # Verify `--extra-afdb-tar-or-dir` tarball streaming containing nested `.pdb.gz` members
    extra_tar = tmp_path / "extra_swissprot_afdb.tar.gz"
    with tarfile.open(extra_tar, "w:gz") as tf:
        for name, p_src in (("AF-P12345-F1-model_v6.pdb.gz", hi_gz), ("AF-Q99999-F1-model_v6.pdb.gz", lo_gz)):
            raw = p_src.read_bytes()
            ti = tarfile.TarInfo(name=name)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
    kept_tar, st_tar = scan_afdb_source(extra_tar, source_kind="afdb_extra", min_plddt=75.0)
    assert st_tar["n_files_scanned"] == 2
    assert len(kept_tar) == 1
    assert kept_tar[0].sequence == seq_hi


# --------------------------------------------------------------------------- #
# Test 2: 3-Layer Shield Eviction Logic (Layer-1 Bridge, Layer-2 DIAMOND, Layer-3 Foldseek)
# --------------------------------------------------------------------------- #


def test_three_layer_shield_eviction_logic(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(202))
    aa_arr = np.array(list(AA20))

    # --- Layer 1: CATH-T, CATH-H, transitive InterPro/Pfam, & Multi-Domain Bridge eviction ---
    sig_to_iprs = {"G3DSA:3.30.70.100": {"IPR090001"}, "PF09001": {"IPR090001"}}
    ipr_to_sigs = {"IPR090001": {"G3DSA:3.30.70.100", "PF09001"}}
    forb_sigs = build_layer1_forbidden_signatures(
        held_out_cath_t={"3.30.70"},
        held_out_cath_h={"3.30.70.100"},
        sig_to_iprs=sig_to_iprs,
        ipr_to_sigs=ipr_to_sigs,
    )
    assert "PF09001" in forb_sigs
    assert "IPR090001" in forb_sigs
    assert "G3DSA_T:3.30.70" in forb_sigs

    # Same CATH-T topology (`3.30.70.999` shares `3.30.70`) -> evicted
    assert classify_accession_annotations([("IPR000100", "G3DSA:3.30.70.999")], forb_sigs) == "FORBIDDEN"
    # Linked Pfam -> evicted
    assert classify_accession_annotations([("IPR090001", "PF09001")], forb_sigs) == "FORBIDDEN"
    # Multi-domain bridge (clean domain `1.10.10.10` + held-out topology `3.30.70.200`) -> evicted
    assert (
        classify_accession_annotations(
            [("IPR000001", "G3DSA:1.10.10.10"), ("IPR000002", "G3DSA:3.30.70.200")],
            forb_sigs,
        )
        == "FORBIDDEN"
    )
    # Multi-domain CATH bridge between two non-held-out folds (`1.10.10.10` + `2.40.50.10`) -> evicted
    assert (
        classify_accession_annotations(
            [("IPR000001", "G3DSA:1.10.10.10"), ("IPR000003", "G3DSA:2.40.50.10")],
            forb_sigs,
        )
        == "FORBIDDEN_BRIDGE"
    )
    # Clean single-domain CATH superfamily -> retained
    assert classify_accession_annotations([("IPR000001", "G3DSA:1.10.10.10")], forb_sigs) == "CATH:1.10.10.10"

    # Also verify streaming mawk indexer on synthetic `protein2ipr.dat.gz` matches pure-Python classifier
    p2i_gz = tmp_path / "protein2ipr.dat.gz"
    with gzip.open(p2i_gz, "wt", encoding="utf-8") as fh:
        fh.write("ACC_CLEAN\tIPR000001\tClean\tG3DSA:1.10.10.10\t1\t80\n")
        fh.write("ACC_CATHT\tIPR000100\tSameT\tG3DSA:3.30.70.999\t1\t80\n")
        fh.write("ACC_BRIDGE\tIPR000001\tDom1\tG3DSA:1.10.10.10\t1\t80\n")
        fh.write("ACC_BRIDGE\tIPR000003\tDom2\tG3DSA:2.40.50.10\t85\t160\n")
    forb_p, clean_p, ipr_st = stream_protein2ipr_layer1_index(p2i_gz, forb_sigs, tmp_path / "l1_work")
    forb_set = set(forb_p.read_text(encoding="utf-8").splitlines())
    clean_lines = clean_p.read_text(encoding="utf-8").splitlines()
    assert {"ACC_CATHT", "ACC_BRIDGE"}.issubset(forb_set)
    assert "ACC_CLEAN" not in forb_set
    assert clean_lines == ["ACC_CLEAN\tCATH:1.10.10.10"]
    assert ipr_st["n_forbidden"] == 1 and ipr_st["n_bridge"] == 1

    # --- Layer 2: DIAMOND v2.1.24 `--ultra-sensitive --masking 0` `<30%` and `<50%` eviction ---
    diamond_bin = REPO_ROOT / "external/tools/diamond/diamond"
    unseen_target = "".join(aa_arr[rng.integers(0, 20, size=90)].tolist())
    seen_wt_target = "".join(aa_arr[rng.integers(0, 20, size=90)].tolist())
    clean_unrelated = "".join(aa_arr[rng.integers(0, 20, size=90)].tolist())

    cand_exact = unseen_target
    cand_hit_38pct = _mutate_sequence_to_identity(unseen_target, 0.42, rng)   # >= 30% vs strict_30 -> evict!
    cand_hit_62pct = _mutate_sequence_to_identity(seen_wt_target, 0.65, rng)  # >= 50% vs homolog_50 -> evict!
    cand_safe_38pct_seen = _mutate_sequence_to_identity(seen_wt_target, 0.36, rng)  # < 50% vs seen WT -> keep!

    l2_out = run_diamond_layer2_shield(
        diamond_bin,
        candidate_pairs=[
            ("cand_exact", cand_exact),
            ("cand_38_unseen", cand_hit_38pct),
            ("cand_62_seen", cand_hit_62pct),
            ("cand_36_seen_ok", cand_safe_38pct_seen),
            ("cand_clean", clean_unrelated),
        ],
        strict_30_pairs=[("unseen_t1", unseen_target)],
        homolog_50_pairs=[("seen_wt1", seen_wt_target)],
        work_dir=tmp_path / "l2_work",
        threads=4,
    )
    assert "cand_exact" in l2_out["evicted_exact_sha"]
    assert "cand_38_unseen" in l2_out["evicted_strict_30"]
    assert "cand_62_seen" in l2_out["evicted_homolog_50"]
    assert "cand_36_seen_ok" not in l2_out["evicted_all"]
    assert "cand_clean" not in l2_out["evicted_all"]
    assert l2_out["max_kept_pident_vs_strict_30"] < 30.0
    assert l2_out["max_kept_pident_vs_homolog_50"] < 50.0

    # --- Layer 3: Foldseek `TM >= 0.50` / `LDDT >= 0.60` structural eviction + `3Di` extraction ---
    foldseek_bin = ensure_foldseek_binary(
        REPO_ROOT / "external/tools/foldseek-linux-avx2.tar.gz",
        tmp_path / "fs_tool",
    )
    seq_target_3d = "".join(aa_arr[rng.integers(0, 20, size=72)].tolist())
    # Cryptic structural analog: completely independent random AA sequence (<10% seq identity)
    # folded onto the EXACT SAME 3D helical geometry -> TM ~ 1.0 >= 0.50 -> must be evicted by Layer 3!
    seq_cryptic_analog = "".join(aa_arr[rng.integers(0, 20, size=72)].tolist())
    seq_clean_beta = "".join(aa_arr[rng.integers(0, 20, size=72)].tolist())
    seq_cached_beta = "".join(aa_arr[rng.integers(0, 20, size=72)].tolist())

    _, coords_helix_t, mask_helix_t, plddt_t = parse_ncaco_pdb_lines(
        _make_synthetic_helical_pdb_text(seq_target_3d, bfactor=92.0).splitlines()
    )
    _, coords_helix_analog, mask_analog, plddt_analog = parse_ncaco_pdb_lines(
        _make_synthetic_helical_pdb_text(seq_cryptic_analog, bfactor=88.0).splitlines()
    )
    _, coords_beta_clean, mask_beta, plddt_beta = parse_ncaco_pdb_lines(
        _make_distinct_beta_zigzag_pdb_text(seq_clean_beta, bfactor=87.0).splitlines()
    )
    _, coords_beta_cached, mask_cached, plddt_cached = parse_ncaco_pdb_lines(
        _make_distinct_beta_zigzag_pdb_text(seq_cached_beta, bfactor=91.0).splitlines()
    )

    cached_sha = seq_sha256(seq_cached_beta)
    preset_z1 = np.full(len(seq_cached_beta), 7, dtype=np.uint8)

    l3_out = run_foldseek_layer3_shield_and_3di(
        foldseek_bin,
        candidates_3d=[
            ParsedBackbone3D(
                record_id="cryptic_helix_analog",
                sequence=seq_cryptic_analog,
                coords_ncaco=coords_helix_analog.astype(np.float16),
                coord_mask=mask_analog,
                plddt=pldddt_arr if (pldddt_arr := plddt_analog) is not None else plddt_analog,
                mean_plddt=88.0,
                source_kind="afdb_v6",
            ),
            ParsedBackbone3D(
                record_id="clean_beta_sheet",
                sequence=seq_clean_beta,
                coords_ncaco=coords_beta_clean.astype(np.float16),
                coord_mask=mask_beta,
                plddt=plddt_beta,
                mean_plddt=87.0,
                source_kind="cath_s40",
            ),
            ParsedBackbone3D(
                record_id="cached_beta_sheet",
                sequence=seq_cached_beta,
                coords_ncaco=coords_beta_cached.astype(np.float16),
                coord_mask=mask_cached,
                plddt=plddt_cached,
                mean_plddt=91.0,
                source_kind="s2_2_bundle",
            ),
        ],
        shield_targets_3d=[
            FoldseekShieldTarget(
                target_id="unseen_helix_wt",
                sequence=seq_target_3d,
                coords=coords_helix_t,
                coord_mask=mask_helix_t,
                is_unseen_fold=True,
            )
        ],
        existing_3di_by_sha={cached_sha: preset_z1},
        work_dir=tmp_path / "l3_work",
        threads=4,
        tm_threshold=0.50,
        lddt_threshold=0.60,
    )
    assert "cryptic_helix_analog" in l3_out["evicted_record_ids"]
    assert seq_sha256(seq_cryptic_analog) not in l3_out["retained_by_sha"]

    clean_sha = seq_sha256(seq_clean_beta)
    assert clean_sha in l3_out["retained_by_sha"]
    assert clean_sha in l3_out["z1_by_sha"]
    assert l3_out["z1_by_sha"][clean_sha].shape == (len(seq_clean_beta),)
    assert l3_out["z1_by_sha"][clean_sha].dtype == np.uint8
    assert bool((l3_out["z1_by_sha"][clean_sha] < 20).all())

    assert cached_sha in l3_out["z1_by_sha"]
    assert np.array_equal(l3_out["z1_by_sha"][cached_sha], preset_z1)
    assert l3_out["n_reused_3di"] == 1
    assert l3_out["n_computed_3di"] == 1


# --------------------------------------------------------------------------- #
# Test 3: Synthetic Mini-Corpus End-to-End Build (`M500 ⊂ M1000 ⊂ M2000 ⊂ full` & Zero-Leakage)
# --------------------------------------------------------------------------- #


def test_nested_m500_m1000_m2000_full_and_zero_leakage_on_synthetic_mini_corpus(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(20261207))
    aa_arr = np.array(list(AA20))

    def _rseq(L: int = 56) -> str:
        return "".join(aa_arr[rng.integers(0, 20, size=L)].tolist())

    # 1. Held-out unseen fold (`9.90.90.10`), panmodal_b_ext panel sequence, & seen-fold WT sequence
    unseen_fold_seq = _rseq(64)
    panel_b_ext_seq = _rseq(64)
    seen_wt_seq = _rseq(64)

    # Poison sequences that MUST be evicted across the 3 layers:
    poison_l1_bridge_seq = _rseq(60)  # Layer-1 multi-domain CATH bridge in UniRef90
    poison_l1_catht_seq = _rseq(60)   # Layer-1 held-out CATH-T topology `9.90.90.20`
    poison_l2_panel_hom = _mutate_sequence_to_identity(panel_b_ext_seq, 0.44, rng)  # >=30% vs panel -> evict
    poison_l2_seen_hom = _mutate_sequence_to_identity(seen_wt_seq, 0.64, rng)       # >=50% vs seen WT -> evict
    poison_l3_cryptic_3d = _rseq(64)  # <15% seq identity, but same helical 3D fold as wt_backbones_3d unseen WT!
    poison_low_plddt_afdb = _rseq(60)  # mean pLDDT = 68.0 < 75.0 -> rejected from 3D structures!

    s34_dir = tmp_path / "s3_4_base"
    (s34_dir / "splits").mkdir(parents=True, exist_ok=True)
    save_fast_packed_split_npz(
        s34_dir / "splits/eval_unseen_fold.npz",
        [
            AnnotatedSequence(
                seq_id="UniRef50_UNSEEN1",
                sequence=unseen_fold_seq,
                cath_h="9.90.90.10",
                cath_t="9.90.90",
            )
        ],
    )
    atomic_write_json_with_sha256(
        s34_dir / "bundle_manifest.json",
        {"schema": BUNDLE_SCHEMA, "unseen_fold_topologies": ["9.90.90"], "benchmarks": {}},
    )

    # Create 2,020 clean superfamilies (each with 2 base sequences in s3_4; first 16 families get 5 total
    # sequences via UniRef90 so K=4 self-excluded homolog packing is exercised end-to-end!)
    base_records: list[AnnotatedSequence] = [
        AnnotatedSequence(seq_id="UniRef50_POISONCATHT", sequence=poison_l1_catht_seq, cath_h="9.90.90.20", cath_t="9.90.90"),
        AnnotatedSequence(seq_id="UniRef50_POISONL2P", sequence=poison_l2_panel_hom, cath_h="1.10.10.10", cath_t="1.10.10"),
        AnnotatedSequence(seq_id="UniRef50_POISONL2W", sequence=poison_l2_seen_hom, cath_h="1.10.10.11", cath_t="1.10.10"),
    ]
    fam_codes: list[str] = []
    for f_idx in range(2020):
        c2 = 10 + (f_idx // 200)
        c3 = 10 + ((f_idx // 20) % 10)
        c4 = 10 + (f_idx % 20)
        ch = f"1.{c2}.{c3}.{c4}"
        ct = cath_topology_of(ch)
        fam_codes.append(ch)
        base_records.append(
            AnnotatedSequence(seq_id=f"UniRef50_A{f_idx:05d}", sequence=_rseq(54), cath_h=ch, cath_t=ct)
        )
        base_records.append(
            AnnotatedSequence(seq_id=f"UniRef50_B{f_idx:05d}", sequence=_rseq(54), cath_h=ch, cath_t=ct)
        )
    save_fast_packed_split_npz(s34_dir / "splits/train_s3_4_expanded_balanced_full.npz", base_records)

    # Synthetic InterPro + UniRef90 (adds 4 extra <90% homologs to first 16 families -> 6 members/fam,
    # plus 1 multi-domain bridge accession `BRG001` that must be evicted!)
    ipr_dir = tmp_path / "interpro"
    ipr_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(ipr_dir / "interpro.xml.gz", "wt", encoding="utf-8") as fh:
        fh.write(
            '<interprodb><interpro id="IPR999999"><member_list>'
            '<db_xref dbkey="G3DSA:9.90.90.10"/><db_xref dbkey="PF99999"/>'
            "</member_list></interpro></interprodb>\n"
        )
    p2i_rows = [
        "BRG001\tIPR000001\tDomA\tG3DSA:1.10.10.10\t1\t50\n",
        "BRG001\tIPR000002\tDomB\tG3DSA:2.40.50.10\t55\t110\n",
    ]
    u90_rows = [f">UniRef90_BRG001\n{poison_l1_bridge_seq}\n"]
    deep_fam_shas: dict[str, set[str]] = {}
    for f_idx in range(16):
        ch = fam_codes[f_idx]
        deep_fam_shas[ch] = set()
        for h_k in range(4):
            acc = f"H{f_idx:03d}{h_k}"
            sq_h = _rseq(54)
            deep_fam_shas[ch].add(seq_sha256(sq_h))
            p2i_rows.append(f"{acc}\tIPR000001\tHom\tG3DSA:{ch}\t1\t54\n")
            u90_rows.append(f">UniRef90_{acc}\n{sq_h}\n")
    # Also add 10 clean unannotated UniRef90 dark clusters
    for d_idx in range(10):
        u90_rows.append(f">UniRef90_UPI000{d_idx:04d}\n{_rseq(54)}\n")

    with gzip.open(ipr_dir / "protein2ipr.dat.gz", "wt", encoding="utf-8") as fh:
        fh.writelines(p2i_rows)
    u90_gz = tmp_path / "uniref90.fasta.gz"
    with gzip.open(u90_gz, "wt", encoding="utf-8") as fh:
        fh.writelines(u90_rows)

    # Synthetic OMG_prot50 parquet shard
    omg_dir = tmp_path / "omg_prot50"
    omg_dir.mkdir(parents=True, exist_ok=True)
    omg_tbl = pa.table(
        {
            "id": [f"OMG_SAMPLE_{i}|ctg_{i}" for i in range(6)],
            "sequence": [_rseq(58) for _ in range(6)],
        }
    )
    pq.write_table(omg_tbl, omg_dir / "train-00000-of-00032.parquet")

    # Synthetic `panmodal_b_ext/panels` & `proteingym_raw` seen-fold WT
    panels_dir = tmp_path / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    (panels_dir / "topt_swissprot_panel.jsonl").write_text(
        json.dumps({"record_id": "topt_01", "sequence": panel_b_ext_seq}) + "\n",
        encoding="utf-8",
    )
    pg_csv = tmp_path / "DMS_substitutions.csv"
    pg_csv.write_text(
        f"DMS_id,UniProt_ID,target_seq\nSEEN_ASSAY_1,P00001,{seen_wt_seq}\n",
        encoding="utf-8",
    )

    # Synthetic `wt_backbones_3d` holding a helical unseen-fold WT structure (`unseen_fold_seq`)
    wt_dir = tmp_path / "wt_backbones_3d"
    u_sha = seq_sha256(unseen_fold_seq)
    _, u_helix_coords, _, _ = parse_ncaco_pdb_lines(
        _make_synthetic_helical_pdb_text(unseen_fold_seq, bfactor=93.0).splitlines()
    )
    u_npz = wt_dir / "backbones" / u_sha[:2] / f"{u_sha}.npz"
    u_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        u_npz,
        coords=u_helix_coords,
        res_mask=np.ones(len(unseen_fold_seq), dtype=np.bool_),
        sequence=np.asarray(unseen_fold_seq),
    )
    atomic_write_json_with_sha256(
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

    # Synthetic CATH-S40 `.pdb.tgz` (4 clean beta-sheet domains) + AFDB `.pdb.gz` (4 clean beta-sheet
    # chains with pLDDT=89.0, 1 low-pLDDT=68.0 chain, and 1 cryptic helical analog `poison_l3_cryptic_3d`!)
    cath_tgz = tmp_path / "cath-dataset-nonredundant-S40.pdb.tgz"
    clean_3d_shas: set[str] = set()
    with tarfile.open(cath_tgz, "w:gz") as tf:
        for idx_c in range(4):
            rec_c = base_records[3 + idx_c * 2]  # first 4 clean family members `A00000..A00003`
            clean_3d_shas.add(seq_sha256(rec_c.sequence))
            pdb_bytes = _make_distinct_beta_zigzag_pdb_text(rec_c.sequence, bfactor=24.0).encode("utf-8")
            ti = tarfile.TarInfo(name=f"dompdb/1c{idx_c:02d}A00.pdb")
            ti.size = len(pdb_bytes)
            tf.addfile(ti, io.BytesIO(pdb_bytes))

    afdb_dir = tmp_path / "alphafold"
    afdb_dir.mkdir(parents=True, exist_ok=True)
    for idx_a in range(4, 8):
        rec_a = base_records[3 + idx_a * 2]  # `A00004..A00007`
        acc_a = rec_a.seq_id.removeprefix("UniRef50_")
        clean_3d_shas.add(seq_sha256(rec_a.sequence))
        with gzip.open(afdb_dir / f"AF-{acc_a}-F1-model_v6.pdb.gz", "wt", encoding="utf-8") as fh:
            fh.write(_make_distinct_beta_zigzag_pdb_text(rec_a.sequence, bfactor=89.0))

    # Low-pLDDT AFDB structure (<75.0)
    with gzip.open(afdb_dir / "AF-LOW680-F1-model_v6.pdb.gz", "wt", encoding="utf-8") as fh:
        fh.write(_make_distinct_beta_zigzag_pdb_text(poison_low_plddt_afdb, bfactor=68.0))
    # Cryptic helical structural analog (`TM >= 0.50` to `unseen_fold_seq` helical WT!)
    with gzip.open(afdb_dir / "AF-CRYPT3D-F1-model_v6.pdb.gz", "wt", encoding="utf-8") as fh:
        fh.write(_make_synthetic_helical_pdb_text(poison_l3_cryptic_3d, bfactor=91.0))

    out_bundle = tmp_path / "panmodal_bundle"
    cfg = PanmodalCorpusConfig(
        out_bundle_dir=out_bundle,
        work_dir=tmp_path / "work",
        s3_4_bundle_dir=s34_dir,
        uniref90_fasta_gz=u90_gz,
        omg_dir=omg_dir,
        cath_s40_tgz=cath_tgz,
        afdb_dir=afdb_dir,
        wt_backbones_3d_dir=wt_dir,
        panmodal_panels_dir=panels_dir,
        interpro_dir=ipr_dir,
        proteingym_csv=pg_csv,
        min_len=50,
        max_len=128,
        min_afdb_plddt=75.0,
        max_per_family=16,
        target_tokens=500_000,
        k_homologs=4,
        m_subset_per_family=1,
        m_tiers=(500, 1000, 2000),
        workers=4,
        diamond_threads=4,
        foldseek_threads=4,
        seed=20261207,
    )
    summary = build_panmodal_zero_leakage_corpus(cfg)
    assert Path(summary["out_bundle_dir"]) == out_bundle.resolve()

    # Verify Stage2Bundle compatibility across all 5 arms
    bundle = Stage2Bundle(out_bundle)
    expected_arms = {"M500", "M1000", "M2000", PAIR_3D_SUBSET_ARM, FULL_BALANCED_ARM}
    assert expected_arms.issubset(set(bundle.arm_ids))

    arm_seq_sets: dict[str, set[str]] = {}
    arm_fam_sets: dict[str, set[str]] = {}
    for arm_id in expected_arms:
        splits = bundle.load_arm_splits(arm_id)
        tr_store, tr_meta = bundle.load_split(f"train_{arm_id}")
        assert splits["train"].n_sequences == tr_store.n_sequences
        seqs = decode_packed_store_fast(tr_store)
        arm_seq_sets[arm_id] = {seq_sha256(s) for s in seqs}
        arm_fam_sets[arm_id] = {str(ch) for ch in tr_meta["cath_h"] if str(ch)}

    # 1. Exact nested superfamily & sequence subset assertions: M500 ⊂ M1000 ⊂ M2000 ⊂ panmodal_balanced_full
    assert len(arm_fam_sets["M500"]) == 500
    assert len(arm_fam_sets["M1000"]) == 1000
    assert len(arm_fam_sets["M2000"]) == 2000
    assert arm_fam_sets["M500"] < arm_fam_sets["M1000"] < arm_fam_sets["M2000"] <= arm_fam_sets[FULL_BALANCED_ARM]
    assert arm_seq_sets["M500"] < arm_seq_sets["M1000"] < arm_seq_sets["M2000"] < arm_seq_sets[FULL_BALANCED_ARM]

    # 2. `panmodal_3d_paired_subset` ⊂ `panmodal_balanced_full` and is 100% 3D + 3Di paired
    assert len(arm_seq_sets[PAIR_3D_SUBSET_ARM]) == 8
    assert arm_seq_sets[PAIR_3D_SUBSET_ARM] == clean_3d_shas
    assert arm_seq_sets[PAIR_3D_SUBSET_ARM].issubset(arm_seq_sets[FULL_BALANCED_ARM])

    with np.load(out_bundle / f"splits/coords_ncaco_packed_{PAIR_3D_SUBSET_ARM}.npz", allow_pickle=False) as cz:
        assert bool(cz["has_coords"].all())
        assert cz["coords_ncaco_flat"].ndim == 3 and cz["coords_ncaco_flat"].shape[1:] == (4, 3)
        assert cz["coords_ncaco_flat"].dtype == np.float16
    with np.load(out_bundle / f"splits/z1_3di_packed_{PAIR_3D_SUBSET_ARM}.npz", allow_pickle=False) as zz:
        assert bool(zz["has_3di"].all())
        assert zz["z1_tokens_flat"].dtype == np.uint8
        assert bool((zz["z1_tokens_flat"] < 20).all())

    # 3. Zero-leakage assertions: every holdout & 3-layer poison sequence is 100% absent
    forbidden_all = {
        seq_sha256(unseen_fold_seq),
        seq_sha256(panel_b_ext_seq),
        seq_sha256(seen_wt_seq),
        seq_sha256(poison_l1_bridge_seq),
        seq_sha256(poison_l1_catht_seq),
        seq_sha256(poison_l2_panel_hom),
        seq_sha256(poison_l2_seen_hom),
        seq_sha256(poison_l3_cryptic_3d),
    }
    for arm_id, s_set in arm_seq_sets.items():
        assert s_set.isdisjoint(forbidden_all), f"Leakage detected in {arm_id}!"
    assert seq_sha256(poison_low_plddt_afdb) not in arm_seq_sets[PAIR_3D_SUBSET_ARM]
    assert all(not f.startswith("9.90.90") for f in arm_fam_sets[FULL_BALANCED_ARM])

    # 4. Verify memmap `PackedSequenceStore` matches `.npz` store bit-for-bit
    mm_store = load_memmap_packed_sequence_store(out_bundle / "memmap" / FULL_BALANCED_ARM)
    npz_store, _ = bundle.load_split(f"train_{FULL_BALANCED_ARM}")
    assert mm_store.n_sequences == npz_store.n_sequences
    assert mm_store.total_tokens == npz_store.total_tokens
    assert np.array_equal(np.asarray(mm_store.tokens_flat), npz_store.tokens_flat)
    assert np.array_equal(np.asarray(mm_store.offsets), npz_store.offsets)

    # 5. Verify `homolog_index.npz` K=4 packing & strict leave-one-out self-copy exclusion
    full_seqs = decode_packed_store_fast(npz_store)
    with np.load(out_bundle / "homolog_index.npz", allow_pickle=False) as hz:
        assert int(hz["k_homologs"]) == 4
        h_store_seqs = decode_packed_store_fast(
            type(npz_store)(
                tokens_flat=np.asarray(hz["homolog_tokens_flat"], dtype=np.uint8),
                offsets=np.asarray(hz["homolog_offsets"], dtype=np.int64),
                lengths=np.asarray(hz["homolog_lengths"], dtype=np.int32),
            )
        )
        seq_hom_slots = np.asarray(hz["seq_homolog_slots"], dtype=np.int32)
        seq_hom_cnts = np.asarray(hz["seq_homolog_counts"], dtype=np.uint8)
        assert int((seq_hom_cnts == 4).sum()) >= 16 * 5
        for idx_s, q_seq in enumerate(full_seqs):
            for slot in seq_hom_slots[idx_s]:
                if int(slot) >= 0:
                    assert h_store_seqs[int(slot)] != q_seq
                    assert seq_sha256(h_store_seqs[int(slot)]) not in forbidden_all

    # 6. Verify `decontamination_audit_receipt.json` SHA-256 seals & zero forbidden infra strings
    audit_p = out_bundle / "decontamination_audit_receipt.json"
    audit_sha_p = out_bundle / "decontamination_audit_receipt.json.sha256"
    assert audit_p.is_file() and audit_sha_p.is_file()
    assert audit_sha_p.read_text(encoding="utf-8").split()[0] == sha256_file(audit_p)
    audit_doc = json.loads(audit_p.read_text(encoding="utf-8"))
    assert_no_forbidden_infra_strings(audit_doc, label="decontamination_audit_receipt.json")
    assert all(bool(v) for v in audit_doc["zero_leakage_and_nesting_invariants"].values())
