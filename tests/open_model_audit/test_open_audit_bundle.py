"""Unit and canonical-artifact verification tests for ``s3_1`` Zero-Leakage ``OpenAuditBundle``."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.infosd.open_model_audit.cohort import (
    OpenAuditBundle,
    atomic_write_jsonl,
    compute_length_quantiles,
    parse_mmcif_ncaco_from_lines,
    passes_af3_sequence_hygiene,
    quantile_align_records,
    scan_uniref50_depth_buckets_parallel,
    seq_sha256,
    sha256_file,
    validate_canonical_open_audit_bundle,
    write_sha256_sidecar,
)
from src.infosd.core.io import write_json_with_sha256
from src.infosd.open_model_audit.metrics import DEPTH_BUCKET_ORDER
from src.infosd.supply_demand.panmodal_b_ext import load_msa_panel, load_tag_panel_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_BUNDLE_DIR = REPO_ROOT / "results/open_model_audit/uniref50_bit_absorption/open_audit_bundle"
CANONICAL_PANELS_DIR = REPO_ROOT / "results/open_model_audit/uniref50_bit_absorption/panmodal_b_ext/panels"


def test_uniref50_parallel_scanner_worker_invariance(tmp_path: Path) -> None:
    """1-worker and multi-worker \\n>-aligned byte-range scans must produce identical counts and samples."""
    fasta = tmp_path / "toy_uniref50.fasta"
    aa20 = "ACDEFGHIKLMNPQRSTVWY"
    lines: list[str] = []
    cluster_sizes = [1, 3, 25, 250, 2048]
    for idx in range(60):
        n_mem = cluster_sizes[idx % len(cluster_sizes)]
        seq = "".join(aa20[(idx * 7 + j * 3) % 20] for j in range(60 + (idx % 40)))
        # Wrap across two lines to exercise multi-line FASTA record boundary alignment
        lines.append(f">UniRef50_P{idx:05d} Toy cluster n={n_mem} Tax=Test")
        lines.append(seq[:35])
        lines.append(seq[35:])
    # Add ineligible short and non-AA20 records (counted in pop_all, excluded from pop_elig)
    lines.append(">UniRef50_SHORT n=1 Tax=Test\nACDEFGHIKLMNPQRSTVWY")
    lines.append(">UniRef50_NONAA n=5 Tax=Test\n" + ("ACDEFGHIKLMNPQRSTVWX" * 3))
    fasta.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res_1 = scan_uniref50_depth_buckets_parallel(fasta, n_per_bucket=6, min_len=50, max_len=384, seed=42, n_workers=1)
    res_7 = scan_uniref50_depth_buckets_parallel(fasta, n_per_bucket=6, min_len=50, max_len=384, seed=42, n_workers=7)

    assert res_1["total_fasta_records_scanned"] == 62
    assert res_7["total_fasta_records_scanned"] == 62
    assert res_1["uniref50_census_mode"] == "exact_full_scan"
    assert res_1["population_buckets_all"] == res_7["population_buckets_all"]
    assert res_1["population_buckets_eligible"] == res_7["population_buckets_eligible"]
    assert [r.to_dict() for r in res_1["sampled_records"]] == [r.to_dict() for r in res_7["sampled_records"]]
    assert len(res_7["sampled_records"]) == 30


def test_mmcif_ncaco_parser_and_sequence_hygiene() -> None:
    """AF3 _model.cif parser extracts exact (L, 4, 3) [N, CA, C, O] and pLDDT; hygiene rejects artifacts."""
    cif_text = """data_af3_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N  . MET A 1 1 ? 1.0 2.0 3.0 1.00 85.0 1 A 1
ATOM 2 C CA . MET A 1 1 ? 1.5 2.5 3.5 1.00 88.5 1 A 1
ATOM 3 C C  . MET A 1 1 ? 2.0 3.0 4.0 1.00 86.0 1 A 1
ATOM 4 O O  . MET A 1 1 ? 2.5 3.5 4.5 1.00 84.0 1 A 1
ATOM 5 C CB . MET A 1 1 ? 3.0 4.0 5.0 1.00 82.0 1 A 1
ATOM 6 N N  . ALA A 1 2 ? 4.0 5.0 6.0 1.00 90.0 2 A 1
ATOM 7 C CA . ALA A 1 2 ? 4.5 5.5 6.5 1.00 91.5 2 A 1
ATOM 8 C C  . ALA A 1 2 ? 5.0 6.0 7.0 1.00 89.0 2 A 1
ATOM 9 O O  . ALA A 1 2 ? 5.5 6.5 7.5 1.00 87.0 2 A 1
ATOM 10 N N . GLY B 2 1 ? 9.0 9.0 9.0 1.00 50.0 1 B 1
"""
    seq, coords, plddt = parse_mmcif_ncaco_from_lines(cif_text.splitlines())
    assert seq == "MA"
    assert coords.shape == (2, 4, 3)
    assert np.isfinite(coords).all()
    assert np.allclose(plddt, [88.5, 91.5])

    good_seq = ("ACDEFGHIKLMNPQRSTVWY" * 3)[:56]
    # Perturb slightly to eliminate 5-mer repeats while keeping high entropy
    good_seq = "ACDEFGHIKLMNPQRSTVWY" + "CEFGIKLMNPQRSTVWYADH" + "EFGHIKLMNPQRSTVWYRDC"[:16]
    assert passes_af3_sequence_hygiene(good_seq)
    # Reject 5-mer repeat >= 4
    repeat_seq = ("ACDEF" * 4) + good_seq[20:]
    assert not passes_af3_sequence_hygiene(repeat_seq)
    # Reject low Shannon entropy (< 3.0 bits)
    low_ent_seq = ("AAAAACCCCCDDDDD" * 4)[:60]
    assert not passes_af3_sequence_hygiene(low_ent_seq)
    # Reject non-AA20
    assert not passes_af3_sequence_hygiene(good_seq[:-1] + "X")


def test_quantile_alignment_and_negative_validation_guards(tmp_path: Path) -> None:
    """quantile_align_records aligns target quantiles; bundle validator fails fast on ESMFold or leakage."""
    cands = [
        {"seq_sha256": f"h{i}", "seq_len": 50 + (i * 3) % 300}
        for i in range(200)
    ]
    target_lens = [80, 120, 180, 240, 320] * 10
    aligned = quantile_align_records(cands, target_lens, 50)
    assert len(aligned) == 50
    q_cand = compute_length_quantiles([r["seq_len"] for r in aligned])
    q_targ = compute_length_quantiles(target_lens)
    assert abs(float(q_cand["p50"]) - float(q_targ["p50"])) <= 10.0

    # Negative test: missing decontamination_ledger.json must fail explicitly
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True)
    for fn in (
        "seen_pretrain_buckets.jsonl",
        "seen_cath_matched.jsonl",
        "unseen_homolog.jsonl",
        "unseen_fold.jsonl",
        "paired_3d_panel.jsonl",
    ):
        atomic_write_jsonl(splits_dir / fn, [], write_sidecar=True)
    np.savez_compressed(splits_dir / "panel_3d_coords.npz")
    write_sha256_sidecar(splits_dir / "panel_3d_coords.npz")
    write_json_with_sha256(
        tmp_path / "bundle_manifest.json",
        {
            "population_buckets_all": {b: {"n_clusters": 1, "total_residues": 50, "sum_cluster_members": 1} for b in DEPTH_BUCKET_ORDER},
            "population_buckets_eligible": {b: {"n_clusters": 1, "total_residues": 50, "sum_cluster_members": 1} for b in DEPTH_BUCKET_ORDER},
        },
    )
    with pytest.raises(FileNotFoundError, match="decontamination_ledger.json"):
        validate_canonical_open_audit_bundle(tmp_path)


@pytest.mark.skipif(
    not (CANONICAL_BUNDLE_DIR / "bundle_manifest.json").is_file(),
    reason="Canonical s3_1 open_audit_bundle not yet materialized",
)
def test_canonical_s3_1_open_audit_bundle_end_to_end() -> None:
    """Validate all physical, statistical, and zero-leakage invariants on the canonical s3_1 bundle."""
    res = validate_canonical_open_audit_bundle(CANONICAL_BUNDLE_DIR)
    assert res["status"] == "verified"
    assert res["uniref50_total_records_scanned"] == 60_315_044
    assert res["n_unseen_fold_primary"] >= 512
    assert res["n_distinct_cath_h_seen"] >= 1200

    bundle = OpenAuditBundle(CANONICAL_BUNDLE_DIR)
    assert len(bundle.seen_pretrain_buckets) == 5120
    assert len(bundle.seen_cath_matched) == 3072
    assert len(bundle.unseen_homolog) >= 3200
    prim_uf = bundle.primary_unseen_fold()
    assert len(prim_uf) >= 512
    assert sum(r.seq_len for r in prim_uf) >= 75_000
    assert len(bundle.paired_3d_panel) == 1024

    # Verify quantile alignment on unseen_homolog and transparent length-reweighting + |Delta L| diagnostics in manifest
    q_seen = compute_length_quantiles([r.seq_len for r in bundle.seen_cath_matched])
    q_hom = compute_length_quantiles([r.seq_len for r in bundle.unseen_homolog])
    assert abs(float(q_hom["p50"]) - float(q_seen["p50"])) <= 15.0
    rw_diag = bundle.manifest.get("unseen_fold_length_reweighting_vs_seen_cath", {})
    assert "reweighted_mean_len" in rw_diag
    assert abs(float(rw_diag["reweighted_mean_len"]) - float(q_seen["mean"])) <= 10.0
    assert "paired_3d_abs_delta_len_quantiles" in bundle.manifest


@pytest.mark.skipif(
    not ((CANONICAL_PANELS_DIR / "bundle_manifest.json").is_file() and (CANONICAL_BUNDLE_DIR / "bundle_manifest.json").is_file()),
    reason="Canonical s3_1 panmodal_b_ext panels not yet materialized",
)
def test_canonical_s3_1_panmodal_panels_end_to_end() -> None:
    """Validate all 4 zero-leakage panmodal_b_ext panels, SHA-256 sidecars, and disjointness from seen splits."""
    bundle = OpenAuditBundle(CANONICAL_BUNDLE_DIR)
    seen_hashes = {r.seq_sha256 for r in bundle.seen_pretrain_buckets} | {
        r.seq_sha256 for r in bundle.seen_cath_matched
    }

    manifest = json.loads((CANONICAL_PANELS_DIR / "bundle_manifest.json").read_text(encoding="utf-8"))
    ledger = json.loads((CANONICAL_PANELS_DIR / "decontamination_ledger.json").read_text(encoding="utf-8"))
    assert ledger["zero_seen_split_overlap"] is True

    msa_recs = load_msa_panel(CANONICAL_PANELS_DIR / "msa_unseen_homolog_panel.jsonl")
    assert len(msa_recs) == 1024
    assert not ({seq_sha256(r.sequence) for r in msa_recs} & seen_hashes)

    for panel_fn in ("ec_tag_panel.jsonl", "go_function_panel.jsonl", "topt_swissprot_panel.jsonl"):
        p = CANONICAL_PANELS_DIR / panel_fn
        recs = load_tag_panel_jsonl(p)
        assert 512 <= len(recs) <= 1024, f"{panel_fn} count={len(recs)} outside [512, 1024]"
        assert not ({seq_sha256(r.sequence) for r in recs} & seen_hashes)
        sidecar = p.with_name(f"{p.name}.sha256")
        assert sidecar.is_file()
        assert sidecar.read_text(encoding="utf-8").startswith(sha256_file(p))

    assert "msa_unseen_homolog_panel.jsonl" in manifest["files_sha256"]
