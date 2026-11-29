"""Deterministic decontamination & separation tests for multimodal external downstream benchmarks (P0.1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.multimodal import (
    EXTERNAL_DECONTAMINATION_POLICY,
    Multimodal3DBundle,
    MultimodalDomainRecord,
    compute_backbone_geom_features,
    discretize_local_3di_fallback,
    filter_external_benchmark_against_train,
    verify_external_benchmark_decontamination,
)
from src.capability.multimodal.data import _normalize_foldseek_id
from src.capability.supply_demand.spec import AA20


def _make_record(domain_id: str, seq: str, cath_t: str) -> MultimodalDomainRecord:
    L = len(seq)
    cb = np.zeros((L, 3), dtype=np.float32)
    cb[:, 0] = np.arange(L, dtype=np.float32) * 3.8
    cbm = np.ones(L, dtype=np.bool_)
    return MultimodalDomainRecord(
        domain_id=domain_id,
        sequence=seq,
        three_di=discretize_local_3di_fallback(cb, cbm),
        cb_coords=cb,
        cb_mask=cbm,
        geom_feats=compute_backbone_geom_features(cb, cbm),
        cath_h=f"{cath_t}.10",
        cath_t=cath_t,
    )


def _mutate_to_identity(seq: str, keep_every: int, *, insert_gap: bool = False) -> str:
    out: list[str] = []
    for i, ch in enumerate(seq):
        if i % keep_every == 0:
            out.append(ch)
        else:
            out.append(AA20[(AA20.index(ch) + 1 + (i % 5)) % 20])
        if insert_gap and i == len(seq) // 2:
            out.append("G")
    return "".join(out)


def test_external_benchmark_decontamination_catches_all_leakage_modes() -> None:
    rng = np.random.default_rng(12345)
    train_seqs = ["".join(AA20[int(c)] for c in rng.integers(0, 20, size=70)) for _ in range(12)]
    train_records = [
        _make_record(f"tr_{i}", s, f"1.10.{100 + i}") for i, s in enumerate(train_seqs)
    ]

    # Construct adversarial queries covering every leakage channel + 2 clean controls
    clean_seq_1 = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=60))
    clean_seq_2 = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=65))
    ms_items = [
        {"wt_name": "exact_hit", "wildtype": train_seqs[0], "cath_topologies": []},
        {"wt_name": "sub_hit", "wildtype": train_seqs[1][10:55], "cath_topologies": []},
        {"wt_name": "super_hit", "wildtype": "MKKK" + train_seqs[2] + "GGGG", "cath_topologies": []},
        {"wt_name": "homolog_50pct", "wildtype": _mutate_to_identity(train_seqs[3], keep_every=2), "cath_topologies": []},
        {"wt_name": "homolog_35pct_gap", "wildtype": _mutate_to_identity(train_seqs[4], keep_every=3, insert_gap=True), "cath_topologies": []},
        {"wt_name": "cath_cluster_hit", "wildtype": clean_seq_1, "cath_topologies": ["1.10.105"]},
        {"wt_name": "foldseek_cluster_hit", "wildtype": clean_seq_2, "cath_topologies": ["2.60.999"]},
        {"wt_name": "clean_ctrl_1", "wildtype": clean_seq_1, "cath_topologies": ["3.40.888"]},
        {"wt_name": "clean_ctrl_2", "wildtype": clean_seq_2, "cath_topologies": []},
    ]
    fs_hits = {"foldseek_cluster_hit": {"train_id": "tr_6", "evalue": 1e-4, "alntmscore": 0.72}}

    kept, rep = filter_external_benchmark_against_train(
        ms_items,
        id_key="wt_name",
        seq_key="wildtype",
        train_records=train_records,
        identity_threshold=0.30,
        min_align_len=20,
        diamond_bin=None,  # Pure-Python deterministic path
        foldseek_hits=fs_hits,
        cath_topos_key="cath_topologies",
        benchmark_name="megascale",
    )

    kept_ids = [d["wt_name"] for d in kept]
    assert kept_ids == ["clean_ctrl_1", "clean_ctrl_2"]
    assert rep["policy"] == EXTERNAL_DECONTAMINATION_POLICY
    assert rep["benchmark_scope"] == "external_downstream_filtered"
    assert rep["verified_zero_overlap"] is True
    assert rep["n_pre_filter"] == 9
    assert rep["n_post_filter"] == 2
    assert rep["n_excluded"] == 7
    assert set(rep["excluded_ids"]) == {
        "exact_hit",
        "sub_hit",
        "super_hit",
        "homolog_50pct",
        "homolog_35pct_gap",
        "cath_cluster_hit",
        "foldseek_cluster_hit",
    }
    assert rep["excluded_by_reason"]["exact_or_substring"] == 3
    assert rep["excluded_by_reason"]["sequence_homology_ge_30pct"] == 2
    assert rep["excluded_by_reason"]["shared_cath_cluster"] == 1
    assert rep["excluded_by_reason"]["shared_foldseek_cluster"] == 1

    # Independent verifier confirms zero overlap on kept output and flags raw unfiltered input
    ver_clean = verify_external_benchmark_decontamination(
        train_records,
        megascale_payload={"domains": kept},
        identity_threshold=0.30,
        min_align_len=20,
    )
    assert ver_clean["verified_zero_overlap"] is True
    assert ver_clean["megascale"]["n_overlapping"] == 0

    ver_dirty = verify_external_benchmark_decontamination(
        train_records,
        megascale_payload={"domains": ms_items},
        identity_threshold=0.30,
        min_align_len=20,
    )
    assert ver_dirty["verified_zero_overlap"] is False
    assert ver_dirty["megascale"]["n_overlapping"] >= 6


def test_normalize_foldseek_id_preserves_pdb_named_queries() -> None:
    """Regression: Foldseek easy-search already strips the outer .pdb of '1ORC.pdb.pdb' -> '1ORC.pdb'."""
    allowed = {"1ORC.pdb", "6ACV.pdb", "2LYP.pdb_V26S", "2cw1A00"}
    assert _normalize_foldseek_id("1ORC.pdb", allowed) == "1ORC.pdb"
    assert _normalize_foldseek_id("1ORC.pdb.pdb", allowed) == "1ORC.pdb"
    assert _normalize_foldseek_id("2LYP.pdb_V26S.pdb", allowed) == "2LYP.pdb_V26S"
    assert _normalize_foldseek_id("2cw1A00.pdb", allowed) == "2cw1A00"
    assert _normalize_foldseek_id("2cw1A00", allowed) == "2cw1A00"
    # Without allowed_ids, strips at most ONE extension (never double-strips)
    assert _normalize_foldseek_id("1ORC.pdb.pdb") == "1ORC.pdb"


def test_real_multimodal_3d_bundle_zero_external_overlap_and_scope_separation() -> None:
    bundle_dir = REPO_ROOT / "output/multimodal_3d_bundle"
    if not ((bundle_dir / "bundle_manifest.json").is_file() and (bundle_dir / "splits/train.npz").is_file()):
        alt_dir = Path("/Data/lzp/plm-capability-boundaries/output/multimodal_3d_bundle")
        if (alt_dir / "bundle_manifest.json").is_file() and (alt_dir / "splits/train.npz").is_file():
            bundle_dir = alt_dir
        else:
            pytest.skip("Local output/multimodal_3d_bundle splits not staged")

    bundle = Multimodal3DBundle(bundle_dir)
    internal = bundle.internal_foldseek_unseen_fold_metadata()
    external = bundle.external_downstream_filtered_metadata()

    # Strict separation of internal Foldseek unseen_fold (2,570) vs external_downstream_filtered
    assert internal["scope"] == "internal_foldseek_unseen_fold"
    assert internal["n_sequences"] == 2570
    assert internal["fold_disjointness_verified"] is True

    assert external["verified_zero_overlap"] is True
    assert external["megascale"]["used_foldseek_structural_search"] is True
    assert external["megascale"]["n_pre_filter"] == 412
    assert external["megascale"]["n_post_filter"] > 150
    assert external["megascale"]["n_excluded"] == len(external["megascale"]["excluded_ids"])
    assert external["proteingym"]["used_foldseek_structural_search"] is True
    assert external["proteingym"]["n_pre_filter"] == 136
    assert external["proteingym"]["n_post_filter"] > 10
    assert external["proteingym"]["n_excluded"] == len(external["proteingym"]["excluded_ids"])

    # Verify ZERO exact/substring or >=30% sequence-identity overlap vs train.npz
    train_store = bundle.load_splits()["train"]
    ms_payload = bundle.load_megascale()
    pg_payload = bundle.load_proteingym()
    assert ms_payload is not None and pg_payload is not None
    assert ms_payload["benchmark_scope"] == "external_downstream_filtered"
    assert pg_payload["benchmark_scope"] == "external_downstream_filtered"

    # Regression: known Foldseek structural leaks (TM > 0.70 against train) must be excluded
    kept_ms_ids = {d["wt_name"] for d in ms_payload["domains"]}
    assert kept_ms_ids.isdisjoint({"1ORC.pdb", "2M2J.pdb", "6ACV.pdb"})
    kept_pg_ids = {a["dms_id"] for a in pg_payload["assays"]}
    assert kept_pg_ids.isdisjoint(
        {
            "MBD11_ARATH_Tsuboyama_2023_6ACV",
            "OPSD_HUMAN_Wan_2019",
            "PHOT_CHLRE_Chen_2023",
            "RCRO_LAMBD_Tsuboyama_2023_1ORC",
            "VKOR1_HUMAN_Chiasson_2020_abundance",
            "VKOR1_HUMAN_Chiasson_2020_activity",
        }
    )

    diamond_bin = bundle_dir.parents[1] / "external/tools/diamond/diamond"
    if not diamond_bin.is_file():
        diamond_bin = REPO_ROOT / "external/tools/diamond/diamond"
    ver = verify_external_benchmark_decontamination(
        train_store,
        megascale_payload=ms_payload,
        proteingym_payload=pg_payload,
        identity_threshold=0.30,
        min_align_len=20,
        diamond_bin=diamond_bin if diamond_bin.is_file() else None,
    )
    assert ver["verified_zero_overlap"] is True, json.dumps(ver, indent=2)
    assert ver["megascale"]["n_overlapping"] == 0
    assert ver["proteingym"]["n_overlapping"] == 0
