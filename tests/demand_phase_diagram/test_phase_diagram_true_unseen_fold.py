"""Unit tests for Item 2 (`true_unseen_fold` vs `unseen_pfam`) and Item 4.1 (equal-backbone `H_train`)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.demand_phase_diagram.evaluate_phase_diagram_true_unseen_fold import (
    build_phase_diagram_true_unseen_fold_comparison_summary,
    evaluate_d5m_saved_checkpoints,
    filter_true_unseen_fold_indices,
)
from scripts.demand_phase_diagram.evaluate_equal_backbone_train_entropy import (
    audit_split_backbone_coverage,
    build_equal_weight_backbone_split,
    build_equal_backbone_splits,
    evaluate_equal_backbone_checkpoints,
    extract_knob3_backbone_id,
    summarize_equal_backbone_eval,
)
from scripts.demand_phase_diagram.summarize_demand_phase_and_panmodal import (
    summarize_phase_diagram_63,
)
from scripts.demand_phase_diagram.build_family_diversity_m4096_bundle import (
    build_pfam_diversity_splits,
)
from src.infosd.supply_demand.corpus import (
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    atomic_write_gzip_json,
    save_packed_split_npz,
)
from src.infosd.core.io import write_json_with_sha256
from src.infosd.supply_demand.model import VariableLengthProteinTransformer
from src.infosd.supply_demand.spec import AA20, NaturalRunSpec


def _verify_sha256_sidecar(path: Path) -> None:
    sidecar = path.with_name(f"{path.name}.sha256")
    assert path.is_file() and sidecar.is_file()
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert expected == actual


def test_build_pfam_diversity_splits_unseen_pfam_vs_true_unseen_fold() -> None:
    """Verify legacy unseen_pfam allows shared CATH-T across clans whereas true_unseen_fold blocks all shared CATH-T."""
    rng = np.random.default_rng(11)
    records: list[AnnotatedSequence] = []

    # 8 deep families with CATH topologies 1.10.10..1.10.80 (used for M=4, M=8 training)
    for f_i in range(8):
        pf = f"PF{f_i:05d}"
        topo = f"1.10.{(f_i + 1) * 10}"
        for j in range(30):
            seq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=40))
            records.append(AnnotatedSequence(f"{pf}_{j}", seq, pf, topo))

    # 6 shallow families that SHARE CATH topology 1.10.10 with PF00000 (same fold, distinct Pfam!)
    leaking_pfs: set[str] = set()
    for f_i in range(8, 14):
        pf = f"PF{f_i:05d}"
        leaking_pfs.add(pf)
        for j in range(8):
            seq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=40))
            records.append(AnnotatedSequence(f"{pf}_{j}", seq, pf, "1.10.10"))

    # 6 shallow families with genuinely novel CATH topologies 2.60.10..2.60.60
    novel_pfs: set[str] = set()
    for f_i in range(14, 20):
        pf = f"PF{f_i:05d}"
        novel_pfs.add(pf)
        topo = f"2.60.{(f_i - 13) * 10}"
        for j in range(8):
            seq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=40))
            records.append(AnnotatedSequence(f"{pf}_{j}", seq, pf, topo))

    # 1) Legacy unseen_pfam mode preserves Pfam disjointness without filtering shared CATH-T
    pfam_splits = build_pfam_diversity_splits(
        records,
        arm_family_targets=(4, 8),
        target_unique_tokens=2400,
        min_unseen_families=4,
        n_unseen_eval=16,
        n_homolog_eval=8,
        n_train_sub=8,
        seed=7,
        rel_tol=0.05,
        holdout_mode="unseen_pfam",
    )
    assert pfam_splits["holdout_mode"] == "unseen_pfam"

    # 2) Strict true_unseen_fold mode purges all leaking_pfs sharing 1.10.10 with training
    true_uf_splits = build_pfam_diversity_splits(
        records,
        arm_family_targets=(4, 8),
        target_unique_tokens=2400,
        min_unseen_families=4,
        n_unseen_eval=16,
        n_homolog_eval=8,
        n_train_sub=8,
        seed=7,
        rel_tol=0.05,
        holdout_mode="true_unseen_fold",
    )
    assert true_uf_splits["holdout_mode"] == "true_unseen_fold"
    unseen_set = set(true_uf_splits["unseen_families"])
    assert unseen_set.isdisjoint(leaking_pfs)
    assert unseen_set.issubset(novel_pfs)

    train_topos_m8 = {r.cath_t for r in true_uf_splits["arms"]["M8"]["train"]}
    holdout_topos = {r.cath_t for r in true_uf_splits["eval_unseen_fold"]}
    assert train_topos_m8.isdisjoint(holdout_topos)


def test_filter_true_unseen_fold_and_honest_null_phase_diagram_integration(tmp_path: Path) -> None:
    """Verify 3-channel overlap union, CPU forward eval on synthetic D=5M ckpt, and honest null on D=25M/100M."""
    retained, stats = filter_true_unseen_fold_indices(
        10,
        cath_t_overlap_indices={0, 1, 2},
        diamond_ge30_overlap_indices={2, 3},
        foldseek_tm_ge0p5_overlap_indices={3, 4},
    )
    assert retained == [5, 6, 7, 8, 9]
    assert stats["n_any_overlap_excluded"] == 5
    assert stats["n_true_unseen_fold_retained"] == 5
    assert stats["any_overlap_fraction"] == pytest.approx(0.5)

    # Synthetic end-to-end check of evaluate_d5m_saved_checkpoints + comparison + phase-diagram summary
    rng = np.random.default_rng(99)

    def _mk_seqs(prefix: str, n: int, L: int = 32) -> list[AnnotatedSequence]:
        return [
            AnnotatedSequence(
                f"{prefix}_{i}",
                "".join(AA20[int(c)] for c in rng.integers(0, 20, size=L)),
                f"PF{i:05d}",
                f"2.40.{(i + 1) * 10}",
            )
            for i in range(n)
        ]

    d5m_bundle = tmp_path / "d5m_bundle"
    (d5m_bundle / "splits").mkdir(parents=True)
    (d5m_bundle / "benchmarks").mkdir(parents=True)
    sub_m = save_packed_split_npz(d5m_bundle / "splits/eval_train_sub_M64.npz", _mk_seqs("tr", 6))
    hom_m = save_packed_split_npz(d5m_bundle / "splits/eval_unseen_homolog_M64.npz", _mk_seqs("hm", 6))
    unf_recs = _mk_seqs("uf", 8)
    unf_m = save_packed_split_npz(d5m_bundle / "splits/eval_unseen_fold.npz", unf_recs)

    # Minimal contact & megascale benchmarks
    seq_ct = unf_recs[0].sequence
    L = len(seq_ct)
    cb = rng.normal(size=(L, 3)).astype(np.float32) * 3.0
    mask = np.ones((L,), dtype=bool)
    np.savez_compressed(
        d5m_bundle / "benchmarks/unseen_fold_contacts.npz",
        cb_dom1=cb,
        mask_dom1=mask,
    )
    write_json_with_sha256(
        d5m_bundle / "benchmarks/unseen_fold_contacts_meta.json",
        {
            "domains": [
                {
                    "domain_id": "dom1",
                    "cath_superfamily": "2.40.10.10",
                    "cath_topology": "2.40.10",
                    "length": L,
                    "sequence": seq_ct,
                }
            ]
        },
    )
    wt_ms = unf_recs[1].sequence
    variants = [[i, wt_ms[i], AA20[(AA20.index(wt_ms[i]) + 1) % 20], float(i) * 0.1] for i in range(5)]
    atomic_write_gzip_json(
        d5m_bundle / "benchmarks/megascale_ddg.json.gz",
        {
            "domains": [
                {
                    "wt_name": "wt1",
                    "stratum": "unseen_fold_natural",
                    "wildtype": wt_ms,
                    "variants": variants,
                }
            ]
        },
    )
    b_sha = write_json_with_sha256(
        d5m_bundle / "bundle_manifest.json",
        {"schema": BUNDLE_SCHEMA, "splits": {"eval_unseen_fold": unf_m}, "arms": {"M64": {"eval_train_sub": sub_m, "eval_unseen_homolog": hom_m}}},
    )

    holdout_dir = tmp_path / "holdout"
    (holdout_dir / "splits").mkdir(parents=True)
    tuf_m = save_packed_split_npz(
        holdout_dir / "splits/eval_true_unseen_fold_D5M_M64.npz", unf_recs[2:]
    )
    save_packed_split_npz(
        holdout_dir / "splits/eval_true_unseen_fold_common_all21.npz", unf_recs[3:]
    )
    per_arm = {}
    for d_b in ("5M", "25M", "100M"):
        for m in (64, 128, 256, 512, 1024, 2048, 4096):
            per_arm[f"D{d_b}_M{m}"] = {
                "D_bucket": d_b,
                "M_families": m,
                "eval_unseen_fold_audit": {
                    "n_holdout_total": 8,
                    "n_cath_t_overlap": 2,
                    "n_diamond_ge30_overlap": 1,
                    "n_foldseek_tm_ge0p5_overlap": 1,
                    "n_any_overlap_excluded": 2,
                    "n_true_unseen_fold_retained": 6,
                    "any_overlap_fraction": 0.25,
                    "total_tokens": tuf_m["total_tokens"],
                },
            }
    write_json_with_sha256(
        holdout_dir / "true_unseen_fold_audit_manifest.json",
        {
            "schema": "s2_1_true_unseen_fold_audit_manifest",
            "bundle_sha256": b_sha,
            "source_bundle_sha256s": {"5M": b_sha},
            "coverage": {"n_eval_unseen_fold_candidates": 8},
            "common_all21_split": {"n_true_unseen_fold_retained": 5, "any_overlap_fraction": 0.375},
            "per_arm": per_arm,
        },
    )
    write_json_with_sha256(
        holdout_dir / "benchmarks_zero_overlap_index.json",
        {
            "D5M_M64": {
                "retained_eval_unseen_fold_indices": [2, 3, 4, 5, 6, 7],
                "retained_contact_domain_ids": ["dom1"],
                "retained_megascale_indices": [0],
            }
        },
    )

    # Save 1 tiny 0.5m checkpoint as p2_mdiv_m64_ar_0p5m_e2_final.pt
    ckpts_dir = tmp_path / "ckpts"
    ckpts_dir.mkdir()
    spec = NaturalRunSpec(
        run_id="p2_mdiv_m64_ar_0p5m_e2",
        arm_id="M64",
        objective="ar",
        scale_id="0.5m",
        max_epochs=2,
        precision="fp32_strict",
        seed=20261128,
    )
    model = VariableLengthProteinTransformer("0.5m", "ar", max_seq_len=64)
    torch.save(
        {"schema": "stage2_supply_demand_ckpt", "run_spec": spec.to_dict(), "epoch": 2, "model_state_dict": model.state_dict()},
        ckpts_dir / "p2_mdiv_m64_ar_0p5m_e2_final.pt",
    )

    out_eval = tmp_path / "eval_receipts.json"
    ev_doc = evaluate_d5m_saved_checkpoints(
        checkpoints_dir=ckpts_dir,
        d5m_bundle_dir=d5m_bundle,
        holdout_dir=holdout_dir,
        out_eval_json=out_eval,
        device="cpu",
        batch_size=8,
        n_draws=2,
        loo_probes=2,
        git_commit="deadbeef",
    )
    assert ev_doc["n_evaluated"] == 1
    _verify_sha256_sidecar(out_eval)

    # Create matching D=5M receipt (with persisted ckpt) and D=25M receipt (without persisted ckpt)
    d5m_runs = tmp_path / "d5m_runs"
    phase_diagram_runs = tmp_path / "phase_diagram_runs"
    d5m_runs.mkdir()
    phase_diagram_runs.mkdir()
    r0 = ev_doc["runs"][0]
    pfam_h = r0["unseen_pfam_recheck"]["H_unseen_pfam"]
    pfam_h_cal = r0["unseen_pfam_recheck"]["H_unseen_pfam_cal"]
    pfam_dcal = r0["unseen_pfam_recheck"]["Delta_cal"]

    write_json_with_sha256(
        d5m_runs / "p2_mdiv_m64_ar_0p5m_e2.json",
        {
            "run_id": "p2_mdiv_m64_ar_0p5m_e2",
            "arm_id": "M64",
            "objective": "ar",
            "scale_id": "0.5m",
            "status": "complete",
            "epoch_done": 2,
            "corpus_stats": {"n_train_sequences": 100, "n_train_unique_tokens": 5_000_000},
            "milestones": [
                {
                    "epoch": 2,
                    "three_tier_bits": {
                        "native": {
                            "H_0": 4.321928,
                            "H_train": r0["true_unseen_fold_per_arm"]["H_train"],
                            "H_unseen_homolog": r0["true_unseen_fold_per_arm"]["H_unseen_homolog"],
                            "H_unseen_fold": pfam_h,
                            "H_unseen_fold_cal": pfam_h_cal,
                            "Delta_cal": pfam_dcal,
                            "delta_h_univ": 4.321928 - pfam_h,
                            "delta_h_spec": pfam_h - r0["true_unseen_fold_per_arm"]["H_unseen_homolog"],
                            "delta_h_res": r0["true_unseen_fold_per_arm"]["delta_h_res"],
                        }
                    },
                    "contacts": {"long_range_sep_ge_24": {"auroc": 0.52, "p_at_L": 0.05}},
                    "megascale": {"overall_spearman_mean": 0.01, "by_stratum": {"unseen_fold_natural": {"spearman_mean": 0.02}}},
                }
            ],
        },
    )
    write_json_with_sha256(
        phase_diagram_runs / "s2_1_phase_d25m_m64_ar_8m_e60.json",
        {
            "run_id": "s2_1_phase_d25m_m64_ar_8m_e60",
            "arm_id": "M64",
            "objective": "ar",
            "scale_id": "8m",
            "status": "complete",
            "epoch_done": 60,
            "corpus_stats": {"n_train_sequences": 500, "n_train_unique_tokens": 25_000_000},
            "milestones": [
                {
                    "epoch": 60,
                    "three_tier_bits": {
                        "native": {
                            "H_0": 4.321928,
                            "H_train": 1.2,
                            "H_unseen_homolog": 3.8,
                            "H_unseen_fold": 4.5,
                            "H_unseen_fold_cal": 4.1,
                            "Delta_cal": 0.4,
                            "delta_h_univ": -0.178072,
                            "delta_h_spec": 0.7,
                            "delta_h_res": 2.6,
                        }
                    },
                }
            ],
        },
    )

    out_comp = tmp_path / "comparison.json"
    comp = build_phase_diagram_true_unseen_fold_comparison_summary(
        d5m_runs_dir=d5m_runs,
        phase_diagram_runs_dir=phase_diagram_runs,
        holdout_dir=holdout_dir,
        eval_receipts_paths=[out_eval],
        out_comparison_json=out_comp,
        m4096_summary_json=None,
        git_commit="deadbeef",
    )
    _verify_sha256_sidecar(out_comp)
    assert comp["git_commit"] == "deadbeef"
    assert comp["bundle_sha256"] == b_sha
    by_rid = {c["run_id"]: c for c in comp["cells"]}
    assert by_rid["p2_mdiv_m64_ar_0p5m_e2"]["checkpoint_persisted"] is True
    assert by_rid["p2_mdiv_m64_ar_0p5m_e2"]["true_unseen_fold"] is not None
    # Unpersisted D=25M cell MUST be honest null and never proxy-filled!
    assert by_rid["s2_1_phase_d25m_m64_ar_8m_e60"]["checkpoint_persisted"] is False
    assert by_rid["s2_1_phase_d25m_m64_ar_8m_e60"]["true_unseen_fold"] is None
    assert by_rid["s2_1_phase_d25m_m64_ar_8m_e60"]["holdout_overlap_audit"]["n_cath_t_overlap"] == 2

    phase_diagram_summary = summarize_phase_diagram_63(
        d5m_runs,
        phase_diagram_runs,
        true_unseen_fold_comparison_path=out_comp,
        git_commit="deadbeef",
    )
    assert phase_diagram_summary["git_commit"] == "deadbeef"
    assert phase_diagram_summary["bundle_sha256"] == b_sha
    assert phase_diagram_summary["holdout_split_true_nature"] == "unseen_pfam_with_partial_cath_t_overlap"
    s_by_rid = {r["run_id"]: r for r in phase_diagram_summary["runs"]}
    assert s_by_rid["p2_mdiv_m64_ar_0p5m_e2"]["true_unseen_fold"] is not None
    assert s_by_rid["s2_1_phase_d25m_m64_ar_8m_e60"]["true_unseen_fold"] is None


def test_equal_backbone_split_builder_and_eval_summary(tmp_path: Path) -> None:
    """Verify legacy prefix-slice bug detection, equal-weight backbone split construction, and Eq. 4 conservation."""
    assert extract_knob3_backbone_id("T0p1_tr_A0A024RBG1_63") == "A0A024RBG1"
    assert extract_knob3_backbone_id("T0p1_M2000_hm_12asA00_0") == "12asA00"

    rng = np.random.default_rng(17)
    # Simulate 8 backbones x 10 seqs/backbone = 80 train seqs, where legacy [:20] only covers 2 backbones!
    train_recs: list[AnnotatedSequence] = []
    hom_recs: list[AnnotatedSequence] = []
    for b_i in range(8):
        bb_id = f"BB{b_i:03d}"
        seq_len = 24 + b_i * 4
        for s_i in range(10):
            sq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=seq_len))
            train_recs.append(AnnotatedSequence(f"T0p1_tr_{bb_id}_{s_i}", sq, "1.10.10.10", "1.10.10"))
        for s_i in range(2):
            sq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=seq_len))
            hom_recs.append(AnnotatedSequence(f"T0p1_hm_{bb_id}_{s_i}", sq, "1.10.10.10", "1.10.10"))

    legacy_sub = train_recs[:16]
    leg_cov = audit_split_backbone_coverage(legacy_sub)
    hom_cov = audit_split_backbone_coverage(hom_recs)
    assert leg_cov["n_distinct_backbones"] == 2
    assert hom_cov["n_distinct_backbones"] == 8

    eq_recs, eq_stats = build_equal_weight_backbone_split(
        train_recs,
        seqs_per_backbone=2,
        seed=20261128,
    )
    assert eq_stats["is_exact_equal_weight"] is True
    assert eq_stats["n_sequences"] == 16
    assert eq_stats["n_distinct_backbones"] == 8
    assert eq_stats["mean_length"] == pytest.approx(hom_cov["mean_length"])

    # End-to-end synthetic check of build_equal_backbone_splits + evaluate_equal_backbone_checkpoints + summarize
    s2_bundle = tmp_path / "s2_bundle"
    m2k_bundle = tmp_path / "m2k_bundle"
    (s2_bundle / "splits").mkdir(parents=True)
    (m2k_bundle / "splits").mkdir(parents=True)

    s2_arms_manifest = {}
    for arm_id, temp in (("T0p1", 0.1), ("T0p3", 0.3), ("T0p7", 0.7), ("T1p2", 1.2)):
        tr_arm = [
            AnnotatedSequence(f"{arm_id}_tr_BB{b:03d}_{s}", "".join(AA20[int(c)] for c in rng.integers(0, 20, size=24)), "1.10.10.10", "1.10.10")
            for b in range(4)
            for s in range(6)
        ]
        hm_arm = [
            AnnotatedSequence(f"{arm_id}_hm_BB{b:03d}_{s}", "".join(AA20[int(c)] for c in rng.integers(0, 20, size=24)), "1.10.10.10", "1.10.10")
            for b in range(4)
            for s in range(4)
        ]
        uf_arm = [
            AnnotatedSequence(f"{arm_id}_uf_UF{b:03d}_{s}", "".join(AA20[int(c)] for c in rng.integers(0, 20, size=24)), "2.60.40.10", "2.60.40")
            for b in range(2)
            for s in range(2)
        ]
        save_packed_split_npz(s2_bundle / f"splits/train_{arm_id}.npz", tr_arm)
        save_packed_split_npz(s2_bundle / f"splits/eval_train_sub_{arm_id}.npz", tr_arm[:6])
        save_packed_split_npz(s2_bundle / f"splits/eval_unseen_homolog_{arm_id}.npz", hm_arm)
        save_packed_split_npz(s2_bundle / f"splits/eval_unseen_fold_{arm_id}.npz", uf_arm)
        s2_arms_manifest[arm_id] = {
            "temperature": temp,
            "H_mpnn_bits_per_res": 0.25,
            "H_mpnn_homolog_bits_per_res": 0.25,
            "H_mpnn_unseen_fold_bits_per_res": 0.24,
        }
    write_json_with_sha256(
        s2_bundle / "bundle_manifest.json",
        {"schema": BUNDLE_SCHEMA, "arms": s2_arms_manifest},
    )

    tr_m2k = [
        AnnotatedSequence(f"T0p1_M2000_tr_DOM{b:03d}_{s}", "".join(AA20[int(c)] for c in rng.integers(0, 20, size=24)), "1.10.10.10", "1.10.10")
        for b in range(4)
        for s in range(3)
    ]
    hm_m2k = [
        AnnotatedSequence(f"T0p1_M2000_hm_DOM{b:03d}_0", "".join(AA20[int(c)] for c in rng.integers(0, 20, size=24)), "1.10.10.10", "1.10.10")
        for b in range(3)
    ]
    uf_m2k = [
        AnnotatedSequence(f"T0p1_M2000_uf_UFD{b:03d}_0", "".join(AA20[int(c)] for c in rng.integers(0, 20, size=24)), "2.60.40.10", "2.60.40")
        for b in range(3)
    ]
    save_packed_split_npz(m2k_bundle / "splits/train_T0p1_M2000.npz", tr_m2k)
    save_packed_split_npz(m2k_bundle / "splits/eval_train_sub_T0p1_M2000.npz", tr_m2k[:4])
    save_packed_split_npz(m2k_bundle / "splits/eval_unseen_homolog_T0p1_M2000.npz", hm_m2k)
    save_packed_split_npz(m2k_bundle / "splits/eval_unseen_fold_T0p1_M2000.npz", uf_m2k)
    write_json_with_sha256(
        m2k_bundle / "bundle_manifest.json",
        {
            "schema": BUNDLE_SCHEMA,
            "arms": {
                "T0p1_M2000": {
                    "temperature": 0.1,
                    "H_mpnn_bits_per_res": 0.24,
                    "H_mpnn_homolog_bits_per_res": 0.24,
                    "H_mpnn_unseen_fold_bits_per_res": 0.23,
                }
            },
        },
    )

    eq_splits_dir = tmp_path / "eq_splits"
    sp_manifest = build_equal_backbone_splits(
        natural_bundle_dir=s2_bundle,
        knob3_m2000_bundle_dir=m2k_bundle,
        splits_out_dir=eq_splits_dir,
        seed=20261128,
        git_commit="cafebabe",
    )
    _verify_sha256_sidecar(eq_splits_dir / "equal_backbone_splits_manifest.json")
    assert sp_manifest["git_commit"] == "cafebabe"
    assert sp_manifest["arms"]["T0p1"]["equal_backbone_eval_train_coverage"]["is_exact_equal_weight"] is True

    s2b_ckpts = tmp_path / "s2b_ckpts"
    m2k_ckpts = tmp_path / "m2k_ckpts"
    s2b_ckpts.mkdir()
    m2k_ckpts.mkdir()
    base_models = {
        obj: VariableLengthProteinTransformer("0.5m", obj, max_seq_len=32).state_dict()
        for obj in ("ar", "mlm_15", "oa_uniform")
    }
    for arm_id in ("T0p1", "T0p3", "T0p7", "T1p2"):
        for obj in ("ar", "mlm_15", "oa_uniform"):
            rid = f"s2b_{arm_id.lower()}_{obj}_0p5m_e2"
            sp = NaturalRunSpec(run_id=rid, arm_id=arm_id, objective=obj, scale_id="0.5m", max_epochs=2, precision="fp32_strict")
            torch.save({"run_spec": sp.to_dict(), "epoch": 2, "model_state_dict": base_models[obj]}, s2b_ckpts / f"{rid}_final.pt")
    for slug, obj in (("ar", "ar"), ("mdm", "oa_uniform"), ("mlm_15", "mlm_15")):
        rid = f"p2_knob3_m2000_t0p1_{slug}_0p5m_e2"
        sp = NaturalRunSpec(run_id=rid, arm_id="T0p1_M2000", objective=obj, scale_id="0.5m", max_epochs=2, precision="fp32_strict")
        torch.save({"run_spec": sp.to_dict(), "epoch": 2, "model_state_dict": base_models[obj]}, m2k_ckpts / f"{rid}_final.pt")

    out_eval = tmp_path / "equal_backbone_eval.json"
    ev_res = evaluate_equal_backbone_checkpoints(
        s2b_checkpoints_dir=s2b_ckpts,
        m2000_checkpoints_dir=m2k_ckpts,
        natural_bundle_dir=s2_bundle,
        knob3_m2000_bundle_dir=m2k_bundle,
        equal_splits_dir=eq_splits_dir,
        out_eval_json=out_eval,
        include_m2000_milestones=False,
        device="cpu",
        batch_size=8,
        n_draws=2,
        loo_probes=2,
        git_commit="cafebabe",
    )
    assert ev_res["n_final_models_evaluated"] == 15

    empty_runs = tmp_path / "empty_runs"
    empty_runs.mkdir()
    out_sum = tmp_path / "equal_backbone_summary.json"
    out_mir = tmp_path / "equal_backbone_mirror.json"
    summary = summarize_equal_backbone_eval(
        equal_splits_dir=eq_splits_dir,
        eval_receipts_json=out_eval,
        s2b_runs_dir=empty_runs,
        m2000_runs_dir=empty_runs,
        out_canonical_json=out_sum,
        out_results_mirror_json=out_mir,
        git_commit="cafebabe",
    )
    _verify_sha256_sidecar(out_sum)
    _verify_sha256_sidecar(out_mir)
    assert summary["counts"]["n_models_total"] == 15
    assert all(m["conservation_error"] < 1e-9 for m in summary["models"])

