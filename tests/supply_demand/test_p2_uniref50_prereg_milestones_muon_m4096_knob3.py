"""Tests for P2 Items 6, 7, 8, 10a, and 10b (UniRef50 240M, Eq.4b prereg, DDP Muon + milestones, M4096, Knob-3 M2000)."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import socket
import sys
import tarfile

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.capability.supply_demand.build_family_diversity_m4096_bundle import (
    build_family_diversity_run_manifest,
    build_pfam_diversity_splits,
    fit_family_diversity_scaling,
)
from scripts.capability.supply_demand.build_knob3_m2000_bundle import (
    build_knob3_m2000_run_manifest,
    extract_cath_s40_backbones_from_tgz,
    package_cath_s40_unseen_contacts,
    parse_pdb_backbone_text,
)
from scripts.capability.supply_demand.build_p2_s2lg_completion_and_muon_manifest import (
    build_p2_s2lg_completion_and_muon_runs,
    main as build_s2lg_manifest_main,
)
from scripts.capability.supply_demand.build_uniref50_large_bundle import (
    build_uniref50_large_run_manifest,
    filter_decontaminated_candidates,
    locate_diamond_binary,
)
from scripts.capability.supply_demand.generate_preregistered_eq4b_forecast import (
    compute_preregistered_eq4b_forecast,
    main as prereg_main,
)
from src.capability.supply_demand.corpus import (
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    atomic_write_json_with_sha256,
    save_packed_split_npz,
)
from src.capability.supply_demand.production_criteria import default_supply_profiles
from src.capability.supply_demand.spec import AA20, Stage2RunSpec
from src.capability.supply_demand.training import execute_stage2_run


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_mini_stage2_bundle(root: Path, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    splits_dir = root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    def _rand_recs(prefix: str, n: int, L: int = 24) -> list[AnnotatedSequence]:
        return [
            AnnotatedSequence(
                seq_id=f"{prefix}_{i}",
                sequence="".join(AA20[int(c)] for c in rng.integers(0, 20, size=L)),
                cath_h=f"1.10.10.{i % 4}",
                cath_t="1.10.10",
            )
            for i in range(n)
        ]

    tr = _rand_recs("tr", 16)
    sub = tr[:8]
    hom = _rand_recs("hm", 8)
    unf = _rand_recs("uf", 8)
    tr_m = save_packed_split_npz(splits_dir / "train_M4.npz", tr)
    sub_m = save_packed_split_npz(splits_dir / "eval_train_sub_M4.npz", sub)
    hom_m = save_packed_split_npz(splits_dir / "eval_unseen_homolog_M4.npz", hom)
    unf_m = save_packed_split_npz(splits_dir / "eval_unseen_fold.npz", unf)
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "splits": {"eval_unseen_fold": unf_m},
        "arms": {
            "M4": {
                "arm_id": "M4",
                "train": tr_m,
                "eval_train_sub": sub_m,
                "eval_unseen_homolog": hom_m,
            }
        },
        "benchmarks": {},
    }
    atomic_write_json_with_sha256(root / "bundle_manifest.json", manifest)
    return root


def _ddp_stage2_muon_worker(
    rank: int,
    world_size: int,
    port: int,
    bundle_dir: str,
    out_dir: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    try:
        spec = Stage2RunSpec(
            run_id="test_ddp_muon_milestones",
            arm_id="M4",
            objective="oa_uniform",
            scale_id="0.5m",
            max_epochs=3,
            eval_epochs=(1, 3),
            save_milestone_epochs=(1, 2),
            batch_size=4,
            grad_accum_steps=1,
            precision="fp32_strict",
            optimizer="muon",
            muon_lr=0.02,
            eval_downstream_at_milestones=False,
            eval_contacts_at_milestones=False,
        )
        res = execute_stage2_run(
            spec,
            Path(bundle_dir),
            Path(out_dir),
            device="cpu",
            use_compile=False,
            n_eval_draws=2,
            loo_probes=2,
            install_signal_handlers=False,
        )
        assert res["status"] == "complete"
        assert res["training_config"]["world_size"] == world_size
        assert res["training_config"]["optimizer"] == "muon"
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def test_stage2_ddp_muon_and_immutable_milestone_checkpoints(tmp_path: Path) -> None:
    """Verify Muon + DDP (WORLD_SIZE=2) and immutable _e0001.pt/_e0002.pt milestone snapshots."""
    bundle_dir = _make_mini_stage2_bundle(tmp_path / "bundle")
    out_dir = tmp_path / "out_ddp_muon"
    port = _find_free_port()
    mp.spawn(
        _ddp_stage2_muon_worker,
        args=(2, port, str(bundle_dir), str(out_dir)),
        nprocs=2,
        join=True,
    )

    ckpt_dir = out_dir / "checkpoints"
    assert (ckpt_dir / "test_ddp_muon_milestones_e0001.pt").is_file()
    assert (ckpt_dir / "test_ddp_muon_milestones_e0002.pt").is_file()
    assert (ckpt_dir / "test_ddp_muon_milestones_final.pt").is_file()
    assert not (ckpt_dir / "test_ddp_muon_milestones_latest.pt").exists()

    e1 = torch.load(ckpt_dir / "test_ddp_muon_milestones_e0001.pt", map_location="cpu", weights_only=False)
    e2 = torch.load(ckpt_dir / "test_ddp_muon_milestones_e0002.pt", map_location="cpu", weights_only=False)
    assert e1["epoch"] == 1 and e2["epoch"] == 2
    assert e1["run_spec"]["optimizer"] == "muon"


def test_p2_uniref50_decontamination_manifest_and_preregistered_eq4b(tmp_path: Path) -> None:
    """Verify two-tier decontamination (exact/substring/fold + fail-fast/DIAMOND) and blind Eq.4b forecast."""
    rng = np.random.default_rng(123)
    base_unseen = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=80))
    base_seen = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=80))
    # Create a 50% mutated homolog of base_seen (<95% identity -> SHOULD BE PRESERVED for seen_family!)
    hom_seen_chars = list(base_seen)
    for i in range(0, 80, 2):
        hom_seen_chars[i] = AA20[(AA20.index(hom_seen_chars[i]) + 1) % 20]
    hom_seen = "".join(hom_seen_chars)
    # Create a 97.5% near-identical copy of base_seen (>=95% -> MUST BE REMOVED!)
    near_seen_chars = list(base_seen)
    near_seen_chars[5] = AA20[(AA20.index(near_seen_chars[5]) + 1) % 20]
    near_seen = "".join(near_seen_chars)
    # Create a clean unrelated sequence
    clean_seq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=80))

    cands = [
        AnnotatedSequence("exact_unseen", base_unseen, "1.10.10.10", "1.10.10"),
        AnnotatedSequence("shared_fold", clean_seq + "ACDEF", "2.60.40.10", "2.60.40"),
        AnnotatedSequence("substring_unseen", "AAA" + base_unseen[:50] + "GGG", "1.10.10.10", "1.10.10"),
        AnnotatedSequence("near_dup_seen", near_seen, "1.10.10.10", "1.10.10"),
        AnnotatedSequence("natural_hom_seen", hom_seen, "1.10.10.10", "1.10.10"),
        AnnotatedSequence("clean_keep", clean_seq, "1.10.10.10", "1.10.10"),
    ]

    # Fail-fast when diamond_bin=None and allow_skip_diamond=False
    with pytest.raises(RuntimeError, match="DIAMOND binary not found"):
        filter_decontaminated_candidates(
            cands,
            strict_30pct_queries=[("q_unf", base_unseen)],
            seen_95pct_queries=[("q_seen", base_seen)],
            unseen_topologies={"2.60.40"},
            diamond_bin=None,
            allow_skip_diamond=False,
        )

    diamond_bin = locate_diamond_binary(Path("/Data/lzp/plm-capability-boundaries"))
    kept, audit = filter_decontaminated_candidates(
        cands,
        strict_30pct_queries=[("q_unf", base_unseen)],
        seen_95pct_queries=[("q_seen", base_seen)],
        unseen_topologies={"2.60.40"},
        diamond_bin=diamond_bin,
        allow_skip_diamond=(diamond_bin is None),
        threads=4,
    )
    kept_ids = {r.seq_id for r in kept}
    assert "exact_unseen" not in kept_ids
    assert "shared_fold" not in kept_ids
    assert "substring_unseen" not in kept_ids
    assert "clean_keep" in kept_ids
    assert "natural_hom_seen" in kept_ids
    if diamond_bin is not None:
        assert audit["diamond_decontamination_executed"] is True
        assert "near_dup_seen" not in kept_ids

    # 9-run manifest verification
    runs = build_uniref50_large_run_manifest()
    assert len(runs) == 9
    assert {r.scale_id for r in runs} == {"8m", "35m", "150m"}
    assert {r.objective for r in runs} == {"ar", "mlm_15", "oa_uniform"}
    for r in runs:
        assert r.max_seq_len == 512
        if r.scale_id in ("8m", "35m"):
            assert r.max_epochs == 25
            assert r.eval_epochs == (1, 2, 5, 8, 10, 12, 15, 20, 25)
        else:
            assert r.max_epochs == 20
            assert r.eval_epochs == (1, 2, 5, 8, 10, 12, 15, 20)

    # Blind pre-registered Eq. (4b) forecast
    out_prereg = tmp_path / "preregistered_eq4b_uniref50_240m_forecast.json"
    rc = prereg_main(["--out", str(out_prereg), "--use-theory-reference-fallback"])
    assert rc == 0
    assert out_prereg.is_file()
    assert out_prereg.with_name(out_prereg.name + ".sha256").is_file()
    doc = json.loads(out_prereg.read_text(encoding="utf-8"))
    assert doc["status"] == "blind_preregistered_before_training"
    assert len(doc["predictions"]) == 9
    # Verify 150M AR is predicted to cross Delta_cal > 0.25 within 20 epochs while 150M MDM does NOT
    by_cell = {(p["scale_id"], p["objective"]): p for p in doc["predictions"]}
    assert by_cell[("150m", "ar")]["cross_fold_eq4b"]["predicted_delta_cal_gt_0p25_within_horizon"] is True
    assert by_cell[("150m", "oa_uniform")]["cross_fold_eq4b"]["predicted_delta_cal_gt_0p25_within_horizon"] is False


def test_p2_s2lg_completion_and_muon_manifest(tmp_path: Path) -> None:
    """Verify P2 Items 7 & 10a completion + snapshot + 150M/650M Muon manifest."""
    runs = build_p2_s2lg_completion_and_muon_runs()
    assert len(runs) == 11
    by_id = {r.run_id: r for r in runs}
    assert by_id["s2lg_m2372_all_cath_mlm_15_150m_e80"].max_epochs == 80
    assert by_id["s2lg_m2372_all_cath_mdm_150m_e80"].max_epochs == 80
    assert by_id["s2lg_m2372_all_cath_mlm_15_650m_e80"].max_epochs == 25
    assert by_id["s2lg_m2372_all_cath_mdm_650m_e80"].max_epochs == 25
    assert by_id["s2lg_m2372_all_cath_ar_650m_e80"].max_epochs == 20
    assert by_id["s2lg_m2372_all_cath_ar_650m_snap_e5"].save_milestone_epochs == (1, 5)
    muon_runs = [r for r in runs if r.optimizer == "muon"]
    assert len(muon_runs) == 5
    assert sum(1 for r in muon_runs if r.scale_id == "150m") == 3
    assert sum(1 for r in muon_runs if r.scale_id == "650m") == 2

    out_p = tmp_path / "p2_s2lg_completion_and_muon_manifest.json"
    assert build_s2lg_manifest_main(["--out", str(out_p)]) == 0
    assert out_p.with_name(out_p.name + ".sha256").is_file()


def test_p2_family_diversity_m4096_splits_manifest_and_fitter() -> None:
    """Verify 7 nested iso-token arms, >=unseen family isolation, 21-run manifest, and M_min/alpha fitter."""
    rng = np.random.default_rng(42)
    # Build synthetic pool with 60 families (test nested M in {4, 8, 16, 32} + 12 unseen families)
    recs: list[AnnotatedSequence] = []
    for f_idx in range(60):
        pf = f"PF{f_idx:05d}"
        n_mem = 40 if f_idx < 20 else 12
        for j in range(n_mem):
            seq = "".join(AA20[int(c)] for c in rng.integers(0, 20, size=50))
            recs.append(AnnotatedSequence(f"{pf}_{j}", seq, pf, pf))

    splits = build_pfam_diversity_splits(
        recs,
        arm_family_targets=(4, 8, 16, 32),
        target_unique_tokens=6000,
        min_unseen_families=12,
        n_unseen_eval=40,
        n_homolog_eval=20,
        n_train_sub=20,
        seed=20261128,
        rel_tol=0.02,
    )
    assert len(splits["unseen_families"]) >= 12
    unseen_set = set(splits["unseen_families"])
    prev_fams: set[str] = set()
    for m_val in (4, 8, 16, 32):
        arm = splits["arms"][f"M{m_val}"]
        assert arm["realized_families"] == m_val
        assert arm["token_budget_rel_error"] <= 0.02
        arm_fams = {r.cath_h for r in arm["train"]}
        assert arm_fams.isdisjoint(unseen_set)
        assert prev_fams.issubset(arm_fams)
        prev_fams = arm_fams

    # 21-run manifest for full M in {64..4096}
    runs = build_family_diversity_run_manifest()
    assert len(runs) == 21
    assert all(r.scale_id == "8m" and r.max_epochs == 150 for r in runs)

    # Fitter accurately recovers synthetic power-law alpha=0.65 and saturating M_min
    true_alpha = 0.65
    obs = []
    for m in (64, 128, 256, 512, 1024, 2048, 4096):
        u_cal = 0.2 + 0.8 * (m / (m + 180.0))
        k_spec = 1200.0 * (m ** true_alpha)
        obs.append(
            {
                "M": m,
                "objective": "oa_uniform",
                "delta_h_univ_cal": u_cal,
                "delta_h_spec": k_spec / 5_000_000.0,
                "k_spec_bits": k_spec,
            }
        )
    fit = fit_family_diversity_scaling(obs, bootstrap_draws=100, seed=1)
    mdm_fit = fit["by_objective"]["oa_uniform"]
    assert mdm_fit["k_spec_power_law"]["alpha"] == pytest.approx(true_alpha, abs=1e-4)
    assert mdm_fit["k_spec_power_law"]["is_sublinear"] is True
    assert 100.0 <= mdm_fit["m_min_diversity_threshold"]["M_50_half_saturation"] <= 260.0


def test_p2_knob3_m2000_pdb_tgz_extraction_contacts_and_manifest(tmp_path: Path) -> None:
    """Verify CATH-S40 .pdb.tgz backbone extraction, contact packaging, and 3-run 2M E=300 manifest."""
    def _make_pdb_text(n_res: int) -> str:
        lines = []
        atom_id = 1
        for res_i in range(1, n_res + 1):
            x = float(res_i) * 3.8
            for aname, dx, dy, dz in (
                ("N", -0.5, 0.0, 0.0),
                ("CA", 0.0, 0.0, 0.0),
                ("C", 0.5, 0.2, 0.0),
                ("O", 0.5, 1.2, 0.0),
                ("CB", 0.0, -1.0, 0.5),
            ):
                lines.append(
                    f"ATOM  {atom_id:5d}  {aname:<3s} ALA A{res_i:4d}    "
                    f"{x + dx:8.3f}{dy:8.3f}{dz:8.3f}  1.00 20.00           C"
                )
                atom_id += 1
        return "\n".join(lines) + "\n"

    seq, coords, cb, mask = parse_pdb_backbone_text(_make_pdb_text(55))
    assert len(seq) == 55 and coords.shape == (55, 4, 3) and cb.shape == (55, 3) and bool(mask.all())

    tgz_path = tmp_path / "mini_cath_s40.pdb.tgz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        for dom_id in ("1abcA00", "2defA00", "2defB00", "3ghiA00"):
            raw = _make_pdb_text(52).encode("utf-8")
            info = tarfile.TarInfo(name=f"dompdb/{dom_id}")
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))

    # Same PDB4 ('2def') must deduplicate to a single distinct backbone
    bbs = extract_cath_s40_backbones_from_tgz(tgz_path, min_len=50, max_len=256)
    assert len(bbs) == 3
    assert len({b["pdb4"] for b in bbs}) == 3

    ct_meta = package_cath_s40_unseen_contacts(
        bbs,
        output_npz=tmp_path / "unseen_fold_contacts.npz",
        output_meta_json=tmp_path / "unseen_fold_contacts_meta.json",
    )
    assert ct_meta["n_domains"] == 3
    assert (tmp_path / "unseen_fold_contacts.npz").is_file()

    runs = build_knob3_m2000_run_manifest()
    assert len(runs) == 3
    assert {r.objective for r in runs} == {"oa_uniform", "ar", "mlm_15"}
    assert all(r.scale_id == "2m" and r.max_epochs == 300 for r in runs)
