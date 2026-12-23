"""Native likelihood scoring, paired gauges and train-only homology screens."""

from contextlib import closing
import gzip
import json
import math
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_crossfit_and_trainer import _task

from scripts.capacity_scaling import analyze_denovo_showdown as analysis
from scripts.capacity_scaling import audit_denovo_zero_homology, eval_denovo_showdown, eval_external_sota_denovo
from scripts.capacity_scaling import stage_denovo_showdown as staging
from scripts.capacity_scaling.audit_denovo_zero_homology import (
    query_db_structures,
    training_archives,
)
from scripts.capacity_scaling.build_scaling_manifest import build_joint_manifest, build_manifest
from scripts.cluster_ops.manage_cuihu_spot_fleet import refresh_summary, synced_inputs
from src.infosd.capacity_scaling import trainer
from src.infosd.capacity_scaling.backbones import build_backbone
from src.infosd.capacity_scaling.data import H_0, load_archive, load_dataset_bundle
from src.infosd.capacity_scaling.denovo_showdown import (
    _auc,
    analyze_denovo_showdown,
    audit_zero_homology,
    build_denovo_f_folds,
    build_structural_components,
    domain_sequence_hit,
    load_benchmarks,
    load_showdown_sidecar,
    save_showdown_sidecar,
    score_denovo_showdown,
    score_external_masked_lm,
    select_structural_f_and_t,
    showdown_scores,
    summarize_external_sota_payload,
    summarize_showdown,
)
from src.infosd.capacity_scaling.explicit_priors import fit_unigram_prior
from src.infosd.capacity_scaling.staging import write_archive
from src.infosd.capacity_scaling.study import (
    CLUSTERED_STUDIES, DENOVO_SHOWDOWN, DENOVO_SHOWDOWN_CONFIG, INDEX, MMSEQS_CONFIG,
    cell_directory, extra_f_paths, fold_paths, is_priority_task, load_config, read_sealed_json, study_cells,
)
from src.infosd.capacity_scaling.trainer import run_capacity_scaling, valid_receipt
from src.infosd.core.amino_acids import AA20
from src.infosd.core.io import sha256_file, write_json_with_sha256


def test_zero_homology_regimes_and_joint_filter(tmp_path):
    def archive(seed, cell, seq):
        path = tmp_path / f"seed_{seed}" / cell / "train.npz"
        tokens = np.array([AA20.index(aa) for aa in seq], dtype=np.uint8)
        write_archive(path, tokens, np.array([len(seq)]), ["cluster"])
        return path

    for seed in (0, 1):
        archive(seed, "mmseqs_natural_M524288_n1", ("TACDEG", "MMNN")[seed])
        archive(seed, "mmseqs_natural_M1048576_n1", "CCCC")
        archive(seed, "blind_natural_32x", "KKKK")
        last = archive(seed, "blind_natural_128x", "HHHH")
    config = dict(data_root=tmp_path, benchmark="mmseqs_natural")
    archives = training_archives(config, [0, 1])
    structural = tmp_path / DENOVO_SHOWDOWN
    dataset = "structural_singletons_M32768_n1"
    panel = structural / cell_directory(dataset, 0) / "train.npz"
    write_archive(panel, np.arange(4, dtype=np.uint8), np.array([4]), ["cluster"])
    native = training_archives(config, [0], denovo_data_root=structural)
    assert native["singleton"] == {(dataset, 0): (panel, sha256_file(panel))}
    wts = ["ACDE", "CMMNND", "LLLL", "YYYY", "DDDD", "EEEE", "FFFF", "WWWW"]
    benchmarks = [dict(benchmark="megascale", id=f"domain{i}", stratum="denovo", wildtype=wt)
                  for i, wt in enumerate(wts)]
    benchmarks.append(dict(benchmark="proteingym", id="assay", stratum="unseen", wildtype="DDDD"))

    def sequence_search(queries, targets):
        assert list(queries) == wts
        if "TACDEG" in targets:
            assert targets == {"TACDEG", "MMNN"}
            # LLLL: domain-level hit (pident>=30, cov>=0.50, E<=1e-2);
            # FFFF: short ungapped local noise (high pident, low cov, E=0.5) must stay clean.
            return [("LLLL", 30.0, 1e-2, 0.50, 0.20), ("FFFF", 60.0, 0.5, 0.15, 0.10)]
        assert targets == {"KKKK", "HHHH"}
        # WWWW: domain-level hit via tcov>=0.50; DDDD: E<=1e-3 hit regardless of cov;
        # FFFF: weak hit (E=0.05 > 1e-2 even with cov>=0.50) and sub-30% pident must stay clean.
        return [
            ("WWWW", 45.0, 1e-2, 0.20, 0.55),
            ("DDDD", 29.0, 1e-3, 0.10, 0.10),
            ("FFFF", 40.0, 0.05, 0.80, 0.80),
            ("FFFF", 29.0, 1e-2, 0.90, 0.90),
        ]

    def structure_search(queries, targets):
        # Tuple order: (WT, qtmscore, ttmscore, alntmscore).
        # YYYY: whole-domain fold hit (ttmscore=0.50 >= 0.50).
        # FFFF: short alpha-helix fragment (alntmscore=0.82 >= 0.50) with low whole-domain TM must stay clean!
        hits = (
            [("YYYY", 0.30, 0.50, 0.49), ("DDDD", 0.20, 0.10, 0.49), ("FFFF", 0.35, 0.31, 0.82)]
            if "KKKK" in targets
            else [("FFFF", 0.25, 0.28, 0.77)]
        )
        return {"LLLL", "YYYY", "DDDD", "FFFF", "WWWW"}, {"EEEE"}, 1, hits

    result = audit_zero_homology(benchmarks, archives, sequence_search=sequence_search,
                                 structure_search=structure_search)
    rows = result["records"]
    assert domain_sequence_hit(20.0, 1e-3, 0.1, 0.1)
    assert domain_sequence_hit(30.0, 1e-2, 0.50, 0.1)
    assert not domain_sequence_hit(60.0, 0.05, 0.80, 0.80)
    assert not domain_sequence_hit(60.0, 1e-2, 0.49, 0.49)
    assert [r["wildtype"] for r in rows if r["clean_seq_joint"]] == ["YYYY", "EEEE", "FFFF"]
    assert [r["wildtype"] for r in rows if r["clean_joint"]] == ["FFFF"]
    assert [r["wildtype"] for r in rows if r["strictly_clean_struct_verified"]] == ["FFFF"]
    assert [r["wildtype"] for r in rows if r["clean_seq_and_no_known_fold_hit"]] == ["EEEE", "FFFF"]
    for regime in ("singleton", "clustered"):
        for (dataset, seed), (path, _) in archives[regime].items():
            assert result[f"{regime}_archives"][dataset][str(seed)] == sha256_file(path)
        assert not rows[5][f"clean_struct_vs_{regime}"] and not rows[5][f"clean_vs_{regime}"]
    assert rows[0]["exact_overlap_singleton"] and rows[1]["exact_overlap_singleton"]
    assert rows[2]["clean_vs_clustered"] and rows[3]["clean_vs_singleton"]
    assert rows[3]["max_tm_clustered"] == 0.50
    assert rows[3]["max_ttmscore_clustered"] == 0.50 and rows[3]["max_alntmscore_clustered"] == 0.49
    assert rows[6]["max_tm_clustered"] == 0.35 and rows[6]["max_alntmscore_clustered"] == 0.82
    assert rows[6]["max_tm_singleton"] == 0.28 and rows[6]["max_alntmscore_singleton"] == 0.77
    assert rows[7]["max_pident_clustered"] == 45.0 and rows[7]["max_tcov_clustered"] == 0.55
    assert rows[4]["min_evalue_clustered"] == 1e-3
    assert rows[5]["structure_3di_only"] and not rows[5]["structure_checked"]
    assert rows[5]["clean_seq_and_no_known_fold_hit"] and not rows[5]["strictly_clean_struct_verified"]
    assert rows[6]["structure_checked"] and rows[6]["strictly_clean_struct_verified"]
    assert rows[8]["clean_joint"] == rows[4]["clean_joint"]
    assert result["coverage"]["clustered"]["n_structured_targets"] == 1
    assert result["summary"][0] == dict(benchmark="megascale", stratum="denovo", n_total=8,
                                        n_clean_seq_vs_singleton=5, n_clean_seq_vs_clustered=6, n_clean_seq_joint=3,
                                        n_clean_struct_vs_singleton=5, n_clean_struct_vs_clustered=4,
                                        n_clean_struct_joint=4,
                                        n_clean_vs_singleton=4, n_clean_vs_clustered=2,
                                        n_clean_joint=1, n_strictly_clean_struct_verified=1,
                                        n_clean_seq_and_no_known_fold_hit=2, n_structure_checked=5)
    last.unlink()
    with pytest.raises(ValueError, match="Missing or invalid sealed training archive"):
        training_archives(config, [0, 1])


def test_sequence_search_keeps_high_identity_weak_hits(tmp_path, monkeypatch):
    def search(command, *, check):
        assert check and command[command.index("-e") + 1] == "10"
        assert command[command.index("--format-output") + 1] == "query,pident,evalue,qcov,tcov"
        command[4].write_text("s0\t31\t0.02\t0.75\t0.60\n")

    monkeypatch.setattr(audit_denovo_zero_homology.subprocess, "run", search)
    args = SimpleNamespace(scratch=tmp_path, mmseqs="mmseqs", threads=1)
    hits = audit_denovo_zero_homology.search_sequences(["ACDE"], {"ACDF"}, args=args)
    assert list(hits) == [("ACDE", 31.0, 0.02, 0.75, 0.60)]


def test_structure_search_tracks_elementwise_tm_maxima(tmp_path, monkeypatch):
    def fake_prepare(queries, root, args):
        return {"ACDE"}, set()

    def fake_shards(shard_root, targets):
        coords = np.arange(12, dtype=np.float32).reshape(4, 3)
        yield "ACDF", coords, np.ones(4, dtype=bool)

    def fake_write(path, seq, coords, mask=None, min_residues=4):
        return True

    def fake_run(command, *, check):
        assert check and command[command.index("--format-output") + 1] == "query,qtmscore,ttmscore,alntmscore"
        # First hit has high alntmscore (short helix) but low qtm/ttm; second hit has true whole-domain fold hit.
        command[4].write_text("s0.pdb\t0.20\t0.15\t0.85\ns0.pdb\t0.58\t0.52\t0.61\n")

    monkeypatch.setattr(audit_denovo_zero_homology, "prepare_queries", fake_prepare)
    monkeypatch.setattr(audit_denovo_zero_homology, "shard_structures", fake_shards)
    monkeypatch.setattr(audit_denovo_zero_homology, "write_ncaco_pdb_for_foldseek", fake_write)
    monkeypatch.setattr(audit_denovo_zero_homology.subprocess, "run", fake_run)
    args = SimpleNamespace(scratch=tmp_path, foldseek="foldseek", struct3d_shards=tmp_path, threads=1)
    checked, only_3di, count, hits = audit_denovo_zero_homology.search_structures(["ACDE"], {"ACDF"}, args=args)
    assert checked == {"ACDE"} and only_3di == set() and count == 1
    assert hits == [("ACDE", 0.58, 0.52, 0.85)]


def test_foldseek_query_structure_requires_coordinates(tmp_path):
    prefix = tmp_path / "shield_db"
    prefix.write_bytes(b"ACDE\n\x00")
    (tmp_path / "shield_db.index").write_text("0\t0\t6\n")
    (tmp_path / "shield_db_ss").write_bytes(b"DDDD\n\x00")
    assert list(query_db_structures(prefix, {"ACDE"})) == [("ACDE", None, None)]
    coords = np.arange(12, dtype="<f4").reshape(4, 3)
    (tmp_path / "shield_db_ca").write_bytes(coords.T.tobytes())
    (tmp_path / "shield_db_ca.index").write_text("0\t0\t48\n")
    [(seq, actual, _)] = query_db_structures(prefix, {"ACDE", "YYYY"})
    assert seq == "ACDE"
    np.testing.assert_equal(actual, coords)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def panels(tmp_path):
    ms, pg = tmp_path / "megascale.json.gz", tmp_path / "proteingym.json.gz"
    strata = ["de_novo_design", "design_with_uniref_hit", "unseen_fold_natural", "seen_pool_natural"]
    domains = [dict(wt_name=str(i), stratum=s, wildtype="ACDE",
                    variants=[[0, "A", "C", -1], [2, "D", "Y", 1], [1, "C", "R", 2]]) for i, s in enumerate(strata)]
    assays = [dict(dms_id=str(i), fold_stratum="seen_fold", wildtype="ACDE", cluster_id=str(i // 2),
                   variants=[["A1C:D3Y", 1.0], ["C2R", -1.0], ["E4A", 0.5]],
                   in_milestone_subset=i == 0, milestone_variant_indices=[0, 2]) for i in range(3)]
    for path, panel in ((ms, dict(domains=domains)), (pg, dict(assays=assays))):
        with gzip.open(path, "wt") as stream:
            json.dump(panel, stream)
    return dict(megascale_path=str(ms), proteingym_path=str(pg))


@pytest.mark.parametrize("objective,prior", [("ar", False), ("ar", True), ("mlm_15", False)])
def test_native_scores_match_individual_forward_passes(tmp_path, panels, objective, prior):
    torch.manual_seed(13)
    model = build_backbone("dense_transformer", "p0056k", objective)
    if prior:
        model.set_base_prior(fit_unigram_prior(load_archive(_task(tmp_path)["train_path"])))
    calls = []
    hook = model.register_forward_pre_hook(lambda m, args: calls.append(args[0].clone()))
    payload = score_denovo_showdown(model, **panels, temperature=2, batch_tokens=8)
    hook.remove()
    assert model.training and len(calls) == 14
    assert all((batch == 21).sum(1).eq(1).all() and not batch.eq(20).any() for batch in calls)
    mode = "exact" if objective == "ar" else "additive_masked_marginal_approx"
    assert payload["variant_logp_mode"] == mode
    assert payload["unigram_source"] == "uniform"
    np.testing.assert_allclose(payload["logp_unigram"], -4 * math.log(20))
    assert payload["mutation"][17] == b"A1C:D3Y"

    if objective == "mlm_15":
        exact = score_denovo_showdown(model, **panels, temperature=2, batch_tokens=32, exact_variant_pll=True)
        assert exact["variant_logp_mode"] == "exact_pll"
        for scores in (payload, exact):
            pair = analyze_denovo_showdown(scores, scores, use_calibrated=False)["pairs"][0]
            assert pair["variant_logp_mode"] == scores["variant_logp_mode"]
            variants = pair["all_stratum"]["megascale"]["de_novo_design"]["variants"]
            assert variants["variant_logp_mode"] == scores["variant_logp_mode"]
        with pytest.raises(ValueError, match="variant_logp_mode"):
            analyze_denovo_showdown(payload, exact, use_calibrated=False)

    def reference(sequence, tau, own_context=False):
        if objective == "ar":
            x = torch.tensor([[21, *sequence[:-1]]])
            if prior:
                logits, base = model(x, return_base_offset=True)
            else:
                logits, base = model(x), 0
            return (base + logits / tau).log_softmax(-1)[0, range(4), sequence].double().sum().item()
        result = 0.0
        for i, aa in enumerate(sequence):
            x = torch.tensor([sequence]) if own_context else torch.arange(4).view(1, 4)
            x[0, i] = 21
            result += (model(x) / tau).log_softmax(-1)[0, i, aa].item()
        return result

    for key, tau in (("raw", 1), ("cal", 2)):
        wt = reference([0, 1, 2, 3], tau)
        single = reference([1, 1, 2, 3], tau)
        double = reference([1, 1, 19, 3], tau)
        assert payload[f"logp_{key}"].dtype == np.float64
        np.testing.assert_allclose(payload[f"logp_{key}"][[0, 1, 17]], [wt, single, double], atol=2e-6)
        assert payload[f"delta_logp_{key}"][17] == pytest.approx(double - wt, abs=2e-6)
        if objective == "mlm_15":
            single_pll = reference([1, 1, 2, 3], tau, own_context=True)
            double_pll = reference([1, 1, 19, 3], tau, own_context=True)
            np.testing.assert_allclose(exact[f"logp_{key}"][[0, 1, 17]], [wt, single_pll, double_pll],
                                       rtol=0, atol=2e-6)
            np.testing.assert_allclose(exact[f"delta_logp_{key}"], payload[f"delta_logp_{key}"], rtol=0, atol=2e-6)
            assert abs(double_pll - double) > 1e-5
    assert len(load_benchmarks(**panels, milestone_only=True)[-1]["variants"]) == 2
    with pytest.raises(ValueError, match="temperature"):
        score_denovo_showdown(model, **panels, temperature=0)
    with gzip.open(panels["proteingym_path"], "wt") as stream:
        json.dump(dict(assays=[dict(wildtype="ACDE", dms_id="bad", fold_stratum="unannotated",
                                    variants=[["A1G:A1K", 0]])]), stream)
    with pytest.raises(ValueError, match="substitution"):
        score_denovo_showdown(model, **panels)


def test_paired_gauges_ranking_and_clean_subset(tmp_path, panels):
    model = build_backbone("dense_transformer", "p0056k", "ar")
    left = score_denovo_showdown(model, **panels, dataset="singleton", train_sha256="a" * 64,
                                 calibration_status="ok", winning_step=10)
    left["delta_logp_cal"] = left["target"].copy()
    left["logp_cal"] = left["logp_unigram"] + left["target"]
    right = dict(left, dataset="clustered", train_sha256="b" * 64,
                 logp_cal=left["logp_cal"] + np.repeat(np.arange(7), 4), delta_logp_cal=-left["target"])
    right["logp_cal"] = right["logp_cal"] - 2 * left["target"]
    scores = showdown_scores(left, right)
    np.testing.assert_allclose(scores["score_cluster_per_res"][:4], [0, 0.5, -0.5, -1])
    np.testing.assert_allclose(scores["score_global_sum"], left["target"])
    audit = dict(singleton_archives={"singleton": {"0": left["train_sha256"]}},
                 clustered_archives={"clustered": {"0": right["train_sha256"]}},
                 records=[dict(row, clean_seq_vs_singleton=i != 1, clean_seq_vs_clustered=True, clean_seq_joint=i != 1,
                               structure_checked=i != 4, clean_vs_singleton=i not in (1, 4, 5),
                               clean_vs_clustered=i not in (4, 5), clean_joint=i not in (1, 4, 5),
                               strictly_clean_struct_verified=i not in (1, 4, 5),
                               clean_seq_and_no_known_fold_hit=i not in (1, 5))
                          for i, row in enumerate(left["records"])])
    path = tmp_path / "audit.json"
    write_json_with_sha256(path, audit)
    report = analyze_denovo_showdown([left], [right], audit=path)
    pair = report["pairs"][0]
    all_rows = pair["all_stratum"]
    assert all_rows["megascale"]["de_novo_design"]["rho_global"]["assay_mean"] == 1
    assert all_rows["megascale"]["seen_pool_natural"]["score_cluster_per_res"]["median"] == 0.75
    assert all_rows["proteingym"]["overall"]["rho_full"]["cluster_mean"] == -1
    assert all_rows["cluster_detection"]["natural_or_hit"]["score_cluster_sum"]["roc_auc"] == 1
    assert pair["strictly_clean_subset"]["megascale"]["design_with_uniref_hit"]["n_total"] == 0
    assert pair["seq_clean_subset"]["proteingym"]["overall"]["n_total"] == 3
    assert pair["clean_seq_and_no_known_fold_hit_subset"]["proteingym"]["overall"]["n_total"] == 2
    assert pair["strictly_clean_subset"]["proteingym"]["overall"]["n_total"] == 1
    single = summarize_showdown(left, audit)
    assert single["seq_clean_subset"]["overall"]["proteingym"]["n_total"] == 3
    assert single["clean_seq_and_no_known_fold_hit_subset"]["overall"]["proteingym"]["n_total"] == 2
    assert single["strictly_clean_subset"]["overall"]["proteingym"]["n_total"] == 1
    for bad in (dict(left, train_sha256="b" * 64), dict(left, dataset="other"), dict(left, seed_idx=1)):
        with pytest.raises(ValueError, match="singleton archive"):
            analyze_denovo_showdown(bad, right, audit=path)
    with pytest.raises(ValueError, match="clustered archive"):
        analyze_denovo_showdown(left, right, audit=dict(audit, clustered_archives={}))
    with pytest.raises(ValueError, match="clustered archive"):
        analyze_denovo_showdown(left, dict(right, train_sha256=None), audit=path)
    assert _auc([1, 1], [True, False]) == dict(roc_auc=0.5, pr_auc=0.75, average_precision=0.5)
    with pytest.raises(ValueError, match="audit"):
        summarize_showdown(left, dict(records=[]))
    with pytest.raises(ValueError, match="paired"):
        analyze_denovo_showdown([left], [dict(right, objective="mlm_15")])
    with pytest.raises(ValueError, match="ordering"):
        analyze_denovo_showdown([left], [dict(right, mutation=left["mutation"][::-1])])
    a, b = tmp_path / "a" / "scores.npz", tmp_path / "b.npz"
    save_showdown_sidecar(a, left)
    save_showdown_sidecar(b, right)
    output = tmp_path / "report.json"
    eval_denovo_showdown.main(["analyze", "--global-sidecars", str(a.parent), "--full-sidecars", str(b),
                               "--audit", str(path), "--output", str(output)])
    assert read_sealed_json(output) == report
    b.write_bytes(b"bad")
    with pytest.raises(ValueError, match="sidecar"):
        load_showdown_sidecar(b)


def test_calibrated_analysis_requires_winner(panels):
    model = build_backbone("dense_transformer", "p0056k", "ar")
    valid = score_denovo_showdown(model, **panels, calibration_status="ok", winning_step=5)
    raw = score_denovo_showdown(model, **panels, temperature=None, calibration_status="refused_miscalibrated")
    assert "logp_cal" not in raw and "delta_logp_cal" not in raw
    assert "rho_cal" not in summarize_showdown(raw)["overall"]["megascale"]
    for bad in (raw, dict(valid, calibration_status="refused_miscalibrated"),
                dict(valid, winning_step=None), dict(valid, temperature=None)):
        with pytest.raises(ValueError, match="calibration_status"):
            analyze_denovo_showdown(valid, bad)
    assert analyze_denovo_showdown(raw, valid, use_calibrated=False)["pairs"]


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
def test_winner_checkpoint_and_standalone_replay(tmp_path, panels, objective):
    task = dict(_task(tmp_path, learnable=True), objective=objective, save_final_checkpoint=True,
                eval_benchmarks=dict(panels, batch_tokens=32))
    task["schedule"].update(s_min=12, s_max=12, n_milestones=10)
    result = trainer.run_capacity_scaling(task)
    assert result["calibration_status"] == "ok"
    summary = result["benchmark_eval"]
    assert summary["winning_step"] in {r["step"] for r in result["selected_folds"]}
    winner = next(point for point in result["trajectory"] if point["step"] == summary["winning_step"])
    valid = [r["tau_H"] for r in winner["folds"] if not r["tau_H_at_bound"]]
    assert summary["temperature"] == pytest.approx(np.mean(valid))
    path = tmp_path / "tiny.final.pt"
    state = torch.load(path, weights_only=True)
    assert "optimizer" not in state and state["winning_step"] == summary["winning_step"]
    assert not (tmp_path / "tiny.snapshots").exists()
    assert Path(summary["sidecar_path"]) == tmp_path / "tiny.benchmarks.npz"
    with pytest.raises(ValueError, match="overwrite"):
        eval_denovo_showdown.main(["score", "--checkpoint", str(path), "--output", str(tmp_path / "tiny.npz")])
    replay = tmp_path / "replay.npz"
    eval_denovo_showdown.main(["score", "--checkpoint", str(path), "--output", str(replay)])
    assert read_sealed_json(replay.with_suffix(".json")) == dict(summary, sidecar_path=str(replay))
    original = load_showdown_sidecar(summary["sidecar_path"])
    assert original["unigram_source"] == "train"
    assert original["variant_logp_mode"] == summary["variant_logp_mode"]
    assert original["calibration_status"] == "ok"
    assert original["train_sha256"] == sha256_file(task["train_path"])
    np.testing.assert_equal(load_showdown_sidecar(replay)["logp_cal"], original["logp_cal"])
    assert trainer.run_capacity_scaling(dict(task, eval_benchmarks=None, save_final_checkpoint=False,
                                             benchmark_sidecar_path="unused")) == result


def test_snapshot_votes_precede_pool_loss():
    folds = [dict(step=i, tau_F=i) for i in (1, 2, 3)]
    metrics = dict(calibration_status="ok", selected_folds=folds)
    points = [dict(step=i, folds=[dict(L_F_pool_cal=4 - i, tau_F=i)] * 3) for i in (1, 2, 3)]
    assert trainer._winning_snapshot(metrics, points, "F") == (3, 3)
    folds[1]["step"] = 1
    assert trainer._winning_snapshot(metrics, points, "F") == (1, 1)
    points[0]["folds"] = [dict(L_F_pool_cal=3, tau_F=t, tau_F_at_bound=t == 9) for t in (9, math.nan, 1.5)]
    assert trainer._winning_snapshot(metrics, points, "F") == (1, 1.5)


def _distributed_scores(rank, rendezvous, panels):
    torch.set_num_threads(1)
    torch.manual_seed(87)
    model = build_backbone("dense_transformer", "p0056k", "ar")
    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        result = score_denovo_showdown(model, **panels)
    finally:
        torch.distributed.destroy_process_group()
    if rank == 0:
        expected = score_denovo_showdown(model, **panels)
        assert result["records"] == expected["records"]
        np.testing.assert_equal(result["logp_raw"], expected["logp_raw"])
    else:
        assert result is None


def test_distributed_domain_order(tmp_path, panels):
    torch.multiprocessing.spawn(_distributed_scores, args=((tmp_path / "rendezvous").as_uri(), panels), nprocs=2)


def test_refused_calibration_requires_explicit_raw_replay(tmp_path, panels):
    task = dict(_task(tmp_path), save_final_checkpoint=True, eval_benchmarks=panels,
                log_tau_bounds=[-1e-6, 1e-6])
    result = trainer.run_capacity_scaling(task)
    refused = "refused_miscalibrated"
    assert result["benchmark_eval"] == dict(status=refused, winning_step=None, temperature=None)
    assert not (tmp_path / "tiny.benchmarks.npz").exists()
    path = Path(result["final_checkpoint_path"])
    state = torch.load(path, weights_only=True)
    for row in (state, result):
        assert row["calibration_status"] == refused and row["winning_step"] is row["temperature"] is None
    assert trainer._winning_snapshot(result, result["trajectory"], "H") == (None, None)

    # Also exercise a standalone replay without any embedded benchmark options.
    state["config"]["eval_benchmarks"] = None
    output = tmp_path / "raw.npz"
    args = ["score", "--checkpoint", str(path), "--output", str(output), "--exact-variant-pll",
            "--megascale", panels["megascale_path"], "--proteingym", panels["proteingym_path"]]
    calibrated = dict(state, calibration_status="ok", winning_step=1, temperature=2.0)
    for field in ("winning_step", "temperature", "calibration_status"):
        torch.save(dict(calibrated, **{field: state[field]}), path)
        with pytest.raises(ValueError, match="allow-uncalibrated-raw"):
            eval_denovo_showdown.main(args)
        assert not output.exists()
    torch.save(state, path)
    eval_denovo_showdown.main([*args, "--allow-uncalibrated-raw"])
    raw = load_showdown_sidecar(output)
    assert raw["calibration_status"] == refused and raw["temperature"] is None
    assert raw["variant_logp_mode"] == "exact_pll"
    assert "logp_raw" in raw and "logp_cal" not in raw
    assert read_sealed_json(output.with_suffix(".json"))["calibration_status"] == refused


def test_receipt_failure_preserves_resumable_checkpoint(tmp_path, monkeypatch):
    task = dict(_task(tmp_path, learnable=True), save_final_checkpoint=True, checkpoint_interval=0)
    task["schedule"].update(s_min=12, s_max=12, n_milestones=10)
    checkpoint, final = tmp_path / "tiny.pt", tmp_path / "tiny.final.pt"
    with pytest.raises(ValueError, match="separate path"):
        trainer.run_capacity_scaling(dict(task, final_checkpoint_path=str(checkpoint)))

    def fail_before_receipt(path, receipt):
        assert final.is_file() and receipt["final_checkpoint_path"] == str(final)
        assert checkpoint.is_file() and not path.exists()
        raise InterruptedError

    with monkeypatch.context() as ctx:
        ctx.setattr(trainer, "write_json_with_sha256", fail_before_receipt)
        with pytest.raises(InterruptedError):
            trainer.run_capacity_scaling(task)
    assert not Path(task["output_path"]).exists()
    before = torch.load(final, weights_only=True)
    assert before["winning_step"] is not None and "optimizer" not in before
    saved = torch.load(checkpoint, weights_only=False)
    assert saved["progress"]["snapshot_steps"] and saved["optimizer"]
    assert checkpoint.with_suffix(".snapshots").is_dir()
    # Resuming at the final step must not repeat a training update.
    monkeypatch.setattr(trainer, "_updates", lambda *a, **kw: pytest.fail("Unexpected training replay"))
    result = trainer.run_capacity_scaling(dict(task, final_checkpoint_path=str(final)))
    assert result["winning_step"] == before["winning_step"] and result["temperature"] == before["temperature"]
    assert result["final_checkpoint_path"] == str(final)
    assert trainer.valid_receipt(task["output_path"]) and final.exists()
    assert not checkpoint.exists() and not checkpoint.with_suffix(".snapshots").exists()


@pytest.mark.parametrize("cross_fold_leak,with_shield", [(False, False), (True, False), (False, True)])
def test_stage_denovo_showdown(tmp_path, monkeypatch, cross_fold_leak, with_shield):
    root = tmp_path / DENOVO_SHOWDOWN
    config = dict(load_config(DENOVO_SHOWDOWN_CONFIG), source_root=tmp_path, data_root=root,
                  widths=[4, 16, 64], fold_size=4, megascale_path=tmp_path / "megascale.json.gz",
                  foldseek_shield=tmp_path / "shield", proteingym_path=tmp_path / "assays.json.gz",
                  output_root=str(tmp_path / "results"), checkpoint_root=str(tmp_path / "checkpoints"),
                  schedule=dict(s_max=8, n_milestones=3))
    with closing(sqlite3.connect(tmp_path / "01_ingest.sqlite")) as db:
        db.execute("CREATE TABLE pool(id INTEGER PRIMARY KEY, tokens BLOB, ca BLOB, z BLOB)")
        for i in range(1, 56):
            tokens = bytes([i % 20, i // 20]) + bytes(range(20))
            states = bytes([20 if i == 55 else 0]) * len(tokens)
            db.execute("INSERT INTO pool VALUES(?,?,?,?)", (i, tokens, bytes(6 * len(tokens)), states))
        db.commit()
    (tmp_path / "03_cluster30.tsv").write_text("s1\ts2\ns200\ts3\ns200\ts4\n")
    domains = [dict(wt_name=str(i), stratum="de_novo_design", wildtype="QQQQQ" + AA20[i % 20] + AA20[i // 20],
                    variants=[[0, "Q", "C", -1], [2, "Q", "Y", 1]]) for i in range(130)]
    with gzip.open(config["megascale_path"], "wt") as stream:
        json.dump({"domains": domains}, stream)
    with gzip.open(config["proteingym_path"], "wt") as stream:
        json.dump({"assays": [dict(dms_id="example", fold_stratum="seen_fold", wildtype="ACDE",
                                   variants=[["A1C", 1.0], ["C2R", -1.0]])]}, stream)
    if with_shield:
        config["foldseek_shield"].write_bytes(b"QQQQQAA\n\0QQQQQCA\n\0")
        (tmp_path / "shield.index").write_text("0 0 9\n1 9 9\n")
        (tmp_path / "shield_ss").write_bytes(b"DDDDDDD\n\0" * 2)
        (tmp_path / "shield_ca").write_bytes(np.arange(21, dtype="<f4").tobytes() * 2)
        (tmp_path / "shield_ca.index").write_text("0 0 84\n1 84 84\n")

    calls = []
    purged = set()

    def run(config, tool, action, query, target, *args):
        calls.append(action)
        if action == "createdb":
            Path(f"{target}.index").write_text("0\n" * len(list(query.rglob("*.pdb"))))
        elif action == "search":
            alignment_type = args[args.index("--alignment-type") + 1]
            assert alignment_type in (1, 2)
            tm_threshold = args[args.index("--tmscore-threshold") + 1]
            if calls.count("search") > 1:
                assert args[args.index("--exhaustive-search") + 1] == 1
                if query == target:
                    assert alignment_type == 1
                    assert tm_threshold == 0.0
                else:
                    assert tm_threshold <= 0.20
            else:
                assert tm_threshold <= 0.20
        elif action == "convertalis":
            assert args[args.index("--format-output") + 1] == "query,target,qtmscore,ttmscore,evalue"
            output = args[1]
            if "denovo_" in output.name:
                output.write_text("s0_A s1_A 0.25 0.50 10\n")
                return
            output.write_text("s7.pdb_A s7.pdb_A 1.2 1.2 0\ns7.pdb_A s8.pdb_A 0.65 0.25 10\n"
                              if "pool_" in output.name else "")
        else:
            assert (tool, action) == ("mmseqs", "easy-search")
            output = args[0]
            queries = query.read_text().splitlines()[::2]
            targets = target.read_text().splitlines()[::2]
            if "pool_" not in output.name:
                assert args[args.index("--exhaustive-search") + 1] == 1
                assert args[args.index("--exhaustive-search-filter") + 1] == 0
                assert args[args.index("--alignment-mode") + 1] == 3
                assert args[args.index("--max-seqs") + 1] == len(targets)
                assert args[args.index("-e") + 1] >= 1e-3
            hits = ""
            if "pool_" in output.name:
                hits = "s5\ts6\t30\t15\t0.0005\n"
            elif "denovo_mmseqs" in output.name:
                hits = "s3\ts4\t29.5\t20\t0.0001\n"
            elif "holdout_self" in output.name and cross_fold_leak:
                hits = "".join(f"{queries[0][1:]}\t{t[1:]}\t35\t20\t0.0001\n" for t in targets[1:])
            elif "holdout_train" in output.name or "denovo_train" in output.name:
                t = targets[len(purged)]
                purged.add(int(t[2:]))
                if "holdout_train" in output.name:
                    # At the narrowest prefix only the first pair reaches the E-value cutoff.
                    cutoff = 1e-3 * (len(targets) / min(config["widths"]))
                    hits = (f"{queries[0][1:]} {t[1:]} 29 20 {cutoff}\n"
                            f"{queries[0][1:]} {targets[-1][1:]} 29 20 {cutoff + 0.0001}\n")
                else:
                    hits = f"{queries[0][1:]} {t[1:]} 30 20 0.0001\n"
            elif "clean" in output.name:
                assert purged.isdisjoint(int(t[2:]) for t in targets)
            output.write_text(hits)

    monkeypatch.setattr(staging, "run", run)
    if cross_fold_leak:
        with pytest.raises(ValueError, match="Residual homology between F_struct"):
            staging.stage(config, scratch=tmp_path)
        assert not (root / "staged_datasets.json").exists()
        return

    inventory = staging.stage(config, scratch=tmp_path)
    assert inventory == read_sealed_json(root / "staged_datasets.json")
    assert inventory["M_struct_avail"] == 54 - 4 - 12 - 2
    assert inventory["largest_staged_width"] == 16
    assert "structural_singletons_M64_n1" in inventory["unstageable_cells"]
    assert read_sealed_json(root / "structural_components_diagnostics.json")["n_purged"] == 2
    info = read_sealed_json(root / "F_denovo" / "splits.json")
    assert info["n_with_structures"] == (2 if with_shield else 0)
    assert info["n_missing_structures"] == (128 if with_shield else 130)
    assert info["structural_verification_complete"] is False
    assert info["structural_screening_status"] == ("partial" if with_shield else "sequence_only")
    assert info["intra_design_struct_edges"] == int(with_shield)
    assert info["n_components"] == 129 - int(with_shield)
    assert info["n_purged_train_components"] == 1
    for seed in range(3):
        folder = root / f"seed_{seed}"
        wide = folder / "structural_singletons_M16_n1"
        with np.load(folder / "structural_singletons_M4_n1" / "train.npz") as narrow:
            bundle = load_dataset_bundle(
                wide / "train.npz", holdout_F_paths=fold_paths(wide, "F"), selection_tier="F",
                min_holdout_sequences=4, extra_holdout_F_paths={"F_denovo": fold_paths(root / "F_denovo", "F_denovo")},
            )
            assert np.array_equal(narrow["seq_ids"].astype(str), bundle.train.seq_ids[:4])
            assert bundle.train.struct_3di_flat.numel() == bundle.train.total_tokens
            assert purged.isdisjoint(map(int, bundle.train.seq_ids))
    assert all(valid_receipt(p) for p in root.rglob("*.npz"))
    calls.clear()
    assert staging.stage(config, scratch=tmp_path) == inventory
    assert not calls
    if with_shield:
        tasks = build_manifest(config)["tasks"]
        task = next(t for t in tasks if t["rung"] == "p0056k" and "eval_benchmarks" in t)
        receipt = run_capacity_scaling(task)
        assert receipt["selection_tier"] == "F" and "F_denovo" in receipt["extra_holdout_F"]
        assert set(receipt["benchmark_eval"]["overall"]) == {"megascale", "proteingym"}
        assert valid_receipt(receipt["benchmark_eval"]["sidecar_path"])
        assert analysis.analyze(config, bootstrap_draws=0)["n_receipts"] == 1


def test_foldseek_score_slack_and_invalid_hits(tmp_path):
    path = tmp_path / "edges.tsv"
    options = dict(query=[0], target=[0, 1], structural=True, same_panel=False)
    path.write_text("s0 s0 1.05 -0.01 1\ns0 s1 0.49 0.49 1\n")
    assert list(staging.read_edges(path, **options)) == [(0, 0)]
    path.write_text("s0 s1 1.06 0.49 1\n")
    with pytest.raises(ValueError, match="Invalid Foldseek TM score"):
        list(staging.read_edges(path, **options))


def test_large_target_expands_mmseqs_search_cutoff_for_narrow_prefixes(tmp_path, monkeypatch):
    config = dict(data_root=tmp_path, widths=[64, 2])
    search = staging.Search(config, None, {0: "AA"}, {}, tmp_path)

    def run(config, tool, action, query, target, output, *args):
        assert args[args.index("-e") + 1] == 2.0
        output.write_text("s0 s0 20 10 2.0\ns0 s1 20 10 2.01\ns0 s2 30 10 1.5\n")

    monkeypatch.setattr(staging, "fasta", lambda db, path, ids: path)
    monkeypatch.setattr(staging, "run", run)
    hits = search.edges("denovo_train", [0], range(4000), denovo=True, verify=True)
    assert list(hits) == [(0, 0), (0, 2)]


def test_structural_components_filter_both_scores_and_match_lengths():
    ids = list(range(120))
    mapping, diag = build_structural_components(
        ids, [(9, 8), (8, 7, 30, 40, 1), (7, 6, 2, 1e-3), (6, 5, 29, 0.1)],
        [(9, 4, 0.49, 0.5), (4, 2, 0.6, 0.1), (2, 5, 0.49, 0.49)],
    )
    assert all(mapping[i] == 2 for i in [2, 4, 6, 7, 8, 9]) and mapping[5] == 5
    assert diag["n_components"] == 115 and diag["max_component_size"] == 6
    assert (diag["n_seq_edges"], diag["n_struct_edges"], diag["n_merged_by_structure_only"]) == (3, 2, 2)
    opts = dict(fold_size=12, seed=4, excluded_components={5})
    folds, train, held, kept = select_structural_f_and_t(ids, ids, mapping, **opts)
    assert (folds, train, held, kept) == select_structural_f_and_t(ids, ids, mapping, **opts)
    assert len(held) == 36 and len(train) == len(kept) == 78 and held.isdisjoint(kept)
    assert held | kept == set(mapping.values()) - {5}
    assert all(len(f) == 12 and abs(np.mean(f) - np.mean(train)) < 5 for f in folds)
    with pytest.raises(ValueError, match="Insufficient"):
        select_structural_f_and_t(ids, ids, mapping, fold_size=39)


def test_design_components_precede_bin_packing(tmp_path):
    path = tmp_path / "designs.json.gz"
    rows = [dict(stratum="de_novo_design", wildtype="Y" * (8 + i % 5) + AA20[i // 20] + AA20[i % 20])
            for i in range(130)]
    rows.extend([rows[0], dict(rows[0], stratum="seen_pool_natural", wildtype="AAA"),
                 dict(rows[0], n_uniref50_hits=1, wildtype="CCC")])
    with gzip.open(path, "wt") as stream:
        json.dump(dict(domains=rows), stream)
    folds, meta = build_denovo_f_folds(path, seq_edges=[(2, 0)], struct_edges=[(1, 2)], n_with_structures=130)
    assert meta["n_domains"] == 130 and meta["n_components"] == 128
    assert meta["n_missing_structures"] == 0 and meta["structural_verification_complete"] is True
    assert meta["structural_screening_status"] == "complete"
    assert sorted(meta["fold_sizes"]) == [43, 43, 44]
    assert meta["intra_design_seq_edges"] == meta["intra_design_struct_edges"] == 1
    assert np.ptp(meta["mean_lengths"]) < 1
    components = set()
    for fold in folds:
        assert components.isdisjoint(fold["component_ids"])
        components.update(fold["component_ids"])
        assert np.array_equal(fold["cluster_ids"], fold["component_ids"])
        assert all(c.startswith("denovo_c") for c in fold["component_ids"])
        if "denovo_0" in fold["seq_ids"]:
            assert set(fold["seq_ids"]) >= {"denovo_1", "denovo_2"}
            assert list(fold["component_ids"]).count("denovo_c0") == 3
    with pytest.raises(ValueError, match="Insufficient"):
        build_denovo_f_folds(path, seq_edges=[(0, i) for i in range(1, 130)])
    with gzip.open(path, "wt") as stream:
        json.dump(dict(domains=[dict(rows[0], wildtype="AXX")]), stream)
    with pytest.raises(ValueError, match="AA20"):
        build_denovo_f_folds(path)


def test_small_extra_panels_retain_full_overlap_audits(tmp_path):
    def archive(start, n, *, component=None, cluster=None, duplicate=None):
        path = tmp_path / f"panel_{start}.npz"
        ids = np.arange(start, start + n)
        tokens = np.stack([ids // 400, ids // 20 % 20, ids % 20], axis=1).astype(np.uint8)
        if duplicate is not None:
            tokens[-1] = [duplicate // 400, duplicate // 20 % 20, duplicate % 20]
        components, clusters = ids.copy(), ids.copy()
        if component is not None:
            components[-1] = component
        if cluster is not None:
            clusters[-1] = cluster
        np.savez(path, tokens_flat=tokens.ravel(), cluster_ids=clusters, component_ids=components,
                 lengths=np.full(n, 3), offsets=np.arange(n + 1) * 3)
        return path

    primary = [archive(512 * i, 512) for i in range(3)]
    extra = [archive(2000 + i * 100, 43) for i in range(3)]
    opts = dict(train_path=archive(3000, 6), holdout_F_paths=primary, min_holdout_sequences=512,
                extra_holdout_F_paths={"F_denovo": extra}, max_eval_seqs_per_fold=32)
    assert load_dataset_bundle(**opts).audit["holdout_F_denovo_set2"]["pre_filter"]["sequences"] == 43
    for key, error in [("duplicate", "Sequence overlap"), ("cluster", "cluster overlap"),
                       ("component", "component overlap")]:
        archive(2200, 43, **{key: 2000})
        with pytest.raises(ValueError, match=error):
            load_dataset_bundle(**opts)
    archive(2200, 31)
    with pytest.raises(ValueError, match="32"):
        load_dataset_bundle(**opts)


def test_manifest_staging_priority_and_natural_panel_discovery(tmp_path):
    config = load_config(DENOVO_SHOWDOWN_CONFIG)
    small, largest = list(study_cells(config))[:2]
    local = tmp_path / "inventory"
    natural = local / "mmseqs_natural"
    output = tmp_path / "results"
    structural = local / DENOVO_SHOWDOWN
    for study in CLUSTERED_STUDIES:
        write_json_with_sha256(local / study / INDEX, {})
    _, initial = synced_inputs(output, local)
    inventory = {cell["name"]: {"0": 40000, "1": 40050} for cell in (small, largest)}
    inventory["largest_staged_width"] = largest["M"]
    write_json_with_sha256(structural / INDEX, inventory)
    write_json_with_sha256(structural / "F_denovo/splits.json", dict(tracks=["F_denovo"]))
    assert initial[DENOVO_SHOWDOWN] != synced_inputs(output, local)[1][DENOVO_SHOWDOWN]
    tasks = build_joint_manifest(output_root=output, checkpoint_root=tmp_path, inventory_root=local)["tasks"]
    assert len(tasks) == 2 * 2 * (11 + 12) and all(is_priority_task(t) for t in tasks)
    assert all(t["selection_tier"] == "F" and t["holdout_H_paths"] == [] for t in tasks)
    assert {t["objective"] for t in tasks} == {"ar", "mlm_15"}
    assert all(t["dataset"] == largest["name"] for t in tasks if t["rung"] == "p54p6m")
    benchmark = [t for t in tasks if "eval_benchmarks" in t]
    assert len(benchmark) == 14
    assert all(t["seed_idx"] == 0 and t["dataset"] == largest["name"] for t in benchmark)
    assert all(t["eval_benchmarks"] == {key: config[key] for key in ("megascale_path", "proteingym_path")}
               for t in benchmark)
    mm = dict(load_config(MMSEQS_CONFIG), inventory_dir=str(natural), output_root=str(output))
    name = "mmseqs_natural_M16384_n1"
    extra = tasks[0]["extra_holdout_F_paths"]
    assert Path(extra["F_denovo"][0]).parent == Path(config["data_root"]) / "F_denovo"
    assert extra == extra_f_paths(mm, {"name": name}, 0)
    staged = {name: dict.fromkeys(["0", "1", "2"], 40000)}
    natural_tasks = build_manifest(mm, inventory=staged, names=[name])["tasks"]
    assert {t["objective"] for t in natural_tasks} == {"ar", "mlm_15"}
    assert all(t["extra_holdout_F_paths"] == extra for t in natural_tasks)
    assert not (natural / "standalone_F").exists()


def test_analysis_groups_paired_seeds_before_minimum(tmp_path):
    config = load_config(DENOVO_SHOWDOWN_CONFIG)
    name = next(study_cells(config))["name"]
    root = tmp_path / DENOVO_SHOWDOWN
    for objective in config["objectives"]:
        for seed in range(2):
            for rung, p, loss in [("p0056k", 56256, [3.5, 4.1][seed]), ("p0110k", 110000, 3.7)]:
                strata = dict(seen_pool_natural=dict(rho_cal=dict(assay_mean=0.4 + seed * 0.1)),
                              de_novo_design=dict(rho_raw=dict(assay_mean=0.25)))
                row = dict(dataset=name, arch=config["arch"], objective=objective, seed_idx=seed, P_total=p,
                           D=10000, rung=rung, selection_tier="F", calibration_status="ok", L_F_cal_se=0.01,
                           L_F_cal=3.6 if objective == "ar" else 3.9, benchmark_eval=dict(by_stratum=strata),
                           extra_holdout_F=dict(F_denovo=dict(L_F_cal=loss)))
                path = root / cell_directory(name, seed) / config["arch"] / objective / f"{rung}.json"
                write_json_with_sha256(path, row)
    write_json_with_sha256(path.with_suffix(".benchmarks.json"), dict(dataset=name, sidecar_path="scores.npz"))
    report = analysis.analyze(config, root, bootstrap_draws=0)
    assert report["n_receipts"] == 8
    for key, value in (("ar", 3.6), ("mlm_15", 3.9)):
        cell, = report["objectives"][key]["cells"]
        assert cell["L_F_cal_min"] == value and cell["L_F_denovo_cal"] == 3.7
        assert cell["delta_h_denovo"] == pytest.approx(H_0 - 3.7)
        scores = cell["paired_rungs"][0]["megascale"]
        assert scores["seen_pool_natural"]["rho_cal"] == pytest.approx(0.45)
        assert scores["de_novo_design"]["rho_raw"] == 0.25
    refresh_summary(root, DENOVO_SHOWDOWN, [], tmp_path)
    assert read_sealed_json(root / "summary.json") == report
    path.write_text("{}")
    with pytest.raises(ValueError, match="invalid sealed"):
        analysis.analyze(config, root)


class _SequenceTokenizer:
    bos_token_id = 0
    eos_token_id = 2
    mask_token_id = 32
    unk_token_id = 3

    def convert_tokens_to_ids(self, aa):
        return 4 + AA20[::-1].index(aa)


class _MaskedLM(torch.nn.Module):
    """Only the masked position has informative logits. Special tokens dominate the full vocabulary."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, *, input_ids, attention_mask):
        assert not self.training
        assert attention_mask.all() and (input_ids[:, 0] == 0).all() and (input_ids[:, -1] == 2).all()
        masks = input_ids == 32
        assert (masks.sum(1) == 1).all()
        self.calls.append(input_ids.clone())
        logits = torch.zeros(*input_ids.shape, 33)
        logits[:, :, 0] = 500
        i, sites = masks.nonzero(as_tuple=True)
        logits[i, sites, 4:24] = sites[:, None] * torch.arange(19, -1, -1) / 10
        return SimpleNamespace(logits=logits)


def _clean_panel(records):
    return [dict(row, clean_seq_vs_singleton=True, clean_seq_vs_clustered=True, clean_seq_joint=True,
                 structure_checked=i != 0, clean_vs_singleton=i != 0, clean_vs_clustered=i != 0,
                 clean_joint=i != 0) for i, row in enumerate(records)]


def test_external_masked_marginals_and_aa20_pll(panels):
    model, tok = _MaskedLM(), _SequenceTokenizer()
    scores = score_external_masked_lm(model, tok, **panels, batch_tokens=12)
    assert model.training
    assert len(model.calls) == len(scores["records"]) * 2
    assert all(t.numel() == 12 for t in model.calls)
    assert torch.cat(model.calls[:2]).eq(32).nonzero()[:, 1].tolist() == [1, 2, 3, 4]
    expected = (torch.arange(1, 5)[:, None] * torch.arange(20) / 10).log_softmax(-1)
    pll = float(expected.diag().double().sum())
    assert scores["logp_raw"][0] == pytest.approx(pll)
    assert scores["logp_unigram"] == pytest.approx(-4 * math.log(20))
    assert scores["delta_logp_raw"][:4] == pytest.approx([0, 0.1, 5.1, 2.6], abs=1e-6)
    assert scores["delta_logp_raw"][-3] == pytest.approx(5.2)
    result = summarize_external_sota_payload(scores, audit=dict(records=_clean_panel(scores["records"])))
    wt = result["wt_pll"]
    row = wt["all_stratum"]["de_novo_design"]
    assert row["pll_sum"]["median"] == pytest.approx(pll)
    assert row["pll_per_res"]["mean"] == pytest.approx(pll / 4)
    assert row["score_global_per_res"]["mean"] == pytest.approx(pll / 4 + math.log(20))
    assert wt["seq_clean_subset"]["de_novo_design"]["n_total"] == 1
    assert wt["clean_seq_and_no_known_fold_hit_subset"]["de_novo_design"]["n_total"] == 1
    assert wt["strictly_clean_subset"]["de_novo_design"]["n_total"] == 0
    tok.mask_token_id = 4
    with pytest.raises(ValueError, match="AA20"):
        score_external_masked_lm(model, tok, **panels)


def test_offline_external_sota_filter_and_seals(tmp_path, monkeypatch, panels):
    import sys

    loaded = []

    def loader(cls):
        def load(path, *, local_files_only):
            assert local_files_only and path == tmp_path
            loaded.append(cls)
            return cls()
        return SimpleNamespace(from_pretrained=load)

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=loader(_SequenceTokenizer), EsmForMaskedLM=loader(_MaskedLM), EsmcForMaskedLM=loader(_MaskedLM),
    ))
    config = dict(load_config(DENOVO_SHOWDOWN_CONFIG), **panels)
    for spec in config["external_sota_models"].values():
        spec["path"] = str(tmp_path)
    study = tmp_path / "config.json"
    study.write_text(json.dumps(config))
    root = tmp_path / DENOVO_SHOWDOWN
    output = root / "external_sota"
    args = ["--study", str(study), "--device", "cpu", "--output-dir", str(root), "--models"]
    names = ["esm2_t6_8M_UR50D", "esmc_300m"]
    eval_external_sota_denovo.main([*args, *names])
    summaries = read_sealed_json(output / "summary.json")
    assert set(summaries) == set(names)
    for name in names:
        assert summaries[name] == read_sealed_json(output / f"{name}.json")
        assert load_showdown_sidecar(output / f"{name}.benchmarks.npz")["rung"] == name
    eval_external_sota_denovo.main([*args, *names])
    assert len(loaded) == 4
    (output / "esmc_300m.benchmarks.npz").write_bytes(b"interrupted")
    eval_external_sota_denovo.main([*args, *names])
    assert len(loaded) == 6 and valid_receipt(output / "esmc_300m.benchmarks.npz")
    eval_external_sota_denovo.main([*args, names[0], "--force"])
    assert len(loaded) == 8 and read_sealed_json(output / "summary.json") == summaries


def test_unified_showdown_receipts_and_audit_provenance(tmp_path, panels):
    root, mm = tmp_path / DENOVO_SHOWDOWN, tmp_path / "mmseqs_natural"
    model = build_backbone("dense_transformer", "p0056k", "ar")
    global_name = "structural_singletons_M32768_n1"
    global_payload = score_denovo_showdown(model, **panels, dataset=global_name, train_sha256="a" * 64,
                                           calibration_status="ok", winning_step=1)
    full = dict(global_payload, dataset="blind_natural_32x", train_sha256="b" * 64,
                logp_cal=global_payload["logp_cal"] + 4)
    for base, payload in ((root, global_payload), (mm / DENOVO_SHOWDOWN, full)):
        folder = base / cell_directory(payload["dataset"], 0) / payload["arch"] / "ar"
        save_showdown_sidecar(folder / "p0056k.benchmarks.npz", payload)
    receipt = {k: global_payload[k] for k in ("dataset", "arch", "objective", "rung", "P_total", "seed_idx")}
    write_json_with_sha256(root / cell_directory(global_name, 0) / receipt["arch"] / "ar/p0056k.json",
                           dict(receipt, selection_tier="F", D=120000, L_F_cal=3.5, L_F_cal_se=0.05))
    write_json_with_sha256(root / "external_sota/esmc_300m.json", dict(model="esmc_300m"))
    audit = dict(records=_clean_panel(global_payload["records"]),
                 clustered_archives={full["dataset"]: {"0": full["train_sha256"]}})
    path = tmp_path / "zero_homology_audit.json"
    write_json_with_sha256(path, audit)
    args = ["--receipts", str(root), "--bootstrap-draws", "0"]
    analysis.main(args)
    summary = read_sealed_json(root / "summary.json")
    assert summary["n_receipts"] == 1 and summary["benchmark"] == DENOVO_SHOWDOWN
    assert summary["M_global_ladders"] == summary["objectives"]
    assert summary["M_full_ladders"]["ar"][full["dataset"]][0]["rung"] == "p0056k"
    assert summary["external_sota_baselines"] == {"esmc_300m": dict(model="esmc_300m")}
    gauge = summary["paired_dual_model_gauge"]
    assert gauge["unlisted_singleton_audit"]
    pair, = gauge["pairs"]
    assert pair["audit_archive_verified"] is False
    assert "strictly_clean_subset" not in pair
    assert pair["all_stratum"]["megascale"]["de_novo_design"]["score_cluster_per_res"]["mean"] == 1
    assert pair["all_stratum"]["proteingym"]["overall"]["score_cluster_per_res"]["mean"] == 1
    with pytest.raises(ValueError, match="singleton archive"):
        analysis.main([*args, "--require-listed-singleton"])
    audit["singleton_archives"] = {global_name: {"0": "c" * 64}}
    write_json_with_sha256(path, audit)
    with pytest.raises(ValueError, match="singleton archive"):
        analysis.main(args)
    audit["singleton_archives"][global_name]["0"] = global_payload["train_sha256"]
    write_json_with_sha256(path, audit)
    analysis.main([*args, "--mmseqs-receipts", str(mm), "--require-listed-singleton"])
    verified_summary = read_sealed_json(root / "summary.json")
    assert not verified_summary["paired_dual_model_gauge"]["unlisted_singleton_audit"]
    verified_pair, = verified_summary["paired_dual_model_gauge"]["pairs"]
    assert verified_pair["audit_archive_verified"] is True
    assert verified_pair["strictly_clean_subset"]["megascale"]["de_novo_design"]["n_total"] == 0
