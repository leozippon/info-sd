"""Native likelihood scoring, paired gauges and train-only homology screens."""

import gzip
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_crossfit_and_trainer import _task

from scripts.capacity_scaling import audit_denovo_zero_homology, eval_denovo_showdown
from scripts.capacity_scaling.audit_denovo_zero_homology import (
    query_db_structures,
    training_archives,
)
from src.infosd.capacity_scaling import trainer
from src.infosd.capacity_scaling.backbones import build_backbone
from src.infosd.capacity_scaling.data import load_archive
from src.infosd.capacity_scaling.denovo_showdown import (
    _auc,
    analyze_denovo_showdown,
    audit_zero_homology,
    domain_sequence_hit,
    load_benchmarks,
    load_showdown_sidecar,
    save_showdown_sidecar,
    score_denovo_showdown,
    showdown_scores,
    summarize_showdown,
)
from src.infosd.capacity_scaling.explicit_priors import fit_h1_unigram_prior
from src.infosd.capacity_scaling.staging import write_archive
from src.infosd.capacity_scaling.study import read_sealed_json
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
        model.set_base_prior(fit_h1_unigram_prior(load_archive(_task(tmp_path)["train_path"])))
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
