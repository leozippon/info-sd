"""Prequential estimator suite: corpora, disjoint mask groups, the online and block trainers, queues and analysis."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.infosd.architectures.spec import LN2
from src.infosd.panmodal_arena import prequential_demand
from src.infosd.prospective_validation import prequential_estimator_suite as suite
from src.infosd.prospective_validation.demand_supply_matrix import (
    CONFIG_A_ID,
    EXPERIMENT_PREQUENTIAL_PROBE,
    PHASE_MEASUREMENT,
    ProspectiveNaturalBundle,
    ProspectiveRunSpec,
    _build_natural_run_model,
    atomic_write_canonical_infosd_json,
)
from src.infosd.prospective_validation.prequential_demand_probe import PROBE_LR_SCHEDULE, probe_step_log_dir
from src.infosd.prospective_validation.prequential_estimator_suite import (
    CORPUS_NATURAL,
    CORPUS_PLANTED_FAMILIES,
    CORPUS_RANDOM_UNIGRAM,
    ESTIMATOR_BLOCK,
    ESTIMATOR_ONLINE,
    PROBE_MASK_GROUPS,
    PrequentialRun,
    analyze_prequential_suite,
    build_prequential_suite_queue,
    load_probe_corpus,
    mask_group_ids,
    probe_ladder,
    run_prequential_suite_worker,
    score_mask_groups,
    stream_prefix,
)
from src.infosd.supply_demand.training import setup_distributed
from tests.prospective_validation.test_prequential_demand_probe import _micro_bundle

SEED = 20261209
PLANTED = {
    "kind": CORPUS_PLANTED_FAMILIES,
    "m_superfamilies": 4,
    "sequences_per_family": 24,
    "reserved_sequences": 24,
    "held_out_sequences": 24,
    "unseen_fold_families": 4,
    "length": 24,
    "concentration": 0.3,
    "seed": 3,
}
NATURAL = {"kind": CORPUS_NATURAL, "m_superfamilies": 6, "reserved_residues": 1500, "seed": 5}


def _spec(run_id: str, m_val: int, batch: int = 8) -> ProspectiveRunSpec:
    return ProspectiveRunSpec(
        run_id=run_id,
        experiment=EXPERIMENT_PREQUENTIAL_PROBE,
        phase=PHASE_MEASUREMENT,
        config_id=CONFIG_A_ID,
        scale_id="27k",
        target_p_total=27_000,
        m_superfamilies=m_val,
        target_d_tokens=10_000,
        epochs=1,
        target_realized_tokens=10_000,
        seed=SEED,
        max_seq_len=192,
        batch_size=batch,
        lr_schedule=PROBE_LR_SCHEDULE,
        precision="fp32",
        eval_draws=2,
    )


def _block(corpus: dict[str, Any], prefix: int | None, **kw: Any) -> PrequentialRun:
    tag = f"{corpus['kind']}_{'all' if prefix is None else prefix}" + "".join(f"_{k}{v}" for k, v in sorted(kw.items()))
    return PrequentialRun(ESTIMATOR_BLOCK, corpus, _spec(f"block_{tag}", suite._corpus_m(corpus)), prefix, **{"horizon_epochs": 4, **kw})


def _online(corpus: dict[str, Any], prefix: int | None, passes: int, batch: int = 4) -> PrequentialRun:
    run_id = f"online_{corpus['kind']}_{passes}pass"
    return PrequentialRun(ESTIMATOR_ONLINE, corpus, _spec(run_id, suite._corpus_m(corpus), batch), prefix, mask_passes=passes)


def _write_queue(path: Path, runs: list[PrequentialRun], *, world_size: int = 1) -> Path:
    atomic_write_canonical_infosd_json(
        path,
        {
            "schema": suite.PREQUENTIAL_SUITE_QUEUE_SCHEMA,
            "experiment": EXPERIMENT_PREQUENTIAL_PROBE,
            "world_size": world_size,
            "runs": [run.to_dict() for run in runs],
        },
    )
    return path


@pytest.fixture
def small_suite(monkeypatch: pytest.MonkeyPatch) -> None:
    """The suite's sample sizes and training lengths at a scale that trains in seconds on a CPU."""
    for name, value in {
        "PROBE_TRAIN_SAMPLE_SEQUENCES": 16,
        "PROBE_BLOCK_WARMUP_STEPS": 5,
        "PROBE_BLOCK_MIN_EVAL_STEPS": 25,
        "PROBE_BLOCK_MIN_PATIENCE_STEPS": 30,
        "PROBE_BLOCK_MIN_HORIZON_STEPS": 60,
    }.items():
        monkeypatch.setattr(suite, name, value)


def test_suite_queues_hold_the_controls_and_the_ladder_of_every_tier(tmp_path: Path) -> None:
    """Both control stages cover the random pool, the planted families and one corpus across learners, the
    natural pilot tier on GPUs and the middle planted corpus on a CPU; the application has a ladder up to the
    whole stream on every M tier of the design, the pilot tier first, with the largest size only where asked;
    the committed demand predictions are read, not touched."""
    as_key = lambda corpus: json.dumps(corpus, sort_keys=True)  # noqa: E731
    natural: list[PrequentialRun] = []
    for stage, world_size in (("controls", 8), ("cpu_controls", 1)):
        preset = suite.PROBE_CONTROL_SCALES[stage]
        small, second = preset["sizes"]
        controls = build_prequential_suite_queue(tmp_path / f"{stage}.json", stage=stage)
        runs = [PrequentialRun.from_dict(item) for item in controls["runs"]]
        assert [run.to_dict() for run in runs] == controls["runs"] and controls["world_size"] == world_size
        assert len({run.run_id for run in runs}) == len(runs) == controls["n_runs"]
        by_corpus = {key: [r for r in runs if as_key(r.corpus) == key] for key in {as_key(r.corpus) for r in runs}}
        kinds = sorted(json.loads(key)["kind"] for key in by_corpus)
        assert kinds == sorted([CORPUS_RANDOM_UNIGRAM, *[CORPUS_PLANTED_FAMILIES] * 3, *[CORPUS_NATURAL] * preset["natural_control"]])
        for key, same in by_corpus.items():
            corpus = json.loads(key)
            assert {r.mask_passes for r in same if r.estimator == ESTIMATOR_ONLINE} == {1, PROBE_MASK_GROUPS}
            rungs = sorted({r.prefix_residues for r in same if r.estimator == ESTIMATOR_BLOCK and r.prefix_residues is not None})
            assert rungs[0] == preset["ladder_min_residues"] and all(b == 2 * a for a, b in zip(rungs, rungs[1:]))
            # The random pool's rungs train far longer than the others, to show what their training loss would read
            pool = corpus["kind"] == CORPUS_RANDOM_UNIGRAM
            assert {r.horizon_epochs for r in same if r.estimator == ESTIMATOR_BLOCK} == {
                suite.PROBE_CONTROL_OVERTRAINED_EPOCHS if pool else suite.PROBE_BLOCK_HORIZON_EPOCHS
            }
            if pool:
                assert corpus["like"]["kind"] == (CORPUS_NATURAL if preset["natural_control"] else CORPUS_PLANTED_FAMILIES)
        planted_m = sorted(json.loads(key)["m_superfamilies"] for key in by_corpus if json.loads(key)["kind"] == CORPUS_PLANTED_FAMILIES)
        assert planted_m == list(preset["planted_m"])
        # Learners are compared on one corpus: two sizes, three learning rates, four single-pass batches
        subject_kind, subject_m = (CORPUS_NATURAL, suite.PROBE_PILOT_M) if preset["natural_control"] else (CORPUS_PLANTED_FAMILIES, planted_m[1])
        subject = next(same for key, same in by_corpus.items() if (json.loads(key)["kind"], json.loads(key).get("m_superfamilies")) == (subject_kind, subject_m))
        assert {(r.run_spec.scale_id, r.lr_scale) for r in subject if r.estimator == ESTIMATOR_BLOCK} == {(small, 1.0), (second, 1.0), (small, 0.5), (small, 2.0)}
        assert sorted(r.run_spec.batch_size for r in subject if r.estimator == ESTIMATOR_ONLINE and r.mask_passes == 1) == [1, 4, 16, 64]
        assert sorted(r.run_spec.batch_size for r in subject if r.mask_passes == PROBE_MASK_GROUPS) == [4, 64]
        others = [r for same in by_corpus.values() if same is not subject for r in same]
        assert {(r.run_spec.scale_id, r.lr_scale) for r in others} == {(small, 1.0)}
        if preset["natural_control"]:
            natural = subject

    application = build_prequential_suite_queue(tmp_path / "application.json", stage="application")
    app = [PrequentialRun.from_dict(item) for item in application["runs"]]
    blocks = [r for r in app if r.estimator == ESTIMATOR_BLOCK]
    assert [r.corpus["m_superfamilies"] for r in blocks][0] == suite.PROBE_PILOT_M
    assert {r.corpus["m_superfamilies"] for r in blocks} == {512, 1024, 2048, 4096, 8192}
    for m_val in (512, 1024, 2048, 4096, 8192):
        tier = [r for r in blocks if r.corpus["m_superfamilies"] == m_val]
        assert sum(r.prefix_residues is None for r in tier if r.run_spec.scale_id == "50m") == 1
        assert sum(r.run_spec.scale_id == "125m" for r in tier) == (2 if m_val == suite.PROBE_PILOT_M else 0)
        # Two sizes share two rungs
        shared = {r.prefix_residues for r in tier if r.run_spec.scale_id == "8m"} & {r.prefix_residues for r in tier if r.run_spec.scale_id == "50m"}
        assert len(shared) == 2
    assert [(r.corpus["m_superfamilies"], r.mask_passes, r.prefix_residues) for r in app if r.estimator == ESTIMATOR_ONLINE] == [
        (m, PROBE_MASK_GROUPS, None) for m in (1024, 512, 2048, 4096, 8192)
    ]
    # The natural control is the foot of the pilot tier's ladder
    control_ids = {r.run_id for r in natural if r.estimator == ESTIMATOR_BLOCK and r.lr_scale == 1.0 and r.run_spec.scale_id == "8m"}
    assert control_ids <= {r.run_id for r in blocks}

    everywhere = build_prequential_suite_queue(tmp_path / "large.json", stage="application", large_size_m_tiers=(512, 8192), horizon_epochs=60)
    large = [PrequentialRun.from_dict(item) for item in everywhere["runs"]]
    assert {r.corpus["m_superfamilies"] for r in large if r.run_spec.scale_id == "125m"} == {512, 8192}
    assert all("_horizon60_" in r.run_id and r.horizon_epochs == 60 for r in large if r.estimator == ESTIMATOR_BLOCK)
    assert not {r.run_id for r in large} & {r.run_id for r in blocks}

    with pytest.raises(ValueError, match="Unknown stage"):
        build_prequential_suite_queue(tmp_path / "none.json", stage="pilot")
    spec = _spec("x", 4)
    for bad in (
        {"estimator": ESTIMATOR_ONLINE, "lr_scale": 2.0},
        {"estimator": ESTIMATOR_ONLINE, "horizon_epochs": 3},
        {"estimator": ESTIMATOR_BLOCK},
        {"estimator": ESTIMATOR_BLOCK, "horizon_epochs": 3, "mask_passes": PROBE_MASK_GROUPS},
        {"estimator": ESTIMATOR_ONLINE, "mask_passes": 3},
        {"estimator": "offline"},
    ):
        with pytest.raises(ValueError):
            PrequentialRun(corpus=PLANTED, run_spec=spec, **bad)
    with pytest.raises(ValueError, match="Unknown corpus"):
        PrequentialRun(ESTIMATOR_ONLINE, {"kind": "shuffled"}, spec)
    with pytest.raises(ValueError, match="at least"):
        probe_ladder(suite.PROBE_LADDER_MIN_RESIDUES)
    assert probe_ladder(12_000, 1000) == [1000, 2000, 4000, 8000, 12_000] and probe_ladder(11_999, 1000) == [1000, 2000, 4000, 11_999]


def test_corpora_reserve_the_end_of_a_seeded_order_and_mask_groups_code_every_residue_once(tmp_path: Path, small_suite: None) -> None:
    bundle = ProspectiveNaturalBundle(_micro_bundle(tmp_path))
    base = bundle.load_tier_stores(6)["train"]
    descriptor = NATURAL
    natural = load_probe_corpus(descriptor, bundle)
    again = load_probe_corpus(descriptor, bundle)
    assert np.array_equal(natural.stream.tokens_flat, again.stream.tokens_flat) and np.array_equal(natural.reserved.lengths, again.reserved.lengths)
    # Stream and reserved block are the tier's training sequences, each once, in an order that is not the file's
    as_text = lambda store: [store.get_sequence(i) for i in range(store.n_sequences)]  # noqa: E731
    assert sorted(as_text(natural.stream) + as_text(natural.reserved)) == sorted(as_text(base))
    assert as_text(natural.stream) != as_text(base)[: natural.stream.n_sequences]
    assert 1500 <= natural.reserved.total_tokens < 1500 + int(base.lengths.max())
    assert as_text(load_probe_corpus({**descriptor, "seed": 6}, bundle).stream) != as_text(natural.stream)
    with pytest.raises(ValueError, match="leaves no stream"):
        load_probe_corpus({**descriptor, "reserved_residues": 10**7}, bundle)
    with pytest.raises(ValueError, match="needs the natural bundle"):
        load_probe_corpus(descriptor, None)

    # A prefix is the head of the stream, whole sequences only
    prefix = stream_prefix(natural.stream, 2000)
    assert as_text(prefix) == as_text(natural.stream)[: prefix.n_sequences]
    assert prefix.total_tokens <= 2000 < prefix.total_tokens + int(natural.stream.lengths[prefix.n_sequences])
    assert stream_prefix(natural.stream, None) is natural.stream and stream_prefix(natural.stream, 1).n_sequences == 1

    # A random pool takes the lengths and residue frequencies of another corpus's stream, natural or planted
    pool_descriptor = {"kind": CORPUS_RANDOM_UNIGRAM, "like": NATURAL, "stream_residues": 40_000, "reserved_residues": 4000, "held_out_sequences": 24, "seed": 5}
    random_pool = load_probe_corpus(pool_descriptor, bundle)
    source = natural.stream
    assert random_pool.stream.total_tokens == pytest.approx(40_000, rel=0.1) and set(random_pool.stream.lengths.tolist()) <= set(source.lengths.tolist())
    frequencies = np.bincount(source.tokens_flat, minlength=20) / source.total_tokens
    assert np.abs(np.bincount(random_pool.stream.tokens_flat, minlength=20) / random_pool.stream.total_tokens - frequencies).max() < 0.01
    assert random_pool.unseen_homolog.n_sequences == random_pool.unseen_fold.n_sequences == 24
    like_planted = load_probe_corpus({**pool_descriptor, "like": PLANTED, "stream_residues": 2400, "reserved_residues": 480}, None)
    assert set(like_planted.stream.lengths.tolist()) == {24} and like_planted.reserved.total_tokens == 480

    planted = load_probe_corpus(PLANTED, None)
    assert planted.stream.n_sequences == 4 * 24 and planted.reserved.n_sequences == 24 and set(planted.stream.lengths.tolist()) == {24}
    assert planted.unseen_homolog.n_sequences == planted.unseen_fold.n_sequences == 24
    assert np.bincount(planted.stream_family, minlength=4).min() >= 15 and planted.profiles.shape == (4, 24, 20)
    # A family's sequences follow its profiles: the commonest residue of a position is the profile's mode far more often than chance
    tokens = planted.stream.tokens_flat.reshape(-1, 24)
    assert np.mean(tokens == planted.profiles[planted.stream_family].argmax(axis=-1)) > 0.2

    # Mask groups: a partition of every sequence into groups of equal size up to one, fixed by the sequence's index
    lengths = natural.stream.lengths[:5]
    groups = mask_group_ids(lengths, np.arange(5), int(lengths.max()) + 3)
    for row, n_res in zip(groups, lengths.tolist()):
        counts = np.bincount(row[:n_res], minlength=PROBE_MASK_GROUPS)
        assert set(row[n_res:].tolist()) == {-1} and counts.sum() == n_res and counts.max() - counts.min() <= 1
    assert np.array_equal(groups[3, : lengths[3]], mask_group_ids(lengths[3:4], np.asarray([3]), int(lengths[3]))[0])
    assert not np.array_equal(groups[3, :40], groups[4, :40])

    ctx = setup_distributed(device="cpu")
    torch.manual_seed(0)
    model, _, _ = _build_natural_run_model(_spec("scoring", 6), natural.stream, tokenizer=None, device=ctx.device)
    kw = {"batch_size": 8, "precision": "fp32"}
    whole = score_mask_groups(model, natural.reserved, ctx, **kw)
    assert whole["residues"] == natural.reserved.total_tokens and model.training
    parts = [score_mask_groups(model, natural.reserved, ctx, groups=(g,), **kw) for g in range(PROBE_MASK_GROUPS)]
    assert sum(p["residues"] for p in parts) == whole["residues"] and sum(p["bits"] for p in parts) == pytest.approx(whole["bits"], rel=1e-9)
    # An untrained model pays about log2(20) bits on every residue
    assert whole["bits_per_residue"] == pytest.approx(math.log2(20), abs=0.15)
    subset = score_mask_groups(model, natural.reserved, ctx, indices=np.asarray([2, 0]), **kw)
    assert subset["residues"] == int(natural.reserved.lengths[[0, 2]].sum())
    # The score of a group is the cross-entropy of that group's residues with the group hidden
    seq = torch.from_numpy(natural.reserved.get_tokens(0).astype(np.int64))[None]
    hidden = torch.from_numpy(mask_group_ids(natural.reserved.lengths[:1], np.asarray([0]), seq.shape[1])) == 2
    model.eval()
    with torch.no_grad():
        logits = model(torch.where(hidden, 21, seq), torch.ones_like(seq, dtype=torch.bool), right_padded=True)
    direct = float(torch.nn.functional.cross_entropy(logits[hidden].double(), seq[hidden], reduction="sum")) / LN2
    assert score_mask_groups(model, natural.reserved, ctx, groups=(2,), indices=np.asarray([0]), **kw)["bits"] == pytest.approx(direct, rel=1e-6)


def test_suite_runs_code_unseen_sequences_and_the_block_estimate_ignores_memorization(tmp_path: Path, small_suite: None) -> None:
    """End to end on a CPU: a ladder on a random pool, trained far past its optimum, and the two online
    estimators on planted families, through the worker and the analysis."""
    bundle_dir = _micro_bundle(tmp_path)
    random_pool = {"kind": CORPUS_RANDOM_UNIGRAM, "like": NATURAL, "stream_residues": 6000, "reserved_residues": 3000, "held_out_sequences": 24, "seed": 5}
    ladder = [_block(random_pool, n, horizon_epochs=150) for n in (500, 1000, 2000)]
    whole = _block(PLANTED, None)
    natural = _block(NATURAL, 2000)
    single, several = _online(PLANTED, None, 1), _online(PLANTED, None, PROBE_MASK_GROUPS)
    queue = _write_queue(tmp_path / "queue.json", [*ladder, whole, natural, single, several])
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="world size 8"):
        run_prequential_suite_worker(_write_queue(tmp_path / "eight.json", ladder, world_size=8), out, bundle_dir=bundle_dir, device="cpu")
    with pytest.raises(ValueError, match="needs the natural bundle"):
        run_prequential_suite_worker(queue, tmp_path / "no_bundle", max_runs=1, device="cpu")
    res = run_prequential_suite_worker(queue, out, bundle_dir=bundle_dir, device="cpu")
    assert res["completed_run_ids"] == [r.run_id for r in (*ladder, whole, natural, single, several)]
    with pytest.raises(ValueError, match="at least 8 steps per pass"):
        suite.execute_online_run(
            _online(PLANTED, 400, PROBE_MASK_GROUPS, batch=8), tmp_path / "short", corpus=load_probe_corpus(PLANTED, None), ctx=setup_distributed(device="cpu")
        )
    assert run_prequential_suite_worker(queue, out, bundle_dir=bundle_dir, device="cpu")["completed_run_ids"] == []
    receipt = lambda run: json.loads((out / "runs" / f"{run.run_id}.json").read_text())  # noqa: E731

    corpus = load_probe_corpus(random_pool, ProspectiveNaturalBundle(bundle_dir))
    for run in ladder:
        rec = receipt(run)
        prefix = stream_prefix(corpus.stream, run.prefix_residues)
        horizon, scores = rec["horizon"], rec["scores_at_selected"]
        assert rec["prefix"] == {
            "residues": prefix.total_tokens,
            "sequences": prefix.n_sequences,
            "stream_residues": corpus.stream.total_tokens,
            "reserved_residues": corpus.reserved.total_tokens,
        }
        # Trained to the horizon, selected where the unseen-homolog loss was lowest
        assert horizon["steps_trained"] == horizon["horizon_steps"] == max(60, 150 * horizon["steps_per_epoch"])
        assert rec["selected"]["L_H"] == min(p["L_H"] for p in rec["trajectory"]) and rec["trajectory"][-1]["global_step"] == horizon["steps_trained"]
        assert horizon["bottomed_out"] == (horizon["steps_trained"] - horizon["last_improvement_step"] >= horizon["patience_steps"])
        assert scores["reserved"]["residues"] == corpus.reserved.total_tokens
        # The literal next block: the stream's sequences right after the prefix, as many residues as the prefix holds
        following = stream_prefix(corpus.stream, 2 * prefix.total_tokens)
        assert 0 < prefix.total_tokens - scores["next_block"]["residues"] < int(corpus.stream.lengths.max())
        assert scores["next_block"]["residues"] <= following.total_tokens - prefix.total_tokens
        # Nothing can be learned beyond the residue frequencies: unseen sequences cost the unigram entropy, while
        # the last weights have memorized the prefix
        assert scores["reserved"]["bits_per_residue"] == pytest.approx(rec["unigram_entropy_bits"], abs=0.05)
        assert scores["next_block"]["bits_per_residue"] == pytest.approx(rec["unigram_entropy_bits"], abs=0.08)
        assert rec["train_sample_bits_per_residue_at_last_step"] < scores["reserved"]["bits_per_residue"] - 0.2
    rec = receipt(whole)
    assert rec["scores_at_selected"]["next_block"] is None and rec["horizon"]["steps_trained"] == 60 > 4 * rec["horizon"]["steps_per_epoch"]
    # The calibration guardrail constrains the optimum on natural corpora only
    assert rec["calibration_guardrail_bits"] is None and receipt(ladder[0])["calibration_guardrail_bits"] is None
    rec = receipt(natural)
    assert rec["calibration_guardrail_bits"] == 0.25 >= rec["selected"]["Delta_cal"]
    assert rec["selected"]["L_H"] == min(p["L_H"] for p in rec["trajectory"] if p["Delta_cal"] <= 0.25)

    planted = load_probe_corpus(PLANTED, None)
    n_seq, n_res = planted.stream.n_sequences, planted.stream.total_tokens
    rec = receipt(several)
    stream = rec["stream"]
    assert stream["n_passes"] == PROBE_MASK_GROUPS and stream["steps_per_pass"] == n_seq // 4 and stream["n_steps"] == PROBE_MASK_GROUPS * n_seq // 4
    # Every residue is coded exactly once over the passes, and every sequence is an input in every pass
    assert stream["coded_tokens"] == n_res and stream["realized_tokens_seen"] == PROBE_MASK_GROUPS * n_res
    log = prequential_demand.read_step_log(probe_step_log_dir(out), several.run_id)
    assert log.n_steps == stream["n_steps"] and np.array_equal(log.steps["sampler_epoch"], np.repeat(np.arange(PROBE_MASK_GROUPS), n_seq // 4))
    assert int(log.steps["seq_doc_coded_tokens"].sum()) == n_res
    by_pass = {g: [e for e in rec["evaluations"] if e["pass"] == g] for g in range(PROBE_MASK_GROUPS)}
    assert all(len(evals) == len(by_pass[0]) and evals[-1]["step_in_pass"] == stream["steps_per_pass"] for evals in by_pass.values())
    for evals in by_pass.values():
        # The not-yet-coded sample is scored until the pass reaches it, not after
        assert [e["not_yet_coded_level_bits"] is not None for e in evals] == [e["step_in_pass"] < stream["not_yet_coded_from_step_in_pass"] for e in evals]
    # While both samples are unseen, the first pass measures their offset on every mask group
    (baseline,) = [e for e in rec["evaluations"] if "sample_offset_bits_by_group" in e]
    assert (baseline["pass"], baseline["step_in_pass"]) == (0, stream["not_yet_coded_from_step_in_pass"] - 1)
    assert len(baseline["sample_offset_bits_by_group"]) == PROBE_MASK_GROUPS
    assert baseline["sample_offset_bits_by_group"][0] == pytest.approx(baseline["reserved_level_bits"] - baseline["not_yet_coded_level_bits"], abs=1e-9)
    assert rec["evaluations"][-1]["reserved_block"]["residues"] == planted.reserved.total_tokens
    rec = receipt(single)
    assert rec["stream"]["n_passes"] == 1 and rec["stream"]["realized_tokens_seen"] == n_res
    assert rec["stream"]["coded_tokens"] == n_seq * round(0.15 * 24) and not any("reserved_level_bits" in e for e in rec["evaluations"])
    assert rec["evaluations"][-1]["reserved_block"]["residues"] == planted.reserved.total_tokens

    analysis = analyze_prequential_suite(out, tmp_path / "analysis.json")
    assert analysis["n_runs"] == 7 and analysis["across_m"] is None
    pool = next(c for c in analysis["corpora"] if c["corpus"]["kind"] == CORPUS_RANDOM_UNIGRAM)
    rows = pool["block"]["best_calibrated"]
    assert [row["prefix_residues"] for row in rows] == [receipt(run)["prefix"]["residues"] for run in ladder]
    assert pool["block"]["by_learner"] == {"27k, horizon 150": rows}
    top = rows[-1]
    # The block estimate of a pool with nothing to learn is a small share of what the training loss would read
    assert abs(top["K_reuse_bits_per_residue"]) < 0.05 and abs(top["K_reuse_bits_next_block_code"]) < 0.08 * top["prefix_residues"]
    assert top["training_loss_reading_bits"] > 0.2 * top["prefix_residues"] and top["K_individual_bits"] > 0.0
    assert top["K_family_bits"] == pytest.approx(top["K_reuse_bits"] - top["K_shared_bits"])
    levels = [row["level_bits_per_residue"]["reserved"] for row in rows]
    sizes = [row["prefix_residues"] for row in rows]
    by_hand = sizes[0] * pool["reference_level_bits_per_residue"] + sum((sizes[k + 1] - sizes[k]) * levels[k] for k in range(2)) - sizes[2] * levels[2]
    assert top["K_reuse_bits"] == pytest.approx(by_hand, rel=1e-9, abs=1e-6)
    families = next(c for c in analysis["corpora"] if c["corpus"]["kind"] == CORPUS_PLANTED_FAMILIES)
    assert families["block"]["best_calibrated"] is None and "reference_learner" not in families
    one, seven = families["online"]
    assert (one["n_passes"], seven["n_passes"]) == (1, PROBE_MASK_GROUPS) and "leak" not in one
    assert seven["coded_residues"] == n_res and len(seven["mean_bits_per_coded_residue_by_pass"]) == PROBE_MASK_GROUPS
    leak = seven["leak"]
    assert leak["bits_per_residue_by_pass"][0] == pytest.approx(0.0, abs=1e-9) and len(leak["bits_per_residue_by_pass"]) == PROBE_MASK_GROUPS
    assert len(leak["along_passes"]) == PROBE_MASK_GROUPS * 4
    k = seven["K_hat_bits_per_coded_residue"]
    assert k["above_reserved_level"] == pytest.approx(seven["mean_bits_per_coded_residue"] - seven["reserved_level_bits"])
    # Every pass codes a seventh of the residues up to rounding, so the correction is the mean leak over the passes
    assert k["above_reserved_level_leak_corrected"] - k["above_reserved_level"] == pytest.approx(np.mean(leak["bits_per_residue_by_pass"]), abs=0.02)
    assert any("random pool" in line for line in analysis["reading"]) and analysis["reading"][-1] == suite.SUITE_MEASUREMENT_NOTE
    # A tampered step log is refused
    log_file = probe_step_log_dir(out) / receipt(several)["step_log"]["file"]
    log_file.write_text(log_file.read_text().replace('"global_step": 1,', '"global_step": 1, ', 1))
    with pytest.raises(RuntimeError, match="not the one its receipt records"):
        analyze_prequential_suite(out, tmp_path / "tampered.json")


def test_suite_analysis_reads_demand_against_m_at_the_whole_stream_and_at_equal_data_per_superfamily(tmp_path: Path) -> None:
    """Receipts of the application queue with planted levels: independent superfamilies whose level depends on
    the data per superfamily only. At the whole stream the estimate then grows more slowly than M, because the
    data per superfamily shrinks; at equal data per superfamily it grows like M. Across M every rung uses the
    learners run on all tiers, so the largest size of the pilot tier stays out of the comparison."""
    h_ref, stream = 4.19, 62_000_000
    queue = build_prequential_suite_queue(tmp_path / "application.json", stage="application")
    runs = [r for r in map(PrequentialRun.from_dict, queue["runs"]) if r.estimator == ESTIMATOR_BLOCK]

    def level(n: float, m_val: int) -> float:
        return 3.8 + (h_ref - 3.8) / (1.0 + n / (2000.0 * m_val))

    def write(run: PrequentialRun, root: Path) -> None:
        m_val, scale = int(run.corpus["m_superfamilies"]), run.run_spec.scale_id
        n = float(stream if run.prefix_residues is None else run.prefix_residues)
        bonus = {"8m": 0.0, "50m": 0.001, "125m": 0.011}[scale]  # larger models reach a slightly lower level
        reserved = level(n, m_val) - bonus
        score = lambda value: {"bits": value * n, "residues": int(n), "bits_per_residue": value}  # noqa: E731
        atomic_write_canonical_infosd_json(root / "runs" / f"{run.run_id}.json", {
            "schema": suite.PREQUENTIAL_SUITE_RUN_SCHEMA,
            "run_id": run.run_id,
            "run": run.to_dict(),
            "scale_id": scale,
            "prefix": {"residues": int(n), "sequences": int(n // 250), "stream_residues": stream, "reserved_residues": 2_000_000},
            "unigram_entropy_bits": h_ref,
            "selected": {"global_step": 100, "epochs": 5.0, "L_H": reserved + 0.02, "Delta_cal": 0.01},
            "horizon": {"epochs_trained": 30.0, "bottomed_out": True},
            "scores_at_selected": {
                "reserved": score(reserved),
                "unseen_fold": score(4.0 + 0.19 / (1.0 + n / 1.0e6)),
                "unseen_homolog": score(reserved + 0.02),
                "train_sample": score(reserved - 0.01),
                "next_block": None if run.prefix_residues is None else score(reserved + 0.003),
            },
            "train_sample_bits_per_residue_at_last_step": reserved - 0.3,
        })

    out = tmp_path / "suite"
    for run in runs:
        # The largest tier's whole-stream rung is still running
        if not (run.corpus["m_superfamilies"] == 8192 and run.prefix_residues is None):
            write(run, out)
    analysis = analyze_prequential_suite(out, tmp_path / "analysis.json", m_full=[57285.0])
    across = analysis["across_m"]
    assert across["m_tiers"] == [512, 1024, 2048, 4096] and across["learners_common_to_every_tier"] == ["50m", "8m"]

    # Per corpus the best calibrated learner of every rung; the pilot tier's top two rungs are the largest size's
    pilot = next(c for c in analysis["corpora"] if c["corpus"]["m_superfamilies"] == 1024)
    best = pilot["block"]["best_calibrated"]
    assert [row["learner"] for row in best[-4:]] == ["50m", "50m", "125m", "125m"] and [row["learner"] for row in best[:8]] == ["8m"] * 8
    assert len(best) == 13 and best[-1]["prefix_residues"] == stream and set(pilot["block"]["by_learner"]) == {"8m"}
    sizes = [row["prefix_residues"] for row in best]
    levels = [row["level_bits_per_residue"]["reserved"] for row in best]
    direct = prequential_demand.estimate_block_prequential_demand(sizes, levels, reference_level=h_ref)["curve"]
    for row, point in zip(best, direct):
        assert row["K_reuse_bits"] == pytest.approx(point["K_hat_bits"]) and row["K_reuse_bits_log_interpolated"] == pytest.approx(point["K_hat_bits_log_interpolated"])
        assert row["K_family_bits"] == pytest.approx(row["K_reuse_bits"] - row["K_shared_bits"])
        assert row["K_individual_bits"] == pytest.approx(0.01 * row["prefix_residues"])
        assert row["training_loss_reading_bits"] == pytest.approx((h_ref - row["level_bits_per_residue"]["reserved"] + 0.3) * row["prefix_residues"])
    # Every block charged at its literal next block's level, which sits 0.003 bits above the reserved block's here
    assert best[-1]["K_reuse_bits_next_block_code"] - best[-1]["K_reuse_bits"] == pytest.approx(0.003 * (stream - sizes[0]))
    # Across M the pilot tier is read with the learners every tier has
    top = across["at_whole_stream"]["1024"]
    assert top["K_reuse_bits"] < best[-1]["K_reuse_bits"] and top["prefix_residues"] == stream
    assert top["growth_over_last_rung"] == pytest.approx(list(top["K_reuse_bits_by_prefix_residues"].values())[-1] / list(top["K_reuse_bits_by_prefix_residues"].values())[-2] - 1.0)

    # Whole stream: data per superfamily falls as 1/M, so the estimate grows more slowly than the superfamilies do
    whole = across["exponent_in_m_at_whole_stream"]["K_reuse_bits"]
    fixed = across["at_fixed_residues_per_superfamily"]
    # Equal data per superfamily: the most at which every tier has a rung, and there independent superfamilies add up
    assert fixed["residues_per_superfamily"] == pytest.approx(8000.0)
    assert {m: row["prefix_residues"] for m, row in fixed["by_m"].items()} == {"512": 4_096_000, "1024": 8_192_000, "2048": 16_384_000, "4096": 32_768_000}
    assert fixed["exponent_in_m"]["K_reuse_bits"] == pytest.approx(1.0, abs=0.03) and 0.3 < whole < 0.9
    assert any("At equal data per superfamily (8,000 residues each), from M = 512 to M = 4096" in line for line in analysis["reading"])

    # The laws are fitted through the calibration tiers and checked where a check tier has been measured
    exact = across["fits"]["K_reuse_bits"]["three_parameter"]
    assert across["fit_m_tiers"] == [512, 1024, 2048] and exact["identified"] is False and "interval95" not in exact
    for m_val in (512, 1024, 2048):
        predicted = exact["K_shared_bits"] + exact["A_bits"] * m_val ** exact["alpha"]
        assert predicted == pytest.approx(across["at_whole_stream"][str(m_val)]["K_reuse_bits"], rel=1e-9)
    assert exact["check"]["4096"]["measured_bits"] == pytest.approx(across["at_whole_stream"]["4096"]["K_reuse_bits"])
    assert "measured_bits" not in exact["check"]["8192"] and exact["check"]["8192"]["predicted_bits"] > exact["check"]["4096"]["predicted_bits"]
    assert exact["at_m_full"]["57285"]["predicted_bits"] > exact["check"]["8192"]["predicted_bits"]

    # With every tier complete the comparison is at the largest tier's data per superfamily that all tiers reach
    write(next(r for r in runs if r.corpus["m_superfamilies"] == 8192 and r.prefix_residues is None), out)
    full = analyze_prequential_suite(out, tmp_path / "full.json")["across_m"]
    assert full["m_tiers"] == [512, 1024, 2048, 4096, 8192] and full["at_fixed_residues_per_superfamily"]["residues_per_superfamily"] == pytest.approx(4000.0)
    assert full["at_fixed_residues_per_superfamily"]["exponent_in_m"]["K_reuse_bits"] == pytest.approx(1.0, abs=0.03)
    assert full["fits"]["K_reuse_bits"]["three_parameter"]["check"]["8192"]["measured_bits"] == pytest.approx(full["at_whole_stream"]["8192"]["K_reuse_bits"])
