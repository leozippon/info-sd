"""Prequential estimator suite: corpora, disjoint mask groups, the online and block trainers, queues and analysis."""
from __future__ import annotations

import json
import math
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.infosd.architectures.spec import LN2
from src.infosd.core.io import write_json_with_sha256
from src.infosd.supply_demand.objectives import PackedSequenceStore
from src.infosd.supply_demand.spec import BOS_TOKEN_ID
from src.infosd.panmodal_arena import prequential_demand
from src.infosd.prospective_validation import prequential_estimator_suite as suite
from src.infosd.prospective_validation.demand_supply_matrix import (
    CONFIG_A_ID,
    EXPERIMENT_PREQUENTIAL_PROBE,
    PHASE_MEASUREMENT,
    ProspectiveNaturalBundle,
    ProspectiveRunSpec,
    _build_natural_run_model,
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
    planted_code_lengths,
    probe_ladder,
    run_prequential_suite_worker,
    score_mask_groups,
    stream_prefix,
    tabulate_planted_code_lengths,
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
    write_json_with_sha256(
        path,
        {
            "schema": suite.PREQUENTIAL_SUITE_QUEUE_SCHEMA,
            "experiment": EXPERIMENT_PREQUENTIAL_PROBE,
            "world_size": world_size,
            "runs": [run.to_dict() for run in runs],
        },
    )
    return path


def _write_block_receipt(
    root: Path, run: PrequentialRun, *, residues: int, sequences: int, stream: int, h_ref: float, reserved: float, unseen_fold: float
) -> None:
    """A block rung's receipt with given levels, as far as the analysis reads it."""
    score = lambda value: {"bits": value * residues, "residues": residues, "bits_per_residue": value}  # noqa: E731
    write_json_with_sha256(root / "runs" / f"{run.run_id}.json", {
        "schema": suite.PREQUENTIAL_SUITE_RUN_SCHEMA,
        "run_id": run.run_id,
        "run": run.to_dict(),
        "scale_id": run.run_spec.scale_id,
        "prefix": {"residues": residues, "sequences": sequences, "stream_residues": stream, "reserved_residues": 2_000_000},
        "unigram_entropy_bits": h_ref,
        "selected": {"global_step": 100, "epochs": 5.0, "L_H": reserved + 0.02, "Delta_cal": 0.01},
        "horizon": {"epochs_trained": 30.0, "bottomed_out": True},
        "scores_at_selected": {
            "reserved": score(reserved),
            "unseen_fold": score(unseen_fold),
            "unseen_homolog": score(reserved + 0.02),
            "train_sample": score(reserved - 0.01),
            "next_block": None if run.prefix_residues is None else score(reserved + 0.003),
        },
        "train_sample_bits_per_residue_at_last_step": reserved - 0.3,
    })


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
        assert sorted(r.run_spec.batch_size for r in subject if r.mask_passes == PROBE_MASK_GROUPS) == [preset["online_batch"], 64]
        others = [r for same in by_corpus.values() if same is not subject for r in same]
        assert {(r.run_spec.scale_id, r.lr_scale) for r in others} == {(small, 1.0)}
        if preset["natural_control"]:
            natural = subject
        # More seeds repeat the default learner's block ladders and nothing else, after every first-seed run
        seeded = [PrequentialRun.from_dict(item) for item in build_prequential_suite_queue(tmp_path / "seeded.json", stage=stage, n_seeds=3)["runs"]]
        assert seeded[: len(runs)] == runs
        default = [r for r in runs if r.estimator == ESTIMATOR_BLOCK and (r.run_spec.scale_id, r.lr_scale) == (small, 1.0)]
        replicates = seeded[len(runs) :]
        assert len(replicates) == 2 * len(default) and sorted({r.run_spec.seed for r in replicates}) == [SEED + 10, SEED + 20]
        assert {r.run_id.replace(f"seed{r.run_spec.seed}", f"seed{SEED}") for r in replicates} == {r.run_id for r in default}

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

    # One tier at two seeds: its ladder twice, the largest size and the disjoint-mask passes once
    pilot = [PrequentialRun.from_dict(item) for item in build_prequential_suite_queue(tmp_path / "pilot.json", stage="application", m_tiers=[1024], n_seeds=2)["runs"]]
    assert pilot[:17] == [r for r in blocks if r.corpus["m_superfamilies"] == 1024] and pilot[17].estimator == ESTIMATOR_ONLINE
    assert len(pilot) == 33 and {(r.run_spec.seed, r.run_spec.scale_id) for r in pilot[18:]} == {(SEED + 10, "8m"), (SEED + 10, "50m")}
    with pytest.raises(ValueError, match="not all tiers"):
        build_prequential_suite_queue(tmp_path / "none.json", stage="application", m_tiers=[1000])
    with pytest.raises(ValueError, match="m_tiers selects"):
        build_prequential_suite_queue(tmp_path / "none.json", stage="controls", m_tiers=[1024])
    with pytest.raises(ValueError, match="n_seeds"):
        build_prequential_suite_queue(tmp_path / "none.json", stage="application", n_seeds=4)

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
    assert analysis["n_runs"] == 7 and analysis["across_m"] is None and analysis["across_planted_m"] == []
    pool = next(c for c in analysis["corpora"] if c["corpus"]["kind"] == CORPUS_RANDOM_UNIGRAM)
    group = {"seeds": [SEED], "by_seed": pool["block"]["best_calibrated"]["by_seed"], "across_seeds": None}
    assert pool["block"]["best_calibrated"] == {"learners": ["27k, horizon 150"], **group} and pool["block"]["by_learner"] == {"27k, horizon 150": group}
    rows = group["by_seed"][str(SEED)]
    assert [row["prefix_residues"] for row in rows] == [receipt(run)["prefix"]["residues"] for run in ladder]
    top = rows[-1]
    # The block estimate of a pool with nothing to learn is a small share of what the training loss would read
    assert abs(top["K_reuse_bits_per_residue"]) < 0.05 and abs(top["K_reuse_bits_next_block_code"]) < 0.08 * top["prefix_residues"]
    assert top["training_loss_reading_bits"] > 0.2 * top["prefix_residues"] and top["K_individual_bits"] > 0.0
    assert top["K_family_bits"] == pytest.approx(top["K_reuse_bits"] - top["K_shared_bits"])
    levels = [row["level_bits_per_residue"]["reserved"] for row in rows]
    sizes = [row["prefix_residues"] for row in rows]
    by_hand = sizes[0] * pool["reference_level_bits_per_residue"] + sum((sizes[k + 1] - sizes[k]) * levels[k] for k in range(2)) - sizes[2] * levels[2]
    assert top["K_reuse_bits_left_sum"] == pytest.approx(by_hand, rel=1e-9, abs=1e-6)
    families = next(c for c in analysis["corpora"] if c["corpus"]["kind"] == CORPUS_PLANTED_FAMILIES)
    assert families["block"]["best_calibrated"] is None
    reference = families["reference_learner"]
    assert reference["rungs"] == [] and reference["local_slopes_by_series"] == []
    paired = {run["run_id"]: run for run in reference["online_runs"]}
    assert len(paired) == 2
    # Both runs read the whole stream, so both are judged against the same exact code
    assert {run["prefix_sequences"] for run in paired.values()} == {n_seq}
    assert len({run["exact_K_bits_sequential"] for run in paired.values()}) == 1
    one, seven = families["online"]
    assert (one["n_passes"], seven["n_passes"]) == (1, PROBE_MASK_GROUPS) and "leak" not in one
    assert seven["coded_residues"] == n_res and len(seven["mean_bits_per_coded_residue_by_pass"]) == PROBE_MASK_GROUPS
    assert (one["prefix_sequences"], seven["prefix_sequences"]) == (n_seq, n_seq)
    for run in (one, seven):
        exact = paired[run["run_id"]]
        assert exact["exact_K_bits_sequential"] > 0.0 and exact["parameter_count_value_bits"] > 0.0
        assert exact["coded_residues"] == run["coded_residues"]
        assert exact["K_hat_bits_on_coded_residues"]["above_reserved_level"] == pytest.approx(
            run["K_hat_bits_per_coded_residue"]["above_reserved_level"] * run["coded_residues"]
        )
        assert exact["fraction_of_exact_code"]["above_reserved_level"] == pytest.approx(
            exact["K_hat_bits_on_coded_residues"]["above_reserved_level"] / exact["exact_K_bits_sequential"]
        )
    assert paired[seven["run_id"]]["coded_residue_coverage_of_prefix"] == pytest.approx(1.0)
    assert paired[one["run_id"]]["coded_residue_coverage_of_prefix"] < 0.5
    leak = seven["leak"]
    assert leak["bits_per_residue_by_pass"][0] == pytest.approx(0.0, abs=1e-9) and len(leak["bits_per_residue_by_pass"]) == PROBE_MASK_GROUPS
    assert len(leak["along_passes"]) == PROBE_MASK_GROUPS * 4
    # Every pass carries a floor from two never-trained halves, so a late leak has a same-pass reference and
    # the offset it subtracts is marked as the one quantity that is extrapolated rather than re-measured
    assert leak["sample_offset_measured_in_pass"] == 0 and leak["sample_offset_extrapolated_to_later_passes"]
    floor = leak["noise_floor_bits_per_residue_by_pass"]
    assert len(floor) == PROBE_MASK_GROUPS and all(f >= 0.0 and math.isfinite(f) for f in floor)
    assert leak["leak_clears_its_own_pass_floor"] == [
        abs(v) > f for v, f in zip(leak["bits_per_residue_by_pass"], floor)
    ]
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


def test_a_preempted_block_rung_resumes_from_its_checkpoint_to_the_uninterrupted_receipt(
    tmp_path: Path, small_suite: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopped through the worker before its first evaluation and again after it has selected weights, a rung
    resumes to the receipt of a rung never stopped; its checkpoint is refused by another run and removed with the
    receipt."""
    bundle_dir = _micro_bundle(tmp_path)
    pool = {"kind": CORPUS_RANDOM_UNIGRAM, "like": NATURAL, "stream_residues": 6000, "reserved_residues": 3000, "held_out_sequences": 24, "seed": 5}
    run, other = _block(pool, 1000), _block(pool, 500)
    corpus, ctx = load_probe_corpus(pool, ProspectiveNaturalBundle(bundle_dir)), setup_distributed(device="cpu")
    whole = suite.execute_block_rung(run, tmp_path / "whole", corpus=corpus, ctx=ctx)
    assert whole["resumed_at_steps"] == [] and whole["horizon"]["steps_trained"] > 47

    out, queue = tmp_path / "out", _write_queue(tmp_path / "queue.json", [run])
    execute = suite.execute_block_rung
    monkeypatch.setattr(suite, "execute_block_rung", partial(execute, stop_after_optimizer_steps=7))
    res = run_prequential_suite_worker(queue, out, bundle_dir=bundle_dir, device="cpu")
    assert res == {"status": "preempted", "exit_code": 143, "preempted_run_id": run.run_id, "completed_run_ids": []}
    assert not list((out / "leases").glob("*.json")) and not (out / "runs" / f"{run.run_id}.json").exists()
    monkeypatch.setattr(suite, "execute_block_rung", execute)
    assert execute(run, out, corpus=corpus, ctx=ctx, stop_after_optimizer_steps=40)["global_step"] == 47
    ckpt = suite.block_checkpoint_path(out, run.run_id)
    foreign = suite.block_checkpoint_path(out, other.run_id)
    foreign.parent.mkdir(parents=True)
    foreign.write_bytes(ckpt.read_bytes())
    with pytest.raises(RuntimeError, match="was not written by"):
        execute(other, out, corpus=corpus, ctx=ctx)

    assert run_prequential_suite_worker(queue, out, bundle_dir=bundle_dir, device="cpu")["completed_run_ids"] == [run.run_id]
    resumed, never_stopped = (json.loads((root / "runs" / f"{run.run_id}.json").read_text()) for root in (out, tmp_path / "whole"))
    assert resumed["resumed_at_steps"] == [7, 47] and not ckpt.parent.exists()
    for key in ("horizon", "selected", "trajectory", "scores_at_selected", "train_sample_bits_per_residue_at_last_step"):
        assert resumed[key] == never_stopped[key], key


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

    def write(run: PrequentialRun, root: Path, offset: float = 0.0) -> None:
        m_val = int(run.corpus["m_superfamilies"])
        n = float(stream if run.prefix_residues is None else run.prefix_residues)
        bonus = {"8m": 0.0, "50m": 0.001, "125m": 0.011}[run.run_spec.scale_id]  # larger models reach a slightly lower level
        _write_block_receipt(
            root, run, residues=int(n), sequences=int(n // 250), stream=stream, h_ref=h_ref,
            reserved=level(n, m_val) - bonus + offset, unseen_fold=4.0 + 0.19 / (1.0 + n / 1.0e6),
        )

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
    best = pilot["block"]["best_calibrated"]["by_seed"][str(SEED)]
    assert [row["learner"] for row in best[-4:]] == ["50m", "50m", "125m", "125m"] and [row["learner"] for row in best[:8]] == ["8m"] * 8
    assert len(best) == 13 and best[-1]["prefix_residues"] == stream and set(pilot["block"]["by_learner"]) == {"8m"}
    sizes = [row["prefix_residues"] for row in best]
    levels = [row["level_bits_per_residue"]["reserved"] for row in best]
    direct = prequential_demand.estimate_block_prequential_demand(sizes, levels, reference_level=h_ref)["curve"]
    for row, point in zip(best, direct):
        # The estimate interpolates the level in ln n between rungs; the decodable left sum is kept beside it
        assert row["K_reuse_bits"] == pytest.approx(point["K_hat_bits_log_interpolated"]) and row["K_reuse_bits_left_sum"] == pytest.approx(point["K_hat_bits"])
        assert row["K_family_bits"] == pytest.approx(row["K_reuse_bits"] - row["K_shared_bits"])
        assert row["K_individual_bits"] == pytest.approx(0.01 * row["prefix_residues"])
        assert row["training_loss_reading_bits"] == pytest.approx((h_ref - row["level_bits_per_residue"]["reserved"] + 0.3) * row["prefix_residues"])
    # Every block charged at its literal next block's level, which sits 0.003 bits above the reserved block's here
    assert best[-1]["K_reuse_bits_next_block_code"] - best[-1]["K_reuse_bits_left_sum"] == pytest.approx(0.003 * (stream - sizes[0]))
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

    # A second seed of the pilot tier's ladder. The largest size has one seed, so the best calibrated ladder now
    # leaves it out and the spread compares like ladders; across M the first seed is read as before
    again = build_prequential_suite_queue(tmp_path / "pilot.json", stage="application", m_tiers=[1024], n_seeds=2)
    for run in map(PrequentialRun.from_dict, again["runs"]):
        if run.run_spec.seed != SEED:
            write(run, out, offset=0.002 * math.log2(run.prefix_residues or stream) / 26.0)
    seeded = analyze_prequential_suite(out, tmp_path / "seeded.json")
    best = next(c for c in seeded["corpora"] if c["corpus"]["m_superfamilies"] == 1024)["block"]["best_calibrated"]
    assert best["learners"] == ["50m", "8m"] and best["seeds"] == [SEED, SEED + 10] and len(best["across_seeds"]) == 13
    k_top = [best["by_seed"][str(seed)][-1]["K_reuse_bits"] for seed in best["seeds"]]
    spread = best["across_seeds"][-1]
    assert spread["prefix_residues"] == stream and spread["n_seeds"] == 2 and k_top[0] != k_top[1]
    assert spread["K_reuse_bits"] == {"mean": pytest.approx(np.mean(k_top)), "sd": pytest.approx(abs(k_top[0] - k_top[1]) / math.sqrt(2.0))}
    assert k_top[0] == pytest.approx(full["at_whole_stream"]["1024"]["K_reuse_bits"])
    assert seeded["across_m"]["seed"] == SEED and seeded["across_m"]["at_whole_stream"] == full["at_whole_stream"]
    assert any(line.startswith("natural, M = 1024: block estimate") and "over 2 seeds" in line for line in seeded["reading"])


def test_planted_code_is_exact_and_planted_ladders_are_read_against_it(tmp_path: Path) -> None:
    """The closed form of a planted position's code obeys the chain rule, agrees with the learner told every
    family on a sampled corpus, and stays far below the parameter count while approaching its slope. Ladders with
    that learner's own levels are read as its code, against M with the exponent of independent families."""
    by_n = {n: planted_code_lengths(0.1, n) for n in range(1, 34)}
    assert by_n[1]["code_bits"] == pytest.approx(math.log2(20.0))
    assert by_n[33]["code_bits"] == pytest.approx(math.log2(20.0) + sum(by_n[n]["level_bits_per_residue"] for n in range(1, 33)), rel=1e-9)
    assert by_n[33]["prequential_bits"] == pytest.approx(by_n[33]["code_bits"] - 33 * by_n[33]["level_bits_per_residue"])
    assert by_n[33]["entropy_floor_bits_per_residue"] < by_n[33]["level_bits_per_residue"] < by_n[1]["level_bits_per_residue"] < math.log2(20.0)
    # A uniform prior over profiles: half a bit per parameter and doubling in the limit, yet two thirds of (19/2) log2 n
    high, low = planted_code_lengths(1.0, 8192), planted_code_lengths(1.0, 4096)
    assert high["redundancy_bits"] - low["redundancy_bits"] == pytest.approx(9.5, rel=0.02)
    assert high["prequential_bits"] < high["redundancy_bits"] < 0.7 * high["parameter_count_value_bits"]
    with pytest.raises(ValueError, match="positive concentration"):
        planted_code_lengths(0.0, 4)
    table = tabulate_planted_code_lengths(tmp_path / "table.json", concentrations=[0.1], sequences_per_family=[512, 32])
    small, large = table["by_concentration"]["0.1"]
    assert (small["sequences_per_family"], large["sequences_per_family"]) == (32, 512) and "exponent_in_m_at_fixed_total_data" not in small
    # Sixteen times the families on the same data: the parameter count grows with exponent 0.79, the exact code more slowly
    exponents = large["exponent_in_m_at_fixed_total_data"]
    assert exponents["parameter_count_value_bits"] == pytest.approx(1.0 + math.log(5.0 / 9.0) / math.log(16.0))
    assert exponents["prequential_bits"] == pytest.approx(1.0 + math.log(small["prequential_bits"] / large["prequential_bits"]) / math.log(16.0))
    assert 0.5 < exponents["prequential_bits"] < exponents["redundancy_bits"] < exponents["parameter_count_value_bits"] < 1.0
    assert large["prequential_over_parameter_count"] == pytest.approx(large["prequential_bits"] / large["parameter_count_value_bits"]) and 0.3 < large["prequential_over_parameter_count"] < 0.4

    out = tmp_path / "suite"
    exact = planted_code_lengths(0.1, 128)["prequential_bits"]
    for m_val in (8, 32):
        # A large reserved block: the level it measures multiplies the whole stream
        corpus = {**PLANTED, "m_superfamilies": m_val, "sequences_per_family": 128, "reserved_sequences": 8192, "concentration": 0.1}
        stream = load_probe_corpus(corpus, None).stream
        rungs = probe_ladder(stream.total_tokens, 384)
        curve = suite._planted_exact_curve(corpus, [n // 24 for n in rungs])
        # The sampled corpus agrees with the closed form at the whole stream, where every family has about 128 sequences
        assert curve["rows"][-1]["K_bits_sequential"] == pytest.approx(m_val * 24 * exact, rel=0.1)
        assert [row["prefix_sequences"] for row in curve["rows"]] == [n // 24 for n in rungs]
        for n, row in zip(rungs, curve["rows"]):
            run = PrequentialRun(ESTIMATOR_BLOCK, corpus, _spec(f"block_m{m_val}_n{n}", m_val), None if n == rungs[-1] else n, horizon_epochs=4)
            _write_block_receipt(
                out, run, residues=n, sequences=n // 24, stream=stream.total_tokens, h_ref=suite._unigram_entropy_bits(stream),
                reserved=row["level_bits_per_residue"], unseen_fold=math.log2(20.0),
            )
    analysis = analyze_prequential_suite(out, tmp_path / "analysis.json")
    (against_m,) = analysis["across_planted_m"]
    assert against_m["m_tiers"] == [8, 32] and (against_m["sequences_per_family"], against_m["concentration"]) == (128, 0.1)
    for m_val in (8, 32):
        top = against_m["at_whole_stream"][str(m_val)]
        assert top["K_reuse_bits"] == pytest.approx(top["reference_K_bits"]) and top["K_reuse_bits_sd"] is None and top["n_seeds"] == 1
        # The ladder's integral is close to the exact code, and both are far below the parameter count
        assert top["reference_K_bits"] == pytest.approx(top["reference_K_bits_sequential"], rel=0.15)
        assert top["reference_K_bits_sequential"] < 0.4 * top["parameter_count_value_bits"]
    assert against_m["exponent_in_m"]["K_reuse_bits"] == pytest.approx(against_m["exponent_in_m"]["reference_K_bits"])
    assert against_m["exponent_in_m"]["reference_K_bits_sequential"] == pytest.approx(1.0, abs=0.1) and against_m["exponent_in_m"]["parameter_count_value_bits"] == pytest.approx(1.0)
    assert any(line.startswith("Planted families at 128 sequences each") for line in analysis["reading"])
    assert any("is not the reference for it" in line for line in analysis["reading"])


def test_a_family_balanced_planted_stream_puts_every_prefix_at_an_exact_depth() -> None:
    """A global shuffle leaves a prefix's depth scattered: a family can be missing from one prefix and tripled in
    another, and even the whole stream departs from the nominal count. Rounds of a freshly shuffled family order
    make every prefix of k M sequences hold each family exactly k times, so a cell's depth is exact and matches a
    curated cell's. Descriptors that do not ask for it are untouched."""
    base = {**PLANTED, "m_superfamilies": 8, "sequences_per_family": 12, "reserved_sequences": 32, "concentration": 0.1}
    m_val, rounds = 8, 12
    balanced = load_probe_corpus({**base, "stream_order": suite.PLANTED_ORDER_FAMILY_BALANCED}, None)
    shuffled = load_probe_corpus(base, None)
    assert balanced.stream.n_sequences == shuffled.stream.n_sequences == m_val * rounds
    for k in range(1, rounds + 1):
        assert np.bincount(balanced.stream_family[: k * m_val], minlength=m_val).tolist() == [k] * m_val
    # The reserved block is balanced too, so its level weights every family equally
    assert np.bincount(balanced.reserved_family, minlength=m_val).tolist() == [4] * m_val
    # A global shuffle scatters both a prefix's depth and the whole stream's
    first = np.bincount(shuffled.stream_family[:m_val], minlength=m_val)
    assert first.min() == 0 and first.max() > 1
    assert np.bincount(shuffled.stream_family, minlength=m_val).tolist() != [rounds] * m_val

    # A balanced corpus is a different corpus, so it is named as one and cannot collide with a shuffled run
    balanced_descriptor = {**base, "stream_order": suite.PLANTED_ORDER_FAMILY_BALANCED}
    assert suite._corpus_tag(balanced_descriptor) == f"{suite._corpus_tag(base)}_{suite.PLANTED_ORDER_FAMILY_BALANCED}"
    assert "exact depth" in suite._corpus_label(balanced_descriptor)
    # An order that does not exist fails rather than falling back to a shuffle
    with pytest.raises(ValueError, match="Unknown planted stream order"):
        load_probe_corpus({**base, "stream_order": "nested"}, None)


def test_an_estimator_series_is_read_against_the_exact_code_at_its_own_prefixes() -> None:
    """Every series that reaches more than one prefix is given its slope in log2 depth beside the exact code's
    between the same two prefixes, with the parameters per position each slope implies. A series that returns the
    exact code tracks it exactly, and a fixed share of it tracks a fixed share. The exact code's own slope implies
    far fewer parameters than were planted, which is why it, and not the planted count, is the reference."""
    corpus = {**PLANTED, "m_superfamilies": 8, "sequences_per_family": 128, "reserved_sequences": 2048, "concentration": 0.1}
    length, m_val = int(corpus["length"]), int(corpus["m_superfamilies"])
    prefixes = [128, 512, 1024]
    curve = suite._planted_exact_curve(corpus, prefixes)
    exact = {int(row["prefix_sequences"]): float(row["K_bits_sequential"]) for row in curve["rows"]}
    assert [row["sequences_per_family"] for row in curve["rows"]] == [16.0, 64.0, 128.0]

    def reading(prefix: int, bits: float, *, passes: int = 1) -> dict[str, Any]:
        coded = prefix * length
        return {
            "run_id": f"online_n{prefix}_p{passes}",
            "n_passes": passes,
            "scale_id": "27k",
            "global_batch_sequences": 8,
            "seed": SEED,
            "prefix_sequences": prefix,
            "coded_residues": coded,
            "coded_residue_coverage_of_prefix": 1.0,
            "K_hat_bits_per_coded_residue": {"above_reserved_level": bits / coded},
        }

    runs = [reading(n, exact[n]) for n in prefixes] + [reading(n, 0.4 * exact[n], passes=7) for n in prefixes]
    reference = suite._planted_reference(corpus, None, runs)
    assert reference["rungs"] == [] and reference["slope_reference_note"] == suite.PLANTED_SLOPE_REFERENCE_NOTE
    by_id = {run["run_id"]: run for run in reference["online_runs"]}
    assert len(by_id) == 6
    for n in prefixes:
        assert by_id[f"online_n{n}_p1"]["fraction_of_exact_code"]["above_reserved_level"] == pytest.approx(1.0)
        assert by_id[f"online_n{n}_p7"]["fraction_of_exact_code"]["above_reserved_level"] == pytest.approx(0.4)

    series = {group["label"]: group for group in reference["local_slopes_by_series"]}
    assert len(series) == 2
    for label, group in series.items():
        share = 1.0 if "1 pass" in label else 0.4
        assert [pair["from_prefix_sequences"] for pair in group["slopes"]] == prefixes[:-1]
        assert [pair["to_prefix_sequences"] for pair in group["slopes"]] == prefixes[1:]
        for pair in group["slopes"]:
            assert pair["slope_fraction_of_exact"] == pytest.approx(share)
            assert pair["implied_parameters_per_position"] == pytest.approx(share * pair["exact_implied_parameters_per_position"])
            # Parameters per position implied by a slope: 2 dK / dlog2 n, over the M L positions it is spread across
            assert pair["exact_implied_parameters_per_position"] == pytest.approx(
                2.0 * pair["exact_bits_per_log2_depth"] / (m_val * length)
            )
            assert 0.0 < pair["exact_implied_parameters_per_position"] < 0.75 * (suite.VOCAB_AA - 1)

    # One prefix is not a slope, and a series cannot slope between a prefix and itself
    assert suite._planted_reference(corpus, None, [reading(512, exact[512])])["local_slopes_by_series"] == []
    with pytest.raises(RuntimeError, match="repeats or reverses"):
        suite._slope_pairs([(128, 1.0), (128, 2.0)], exact, float(m_val * length))


def test_keyed_payload_content_is_exact_and_its_reachability_differs_by_objective() -> None:
    """A keyed payload's content and exact code are closed forms: the code is the term-by-term sequential cost and
    falls to the content `K L log2 A` as the prior flattens out. Its reachability is the share of payload positions
    an objective both scores and can address, which differs about sevenfold between `ar` and the masked objectives."""
    keys, payload, alphabet = 64, 32, suite.VOCAB_AA
    for sequences in (1, 2, 8, 128):
        for concentration in (1.0e-6, 1.0e-2, 0.1):
            exact = suite.keyed_payload_code_lengths(keys, payload, sequences, concentration=concentration)
            direct = sum(math.log2((j + alphabet * concentration) / (j + concentration)) for j in range(sequences))
            assert exact["code_bits"] == pytest.approx(keys * payload * direct, rel=1.0e-12)
            assert exact["content_bits"] == pytest.approx(keys * payload * math.log2(alphabet))
            # The first observation of a payload residue costs log2 A whatever the prior and the rest only ever
            # less, so the code sits at the content for one sequence per key and strictly above it for more
            assert exact["code_over_content"] >= 1.0 - 1.0e-12
            assert (exact["code_over_content"] > 1.0 + 1.0e-12) is (sequences > 1)
            assert exact["first_observation_bits_per_residue"] == math.log2(alphabet)
            assert exact["payload_residues_in_corpus"] == keys * payload * sequences
    # A flat enough prior makes the exact code the content itself, which is the ceiling on what a model can store
    assert suite.keyed_payload_code_lengths(keys, payload, 64)["code_over_content"] == pytest.approx(1.0, abs=1.0e-4)
    # More sequences per key cost more to code but add no content: the map is the same size
    many = suite.keyed_payload_code_lengths(keys, payload, 1024, concentration=0.1)
    few = suite.keyed_payload_code_lengths(keys, payload, 8, concentration=0.1)
    assert many["code_bits"] > few["code_bits"] and many["content_bits"] == few["content_bits"]
    assert many["level_bits_per_residue"] < few["level_bits_per_residue"]

    shares = suite.keyed_payload_reachability(4, 4)
    assert sorted(shares) == sorted(suite.OBJECTIVES)
    assert shares["ar"]["scored_addressable_share"] == 1.0 and shares["ar"]["passes_to_match_ar"] == 1.0
    assert shares["mlm_15"]["scored_addressable_share"] == pytest.approx(0.15 * shares["mlm_15"]["key_readable"])
    # A masked objective reaches far less of the payload per pass, so passes, not steps, are what must be equalized
    assert shares["mlm_15"]["passes_to_match_ar"] == pytest.approx(7.03, abs=0.01)
    assert shares["mdm"]["passes_to_match_ar"] == pytest.approx(11.71, abs=0.01)
    # The all-ratio integral in closed form, against its value for a single one-residue key
    assert suite.keyed_payload_reachability(1, 1)["mdm"]["scored_addressable_share"] == pytest.approx(1.0 / 6.0)
    assert shares["mdm"]["training_objective"] == suite.TRAINING_OBJECTIVE["mdm"]
    for digits, copies in ((0, 1), (1, 0)):
        with pytest.raises(ValueError, match="at least one digit and one copy"):
            suite.keyed_payload_reachability(digits, copies)

    # Supply against capacity: a slope of 1 is the only regime in which bits per parameter is a supply
    content = suite.keyed_payload_code_lengths(1 << 16, 128, 8)["content_bits"]
    capacities = [5.0e4, 5.0e5, 5.0e6, 3.5e7]
    tracking = suite.supply_slope(capacities, [0.2 * p for p in capacities], content)
    assert tracking["slope"] == pytest.approx(1.0) and tracking["verdict"] == "capacity_bound"
    assert tracking["bits_per_parameter_range"] == [pytest.approx(0.2), pytest.approx(0.2)]
    # Bits per parameter that fall by `drop` across the ladder, as they do on natural data, are not a supply:
    # the slope is 1 - ln(drop) / ln(span), well below 1, and nothing here is near the content
    drop, span = 20.0, capacities[-1] / capacities[0]
    expected = 1.0 - math.log(drop) / math.log(span)
    falling = suite.supply_slope(capacities, [0.2 * capacities[0] * (p / capacities[0]) ** expected for p in capacities], content)
    assert falling["slope"] == pytest.approx(expected, abs=1.0e-9) and falling["verdict"] == "horizon_or_data_bound"
    lo, hi = falling["bits_per_parameter_range"]
    assert lo == pytest.approx(0.2 / drop) and hi == pytest.approx(0.2)
    # A capacity that has taken the corpus whole measures the corpus, not itself
    assert suite.supply_slope(capacities, [0.95 * content] * 4, content)["verdict"] == "content_bound"
    with pytest.raises(ValueError, match="at least two capacities"):
        suite.supply_slope([1.0e6], [1.0e5], content)
    with pytest.raises(ValueError, match="positive capacities"):
        suite.supply_slope(capacities, [0.0, 1.0, 2.0, 3.0], content)


def test_keyed_payload_corpus_is_one_uniform_payload_addressed_by_a_key_the_sequence_carries() -> None:
    """With `key_digits` and `key_copies` the planted corpus becomes a keyed payload: every profile is a point
    mass, so a key owns one payload, every sequence carries that key in front in full and in every copy, trained
    and unseen keys never collide, and the payload content is the closed form `K L log2 A`."""
    keys, payload, digits, copies, reserved = 40, 12, 2, 3, 8
    descriptor = {
        "kind": suite.CORPUS_PLANTED_FAMILIES, "m_superfamilies": keys, "length": payload,
        "sequences_per_family": 6, "reserved_sequences": reserved, "held_out_sequences": 20,
        "unseen_fold_families": 5, "concentration": suite.KEYED_PAYLOAD_CONCENTRATION,
        "key_digits": digits, "key_copies": copies, "seed": 20261209,
    }
    corpus = suite.load_probe_corpus(descriptor, None)
    width = digits * copies + payload
    assert int(corpus.stream.lengths[0]) == width

    rows = corpus.stream.tokens_flat.reshape(-1, width)
    families = corpus.stream_family
    # The key is the family index in base-A digits, and every copy of it is the same block
    assert np.array_equal(rows[:, : digits * copies], suite._key_block(families, digits, copies))
    for copy in range(1, copies):
        assert np.array_equal(rows[:, :digits], rows[:, copy * digits : (copy + 1) * digits])
    # One payload per key, and payloads of different keys differ: incompressible across keys, free within one
    payloads = {}
    for row, family in zip(rows, families):
        stored = payloads.setdefault(int(family), row[digits * copies :])
        assert np.array_equal(stored, row[digits * copies :])
    assert len(payloads) == keys and len(np.unique(np.stack(list(payloads.values())), axis=0)) == keys

    def key_ids(store: Any) -> set[int]:
        block = store.tokens_flat.reshape(-1, width)[:, :digits].astype(np.int64)
        return {int(v) for v in block @ (suite.VOCAB_AA ** np.arange(digits - 1, -1, -1, dtype=np.int64))}

    trained = {int(f) for f in np.unique(families)}
    # A model may have stored a trained key's payload; an unseen key's payload it cannot know
    assert key_ids(corpus.unseen_homolog) <= trained
    assert not (key_ids(corpus.unseen_fold) & trained)
    assert suite.keyed_payload_code_lengths(keys, payload, 6)["content_bits"] == pytest.approx(
        keys * payload * math.log2(suite.VOCAB_AA)
    )
    # A Dirichlet profile and no key block is the corpus the suite already had
    plain = suite.load_probe_corpus({**descriptor, "key_digits": 0, "key_copies": 0, "concentration": 0.1}, None)
    assert int(plain.stream.lengths[0]) == payload
    for digits_val, copies_val in ((2, 0), (0, 3)):
        with pytest.raises(ValueError, match="needs both key_digits and key_copies"):
            suite.load_probe_corpus({**descriptor, "key_digits": digits_val, "key_copies": copies_val}, None)
    with pytest.raises(ValueError, match="cannot be told apart"):
        suite.load_probe_corpus({**descriptor, "key_digits": 1, "m_superfamilies": suite.VOCAB_AA + 1}, None)


class _KeyedPayloadStub(torch.nn.Module):
    """A model that returns the payload a key addresses, from the key or only from an intact payload prefix.

    `mode` is "key" for a model that has stored the map, "uniform" for one that has stored nothing, and "prefix"
    for one that answers only when it is shown the true payload residues before the position it is coding, which
    is what the filler readout is there to catch.
    """

    def __init__(self, payloads: dict[int, np.ndarray], key_digits: int, key_residues: int, mode: str) -> None:
        super().__init__()
        self.payloads, self.digits, self.key, self.mode = payloads, key_digits, key_residues, mode

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, right_padded: bool = True) -> torch.Tensor:
        out = torch.zeros(input_ids.shape[0], input_ids.shape[1], suite.VOCAB_AA)
        if self.mode == "uniform":
            return out
        offset = 1 if int(input_ids[0, 0]) == BOS_TOKEN_ID else 0
        for b in range(input_ids.shape[0]):
            digits = [int(input_ids[b, offset + i]) for i in range(self.digits)]
            key = sum(d * suite.VOCAB_AA ** (self.digits - 1 - i) for i, d in enumerate(digits))
            payload = self.payloads.get(key)
            if payload is None:
                continue
            for j, symbol in enumerate(payload):
                at = self.key + j
                if at >= input_ids.shape[1]:
                    break
                if self.mode == "prefix":
                    shown = input_ids[b, self.key + offset : at + offset].tolist()
                    if shown != [int(s) for s in payload[:j]]:
                        continue
                out[b, at, int(symbol)] = 40.0
        return out


def test_keyed_payload_readout_codes_the_payload_under_every_order_each_objective_can_express() -> None:
    """A model that has stored the map codes the payload at nil bits under every order and every objective, and one
    that has stored nothing at log2 A; `ar` has no random order to be read under, because causal attention fixes
    it to one. The filler readout reads nil for a model that answers from the key and the whole payload for one
    that answers only from the prefix it was shown."""
    keys, payload, digits, copies = 24, 6, 2, 2
    descriptor = {
        "kind": suite.CORPUS_PLANTED_FAMILIES, "m_superfamilies": keys, "length": payload,
        "sequences_per_family": 4, "reserved_sequences": 4, "held_out_sequences": 12,
        "unseen_fold_families": 4, "concentration": suite.KEYED_PAYLOAD_CONCENTRATION,
        "key_digits": digits, "key_copies": copies, "seed": 20261209,
    }
    corpus = suite.load_probe_corpus(descriptor, None)
    key_residues = digits * copies
    powers = suite.VOCAB_AA ** np.arange(digits - 1, -1, -1, dtype=np.int64)
    payloads = {
        int(row[:digits] @ powers): row[key_residues:] for row in suite._fixed_width_rows(corpus.stream)
    }
    assert len(payloads) == keys
    uniform_bits = math.log2(suite.VOCAB_AA)
    device = torch.device("cpu")

    for objective in suite.OBJECTIVES:
        canon = suite.TRAINING_OBJECTIVE[objective]
        read = partial(
            suite.read_keyed_payload_codes,
            store=corpus.unseen_homolog,
            key_residues=key_residues,
            objective=canon,
            device=device,
        )
        stored = read(_KeyedPayloadStub(payloads, digits, key_residues, "key"))
        empty = read(_KeyedPayloadStub(payloads, digits, key_residues, "uniform"))
        assert stored["objective"] == canon and stored["payload_residues"] == payload
        assert stored["payload_residues_total"] == payload * int(corpus.unseen_homolog.lengths.size)
        # The one order all three can express, so the three are compared under one code
        assert stored["left_to_right"]["bits_per_payload_residue"] == pytest.approx(0.0, abs=1.0e-9)
        assert empty["left_to_right"]["bits_per_payload_residue"] == pytest.approx(uniform_bits)
        # Only a masked objective can condition on an arbitrary subset, so only it has a random-order reading
        if canon == "ar":
            assert stored["random_order"] is None and empty["random_order"] is None
        else:
            assert stored["random_order"]["bits_per_payload_residue"] == pytest.approx(0.0, abs=1.0e-9)
            assert empty["random_order"]["bits_per_payload_residue"] == pytest.approx(uniform_bits)
        # A model that answers from the key owes the prefix nothing; the control says so in bits
        assert stored["prefix_information_bits"] == pytest.approx(0.0, abs=1.0e-9)
        assert empty["prefix_information_bits"] == pytest.approx(0.0, abs=1.0e-9)
        # A model that answers only from the prefix it was shown is caught by the same control
        leaning = read(_KeyedPayloadStub(payloads, digits, key_residues, "prefix"))
        assert leaning["left_to_right"]["bits_per_payload_residue"] == pytest.approx(0.0, abs=1.0e-9)
        assert leaning["filler_prefix"]["bits_per_payload_residue"] > 0.5 * uniform_bits
        assert leaning["prefix_information_bits"] > 0.0

    # A filler drawn from the corpus's own seed is the corpus's own payload table, which would withhold nothing
    # and read nil for every model; the readout refuses that rather than reporting a control it does not have
    with pytest.raises(RuntimeError, match="reproduces a payload of this corpus"):
        suite.read_keyed_payload_codes(
            _KeyedPayloadStub(payloads, digits, key_residues, "uniform"),
            corpus.unseen_homolog,
            key_residues=key_residues,
            objective="mlm_15",
            device=device,
            filler_seed=int(descriptor["seed"]),
        )
    assert suite.KEYED_PAYLOAD_FILLER_SEED != descriptor["seed"]

    # A readout needs one sequence width, and says so rather than reshaping whatever it was handed
    ragged = PackedSequenceStore(
        tokens_flat=np.zeros(key_residues + payload + 3, dtype=np.uint8),
        offsets=np.array([0, key_residues + payload, key_residues + payload + 3], dtype=np.int64),
        lengths=np.array([key_residues + payload, 3], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="one sequence width"):
        suite.read_keyed_payload_codes(
            _KeyedPayloadStub(payloads, digits, key_residues, "uniform"),
            ragged,
            key_residues=key_residues,
            objective="mlm_15",
            device=device,
        )


def test_the_final_pass_leak_records_both_refuted_mechanisms(monkeypatch: pytest.MonkeyPatch) -> None:
    """The leak's shape has no mechanism, and the two obvious ones are refuted, not untested.

    One is refuted by the measurement (cumulative exposure predicts a monotone trend and there is none) and one
    by the sampler (the mask groups are a permutation modulo the group count, so they partition exactly and
    cannot over-subscribe, whatever the group count). Both clauses are load-bearing: each forecloses a cheap
    explanation that would otherwise be reached for, and the second also forecloses a cheap *fix*, since the
    schedule it would correct is not defective. The note must not claim a mechanism it does not have.
    """
    note = suite.FINAL_PASS_LEAK_IS_UNEXPLAINED_NOTE
    assert "The mechanism is not known" in note
    assert "do not grow" in note
    assert "exactly disjoint and exactly exhaustive at any count" in note
    assert "nothing overflows" in note
    assert "a shape with no mechanism" in note

    # The sampler's own behaviour, which is what makes the second refutation a fact about this code, at the
    # shipped count and at others: exhaustiveness is structural in the modulo, not a coincidence of seven
    n_res, padded = 101, 128
    for groups in (2, suite.PROBE_MASK_GROUPS, 11):
        monkeypatch.setattr(suite, "PROBE_MASK_GROUPS", groups)
        ids = suite.mask_group_ids(np.array([n_res]), np.array([5]), padded)
        assert ids.shape == (1, padded)
        assert np.all(ids[0, n_res:] == -1), "padding belongs to no group"
        coded = ids[0, :n_res]
        assert set(coded.tolist()) == set(range(groups)), "every group is used"
        sizes = np.bincount(coded, minlength=groups)
        assert int(sizes.sum()) == n_res, "the groups are exhaustive, so a full set of passes codes every residue"
        assert int(sizes.max() - sizes.min()) <= 1, "and equal up to one residue, so the per-pass rate is 1/groups"


def test_a_receipt_without_the_reserved_half_levels_is_read_without_a_floor() -> None:
    """A leak from a receipt written before the floor existed is read, and says so, rather than refused.

    The runs that diagnosed the mask schedule carry no reserved-half level, and they are the evidence for what
    the schedule does; a reader that refused them would erase the record that justified looking. So the floor
    is absent with a reason, the comparison that needs it is null, and nothing is silently filled in.
    """
    leak = np.array([0.0, 0.001, 0.0188])
    full = {"evaluations": [{"pass": i, "reserved_half_level_bits": [1.0, 1.0 + 0.002 * i]} for i in range(3)]}
    out = suite._leak_noise_floor(full, leak)
    assert out["noise_floor_bits_per_residue_by_pass"] == pytest.approx([0.0, 0.002, 0.004])
    assert out["leak_clears_its_own_pass_floor"] == [False, False, True]

    for evaluations in ([], [{"pass": 0, "reserved_half_level_bits": [1.0, 1.0]}]):
        out = suite._leak_noise_floor({"evaluations": evaluations}, leak)
        assert out["noise_floor_bits_per_residue_by_pass"] is None
        assert out["leak_clears_its_own_pass_floor"] is None
        assert f"for {len(evaluations)} of 3 passes" in out["noise_floor_unavailable_because"]
