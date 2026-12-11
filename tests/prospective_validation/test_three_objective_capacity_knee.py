"""CPU tests of the three-objective capacity knee: corpus, objective readouts, resume, queue and knee estimators."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts.prospective_validation.run_three_objective_capacity_knee import main as cli_main
from src.infosd.architectures.spec import AA20, LOG2_20, MASK_TOKEN_ID
from src.infosd.prospective_validation import three_objective_capacity_knee as knee
from src.infosd.prospective_validation.demand_supply_matrix import (
    BUNDLE_SCHEMA,
    CONFIG_A_ID,
    CONFIG_B_ID,
    PUBLISHED_SIZING_REL_PATH,
    SUPPLY_REFERENCE_PROTOCOL,
    ProspectiveNaturalBundle,
    evaluate_logits_at_fixed_temperature,
    evaluate_unified_three_tier_readout,
)
from src.infosd.supply_demand.corpus import AnnotatedSequence, load_packed_split_npz, save_packed_split_npz
from src.infosd.supply_demand.objectives import PackedSequenceStore, compute_objective_loss, prepare_objective_batch

M_TIER = 6
LARGER_TIER = 8  # a second corpus: the six superfamilies of `M_TIER` and two more
TINY_SCALE = "p20000"


def _pool_point(epoch: int, step: int, c_tot: float, c_core: float, *, pool_tokens: int = 3_200_000, p_total: float = 2.0e6) -> dict:
    """A random-pool readout carrying what one carries: storage in bits, and the loss it was read from.

    `memorized_bits` and `H_t` are kept consistent with `c_tot_t` rather than stubbed, so no fixture can assert
    a storage comparison that the loss behind it would contradict.
    """
    memorized = c_tot * p_total
    return {
        "epoch": epoch,
        "global_step": step,
        "c_tot_t": c_tot,
        "c_core_t": c_core,
        "L_T": 4.0,
        "memorized_bits": memorized,
        "H_ref": LOG2_20,
        "H_t": LOG2_20 - memorized / pool_tokens,
    }


def _random_sequence(rng: np.random.Generator, low: int, high: int) -> str:
    return "".join(rng.choice(np.asarray(list(AA20)), size=int(rng.integers(low, high))).tolist())


def _source_bundle(root: Path, seed: int = 7) -> Path:
    """A fixed-D demand bundle in miniature: two nested tiers of superfamilies, held-out homologs and two unseen folds."""
    rng = np.random.default_rng(seed)
    splits = root / "source_bundle" / "splits"
    train: list[list[AnnotatedSequence]] = []
    homolog: list[list[AnnotatedSequence]] = []
    for fam in range(LARGER_TIER):
        topology = f"{fam % 3 + 1}.{10 * (fam + 1)}.{10 * (fam + 2)}"
        records = [
            AnnotatedSequence(f"tr_{fam}_{i}", _random_sequence(rng, 30, 60), f"{topology}.{fam + 5}", topology)
            for i in range(30 + 10 * fam)
        ]
        homolog.append(records[:3])
        train.append(records[3:])
    fold = [
        AnnotatedSequence(f"uf_{i}", _random_sequence(rng, 30, 60), f"9.90.{10 * (i % 2 + 1)}.1", f"9.90.{10 * (i % 2 + 1)}")
        for i in range(16)
    ]
    for m in (M_TIER, LARGER_TIER):
        tier_train = [rec for records in train[:m] for rec in records]
        save_packed_split_npz(splits / f"train_M{m}.npz", tier_train)
        save_packed_split_npz(splits / f"eval_train_M{m}.npz", tier_train[:12])
        save_packed_split_npz(splits / f"eval_unseen_homolog_M{m}.npz", [rec for records in homolog[:m] for rec in records])
    save_packed_split_npz(splits / "eval_unseen_fold.npz", fold)
    knee.write_json_with_sha256(
        root / "source_bundle" / "bundle_manifest.json",
        {"schema": BUNDLE_SCHEMA, "seed": int(seed), "target_d_tokens": sum(len(r.sequence) for records in train[:M_TIER] for r in records)},
    )
    return root / "source_bundle"


def _probe_panel(root: Path, train_sequence: str) -> Path:
    """An unseen-fold 3D panel with one domain per leak route (seen topology, seen sequence) to be filtered."""
    rng = np.random.default_rng(11)
    panel = root / "panel"
    panel.mkdir(parents=True)
    entries, arrays = [], {}
    cases = [(f"8.80.{10 * (i % 4 + 1)}", None) for i in range(8)] + [("1.10.20", None), ("8.80.90", train_sequence)]
    for i, (topology, forced) in enumerate(cases):
        seq = forced if forced is not None else _random_sequence(rng, 40, 56)
        entries.append({"domain_id": f"dom{i}", "sequence": seq, "cath_superfamily": f"{topology}.7", "cath_topology": topology})
        arrays[f"cb_dom{i}"] = np.cumsum(rng.normal(scale=2.2, size=(len(seq), 3)), axis=0).astype(np.float32)
        arrays[f"mask_dom{i}"] = np.ones(len(seq), dtype=np.bool_)
    np.savez_compressed(panel / knee.PROBE_PANEL_NPZ, **arrays)
    (panel / knee.PROBE_PANEL_META).write_text(json.dumps({"domains": entries}), encoding="utf-8")
    return panel


@pytest.fixture()
def compact_bundle(tmp_path: Path) -> ProspectiveNaturalBundle:
    source = _source_bundle(tmp_path)
    src_store, _ = load_packed_split_npz(source / "splits" / f"train_M{M_TIER}.npz")
    manifest = knee.subsample_demand_bundle(
        source,
        tmp_path / "compact_bundle",
        m_tiers=[M_TIER, LARGER_TIER],
        target_d_tokens=src_store.total_tokens // 3,
        seed=5,
        n_train_eval=12,
        probe_panel_dir=_probe_panel(tmp_path, src_store.get_sequence(0)),
    )
    assert manifest["probe_panel"]["dropped"] == {"sequence_in_training_set": 1, "topology_in_training_set": 1}
    return ProspectiveNaturalBundle(tmp_path / "compact_bundle")


def _spec(objective: str, **overrides: object) -> knee.KneeRunSpec:
    fields: dict = dict(
        run_id=f"knee_m{M_TIER}_{objective}_tiny_seed3",
        wave="core",
        corpus=knee.CORPUS_NATURAL,
        objective=objective,
        scale_id=TINY_SCALE,
        target_p_total=20_000,
        seed=3,
        epochs=3,
        trajectory_epochs=(1, 3),
        world_size=1,
        global_batch_size=16,
        warmup_steps=4,
        m_superfamilies=M_TIER,
        precision="fp32",
        eval_draws=4,
    )
    fields.update(overrides)
    return knee.KneeRunSpec(**fields)


def test_subsample_keeps_every_superfamily_and_the_held_out_sets(tmp_path: Path, compact_bundle: ProspectiveNaturalBundle) -> None:
    source = tmp_path / "source_bundle" / "splits"
    tier = compact_bundle.manifest["tiers"][str(M_TIER)]
    src_store, src_meta = load_packed_split_npz(source / f"train_M{M_TIER}.npz")
    sub_store, sub_meta = load_packed_split_npz(compact_bundle.splits_dir / f"train_M{M_TIER}.npz")

    assert abs(sub_store.total_tokens - src_store.total_tokens // 3) < 60  # within one sequence of the target
    assert set(sub_meta["cath_h"]) == set(src_meta["cath_h"]) and tier["n_superfamilies"] == M_TIER
    for fam, row in tier["per_superfamily"].items():  # proportional within every superfamily
        assert abs(row["residues"] / row["source_residues"] - 1.0 / 3.0) < 0.12, fam
    assert set(sub_meta["ids"]) <= set(src_meta["ids"])
    _, eval_meta = load_packed_split_npz(compact_bundle.splits_dir / f"eval_train_M{M_TIER}.npz")
    assert set(eval_meta["ids"]) <= set(sub_meta["ids"])  # train-tier evaluation set redrawn from the subsample
    for name in (f"eval_unseen_homolog_M{M_TIER}.npz", "eval_unseen_fold.npz"):
        assert (compact_bundle.splits_dir / name).read_bytes() == (source / name).read_bytes()
    assert not any(tier["leakage_audit"].values())
    assert {d["cath_topology"][:4] for d in knee.load_probe_panel(compact_bundle.root / "probes")} == {"8.80"}

    again = knee.proportional_superfamily_subsample(
        src_store.lengths, src_meta["cath_h"], src_store.total_tokens // 3, np.random.default_rng([5, M_TIER])
    )
    assert [src_meta["ids"][i] for i in again] == list(sub_meta["ids"])  # seeded and reproducible


def test_ar_attention_is_causal_and_its_readout_is_the_exact_nll(compact_bundle: ProspectiveNaturalBundle) -> None:
    torch.manual_seed(0)
    model, _, _ = knee.build_knee_model("ar", TINY_SCALE, target_p_total=20_000, max_seq_len=96, device=torch.device("cpu"))
    model.eval()
    store = compact_bundle.load_tier_stores(M_TIER)["unseen_fold"]
    tokens, lengths = store.collate_indices(np.arange(4), pad_to_multiple=8)
    prep = knee.prepare_ar_batch(tokens, lengths)
    with torch.no_grad():
        base = model(prep.input_ids, prep.attention_mask, right_padded=True)
        changed_ids = prep.input_ids.clone()
        changed_ids[:, 20] = (changed_ids[:, 20] + 1) % 20
        changed = model(changed_ids, prep.attention_mask, right_padded=True)
    assert torch.allclose(base[:, :20], changed[:, :20], atol=1e-5)  # positions before the edit never see it
    assert not torch.allclose(base[:, 20:30], changed[:, 20:30], atol=1e-5)

    lg, tg, wt, meta = knee.collect_objective_logits(model, store, objective="ar", batch_size=5, precision="fp32", eval_seed=1)
    assert meta["n_positions_scored"] == store.total_tokens == int(tg.numel())
    bits = evaluate_logits_at_fixed_temperature(lg, tg, wt, temperature=1.0)
    with torch.no_grad():
        all_tokens, all_lengths = store.collate_indices(np.arange(store.n_sequences), pad_to_multiple=8)
        all_prep = knee.prepare_ar_batch(all_tokens, all_lengths)
        nats = knee.compute_objective_loss(model(all_prep.input_ids, all_prep.attention_mask, right_padded=True), all_prep)
    assert bits == pytest.approx(float(nats) / math.log(2.0), abs=1e-5)


class _MaskCountOracle(nn.Module):
    """Predicts residue 0 with probability `q[m]`, `m` the number of masked inputs: a known any-order model."""

    def __init__(self, q: torch.Tensor) -> None:
        super().__init__()
        self.q = nn.Parameter(q, requires_grad=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, right_padded: bool = True) -> torch.Tensor:
        p0 = self.q[(input_ids == MASK_TOKEN_ID).sum(dim=1)]
        probs = ((1.0 - p0) / 19.0)[:, None, None].expand(input_ids.shape[0], input_ids.shape[1], 20).clone()
        probs[:, :, 0] = p0[:, None]
        return probs.log()


def test_mdm_elbo_estimator_matches_a_known_distribution() -> None:
    """With `L == MDM_ELBO_STRATA` every mask count 1..L is drawn once, so the estimate is the exact ELBO."""
    n = knee.MDM_ELBO_STRATA
    q = torch.cat([torch.tensor([0.5]), torch.linspace(0.9, 0.3, n)])
    store = PackedSequenceStore.from_encoded([np.zeros(n, dtype=np.uint8)] * 5)
    lg, tg, wt, meta = knee.collect_objective_logits(
        _MaskCountOracle(q), store, objective="mdm", batch_size=2, precision="fp32", eval_seed=9
    )
    assert float(wt.sum()) == pytest.approx(store.total_tokens)
    assert meta["n_positions_scored"] == 5 * n * (n + 1) // 2
    exact = float(-torch.log2(q[1:]).mean())  # (1 / L) sum_m -log2 q[m]
    assert evaluate_logits_at_fixed_temperature(lg, tg, wt, temperature=1.0) == pytest.approx(exact, abs=1e-5)

    # A mask-independent model: the ELBO is tight and equals the cross-entropy of the data under it.
    flat = _MaskCountOracle(torch.full((41,), 0.25))
    mixed = PackedSequenceStore.from_encoded([np.zeros(24, dtype=np.uint8), np.full(40, 3, dtype=np.uint8)])
    lg, tg, wt, _ = knee.collect_objective_logits(flat, mixed, objective="mdm", batch_size=2, precision="fp32", eval_seed=9)
    expected = (24 * -math.log2(0.25) + 40 * -math.log2(0.75 / 19.0)) / 64.0
    assert evaluate_logits_at_fixed_temperature(lg, tg, wt, temperature=1.0) == pytest.approx(expected, abs=1e-5)


def test_mlm_readout_reproduces_the_demand_matrix_readout(compact_bundle: ProspectiveNaturalBundle) -> None:
    torch.manual_seed(0)
    model, _, _ = knee.build_knee_model("mlm_15", TINY_SCALE, target_p_total=20_000, max_seq_len=96, device=torch.device("cpu"))
    stores = compact_bundle.load_tier_stores(M_TIER)
    tiers = dict(eval_train_store=stores["eval_train"], unseen_homolog_store=stores["unseen_homolog"], unseen_fold_store=stores["unseen_fold"])
    mine = knee.evaluate_three_tier_objective_readout(model, objective="mlm_15", batch_size=8, precision="fp32", n_draws=4, **tiers)
    reference = evaluate_unified_three_tier_readout(model, batch_size=8, precision="fp32", n_draws=4, **tiers)
    for key in ("T_F_star", "L_F", "L_F_cal", "Delta_cal", "L_H_cal", "L_T_cal", "delta_h_shared_cal", "delta_h_family", "delta_h_individual"):
        assert mine[key] == pytest.approx(reference[key], abs=1e-9), key
    assert mine["delta_h_reuse"] == pytest.approx(mine["delta_h_shared_cal"] + mine["delta_h_family"], abs=1e-12)
    assert mine["delta_h_reuse"] == pytest.approx(LOG2_20 - mine["L_H_cal"], abs=1e-12)


@pytest.mark.parametrize(("objective", "config_id"), [("mdm", CONFIG_A_ID), ("mlm_15", CONFIG_B_ID)])
def test_resumed_run_is_identical_to_an_uninterrupted_one(
    tmp_path: Path, compact_bundle: ProspectiveNaturalBundle, objective: str, config_id: str
) -> None:
    spec = _spec(objective, config_id=config_id)
    straight = knee.execute_knee_run(spec, tmp_path / "straight", bundle=compact_bundle, device="cpu")
    assert straight["status"] == "complete" and [p["epoch"] for p in straight["trajectory"]] == [1, 3]

    out = tmp_path / "resumed"
    first = knee.execute_knee_run(spec, out, bundle=compact_bundle, device="cpu", stop_after_optimizer_steps=5)
    assert first["status"] == "preempted" and not knee.is_knee_run_completed(out / "runs", spec.run_id)
    steps_per_epoch = straight["optimizer_meta"]["steps_per_epoch"]
    second = knee.execute_knee_run(spec, out, bundle=compact_bundle, device="cpu", stop_after_optimizer_steps=steps_per_epoch)
    assert second["status"] == "preempted"  # stops inside epoch 2, after the epoch-1 readout
    partial = out / "partial_runs" / f"{spec.run_id}.json"
    running = json.loads(partial.read_text(encoding="utf-8"))
    assert running["status"] == "running" and [p["epoch"] for p in running["trajectory"]] == [1]
    assert not (out / "runs" / f"{spec.run_id}.json").exists()  # a file under runs/ means a finished run
    resumed = knee.execute_knee_run(spec, out, bundle=compact_bundle, device="cpu")
    assert knee.is_knee_run_completed(out / "runs", spec.run_id) and not partial.exists()

    def _weights(root: Path) -> dict[str, torch.Tensor]:
        return torch.load(root / "checkpoints" / spec.run_id / "ckpt_latest.pt", weights_only=False)["model_state_dict"]

    a, b = _weights(tmp_path / "straight"), _weights(out)
    assert all(torch.equal(a[k], b[k]) for k in a)
    for p_a, p_b in zip(straight["trajectory"], resumed["trajectory"]):
        assert p_a["global_step"] == p_b["global_step"]
        for key in ("L_T", "L_H", "L_F", "L_F_cal", "delta_h_reuse", "delta_h_individual", "Delta_cal"):
            assert p_a[key] == p_b[key], key
    probes = resumed["trajectory"][-1]["frozen_probes"]
    assert probes["representation_context"] == "bidirectional" and probes["n_domains_used"] == 8
    assert all(math.isfinite(probes[k]) for k in ("burial_r2", "contact_auroc", "contact_p_at_l", "contact_p_at_l5"))
    assert resumed["stability_probe"]["status"] == "not_run"
    assert resumed["parameter_counts"]["n_params_total"] == pytest.approx(20_000, rel=0.05)
    # Config B holds two thirds of its parameters in sparse tables and drops their output in training (the
    # dropout is seeded per step, or the resumed run would differ); the reference spec does not name its configuration.
    tables = resumed["parameter_counts"]["n_params_sparse_engram"]
    if config_id == CONFIG_B_ID:
        assert resumed["run_spec"]["config_id"] == CONFIG_B_ID and tables == pytest.approx(2.0 * resumed["parameter_counts"]["n_params_active_core"], rel=0.05)
    else:
        assert "config_id" not in resumed["run_spec"] and tables == 0

    other = _spec(objective, config_id=config_id, seed=4)  # a checkpoint of another spec must not be resumed
    (tmp_path / "clash" / "checkpoints" / other.run_id).mkdir(parents=True)
    (tmp_path / "clash" / "checkpoints" / other.run_id / "ckpt_latest.pt").write_bytes(
        (out / "checkpoints" / spec.run_id / "ckpt_latest.pt").read_bytes()
    )
    with pytest.raises(RuntimeError, match="was not written by this run spec"):
        knee.execute_knee_run(other, tmp_path / "clash", bundle=compact_bundle, device="cpu")


def test_ar_and_random_pool_runs_complete_with_their_own_readouts(tmp_path: Path, compact_bundle: ProspectiveNaturalBundle) -> None:
    floor = min(scale for scales in knee.load_knee_design()["low_capacity_scales"].values() for scale in scales)
    spec = _spec("ar", scale_id=floor, target_p_total=knee.parse_nominal_params(floor)[1], epochs=1, trajectory_epochs=(1,))
    ar = knee.execute_knee_run(spec, tmp_path / "out", bundle=compact_bundle, device="cpu")  # the smallest capacity queued
    assert floor == "0.0125m" and 12_000 <= ar["parameter_counts"]["n_params_total"] < 13_000
    point = ar["trajectory"][0]
    assert point["readout_loss"] == knee.READOUT_LOSS["ar"] and point["frozen_probes"]["representation_context"] == "causal_left_context"
    assert point["splits"]["unseen_fold"]["n_positions_scored"] == point["splits"]["unseen_fold"]["total_residues"]

    pool = _spec(
        "mlm_15",
        run_id="knee_random_pool_mlm_15_tiny_seed3",
        wave="random_pool",
        corpus=knee.CORPUS_RANDOM_POOL,
        m_superfamilies=0,
        random_pool_tokens=8 * knee.RANDOM_POOL_SEQ_LEN,
        global_batch_size=4,
        epochs=2,
        trajectory_epochs=(1, 2),
    )
    receipt = knee.execute_knee_run(pool, tmp_path / "out", device="cpu")
    last = receipt["trajectory"][-1]
    assert receipt["corpus"]["realized_d_tokens"] == 8 * knee.RANDOM_POOL_SEQ_LEN
    assert receipt["optimizer_meta"]["steps_per_epoch"] == math.ceil(8 / 4)  # the rule the supply clock counts steps by
    expected = receipt["corpus"]["realized_d_tokens"] * max(0.0, LOG2_20 - last["L_T"]) / receipt["parameter_counts"]["n_params_total"]
    assert last["c_tot_t"] == pytest.approx(expected) and last["c_tot_t"] >= 0.0
    with pytest.raises(RuntimeError, match="world_size"):
        knee.execute_knee_run(_spec("ar", world_size=8), tmp_path / "out", bundle=compact_bundle, device="cpu")


def test_accumulated_micro_batches_take_the_full_batch_step(
    tmp_path: Path, compact_bundle: ProspectiveNaturalBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The single-GPU tiers that hold their 512-sequence step in one pass keep it; the 8M tier takes four passes.
    # Of the eight-GPU tiers at 64 sequences per rank only 70M is split; 150M is gradient-checkpointed on a GPU.
    design = knee.load_knee_design()
    tiers = {s for s in design["core_scales"] + design["refinement_scales"] + design["extra_low_scales"]["ar"]}
    tiers = {s for s in tiers if knee.parse_nominal_params(s)[1] <= design["single_gpu_max_params"]}
    per_pass = {}
    for scale in tiers:
        target = knee.parse_nominal_params(scale)[1]
        model, _, _ = knee.build_knee_model("mlm_15", scale, target_p_total=target, max_seq_len=64, device=torch.device("cpu"))
        assert model.spec == knee.solve_prospective_config_architecture(knee.CONFIG_A_ID, scale, target_p_total=target)[0].scale
        per_pass[scale] = knee.forward_micro_batch_size(design["training"]["global_batch_size"], model.spec, gradient_checkpointing=False)
    assert per_pass == {**dict.fromkeys(("0.05m", "0.1m", "0.2m", "0.5m", "1m", "2m", "4m"), 512), "8m": 128}
    per_rank = {}
    for scale in ("16m", "35m", "70m", "150m"):
        arch_spec, _, meta = knee.solve_prospective_config_architecture(knee.CONFIG_A_ID, scale, target_p_total=knee.parse_nominal_params(scale)[1])
        checkpointed = meta["n_params_active_core"] >= knee.GRADIENT_CHECKPOINTING_MIN_ACTIVE_CORE
        per_rank[scale] = knee.forward_micro_batch_size(64, arch_spec.scale, gradient_checkpointing=checkpointed)
    assert per_rank == {"16m": 64, "35m": 64, "70m": 22, "150m": 64}
    assert knee.forward_micro_batch_size(64, arch_spec.scale, gradient_checkpointing=False) == 13  # what checkpointing spares 150M

    # Micro-batches of a prepared batch keep its masks and padding, and their weighted losses and gradients sum to
    # the batch's, for each objective's own normalisation.
    store = compact_bundle.load_tier_stores(M_TIER)["train"]
    longest = np.argsort(store.lengths, kind="mergesort")[-13:]
    for objective in knee.OBJECTIVES:
        torch.manual_seed(0)
        model, _, _ = knee.build_knee_model(objective, TINY_SCALE, target_p_total=20_000, max_seq_len=96, device=torch.device("cpu"))
        tokens, lengths = store.collate_indices(longest, device=torch.device("cpu"), pad_to_multiple=8)
        prep = prepare_objective_batch(knee.TRAINING_OBJECTIVE[objective], tokens, lengths, generator=torch.Generator().manual_seed(1))
        assert knee.split_prepared_batch(prep, 13) == [(prep, 1.0)]

        def _gradient() -> torch.Tensor:
            flat = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).clone()
            model.zero_grad()
            return flat

        whole = compute_objective_loss(model(prep.input_ids, prep.attention_mask, right_padded=True), prep)
        whole.backward()
        whole_gradient = _gradient()
        parts = knee.split_prepared_batch(prep, 5)
        assert [int(part.lengths.shape[0]) for part, _ in parts] == [5, 5, 3] and sum(share for _, share in parts) == pytest.approx(1.0, abs=1e-12)
        assert torch.equal(torch.cat([part.input_ids for part, _ in parts]), prep.input_ids)
        accumulated = 0.0
        for part, share in parts:
            loss = compute_objective_loss(model(part.input_ids, part.attention_mask, right_padded=True), part) * share
            loss.backward()
            accumulated += float(loss.detach())
        assert accumulated == pytest.approx(float(whole.detach()), rel=1e-6)
        assert float((_gradient() - whole_gradient).abs().max()) < 1e-5 * float(whole_gradient.abs().max())

    # A run whose steps are split takes the same optimizer steps as one that holds them whole, and records its micro-batch.
    spec = _spec("mdm", epochs=1, trajectory_epochs=(1,))
    whole_run = knee.execute_knee_run(spec, tmp_path / "whole", bundle=compact_bundle, device="cpu")
    monkeypatch.setattr(knee, "forward_micro_batch_size", lambda step_batch_size, scale, *, gradient_checkpointing: 5)
    split_run = knee.execute_knee_run(spec, tmp_path / "split", bundle=compact_bundle, device="cpu")
    assert whole_run["optimizer_meta"]["forward_micro_batch_size"] == 16 and split_run["optimizer_meta"]["forward_micro_batch_size"] == 5
    assert whole_run["architecture_meta"]["gradient_checkpointing"] is False
    assert whole_run["trajectory"][0]["global_step"] == split_run["trajectory"][0]["global_step"]
    weights = [
        torch.load(tmp_path / name / "checkpoints" / spec.run_id / "ckpt_latest.pt", weights_only=False)["model_state_dict"]
        for name in ("whole", "split")
    ]
    assert whole_run["optimizer_meta"]["steps_per_epoch"] >= 4
    assert max(float((weights[0][k] - weights[1][k]).abs().max()) for k in weights[0]) < 1e-5  # weights of order one
    for key in ("L_T", "L_H", "L_F", "delta_h_reuse"):
        assert whole_run["trajectory"][0][key] == pytest.approx(split_run["trajectory"][0][key], abs=1e-6), key


def test_larger_tier_is_also_read_out_on_the_smallest_tiers_unseen_homologs(tmp_path: Path, compact_bundle: ProspectiveNaturalBundle) -> None:
    larger, smallest = compact_bundle.load_tier_stores(LARGER_TIER), compact_bundle.load_tier_stores(M_TIER)
    assert smallest["unseen_homolog"].n_sequences < larger["unseen_homolog"].n_sequences  # two test sets
    spec = _spec("mlm_15", run_id=f"knee_m{LARGER_TIER}_mlm_15_tiny_seed3", m_superfamilies=LARGER_TIER, epochs=1, trajectory_epochs=(1,))
    receipt = knee.execute_knee_run(spec, tmp_path / "out", bundle=compact_bundle, device="cpu")
    point = receipt["trajectory"][0]
    common = point["common_holdout"]
    assert receipt["corpus"]["common_holdout_m_superfamilies"] == M_TIER
    assert common["split"]["n_sequences"] == smallest["unseen_homolog"].n_sequences != point["splits"]["unseen_homolog"]["n_sequences"]
    assert common["delta_h_reuse"] == pytest.approx(LOG2_20 - common["L_H_cal"], abs=1e-12)
    assert common["delta_h_family"] == pytest.approx(point["L_F_cal"] - common["L_H_cal"], abs=1e-12)
    assert common["L_H_cal"] != point["L_H_cal"]

    # A run on the smallest tier is already on the common test set and computes what it did before.
    own = knee.execute_knee_run(_spec("mlm_15", epochs=1, trajectory_epochs=(1,)), tmp_path / "out", bundle=compact_bundle, device="cpu")
    assert "common_holdout" not in own["trajectory"][0] and "common_holdout_m_superfamilies" not in own["corpus"]

    # Same masks and same temperature: the second readout is what a smallest-tier run reports for that set.
    for objective in knee.OBJECTIVES:
        torch.manual_seed(0)
        model, _, _ = knee.build_knee_model(objective, TINY_SCALE, target_p_total=20_000, max_seq_len=96, device=torch.device("cpu"))
        shared = dict(objective=objective, batch_size=8, precision="fp32", n_draws=4, unseen_fold_store=larger["unseen_fold"])
        both = knee.evaluate_three_tier_objective_readout(
            model, eval_train_store=larger["eval_train"], unseen_homolog_store=larger["unseen_homolog"],
            common_homolog_store=smallest["unseen_homolog"], **shared,
        )  # fmt: skip
        alone = knee.evaluate_three_tier_objective_readout(
            model, eval_train_store=smallest["eval_train"], unseen_homolog_store=smallest["unseen_homolog"], **shared
        )
        assert {k: both["common_holdout"][k] for k in ("L_H", "L_H_cal", "delta_h_family", "delta_h_reuse")} == pytest.approx(
            {k: alone[k] for k in ("L_H", "L_H_cal", "delta_h_family", "delta_h_reuse")}, abs=1e-12
        )

    # A training sequence among the common unseen homologs is a leak and stops the run.
    train_store, train_meta = load_packed_split_npz(compact_bundle.splits_dir / f"train_M{LARGER_TIER}.npz")
    knee._slice_store_to_npz(compact_bundle.splits_dir / f"eval_unseen_homolog_M{M_TIER}.npz", train_store, train_meta, np.arange(3))
    leaky = _spec("ar", run_id=f"knee_m{LARGER_TIER}_ar_tiny_seed3", m_superfamilies=LARGER_TIER, epochs=1, trajectory_epochs=(1,))
    with pytest.raises(RuntimeError, match="unseen homologs overlap"):
        knee.execute_knee_run(leaky, tmp_path / "out", bundle=compact_bundle, device="cpu")


def test_nested_corpus_keeps_the_held_out_sets_and_runs_under_its_own_name(tmp_path: Path, compact_bundle: ProspectiveNaturalBundle) -> None:
    parent_store, parent_meta = load_packed_split_npz(compact_bundle.splits_dir / f"train_M{M_TIER}.npz")
    target = parent_store.total_tokens // 2
    design = knee.load_knee_design()
    design = {
        **design,
        "corpus": {**design["corpus"], "m_superfamilies": M_TIER, "n_train_eval": 12},
        "nested_corpus": {**design["nested_corpus"], "target_d_tokens": target},
    }
    manifest = knee.subsample_nested_corpus(compact_bundle.root, design)
    nested = ProspectiveNaturalBundle(knee.nested_corpus_dir(compact_bundle.root, target))
    nested_store, nested_meta = load_packed_split_npz(nested.splits_dir / f"train_M{M_TIER}.npz")

    # Half the residues of every superfamily of the corpus it is cut from, and that corpus's held-out sets and probes.
    assert manifest["all_m_tiers"] == [M_TIER] and abs(nested_store.total_tokens - target) < 60
    assert set(nested_meta["ids"]) < set(parent_meta["ids"]) and set(nested_meta["cath_h"]) == set(parent_meta["cath_h"])
    assert not any(manifest["tiers"][str(M_TIER)]["leakage_audit"].values())
    for name in (f"eval_unseen_homolog_M{M_TIER}.npz", "eval_unseen_fold.npz"):
        assert (nested.splits_dir / name).read_bytes() == (compact_bundle.splits_dir / name).read_bytes()
    assert manifest["probe_panel"]["n_domains"] == manifest["probe_panel"]["n_source_domains"] == 8
    assert manifest["derived_from"]["source_bundle_manifest_sha256"] == knee.sha256_file(compact_bundle.root / "bundle_manifest.json")

    # A nested spec is handed the compact bundle like every other spec and trains on the nested corpus.
    spec = _spec("ar", run_id="knee_nested_ar_tiny_seed3", nested_d_tokens=target, epochs=1, trajectory_epochs=(1,))
    receipt = knee.execute_knee_run(spec, tmp_path / "out", bundle=compact_bundle, device="cpu")
    assert receipt["corpus"]["nested_d_tokens"] == target and receipt["corpus"]["realized_d_tokens"] == nested_store.total_tokens
    assert receipt["corpus"]["bundle_manifest_sha256"] == knee.sha256_file(nested.root / "bundle_manifest.json")
    point = receipt["trajectory"][0]
    assert "common_holdout" not in point and point["frozen_probes"]["n_domains_used"] == 8
    own = knee.execute_knee_run(_spec("ar", epochs=1, trajectory_epochs=(1,)), tmp_path / "out", bundle=compact_bundle, device="cpu")
    sizes = [{k: v for k, v in p["splits"]["unseen_homolog"].items() if k != "token_accuracy"} for p in (point, own["trajectory"][0])]
    assert sizes[0] == sizes[1] and sizes[0]["n_sequences"] > 0  # one test set for both
    assert "nested_d_tokens" not in own["corpus"] and "nested_d_tokens" not in own["run_spec"] and receipt["run_spec"]["nested_d_tokens"] == target
    assert point["L_T"] != own["trajectory"][0]["L_T"]


def test_queue_runs_small_capacities_first_and_the_expensive_second_seed_last(tmp_path: Path) -> None:
    queue_json = tmp_path / "queue.json"
    assert cli_main(["build-queue", "--queue-json", str(queue_json), "--with-second-corpus"]) == 0
    doc = json.loads(queue_json.read_text(encoding="utf-8"))
    queue = [knee.KneeRunSpec.from_dict(item) for item in doc["specs"]]
    design = knee.load_knee_design()
    assert queue == knee.build_knee_queue(design, m_superfamilies=512, second_corpus_m=2048)
    assert len({s.run_id for s in queue}) == len(queue) == doc["n_specs"] and doc["dropped_run_ids"] == []

    order = [design["wave_order"].index(s.wave) for s in queue]
    assert order == sorted(order) and {s.wave for s in queue} <= set(knee.WAVES)
    seeds = sorted({s.seed for s in queue})
    base_seeds = [int(x) for x in design["seeds"]]  # the sweep's own two; the low capacities carry two more
    assert seeds[:2] == base_seeds and seeds == sorted({*base_seeds, *design["low_capacity_extra_seeds"]})
    natural = [s for s in queue if s.corpus == knee.CORPUS_NATURAL]
    for curve in {(s.wave, s.m_superfamilies, s.objective) for s in natural}:  # every curve fills seed by seed from the small end
        cells = [(seeds.index(s.seed), s.target_p_total) for s in natural if (s.wave, s.m_superfamilies, s.objective) == curve]
        assert cells == sorted(cells), curve
    assert [s for s in queue if s.wave == "core"][0].run_id == "knee_m512_ar_0p05m_seed20261209"
    assert {s.objective for s in queue if s.scale_id == "0.05m"} == {"ar"}

    reference = [s for s in queue if s.config_id == CONFIG_A_ID]
    second_seed_150m = [s for s in reference if s.scale_id == "150m" and s.seed == design["seeds"][1]]
    assert len(second_seed_150m) == 3 and {s.wave for s in second_seed_150m} == {"deferred_seed"} and queue[-1].wave == "deferred_seed"
    assert all((s.world_size == 1) == (s.target_p_total <= 8_000_000) and s.world_size in (1, 8) for s in queue)
    # The random pool comes first and its 8M runs before the rest: at 98 steps per epoch they tell supply that
    # follows passes from supply that follows optimizer steps. Three capacities at one 1.6 tokens per parameter
    # make the storage-against-capacity exponent a measurement rather than a two-point ratio. The 2M pool, at the
    # earlier receipts' 25 steps per epoch, runs again at the second seed on the nested corpus's horizons, once
    # under the sweep's warmup and once under those receipts' 2,000 steps: a pair that differs in nothing else.
    pool = [s for s in queue if s.wave == "random_pool"]
    assert pool == queue[:15] and [(s.scale_id, s.seed) for s in pool[:3]] == [("8m", seeds[0])] * 3
    assert [s.objective for s in pool] == list(knee.OBJECTIVES) * 5 and {s.scale_id for s in pool} == {"2m", "8m", "0.5m"}
    assert all(s.random_pool_tokens == round(1.6 * s.target_p_total) for s in pool)
    paired, control = pool[9:12], pool[12:]
    assert [s.run_id for s in control] == [f"knee_random_pool_{o}_2m_warmup2000_seed{seeds[1]}" for o in knee.OBJECTIVES]
    assert [(s.epochs, s.warmup_steps) for s in paired] == [(600, 250), (600, 250), (2000, 250)]
    for own, other in zip(paired, control):
        assert replace(other, run_id=own.run_id, warmup_steps=250) == own and other.warmup_steps == 2000
    assert all(s.seed == seeds[0] and s.warmup_steps == 250 for s in pool[:6])

    # Capacities under the core grid for AR, whose knee fell below it: both corpora and both seeds, next.
    low = [s for s in queue if s.wave == "low_capacity"]
    assert len(low) == 16 and {s.objective for s in low} == {"ar"} and all(s.world_size == 1 and s.epochs == 150 for s in low)
    assert {(s.m_superfamilies, s.scale_id, s.seed) for s in low} == {(m, x, seed) for m in (512, 2048) for x in ("0.0125m", "0.025m") for seed in seeds}
    assert len(knee.build_knee_queue(design, m_superfamilies=512)) == len(queue) - sum(s.m_superfamilies == 2048 for s in queue)

    common_epochs = (2, 5, 14, 25, 40, 60, 80, 100, 150)
    for s in queue:  # one schedule; only the horizon differs, and every horizon shares the common readout epochs
        assert s.optimizer == "muon" and (s.global_batch_size == 512) == (s.wave != "batch_size_clock")
        assert s.warmup_steps == 250 or s in control
        if s.nested_d_tokens or s.source_d_tokens or s.wave in ("supply_at_knee_capacity", "batch_size_clock") or s in pool[6:]:
            continue
        extended = s.objective == "mdm" and s.target_p_total <= 35_000_000
        assert s.epochs == (400 if extended else 150) and s.trajectory_epochs[:9] == common_epochs
        assert s.trajectory_epochs[9:] == ((220, 300, 400) if extended else ())

    # The second corpus is read against the first, so each of its curves needs a replicated capacity: the
    # replication wave gives every single-GPU tier of the second corpus a second seed, next after its first.
    replicated = [s for s in queue if s.wave == "replication" and s.m_superfamilies == 2048]
    second = [s for s in queue if s.wave == "second_corpus"]
    assert {s.objective for s in replicated} == set(knee.OBJECTIVES) and all(s.world_size == 1 for s in replicated)
    assert not {s.run_id for s in replicated} & {s.run_id for s in second}
    assert {(s.objective, s.scale_id) for s in second if s.world_size == 1} <= {(s.objective, s.scale_id) for s in replicated if s.seed == seeds[1]}
    assert not any(s.m_superfamilies == 2048 for s in knee.build_knee_queue(design, m_superfamilies=512))  # nor without that corpus

    # Config B runs wherever the reference configuration runs MLM-15% on the first corpus and on the random
    # pool, under its own run ids; a reference spec is written as before the sweep held a second configuration.
    # The at-knee pool capacities are the exception: they read supply against capacity on one pool, which is a
    # measurement of the reference configuration and not a comparison of the two.
    compared = [s for s in queue if s.wave == "supply_configuration_b"]
    assert compared == [s for s in queue if s.config_id == CONFIG_B_ID] and {s.objective for s in compared} == {"mlm_15"}
    cells = {(s.corpus, s.m_superfamilies, s.scale_id, s.seed, s.random_pool_tokens, s.world_size, s.epochs) for s in compared}
    # Twenty, not nineteen: the pool's third capacity gives configuration B a pool arm at 0.5m as well.
    assert len(cells) == len(compared) == 20 and cells == {
        (s.corpus, s.m_superfamilies, s.scale_id, s.seed, s.random_pool_tokens, s.world_size, s.epochs)
        for s in reference
        if s.objective == "mlm_15" and s.m_superfamilies in (0, 512) and s.epochs == design["epochs"]  # the first corpus's horizon
        and s.wave != "supply_at_knee_capacity"
    }
    assert compared[0].run_id == "knee_random_pool_mlm_15_engram2x_8m_seed20261209" and compared[-1].run_id == "knee_m512_mlm_15_engram2x_150m_seed20261219"
    assert all(("config_id" in item) == (item["wave"] == "supply_configuration_b") for item in doc["specs"])
    assert not any(s.config_id == CONFIG_B_ID for s in knee.build_knee_queue({**design, "objectives": ["ar"]}, m_superfamilies=512))
    with pytest.raises(ValueError, match="unsupported configuration"):
        knee.KneeRunSpec.from_dict({**compared[0].to_dict(), "objective": "ar"})

    # The nested corpus: every objective on a grid that reaches lower, two seeds where a run takes one GPU, and
    # four times the epochs, so that it takes the first corpus's optimizer steps; read out at that corpus's
    # epochs and at four times each of the later ones (equal residues seen). AR and MLM-15%, down to the
    # backbone's floor, are served next after the low capacities, both seeds and every capacity; MDM, which
    # memorizes an order of magnitude later, runs to 2,000 epochs in its own wave after the core grid.
    nested = [s for s in queue if s.nested_d_tokens]
    assert {s.nested_d_tokens for s in nested} == {3_000_000} and {s.m_superfamilies for s in nested} == {512}
    headline, long_horizon = ([s for s in nested if s.wave == wave] for wave in ("nested_corpus", "nested_long_horizon"))
    assert len(headline) == 34 and nested == headline + long_horizon and headline[0].run_id == "knee_m512_d3m_ar_0p0125m_seed20261209"
    single_gpu = ("0.025m", "0.1m", "0.5m", "1m", "2m", "4m", "8m")
    for objective, wave, extra, epochs in (("ar", headline, "0.0125m", 600), ("mlm_15", headline, "0.0125m", 600), ("mdm", long_horizon, "16m", 2000)):
        curve = [s for s in wave if s.objective == objective]
        assert {(s.scale_id, s.seed) for s in curve if s.world_size == 1} == {(x, seed) for x in {*single_gpu, extra} - {"16m"} for seed in base_seeds}
        assert {(s.scale_id, s.seed) for s in curve if s.world_size == 8} == {(x, seeds[0]) for x in {"35m", extra} - {"0.0125m"}}
        assert all(s.epochs == epochs and set(common_epochs) < set(s.trajectory_epochs) for s in curve)
        assert all({4 * e for e in common_epochs if e >= 14 and e != 80} <= set(s.trajectory_epochs) for s in curve)
    assert {s.objective for s in headline} == {"ar", "mlm_15"} and {s.objective for s in long_horizon} == {"mdm"}
    assert all({880, 1200, 1600} < set(s.trajectory_epochs) for s in long_horizon)  # four times the first corpus's extended readouts
    assert all(("nested_d_tokens" in item) == (item["wave"] in ("nested_corpus", "nested_long_horizon")) for item in doc["specs"])
    waves = list(dict.fromkeys(s.wave for s in queue))
    assert waves[:5] == ["random_pool", "low_capacity", "second_corpus", "replication", "depth_matched_corpus"]
    assert waves == design["wave_order"]


def test_queue_rebuild_adds_specs_drops_them_on_request_and_never_alters_one(tmp_path: Path) -> None:
    design = knee.load_knee_design()
    pool_design = design["random_pool"]
    at_knee, clock_batch = pool_design["at_knee_capacities"], pool_design["batch_size_clock"]
    depth_design = design["depth_matched_corpus"]
    composition = design["nominal_diversity_composition"]
    by_m = composition["by_m_superfamilies"]
    queue_json = tmp_path / "queue.json"
    first = knee.build_knee_queue({**design, "replication": []}, m_superfamilies=512, second_corpus_m=2048)
    knee.write_knee_queue(first, queue_json, design=design)

    # Rebuilt with further seeds and without the half-steps: the specs that stay are the ones the workers already
    # know, and the half-steps (the refinement wave and Config B's) are dropped only on request.
    rebuilt = knee.build_knee_queue({**design, "refinement_scales": []}, m_superfamilies=512, second_corpus_m=2048)
    before = queue_json.read_bytes()
    with pytest.raises(RuntimeError, match="drops 20 queued specs"):
        knee.write_knee_queue(rebuilt, queue_json, design=design)
    assert queue_json.read_bytes() == before
    doc = knee.write_knee_queue(rebuilt, queue_json, design=design, drop_specs=True)
    known = {s.run_id: s for s in first}
    half_steps = [s.run_id for s in first if s.scale_id in design["refinement_scales"] and not s.nested_d_tokens]  # which has its own grid
    assert {s.wave for s in first if s.run_id in half_steps} == {"refinement", "supply_configuration_b"} and doc["dropped_run_ids"] == half_steps
    assert {s.run_id for s in rebuilt} - set(known) == {s.run_id for s in rebuilt if s.wave == "replication"} != set()
    assert all(known[s.run_id] == s for s in rebuilt if s.run_id in known)
    assert json.loads(queue_json.read_text(encoding="utf-8"))["n_specs"] == len(rebuilt)

    # A run resumes only under an identical spec, so a design that changes queued specs is refused and nothing is written.
    before = queue_json.read_bytes()
    altered = knee.build_knee_queue({**design, "epochs": 100}, m_superfamilies=512, second_corpus_m=2048)
    with pytest.raises(RuntimeError, match="alters .* queued specs"):
        knee.write_knee_queue(altered, queue_json, design=design, drop_specs=True)
    assert queue_json.read_bytes() == before

    for broken in (
        {"wave_order": design["wave_order"][:-1]},
        {"replication": [{**design["replication"][0], "m_superfamilies": 1024}]},
        {"supply_clock": {**design["supply_clock"], "reference_set": "uncited"}},
        {"source_corpus": {**design["source_corpus"], "scales": {"nonesuch": ["2m"]}}},
        # One pool serves every at-knee capacity, so a capacity above the pool's own scale would be read on a
        # pool holding less content per parameter than its supply, and that ceiling would look like a knee.
        {"random_pool": {**pool_design, "at_knee_capacities": {**at_knee, "scales": {"ar": ["35m"]}}}},
        {"random_pool": {**pool_design, "at_knee_capacities": {**at_knee, "pool_of_scale": "150m"}}},
        {"random_pool": {**pool_design, "batch_size_clock": {**clock_batch, "pin_learning_rate_to_batch_size": 1024}}},
        {"random_pool": {**pool_design, "batch_size_clock": {**clock_batch, "global_batch_sizes": [512]}}},
        # The depth-matched corpus answers its question only while its residues per superfamily are the compact
        # corpus's, and it is read out on a holdout only the design's own family counts have.
        {"depth_matched_corpus": {**depth_design, "target_d_tokens": 24_000_000}},
        {"depth_matched_corpus": {**depth_design, "m_superfamilies": 1024}},
        {"depth_matched_corpus": {**depth_design, "scales": {"nonesuch": ["2m"]}}},
        {"low_capacity_extra_seeds": [design["seeds"][1], 20261249]},
        # A horizon no receipt reads was not pre-stated for these receipts.
        {"pre_stated_horizon": {**design["pre_stated_horizon"], "epochs": 7}},
        # A composition stated as a matter of record has to account for every unit of every corpus the queue
        # runs, or the record can drift from the corpora it describes while the reading still cites it.
        {"nominal_diversity_composition": {**composition, "by_m_superfamilies": {"512": by_m["512"]}}},
        {
            "nominal_diversity_composition": {
                **composition,
                "by_m_superfamilies": {**by_m, "2048": {**by_m["2048"], "unattributed": 12}},
            }
        },
    ):
        (tmp_path / "design.json").write_text(json.dumps({**design, **broken}), encoding="utf-8")
        with pytest.raises(
            ValueError,
            match="wave_order|replication entry|reference_set|objectives outside|sized for|random-pool scales|batch no"
            "|repeats the sweep|residues per superfamily|not a corpus of the design|repeats the design's own seeds"
            "|records no composition|accounts for|not one of the queue's readout epochs",
        ):
            knee.load_knee_design(tmp_path / "design.json")


def test_marginal_only_baseline_is_measured_where_recorded_and_expected_where_not() -> None:
    """An argmax accuracy has to beat the most frequent letter it was read on, not one in twenty.

    On a finite uniform pool those differ by about the size of the effects this sweep looks for, so comparing
    against 1/20 would credit the pool's own sampling as stored content.
    """
    n = 1_048_576
    expected = knee._marginal_only_baseline({"total_residues": n})
    assert expected["marginal_only_basis"].startswith(f"expected over {n} residues")
    # Above 1/20 by roughly the expected maximum of twenty multinomial proportions, about 1.87 standard errors.
    se = math.sqrt(0.05 * 0.95 / n)
    assert expected["marginal_only_accuracy"] - 0.05 == pytest.approx(1.87 * se, rel=0.1)

    # The diffusion readout's excess over 1/20 is almost all of it this baseline, which is the point of having
    # it: 5.06e-4 above 1/20 becomes 9.8e-5 above the baseline, under half a standard error.
    assert 0.0505061168151143 - expected["marginal_only_accuracy"] < 0.5 * se

    # Recorded counts give the baseline exactly, and say so rather than claiming an expectation.
    counts = [52_000] + [49_000] * 19
    measured = knee._marginal_only_baseline({"total_residues": n, "scored_token_counts": counts})
    assert measured["marginal_only_accuracy"] == pytest.approx(52_000 / sum(counts))
    assert measured["marginal_only_basis"].startswith("measured:")

    # No residue count and no letter counts: no baseline is invented.
    assert knee._marginal_only_baseline({}) == {"marginal_only_accuracy": None, "marginal_only_basis": None}
    with pytest.raises(ValueError, match="at least one residue"):
        knee._marginal_only_accuracy(0)


def test_offset_across_horizons_states_the_conclusion_the_horizons_support() -> None:
    """One horizon's unanimity is not the quantity's behaviour, so the reading is over all of them.

    The claim this licenses has been narrowed three times by hand; stating it from the cells is what keeps the
    receipts and the documentation saying the same thing.
    """

    def horizon(*offsets: float, outside: bool = True) -> dict:
        return {
            "common_holdout": {
                "rising_side_offset": {
                    "at_or_below": "0.05m",
                    "by_capacity": {
                        f"c{i}": {"offset_bits_per_res": o, "inside_seed_spread": not outside}
                        for i, o in enumerate(offsets)
                    },
                }
            }
        }

    # Oscillating: the law's sign at most cells, the opposite unanimously at the pre-stated horizon.
    by_epoch = {"2": horizon(-0.001, -0.002), "14": horizon(+0.003, +0.004), "40": horizon(-0.001, +0.002)}
    lines = knee._offset_across_horizons("m2048_against_m512", "ar", by_epoch, "m2048", "m512", 14)
    assert "across all 3 horizons" in lines[0] and "runs 2- 14+ 400 " in lines[0] + " "
    assert "Of 6 capacity-horizon cells, 3 carry the law's sign and 3 the opposite." in lines[0]
    assert "exceeds the seed spread at its own capacity in 6 of 6 cells, so some horizons do resolve it" in lines[1]
    # The limitation is the reversal between horizons, not a magnitude lost in noise: these cells are resolved.
    assert "Its sign reverses 1 times between neighbouring horizons, reaching +0.0040 and -0.0020 bits/res" in lines[1]
    assert "unanimously opposite to the law's sign, a one-sided sign test over its 2 rising-side capacities at p = 0.250." in lines[1]
    assert "carry no direction either way and the 3 of 6 majority is not evidence" in lines[1]
    assert "superset containing the pre-stated horizon rather than a slice chosen after seeing it" in lines[1]
    assert "the pre-stated reading did not replicate at the other horizons" in lines[1]
    assert "The curated-family corpora are the test of whether demand grows with protein-family count" in lines[1]

    # Predominantly the law's sign and never changing: the verdict follows the cells, not the headline horizon.
    steady = {e: horizon(-0.001, -0.002) for e in ("2", "14", "40")}
    lines = knee._offset_across_horizons("m2048_against_m512", "mlm_15", steady, "m2048", "m512", 14)
    assert "6 carry the law's sign and 0 the opposite" in lines[0]
    assert "Its sign does not reverse between horizons." in lines[1]
    # A direction, and the population named in the same breath: a favourable result keeps the caveat that
    # retired the unfavourable one, or the caveat was never about the evidence.
    assert "so this objective does carry a direction: m2048 gains less at matched capacity than m512" in lines[1]
    assert "almost entirely metagenome assembly groups and holds no curated protein family" in lines[1]
    assert "not that it rises with a count of protein families, which these corpora cannot address" in lines[1]

    # Opposite predominating: then and only then the sentence that the offset does not falsify the law's sign.
    against = {e: horizon(+0.001, +0.002) for e in ("2", "14", "40")}
    lines = knee._offset_across_horizons("m2048_against_m512", "mdm", against, "m2048", "m512", 14)
    assert "0 carry the law's sign and 6 the opposite" in lines[0]
    assert "does carry a direction, and it is the opposite of the law's" in lines[1]
    assert "that is evidence against demand rising with the unit count; it is not a test of the law in the law's own population" in lines[1]

    # Two horizons are not a behaviour, so nothing is claimed from them.
    assert knee._offset_across_horizons("m2048_against_m512", "ar", dict(list(by_epoch.items())[:2]), "m2048", "m512", 14) == []


def test_new_waves_carry_their_own_bundle_pool_and_learning_rate(tmp_path: Path, compact_bundle: ProspectiveNaturalBundle) -> None:
    """The source corpus, the at-knee pool capacities and the batch-size triple, and what each needs to run."""
    design = knee.load_knee_design()
    queue = knee.build_knee_queue(design, m_superfamilies=512, second_corpus_m=2048)
    waves = ("source_corpus", "depth_matched_corpus", "supply_at_knee_capacity", "batch_size_clock")
    by_wave = {wave: [s for s in queue if s.wave == wave] for wave in waves}

    # The source corpus: the bundle the compact one was cut from, its own short horizon, and its D in the run id.
    source = by_wave["source_corpus"]
    assert {s.source_d_tokens for s in source} == {64_000_000} and {s.objective for s in source} == {"ar"}
    assert all(s.epochs == 25 and s.trajectory_epochs == (2, 5, 14, 25) and s.m_superfamilies == 512 for s in source)
    assert source[0].run_id == "knee_m512_d64m_ar_0p05m_seed20261209"
    # 35M needs eight GPUs, so the per-rank footprint rule gives it one seed where the rest get two.
    assert [s.scale_id for s in source if s.world_size == 8] == ["35m"]
    assert all(not s.nested_d_tokens for s in source) and {"source_d_tokens" in s.to_dict() for s in source} == {True}

    # The depth-matched corpus: the second corpus's family count at four times the data, so its residues per
    # superfamily are the compact corpus's and a family-count offset read against that corpus varies family
    # count alone. Its 38 epochs are the compact corpus's 150 in optimizer steps, and the two capacities the
    # offset is read at carry the extra seeds.
    depth, corpus = by_wave["depth_matched_corpus"], design["corpus"]
    assert {s.source_d_tokens for s in depth} == {48_000_000} and {s.m_superfamilies for s in depth} == {2048}
    assert 48_000_000 / 2048 == corpus["target_d_tokens"] / corpus["m_superfamilies"]
    assert all(s.epochs == 38 and s.trajectory_epochs[-1] == 38 and s.world_size == 1 for s in depth)
    assert abs(math.log(38 * 48_000_000 / (150 * 12_000_000))) < knee.STEP_MATCH_TOLERANCE
    assert depth[0].run_id == "knee_m2048_d48m_ar_0p0125m_seed20261209"
    extra = [int(x) for x in design["low_capacity_extra_seeds"]]
    assert {s.scale_id for s in depth if s.seed in extra} == {x for v in design["low_capacity_scales"].values() for x in v}
    assert {s.scale_id for s in depth} == {"0.0125m", "0.025m", "0.05m", "0.1m"} and len(depth) == 12
    assert not any(s.wave == "depth_matched_corpus" for s in knee.build_knee_queue(design, m_superfamilies=512))

    # Every at-knee capacity is read on one pool, and that pool is sized for the largest of them, so the pool's
    # own content per parameter never caps the supply it is meant to measure.
    at_knee = by_wave["supply_at_knee_capacity"]
    pool_tokens = knee.random_pool_tokens(design, design["random_pool"]["at_knee_capacities"]["pool_of_scale"])
    assert {s.random_pool_tokens for s in at_knee} == {pool_tokens} and {s.m_superfamilies for s in at_knee} == {0}
    assert all(s.target_p_total * design["random_pool"]["tokens_per_param"] <= pool_tokens for s in at_knee)
    assert [s.target_p_total for s in at_knee] == sorted(s.target_p_total for s in at_knee)
    assert at_knee[0].run_id == "knee_random_pool_ar_0p1m_on_8m_pool_seed20261209"

    # The batch triple: two legs against the random-pool run of the same capacity, one at the rate its own batch
    # earns and one pinned to that run's batch, so the batch moves and the learning rate does not.
    clock = by_wave["batch_size_clock"]
    assert [s.peak_lr_from_batch_size for s in clock] == [0, 512] and {s.global_batch_size for s in clock} == {2048}
    assert {(s.objective, s.scale_id, s.seed) for s in clock} == {("ar", "8m", design["seeds"][0])}
    assert "peak_lr_from_batch_size" not in clock[0].to_dict() and clock[1].to_dict()["peak_lr_from_batch_size"] == 512
    assert knee.KneeRunSpec.from_dict(clock[1].to_dict()) == clock[1]
    with pytest.raises(ValueError, match="peak_lr_from_batch_size must be a batch size"):
        _spec("ar", peak_lr_from_batch_size=-1)

    # The pin reaches the optimizer: the same run under a pinned batch trains at the pinned batch's peak rate.
    pool_spec = _spec(
        "ar",
        run_id="knee_random_pool_ar_tiny_seed3",
        wave="random_pool",
        corpus=knee.CORPUS_RANDOM_POOL,
        m_superfamilies=0,
        random_pool_tokens=8 * knee.RANDOM_POOL_SEQ_LEN,
        global_batch_size=4,
        epochs=1,
        trajectory_epochs=(1,),
    )
    own = knee.execute_knee_run(pool_spec, tmp_path / "own", device="cpu")
    pinned_spec = replace(pool_spec, run_id="knee_random_pool_ar_tiny_pinned_seed3", peak_lr_from_batch_size=1024)
    pinned = knee.execute_knee_run(pinned_spec, tmp_path / "pinned", device="cpu")
    assert own["optimizer_meta"]["peak_lr"] < pinned["optimizer_meta"]["peak_lr"]
    # compute_peak_lr scales with the square root of the batch and clamps the scale to [0.5x, 2.0x] of the base
    # rate, so a pinned run takes the clamped ratio and not the raw square root. Both ends clamp at batch 4
    # against 1024, giving exactly fourfold; the sweep's own arms, 512 against 2048, differ by 1.414x because
    # the clamp also truncates the larger batch's conventional scaling.
    assert pinned["optimizer_meta"]["peak_lr"] == pytest.approx(own["optimizer_meta"]["peak_lr"] * (2.0 / 0.5))

    # A source-corpus spec runs only where the source bundle is: a worker without it leaves the spec alone.
    knee.write_knee_queue([_spec("ar", source_d_tokens=64_000_000, epochs=1, trajectory_epochs=(1,))], tmp_path / "q.json", design={})
    argv = ["run-worker", "--queue-json", str(tmp_path / "q.json"), "--out-dir", str(tmp_path / "out")]
    assert cli_main([*argv, "--bundle-dir", str(compact_bundle.root), "--device", "cpu"]) == 0
    assert not (tmp_path / "out" / "runs").exists()
    with pytest.raises(ValueError, match="trains on the nested subsample or on the source corpus, not both"):
        _spec("ar", nested_d_tokens=3_000_000, source_d_tokens=64_000_000)


def test_a_corpus_of_another_size_is_accepted_only_on_the_compact_bundles_held_out_sets(
    tmp_path: Path, compact_bundle: ProspectiveNaturalBundle
) -> None:
    source = knee.load_source_bundle(compact_bundle, tmp_path / "source_bundle")
    assert int(source.manifest["target_d_tokens"]) > int(compact_bundle.manifest["target_d_tokens"])
    # The compact training set is nested in the source's, and the held-out sets are byte for byte the same, so a
    # run on either corpus is read out on one test set.
    assert compact_bundle.manifest["derived_from"]["source_bundle_manifest_sha256"] == knee.sha256_file(
        source.root / "bundle_manifest.json"
    )
    with pytest.raises(RuntimeError, match="the compact corpus's own, not another size"):
        knee.load_source_bundle(compact_bundle, compact_bundle.root)

    # The depth-matched corpus is a sibling cut of that same bundle, not the compact corpus's parent: accepted
    # on the same evidence, that its held-out sets are the compact bundle's, down to the smaller tier's
    # homologs, which is the holdout a run at the larger family count is also read on.
    store, _ = load_packed_split_npz(source.splits_dir / f"train_M{M_TIER}.npz")
    sibling_manifest = knee.subsample_demand_bundle(
        source.root, tmp_path / "depth_matched", m_tiers=[M_TIER, LARGER_TIER], target_d_tokens=store.total_tokens // 2, seed=9, n_train_eval=12
    )  # fmt: skip
    sibling = knee.load_source_bundle(compact_bundle, tmp_path / "depth_matched")
    assert sibling.manifest["derived_from"] == compact_bundle.manifest["derived_from"]
    d_tokens = int(sibling_manifest["target_d_tokens"])
    assert d_tokens != int(compact_bundle.manifest["target_d_tokens"])

    # A worker is given the corpora it holds and leases a spec by the D the spec names, so one lane can run
    # both; the run reads out on the compact bundle's holdout of the smaller tier.
    spec = _spec(
        "ar", run_id=f"knee_m{LARGER_TIER}_d{d_tokens}_ar_tiny_seed3", m_superfamilies=LARGER_TIER,
        source_d_tokens=d_tokens, epochs=1, trajectory_epochs=(1,),
    )  # fmt: skip
    knee.write_knee_queue([spec], tmp_path / "q.json", design={})
    argv = ["run-worker", "--queue-json", str(tmp_path / "q.json"), "--out-dir", str(tmp_path / "out"), "--device", "cpu"]
    argv += ["--bundle-dir", str(compact_bundle.root), "--source-bundle-dir", str(tmp_path / "depth_matched")]
    assert cli_main([*argv, "--source-bundle-dir", str(source.root)]) == 0
    receipt = json.loads((tmp_path / "out" / "runs" / f"{spec.run_id}.json").read_text(encoding="utf-8"))
    assert receipt["corpus"]["source_d_tokens"] == d_tokens and receipt["corpus"]["common_holdout_m_superfamilies"] == M_TIER
    assert receipt["corpus"]["bundle_manifest_sha256"] == knee.sha256_file(sibling.root / "bundle_manifest.json")
    assert "common_holdout" in receipt["trajectory"][0] and receipt["trajectory"][0]["frozen_probes"] is None

    # Two corpora of one D would make the lease ambiguous, and a corpus cut from another bundle is not this
    # sweep's corpus at all.
    with pytest.raises(ValueError, match="are both corpora of D"):
        knee.run_knee_worker(
            tmp_path / "q.json", tmp_path / "out2", bundle_dir=compact_bundle.root, device="cpu",
            source_bundle_dirs=[tmp_path / "depth_matched", tmp_path / "depth_matched"],
        )  # fmt: skip
    knee.subsample_demand_bundle(
        _source_bundle(tmp_path / "elsewhere", seed=13), tmp_path / "unrelated", m_tiers=[M_TIER], target_d_tokens=store.total_tokens // 4, seed=9, n_train_eval=12
    )  # fmt: skip
    with pytest.raises(RuntimeError, match="neither the bundle that"):
        knee.load_source_bundle(compact_bundle, tmp_path / "unrelated")


def _row(scale_id: str, p: int, reuse: list[float], individual: float, l_h_minus_cal: float = 0.0, t_f: float = 1.0) -> dict:
    mean = float(np.mean(reuse))
    return {
        "scale_id": scale_id,
        "n_params_total": p,
        "delta_h_reuse": mean,
        "delta_h_reuse_by_seed": reuse,
        "common_holdout_delta_h_reuse_by_seed": [v + 0.001 for v in reuse],
        "delta_h_individual": individual,
        "individual_bits_per_param": 12_000_000.0 * max(0.0, individual) / p,
        "L_H_cal": LOG2_20 - mean,
        "L_H": LOG2_20 - mean + l_h_minus_cal,
        "T_F_star": t_f,
    }


def test_plateau_calibration_and_tier_offset_are_read_from_one_curve() -> None:
    """A flat top with a resolved lower edge, a collapse above it, and the bias the memorization gap carries."""
    # Rises out of the noise, then flat to a thousandth, then falls; calibration does nothing until it falls.
    rows = [
        _row("0.0125m", 12_500, [0.2988, 0.2980], 0.0042),
        _row("0.025m", 25_000, [0.3033, 0.3025], 0.0080),
        _row("0.05m", 50_000, [0.3029, 0.3030], 0.0150),
        _row("0.1m", 100_000, [0.2952, 0.2952], 0.0260, l_h_minus_cal=0.0012, t_f=1.15),
        _row("35m", 35_000_000, [0.0576, 0.0576], 0.4328, l_h_minus_cal=2.6004, t_f=14.44),
    ]
    flat = knee._plateau(rows)
    assert flat["best_capacity"] == "0.05m" and flat["n_params_at_smallest_capacity"] == 12_500
    assert flat["share_at_smallest_capacity"] == pytest.approx(0.2984 / 0.30295, rel=1e-6)
    resolved = {(s["from"], s["to"]): s["resolved"] for s in flat["steps"]}
    assert resolved[("0.0125m", "0.025m")] and not resolved[("0.025m", "0.05m")] and resolved[("0.05m", "0.1m")]
    assert flat["seed_spread_bits_per_res"]["0.05m"] == pytest.approx(0.0001)

    collapse = knee._calibration_by_capacity(rows)
    assert collapse["0.025m"]["correction_bits_per_res"] == pytest.approx(0.0) and collapse["0.025m"]["fold_temperature"] == 1.0
    # Above the knee the uncalibrated gain is negative and the correction dwarfs what it leaves behind.
    assert collapse["35m"]["uncalibrated_bits_per_res"] < -2.0 < 0.0 < collapse["35m"]["correction_over_gain"]
    assert collapse["35m"]["correction_over_gain"] == pytest.approx(2.6004 / 0.0576, rel=1e-6)
    assert all(abs(collapse[s]["correction_bits_per_res"]) <= 0.0012 for s in ("0.0125m", "0.025m", "0.05m", "0.1m"))

    # The bias is read only from cells that stored nothing, where a negative gap can be nothing else.
    stored_nothing = _row("0.1m", 100_000, [0.30, 0.30], -0.001)
    offset = knee._tier_offset({"mdm": {"curves": {"150": [stored_nothing, rows[1]]}}, "ar": {"curves": {"150": rows}}})
    assert offset["bits_per_res"] == pytest.approx(-0.001) and offset["n_cells"] == 1 and offset["from_cells"] == ["mdm/0.1m"]
    assert knee._tier_offset({"ar": {"curves": {"150": rows}}})["bits_per_res"] is None

    supply = {"150": {"individual_bits_per_param_max": 1.0, "individual_bits_per_param_max_at": "0.0125m"}}
    knee._apply_tier_offset({"ar": {"curves": {"150": rows}, "in_sweep_supply": supply}}, offset, 12_000_000)
    # Subtracting a negative bias raises the storage read at the knee, and only there.
    assert supply["150"]["individual_bits_per_param_max_tier_offset_corrected"] == pytest.approx(
        12_000_000.0 * (0.0042 + 0.001) / 12_500
    )


def test_family_count_offset_is_read_on_the_rising_side_with_every_run_pairing() -> None:
    """The plateau top is flat, so the two corpora are set side by side below it, where the curve is resolved."""
    smaller = [_row("0.0125m", 12_500, [0.2988, 0.2980], 0.004), _row("0.05m", 50_000, [0.3029, 0.3030], 0.015)]
    larger = [_row("0.0125m", 12_500, [0.2998, 0.3009], 0.004), _row("0.05m", 50_000, [0.3100, 0.3101], 0.015)]
    law = math.log(1.8)  # the published law puts the larger corpus's knee 1.8x higher
    rising = knee._rising_side_offset(larger, smaller, column="delta_h_reuse_by_seed", law_log_ratio=law)
    assert rising["at_or_below"] == "0.05m" and set(rising["by_capacity"]) == {"0.0125m", "0.05m"}
    point = rising["by_capacity"]["0.0125m"]
    assert point["offset_bits_per_res"] == pytest.approx(0.30035 - 0.2984)
    assert point["offset_range"] == pytest.approx([0.2998 - 0.2988, 0.3009 - 0.2980])
    # A knee shifted toward larger capacity reads lower on a rising curve, so a positive offset contradicts it.
    assert point["n_pairings"] == 4 and point["n_pairings_against_law"] == 4
    # The same runs on the shared test set: the basis that does not carry the difference between two holdouts.
    common = knee._rising_side_offset(larger, smaller, column="common_holdout_delta_h_reuse_by_seed", law_log_ratio=law)
    assert common["by_capacity"]["0.0125m"]["offset_bits_per_res"] == pytest.approx(point["offset_bits_per_res"] + 0.001)
    # Capacities above the smaller corpus's best are off the rising side and are left out.
    assert "0.05m" not in knee._rising_side_offset(larger, smaller[:1], column="delta_h_reuse_by_seed", law_log_ratio=law)["by_capacity"]


def test_worker_runs_only_specs_of_its_world_size(tmp_path: Path, compact_bundle: ProspectiveNaturalBundle) -> None:
    mine = _spec("mlm_15", epochs=1, trajectory_epochs=(1,))
    other = _spec("ar", run_id="knee_needs_eight_gpus", world_size=8, epochs=1, trajectory_epochs=(1,))
    knee.write_knee_queue([other, mine], tmp_path / "queue.json", design={})
    argv = ["run-worker", "--queue-json", str(tmp_path / "queue.json"), "--out-dir", str(tmp_path / "out")]
    argv += ["--bundle-dir", str(compact_bundle.root), "--device", "cpu"]
    assert cli_main(argv) == 0
    assert knee.is_knee_run_completed(tmp_path / "out" / "runs", mine.run_id)
    assert not (tmp_path / "out" / "checkpoints" / other.run_id).exists() and not list((tmp_path / "out" / "leases").glob("*.json"))
    again = knee.run_knee_worker(tmp_path / "queue.json", tmp_path / "out", bundle_dir=compact_bundle.root, device="cpu")
    assert again["completed_run_ids"] == [] and again["already_complete_run_ids"] == [mine.run_id]


GRID_P = np.asarray([0.1e6, 0.5e6, 2e6, 8e6, 35e6, 150e6])


def _turnover_curve(p: np.ndarray, knee_p: float) -> np.ndarray:
    return 0.40 - 0.015 * (np.log(p) - math.log(knee_p)) ** 2


def _saturating_curve(p: np.ndarray, knee_p: float) -> np.ndarray:
    return 0.35 + 0.05 * np.minimum(np.log(p) - math.log(knee_p), 0.0)


def test_knee_estimators_on_curves_with_and_without_an_interior_maximum() -> None:
    log_p = np.log(GRID_P)
    turnover = knee.interior_maximum(log_p, _turnover_curve(GRID_P, 3.0e6))
    assert turnover["position"] == "interior" and turnover["p"] == pytest.approx(3.0e6, rel=1e-9)
    assert turnover["value"] == pytest.approx(0.40) and turnover["grid_p"] == pytest.approx(2.0e6)
    # A two-segment fit locates kinks: on a parabola its breakpoint is the grid centre wherever the vertex is.
    for vertex in (0.5e6, 3.0e6, 30.0e6):
        smooth = knee.two_segment_elbow(log_p, _turnover_curve(GRID_P, vertex))
        assert smooth["p"] == pytest.approx(math.sqrt(0.1e6 * 150e6), rel=0.05) and smooth["smooth_curvature"]

    ripple = np.asarray([0.0, 0.0, 0.0, 0.004, -0.003, 0.0])  # seed-sized noise on the plateau is not a turnover
    plateau = _saturating_curve(GRID_P, 1.5e6) + ripple
    assert knee.interior_maximum(log_p, plateau) == {
        "position": "none_up_to_largest_capacity",
        "p": None,
        "value": pytest.approx(0.354),
        "grid_p": pytest.approx(8.0e6),
        "drop_to_largest_capacity": pytest.approx(0.004),
    }
    elbow = knee.two_segment_elbow(log_p, _saturating_curve(GRID_P, 1.5e6))
    assert elbow["p"] == pytest.approx(1.5e6, rel=0.03) and elbow["rss_reduction"] == pytest.approx(1.0, abs=1e-3)
    assert not elbow["smooth_curvature"]
    assert elbow["slope_below_per_decade"] == pytest.approx(0.05 * math.log(10.0), rel=0.02)
    assert elbow["slope_above_per_decade"] == pytest.approx(0.0, abs=2e-3)

    line = knee.two_segment_elbow(log_p, 0.3 + 0.03 * np.log10(GRID_P))  # log-linear: no curvature to locate
    assert line["slope_below_per_decade"] == pytest.approx(line["slope_above_per_decade"]) == pytest.approx(0.03)
    assert line["rss_reduction"] is None
    assert knee.interior_maximum(log_p, 0.3 + 0.03 * np.log10(GRID_P))["position"] == "none_up_to_largest_capacity"
    assert knee.interior_maximum(log_p, 0.5 - 0.03 * np.log10(GRID_P))["position"] == "below_smallest_capacity"
    assert knee.two_segment_elbow(log_p[:3], [0.1, 0.2, 0.25]) is None

    seeds = [[v - 0.004, v + 0.004] for v in _turnover_curve(GRID_P, 3.0e6)]
    boot = knee.bootstrap_knees(log_p, seeds, n_draws=400, rng=np.random.default_rng(0))
    low, high = boot["interior_maximum"]["p_interval_95"]
    assert low < 3.0e6 < high and high / low < 2.0 and boot["interior_maximum"]["fraction_of_draws"] == 1.0
    assert boot["seed_sd"] == {"sd": pytest.approx(0.004 * math.sqrt(2.0)), "df": 6} and boot["elbow"]["p_interval_95"][0] > 0.5e6
    single = knee.bootstrap_knees(log_p, [[v] for v in _turnover_curve(GRID_P, 3.0e6)], n_draws=50, rng=np.random.default_rng(0))
    assert single["seed_sd"] == {"sd": None, "df": 0} and single["interior_maximum"] is None  # no replicate, no interval

    epochs = knee.trajectory_epoch_summary(
        [2, 5, 14, 25, 40],
        shared=[0.10, 0.27, 0.30, 0.30, 0.29],
        reuse=[0.12, 0.33, 0.38, 0.37, 0.35],
        individual=[0.0, 0.01, 0.04, 0.16, 0.40],
    )
    assert epochs["E_gen"] == pytest.approx(5.0) and not epochs["E_gen_at_first_readout"]  # 0.27 = 90% of the 0.30 peak
    assert epochs["E_mem"] == pytest.approx(math.exp(math.log(14) + 0.5 * math.log(25 / 14)))  # 0.10 halfway in log epoch
    assert epochs["W"] == pytest.approx(epochs["E_mem"] / 5.0)
    assert epochs["epoch_of_peak_reuse"] == 14 and epochs["reuse_turned_over"]


def _smooth_hinge_curve(p: np.ndarray, knee_p: float, *, width: float, end_slope: float = 0.0) -> np.ndarray:
    """A rise at 0.05 bits/res per e-fold that bends over `width` e-folds at `knee_p` to `end_slope`."""
    u = np.log(p) - math.log(knee_p)
    return 0.35 + 0.05 * u - (0.05 - end_slope) * width * np.logaddexp(0.0, u / width)


def test_smooth_hinge_knees_move_one_for_one_with_a_horizontal_shift() -> None:
    log_p = np.log(GRID_P)
    shifts = (1.0, 2.0, 3.7, 8.0)

    def _knees(y: np.ndarray, which: str) -> dict:
        return knee.smooth_hinge_knees(log_p, y)[which]

    # A smooth saturating curve has no interior maximum; its bend centre and its half-slope capacity coincide.
    saturating = [_smooth_hinge_curve(GRID_P, 2.5e6 * s, width=1.0) for s in shifts]
    half = [_knees(y, "half_slope") for y in saturating]
    assert all(h["position"] == "inside_grid" and h["max_slope_observed_fraction"] > 0.95 for h in half)
    assert [h["p"] for h in half] == pytest.approx([2.5e6 * s for s in shifts], rel=1e-6)
    assert [_knees(y, "bend_center")["p"] for y in saturating] == pytest.approx([2.5e6 * s for s in shifts], rel=1e-6)
    assert all(knee.interior_maximum(log_p, y)["p"] is None for y in saturating)
    rescaled = knee.smooth_hinge_knees(log_p, 3.0 * saturating[0] + 0.1)  # the gain rescaled
    assert rescaled["half_slope"]["p"] == pytest.approx(2.5e6, rel=1e-6) and rescaled["bend_center"]["p"] == pytest.approx(2.5e6, rel=1e-6)
    elbows = [knee.two_segment_elbow(log_p, y)["p"] for y in saturating]  # the two-segment breakpoint lags the shift
    assert math.log(elbows[-1] / elbows[0]) < math.log(8.0) - 0.5

    # A smooth turnover (end slope -3 times the rise): the bend centre follows the shift, the slope halves a fixed
    # 7^-0.7 below it, and the interior maximum lies between the two.
    turnover = [_smooth_hinge_curve(GRID_P, 2.5e6 * s, width=0.7, end_slope=-0.15) for s in shifts]
    assert [_knees(y, "bend_center")["p"] for y in turnover] == pytest.approx([2.5e6 * s for s in shifts], rel=1e-6)
    half = [_knees(y, "half_slope")["p"] for y in turnover]
    assert half == pytest.approx([2.5e6 * s * 7.0**-0.7 for s in shifts], rel=1e-6)
    tops = [knee.interior_maximum(log_p, y)["p"] for y in turnover]
    assert all(1.4 < top / h < 2.0 and top < 2.5e6 * s for top, h, s in zip(tops, half, shifts))

    # A parabola has a vertex but neither a maximum slope nor a bend centre: its curvature is constant, the fitted
    # centre would follow the grid, and both knees are withheld. Its knee is the interior maximum.
    for vertex in (0.5e6, 3.0e6, 30.0e6, 600.0e6):
        none = knee.smooth_hinge_knees(log_p, _turnover_curve(GRID_P, vertex))
        assert none["bend_center"]["p"] is None and none["bend_center"]["position"] == "bend_not_resolved"
        assert none["half_slope"]["p"] is None and none["half_slope"]["position"] == "max_slope_not_observed"
        assert none["half_slope"]["max_slope_observed_fraction"] < 0.8 and none["fit"]["rss"] < 1e-6
    vertices = [knee.interior_maximum(log_p, _turnover_curve(GRID_P, 3.0e6 * s))["p"] for s in (1.0, 2.0, 3.7)]
    assert vertices == pytest.approx([3.0e6, 6.0e6, 11.1e6], rel=1e-9)

    kink = knee.smooth_hinge_knees(log_p, _saturating_curve(GRID_P, 1.5e6))
    assert kink["half_slope"]["p"] == pytest.approx(1.5e6, rel=1e-6) and kink["bend_center"]["p"] == pytest.approx(1.5e6, rel=1e-6)
    line = knee.smooth_hinge_knees(log_p, 0.3 + 0.03 * np.log10(GRID_P))  # log-linear: nothing bends
    assert line["half_slope"]["p"] is None and line["bend_center"]["position"] == "no_bend_after_a_rise"
    one_sided = knee.smooth_hinge_knees(log_p, _smooth_hinge_curve(GRID_P, 60.0e6, width=1.0))  # the grid ends inside the bend
    assert one_sided["bend_center"]["position"] == "bend_not_resolved" and one_sided["bend_center"]["grid_margin_widths"] < 1.0
    assert knee.smooth_hinge_knees(log_p[:5], saturating[0][:5]) is None

    seeds = [[v - 0.002, v + 0.002] for v in _smooth_hinge_curve(GRID_P, 2.5e6, width=0.8)]
    boot = knee.bootstrap_knees(log_p, seeds, n_draws=400, rng=np.random.default_rng(0))
    for which in ("half_slope", "bend_center"):
        assert boot[which]["p_interval_95"][0] < 2.5e6 < boot[which]["p_interval_95"][1] and boot[which]["fraction_of_draws"] > 0.8


def test_shared_shape_fit_measures_knee_ratios_and_tests_the_shared_shape() -> None:
    log_p = np.log(GRID_P)
    rng = np.random.default_rng(0)

    def _fit(curves: dict[str, np.ndarray]) -> dict:
        seeds = {o: [[v - 0.001, v + 0.001] for v in y] for o, y in curves.items()}
        return knee.shared_shape_fit(dict.fromkeys(curves, log_p), seeds, n_draws=200, rng=rng)

    def _ratio(fit: dict, pair: str) -> float | None:
        value = fit["log_knee_ratio"][pair]["value"]
        return None if value is None else math.exp(value)

    # Shifted copies of one shape, each with its own rise and level. `mdm` shows only the start of its bend, so it
    # has no bend centre of its own, and is located through the shape the other two resolve.
    copies = {
        "ar": _smooth_hinge_curve(GRID_P, 1.4e6, width=1.0),
        "mlm_15": 0.2 + 1.6 * _smooth_hinge_curve(GRID_P, 7.0e6, width=1.0),
        "mdm": 0.5 + 0.6 * _smooth_hinge_curve(GRID_P, 60.0e6, width=1.0),
    }
    fit = _fit(copies)
    assert fit["n_parameters"] == {"shared_shape": 11, "separate_shapes": 15} and fit["n_points"] == 18
    assert fit["shape"]["transition_width_efolds"] == pytest.approx(1.0, rel=1e-5)
    assert fit["shape"]["end_to_rise_slope_ratio"] == pytest.approx(0.0, abs=1e-5)
    assert fit["shape"]["bend_resolved_by"] == ["ar", "mlm_15"] and fit["locations"]["mdm"]["position"] == "inside_grid"
    assert [_ratio(fit, pair) for pair in ("mlm_15/ar", "mdm/ar", "mdm/mlm_15")] == pytest.approx([5.0, 60.0 / 1.4, 60.0 / 7.0], rel=1e-5)
    for pair, truth in (("mlm_15/ar", 5.0), ("mdm/ar", 60.0 / 1.4)):
        low, high = fit["log_knee_ratio"][pair]["interval_95"]
        assert low < math.log(truth) < high and high - low < 1.0 and fit["log_knee_ratio"][pair]["fraction_of_draws"] > 0.9
    assert fit["collapse"]["shapes_differ"] is False and abs(fit["collapse"]["excess_mean_square_over_seed_variance"]) < 1e-6
    assert fit["collapse"]["n_shape_constraints"] == 4 and fit["collapse"]["seed_degrees_of_freedom"] == 18

    # A sharp turnover against smooth plateaus: no shared shape, which the excess over the separate fits shows.
    unlike = _fit({**copies, "ar": _smooth_hinge_curve(GRID_P, 1.4e6, width=0.3, end_slope=-0.10)})
    assert unlike["collapse"]["shapes_differ"] is True
    assert unlike["collapse"]["excess_mean_square_over_seed_variance"] > 10.0 * unlike["collapse"]["critical_value"]
    assert unlike["collapse"]["separate_shapes"]["ar"]["transition_width_efolds"] == pytest.approx(0.3, rel=1e-4)

    # Parabolas share a shape but resolve no bend: no location is determined and no ratio is read.
    parabolas = _fit({o: _turnover_curve(GRID_P, v) for o, v in (("ar", 1.0e6), ("mlm_15", 5.0e6), ("mdm", 15.0e6))})
    assert parabolas["shape"]["bend_resolved_by"] == [] and parabolas["collapse"]["shapes_differ"] is False
    assert all(entry == {"value": None, "interval_95": None, "fraction_of_draws": 0.0} for entry in parabolas["log_knee_ratio"].values())

    # A curve that is still log-linear has its bend above the grid: that is fitted as such, and only the other ratio is read.
    rising = _fit({**copies, "mdm": 0.2 + 0.03 * (log_p - log_p[0])})
    assert rising["locations"]["mdm"]["position"] == "above_largest_capacity" and rising["collapse"]["shapes_differ"] is False
    assert _ratio(rising, "mdm/ar") is None and _ratio(rising, "mlm_15/ar") == pytest.approx(5.0, rel=0.02)

    assert knee.shared_shape_fit({"ar": log_p, "mdm": log_p[:5]}, {"ar": [[0.1]] * 6, "mdm": [[0.1]] * 5}, n_draws=10, rng=rng) is None

    # Two corpora of one objective on grids of their own. The larger follows the same rise to a knee 1.8 times
    # higher, so the curves coincide below the knee and its level is higher by that stretch of the rise only.
    smaller_p = np.concatenate([[0.05e6], GRID_P])
    curves = {"m2048": _smooth_hinge_curve(GRID_P, 1.8 * 1.4e6, width=1.0) + 0.05 * math.log(1.8), "m512": _smooth_hinge_curve(smaller_p, 1.4e6, width=1.0)}
    assert curves["m2048"][0] == pytest.approx(curves["m512"][1], abs=2e-3)
    corpora = knee.shared_shape_fit(
        {"m2048": log_p, "m512": np.log(smaller_p)},
        {o: [[v - 0.001, v + 0.001] for v in y] for o, y in curves.items()},
        pairs=(("m2048", "m512"),),
        level_ratios=True,
        n_draws=200,
        rng=rng,
    )
    assert corpora["curves"] == ["m2048", "m512"] and list(corpora["log_knee_ratio"]) == ["m2048/m512"] and "log_level_ratio" not in fit
    assert math.exp(corpora["log_knee_ratio"]["m2048/m512"]["value"]) == pytest.approx(1.8, rel=1e-5)
    levels = {o: entry["level"] for o, entry in corpora["locations"].items()}
    assert levels == pytest.approx({"m2048": 0.35 + 0.05 * math.log(1.8), "m512": 0.35}, abs=1e-6)
    level = corpora["log_level_ratio"]["m2048/m512"]
    assert level["value"] == pytest.approx(math.log(levels["m2048"] / levels["m512"]), abs=1e-9)
    assert level["interval_95"][0] < level["value"] < level["interval_95"][1] < math.log(1.8)


def test_analysis_aligns_knees_on_supply_from_partial_results(tmp_path: Path) -> None:
    """Three objectives whose knees sit at `K / c`: raw knees spread 15x, `c(t) P*` does not.

    Epoch 14: every curve is capacity-limited (rise, then plateau). Epoch 40: every curve has turned over.
    Epoch 60: `ar` has turned over while the masked objectives saturate smoothly, so the shapes differ.
    A second corpus (`ar` only, epoch 14) bends 1.8 times higher in `P` and reaches the same level.
    """
    supply = {"ar": 3.0, "mlm_15": 0.6, "mdm": 0.2}
    knee_p = {o: 3.0e6 / c for o, c in supply.items()}  # 1M, 5M, 15M
    scales = ["0.1m", "0.5m", "2m", "8m", "35m", "150m"]
    out = tmp_path / "sweep"

    def _receipt(folder: str, run_id: str, spec: dict, corpus: dict, p: float, trajectory: list[dict]) -> None:
        doc = {
            "schema": knee.RUN_RECEIPT_SCHEMA, "synthetic": True,
            "status": "complete" if folder == "runs" else "running",
            "run_id": run_id,
            "run_spec": spec,
            "corpus": corpus,
            "parameter_counts": {"n_params_total": int(p), "n_params_core": int(0.99 * p), "n_params_active_core": int(0.99 * p)},
            "trajectory": trajectory,
        }
        knee.write_json_with_sha256(out / folder / f"{run_id}.json", doc)

    def _point(objective: str, p: float, epoch: int, offset: float, knee_shift: float = 1.0) -> dict:
        early = epoch < 40
        if epoch == 60 and objective != "ar":
            reuse = float(_smooth_hinge_curve(np.asarray(p), knee_p[objective], width=0.5)) + offset
        else:
            reuse = float((_saturating_curve if early else _turnover_curve)(np.asarray(p), knee_shift * knee_p[objective])) + offset
        individual = 0.02 if early else 0.05 + (0.10 if p > knee_p[objective] else 0.0)
        l_h = LOG2_20 - reuse
        return {
            "epoch": epoch, "L_F": l_h + 0.08, "L_F_cal": l_h + 0.08, "Delta_cal": 0.0, "T_F_star": 1.0, "L_H": l_h, "L_H_cal": l_h,
            "L_T": l_h - individual - 0.03, "L_T_cal": l_h - individual,  # calibration deflates the memorized part
            "delta_h_shared_cal": reuse - 0.08, "delta_h_family": 0.08, "delta_h_reuse": reuse, "delta_h_individual": individual,
            "frozen_probes": {"burial_r2": 0.2, "contact_auroc": 0.6, "contact_p_at_l": 0.1, "contact_p_at_l5": None},
        }  # fmt: skip

    natural = {"kind": knee.CORPUS_NATURAL, "m_superfamilies": 512, "realized_d_tokens": 12_000_000}
    for objective in knee.OBJECTIVES:
        for scale_id, p in zip(scales, GRID_P):
            for seed, offset in ((1, 0.001), (2, -0.001)):
                # The second seed of the two largest capacities is still running and has only reached epoch 14.
                partial = seed == 2 and p >= 35e6
                _receipt(
                    "partial_runs" if partial else "runs",
                    f"knee_m512_{objective}_{scale_id}_seed{seed}",
                    {"objective": objective, "scale_id": scale_id, "seed": seed},
                    natural,
                    p,
                    [_point(objective, p, epoch, offset) for epoch in ((14,) if partial else (14, 40, 60))],
                )
        for scale_id, zero in (("2m", False), ("8m", objective == "mdm")):  # the 8m pool measured no MDM memorization
            c = 0.0 if zero else supply[objective]
            _receipt(
                "runs",
                f"knee_random_pool_{objective}_{scale_id}_seed1",
                {"objective": objective, "scale_id": scale_id, "seed": 1, "warmup_steps": 250},
                {"kind": knee.CORPUS_RANDOM_POOL, "realized_d_tokens": 3_200_000},
                2.0e6,
                [_pool_point(e, (98 if scale_id == "8m" else 25) * e, c, c) for e in (14, 40, 60)],
            )

    second = {"kind": knee.CORPUS_NATURAL, "m_superfamilies": 2048, "realized_d_tokens": 12_000_000}
    for scale_id, p in zip(scales, GRID_P):
        for seed, offset in ((1, 0.001), (2, -0.001)):
            point = _point("ar", p, 14, offset, knee_shift=1.8)
            # Its own unseen homologs are 0.02 bits/res harder than the first corpus's, which it also reads out.
            point["common_holdout"] = {"delta_h_reuse": point["delta_h_reuse"]}
            point.update({"delta_h_reuse": point["delta_h_reuse"] - 0.02, "L_H": point["L_H"] + 0.02, "L_H_cal": point["L_H_cal"] + 0.02})
            _receipt("runs", f"knee_m2048_ar_{scale_id}_seed{seed}", {"objective": "ar", "scale_id": scale_id, "seed": seed}, second, p, [point])

    # A cut of the bundle the compact corpus was cut from: the same family count at another size, which is a
    # corpus of its own and not a further seed of the compact one.
    source_corpus = {"kind": knee.CORPUS_NATURAL, "m_superfamilies": 512, "source_d_tokens": 64_000_000, "realized_d_tokens": 64_000_000}
    for scale_id, p in zip(scales, GRID_P):
        _receipt(
            "runs", f"knee_m512_d64m_ar_{scale_id}_seed1", {"objective": "ar", "scale_id": scale_id, "seed": 1},
            source_corpus, p, [_point("ar", p, 14, 0.004)],
        )  # fmt: skip
    # The nested subsample holds the second corpus's residues per superfamily, and four times its epochs are
    # that corpus's optimizer steps: 14 epochs of 12M residues are 56 of 3M.
    nested_corpus = {"kind": knee.CORPUS_NATURAL, "m_superfamilies": 512, "nested_d_tokens": 3_000_000, "realized_d_tokens": 3_000_000}
    for scale_id, p in zip(scales, GRID_P):
        for seed, offset in ((1, 0.001), (2, -0.001)):
            point = _point("ar", p, 56, offset, knee_shift=1.8)
            _receipt(
                "runs", f"knee_m512_d3m_ar_{scale_id}_seed{seed}", {"objective": "ar", "scale_id": scale_id, "seed": seed},
                nested_corpus, p, [point],
            )  # fmt: skip

    root = tmp_path / "checkout"
    law = {"K_shared_bits": 28_527_267.0, "alpha_hat": 0.77537, "M_full": 4096, "K_spec_full_bits": 158_744.0 * 4096**0.77537}
    knee.write_json_with_sha256(
        root / PUBLISHED_SIZING_REL_PATH,
        {"superfamily_demand_extrapolation": {**law, "K_useful_full_bits": law["K_shared_bits"] + law["K_spec_full_bits"]}},
    )
    for name, c in (("ar", 3.6), ("mlm", 0.7)):
        (root / "prior").mkdir(parents=True, exist_ok=True)
        prior = {
            "n_params_total": 8_000_000, "epoch_done": 1500, "multiplier": 2.0, "lr_schedule": "wsd", "e_takeoff": 10,
            "final_eval": {"bits_per_total_param": c, "bits_per_non_emb_param": c + 0.01},
            "evaluations": [{"epoch": 40, "bits_per_total_param": c / 2.0}, {"epoch": 1500, "bits_per_total_param": c}],
        }  # fmt: skip
        (root / "prior" / f"{name}.json").write_text(json.dumps({**prior, **({"optimizer": "muon"} if name == "ar" else {})}), encoding="utf-8")
    for i, p in enumerate((1e6, 4e6, 20e6, 125e6)):  # the finished 64M-token, 14-epoch demand calibration: log-linear
        reference = {
            "status": "complete", "m_superfamilies": 512, "config_id": "config_a_dense_attnres_mlm15", "scale_id": f"ref{i}",
            "run_spec": {"epochs": 14}, "realized_dataset_d_tokens": 64_000_000, "parameter_counts": {"n_params_total": int(p)},
            "H_0": LOG2_20, "L_H_cal": LOG2_20 - 0.39 - 0.04 * math.log10(p / 1e6), "delta_h_individual": 0.012, "Delta_cal": 0.0,
        }  # fmt: skip
        (root / "reference_runs").mkdir(parents=True, exist_ok=True)
        (root / "reference_runs" / f"ref{i}.json").write_text(json.dumps(reference), encoding="utf-8")
    design = knee.load_knee_design()
    design = {
        **design,
        "mlm_reference_runs_dir": "reference_runs",
        "prior_supply_receipts": {
            "root": "prior",
            "optimizer_when_unrecorded": "adamw",
            "sets": {"toy": {"ar": "ar.json", "mlm_15": "mlm.json", "mdm": "absent.json"}},
        },
        "supply_clock": {**design["supply_clock"], "reference_set": "toy"},
    }
    (tmp_path / "design.json").write_text(json.dumps(design), encoding="utf-8")
    argv = ["--design-json", str(tmp_path / "design.json"), "analyze", "--out-dir", str(out), "--receipts-root", str(root)]
    assert cli_main(argv + ["--analysis-json", str(tmp_path / "analysis.json"), "--bootstrap-draws", "200"]) == 0
    result = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    assert (tmp_path / "analysis.json.sha256").is_file()
    # 66: the six-capacity grid at three objectives and two seeds, plus the 64M cut and the nested subsample.
    assert result["inputs"]["n_receipts_complete"] == 66 and result["inputs"]["n_receipts_running"] == 6

    corpus = result["corpora"]["m512"]
    for objective in knee.OBJECTIVES:
        block = corpus["objectives"][objective]
        assert [r["n_seeds"] for r in block["curves"]["14"]] == [2] * 6 and [r["n_seeds"] for r in block["curves"]["40"]] == [2, 2, 2, 2, 1, 1]
        assert block["knees"]["14"]["interior_maximum"]["position"] == "none_up_to_largest_capacity"
        assert block["knees"]["14"]["elbow"]["p"] == pytest.approx(knee_p[objective], rel=0.03)
        assert block["knees"]["14"]["half_slope"]["p"] == pytest.approx(knee_p[objective], rel=0.01)
        assert block["knees"]["14"]["bend_center"]["p"] == pytest.approx(knee_p[objective], rel=0.01)
        assert block["knees"]["40"]["half_slope"]["position"] == "max_slope_not_observed"  # a parabola: its knee is the vertex
        assert block["knees"]["40"]["bend_center"]["position"] == "bend_not_resolved"
        assert block["regimes"]["first_epoch_with_interior_maximum"] == 40
        assert list(block["regimes"]["capacity_limited_elbow_p"]) == ["14"]
        assert list(block["regimes"]["over_capacity_maximum_p"]) == (["40", "60"] if objective == "ar" else ["40"])
        assert block["capacities"]["150m"]["E_mem"] is not None and block["capacities"]["0.1m"]["E_mem"] is None
        row = block["curves"]["40"][-1]  # in-sweep supply: D [.]_+ / P with both references
        assert row["individual_bits_per_param"] == pytest.approx(12e6 * 0.18 / 150e6)  # L_H_cal against the raw L_T
        assert row["saved_traffic_bits_per_param"] == pytest.approx(12e6 * (LOG2_20 - row["L_T"]) / 150e6)
        assert row["burial_r2"] == pytest.approx(0.2) and row["contact_p_at_l5"] is None

    assert set(corpus["alignment"]["14"]) == set(knee.KNEE_ESTIMATORS) and knee.KNEE_ESTIMATORS[0] == "bend_center"
    early = corpus["alignment"]["14"]["bend_center"]  # before any turnover: bend centres, like for like
    assert early["knee_ratio"] == pytest.approx({"mlm_15/ar": 5.0, "mdm/ar": 15.0, "mdm/mlm_15": 3.0}, rel=0.02)
    assert early["by_supply_source"]["random_pool/2m/epoch_14"]["spread_c_times_knee_p"] == pytest.approx(1.0, abs=0.02)
    late = corpus["alignment"]["40"]["interior_maximum"]  # parabolas: no bend centre, the maxima are the knees
    assert corpus["alignment"]["40"]["bend_center"]["knee_p"] == {} and corpus["alignment"]["40"]["half_slope"]["knee_p"] == {}
    # The two largest capacities rest on one seed at epoch 40, which moves the fitted vertices by a few percent.
    assert late["knee_ratio"] == pytest.approx({"mlm_15/ar": 5.0, "mdm/ar": 15.0, "mdm/mlm_15": 3.0}, rel=0.05)
    assert late["spread_raw_p"] == pytest.approx(15.0, rel=0.05)
    same_trainer = late["by_supply_source"]["random_pool/2m/epoch_40"]
    assert same_trainer["predicted_knee_ratio"] == pytest.approx({"mlm_15/ar": 5.0, "mdm/ar": 15.0, "mdm/mlm_15": 3.0})
    assert same_trainer["spread_c_times_knee_p"] == pytest.approx(1.0, abs=0.05)
    k_reuse = {m: 28_527_267.0 + 158_744.0 * m**0.77537 for m in (512, 2048)}  # 48.5 and 87.2 Mbit
    assert same_trainer["c_times_knee_p_bits"]["ar"] == pytest.approx(3.0e6, rel=0.02)  # the demand, measured at the knee
    assert same_trainer["reuse_factor"]["ar"] == pytest.approx(12e6 * 0.40 / 3.0e6, rel=0.02) and late["B_corpus_bits"]["ar"] == pytest.approx(4.8e6, rel=0.02)
    assert same_trainer["eta_published"]["ar"] == pytest.approx(3.0e6 / k_reuse[512], rel=0.02)
    no_memorization = late["by_supply_source"]["random_pool/8m/epoch_40"]  # measured zero is reported, not hidden
    assert no_memorization["predicted_knee_ratio"]["mdm/ar"] is None and no_memorization["spread_c_times_knee_p"] is None
    assert late["by_supply_source"]["prior_receipts/toy/final"]["predicted_knee_ratio"] == {"mlm_15/ar": pytest.approx(3.6 / 0.7)}
    assert late["by_supply_source"]["prior_receipts/toy/epoch_40"]["c_tot"] == {"ar": 1.8, "mlm_15": 0.35}
    assert corpus["alignment"]["14"]["elbow"]["spread_raw_p"] == pytest.approx(15.0, rel=0.05)

    prior = result["supply"]["prior_receipts"]["toy"]
    assert prior["ar"]["optimizer"] == "muon" and prior["ar"]["optimizer_recorded_in_receipt"]
    assert prior["mlm_15"]["optimizer"] == "adamw" and not prior["mlm_15"]["optimizer_recorded_in_receipt"]
    assert prior["mdm"] == {"path": "prior/absent.json", "available": False}
    contrast = corpus["mlm_15_contrast_with_demand_calibration"]
    assert contrast["epoch"] == 14 and contrast["reference"]["d_tokens"] == 64_000_000 and contrast["this_sweep"]["d_tokens"] == 12_000_000
    assert contrast["reference"]["elbow"]["slope_above_per_decade"] == pytest.approx(0.04)
    assert contrast["this_sweep"]["elbow"]["p"] == pytest.approx(knee_p["mlm_15"], rel=0.03)

    joint = corpus["shared_shape_fit"]["14"]  # the knee ratios measured directly, beside every source's prediction
    assert joint["curves"] == list(knee.OBJECTIVES) and joint["collapse"]["shapes_differ"] is False
    assert {pair: math.exp(r["value"]) for pair, r in joint["log_knee_ratio"].items()} == pytest.approx(
        {"mlm_15/ar": 5.0, "mdm/ar": 15.0, "mdm/mlm_15": 3.0}, rel=1e-3
    )
    same_trainer = joint["by_supply_source"]["random_pool/2m/epoch_14"]["mdm/ar"]
    assert same_trainer["predicted_log_knee_ratio"] == pytest.approx(math.log(15.0)) and same_trainer["log_eta_ratio"] == pytest.approx(0.0, abs=1e-3)
    assert same_trainer["log_eta_ratio_interval_95"][0] < 0.0 < same_trainer["log_eta_ratio_interval_95"][1]
    assert same_trainer["log_reuse_factor_ratio"] == pytest.approx(0.0, abs=1e-3)  # every objective plateaus at 0.35 bits/res
    earlier = joint["by_supply_source"]["prior_receipts/toy/final"]
    assert list(earlier) == ["mlm_15/ar"] and earlier["mlm_15/ar"]["log_eta_ratio"] == pytest.approx(math.log(5.0 * 0.7 / 3.6), abs=1e-3)
    assert joint["by_supply_source"]["random_pool/8m/epoch_14"]["mdm/ar"]["predicted_log_knee_ratio"] is None  # zero supply measured
    assert corpus["shared_shape_fit"]["40"]["shape"]["bend_resolved_by"] == []  # parabolas: no ratio is read
    assert corpus["shared_shape_fit"]["40"]["log_knee_ratio"]["mdm/ar"]["value"] is None
    unlike = corpus["shared_shape_fit"]["60"]  # a parabola against smooth plateaus
    assert unlike["collapse"]["shapes_differ"] is True and unlike["log_knee_ratio"]["mdm/ar"]["value"] is None
    separate = corpus["alignment"]["60"]["bend_center"]  # the fallback: the bend centres the curves have of their own
    assert sorted(separate["knee_p"]) == ["mdm", "mlm_15"] and separate["knee_ratio"] == {"mdm/mlm_15": pytest.approx(3.0, rel=0.05)}

    # The second corpus has one objective so far: no objective ratio to average yet, and only the corpora of
    # the first one's size are averaged at all.
    assert result["objective_knee_ratios_across_corpora"] == {"corpora": ["m512", "m2048"], "by_epoch": {}}

    # Each size is its own corpus: the 64M cut never joins the compact corpus's curve as a further seed.
    assert sorted(result["corpora"]) == ["m2048", "m512", "m512_d3m", "m512_d64m"]
    compact, cut = (result["corpora"][k]["objectives"]["ar"]["curves"]["14"] for k in ("m512", "m512_d64m"))
    assert [len(r["delta_h_reuse_by_seed"]) for r in compact] == [2] * 6 and [len(r["delta_h_reuse_by_seed"]) for r in cut] == [1] * 6
    assert result["corpora"]["m512_d64m"]["d_tokens"] == 64_000_000 and result["corpora"]["m512"]["d_tokens"] == 12_000_000

    # The family count moved with the depth held: the law predicts the same ratio as at one size, while a
    # demand proportional to the corpus size predicts the four times the matched-depth pair differs by.
    depth = result["cross_corpus"]["m2048_against_m512_d3m_at_matched_depth"]
    assert depth["kind"] == "depth_matched" and depth["pair"] == "m2048/m512_d3m"
    at_one_size = result["cross_corpus"]["m2048_against_m512"]["predictions"]["sizing_law_log_ratio"]
    assert depth["predictions"]["sizing_law_log_ratio"] == pytest.approx(at_one_size)
    assert depth["predictions"]["b_corpus_proportional_log_ratio"] == pytest.approx(math.log(4.0))
    assert depth["predictions"]["residues_per_superfamily"] == pytest.approx({"m2048": 12e6 / 2048, "m512_d3m": 3e6 / 512})
    at = depth["objectives"]["ar"]["14"]["read_at_epoch"]
    assert at == {"m2048": 14, "m512_d3m": 56}  # equal residues seen, which is equal optimizer steps
    # The joint fit over a pair is the machinery the one-size pair exercises above. What is new here is that the
    # pair is formed at all and read where optimizer steps match, so this asserts the ratio is offered for the
    # pair rather than a fitted value these curves were not built to resolve.
    assert "m2048/m512_d3m" in depth["objectives"]["ar"]["14"]["own_holdouts"]["shared_shape_fit"]["log_knee_ratio"]

    # The second corpus against the first, per objective: one fit gives where it bends and how high.
    cross = result["cross_corpus"]["m2048_against_m512"]
    predictions = cross["predictions"]
    assert predictions["sizing_law_log_ratio"] == pytest.approx(math.log(k_reuse[2048] / k_reuse[512])) and predictions["b_corpus_proportional_log_ratio"] == 0.0
    assert predictions["K_reuse_published_over_d_bits_per_res"] == pytest.approx({"m512": k_reuse[512] / 12e6, "m2048": k_reuse[2048] / 12e6})
    assert predictions["K_reuse_published_over_d_bits_per_res"]["m2048"] > predictions["available_bits_per_res"] == pytest.approx(LOG2_20)
    assert list(cross["objectives"]) == ["ar"] and list(cross["objectives"]["ar"]) == ["14"]
    common, own = (cross["objectives"]["ar"]["14"][basis]["shared_shape_fit"] for basis in ("common_holdout", "own_holdouts"))
    for fit in (common, own):
        assert fit["curves"] == ["m2048", "m512"] and fit["collapse"]["shapes_differ"] is False
        assert math.exp(fit["log_knee_ratio"]["m2048/m512"]["value"]) == pytest.approx(1.8, rel=1e-3)
        low, high = fit["log_knee_ratio"]["m2048/m512"]["interval_95"]
        assert 0.0 < low < math.log(1.8) < high  # the interval covers the law's ratio and excludes a demand the two corpora share
    assert math.exp(common["log_level_ratio"]["m2048/m512"]["value"]) == pytest.approx(1.0, abs=1e-3)
    assert math.exp(own["log_level_ratio"]["m2048/m512"]["value"]) == pytest.approx(0.33 / 0.35, abs=1e-3)  # the harder test set
    assert common["log_level_ratio"]["m2048/m512"]["interval_95"][1] < predictions["sizing_law_log_ratio"]
    # The fixture rises 0.05 bits/res per e-fold to a level of 0.35: along that rise the law's knee adds only 8%.
    assert common["sizing_law_log_level_ratio_along_one_rise"] == pytest.approx(
        math.log1p(0.05 * predictions["sizing_law_log_ratio"] / 0.35), abs=1e-4
    )

    reading = "\n".join(result["reading"])
    assert "would be 7.26 and 4.05 bits/res against 4.32 bits/res available in a residue at all" in reading
    assert (
        "m2048_against_m512, ar, epoch 14, common_holdout: knee ratio x1.8 (95% interval x1.6 to x1.95; covers x1.8); level ratio x1 "
        "(95% interval x0.995 to x1.01; covers x1). Along the m512 rise in log P a knee x1.8 higher raises the level by x1.08"
    ) in reading

    # A dumped reading has been read as a measurement once already, so a synthetic one says so in its first words.
    assert reading.startswith("SYNTHETIC FIXTURE RECEIPTS, NOT MEASUREMENTS. ") and result["inputs"]["synthetic"] is True

    # A unit-count ratio is read in a population, and the reading says which. These corpora hold no curated
    # protein family, so the count is of nominal labelled units, and the law's own arms are composed otherwise.
    assert "Composition of the two corpora, as a matter of record: m2048 2035 metagenome assembly groups, 0 curated protein families" in reading
    assert "varies the number of nominal labelled units in a population that is 99.4% and 99.4% metagenome assembly groups" in reading
    assert "composition-matched to 0.05%, so composition cannot account for the offset in either direction" in reading
    assert "It is not a test of the published law in the law's own composition" in reading
    assert "m512 ar, epoch 60, 6 capacities: held-out reusable gain has no bend centre (bend_not_resolved). It peaks at P = 1M" in reading
    assert "m512, epoch 60, bend_center: knees (mlm_15 5.06M, mdm 15.6M; none for ar bend_not_resolved) span 3.1x in raw P." in reading
    assert "random_pool/2m/epoch_60: 1.0x in c(t) P." in reading and "zero supply measured" in reading
    assert "shared-shape fit of ar, mlm_15, mdm" in reading and "no knee ratio is read." in reading
    assert "The shapes differ: the shared shape costs an excess mean square of" in reading and "read the separate bend centres" in reading
    assert "epoch 60, elbow: knees (ar 3.97M" in reading and "(smooth curvature: these elbows follow the grid centre)" in reading

    # Demand is measured at the knee, K = c(t) P*; D delta_h_reuse is the corpus's saved traffic, larger by the reuse factor.
    measured = corpus["demand"]["measured"]
    located = measured["ar"]["40"]["interior_maximum"]
    assert located["relation"] == "equal" and located["p"] == pytest.approx(1.0e6, rel=0.05) and located["fraction_of_draws"] == 1.0
    at_knee = located["by_supply_source"]["random_pool/2m/epoch_40"]
    assert at_knee["K_bits"] == pytest.approx(3.0e6, rel=0.05) and at_knee["reuse_factor"] == pytest.approx(located["B_corpus_bits"] / at_knee["K_bits"])
    assert corpus["demand"]["B_corpus_bits"]["ar"] == pytest.approx(12e6 * 0.40, rel=0.03)
    unturned = measured["mlm_15"]["60"]["interior_maximum"]  # no turnover up to the largest capacity: a lower bound
    assert (unturned["relation"], unturned["p"], unturned["p_interval_95"]) == ("above", GRID_P[-1], None)
    assert measured["mdm"]["40"]["interior_maximum"]["by_supply_source"]["random_pool/8m/epoch_40"]["reuse_factor"] is None  # zero supply
    assert set(measured["mlm_15"]["60"]) == {"interior_maximum", "bend_center"} and measured["mlm_15"]["60"]["bend_center"]["relation"] == "equal"
    # The load-bearing clauses: K at the knee measures what was stored rather than forecasting a requirement,
    # and the corpus's saved traffic is not a demand. Softening either is what the assertion exists to catch.
    assert "m512: K at the knee, K = c(t) P*, is realized individual storage and not a predicted requirement." in reading
    assert "B_corpus = D * delta_h_reuse is the corpus's cumulative saved traffic and no demand" in reading
    assert "m512 ar, epoch 40, over-capacity maximum: P* = 1M (95% interval 0.93M to 1.08M; a maximum inside the grid in 100% of draws)" in reading
    assert "K = 3 Mbit and reuse factor = 1.57 by random_pool/2m/epoch_40" in reading and "no demand read (zero supply measured) by random_pool/8m/epoch_40" in reading
    assert "m512 mlm_15, epoch 60, over-capacity maximum: P* > 150M; K > 1440 Mbit and reuse factor < 0.00292 by in_sweep" in reading
    # A gain that is highest at the smallest capacity bounds the knee, and with it the demand, from above.
    floor = {
        "curves": {"40": [{"n_params_total": 5.0e4}, {"n_params_total": 1.0e5}]},
        "knees": {"40": {"interior_maximum": {"p": None, "position": "below_smallest_capacity"}, "bend_center": None, "bootstrap": {}}},
    }
    tables = {"40": {"interior_maximum": {"B_corpus_bits": {"ar": 3.6e6}, "by_supply_source": {"pool": {"c_tot": {"ar": 2.0}}}}}}
    assert knee._measured_demand({"ar": floor}, tables)["ar"]["40"]["interior_maximum"] == {
        "relation": "below", "p": 5.0e4, "p_interval_95": None, "fraction_of_draws": None, "B_corpus_bits": 3.6e6,
        "by_supply_source": {"pool": {"c_tot": 2.0, "K_bits": 1.0e5, "reuse_factor": 36.0}},
    }  # fmt: skip


def test_supply_clock_states_both_clocks_before_the_pool_and_reads_it_against_them(tmp_path: Path) -> None:
    """A world in which supply follows optimizer steps: `c = 0.2 ln(steps / 1250)` once past 1,250 steps.

    The reference receipt runs 25 steps per epoch, the 8M pool 98 and the 2M pool 25. A 2,000-step warmup
    delays the 2M pool by 70 epochs.
    """
    def _c(steps: float) -> float:
        return 0.2 * max(0.0, math.log(steps / 1250.0))

    root, out = tmp_path / "checkout", tmp_path / "sweep"
    (root / "prior").mkdir(parents=True)
    evaluations = [{"epoch": e, "global_step": 25 * e, "bits_per_total_param": _c(25 * e)} for e in (10, 50, 100, 200, 400)]
    evaluations.append({"epoch": 500, "global_step": 12_500, "bits_per_total_param": 0.9})  # after the cooldown: not this sweep's schedule
    reference = {
        "n_params_total": 8_000_000, "epoch_done": 500, "multiplier": 2.0, "lr_schedule": "wsd", "optimizer": "muon",
        "warmup_steps": 2000, "batch_size_global": 2048, "cooldown_trigger_epoch": 400,
        "final_eval": {"bits_per_total_param": 0.9, "bits_per_non_emb_param": 0.9}, "evaluations": evaluations,
    }  # fmt: skip
    (root / "prior" / "mlm.json").write_text(json.dumps(reference), encoding="utf-8")
    design = knee.load_knee_design()
    design = {
        **design,
        "prior_supply_receipts": {"root": "prior", "optimizer_when_unrecorded": "adamw", "sets": {"toy": {"mlm_15": "mlm.json"}}},
        "supply_clock": {**design["supply_clock"], "reference_set": "toy"},
    }

    def _analysis() -> dict:
        return knee.analyze_knee_sweep(out, design=design, receipts_root=root, bootstrap_draws=50)

    # Before any pool receipt: both predictions, the epoch from which they differ, and the readings stated in advance.
    block = _analysis()["supply_clock"]
    assert block["steps_per_epoch"] == {"8m": 98, "2m": 25} and block["stated_before_the_pool_ran"] == design["supply_clock"]["stated_before_the_pool_ran"]
    clock = block["objectives"]["mlm_15"]
    assert clock["reference"]["steps_per_epoch"] == 25.0 and clock["separating_epoch"] == 25 and clock["measured"] == {}
    assert clock["predicted"]["14"] == pytest.approx({"passes": 0.0, "steps": _c(98 * 14)})  # 0.02 bits/param apart: not yet
    assert clock["predicted"]["60"] == pytest.approx({"passes": _c(25 * 60), "steps": _c(98 * 60)})
    assert clock["predicted"]["150"] == {"passes": pytest.approx(_c(25 * 150)), "steps": None}  # past the receipt's cooldown
    assert block["objectives"]["ar"] == {
        "reference": None, "predicted": {}, "separating_epoch": None, "measured": {}, "against_step_matched_pool": {},
        "warmup_control": None, "onset_epoch_by_pool": {}, "last_epoch_by_pool": {},
    }  # fmt: skip

    def _pool(
        run_id: str, scale_id: str, seed: int, warmup: int, epochs: tuple[int, ...], steps_per_epoch: int, delay: int = 0,
        objective: str = "mlm_15", bits_per_param: float | None = None, accuracy: float = 0.0505,
    ) -> None:  # fmt: skip
        pool_tokens, params, readout, draws = 3_200_000, 2_000_000, 1_048_576, 16
        scored = {"ar": readout, "mlm_15": round(0.15 * readout * draws), "mdm": round(0.5 * readout * draws)}[objective]
        split = {
            "n_masked_positions_evaluated" if objective == "mlm_15" else "n_positions_scored": scored,
            "total_residues": readout, "token_accuracy": accuracy,
        }  # fmt: skip
        trajectory = []
        for e in epochs:
            c_tot = _c(steps_per_epoch * max(e - delay, 1)) if bits_per_param is None else bits_per_param
            trajectory.append({
                "epoch": e, "global_step": steps_per_epoch * e, "c_tot_t": c_tot, "c_core_t": 0.0, "L_T": 4.0,
                "H_ref": LOG2_20, "H_t": LOG2_20 - c_tot * params / pool_tokens, "memorized_bits": c_tot * params,
                "splits": {"train": split},
            })  # fmt: skip
        doc = {
            "schema": knee.RUN_RECEIPT_SCHEMA, "synthetic": True, "status": "complete", "run_id": run_id,
            "run_spec": {"objective": objective, "scale_id": scale_id, "seed": seed, "warmup_steps": warmup, "eval_draws": draws},
            "corpus": {"kind": knee.CORPUS_RANDOM_POOL, "realized_d_tokens": pool_tokens},
            "architecture_meta": {"output_vocab_size": 20},
            "parameter_counts": {"n_params_total": params},
            "trajectory": trajectory,
        }  # fmt: skip
        knee.write_json_with_sha256(out / "runs" / f"{run_id}.json", doc)

    first_corpus, nested = tuple(design["trajectory_epochs"]), tuple(design["nested_corpus"]["trajectory_epochs"])
    _pool("knee_random_pool_mlm_15_8m_seed1", "8m", 1, 250, first_corpus, 98)
    _pool("knee_random_pool_mlm_15_2m_seed1", "2m", 1, 250, first_corpus, 25)
    _pool("knee_random_pool_mlm_15_2m_seed2", "2m", 2, 250, nested, 25)
    _pool("knee_random_pool_mlm_15_2m_warmup2000_seed2", "2m", 2, 2000, nested, 25, delay=70)
    # The other two objectives on the step-matched pool: ar stores most of all, and mdm scores more of every
    # pass than mlm_15 and stores nothing over the same optimizer steps.
    _pool("knee_random_pool_ar_2m_seed1", "2m", 1, 250, first_corpus, 25, objective="ar", bits_per_param=2.3, accuracy=0.3851)
    _pool("knee_random_pool_mdm_2m_seed1", "2m", 1, 250, nested, 25, objective="mdm", bits_per_param=0.0)
    result = _analysis()
    clock = result["supply_clock"]["objectives"]["mlm_15"]
    assert clock["predicted"] == block["objectives"]["mlm_15"]["predicted"]  # the receipts do not move what was predicted
    assert {e: m["nearer"] for e, m in clock["measured"].items() if int(e) >= 25} == {"25": "steps", "40": "steps", "60": "steps", "80": "steps", "100": "steps", "150": None}
    assert clock["measured"]["60"]["c_tot"] == pytest.approx(_c(98 * 60))
    # Inside the sweep: the 8M pool at epoch 60 holds what the 2M pool holds at its epoch 240, not at its epoch 60.
    matched = clock["against_step_matched_pool"]
    assert matched["60"] == pytest.approx({"measured": _c(5880), "passes": _c(1500), "steps": _c(6000), "steps_at_epoch": 240, "nearer": "steps"})
    assert matched["80"]["steps"] is None and matched["80"]["nearer"] is None  # the 2M pool has no readout at that step
    assert result["supply"]["random_pool"]["mlm_15"]["2m"]["n_runs_by_epoch"]["150"] == 2  # the control is no supply source
    assert result["supply"]["random_pool"]["mlm_15"]["2m"]["n_runs_by_epoch"]["600"] == 1
    control = clock["warmup_control"]
    assert (control["scale_id"], control["seed"]) == ("2m", 2) and control["onset_epoch"] == {"250": 80, "2000": 150, "reference": 100}
    # What each objective scores per pass, in closed form and as its own readouts scored it, and what that
    # correction does and does not account for.
    scored = result["supply_clock"]["scored_fraction_per_pass"]
    assert scored["ar"] == {"closed_form": 1.0, "measured_at_readout": pytest.approx(1.0), "n_readouts": 9, "passes_per_ar_pass": 1.0}
    assert scored["mlm_15"]["closed_form"] == 0.15 and scored["mlm_15"]["measured_at_readout"] == pytest.approx(0.15)
    assert scored["mdm"]["closed_form"] == 0.5 and scored["mdm"]["measured_at_readout"] == pytest.approx(0.5)
    assert [scored[o]["passes_per_ar_pass"] for o in ("mlm_15", "mdm")] == pytest.approx([1 / 0.15, 2.0])
    held = result["supply_clock"]["storage_against_scored_fraction"]
    assert held["scale_id"] == "2m" and held["inversions"] == [["mdm", "mlm_15"]]
    mdm, mlm = held["by_objective"]["mdm"], held["by_objective"]["mlm_15"]
    assert (mdm["bits_per_param"], mdm["train_token_accuracy"]) == (0.0, 0.0505)
    assert mdm["chance_token_accuracy"] == pytest.approx(0.05)
    # The run read is the longest horizon at the sweep's own warmup, so the control pair is never the one read.
    assert mdm["optimizer_steps"] == mlm["optimizer_steps"] == 25 * 600 and mlm["bits_per_param"] == pytest.approx(_c(15_000))
    assert mdm["readout_bits_per_res_below_uniform"] == 0.0 and mlm["readout_bits_per_res_below_uniform"] > 0.0

    # A shorter horizon is not an inversion: the objective that stored less must have had at least the steps.
    short = knee._storage_against_scored_fraction(
        [
            {"run_spec": {"objective": o, "scale_id": "2m", "warmup_steps": 250}, "architecture_meta": {"output_vocab_size": 20},
             "trajectory": [{"epoch": e, "global_step": s, "c_tot_t": c, "memorized_bits": c, "H_ref": LOG2_20, "H_t": LOG2_20, "splits": {}}]}
            for o, e, s, c in (("mdm", 150, 3_750, 0.0), ("mlm_15", 600, 15_000, 0.5))
        ],
        "2m",
        scored,
        warmup_steps=250,
    )  # fmt: skip
    assert short["inversions"] == [] and short["by_objective"]["mdm"]["train_token_accuracy"] is None

    reading = "\n".join(result["reading"])
    assert "Stated on 2026-12-10, before the pool ran." in reading and "  If it follows steps: the 8M pool holds" in reading
    assert (
        "  Passes and optimizer steps both count update opportunities and neither counts what the objective scores. "
        "Scored fraction of a pass's residues, in closed form: ar 1.000 (the readouts scored 1.000 over 9), "
        "mlm_15 0.150 (the readouts scored 0.150 over 46), mdm 0.500 (the readouts scored 0.500 over 14). "
        "Equalizing scored residues puts 6.7 mlm_15, 2.0 mdm passes to one ar pass."
    ) in reading
    assert "mdm scores a larger fraction of every pass than mlm_15 and has stored less after at least as many optimizer steps" in reading
    assert "or its readout may not see what it wrote. Training-set token accuracy is an argmax measurement" in reading
    assert "mdm scores 0.500 and holds 0.0000 bits/param at training-set token accuracy 0.0505 against 0.0500 by chance" in reading
    assert (
        "  mlm_15, 8m pool against 2m: one objective on both sides at the same tokens per parameter, batch and warmup "
        "steps, so the scored fraction and what a pass can address are identical across the comparison and neither of "
        "them can explain the gap between the two capacities."
    ) in reading
    assert "mlm_15, 8m pool at 98 steps per epoch against toy at 25 (batch 2048, 2000 warmup steps)" in reading
    assert "60: 0.036 / 0.310" in reading and "150: 0.220 / beyond the receipt; they differ by 0.05 bits/param from epoch 25." in reading
    assert "60: 0.310 (steps)" in reading and "nearer steps at 5 and nearer passes at 0 of the 5 readouts since the clocks separate." in reading
    assert (
        "mlm_15, 8m pool at epoch 60: 0.310 against the 2m pool's 0.036 at the same epoch and 0.314 at the same optimizer step "
        "(its epoch 240): nearer steps."
    ) in reading
    assert "mlm_15, 2m pool, a warmup of 250 against 2000 steps: reaches 0.05 bits/param at epoch 80 against epoch 150; the reference receipt at epoch 100." in reading


def test_corpus_pairs_name_the_comparison_each_pair_of_corpora_supports() -> None:
    """One size at two family counts, one depth at two family counts, and one family count at two sizes."""
    corpora = {
        "m512": {"m_superfamilies": 512, "d_tokens": 11_999_400},  # realized sizes, a sequence short of the target
        "m2048": {"m_superfamilies": 2048, "d_tokens": 12_000_300},
        "m512_d3m": {"m_superfamilies": 512, "d_tokens": 3_000_100},
        "m512_d64m": {"m_superfamilies": 512, "d_tokens": 64_000_000},
        "m2048_d48m": {"m_superfamilies": 2048, "d_tokens": 48_000_000},
    }
    pairs = {(larger, smaller): kind for larger, smaller, kind in knee._corpus_pairs(corpora)}
    assert pairs == {
        ("m2048", "m512"): "superfamilies",
        ("m2048", "m512_d3m"): "depth_matched",
        ("m2048_d48m", "m512"): "depth_matched",
        ("m512", "m512_d3m"): "corpus_size",
        ("m512_d64m", "m512"): "corpus_size",
        ("m512_d64m", "m512_d3m"): "corpus_size",
        ("m2048_d48m", "m2048"): "corpus_size",
    }
    # 3M at 512 families holds the residues per superfamily of 12M at 2048, and 48M at 2048 those of 12M at 512:
    # the two depths at which the family count can be moved on its own.
    for larger, smaller in (("m2048", "m512_d3m"), ("m2048_d48m", "m512")):
        depth = [corpora[k]["d_tokens"] / corpora[k]["m_superfamilies"] for k in (larger, smaller)]
        assert depth[0] == pytest.approx(depth[1], rel=1e-3)
    # Neither matched in size nor in depth is no comparison, and no corpus is its own pair.
    assert ("m2048_d48m", "m512_d64m") not in pairs and not [pair for pair in pairs if pair[0] == pair[1]]


def test_objective_knee_ratios_are_averaged_over_corpora_and_their_difference_is_tested() -> None:
    source = "random_pool/2m/epoch_14"

    def _corpus(ratio: float, half_width: float | None, predicted: float | None, **extra: object) -> dict:
        interval = None if half_width is None else [ratio - half_width, ratio + half_width]
        joint = {
            "log_knee_ratio": {"mlm_15/ar": {"value": ratio, "interval_95": interval}, "mdm/ar": {"value": None, "interval_95": None}},
            "by_supply_source": {source: {"mlm_15/ar": {"predicted_log_knee_ratio": predicted}}},
        }
        return {"shared_shape_fit": {"14": joint}, **extra}

    # A corpus of another size, at another horizon in optimizer steps at one epoch, stays out of the average.
    corpora = {
        "m512": _corpus(1.6, 0.3, 1.5, m_superfamilies=512, d_tokens=12_000_000),
        "m512_d3m": _corpus(0.2, 0.1, 1.5, m_superfamilies=512, d_tokens=3_000_000),
        "m2048": _corpus(1.4, 0.4, 1.7, m_superfamilies=2048, d_tokens=12_000_000),
    }
    pooled = knee._objective_knee_ratios_across_corpora(corpora)
    assert pooled["corpora"] == ["m512", "m2048"] and list(pooled["by_epoch"]["14"]) == ["mlm_15/ar"]  # mdm/ar is not read
    entry = pooled["by_epoch"]["14"]["mlm_15/ar"]
    assert {k: (e["value"], *e["interval_95"]) for k, e in entry["by_corpus"].items()} == {
        "m512": pytest.approx((1.6, 1.3, 1.9)),
        "m2048": pytest.approx((1.4, 1.0, 1.8)),
    }
    assert entry["mean"]["value"] == pytest.approx(1.5) and entry["mean"]["interval_95"] == pytest.approx([1.25, 1.75])  # 0.5 / 2
    assert entry["difference"]["m2048/m512"]["value"] == pytest.approx(-0.2)
    assert entry["difference"]["m2048/m512"]["interval_95"] == pytest.approx([-0.7, 0.3]) and entry["corpora_agree"] is True
    assert entry["predicted_log_knee_ratio"] == {source: pytest.approx(1.6)}
    reading = knee._objective_ratio_reading(pooled)
    assert reading[0].startswith("Objective knee ratios over m512 and m2048, epoch 14:")
    assert reading[1] == (
        "  mlm_15/ar: m512 x4.95, m2048 x4.06; mean x4.48 (95% interval x3.49 to x5.75; covers random_pool/2m/epoch_14 x4.95); "
        "m2048/m512 x0.819 (95% interval x0.497 to x1.35; covers x1): the corpora agree."
    )

    kinds = {"m_superfamilies": 2048, "d_tokens": 12_000_000}
    corpora["m2048"] = _corpus(0.9, 0.4, None, **kinds)  # a corpus that bends elsewhere, and a source with no prediction there
    entry = knee._objective_knee_ratios_across_corpora(corpora)["by_epoch"]["14"]["mlm_15/ar"]
    assert entry["corpora_agree"] is False and entry["difference"]["m2048/m512"]["interval_95"][1] < 0.0 and entry["predicted_log_knee_ratio"] == {}
    corpora["m2048"] = _corpus(1.4, None, 1.7, **kinds)  # no replicated capacity: values without intervals, and no verdict
    entry = knee._objective_knee_ratios_across_corpora(corpora)["by_epoch"]["14"]["mlm_15/ar"]
    assert entry["mean"] == {"value": pytest.approx(1.5), "interval_95": None} and entry["corpora_agree"] is None
    assert "no interval to judge whether the corpora agree" in knee._objective_ratio_reading({"corpora": ["m512", "m2048"], "by_epoch": {"14": {"mlm_15/ar": entry}}})[1]
    assert knee._objective_knee_ratios_across_corpora({"m512": corpora["m512"]}) == {"corpora": ["m512"], "by_epoch": {}}


def test_supply_comparison_separates_capacity_expansion_from_write_speed(tmp_path: Path) -> None:
    """Config B writes twice as fast as Config A early and holds half as much per total parameter in the end.

    The curve of each configuration bends at `demand / c(E)`. At a matched horizon Config B therefore bends at
    half of Config A's capacity at epoch 14, at the same capacity at epoch 40 and at twice it at epoch 100;
    the calibrated peaks sit at the last readout (below 35M parameters) and follow the asymptotic supply.
    """
    supply = {CONFIG_A_ID: {14: 0.25, 40: 0.5, 100: 1.0}, CONFIG_B_ID: {14: 0.5, 40: 0.5, 100: 0.5}}
    dense = {CONFIG_A_ID: 0.99, CONFIG_B_ID: 1.0 / 3.0}  # the active core's share of the total parameters
    grid = {"0.1m": 0.1e6, "0.2m": 0.2e6, "0.5m": 0.5e6, "1m": 1e6, "2m": 2e6, "4m": 4e6, "8m": 8e6, "16m": 16e6, "35m": 35e6, "70m": 70e6, "150m": 150e6}  # fmt: skip
    out = tmp_path / "sweep"

    def _receipt(run_id: str, config_id: str, scale_id: str, seed: int, corpus: dict, p: float, trajectory: list[dict]) -> None:
        doc = {
            "schema": knee.RUN_RECEIPT_SCHEMA, "synthetic": True, "status": "complete", "run_id": run_id, "corpus": corpus, "trajectory": trajectory,
            "run_spec": {
                "objective": "mlm_15", "scale_id": scale_id, "seed": seed, "warmup_steps": 250,
                **({"config_id": config_id} if config_id == CONFIG_B_ID else {}),
            },
            "parameter_counts": {"n_params_total": int(p), "n_params_core": int(dense[config_id] * p), "n_params_active_core": int(dense[config_id] * p)},
        }  # fmt: skip
        knee.write_json_with_sha256(out / "runs" / f"{run_id}.json", doc)

    def _point(config_id: str, p: float, epoch: int, offset: float) -> dict:
        reuse = float(_smooth_hinge_curve(np.asarray(p), 3.0e6 / supply[config_id][epoch], width=0.5)) + offset
        individual = {14: 0.02, 40: 0.04, 100: 0.08 if p >= 0.5e6 else 0.045}[epoch]
        l_h = LOG2_20 - reuse
        return {
            "epoch": epoch, "L_F": l_h + 0.08, "L_F_cal": l_h + 0.08, "L_H": l_h, "L_H_cal": l_h, "L_T": l_h - individual, "L_T_cal": l_h - individual,
            "Delta_cal": 0.3 if epoch == 100 and p >= 35e6 else 0.0, "T_F_star": 1.0,  # the largest capacities end miscalibrated
            "delta_h_shared_cal": reuse - 0.08, "delta_h_family": 0.08, "delta_h_reuse": reuse, "delta_h_individual": individual, "frozen_probes": None,
        }  # fmt: skip

    natural = {"kind": knee.CORPUS_NATURAL, "m_superfamilies": 512, "realized_d_tokens": 12_000_000}
    for config_id, tag in knee.CONFIG_RUN_ID_TAGS.items():
        for scale_id, p in grid.items():
            for seed, offset in ((1, 0.001), (2, -0.001))[: 2 if scale_id in ("0.1m", "0.5m", "2m", "8m", "35m", "150m") else 1]:
                trajectory = [_point(config_id, p, epoch, offset) for epoch in (14, 40, 100)]
                _receipt(f"knee_m512_mlm_15{tag}_{scale_id}_seed{seed}", config_id, scale_id, seed, natural, p, trajectory)
        pool = [_pool_point(e, 25 * e, c, c / dense[config_id]) for e, c in supply[config_id].items()]
        _receipt(f"knee_random_pool_mlm_15{tag}_2m_seed1", config_id, "2m", 1, {"kind": knee.CORPUS_RANDOM_POOL, "realized_d_tokens": 3_200_000}, 2.0e6, pool)

    # The demand matrix's long calibration of the two configurations: 1.0 and 0.5 bits per total parameter.
    pool_tokens, p_total = 6_400_000, 8_000_000
    (tmp_path / "random_supply").mkdir()
    for config_id, c in ((CONFIG_A_ID, 1.0), (CONFIG_B_ID, 0.5)):
        record = {
            "config_id": config_id, "d_rand_tokens": pool_tokens, "seed": 1, "epochs": 8000, "trajectory_epoch_grid": [4000, 8000], "readout": {},
            "memorization_reference": SUPPLY_REFERENCE_PROTOCOL, "parameter_counts": {"n_params_total": p_total},
            "trajectory": [
                {"epoch": e, "L_train": LOG2_20 - share * c * p_total / pool_tokens, "L_objective_epoch_mean": 4.0, "L_heldout_raw": 4.4,
                 "L_heldout_cal": LOG2_20, "T_heldout": 2.0, "H_unigram": LOG2_20}
                for e, share in ((4000, 0.8), (8000, 1.0))
            ],
        }  # fmt: skip
        (tmp_path / "random_supply" / f"random_supply_{config_id}_8m_d{pool_tokens}_ep8000_s1.json").write_text(json.dumps(record), encoding="utf-8")

    argv = ["analyze", "--out-dir", str(out), "--receipts-root", str(tmp_path), "--analysis-json", str(tmp_path / "analysis.json")]
    assert cli_main(argv + ["--random-supply-dir", str(tmp_path / "random_supply"), "--bootstrap-draws", "200"]) == 0

    result = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))

    # The reference configuration's own analysis does not see Config B's runs.
    assert result["inputs"]["n_receipts_complete"] == 36
    assert [r["n_seeds"] for r in result["corpora"]["m512"]["objectives"]["mlm_15"]["curves"]["14"]] == [2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]
    assert result["supply"]["random_pool"]["mlm_15"]["2m"]["c_tot_by_epoch"] == {"14": 0.25, "40": 0.5, "100": 1.0}

    block = result["supply_configuration_b"]["m512"]
    pair, total, core = block["pair"], "n_params_total", "n_params_active_core"
    assert pair == "configuration_b/configuration_a" and block["n_runs"] == {"configuration_a": 17, "configuration_b": 17}
    to_core = math.log(dense[CONFIG_B_ID] / dense[CONFIG_A_ID])  # the same bend on the active-core axis

    def _measured(view: dict, axis: str) -> dict:
        return view["fit"][axis]["log_knee_ratio"][pair]

    matched = block["supply"]["matched_horizon"]["random_pool/2m"]
    for epoch, log_ratio in (("14", -math.log(2.0)), ("40", 0.0), ("100", math.log(2.0))):
        assert matched[epoch][total]["predicted_log_knee_ratio"] == pytest.approx(log_ratio, abs=1e-12)
        assert matched[epoch][core]["predicted_log_knee_ratio"] == pytest.approx(log_ratio + to_core, abs=1e-6)
        assert _measured(block["matched_horizon"][epoch], total)["value"] == pytest.approx(log_ratio, abs=0.01)
        assert _measured(block["matched_horizon"][epoch], core)["value"] == pytest.approx(log_ratio + to_core, abs=0.01)
        low, high = _measured(block["matched_horizon"][epoch], total)["interval_95"]
        assert low < log_ratio < high and high - low < 0.3
    assert set(block["supply"]["matched_horizon"]) == {"random_pool/2m", "in_sweep/individual_bits_per_param_max"}

    asymptotic = block["supply"]["asymptotic"]
    assert asymptotic["asymptotic"] is True and asymptotic["epoch"] == 8000
    assert asymptotic["supply"][total]["predicted_log_knee_ratio"] == pytest.approx(math.log(2.0), abs=0.002)  # realized 8m sizes
    counts = asymptotic["configurations"]
    assert asymptotic["supply"][core]["predicted_log_knee_ratio"] == pytest.approx(
        math.log(2.0 * counts["configuration_b"][core] / counts["configuration_a"][core]), abs=1e-9
    )

    peaks = block["calibrated_peaks"]
    assert peaks["delta_cal_max_bits"] == 0.25 and list(peaks["by_delta_cal_max_bits"]) == ["0.02", "0.05", "0.1", "0.25", "0.5", "unconstrained"]
    guarded, free = peaks["by_delta_cal_max_bits"]["0.25"], peaks["by_delta_cal_max_bits"]["unconstrained"]
    assert _measured(guarded, total)["value"] == pytest.approx(math.log(2.0), abs=0.02)
    assert _measured(guarded, core)["value"] == pytest.approx(math.log(2.0) + to_core, abs=0.02)
    low, high = _measured(guarded, total)["interval_95"]
    assert 0.0 < low < math.log(2.0) < high  # the peaks moved by the asymptotic ratio, not by nothing
    rows = {r["scale_id"]: r for r in guarded["curves"]["configuration_a"]}
    assert rows["16m"]["epoch_by_seed"] == [100] and rows["16m"]["n_at_last_readout"] == 1
    assert rows["150m"]["epoch_by_seed"] == [40, 40] and rows["150m"]["n_at_last_readout"] == 0  # its last readout is over the limit
    assert {r["scale_id"]: r["epoch_by_seed"] for r in free["curves"]["configuration_a"]}["150m"] == [100, 100]
    at_peak = peaks["supply_at_peak_epochs"]
    assert at_peak["peak_epoch"]["configuration_a"] == 100
    assert at_peak["by_source"]["random_pool/2m"][total]["configuration_a"] == 1.0

    slices = block["matched_individual_gain"]
    assert list(slices) == ["0.02", "0.05", "0.1", "0.2"]
    # 0.02 is reached before the first readout and 0.1 never; 0.05 between epochs 40 and 100 from 0.5M parameters up.
    assert all(slices[level]["curves"] == {"configuration_a": [], "configuration_b": []} and slices[level]["fit"][total] is None for level in ("0.02", "0.1", "0.2"))
    assert [len(rows) for rows in slices["0.05"]["curves"].values()] == [9, 9]
    assert 0.0 < _measured(slices["0.05"], total)["value"] < math.log(2.0)  # a quarter of the way from epoch 40 to epoch 100

    points = [{"epoch": e, "delta_h_reuse": r, "Delta_cal": c, "delta_h_individual": i} for e, r, c, i in ((2, 0.1, 0.0, 0.0), (5, 0.3, 0.1, 0.04), (14, 0.2, 0.4, 0.12))]
    assert knee.calibrated_peak(points, 0.25) == {"value": 0.3, "epoch": 5, "at_last_readout": False}
    assert knee.calibrated_peak(points, 0.05) == {"value": 0.1, "epoch": 2, "at_last_readout": False}
    assert knee.calibrated_peak(points[:2], None)["at_last_readout"] is True and knee.calibrated_peak(points[2:], 0.25) is None
    assert knee.reuse_at_individual_gain(points, 0.08) == {"value": pytest.approx(0.25), "epoch": 14}
    assert knee.reuse_at_individual_gain(points, 0.2) is None and knee.reuse_at_individual_gain(points[1:], 0.04) is None

    reading = "\n".join(result["reading"])
    assert "Asymptotic supply at epoch 8000 (both calibrations finished): c_A = 0.999 and c_B = 0.5 bits per total parameter, predicting x2 on total" in reading
    assert "Calibrated peaks (Delta_cal <= 0.25 bits/res): x2.01 (95% interval" in reading and "covers the asymptotic x2) on total parameters" in reading
    assert "for 8 of 11 capacities of Config A" in reading and "By the limit on Delta_cal (bits/res), on total parameters: 0.02 x2.01;" in reading
    assert "Equal delta_h_individual = 0.1 bits/res (0 of Config A, 0 of Config B capacities reach it between two readouts): not read" in reading
    assert "Matched horizon, epoch 14, on total parameters: x0.501 (95% interval" in reading and "random_pool/2m predicts x0.5." in reading

    # Without the calibration the comparison stands and says the horizon-free prediction is absent.
    assert cli_main(argv + ["--bootstrap-draws", "20"]) == 0
    bare = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    assert bare["supply_configuration_b"]["m512"]["supply"]["asymptotic"] is None
    assert "no random-supply calibration was given" in "\n".join(bare["reading"])


def test_corpus_size_pair_is_read_at_equal_epochs_equal_tokens_and_on_the_peaks(tmp_path: Path) -> None:
    """A demand proportional to `B_corpus`, `K = 0.35 D`, and a supply that grows with the square root of the residues seen.

    The knee sits at `K / c`: four times higher on the 12M corpus than on its 3M subsample once both have
    seen the same residues, and only twice higher at equal epochs, where the subsample has seen a quarter.
    """
    d_tokens = {"m512": 12_000_000, "m512_d3m": 3_000_000}
    epochs = {"m512": (14, 40, 150), "m512_d3m": (14, 40, 56, 150, 160, 600)}
    individual = {14: 0.02, 40: 0.06, 56: 0.08, 150: 0.2, 160: 0.21, 600: 0.5}  # memorization follows the passes
    grids = {
        "m512": {"0.1m": 0.1e6, "0.2m": 0.2e6, "0.5m": 0.5e6, "1m": 1e6, "2m": 2e6, "4m": 4e6, "8m": 8e6, "16m": 16e6, "35m": 35e6, "70m": 70e6, "150m": 150e6},
        "m512_d3m": {"0.025m": 0.025e6, "0.1m": 0.1e6, "0.5m": 0.5e6, "1m": 1e6, "2m": 2e6, "4m": 4e6, "8m": 8e6, "35m": 35e6},
    }  # fmt: skip
    out = tmp_path / "sweep"

    def _knee_p(corpus: str, epoch: int) -> float:
        return 0.35 * d_tokens[corpus] / (3.0 * math.sqrt(epoch * d_tokens[corpus] / (150 * 12_000_000)))

    for corpus, grid in grids.items():
        meta = {"kind": knee.CORPUS_NATURAL, "m_superfamilies": 512, "realized_d_tokens": d_tokens[corpus]}
        if corpus == "m512_d3m":
            meta["nested_d_tokens"] = 3_000_000
        for scale_id, p in grid.items():
            for seed, offset in ((1, 0.001), (2, -0.001))[: 2 if p <= 8e6 and scale_id not in ("0.2m", "1m", "4m") else 1]:
                trajectory = []
                for epoch in epochs[corpus]:
                    reuse = float(_smooth_hinge_curve(np.asarray(p), _knee_p(corpus, epoch), width=0.5)) + offset
                    l_h = LOG2_20 - reuse
                    trajectory.append({
                        "epoch": epoch, "L_F": l_h + 0.08, "L_F_cal": l_h + 0.08, "Delta_cal": 0.0, "T_F_star": 1.0, "L_H": l_h, "L_H_cal": l_h,
                        "L_T": l_h - individual[epoch], "L_T_cal": l_h - individual[epoch], "delta_h_shared_cal": reuse - 0.08,
                        "delta_h_family": 0.08, "delta_h_reuse": reuse, "delta_h_individual": individual[epoch], "frozen_probes": None,
                    })  # fmt: skip
                run_id = f"knee_{corpus}_ar_{scale_id}_seed{seed}"
                doc = {
                    "schema": knee.RUN_RECEIPT_SCHEMA, "synthetic": True, "status": "complete", "run_id": run_id, "corpus": meta, "trajectory": trajectory,
                    "run_spec": {"objective": "ar", "scale_id": scale_id, "seed": seed},
                    "parameter_counts": {"n_params_total": int(p), "n_params_core": int(0.99 * p), "n_params_active_core": int(0.99 * p)},
                }  # fmt: skip
                knee.write_json_with_sha256(out / "runs" / f"{run_id}.json", doc)

    result = knee.analyze_knee_sweep(out, design=knee.load_knee_design(), receipts_root=tmp_path, bootstrap_draws=200)
    assert list(result["corpora"]) == ["m512", "m512_d3m"] and result["corpora"]["m512_d3m"]["d_tokens"] == 3_000_000
    assert list(result["cross_corpus"]) == ["m512_against_m512_d3m"]
    block = result["cross_corpus"]["m512_against_m512_d3m"]
    assert block["kind"] == "corpus_size" and block["pair"] == "m512/m512_d3m"
    assert block["predictions"]["b_corpus_proportional_log_ratio"] == pytest.approx(math.log(4.0)) and block["predictions"]["m_alone_log_ratio"] == 0.0
    views = block["objectives"]["ar"]

    def _knee_ratio(view: dict) -> dict:
        return view["fit"]["log_knee_ratio"]["m512/m512_d3m"]

    assert list(views["matched_epochs"]) == ["14", "40", "150"] and list(views["matched_training_tokens"]) == ["14/56", "40/160", "150/600"]
    for view in views["matched_epochs"].values():  # a quarter of the residues: the knee of a demand proportional to D is only twice as high
        assert _knee_ratio(view)["value"] == pytest.approx(math.log(2.0), abs=0.03)
    for view in views["matched_training_tokens"].values():
        assert _knee_ratio(view)["value"] == pytest.approx(math.log(4.0), abs=0.03)
        low, high = _knee_ratio(view)["interval_95"]
        assert 0.0 < low < math.log(4.0) < high
        assert view["fit"]["log_level_ratio"]["m512/m512_d3m"]["value"] == pytest.approx(0.0, abs=0.01)  # both plateau at 0.35 bits/res
    peaks = views["calibrated_peaks"]  # every run peaks at its last readout, where the two corpora have seen the same residues
    assert _knee_ratio(peaks)["value"] == pytest.approx(math.log(4.0), abs=0.03)
    assert all(r["epoch_by_seed"][0] == 600 for r in peaks["curves"]["m512_d3m"]) and all(r["epoch_by_seed"][0] == 150 for r in peaks["curves"]["m512"])
    slices = views["matched_individual_gain"]
    assert slices["0.02"]["fit"] is None and math.log(2.0) < _knee_ratio(slices["0.1"])["value"] < math.log(4.0)

    # The `B_corpus`-proportional prediction with what is measured: ln 4, plus the plateau gain ratio, minus the in-sweep supply ratio.
    terms = views["matched_training_tokens"]["150/600"]["b_corpus_proportional"]
    in_sweep = {c: result["corpora"][c]["objectives"]["ar"]["in_sweep_supply"][e]["individual_bits_per_param_max"] for c, e in (("m512", "150"), ("m512_d3m", "600"))}
    assert in_sweep == pytest.approx({"m512": 12e6 * 0.2 / 0.1e6, "m512_d3m": 3e6 * 0.5 / 0.025e6})
    assert terms["log_supply_ratio_in_sweep"] == pytest.approx(math.log(in_sweep["m512"] / in_sweep["m512_d3m"]))
    assert terms["corrected_log_ratio"] == pytest.approx(math.log(4.0) + terms["log_plateau_gain_ratio"] - terms["log_supply_ratio_in_sweep"])
    assert peaks["b_corpus_proportional"]["log_supply_ratio_in_sweep"] is None
    assert peaks["b_corpus_proportional"]["corrected_log_ratio"] == pytest.approx(math.log(4.0) + peaks["b_corpus_proportional"]["log_plateau_gain_ratio"])

    reading = "\n".join(result["reading"])
    assert "m512_against_m512_d3m: the same superfamilies and held-out sets at D = 12M and 3M residues" in reading
    assert "A demand proportional to B_corpus predicts the knee x4 higher" in reading and "a knee set by M alone predicts x1" in reading
    assert "ar, equal epochs, epoch 150: knee ratio x1.98 (95% interval" in reading and "covers neither prediction); plateau gain ratio x1" in reading
    assert "ar, equal training tokens, epochs 150/600: knee ratio x3.95 (95% interval" in reading
    assert "ar, calibrated peaks (Delta_cal <= 0.25 bits/res): knee ratio x3.95 (95% interval" in reading
    assert (
        "covers the B_corpus-proportional x4 and the corrected x4); plateau gain ratio x1; B_corpus-proportional prediction with those x4. The peak is the "
        "last readout, a value at the horizon and not a maximum the run has passed, for 11 of 11 capacities of m512 and 8 of 8 capacities of m512_d3m."
    ) in reading
