"""Exercise the four commands on temporary synthetic data and local service doubles."""

import json
import sys

import pytest

from scripts.mechanistic_physics import (
    prepare_circuit_dossiers as prepare,
    run_live_circuit_refinement as refine,
    adjudicate_circuits as adjudicate,
    ground_validated_circuits as ground,
)


def test_offline_study_and_frozen_resume(tmp_path, monkeypatch):
    def command(module, *options):
        monkeypatch.setattr(sys, "argv", [module.__name__, "--smoke-cpu", *map(str, options)])
        module.main()

    common = ("--work-dir", tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("Offline execution crossed a service or credential boundary")

    monkeypatch.setattr(refine.pipeline, "_request", forbidden)
    monkeypatch.setattr(refine.pipeline, "load_dotenv_defaults", forbidden)
    command(prepare, *common)
    plan = refine.study.read_receipt(tmp_path / "preparation.json")
    assert set(plan["priors"]) == {*refine.study.BASES.values(), "unigram", "local_biophysics"}
    assert all(spec["arm"] != "unigram" for spec in plan["models"].values())
    assert all(
        spec.get("selection_tier") == "T_pilot" for spec in plan["models"].values() if spec["arm"] != "random"
    )
    assert {r["objective"] for r in plan["units"]} == {"ar", "mlm_15"}
    assert all("targets" not in r["bundles"] for r in plan["units"])
    command(refine, *common, "--workers", 2)
    manifest = tmp_path / "live_circuit_precommitment.json"
    digest = refine.sha256_file(manifest)
    pinned = refine.pipeline.verify_precommitment_manifest(manifest, digest)
    assert pinned["statistical_test_spec"]["max_edit_sites"] == 1024
    assert pinned["refinement_controls"]["null_false_accept_rate"] == 0
    records = pinned["roster"]
    assert all(row["eligible"] for row in records if row["tier"] == "planted")
    assert not any(row["eligible"] for row in records if row["tier"] == "null")
    monkeypatch.setattr(refine.OfflineProposer, "chat_completion", forbidden)
    command(refine, *common)
    assert digest == refine.sha256_file(manifest)
    options = (*common, "--manifest", manifest, "--manifest-sha256")
    with monkeypatch.context() as patch:
        patch.setattr(adjudicate, "heldout", forbidden)
        with pytest.raises(ValueError, match="SHA-256"):
            command(adjudicate, *options, "0" * 64)
        checkpoint = next((tmp_path / "checkpoints").rglob("*.final.pt"))
        blob = checkpoint.read_bytes()
        checkpoint.write_bytes(blob + b"changed")
        with pytest.raises(ValueError, match="checksum"):
            command(adjudicate, *options, digest)
        checkpoint.write_bytes(blob)
    with monkeypatch.context() as patch:

        def preempt(*args):
            raise InterruptedError

        patch.setattr(adjudicate, "compiler_endpoints", preempt)
        with pytest.raises(InterruptedError):
            command(adjudicate, *options, digest)
    cache = tmp_path / "adjudication_cache" / digest
    saved = {path.stem: refine.study.read_receipt(path) for path in cache.glob("*.json")}
    assert set(saved) == {r["circuit_id"] for r in records if r["tier"] not in ("planted", "null")}
    assert saved and all("p_holm" not in v["row"] for v in saved.values())
    with monkeypatch.context() as patch:
        patch.setattr(adjudicate, "compile_extensions", forbidden)
        patch.setattr(adjudicate, "test_unit", forbidden)
        command(adjudicate, *options, digest)
    receipt = tmp_path / "circuit_adjudication.json"
    report = refine.study.read_receipt(receipt)
    assert report["manifest_sha256"] == digest
    assert report["null_false_accept_rate"] == 0
    assert report["f_selected_models"] == []
    assert len(report["circuits"]) == len(saved)
    assert len(report["compiler"]["primary"]) == 2
    for arms in report["compiler"]["arms"].values():
        assert arms
        for row in arms.values():
            assert row["megascale"]["component_sensitivity"]["n_components"] == 4
            assert "delta_L_bic" in row["F_struct"]
    command(ground, "--receipt", receipt)
    grounded = refine.study.read_receipt(tmp_path / "grounded_circuits.json")
    assert len(grounded["circuits"]) == sum(row["validated"] for row in report["circuits"])
    # Include a mock positive and a rejected result to exercise the grounding path.
    fixture = tmp_path / "mock_adjudication.json"
    ground.write_json_with_sha256(
        fixture,
        dict(
            smoke=True,
            circuits=[
                dict(circuit_id="positive", validated=True, predicate_src="frac(2,-12,-1)"),
                dict(circuit_id="unexplained", validated=False),
            ],
        ),
    )
    command(ground, "--receipt", fixture)
    (positive,) = json.loads((tmp_path / "grounded_circuits.json").read_text())["circuits"]
    assert positive["category"] == "echoed_canonical" and positive["circuit_id"] == "positive"


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
def test_committed_unit_endpoints(tmp_path, objective):
    """Exercise exact held-out arms even if no mock neural proposal is eligible."""
    import numpy as np
    import torch

    torch.manual_seed(33)
    split = adjudicate.study.toy_split(3, 8)
    panels, mega = adjudicate.heldout({}, dict(smoke=True), tmp_path)
    model = adjudicate.bb.build_backbone("dense_transformer", "p0056k", objective).eval()
    unit = dict(kind="neuron", layer=0, index=2, scale=-1.0)
    record = dict(
        circuit_id="synthetic",
        model="baseline",
        eligible=True,
        tier="canonical",
        unit=unit,
        objective=objective,
        predicate_src="hydro(-1)",
        frozen_link_params=adjudicate.dsl.CalibratedLink(0.0, 1.0, 0.1, 0.01).to_dict(),
        unit_regime="dense",
        sigma_y_hex=float(0.1).hex(),
        event_center_hex=float(0).hex(),
        ablation_mean_hex=float(0.01).hex(),
        edit_predictions={"mirror": 0},
    )
    replica = adjudicate.replica_link(record, model, unit, split, None)
    assert replica["frozen_link_params"]["a"] != record["frozen_link_params"]["a"]
    result = adjudicate.test_unit(replica, (model, 1.0), panels["F_denovo"], None, 99)
    assert result["component_sensitivity"]["n_components"] == 4
    assert np.isfinite(result["p_mech"]) and result["n_sites"] == panels["F_denovo"].total_tokens
    assert 0 <= adjudicate.gain_intervention(model, 1.0, split, unit, 99)["p"] <= 1
    metadata = adjudicate.component_metadata(panels["F_denovo"])
    manifest = dict(
        roster=[record],
        models={"baseline": dict(panel="natural")},
        statistical_test_spec=dict(max_edit_sites=12, mechanism_alpha=0.04),
    )

    def endpoints(models):
        return adjudicate.mechanism_endpoints(
            manifest,
            models,
            {"natural_0": split},
            {adjudicate.study.BASES[objective]: None},
            {},
            99,
            mega,
            metadata,
            tmp_path,
            "fixture",
        )

    rows, secondary = endpoints({"baseline": (model, 1.0)})
    assert rows[0]["replicated_seeds"] == []
    assert rows[0]["edits"]["mirror"]["n_sites"] == (12 if objective == "ar" else split.total_tokens)
    arms = secondary["megascale"]
    assert [r["arm"] for r in arms] == ["abl_mean", "replacement"]
    assert all(r["component_sensitivity"]["exact"] for r in arms)
    assert endpoints({}) == (rows, secondary)
    saved = tmp_path / "adjudication_cache" / "fixture" / "synthetic.json"
    saved.write_bytes(saved.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Invalid receipt"):
        endpoints({})


def test_compiler_isolates_degenerate_arms_but_rejects_bad_commitments(tmp_path, monkeypatch):
    train = adjudicate.study.toy_split(9, 32)
    splits = refine.pipeline.partition_train_clusters(train)
    name = adjudicate.study.BASES["ar"]
    monkeypatch.setattr(adjudicate.study, "BASES", {"ar": name})
    priors = {name: adjudicate.sd.fit_symbolic_prior(train, name)}
    common = dict(objective="ar", eligible=True, tier="canonical")
    constant = dict(common, circuit_id="constant", predicate_src="aa(-1,19)")
    varying = dict(common, circuit_id="varying", predicate_src="hydro(-1)")
    manifest = dict(roster=[constant, varying], statistical_test_spec=dict(max_circuits=2))

    def compile_arms():
        return adjudicate.compile_extensions(manifest, tmp_path, priors, train, splits, "cpu")

    arms, digests, failures = compile_arms()
    assert "varying" in arms["ar"] and "constant" not in digests["ar"]
    assert failures["ar"]["constant"]["status"] == "failed"
    assert "Degenerate" in failures["ar"]["constant"]["reason"]
    constant["canonical_ast_sha256"] = "stale"
    with pytest.raises(ValueError, match="AST digest"):
        compile_arms()
    priors[name] = None
    with pytest.raises(ValueError, match="saturated prior"):
        compile_arms()


@pytest.mark.parametrize("mlm", [False, True])
def test_megascale_filters_before_scoring_and_reuses_clean_domains(tmp_path, mlm):
    import gzip
    import torch

    _, mega = adjudicate.heldout({}, dict(smoke=True), tmp_path)
    with gzip.open(mega, "rt") as stream:
        panel = json.load(stream)
    panel["domains"].append(dict(stratum="seen_pool_natural", wt_name="excluded", variants=[]))
    with gzip.open(mega, "wt") as stream:
        json.dump(panel, stream)
    calls = []
    cache = {}

    def clean(ids):
        calls.append(len(ids))
        return clean_logits(ids)

    def score():
        return adjudicate.score_panel(
            mega,
            "cpu",
            dict(clean=clean, replacement=lambda ids: -clean_logits(ids)),
            strata=("de_novo_design",),
            clean_cache=cache,
            mlm=mlm,
            bootstrap_draws=0,
        )

    def clean_logits(ids):
        return torch.arange(20, dtype=torch.double).expand(*ids.shape, 20)

    first = score()
    count = len(calls)
    assert count and len(cache) == 12 and set(first) == {"de_novo_design"}
    assert score() == first and len(calls) == count
