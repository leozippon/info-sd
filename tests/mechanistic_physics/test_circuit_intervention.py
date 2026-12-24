"""Cluster evidence and exact replacement on both objectives."""

import numpy as np
import pytest
import torch

from src.infosd.mechanistic_physics import backbone_dissection as bb
from src.infosd.mechanistic_physics import automated_circuit_pipeline as pipeline
from src.infosd.mechanistic_physics.circuit_dsl import CalibratedLink
from src.infosd.mechanistic_physics.circuit_statistics import compiler_test


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
@pytest.mark.parametrize("kind", ["neuron", "head"])
def test_matched_interventions(objective, kind):
    torch.manual_seed(13)
    model = bb.build_backbone("dense_transformer", "p0056k", objective).eval()
    split = bb._split(["AAWDEFG", "ARC", "ARCEVVTPQ", "WWWW"])
    split.cluster_ids = np.array([1, 1, 4, 3])
    unit = dict(layer=0, index=0, kind=kind, scale=-0.3, axis=np.ones(64).tolist())
    record = dict(
        objective=objective,
        unit=unit,
        predicate_src="hydro(-1)",
        ablation_mean_hex=float(0.4).hex(),
        frozen_link_params=CalibratedLink(0, 1, 0, 0.4).to_dict(),
        edit_predictions={"mirror": 0},
    )

    def measure(**kwargs):
        return pipeline.bidirectional_unit_measurement(model, split, record, **kwargs)

    actual = measure()
    assert len(actual["y"]) == split.total_tokens
    assert np.sum(actual["cluster_ids"] == 1) == 10
    assert actual["fidelity_mean"] == 0
    np.testing.assert_array_equal(actual["abl_mean"], actual["repl"])
    assert not np.array_equal(actual["abl_zero"], actual["abl_mean"])
    record.update(frozen_link_params=CalibratedLink(0, 1, -0.1, 0.2).to_dict(), edit_predictions={})
    np.testing.assert_array_equal(measure(all_positions=True)["repl"], measure()["repl"])

    def identity(ids, mask):
        from src.infosd.mechanistic_physics.circuit_intervention import unit_values

        return unit_values(bb.instrumented_forward(model, ids, fp64_rms=True), unit)[0]

    recovered = measure(predict=identity)
    np.testing.assert_array_equal(recovered["repl"], recovered["clean"])
    assert recovered["fidelity_mean"] == pytest.approx(1.0)


def test_edit_library_preserves_mask_geometry_and_ar_future():
    ids = np.array([[0, 4, 21, 2, 1, 21, 4, 20]])
    edits = pipeline.counterfactual_edits(ids, "mlm_15", positions=[2])
    assert set(edits) == set(pipeline.EDIT_NAMES) | {"mask_future", "mask_past"}
    for changed in edits.values():
        assert ids.shape == changed.shape
        np.testing.assert_array_equal(changed[ids >= 20], ids[ids >= 20])
    ids = np.array([[21, 4, 3, 2, 1, 6, 4, 20]])
    changed = ids.copy()
    changed[:, 4:7] = 9
    first, second = [pipeline.counterfactual_edits(x, "ar", positions=[3]) for x in (ids, changed)]
    for name in first:
        np.testing.assert_array_equal(first[name][:, :4], second[name][:, :4])
        np.testing.assert_array_equal(first[name][:, 4:], ids[:, 4:])


def test_inference_intersection_and_multiplicity():
    p = [0.04, 0.001, 0.02]
    np.testing.assert_allclose(pipeline.holm_bonferroni(p), [0.04, 0.003, 0.04])
    np.testing.assert_allclose(pipeline.benjamini_hochberg(p), [0.04, 0.003, 0.03])
    np.testing.assert_allclose(pipeline.benjamini_yekutieli(p), np.array([0.04, 0.003, 0.03]) * 11 / 6)
    assert pipeline.partial_conjunction_pvalue([0.8, 0.01, 0.02]) == 0.04
    assert pipeline.paired_cluster_sign_flip([1.0, 2.0, 3.0]) == 1 / 8
    assert pipeline.tost_equivalence(np.zeros(10), 0.05) == 1 / 1024
    assert pipeline.cluster_bootstrap_pvalue([1.0] * 12, draws=999) == 0.001
    n = 120
    values = np.arange(n, dtype=float) % 2
    zeros = np.zeros(n)
    measurement = dict(
        y=values,
        pred=values,
        clean=zeros,
        abl_mean=zeros + 1,
        repl=zeros,
        cluster_ids=np.repeat(np.arange(12), 10),
        edits={"mirror": (zeros, zeros)},
    )

    def test(**kw):
        return pipeline.adjudicate_committed_circuit(
            measurement, edit_predictions={"mirror": 0}, sigma_y=1, draws=999, **kw
        )

    assert test()["p_mech"] == 0.001
    assert test(event_threshold=0.5)["p_mech"] == 0.001
    assert test(seed_pvalues=[0.01, 1.0, 1.0])["p_mech"] == 1
    measurement["repl"] = zeros + 0.6
    assert test()["p_fid"] == 1
    measurement["abl_mean"] = zeros
    assert test()["p_abl"] == 1
    assert compiler_test(zeros + 0.01, measurement["cluster_ids"], 100, 1)["p_bic"] == 1
    with pytest.raises(ValueError):
        pipeline.holm_bonferroni([np.nan])


@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
def test_query_edit_budget_is_shared_by_all_batches_and_passes(objective):
    model = bb.build_backbone("dense_transformer", "p0056k", objective).eval()
    split = bb._split(["ACDEFGHI", "MKQKFKQL"] * 4)
    split.cluster_ids = np.tile(np.arange(4), 2)
    masks = {"mask_past", "mask_future"}
    query = {"shuffle", "phase_disrupt", "mirror"} if objective == "ar" else masks
    names = set(pipeline.EDIT_NAMES) | (masks if objective == "mlm_15" else set())
    record = dict(
        objective=objective,
        unit=dict(layer=0, index=0, kind="neuron"),
        predicate_src="hydro(-1)",
        ablation_mean_hex=float(0).hex(),
        frozen_link_params=CalibratedLink(0, 1, 1, 0).to_dict(),
        edit_predictions=dict.fromkeys(names, 0),
    )

    def measure(limit):
        return pipeline.bidirectional_unit_measurement(
            model, split, record, batch_tokens=16, max_edit_sites=limit
        )

    with pytest.raises(ValueError, match="limit"):
        measure(0)
    measurement = measure(4)
    repeated = measure(4)
    report = pipeline.adjudicate_committed_circuit(
        measurement, edit_predictions=record["edit_predictions"], sigma_y=1, draws=19
    )
    assert report["n_sites"] == split.total_tokens
    for name in names:
        np.testing.assert_array_equal(measurement["edits"][name], repeated["edits"][name])
        assert report["edits"][name]["n_sites"] == (4 if name in query else split.total_tokens)
        assert report["edits"][name]["n_clusters"] == 4
