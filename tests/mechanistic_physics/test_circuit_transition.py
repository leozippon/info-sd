"""Offline MegaScale tests for paired scale changes and mass-matched controls."""

import gzip
import json

import numpy as np
import pytest
import torch

from src.infosd.capacity_scaling.backbones import build_backbone
from src.infosd.mechanistic_physics import backbone_dissection as bb
from src.infosd.mechanistic_physics.circuit_statistics import paired_cluster_sign_flip
from src.infosd.mechanistic_physics.circuit_transition import scale_transition


@pytest.fixture
def panel(tmp_path):
    path = tmp_path / "panel.json.gz"
    domains, metadata = [], {}
    for index, wt in enumerate(("ACDEFG", "ADCAFG", "EDGACC", "GDECAF", "CGACDA")):
        variants = [
            [i, aa, mut, float(3 * i - j if index != 3 else 0)]
            for i, aa in enumerate(wt)
            for j, mut in enumerate("HKM")
        ]
        domains.append(
            dict(
                wt_name=wt[::-1],
                wildtype=wt,
                variants=variants,
                stratum="de_novo_design" if index < 4 else "seen_pool_natural",
            )
        )
        metadata[wt] = int(index > 1)
    with gzip.open(path, "wt") as output:
        json.dump(dict(domains=domains), output)
    return path, metadata


@pytest.mark.parametrize("objective", ("ar", "mlm_15"))
def test_paired_gamma_and_random_key_control(panel, objective):
    torch.manual_seed(90)
    rungs = ["p0163k", "p0646k"] + (["p01p07m"] if objective == "mlm_15" else [])
    models = {rung: (build_backbone("dense_transformer", rung, objective).eval(), 1.3) for rung in rungs}
    results = scale_transition(models, *panel, draws=32)
    json.dumps(results, allow_nan=False)
    assert len(results) == 3 * (len(rungs) - 1)
    for remote, random, paired in zip(results[::3], results[1::3], results[2::3], strict=True):
        assert remote["name"].endswith("_remote_removal")
        assert random["name"].endswith("_matched_random")
        assert paired["name"].endswith("_remote_minus_random")
        assert paired["n_domains"] == 3
        for row in (remote, random, paired):
            gamma = list(row["Gamma_d"].values())
            assert row["Gamma"] == pytest.approx(np.mean(gamma))
            assert row["Gamma"] == pytest.approx(row["delta_rho_upper"] - row["delta_rho_lower"])
            assert row["p"] == paired_cluster_sign_flip(gamma, two_sided=True)
            sensitivity = row["component_sensitivity"]
            assert sensitivity["n_components"] == 2 and sensitivity["exact"]
            assert sensitivity["leave_largest_out_mean"] == gamma[-1]
            assert sensitivity["p_sign_flip"] == paired_cluster_sign_flip(
                [gamma[0] + gamma[1], gamma[2]], two_sided=True
            )
        for domain, effect in paired["Gamma_d"].items():
            assert effect == pytest.approx(remote["Gamma_d"][domain] - random["Gamma_d"][domain])


def test_mass_matched_ar_wildtype_and_mutants_use_same_order():
    torch.manual_seed(13)
    model = build_backbone("dense_transformer", "p0163k", "ar").eval()
    ids = torch.tensor([[21, 1, 2, 3, 4, 5, 6, 7], [21, 1, 2, 3, 4, 5, 6, 9]])
    options = dict(lag_band_mask=(4, None), mass_matched_seed=0, residue_distance=True, fp64_rms=True)
    paired = bb.instrumented_forward(model, ids, **options)
    for layer in paired.layers:
        torch.testing.assert_close(layer.attn_weights[0, :, :7], layer.attn_weights[1, :, :7], rtol=0, atol=0)
    single = bb.instrumented_forward(model, ids[1:], **options)
    torch.testing.assert_close(paired.logits[1], single.logits[0], rtol=1e-12, atol=1e-12)


def test_validate_rungs_before_opening_panel():
    with pytest.raises(ValueError, match="endpoints"):
        scale_transition({}, None)
    mixed = {
        rung: (build_backbone("dense_transformer", rung, objective).eval(), 1.0)
        for rung, objective in (("p0163k", "ar"), ("p0646k", "mlm_15"))
    }
    with pytest.raises(ValueError, match="objectives"):
        scale_transition(mixed, None)
