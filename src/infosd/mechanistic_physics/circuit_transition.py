"""Paired MegaScale contrasts for loss of nonlocal attention across model sizes."""

from itertools import pairwise
import math

import numpy as np

from . import backbone_dissection as bb
from ._benchmark import _interval, component_summary, score_panel
from .circuit_statistics import paired_cluster_sign_flip


def _scorer(model, temperature, **intervention):
    def score(ids):
        cache = bb.instrumented_forward(model, ids, fp64_rms=True, residue_distance=True, **intervention)
        return cache.base_offset + cache.logits_nn / temperature

    return score


def _contrast(objective, lower, upper, name, domains, labels, effects, draws):
    low, high = effects
    gamma = high - low
    components = None
    if len(gamma) and None not in labels:
        components = component_summary(gamma, labels, draws=draws, two_sided=True)
    return dict(
        name=f"{objective}_{lower}_to_{upper}_{name}",
        n_domains=len(gamma),
        delta_rho_lower=float(low.mean()) if len(gamma) else None,
        delta_rho_upper=float(high.mean()) if len(gamma) else None,
        Gamma=float(gamma.mean()) if len(gamma) else None,
        Gamma_d=dict(zip(domains, gamma.tolist(), strict=True)),
        bootstrap_ci=_interval(gamma, np.random.default_rng(0), draws),
        p=paired_cluster_sign_flip(gamma, draws=draws, two_sided=True) if len(gamma) else 1.0,
        component_sensitivity=components,
    )


def scale_transition(models, panel, domain_metadata=None, *, draws=99_999):
    """Test adjacent-rung changes in intervention effects on de novo domains.

    Both removals and their difference use the same domains at a given pair of
    rungs. Each effect uses that model's clean likelihood ranking as its baseline.
    No sign for a change with scale is assumed.
    """
    rungs = ["p0163k", "p0646k"]
    if "p01p07m" in models:
        rungs.append("p01p07m")
    if not models.keys() >= set(rungs) or draws < 1:
        raise ValueError("Expected both scale endpoints and positive draws")
    initial = models[rungs[0]][0]
    objective, device = initial.config.objective, bb._device(initial)
    scorers, keys = {}, {}
    for rung in rungs:
        model, temperature = models[rung]
        if (
            model.config.rung != rung
            or model.config.objective != objective
            or bb._device(model) != device
            or not 0 < temperature < math.inf
        ):
            raise ValueError("Expected matched objectives and devices with calibrated rung checkpoints")
        clean = "clean" if rung == rungs[0] else rung + "_clean"
        remote, random = rung + "_remote", rung + "_random"
        keys[rung] = clean, remote, random
        scorers[clean] = _scorer(model, temperature)
        scorers[remote] = _scorer(model, temperature, lag_band_mask=(4, None))
        scorers[random] = _scorer(model, temperature, lag_band_mask=(4, None), mass_matched_seed=0)

    scores = score_panel(
        panel,
        device,
        scorers,
        mlm=objective == "mlm_15",
        return_per_domain=True,
        domain_metadata=domain_metadata,
        bootstrap_draws=0,
        component_sensitivity=False,
    )
    if "de_novo_design" not in scores:
        raise ValueError("Missing de novo domains")
    arms = scores["de_novo_design"]["interventions"]
    results = []
    for lower, upper in pairwise(rungs):
        rows = [arms[key]["per_domain"] for rung in (lower, upper) for key in keys[rung]]
        domains, labels, effects = [], [], []
        for paired in zip(*rows, strict=True):
            if len({row["wt_name"] for row in paired}) != 1:
                raise ValueError("Unpaired MegaScale domains")
            if any(row["rho"] is None for row in paired):
                continue
            domains.append(paired[0]["wt_name"])
            labels.append(paired[0]["component_id"])
            effects.append([row["rho"] for row in paired])
        rho = np.asarray(effects, dtype=float).reshape(len(domains), 2, 3)
        remote, random = (rho[:, :, i].T - rho[:, :, 0].T for i in (1, 2))
        for name, effect in (
            ("remote_removal", remote),
            ("matched_random", random),
            ("remote_minus_random", remote - random),
        ):
            results.append(_contrast(objective, lower, upper, name, domains, labels, effect, draws))
    return results
