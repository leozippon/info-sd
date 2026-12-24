"""Independent generators and blind, deterministic CPU controls for proposal recovery."""

import numpy as np
from scipy.special import expit
import torch

from ..capacity_scaling.backbones import build_backbone
from ..capacity_scaling.explicit_priors import AA_PHYSICOCHEMICAL_5D
from ..core.amino_acids import AA20
from .backbone_dissection import instrumented_forward
from .circuit_dsl import ObservableContext, compile_predicate, fit_calibrated_link
from .circuit_statistics import adjudicate_committed_circuit, holm_bonferroni

PLANTED_RULES = {
    "bigram": ("ar", "aa(-1,0)"),
    "composition": ("ar", "frac(2,-12,-1)"),
    "helix": ("ar", "hcos(0,-1,12)"),
    "strand": ("ar", "scos(0,-1,8)"),
    "salt_bridge": ("ar", "salt(-1,-4)"),
    "three_body": ("ar", "prod3(hydro(-1),turn(-2),volume(-3))"),
    "bidirectional": ("mlm_15", "hydro(-1)*charge(1)"),
    "charge_contrast": ("mlm_15", "contrast(1,8)"),
    "closed_gate": ("mlm_15", "silu(-abs(hydro(-1)))*(-abs(volume(1)))"),
    "entropy": ("ar", "ent(-8,-1)"),
    "boundary": ("mlm_15", "n_ramp(8)-c_ramp(4)"),
    "mask_window": ("mlm_15", "wmean(2,1,4)+nmask(-4,-1)"),
}


def planted_values(name, input_ids):
    """Generate the response without compiling or evaluating any candidate."""
    ids = np.asarray(input_ids)
    ar = PLANTED_RULES[name][0] == "ar"
    pos = np.arange(ids.shape[1])
    table = np.pad(AA_PHYSICOCHEMICAL_5D, ((0, 2), (0, 0)))

    def tok(o):
        col = pos + o + int(ar)
        return np.where((col >= 0) & (col < len(pos)), ids[:, col.clip(0, len(pos) - 1)], 20)

    def ph(o, j):
        return table[tok(o), j]

    def window(direction, w, j):
        a = np.stack([tok(direction * i) for i in range(1, w + 1)])
        n = (a < 20).sum(0)
        return table[a, j].sum(0) / np.maximum(n, 1), n

    if name == "bigram":
        value = tok(-1) == 0
    elif name == "composition":
        prev = np.stack([tok(-i) for i in range(1, 13)])
        value = (prev == 2).sum(0) / np.maximum((prev < 20).sum(0), 1)
    elif name in ("helix", "strand"):
        distance = np.arange(1, 49)
        tau, degree = (12, 100) if name == "helix" else (8, 180)
        weights = np.exp(-(distance - 1) / tau)
        kernel = weights * np.cos(np.deg2rad(degree * distance))
        value = sum(ph(-i, 0) * k for i, k in zip(distance, kernel, strict=True)) / np.maximum(
            sum((tok(-i) < 20) * w for i, w in zip(distance, weights, strict=True)), 1e-9
        )
    elif name == "salt_bridge":
        charges = np.zeros(22)
        for a in "KRDE":
            charges[AA20.index(a)] = 1 if a in "KR" else -1
        value = charges[tok(-1)] * charges[tok(-4)] < 0
    elif name == "three_body":
        value = ph(-1, 0) * ph(-2, 4) * ph(-3, 2)
    elif name == "bidirectional":
        value = ph(-1, 0) * ph(1, 1)
    elif name == "charge_contrast":
        left, n = window(-1, 8, 1)
        right, m = window(1, 8, 1)
        value = (right - left) * ((n > 0) & (m > 0))
    elif name == "closed_gate":
        g = -abs(ph(-1, 0))
        value = -g * expit(g) * abs(ph(1, 2))
    elif name == "entropy":
        a = np.stack([tok(-i) for i in range(1, 9)])
        n = (a < 20).sum(0)
        p = np.stack([((a == i).sum(0) + 0.05) / (n + 1) for i in range(20)])
        value = -(p * np.log2(p)).sum(0)
    elif name == "boundary":
        length = np.max((ids != 20) * (pos + 1), axis=1, keepdims=True)
        value = np.maximum(1 - pos / 8, 0) - np.maximum(1 - (length - 1 - pos) / 4, 0)
    else:
        value = window(1, 4, 2)[0] + sum(tok(-i) == 21 for i in range(1, 5))
    return np.where(ids != 20, value, 0.0)


def _proposal_bank(objective):
    """Fixed search space, built independently of the planted labels and oracle expressions."""
    yield "pos"
    yield "same(-1,-2)"
    for i in range(20):
        yield f"aa(-1,{i})"
        yield f"frac({i},-12,-1)"
    for decay in (4, 8, 12, 16):
        yield f"ent(-{decay},-1)"
        for op in ("hcos", "hsin", "scos"):
            yield f"{op}(0,-1,{decay})"
    for gap in (3, 4):
        yield f"salt(-1,{-1 - gap})"
    for descriptor in ("hydro", "charge", "volume", "polarity", "turn"):
        yield f"{descriptor}(-1)"
        yield f"prod3(hydro(-1),turn(-2),{descriptor}(-3))"
        if objective == "mlm_15":
            yield f"hydro(-1)*{descriptor}(1)"
            yield f"silu(-abs(hydro(-1)))*(-abs({descriptor}(1)))"
    if objective == "mlm_15":
        for i in range(5):
            yield f"contrast({i},8)"
            yield f"wmean({i},1,4)+nmask(-4,-1)"
        for r in (4, 8, 16, 32):
            yield f"n_ramp({r})-c_ramp(4)"


def run_upgraded_sanity_controls(seed=0):
    """Screen every null unit with the same predictive gate before testing the causal arms."""
    rng = np.random.default_rng(seed)
    oracle, blind, leaks, null_p = [], [], [], []
    for objective in ("ar", "mlm_15"):
        labels = rng.integers(20, size=(192, 32))
        if objective == "ar":
            ids = np.pad(labels[:, :-1], ((0, 0), (1, 0)), constant_values=21)
            mask = np.ones_like(ids, dtype=bool)
        else:
            mask = rng.random(labels.shape) < 0.15
            ids = np.where(mask, 21, labels)
        ctx = ObservableContext.from_input_ids(ids, objective, mask)
        groups = np.nonzero(mask)[0]
        fit, select, test = groups < 96, (groups >= 96) & (groups < 144), groups >= 144
        rules = {name: src for name, (obj, src) in PLANTED_RULES.items() if obj == objective}
        bank = list(_proposal_bank(objective))
        features = np.stack(
            [compile_predicate(src, objective).eval_numpy(ctx, training=True)[mask] for src in bank]
        )
        centered = features[:, fit] - features[:, fit].mean(1, keepdims=True)
        normalized = centered / np.sqrt((centered * centered).sum(1, keepdims=True))

        def evaluate(y, idx=None):
            if idx is None:
                idx = np.argmax(abs((normalized * y[fit]).sum(1)))
            feature = features[idx]
            link = fit_calibrated_link(feature[fit], y[fit])
            pred = link.predict(feature)
            mean = y[fit].mean()

            def skill(which):
                return 1 - np.mean((y[which] - pred[which]) ** 2) / max(y[which].var(), 1e-24)

            if skill(select) < 0.5:
                return 1.0
            # Synthetic loss has a known optimum at the planted activation.
            measurement = dict(
                cluster_ids=groups[test],
                y=y[test],
                pred=pred[test],
                clean=np.zeros(test.sum()),
                abl_mean=(y[test] - mean) ** 2,
                repl=(pred[test] - y[test]) ** 2,
                edits={"identity": (np.zeros(test.sum()), np.zeros(test.sum()))},
            )
            return adjudicate_committed_circuit(
                measurement, edit_predictions={"identity": 0}, sigma_y=y[fit].std(), draws=999, seed=seed
            )["p_mech"]

        for name, src in rules.items():
            target = planted_values(name, ids)[mask]
            np.testing.assert_allclose(target, features[bank.index(src)], rtol=1e-12, atol=1e-12)
            y = rng.normal() + rng.choice([-1, 1]) * rng.uniform(0.5, 3) * target
            oracle.append(evaluate(y, bank.index(src)))
            blind.append(evaluate(y))
        # A leaked target-indicator would be trivial to explain if targets entered the DSL.
        leaks.append(evaluate((labels[mask] == 0).astype(float)))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = build_backbone("dense_transformer", "p0056k", objective).eval()
        activations = instrumented_forward(model, torch.as_tensor(ids)).layers[0].act.numpy()
        for i in range(150):
            # Split the null family evenly between random weights alone and
            # whole-sequence permutation within a single length stratum.
            rows = slice(None) if i < 75 else rng.permutation(len(ids))
            y = activations[rows, :, i][mask]
            null_p.append(evaluate(y.astype(float)))
    report = dict(
        n_rules=len(oracle),
        oracle_recovery_rate=float((holm_bonferroni(oracle) <= 0.04).mean()),
        blind_recovery_rate=float((holm_bonferroni(blind) <= 0.04).mean()),
        leak_accepts=int((holm_bonferroni(leaks) <= 0.04).sum()),
        n_null=len(null_p),
        random_false_accept_rate=float((holm_bonferroni(null_p) <= 0.04).mean()),
    )
    if (
        report["oracle_recovery_rate"] < 1
        or report["blind_recovery_rate"] < 0.8
        or report["leak_accepts"]
        or report["random_false_accept_rate"]
    ):
        raise RuntimeError(f"Failed circuit sanity controls {report}")
    return report
