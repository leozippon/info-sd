"""Shared study artifacts and train-only selection for the circuit discovery commands."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..capacity_scaling.data import SequenceSplit, load_archive
from ..capacity_scaling.staging import seal
from ..capacity_scaling.trainer import valid_receipt
from ..core.io import sha256_file
from . import automated_circuit_pipeline as discovery
from . import backbone_dissection as bb
from . import symbolic_distillation as sd
from .circuit_intervention import scored_batches, scored_edit_batches, unit_values, intervene, edit_deltas

BASES = dict(ar="saturated_distilled_biophysics_ar", mlm_15="saturated_distilled_biophysics_mlm")
STUDY_PRIORS = ("local_biophysics", "unigram", *BASES.values())
ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/mechanistic_physics/pure_physics_study.json"
RESULTS = ROOT / "results/mechanistic_physics"


def read_receipt(path, digest=None):
    if not valid_receipt(path) or (digest is not None and sha256_file(path) != digest):
        raise ValueError(f"Invalid receipt for {path.name}")
    return json.loads(path.read_text())


def digest_split(split):
    digest = hashlib.sha256()
    for array in (split.tokens_flat, split.offsets):
        digest.update(array.cpu().numpy().tobytes())
    for ids in (split.cluster_ids, split.seq_ids):
        digest.update(json.dumps(ids.astype(str).tolist(), separators=(",", ":")).encode())
    return digest.hexdigest()


def sample(split, n):
    if split.n_sequences <= n:
        return split
    order = split.lengths.cpu().numpy().argsort(kind="stable")
    take = ((np.arange(n) + 0.5) * len(order) / n).astype(int)
    return split.subset(np.sort(order[take]))


def join(folds):
    lengths = torch.cat([f.lengths for f in folds])
    components = [f.component_ids for f in folds]
    clusters = np.concatenate([f.cluster_ids for f in folds])
    if len(np.unique(clusters)) < sum(len(np.unique(f.cluster_ids)) for f in folds):
        clusters = np.array([f"fold{i}:{c}" for i, f in enumerate(folds) for c in f.cluster_ids])
    return SequenceSplit(
        torch.cat([f.tokens_flat for f in folds]),
        torch.nn.functional.pad(lengths.cumsum(0), (1, 0)),
        lengths,
        clusters,
        np.concatenate([f.seq_ids for f in folds]),
        component_ids=np.concatenate(components) if all(c is not None for c in components) else None,
    )


def toy_split(seed, n=128):
    rng = np.random.default_rng(seed)
    return bb._split(rng.integers(0, 5, size=(n, 12)))


def train_panel(config, panel, smoke, seed=0):
    if smoke:
        return toy_split(0)
    path = (
        config["structural_train"]
        if panel == "structural"
        else config["natural"].format(seed=seed) + "/train.npz"
    )
    return load_archive(Path(config["dataset_root"]) / path)


def evaluation_files(config):
    root = Path(config["dataset_root"])
    paths = dict(megascale=root / config["megascale"])
    patterns = dict(F_struct=config["structural_folds"], F_denovo=config["denovo_folds"])
    for seed in config["seeds"]:
        patterns[f"natural_{seed}"] = config["natural"].format(seed=seed) + "/" + config["natural_folds"]
    for key, pattern in patterns.items():
        for fold in range(3):
            paths[f"{key}_{fold}"] = root / pattern.format(fold=fold)
    return paths


def checkpoint_path(config, work, model):
    rung, objective = model["rung"], model["objective"]
    root = Path(config["checkpoint_root"])
    if model["panel"] == "natural":
        return (
            root / config["natural"].format(seed=model["seed"]) / config["natural_models"].format(rung=rung)
        )
    if model["source"] == "existing":
        return root / config["structural_models"].format(objective=objective, rung=rung)
    if model["source"] == "legacy":
        return Path(config["new_checkpoints"]) / model["arm"] / objective / (rung + ".final.pt")
    return work / "checkpoints" / model["arm"] / objective / (rung + ".final.pt")


def load_model(config, work, spec, priors, device):
    if spec["arm"] == "random":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec["seed"])
            return bb.build_backbone("dense_transformer", spec["rung"], spec["objective"]).to(
                device
            ).eval(), 1.0
    path = checkpoint_path(config, work, spec)
    if sha256_file(path) != spec["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    prior = priors.get(spec["arm"])
    if (bb._prior_digest(prior) if prior else None) != spec["prior_digest"]:
        raise ValueError("Conditioning prior mismatch")
    model, meta = bb.load_final_checkpoint(path, base_prior=prior, device=device)
    if (
        model.config.objective != spec["objective"]
        or model.config.rung != spec["rung"]
        or meta["calibration_status"] != "ok"
        or not meta["temperature"]
    ):
        raise ValueError("Wrong or uncalibrated checkpoint")
    if meta["train_sha256"] != spec["train_sha256"]:
        raise ValueError("Checkpoint training archive differs from the requested training set")
    if spec["source"] == "pilot" and meta["selection_tier"] != "T_pilot":
        raise ValueError("Wrong pilot provenance")
    if spec.setdefault("selection_tier", meta["selection_tier"]) != meta["selection_tier"]:
        raise ValueError("Checkpoint selection tier mismatch")
    return model, meta["temperature"]


def load_priors(work, train, expected, device):
    if set(expected) != set(STUDY_PRIORS):
        raise ValueError("Incomplete study prior roster")
    priors = {}
    train_sha256 = digest_split(train)
    for name, digest in expected.items():
        prior = sd.load_symbolic_prior(work / (name + ".npz"), digest)
        if prior.meta["kind"] != name or prior.meta["train_sha256"] != train_sha256:
            raise ValueError("Base prior training mismatch")
        priors[name] = prior.to(device)
    return priors


@torch.no_grad()
def head_axis(model, split, layer, index):
    total = torch.zeros(64, device=bb._device(model), dtype=torch.double)
    second, count = total.new_zeros(64, 64), 0
    masses = total.new_zeros(16)
    ar = model.config.objective == "ar"
    for ids, mask, _ in bb._batches(model, split, budget=4096):
        cache = bb.instrumented_forward(model, ids, fp64_rms=True)
        h = cache.layers[layer].head_values[:, index][mask]
        weights = cache.layers[layer].attn_weights[:, index][mask]
        row, t = mask.nonzero(as_tuple=True)
        key = torch.arange(ids.size(1), device=ids.device) - int(ar)
        offset = key - t[:, None]
        observed = ids[row] < 20
        for side, sign in enumerate((-1, 1)):
            distance = offset * sign
            for j, (lo, hi) in enumerate(((1, 3), (4, 7), (8, 15), (16, 31), (32, ids.size(1)))):
                masses[5 * side + j] += (weights * observed * (distance >= lo) * (distance <= hi)).sum()
        masses[10] += weights[:, 0].sum() if ar else 0
        masses[11] += (weights * (offset == 0)).sum()
        masses[12] += (weights * (ids[row] == 21)).sum() if not ar else 0
        masses[13] += (weights * (key == 0)).sum()
        if not ar:
            masses[14] += (weights * (key == (ids[row] != 20).sum(1, keepdim=True) - 1)).sum()
        masses[15] -= (weights * weights.clamp_min(1e-300).log2()).sum()
        total += h.sum(0)
        second += h.T @ h
        count += len(h)
    eig, vectors = torch.linalg.eigh(second - total.outer(total) / count)
    axis = vectors[:, -1]
    if (total @ axis if total @ axis != 0 else axis[axis.abs().argmax()]) < 0:
        axis = -axis
    mass = (masses / count).tolist()
    attention = dict(
        axis_energy_share=float(eig[-1] / eig.sum().clamp_min(1e-20)),
        lag_band_mass_past=mass[:5],
        lag_band_mass_future=mass[5:10],
        bos_mass=mass[10],
        self_mass=mass[11],
        mask_mass=mass[12],
        nterm_mass=mass[13],
        cterm_mass=mass[14],
        attn_entropy_bits=mass[15],
    )
    if layer == 0:
        kernel = bb.extract_layer0_rope_kernel(model)
        attention.update(
            amp_by_freq=kernel.amp_by_freq[index].tolist(),
            ov_singular_values=kernel.ov_singular_values[index, :10].tolist(),
            copy_diag_excess=kernel.copy_diag_excess[index].tolist(),
        )
    return axis.tolist(), attention


def _supported_effects(model, split, temperature, stats, gain_indices, quadrant_indices):
    """Cluster intervals for shortlisted final-layer gain and quadrant effects."""
    candidates = [("gain", n) for n in gain_indices] + [("closed_gate", n) for n in quadrant_indices]
    if not candidates:
        return {}
    groups, values = [], []
    last = len(model.layers) - 1
    read = model.lm_head.weight.double() * model.norm.weight.double()
    for ids, mask, labels, clusters in scored_batches(model, split):
        trace = bb.instrumented_forward(model, ids, fp64_rms=True)
        state = trace.layers[last]
        base = trace.base_offset[mask]
        clean = bb._loss(base + trace.logits_nn[mask] / temperature, labels)
        rows = []
        for reason, n in candidates:
            act = state.act[..., n][mask]
            reduced = trace.x_final[mask] - act[:, None] * model.layers[last].ff.w_down.weight[:, n]
            logits = reduced @ read.T / temperature
            rms = torch.rsqrt(reduced.square().mean(-1, keepdim=True) + 1e-5)
            loss = bb._loss(base + rms * logits, labels)
            if reason == "gain":
                rows.append(loss - bb._loss(base + trace.rms_final[mask] * logits, labels))
            else:
                inside = (state.gate[..., n][mask] < 0) & (
                    state.up[..., n][mask] * stats["up_scale"][last, n] < 0
                )
                rows.append((loss - clean) * inside)
        values.append(torch.stack(rows, 1).cpu().numpy())
        groups.append(clusters)
    clusters, group = np.unique(np.concatenate(groups), return_inverse=True)
    count = np.bincount(group)
    sums = np.stack([np.bincount(group, weights=column) for column in np.concatenate(values).T], 1)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(20):
        take = rng.integers(len(clusters), size=(100, len(clusters)))
        draws.append(sums[take].sum(1) / count[take].sum(1)[:, None])
    intervals = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0).T
    return {key: ci.tolist() for key, ci in zip(candidates, intervals, strict=True) if ci[0] * ci[1] > 0}


@torch.no_grad()
def rank_model(model, split, temperature, *, nonlocal_units=False):
    """Get a deduplicated leverage roster on dossier clusters, retaining all selection reasons."""
    kw = dict(temperature=temperature, max_seqs=None, batch_tokens=4096)
    relp = bb.bit_rooted_relp_attribution(model, split, **kw)
    if relp["max_conservation_error"] >= 1e-5:
        raise ArithmeticError("RelP conservation failure")
    stats = bb.dissect_swiglu_neurons(model, split, relp=relp, **kw)
    last = len(model.layers) - 1
    candidates = {}

    def nominate(kind, i, j, reason, score):
        key = kind, i, j
        unit = candidates.setdefault(key, dict(kind=kind, layer=i, index=j, reasons=[], leverage=0.0))
        unit["reasons"].append(reason)
        unit["leverage"] = max(unit["leverage"], abs(float(score)))

    def top(scores, k, keep=None):
        order = scores.abs().argsort(descending=True, stable=True)
        return (order if keep is None else order[keep[order]])[:k].tolist()

    for i, row in enumerate(relp["neuron_relp_bits"]):
        for j in top(row, 2):
            nominate("neuron", i, j, "relp", row[j])
        dark = stats["dark_space_frac"][i] >= 0.9
        if i == last:
            for j in top(stats["dL_total"], 2):
                nominate("neuron", i, j, "ablation", stats["dL_total"][j])
            share = stats["double_negative_leak_share"][i]
            score = share * stats["quadrant_dL_total"][:, 3].abs()
            intervals = _supported_effects(
                model,
                split,
                temperature,
                stats,
                top(stats["dL_gain"], 4, dark),
                top(score, 2, share >= 0.25) if model.config.objective == "mlm_15" else [],
            )
            for (reason, j), ci in intervals.items():
                nominate("neuron", i, j, reason, score[j] if reason == "closed_gate" else stats["dL_gain"][j])
                candidates["neuron", i, j][reason + "_ci"] = ci
        elif dark.any():
            energy = (stats["prevalence"][i] * stats["rms_write"][i].square()).sum(-1)
            pool = top(energy, 16, dark)
            effects = bb.instrumented_earlier_layer_gain_ablation(
                model, split, i, pool, temperature=temperature
            )
            gain = effects["dL_downstream_rms_mediated"]
            for k in top(gain, 2):
                nominate("neuron", i, pool[k], "downstream_gain", gain[k])
        for j, value in enumerate(relp["head_relp_bits"][i]):
            nominate("head", i, j, "attention", value)

    if nonlocal_units:
        remote_mass = torch.zeros_like(relp["head_relp_bits"])
        moments = torch.zeros_like(relp["neuron_relp_bits"]).repeat(3, 1, 1)
        n = 0
        for ids, mask, y in bb._batches(model, split, 128, 4096):
            clean = bb.instrumented_forward(model, ids)
            local = bb.instrumented_forward(model, ids, residue_distance=True, lag_band_mask=(4, None))
            pos = torch.arange(ids.size(1), device=ids.device)
            lag = pos[:, None] - pos + int(model.config.objective == "ar")
            remote = (lag.abs() >= 4) & (ids[:, None] < 20)
            for i, state in enumerate(clean.layers):
                weights = state.attn_weights.transpose(1, 2)[mask]
                remote_mass[i] += (weights * remote[mask][:, None]).sum((0, 2))
                act = state.act[mask].double()
                moments[:, i] += torch.stack(
                    [act, act.square(), (act - local.layers[i].act[mask]).square()]
                ).sum(1)
            n += len(y)
        mean, second, mse = moments / n
        sensitivity = mse / (second - mean.square()).clamp_min(1e-12)
        clean_loss = bb._evaluate(model, split, temperature, 128)
        for i, row in enumerate(remote_mass / n):
            for j, mass in enumerate(row):
                harm = bb._evaluate(model, split, temperature, 128, head_ablate={i: [j]}) - clean_loss
                nominate("head", i, j, "nonlocal", mass * abs(harm) ** 0.5)
                candidates["head", i, j]["remote_mass"] = float(mass)
        for ij in top(sensitivity.flatten(), 2):
            i, j = divmod(ij, model.config.d_ff)
            harm = bb._evaluate(model, split, temperature, 128, neuron_ablate={i: [j]}) - clean_loss
            nominate("neuron", i, j, "nonlocal", sensitivity[i, j] * abs(harm) ** 0.5)

    for (kind, i, j), unit in candidates.items():
        effects = dict(
            relp_bits=float(relp[kind + "_relp_bits"][i, j]),
            direct_bits=float(relp[kind + "_direct_bits"][i, j]),
        )
        if kind == "neuron":
            unit["scale"] = float(stats["up_scale"][i, j])
            unit["j_lens"] = dict(
                readout_20=(stats["write"][i, j] @ bb._readout(model).T).tolist(),
                pursuit_ids=stats["j_lens"][i, j].tolist(),
                pursuit_share=stats["j_share"][i, j].tolist(),
                pursuit_control=stats["j_control"][i, j].tolist(),
            )
            effects.update(dark_space_frac=float(stats["dark_space_frac"][i, j]), dark_dim=stats["dark_dim"])
            if i == last:
                effects.update({k: float(stats[k][j]) for k in ("dL_total", "dL_gain", "dL_direct")})
        unit["effects"] = effects
    return sorted(candidates.values(), key=lambda u: (-u["leverage"], u["layer"], u["index"])), relp, stats


@torch.no_grad()
def calibration_bundle(model, split, unit, prior, temperature, *, grid=None, edits=False, planted=None):
    """Export only scored measurements and observable contexts. Never export clean target labels."""
    parts, changes = defaultdict(list), defaultdict(list)
    objective = model.config.objective
    width = int(split.lengths.max())
    for ids, mask, labels, clusters, query_sites in scored_edit_batches(model, split):
        trimmed = min(width, ids.size(1))
        for key, value, pad in (("input_ids", ids, 20), ("scored_mask", mask, 0)):
            parts[key].append(
                torch.nn.functional.pad(value[:, :trimmed], (0, width - trimmed), value=pad).cpu().numpy()
            )
        parts["cluster_ids"].append(clusters)
        parts["prior_probs"].append(
            prior(ids, loss_indices=mask.flatten().nonzero().flatten()).exp().cpu().numpy()
        )
        if planted:
            y = discovery.planted_values(planted, ids.cpu().numpy())[mask.cpu().numpy()]
            parts["y"].append(y)
            if grid is not None:
                parts["clean_loss"].append(np.zeros_like(y))
                parts["loss_values"].append((grid[None] - y[:, None]) ** 2)
            continue
        clean = bb.instrumented_forward(model, ids, fp64_rms=True)
        actual, quadrant = unit_values(clean, unit)
        parts["y"].append(actual[mask].cpu().numpy())
        if quadrant is not None:
            parts["quadrant"].append(quadrant[mask].cpu().numpy())
        if grid is not None:

            def loss(trace):
                return bb._loss(trace.base_offset[mask] + trace.logits_nn[mask] / temperature, labels)

            parts["clean_loss"].append(loss(clean).cpu().numpy())
            values = [loss(intervene(model, ids, clean, unit, mask, float(value))) for value in grid]
            parts["loss_values"].append(torch.stack(values, 1).cpu().numpy())
        if edits:
            names = discovery.EDIT_NAMES + (("mask_past", "mask_future") if objective == "mlm_15" else ())
            for name, values in edit_deltas(
                model, ids, mask, unit, actual, names, query_sites=query_sites
            ).items():
                changes[name].append(values[0])
    data = {k: np.concatenate(v) for k, v in parts.items()}
    data["input_ids"] = data["input_ids"].astype(np.uint8)
    data["cluster_ids"] = data["cluster_ids"].astype(str)
    if grid is not None:
        data["loss_grid"] = grid
    if changes:
        data["edit_effects"] = {k: float(np.mean(np.concatenate(v))) for k, v in changes.items()}
    return data


def save_bundle(path, bundle):
    fields = dict(bundle)
    fields["edit_effects"] = json.dumps(fields.get("edit_effects", {}), allow_nan=False)
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **fields)
    temp.replace(path)
    seal(path)
    return sha256_file(path)


def load_bundle(path, expected):
    if sha256_file(path) != expected:
        raise ValueError("Calibration checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    data["edit_effects"] = json.loads(data["edit_effects"].item())
    return data
