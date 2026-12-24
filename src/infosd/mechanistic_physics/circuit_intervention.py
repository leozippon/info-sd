"""Gauge-fixed unit measurements and context-only interventions at scored sites."""

from collections import defaultdict

import numpy as np
import torch

from ..capacity_scaling.data import DISJOINT_PASSES, make_batch, plan_batches
from ..core.amino_acids import AA20
from . import backbone_dissection as bb
from . import circuit_dsl as dsl
from .circuit_statistics import (
    adjudicate_committed_circuit as adjudicate_committed_circuit,
    benjamini_hochberg as benjamini_hochberg,
    benjamini_yekutieli as benjamini_yekutieli,
    cluster_bootstrap_pvalue as cluster_bootstrap_pvalue,
    holm_bonferroni as holm_bonferroni,
    paired_cluster_sign_flip as paired_cluster_sign_flip,
    partial_conjunction_pvalue as partial_conjunction_pvalue,
    tost_equivalence as tost_equivalence,
)

DEFAULT_MAX_EDIT_SITES = 1024
_QUERY_EDITS = {
    "ar": {"shuffle", "phase_disrupt", "mirror"},
    "mlm_15": {"mask_past", "mask_future"},
}


def counterfactual_edits(input_ids, objective, *, positions=None, seed=0, window=8):
    """Operate on observable tokens only. Pass one query coordinate per row for prefix edits."""
    if objective not in ("ar", "mlm_15") or window <= 0:
        raise ValueError("Invalid edit objective or window")
    tensor = torch.is_tensor(input_ids)
    x = input_ids if tensor else torch.as_tensor(input_ids)
    if x.ndim != 2:
        raise ValueError("Expected padded inputs")
    if positions is None:
        positions = (x != 20).sum(1) - 1 if objective == "ar" else (x == 21).int().argmax(1)
    t = torch.as_tensor(positions, device=x.device).reshape(-1, 1)
    pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
    valid = (x < 20) & ((pos <= t) if objective == "ar" else (pos != t))
    gen = torch.Generator(device=x.device).manual_seed(seed)
    rank = valid.long().cumsum(1) - 1
    count = valid.sum(1, keepdim=True)
    order = pos.masked_fill(~valid, x.size(1)).argsort(1)

    def reorder(indices):
        source = order.gather(1, indices.clamp(0, x.size(1) - 1))
        return torch.where(valid, x.gather(1, source), x)

    keys = torch.rand(x.shape, generator=gen, device=x.device).masked_fill(~valid, 2)
    shuffled = keys.argsort(1).gather(1, rank.clamp_min(0))
    mapping = bb._permutation(np.random.default_rng(seed), True)
    charge = np.arange(20)
    for a, b in ("KD", "RE"):
        i, j = AA20.index(a), AA20.index(b)
        charge[i], charge[j] = j, i

    def relabel(table):
        return torch.where(valid, x.new_tensor(table)[x.long().clamp_max(19)], x)

    repeat = valid & valid.roll(1, 1) & (pos > 0) & (x == x.roll(1, 1))
    swap = rank ^ 1
    result = dict(
        shuffle=torch.where(valid, x.gather(1, shuffled), x),
        relabel=relabel(mapping),
        repeat_disrupt=torch.where(repeat, (x + 1) % 20, x),
        phase_disrupt=reorder(torch.where(swap < count, swap, rank)),
        charge_swap=relabel(charge),
        mirror=reorder(count - rank - 1),
    )
    if objective == "mlm_15":
        for name, distance in (("mask_past", t - pos), ("mask_future", pos - t)):
            result[name] = x.masked_fill(valid & (distance > 0) & (distance <= window), 21)
    return result if tensor else {k: v.numpy() for k, v in result.items()}


def scored_batches(model, split, batch_tokens=4096):
    """Keep cluster labels aligned after length bucketing and disjoint MLM scoring."""
    for ids, mask, labels, groups, _ in scored_edit_batches(model, split, batch_tokens, split.total_tokens):
        yield ids, mask, labels, groups


def _query_sample(split, limit):
    """Draw one site per equal-sized bin in cluster/sequence order, before batching or masking."""
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("Expected a positive integer edit site limit")
    if split.total_tokens <= limit:
        return None
    order = np.argsort(split.cluster_ids, kind="stable")
    offsets = split.offsets.cpu().numpy()
    ends = np.cumsum(np.diff(offsets)[order])
    edges = np.linspace(0, split.total_tokens, limit + 1, dtype=np.int64)
    sites = np.random.default_rng(0).integers(edges[:-1], edges[1:])
    rows = np.searchsorted(ends, sites, side="right")
    selected = offsets[order[rows] + 1] - (ends[rows] - sites)
    sample = torch.zeros(split.total_tokens, dtype=torch.bool, device=split.device)
    sample[torch.as_tensor(selected, device=split.device)] = True
    return sample


def scored_edit_batches(model, split, batch_tokens=4096, max_edit_sites=DEFAULT_MAX_EDIT_SITES):
    """Score every site, carrying a separate split-wide mask for query-specific edits."""
    split = split.to(bb._device(model))
    objective = model.config.objective
    sample = _query_sample(split, max_edit_sites)
    for plan in plan_batches(split, batch_tokens):
        for k in range(DISJOINT_PASSES) if objective == "mlm_15" else [None]:
            batch = make_batch(split, plan, objective, mask_pass=k)
            if batch.loss_indices.numel():
                mask = torch.zeros_like(batch.valid_mask)
                mask.view(-1)[batch.loss_indices] = True
                r, t = mask.nonzero(as_tuple=True)
                rows = plan.indices[r]
                query_sites = mask
                if sample is not None:
                    query_sites = torch.zeros_like(mask)
                    query_sites[r, t] = sample[split.offsets[rows] + t]
                yield (
                    batch.input_ids,
                    mask,
                    batch.targets[mask],
                    split.cluster_ids[rows.cpu().numpy()],
                    query_sites,
                )


def unit_values(trace, unit):
    layer, index = unit["layer"], unit["index"]
    state = trace.layers[layer]
    if unit["kind"] == "head":
        h = state.head_values[:, index]
        axis = h.new_tensor(unit["axis"])
        if axis.shape != (64,) or not torch.isfinite(axis).all() or not axis.norm():
            raise ValueError("Invalid head axis")
        return h @ (axis / axis.norm()), None
    if unit["kind"] != "neuron":
        raise ValueError("Unknown unit kind")
    scale = unit.get("scale", 1.0)
    if not scale or not np.isfinite(scale):
        raise ValueError("Invalid neuron scale")
    return state.act[..., index] * scale, bb._quadrant(state.gate[..., index], state.up[..., index] * scale)


def intervene(model, ids, clean, unit, sites, prediction):
    layer, index = unit["layer"], unit["index"]
    state = clean.layers[layer]
    actual, _ = unit_values(clean, unit)
    change = torch.where(sites, prediction - actual, 0)
    if unit["kind"] == "head":
        values = state.head_values[:, index]
        axis = values.new_tensor(unit["axis"])
        replaced = values + change[..., None] * (axis / axis.norm())
        options = dict(head_replace={layer: {index: replaced}})
    else:
        replaced = state.act[..., index] + change / unit.get("scale", 1.0)
        options = dict(neuron_replace={layer: {index: replaced}})
    return bb.instrumented_forward(model, ids, fp64_rms=True, base_offset=clean.base_offset, **options)


def predictor(circuit, observable_prior=None):
    predicate = dsl.compile_predicate(circuit["predicate_src"], circuit["objective"])
    link = dsl.CalibratedLink.from_dict(circuit["frozen_link_params"])
    if circuit.get("canonical_ast_sha256", predicate.ast_sha256) != predicate.ast_sha256:
        raise ValueError("Committed AST mismatch")
    if observable_prior is not None and observable_prior.meta.get("objective", "ar") != circuit["objective"]:
        raise ValueError("Wrong objective for observable prior")

    def predict(ids, mask):
        probs = None
        if "prior_" in predicate.canonical_src:
            if observable_prior is None:
                raise ValueError("Missing frozen observable prior")
            probs = observable_prior(ids).double().exp()
        ctx = dsl.ObservableContext.from_input_ids(ids, circuit["objective"], mask, prior_probs=probs)
        return link.predict(predicate.eval_torch(ctx))

    return predict


def edit_deltas(model, ids, mask, unit, actual, names, predict=None, pred=None, *, query_sites, budget=4096):
    """Reuse one pass for query-independent edits. AR permutations see only the prefix."""
    effects = defaultdict(list)
    obj = model.config.objective
    specific = _QUERY_EDITS[obj]

    def score(name, changed, sites, baseline):
        trace = bb.instrumented_forward(model, changed, fp64_rms=True, stop_at_layer=unit["layer"])
        obs = unit_values(trace, unit)[0][sites] - actual[baseline]
        delta = predict(changed, sites)[sites] - pred[baseline] if predict else torch.zeros_like(obs)
        effects[name].append(torch.stack((obs, delta)))

    if set(names) - specific:
        common = counterfactual_edits(ids, obj)
        for name in names:
            if name not in specific:
                score(name, common[name], mask, mask)
    if specific.intersection(names):
        rows, cols = query_sites.nonzero(as_tuple=True)
        for selected in torch.arange(len(rows), device=ids.device).split(max(1, budget // ids.size(1))):
            if not selected.numel():
                continue
            r, t = rows[selected], cols[selected]
            sites = torch.arange(ids.size(1), device=ids.device) == t[:, None]
            edits = counterfactual_edits(ids[r], obj, positions=t, seed=int(selected[0]))
            for name in names:
                if name in specific:
                    score(name, edits[name], sites, (r, t))
    return {name: torch.cat(parts, 1).cpu().numpy() for name, parts in effects.items()}


@torch.no_grad()
def bidirectional_unit_measurement(
    model,
    split,
    circuit,
    *,
    temperature=1.0,
    observable_prior=None,
    batch_tokens=4096,
    max_edit_sites=DEFAULT_MAX_EDIT_SITES,
    all_positions=False,
    quadrant_only=False,
    predict=None,
):
    """Return aligned clean, mean, zero and replacement losses in bits at every scored site."""
    if model.config.objective != circuit["objective"] or not 0 < temperature < np.inf:
        raise ValueError("Objective or temperature mismatch")
    unit = circuit["unit"]
    mean = float.fromhex(circuit["ablation_mean_hex"])
    predict = predict or predictor(circuit, observable_prior)
    data, edits = defaultdict(list), defaultdict(list)
    sampled_groups = []
    for ids, mask, labels, groups, query_sites in scored_edit_batches(
        model, split, batch_tokens, max_edit_sites
    ):
        clean = bb.instrumented_forward(model, ids, fp64_rms=True)
        actual, quadrant = unit_values(clean, unit)
        pred = predict(ids, mask)
        sites = (ids != 20) if all_positions else mask
        if quadrant_only:
            if quadrant is None:
                raise ValueError("Quadrant requires a neuron")
            sites = sites & (quadrant == 3)

        def loss(trace):
            return bb._loss(trace.base_offset[mask] + trace.logits_nn[mask] / temperature, labels)

        data["cluster_ids"].append(groups)
        data["y"].append(actual[mask].cpu().numpy())
        data["pred"].append(pred[mask].cpu().numpy())
        data["clean"].append(loss(clean).cpu().numpy())
        for name, value in (("abl_mean", mean), ("abl_zero", 0.0), ("repl", pred)):
            changed = intervene(model, ids, clean, unit, sites, value)
            data[name].append(loss(changed).cpu().numpy())
        if not quadrant_only and (names := circuit.get("edit_predictions")):
            sampled_groups.append(groups[query_sites[mask].cpu().numpy()])
            for name, values in edit_deltas(
                model, ids, mask, unit, actual, names, predict, pred, query_sites=query_sites
            ).items():
                edits[name].append(values)
    result = {key: np.concatenate(values) for key, values in data.items()}
    result["edits"] = {key: np.concatenate(values, 1) for key, values in edits.items()}
    if sampled_groups:
        clusters = np.concatenate(sampled_groups)
        result["edit_cluster_ids"] = dict.fromkeys(
            _QUERY_EDITS[circuit["objective"]] & edits.keys(), clusters
        )
    if len(result["clean"]) != split.total_tokens:
        raise ValueError("Incomplete site coverage")
    harm = np.mean(result["abl_mean"] - result["clean"])
    result["fidelity_mean"] = (
        0.0
        if np.ptp(result["pred"]) == 0
        else float(1 - np.mean(result["repl"] - result["clean"]) / harm)
        if harm
        else None
    )
    return result
