"""Archive isolation, objective invariants and matched parameter accounting."""

from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.infosd.capacity_scaling.backbones import (
    ARCH_NAMES,
    LADDER_RUNGS,
    SparseMoE,
    _lattice,
    backbone_parameter_count,
    build_adaptive_rungs_in_bracket,
    ladder_config,
    resolve_adaptive_rung,
    build_backbone,
    count_backbone_parameters,
)
from src.infosd.capacity_scaling.data import (
    DISJOINT_PASSES,
    PAD_TOKEN_ID,
    SPECIAL_TOKEN_ID,
    STRUCT_3DI_PAD_ID,
    SequenceSplit,
    coarse_targets,
    load_dataset_bundle,
    make_batch,
    plan_batches,
)
from src.infosd.core.optimizers import build_infosd_optimizer


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def write_split(path, seed, ids, names, first=None, **metadata):
    rng = np.random.default_rng(seed)
    lengths = np.array([14 + i % 3 for i in range(len(ids))], dtype=np.int32)
    tokens = rng.integers(20, size=lengths.sum(), dtype=np.uint8)
    if first is not None:
        tokens[: len(first)] = first
    np.savez(
        path,
        lengths=lengths,
        offsets=np.r_[0, lengths.cumsum()],
        tokens_flat=tokens,
        cluster_ids=ids,
        cluster_names=names,
        struct_3di_flat=tokens[::-1],
        **metadata,
    )
    return tokens[: lengths[0]]


def test_component_and_parent_isolation_precedes_filtering_and_fold_caps(tmp_path):
    train, *paths = [tmp_path / f"split_{i}.npz" for i in range(7)]
    h, f = paths[:3], paths[3:]
    write_split(train, 0, [0, 1, 2], ["a", "b", "c"])
    for i in range(3):
        write_split(h[i], 1 + i, [0, 1], ["a", "unseen"])
        write_split(f[i], 4 + i, [0, 0], [f"parent_{i}"], component_ids=[2 * i, 2 * i + 1])
    opts = dict(min_holdout_sequences=1, min_extra_holdout_sequences=2, max_eval_seqs_per_fold=1)
    bundle = load_dataset_bundle(train, holdout_F_paths=f, extra_holdout_F_paths={"F_pairwise_isolated": f}, **opts)
    assert not bundle.holdout_H
    assert bundle.extra_holdout_F["F_pairwise_isolated"] is bundle.holdout_F
    assert bundle.audit["holdout_F_pairwise_isolated_set1"] == bundle.audit["holdout_F_set1"]
    for i, split in enumerate(bundle.holdout_F):
        assert split.prefix(1).component_ids.tolist() == [2 * i + int(split.seq_ids[0])]
    for parent, components, error in [
        ("a", [4, 5], "cluster overlap"), ("unseen", [4, 5], "cluster overlap"),
        ("parent_0", [4, 5], "cluster overlap"), ("outside", [4, 1], "component overlap"),
        ("outside", [4], "Invalid component_ids"),
    ]:
        write_split(f[2], 6, [0, 0], [parent], component_ids=components)
        with pytest.raises(ValueError, match=error):
            load_dataset_bundle(train, h, f, **opts)
    write_split(f[2], 6, [0, 0], ["unseen"])
    with pytest.raises(ValueError, match="Incomplete component_ids"):
        load_dataset_bundle(train, h, f, **opts)
    for i in range(2):
        write_split(f[i], 4 + i, [0, 0], [f"parent_{i}"])
    load_dataset_bundle(train, h, f, **opts)
    with pytest.raises(ValueError, match="cluster overlap"):
        load_dataset_bundle(train, h, f, require_disjoint_F_clusters=True, **opts)


@pytest.mark.parametrize("shared", [False, True])
def test_extra_fold_minimum_is_independent_and_applies_before_sampling(tmp_path, shared):
    train = tmp_path / "train.npz"
    write_split(train, 0, [0, 1, 2], ["a", "b", "c"])
    primary = [tmp_path / f"primary{i}.npz" for i in range(3)]
    extra = primary if shared else [tmp_path / f"extra{i}.npz" for i in range(3)]
    for i in range(3):
        write_split(primary[i], i + 1, [0, 0], [f"primary{i}"])
        if not shared:
            write_split(extra[i], i + 4, [0, 0], [f"extra{i}"])
    options = dict(holdout_F_paths=primary, min_holdout_sequences=1, max_eval_seqs_per_fold=1,
                   extra_holdout_F_paths={"paired": extra})
    with pytest.raises(ValueError, match="min_extra_holdout_sequences"):
        load_dataset_bundle(train, min_extra_holdout_sequences=0, **options)
    with pytest.raises(ValueError, match="holdout_paired_set0.*min_extra_holdout_sequences"):
        load_dataset_bundle(train, min_extra_holdout_sequences=3, **options)
    bundle = load_dataset_bundle(train, min_extra_holdout_sequences=2, **options)
    assert bundle.extra_holdout_F["paired"][0].n_sequences == 1


def test_audited_archive_and_batches(tmp_path):
    train = tmp_path / "train.npz"
    h = [tmp_path / f"h{i}.npz" for i in range(3)]
    f = [tmp_path / f"f{i}.npz" for i in range(3)]
    first = write_split(train, 1, [0, 1] * 7 + [-1], ["a", "b"])
    for i in range(3):
        write_split(h[i], 2 + i, [0, 1, 2, 1], ["unseen", "b", "a"])
        write_split(f[i], 5 + i, ["remote"] * 4, [])
    b = load_dataset_bundle(train, h, f, min_holdout_sequences=3)
    assert b.train.cluster_ids[-1] == "singleton_14"
    assert sorted(b.cluster_counts) == [1, 7, 7]
    assert b.cluster_counts.dtype == np.int64
    for i, split in enumerate(b.holdout_H):
        assert split.cluster_ids.tolist() == ["b", "a", "b"]
        assert b.audit[f"holdout_H_set{i}"] == {
            "pre_filter": dict(sequences=4, tokens=59, clusters=3),
            "post_filter": dict(sequences=3, tokens=45, clusters=2),
        }
    assert [s.n_sequences for s in b.train_eval_sets] == [5] * 3
    assert len(set.union(*(set(s.seq_ids) for s in b.train_eval_sets))) == 15
    plans = plan_batches(b.train, 64, seed=3)
    assert sum(p.tokens for p in plans) == b.train.total_tokens
    for plan in plans:
        assert plan.tokens > 0.98 * len(plan.indices) * plan.width
        ar = make_batch(b.train, plan, "ar")
        assert (ar.input_ids[:, 0] == SPECIAL_TOKEN_ID).all()
        torch.testing.assert_close(
            ar.input_ids[:, 1:][ar.valid_mask[:, 1:]], ar.targets[:, :-1][ar.valid_mask[:, 1:]]
        )
        mlm = make_batch(b.train, plan, "mlm_15")
        assert (mlm.input_ids == SPECIAL_TOKEN_ID).sum() == round(0.15 * plan.tokens)
        assert not hasattr(mlm, "valid_indices")
        for batch in (ar, mlm):
            assert batch.input_ids.shape[1] == (16 if batch.has_pad else plan.width)
            assert batch.has_pad == (plan.tokens != batch.input_ids.numel())
            assert (batch.input_ids[~batch.valid_mask] == PAD_TOKEN_ID).all()
            assert (batch.struct_3di[~batch.valid_mask] == STRUCT_3DI_PAD_ID).all()
            assert batch.valid_mask.flatten()[batch.loss_indices].all()
        assert torch.equal(ar.loss_indices, torch.where(mlm.valid_mask.flatten())[0])
    assert coarse_targets(torch.arange(21)).tolist() == [i // 4 for i in range(20)] + [-100]
    with pytest.raises(ValueError, match="min_holdout"):
        load_dataset_bundle(train, h, f, min_holdout_sequences=4)
    for paths in (f, h):
        write_split(paths[2], 10, [0, 1, 1, 1], ["unseen", "a"], first)
        with pytest.raises(ValueError, match="train sequence overlap"):
            load_dataset_bundle(train, h, f, min_holdout_sequences=3)
        write_split(paths[2], 10, [0, 1, 1, 1], ["unseen", "a"])


@pytest.mark.parametrize("m", [4, 8, 16])
def test_holdout_floor_after_seen_cluster_filter(tmp_path, m):
    train = tmp_path / "train.npz"
    h = [tmp_path / f"h{i}.npz" for i in range(3)]
    f = [tmp_path / f"f{i}.npz" for i in range(3)]
    names = [str(i) for i in range(m)]
    write_split(train, 0, list(range(m)), names)
    for i in range(3):
        write_split(h[i], i + 1, list(range(m)) * 3 + [m], names + ["unseen"])
        write_split(f[i], i + 4, ["remote"] * 32, [])
    bundle = load_dataset_bundle(train, h, f)
    assert [s.n_sequences for s in bundle.holdout_H] == [3 * m] * 3
    write_split(f[2], 6, ["remote"] * 31, [])
    with pytest.raises(ValueError, match="holdout_F_set2"):
        load_dataset_bundle(train, h, f)
    write_split(h[0], 1, (list(range(m)) * 2)[:-1] + [m] * 20, names + ["unseen"])
    with pytest.raises(ValueError, match="holdout_H_set0"):
        load_dataset_bundle(train, h, f)


def _planned_batch(lengths=(257, 256, 257, 256)):
    lengths = torch.tensor(lengths, dtype=torch.int32)
    split = SequenceSplit(
        torch.randint(20, (int(lengths.sum()),), dtype=torch.uint8),
        F.pad(lengths.cumsum(0), (1, 0)),
        lengths,
        np.arange(len(lengths)),
        np.arange(len(lengths)),
    )
    (plan,) = plan_batches(split, 2048, seed=25)
    return split, plan


@pytest.mark.parametrize("lengths", [(257, 256, 257, 256), (11, 11, 11), (19, 19)])
def test_hash_ranked_passes_cover_valid_positions_once(lengths):
    split, plan = _planned_batch(lengths)
    masks = []
    for i, count in enumerate(plan.pass_counts):
        batch = make_batch(split, plan, "mlm_15", mask_pass=i)
        assert not batch.has_pad or batch.input_ids.shape[1] % 8 == 0
        mask = batch.input_ids == SPECIAL_TOKEN_ID
        assert mask.sum() == len(batch.loss_indices) == count
        assert torch.equal(mask.flatten().nonzero().flatten(), batch.loss_indices.sort().values)
        expected = (split.lengths[plan.indices] + DISJOINT_PASSES - 1 - i) // DISJOINT_PASSES
        assert torch.equal(mask.sum(1), expected)
        if plan.width >= 256:
            assert not torch.equal(mask[0, :256], mask[1, :256])
            assert not torch.equal(mask[:, :-7], mask[:, 7:])
        masks.append(mask)
    assert torch.equal(torch.stack(masks).sum(0), batch.valid_mask.long())
    repeated = make_batch(split, plan, "mlm_15", mask_pass=0)
    assert torch.equal(repeated.input_ids == SPECIAL_TOKEN_ID, masks[0])


@pytest.mark.parametrize("arch", ["dense_transformer", "sparse_moe"])
@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
@torch.no_grad()
def test_mixed_length_batched_attention(arch, objective):
    torch.manual_seed(42)
    split, plan = _planned_batch()
    model = build_backbone(arch, "p0056k", objective).eval()
    batch = make_batch(split, plan, objective)
    assert batch.has_pad and plan.tokens > 0.98 * len(plan.indices) * plan.width
    args = batch.model_args()
    args["loss_indices"] = None
    with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
        logits = model(batch.input_ids, **args)
    assert sdpa.call_count == len(model.layers)
    for call in sdpa.call_args_list:
        assert call.kwargs["is_causal"] == (objective == "ar")
        for tensor in call.args:
            assert tensor.transpose(1, 2)[~batch.valid_mask].count_nonzero() == 0
        if objective == "ar":
            assert call.kwargs["attn_mask"] is None
        else:
            expected = (~batch.valid_mask[:, None, None, :]).to(call.args[0].dtype) * -1e4
            torch.testing.assert_close(call.kwargs["attn_mask"], expected)
            assert call.kwargs["attn_mask"] is sdpa.call_args_list[0].kwargs["attn_mask"]
    assert logits[~batch.valid_mask].count_nonzero() == 0
    for row, length in enumerate(split.lengths[plan.indices].tolist()):
        expected = model(batch.input_ids[row : row + 1, :length], has_pad=False)
        torch.testing.assert_close(logits[row, :length], expected[0], atol=2e-6, rtol=1e-5)


@torch.no_grad()
def test_shared_attention_bias_matches_layerwise_bias_under_autocast():
    model = build_backbone("dense_transformer", "p0646k").eval()
    inputs = torch.tensor([[1, 2, 3], [4, PAD_TOKEN_ID, PAD_TOKEN_ID]])
    valid = inputs != PAD_TOKEN_ID
    sdpa = F.scaled_dot_product_attention
    biases = []

    def reference(q, k, v, *, attn_mask, is_causal):
        biases.append(attn_mask)
        bias = (~valid[:, None, None, :]).to(q.dtype) * -1e4
        torch.testing.assert_close(attn_mask, bias, rtol=0, atol=0)
        return sdpa(q, k, v, attn_mask=bias, is_causal=is_causal)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(inputs)
        with patch.object(F, "scaled_dot_product_attention", side_effect=reference):
            expected = model(inputs)
    assert len(biases) == len(model.layers) > 1 and all(b is biases[0] for b in biases)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


@pytest.mark.parametrize("arch", ARCH_NAMES)
@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
def test_causality_padding_and_auxiliary_heads(arch, objective):
    torch.manual_seed(42)
    model = build_backbone(arch, "p0056k", objective, use_input_3di=True, use_aux_3di=True, use_aux_coarse=True)
    x = torch.randint(20, (2, 19))
    struct = torch.randint(20, x.shape)
    logits = model(x, struct_3di=struct, has_pad=False)
    padded = torch.nn.functional.pad(x, (0, 13), value=PAD_TOKEN_ID)
    padded_struct = torch.nn.functional.pad(struct, (0, 13), value=7)
    extra = model(padded, struct_3di=padded_struct)
    torch.testing.assert_close(logits, extra[:, :19], atol=2e-6, rtol=1e-5)
    if objective == "ar":
        changed = x.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % 20
        torch.testing.assert_close(model(changed, struct_3di=struct)[:, :8], logits[:, :8])
    mask = torch.arange(x.numel()).reshape_as(x) % 7 == 0
    shapes = []
    model.lm_head.register_forward_pre_hook(lambda m, args: shapes.append(args[0].shape))
    loss = model(x, struct_3di=struct, targets=x, loss_mask=mask)
    assert shapes[0][0] == mask.sum()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_sparse_moe_matches_per_token_swiglu():
    torch.manual_seed(42)
    moe = SparseMoE(8, 64)
    # Route more than 64 tokens to one expert and none to the last.
    x = torch.rand(2, 35, 8)
    x[..., 0] = 1
    x.requires_grad_()
    with torch.no_grad():
        moe.router.weight[0].zero_()
        moe.router.weight[0, 0] = 3
        moe.router.weight[-1].copy_(-moe.router.weight[0])

    actual, penalty = moe(x, torch.ones(x.shape[:2], dtype=torch.bool))
    tokens = x.flatten(0, 1)
    logits = moe.router(tokens)
    probs = logits.softmax(-1)
    weights, experts = probs.topk(moe.top_k, dim=-1)
    outputs = []
    for token, row, scores in zip(tokens, experts, weights):
        parts = []
        for e in row:
            gate, value = F.linear(token, moe.w_gate_up[e]).chunk(2)
            parts.append(F.linear(F.silu(gate) * value, moe.w_down[e]))
        outputs.append(scores @ torch.stack(parts) / scores.sum())
    expected = torch.stack(outputs).view_as(x)
    counts = torch.bincount(experts.flatten(), minlength=moe.n_experts)
    assert counts[0] == len(tokens) and counts[-1] == 0
    balance = moe.n_experts * (probs.mean(0) * (counts / experts.numel())).sum()
    expected_penalty = 1e-2 * balance + 1e-4 * logits.logsumexp(-1).square().mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(penalty, expected_penalty)

    upstream = torch.randn_like(x)
    inputs = (x, moe.w_gate_up, moe.w_down, moe.router.weight)
    grads = torch.autograd.grad((actual * upstream).sum() + penalty, inputs)
    reference = torch.autograd.grad((expected * upstream).sum() + expected_penalty, inputs)
    torch.testing.assert_close(grads, reference)


def test_sparse_moe_padding_has_zero_signal_and_gradient():
    torch.manual_seed(42)
    moe = SparseMoE(8, 64)
    x = torch.randn(2, 9, 8, requires_grad=True)
    valid = torch.ones(x.shape[:2], dtype=torch.bool)
    padded = torch.cat((x.detach(), 10 * torch.randn(2, 5, 8)), dim=1).requires_grad_()
    mask = F.pad(valid, (0, 5), value=False)
    out, penalty = moe(x, valid)
    extra, padded_penalty = moe(padded, mask)
    torch.testing.assert_close(extra[:, :9], out)
    torch.testing.assert_close(padded_penalty, penalty)
    assert extra[~mask].count_nonzero() == 0

    dx, *grads = torch.autograd.grad(out.sum() + penalty, (x, *moe.parameters()))
    dp, *padded_grads = torch.autograd.grad(extra.sum() + padded_penalty, (padded, *moe.parameters()))
    torch.testing.assert_close(dp[:, :9], dx)
    torch.testing.assert_close(padded_grads, grads)
    assert dp[~mask].count_nonzero() == 0


@pytest.mark.parametrize(
    "arch,rung",
    [
        ("dense_transformer", "p0056k"),
        ("dense_transformer", "p0110k"),
        ("sparse_moe", "p0056k"),
        ("sparse_moe", "p0110k"),
        ("gated_conv", "p0056k"),
    ],
)
def test_dynamic_compile_across_batch_shapes(arch, rung):
    torch.manual_seed(42)
    model = build_backbone(arch, rung)
    hidden = []
    def capture_hidden(module, inputs, output):
        if not hidden:
            hidden.append(inputs[0])
        hidden.append(output[0])

    for layer in model.layers:
        layer.register_forward_hook(capture_hidden)

    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(fail_on_recompile_limit_hit=True):
            network = torch.compile(model, backend="eager", dynamic=True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for step in range(12):
                size, width = 2 + step % 5, 32 + step
                lengths = [width] * size
                lengths[-1] -= step % 2
                split, plan = _planned_batch(lengths)
                batch = make_batch(split, plan, "mlm_15")
                assert not batch.has_pad or batch.input_ids.shape[1] % 8 == 0
                assert batch.has_pad == (batch.input_ids.numel() != sum(lengths))
                args = batch.model_args()
                assert args["has_pad"] == batch.has_pad and "valid_indices" not in args
                network.zero_grad(set_to_none=True)
                hidden.clear()
                # Force a nonzero embedding at invalid sites to exercise the explicit mask.
                ids = batch.input_ids.masked_fill(~batch.valid_mask, SPECIAL_TOKEN_ID)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    loss = network(ids, targets=batch.targets, **args)
                assert torch.isfinite(loss)
                assert len(hidden) == len(model.layers) + 1
                for state in hidden:
                    assert state.dtype == torch.bfloat16
                    state.retain_grad()
                    assert state[~batch.valid_mask].count_nonzero() == 0
                loss.backward()
                for state in hidden:
                    assert state.grad[~batch.valid_mask].count_nonzero() == 0
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
                optimizer.step()
    finally:
        torch._dynamo.reset()


def test_ladder_and_optimizer_routing():
    assert len(LADDER_RUNGS) == 16
    previous = 0
    previous_shape = (0, 0, 0)
    with torch.device("meta"):
        for i, rung in enumerate(LADDER_RUNGS):
            totals = []
            for arch in ARCH_NAMES:
                model = build_backbone(arch, rung)
                counts = count_backbone_parameters(model)
                assert counts["n_layers"] >= 1 and model.config.head_dim == 64
                assert 0 < counts["P_non_embedding"] < counts["P_total"]
                assert (counts["P_active"] < counts["P_total"]) == (arch == "sparse_moe")
                cfg = model.config
                shape = (cfg.n_layers, cfg.d_model, cfg.d_ff)
                assert all(a <= b for a, b in zip(previous_shape, shape, strict=True))
                assert cfg.d_model % cfg.head_dim == 0
                assert cfg.d_ff == 3 * cfg.d_model
                assert counts["P_total"] == backbone_parameter_count(cfg)
                if i >= 7:
                    assert cfg.d_model == cfg.n_layers * 32
                totals.append(counts["P_total"])
            previous_shape = shape
            assert previous < totals[0]
            previous = totals[0]
            assert max(totals) / min(totals) < 1.10
    for arch in ARCH_NAMES:
        model = build_backbone(arch, "p0056k")
        opt = build_infosd_optimizer(
            model, optimizer_name="muon", device=torch.device("cpu"), d_model=model.config.d_model
        )
        groups = {id(p): g["name"] for g in opt.param_groups for p in g["params"]}
        assert groups[id(model.lm_head.weight)] == "adamw_decay"
        for layer in model.layers:
            if arch == "sparse_moe":
                assert groups[id(layer.ff.router.weight)] == "adamw_no_decay"
                for p in (layer.ff.w_gate_up, layer.ff.w_down):
                    assert p.ndim == 3 and groups[id(p)] == "muon"
            elif arch == "gated_conv":
                assert groups[id(layer.mixer.conv.weight)] == "adamw_no_decay"

@pytest.mark.parametrize("arch", ARCH_NAMES)
def test_adaptive_lattice(arch):
    existing = [5e6, 9e6]
    configs = build_adaptive_rungs_in_bracket(arch, 4e6, 15e6, existing)
    assert len(configs) == 3
    with torch.device("meta"):
        for cfg in configs:
            assert ladder_config(arch, cfg.rung) == cfg
            assert 20 <= cfg.d_model / cfg.n_layers <= 44
            assert cfg.head_dim == 64 and cfg.d_ff == 3 * cfg.d_model
            p = count_backbone_parameters(build_backbone(arch, cfg.rung))["P_total"]
            assert 4e6 < p < 15e6 and all(abs(p / q - 1) >= 0.12 for q in existing)
            assert resolve_adaptive_rung(arch, p) == cfg
            existing.append(p)
    assert resolve_adaptive_rung(arch, 56000).rung == "p0056k"
    with pytest.raises(ValueError, match="rung"):
        ladder_config(arch, "d128_l2_ff384")

    with pytest.raises(ValueError, match="rung"):
        ladder_config(arch, "d128_l4_ff256")

    spine = [ladder_config(arch, rung) for rung in LADDER_RUNGS]
    counts = [backbone_parameter_count(cfg) for cfg in spine]
    lattice = list(_lattice(arch, counts[-1], "mlm_15", {}, list(zip(counts, spine))))
    assert all(cfg.d_ff == 3 * cfg.d_model and cfg.head_dim == 64 for _, cfg in lattice)
    shapes = [(cfg.n_layers, cfg.d_model) for _, cfg in sorted(lattice)]
    assert all(a <= c and b <= d for (a, b), (c, d) in zip(shapes, shapes[1:]))
    refined = build_adaptive_rungs_in_bracket(arch, counts[0], counts[8], counts, max_new=10)
    assert refined
    for attr in ("n_layers", "d_model", "d_ff"):
        values = [getattr(cfg, attr) for cfg in sorted(spine + refined, key=backbone_parameter_count)]
        assert values == sorted(values)


def test_unpadded_attention_and_rope_growth():
    model = build_backbone("dense_transformer", "p0056k", max_seq_len=8)
    split, plan = _planned_batch([257, 257])
    assert not make_batch(split, plan, "mlm_15").has_pad
    inputs = torch.randint(20, (2, 17))
    with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
        expected = model(inputs, has_pad=False)
        assert sdpa.call_args.kwargs["attn_mask"] is None
    cached = model.rope_cos
    model(inputs, has_pad=False)
    assert model.rope_cos is cached and len(cached) >= 17
    restored = build_backbone("dense_transformer", "p0056k")
    restored.load_state_dict(model.state_dict())
    compiled = torch.compile(restored, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(inputs, has_pad=False), expected)


def test_stratified_holdout_cap(tmp_path):
    train = tmp_path / "train.npz"
    write_split(train, 0, [0, 1] * 12, ["a", "b"])
    paths = [tmp_path / f"split{i}.npz" for i in range(6)]
    for i, path in enumerate(paths):
        write_split(path, i + 1, [0] * 30 + [1] * 10, ["a", "b"])
    bundles = [load_dataset_bundle(train, paths[:3], paths[3:], max_eval_seqs_per_fold=4) for _ in range(2)]
    for b in bundles:
        assert all(split.n_sequences == 4 for split in b.train_eval_sets)
        assert all(sorted(split.cluster_ids) == ["a", "a", "a", "b"] for split in b.holdout_H + b.holdout_F)
        assert b.audit["holdout_H_set0"]["post_filter"]["sequences"] == 40
    assert np.array_equal(bundles[0].holdout_F[1].seq_ids, bundles[1].holdout_F[1].seq_ids)


def test_fixed_active_expert_sweep_holds_active_count_and_grows_routed_count():
    dense = ladder_config("dense_transformer", "p0056k")
    block = 3 * dense.d_model * dense.d_ff
    for experts in (2, 4, 8, 16, 32, 64):
        cfg = ladder_config("sparse_moe", "p0056k", n_experts=experts)
        counts = count_backbone_parameters(build_backbone("sparse_moe", "p0056k", n_experts=experts))
        assert counts["P_total"] == backbone_parameter_count(cfg)
        # Two active experts of width d_ff / 2 hold one dense feedforward block. Only the routers add to it.
        assert counts["P_active"] == backbone_parameter_count(dense) + cfg.n_layers * cfg.d_model * experts
        assert counts["P_total"] - counts["P_active"] == (experts - 2) // 2 * cfg.n_layers * block
    model = build_backbone("sparse_moe", "p0056k", n_experts=4).eval()
    ids = torch.randint(0, 20, (2, 12))
    assert model(ids, has_pad=False).shape[:2] == ids.shape
    # The default keeps the matched-total partition of one dense block across eight experts.
    matched = count_backbone_parameters(build_backbone("sparse_moe", "p0056k"))
    assert matched["P_total"] == backbone_parameter_count(dense) + dense.n_layers * dense.d_model * 8
    for arch, experts in (("dense_transformer", 4), ("sparse_moe", 1)):
        with pytest.raises(ValueError, match="fixed-active"):
            ladder_config(arch, "p0056k", n_experts=experts)
