"""Packed batches retain residue order, sequence isolation and the padded training objective."""

from contextlib import nullcontext
import gc

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.infosd.capacity_scaling.backbones import ARCH_NAMES, SparseMoE, _flash_varlen, build_backbone
from src.infosd.capacity_scaling.data import (
    DISJOINT_PASSES,
    BatchPlan,
    SequenceSplit,
    make_batch,
    merge_batches,
)
from src.infosd.capacity_scaling.evaluator import cache_split_logits
from src.infosd.core.optimizers import build_infosd_optimizer

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FlashAttention")
LENGTHS = (53, 7, 85, 34)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _split(device, sizes):
    n = len(sizes)
    lengths = torch.tensor(sizes, dtype=torch.int32)
    rng = torch.Generator().manual_seed(5)
    split = SequenceSplit(
        torch.randint(20, (sum(sizes),), dtype=torch.uint8, generator=rng),
        F.pad(lengths.cumsum(0), (1, 0)), lengths, np.arange(n), np.arange(n),
        torch.randint(21, (sum(sizes),), dtype=torch.uint8, generator=rng),
    ).to(device)
    counts = [sum((s + DISJOINT_PASSES - 1 - i) // DISJOINT_PASSES for s in sizes) for i in range(DISJOINT_PASSES)]
    return split, BatchPlan(torch.arange(n - 1, -1, -1, device=device), max(sizes), sum(sizes), counts)


def _paired(device, objective, sizes=LENGTHS, mask_pass=None):
    split, plan = _split(device, sizes)
    torch.manual_seed(31)
    padded = make_batch(split, plan, objective, mask_pass=mask_pass)
    torch.manual_seed(31)
    packed = make_batch(split, plan, objective, mask_pass=mask_pass, packed=True)
    for name in ("input_ids", "targets", "struct_3di"):
        assert torch.equal(getattr(padded, name)[padded.valid_mask], getattr(packed, name))
    # Check order as well as membership, even when target tokens are repeated.
    linear = padded.valid_mask.flatten().nonzero().flatten()
    assert torch.equal(linear[packed.loss_indices], padded.loss_indices)
    assert not packed.has_pad and packed.valid_mask is None
    assert packed.packed.cu_seqlens.dtype == torch.int32
    assert packed.packed.cu_seqlens.tolist() == [0, *np.cumsum(sizes[::-1])]
    assert packed.packed.positions.tolist() == [i for size in sizes[::-1] for i in range(size)]
    return padded, packed


@pytest.mark.parametrize("sizes", [LENGTHS, (4, 4), (1, 8, 2)])
def test_complementary_masks_and_merged_layout(sizes):
    packed = [_paired("cpu", "mlm_15", sizes, i)[1] for i in range(DISJOINT_PASSES)]
    scored = torch.cat([b.loss_indices for b in packed])
    assert torch.equal(scored.sort().values, torch.arange(sum(sizes)))
    left, right = packed[0], _paired("cpu", "mlm_15", (101, 25))[1]
    batch = merge_batches(left, right)
    assert batch.packed.max_seqlen == 101
    assert batch.packed.cu_seqlens.tolist() == [*left.packed.cu_seqlens.tolist(), sum(sizes) + 25, sum(sizes) + 126]
    for name in ("targets", "struct_3di"):
        expected = torch.cat([getattr(b, name)[b.loss_indices] for b in (left, right)])
        assert torch.equal(getattr(batch, name)[batch.loss_indices], expected)
    model = build_backbone("dense_transformer", "p0056k", use_input_3di=True)
    expected = torch.cat([model(b.input_ids, **b.model_args()) for b in (left, right)])
    torch.testing.assert_close(model(batch.input_ids, **batch.model_args()), expected, atol=1e-6, rtol=1e-5)


def _model(arch, objective, device):
    torch.manual_seed(42)
    return build_backbone(
        arch, "p0056k", objective, use_input_3di=True, use_aux_3di=True, use_aux_coarse=True,
    ).to(device)


def _run(model, batch, dtype, *, logits=True):
    model.zero_grad(set_to_none=True)
    args = batch.model_args()
    if logits:
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype) if dtype else nullcontext():
            y = model(batch.input_ids, **args)
    with torch.autocast("cuda", dtype=dtype) if dtype else nullcontext():
        loss = model(batch.input_ids, **args, targets=batch.targets)
    loss.backward()
    gradients = torch.cat([p.grad.flatten() for p in model.parameters()])
    return (y.float() if logits else None), loss.detach(), gradients


def _compare(expected, actual, dtype, label):
    # Distinct attention kernels and fused reductions round at different points.
    # Bound both the worst individual error and the error over all parameters.
    tol = {
        None: (0, 0, 5e-7, 2e-6),
        torch.float16: (2e-3, 3e-4, 4e-4, 1e-3),
        torch.bfloat16: (1.6e-2, 2e-3, 3e-3, 6e-3),
    }[dtype]
    diffs = [float((a - b).abs().max()) if a is not None else None for a, b in zip(actual, expected)]
    relative = float((actual[-1] - expected[-1]).norm() / expected[-1].norm())
    print(f"{label} {dtype} max abs diff logits={diffs[0]} loss={diffs[1]} grad={diffs[2]} relative grad={relative}")
    for actual_diff, limit in zip(diffs, tol):
        if actual_diff is not None:
            assert actual_diff <= limit
    assert relative <= tol[-1]


@pytest.mark.parametrize("arch", ARCH_NAMES)
@pytest.mark.parametrize("objective", ["ar", "mlm_15"])
@pytest.mark.parametrize("device,dtype", [
    ("cpu", None),
    pytest.param("cuda", torch.float16, marks=cuda),
    pytest.param("cuda", torch.bfloat16, marks=cuda),
])
def test_packed_forward_loss_and_backward(arch, objective, device, dtype):
    model = _model(arch, objective, device)
    padded, packed = _paired(device, objective)
    reference = _run(model, padded, dtype)
    result = _run(model, packed, dtype)
    _compare(reference, result, dtype, f"{device} {objective} {arch}")


@pytest.mark.parametrize("device,dtype", [("cpu", None), pytest.param("cuda", torch.bfloat16, marks=cuda)])
def test_packing_preserves_dropout_draws(device, dtype):
    model = build_backbone("dense_transformer", "p0056k", "ar", dropout=0.2).to(device)
    padded, packed = _paired(device, "ar")
    torch.manual_seed(9)
    reference = _run(model, padded, dtype)
    next_draw = torch.rand(16, device=device)
    torch.manual_seed(9)
    result = _run(model, packed, dtype)
    assert torch.equal(torch.rand(16, device=device), next_draw)
    _compare(reference, result, dtype, f"{device} dropout")


@pytest.mark.parametrize("device,dtype", [("cpu", torch.float64), pytest.param("cuda", torch.float32, marks=cuda)])
def test_packed_full_precision_fallback_and_rope_growth(device, dtype, monkeypatch):
    from src.infosd.capacity_scaling import backbones

    monkeypatch.setattr(backbones, "_flash_varlen", lambda *args: pytest.fail("Unexpected FlashAttention"))
    model = build_backbone("sparse_moe", "p0056k", max_seq_len=8).to(device=device, dtype=dtype)
    padded, packed = _paired(device, "mlm_15")
    with pytest.raises(ValueError, match="packed layout"):
        model(packed.input_ids)
    actual = model(packed.input_ids, packed=packed.packed)
    assert model.rope_cos.size(0) >= max(LENGTHS)
    expected = model(padded.input_ids)[padded.valid_mask]
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    actual.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@cuda
@pytest.mark.parametrize("causal", [False, True])
def test_flash_kernel_matches_independent_sequences(causal):
    torch.manual_seed(18)
    lengths = (35, 51, 63)
    layout = _paired("cuda", "ar", lengths[::-1])[1].packed
    qkv = torch.randn(sum(lengths), 3, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    actual = _flash_varlen(*qkv.unbind(1), layout, causal)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        expected = torch.cat([
            F.scaled_dot_product_attention(
                *(t.transpose(0, 1)[None] for t in part.unbind(1)), is_causal=causal
            )[0].transpose(0, 1) for part in qkv.split(lengths)
        ])
    upstream = torch.randn_like(actual)
    grad = torch.autograd.grad(actual, qkv, upstream)[0]
    ref = torch.autograd.grad(expected, qkv, upstream)[0]
    print(f"Flash causal={causal} max abs diff logits={(expected - actual).detach().abs().max()} grad={(grad-ref).abs().max()}")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(grad, ref, atol=0, rtol=0)


@cuda
@pytest.mark.parametrize("arch", ["dense_transformer", "sparse_moe"])
def test_compiled_varlen_training_across_shapes(arch):
    model = _model(arch, "mlm_15", "cuda")
    torch._dynamo.reset()
    try:
        before = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        network = torch.compile(model, dynamic=True, fullgraph=True)
        for sizes in (LENGTHS, (58, 70, 92, 47, 38), (99, 119, 69), (71, 145, 138, 95, 57, 62)):
            padded, packed = _paired("cuda", "mlm_15", sizes)
            expected = _run(model, padded, torch.bfloat16, logits=False)
            actual = _run(network, packed, torch.bfloat16, logits=False)
            _compare(expected, actual, torch.bfloat16, f"compiled {arch}")
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"] - before
        print(f"dynamic fullgraph training graphs={graphs}")
        assert 1 <= graphs <= 2
    finally:
        torch._dynamo.reset()


@pytest.fixture
def compiled_cuda_case():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()


@cuda
@pytest.mark.usefixtures("compiled_cuda_case")
@pytest.mark.parametrize("rung", ["p03p85m", "p54p6m"])
@pytest.mark.parametrize("arch", ARCH_NAMES)
@pytest.mark.parametrize("packed", [True, False], ids=["packed", "padded"])
def test_compiled_bf16_training_and_milestone(arch, rung, packed):
    torch.manual_seed(42)
    model = build_backbone(arch, rung, use_input_3di=rung == "p03p85m").cuda()
    optimizer = build_infosd_optimizer(
        model, device=torch.device("cuda"), optimizer_name="muon", d_model=model.config.d_model,
    )
    network = torch.compile(model, dynamic=True)
    initial = model.lm_head.weight.detach().clone()
    for sizes in (LENGTHS, (58, 70, 92, 47, 38)):
        split, plan = _split("cuda", sizes)
        batch = make_batch(split, plan, "mlm_15", packed=packed)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = network(batch.input_ids, targets=batch.targets, **batch.model_args())
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
    assert not torch.equal(initial, model.lm_head.weight)

    network.eval()
    batch = make_batch(split, plan, "mlm_15", mask_pass=0, packed=packed)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = network(batch.input_ids, **batch.model_args())
    assert logits.shape == (len(batch.loss_indices), 20)
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()


@cuda
@pytest.mark.usefixtures("compiled_cuda_case")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_compiled_sparse_expert_precision(dtype):
    moe = SparseMoE(64, 192).cuda()
    network = torch.compile(moe, dynamic=True)
    tokens = torch.randn(79, 64, device="cuda", dtype=dtype, requires_grad=True)
    valid = torch.ones(79, device="cuda", dtype=torch.bool)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype == torch.float16):
        output, penalty = network(tokens, valid)
    assert output.dtype == dtype
    (output.float().square().mean() + penalty).backward()
    assert torch.isfinite(tokens.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in moe.parameters())


@cuda
def test_seven_pass_packed_evaluation():
    split, _ = _split("cuda", (256, 257, 257, 256))
    model = _model("dense_transformer", "mlm_15", "cuda")
    shapes = []
    model.register_forward_pre_hook(lambda module, args: shapes.append(args[0].shape))
    actual, targets = cache_split_logits(model, split, "mlm_15")
    assert shapes == [(split.total_tokens,)] * DISJOINT_PASSES
    assert actual.shape == (split.total_tokens, 20)
    assert torch.equal(targets.sort().values, split.tokens_flat.long().sort().values)
