"""CPU BF16 autocast regressions for AttnRes depth routing."""
from __future__ import annotations

import pytest
import torch
from torch.testing import assert_close

from src.capability.architectures.backbone import ModularTransformerBlock
from src.capability.architectures.residual_routing import attnres_depth_aggregate, attnres_key_rmsnorm
from src.capability.architectures.spec import build_architecture_spec


@pytest.mark.parametrize("n_sources", [1, 3])
@pytest.mark.parametrize("output_dtype", [torch.float32, torch.bfloat16])
def test_depth_aggregation_matches_fp32_under_cpu_autocast(
    n_sources: int, output_dtype: torch.dtype
) -> None:
    rng = torch.Generator().manual_seed(8)
    query = torch.tensor([0.231, -0.407, 0.115, 0.631, -0.238], requires_grad=True)
    sources = [
        torch.randn(2, 3, 5, generator=rng)
        .to(output_dtype if i == 0 else torch.float32)
        .requires_grad_()
        for i in range(n_sources)
    ]
    grad_out = torch.randn(2, 3, 5, generator=rng)

    keys = [attnres_key_rmsnorm(u) for u in sources]
    expected_alpha = torch.stack([(key * query).sum(dim=-1) for key in keys]).softmax(dim=0)
    values = torch.stack([u.float() for u in sources])
    expected_out = (expected_alpha.unsqueeze(-1) * values).sum(dim=0).to(output_dtype)
    grad_out = grad_out.to(output_dtype)
    expected_grads = torch.autograd.grad(expected_out, (query, *sources), grad_out)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, alpha = attnres_depth_aggregate(query, sources, [attnres_key_rmsnorm(u) for u in sources])
        assert torch.is_autocast_enabled("cpu")

    assert out.dtype == output_dtype
    assert alpha.dtype == torch.float32
    assert_close(out, expected_out, rtol=1e-5, atol=1e-6)
    assert_close(alpha, expected_alpha, rtol=1e-6, atol=1e-7)
    grads = torch.autograd.grad(out, (query, *sources), grad_out)
    assert bool(grads[0].count_nonzero()) == (n_sources > 1)
    for actual, expected in zip(grads, expected_grads):
        assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_independent_step_query_retains_fp32_values_and_dense_gradient() -> None:
    block = ModularTransformerBlock(
        layer_idx=1,
        n_layers_total=3,
        d_model=4,
        n_heads=1,
        d_ff=8,
        is_causal=False,
        arch_spec=build_architecture_spec("attnres_block_looped_k2_indep", scale_id="0.5m"),
        is_loop_core_block=True,
    )
    q_mat = block.attnres_loop_query_attn
    with torch.no_grad():
        q_mat.copy_(torch.linspace(0.031, 0.739, q_mat.numel()).reshape_as(q_mat))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        q0 = block.get_attnres_query("attn", step_idx=0, device=q_mat.device)
        q1 = block.get_attnres_query("attn", step_idx=1, device=q_mat.device)
        assert torch.is_autocast_enabled("cpu")

    assert_close(q0, q_mat[0], rtol=0, atol=0)
    assert_close(q1, q_mat[1], rtol=0, atol=0)
    grad_q = torch.tensor([0.231, -0.407, 0.115, 0.631])
    ((q0 - q1) * grad_q).sum().backward()
    assert q_mat.grad is not None and q_mat.grad.layout == torch.strided
    expected_grad = torch.zeros_like(q_mat)
    expected_grad[0] = grad_q
    expected_grad[1] = -grad_q
    assert_close(q_mat.grad, expected_grad, rtol=0, atol=0)
