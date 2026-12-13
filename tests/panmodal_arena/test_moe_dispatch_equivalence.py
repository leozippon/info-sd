"""The unpadded champion MoE dispatch reproduces the previous padded `bmm` forward and gradients."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from src.infosd.panmodal_arena.models import BatchedSparseTop2MoEFFN, PanModalArenaModel
from src.infosd.panmodal_arena.spec import build_toy_arena_spec
from src.infosd.panmodal_arena.training import compute_arena_training_loss


def _reference_moe_forward(self, x, valid_mask):  # verbatim previous padded `[E, max_c]` bmm dispatch
    bsz, seq_len, d = x.shape
    h = self.ffn_norm(x)
    flat_h = h.reshape(-1, d)
    flat_valid = valid_mask.reshape(-1).to(dtype=torch.bool)
    amp_dev = "cuda" if x.is_cuda else "cpu"
    with torch.amp.autocast(amp_dev, enabled=False):
        router_logits = F.linear(flat_h.float(), self.router.weight.float())
        probs = F.softmax(router_logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        gates = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        with torch.no_grad():
            assign_exp = torch.where(
                flat_valid.unsqueeze(1), top_idx, torch.full_like(top_idx, self.n_experts)
            ).reshape(-1)
            counts_all = torch.bincount(assign_exp, minlength=self.n_experts + 1)[: self.n_experts]
        max_c = int(counts_all.max().item())
        v_logits = router_logits[flat_valid]
        v_probs = probs[flat_valid]
        z_loss = (torch.logsumexp(v_logits, dim=-1) ** 2).mean()
        f_e = counts_all.to(dtype=torch.float32) / counts_all.sum().to(dtype=torch.float32).clamp(min=1.0)
        p_e = v_probs.mean(dim=0)
        bal_loss = float(self.n_experts) * (f_e * p_e).sum()
        aux_loss = self.z_loss_coeff * z_loss + self.balance_loss_coeff * bal_loss
    sorted_exp, perm = torch.sort(assign_exp)
    valid_pos = sorted_exp < self.n_experts
    starts = counts_all.cumsum(0) - counts_all
    slots = torch.arange(assign_exp.numel(), device=x.device) - starts[sorted_exp.clamp(max=self.n_experts - 1)]
    e_v, s_v, p_v = sorted_exp[valid_pos], slots[valid_pos], perm[valid_pos]
    bucket_tok = torch.zeros((self.n_experts, max_c), dtype=torch.long, device=x.device)
    bucket_gate = torch.zeros((self.n_experts, max_c), dtype=torch.float32, device=x.device)
    bucket_tok[e_v, s_v] = torch.div(p_v, self.top_k, rounding_mode="floor")
    bucket_gate[e_v, s_v] = gates.reshape(-1)[p_v]
    x_b = flat_h.index_select(0, bucket_tok.reshape(-1)).view(self.n_experts, max_c, d)
    gu = torch.bmm(x_b, self.expert_w12.to(dtype=x_b.dtype))
    g_act, u_act = gu.chunk(2, dim=-1)
    y_b = torch.bmm(F.silu(g_act) * u_act, self.expert_w3.to(dtype=x_b.dtype))
    y_w = (y_b.float() * bucket_gate.unsqueeze(-1)).to(dtype=flat_h.dtype)
    out_flat = torch.zeros_like(flat_h)
    out_flat.index_add_(0, bucket_tok.reshape(-1), y_w.reshape(-1, d))
    return out_flat.view(bsz, seq_len, d), aux_loss


def _loss_and_grads(model: PanModalArenaModel, batch: dict, precision: str) -> tuple[float, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    torch.manual_seed(7)
    loss, _ = compute_arena_training_loss(model, phase="mlm_15", precision=precision, **batch)
    loss.backward()
    grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss.detach()), grads


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unpadded_moe_dispatch_matches_padded_bmm_forward_and_gradients(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
        pytest.skip("CUDA bf16 path needs a GPU")
    dev = torch.device(device)
    precision = "bf16" if device == "cuda" else "fp32"
    spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", d_model=128, n_heads=4, n_layers=4, d_ff=256)
    torch.manual_seed(3)
    model = PanModalArenaModel(spec).to(dev).train()

    # Two packed rows (document-isolated attention) with a padded tail; routing is uneven, so the old path pads
    bsz, seq_len = 2, 128
    doc_ids = torch.full((bsz, seq_len), -1, dtype=torch.long)
    doc_ids[0, :50], doc_ids[0, 50:128] = 0, 1
    doc_ids[1, :70], doc_ids[1, 70:100] = 2, 3
    batch = {
        "targets_aa": torch.randint(0, 20, (bsz, seq_len)).to(dev),
        "valid_mask": (doc_ids >= 0).to(dev),
        "doc_ids": doc_ids.to(dev),
        "coords_xyz": (torch.randn(bsz, seq_len, 3) * 6.0).to(dev),
        "homolog_ids": torch.randint(0, 20, (4, 4, seq_len)).to(dev),  # per packed document
        "homolog_valid": torch.ones((4, 4), dtype=torch.bool).to(dev),
    }

    loss_new, grads_new = _loss_and_grads(model, batch, precision)
    with monkeypatch.context() as mp:
        mp.setattr(BatchedSparseTop2MoEFFN, "forward", _reference_moe_forward)
        loss_ref, grads_ref = _loss_and_grads(model, batch, precision)

    assert math.isfinite(loss_new)
    assert set(grads_new) == set(grads_ref)
    assert any("expert_w12" in n for n in grads_ref)
    # Same loss; fp32 gradients differ by summation order (~1e-6), bf16 ones by GEMM accumulation order (<1%)
    tol = 1e-5 if precision == "fp32" else 2e-2
    assert loss_new == pytest.approx(loss_ref, rel=tol)
    for name, g_ref in grads_ref.items():
        scale = float(g_ref.norm()) + 1e-12
        assert float((grads_new[name] - g_ref).norm()) <= tol * scale, name
