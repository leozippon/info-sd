"""Unit tests for strict proportional backbone, exact param counts, SE(3) invariance, and AR causality."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.closed_loop.backbone import (
    H_0,
    INPUT_VOCAB_SIZE,
    PROPORTIONAL_LAYERS_ALL,
    VOCAB_AA,
    ProportionalConfig,
    ProportionalTransformer,
    compute_width_scaled_lr,
    count_proportional_parameters,
    resolve_calibrated_lrs,
)
from src.infosd.closed_loop.data import ClosedLoopCorpus, evaluate_corpus_nll

EXPECTED_NOMINAL_PARAMS = {
    1: 14_816,
    2: 109_632,
    3: 364_320,
    4: 858_752,
    5: 1_672_800,
    6: 2_886_336,
    8: 6_831_360,
    10: 13_332_800,
    13: 29_276_000,
    16: 54_565_376,
    18: 77_682_240,
    20: 106_550_400,
}


@pytest.mark.parametrize("n_layers", PROPORTIONAL_LAYERS_ALL)
def test_proportional_parameter_counts_exact(n_layers: int) -> None:
    """Verify exact d=32L, H=L, d_ff=96L parameter counts across 15k..106.5M and <5% SE(3) overhead."""
    cfg = ProportionalConfig(n_layers=n_layers, objective="mlm_15", use_se3=False)
    assert cfg.d_model == 32 * n_layers
    assert cfg.n_heads == n_layers
    assert cfg.head_dim == 32
    assert cfg.d_ff == 96 * n_layers
    assert cfg.exact_total_params == EXPECTED_NOMINAL_PARAMS[n_layers]

    if n_layers <= 10:
        model = ProportionalTransformer(cfg)
        counts = count_proportional_parameters(model)
        assert counts["n_params_total"] == EXPECTED_NOMINAL_PARAMS[n_layers]

    cfg_se3 = ProportionalConfig(n_layers=n_layers, objective="mlm_15", use_se3=True)
    if n_layers <= 10:
        m_se3 = ProportionalTransformer(cfg_se3)
        c_se3 = count_proportional_parameters(m_se3)
        assert c_se3["se3_overhead_fraction"] < 0.05


def test_se3_invariance_zero_gate_and_inactive_dropout() -> None:
    """Verify exact zero 3D contribution when active_3d=False and exact SE(3) rotation/translation invariance."""
    torch.manual_seed(42)
    cfg = ProportionalConfig(n_layers=2, objective="mlm_15", use_se3=True, se3_noise_std_angstrom=0.0)
    model = ProportionalTransformer(cfg).eval()
    # Set non-zero gate to actively test geometric branch invariance
    assert model.se3_encoder is not None
    with torch.no_grad():
        model.se3_encoder.se3_gate.fill_(0.5)

    bsz, seq_len = 2, 24
    inp = torch.randint(0, VOCAB_AA, (bsz, seq_len))
    attn = torch.ones((bsz, seq_len), dtype=torch.bool)
    attn[1, 18:] = False
    ca = torch.randn(bsz, seq_len, 3) * 5.0
    cm = attn.clone()

    with torch.no_grad():
        out_no3d = model(inp, attn, ca_coords=None, coord_mask=None)
        out_inactive = model(
            inp, attn, ca_coords=ca, coord_mask=cm, active_3d=torch.zeros(bsz, dtype=torch.bool)
        )
        assert torch.allclose(out_no3d, out_inactive, atol=1e-6)

        out_real = model(
            inp, attn, ca_coords=ca, coord_mask=cm, active_3d=torch.ones(bsz, dtype=torch.bool)
        )
        assert not torch.allclose(out_no3d, out_real, atol=1e-4)

        # Apply random proper rotation Q in SO(3) + translation t
        q_mat, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(q_mat) < 0:
            q_mat[:, 0] *= -1.0
        t_vec = torch.tensor([12.3, -4.5, 7.8])
        ca_rot = ca @ q_mat.T + t_vec
        out_rot = model(
            inp, attn, ca_coords=ca_rot, coord_mask=cm, active_3d=torch.ones(bsz, dtype=torch.bool)
        )
        assert torch.allclose(out_real, out_rot, atol=1e-4)


def test_ar_causal_mask_zero_future_leakage() -> None:
    """Modifying tokens at positions > i must not alter AR logits at positions <= i."""
    torch.manual_seed(7)
    cfg = ProportionalConfig(n_layers=2, objective="ar", use_se3=False)
    model = ProportionalTransformer(cfg).eval()
    assert INPUT_VOCAB_SIZE == 22

    inp1 = torch.randint(0, VOCAB_AA, (2, 16))
    inp2 = inp1.clone()
    inp2[:, 10:] = (inp2[:, 10:] + 1) % VOCAB_AA
    attn = torch.ones((2, 16), dtype=torch.bool)

    with torch.no_grad():
        l1 = model(inp1, attn)
        l2 = model(inp2, attn)
    assert torch.allclose(l1[:, :10, :], l2[:, :10, :], atol=1e-6)


def test_se3_all_inactive_keeps_autograd_graph() -> None:
    """When active_3d is all False, every SE3 parameter still receives zero gradient for DDP safety."""
    cfg = ProportionalConfig(n_layers=2, objective="mlm_15", use_se3=True)
    model = ProportionalTransformer(cfg).train()
    inp = torch.randint(0, VOCAB_AA, (2, 16))
    attn = torch.ones((2, 16), dtype=torch.bool)
    ca = torch.randn(2, 16, 3)
    cm = attn.clone()
    out = model(inp, attn, ca_coords=ca, coord_mask=cm, active_3d=torch.zeros(2, dtype=torch.bool))
    out.sum().backward()
    assert model.se3_encoder is not None
    for name, p in model.se3_encoder.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert float(p.grad.abs().max().item()) == 0.0


@pytest.mark.parametrize("objective", ["ar", "mlm_15", "oa_uniform"])
@pytest.mark.parametrize("n_layers", [2, 8])
def test_e0_prior_calibration_across_objectives(objective: str, n_layers: int) -> None:
    """At E=0, raw NLL must match H_0 = log2(20) +- 0.02 bits/res with delta_cal < 0.015."""
    torch.manual_seed(123)
    cfg = ProportionalConfig(n_layers=n_layers, objective=objective, use_se3=False)
    model = ProportionalTransformer(cfg).eval()
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(99))
    seqs = [rng.integers(0, VOCAB_AA, size=64, dtype=np.uint8) for _ in range(32)]
    corpus = ClosedLoopCorpus.from_sequences(seqs)
    ev = evaluate_corpus_nll(
        model,
        corpus,
        objective=objective,
        eval_mode="native" if objective == "ar" else "7pass",
        batch_size=16,
        precision="fp32",
        eval_temperature_calibration=True,
    )
    assert abs(ev["loss_bits_per_res"] - H_0) < 0.02
    assert ev["delta_cal"] < 0.015


def test_discrete_3di_and_se3_jitter_conditioning() -> None:
    """Verify 100% default conditioning, DDP zero-grad safety for 3Di, and fresh training jitter."""
    cfg_def = ProportionalConfig(n_layers=2, objective="mlm_15", struct_mode="se3_jitter")
    assert cfg_def.se3_dropout_prob == 0.0
    assert cfg_def.se3_noise_std_angstrom == 0.15

    # Discrete 3Di zero-grad safety when active_3d=False & exact non-zero change when active
    cfg_3di = ProportionalConfig(n_layers=2, objective="mlm_15", struct_mode="discrete_3di")
    m3di = ProportionalTransformer(cfg_3di).train()
    assert m3di.struct_3di_encoder is not None
    with torch.no_grad():
        m3di.struct_3di_encoder.struct_3di_gate.fill_(0.25)

    inp = torch.randint(0, VOCAB_AA, (2, 16))
    attn = torch.ones((2, 16), dtype=torch.bool)
    s3di = torch.randint(0, VOCAB_AA, (2, 16))
    out_off = m3di(inp, attn, struct_3di=s3di, active_3d=torch.zeros(2, dtype=torch.bool))
    out_off.sum().backward()
    for name, p in m3di.struct_3di_encoder.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert float(p.grad.abs().max().item()) == 0.0

    with torch.no_grad():
        m3di.eval()
        out_none = m3di(inp, attn, struct_3di=None)
        out_off2 = m3di(inp, attn, struct_3di=s3di, active_3d=torch.zeros(2, dtype=torch.bool))
        out_on = m3di(inp, attn, struct_3di=s3di, active_3d=torch.ones(2, dtype=torch.bool))
        assert torch.allclose(out_none, out_off2, atol=1e-6)
        assert not torch.allclose(out_none, out_on, atol=1e-4)

    # Every-step fresh 0.15 A coordinate jitter during training mode
    torch.manual_seed(0)
    mjit = ProportionalTransformer(cfg_def).train()
    assert mjit.se3_encoder is not None
    with torch.no_grad():
        mjit.se3_encoder.se3_gate.fill_(0.5)
    ca = torch.randn(2, 16, 3) * 4.0
    cm = attn.clone()
    o1 = mjit(inp, attn, ca_coords=ca, coord_mask=cm)
    o2 = mjit(inp, attn, ca_coords=ca, coord_mask=cm)
    assert not torch.allclose(o1, o2, atol=1e-5)


def test_width_scaled_lr_and_table_interpolation(tmp_path: Path) -> None:
    """Verify width-scaled LR monotonicity over d=32..640 and table resolution/interpolation."""
    import json

    a_small, m_small = compute_width_scaled_lr(32, "mlm_15")
    a_mid, m_mid = compute_width_scaled_lr(128, "mlm_15")
    a_big, m_big = compute_width_scaled_lr(640, "mlm_15")
    assert a_small >= a_mid >= a_big > 0.0
    assert m_small >= m_mid >= m_big > 0.0

    tbl_path = tmp_path / "lr_table.json"
    with pytest.raises(FileNotFoundError, match="Calibrated LR table"):
        resolve_calibrated_lrs(4, "mlm_15", lr_table_path=tbl_path)
    tbl_path.write_text(
        json.dumps(
            {
                "entries": {
                    "mlm_15": {
                        "4": {"adamw_lr": 0.00225, "muon_lr": 0.03, "lr_mult": 1.5, "stable": True},
                        "12": {"adamw_lr": 0.000866, "muon_lr": 0.015, "lr_mult": 1.0, "stable": True},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    a4, m4 = resolve_calibrated_lrs(4, "mlm_15", lr_table_path=tbl_path)
    assert a4 == pytest.approx(0.00225) and m4 == pytest.approx(0.03)
    a8, _ = resolve_calibrated_lrs(8, "mlm_15", lr_table_path=tbl_path)
    a8_base, _ = compute_width_scaled_lr(32 * 8, "mlm_15", lr_mult=1.0)
    assert a8 > a8_base  # interpolated multiplier in (1.0, 1.5)
    table = json.loads(tbl_path.read_text(encoding="utf-8"))
    table["entries"]["mlm_15"]["12"]["stable"] = False
    tbl_path.write_text(json.dumps(table), encoding="utf-8")
    for depth in (8, 12, 16):
        with pytest.raises(ValueError, match="unstable"):
            resolve_calibrated_lrs(depth, "mlm_15", lr_table_path=tbl_path)
    assert resolve_calibrated_lrs(4, "mlm_15", lr_table_path=tbl_path) == (a4, m4)


def test_muon_adamw_lr_ratio_invariance_and_multi_rank_gradient_equivalence() -> None:
    """Verify Muon/AdamW LR ratio holds across WSD phases and multi-rank micro-batch grads match single-GPU."""
    import numpy as np
    from src.infosd.closed_loop.alignment import compute_alignment_lr
    from src.infosd.closed_loop.data import (
        compute_closed_loop_loss,
        expected_loss_tokens_for_lengths,
        micro_batch_loss_weight,
        prepare_closed_loop_batch,
    )
    from src.infosd.core.optimizers import build_infosd_optimizer, set_optimizer_lr

    cfg = ProportionalConfig(n_layers=2, objective="mlm_15")
    model = ProportionalTransformer(cfg)
    adamw_peak, muon_peak = compute_width_scaled_lr(cfg.d_model, "mlm_15")
    expected_ratio = muon_peak / adamw_peak
    opt = build_infosd_optimizer(
        model, optimizer_name="muon", peak_lr=adamw_peak, muon_lr=muon_peak, weight_decay=0.01, device=torch.device("cpu")
    )
    for ep in (0.02, 0.1, 10.0, 125.0, 137.5, 149.0):
        scale = compute_alignment_lr(ep, peak_lr=1.0, warmup_epochs=0.1, cooldown_start_epoch=125.0, total_epochs=150.0)
        set_optimizer_lr(opt, adamw_peak * scale, peak_lr=adamw_peak)
        muon_lrs = [g["lr"] for g in opt.param_groups if g.get("use_muon", False)]
        adam_lrs = [g["lr"] for g in opt.param_groups if not g.get("use_muon", False)]
        assert muon_lrs and adam_lrs
        for mlr in muon_lrs:
            assert mlr / adam_lrs[0] == pytest.approx(expected_ratio, rel=1e-9)

    # Multi-rank + multi-micro-batch exact gradient equivalence across AR, MLM-15%, and MDM
    rng = np.random.Generator(np.random.PCG64(77))
    var_lens = [13, 19, 24, 17, 31, 11, 22, 27, 15]
    seqs = [rng.integers(0, VOCAB_AA, size=l_i, dtype=np.uint8) for l_i in var_lens]
    corpus = ClosedLoopCorpus.from_sequences(seqs)
    all_idx = np.arange(len(seqs), dtype=np.int64)

    for obj in ("ar", "mlm_15", "oa_uniform"):
        torch.manual_seed(314)
        m_ref = ProportionalTransformer(ProportionalConfig(n_layers=2, objective=obj)).train()
        m_ddp_sim = ProportionalTransformer(ProportionalConfig(n_layers=2, objective=obj)).train()
        m_ddp_sim.load_state_dict(m_ref.state_dict())

        # Build one shared deterministic prepared batch per sequence so mask draws match 1-to-1
        toks_full, lens_full, _, _ = corpus.collate_batch(all_idx, pad_to_multiple=1)
        gen = torch.Generator().manual_seed(999)
        full_batch = prepare_closed_loop_batch(toks_full, lens_full, obj, generator=gen)

        m_ref.zero_grad()
        loss_ref = compute_closed_loop_loss(m_ref(full_batch.input_ids, full_batch.attention_mask), full_batch)
        loss_ref.backward()

        # Simulate world_size=4 ranks with uneven micro_batch_seqs=2 + DDP 1/world_size grad average
        world = 4
        mb = 2
        total_denom = expected_loss_tokens_for_lengths(corpus.lengths[all_idx], obj)
        m_ddp_sim.zero_grad()
        for rank in range(world):
            r_rows = all_idx[rank::world]
            for s in range(0, r_rows.size, mb):
                sub_rows = torch.as_tensor(r_rows[s : s + mb], dtype=torch.long)
                max_l = int(full_batch.lengths[sub_rows].max().item())
                sub_batch = type(full_batch)(
                    objective=full_batch.objective,
                    input_ids=full_batch.input_ids[sub_rows, :max_l],
                    attention_mask=full_batch.attention_mask[sub_rows, :max_l],
                    targets=full_batch.targets[sub_rows, :max_l],
                    loss_mask=full_batch.loss_mask[sub_rows, :max_l],
                    n_loss_per_seq=full_batch.n_loss_per_seq[sub_rows],
                    lengths=full_batch.lengths[sub_rows],
                )
                w = micro_batch_loss_weight(sub_batch, total_denom, world)
                sub_loss = compute_closed_loop_loss(
                    m_ddp_sim(sub_batch.input_ids, sub_batch.attention_mask), sub_batch
                )
                ((sub_loss * w) / float(world)).backward()

        for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_ddp_sim.named_parameters()):
            assert p1.grad is not None and p2.grad is not None, n1
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"{obj} grad mismatch on {n1}"
