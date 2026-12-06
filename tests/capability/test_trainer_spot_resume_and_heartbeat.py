"""Unit tests for trainer lease-heartbeat decoupling and Spot-preemption milestone resume."""
from __future__ import annotations

import math
import os
from pathlib import Path
import signal
import sys
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.architectures import (
    ArchitectureRunSpec,
    SharedLeaseManager,
    build_architecture_spec,
    execute_architecture_run,
    is_arch_run_completed,
)
from src.capability.multimodal_design import (
    S1MultimodalRunSpec,
    build_mini_synthetic_gt_bundle_in_memory,
    execute_s1_multimodal_run,
)


def test_multimodal_periodic_checkpoint_fires_at_300s_despite_60s_heartbeats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 60s lease heartbeats do NOT reset `last_ckpt_t`, so `300s` periodic checkpoints fire."""
    out_dir = tmp_path / "mm_heartbeat_vs_ckpt"
    lease_mgr = SharedLeaseManager(out_dir / "leases", stale_after_sec=900.0)
    bundle = build_mini_synthetic_gt_bundle_in_memory(
        n_train=8,
        n_eval=8,
        seq_len=32,
        m_families=4,
    )
    spec = S1MultimodalRunSpec(
        run_id="s1_mm_hb_ckpt_decoupled",
        suite="s1_1_paradigms",
        pool_kind="synthetic_gt_100m",
        objective="ar",
        scale_id="0.5m",
        max_epochs=6,
        eval_epochs=(6,),
        batch_size=8,
        grad_accum_steps=1,
        checkpoint_interval_sec=300,
        precision="fp32_strict",
        eval_cross_mask_ood=False,
        eval_downstream=False,
        eval_layerwise_probes=False,
        save_final_checkpoint=False,
    )
    lease = lease_mgr.try_claim(spec.run_id)
    assert lease is not None

    # Advance simulated perf_counter by +65s at every heartbeat probe inside the step loop:
    # Epochs 1..5 reach 65s, 130s, 195s, 260s, 325s -> 5 heartbeats fire (>=60s each),
    # and at epoch 5 (325s >= 300s), the periodic `_latest.pt` checkpoint MUST fire!
    sim_time = [1000.0]
    hb_timestamps: list[float] = []
    orig_heartbeat = lease_mgr.heartbeat

    def _tracked_heartbeat(active_lease: Any) -> bool:
        hb_timestamps.append(sim_time[0])
        return orig_heartbeat(active_lease)

    monkeypatch.setattr(lease_mgr, "heartbeat", _tracked_heartbeat)

    orig_step = torch.optim.AdamW.step

    def _stepping_clock(self_opt: Any, *args: Any, **kwargs: Any) -> Any:
        out = orig_step(self_opt, *args, **kwargs)
        sim_time[0] += 65.0
        return out

    monkeypatch.setattr(torch.optim.AdamW, "step", _stepping_clock)
    monkeypatch.setattr(
        "src.capability.multimodal_design.training.time.perf_counter",
        lambda: sim_time[0],
    )

    saved_ckpt_epochs: list[int] = []
    from src.capability.multimodal_design import training as mm_training

    orig_save = mm_training.atomic_torch_save

    def _spy_save(path: Path, payload: dict[str, Any]) -> None:
        if path.name.endswith("_latest.pt"):
            saved_ckpt_epochs.append(int(payload["epoch_done"]))
        orig_save(path, payload)

    monkeypatch.setattr(mm_training, "atomic_torch_save", _spy_save)

    receipt = execute_s1_multimodal_run(
        spec,
        bundle,
        out_dir,
        device="cpu",
        eval_draws=2,
        lease_manager=lease_mgr,
        active_lease=lease,
        install_signal_handlers=False,
    )
    assert receipt["status"] == "complete"
    # All 6 epochs stepped (+65s each) -> 6 lease heartbeats fired at 65s intervals
    assert len(hb_timestamps) == 6
    # Periodic checkpoint at 300s cadence MUST have fired at epoch 5 (t = +325s >= 300s)
    assert 5 in saved_ckpt_epochs
    latest_ckpt = out_dir / "checkpoints" / f"{spec.run_id}_latest.pt"
    assert latest_ckpt.is_file()


def test_architecture_preempt_at_epoch_end_before_milestone_eval_resumes_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preempting right after `step_in_ep + 1 == steps_per_epoch` BEFORE milestone eval must NOT skip eval on resume."""
    spec_kwargs: dict[str, Any] = {
        "pool_type": "pure_random",
        "architecture": build_architecture_spec("dense", scale_id="0.5m"),
        "objective": "ar",
        "max_epochs": 3,
        "eval_epochs": (2, 3),
        "save_milestone_epochs": (2,),
        "n_sequences_override": 16,
        "max_seq_len": 32,
        "batch_size": 8,
        "grad_accum_steps": 1,
        "optimizer": "adamw",
        "precision": "fp32_strict",
        "seed": 20261206,
        "data_seed": 20261206,
        "save_final_checkpoint": True,
    }

    # 1. Uninterrupted reference run (3 epochs, 2 steps/epoch = 6 steps total; eval at epochs 2 and 3)
    ctrl_dir = tmp_path / "arch_control"
    ctrl_spec = ArchitectureRunSpec(run_id="arch_spot_ctrl", **spec_kwargs)
    ctrl_receipt = execute_architecture_run(
        ctrl_spec,
        ctrl_dir,
        device="cpu",
        install_signal_handlers=False,
    )
    assert ctrl_receipt["status"] == "complete"
    assert [m["epoch"] for m in ctrl_receipt["milestones"]] == [2, 3]
    ctrl_ep2_loss = float(ctrl_receipt["milestones"][0]["train_loss_bits_per_tok"])
    assert math.isfinite(ctrl_ep2_loss) and ctrl_ep2_loss > 0.0

    # 2. Preempted run: send SIGTERM during the LAST step of milestone epoch 2 (global_step == 4),
    #    after optimizer.step() completes (`step_in_ep + 1 == steps_per_epoch == 2`) BEFORE epoch 2 eval!
    preempt_dir = tmp_path / "arch_preempted"
    preempt_spec = ArchitectureRunSpec(run_id="arch_spot_resume", **spec_kwargs)

    step_counter = [0]
    orig_adamw_step = torch.optim.AdamW.step

    def _preempt_on_step_4(self_opt: Any, *args: Any, **kwargs: Any) -> Any:
        res = orig_adamw_step(self_opt, *args, **kwargs)
        step_counter[0] += 1
        if step_counter[0] == 4:
            os.kill(os.getpid(), signal.SIGTERM)
        return res

    monkeypatch.setattr(torch.optim.AdamW, "step", _preempt_on_step_4)

    preempt_res = execute_architecture_run(
        preempt_spec,
        preempt_dir,
        device="cpu",
        resume=True,
        install_signal_handlers=True,
    )
    # Restore original AdamW.step before resuming
    monkeypatch.setattr(torch.optim.AdamW, "step", orig_adamw_step)

    assert preempt_res["status"] == "preempted"
    assert preempt_res["epoch_done"] == 1
    assert preempt_res["step_in_epoch"] == 2
    assert preempt_res["global_step"] == 4
    assert not is_arch_run_completed(preempt_dir / "runs", preempt_spec.run_id)

    latest_ckpt_path = preempt_dir / "checkpoints" / f"{preempt_spec.run_id}_latest.pt"
    assert latest_ckpt_path.is_file()
    ckpt_saved = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt_saved["epoch"] == 2
    assert ckpt_saved["step_in_epoch"] == 2
    assert ckpt_saved["epoch_eval_done"] is False
    assert ckpt_saved["milestones"] == []
    assert ckpt_saved["epoch_loss_steps"] == 2
    assert math.isfinite(float(ckpt_saved["epoch_loss_sum"])) and float(ckpt_saved["epoch_loss_sum"]) > 0.0

    # 3. Resume: must execute 0 extra training steps for epoch 2, run epoch 2's milestone evaluation
    #    with finite exact `train_loss_bits_per_tok`, persist `_e0002.pt`, and complete epoch 3!
    resumed_receipt = execute_architecture_run(
        preempt_spec,
        preempt_dir,
        device="cpu",
        resume=True,
        install_signal_handlers=False,
    )
    assert resumed_receipt["status"] == "complete"
    assert resumed_receipt["global_step"] == 6
    assert is_arch_run_completed(preempt_dir / "runs", preempt_spec.run_id)

    ms_epochs = [int(m["epoch"]) for m in resumed_receipt["milestones"]]
    assert ms_epochs == [2, 3]

    ep2_ms = resumed_receipt["milestones"][0]
    ep3_ms = resumed_receipt["milestones"][1]
    assert ep2_ms["global_step"] == 4
    assert ep3_ms["global_step"] == 6
    assert math.isfinite(float(ep2_ms["train_loss_bits_per_tok"]))
    assert math.isfinite(float(ep3_ms["train_loss_bits_per_tok"]))
    assert float(ep2_ms["train_loss_bits_per_tok"]) == pytest.approx(ctrl_ep2_loss, rel=1e-6)
    assert float(ep2_ms["c_eff_core"]) == pytest.approx(
        float(ctrl_receipt["milestones"][0]["c_eff_core"]),
        rel=1e-6,
    )

    e2_ckpt_path = preempt_dir / "checkpoints" / f"{preempt_spec.run_id}_e0002.pt"
    assert e2_ckpt_path.is_file()
    e2_ckpt = torch.load(e2_ckpt_path, map_location="cpu", weights_only=False)
    assert [int(m["epoch"]) for m in e2_ckpt["milestones"]] == [2]
    assert e2_ckpt["epoch_eval_done"] is True


def test_architecture_periodic_ckpt_at_epoch_end_crash_before_eval_runs_eval_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If periodic `_latest.pt` fires at `step_in_ep + 1 == steps_per_epoch` and evaluation crashes, resume runs eval."""
    spec = ArchitectureRunSpec(
        run_id="arch_periodic_end_crash",
        pool_type="pure_random",
        architecture=build_architecture_spec("dense", scale_id="0.5m"),
        objective="ar",
        max_epochs=2,
        eval_epochs=(1, 2),
        n_sequences_override=8,
        max_seq_len=32,
        batch_size=8,
        grad_accum_steps=1,
        checkpoint_interval_sec=0,
        optimizer="adamw",
        precision="fp32_strict",
        seed=99,
        data_seed=99,
        save_final_checkpoint=False,
    )
    out_dir = tmp_path / "arch_periodic_crash"

    from src.capability.architectures import training as arch_training

    orig_eval = arch_training.evaluate_pure_random_capacity
    crashed_once = [False]

    def _crash_first_eval(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if not crashed_once[0]:
            crashed_once[0] = True
            raise RuntimeError("Simulated worker crash right as epoch-1 milestone eval begins")
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(arch_training, "evaluate_pure_random_capacity", _crash_first_eval)

    with pytest.raises(RuntimeError, match="Simulated worker crash"):
        execute_architecture_run(spec, out_dir, device="cpu", install_signal_handlers=False)

    latest_ckpt = out_dir / "checkpoints" / f"{spec.run_id}_latest.pt"
    assert latest_ckpt.is_file()
    ckpt_doc = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    assert ckpt_doc["epoch"] == 1
    assert ckpt_doc["step_in_epoch"] == 1
    assert ckpt_doc["epoch_eval_done"] is False

    resumed = execute_architecture_run(spec, out_dir, device="cpu", resume=True, install_signal_handlers=False)
    assert resumed["status"] == "complete"
    assert resumed["global_step"] == 2
    assert [int(m["epoch"]) for m in resumed["milestones"]] == [1, 2]
    assert all(math.isfinite(float(m["train_loss_bits_per_tok"])) for m in resumed["milestones"])

