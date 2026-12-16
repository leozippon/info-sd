"""Unit and multi-process Gloo equivalence tests for ``src.infosd.distributed_eval``."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.infosd.distributed_eval import (
    all_reduce_sum_f64,
    broadcast_object_from_rank0,
    build_canonical_batches,
    compute_distributed_temperature_calibrated_bits,
    gather_indexed_objects,
    lpt_partition_indices,
    run_multi_gpu_job_queue,
    stripe_canonical_batches,
)
from src.infosd.supply_demand.evaluation import compute_temperature_calibrated_bits, evaluate_three_tier_bits
from src.infosd.supply_demand.objectives import PackedSequenceStore


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_canonical_batch_striping_invariants() -> None:
    rng = np.random.default_rng(42)
    lengths = rng.integers(32, 512, size=137)
    order = np.argsort(lengths, kind="mergesort")
    full = build_canonical_batches(137, batch_size=16, order_idx=order)
    assert len(full) == 9

    for ws in (1, 2, 3, 8, 16):
        reconstructed = []
        for rk in range(ws):
            shard = stripe_canonical_batches(full, rank=rk, world_size=ws)
            for cb in shard:
                assert cb.start == full[cb.batch_idx].start
                np.testing.assert_array_equal(cb.indices, full[cb.batch_idx].indices)
                reconstructed.append(cb.batch_idx)
        assert sorted(reconstructed) == list(range(len(full)))
        assert len(set(reconstructed)) == len(full)


def test_lpt_partition_completeness_and_balance() -> None:
    # Skewed costs mimicking ProteinGym 217 assays (a few giant assays + many medium/small)
    costs = [1000.0, 950.0, 820.0, 400.0, 390.0, 310.0, 200.0, 180.0, 120.0, 90.0, 50.0, 40.0]
    ws = 4
    seen: list[int] = []
    loads: list[float] = []
    for rk in range(ws):
        part = lpt_partition_indices(costs, rank=rk, world_size=ws)
        assert part == sorted(part)
        seen.extend(part)
        loads.append(sum(costs[i] for i in part))
    assert sorted(seen) == list(range(len(costs)))
    assert max(loads) - min(loads) <= 250.0


def _gloo_worker(
    rank: int,
    world_size: int,
    port: int,
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    out_file: str,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        # Deliberately leave the last rank with an empty shard to test asymmetric edge cases
        n = int(targets.numel())
        if rank == world_size - 1:
            sub_lg = logits[:0]
            sub_tg = targets[:0]
            sub_wt = weights[:0]
        else:
            active_ws = world_size - 1
            s = (n * rank) // active_ws
            e = (n * (rank + 1)) // active_ws
            sub_lg = logits[s:e]
            sub_tg = targets[s:e]
            sub_wt = weights[s:e]

        cal_unw = compute_distributed_temperature_calibrated_bits(sub_lg, sub_tg, chunk_size=128)
        cal_w = compute_distributed_temperature_calibrated_bits(
            sub_lg, sub_tg, weights=sub_wt, chunk_size=128
        )
        gathered = gather_indexed_objects([(rank * 10 + 1, f"r{rank}"), (rank * 10, rank)])
        bcast = broadcast_object_from_rank0({"leader": 77} if rank == 0 else None)
        red = all_reduce_sum_f64([float(rank + 1), 0.5])

        if rank == 0:
            Path(out_file).write_text(
                json.dumps(
                    {
                        "cal_unw": cal_unw,
                        "cal_w": cal_w,
                        "gathered": gathered,
                        "bcast": bcast,
                        "red": red.tolist(),
                    }
                ),
                encoding="utf-8",
            )
    finally:
        dist.destroy_process_group()


def test_distributed_temperature_calibration_and_collectives_exact_equivalence(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(20261207)
    # Overconfident informative logits so optimal_temperature is an interior minimum (~2.5) and Delta_cal > 0
    targets = torch.randint(0, 20, (713,), generator=gen, dtype=torch.long)
    logits = 2.8 * torch.randn((713, 20), generator=gen, dtype=torch.float32)
    logits[torch.arange(713), targets] += 5.5
    weights = 0.25 + torch.rand((713,), generator=gen, dtype=torch.float32)

    ref_unw_legacy = compute_temperature_calibrated_bits(logits, targets, chunk_size=128)
    ref_unw = compute_distributed_temperature_calibrated_bits(
        logits, targets, chunk_size=128, is_distributed=False
    )
    ref_w = compute_distributed_temperature_calibrated_bits(
        logits, targets, weights=weights, chunk_size=128, is_distributed=False
    )

    port = _free_port()
    out_json = tmp_path / "gloo_res.json"
    ws = 4
    mp.spawn(
        _gloo_worker,
        args=(ws, port, logits, targets, weights, str(out_json)),
        nprocs=ws,
        join=True,
    )
    res = json.loads(out_json.read_text(encoding="utf-8"))
    for k in ("raw_bits_per_tok", "calibrated_bits_per_tok", "optimal_temperature", "Delta_cal"):
        assert abs(res["cal_unw"][k] - ref_unw[k]) < 1e-13
        assert abs(res["cal_w"][k] - ref_w[k]) < 1e-13
        tol_legacy = 1e-3 if k == "optimal_temperature" else 1e-6
        assert abs(res["cal_unw"][k] - ref_unw_legacy[k]) < tol_legacy
    assert res["cal_unw"]["Delta_cal"] > 0.1
    assert res["bcast"] == {"leader": 77}
    assert res["red"] == [10.0, 2.0]
    assert [kv[0] for kv in res["gathered"]] == sorted(kv[0] for kv in res["gathered"])


def test_three_tier_native_decomposition_uses_both_calibrated_splits() -> None:
    class ConstantLogits(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([8.0] + [0.0] * 19))

        def forward(self, tokens, attention_mask, *, right_padded):
            return self.logits.expand(*tokens.shape, -1)

    def packed(tokens: list[int]) -> PackedSequenceStore:
        return PackedSequenceStore(
            np.asarray(tokens, dtype=np.uint8),
            np.array([0, len(tokens)], dtype=np.int64),
            np.array([len(tokens)], dtype=np.int32),
        )

    model = ConstantLogits()
    stores = {
        "train_sub_store": packed([1] * 10),
        "unseen_homolog_store": packed([0] * 6 + [1] * 4),
        "unseen_fold_store": packed([0] * 2 + [1] * 8),
    }
    result = evaluate_three_tier_bits(model, **stores, objective="ar", precision="fp32")
    native = result["native"]
    for split, tier in (("unseen_homolog", "H"), ("unseen_fold", "F")):
        cal = result["splits_native"][split]["temperature_calibration"]
        assert native[f"L_{tier}_cal"] == cal["calibrated_bits_per_tok"] < native[f"L_{tier}"]
        assert native[f"tau_star_{tier}"] == cal["optimal_temperature"]
        assert native[f"delta_cal_{tier}"] == cal["Delta_cal"] > 0.0
    assert native["delta_h_global"] == pytest.approx(native["H_0"] - native["L_F_cal"])
    assert native["delta_h_cluster"] == pytest.approx(native["L_F_cal"] - native["L_H_cal"])
    assert native["delta_h_reuse"] == pytest.approx(native["H_0"] - native["L_H_cal"])
    assert native["L_H_cal"] < native["L_T"]
    assert native["delta_h_instance"] == 0.0

    uncalibrated = evaluate_three_tier_bits(
        model, **stores, objective="ar", precision="fp32", eval_temperature_calibration=False,
    )["native"]
    assert uncalibrated["delta_h_reuse"] is None
    assert "L_H_cal" not in uncalibrated and "L_F_cal" not in uncalibrated


def test_multi_gpu_job_queue_work_stealing_and_fail_fast(tmp_path: Path) -> None:
    out_dir = tmp_path / "jobs"
    out_dir.mkdir()
    jobs = ["a", "b", "c", "d", "e"]

    def _build_ok(idx: int, item: str, gpu_tok: str) -> list[str]:
        p = out_dir / f"{idx}_{item}.txt"
        code = (
            "import os, pathlib; "
            f"pathlib.Path({str(p)!r}).write_text(os.environ.get('CUDA_VISIBLE_DEVICES', '') + ':' + {item!r})"
        )
        return [sys.executable, "-c", code]

    receipts = run_multi_gpu_job_queue(jobs, _build_ok, gpus=["0", "1"], poll_sec=0.03)
    assert len(receipts) == 5
    for idx, item in enumerate(jobs):
        txt = (out_dir / f"{idx}_{item}.txt").read_text(encoding="utf-8")
        assert txt.endswith(f":{item}")
        assert txt.split(":")[0] in ("0", "1")

    def _build_fail(idx: int, item: str, gpu_tok: str) -> list[str]:
        return [sys.executable, "-c", f"import sys; sys.exit({1 if idx == 2 else 0})"]

    with pytest.raises(RuntimeError, match="failed with exit code 1"):
        run_multi_gpu_job_queue(["x", "y", "z", "w"], _build_fail, gpus=["0", "1"], poll_sec=0.03)
