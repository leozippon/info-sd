"""Multi-process Gloo test: every rank of the DDP next-gen trainer runs the parallel milestone evaluation."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import socket

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.infosd.pure_sequence_flagship import (
    NextGenRunSpec,
    build_nextgen_architecture_spec,
)


def _free_port() -> int:
    rng = np.random.default_rng()
    for _ in range(50):
        cand = int(rng.integers(20000, 48000))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", cand))
                return cand
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_nextgen_trainer_worker(
    rank: int,
    world_size: int,
    port: int,
    pool_dir: str,
    out_dir: str,
) -> None:
    from src.infosd.pure_sequence_flagship import AuxGeomConfig, execute_nextgen_run

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        arch = build_nextgen_architecture_spec(
            "pure_seq_nextgen",
            "0.5m",
            engram_multiplier=0.25,
            engram_dropout=0.0,
            engram_context_mask_prob=0.0,
        )
        spec = NextGenRunSpec(
            run_id="test_ddp_s3_4_parallel_eval_e1",
            stage="stage1",
            pool_type="synthetic_gt",
            architecture=arch,
            objective="mlm_15",
            aux_geom=AuxGeomConfig(enabled=False),
            max_epochs=1,
            eval_epochs=(1,),
            d_tokens=16 * 32,
            m_families=8,
            optimizer="muon",
            batch_size=4,
            max_seq_len=32,
            save_final_checkpoint=False,
            eval_downstream_at_milestones=True,
            eval_layerwise_probes_at_final=True,
        )
        execute_nextgen_run(spec, Path(out_dir), synthetic_pool_dir=Path(pool_dir), device="cpu")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_ddp_nextgen_trainer_all_ranks_parallel_milestone_eval(tmp_path: Path) -> None:
    from src.infosd.architectures.evaluation import build_mini_synthetic_fixture
    from src.infosd.pure_sequence_flagship import is_nextgen_run_completed

    pool_dir = tmp_path / "mini_synth"
    build_mini_synthetic_fixture(
        pool_dir,
        n_families=8,
        seqs_per_family=2,
        seq_len=32,
    )
    out_dir = tmp_path / "ddp_out"
    port = _free_port()
    ws = 2
    mp.spawn(
        _gloo_nextgen_trainer_worker,
        args=(ws, port, str(pool_dir), str(out_dir)),
        nprocs=ws,
        join=True,
    )
    run_id = "test_ddp_s3_4_parallel_eval_e1"
    assert is_nextgen_run_completed(out_dir / "runs", run_id)
    rec = json.loads((out_dir / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))
    assert rec["status"] == "complete"
    fe = rec["final_eval"]
    assert math.isfinite(float(fe["H_f_cal"]))
    assert "layerwise_probes" in fe and "masked_multihop" in fe["layerwise_probes"]


