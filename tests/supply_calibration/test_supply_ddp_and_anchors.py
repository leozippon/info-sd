"""Tests for P2 Item 5: random-supply DDP (WORLD_SIZE > 1) and pure-random saturation anchors manifest."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys

import torch
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.supply_calibration.build_random_supply_anchors import (
    build_random_supply_anchor_runs,
    main as build_anchors_main,
)
from src.infosd.memory_capacity.spec import RunSpec
from src.infosd.memory_capacity.training import execute_run


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_random_supply_worker(rank: int, world_size: int, port: int, out_dir_str: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    try:
        spec = RunSpec(
            run_id="test_ddp_random_supply_ar",
            track="stage1_wsd",
            paradigm="ar",
            scale_id="0.5m",
            multiplier=0.25,
            n_sequences=16,
            max_epochs=2,
            eval_epochs=(1, 2),
            weight_decay=0.0,
            precision="fp32_strict",
            seed=20261128,
            data_seed=20261127,
            save_checkpoint=True,
            ddp_preferred=True,
            lr_schedule="wsd",
        )
        res = execute_run(
            spec,
            out_dir=Path(out_dir_str),
            device="cpu",
            use_compile=False,
            seq_len=16,
            batch_size_override=8,
            handle_signals=False,
        )
        assert res["status"] == "complete"
        assert res["world_size"] == world_size
        assert res["epoch_done"] == 2
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def test_random_supply_ddp_world_size_2_cpu_gloo(tmp_path: Path) -> None:
    """WORLD_SIZE=2 DDP shards batches cleanly across ranks with rank-0 receipt & checkpoint."""
    port = _find_free_port()
    out_dir = tmp_path / "ddp_s1"
    mp.spawn(_ddp_random_supply_worker, args=(2, port, str(out_dir)), nprocs=2, join=True)

    run_json = out_dir / "runs" / "test_ddp_random_supply_ar.json"
    assert run_json.is_file()
    assert run_json.with_name(run_json.name + ".sha256").is_file()
    doc = json.loads(run_json.read_text(encoding="utf-8"))
    assert doc["status"] == "complete"
    assert doc["world_size"] == 2
    assert doc["epoch_done"] == 2
    assert len(doc["exposures"]) == 2
    assert (out_dir / "checkpoints" / "test_ddp_random_supply_ar_e2.pt").is_file()


def test_random_supply_anchors_manifest_builder(tmp_path: Path) -> None:
    """Verify all 13 P2 Item 5 random-supply anchor runs are generated with exact scales/horizons/modes."""
    runs = build_random_supply_anchor_runs()
    assert len(runs) == 13

    by_id = {r.run_id: r for r in runs}
    assert "p2_s1_anchor_ar_35m_r2p00_e1200" in by_id
    assert by_id["p2_s1_anchor_ar_35m_r2p00_e1200"].ddp_preferred is True
    assert by_id["p2_s1_anchor_ar_35m_r2p00_e1200"].max_epochs == 1200

    assert "p2_s1_anchor_ar_150m_r1p00_e800" in by_id
    assert by_id["p2_s1_anchor_ar_150m_r1p00_e800"].ddp_preferred is True
    assert by_id["p2_s1_anchor_ar_150m_r1p00_e800"].max_epochs == 800

    assert "p2_s1_anchor_mlm_15_8m_r1p00_e8000" in by_id
    assert "p2_s1_anchor_oa_uniform_8m_r1p00_e16000" in by_id

    tri_runs = [r for r in runs if r.vocab_mode == "tripeptide8000"]
    assert len(tri_runs) == 3
    assert sorted(r.multiplier for r in tri_runs) == [1.0, 2.0, 4.0]
    assert all(r.scale_id == "8m" and r.paradigm == "ar" for r in tri_runs)

    muon_runs = [r for r in runs if r.optimizer == "muon"]
    assert len(muon_runs) == 6
    assert {r.paradigm for r in muon_runs} == {"ar", "mlm_15", "oa_uniform"}

    out_manifest = tmp_path / "random_supply_anchors.json"
    rc = build_anchors_main(["--out", str(out_manifest)])
    assert rc == 0
    assert out_manifest.is_file()
    assert out_manifest.with_name(out_manifest.name + ".sha256").is_file()
    doc = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert doc["n_runs"] == 13
