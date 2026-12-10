"""DDP setup: each rank's GPU, the 20-minute collective timeout and its override; the live-heartbeat watchdog."""
from __future__ import annotations

import datetime
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.run_panmodal_flagship import keep_only_this_ranks_gpu  # noqa: E402
import src.infosd.distributed_eval as dist_eval  # noqa: E402
import src.infosd.memory_capacity.training as mc_training  # noqa: E402
from src.infosd.supply_demand.heartbeat_watchdog import (  # noqa: E402
    main as heartbeat_watchdog_cli,
)
import src.infosd.supply_demand.training as sd_training  # noqa: E402
from src.infosd.supply_demand.training import (  # noqa: E402
    DEFAULT_DDP_TIMEOUT_MINUTES,
    check_live_heartbeat_staleness,
)



def test_rank_with_one_visible_gpu_uses_it_and_ranks_sharing_a_node_take_their_own() -> None:
    def _device_of_local_rank_3(visible_gpus: int) -> tuple[torch.device, list[int]]:
        chosen: list[int] = []
        with (
            patch.dict(os.environ, {"WORLD_SIZE": "8", "RANK": "3", "LOCAL_RANK": "3"}, clear=False),
            patch.object(sd_training.dist, "is_initialized", return_value=False),
            patch.object(sd_training.torch.cuda, "is_available", return_value=True),
            patch.object(sd_training.torch.cuda, "device_count", return_value=visible_gpus),
            patch.object(sd_training.torch.cuda, "set_device", side_effect=chosen.append),
            patch.object(sd_training.dist, "init_process_group"),
        ):
            return sd_training.setup_distributed().device, chosen

    assert _device_of_local_rank_3(8) == (torch.device("cuda", 3), [3])
    assert _device_of_local_rank_3(1) == (torch.device("cuda", 0), [0])

    # The flagship CLI hides the other ranks' GPUs from each torchrun child before it imports torch
    for before, after in (
        ({"LOCAL_RANK": "3"}, "3"),
        ({"LOCAL_RANK": "2", "CUDA_VISIBLE_DEVICES": "4,5,6,7"}, "6"),
        ({"LOCAL_RANK": "2", "CUDA_VISIBLE_DEVICES": ""}, ""),  # no GPU at all stays no GPU
        ({"CUDA_VISIBLE_DEVICES": "0,1"}, "0,1"),  # not under torchrun: untouched
    ):
        env = dict(before)
        keep_only_this_ranks_gpu(env)
        assert env.get("CUDA_VISIBLE_DEVICES") == after
    with pytest.raises(SystemExit, match="has no GPU"):
        keep_only_this_ranks_gpu({"LOCAL_RANK": "2", "CUDA_VISIBLE_DEVICES": "0,1"})


def test_ddp_20_minute_default_timeout_and_env_override() -> None:
    assert DEFAULT_DDP_TIMEOUT_MINUTES == 20
    assert sd_training.DEFAULT_DDP_TIMEOUT_MINUTES == 20
    assert mc_training.DEFAULT_DDP_TIMEOUT_MINUTES == 20
    assert dist_eval.DEFAULT_EVAL_DDP_TIMEOUT_MINUTES == 20

    captured_sd: list[datetime.timedelta] = []
    with (
        patch.dict(os.environ, {"WORLD_SIZE": "2", "RANK": "0", "LOCAL_RANK": "0"}, clear=False),
        patch.object(sd_training.dist, "is_initialized", return_value=False),
        patch.object(sd_training.torch.cuda, "is_available", return_value=False),
        patch.object(
            sd_training.dist,
            "init_process_group",
            side_effect=lambda **kw: captured_sd.append(kw["timeout"]),
        ),
    ):
        os.environ.pop("PLM_DDP_TIMEOUT_MINUTES", None)
        sd_training.setup_distributed(device="cpu")
        assert captured_sd[-1] == datetime.timedelta(minutes=20)

        # Verify override below legacy 60-min clamp works cleanly via max(1, ...)
        os.environ["PLM_DDP_TIMEOUT_MINUTES"] = "5"
        sd_training.setup_distributed(device="cpu")
        assert captured_sd[-1] == datetime.timedelta(minutes=5)

    captured_eval: list[datetime.timedelta] = []
    with (
        patch.dict(os.environ, {"WORLD_SIZE": "2", "RANK": "0", "LOCAL_RANK": "0"}, clear=False),
        patch.object(dist_eval.dist, "is_initialized", return_value=False),
        patch.object(dist_eval.torch.cuda, "is_available", return_value=False),
        patch.object(
            dist_eval.dist,
            "init_process_group",
            side_effect=lambda **kw: captured_eval.append(kw["timeout"]),
        ),
    ):
        os.environ.pop("PLM_DDP_TIMEOUT_MINUTES", None)
        dist_eval.init_standalone_eval_dist(preferred_device="cpu")
        assert captured_eval[-1] == datetime.timedelta(minutes=20)

        dist_eval.init_standalone_eval_dist(preferred_device="cpu", timeout_minutes=3)
        assert captured_eval[-1] == datetime.timedelta(minutes=3)


def test_live_heartbeat_staleness_helper_cli_and_cluster_watchdog(tmp_path: Path) -> None:
    missing_p = tmp_path / "missing.live.json"
    rep_miss = check_live_heartbeat_staleness(missing_p, max_stale_sec=900.0, now_epoch_sec=2_000_000.0)
    assert rep_miss == {
        "exists": False,
        "is_stale": True,
        "age_sec": None,
        "global_step": None,
        "active_phase": None,
        "reason": "missing_live_json",
    }

    base_dt = datetime.datetime(2026, 12, 9, 12, 0, 0, tzinfo=datetime.timezone.utc)
    base_ts = base_dt.timestamp()
    live_p = tmp_path / "run_alpha.live.json"
    live_p.write_text(
        json.dumps(
            {
                "run_id": "run_alpha",
                "global_step": 4250,
                "active_phase": "mlm_15",
                "updated_utc": base_dt.isoformat(),
            }
        ),
        encoding="utf-8",
    )

    rep_fresh = check_live_heartbeat_staleness(live_p, max_stale_sec=900.0, now_epoch_sec=base_ts + 120.0)
    assert rep_fresh["exists"] is True
    assert rep_fresh["is_stale"] is False
    assert rep_fresh["age_sec"] == pytest.approx(120.0)
    assert rep_fresh["global_step"] == 4250
    assert rep_fresh["active_phase"] == "mlm_15"
    assert rep_fresh["reason"] == "fresh_updated_utc"

    rep_stale = check_live_heartbeat_staleness(live_p, max_stale_sec=900.0, now_epoch_sec=base_ts + 1501.0)
    assert rep_stale["exists"] is True
    assert rep_stale["is_stale"] is True
    assert rep_stale["age_sec"] == pytest.approx(1501.0)
    assert rep_stale["global_step"] == 4250
    assert rep_stale["active_phase"] == "mlm_15"
    assert "stale_updated_utc" in rep_stale["reason"]

    # Fallback to file st_mtime when updated_utc is absent (e.g. S3.4 _live.json format)
    mtime_p = tmp_path / "pure_seq_live.json"
    mtime_p.write_text(json.dumps({"run_id": "pure_seq_run", "global_step": 88, "train_mode": "wsd"}), encoding="utf-8")
    os.utime(mtime_p, (base_ts, base_ts))
    rep_mtime = check_live_heartbeat_staleness(mtime_p, max_stale_sec=900.0, now_epoch_sec=base_ts + 950.0)
    assert rep_mtime["is_stale"] is True
    assert rep_mtime["age_sec"] == pytest.approx(950.0)
    assert rep_mtime["global_step"] == 88
    assert rep_mtime["active_phase"] == "wsd"
    assert "stale_file_mtime" in rep_mtime["reason"]

    # CLI exit codes (--fail-on-stale)
    assert (
        heartbeat_watchdog_cli(
            ["--live-json", str(live_p), "--max-stale-sec", "900", "--now-epoch-sec", str(base_ts + 60.0), "--fail-on-stale"]
        )
        == 0
    )
    assert (
        heartbeat_watchdog_cli(
            ["--live-json", str(live_p), "--max-stale-sec", "900", "--now-epoch-sec", str(base_ts + 1600.0), "--fail-on-stale"]
        )
        == 2
    )

    # Verify scratch cluster watchdog helper (`Running` startup grace vs `>25 min` stall alert)
    watchdog_path = Path(
        "/home/lzp/.gemini/antigravity-cli/brain/f9bb5faa-b1d1-4a80-bece-33191f593689/scratch/check_cluster_heartbeat_watchdog.py"
    )
    if watchdog_path.is_file():
        spec = importlib.util.spec_from_file_location("check_cluster_heartbeat_watchdog", watchdog_path)
        assert spec is not None and spec.loader is not None
        wd_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wd_mod)

        # Within startup grace -> never flagged stalled even if live.json hasn't synced yet
        grace_res = wd_mod.evaluate_running_job_heartbeat(
            job_name="c08-s35-epi-l0-m2000",
            job_id="job-test-1",
            job_status_code=10002,
            running_elapsed_sec=600.0,
            live_json_path=missing_p,
            max_stale_sec=1500.0,
            startup_grace_sec=1500.0,
            now_epoch_sec=base_ts + 2000.0,
        )
        assert grace_res["stalled"] is False

        # Running > 25 min with > 25 min stale live.json -> flagged stalled!
        stall_res = wd_mod.evaluate_running_job_heartbeat(
            job_name="c08-s35-epi-l0-m2000",
            job_id="job-test-1",
            job_status_code=10002,
            running_elapsed_sec=2400.0,
            live_json_path=live_p,
            max_stale_sec=1500.0,
            startup_grace_sec=1500.0,
            now_epoch_sec=base_ts + 2000.0,
        )
        assert stall_res["stalled"] is True
        assert stall_res["action"] == "stall_alert"


# --------------------------------------------------------------------------- #
# 3. Eq. (3) W = E_mem / E_gen Pool Provenance & Live Pan-Modal Natural-Subset Sizing Tests
# --------------------------------------------------------------------------- #
