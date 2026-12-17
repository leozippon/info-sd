"""Validate Spot scheduling and OpenAPI commands without submitting jobs."""

from pathlib import PurePosixPath
from types import SimpleNamespace
import threading

import pytest

from scripts.cluster_ops import manage_cuihu_spot_fleet as fleet
from src.infosd.core.io import write_json_with_sha256


def job(gpus, status, age, *, now=2000):
    return dict(
        pool_id=fleet.POOL, resource_type=1, load_spec_id=fleet.SPOT_SPECS[gpus],
        status=status, current_status_ts=now - age, job_id=f"test-{gpus}-{status}-{age}",
    )


def test_pool_allowlist_spec_and_rate_limit(monkeypatch):
    clock = [1000]
    calls = []

    def sleep(delay):
        clock[0] += delay

    client = fleet.Cuihu("compute", clock=lambda: clock[0], sleep=sleep)
    monkeypatch.setattr(client, "invoke", lambda *args: calls.append((clock[0], args)) or '{"data":{}}')
    client.submit("test", 8, "exec python run_spot_queue.py", environment={"OMP_NUM_THREADS": "4"})
    client.stop(job(8, 10003, 15))
    assert calls[1][0] - calls[0][0] >= 0.5
    command = calls[0][1]
    assert command[command.index("--pool-id") + 1] == fleet.POOL
    assert command[command.index("--load-spec-id") + 1] == fleet.SPOT_SPECS[8]
    assert "--spot" in command
    for key in ("Http_Proxy", "https_proxy", "ALL_PROXY", "no_proxy", "infini_abc", "MIZAR_X",
                "aicoder_var", "nvidia_visible_devices"):
        with pytest.raises(ValueError, match="Forbidden"):
            client.submit("test", 2, "run", environment={key: "invalid"})
    with pytest.raises(ValueError, match="outside"):
        client.stop(dict(job(8, 10003, 15), pool_id="wrong"))
    assert len(calls) == 2


def test_stalled_tiers_fall_back_and_scale_beyond_64():
    jobs = [
        job(8, fleet.QUEUED, 185), job(8, fleet.QUEUED, 190),
        job(4, fleet.UNSCHEDULABLE, 20), job(4, fleet.UNSCHEDULABLE, 40),
        job(2, fleet.QUEUED, 10), job(1, 10003, 100),
    ]
    active, blocked = fleet.fleet_capacity(jobs, 2000)
    assert active == [2, 1] and blocked == {8, 4}
    tasks = [dict(P_total=7_000_000, D=4_000_000)] * 207
    plan = fleet.scale_plan(tasks, active, blocked, 3)
    assert max(plan) == 2 and sum(plan) == 66
    active, blocked = fleet.fleet_capacity(jobs, 3000)
    assert 4 not in blocked and 2 not in blocked
    assert fleet.scale_plan([dict(P_total=450_000_000, D=30_000_000)], [], {8, 4}, 3) == []
    assert fleet.scale_plan([dict(P_total=450_000_000, D=30_000_000)], [], {8}, 3) == [4]
    small = dict(P_total=7_000_000, D=4_000_000)
    assert fleet.scale_plan([small] * 12, [], {4}, 3) == [2, 2]


def test_list_filters_pool_and_pages(monkeypatch):
    client = fleet.Cuihu("compute")
    requests = []

    def api(endpoint, payload):
        requests.append((endpoint, payload))
        if payload["status_list"] == [fleet.UNSCHEDULABLE]:
            return dict(job_info_list=[], result_total=-1)
        items = [dict(job(2, 10003, i), job_name="infosd-test") for i in range(100)]
        if payload["offset"]:
            items = [dict(job(1, 10003, 1), job_name="infosd-test", pool_id="other"),
                     dict(job(4, 10003, 2), job_name="unsupervised")]
        return dict(job_info_list=items, result_total=-1)

    monkeypatch.setattr(client, "api", api)
    assert len(list(client.jobs("infosd-"))) == 100
    assert [req["offset"] for _, req in requests] == [0, 100, 0]
    assert all(req["pool_id_list"] == [fleet.POOL] for _, req in requests)


def test_reconcile_replaces_preempted_worker_and_drains_after_sync(tmp_path):
    receipt = "seed_0/cell/dense_transformer/mlm_15/rung.json"

    class Client:
        completed = False
        active = []
        submitted = []
        stopped = []

        def sync_receipts(self, remote, local):
            if self.completed:
                write_json_with_sha256(local / receipt, {"complete": True})

        def jobs(self, prefix):
            return self.active

        def submit(self, name, size, command):
            self.submitted.append((name, size, command))

        def stop(self, entry):
            self.stopped.append(entry)

    client = Client()
    args = SimpleNamespace(
        remote_receipts=PurePosixPath("/shared/receipts"), local_receipts=tmp_path,
        slots_per_gpu=3, repo=PurePosixPath("/shared/repo"),
        python=PurePosixPath("/shared/venv/python"), remote_manifest=PurePosixPath("/shared/manifest.json"),
    )
    task = dict(output_path=f"/shared/receipts/{receipt}", P_total=7_000_000, D=4_000_000)
    tasks = list(fleet.receipt_mapping([task], args.repo, args.remote_receipts))
    stopped = threading.Event()
    assert not fleet.reconcile(client, tasks, "test-", args, stopped)
    assert client.submitted[0][1] == 1
    client.active = [job(1, 10003, 10)]
    client.completed = True
    assert not fleet.reconcile(client, tasks, "test-", args, stopped)
    assert client.stopped == client.active
    client.active = []
    assert fleet.reconcile(client, tasks, "test-", args, stopped)


def test_first_receipt_sync_creates_remote_directory(tmp_path, monkeypatch):
    client = fleet.Cuihu("compute")
    calls = []
    monkeypatch.setattr(client, "invoke", lambda *args: calls.append(args))
    remote = PurePosixPath("/shared/new-receipts")
    local = tmp_path / "receipts"
    client.sync_receipts(remote, local)
    assert local.is_dir()
    assert calls[0] == ("ssh", "mkdir", "-p", "--", str(remote))
    assert calls[1][0] == "rsync"
    assert calls[1][-2:] == (f"cuihu-aicoder:{remote}/", f"{local}/")
