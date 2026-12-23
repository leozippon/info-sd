"""Validate Spot scheduling and OpenAPI commands without submitting jobs."""

from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import subprocess
from types import SimpleNamespace
import threading

import pytest

from scripts.cluster_ops import manage_cuihu_spot_fleet as fleet
from src.infosd.core.io import write_json_with_sha256
from src.infosd.synthetic_pool.hamiltonian import HamiltonianConfig


def job(gpus, status, age, *, now=2000):
    return dict(
        pool_id=fleet.POOL, resource_type=1, load_spec_id=fleet.SPOT_SPECS[gpus],
        status=status, current_status_ts=now - age, job_id=f"test-{gpus}-{status}-{age}",
    )


def test_gentle_fleet_settings():
    assert fleet.CLI_CALL_PACING_SECONDS == 1.8
    assert fleet.MAX_LAUNCHES_PER_TICK == 2
    assert fleet.MAX_PENDING_JOBS == 3
    assert fleet.QUEUE_TIMEOUT == 900
    assert fleet.BACKOFF == 3600
    assert fleet.PREEMPTION_WINDOW == 7200
    assert fleet.SHORT_SURVIVAL_SECONDS == 1200


def test_daemon_interval_and_cli_pacing(tmp_path, monkeypatch, capsys):
    argv = ["fleet", "--manifest", "joint.json", "--remote-manifest", "/shared/joint.json",
            "--repo", "/shared/repo", "--python", "/shared/python", "--remote-receipts", "/shared/receipts",
            "--log", str(tmp_path / "fleet.log")]
    runs = []
    monkeypatch.setattr(fleet.signal, "signal", lambda *_: None)
    monkeypatch.setattr(fleet, "run_fleet", lambda client, args, stopped: runs.append((args.interval, client.pacing)))
    for extra in ([], ["--cli-pacing", "0"], ["--cli-pacing", "2.5"]):
        monkeypatch.setattr(fleet.sys, "argv", argv + extra)
        fleet.main()
    assert runs == [(720, 1.8), (720, 0.0), (720, 2.5)]
    monkeypatch.setattr(fleet.sys, "argv", argv + ["--cli-pacing", "-0.1"])
    with pytest.raises(SystemExit) as exc:
        fleet.main()
    assert exc.value.code == 2
    assert "--cli-pacing must be" in capsys.readouterr().err


def test_cli_pacing_across_commands_and_failed_upload(tmp_path, monkeypatch):
    clock = [0.0]
    calls = []

    def sleep(delay):
        clock[0] += delay

    def invoke(*args):
        calls.append((clock[0], args[0]))
        clock[0] += 0.2
        if args[:2] == ("ssh", "sh"):
            raise OSError("upload failed")
        return '{"data":{}}'

    client = fleet.Cuihu("compute", clock=lambda: clock[0], sleep=sleep)
    monkeypatch.setattr(client, "invoke", invoke)
    client.api("job/list", {})
    client.submit("test", 8, "run")
    remote = PurePosixPath("/shared/receipts")
    client.sync_receipts(remote, tmp_path)
    with pytest.raises(OSError, match="upload failed"):
        client.upload_manifest(tmp_path / "joint.json", remote / "joint.json", "a" * 64)
    # Each call takes 0.2 seconds, then even failed calls get a 1.8 second pause before cleanup.
    assert [cmd for _, cmd in calls] == ["api", "submit", "ssh", "rsync", "ssh", "rsync", "ssh", "ssh"]
    assert [start for start, _ in calls] == pytest.approx(range(0, 16, 2))


def test_pool_allowlist_and_spec(monkeypatch):
    calls = []
    client = fleet.Cuihu("compute", pacing=0.0, sleep=lambda _: pytest.fail("unexpected sleep"))
    monkeypatch.setattr(client, "invoke", lambda *args: calls.append(args) or '{"data":{}}')
    client.submit("test", 8, "exec python run_spot_queue.py", environment={"OMP_NUM_THREADS": "4"})
    client.stop(job(8, 10003, 15))
    command = calls[0]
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
        job(8, fleet.QUEUED, 901), job(4, fleet.UNSCHEDULABLE, 20),
        job(2, fleet.QUEUED, 900), job(1, 10003, 100),
    ]
    active, blocked, deprioritized = fleet.fleet_capacity(jobs, 2000)
    assert active == [2, 1] and blocked == {8, 4} and not deprioritized
    tasks = [dict(P_total=7_000_000, D=4_000_000)] * 207
    plan = fleet.scale_plan(tasks, active, blocked, 3)
    assert max(plan) == 2 and sum(plan) == 66
    assert fleet.scale_plan([dict(P_total=450_000_000, D=30_000_000)], [], {8, 4}, 3) == []
    assert fleet.scale_plan([dict(P_total=450_000_000, D=30_000_000)], [], {8}, 3) == [4]
    small = dict(P_total=7_000_000, D=4_000_000)
    assert fleet.scale_plan([small] * 12, [], {4}, 3) == [2, 2]


def test_scale_plan_uses_the_first_runnable_task_after_packing_active_nodes():
    single, pair, quad, full = (dict(gpus_per_task=size) for size in (1, 2, 4, 8))
    assert fleet.scale_plan([single] * 14, [], set(), 3) == [4, 4, 4, 2]
    assert fleet.scale_plan([single] * 8 + [full], [], set(), 3) == [4, 4, 8]
    assert fleet.scale_plan([full] + [single] * 8, [], {8}, 3) == [4, 4]
    assert fleet.scale_plan([single] * 8, [], {4, 2, 1}, 3) == [8]
    assert fleet.scale_plan([single] * 4 + [pair] * 4, [4], set(), 3) == [8]
    assert fleet.scale_plan([pair] * 4, [], {8}, 3) == [4, 4]
    assert fleet.scale_plan([pair] * 4, [], set(), 3, deprioritized={8}) == [4, 4]
    assert fleet.scale_plan([quad] * 2, [], set(), 3, deprioritized={8}) == [4, 4]
    assert fleet.scale_plan([quad, pair], [], {4}, 3, deprioritized={8}) == [2]
    assert fleet.scale_plan([quad], [], {4, 2, 1}, 3, deprioritized={8}) == [8]
    assert fleet.scale_plan([full], [], set(), 3, deprioritized={8}) == [8]
    assert fleet.scale_plan([pair] * 2 + [single] * 3, [], set(), 3, deprioritized={8, 4}) == [2, 2, 2, 1]
    assert fleet.scale_plan([single] * 2, [], {2}, 3, deprioritized={4}) == [1, 1]


def test_recent_short_survival_by_size_and_expiry():
    now = 1_800_000_000

    def iso(age):
        return datetime.fromtimestamp(now - age, timezone.utc).isoformat()

    jobs = [
        dict(job(8, 10010, 60, now=now), current_status_ts=(now - 60) * 1000, created_at=iso(1259)),
        dict(job(8, 10005, 90, now=now), elapsed=1200),
        dict(job(4, 10005, 60, now=now), current_status_ts=None, stopped_at=iso(60), created_at=iso(120)),
        dict(job(2, 10010, 7201, now=now), elapsed=10),
        dict(job(2, 10005, 60, now=now), elapsed=1200),
        dict(job(1, 10010, 60, now=now), elapsed=60),
        job(8, 10005, 60, now=now),
    ]
    assert fleet.fleet_capacity(jobs, now) == ([], set(), {8, 4})
    jobs.append(dict(job(8, 10005, 10, now=now), elapsed=7200))
    assert fleet.fleet_capacity(jobs, now) == ([], set(), {4})
    assert fleet.fleet_capacity(jobs, now + 7200) == ([], set(), set())


def test_reconcile_uses_terminated_jobs_only_for_worker_preference(tmp_path, caplog):
    args = SimpleNamespace(local_receipts=tmp_path, slots_per_gpu=3, repo=tmp_path, python=tmp_path / "python",
                           remote_manifest=tmp_path / "manifest.json", remote_receipts=tmp_path)
    tasks = [(f"{i}.json", dict(gpus_per_task=2)) for i in range(8)]
    jobs = [dict(job(8, status, 20, now=fleet.time.time()), elapsed=600) for status in (10010, 10005)]
    launches = []
    client = SimpleNamespace(jobs=lambda _: jobs, submit=lambda name, size, command: launches.append(size))
    with caplog.at_level("INFO", logger=fleet.LOG.name):
        assert not fleet.reconcile(client, tasks, fleet.FLEET_PREFIX, args, threading.Event())
    assert launches == [4, 4]
    assert "workers=0 in_flight=0 queued=0 blocked_specs=[] deprioritized_specs=[8]" in caplog.text


def test_frozen_tasks_never_launch_or_keep_the_fleet_alive(tmp_path):
    cath = dict(benchmark="cath_pfam_benchmark", gpus_per_task=8)
    active = dict(benchmark="synthetic_benchmark", gpus_per_task=1)
    assert fleet.current_priority([cath, active]) == [active]
    assert fleet.current_priority([cath]) == []
    write_json_with_sha256(tmp_path / "complete.json", {"complete": True})
    tasks = [("frozen.json", cath), ("complete.json", active)]
    client = SimpleNamespace(jobs=lambda _: [])
    args = SimpleNamespace(local_receipts=tmp_path)
    assert fleet.reconcile(client, tasks, fleet.FLEET_PREFIX, args, threading.Event())


def test_reconcile_keeps_fallbacks_across_long_ticks(tmp_path, monkeypatch):
    args = SimpleNamespace(
        local_receipts=tmp_path, slots_per_gpu=3, repo=tmp_path, python=tmp_path / "python",
        remote_manifest=tmp_path / "manifest.json", remote_receipts=tmp_path,
    )
    tasks = [(f"{size}.json", dict(gpus_per_task=size, priority=0)) for size in (4, 2, 1)]
    stopped, blocked_until = [], {}

    def tick(now, jobs):
        submitted = []
        client = SimpleNamespace(jobs=lambda _: jobs, stop=stopped.append,
                                 submit=lambda name, size, command: submitted.append(size))
        monkeypatch.setattr(fleet, "time", SimpleNamespace(time=lambda: now, time_ns=lambda: int(now * 1e9)))
        fleet.reconcile(client, tasks, fleet.FLEET_PREFIX, args, threading.Event(), blocked_until)
        return submitted

    failed = [job(8, 10008, 20)]
    assert tick(2000, failed) == [4, 4]
    failed.append(job(4, 10008, 20, now=2720))
    assert tick(2720, failed) == [2, 1]
    assert tick(3440, []) == [2, 1]
    assert tick(5579, failed) == [2, 1]
    assert blocked_until == {8: 1980 + 3600, 4: 2700 + 3600}
    assert tick(5580, failed) == [8]
    assert fleet.fleet_capacity(failed, 6300, blocked_until) == ([], set(), set())

    queued = dict(job(8, fleet.QUEUED, 901, now=7000), job_name=f"{fleet.FLEET_PREFIX}queued")
    assert tick(7000, [queued]) == []
    assert blocked_until[8] == 7000 + 3600
    assert tick(10599, []) == [4, 4]
    assert tick(10600, []) == [8]
    assert not stopped


@pytest.mark.parametrize("pending, expected", [(0, 2), (1, 2), (2, 1), (3, 0), (4, 0)])
def test_reconcile_limits_launches_without_stopping_workers(tmp_path, monkeypatch, pending, expected):
    args = SimpleNamespace(
        local_receipts=tmp_path, slots_per_gpu=3, repo=tmp_path, python=tmp_path / "python",
        remote_manifest=tmp_path / "manifest.json", remote_receipts=tmp_path,
    )
    tasks = [(f"{i}.json", dict(gpus_per_task=8)) for i in range(8)]
    prefix = fleet.FLEET_PREFIX
    jobs = [dict(job(1, status, 1200), job_name=f"{prefix}{status}") for status in (10003, 10012)]
    for i, status in enumerate([10000, 10002, 10000, 10002][:pending]):
        jobs.append(dict(job(1, status, 1000 + i), job_name=f"{prefix}pending-{i}"))
    launches = []
    client = SimpleNamespace(jobs=lambda _: jobs, stop=lambda _: pytest.fail("work remains"),
                             submit=lambda name, size, command: launches.append(size))
    monkeypatch.setattr(fleet, "time", SimpleNamespace(time=lambda: 2000, time_ns=lambda: 2000000000000))
    assert not fleet.reconcile(client, tasks, prefix, args, threading.Event())
    assert launches == [8] * expected


def test_one_queued_spot_worker_pauses_launches_until_it_starts(tmp_path, caplog):
    args = SimpleNamespace(local_receipts=tmp_path, slots_per_gpu=3, repo=tmp_path, python=tmp_path / "python",
                           remote_manifest=tmp_path / "manifest.json", remote_receipts=tmp_path)
    write_json_with_sha256(tmp_path / "complete.json", {"complete": True})
    tasks = [("complete.json", dict(gpus_per_task=8)), ("pending.json", dict(gpus_per_task=4))]
    queued = dict(job(1, fleet.QUEUED, 5, now=fleet.time.time()), job_name=f"{fleet.FLEET_PREFIX}recent")
    jobs = [queued, job(1, 10003, 50)]
    launches = []
    client = SimpleNamespace(jobs=lambda _: jobs, stop=lambda _: pytest.fail("work remains"),
                             submit=lambda name, size, command: launches.append(size))
    with caplog.at_level("INFO", logger=fleet.LOG.name):
        assert not fleet.reconcile(client, tasks, fleet.FLEET_PREFIX, args, threading.Event())
        assert not launches and "queued=1" in caplog.text
        queued["status"] = 10003
        assert not fleet.reconcile(client, tasks, fleet.FLEET_PREFIX, args, threading.Event())
        assert launches == [4] and "queued=0" in caplog.text


def test_list_filters_pool_and_pages(monkeypatch):
    client = fleet.Cuihu("compute")
    requests = []

    def api(endpoint, payload):
        requests.append((endpoint, payload))
        if payload["status_list"] == [fleet.UNSCHEDULABLE]:
            return dict(job_info_list=[], result_total=-1)
        if payload["status_list"] == [10005, 10010]:
            return dict(job_info_list=[dict(job(8, 10010, i), job_name="infosd-test") for i in range(100)],
                        result_total=500)
        items = [dict(job(2, 10003, i), job_name="infosd-test") for i in range(100)]
        if payload["offset"]:
            items = [dict(job(1, 10003, 1), job_name="infosd-test", pool_id="other"),
                     dict(job(4, 10003, 2), job_name="unsupervised")]
        return dict(job_info_list=items, result_total=-1)

    monkeypatch.setattr(client, "api", api)
    assert len(list(client.jobs("infosd-"))) == 200
    assert [req["offset"] for _, req in requests] == [0, 100, 0, 0]
    assert requests[-1][1]["limit"] == 100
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
            assert prefix == fleet.FLEET_PREFIX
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
    prefix = "infosd-scaling-test-"
    client.active = [dict(job(1, 10003, 10), job_name="infosd-scaling-old-")]
    assert not fleet.reconcile(client, tasks, prefix, args, stopped)
    assert not client.submitted
    client.active = []
    assert not fleet.reconcile(client, tasks, prefix, args, stopped)
    assert client.submitted[0][1] == 1
    client.active = [dict(job(1, 10003, 10), job_name=f"{prefix}1g")]
    # A receipt can arrive before its checksum during sync.
    (tmp_path / receipt).parent.mkdir(parents=True)
    (tmp_path / receipt).write_text('{"complete": true}')
    assert not fleet.reconcile(client, tasks, prefix, args, stopped)
    assert not client.stopped
    client.completed = True
    client.sync_receipts(args.remote_receipts, args.local_receipts)
    assert not fleet.reconcile(client, tasks, prefix, args, stopped)
    assert client.stopped == client.active
    client.active = []
    assert fleet.reconcile(client, tasks, prefix, args, stopped)


def test_configured_checkpoint_root_accepts_sparse_moe_tasks(tmp_path):
    args = SimpleNamespace(
        manifest=tmp_path / "joint.json", repo=PurePosixPath("/shared/repo"), checkpoint_root=None,
    )
    root = PurePosixPath("expert-checkpoints")
    benchmark, dataset, rung = "synthetic_benchmark", "synthetic_benchmark_alpha_1_M64_n128", "p0646k"
    tail = root / benchmark / "seed_0" / dataset
    task = dict(benchmark=benchmark, dataset=dataset, seed_idx=0, objective="mlm_15", rung=rung)
    dense = dict(task, arch="dense_transformer", model={},
                 checkpoint_path=str(tail / "dense_transformer/mlm_15" / f"{rung}.pt"))
    moe = dict(task, arch="sparse_moe", model={"n_experts": 8},
               checkpoint_path=str(tail / "sparse_moe/mlm_15" / f"{rung}_experts8.pt"))
    write_json_with_sha256(args.manifest, {"tasks": [dense, moe]})
    assert fleet.configured_checkpoint_root(args) == args.repo / root

    moe["checkpoint_path"] = str(tail / "sparse_moe/mlm_15" / f"{rung}.pt")
    write_json_with_sha256(args.manifest, {"tasks": [dense, moe]})
    with pytest.raises(ValueError, match="noncanonical checkpoint path"):
        fleet.configured_checkpoint_root(args)


def test_first_receipt_sync_creates_remote_directory(tmp_path, monkeypatch):
    client = fleet.Cuihu("compute", pacing=0.0)
    calls = []
    monkeypatch.setattr(client, "invoke", lambda *args: calls.append(args))
    remote = PurePosixPath("/shared/new-receipts")
    local = tmp_path / "receipts"
    client.sync_receipts(remote, local)
    assert local.is_dir()
    assert calls[0] == ("ssh", "mkdir", "-p", "--", str(remote))
    assert calls[1][0] == "rsync"
    assert "--exclude=/*" in calls[1]
    assert all(f"--include=/{bm}/" in calls[1] for bm in fleet.JOINT_STUDIES)
    assert calls[1][-2:] == (f"cuihu-aicoder:{remote}/", f"{local}/")


def test_upload_manifest_uses_compute_ssh_exec_argv(tmp_path, monkeypatch):
    client = fleet.Cuihu("compute", pacing=0.0)
    calls = []
    monkeypatch.setattr(client, "invoke", lambda *args: calls.append(args))
    local = tmp_path / "joint.json"
    local.write_text("{}")
    remote = PurePosixPath("/shared/manifests/joint.json")
    client.upload_manifest(local, remote, "a" * 64)
    assert calls[0] == ("ssh", "mkdir", "-p", "--", "/shared/manifests")
    assert calls[1][0] == "rsync"
    assert calls[2][:3] == ("ssh", "sh", "-c")


@pytest.mark.parametrize("error", [
    subprocess.TimeoutExpired("compute", 1), OSError("network"), json.JSONDecodeError("bad", "", 0),
    ValueError("response"), KeyError("data"),
])
def test_fleet_recovers_and_republishes_after_new_receipt(tmp_path, monkeypatch, caplog, error):
    args = SimpleNamespace(
        manifest=tmp_path / "joint.json", remote_manifest=PurePosixPath("/shared/manifest.json"),
        remote_receipts=PurePosixPath("/shared/receipts"), local_receipts=tmp_path / "receipts",
        repo=PurePosixPath("/shared/repo"), checkpoint_root=PurePosixPath("/shared/checkpoints"),
        inventory_root=tmp_path / "receipts", slots_per_gpu=3, job_prefix="infosd-scaling-joint-", interval=1,
    )
    local = args.local_receipts
    for benchmark in fleet.JOINT_STUDIES:
        (local / benchmark).mkdir(parents=True)
        if benchmark not in fleet.FROZEN_STUDIES:
            (local / benchmark / fleet.INDEX).write_text("{}")
    relative = Path("mmseqs_natural/seed_0/cell/dense_transformer/mlm_15/p0056k.json")
    first = dict(output_path=str(args.remote_receipts / relative), benchmark="mmseqs_natural")
    refined = dict(first, output_path=str(Path(first["output_path"]).with_name("p0217k.json")))
    cath = dict(benchmark="cath_pfam_benchmark", gpus_per_task=16, output_path=str(args.remote_receipts / "cath.json"))
    updates, analyses = [], []

    def build(**kwargs):
        assert kwargs["stage"] == "refine"
        if (local / relative.with_name("p0217k.json")).exists():
            return {"tasks": [cath]}
        return {"tasks": [refined if (local / relative).exists() else first, cath]}

    class Client:
        syncs = 0
        failed = False

        def sync_receipts(self, remote, local):
            self.syncs += 1
            if self.syncs == 3:
                write_json_with_sha256(local / relative, {"complete": True})
            if self.syncs == 4:
                write_json_with_sha256(local / relative.with_name("p0217k.json"), {"complete": True})
                write_json_with_sha256(local / "cath_pfam_benchmark" / relative.relative_to("mmseqs_natural"), {})

        def upload_manifest(self, local, remote, digest):
            updates.append(fleet.read_manifest(local))

        def jobs(self, prefix):
            if not self.failed:
                self.failed = True
                raise error
            return [dict(job(1, 10003, 10), job_name="infosd-scaling-prior-1g")]

    class Stop:
        ticks = 0

        def is_set(self):
            return self.ticks >= 4

        def wait(self, interval):
            self.ticks += 1

    monkeypatch.setattr(fleet, "build_joint_manifest", build)
    monkeypatch.setattr(
        fleet, "refresh_summary",
        lambda root, benchmark, receipts, inventory: analyses.append((benchmark, inventory)),
    )
    fleet.run_fleet(Client(), args, Stop())
    assert updates == [[first], [refined], []]
    assert analyses == [("mmseqs_natural", local / "mmseqs_natural")] * 2
    assert any(record.exc_info and record.exc_info[1] is error for record in caplog.records)


def test_fleet_survives_any_summary_failure(tmp_path, monkeypatch, caplog):
    args = SimpleNamespace(
        manifest=tmp_path / "joint.json", remote_manifest=PurePosixPath("/shared/manifest.json"),
        remote_receipts=PurePosixPath("/shared/receipts"), local_receipts=tmp_path / "receipts",
        repo=PurePosixPath("/shared/repo"), checkpoint_root=PurePosixPath("/shared/checkpoints"),
        inventory_root=tmp_path / "receipts", slots_per_gpu=3, job_prefix="infosd-scaling-joint-", interval=1,
    )
    for benchmark in fleet.JOINT_STUDIES:
        (args.local_receipts / benchmark).mkdir(parents=True)
        (args.local_receipts / benchmark / fleet.INDEX).write_text("{}")
    write_json_with_sha256(args.local_receipts / "mmseqs_natural/seed_0/cell/dense_transformer/mlm_15/p0056k.json", {})
    error = OverflowError("math range error")
    calls = []

    def refresh(root, benchmark, receipts, inventory):
        calls.append(benchmark)
        if len(calls) == 1:
            raise error

    ticks = []
    client = SimpleNamespace(sync_receipts=lambda *_: None, upload_manifest=lambda *_: None)
    stopped = SimpleNamespace(is_set=lambda: len(ticks) >= 4, wait=ticks.append)
    monkeypatch.setattr(fleet, "build_joint_manifest", lambda **_: {"tasks": []})
    monkeypatch.setattr(fleet, "reconcile", lambda *_: True)
    monkeypatch.setattr(fleet, "refresh_summary", refresh)
    fleet.run_fleet(client, args, stopped)
    # The failed refresh is logged and retried on the next tick. The fleet then completes.
    assert calls == ["mmseqs_natural", "mmseqs_natural"] and len(ticks) == 1
    assert any(record.exc_info and record.exc_info[1] is error for record in caplog.records)


def test_fleet_refreshes_surface_tables_when_fallback_truth_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(fleet, "ROOT", tmp_path)
    args = SimpleNamespace(
        manifest=tmp_path / "joint.json", remote_manifest=PurePosixPath("/shared/manifest.json"),
        remote_receipts=PurePosixPath("/shared/receipts"), local_receipts=tmp_path / "receipts",
        repo=PurePosixPath("/shared/repo"), checkpoint_root=PurePosixPath("/shared/checkpoints"),
        inventory_root=tmp_path / "inventory", slots_per_gpu=3, job_prefix="infosd-scaling-joint-", interval=1,
    )
    for benchmark in fleet.JOINT_STUDIES:
        inventory = args.inventory_root / benchmark
        inventory.mkdir(parents=True)
        (inventory / fleet.INDEX).write_text("{}")
    benchmark = "synthetic_benchmark"
    seed = fleet.load_config(fleet.CONFIGS / f"{benchmark}_study.json")["seed"]
    root = args.local_receipts / benchmark
    receipt = dict(dataset="cell", arch="dense_transformer", objective="mlm_15", rung="p0056k", P_total=56256)
    write_json_with_sha256(root / "seed_0/cell/dense_transformer/mlm_15/p0056k.json", receipt)
    (root / "seed_0/cell/dense_transformer/mlm_15/p0056k.benchmarks.json").write_text("{}")
    truth_path = tmp_path / "results/demand_measurement/synthetic_controls" / fleet.TRUTH
    pool = HamiltonianConfig.coherent_domains(0.5)
    seal_path = Path(f"{truth_path}.sha256")
    analyses, manifests = [], []

    def analyze(receipts, *, config, truth):
        assert receipts == [receipt]
        assert config["data_root"] == str(args.inventory_root / benchmark)
        demand = truth[(0.5, 16, 64)][0]["K_cluster"]
        analyses.append(demand)
        return {"surface_fits": [{"K_cluster": demand}]}

    def sync(remote, local):
        if tick < 2:
            write_json_with_sha256(truth_path, {"master_seed": seed, "cells": [
                dict(alpha=0.5, M=16, n=64, archetype_prior_bits=pool.domain_prior_bits, contact_mode=pool.contact_mode,
                     source="synthetic_domain", K_cluster=100 + tick),
            ]})
        elif tick == 2:
            seal_path.write_text(seal_path.read_text() + "\n")

    def advance(interval):
        nonlocal tick
        tick += 1

    tick = 0
    client = SimpleNamespace(sync_receipts=sync, upload_manifest=lambda *_: manifests.append(True))
    stopped = SimpleNamespace(is_set=lambda: tick >= 4, wait=advance)
    monkeypatch.setattr(fleet, "build_joint_manifest", lambda **_: {"tasks": []})
    monkeypatch.setattr(fleet, "reconcile", lambda *_: False)
    monkeypatch.setattr(fleet.analyze_capacity_scaling, "analyze", analyze)
    fleet.run_fleet(client, args, stopped)

    assert analyses == [100, 101, 101]
    assert manifests == [True]
    assert json.loads((root / "surface_fits.json").read_text())["rows"] == [{"K_cluster": 101}]
    assert (root / "surface_fits.csv").read_text().splitlines() == ["K_cluster", "101"]
