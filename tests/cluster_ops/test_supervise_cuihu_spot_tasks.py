"""Decision, persistence and parsing tests for the Cuihu Spot task supervisor (no network)."""
from __future__ import annotations

import json
import subprocess

import pytest

from scripts.cluster_ops import supervise_cuihu_spot_tasks as sup

NOW = 1_800_000_000.0
POLICY = sup.Policy(max_resubmits=3, fast_fail_sec=300, min_gap_sec=240)
CAPPED = sup.Policy(max_resubmits=3, fast_fail_sec=300, min_gap_sec=240, max_active_gpus=88)
TASK = {"job_name": "c08-infosd-demo", "cmd": "exec bash worker.sh demo", "gpus": 8}
MARKED = {**TASK, "exit_marker_remote_path": "/mnt/logs/exit_markers/demo.json"}


def job(job_id: str, status: int, elapsed: int = 3600, name: str = TASK["job_name"], minute: int = 0) -> dict:
    return {
        "job_id": job_id, "job_name": name, "status": status, "elapsed": elapsed,
        "created_at": f"2026-12-10T06:{minute:02d}:00Z", "pool_id": sup.POOL_ID,
    }


def state(**overrides) -> dict:
    return {**sup.new_task_state(), **overrides}


@pytest.mark.parametrize(
    ("task_state", "jobs", "done", "expected"),
    [
        pytest.param(state(), [job("j1", 10003)], True, "complete", id="done-path"),
        pytest.param(state(), [job("j1", 10009)], False, "complete", id="succeeded"),
        pytest.param(state(complete="done path exists"), None, None, "complete", id="recorded-complete"),
        pytest.param(state(halted="crash loop"), [job("j1", 10010)], False, "halted", id="recorded-halted"),
        pytest.param(state(), [job("j1", 10001)], False, "active", id="queued"),
        pytest.param(state(), [job("j1", 10012)], False, "active", id="recovering"),
        pytest.param(state(), [job("j1", 10003)], None, "active", id="running-without-done-check"),
        pytest.param(state(), [job("j1", 10005)], False, "operator-stopped", id="stopped"),
        pytest.param(state(), [job("j2", 10010), job("j1", 10010, 30)], False, "submit", id="preempted"),
        pytest.param(state(), [job("j1", 10008, 0)], False, "submit", id="unschedulable"),
        pytest.param(state(), [], False, "submit", id="no-job"),
        pytest.param(state(), [job("j2", 10010, 40), job("j1", 10010, 120)], False, "halted", id="two-fast-failures"),
        pytest.param(state(), [job("j2", 10010, 40), job("j1", 10008, 0)], False, "submit", id="one-fast-failure"),
        pytest.param(state(resubmits=3), [job("j1", 10010)], False, "halted", id="cap-reached"),
        pytest.param(state(resubmits=1, last_submit_ts=NOW - 100), [job("j1", 10010)], False, "backoff", id="min-gap"),
        pytest.param(state(resubmits=1, last_submit_ts=NOW - 300), [job("j1", 10010)], False, "submit", id="min-gap-over"),
        pytest.param(state(), [job("j1", 10011)], False, "skip", id="unknown-status"),
        pytest.param(state(), [{**job("j1", 10010), "elapsed": None}], False, "skip", id="missing-elapsed"),
        pytest.param(state(), None, False, "skip", id="listing-error"),
        pytest.param(state(), [job("j1", 10010)], None, "skip", id="done-check-error"),
    ],
)
def test_decide(task_state: dict, jobs: list[dict] | None, done: bool | None, expected: str) -> None:
    assert sup.decide(task_state, jobs, done, NOW, POLICY).action == expected


@pytest.mark.parametrize(
    ("marker", "expected"),
    [
        pytest.param(None, "killed", id="missing"),
        pytest.param({"state": "running", "started_at_utc": "2026-12-10T06:00:30Z"}, "killed", id="left-running"),
        pytest.param({"state": "exited", "rc": 1, "started_at_utc": "2026-12-10T06:00:30Z"}, "crashed", id="nonzero-exit"),
        pytest.param({"state": "exited", "rc": 1, "started_at_utc": "2026-12-10T05:59:30Z"}, "killed", id="stale-marker"),
        pytest.param({"state": "exited", "rc": 143, "started_at_utc": "2026-12-10T06:00:30Z"}, "killed", id="preempted-cleanly"),
        pytest.param('{"state":', None, id="unparseable"),
    ],
)
def test_classify_failure(marker: object, expected: str | None) -> None:
    assert sup.classify_failure(job("j1", 10010, 40), marker) == expected


def test_only_marker_crashes_count_toward_the_crash_loop_halt() -> None:
    jobs = [job("j2", 10010, 40), job("j1", 10010, 50)]
    assert sup.decide(state(), jobs, False, NOW, POLICY, {"j2": "killed", "j1": "killed"}).action == "submit"
    assert sup.decide(state(), jobs, False, NOW, POLICY, {"j2": "crashed"}).action == "submit"
    assert sup.decide(state(), jobs, False, NOW, POLICY, {"j2": "crashed", "j1": "crashed"}).action == "halted"
    assert sup.decide(state(), jobs, False, NOW, POLICY, {"j1": "crashed"}).detail == "latest job j2 Failed; exit marker unavailable"


def test_killed_job_without_elapsed_time_does_not_block_the_resubmit() -> None:
    jobs = [{**job("j1", 10010), "elapsed": None}]
    assert sup.decide(state(), jobs, False, NOW, POLICY, {"j1": "killed"}).action == "submit"
    assert sup.decide(state(), jobs, False, NOW, POLICY, {"j1": "crashed"}).action == "skip"


class FakeClient:
    """``held`` is the pool's non-terminal GPU count and ``markers`` the exit markers by path; None makes either
    check fail, so tests without a cap or marker task prove it unused."""

    def __init__(
        self, jobs: list[dict] | None = None, error: str | None = None, held: int | None = None, markers: dict | None = None,
    ):
        self.jobs, self.error, self.held, self.markers, self.submitted, self.marker_reads = jobs or [], error, held, markers, [], 0

    def list_jobs(self, names: set[str]) -> dict[str, list[dict]]:
        if self.error:
            raise sup.ClusterError(self.error)
        return {name: [j for j in self.jobs if j["job_name"] == name] for name in names}

    def active_gpus(self) -> int:
        if self.held is None:
            raise sup.ClusterError("pool job 'c08-eval' has no usable GPU count")
        return self.held

    def existing_paths(self, paths: list[str]) -> set[str]:
        return set()

    def read_exit_markers(self, paths: list[str]) -> dict[str, object]:
        if self.markers is None:
            raise sup.ClusterError("cuihu ssh exited 255")
        self.marker_reads += 1
        return {path: self.markers.get(path) for path in paths}

    def submit(self, task: dict) -> str:
        self.submitted.append(task["job_name"])
        return f"Submitted job-new (name={task['job_name']})"


def make_supervisor(tmp_path, client: FakeClient, dry_run: bool = False, manifest=(TASK,), policy=POLICY) -> sup.Supervisor:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(list(manifest)))
    return sup.Supervisor(manifest_path, tmp_path / "state.json", tmp_path / "supervisor.log", client, policy, dry_run)


def test_resubmit_state_survives_restart_and_enforces_min_gap(tmp_path) -> None:
    client = FakeClient([job("j1", 10010)])
    first = make_supervisor(tmp_path, client)
    assert first.run_cycle(NOW) == (True, False)
    assert client.submitted == [TASK["job_name"]]
    assert sup.load_state(tmp_path / "state.json") == first.state

    restarted = make_supervisor(tmp_path, client)
    assert restarted.state[TASK["job_name"]] == {"resubmits": 1, "last_submit_ts": NOW, "complete": "", "halted": ""}
    restarted.run_cycle(NOW + 60)
    assert len(client.submitted) == 1
    restarted.run_cycle(NOW + 300)
    assert len(client.submitted) == 2
    assert sup.load_state(tmp_path / "state.json")[TASK["job_name"]]["resubmits"] == 2


def test_listing_error_skips_without_submitting(tmp_path) -> None:
    client = FakeClient(error="cuihu api exited 1: HTTP 502")
    supervisor = make_supervisor(tmp_path, client)
    assert supervisor.run_cycle(NOW) == (False, False)
    assert client.submitted == []
    assert "ERROR job listing: cuihu api exited 1: HTTP 502" in (tmp_path / "supervisor.log").read_text()


def test_dry_run_neither_submits_nor_writes_state_and_logs_changes_once(tmp_path) -> None:
    client = FakeClient([job("j1", 10010)])
    supervisor = make_supervisor(tmp_path, client, dry_run=True)
    supervisor.run_cycle(NOW)
    supervisor.run_cycle(NOW + 180)
    assert client.submitted == []
    assert not (tmp_path / "state.json").exists()
    lines = (tmp_path / "supervisor.log").read_text().splitlines()
    assert len(lines) == 1 and "DRY-RUN c08-infosd-demo submit: latest job j1 Failed" in lines[0]


def test_halt_and_completion_settle_the_run(tmp_path) -> None:
    other = {**TASK, "job_name": "c08-infosd-other"}
    client = FakeClient([job("j2", 10010, 40), job("j1", 10010, 50), job("k1", 10009, name=other["job_name"])])
    supervisor = make_supervisor(tmp_path, client, manifest=(TASK, other))
    assert supervisor.run_cycle(NOW) == (True, True)
    assert client.submitted == []
    saved = sup.load_state(tmp_path / "state.json")
    assert "crash loop" in saved[TASK["job_name"]]["halted"]
    assert saved[other["job_name"]]["complete"] == "latest job k1 Succeeded"
    assert "ALERT c08-infosd-demo halted" in (tmp_path / "supervisor.log").read_text()


def test_capacity_admits_in_manifest_order_and_deferral_is_not_a_failure(tmp_path) -> None:
    a, b, c = ({**TASK, "job_name": f"c08-infosd-{key}"} for key in "abc")
    client = FakeClient(held=72)
    supervisor = make_supervisor(tmp_path, client, manifest=(a, b, c), policy=CAPPED)
    assert supervisor.run_cycle(NOW) == (True, False)
    assert client.submitted == [a["job_name"], b["job_name"]]

    client.jobs, client.held = [job("a1", 10003, name=a["job_name"]), job("b1", 10003, name=b["job_name"])], 88
    for cycle in range(1, CAPPED.max_resubmits + 3):
        assert supervisor.run_cycle(NOW + 300 * cycle) == (True, False)
    assert len(client.submitted) == 2
    assert sup.load_state(tmp_path / "state.json")[c["job_name"]] == sup.new_task_state()

    client.held = 80
    supervisor.run_cycle(NOW + 3000)
    assert client.submitted[2:] == [c["job_name"]]
    log = (tmp_path / "supervisor.log").read_text()
    assert log.count(f"{c['job_name']} deferred: no job with this name; waiting until 8 more GPUs fit under the 88-GPU cap") == 1
    assert f"{c['job_name']} submit #1 (no job with this name; admitted with 80 of 88 GPUs held)" in log


def write_cap(path, cap: int, written: float) -> None:
    path.write_text(json.dumps({"cap": cap, "cycle_sec": 60.0, "step_sec": 900.0, "written_at": written}))


def test_cap_file_moves_the_cap_without_a_restart(tmp_path) -> None:
    a, b = ({**TASK, "job_name": f"c08-infosd-{key}"} for key in "ab")
    cap_file = tmp_path / "cap.json"
    write_cap(cap_file, 8, NOW)
    client = FakeClient(held=0)
    supervisor = make_supervisor(tmp_path, client, manifest=(a, b), policy=sup.Policy(max_resubmits=3, max_active_gpus=96, cap_file=cap_file))
    supervisor.run_cycle(NOW)
    assert client.submitted == [a["job_name"]]
    client.jobs, client.held = [job("a1", 10003, name=a["job_name"])], 8
    write_cap(cap_file, 16, NOW + 180)
    supervisor.run_cycle(NOW + 300)
    assert client.submitted == [a["job_name"], b["job_name"]]
    assert "cap 16 GPUs from cap.json" in (tmp_path / "supervisor.log").read_text()


def test_stale_cap_file_climbs_one_step_per_step_sec_to_the_ceiling(tmp_path) -> None:
    cap_file = tmp_path / "cap.json"
    write_cap(cap_file, 8, NOW)
    supervisor = make_supervisor(tmp_path, FakeClient(), policy=sup.Policy(max_resubmits=3, max_active_gpus=48, cap_file=cap_file))
    assert supervisor.current_cap(NOW + 60) == 8
    assert supervisor.current_cap(NOW + 179) == 8  # within three missed cycles: still the controller's cap
    assert supervisor.current_cap(NOW + 600) == 8  # gone, but no step yet
    assert [supervisor.current_cap(NOW + 179 + 900 * k) for k in (1, 2, 3, 4)] == [16, 32, 48, 48]  # from the last fresh read
    supervisor.cooldown_until = NOW + 99_999
    assert supervisor.current_cap(NOW + 99_000) == 48
    write_cap(cap_file, 8, NOW + 100_000)
    assert supervisor.current_cap(NOW + 100_010) == 8  # a returning controller takes over at once


def test_cap_file_unreadable_from_the_start_fails(tmp_path) -> None:
    supervisor = make_supervisor(tmp_path, FakeClient(), policy=sup.Policy(max_active_gpus=96, cap_file=tmp_path / "missing.json"))
    with pytest.raises(RuntimeError, match="no cap was ever read"):
        supervisor.current_cap(NOW)


def test_undeterminable_pool_gpu_count_fails_closed(tmp_path) -> None:
    client = FakeClient()
    supervisor = make_supervisor(tmp_path, client, policy=CAPPED)
    assert supervisor.run_cycle(NOW) == (False, False)
    assert client.submitted == []
    assert "ERROR active GPU count: pool job 'c08-eval' has no usable GPU count" in (tmp_path / "supervisor.log").read_text()


def test_eviction_on_arrival_pauses_every_submit_until_the_cooldown_ends(tmp_path) -> None:
    other = {**TASK, "job_name": "c08-infosd-other"}
    client = FakeClient([job("j2", 10010, 40), job("j1", 10010, 50)], markers={})
    supervisor = make_supervisor(tmp_path, client, manifest=(MARKED, other))
    assert supervisor.run_cycle(NOW) == (True, False)
    supervisor.run_cycle(NOW + 600)
    assert client.submitted == [] and client.marker_reads == 1
    supervisor.run_cycle(NOW + POLICY.eviction_cooldown_sec)
    assert client.submitted == [MARKED["job_name"], other["job_name"]]
    log = (tmp_path / "supervisor.log").read_text()
    assert log.count("killed within 300s of start; no submits meanwhile") == 1
    assert log.count("eviction cool-down over; admission resumed") == 1
    assert "c08-infosd-demo submit #1 (latest job j2 Failed (killed))" in log and "ALERT" not in log


def test_unreadable_exit_marker_leaves_the_task_undecided(tmp_path) -> None:
    client = FakeClient([job("j2", 10010, 40), job("j1", 10010, 50)])
    supervisor = make_supervisor(tmp_path, client, manifest=(MARKED,))
    assert supervisor.run_cycle(NOW) == (False, False)
    assert client.submitted == [] and not supervisor.state[MARKED["job_name"]]["halted"]
    log = (tmp_path / "supervisor.log").read_text()
    assert "ERROR exit-marker check: cuihu ssh exited 255" in log
    assert "c08-infosd-demo skip: latest job j2 Failed; exit marker unavailable" in log


def test_invalid_manifest_is_logged_not_fatal(tmp_path) -> None:
    supervisor = make_supervisor(tmp_path, FakeClient(), manifest=({"job_name": "someone-else", "cmd": "x", "gpus": 8},))
    assert supervisor.run_cycle(NOW) == (False, False)
    assert "ERROR manifest" in (tmp_path / "supervisor.log").read_text()


def test_list_jobs_pages_dedupes_and_ignores_other_pools(monkeypatch) -> None:
    filler = [job(f"f{i}", 10009, name=f"c08-other-{i}") for i in range(98)]
    pages = [
        [job("j3", 10010, minute=3), {**job("x9", 10003, minute=9), "pool_id": "po-elsewhere"}, *filler],
        [job("j3", 10010, minute=3), job("j2", 10010, minute=2), *filler],
        [job("j1", 10010, minute=1)],
    ]
    offsets = []

    def fake_run(self, *args: str) -> str:
        assert args[:2] == ("api", "job/list")
        body = json.loads(args[2])
        assert body["pool_id_list"] == [sup.POOL_ID]
        offsets.append(body["offset"])
        return json.dumps({"code": 0, "data": {"job_info_list": pages[body["offset"] // sup.PAGE_SIZE]}})

    monkeypatch.setattr(sup.CuihuClient, "_run", fake_run)
    monkeypatch.setattr(sup.time, "sleep", lambda _: None)
    found = sup.CuihuClient().list_jobs({TASK["job_name"]})
    assert [j["job_id"] for j in found[TASK["job_name"]]] == ["j3", "j2"]
    assert offsets == [0, 100]


def test_active_gpus_counts_every_non_terminal_pool_job(monkeypatch) -> None:
    def gpu_job(job_id: str, status: int, gpus: int, workers: int = 1, name: str = "c08-eval", pool: str = sup.POOL_ID) -> dict:
        return {**job(job_id, status, name=name), "pool_id": pool, "spec_info": {"gpu_num": gpus}, "worker_num": workers}

    pages = [
        [
            gpu_job("j1", 10003, 8, name=TASK["job_name"]),
            gpu_job("e1", 10001, 4, workers=2),
            gpu_job("e2", 10006, 1),
            gpu_job("x1", 10003, 8, pool="po-elsewhere"),
            gpu_job("f1", 10010, 8),
        ],
        [{**gpu_job("e3", 10003, 8), "spec_info": None}],
    ]
    bodies = []

    def fake_run(self, *args: str) -> str:
        bodies.append(json.loads(args[2]))
        return json.dumps({"code": 0, "data": {"job_info_list": pages[len(bodies) - 1]}})

    monkeypatch.setattr(sup.CuihuClient, "_run", fake_run)
    client = sup.CuihuClient()
    assert client.active_gpus() == 17
    assert bodies[0]["status_list"] == sorted(sup.HOLDING_STATUSES)
    with pytest.raises(sup.ClusterError, match="no usable GPU count"):
        client.active_gpus()


def test_read_exit_markers_script_runs_in_bash(tmp_path, monkeypatch) -> None:
    running = {"state": "running", "started_at_utc": "2026-12-10T06:00:30Z"}
    (tmp_path / "running.json").write_text(json.dumps(running) + "\n")
    (tmp_path / "torn.json").write_text('{"state":')

    def local_bash(self, *args: str) -> str:
        assert args[:3] == ("ssh", "bash", "-lc")
        return subprocess.run(["bash", "-c", args[3]], capture_output=True, text=True, check=True).stdout

    monkeypatch.setattr(sup.CuihuClient, "_run", local_bash)
    paths = [str(tmp_path / name) for name in ("running.json", "torn.json", "missing.json")]
    assert sup.CuihuClient().read_exit_markers(paths) == {paths[0]: running, paths[1]: '{"state":', paths[2]: None}


def test_existing_paths_requires_an_answer_for_every_path(monkeypatch) -> None:
    replies = iter(["login banner\nINFOSD_DONE_PATH 1 0\nINFOSD_DONE_PATH 0 1\n", "INFOSD_DONE_PATH 1 0\n"])
    monkeypatch.setattr(sup.CuihuClient, "_run", lambda self, *args: next(replies))
    client = sup.CuihuClient()
    assert client.existing_paths(["/mnt/a b/done.json", "/mnt/missing"]) == {"/mnt/a b/done.json"}
    with pytest.raises(sup.ClusterError):
        client.existing_paths(["/mnt/a", "/mnt/b"])
