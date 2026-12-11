"""Replay of a logged Cuihu torchrun stop through the launcher's eviction classifier (`run_torchrun`), so that the
eviction class cannot silently widen: only a stop whose reported rank exits are all 143 and whose rank 0 printed its
preempted pass result, more than 300 s after the launcher started, may exit 75."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[2] / "scripts/prospective_validation/run_cuihu_prospective_spot_worker.sh"

# The demand_retrain_d stop of 2026-12-10 20:46Z, abridged: rank 0's preempted pass result, torchrun terminating the
# other ranks (four of them by force), and its failure summary.
STOP_LOG = """\
{
  "status": "preempted",
  "exit_code": 143,
  "preempted_run_id": "demand_blind_m8192_20m_seed20261229",
  "completed_run_ids": [
    "demand_blind_m8192_8m_seed20261209"
  ]
}
W1210 20:46:07.995000 267 torch/distributed/elastic/multiprocessing/api.py:900] Sending process 274 closing signal SIGTERM
W1210 20:46:37.998000 267 torch/distributed/elastic/multiprocessing/api.py:919] Unable to shutdown process 275 via 15, forcefully exiting via 9
E1210 20:46:40.233000 267 torch/distributed/elastic/multiprocessing/api.py:874] failed (exitcode: 143) local_rank: 7 (pid: 281) of binary: python
torch.distributed.elastic.multiprocessing.errors.ChildFailedError:
============================================================
run_prospective_demand_supply.py FAILED
------------------------------------------------------------
Failures:
  <NO_OTHER_FAILURES>
------------------------------------------------------------
Root Cause (first observed failure):
[0]:
  time      : 2026-12-10_20:46:07
  rank      : 7 (local_rank: 7)
  exitcode  : 143 (pid: 281)
  error_file: <N/A>
============================================================
"""
OTHER_FAILURE = """\
Failures:
[1]:
  time      : 2026-12-10_20:46:07
  rank      : 2 (local_rank: 2)
  exitcode  : 1 (pid: 276)
  error_file: <N/A>
"""


def replay(tmp_path: Path, log_text: str, seconds: int) -> tuple[int, str, list[dict]]:
    """Run the launcher's run_torchrun with a torchrun stand-in that prints `log_text` and exits 1."""
    text = LAUNCHER.read_text(encoding="utf-8")
    functions = text[text.index("# run_child <command>...") : text.index("# A worker makes one pass")]
    (tmp_path / "functions.sh").write_text(functions, encoding="utf-8")
    (tmp_path / "section.log").write_text(log_text, encoding="utf-8")
    fake = tmp_path / "torchrun"
    fake.write_text(f"#!/bin/bash\ncat '{tmp_path}/section.log'\nexit 1\n", encoding="utf-8")
    fake.chmod(0o755)
    script = f"""set -uo pipefail
TASK_KEY=demo; NGPUS=8; MASTER_PORT=29500; PREEMPTED=0; CHILD_PID=""
RUN_LOG='{tmp_path}/run.log'; LOG_DIR='{tmp_path}/logs'; PYTHON_BIN='{sys.executable}'; TORCHRUN_BIN='{fake}'
echo 'earlier attempt: exitcode  : 1' > "$RUN_LOG"
source '{tmp_path}/functions.sh'
SECONDS={seconds}
run_torchrun worker.py
echo "returned $?"
"""
    proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
    stops = tmp_path / "logs/signal_stops/demo.jsonl"
    records = [json.loads(line) for line in stops.read_text().splitlines()] if stops.exists() else []
    return proc.returncode, proc.stdout, records


def test_logged_preemption_is_an_eviction(tmp_path: Path) -> None:
    rc, _, records = replay(tmp_path, STOP_LOG, seconds=400)
    assert rc == 75
    assert len(records) == 1 and records[0]["launcher_seconds"] >= 400
    assert records[0] == {**records[0], "task_key": "demo", "recorded_as": "eviction", "rank_exit_codes": [143, 143],
                          "checkpointed": True, "preempted_run_id": "demand_blind_m8192_20m_seed20261229"}


@pytest.mark.parametrize(
    ("log_text", "seconds", "recorded_as"),
    [
        (STOP_LOG, 100, "crash"),  # inside the supervisor's crash-loop window
        (STOP_LOG.replace('"status": "preempted"', '"status": "failed"'), 400, "crash"),  # no checkpoint report
        (STOP_LOG.replace("exitcode: 143", "exitcode: 1").replace("exitcode  : 143", "exitcode  : 1"), 400, None),
        (STOP_LOG.replace("exitcode: 143", "exitcode: -9").replace("exitcode  : 143", "exitcode  : -9"), 400, None),
        (STOP_LOG.replace("Failures:\n  <NO_OTHER_FAILURES>\n", OTHER_FAILURE), 400, None),  # another rank faulted
    ],
    ids=["within-300s", "no-preempted-report", "fault", "oom-kill", "other-rank-fault"],
)
def test_other_stops_stay_crashes(tmp_path: Path, log_text: str, seconds: int, recorded_as: str | None) -> None:
    rc, stdout, records = replay(tmp_path, log_text, seconds)
    assert rc == 0 and stdout.strip().endswith("returned 1")
    assert [r["recorded_as"] for r in records] == ([recorded_as] if recorded_as else [])
