"""Xirang flagship boot: control files apply once per content; milestone checkpoints are uploaded once and verified."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.xirang import boot_flagship  # noqa: E402


class _MemoryHub:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def read_bytes(self, rel: str) -> bytes | None:
        return self.files.get(rel)

    def upload(self, rel: str, body, size: int) -> None:
        data = body.read() if hasattr(body, "read") else bytes(body)
        assert len(data) == size
        self.files[rel] = data

    def sha256(self, rel: str) -> str:
        return hashlib.sha256(self.files[rel]).hexdigest()


def test_stop_file_left_on_shared_storage_is_not_reapplied_by_the_next_launch(tmp_path: Path) -> None:
    hub = _MemoryHub()
    control = "run/control"
    stop = boot_flagship.CONTROL_FILENAMES[1]
    hub.files[f"{control}/{stop}"] = b'{"reason": "pause"}'

    def _launch_pass() -> None:
        applied = json.loads(hub.read_bytes(f"{control}/{boot_flagship.APPLIED_CONTROL_FILENAME}") or b"{}")
        boot_flagship.control_pass(hub, control, tmp_path, applied)

    _launch_pass()
    assert (tmp_path / stop).is_file()
    (tmp_path / stop).unlink()  # the trainer consumes the stop file when it pauses

    _launch_pass()  # relaunch of the same run directory: the stale remote stop file must not pause it again
    assert not (tmp_path / stop).exists()

    hub.files[f"{control}/{stop}"] = b'{"reason": "second pause"}'
    _launch_pass()
    assert (tmp_path / stop).is_file()


def test_milestone_checkpoint_is_uploaded_once_and_verified_by_digest(tmp_path: Path) -> None:
    class _CorruptFirstHub(_MemoryHub):
        def __init__(self) -> None:
            super().__init__()
            self.ckpt_uploads = 0

        def upload(self, rel: str, body, size: int) -> None:
            super().upload(rel, body, size)
            if rel.endswith(".pt"):
                self.ckpt_uploads += 1
                if self.ckpt_uploads == 1:
                    self.files[rel] = b"x" + self.files[rel][1:]  # a transfer that corrupts the stored copy

    ckpt = tmp_path / "checkpoints" / "track_a_zero_leakage" / "ckpt_tok_025b.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"milestone weights" * 100)
    Path(f"{ckpt}.sha256").write_text(f"{hashlib.sha256(ckpt.read_bytes()).hexdigest()}  {ckpt.name}\n")
    hub, seen = _CorruptFirstHub(), {}
    for _ in range(3):
        boot_flagship.sync_pass(hub, tmp_path, "run", "*", [], seen)
    remote = "run/checkpoints/track_a_zero_leakage/ckpt_tok_025b.pt"
    assert hub.files[remote] == ckpt.read_bytes() and hub.ckpt_uploads == 2  # re-sent once after the mismatch
    log = [json.loads(line) for line in (tmp_path / "logs" / "milestone_uploads.jsonl").read_text().splitlines()]
    assert [r["verified"] for r in log] == [False, True]


def test_ingest_sidecar_gets_worker_count_cpu_list_and_job_name(tmp_path: Path) -> None:
    received = tmp_path / "received_args"

    class _Hub:
        def read_bytes(self, rel: str, timeout: float = 60.0) -> bytes:
            assert rel == boot_flagship.INGEST_SIDECAR_REL and timeout == boot_flagship.INGEST_SIDECAR_FETCH_LIMIT_SEC
            return f'echo "$@" > {received}.part && mv {received}.part {received}\n'.encode()

    boot_flagship.start_ingest_sidecar(_Hub(), "infosd-capacity-pilot-base")
    deadline = time.monotonic() + 10.0
    while not received.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert received.read_text().split() == [*boot_flagship.INGEST_SIDECAR_ARGS, "infosd-capacity-pilot-base"]


def test_ingest_sidecar_never_fails_or_delays_the_boot(monkeypatch) -> None:
    class _Missing:
        def read_bytes(self, rel: str, timeout: float = 60.0) -> None:
            return None

    class _Broken:
        def read_bytes(self, rel: str, timeout: float = 60.0) -> bytes:
            raise OSError("hub unreachable")

    class _Hanging:
        def read_bytes(self, rel: str, timeout: float = 60.0) -> bytes:
            time.sleep(5.0)
            return b"exit 1\n"

    monkeypatch.setattr(boot_flagship, "INGEST_SIDECAR_FETCH_LIMIT_SEC", 0.2)
    t0 = time.monotonic()
    for hub in (_Missing(), _Broken(), _Hanging()):
        boot_flagship.start_ingest_sidecar(hub, "infosd-flagship-shakedown")
    assert time.monotonic() - t0 < 2.0
