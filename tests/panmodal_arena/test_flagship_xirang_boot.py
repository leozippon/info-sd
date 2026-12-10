"""Xirang flagship boot: control files apply once per content; milestone checkpoints are uploaded once and verified."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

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
