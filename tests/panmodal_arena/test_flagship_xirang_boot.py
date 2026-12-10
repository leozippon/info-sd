"""Operator control files of the Xirang flagship boot are applied once per content, across job launches."""
from __future__ import annotations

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

    def upload(self, rel: str, body: bytes, size: int) -> None:
        assert len(body) == size
        self.files[rel] = bytes(body)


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
