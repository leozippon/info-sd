"""Xirang flagship boot: control files apply once per content; milestone checkpoints are uploaded once and verified;
epoch shards are staged file by file, verified against the index, freed when the plan drops them and relayed."""
from __future__ import annotations

import hashlib
import http.server
import json
from pathlib import Path
import sys
import threading
import time
import urllib.error

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.xirang import boot_flagship  # noqa: E402
from scripts.panmodal_arena.xirang import stage_epoch_shards as stager  # noqa: E402

# Stand-in for the index contract (per-file sizes and digests in each entry, `verify_staged_shard`) until it lands
TRAINING_FILES = ("offsets.bin", "tokens.bin")


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _write_shard(source_root: Path, rel: str, fill: bytes) -> dict:
    """A sealed shard on the source, with one file training does not read; return its index entry."""
    d = source_root / rel
    d.mkdir(parents=True)
    files = {"tokens.bin": fill * 4096, "offsets.bin": fill[:1] * 64, "source_cluster_ids.bin": b"\x07" * 32}
    for name, body in files.items():
        (d / name).write_bytes(body)
    manifest = json.dumps({"shard_id": d.name, "files": {n: {"sha256": _sha(b)} for n, b in files.items()}}).encode()
    (d / stager.MANIFEST_FILENAME).write_bytes(manifest)
    (d / stager.MANIFEST_SIDECAR_FILENAME).write_text(f"{_sha(manifest)}  {stager.MANIFEST_FILENAME}\n")
    return {"rel_path": rel, "manifest_sha256": _sha(manifest),
            "training_files": {n: {"size_bytes": len(files[n]), "sha256": _sha(files[n])} for n in TRAINING_FILES}}


def _verify_staged_shard(entry: dict, root: Path) -> None:
    d = root / entry["rel_path"]
    if {p.name for p in d.iterdir()} != {stager.MANIFEST_FILENAME, stager.MANIFEST_SIDECAR_FILENAME, *TRAINING_FILES}:
        raise RuntimeError(f"unexpected files in {d}")
    if (d / stager.MANIFEST_SIDECAR_FILENAME).read_text().split()[0] != entry["manifest_sha256"]:
        raise RuntimeError(f"manifest sidecar of {d} disagrees with the index")


class _LocalSource:
    """A directory standing in for the hub; records every file opened."""

    def __init__(self, root: Path) -> None:
        self.root, self.opened = root, []

    def __call__(self, rel: str):
        self.opened.append(rel)
        return (self.root / rel).open("rb")


def test_a_tampered_shard_file_is_refused(tmp_path: Path) -> None:
    source = _LocalSource(tmp_path / "hub")
    entry = _write_shard(source.root, "seq_shards/a", b"ACDE")
    tokens = source.root / "seq_shards/a/tokens.bin"
    body = bytearray(tokens.read_bytes())
    body[100] ^= 1  # same size, one bit flipped
    tokens.write_bytes(bytes(body))
    shm = tmp_path / "shm"
    with pytest.raises(RuntimeError, match="does not match the corpus index"):
        stager.stage_planned_shards(source, [entry], shm, verify=_verify_staged_shard)
    staged = shm / "seq_shards/a"
    assert not (staged / "tokens.bin").exists() and not list(staged.glob(".*.part"))
    assert stager.read_ledger(shm) == {}


def test_rotation_frees_unplanned_shards_and_never_refetches_a_verified_one(tmp_path: Path) -> None:
    source = _LocalSource(tmp_path / "hub")
    a, b, c = (_write_shard(source.root, f"seq_shards/{n}", n.encode() * 3) for n in "abc")
    shm = tmp_path / "shm"
    first = stager.stage_planned_shards(source, [a, b], shm, verify=_verify_staged_shard)
    assert first["n_shards_fetched"] == 2 and first["bytes_verified"] == first["bytes_fetched"] > 0
    assert not (shm / "seq_shards/a/source_cluster_ids.bin").exists()  # only what training reads is staged

    source.opened.clear()
    second = stager.stage_planned_shards(source, [b, c], shm, verify=_verify_staged_shard)
    assert not (shm / "seq_shards/a").exists() and second["bytes_freed"] > 0
    assert source.opened and all(rel.startswith("seq_shards/c/") for rel in source.opened)
    assert [second[k] for k in ("n_shards_planned", "n_shards_fetched", "n_shards_kept", "n_shards_freed")] == [2, 1, 1, 1]
    assert sorted(stager.read_ledger(shm)) == ["seq_shards/b", "seq_shards/c"]


def test_peers_stage_verified_files_through_the_node0_relay(tmp_path: Path, monkeypatch) -> None:
    node0 = tmp_path / "node0"
    monkeypatch.setattr(boot_flagship, "SHM_ROOT", node0)
    hub = _LocalSource(tmp_path / "hub")
    entries = [_write_shard(hub.root, f"struct3d_shards/{n}", n.encode() * 5) for n in "xy"]
    stager.stage_planned_shards(hub, entries, node0 / "mc", verify=_verify_staged_shard)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), boot_flagship._RelayHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(boot_flagship, "RELAY_PORT", server.server_address[1])
    try:
        relay = boot_flagship.shard_source(None, {}, 1, "127.0.0.1")
        peer_mc = tmp_path / "node1" / "mc"
        record = stager.stage_planned_shards(relay, entries, peer_mc, verify=_verify_staged_shard)
        assert record["n_shards_fetched"] == 2
        for p in (node0 / "mc").rglob("*.bin"):
            assert (peer_mc / p.relative_to(node0 / "mc")).read_bytes() == p.read_bytes()
        with pytest.raises(urllib.error.HTTPError):  # nothing outside the node's staged tree is served
            relay("../../hub/struct3d_shards/x/tokens.bin")
    finally:
        server.shutdown()
        server.server_close()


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
