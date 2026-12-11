"""Xirang flagship boot: control files apply once per content; milestone checkpoints are uploaded once and verified;
epoch shards are staged file by file, verified against the index, freed when the plan drops them and relayed, and
the epoch loop moves on only past an epoch boundary."""
from __future__ import annotations

import hashlib
import http.server
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.error

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.xirang import boot_flagship  # noqa: E402
from scripts.panmodal_arena.xirang import check_index_family_declaration as decl_check  # noqa: E402
from scripts.panmodal_arena.xirang import bring_up_capacity_ladder as bringup  # noqa: E402
from scripts.panmodal_arena.xirang import compare_sharded_replicated_step_losses as equality  # noqa: E402
from scripts.panmodal_arena.xirang import launch_flagship_job  # noqa: E402
from scripts.panmodal_arena.xirang import stage_epoch_shards as stager  # noqa: E402
from src.infosd.panmodal_arena.epoch_shard_plan import EPOCH_BOUNDARY_FILENAME, EPOCH_BOUNDARY_SCHEMA  # noqa: E402
from src.infosd.panmodal_arena.megacorpus import SequenceMegacorpusShard  # noqa: E402
from tests.panmodal_arena.test_dual_track_index import _staging_corpus  # noqa: E402

TRACK = "track_a_zero_leakage"
SEED = 11
# Over the staging corpus (sequence shards ann, clu and dark, structure shards s3a and s3b of 64 residues): every
# sequence shard stays resident and the structure shards rotate, one per epoch
EPOCH_PLAN = {"staged_tokens": {"annotated_family": None, "source_cluster": None, "cluster_less": None, "structure": 30}}


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _corpus(tmp_path: Path) -> tuple[Path, dict[str, dict], bytes]:
    """The index tests' staging corpus, sealed shards under `<tmp>/mc`: its root, entries by shard name, index bytes."""
    root, doc, _ = _staging_corpus(tmp_path)
    by_name = {Path(e["rel_path"]).name: e for e in doc["seq_shards"] + doc["struct3d_shards"]}
    return root, by_name, json.dumps(doc).encode()


class _LocalSource:
    """A local directory as the staging source (the hub's shard root); records every file opened."""

    def __init__(self, root: Path) -> None:
        self.root, self.opened = root, []

    def __call__(self, rel: str):
        self.opened.append(rel)
        return (self.root / rel).open("rb")

    open_file = __call__


def _node(root: Path, rank: int, nnodes: int, hub, index: bytes, monkeypatch) -> boot_flagship.NodeContext:
    """A node context over `root` with the index staged, as `NodeContext.stage` leaves it (minus deps and threads).

    The hub is `<tmp>` read directly, so the spec's shard root is `mc`."""
    monkeypatch.setattr(boot_flagship, "SHM_ROOT", root)
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    spec = {"nnodes": nnodes, "track": TRACK, "run_dir": "run", "shard_root": "mc", "seed": SEED,
            "epoch_plan": EPOCH_PLAN}
    node = boot_flagship.NodeContext(hub, spec)
    node.index_path.parent.mkdir(parents=True)
    node.index_path.write_bytes(index)
    return node


def _trainer(node: boot_flagship.NodeContext, script: list[tuple[int, int | None, int | None]], seen: list[dict]):
    """Stand-in for torchrun: call k runs `script[k]` = (exit code, epoch of the checkpoint it seals or None, epoch it
    completes with a boundary file or None), after noting the port offset, the staged shards and the checkpoint."""
    steps = iter(script)

    def train(extra_args=None, *, port_offset: int = 0) -> int:
        rc, ckpt_epoch, completed = next(steps)
        ckpt = node.latest_ckpt
        seen.append({"port_offset": port_offset, "staged": sorted(stager.read_ledger(node.corpus_dir)),
                     "ckpt": ckpt.read_bytes() if ckpt.is_file() else None})
        if ckpt_epoch is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"data_stream_cursor": {"epoch": ckpt_epoch}, "written_in_round": port_offset}, ckpt)
            Path(f"{ckpt}.sha256").write_text(f"{_sha(ckpt.read_bytes())}  {ckpt.name}\n")
        if completed is not None:
            (node.out_dir / EPOCH_BOUNDARY_FILENAME).write_text(json.dumps({
                "schema": EPOCH_BOUNDARY_SCHEMA, "run_id": "flagship", "track": TRACK, "completed_epoch": completed,
                "next_epoch": completed + 1, "global_step": 10, "realized_tokens_seen": 1000,
                "milestone_checkpoint": "ckpt_tok_000b.pt", "milestone_checkpoint_sha256": "0" * 64,
                "written_utc": "2026-12-10T00:00:00Z"}))
        return rc

    return train


def _records(node: boot_flagship.NodeContext) -> list[dict]:
    return [json.loads(line) for line in node.staging_log_path.read_text().splitlines()]


@pytest.fixture
def epoch_loop(monkeypatch):
    """Fresh relay state and fast polling."""
    monkeypatch.setattr(boot_flagship._RelayHandler, "rounds", [])
    monkeypatch.setattr(boot_flagship._RelayHandler, "seen", set())
    monkeypatch.setattr(boot_flagship._RelayHandler, "staged", set())
    monkeypatch.setattr(boot_flagship, "RELAY_POLL_SEC", 0.02)
    monkeypatch.setattr(boot_flagship, "RELAY_WAIT_SEC", 20.0)
    monkeypatch.setattr(boot_flagship, "STOP_NOTICE_SEC", 20.0)


def test_a_tampered_shard_file_is_refused(tmp_path: Path) -> None:
    root, by_name, _ = _corpus(tmp_path)
    entry = by_name["s3a"]
    coords = root / entry["rel_path"] / "coords_ncaco.bin"
    raw = bytearray(coords.read_bytes())
    raw[7] ^= 0xFF  # same size, one byte changed
    coords.write_bytes(bytes(raw))
    shm = tmp_path / "shm"
    with pytest.raises(RuntimeError, match="coords_ncaco.bin"):
        stager.stage_planned_shards(_LocalSource(root), [entry], shm)
    assert not (shm / entry["rel_path"]).exists() and stager.read_ledger(shm) == {}  # nothing unverified stays


def test_rotation_frees_unplanned_shards_and_never_refetches_a_verified_one(tmp_path: Path) -> None:
    root, by_name, _ = _corpus(tmp_path)
    ann, clu, dark = (by_name[n] for n in ("ann", "clu", "dark"))
    source, shm = _LocalSource(root), tmp_path / "shm"
    first = stager.stage_planned_shards(source, [ann, clu], shm)
    assert first["n_shards_fetched"] == 2 and first["bytes_verified"] == first["bytes_fetched"] > 0
    assert not (shm / ann["rel_path"] / "seq_hash64.bin").exists()  # only what training reads is staged

    source.opened.clear()
    second = stager.stage_planned_shards(source, [clu, dark], shm)
    assert not (shm / ann["rel_path"]).exists() and second["bytes_freed"] > 0
    assert source.opened and all(rel.startswith(f"{dark['rel_path']}/") for rel in source.opened)
    assert [second[k] for k in ("n_shards_planned", "n_shards_fetched", "n_shards_kept", "n_shards_freed")] == [2, 1, 1, 1]
    assert sorted(stager.read_ledger(shm)) == sorted([clu["rel_path"], dark["rel_path"]])
    assert SequenceMegacorpusShard(shm / dark["rel_path"]).n_sequences == 2  # the trainer's reader opens it


def test_peers_stage_verified_files_through_the_node0_relay(tmp_path: Path, monkeypatch) -> None:
    root, by_name, _ = _corpus(tmp_path)
    entries = [by_name["s3a"], by_name["s3b"]]
    node0 = tmp_path / "node0"
    monkeypatch.setattr(boot_flagship, "SHM_ROOT", node0)
    stager.stage_planned_shards(_LocalSource(root), entries, node0 / "mc")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), boot_flagship._RelayHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(boot_flagship, "RELAY_PORT", server.server_address[1])
    try:
        relay = boot_flagship.shard_source(None, {}, 1, "127.0.0.1")
        peer_mc = tmp_path / "node1" / "mc"
        record = stager.stage_planned_shards(relay, entries, peer_mc)
        assert record["n_shards_fetched"] == 2
        for p in (node0 / "mc").rglob("*.bin"):
            assert (peer_mc / p.relative_to(node0 / "mc")).read_bytes() == p.read_bytes()
        with pytest.raises(urllib.error.HTTPError):  # nothing outside the node's staged tree is served
            relay(f"../../mc/{entries[0]['rel_path']}/coords_ncaco.bin")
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


def test_no_ingestion_sidecar_runs_unless_a_job_asks_for_one() -> None:
    """The default after a sidecar fleet overran a GPU pod's training reserve in /dev/shm by up to 24 GiB.

    Its free-space guard is evaluated when a shard is published, so nothing bounds consumption between
    publishes, and a flagship node holds its checkpoints and resident corpus shards in that same filesystem.
    A spec that simply omits the key must therefore get no sidecar.
    """
    assert boot_flagship.ingest_sidecar_args({"gpus_per_node": 8}, 0) is None
    assert boot_flagship.ingest_sidecar_args({}, 3) is None
    assert boot_flagship.ingest_sidecar_args({"gpus_per_node": 8, "ingest_sidecar": False}, 1) is None


def test_ingest_sidecar_asks_for_fewer_workers_on_the_node_that_holds_the_checkpoints() -> None:
    # Node 0 shares its /dev/shm with the run's checkpoints, so it asks for 8 where a peer asks for the full 20
    on = {"gpus_per_node": 8, "ingest_sidecar": True}
    assert boot_flagship.ingest_sidecar_args(on, 0) == ("8", "16-95")
    assert boot_flagship.ingest_sidecar_args(on, 1) == ("20", "16-95")
    assert boot_flagship.ingest_sidecar_args(on, 6) == ("20", "16-95")
    assert boot_flagship.ingest_sidecar_args({"gpus_per_node": 4, "ingest_sidecar": True}, 0) == ("8", "16-47")
    assert boot_flagship.ingest_sidecar_args({"ingest_sidecar": True}, 3) == ("20", "16-95")


def test_the_family_declaration_check_names_a_missing_path_instead_of_raising() -> None:
    """It is run against a hand-typed path at the seal, where a traceback buries which path was wrong."""
    assert decl_check.main(["check_index_family_declaration.py", "/nonexistent/track_a_index.json"]) == 2


def test_the_family_declaration_check_answers_help_rather_than_reading_it_as_a_filename() -> None:
    assert decl_check.main(["check_index_family_declaration.py", "--help"]) == 0
    assert decl_check.main(["check_index_family_declaration.py"]) == 2


def test_the_family_declaration_check_finds_before_boot_what_the_dataset_would_refuse() -> None:
    # The dataset refuses a disagreeing index minutes into a boot; this is the same comparison on the document alone
    doc = {
        "seq_shards": [
            {"shard_id": "a", "source_tag": "uniref50", "family_ids_layer1": True},
            {"shard_id": "b", "source_tag": "omg_prot50_part3", "family_ids_layer1": False},
        ]
    }
    bad, layer1, other = decl_check.check_index_document(doc)
    assert bad == []
    assert any("uniref50" in line for line in layer1)
    assert any("omg_prot50_part3" in line for line in other)

    doc["seq_shards"][1]["family_ids_layer1"] = True  # the index claims OMG's assembly prefixes are families
    bad, _, _ = decl_check.check_index_document(doc)
    assert len(bad) == 1 and "omg_prot50_part3" in bad[0]

    # An index predating the declaration records nothing, which is reported rather than passed over in silence
    bare, layer1_bare, _ = decl_check.check_index_document(
        {"seq_shards": [{"shard_id": "c", "source_tag": "uniref90_stream"}]}
    )
    assert bare == []
    assert any("no declaration recorded" in line for line in layer1_bare)


def test_the_capacity_ladder_specs_differ_only_in_scale() -> None:
    """The three rungs are a controlled comparison, so nothing but the size may differ between them.

    The ladder exists to measure whether marginal reusable gain turns over with capacity. Any second
    difference between rungs -- index, objective, schedule, evaluation cadence, seed, sharding -- is
    indistinguishable in the result from the capacity effect being looked for, so the rungs are pinned
    against each other here rather than trusted to stay in step by hand.
    """
    root = Path(__file__).resolve().parents[2] / "scripts" / "panmodal_arena" / "xirang"
    specs = {
        name: json.loads((root / f"capacity_ladder_{name}_launch_spec.json").read_text(encoding="utf-8"))
        for name in ("half", "unit", "double")
    }
    tiers = {"half": "500m_iso_active", "unit": "1000m_iso_active", "double": "2000m_iso_active"}

    for name, spec in specs.items():
        args = spec["trainer_args"]
        assert args[args.index("--scale-tier") + 1] == tiers[name]
        assert args[args.index("--run-id") + 1] == f"capacity_ladder_{name}"
        assert spec["run_dir"] == f"s3_5_panmodal_flagship/capacity_ladder/{name}"
        # Resident throughout: no rotation, so no epoch boundary can fall differently between rungs.
        assert all(v is None for v in spec["epoch_plan"]["staged_tokens"].values())
        assert all(v is None for v in spec["epoch_plan"]["sequence_token_budgets"].values())

    # Everything else is identical, compared as whole objects rather than field by field so that a key
    # added to one spec and not the others fails here instead of being discovered in the readouts.
    def without_scale(spec: dict) -> dict:
        rest = {k: v for k, v in spec.items() if k not in ("run_dir", "trainer_args")}
        args = list(spec["trainer_args"])
        for flag in ("--scale-tier", "--run-id"):
            i = args.index(flag)
            del args[i : i + 2]
        rest["trainer_args"] = args
        return rest

    stripped = [without_scale(s) for s in specs.values()]
    assert stripped[0] == stripped[1] == stripped[2]

    # The sharding flags are unresolved, and the launcher refuses a spec that still carries a placeholder,
    # so none of these can reach the queue until the sharded path exists and is named.
    for spec in specs.values():
        with pytest.raises(SystemExit, match="placeholders"):
            launch_flagship_job.validate_spec(spec)


def test_a_component_label_that_contradicts_the_family_rule_is_refused() -> None:
    """A source labelled `annotated_family` whose ids the rule reads as absent cannot supply that budget.

    Current code cannot write that label: `_sampling_components_by_tag` counts a source's annotated sequences
    only where the rule calls its ids Layer-1 families. An older index can, and the provisional staging index
    does, so a budget derived from the label would name tokens the sampler classifies as family-less.
    """
    contradiction = {
        "seq_shards": [
            {"shard_id": "a", "source_tag": "uniref50", "sampling_component": "cluster_less"},
            {"shard_id": "b", "source_tag": "s3_4_expanded_seed", "sampling_component": "annotated_family"},
        ]
    }
    bad, _, _ = decl_check.check_index_document(contradiction)
    assert len(bad) == 1
    assert "s3_4_expanded_seed" in bad[0] and "annotated_family" in bad[0]

    # The label is read from the composition block as well, which is where the epoch-plan reader takes it from.
    from_composition = {
        "seq_shards": [{"shard_id": "a", "source_tag": "s3_4_expanded_seed", "family_ids_layer1": False}],
        "composition": {
            "by_source_tag": {"sequences": {"s3_4_expanded_seed": {"sampling_component": "annotated_family"}}}
        },
    }
    bad_comp, _, _ = decl_check.check_index_document(from_composition)
    assert len(bad_comp) == 1 and "s3_4_expanded_seed" in bad_comp[0]

    # The asymmetry is deliberate: a Layer-1 source labelled `cluster_less` is ordinary, not a contradiction.
    # Most UniRef sequences carry no family at all, so the source's ids are Layer-1 while the source is dark.
    ordinary = {
        "seq_shards": [
            {"shard_id": "a", "source_tag": "uniref90_stream", "sampling_component": "cluster_less",
             "family_ids_layer1": True},
            {"shard_id": "b", "source_tag": "s3_4_expanded_seed", "sampling_component": "cluster_less",
             "family_ids_layer1": False},
        ]
    }
    assert decl_check.check_index_document(ordinary)[0] == []


def test_a_job_that_keeps_its_cores_for_training_asks_for_no_ingestion_sidecar() -> None:
    # The flagship trades the sidecar's ingestion for its own step-time tail, and says so per job in its launch spec
    for rank in (0, 1, 6):
        assert boot_flagship.ingest_sidecar_args({"gpus_per_node": 8, "ingest_sidecar": False}, rank) is None
    assert boot_flagship.ingest_sidecar_args({"gpus_per_node": 8, "ingest_sidecar": True}, 1) == ("20", "16-95")


def test_ingest_sidecar_gets_its_arguments_and_the_telemetry_counts_its_workers(tmp_path: Path) -> None:
    received = tmp_path / "received_args"

    class _Hub:
        def read_bytes(self, rel: str, timeout: float = 60.0) -> bytes:
            assert rel == boot_flagship.INGEST_SIDECAR_REL and timeout == boot_flagship.INGEST_SIDECAR_FETCH_LIMIT_SEC
            return (f'echo "$$ $@" > {received}\n'
                    f'exec {sys.executable} -c "import time; time.sleep(60)" megacorpus_ingest_worker.py\n').encode()

    record = tmp_path / "node0_ingest_sidecar.jsonl"
    workers_before = boot_flagship.count_ingest_workers()
    boot_flagship.start_ingest_sidecar(_Hub(), "infosd-capacity-pilot-base", ("8", "16-47"), record)
    deadline = time.monotonic() + 10.0
    while boot_flagship.count_ingest_workers() == workers_before and time.monotonic() < deadline:
        time.sleep(0.05)
    pid, *args = received.read_text().split()
    try:
        assert args == ["8", "16-47", "infosd-capacity-pilot-base"]
        assert [json.loads(line)["event"] for line in record.read_text().splitlines()] == ["launcher_started"]
        # A worker is a Python process whose command line names the worker script
        assert boot_flagship.count_ingest_workers() == workers_before + 1
    finally:
        os.kill(int(pid), signal.SIGTERM)


def _sidecar_events(record: Path, wait_for: str) -> list[str]:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        events = [json.loads(line)["event"] for line in record.read_text().splitlines()] if record.exists() else []
        if wait_for in events:
            return events
        time.sleep(0.05)
    raise AssertionError(f"no {wait_for!r} in {record.name}")


def test_ingest_sidecar_never_fails_or_delays_the_boot_and_retries_a_busy_hub(tmp_path: Path, monkeypatch) -> None:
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

    class _BusyAtBoot:
        calls = 0

        def read_bytes(self, rel: str, timeout: float = 60.0) -> bytes:
            self.calls += 1
            if self.calls < 3:
                raise TimeoutError("timed out")
            return b"exit 0\n"

    monkeypatch.setattr(boot_flagship, "INGEST_SIDECAR_FETCH_LIMIT_SEC", 0.2)
    monkeypatch.setattr(boot_flagship, "INGEST_SIDECAR_RETRY_SEC", 0.5)
    hubs = {"missing": _Missing(), "broken": _Broken(), "hanging": _Hanging(), "busy": _BusyAtBoot()}
    t0 = time.monotonic()
    for name, hub in hubs.items():
        boot_flagship.start_ingest_sidecar(hub, "infosd-flagship-shakedown", ("20", "16-95"), tmp_path / f"{name}.jsonl")
    assert time.monotonic() - t0 < 2.0
    assert _sidecar_events(tmp_path / "missing.jsonl", "launcher_not_on_hub") == ["launcher_not_on_hub"]
    assert _sidecar_events(tmp_path / "busy.jsonl", "launcher_started") == [
        "launcher_start_failed", "launcher_start_failed", "launcher_started",
    ]
    time.sleep(1.2)  # past the retry window: a hub that stays unreachable is given up, with every attempt on record
    broken = [json.loads(line) for line in (tmp_path / "broken.jsonl").read_text().splitlines()]
    assert 2 <= len(broken) <= 5 and {(r["event"], r["error"]) for r in broken} == {("launcher_start_failed", "OSError")}


def test_both_nodes_advance_on_the_boundary_file_only(tmp_path: Path, monkeypatch, epoch_loop) -> None:
    _, by_name, index = _corpus(tmp_path)
    hub = _LocalSource(tmp_path)
    peer = _node(tmp_path / "node1", 1, 2, None, index, monkeypatch)
    lead = _node(tmp_path / "node0", 0, 2, hub, index, monkeypatch)  # SHM_ROOT stays node 0's: the relay serves it
    lead_seen, peer_seen = [], []
    # Epoch 0 ends at a boundary (checkpoint cursor at epoch 1); epoch 1 is paused: exit 0 without a new boundary
    lead.train = _trainer(lead, [(0, 1, 0), (0, 1, None)], lead_seen)
    peer.train = _trainer(peer, [(0, None, None), (0, None, None)], peer_seen)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), boot_flagship._RelayHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(boot_flagship, "RELAY_PORT", server.server_address[1])
    outcome: dict[str, object] = {}

    def run_lead() -> None:
        try:
            outcome["lead"] = boot_flagship.lead_epochs(lead)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion below
            outcome["lead"] = exc

    lead_thread = threading.Thread(target=run_lead)
    lead_thread.start()
    try:
        outcome["peer"] = boot_flagship.follow_epochs(peer)
    finally:
        lead_thread.join(30)
        server.shutdown()
        server.server_close()
    assert outcome == {"lead": 0, "peer": 0}

    lead_recs, peer_recs = _records(lead), _records(peer)
    assert [r["epoch"] for r in lead_recs] == [r["epoch"] for r in peer_recs] == [0, 1]
    assert [r["plan_sha256"] for r in lead_recs] == [r["plan_sha256"] for r in peer_recs]
    assert [r["source"] for r in lead_recs + peer_recs] == ["hub", "hub", "relay", "relay"]
    rotation = [lead_recs[1][k] for k in ("n_shards_planned", "n_shards_fetched", "n_shards_kept", "n_shards_freed")]
    assert rotation == [4, 1, 3, 1]  # the sequence shards stay; the structure shard is replaced
    for seen in (lead_seen, peer_seen):
        assert [s["port_offset"] for s in seen] == [0, 1]
        assert seen[0]["staged"] != seen[1]["staged"] and by_name["ann"]["rel_path"] in seen[1]["staged"]
    assert [s["staged"] for s in peer_seen] == [s["staged"] for s in lead_seen]
    # The peer starts epoch 1 from node 0's checkpoint sealed at the boundary
    assert peer_seen[0]["ckpt"] is None and peer_seen[1]["ckpt"] == lead_seen[1]["ckpt"] is not None


def test_a_restarted_job_restages_the_interrupted_epoch(tmp_path: Path, monkeypatch, epoch_loop) -> None:
    _, _, index = _corpus(tmp_path)
    hub = _LocalSource(tmp_path)
    first = _node(tmp_path / "first_job", 0, 1, hub, index, monkeypatch)
    # Epoch 0 ends at a boundary; the trainer fails in epoch 1 after sealing a checkpoint there
    first.train = _trainer(first, [(0, 1, 0), (1, 1, None)], [])
    assert boot_flagship.lead_epochs(first) == 1  # a failure ends the job and does not advance the epoch

    monkeypatch.setattr(boot_flagship._RelayHandler, "rounds", [])  # a new job, a new boot
    second = _node(tmp_path / "second_job", 0, 1, hub, index, monkeypatch)
    second.latest_ckpt.parent.mkdir(parents=True)
    for name in (first.latest_ckpt.name, f"{first.latest_ckpt.name}.sha256"):  # the hydrated resume checkpoint
        (second.latest_ckpt.parent / name).write_bytes((first.latest_ckpt.parent / name).read_bytes())
    seen: list[dict] = []
    second.train = _trainer(second, [(0, None, None)], seen)
    assert boot_flagship.lead_epochs(second) == 0

    (interrupted,) = [r for r in _records(first) if r["epoch"] == 1]
    (restaged,) = _records(second)
    assert restaged["epoch"] == 1 and restaged["plan_sha256"] == interrupted["plan_sha256"]
    assert restaged["n_shards_fetched"] == restaged["n_shards_planned"] == 4
    assert seen[0]["staged"] == sorted(stager.read_ledger(first.corpus_dir))


GOOD_EQUALITY_RECEIPT = {
    "schema": bringup.EQUALITY_RECEIPT_SCHEMA,
    "rung": "unit",
    "training_git_commit": "a" * 40,
    "world_size": 16,
    "seed": 20261211,
    "n_steps_compared": 32,
    "max_abs_loss_difference_sharded_vs_replicated": 4e-7,
    "max_abs_loss_difference_replicated_vs_replicated": 2e-7,
    "sharding_flags_declared": ["--shard-optimizer-state", "--shard-degree", "8"],
    "configurations_differ_only_in_sharding": True,
}
DECLARED_FLAGS = ["--shard-optimizer-state", "--shard-degree", "8"]


def test_the_quota_is_parsed_from_its_line_and_its_absence_is_not_an_empty_queue() -> None:
    q = bringup.parse_quota("配额(used/total): GPU=24/64, CPU=468/768, RAM=3600/7680 GB")
    assert (q.gpu_used, q.gpu_total, q.cpu_used, q.cpu_total) == (24, 64, 468, 768)
    assert (q.gpu_free, q.cpu_free) == (40, 300)
    with pytest.raises(ValueError, match="no 'GPU="):
        bringup.parse_quota("tasks: none\n")


def test_the_pool_gate_names_the_shortfall_and_whether_ingestion_is_over_its_ceiling() -> None:
    fits = bringup.Quota(gpu_used=0, gpu_total=64, cpu_used=180, cpu_total=768)
    assert bringup.capacity_refusal(fits, nodes_per_rung=2, rungs=3, ingestion_ceiling=180) is None

    # Cores are the binding constraint before GPUs are: six nodes need 576 cores and only 568 are free here,
    # while all 64 GPUs are, so a gate written on GPUs alone would pass a pool that cannot take the ladder.
    tight = bringup.Quota(gpu_used=0, gpu_total=64, cpu_used=200, cpu_total=768)
    refusal = bringup.capacity_refusal(tight, nodes_per_rung=2, rungs=3, ingestion_ceiling=180)
    assert refusal is not None and "576 cores needed, 568 free" in refusal
    assert "20 above ingestion's 180-core ceiling" in refusal

    # At or below the ceiling the shortfall is real and not ingestion's to fix, and the message says so.
    held = bringup.Quota(gpu_used=16, gpu_total=64, cpu_used=180, cpu_total=768)
    refusal = bringup.capacity_refusal(held, nodes_per_rung=4, rungs=3, ingestion_ceiling=180)
    assert refusal is not None and "96 GPUs needed, 48 free" in refusal
    assert "at or below ingestion's 180-core ceiling" in refusal


def test_an_equality_receipt_licenses_a_sharded_run_only_on_every_count() -> None:
    kw = dict(bundle_commit="a" * 40, tolerance=1e-6, min_steps=20, sharding_flags=DECLARED_FLAGS)
    assert bringup.equality_refusal(GOOD_EQUALITY_RECEIPT, **kw) is None

    def altered(**changes: object) -> dict:
        return {**GOOD_EQUALITY_RECEIPT, **changes}

    cases = {
        "schema": altered(schema="something_else"),
        "it has to run at one of": altered(rung="double"),
        "built after it": altered(training_git_commit="b" * 40),
        "compared 4 steps": altered(n_steps_compared=4),
        "cannot be judged against the floor": altered(max_abs_loss_difference_replicated_vs_replicated=None),
        "no sharded-against-replicated": altered(max_abs_loss_difference_sharded_vs_replicated=None),
        "above the": altered(max_abs_loss_difference_sharded_vs_replicated=1e-3),
        # A receipt that only compared digests cannot say the configurations matched elsewhere, and under the
        # settled design their digests differ by construction, so the digest carries no information here.
        "does not record": altered(configurations_differ_only_in_sharding=None),
        "never compared": altered(sharding_flags_declared=["--fsdp"]),
    }
    for expected, doc in cases.items():
        refusal = bringup.equality_refusal(doc, **kw)
        assert refusal is not None, f"{expected!r} was accepted"
        assert expected in refusal, f"{refusal!r} does not mention {expected!r}"

    # The largest rung is exactly where the comparison is impossible, so a receipt claiming it ran there is
    # evidence of a misconfigured test rather than of equality.
    assert "double" not in bringup.EQUALITY_TEST_RUNGS


def test_rendering_fills_the_sharding_placeholder_once_and_refuses_a_second_pass() -> None:
    spec = {"run_dir": "x", "trainer_args": ["--arch-family", "f", bringup.SHARDING_PLACEHOLDER, "--seedless"]}
    rendered = bringup.render_spec(spec, ["--shard-optimizer-state", "--shard-degree", "8"])
    assert rendered["trainer_args"] == [
        "--arch-family", "f", "--shard-optimizer-state", "--shard-degree", "8", "--seedless",
    ]
    assert spec["trainer_args"][2] == bringup.SHARDING_PLACEHOLDER  # the template is not mutated
    with pytest.raises(ValueError, match="do not render it twice"):
        bringup.render_spec(rendered, ["--shard-optimizer-state"])


def test_every_committed_rung_template_is_renderable_by_the_bring_up() -> None:
    # The gate and the specs have to agree on the placeholder, or bring-up fails at the cluster rather than here.
    for rung in bringup.RUNGS:
        path = REPO_ROOT / bringup.SPEC_TEMPLATE.format(rung=rung)
        spec = json.loads(path.read_text(encoding="utf-8"))
        assert bringup.SHARDING_PLACEHOLDER in spec["trainer_args"], path
        rendered = bringup.render_spec(spec, ["--fsdp"])
        assert bringup.SHARDING_PLACEHOLDER not in rendered["trainer_args"]


def step_log(path: Path, losses: dict[int, float], **header: object) -> Path:
    """A step log in the trainer's own format: one segment header, then one record per step."""
    full = {
        "record": "segment_header", "run_id": "equality_test", "track": "track_a_zero_leakage",
        "arch_family": "isd_champion_moe_attnres_se3", "scale_tier": "1000m_iso_active",
        "git_commit": "c" * 40, "config_sha256": "d" * 64, "world_size": 16,
        "index_sha256": "e" * 64, "start_global_step": 0, **header,
    }
    lines = [json.dumps(full)]
    for step, loss in sorted(losses.items()):
        lines.append(json.dumps({
            "global_step": step, "realized_tokens_seen": step * 1_048_576, "loss_total": loss,
            "lr_multiplier": 1.0, "phase": "plateau",
        }))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_step_log_is_read_with_the_later_pass_winning_a_repeated_step(tmp_path: Path) -> None:
    path = step_log(tmp_path / "a.jsonl", {1: 3.0, 2: 2.5})
    # A resume appends a second segment that repeats steps; the pass that continued is the later one.
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"record": "segment_header", "git_commit": "f" * 40}) + "\n")
        fh.write(json.dumps({"global_step": 2, "loss_total": 2.25}) + "\n")
    header, losses = equality.read_step_log(path)
    assert header["git_commit"] == "c" * 40  # the first segment names the run
    assert losses == {1: 3.0, 2: 2.25}

    bare = tmp_path / "bare.jsonl"
    bare.write_text(json.dumps({"global_step": 1, "loss_total": 1.0}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no segment header"):
        equality.read_step_log(bare)
    header_only = tmp_path / "header.jsonl"
    header_only.write_text(json.dumps({"record": "segment_header", "git_commit": "c" * 40}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no step records"):
        equality.read_step_log(header_only)


def comparability_inputs(
    *, header_changes: dict | None = None, digests: dict | None = None, spec_changes: dict | None = None,
) -> tuple[dict[str, dict], dict[str, dict]]:
    base_header = {"git_commit": "c" * 40, "scale_tier": "1000m_iso_active", "world_size": 16,
                   "index_sha256": "e" * 64, "config_sha256": "d" * 64}
    headers = {
        "sharded": {**base_header, "config_sha256": "1" * 64, **(header_changes or {})},
        "replicated": dict(base_header),
        "replicated_repeat": dict(base_header),
    }
    if digests:
        for name, value in digests.items():
            headers[name]["config_sha256"] = value
    base_spec = {"nnodes": 2, "track": "track_a_zero_leakage", "seed": 20261211,
                 "index_dir": "idx", "shard_root": "root", "epoch_plan": {},
                 "trainer_args": ["--scale-tier", "1000m_iso_active", "--run-id", "replicated", "--eval-every-steps", "250"]}
    sharded_spec = {**base_spec, "run_dir": "runs/sharded",
                    "trainer_args": ["--scale-tier", "1000m_iso_active", "--run-id", "sharded",
                                     *DECLARED_FLAGS, "--eval-every-steps", "250"]}
    specs = {"sharded": {**sharded_spec, **(spec_changes or {})},
             "replicated": {**base_spec, "run_dir": "runs/replicated"}}
    return headers, specs


def test_runs_that_differ_in_more_than_sharding_are_refused() -> None:
    headers, specs = comparability_inputs()
    assert equality.comparability_refusal(headers, specs, DECLARED_FLAGS) is None

    for field, value in (("git_commit", "9" * 40), ("world_size", 8), ("index_sha256", "0" * 64)):
        h, s = comparability_inputs(header_changes={field: value})
        refusal = equality.comparability_refusal(h, s, DECLARED_FLAGS)
        assert refusal is not None and f"disagree on {field}" in refusal

    # The two replicated runs must be one configuration, or their difference is not a floor.
    h, s = comparability_inputs(digests={"replicated_repeat": "7" * 64})
    refusal = equality.comparability_refusal(h, s, DECLARED_FLAGS)
    assert refusal is not None and "rather than the floor one configuration repeats to" in refusal

    # The sharded run's digest must differ: the sharding configuration sits inside it so that a sharded
    # checkpoint can never be offered to a replicated run. An equal digest is that protection missing.
    h, s = comparability_inputs(digests={"sharded": "d" * 64})
    refusal = equality.comparability_refusal(h, s, DECLARED_FLAGS)
    assert refusal is not None and "not interchangeable on disk" in refusal

    # Every spec field outside the sharding flags is compared individually rather than through the digest,
    # which is the whole point: a digest difference is expected here and so carries no information.
    for key, value in (("seed", 777), ("index_dir", "other"), ("nnodes", 4), ("epoch_plan", {"x": 1})):
        h, s = comparability_inputs(spec_changes={key: value})
        refusal = equality.comparability_refusal(h, s, DECLARED_FLAGS)
        assert refusal is not None and f"disagree on {key!r}" in refusal

    # The trainer arguments must differ by exactly the declared tokens, in both directions.
    h, s = comparability_inputs()
    s["sharded"]["trainer_args"] = [*s["sharded"]["trainer_args"], "--online-slope-threshold", "-1"]
    refusal = equality.comparability_refusal(h, s, DECLARED_FLAGS)
    assert refusal is not None and "extra trainer arguments" in refusal

    h, s = comparability_inputs()
    s["replicated"]["trainer_args"] = [*s["replicated"]["trainer_args"], "--warmup-tokens", "1"]
    refusal = equality.comparability_refusal(h, s, DECLARED_FLAGS)
    assert refusal is not None and "the replicated run has trainer arguments the sharded run does not" in refusal

    # Declaring nothing leaves the two runs indistinguishable, which is not a sharding comparison.
    h, s = comparability_inputs()
    s["sharded"]["trainer_args"] = list(s["replicated"]["trainer_args"])
    assert equality.comparability_refusal(h, s, []) is not None

    # Run id and run dir are expected to differ and must not be read as configuration.
    h, s = comparability_inputs()
    s["sharded"]["run_dir"] = "runs/elsewhere"
    assert equality.comparability_refusal(h, s, DECLARED_FLAGS) is None

    # The largest rung is where the comparison is impossible, and an unknown tier is not a ladder run at all.
    for tier, expected in (("2000m_iso_active", "does not fit a single card"),
                           ("350m_iso_active", "belongs to no ladder rung")):
        h, s = comparability_inputs(header_changes={"scale_tier": tier})
        for name in h:
            h[name]["scale_tier"] = tier
        refusal = equality.comparability_refusal(h, s, DECLARED_FLAGS)
        assert refusal is not None and expected in refusal


def test_a_rung_is_named_by_the_committed_specs_and_not_by_a_second_table() -> None:
    assert bringup.rung_for_scale_tier("500m_iso_active") == "half"
    assert bringup.rung_for_scale_tier("1000m_iso_active") == "unit"
    assert bringup.rung_for_scale_tier("2000m_iso_active") == "double"
    assert bringup.rung_for_scale_tier("350m_iso_active") is None


def test_the_receipt_the_comparison_writes_is_the_receipt_the_bring_up_accepts(tmp_path: Path) -> None:
    """Producer and consumer agree, which is the one thing a pair of scripts like these gets wrong."""
    steps = range(1, 41)
    replicated = {s: 3.0 - 0.01 * s for s in steps}
    repeat = {s: v + (1e-8 if s % 3 == 0 else 0.0) for s, v in replicated.items()}
    sharded = {s: v + (4e-7 if s == 29 else 0.0) for s, v in replicated.items()}
    out = tmp_path / "equality.json"
    _, specs = comparability_inputs()
    for name in ("sharded", "replicated"):
        (tmp_path / f"{name}_spec.json").write_text(json.dumps(specs[name]), encoding="utf-8")
    flag_args = ["--sharding-flags", " ".join(DECLARED_FLAGS)]
    rc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/panmodal_arena/xirang/compare_sharded_replicated_step_losses.py"),
         "--sharded", str(step_log(tmp_path / "s.jsonl", sharded, config_sha256="1" * 64)),
         "--replicated", str(step_log(tmp_path / "r.jsonl", replicated)),
         "--replicated-repeat", str(step_log(tmp_path / "rr.jsonl", repeat)),
         "--sharded-spec", str(tmp_path / "sharded_spec.json"),
         "--replicated-spec", str(tmp_path / "replicated_spec.json"),
         *flag_args,
         "--out", str(out)],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert rc.returncode == 0, rc.stderr
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert (out.parent / (out.name + ".sha256")).exists()
    assert doc["rung"] == "unit" and doc["n_steps_compared"] == 40
    assert doc["max_abs_loss_difference_sharded_vs_replicated"] == pytest.approx(4e-7)
    assert doc["worst_step_sharded_vs_replicated"] == 29
    assert doc["max_abs_loss_difference_replicated_vs_replicated"] == pytest.approx(1e-8)

    # The gate accepts it at the commit the logs name, and refuses it at any other.
    kw = dict(tolerance=1e-6, min_steps=20, sharding_flags=DECLARED_FLAGS)
    assert bringup.equality_refusal(doc, bundle_commit="c" * 40, **kw) is None
    assert bringup.equality_refusal(doc, bundle_commit="9" * 40, **kw) is not None
    # And refuses it for a sharding configuration other than the one it tested, which is the ladder running
    # something that was never compared.
    assert bringup.equality_refusal(
        doc, bundle_commit="c" * 40, tolerance=1e-6, min_steps=20, sharding_flags=["--fsdp"]
    ) is not None
    # And refuses it under a tolerance tighter than what was measured, rather than rounding in its favour.
    tight = bringup.equality_refusal(doc, bundle_commit="c" * 40, tolerance=1e-8, min_steps=20,
                                     sharding_flags=DECLARED_FLAGS)
    assert tight is not None and "above the" in tight
