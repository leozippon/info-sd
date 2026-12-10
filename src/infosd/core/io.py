"""The one way a receipt reaches disk, and the one guard every persisted payload passes.

:func:`write_json_with_sha256` is the only receipt writer; :func:`write_json` is the same
write without the notation stamp and the sidecar (leases). The properties that matter:

**Atomic.** The file and its ``.sha256`` sidecar are each written to a temporary file in the
target directory, fsynced and renamed, and the directory entry is fsynced. A partial file
left by an interrupted write is indistinguishable from a complete one to a reader that only
checks the schema version.

**NaN-rejecting.** ``json.dump`` emits bare ``NaN`` and ``Infinity`` by default, which are
not JSON. Serialisation raises instead, before anything is written; a metric that can be
undefined must be emitted as an explicit ``None`` by its producer.

**Canonical and clean.** Receipts carry canonical InfoSD keys only (legacy keys are mapped by
:func:`stamp_infosd_primary_keys`; readers of old receipts use ``notation.load_infosd_json``),
and no transient cluster identifier (:data:`FORBIDDEN_INFRA_RE`).

The sidecar text is ``"<hex>  <basename>\n"``, the ``sha256sum`` format.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from .notation import stamp_infosd_primary_keys

# Transient cluster identifiers (head/worker hostnames, nodes, pools, jobs, pods, private IPs,
# hub hostnames, cluster user ids) must never be persisted in a receipt, a spec or a run id.
FORBIDDEN_INFRA_RE = re.compile(
    r"\b(?:"
    r"[a-z0-9_-]*master-\d+"
    r"|[a-z0-9_-]*worker-\d+"
    r"|node[-_]?\d*"
    r"|po-[a-z0-9]{8,}"
    r"|job-[a-z0-9]{8,}"
    r"|pod[-_][a-z0-9]{4,}"
    r"|h200[-_][a-z0-9]+"
    r"|l20[-_]vpn"
    r"|compute-tju-l20"
    r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|10036\d{3}"
    r")\b",
    re.IGNORECASE,
)


def assert_no_forbidden_infra_strings(obj: Any, *, label: str = "payload") -> None:
    """Raise if any string key or value in ``obj`` names a transient cluster identifier."""
    if isinstance(obj, str):
        match = FORBIDDEN_INFRA_RE.search(obj)
        if match is not None:
            raise ValueError(f"{label} contains forbidden cluster/pod identifier: {match.group(0)!r}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_no_forbidden_infra_strings(k, label=f"{label}.key")
            assert_no_forbidden_infra_strings(v, label=f"{label}[{k!r}]")
    elif isinstance(obj, (list, tuple, set)):
        for idx, item in enumerate(obj):
            assert_no_forbidden_infra_strings(item, label=f"{label}[{idx}]")


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 of a file, for artefact and checkpoint identity."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _atomic_write(path: Path, payload: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    temporary = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
        # The rename is a change to the directory; fsync it too so a power loss cannot
        # leave a directory that names the temporary or neither file.
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> str:
    """Write sorted, indented JSON atomically after the infra guard, raising on NaN or infinity; return its SHA-256."""
    target = Path(path)
    assert_no_forbidden_infra_strings(value, label=target.name)
    data = _json_bytes(value)
    _atomic_write(target, data)
    return hashlib.sha256(data).hexdigest()


def write_json_with_sha256(path: Path, payload: Any) -> str:
    """Write a receipt with canonical InfoSD keys plus its ``<name>.sha256`` sidecar; return the digest."""
    target = Path(path)
    digest = write_json(target, stamp_infosd_primary_keys(payload) if isinstance(payload, Mapping) else payload)
    _atomic_write(target.with_name(f"{target.name}.sha256"), f"{digest}  {target.name}\n".encode("utf-8"))
    return digest
