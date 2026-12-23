"""Resumable archive publishing and paired natural subsampling."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from .study import DENOVO_SHOWDOWN, INDEX, MOE_SWEEP, PILOT_WAVE, SINGLETON_CONTROL, cell_directory
from .trainer import valid_receipt
from ..core.io import _atomic_write, sha256_file, write_json


SEQUENCE_EVALUE_THRESHOLD = 1e-3


def strict_sequence_hit(pident, evalue, *, evalue_threshold=SEQUENCE_EVALUE_THRESHOLD):
    return pident >= 30.0 or evalue <= evalue_threshold


@contextmanager
def publish_path(destination):
    """Publish a complete file by same-directory rename."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    partial.unlink(missing_ok=True)
    try:
        yield partial
        with partial.open("rb") as stream:
            os.fsync(stream.fileno())
        partial.replace(path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        partial.unlink(missing_ok=True)


@contextmanager
def staging_lock(root, config):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".staging.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fingerprint = root / "staging_inputs.json"
        excluded = ("output_root", "checkpoint_root", "threads", "blind", "grid", "ignition_gate",
                    "global_rulebook_dial", "shallow_wide_triangle",
                    "early_spine", PILOT_WAVE, MOE_SWEEP, SINGLETON_CONTROL, "singleton_ar_reference", DENOVO_SHOWDOWN)
        settings = {k: v for k, v in config.items() if k not in excluded}
        if fingerprint.exists():
            old = {k: v for k, v in json.loads(fingerprint.read_text()).items() if k not in excluded}
            if old != settings:
                raise ValueError("Staging inputs or settings changed. Use a fresh data root.")
        else:
            write_json(fingerprint, settings)
        yield


def seal(path):
    _atomic_write(Path(f"{path}.sha256"), f"{sha256_file(path)}  {path.name}\n".encode())


def write_npz(path, **fields):
    with publish_path(path) as partial, partial.open("wb") as stream:
        np.savez(stream, **fields)


def write_archive(path, tokens, lengths, names, **extra):
    if valid_receipt(path):
        return
    labels, ids = np.unique(names, return_inverse=True)
    write_npz(
        path, tokens_flat=tokens, lengths=lengths, offsets=np.r_[0, lengths.cumsum(dtype=np.int64)],
        cluster_ids=ids.astype(np.int32), cluster_names=labels.astype(str), **extra,
    )
    seal(path)


def publish_cell(config, cell, seed_idx, inventory, d):
    name = cell["name"]
    key = str(seed_idx)
    if inventory.get(name, {}).get(key) != d:
        inventory.setdefault(name, {})[key] = d
        write_json(Path(config["data_root"]) / INDEX, inventory)


def cell_ready(config, cell, seed_idx, inventory):
    if str(seed_idx) not in inventory.get(cell["name"], {}):
        return False
    data = Path(config["data_root"]) / cell_directory(cell["name"], seed_idx)
    paths = ["train", *(f"holdout_{tier}_set{i}" for tier in ("H", "F") for i in range(3))]
    if not all((data / f"{name}.npz.sha256").is_file() and (data / f"{name}.npz").is_file() for name in paths):
        raise ValueError(f"Published archive missing for {data.name}, seed {seed_idx}")
    return True


def linked_archive(source, destination):
    """Share immutable fold archives within the same shared filesystem."""
    if not destination.is_file() or not source.samefile(destination):
        with publish_path(destination) as partial:
            os.link(source, partial)
    checksum = Path(f"{destination}.sha256")
    content = Path(f"{source}.sha256").read_bytes().split()[0] + f"  {destination.name}\n".encode()
    if not checksum.is_file() or checksum.read_bytes() != content:
        _atomic_write(checksum, content)


def group_rows(ids, labels):
    if len(ids):
        ordered = ids[np.argsort(labels[ids], kind="stable")]
        cuts = np.flatnonzero(np.diff(labels[ordered])) + 1
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(ordered)], strict=True):
            yield int(labels[ordered[a]]), ordered[a:b]


def sampled_grid(config, cells, families, seed_idx, *, unstageable_cells=None):
    """Use independent random priorities per seed and preserve prefixes within each axis."""
    if not cells:
        return
    rng = np.random.default_rng([config["seed"], seed_idx, 11])
    keys = rng.permutation(sorted(families))
    available = {int(k): len(families[k]) for k in keys}
    choices = {}
    grid = config["grid"]
    # Pin cohort selection to the original anchors when the plotted grid gains midpoints.
    depths = grid.get("staging_depths")
    if depths is None:
        depths = grid["depth"]["coarse_anchor"] + grid["depth"]["fine_fill"] + grid.get("staging_extra_depths", [])
    depths = sorted(set(depths))
    sizes = np.sort(list(available.values()))
    breadth_width = max(grid["breadth"]["coarse_anchor"] + grid["breadth"]["fine_fill"])
    # A partial sweep reports unavailable cells individually through its inventory.
    if unstageable_cells is None and len(sizes) - sizes.searchsorted(min(grid["breadth_depths"])) < breadth_width:
        raise ValueError(f"No breadth slice has {breadth_width} eligible families for the full sweep")
    counts = dict(zip(depths, len(sizes) - sizes.searchsorted(depths), strict=True))
    prefix, preserved = [], set()
    # Keep the original cohort prefixes when the plotted depth slices move.
    for width in sorted(grid.get("staging_depth_widths", grid["depth_widths"])):
        reachable = [n for n, count in counts.items() if count >= width]
        if unstageable_cells is None and len(reachable) < 4:
            raise ValueError(f"M={width} needs four eligible depth rungs")
        if not reachable:
            break
        # Extend the deeper, narrower cohort at the widest cohort's reachable anchor.
        extra = [int(k) for k in keys if k not in preserved and available[k] >= reachable[-1]]
        prefix.extend(extra[:width - len(prefix)])
        preserved = set(prefix)
    planned = []
    for cell in cells:
        n, m = cell["n"], cell["M"]
        if n not in choices:
            choices[n] = [k for k in prefix if available[k] >= n] + [
                int(k) for k in keys if k not in preserved and available[k] >= n
            ]
        selected = choices[n][:m]
        if len(selected) < m:
            if unstageable_cells is not None:
                unstageable_cells[cell["name"]] = {"available_families": len(selected), "required": m}
            continue
        planned.append((cell, selected))
    for cell, selected in planned:
        n = cell["n"]
        parts = [
            np.random.default_rng([config["seed"], seed_idx, k]).permutation(families[k])[:n] for k in selected
        ]
        yield cell, np.concatenate(parts)
