"""Invariants of the one receipt writer and the one infrastructure-identifier guard."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.infosd.core.io import assert_no_forbidden_infra_strings, write_json_with_sha256


@pytest.mark.parametrize(
    "leak",
    [
        "po-abcdefgh1234",
        "job-abcdefgh12",
        "pod-abcd1234",
        "node-3",
        "10.12.0.7",
        "xr-worker-17",
        "launcher-master-0",
        "h200-a01",
        "compute-tju-l20",
    ],
)
def test_writer_rejects_transient_infra_ids_in_values_keys_and_lists(tmp_path: Path, leak: str) -> None:
    for i, payload in enumerate(({"host": f"ran on {leak}"}, {leak: 1}, {"runs": [{"ids": ("ok", leak)}]})):
        out = tmp_path / f"r{i}.json"
        with pytest.raises(ValueError, match="forbidden cluster/pod identifier"):
            write_json_with_sha256(out, payload)
        assert not out.exists() and not out.with_name(f"{out.name}.sha256").exists()


def test_guard_accepts_semantic_run_ids_and_numbers() -> None:
    assert_no_forbidden_infra_strings(
        {"run_id": "demand_cal_m2000_seed0", "n_nodes": 2, "tokens": 10036464, "notes": ["nodes", "repo-abcdefgh"]}
    )


def test_writer_rejects_nan_before_touching_disk(tmp_path: Path) -> None:
    out = tmp_path / "receipt.json"
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            write_json_with_sha256(out, {"H_f_cal": bad})
    assert list(tmp_path.iterdir()) == []


def test_writer_emits_canonical_keys_and_sha256sum_sidecar(tmp_path: Path) -> None:
    out = tmp_path / "receipt.json"
    digest = write_json_with_sha256(out, {"delta_h_univ_cal": 0.35, "spec": {"delta_h_univ_cal": 1}, "note": None})
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "delta_h_shared_cal": 0.35,
        "spec": {"delta_h_univ_cal": 1},
        "note": None,
    }
    assert digest == hashlib.sha256(out.read_bytes()).hexdigest()
    assert out.with_name("receipt.json.sha256").read_text(encoding="utf-8") == f"{digest}  receipt.json\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["receipt.json", "receipt.json.sha256"]
