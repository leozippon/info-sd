"""The OOF calibration update reads its source summaries and writes new receipts, never replacing one."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.demand_phase_diagram.run_explicit_evolutionary_benchmark import (
    run_explicit_evolutionary_oof_calibration_update,
)
from src.infosd.core.io import sha256_file, write_json_with_sha256

_CACHE = "output/canonical/s2_4_evolutionary_explicit/_diamond_cache/m2372_potts128_oof_logits_cache.npz"


def _sources(root: Path) -> tuple[Path, Path]:
    potts = {"cv_lambda_scale": 0.05, "n_families": 16}
    full = {
        "schema": "s2_4_explicit_evolutionary_benchmark_v1",
        "suite2_stage2_large_25m": {
            "M2372_all_cath": {
                "profile": {"cv_alpha": 5.0},
                "gemme": {"train_calibrated_temperature": 0.45},
                "potts_full_subset": potts,
            }
        },
    }
    compact = {
        "schema": "s2_4_evolutionary_explicit_canonical_summary",
        "source_artifact": {"sha256": "0" * 64, "source_schema": full["schema"]},
        "suite2_stage2_large_25m_summary": {"M2372_all_cath": {"potts_full_subset": {}}},
    }
    source_full, source_compact = root / "sealed/full.json", root / "sealed/compact.json"
    write_json_with_sha256(source_full, full)
    write_json_with_sha256(source_compact, compact)
    return source_full, source_compact


def _synthetic_m2372_cache(root: Path) -> None:
    """Sixteen superfamilies totalling the 15,521 held-out residues the update insists on."""
    rng = np.random.default_rng(7)
    lengths = np.asarray([970] * 15 + [971], dtype=np.int32)
    n = int(lengths.sum())
    targets = rng.integers(0, 20, size=n).astype(np.int8)
    profile = rng.normal(0.0, 0.7, size=(n, 20)).astype(np.float32)
    profile[np.arange(n), targets] += 1.2
    cache = root / _CACHE
    cache.parent.mkdir(parents=True)
    np.savez_compressed(
        cache,
        lengths=lengths,
        potts_logits=profile * 1.8,
        profile_logits=profile,
        gemme_logits=profile * 0.9,
        targets=targets,
        cov_masks=np.ones(n, dtype=bool),
        cath_ids=np.asarray([f"1.10.{i}.10" for i in range(16)], dtype="U64"),
        query_ids=np.asarray([f"q{i}" for i in range(16)], dtype="U128"),
        n_converged=np.asarray([16], dtype=np.int32),
    )


def _run(root: Path, source_full: Path, source_compact: Path, out: Path) -> dict:
    return run_explicit_evolutionary_oof_calibration_update(
        repo_root=root,
        source_summary_json=source_full,
        canonical_out_json=out / "full.json",
        results_out_json=out / "full_mirror.json",
        source_compact_json=source_compact,
        compact_out_json=out / "compact.json",
        git_commit="test",
    )


def test_oof_update_refuses_an_existing_target_before_compute(tmp_path: Path) -> None:
    source_full, source_compact = _sources(tmp_path)
    before = {p: sha256_file(p) for p in (source_full, source_compact)}
    existing = tmp_path / "out/compact.json"
    write_json_with_sha256(existing, {"sealed": True})
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        _run(tmp_path, source_full, source_compact, tmp_path / "out")
    assert not (tmp_path / _CACHE).exists() and not (tmp_path / "out/full.json").exists()
    with pytest.raises(FileExistsError):  # writing in place onto the source is the same refusal
        run_explicit_evolutionary_oof_calibration_update(
            repo_root=tmp_path,
            source_summary_json=source_full,
            canonical_out_json=source_full,
            results_out_json=None,
        )
    assert {p: sha256_file(p) for p in before} == before


def test_oof_update_writes_new_receipts_bound_to_the_new_full_summary(tmp_path: Path) -> None:
    source_full, source_compact = _sources(tmp_path)
    before = {p: sha256_file(p) for p in (source_full, source_compact)}
    _synthetic_m2372_cache(tmp_path)
    oof = _run(tmp_path, source_full, source_compact, tmp_path / "out")

    assert oof["full_sequence"]["n_residues"] == 15_521
    assert {p: sha256_file(p) for p in before} == before
    full_out, compact_out = tmp_path / "out/full.json", tmp_path / "out/compact.json"
    full_digest = sha256_file(full_out)
    assert sha256_file(tmp_path / "out/full_mirror.json") == full_digest
    for p in (full_out, compact_out):
        assert (p.parent / f"{p.name}.sha256").read_text(encoding="utf-8").split()[0] == sha256_file(p)
    compact = json.loads(compact_out.read_text(encoding="utf-8"))
    assert compact["source_artifact"]["sha256"] == full_digest
    assert compact["source_artifact"]["canonical_mirror_path"] == "out/full.json"
    assert compact["oof_temperature_calibration_m2372_15521"]["full_sequence"]["n_residues"] == 15_521
