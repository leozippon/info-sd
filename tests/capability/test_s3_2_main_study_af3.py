"""Unit tests for Section 3.2 Main-Study AF3 preparation, deduplication, sharding, and summarization."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.capability.s3_bridge.prepare_s3_2_main_study_af3 import (
    build_balanced_af3_shards,
    canonical_seq_sha256,
    prepare_s3_2_main_study_af3,
)
from scripts.capability.s3_bridge.summarize_s3_2_main_study_af3 import (
    summarize_s3_2_main_study_af3,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_prepare_dedup_sharding_and_summarize_roundtrip(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    out_dir = tmp_path / "s3_2_out"

    seq_cached = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE"
    seq_pending_1 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
    seq_pending_2 = "M" + "ACDEFGHIKLMNPQRSTVWY" * 10  # len 201 -> bucket 256
    seq_invalid = "ACDEFXZZZ1234567890"

    # 1. Plant an existing AF3 cache scoring seq_cached
    _write_jsonl(
        repo / "output/memory_trap_eval/af3/af3_scores.jsonl",
        [
            {
                "seq_id": "cached_001",
                "af3_job_name": "cached_001",
                "sequence_sha256": canonical_seq_sha256(seq_cached),
                "length": len(seq_cached),
                "plddt": 84.5,
                "mean_atom_plddt": 84.5,
                "mean_ca_plddt": 86.2,
                "ptm": 0.78,
                "ranking_score": 0.80,
                "fraction_disordered": 0.05,
                "has_clash": False,
            }
        ],
    )

    # 2. Plant two main-study pools sharing seq_cached + unique pending sequences + invalid sequence
    _write_jsonl(
        repo / "results/R6/e20_confirmatory_20261013/e20conf_measure_cpu/per_sequence.jsonl",
        [
            {
                "id": "e20_1",
                "model": "protgpt2",
                "domain": "1E0L",
                "arm": "N",
                "sequence": seq_cached,
                "plddt_mean": 81.0,
                "ptm": 0.72,
                "tm_score": 0.65,
            },
            {
                "id": "e20_2",
                "model": "protgpt2",
                "domain": "1E0L",
                "arm": "Pr",
                "sequence": seq_pending_1,
                "plddt_mean": 62.0,
                "ptm": 0.41,
                "tm_score": 0.30,
            },
            {
                "id": "e20_bad",
                "model": "protgpt2",
                "domain": "1E0L",
                "arm": "N",
                "sequence": seq_invalid,
            },
        ],
    )
    _write_jsonl(
        repo / "results/R6/stage_pair_20261008/stage_pair_sequences.jsonl",
        [
            {
                "id": "sp_1",
                "arm": "prollama",
                "stage": "stage_2",
                "sequence": seq_cached,  # duplicate across pools!
            },
            {
                "id": "sp_2",
                "arm": "prollama",
                "stage": "stage_2",
                "sequence": seq_pending_2,
            },
        ],
    )

    manifest = prepare_s3_2_main_study_af3(
        repo_root=repo,
        out_dir=out_dir,
        num_shards=4,
    )
    assert manifest["counts"]["n_total_provenance_records"] == 4
    assert manifest["counts"]["n_unique_canonical_sequences"] == 3
    assert manifest["counts"]["n_main_study_already_af3_scored"] == 1
    assert manifest["counts"]["n_main_study_pending_af3"] == 2
    assert manifest["skip_counts"]["non_canonical_aa"] == 1
    assert (out_dir / "manifest.json.sha256").is_file()
    assert (out_dir / "launch_s3_2_af3_worker.sh").is_file()

    # Verify seq_cached is NOT in any pending shard!
    staged_shas = set()
    for sp in (out_dir / "shards").glob("shard_*.jsonl"):
        for line in sp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                staged_shas.add(json.loads(line)["sequence_sha256"])
    assert canonical_seq_sha256(seq_cached) not in staged_shas
    assert staged_shas == {canonical_seq_sha256(seq_pending_1), canonical_seq_sha256(seq_pending_2)}

    # 3. Simulate completed shard AF3 output for seq_pending_1 and run summarize
    _write_jsonl(
        out_dir / "af3/shard_00/af3_scores.jsonl",
        [
            {
                "seq_id": "s32_test1",
                "sequence_sha256": canonical_seq_sha256(seq_pending_1),
                "plddt": 55.0,
                "mean_ca_plddt": 57.0,
                "ptm": 0.35,
            }
        ],
    )
    summary = summarize_s3_2_main_study_af3(
        bundle_dir=out_dir,
        out_json=out_dir / "summary.json",
    )
    assert summary["counts"]["n_unique_sequences"] == 3
    assert summary["counts"]["n_unique_af3_scored"] == 2
    assert summary["counts"]["n_records_af3_scored"] == 3  # seq_cached appears twice + seq_pending_1 once
    assert (out_dir / "summary.json.sha256").is_file()
    assert (out_dir / "provenance_joined_af3.jsonl.gz").is_file()


def test_build_balanced_af3_shards_balances_compute_weight() -> None:
    items = []
    for i in range(60):
        L = 80 if i < 40 else 360
        items.append({"sequence_sha256": f"{i:064x}", "length": L})
    shards = build_balanced_af3_shards(items, num_shards=4)
    assert len(shards) == 4
    assert sum(len(s) for s in shards) == 60
    # Every shard is non-empty and sorted by xla_bucket
    for s in shards:
        assert len(s) > 0
        bkts = [r["xla_bucket"] for r in s]
        assert bkts == sorted(bkts)
