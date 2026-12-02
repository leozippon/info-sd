"""CPU-only checks for shard receipt accounting and output isolation."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.capability import run_af3_batch as runner


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def item(name: str, sequence: str) -> dict:
    return {"seq_id": name, "sequence": sequence, "sequence_sha256": runner.seq_sha256(sequence)}


def receipt(row: dict) -> dict:
    return {"schema": runner.AF3_SCORE_RECEIPT_SCHEMA, "af3_job_name": row["seq_id"],
            "sequence_sha256": row["sequence_sha256"], "ptm": 0.5, "plddt": 75.0}


def run_shard(path: Path, out: Path, *, dry_run: bool = False) -> dict:
    return runner.run_shard_af3(
        path, out_dir=out, af3_python=sys.executable, af3_script=str(out / "fake.py"),
        af3_model_dir="unused", buckets=(128,), jax_cache_dir=str(out / "cache"), dry_run=dry_run,
    )


def write_prediction(root: Path, row: dict, *, data: bool = True) -> None:
    name = row["seq_id"]
    job = root / "af3" / "shard_00" / "af3_raw_outputs" / name
    job.mkdir(parents=True, exist_ok=True)
    if data:
        (job / f"{name}_data.json").write_text(json.dumps(runner.build_af3_single_chain_json(name, row["sequence"])))
    (job / f"{name}_summary_confidences.json").write_text(json.dumps({"ptm": 0.5}))
    (job / f"{name}_confidences.json").write_text(json.dumps({"atom_plddts": [75]}))


def test_counts_only_expected_sha_and_deduplicates(tmp_path: Path) -> None:
    shard, out = tmp_path / "shard_00.jsonl", tmp_path / "out"
    a, b, stale = item("a", "AAA"), item("b", "CCC"), item("old", "DDD")
    write_jsonl(shard, [a, a, b])
    write_jsonl(out / "af3/shard_00/af3_scores.jsonl", [receipt(a), receipt(stale)])
    assert run_shard(shard, out, dry_run=True) == {"n_total": 2, "n_scored": 1, "n_pending": 1}
    write_jsonl(out / "af3/shard_00/af3_scores.jsonl", [receipt(a), receipt(b), receipt(stale)])
    assert run_shard(shard, out) == {"n_total": 2, "n_scored": 2, "n_pending": 0}


@pytest.mark.parametrize("updates", [
    {"ptm": None}, {"plddt": None}, {"ptm": "0.5"}, {"plddt": True},
    {"ptm": float("nan")}, {"plddt": float("inf")},
    {"ptm": -0.01}, {"ptm": 1.01}, {"plddt": -1}, {"plddt": 101},
])
def test_invalid_receipt_scores_are_rejected(tmp_path: Path, updates: dict) -> None:
    shard, out = tmp_path / "shard_00.jsonl", tmp_path / "out"
    a = item("a", "AAA")
    write_jsonl(shard, [a])
    score_path = out / "af3/shard_00/af3_scores.jsonl"
    write_jsonl(score_path, [{**receipt(a), **updates}])
    with pytest.raises(ValueError, match="Invalid receipt (ptm|plddt)"):
        run_shard(shard, out, dry_run=True)


def test_input_only_or_missing_score_is_not_a_receipt(tmp_path: Path) -> None:
    shard, out = tmp_path / "shard_00.jsonl", tmp_path / "out"
    a = item("a", "AAA")
    write_jsonl(shard, [a])
    score_path = out / "af3/shard_00/af3_scores.jsonl"
    for bad in (a, {k: v for k, v in receipt(a).items() if k != "ptm"},
                {k: v for k, v in receipt(a).items() if k != "plddt"}):
        write_jsonl(score_path, [bad])
        with pytest.raises(ValueError, match="Invalid receipt (ptm|plddt)"):
            run_shard(shard, out, dry_run=True)


def test_sha_normalization_and_missing_input_sha(tmp_path: Path) -> None:
    shard, out = tmp_path / "shard_00.jsonl", tmp_path / "out"
    a, b = item("a", "AAA"), item("b", "CCC")
    a["sequence_sha256"] = "  " + a["sequence_sha256"].upper() + "  "
    a["sequence"] = "  aaa  "
    b.pop("sequence_sha256")
    write_jsonl(shard, [a, b])
    b["sequence_sha256"] = runner.seq_sha256(b["sequence"])
    ra, rb = receipt(a), receipt(b)
    ra.update(ptm=0, plddt=100)
    rb.update(ptm=1, plddt=0)
    write_jsonl(out / "af3/shard_00/af3_scores.jsonl", [ra, rb])
    assert run_shard(shard, out) == {"n_total": 2, "n_scored": 2, "n_pending": 0}


@pytest.mark.parametrize("supplied", ["mismatch", "nonhex", "", None])
def test_input_sha_must_match_sequence(tmp_path: Path, supplied: str | None) -> None:
    shard, out = tmp_path / "shard_00.jsonl", tmp_path / "out"
    a, b = item("a", "AAA"), item("b", "CCC")
    a["sequence_sha256"] = b["sequence_sha256"] if supplied == "mismatch" else ("z" * 64 if supplied == "nonhex" else supplied)
    # A matching receipt for the supplied wrong digest must not hide the mismatch.
    write_jsonl(out / "af3/shard_00/af3_scores.jsonl", [receipt(b)])
    write_jsonl(shard, [a])
    with pytest.raises(ValueError, match="Sequence SHA mismatch"):
        run_shard(shard, out, dry_run=True)


@pytest.mark.parametrize("sha", ["z" * 64, "a" * 63, "", None, int("1" * 64)])
def test_invalid_receipt_sha_rejected(tmp_path: Path, sha: str | int | None) -> None:
    shard, out = tmp_path / "shard_00.jsonl", tmp_path / "out"
    a = item("a", "AAA")
    write_jsonl(shard, [a])
    write_jsonl(out / "af3/shard_00/af3_scores.jsonl", [{**receipt(a), "sequence_sha256": sha}])
    with pytest.raises(ValueError, match="Invalid receipt SHA"):
        run_shard(shard, out, dry_run=True)


def test_incomplete_fake_process_fails_and_keeps_partial_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shard, out = tmp_path / "shard_00.jsonl", tmp_path / "out"
    a, b, stale = item("a", "AAA"), item("b", "CCC"), item("old", "DDD")
    write_jsonl(shard, [a, b])
    score_path = out / "af3/shard_00/af3_scores.jsonl"
    write_jsonl(score_path, [receipt(stale)])
    # A previously completed prediction is harvested; the fake process produces nothing.
    write_prediction(out, a)
    def fake_run(cmd: list[str], env: dict) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="1 of 2 sequences have no receipt"):
        run_shard(shard, out)
    receipts = [json.loads(line) for line in score_path.read_text().splitlines()]
    assert {r["sequence_sha256"] for r in receipts} == {a["sequence_sha256"], stale["sequence_sha256"]}


@pytest.mark.parametrize("mode", ["single", "range"])
def test_real_cli_propagates_missing_outputs(tmp_path: Path, mode: str) -> None:
    shard_dir, out = tmp_path / "shards", tmp_path / "out"
    write_jsonl(shard_dir / "shard_00.jsonl", [item("a", "AAA")])
    fake = tmp_path / "fake.py"
    fake.write_text("pass\n")
    cmd = [sys.executable, str(Path(runner.__file__)), "--out-dir", str(out),
           "--af3-python", sys.executable, "--af3-script", str(fake),
           "--af3-jax-cache-dir", str(tmp_path / "cache")]
    cmd += (["--shard-jsonl", str(shard_dir / "shard_00.jsonl")] if mode == "single"
            else ["--shard-dir", str(shard_dir), "--shard-range", "0:0"])
    dry = subprocess.run(cmd + ["--dry-run"], capture_output=True, text=True)
    assert dry.returncode == 0 and "pending=1" in dry.stdout
    actual = subprocess.run(cmd, capture_output=True, text=True)
    assert actual.returncode != 0 and "sequences have no receipt" in actual.stderr


def test_worker_launcher_propagates_incomplete_shard(tmp_path: Path) -> None:
    shards, out = tmp_path / "shards", tmp_path / "out"
    write_jsonl(shards / "shard_00.jsonl", [item("a", "AAA")])
    write_jsonl(shards / "shard_01.jsonl", [item("b", "CCC")])
    fake = tmp_path / "fake.py"
    fake.write_text("pass\n")
    cmd = [sys.executable, str(Path(runner.__file__)), "--out-dir", str(out),
           "--shard-dir", str(shards), "--shard-range", "0:1", "--gpus", "0,1",
           "--af3-python", sys.executable, "--af3-script", str(fake),
           "--af3-jax-cache-dir", str(tmp_path / "cache")]
    dry = subprocess.run(cmd + ["--dry-run"], capture_output=True, text=True)
    assert dry.returncode == 0 and "pending=1" in dry.stdout
    actual = subprocess.run(cmd, capture_output=True, text=True)
    assert actual.returncode != 0 and "sequences have no receipt" in actual.stderr


def test_reused_name_rejected_before_receipts_are_modified(tmp_path: Path) -> None:
    shard, out = tmp_path / "shard_00.jsonl", tmp_path / "out"
    old, new = item("same", "AAA"), item("same", "CCC")
    score_path = out / "af3/shard_00/af3_scores.jsonl"
    write_jsonl(score_path, [receipt(old)])
    before = score_path.read_bytes()
    write_jsonl(shard, [new])
    with pytest.raises(ValueError, match="different sequences.*separate out-dir"):
        run_shard(shard, out, dry_run=True)
    assert score_path.read_bytes() == before


@pytest.mark.parametrize("state", ["matching", "different", "missing"])
def test_raw_output_requires_matching_input(tmp_path: Path, state: str) -> None:
    shard, out = tmp_path / "shard_00.jsonl", tmp_path / "out"
    current = item("same", "AAA")
    write_jsonl(shard, [current])
    write_prediction(out, item("same", "CCC") if state == "different" else current, data=state != "missing")
    if state == "matching":
        assert run_shard(shard, out) == {"n_total": 1, "n_scored": 1, "n_pending": 0}
        assert run_shard(shard, out) == {"n_total": 1, "n_scored": 1, "n_pending": 0}
    else:
        with pytest.raises(ValueError, match="separate out-dir"):
            run_shard(shard, out)
        assert not (out / "af3/shard_00/af3_scores.jsonl").exists()


def test_duplicate_job_names_are_rejected(tmp_path: Path) -> None:
    shard, out = tmp_path / "shard_00.jsonl", tmp_path / "out"
    write_jsonl(shard, [item("same", "AAA"), item("same", "CCC")])
    with pytest.raises(ValueError, match="different sequences"):
        run_shard(shard, out, dry_run=True)
