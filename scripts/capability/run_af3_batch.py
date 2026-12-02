#!/usr/bin/env python3
"""Zero-dependency single-sequence AlphaFold 3 shard runner (--norun_data_pipeline).

Pure Python stdlib (zero PyTorch/SciPy imports) so it runs natively inside the
``im-dddb5m5apzxbpuw2`` AF3 container (``/alphafold3_venv/bin/python3``).
Supports XLA length-bucket sorting, chunked Spot-preemption-safe JSONL harvesting
(``af3/shard_XX/af3_scores.jsonl``), and multi-GPU worker launch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_AF3_PYTHON: str = "/alphafold3_venv/bin/python3"
DEFAULT_AF3_SCRIPT: str = "/app/alphafold/run_alphafold.py"
DEFAULT_AF3_MODEL_DIR: str = "/app/alphafold/models"
DEFAULT_EXTENDED_AF3_BUCKETS: tuple[int, ...] = (128, 256, 384, 512, 768, 1024)
AF3_SCORE_RECEIPT_SCHEMA: str = "af3_single_sequence_confidence_v1"
AA20_SET: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")


def sanitize_af3_job_name(raw_id: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", str(raw_id).strip().lower()).strip("_")
    if not cleaned:
        raise ValueError(f"Invalid empty AF3 job name from: {raw_id!r}")
    return cleaned


def assign_af3_length_bucket(length: int, buckets: Sequence[int] = DEFAULT_EXTENDED_AF3_BUCKETS) -> int:
    for b in sorted(int(x) for x in buckets if int(x) > 0):
        if int(length) <= b:
            return b
    return int(length)


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("ascii")).hexdigest()


def build_af3_single_chain_json(job_name: str, sequence: str, model_seeds: Sequence[int] = (1,)) -> dict[str, Any]:
    clean_name = sanitize_af3_job_name(job_name)
    seq = sequence.strip().upper()
    if not seq or not (set(seq) <= AA20_SET):
        raise ValueError(f"Non-canonical AA20 sequence for {job_name!r}")
    return {
        "name": clean_name,
        "modelSeeds": [int(s) for s in model_seeds],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
        "dialect": "alphafold3",
        "version": 1,
    }


def _norm_plddt_list(values: Sequence[float]) -> list[float]:
    arr = [float(v) for v in values]
    if not arr or not all(math.isfinite(v) for v in arr):
        raise ValueError("atom_plddts must be non-empty and finite")
    max_v = max(arr)
    if 0.0 < max_v <= 1.0:
        arr = [v * 100.0 for v in arr]
    return [min(100.0, max(0.0, v)) for v in arr]


def _parse_cif_ca_plddts(cif_path: Path) -> tuple[float | None, int | None]:
    ca_vals: list[float] = []
    seen_res: set[int] = set()
    first_chain: str | None = None
    for line in cif_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM "):
            continue
        parts = line.split()
        if len(parts) < 15:
            continue
        atom_name, chain_id = parts[3], parts[6]
        if first_chain is None:
            first_chain = chain_id
        if chain_id != first_chain or atom_name != "CA":
            continue
        seq_num = int(parts[8])
        if seq_num in seen_res:
            continue
        seen_res.add(seq_num)
        ca_vals.append(float(parts[14]))
    if not ca_vals:
        return None, None
    normed = _norm_plddt_list(ca_vals)
    return sum(normed) / len(normed), len(normed)


def parse_af3_prediction_dir(af3_output_root: Path, job_name: str) -> dict[str, Any] | None:
    clean_name = sanitize_af3_job_name(job_name)
    job_dir = af3_output_root / clean_name
    sum_path = job_dir / f"{clean_name}_summary_confidences.json"
    conf_path = job_dir / f"{clean_name}_confidences.json"
    if not (sum_path.is_file() and conf_path.is_file()):
        return None

    sum_doc = json.loads(sum_path.read_text(encoding="utf-8"))
    conf_doc = json.loads(conf_path.read_text(encoding="utf-8"))

    raw_ptm = sum_doc.get("ptm")
    if raw_ptm is None:
        chain_ptm = sum_doc.get("chain_ptm")
        if isinstance(chain_ptm, list) and chain_ptm:
            raw_ptm = chain_ptm[0]
    if raw_ptm is None or not math.isfinite(float(raw_ptm)):
        raise ValueError(f"Missing/non-finite ptm in {sum_path}")
    ptm = min(1.0, max(0.0, float(raw_ptm)))

    raw_rank = sum_doc.get("ranking_score")
    ranking_score = float(raw_rank) if raw_rank is not None and math.isfinite(float(raw_rank)) else ptm
    frac_dis = (
        float(sum_doc["fraction_disordered"]) if sum_doc.get("fraction_disordered") is not None else None
    )
    has_clash = bool(float(sum_doc["has_clash"]) > 0.0) if sum_doc.get("has_clash") is not None else None

    atom_plddts = _norm_plddt_list(conf_doc.get("atom_plddts") or [])
    mean_atom_plddt = sum(atom_plddts) / len(atom_plddts)

    cif_path = job_dir / f"{clean_name}_model.cif"
    mean_ca_plddt, n_ca_residues = _parse_cif_ca_plddts(cif_path) if cif_path.is_file() else (None, None)

    return {
        "schema": AF3_SCORE_RECEIPT_SCHEMA,
        "af3_job_name": clean_name,
        "ptm": ptm,
        "ranking_score": ranking_score,
        "mean_atom_plddt": mean_atom_plddt,
        "mean_ca_plddt": mean_ca_plddt,
        "plddt": mean_atom_plddt,
        "fraction_disordered": frac_dis,
        "has_clash": has_clash,
        "n_atoms": len(atom_plddts),
        "n_ca_residues": n_ca_residues,
        "cif_path": str(cif_path) if cif_path.is_file() else None,
    }


def _load_existing_scores(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return cache
    for line_number, line in enumerate(jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            doc = json.loads(line)
        except json.JSONDecodeError:
            continue  # An interrupted append can leave an incomplete final line.
        raw_sha = doc.get("sequence_sha256") if isinstance(doc, dict) else None
        sha = raw_sha.strip().lower() if isinstance(raw_sha, str) else ""
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"Invalid receipt SHA in {jsonl_path}:{line_number}")
        for key, upper in (("ptm", 1.0), ("plddt", 100.0)):
            value = doc.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= upper or not math.isfinite(value):
                raise ValueError(f"Invalid receipt {key} in {jsonl_path}:{line_number}")
        cache[sha] = doc
    return cache


def _append_scores_atomic(jsonl_path: Path, records: Sequence[dict[str, Any]]) -> None:
    if not records:
        return
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _load_jsonl_items(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(json.loads(line))
    return items


def run_shard_af3(
    shard_path: Path,
    *,
    out_dir: Path,
    af3_python: str,
    af3_script: str,
    af3_model_dir: str,
    buckets: Sequence[int],
    num_diffusion_samples: int = 1,
    num_recycles: int | None = None,
    gpu_device: int | None = None,
    jax_cache_dir: str | None = None,
    chunk_size: int = 512,
    dry_run: bool = False,
) -> dict[str, Any]:
    items = _load_jsonl_items(shard_path)
    shard_tag = shard_path.stem
    af3_shard_dir = out_dir / "af3" / shard_tag
    raw_out_dir = af3_shard_dir / "af3_raw_outputs"
    scores_jsonl = af3_shard_dir / "af3_scores.jsonl"
    raw_out_dir.mkdir(parents=True, exist_ok=True)

    existing = _load_existing_scores(scores_jsonl)
    harvested_init: list[dict[str, Any]] = []
    pending: list[tuple[int, int, str, str, str, str]] = []

    # A reused shard directory can contain receipts and raw output from a different
    # input. Never associate a job name with a different sequence by accident.
    job_shas: dict[str, set[str]] = {}
    for sha, rec in existing.items():
        if rec.get("af3_job_name"):
            name = sanitize_af3_job_name(str(rec["af3_job_name"]))
            job_shas.setdefault(name, set()).add(sha)

    seen_sha: set[str] = set()
    shard_items: list[tuple[str, str, str, str]] = []
    for row in items:
        seq = str(row["sequence"]).strip().upper()
        sha = seq_sha256(seq)
        if "sequence_sha256" in row:
            supplied_sha = row["sequence_sha256"]
            if not isinstance(supplied_sha, str) or supplied_sha.strip().lower() != sha:
                raise ValueError(f"Sequence SHA mismatch in {shard_path} for {row.get('seq_id')!r}")
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        seq_id = str(row.get("seq_id") or f"s32_{sha[:20]}")
        job_name = sanitize_af3_job_name(str(row.get("af3_job_name") or seq_id))
        if job_shas.get(job_name, set()) - {sha}:
            raise ValueError(f"AF3 job name {job_name!r} maps to different sequences in {af3_shard_dir}; use a separate out-dir")
        job_shas.setdefault(job_name, set()).add(sha)
        shard_items.append((seq, sha, seq_id, job_name))

    for seq, sha, seq_id, job_name in shard_items:
        if sha in existing:
            continue
        job_dir = raw_out_dir / job_name
        if job_dir.exists():
            # AF3 writes its input as <name>_data.json. Without this evidence,
            # even a seemingly complete raw output cannot safely be attributed.
            data_path = job_dir / f"{job_name}_data.json"
            try:
                data = json.loads(data_path.read_text(encoding="utf-8"))
                proteins = data["sequences"]
                raw_seq = proteins[0]["protein"]["sequence"] if len(proteins) == 1 else None
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                raise ValueError(f"Cannot verify existing AF3 output {job_dir}; use a separate out-dir") from exc
            if not isinstance(raw_seq, str) or raw_seq.strip().upper() != seq:
                raise ValueError(f"Existing AF3 output {job_dir} has a different sequence; use a separate out-dir")
        parsed_disk = parse_af3_prediction_dir(raw_out_dir, job_name)
        if parsed_disk is not None:
            rec = {**parsed_disk, "seq_id": seq_id, "sequence_sha256": sha, "length": len(seq)}
            existing[sha] = rec
            harvested_init.append(rec)
            continue
        bkt = assign_af3_length_bucket(len(seq), buckets=buckets)
        pending.append((bkt, len(seq), seq_id, job_name, sha, seq))

    if harvested_init:
        _append_scores_atomic(scores_jsonl, harvested_init)

    pending.sort(key=lambda t: (t[0], t[1], t[4]))
    n_total = len(seen_sha)
    n_scored = len(seen_sha & existing.keys())
    if dry_run or not pending:
        print(
            f"[run_af3_batch] {shard_tag} (gpu={gpu_device}): "
            f"total={n_total}, cached={n_scored}, pending={n_total - n_scored} (dry_run={dry_run})",
            flush=True,
        )
        return {"n_total": n_total, "n_scored": n_scored, "n_pending": n_total - n_scored}

    env = os.environ.copy()
    if gpu_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_device))
    eff_jax_cache = jax_cache_dir or f"/tmp/af3_xla_g{gpu_device if gpu_device is not None else 0}"
    Path(eff_jax_cache).mkdir(parents=True, exist_ok=True)
    buckets_csv = ",".join(str(b) for b in buckets)

    step = max(1, int(chunk_size))
    for start in range(0, len(pending), step):
        chunk = pending[start : start + step]
        with tempfile.TemporaryDirectory(prefix=f"af3_in_{shard_tag}_") as td_str:
            in_dir = Path(td_str)
            for idx, (bkt, _slen, _sid, jname, _sha, seq) in enumerate(chunk):
                payload = build_af3_single_chain_json(jname, seq)
                (in_dir / f"b{bkt:04d}_{idx:06d}_{jname}.json").write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )

            cmd = [
                af3_python,
                af3_script,
                "--norun_data_pipeline",
                f"--model_dir={af3_model_dir}",
                f"--input_dir={in_dir}",
                f"--output_dir={raw_out_dir}",
                f"--num_diffusion_samples={int(num_diffusion_samples)}",
                f"--buckets={buckets_csv}",
                f"--jax_compilation_cache_dir={eff_jax_cache}",
            ]
            if num_recycles is not None:
                cmd.append(f"--num_recycles={int(num_recycles)}")

            res = subprocess.run(cmd, env=env)
            if res.returncode != 0:
                raise RuntimeError(f"AF3 failed on {shard_tag} chunk {start}..{start + len(chunk)} (rc={res.returncode})")

        newly_parsed: list[dict[str, Any]] = []
        for _bkt, slen, sid, jname, sha, _seq in chunk:
            parsed = parse_af3_prediction_dir(raw_out_dir, jname)
            if parsed is not None:
                rec = {**parsed, "seq_id": sid, "sequence_sha256": sha, "length": slen}
                existing[sha] = rec
                newly_parsed.append(rec)
        _append_scores_atomic(scores_jsonl, newly_parsed)
        print(
            f"[run_af3_batch] {shard_tag} (gpu={gpu_device}): "
            f"scored={len(seen_sha & existing.keys())}/{n_total} (+{len(newly_parsed)} in chunk)",
            flush=True,
        )

    n_scored = len(seen_sha & existing.keys())
    n_pending = n_total - n_scored
    if n_pending:
        raise RuntimeError(f"AF3 incomplete on {shard_tag}: {n_pending} of {n_total} sequences have no receipt")
    return {"n_total": n_total, "n_scored": n_scored, "n_pending": n_pending}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Zero-dependency single-sequence AlphaFold 3 shard runner for im-dddb5m5apzxbpuw2."
    )
    p.add_argument("--shard-jsonl", type=Path, default=None)
    p.add_argument("--shard-dir", type=Path, default=None)
    p.add_argument("--shard-index", type=int, default=None)
    p.add_argument("--shard-range", type=str, default=None, help="Inclusive shard range 'start:end', e.g. '0:7'.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--gpus", type=str, default="", help="Comma-separated GPU IDs (e.g. '0,1,2,3,4,5,6,7').")
    p.add_argument("--worker-rank", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--af3-gpu-device", type=int, default=None)
    p.add_argument("--af3-python", type=str, default=DEFAULT_AF3_PYTHON)
    p.add_argument("--af3-script", type=str, default=DEFAULT_AF3_SCRIPT)
    p.add_argument("--af3-model-dir", type=str, default=DEFAULT_AF3_MODEL_DIR)
    p.add_argument("--af3-jax-cache-dir", type=str, default=None)
    p.add_argument("--af3-num-diffusion-samples", type=int, default=1)
    p.add_argument("--af3-num-recycles", type=int, default=None)
    p.add_argument("--af3-buckets", type=str, default=",".join(str(b) for b in DEFAULT_EXTENDED_AF3_BUCKETS))
    p.add_argument("--chunk-size", type=int, default=512, help="Fold & flush af3_scores.jsonl every N sequences.")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    buckets = tuple(int(x.strip()) for x in args.af3_buckets.split(",") if x.strip())
    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]

    if args.shard_dir is not None and args.shard_range is not None:
        lo_s, hi_s = args.shard_range.split(":")
        shard_ids = list(range(int(lo_s), int(hi_s) + 1))
        if len(gpu_ids) > 1:
            procs: list[tuple[str, subprocess.Popen[Any]]] = []
            for rank, gid in enumerate(gpu_ids):
                sub_ids = shard_ids[rank :: len(gpu_ids)]
                if not sub_ids:
                    continue
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--shard-dir",
                    str(args.shard_dir),
                    "--shard-range",
                    args.shard_range,
                    "--out-dir",
                    str(args.out_dir),
                    "--af3-gpu-device",
                    str(gid),
                    "--worker-rank",
                    str(rank),
                    "--num-workers",
                    str(len(gpu_ids)),
                    "--af3-python",
                    args.af3_python,
                    "--af3-script",
                    args.af3_script,
                    "--af3-model-dir",
                    args.af3_model_dir,
                    "--af3-num-diffusion-samples",
                    str(args.af3_num_diffusion_samples),
                    "--af3-buckets",
                    args.af3_buckets,
                    "--chunk-size",
                    str(args.chunk_size),
                ]
                if args.af3_jax_cache_dir:
                    cmd.extend(["--af3-jax-cache-dir", f"{args.af3_jax_cache_dir}/g{gid}"])
                if args.af3_num_recycles is not None:
                    cmd.extend(["--af3-num-recycles", str(args.af3_num_recycles)])
                if args.dry_run:
                    cmd.append("--dry-run")
                procs.append((gid, subprocess.Popen(cmd)))
            rc_out = 0
            for gid, p in procs:
                rc = p.wait()
                if rc != 0:
                    print(f"[run_af3_batch] GPU {gid} failed ({rc})", file=sys.stderr)
                    rc_out = rc
            return rc_out

        eff_gpu = int(gpu_ids[0]) if len(gpu_ids) == 1 and gpu_ids[0].isdigit() else args.af3_gpu_device
        my_shards = shard_ids[args.worker_rank :: max(1, args.num_workers)]
        for sid in my_shards:
            sp = args.shard_dir / f"shard_{sid:02d}.jsonl"
            if not sp.is_file():
                raise FileNotFoundError(f"Missing shard file: {sp}")
            run_shard_af3(
                sp,
                out_dir=args.out_dir,
                af3_python=args.af3_python,
                af3_script=args.af3_script,
                af3_model_dir=args.af3_model_dir,
                buckets=buckets,
                num_diffusion_samples=args.af3_num_diffusion_samples,
                num_recycles=args.af3_num_recycles,
                gpu_device=eff_gpu,
                jax_cache_dir=args.af3_jax_cache_dir,
                chunk_size=args.chunk_size,
                dry_run=args.dry_run,
            )
        return 0

    if args.shard_jsonl is not None:
        shard_path = args.shard_jsonl
    elif args.shard_dir is not None and args.shard_index is not None:
        shard_path = args.shard_dir / f"shard_{int(args.shard_index):02d}.jsonl"
    else:
        raise ValueError("Specify --shard-jsonl or (--shard-dir with --shard-index / --shard-range)")

    eff_gpu = int(gpu_ids[0]) if len(gpu_ids) == 1 and gpu_ids[0].isdigit() else args.af3_gpu_device
    run_shard_af3(
        shard_path,
        out_dir=args.out_dir,
        af3_python=args.af3_python,
        af3_script=args.af3_script,
        af3_model_dir=args.af3_model_dir,
        buckets=buckets,
        num_diffusion_samples=args.af3_num_diffusion_samples,
        num_recycles=args.af3_num_recycles,
        gpu_device=eff_gpu,
        jax_cache_dir=args.af3_jax_cache_dir,
        chunk_size=args.chunk_size,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
