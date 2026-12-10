#!/usr/bin/env python3
"""CLI for Module 2: Three-Way Statistical (Potts/Profile/GEMME) vs PLM Likelihood vs AF3/ESMFold2 Benchmark.

Executes sharded, resumable evaluation across sequence-identity strata (``>=70%``, ``30–70%``,
``20–30%``, and ``<20%``):
  - Loads family-assigned Experiment 4.2 pools (``e20_confirmatory_20261013``,
    ``progen3_robustness_20261015``, ``exp4_2_phase_space/folded``) and/or generates controlled
    prefix-continuation & infilling candidates from controlled ``35M / 150M / 650M``
    ``{AR, MLM-15%, MDM}`` checkpoints across the 8 Potts/GEMME-equipped families.
  - Scores explicit ``Potts`` Hamiltonian + ``Profile`` + official 3-repeat ``GEMME`` alongside
    ``PLM`` native log-likelihood (``bits/res``), ``H_seq``, and ``distinct_5mer``.
  - Stages/runs sharded ``AlphaFold 3`` (``run_alphafold.py --norun_data_pipeline``) sorted by
    XLA length bucket, joining ``AF3`` (``pTM``, ``pLDDT``, WT ``TM-score``) side-by-side with
    stored ``ESMFold2`` (``pTM``, ``pLDDT``, ``TM-score``).
  - Writes ``memory_trap_summary.json`` (+ ``.sha256``) with within-stratum Spearman, FWL partial
    Spearman ``rho(PLM, AF3 | Potts, GEMME, H_seq)``, top-``1/k`` selection curves, and
    ``AF3`` vs ``ESMFold2`` concordance.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.infosd.distributed_eval import (
    resolve_visible_gpu_ids,
    run_multi_gpu_job_queue,
)
from src.infosd.supply_demand.generation_eval import (
    DEFAULT_AF3_BUCKETS,
    DEFAULT_AF3_MODEL_DIR,
    DEFAULT_AF3_PYTHON,
    DEFAULT_AF3_SCRIPT,
    AF3RunnerConfig,
    is_canonical_aa20,
    run_af3_single_sequence_batch,
)
from src.infosd.supply_demand.memory_trap_eval import (
    SEALED_8_DOMAINS,
    run_memory_trap_pipeline,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Three-Way Statistical vs PLM Likelihood vs AF3/ESMFold2 Memory-Trap Benchmark."
    )
    p.add_argument(
        "--assets-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository/data root containing pairwise_assets, GEMME runs, and Exp 4.2 pools.",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for candidates, AF3, and summary.")
    p.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="Controlled 35M/150M/650M Stage-2 .pt checkpoint(s) for family continuation/infilling & scoring.",
    )
    p.add_argument("--checkpoints-dir", type=Path, default=None, help="Directory of controlled .pt checkpoints.")
    p.add_argument("--glob", type=str, default="*.pt")

    p.add_argument(
        "--skip-phase-space-pools",
        action="store_true",
        help="Evaluate only controlled checkpoint family pools without Exp 4.2 pools.",
    )
    p.add_argument(
        "--phase-space-models",
        type=str,
        default="progen2-medium,protgpt2,progen3-112m-bfloat16,progen3-3b-bfloat16",
        help="Comma-separated Experiment 4.2 models to include ('all' for all available).",
    )
    p.add_argument("--phase-space-arms", type=str, default="N,Pr,Pr_strong,C")
    p.add_argument("--phase-space-max-per-cell", type=int, default=50, help="Max candidates per (model, domain, arm); 0=all.")
    p.add_argument("--domains", type=str, default=",".join(SEALED_8_DOMAINS))
    p.add_argument("--n-per-stratum-target", type=int, default=12)
    p.add_argument("--keep-fractions", type=str, default="0.80,0.50,0.25,0.05")
    p.add_argument("--identity-reference", type=str, default="msa_max", choices=["msa_max", "wt"])

    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp32_strict"])
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument(
        "--gpus",
        type=str,
        default="",
        help="Comma-separated GPU IDs for automatic multi-GPU shard workers.",
    )
    p.add_argument(
        "--no-multi-gpu",
        action="store_true",
        help="Disable automatic multi-GPU shard spawning when >=2 GPUs are visible.",
    )
    p.add_argument(
        "--shard-work-only",
        action="store_true",
        help="Internal flag for spawned shard workers (skips final summary aggregation).",
    )
    p.add_argument("--device", type=str, default="")
    p.add_argument("--worker-rank", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--no-resume", action="store_true")

    # AlphaFold 3 options
    p.add_argument("--execute-af3", action="store_true", help="Invoke run_alphafold.py --norun_data_pipeline.")
    p.add_argument("--af3-python", type=str, default=DEFAULT_AF3_PYTHON)
    p.add_argument("--af3-script", type=str, default=DEFAULT_AF3_SCRIPT)
    p.add_argument("--af3-model-dir", type=str, default=DEFAULT_AF3_MODEL_DIR)
    p.add_argument("--af3-jax-cache-dir", type=str, default=None)
    p.add_argument("--af3-num-diffusion-samples", type=int, default=1)
    p.add_argument("--af3-num-recycles", type=int, default=None)
    p.add_argument("--af3-buckets", type=str, default=",".join(str(b) for b in DEFAULT_AF3_BUCKETS))
    p.add_argument("--af3-gpu-device", type=int, default=None)
    return p.parse_args(argv)


def _discover_checkpoints(args: argparse.Namespace) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for p in args.checkpoint:
        rp = p.resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        if rp not in seen:
            seen.add(rp)
            found.append(rp)
    if args.checkpoints_dir is not None:
        if not args.checkpoints_dir.is_dir():
            raise FileNotFoundError(f"Checkpoints directory not found: {args.checkpoints_dir}")
        for p in sorted(args.checkpoints_dir.glob(args.glob)):
            if not p.is_file() or p.name.startswith("."):
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
    return found


def _merge_af3_shard_receipts(af3_dir: Path, n_workers: int) -> int:
    """Merge ``af3_scores_rank*.jsonl`` shard receipts cleanly into ``af3_scores.jsonl``."""
    af3_dir.mkdir(parents=True, exist_ok=True)
    merged: dict[str, dict[str, Any]] = {}
    master = af3_dir / "af3_scores.jsonl"
    sources = [master, *[af3_dir / f"af3_scores_rank{r}.jsonl" for r in range(n_workers)]]
    for src in sources:
        if not src.is_file():
            continue
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sid = str(row.get("seq_id") or "")
            if sid:
                merged[sid] = row
    if merged:
        tmp = master.with_name(f".{master.name}.tmp-{os.getpid()}")
        tmp.write_text(
            "".join(json.dumps(merged[k], sort_keys=True) + "\n" for k in sorted(merged.keys())),
            encoding="utf-8",
        )
        os.replace(tmp, master)
    return len(merged)


def _build_common_worker_flags(args: argparse.Namespace) -> list[str]:
    flags = [
        "--assets-root",
        str(args.assets_root),
        "--phase-space-models",
        str(args.phase_space_models),
        "--phase-space-arms",
        str(args.phase_space_arms),
        "--phase-space-max-per-cell",
        str(args.phase_space_max_per_cell),
        "--domains",
        str(args.domains),
        "--n-per-stratum-target",
        str(args.n_per_stratum_target),
        "--keep-fractions",
        str(args.keep_fractions),
        "--identity-reference",
        str(args.identity_reference),
        "--batch-size",
        str(args.batch_size),
        "--precision",
        str(args.precision),
        "--seed",
        str(args.seed),
        "--af3-python",
        str(args.af3_python),
        "--af3-script",
        str(args.af3_script),
        "--af3-model-dir",
        str(args.af3_model_dir),
        "--af3-num-diffusion-samples",
        str(args.af3_num_diffusion_samples),
        "--af3-buckets",
        str(args.af3_buckets),
    ]
    if args.af3_jax_cache_dir is not None:
        flags.extend(["--af3-jax-cache-dir", str(args.af3_jax_cache_dir)])
    if args.af3_num_recycles is not None:
        flags.extend(["--af3-num-recycles", str(args.af3_num_recycles)])
    if args.no_resume:
        flags.append("--no-resume")
    return flags


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    ckpts = _discover_checkpoints(args)
    domains = tuple(d.strip() for d in args.domains.split(",") if d.strip())
    keep_fracs = tuple(float(x.strip()) for x in args.keep_fractions.split(",") if x.strip())
    phase_space_arms = tuple(a.strip() for a in args.phase_space_arms.split(",") if a.strip())
    phase_space_models = (
        None
        if args.phase_space_models.strip().lower() == "all"
        else tuple(m.strip() for m in args.phase_space_models.split(",") if m.strip())
    )
    max_cell = None if int(args.phase_space_max_per_cell) <= 0 else int(args.phase_space_max_per_cell)

    buckets = tuple(int(x.strip()) for x in args.af3_buckets.split(",") if x.strip())
    af3_cfg = AF3RunnerConfig(
        python_bin=args.af3_python,
        run_alphafold_py=args.af3_script,
        model_dir=args.af3_model_dir,
        jax_compilation_cache_dir=args.af3_jax_cache_dir,
        num_diffusion_samples=args.af3_num_diffusion_samples,
        num_recycles=args.af3_num_recycles,
        buckets=buckets,
        gpu_device=args.af3_gpu_device,
    )

    t0 = time.perf_counter()
    candidates_jsonl = out_dir / "candidates_pre_af3.jsonl"

    if args.shard_work_only and int(args.num_workers) > 1 and candidates_jsonl.is_file():
        all_cands = [
            json.loads(line)
            for line in candidates_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        aligned_for_af3 = [
            {"seq_id": r["seq_id"], "sequence": r["sequence"]}
            for r in all_cands
            if r.get("aligned") is True and is_canonical_aa20(str(r.get("sequence") or ""))
        ]
        run_af3_single_sequence_batch(
            aligned_for_af3,
            work_dir=out_dir / "af3",
            config=af3_cfg,
            worker_rank=int(args.worker_rank),
            num_workers=int(args.num_workers),
            execute_af3=bool(args.execute_af3),
        )
        return 0

    gpu_ids = resolve_visible_gpu_ids(args.gpus or None)
    use_multi_gpu = (
        not args.shard_work_only
        and not args.no_multi_gpu
        and os.environ.get("PLM_DISABLE_AUTOSPAWN", "0") != "1"
        and int(args.num_workers) == 1
        and not args.device
        and len(gpu_ids) >= 2
    )
    if use_multi_gpu:
        script_path = str(Path(__file__).resolve())
        common_flags = _build_common_worker_flags(args)

        # Phase 1: Ensure candidates_pre_af3.jsonl is built (parallelizing across checkpoints if >=2)
        if args.no_resume or not candidates_jsonl.is_file():
            if len(ckpts) >= 2:
                shard_root = out_dir / ".memory_trap_cand_shards"
                shutil.rmtree(shard_root, ignore_errors=True)
                shard_root.mkdir(parents=True, exist_ok=True)

                def _build_cand_cmd(idx: int, ckpt_p: Path, _gpu_tok: str) -> list[str]:
                    s_dir = shard_root / f"shard_{idx:03d}"
                    cmd = [
                        sys.executable,
                        script_path,
                        *common_flags,
                        "--out-dir",
                        str(s_dir),
                        "--checkpoint",
                        str(ckpt_p),
                        "--no-multi-gpu",
                        "--shard-work-only",
                    ]
                    if args.skip_phase_space_pools or idx > 0:
                        cmd.append("--skip-phase-space-pools")
                    return cmd

                run_multi_gpu_job_queue(
                    ckpts,
                    _build_cand_cmd,
                    gpus=gpu_ids,
                    label="memory-trap-candidates",
                )
                merged_lines: list[str] = []
                for idx in range(len(ckpts)):
                    sc_file = shard_root / f"shard_{idx:03d}" / "candidates_pre_af3.jsonl"
                    if sc_file.is_file():
                        for ln in sc_file.read_text(encoding="utf-8").splitlines():
                            if ln.strip():
                                merged_lines.append(ln + "\n")
                tmp_c = candidates_jsonl.with_name(f".{candidates_jsonl.name}.tmp-{os.getpid()}")
                tmp_c.write_text("".join(merged_lines), encoding="utf-8")
                os.replace(tmp_c, candidates_jsonl)
                shutil.rmtree(shard_root, ignore_errors=True)
            else:
                run_memory_trap_pipeline(
                    repo_root=Path(args.assets_root),
                    out_dir=out_dir,
                    controlled_checkpoints=ckpts,
                    include_phase_space_pools=not bool(args.skip_phase_space_pools),
                    phase_space_models=phase_space_models,
                    phase_space_arms=phase_space_arms,
                    phase_space_max_per_cell=max_cell,
                    domains=domains,
                    n_per_stratum_target=args.n_per_stratum_target,
                    keep_fractions=keep_fracs,
                    identity_reference=args.identity_reference,
                    batch_size=args.batch_size,
                    precision=args.precision,
                    seed=args.seed,
                    device=device,
                    af3_config=af3_cfg,
                    execute_af3=False,
                    worker_rank=0,
                    num_workers=1,
                    resume=not bool(args.no_resume),
                )

        # Phase 2: Spawn N_GPU AF3 / staging shard workers via run_multi_gpu_job_queue
        n_gpu = len(gpu_ids)

        def _build_af3_shard_cmd(_idx: int, rank: int, _gpu_tok: str) -> list[str]:
            cmd = [
                sys.executable,
                script_path,
                *common_flags,
                "--out-dir",
                str(out_dir),
                "--worker-rank",
                str(rank),
                "--num-workers",
                str(n_gpu),
                "--af3-gpu-device",
                "0",
                "--no-multi-gpu",
                "--shard-work-only",
            ]
            if args.skip_phase_space_pools:
                cmd.append("--skip-phase-space-pools")
            if args.execute_af3:
                cmd.append("--execute-af3")
            return cmd

        run_multi_gpu_job_queue(
            list(range(n_gpu)),
            _build_af3_shard_cmd,
            gpus=gpu_ids,
            label="memory-trap-shards",
        )
        _merge_af3_shard_receipts(out_dir / "af3", n_gpu)

        summary = run_memory_trap_pipeline(
            repo_root=Path(args.assets_root),
            out_dir=out_dir,
            controlled_checkpoints=ckpts,
            include_phase_space_pools=not bool(args.skip_phase_space_pools),
            phase_space_models=phase_space_models,
            phase_space_arms=phase_space_arms,
            phase_space_max_per_cell=max_cell,
            domains=domains,
            n_per_stratum_target=args.n_per_stratum_target,
            keep_fractions=keep_fracs,
            identity_reference=args.identity_reference,
            batch_size=args.batch_size,
            precision=args.precision,
            seed=args.seed,
            device=device,
            af3_config=af3_cfg,
            execute_af3=False,
            worker_rank=0,
            num_workers=1,
            resume=True,
        )
        print(
            f"[run_memory_trap_eval] evaluated {summary['n_candidates_aligned']} aligned candidates "
            f"({summary['stratum_counts']}) across {n_gpu} shard workers in {time.perf_counter() - t0:.1f}s -> "
            f"{out_dir / 'memory_trap_summary.json'}",
            flush=True,
        )
        return 0

    summary = run_memory_trap_pipeline(
        repo_root=Path(args.assets_root),
        out_dir=out_dir,
        controlled_checkpoints=ckpts,
        include_phase_space_pools=not bool(args.skip_phase_space_pools),
        phase_space_models=phase_space_models,
        phase_space_arms=phase_space_arms,
        phase_space_max_per_cell=max_cell,
        domains=domains,
        n_per_stratum_target=args.n_per_stratum_target,
        keep_fractions=keep_fracs,
        identity_reference=args.identity_reference,
        batch_size=args.batch_size,
        precision=args.precision,
        seed=args.seed,
        device=device,
        af3_config=af3_cfg,
        execute_af3=bool(args.execute_af3 and not args.shard_work_only),
        worker_rank=args.worker_rank,
        num_workers=args.num_workers,
        resume=not bool(args.no_resume),
    )
    print(
        f"[run_memory_trap_eval] evaluated {summary['n_candidates_aligned']} aligned candidates "
        f"({summary['stratum_counts']}) in {time.perf_counter() - t0:.1f}s -> "
        f"{out_dir / 'memory_trap_summary.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
