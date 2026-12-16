"""Shared single-source multi-GPU / DDP parallel evaluation runtime.

Provides deterministic sharding, exact ``float64`` sufficient-statistic reductions,
distributed golden-section temperature calibration, automatic ``torchrun`` multi-GPU
re-execution for single-checkpoint evaluation suites, and a dynamic work-stealing
multi-GPU subprocess pool for multi-checkpoint / multi-model evaluation queues.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import heapq
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

LN2: float = math.log(2.0)
DEFAULT_EVAL_DDP_TIMEOUT_MINUTES: int = 20


@dataclass(frozen=True)
class EvalDistContext:
    """Resolved distributed evaluation context."""

    rank: int
    world_size: int
    local_rank: int
    is_distributed: bool

    @property
    def is_rank0(self) -> bool:
        return self.rank == 0


@dataclass(frozen=True)
class CanonicalBatch:
    """Deterministic batch slice preserving single-GPU start offsets and padding shapes."""

    batch_idx: int
    start: int
    indices: np.ndarray


def resolve_eval_dist_context(
    rank: int | None = None,
    world_size: int | None = None,
    local_rank: int | None = None,
) -> EvalDistContext:
    """Resolve active ``torch.distributed`` state or explicit rank/world_size overrides."""
    dist_ready = dist.is_available() and dist.is_initialized()
    if world_size is None:
        ws = int(dist.get_world_size()) if dist_ready else 1
    else:
        ws = max(1, int(world_size))
    if rank is None:
        rk = int(dist.get_rank()) if (dist_ready and ws > 1) else 0
    else:
        rk = int(rank) if ws > 1 else 0
    if local_rank is None:
        env_lr = os.environ.get("LOCAL_RANK")
        lr = int(env_lr) if env_lr is not None else (rk % max(1, torch.cuda.device_count() or 1))
    else:
        lr = int(local_rank)
    return EvalDistContext(
        rank=rk,
        world_size=ws,
        local_rank=lr,
        is_distributed=bool(dist_ready and ws > 1),
    )


def init_standalone_eval_dist(
    *,
    preferred_device: str | None = None,
    timeout_minutes: int = DEFAULT_EVAL_DDP_TIMEOUT_MINUTES,
) -> tuple[EvalDistContext, torch.device, bool]:
    """Initialize ``torch.distributed`` if launched via ``torchrun``; return ``(ctx, device, owns_pg)``."""
    from datetime import timedelta

    owns_pg = False
    ws_env = int(os.environ.get("WORLD_SIZE", "1"))
    if ws_env > 1 and not dist.is_initialized():
        lr = int(os.environ.get("LOCAL_RANK", "0"))
        use_cuda = torch.cuda.is_available() and (preferred_device is None or not str(preferred_device).startswith("cpu"))
        if use_cuda:
            torch.cuda.set_device(lr)
            backend = "nccl"
        else:
            backend = "gloo"
        timeout_min = max(1, int(os.environ.get("PLM_DDP_TIMEOUT_MINUTES", str(timeout_minutes))))
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=timeout_min))
        owns_pg = True

    ctx = resolve_eval_dist_context()
    if ctx.world_size > 1 and torch.cuda.is_available() and (preferred_device is None or not str(preferred_device).startswith("cpu")):
        torch.cuda.set_device(ctx.local_rank)
        dev = torch.device(f"cuda:{ctx.local_rank}")
    elif preferred_device and preferred_device != "auto":
        dev = torch.device(preferred_device)
        if dev.type == "cuda" and dev.index is not None:
            torch.cuda.set_device(dev.index)
    elif torch.cuda.is_available():
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
    return ctx, dev, owns_pg


def cleanup_standalone_eval_dist(owns_pg: bool) -> None:
    """Cleanly destroy a process group initialized by ``init_standalone_eval_dist``.

    Intentionally omits ``dist.barrier()`` so rank-local exceptions unwind immediately without
    masking Python tracebacks behind a multi-hour NCCL/Gloo collective timeout.
    """
    if owns_pg and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def build_canonical_batches(
    n_items: int,
    batch_size: int,
    order_idx: Sequence[int] | np.ndarray | None = None,
) -> list[CanonicalBatch]:
    """Build canonical microbatches with identical membership and start offsets as ``world_size=1``."""
    n_tot = int(n_items)
    if n_tot <= 0:
        return []
    bsz = max(1, int(batch_size))
    if order_idx is None:
        base = np.arange(n_tot, dtype=np.int64)
    else:
        base = np.asarray(order_idx, dtype=np.int64)
        if base.size != n_tot:
            raise ValueError(f"order_idx length {base.size} != n_items {n_tot}")
    out: list[CanonicalBatch] = []
    for b_idx, start in enumerate(range(0, n_tot, bsz)):
        out.append(
            CanonicalBatch(
                batch_idx=b_idx,
                start=int(start),
                indices=base[start : start + bsz],
            )
        )
    return out


def stripe_canonical_batches(
    batches: Sequence[CanonicalBatch],
    rank: int = 0,
    world_size: int = 1,
) -> list[CanonicalBatch]:
    """Assign length-sorted canonical batches across ranks via ``batches[rank::world_size]``."""
    ws = max(1, int(world_size))
    if ws <= 1:
        return list(batches)
    rk = int(rank)
    return list(batches[rk::ws])


def lpt_partition_indices(
    costs: Sequence[float],
    rank: int = 0,
    world_size: int = 1,
) -> list[int]:
    """Longest-Processing-Time-first greedy bin packing of item indices across ``world_size`` ranks.

    Returns assigned item indices sorted in ascending canonical order so intra-rank execution is
    completely deterministic while balancing skewed assay/domain workloads across GPUs.
    """
    n_items = len(costs)
    ws = max(1, int(world_size))
    if n_items == 0:
        return []
    if ws <= 1:
        return list(range(n_items))
    rk = int(rank)
    if not (0 <= rk < ws):
        raise ValueError(f"Invalid rank={rk} for world_size={ws}")

    ranked_items = sorted(
        range(n_items),
        key=lambda idx: (-float(costs[idx]), int(idx)),
    )
    heap: list[tuple[float, int]] = [(0.0, w) for w in range(ws)]
    heapq.heapify(heap)
    bins: list[list[int]] = [[] for _ in range(ws)]
    for item_idx in ranked_items:
        cur_load, worker_id = heapq.heappop(heap)
        bins[worker_id].append(item_idx)
        heapq.heappush(heap, (cur_load + max(0.0, float(costs[item_idx])), worker_id))
    return sorted(bins[rk])


def _collective_device(device: torch.device | None = None) -> torch.device:
    if not (dist.is_available() and dist.is_initialized()):
        return torch.device("cpu")
    backend = dist.get_backend()
    if backend == "nccl":
        if device is not None and device.type == "cuda":
            return device
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


def all_reduce_sum_f64(
    values: Sequence[float] | np.ndarray,
    *,
    device: torch.device | None = None,
    is_distributed: bool | None = None,
) -> np.ndarray:
    """Exact ``float64`` ``SUM`` reduction across all ranks (no-op when ``world_size == 1``)."""
    arr = np.asarray(values, dtype=np.float64).copy()
    do_dist = (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1) if is_distributed is None else bool(is_distributed)
    if not do_dist:
        return arr
    c_dev = _collective_device(device)
    t = torch.from_numpy(arr).to(device=c_dev, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.cpu().numpy()


def gather_indexed_objects(
    local_pairs: Sequence[tuple[int, Any]],
    *,
    is_distributed: bool | None = None,
) -> list[tuple[int, Any]]:
    """Gather ``(canonical_index, payload)`` pairs across all ranks and sort by ``canonical_index``."""
    do_dist = (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1) if is_distributed is None else bool(is_distributed)
    if not do_dist:
        return sorted(local_pairs, key=lambda kv: int(kv[0]))
    ws = dist.get_world_size()
    gathered: list[list[tuple[int, Any]] | None] = [None] * ws
    dist.all_gather_object(gathered, list(local_pairs))
    merged: list[tuple[int, Any]] = []
    for chunk in gathered:
        if chunk:
            merged.extend(chunk)
    merged.sort(key=lambda kv: int(kv[0]))
    return merged


def gather_indexed_objects_to_rank0(
    local_pairs: Sequence[tuple[int, Any]],
    *,
    dst: int = 0,
    is_distributed: bool | None = None,
) -> list[tuple[int, Any]]:
    """Gather ``(canonical_index, payload)`` pairs ONLY to ``dst`` (default rank 0) and sort by index.

    Non-destination ranks return ``[]`` without allocating or deserializing full-dataset
    feature arrays in RAM.
    """
    do_dist = (
        (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)
        if is_distributed is None
        else bool(is_distributed)
    )
    if not do_dist:
        return sorted(local_pairs, key=lambda kv: int(kv[0]))
    ws = dist.get_world_size()
    rk = dist.get_rank()
    target = int(dst)
    gathered: list[list[tuple[int, Any]] | None] | None = [None] * ws if rk == target else None
    dist.gather_object(list(local_pairs), gathered, dst=target)
    if rk != target or gathered is None:
        return []
    merged: list[tuple[int, Any]] = []
    for chunk in gathered:
        if chunk:
            merged.extend(chunk)
    merged.sort(key=lambda kv: int(kv[0]))
    return merged


def broadcast_object_from_rank0(
    obj: Any,
    *,
    is_distributed: bool | None = None,
) -> Any:
    """Broadcast a picklable Python object from rank 0 to all ranks."""
    do_dist = (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1) if is_distributed is None else bool(is_distributed)
    if not do_dist:
        return obj
    box = [obj if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


@torch.no_grad()
def compute_distributed_temperature_calibrated_bits(
    logits: torch.Tensor | None,
    targets: torch.Tensor | None,
    valid_mask: torch.Tensor | None = None,
    *,
    weights: torch.Tensor | None = None,
    log_tau_bounds: tuple[float, float] = (-4.0, 6.0),
    n_iter: int = 32,
    chunk_size: int = 262_144,
    device: torch.device | None = None,
    is_distributed: bool | None = None,
) -> dict[str, float | bool | tuple[float, float]]:
    """Distributed exact golden-section scalar temperature calibration (Eq. 3b).

    Keeps token logits local on each rank and reduces only two ``float64`` scalars per
    golden-section step, guaranteeing ``float64`` equivalence with single-GPU calibration
    even when a subset of ranks holds zero tokens.
    """
    if logits is None or targets is None or int(targets.numel()) == 0:
        flat_logits = torch.empty((0, 1), dtype=torch.float32)
        flat_targets = torch.empty((0,), dtype=torch.long)
        flat_weights: torch.Tensor | None = None
    elif valid_mask is not None:
        flat_mask = valid_mask.reshape(-1).bool()
        flat_logits = logits.reshape(-1, logits.shape[-1])[flat_mask]
        flat_targets = targets.reshape(-1)[flat_mask]
        flat_weights = weights.reshape(-1)[flat_mask].float() if weights is not None else None
    else:
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_targets = targets.reshape(-1)
        flat_weights = weights.reshape(-1).float() if weights is not None else None

    n_local = int(flat_targets.numel())
    has_weights_flag = 1.0 if weights is not None else 0.0
    local_w_sum = (
        float(flat_weights.to(dtype=torch.float64).sum().item())
        if (flat_weights is not None and n_local > 0)
        else float(n_local)
    )
    meta_red = all_reduce_sum_f64(
        [float(n_local), float(local_w_sum), has_weights_flag],
        device=device,
        is_distributed=is_distributed,
    )
    n_global = int(round(float(meta_red[0])))
    global_w_sum = float(meta_red[1])
    use_weights = bool(meta_red[2] > 0.0)
    if n_global <= 0:
        return {
            "raw_bits_per_tok": float("nan"),
            "calibrated_bits_per_tok": float("nan"),
            "optimal_temperature": float("nan"),
            "calibration_excess_bits": float("nan"),
            "Delta_cal": float("nan"),
            "tau_at_bound": False,
            "log_tau_bounds": log_tau_bounds,
        }
    if not use_weights or global_w_sum <= 0.0:
        use_weights = False
        global_w_sum = float(n_global)

    step = max(1, int(chunk_size))

    def _bits_at_log_tau(log_tau: float) -> float:
        inv_tau = math.exp(-float(log_tau))
        local_nll = 0.0
        for s in range(0, n_local, step):
            e = min(n_local, s + step)
            lg = flat_logits[s:e].float() * inv_tau
            tg = flat_targets[s:e].long()
            if not use_weights or flat_weights is None:
                local_nll += float(F.cross_entropy(lg, tg, reduction="none").to(dtype=torch.float64).sum().item())
            else:
                nll_vec = F.cross_entropy(lg, tg, reduction="none").to(dtype=torch.float64)
                w_vec = flat_weights[s:e].to(dtype=torch.float64)
                local_nll += float((nll_vec * w_vec).sum().item())
        tot_nll = float(
            all_reduce_sum_f64([local_nll], device=device, is_distributed=is_distributed)[0]
        )
        return float((tot_nll / global_w_sum) / LN2)

    raw_bits = _bits_at_log_tau(0.0)
    a, b = float(log_tau_bounds[0]), float(log_tau_bounds[1])
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc = _bits_at_log_tau(c)
    fd = _bits_at_log_tau(d)
    for _ in range(int(n_iter)):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = _bits_at_log_tau(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = _bits_at_log_tau(d)

    best_log_tau = 0.5 * (a + b)
    cal_bits = min(raw_bits, _bits_at_log_tau(best_log_tau))
    opt_tau = 1.0 if cal_bits == raw_bits else math.exp(best_log_tau)
    delta_cal = float(max(0.0, raw_bits - cal_bits))
    return {
        "raw_bits_per_tok": float(raw_bits),
        "calibrated_bits_per_tok": float(cal_bits),
        "optimal_temperature": float(opt_tau),
        "calibration_excess_bits": delta_cal,
        "Delta_cal": delta_cal,
        "tau_at_bound": min(abs(best_log_tau - bound) for bound in log_tau_bounds) <= 1e-4,
        "log_tau_bounds": log_tau_bounds,
    }


def resolve_visible_gpu_ids(gpus_spec: str | Sequence[int] | None = None) -> list[str]:
    """Return concrete GPU tokens suitable for per-worker ``CUDA_VISIBLE_DEVICES`` assignment."""
    if gpus_spec is not None:
        if isinstance(gpus_spec, str):
            toks = [t.strip() for t in gpus_spec.split(",") if t.strip()]
            if toks:
                return toks
        else:
            toks = [str(int(x)) for x in gpus_spec]
            if toks:
                return toks

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        cvd_strip = cvd.strip()
        if cvd_strip == "" or cvd_strip == "-1":
            return []
        return [t.strip() for t in cvd_strip.split(",") if t.strip()]

    if not torch.cuda.is_available():
        return []
    n_dev = int(torch.cuda.device_count())
    return [str(i) for i in range(n_dev)]


def _find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _extract_flag_value(argv: Sequence[str], flag: str) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def maybe_autospawn_torchrun(
    argv: Sequence[str] | None = None,
    *,
    script_path: str | Path | None = None,
    min_gpus: int = 2,
    extra_env: Mapping[str, str] | None = None,
) -> int | None:
    """Automatically re-launch current script under ``torchrun --standalone`` when >=2 GPUs exist.

    Returns ``None`` if the caller should proceed in-process (already inside ``WORLD_SIZE``,
    CPU-only, ``--no-multi-gpu`` passed, or explicit single-GPU ``--device cuda:<k>`` requested
    without ``PLM_FORCE_MULTI_GPU=1``), or returns the child ``torchrun`` exit code.
    """
    if os.environ.get("WORLD_SIZE") is not None or os.environ.get("PLM_AUTOSPAWNED_TORCHRUN") == "1":
        return None
    if os.environ.get("PLM_DISABLE_AUTOSPAWN", "0") == "1":
        return None

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--no-multi-gpu" in raw_argv or "--single-gpu" in raw_argv:
        return None

    explicit_dev = _extract_flag_value(raw_argv, "--device")
    force_mgpu = os.environ.get("PLM_FORCE_MULTI_GPU", "0") == "1"
    if explicit_dev is not None and not force_mgpu:
        dev_low = explicit_dev.strip().lower()
        if dev_low.startswith("cpu"):
            return None
        if dev_low.startswith("cuda:") and dev_low != "cuda:auto":
            return None

    gpus_flag = _extract_flag_value(raw_argv, "--gpus")
    vis_gpus = resolve_visible_gpu_ids(gpus_flag)
    if len(vis_gpus) < max(2, int(min_gpus)):
        return None

    py_bin = Path(sys.executable).resolve()
    torchrun_bin = py_bin.parent / "torchrun"
    if not torchrun_bin.is_file():
        found = shutil.which("torchrun")
        if not found:
            return None
        torchrun_bin = Path(found)

    target_script = str(Path(sys.argv[0] if script_path is None else script_path).resolve())
    port = _find_free_tcp_port()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(vis_gpus)
    env["PLM_AUTOSPAWNED_TORCHRUN"] = "1"
    env.setdefault("OMP_NUM_THREADS", "4")
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})

    cmd = [
        str(torchrun_bin),
        "--standalone",
        f"--nproc_per_node={len(vis_gpus)}",
        f"--master_port={port}",
        target_script,
        *raw_argv,
    ]
    print(
        f"[distributed-eval] Auto-spawning multi-GPU torchrun across {len(vis_gpus)} GPUs ({','.join(vis_gpus)})...",
        flush=True,
    )
    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)


def run_multi_gpu_job_queue(
    jobs: Sequence[Any],
    build_cmd_fn: Callable[[int, Any, str], Sequence[str]],
    *,
    gpus: str | Sequence[int] | None = None,
    poll_sec: float = 0.20,
    extra_env: Mapping[str, str] | None = None,
    fail_fast: bool = True,
    label: str = "multi-gpu-queue",
) -> list[dict[str, Any]]:
    """Execute independent evaluation jobs across all visible GPUs with dynamic work-stealing.

    Each idle GPU pops the next pending job and runs ``build_cmd_fn(job_idx, job, gpu_token)``
    with ``CUDA_VISIBLE_DEVICES=<gpu_token>`` (and ``PLM_DISABLE_AUTOSPAWN=1`` so inner workers
    never recursively spawn ``torchrun``). Raises ``RuntimeError`` on non-zero exit when
    ``fail_fast=True``.
    """
    if not jobs:
        return []

    gpu_tokens = resolve_visible_gpu_ids(gpus)
    if not gpu_tokens:
        gpu_tokens = [""]  # CPU fallback single slot

    n_slots = min(len(gpu_tokens), len(jobs))
    free_gpus: deque[str] = deque(gpu_tokens[:n_slots])
    pending: deque[tuple[int, Any]] = deque(enumerate(jobs))
    running: list[tuple[subprocess.Popen[str], int, Any, str, float]] = []
    receipts: list[dict[str, Any]] = []

    base_env = os.environ.copy()
    base_env["PLM_DISABLE_AUTOSPAWN"] = "1"
    base_env.setdefault("OMP_NUM_THREADS", "4")
    if extra_env:
        base_env.update({str(k): str(v) for k, v in extra_env.items()})

    print(
        f"[{label}] Dispatching {len(jobs)} jobs across {n_slots} worker slot(s) "
        f"(gpus={','.join(g or 'cpu' for g in gpu_tokens[:n_slots])})...",
        flush=True,
    )

    try:
        while pending or running:
            while pending and free_gpus:
                gpu_tok = free_gpus.popleft()
                job_idx, job_item = pending.popleft()
                cmd = [str(x) for x in build_cmd_fn(job_idx, job_item, gpu_tok)]
                w_env = base_env.copy()
                if gpu_tok != "":
                    w_env["CUDA_VISIBLE_DEVICES"] = gpu_tok
                proc = subprocess.Popen(cmd, env=w_env)
                running.append((proc, job_idx, job_item, gpu_tok, time.perf_counter()))

            still_running: list[tuple[subprocess.Popen[str], int, Any, str, float]] = []
            failed_rec: dict[str, Any] | None = None
            for proc, job_idx, job_item, gpu_tok, t_start in running:
                rc = proc.poll()
                if rc is None:
                    still_running.append((proc, job_idx, job_item, gpu_tok, t_start))
                    continue
                dt = round(time.perf_counter() - t_start, 2)
                free_gpus.append(gpu_tok)
                rec = {
                    "job_index": int(job_idx),
                    "gpu": gpu_tok or "cpu",
                    "returncode": int(rc),
                    "wall_sec": dt,
                    "cmd": proc.args,
                }
                receipts.append(rec)
                if rc != 0 and fail_fast and failed_rec is None:
                    failed_rec = rec
            running = still_running

            if failed_rec is not None:
                for proc, *_ in running:
                    proc.terminate()
                for proc, *_ in running:
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()
                raise RuntimeError(
                    f"[{label}] Worker job {failed_rec['job_index']} on GPU '{failed_rec['gpu']}' "
                    f"failed with exit code {failed_rec['returncode']}: {failed_rec['cmd']}"
                )

            if running:
                time.sleep(max(0.02, float(poll_sec)))
    except BaseException:
        for proc, *_ in running:
            if proc.poll() is None:
                proc.terminate()
        raise

    receipts.sort(key=lambda r: int(r["job_index"]))
    return receipts
