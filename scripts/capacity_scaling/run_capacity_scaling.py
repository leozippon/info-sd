"""Run one JSON task on CPU, CUDA or a torchrun process group."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.trainer import run_capacity_scaling, valid_receipt


def read_manifest(path):
    path = Path(path)
    if not valid_receipt(path):
        raise ValueError("Manifest checksum mismatch or missing sidecar")
    return json.loads(path.read_text())["tasks"]


def run_task(task, device="cuda"):
    local = int(os.environ.get("LOCAL_RANK", 0))
    if device == "cuda":
        torch.cuda.set_device(local)
    distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if distributed:
        dist.init_process_group("nccl" if device == "cuda" else "gloo")
    try:
        run_capacity_scaling(task, device=torch.device("cuda", local) if device == "cuda" else "cpu")
    finally:
        if distributed:
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--task", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    task = json.loads(args.task.read_text()) if args.task else read_manifest(args.manifest)[args.task_index]
    run_task(task, args.device)


if __name__ == "__main__":
    main()
