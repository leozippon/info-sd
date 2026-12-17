"""Expand the clustered study into independent, resumable tasks."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.infosd.capacity_scaling.backbones import ARCH_NAMES, LADDER_RUNGS
from src.infosd.core.io import write_json_with_sha256

DEFAULT_CONFIG = ROOT / "configs/capacity_scaling/clustered_scaling_study.json"
WAVES = ("primary_ar", "primary_mlm", "secondary", "full")


def _rungs(spec, prefix=""):
    lo = LADDER_RUNGS.index(spec.get(prefix + "min_rung", LADDER_RUNGS[0]))
    hi = LADDER_RUNGS.index(spec.get(prefix + "max_rung", LADDER_RUNGS[-1]))
    if lo > hi:
        raise ValueError(f"Reversed rung window for {spec['name']}")
    return LADDER_RUNGS[lo : hi + 1]


def _variants(config, spec, name, wave):
    if spec.get("is_random_pool"):
        if wave in ("secondary", "full"):
            yield name, spec["role"], {}, config["objectives"], _rungs(spec)
        return
    if wave in ("primary_ar", "full"):
        yield name, spec["role"], {}, ("ar",), _rungs(spec)
    if wave in ("primary_mlm", "full") and spec.get("primary_mlm"):
        yield name, spec["role"], {}, ("mlm_15",), _rungs(spec)
    if name == "m64_16m" and wave in ("secondary", "full"):
        for key, options in config["secondary"].items():
            yield f"{name}_{key}", "secondary", options, ("mlm_15",), _rungs(spec, "secondary_")


def make_task(
    config, dataset, role, arch, obj, rung, options, train, homolog, folds, random_pool, d, large
):
    """Keep trainer inputs and resumable output paths identical across studies."""
    stem = Path(dataset) / arch / obj / rung
    return dict(
        dataset=dataset,
        role=role,
        arch=arch,
        objective=obj,
        rung=rung,
        model=options,
        compile=True,
        early_stop=True,
        train_path=str(train),
        holdout_H_paths=homolog,
        holdout_F_paths=folds,
        is_random_pool=random_pool,
        gpus_per_task=large if d >= 15000000 and rung >= "r11" else 1,
        output_path=str((Path(config["output_root"]) / stem).with_suffix(".json")),
        checkpoint_path=str((Path(config["checkpoint_root"]) / stem).with_suffix(".pt")),
    )


def build_manifest(config, wave, *, large_task_gpus=None):
    large = config["large_task_gpus"] if large_task_gpus is None else large_task_gpus
    if wave not in WAVES or large < 1:
        raise ValueError("Invalid wave or GPU count")
    root = Path(config["data_root"])
    folds = [str(root / config["holdout_F"].format(split=s)) for s in range(3)]
    tasks = {}
    for spec in config["datasets"]:
        for value in spec.get("values", [None]):
            name = spec["name"].format(value=value)
            train = root / spec["train"].format(value=value)
            base = root if "/" in spec["holdout_H"] else train.parent
            homolog = [str(base / spec["holdout_H"].format(value=value, split=s)) for s in range(3)]
            d = spec.get("D", 0)
            for dataset, role, options, objectives, rungs in _variants(config, spec, name, wave):
                for arch, obj, rung in itertools.product(ARCH_NAMES, objectives, rungs):
                    task = make_task(
                        config,
                        dataset,
                        role,
                        arch,
                        obj,
                        rung,
                        options,
                        train,
                        homolog,
                        folds,
                        spec.get("is_random_pool", False),
                        d,
                        large,
                    )
                    stem = task["output_path"]
                    if tasks.setdefault(stem, task) != task:
                        raise ValueError(f"Conflicting tasks for {stem}")
    return dict(wave=wave, tasks=list(tasks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--wave", choices=WAVES, required=True)
    parser.add_argument("--large-task-gpus", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(
        json.loads(args.config.read_text()), args.wave, large_task_gpus=args.large_task_gpus
    )
    write_json_with_sha256(args.output, manifest)


if __name__ == "__main__":
    main()
