"""Score a winning checkpoint or compare paired singleton and clustered likelihoods."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.backbones import build_backbone
from src.infosd.capacity_scaling.denovo_showdown import analyze_denovo_showdown, evaluate_showdown
from src.infosd.capacity_scaling.explicit_priors import load_frozen_base_prior
from src.infosd.core.io import sha256_file, write_json_with_sha256
from src.infosd.distributed_eval import cleanup_standalone_eval_dist, init_standalone_eval_dist


def score(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "winning_step" not in state:
        raise ValueError("Expected a final checkpoint")
    calibrated = (state.get("calibration_status") == "ok" and state["winning_step"] is not None
                  and state.get("temperature") is not None)
    if not calibrated and not args.allow_uncalibrated_raw:
        raise ValueError("Checkpoint lacks a calibrated winner. Use --allow-uncalibrated-raw for raw scores only")
    task = state["config"]
    summary_path = args.summary or args.output.with_suffix(".json")
    if args.output.suffix != ".npz" or summary_path.suffix != ".json":
        raise ValueError("Expected .npz scores and a .json summary")
    if "output_path" in task and summary_path.absolute() == Path(task["output_path"]).absolute():
        raise ValueError("Benchmark summary would overwrite the training receipt")
    model = build_backbone(task["arch"], task["rung"], task["objective"], **task.get("model", {}))
    if task.get("base_prior_path"):
        model.set_base_prior(load_frozen_base_prior(task["base_prior_path"],
                                                    expected_sha256=task.get("base_prior_sha256")))
    model.load_state_dict(state["model"])
    options = (task.get("eval_benchmarks") or {}).copy()
    options.update(sidecar_path=args.output)
    for key in ("megascale_path", "proteingym_path", "batch_tokens", "milestone_only", "zero_homology_audit_path",
                "exact_variant_pll"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if not options.get("megascale_path") or not options.get("proteingym_path"):
        raise ValueError("Both benchmark paths are required")
    _, device, owns = init_standalone_eval_dist(preferred_device=args.device)
    try:
        summary = evaluate_showdown(
            model.to(device), task, options, winning_step=state["winning_step"] if calibrated else None,
            calibration_status="ok" if calibrated else "refused_miscalibrated",
            temperature=state["temperature"] if calibrated else None, train_unigram_logp=state["train_unigram_logp"],
            train_sha256=state.get("train_sha256") or sha256_file(task["train_path"]),
        )
        if summary is not None:
            write_json_with_sha256(summary_path, summary)
    finally:
        cleanup_standalone_eval_dist(owns)


def _sidecars(paths):
    for path in paths:
        if path.is_dir():
            yield from sorted(path.rglob("*.npz"))
        else:
            yield path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    scoring = modes.add_parser("score")
    scoring.add_argument("--checkpoint", type=Path, required=True)
    scoring.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    scoring.add_argument("--megascale", dest="megascale_path", type=Path)
    scoring.add_argument("--proteingym", dest="proteingym_path", type=Path)
    scoring.add_argument("--batch-tokens", type=int)
    scoring.add_argument("--milestone-only", action="store_true", default=None)
    scoring.add_argument("--exact-variant-pll", action="store_true", default=None)
    scoring.add_argument("--allow-uncalibrated-raw", action="store_true")
    scoring.add_argument("--summary", type=Path)
    analysis = modes.add_parser("analyze")
    analysis.add_argument("--global-sidecars", type=Path, nargs="+", required=True)
    analysis.add_argument("--full-sidecars", type=Path, nargs="+", required=True)
    analysis.add_argument("--raw", action="store_true")
    for subparser in (scoring, analysis):
        subparser.add_argument("--audit", dest="zero_homology_audit_path", type=Path)
        subparser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "score":
        score(args)
    else:
        report = analyze_denovo_showdown(_sidecars(args.global_sidecars), _sidecars(args.full_sidecars),
                                         audit=args.zero_homology_audit_path, use_calibrated=not args.raw)
        write_json_with_sha256(args.output, report)


if __name__ == "__main__":
    main()
