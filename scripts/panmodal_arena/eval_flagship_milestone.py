#!/usr/bin/env python3
"""Staged milestone evaluation of one `PanModalArenaModel` checkpoint into compact JSON receipts.

Subcommands:
  run      Evaluate a Stage-3 flagship `ckpt_tok_*.pt` or a Step-2 arena `<run_id>.ckpt.pt` (auto-spawns torchrun on
           all visible GPUs). Stages: tiers, probes, megascale, domainome, proteingym217 (`--preset standard`) and
           additionally cath42, pfmbench_core (`--preset key`). Each stage writes `<output-dir>/<stage>.json` (+ .sha256)
           and is skipped on rerun; `milestone_summary.json` lists every stage's status. Exit code 0 only when every
           requested stage is complete.
             python scripts/panmodal_arena/eval_flagship_milestone.py run --checkpoint <ckpt.pt> \
               --output-dir <dir> --preset standard --natural-bundle-dir <step2_natural_bundle> \
               --domainome-cohort-json <cohort.json> --proteingym-ref-csv <DMS_substitutions.csv> \
               --proteingym-dms-dir <DMS_ProteinGym_substitutions>
  request  Write a milestone evaluation request marker (stdlib only; meant for the trainer's
           `--milestone-async-eval-cmd`, see `scripts/cluster_ops/watch_milestone_eval_requests.py`).
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REQUEST_SCHEMA: str = "infosd_milestone_eval_request"
REQUEST_SUFFIX: str = ".eval_request.json"
# Marker strings become file names and shell words of the evaluation job command.
SAFE_PATH_RE: re.Pattern[str] = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*")
REQUEST_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "run_id",
        "track",
        "milestone_stem",
        "checkpoint_relpath",
        "realized_tokens_seen",
        "global_step",
        "requested_utc",
    }
)


# --------------------------------------------------------------------------- #
# Request markers (stdlib only: written on the training node, parsed on the hub)
# --------------------------------------------------------------------------- #


def request_marker_name(track: str, milestone_stem: str) -> str:
    return f"{track}_{milestone_stem}{REQUEST_SUFFIX}"


def build_request(
    *,
    checkpoint_path: Path,
    output_dir: Path,
    run_id: str,
    track: str,
    milestone_stem: str,
    realized_tokens: int,
    global_step: int,
) -> dict[str, Any]:
    """Build a marker that names the checkpoint relative to the run's output root, so any mirror can resolve it."""
    rel = os.path.relpath(Path(checkpoint_path).resolve(), Path(output_dir).resolve())
    if rel.startswith(".."):
        raise ValueError(f"Checkpoint {checkpoint_path} is not under the run output root {output_dir}")
    return {
        "schema": REQUEST_SCHEMA,
        "run_id": str(run_id),
        "track": str(track),
        "milestone_stem": str(milestone_stem),
        "checkpoint_relpath": Path(rel).as_posix(),
        "realized_tokens_seen": int(realized_tokens),
        "global_step": int(global_step),
        "requested_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def validate_request(doc: Any) -> dict[str, Any]:
    """Return `doc` if it is a well-formed request marker, else raise ValueError."""
    if not isinstance(doc, Mapping) or set(doc) != REQUEST_KEYS or doc.get("schema") != REQUEST_SCHEMA:
        raise ValueError("not a milestone evaluation request marker")
    for key in ("run_id", "track", "milestone_stem", "checkpoint_relpath"):
        val = doc[key]
        if not isinstance(val, str) or not SAFE_PATH_RE.fullmatch(val):
            raise ValueError(f"request field {key!r} must be a non-empty string of [A-Za-z0-9_./-]")
    rel = Path(doc["checkpoint_relpath"])
    if "/" in doc["run_id"] + doc["track"] + doc["milestone_stem"]:
        raise ValueError("request run_id, track and milestone_stem must not contain '/'")
    if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".pt":
        raise ValueError("request checkpoint_relpath must be a relative .pt path inside the run output root")
    for key in ("realized_tokens_seen", "global_step"):
        if type(doc[key]) is not int or doc[key] < 0:
            raise ValueError(f"request field {key!r} must be a non-negative integer")
    return dict(doc)


def write_request(milestones_dir: Path, doc: Mapping[str, Any]) -> Path:
    """Atomically write the marker as `<milestones_dir>/<track>_<stem>.eval_request.json`."""
    validate_request(doc)
    out_dir = Path(milestones_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / request_marker_name(str(doc["track"]), str(doc["milestone_stem"]))
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(out_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(dict(doc), fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


# --------------------------------------------------------------------------- #
# Stage plans (heavy imports stay inside `run_milestone_eval`)
# --------------------------------------------------------------------------- #


def _file_digest(path: Path | None, what: str) -> str:
    from src.infosd.supply_demand.corpus import sha256_file

    if path is None:
        raise FileNotFoundError(f"{what} was not given")
    if not Path(path).is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    return sha256_file(Path(path))


def _proteingym_asset_digest(ref_csv: Path, dms_dir: Path) -> dict[str, Any]:
    """Digest the reference CSV and every per-assay CSV it names; fail fast when any assay file is missing."""
    import csv
    import hashlib

    from src.infosd.supply_demand.corpus import sha256_file

    _file_digest(ref_csv, "--proteingym-ref-csv")
    if dms_dir is None or not Path(dms_dir).is_dir():
        raise FileNotFoundError(f"--proteingym-dms-dir not given or not a directory: {dms_dir}")
    with Path(ref_csv).open("r", encoding="utf-8") as fh:
        names = sorted(str(row["DMS_filename"]).strip() for row in csv.DictReader(fh))
    missing = [n for n in names if not (Path(dms_dir) / n).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} ProteinGym assay CSVs missing from {dms_dir}: {missing[:3]}")
    listing = "\n".join(f"{sha256_file(Path(dms_dir) / n)}  {n}" for n in names)
    return {
        "reference_csv_sha256": sha256_file(Path(ref_csv)),
        "n_reference_assays": len(names),
        "assay_csv_listing_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
    }


def _bundle_digest(bundle_dir: Path) -> dict[str, Any]:
    root = Path(bundle_dir)
    return {
        "bundle_manifest_sha256": _file_digest(root / "bundle_manifest.json", "tier bundle manifest"),
        "megascale_sha256": _file_digest(root / "benchmarks" / "megascale_ddg.json.gz", "tier bundle MegaScale panel"),
        "contacts_meta_sha256": _file_digest(root / "benchmarks" / "unseen_fold_contacts_meta.json", "tier bundle contacts"),
        "contacts_npz_sha256": _file_digest(root / "benchmarks" / "unseen_fold_contacts.npz", "tier bundle contacts"),
    }


def _proteingym_strata_payload(bundle_dir: Path, ref_csv: Path) -> dict[str, Any]:
    """Give every reference assay an explicit stratum: the tier bundle's fold stratum, else `not_in_tier_bundle`.

    `evaluate_full_217_proteingym` labels assays absent from its map with a leakage-shield claim that does not hold
    for an arbitrary checkpoint, so the map must cover all reference assays.
    """
    import csv

    from src.infosd.supply_demand.corpus import Stage2Bundle

    bundle_pg = Stage2Bundle(bundle_dir).load_proteingym() or {}
    fold = {str(a["dms_id"]): str(a.get("fold_stratum") or "unannotated") for a in bundle_pg.get("assays") or []}
    with Path(ref_csv).open("r", encoding="utf-8") as fh:
        ids = [str(row["DMS_id"]).strip() for row in csv.DictReader(fh)]
    return {"assays": [{"DMS_id": i, "stratum": f"tier_bundle_{fold[i]}" if i in fold else "not_in_tier_bundle"} for i in ids]}


def build_stage_plans(
    stages: Sequence[str],
    *,
    args: argparse.Namespace,
    model: Any,
    checkpoint: Any,
    device: Any,
    ctx: Any,
) -> list[Any]:
    """Map each requested stage to its configuration (asset digests on rank 0) and runner."""
    import torch

    from scripts.pure_sequence_flagship.evaluate_pure_sequence_flagship import (
        evaluate_domainome_pillar,
        evaluate_full_217_proteingym,
        evaluate_megascale_cross_family_ridge,
        load_domainome_domains,
    )
    from src.infosd.architectures.evaluation import evaluate_natural_layerwise_probes
    from src.infosd.distributed_eval import broadcast_object_from_rank0
    from src.infosd.panmodal_arena import cath42_benchmark
    from src.infosd.panmodal_arena.milestone_eval import (
        PURE_SEQUENCE,
        PanModalSequenceAdapter,
        StagePlan,
        run_tiers_stage,
    )
    from src.infosd.supply_demand.corpus import Stage2Bundle
    from src.infosd.supply_demand.evaluation import evaluate_megascale_ddg

    adapter = PanModalSequenceAdapter(model)
    dtype = torch.bfloat16 if (args.precision == "bf16" and device.type == "cuda") else torch.float32
    bs = int(args.batch_size)
    common = {"precision": args.precision, "batch_size": bs}

    def _cfg(name: str) -> dict[str, Any]:
        if name in ("tiers", "probes", "megascale"):
            return {**common, "assets": _bundle_digest(args.natural_bundle_dir)}
        if name == "domainome":
            return {**common, "assets": {"cohort_json_sha256": _file_digest(args.domainome_cohort_json, "--domainome-cohort-json")}}
        if name == "proteingym217":
            manifest = Path(args.natural_bundle_dir) / "bundle_manifest.json"
            return {
                **common,
                "assets": {
                    **_proteingym_asset_digest(args.proteingym_ref_csv, args.proteingym_dms_dir),
                    "tier_bundle_manifest_sha256": _file_digest(manifest, "tier bundle manifest"),
                },
            }
        if name == "cath42":
            return {**common, **cath42_benchmark.stage_config(args.cath42_dir, args.leakage_shield_manifest)}
        return dict(common)

    def _cfg_rank0(name: str) -> dict[str, Any]:
        cfg, err = None, ""
        if ctx.is_rank0:
            try:
                cfg = _cfg(name)
            except Exception as exc:  # surfaced as this stage's failure on every rank
                err = f"{type(exc).__name__}: {exc}"
        cfg, err = broadcast_object_from_rank0((cfg, err), is_distributed=ctx.is_distributed)
        return {"config_error": err} if err else cfg

    def _raise_config_error(cfg: Mapping[str, Any]) -> None:
        if cfg.get("config_error"):
            raise RuntimeError(f"stage configuration failed: {cfg['config_error']}")

    def _tiers() -> dict[str, Any]:
        return run_tiers_stage(model, checkpoint, bundle_dir=args.natural_bundle_dir, batch_size=bs, precision=args.precision)

    def _probes() -> dict[str, Any]:
        res = evaluate_natural_layerwise_probes(
            adapter, Stage2Bundle(args.natural_bundle_dir), objective="mlm_15", batch_size=min(64, bs), precision=args.precision
        )
        return {
            "conditioning": PURE_SEQUENCE,
            "readout": "frozen_representation_oof_ridge_by_depth_tap",
            "protocol": (
                "Unseen-fold contact domains of the tier bundle, 5 domain-disjoint folds: per-residue burial "
                "(coordination number) R^2 and |i-j|>=24 contact AUROC from out-of-fold Ridge on each depth tap; "
                "MegaScale ddG Ridge fit on the first 24 seen_pool_natural domains and scored on the first 24 "
                "unseen-fold/de novo domains (at most 200 variants per wild type)."
            ),
            **res,
        }

    def _megascale() -> dict[str, Any]:
        payload = Stage2Bundle(args.natural_bundle_dir).load_megascale()
        if not payload:
            raise FileNotFoundError("tier bundle has no benchmarks/megascale_ddg.json.gz")
        zs = evaluate_megascale_ddg(adapter, payload, objective="mlm_15", batch_size=bs, precision=args.precision)
        ridge = evaluate_megascale_cross_family_ridge(adapter, payload, device=device, dtype=dtype, batch_size=bs)
        if ridge.get("status"):
            raise RuntimeError(f"MegaScale Ridge probe unavailable: {ridge['status']}")
        return {
            "zero_shot_likelihood_ranking": {"conditioning": PURE_SEQUENCE, **zs},
            "frozen_representation_ridge": {"conditioning": PURE_SEQUENCE, **ridge},
        }

    def _domainome() -> dict[str, Any]:
        domains = load_domainome_domains(args.domainome_cohort_json, None)
        if not domains:
            raise FileNotFoundError(f"no Domainome domains loaded from {args.domainome_cohort_json}")
        res = evaluate_domainome_pillar(
            adapter, domains, device=device, dtype=dtype, batch_size=min(256, 2 * bs), eval_ridge_probe=True
        )
        if res.get("status") or res.get("frozen_representation_cross_family_ridge") is None:
            raise RuntimeError(f"Domainome evaluation incomplete: {res.get('status') or 'no Ridge readout'}")
        res["zero_shot_likelihood_ranking"]["conditioning"] = PURE_SEQUENCE
        res["frozen_representation_cross_family_ridge"]["conditioning"] = PURE_SEQUENCE
        res["n_domains_in_cohort"] = len(domains)
        return res

    def _proteingym217(cfg: Mapping[str, Any]) -> dict[str, Any]:
        res = evaluate_full_217_proteingym(
            adapter,
            dms_ref_csv=Path(args.proteingym_ref_csv),
            dms_dir=Path(args.proteingym_dms_dir),
            bundle_pg=_proteingym_strata_payload(args.natural_bundle_dir, args.proteingym_ref_csv),
            device=device,
            objective="mlm_15",
            dtype=dtype,
            batch_size=bs,
        )
        expected = int(cfg["assets"]["n_reference_assays"])
        if res.get("n_assays_scored") != expected:
            raise RuntimeError(f"ProteinGym scored {res.get('n_assays_scored')} of {expected} reference assays")
        res.pop("mode", None)
        res["by_tier_bundle_stratum"] = res.pop("by_leakage_stratum")
        return {
            "conditioning": PURE_SEQUENCE,
            "readout": "zero_shot_masked_marginal_logodds",
            "window": f"centered {adapter.max_seq_len}-residue window for longer targets; additive over multi-mutants",
            **res,
        }

    def _cath42() -> dict[str, Any]:
        return cath42_benchmark.evaluate_cath42(
            model, args.cath42_dir, track=checkpoint.track, shield_manifest=args.leakage_shield_manifest,
            batch_size=bs, precision=args.precision,
        )

    def _pfmbench_core() -> dict[str, Any]:
        raise NotImplementedError("pfmbench_core has no implementation yet; see the PFMBench core plan")

    runners = {
        "tiers": lambda cfg: _tiers(),
        "probes": lambda cfg: _probes(),
        "megascale": lambda cfg: _megascale(),
        "domainome": lambda cfg: _domainome(),
        "proteingym217": _proteingym217,
        "cath42": lambda cfg: _cath42(),
        "pfmbench_core": lambda cfg: _pfmbench_core(),
    }
    plans = []
    for name in stages:
        cfg = _cfg_rank0(name)

        def _run(name: str = name, cfg: Mapping[str, Any] = cfg) -> Mapping[str, Any]:
            _raise_config_error(cfg)
            return runners[name](cfg)

        plans.append(StagePlan(name=name, config=cfg, run=_run))
    return plans


def run_milestone_eval(args: argparse.Namespace, raw_argv: Sequence[str]) -> int:
    from src.infosd.distributed_eval import (
        cleanup_standalone_eval_dist,
        init_standalone_eval_dist,
        maybe_autospawn_torchrun,
    )
    from src.infosd.panmodal_arena.milestone_eval import (
        load_milestone_model,
        resolve_stages,
        run_stage_plans,
    )
    from src.infosd.panmodal_arena.models import count_arena_parameters
    from src.infosd.provenance import collect_git_provenance

    stages = resolve_stages(args.preset, args.stages.split(",") if args.stages else None)
    spawn_rc = maybe_autospawn_torchrun(list(raw_argv), script_path=Path(__file__).resolve())
    if spawn_rc is not None:
        return int(spawn_rc)
    ctx, device, owns_pg = init_standalone_eval_dist(preferred_device=args.device, timeout_minutes=60)
    try:
        model, checkpoint = load_milestone_model(Path(args.checkpoint), ctx=ctx, device=device)
        eval_context = {
            "eval_git": collect_git_provenance(repo_root=REPO_ROOT),
            "world_size": ctx.world_size,
            "device_type": device.type,
            "parameter_counts": count_arena_parameters(model),
        }
        if ctx.is_rank0:
            print(
                f"[milestone-eval] {checkpoint.run_id} step={checkpoint.global_step} track={checkpoint.track} "
                f"stages={','.join(stages)} world_size={ctx.world_size}",
                flush=True,
            )
        plans = build_stage_plans(stages, args=args, model=model, checkpoint=checkpoint, device=device, ctx=ctx)
        summary = run_stage_plans(
            plans, output_dir=Path(args.output_dir), checkpoint=checkpoint, eval_context=eval_context, ctx=ctx, device=device
        )
        if ctx.is_rank0:
            states = {n: summary["stages"][n]["status"] for n in summary["requested_stages"]}
            print(f"[milestone-eval] summary status={summary['status']} {states}", flush=True)
        return 0 if summary["status"] == "complete" else 1
    finally:
        cleanup_standalone_eval_dist(owns_pg)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Evaluate one milestone checkpoint stage by stage")
    r.add_argument("--checkpoint", type=Path, required=True)
    r.add_argument("--output-dir", type=Path, required=True)
    r.add_argument("--preset", choices=("standard", "key"), default=None)
    r.add_argument("--stages", type=str, default=None, help="Comma-separated subset of the stage names")
    r.add_argument("--natural-bundle-dir", type=Path, required=True, help="Tier/probe/MegaScale Stage2Bundle")
    r.add_argument("--domainome-cohort-json", type=Path, default=None)
    r.add_argument("--proteingym-ref-csv", type=Path, default=None)
    r.add_argument("--proteingym-dms-dir", type=Path, default=None)
    r.add_argument("--cath42-dir", type=Path, default=None, help="Holds chain_set.jsonl and chain_set_splits.json")
    r.add_argument(
        "--leakage-shield-manifest",
        type=Path,
        default=None,
        help="Shield manifest the checkpoint's training index was filtered with (cath42 leakage certification)",
    )
    r.add_argument("--batch-size", type=int, default=32)
    r.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    r.add_argument("--device", type=str, default=None)
    r.add_argument("--gpus", type=str, default=None)
    r.add_argument("--no-multi-gpu", action="store_true")

    q = sub.add_parser("request", help="Write a milestone evaluation request marker (trainer hook)")
    q.add_argument("--checkpoint-path", type=Path, required=True)
    q.add_argument("--output-dir", type=Path, required=True)
    q.add_argument("--milestones-dir", type=Path, required=True)
    q.add_argument("--run-id", type=str, required=True)
    q.add_argument("--track", type=str, required=True)
    q.add_argument("--milestone-stem", type=str, required=True)
    q.add_argument("--realized-tokens", type=int, required=True)
    q.add_argument("--global-step", type=int, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)
    if args.command == "request":
        doc = build_request(
            checkpoint_path=args.checkpoint_path,
            output_dir=args.output_dir,
            run_id=args.run_id,
            track=args.track,
            milestone_stem=args.milestone_stem,
            realized_tokens=args.realized_tokens,
            global_step=args.global_step,
        )
        print(f"[milestone-eval] wrote {write_request(args.milestones_dir, doc)}", flush=True)
        return 0
    return run_milestone_eval(args, raw_argv)


if __name__ == "__main__":
    raise SystemExit(main())
