#!/usr/bin/env python3
"""Build Zero-Copy Stage-3 Dual-Track Corpus Indices (Track A Zero-Leakage & Track B Open-Comparable) + WSD Bifurcation Plan."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
from typing import Any

# Enforce strictly CPU-only execution before importing any package modules
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if importlib.util.find_spec("torch") is None:  # pragma: no cover - lightweight storage hub nodes
    for _pkg_name, _pkg_rel in (
        ("src", "src"),
        ("src.infosd", "src/infosd"),
        ("src.infosd.panmodal_arena", "src/infosd/panmodal_arena"),
        ("src.infosd.supply_demand", "src/infosd/supply_demand"),
    ):
        if _pkg_name not in sys.modules:
            _mod = types.ModuleType(_pkg_name)
            _mod.__path__ = [str(REPO_ROOT / _pkg_rel)]  # type: ignore[attr-defined]
            sys.modules[_pkg_name] = _mod

from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    DualTrackCorpusIndex,
    Stage3BifurcationSpec,
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_BRANCH_MODES,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    TRACK_B_ID,
    WSD_BIFURCATION_DEFAULT_FILENAME,
    WSD_FORK_CHECKPOINT_FILENAME,
    _ordered_map,
    build_track_a_zero_leakage_index,
    build_track_b_open_comparable_index,
    build_wsd_bifurcation_plan,
    load_binary_sha256_record,
    record_binary_sha256,
    set_shard_read_threads,
)
from src.infosd.panmodal_arena.megacorpus import (  # noqa: E402
    assert_safe_storage_mount,
    enforce_cpu_only_worker_limits,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.corpus import sha256_file  # noqa: E402
from src.infosd.supply_demand.spec import assert_no_forbidden_infra_strings  # noqa: E402


def _resolve_shard_family_id_bin(shard_dir: Path) -> Path | None:
    for cand in (shard_dir / "family_id.bin", shard_dir / "family_ids.bin"):
        if cand.is_file():
            return cand
    for mf_name in ("shard_manifest.json", "shard.meta.json", "meta.json"):
        mf_p = shard_dir / mf_name
        if mf_p.is_file():
            try:
                doc = json.loads(mf_p.read_text(encoding="utf-8"))
                finfo = (doc.get("files") or {}).get("family_id") or {}
                if isinstance(finfo, Mapping) and finfo.get("file"):
                    cand = shard_dir / str(finfo["file"])
                    if cand.is_file():
                        return cand
            except Exception:
                pass
    return None


def _load_entry_dropped_raw_indices(entry: Mapping[str, Any], index_base_dir: Path | None) -> np.ndarray | None:
    inline = entry.get("dropped_local_indices")
    if inline is not None:
        if len(inline) == 0:
            return None
        return np.asarray(inline, dtype=np.int64)
    sidecar = entry.get("dropped_sidecar")
    if isinstance(sidecar, Mapping) and int(sidecar.get("count", 0)) > 0 and index_base_dir is not None:
        sc_p = (index_base_dir / str(sidecar["rel_path"])).resolve()
        if sc_p.is_file():
            if sidecar.get("sha256") and sha256_file(sc_p) != str(sidecar["sha256"]):
                raise RuntimeError(f"Corrupt dropped_sidecar SHA-256: {sc_p}")
            arr = np.fromfile(sc_p, dtype=np.uint32).astype(np.int64)
            return arr if arr.size > 0 else None
    return None


def count_index_distinct_annotated_families(
    index_doc: Mapping[str, Any],
    *,
    megacorpus_root: Path,
    complement_root: Path | None = None,
    index_base_dir: Path | None = None,
) -> dict[str, int]:
    """Count exact unique non-zero `uint32` `family_ids` across active indexed sequence & 3D shards."""
    roots = [Path(megacorpus_root).resolve()]
    if complement_root is not None:
        c_res = Path(complement_root).resolve()
        if c_res not in roots:
            roots.append(c_res)
    if index_base_dir is not None:
        b_res = Path(index_base_dir).resolve()
        if b_res not in roots:
            roots.append(b_res)

    def _scan_entries(entries: Sequence[Mapping[str, Any]], raw_count_key: str) -> np.ndarray:
        def shard_families(entry: Mapping[str, Any]) -> np.ndarray | None:
            # the distinct non-zero Layer-1 family ids of one shard's active items
            if entry.get("family_ids_layer1") is False:
                return None
            n_raw = int(entry.get(raw_count_key, 0))
            if n_raw <= 0:
                return None
            rel_p = str(entry.get("rel_path", ""))
            s_dir: Path | None = None
            for cand_root in roots:
                cand_dir = (cand_root / rel_p).resolve()
                if cand_dir.is_dir():
                    s_dir = cand_dir
                    break
            if s_dir is None:
                return None
            fid_p = _resolve_shard_family_id_bin(s_dir)
            if fid_p is None:
                return None
            mm = np.memmap(fid_p, dtype=np.uint32, mode="r", shape=(n_raw,))
            dropped = _load_entry_dropped_raw_indices(entry, index_base_dir)
            if dropped is not None and dropped.size > 0:
                keep = np.ones(n_raw, dtype=np.bool_)
                keep[dropped] = False
                vals = np.asarray(mm[keep], dtype=np.uint32)
            else:
                vals = np.asarray(mm, dtype=np.uint32)
            return np.unique(vals[vals > 0])

        # Shards' distinct ids are merged into the running set only once they outnumber it, so merging costs time in
        # proportion to the ids read, not to the shards times the set (10^5 shards, a set of 10^7 ids).
        uniq = np.zeros((0,), dtype=np.uint32)
        parts: list[np.ndarray] = []
        n_pending = 0
        for shard_uniq in _ordered_map(shard_families, entries):
            if shard_uniq is None or shard_uniq.size == 0:
                continue
            parts.append(shard_uniq)
            n_pending += int(shard_uniq.size)
            if n_pending > max(int(uniq.size), 1 << 24):
                uniq, parts, n_pending = np.unique(np.concatenate([uniq, *parts])), [], 0
        return np.unique(np.concatenate([uniq, *parts])) if parts else uniq

    seq_uniq = _scan_entries(list(index_doc.get("seq_shards") or ()), "n_sequences_raw")
    s3d_uniq = _scan_entries(list(index_doc.get("struct3d_shards") or ()), "n_chains_raw")
    total_uniq = np.union1d(seq_uniq, s3d_uniq)
    return {
        "n_distinct_annotated_families": int(total_uniq.size),
        "n_distinct_annotated_seq_families": int(seq_uniq.size),
        "n_distinct_annotated_struct3d_families": int(s3d_uniq.size),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--megacorpus-root",
        type=Path,
        required=True,
        help="Root directory containing seq_shards/, struct3d_shards/, and optional *_open_complement_shards/.",
    )
    p.add_argument(
        "--complement-root",
        type=Path,
        default=None,
        help="Optional separate root holding seq_open_complement_shards/ and struct3d_open_complement_shards/.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for index & WSD bifurcation JSON manifests (defaults to --megacorpus-root).",
    )
    p.add_argument(
        "--shield-dir",
        type=Path,
        default=None,
        help=(
            "Sealed shield directory: every shard is gated on its shield provenance (current shield, or a recorded "
            "predecessor plus Layer-1 exact eviction of the newer targets)."
        ),
    )
    p.add_argument(
        "--shield-delta-receipts-root",
        type=Path,
        default=None,
        help="Delta-screen receipts root (default: <megacorpus-root>/shield_delta_screens).",
    )
    p.add_argument(
        "--certify-delta-layer1-only",
        action="store_true",
        help=(
            "Admit Track A shards that predate a shield delta and lack a delta-screen receipt, certified at "
            "Layer-1 exact only for the delta targets (recorded in the index's shield_certification)."
        ),
    )
    p.add_argument(
        "--tracks",
        choices=("both", "track_a", "track_b"),
        default="both",
        help="Which Stage-3 corpus track index(es) to build.",
    )
    p.add_argument(
        "--skip-binary-sha256",
        action="store_true",
        help="Verify manifest .sha256 sidecars and exact binary byte counts without re-hashing multi-GB .bin payloads.",
    )
    p.add_argument(
        "--binary-sha256-record",
        type=Path,
        default=None,
        help="Record of shards whose binaries this same code already hashed (by directory and manifest digest): "
        "those are not hashed again, and each index carries the record's digest.",
    )
    p.add_argument(
        "--record-binary-sha256-only",
        action="store_true",
        help="Hash the --shard-list shards the tag toggles keep into --binary-sha256-record, then exit (no index).",
    )
    p.add_argument(
        "--require-nonempty",
        action="store_true",
        help="Fail fast if an indexed track has 0 total sequence and 3D shards.",
    )
    p.add_argument(
        "--require-nonempty-complement",
        action="store_true",
        help="Fail fast if Track B has 0 open_comparable_complement shards.",
    )
    p.add_argument(
        "--include-source-tags",
        type=str,
        default="",
        help="Comma-separated exact source_tags to include; a trailing `*` marks an explicit prefix (e.g. `uniref*`).",
    )
    p.add_argument(
        "--exclude-source-tags",
        type=str,
        default="",
        help="Comma-separated exact source_tags to exclude; a trailing `*` marks an explicit prefix.",
    )
    p.add_argument(
        "--structure-confidence-table",
        type=Path,
        default=None,
        help="Sealed confidence-table manifest (with --min-plddt) for predicted chains storing no pLDDT.",
    )
    p.add_argument(
        "--confidence-table-source-tags",
        type=str,
        default="foldseek_afdb50",
        help="Comma-separated exact source tags whose chains the confidence table covers.",
    )
    p.add_argument(
        "--confidence-gate-min-matched-fraction",
        type=float,
        default=0.5,
        help="Track A with a confidence table: fail unsealed if fewer of the table's chains have a value.",
    )
    p.add_argument(
        "--confidence-gate-min-active-chains",
        type=int,
        default=2_000_000,
        help="Track A with a confidence table: fail unsealed if fewer of the table's chains stay active.",
    )
    p.add_argument(
        "--shard-list",
        type=Path,
        default=None,
        help="File of shard rel_paths (one per line, as in an index); index exactly those shards, all must exist.",
    )
    p.add_argument(
        "--min-plddt",
        type=float,
        default=None,
        help="Drop predicted 3D chains whose mean pLDDT is below this; experimental chains are never filtered.",
    )
    p.add_argument(
        "--null-confidence",
        choices=("keep", "drop"),
        default=None,
        help="With --min-plddt (required there): keep or drop predicted 3D chains whose confidence is null.",
    )
    p.add_argument(
        "--track-b-null-confidence",
        choices=("keep", "drop"),
        default=None,
        help="Track B's --null-confidence, when it differs from Track A's (default: the same).",
    )
    p.add_argument(
        "--drop-confidence-kinds",
        default="",
        help="With --min-plddt: comma-separated confidence kinds (cluster_average, cluster_average_unreconciled) "
        "whose predicted 3D chains are dropped whatever their value.",
    )

    # WSD 70%-80% plateau bifurcation plan options
    p.add_argument("--skip-bifurcation-plan", action="store_true")
    p.add_argument("--total-tokens", type=int, default=25_000_000_000)
    p.add_argument("--global-batch-tokens", type=int, default=1_048_576)
    p.add_argument("--global-batch-samples", type=int, default=256)
    p.add_argument("--warmup-fraction", type=float, default=0.02)
    p.add_argument("--bifurcation-fraction", type=float, default=0.75)
    p.add_argument("--cooldown-fraction", type=float, default=0.20)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--track-b-mode", choices=TRACK_B_BRANCH_MODES, default="fork_from_track_a_wsd_plateau")
    p.add_argument("--track-b-branch-tokens-override", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261207)

    # Storage & CPU worker safety guards
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--read-threads",
        type=int,
        default=1,
        help="Shard reads kept in flight (network storage is latency-bound); the index is identical for any count.",
    )
    p.add_argument("--min-free-gib", type=float, default=80.0)
    p.add_argument("--allow-root-overlay", action="store_true")
    return p


def run_build_stage3_dual_track_index(args: argparse.Namespace) -> dict[str, Any]:
    enforce_cpu_only_worker_limits(max_threads=min(24, max(1, int(args.threads))), nice_level=15)
    set_shard_read_threads(int(args.read_threads))

    root = Path(args.megacorpus_root).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir is not None else root
    assert_safe_storage_mount(
        out_dir,
        min_free_gib=float(args.min_free_gib),
        forbid_root_overlay=not bool(args.allow_root_overlay),
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    verify_sha = not bool(args.skip_binary_sha256)
    inc_tags = [t.strip() for t in str(args.include_source_tags or "").split(",") if t.strip()] or None
    exc_tags = [t.strip() for t in str(args.exclude_source_tags or "").split(",") if t.strip()] or None
    shard_list = (
        [ln.strip() for ln in args.shard_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if args.shard_list is not None
        else None
    )
    if args.record_binary_sha256_only:
        if args.binary_sha256_record is None or shard_list is None or not verify_sha:
            raise SystemExit("--record-binary-sha256-only needs --binary-sha256-record and --shard-list, and hashing")
        return {"binary_sha256_record": record_binary_sha256(
            args.binary_sha256_record, root, shard_list, include_source_tags=inc_tags, exclude_source_tags=exc_tags
        )}
    prior_record = (
        load_binary_sha256_record(args.binary_sha256_record) if args.binary_sha256_record is not None else None
    )
    summary: dict[str, Any] = {"tracks": {}, "binary_sha256_prior_record": prior_record}

    if args.tracks in ("both", "track_a"):
        ta_path = out_dir / TRACK_A_DEFAULT_INDEX_FILENAME
        ta_doc = build_track_a_zero_leakage_index(
            root,
            output_path=ta_path,
            shield_dir=args.shield_dir,
            verify_binary_sha256=verify_sha,
            require_nonempty=bool(args.require_nonempty),
            include_source_tags=inc_tags,
            exclude_source_tags=exc_tags,
            delta_receipts_root=args.shield_delta_receipts_root,
            certify_delta_layer1_only=bool(args.certify_delta_layer1_only),
            min_plddt=args.min_plddt,
            null_confidence=args.null_confidence,
            shard_rel_paths=shard_list,
            confidence_table=args.structure_confidence_table,
            confidence_table_source_tags=[t for t in args.confidence_table_source_tags.split(",") if t.strip()],
            drop_confidence_kinds=[k.strip() for k in args.drop_confidence_kinds.split(",") if k.strip()],
            confidence_gate_min_matched_fraction=args.confidence_gate_min_matched_fraction,
            confidence_gate_min_active_chains=args.confidence_gate_min_active_chains,
        )
        ta_fam_counts = count_index_distinct_annotated_families(
            ta_doc,
            megacorpus_root=root,
            index_base_dir=out_dir,
        )
        ta_comp = dict(ta_doc.get("composition") or {})
        ta_comp.update(ta_fam_counts)
        ta_doc["composition"] = ta_comp
        ta_doc["n_distinct_annotated_families"] = ta_fam_counts["n_distinct_annotated_families"]
        ta_doc["binary_sha256_prior_record"] = prior_record
        summary["tracks"][TRACK_A_ID] = {
            "index_file": ta_path.name,
            "index_sha256": write_json_with_sha256(ta_path, ta_doc),
            "n_seq_shards": len(ta_doc["seq_shards"]),
            "n_struct3d_shards": len(ta_doc["struct3d_shards"]),
            "total_sequences": ta_doc["total_sequences"],
            "total_sequence_tokens": ta_doc["total_sequence_tokens"],
            "total_structures_3d": ta_doc["total_structures_3d"],
            "total_residues_3d": ta_doc["total_residues_3d"],
            "n_distinct_annotated_families": ta_doc["n_distinct_annotated_families"],
            "composition": ta_doc["composition"],
            "deduplication_summary": ta_doc["deduplication_summary"],
            "shield_certification": ta_doc["shield_certification"],
            "structure_confidence_filter": ta_doc["structure_confidence_filter"],
            "source_tag_selection": ta_doc["source_tag_selection"],
        }
        del ta_doc  # released before Track B is built

    if args.tracks in ("both", "track_b"):
        tb_path = out_dir / TRACK_B_DEFAULT_INDEX_FILENAME
        tb_doc = build_track_b_open_comparable_index(
            root,
            output_path=tb_path,
            complement_root=args.complement_root,
            shield_dir=args.shield_dir,
            verify_binary_sha256=verify_sha,
            require_nonempty_complement=bool(args.require_nonempty_complement),
            require_nonempty=bool(args.require_nonempty),
            include_source_tags=inc_tags,
            exclude_source_tags=exc_tags,
            min_plddt=args.min_plddt,
            null_confidence=args.track_b_null_confidence or args.null_confidence,
            shard_rel_paths=shard_list,
            confidence_table=args.structure_confidence_table,
            confidence_table_source_tags=[t for t in args.confidence_table_source_tags.split(",") if t.strip()],
            drop_confidence_kinds=[k.strip() for k in args.drop_confidence_kinds.split(",") if k.strip()],
        )
        tb_fam_counts = count_index_distinct_annotated_families(
            tb_doc,
            megacorpus_root=root,
            complement_root=Path(args.complement_root).resolve() if args.complement_root is not None else None,
            index_base_dir=out_dir,
        )
        tb_comp = dict(tb_doc.get("composition") or {})
        tb_comp.update(tb_fam_counts)
        tb_doc["composition"] = tb_comp
        tb_doc["n_distinct_annotated_families"] = tb_fam_counts["n_distinct_annotated_families"]
        tb_doc["binary_sha256_prior_record"] = prior_record
        summary["tracks"][TRACK_B_ID] = {
            "index_file": tb_path.name,
            "index_sha256": write_json_with_sha256(tb_path, tb_doc),
            "n_seq_shards": len(tb_doc["seq_shards"]),
            "n_struct3d_shards": len(tb_doc["struct3d_shards"]),
            "total_sequences": tb_doc["total_sequences"],
            "total_sequence_tokens": tb_doc["total_sequence_tokens"],
            "total_structures_3d": tb_doc["total_structures_3d"],
            "total_residues_3d": tb_doc["total_residues_3d"],
            "n_distinct_annotated_families": tb_doc["n_distinct_annotated_families"],
            "composition": tb_doc["composition"],
            "deduplication_summary": tb_doc["deduplication_summary"],
            "shield_certification": tb_doc["shield_certification"],
            "structure_confidence_filter": tb_doc["structure_confidence_filter"],
            "source_tag_selection": tb_doc["source_tag_selection"],
        }
        del tb_doc

    if not bool(args.skip_bifurcation_plan):
        bif_path = out_dir / WSD_BIFURCATION_DEFAULT_FILENAME
        spec = Stage3BifurcationSpec(
            total_tokens=int(args.total_tokens),
            global_batch_tokens=int(args.global_batch_tokens),
            warmup_fraction=float(args.warmup_fraction),
            bifurcation_fraction=float(args.bifurcation_fraction),
            cooldown_fraction=float(args.cooldown_fraction),
            min_lr_ratio=float(args.min_lr_ratio),
            track_b_mode=str(args.track_b_mode),
            track_b_branch_tokens_override=args.track_b_branch_tokens_override,
            global_batch_samples=int(args.global_batch_samples),
            seed=int(args.seed),
            track_a_index_relpath=TRACK_A_DEFAULT_INDEX_FILENAME,
            track_b_index_relpath=TRACK_B_DEFAULT_INDEX_FILENAME,
            fork_checkpoint_filename=WSD_FORK_CHECKPOINT_FILENAME,
        )
        # the plan reads the indices as loaded (every dropped index as a gap array): loaded here, for it alone
        plan = build_wsd_bifurcation_plan(
            spec,
            track_a_index=(
                DualTrackCorpusIndex.load(out_dir / TRACK_A_DEFAULT_INDEX_FILENAME, megacorpus_root=root)
                if TRACK_A_ID in summary["tracks"]
                else None
            ),
            track_b_index=(
                DualTrackCorpusIndex.load(out_dir / TRACK_B_DEFAULT_INDEX_FILENAME, megacorpus_root=root)
                if TRACK_B_ID in summary["tracks"]
                else None
            ),
            output_path=bif_path,
        )
        summary["wsd_bifurcation_plan"] = {
            "plan_file": bif_path.name,
            "total_steps": plan.total_steps,
            "warmup_steps": plan.warmup_steps,
            "bifurcation_step": plan.bifurcation_step,
            "lr_multiplier_at_bifurcation": plan.lr_multiplier_at_bifurcation,
            "track_a_cooldown_steps": plan.track_a_cooldown_steps,
            "track_b_mode": spec.track_b_mode,
            "track_b_branch_steps": plan.track_b_branch_steps,
            "fork_checkpoint_filename": spec.fork_checkpoint_filename,
        }

    assert_no_forbidden_infra_strings(summary, label="build_stage3_dual_track_index_summary")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_build_stage3_dual_track_index(args)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
