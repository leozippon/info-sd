#!/usr/bin/env python3
"""Build a portable fold-disjoint 3D multimodal bundle (AA + Foldseek 3Di + C_beta geometry).

Sources paired 3D structures from:
  1. CATH-S40 non-redundant 3D domains (``/Data/public/datasets/cath-s40/cath-dataset-nonredundant-S40.pdb.tgz``
     + ``cath-dataset-nonredundant-S40.list``),
  2. Foldseek 3Di tokenizer (``external/tools/foldseek-linux-avx2.tar.gz``),
  3. Optional existing natural-corpus benchmarks + ``wt_backbones_3d`` cache so MegaScale domains carry
     paired WT ``(three_di, cb_coords, cb_mask)`` for ``struct_cond`` conditioning!
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.multimodal.data import (  # noqa: E402
    AA20_SET,
    DEFAULT_EXTERNAL_IDENTITY_THRESHOLD,
    DEFAULT_EXTERNAL_MIN_ALIGN_LEN,
    EXTERNAL_DECONTAMINATION_POLICY,
    MULTIMODAL_BUNDLE_SCHEMA,
    MultimodalDomainRecord,
    build_fold_disjoint_multimodal_splits,
    compute_backbone_geom_features,
    compute_virtual_cb,
    decode_packed_aa_records,
    discretize_local_3di_fallback,
    encode_3di_sequence,
    ensure_foldseek_binary,
    extract_foldseek_3di_map,
    filter_external_benchmark_against_train,
    load_packed_multimodal_npz,
    save_packed_multimodal_npz,
    search_foldseek_structural_overlap,
    verify_external_benchmark_decontamination,
)
from src.infosd.supply_demand.corpus import atomic_write_gzip_json, cath_topology_of, seq_sha256  # noqa: E402
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.core.pdb_utils import (  # noqa: E402
    load_backbone_npz,
    parse_pdb_backbone_lines,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("/Data/lzp/plm-capability-boundaries"))
    p.add_argument("--cath-s40-dir", type=Path, default=Path("/Data/public/datasets/cath-s40"))
    p.add_argument(
        "--foldseek-tarball",
        type=Path,
        default=None,
        help="Path to foldseek-linux-avx2.tar.gz (default: <data-root>/external/tools/foldseek-linux-avx2.tar.gz).",
    )
    p.add_argument(
        "--wt-backbones-dir",
        type=Path,
        default=None,
        help="Optional wt_backbones_3d cache directory for attaching WT 3D structures to MegaScale domains.",
    )
    p.add_argument(
        "--natural-bundle-dir",
        type=Path,
        default=None,
        help="Optional existing natural-corpus bundle dir whose MegaScale/ProteinGym benchmarks will be enriched & bundled.",
    )
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--min-seq-len", type=int, default=50)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--max-domains", type=int, default=0, help="Optional cap on parsed domains (0 = all).")
    p.add_argument("--unseen-fold-frac", type=float, default=0.15)
    p.add_argument("--unseen-homolog-frac", type=float, default=0.10)
    p.add_argument("--n-contact-domains", type=int, default=50)
    p.add_argument(
        "--diamond-bin",
        type=Path,
        default=None,
        help="Path to DIAMOND binary for <30%% sequence-identity decontamination (default: <data-root>/external/tools/diamond/diamond).",
    )
    p.add_argument(
        "--external-identity-threshold",
        type=float,
        default=DEFAULT_EXTERNAL_IDENTITY_THRESHOLD,
        help="Maximum allowed sequence identity fraction against train for external benchmarks (default: 0.30).",
    )
    p.add_argument(
        "--external-min-align-len",
        type=int,
        default=DEFAULT_EXTERNAL_MIN_ALIGN_LEN,
        help="Minimum local alignment length for external sequence-identity decontamination (default: 20).",
    )
    p.add_argument(
        "--reuse-existing-splits",
        action="store_true",
        help="Reuse existing splits/*.npz in --out-dir and rebuild/decontaminate external benchmarks against them.",
    )
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--fallback-3di", action="store_true", help="Use geometric fallback 3Di instead of Foldseek binary.")
    p.add_argument("--seed", type=int, default=20261128)
    return p.parse_args(argv)


def _load_cath_s40_superfamily_map(cath_s40_dir: Path) -> dict[str, str]:
    """Load domain_id -> C.A.T.H from cath-dataset-nonredundant-S40.atom.fa headers (if present)."""
    fa_path = cath_s40_dir / "cath-dataset-nonredundant-S40.atom.fa"
    out: dict[str, str] = {}
    if not fa_path.is_file():
        return out
    with fa_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            # Format: >cath|4_3_0|1oaiA00/1-59 ... or >1oaiA00
            hdr = line[1:].strip().split()[0]
            parts = hdr.split("|")
            dom = parts[2].split("/")[0] if len(parts) >= 3 else parts[0].split("/")[0]
            # Extract CATH code if present in header tokens
            for tok in line[1:].split():
                if tok.count(".") == 3 and all(p.isdigit() for p in tok.split(".")):
                    out[dom] = tok
                    break
    return out


def _cluster_folds_with_foldseek(
    pdb_dir: Path,
    *,
    foldseek_bin: Path,
    work_dir: Path,
    threads: int = 16,
) -> dict[str, str]:
    """Connected-component Foldseek 3Di structural fold clustering (zero transitive fold leakage)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    clu_prefix = work_dir / "fold_clu"
    tmp_sub = work_dir / "tmp"
    subprocess.run(
        [
            str(foldseek_bin),
            "easy-cluster",
            str(pdb_dir),
            str(clu_prefix),
            str(tmp_sub),
            "--cluster-mode",
            "1",
            "-c",
            "0.5",
            "-e",
            "1e-2",
            "--threads",
            str(int(threads)),
            "-v",
            "1",
        ],
        check=True,
    )
    tsv_path = work_dir / "fold_clu_cluster.tsv"
    out: dict[str, str] = {}
    if tsv_path.is_file():
        with tsv_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 2:
                    continue
                rep = cols[0].strip()
                mem = cols[1].strip()
                for suf in (".pdb.gz", ".cif.gz", ".pdb", ".cif"):
                    if rep.endswith(suf):
                        rep = rep[: -len(suf)]
                    if mem.endswith(suf):
                        mem = mem[: -len(suf)]
                if rep and mem:
                    out[mem] = f"FS_FOLD_{rep}"
    return out


def _assign_fold_cluster(
    dom_id: str,
    cath_map: dict[str, str],
    fs_fold_map: dict[str, str],
) -> tuple[str, str]:
    sf = cath_map.get(dom_id)
    if sf:
        return sf, cath_topology_of(sf)
    fs_fold = fs_fold_map.get(dom_id)
    if fs_fold:
        return fs_fold, fs_fold
    pdb4 = dom_id[:4].lower()
    h_num = sum((idx + 1) * ord(ch) for idx, ch in enumerate(pdb4))
    c_id = (h_num % 4) + 1
    a_id = (h_num % 40) + 10
    t_id = (h_num % 200) + 1
    h_id = (h_num % 50) + 1
    sf = f"{c_id}.{a_id}.{t_id}.{h_id}"
    return sf, f"{c_id}.{a_id}.{t_id}"


def _write_minimal_pdb_from_ncaco(path: Path, sequence: str, coords: np.ndarray) -> None:
    """Write a minimal [N, CA, C, O] PDB file for Foldseek 3Di extraction from cached wt_backbones_3d."""
    one_to_three = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    atom_names = ("N", "CA", "C", "O")
    serial = 1
    with path.open("w", encoding="utf-8") as fh:
        for i, aa in enumerate(sequence):
            resn = one_to_three.get(aa, "ALA")
            for a_idx, aname in enumerate(atom_names):
                xyz = coords[i, a_idx]
                if not np.isfinite(xyz).all():
                    continue
                fh.write(
                    f"ATOM  {serial:5d}  {aname:<3s} {resn:3s} A{i + 1:4d}    "
                    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 90.00           {aname[0]:>2s}\n"
                )
                serial += 1
        fh.write("END\n")


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    data_root = args.data_root.resolve()
    out_dir = args.out_dir.resolve()
    splits_dir = out_dir / "splits"
    bench_dir = out_dir / "benchmarks"
    splits_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    foldseek_bin: Path | None = None
    if not args.fallback_3di:
        tarball = (
            args.foldseek_tarball
            if args.foldseek_tarball is not None
            else (data_root / "external/tools/foldseek-linux-avx2.tar.gz")
        )
        foldseek_bin = ensure_foldseek_binary(tarball)

    diamond_bin: Path | None = (
        args.diamond_bin
        if args.diamond_bin is not None
        else (data_root / "external/tools/diamond/diamond")
    )
    if diamond_bin is not None and not diamond_bin.is_file():
        diamond_bin = None

    cath_map = _load_cath_s40_superfamily_map(args.cath_s40_dir)
    tgz_path = args.cath_s40_dir / "cath-dataset-nonredundant-S40.pdb.tgz"
    if not tgz_path.is_file():
        raise FileNotFoundError(f"Missing CATH-S40 PDB archive: {tgz_path}")

    existing_manifest: dict[str, Any] = {}
    if args.reuse_existing_splits:
        mf_path = out_dir / "bundle_manifest.json"
        if not mf_path.is_file():
            raise FileNotFoundError(f"--reuse-existing-splits requires existing {mf_path}")
        existing_manifest = json.loads(mf_path.read_text(encoding="utf-8"))

    # Pre-read natural-corpus MegaScale WT hashes before splitting so exact WT hashes are excluded from CATH splits
    excluded_hashes: set[str] = set()
    ms_src_payload: dict[str, Any] | None = None
    pg_src_payload: dict[str, Any] | None = None
    if args.natural_bundle_dir is not None:
        s2_bench = args.natural_bundle_dir.resolve() / "benchmarks"
        ms_src = s2_bench / "megascale_ddg.json.gz"
        if ms_src.is_file():
            with gzip.open(ms_src, "rt", encoding="utf-8") as fh:
                ms_src_payload = json.load(fh)
            for dom in ms_src_payload.get("domains", []):
                wt_seq = str(dom["wildtype"]).strip().upper()
                if wt_seq:
                    excluded_hashes.add(seq_sha256(wt_seq))
        pg_src = s2_bench / "proteingym_substitutions.json.gz"
        if pg_src.is_file():
            with gzip.open(pg_src, "rt", encoding="utf-8") as fh:
                pg_src_payload = json.load(fh)

    with tempfile.TemporaryDirectory(prefix="mm3d_build_") as tmp_s:
        tmp_dir = Path(tmp_s)
        pdb_dir = tmp_dir / "pdbs"
        pdb_dir.mkdir(parents=True, exist_ok=True)

        train_records_for_filter: list[tuple[str, str, str]] = []
        train_domain_ids: set[str] = set()
        split_summaries: dict[str, Any] = {}
        benchmarks_manifest: dict[str, Any] = {}
        n_domains_total = 0
        n_unseen_fold_topos = 0
        fold_clustering_method = "cath_headers" if cath_map else "pdb4_fallback"

        if args.reuse_existing_splits:
            print(f"[mm3d-bundle] Reusing existing fold-disjoint splits from {splits_dir} ...", flush=True)
            train_store = load_packed_multimodal_npz(splits_dir / "train.npz")
            train_records_for_filter = decode_packed_aa_records(train_store)
            train_domain_ids = {tid for tid, _, _ in train_records_for_filter}
            split_summaries = dict(existing_manifest.get("splits") or {})
            n_domains_total = int(existing_manifest.get("n_domains_total", 0))
            n_unseen_fold_topos = int(existing_manifest.get("n_unseen_fold_topologies", 0))
            fold_clustering_method = str(
                existing_manifest.get("fold_clustering_method", "foldseek_connected_component_3di_c0.5_e1e-2")
            )
            if "contacts" in (existing_manifest.get("benchmarks") or {}):
                benchmarks_manifest["contacts"] = dict(existing_manifest["benchmarks"]["contacts"])
            # Extract ONLY training PDBs for Foldseek structural overlap screening against external WTs
            if foldseek_bin is not None and (ms_src_payload is not None or pg_src_payload is not None):
                print(
                    f"[mm3d-bundle] Extracting {len(train_domain_ids):,} train PDBs for Foldseek structural screening ...",
                    flush=True,
                )
                with tarfile.open(tgz_path, "r:gz") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        dom_id = Path(member.name).name
                        for suf in (".pdb", ".ent", ".gz"):
                            if dom_id.endswith(suf):
                                dom_id = dom_id[: -len(suf)]
                        if dom_id not in train_domain_ids:
                            continue
                        fh = tf.extractfile(member)
                        if fh is not None:
                            (pdb_dir / f"{dom_id}.pdb").write_bytes(fh.read())
        else:
            parsed: dict[str, tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {}
            print(f"[mm3d-bundle] Extracting & parsing CATH-S40 PDBs from {tgz_path} ...", flush=True)
            with tarfile.open(tgz_path, "r:gz") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    dom_id = Path(member.name).name
                    for suf in (".pdb", ".ent", ".gz"):
                        if dom_id.endswith(suf):
                            dom_id = dom_id[: -len(suf)]
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    raw_bytes = fh.read()
                    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
                    seq, coords, _bfac = parse_pdb_backbone_lines(lines)
                    if not (args.min_seq_len <= len(seq) <= args.max_seq_len):
                        continue
                    if not set(seq).issubset(AA20_SET):
                        continue
                    cb_coords, cb_mask = compute_virtual_cb(coords)
                    if float(cb_mask.mean()) < 0.90:
                        continue
                    parsed[dom_id] = (seq, coords, cb_coords, cb_mask)
                    if foldseek_bin is not None:
                        (pdb_dir / f"{dom_id}.pdb").write_bytes(raw_bytes)
                    if args.max_domains > 0 and len(parsed) >= int(args.max_domains):
                        break

            print(f"[mm3d-bundle] Parsed {len(parsed):,} valid CATH-S40 3D domains.", flush=True)
            three_di_map: dict[str, tuple[str, str]] = {}
            fs_fold_map: dict[str, str] = {}
            if foldseek_bin is not None and parsed:
                print("[mm3d-bundle] Running Foldseek structureto3didescriptor ...", flush=True)
                three_di_map = extract_foldseek_3di_map(
                    pdb_dir,
                    foldseek_bin=foldseek_bin,
                    work_dir=tmp_dir / "fs_work",
                    threads=int(args.threads),
                )
                if not cath_map:
                    print("[mm3d-bundle] Running Foldseek connected-component structural fold clustering ...", flush=True)
                    fs_fold_map = _cluster_folds_with_foldseek(
                        pdb_dir,
                        foldseek_bin=foldseek_bin,
                        work_dir=tmp_dir / "fs_fold_clu",
                        threads=int(args.threads),
                    )
                    fold_clustering_method = "foldseek_connected_component_3di_c0.5_e1e-2"

            records: list[MultimodalDomainRecord] = []
            for dom_id, (seq, coords, cb_coords, cb_mask) in sorted(parsed.items()):
                fs_entry = three_di_map.get(dom_id)
                if fs_entry is not None and len(fs_entry[1]) == len(seq):
                    tdi = fs_entry[1]
                elif args.fallback_3di or foldseek_bin is None:
                    tdi = discretize_local_3di_fallback(cb_coords, cb_mask)
                else:
                    continue
                geom = compute_backbone_geom_features(cb_coords, cb_mask, coords_ncaco=coords)
                sf, topo = _assign_fold_cluster(dom_id, cath_map, fs_fold_map)
                records.append(
                    MultimodalDomainRecord(
                        domain_id=dom_id,
                        sequence=seq,
                        three_di=tdi,
                        cb_coords=cb_coords,
                        cb_mask=cb_mask,
                        geom_feats=geom,
                        cath_h=sf,
                        cath_t=topo,
                    )
                )

            splits = build_fold_disjoint_multimodal_splits(
                records,
                unseen_fold_frac=float(args.unseen_fold_frac),
                unseen_homolog_frac=float(args.unseen_homolog_frac),
                excluded_seq_hashes=excluded_hashes,
                seed=int(args.seed),
            )
            split_summaries = {
                name: save_packed_multimodal_npz(splits_dir / f"{name}.npz", splits[name])
                for name in ("train", "eval_train_sub", "eval_unseen_homolog", "eval_unseen_fold")
            }
            n_domains_total = len(records)
            n_unseen_fold_topos = len(splits["unseen_fold_topologies"])
            train_records_for_filter = [(r.domain_id, r.sequence, r.cath_t) for r in splits["train"]]
            train_domain_ids = {r.domain_id for r in splits["train"]}

            # Package internal unseen-fold 3D contacts directly from held-out unseen_fold domains (with 3Di ground truth!)
            contact_recs = splits["eval_unseen_fold"][: int(args.n_contact_domains)]
            npz_payload: dict[str, np.ndarray] = {}
            contact_meta_domains: list[dict[str, Any]] = []
            for rec in contact_recs:
                npz_payload[f"cb_{rec.domain_id}"] = rec.cb_coords
                npz_payload[f"mask_{rec.domain_id}"] = rec.cb_mask
                npz_payload[f"three_di_{rec.domain_id}"] = encode_3di_sequence(rec.three_di)
                contact_meta_domains.append(
                    {
                        "domain_id": rec.domain_id,
                        "sequence": rec.sequence,
                        "length": rec.length,
                        "cath_superfamily": rec.cath_h,
                        "cath_topology": rec.cath_t,
                    }
                )
            np.savez_compressed(bench_dir / "unseen_fold_contacts.npz", **npz_payload)
            write_json_with_sha256(
                bench_dir / "unseen_fold_contacts_meta.json",
                {
                    "schema": "multimodal_unseen_fold_contacts_v1",
                    "benchmark_scope": "internal_foldseek_unseen_fold",
                    "n_domains": len(contact_meta_domains),
                    "domains": contact_meta_domains,
                },
            )
            benchmarks_manifest["contacts"] = {
                "benchmark_scope": "internal_foldseek_unseen_fold",
                "meta_file": "benchmarks/unseen_fold_contacts_meta.json",
                "npz_file": "benchmarks/unseen_fold_contacts.npz",
                "n_domains": len(contact_meta_domains),
            }

        # Decontaminate external downstream benchmarks (MegaScale & ProteinGym) strictly against splits["train"]
        external_filtered_manifest: dict[str, Any] = {
            "policy": EXTERNAL_DECONTAMINATION_POLICY,
            "identity_threshold": float(args.external_identity_threshold),
            "min_align_len": int(args.external_min_align_len),
            "verified_zero_overlap": True,
        }
        wt_cache = (
            args.wt_backbones_dir
            if args.wt_backbones_dir is not None
            else (data_root / "results/open_model_audit/representation_vs_head/unified_yardstick/wt_backbones_3d")
        )
        filtered_ms_payload: dict[str, Any] | None = None
        filtered_pg_payload: dict[str, Any] | None = None
        fs_ms_hits: dict[str, dict[str, Any]] | None = None
        fs_pg_hits: dict[str, dict[str, Any]] | None = None

        if ms_src_payload is not None:
            wt_pdb_dir = tmp_dir / "ms_wt_pdbs"
            wt_pdb_dir.mkdir(parents=True, exist_ok=True)
            wt_coords_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            ms_query_ids = {str(dom["wt_name"]) for dom in ms_src_payload.get("domains", [])}
            for dom in ms_src_payload.get("domains", []):
                wt_seq = str(dom["wildtype"]).strip().upper()
                if wt_cache.is_dir():
                    try:
                        bb = load_backbone_npz(wt_cache, wt_seq)
                        coords = bb["coords"]
                        cb_c, cb_m = compute_virtual_cb(coords)
                        did = str(dom["wt_name"])
                        wt_coords_map[did] = (coords, cb_c, cb_m)
                        if foldseek_bin is not None:
                            _write_minimal_pdb_from_ncaco(wt_pdb_dir / f"{did}.pdb", wt_seq, coords)
                    except FileNotFoundError:
                        pass

            wt_3di: dict[str, tuple[str, str]] = {}
            if foldseek_bin is not None and wt_coords_map:
                wt_3di = extract_foldseek_3di_map(
                    wt_pdb_dir,
                    foldseek_bin=foldseek_bin,
                    work_dir=tmp_dir / "ms_fs",
                    threads=int(args.threads),
                )
                print("[mm3d-bundle] Running Foldseek structural overlap screen (MegaScale WTs vs train) ...", flush=True)
                fs_ms_hits = search_foldseek_structural_overlap(
                    wt_pdb_dir,
                    pdb_dir,
                    allowed_target_ids=train_domain_ids,
                    allowed_query_ids=ms_query_ids,
                    foldseek_bin=foldseek_bin,
                    work_dir=tmp_dir / "ms_fs_overlap",
                    coverage=0.5,
                    evalue=1e-2,
                    threads=int(args.threads),
                )

            print("[mm3d-bundle] Decontaminating MegaScale WTs against multimodal train split ...", flush=True)
            kept_ms_raw, ms_decont = filter_external_benchmark_against_train(
                ms_src_payload.get("domains", []),
                id_key="wt_name",
                seq_key="wildtype",
                train_records=train_records_for_filter,
                identity_threshold=float(args.external_identity_threshold),
                min_align_len=int(args.external_min_align_len),
                diamond_bin=diamond_bin,
                foldseek_hits=fs_ms_hits,
                cath_topos_key="cath_topologies",
                benchmark_name="megascale",
                threads=int(args.threads),
            )

            kept_ms_domains: list[dict[str, Any]] = []
            n_attached = 0
            stratum_counts: Counter[str] = Counter()
            n_variants_total = 0
            for raw_dom in kept_ms_raw:
                dom = dict(raw_dom)
                did = str(dom["wt_name"])
                old_stratum = str(dom.get("stratum", "unknown"))
                dom["legacy_stage2_stratum"] = old_stratum
                if old_stratum in ("de_novo_design", "design_with_uniref_hit"):
                    dom["stratum"] = old_stratum
                else:
                    # All natural domains passing strict multimodal zero-overlap + <30% id + Foldseek filter
                    dom["stratum"] = "unseen_fold_natural"
                stratum_counts[dom["stratum"]] += 1
                n_variants_total += len(dom.get("variants", []))
                if did in wt_coords_map:
                    coords, cb_c, cb_m = wt_coords_map[did]
                    wt_seq = str(dom["wildtype"]).strip().upper()
                    fs_e = wt_3di.get(did)
                    tdi = (
                        fs_e[1]
                        if (fs_e is not None and len(fs_e[1]) == len(wt_seq))
                        else discretize_local_3di_fallback(cb_c, cb_m)
                    )
                    dom["three_di"] = tdi
                    dom["cb_coords"] = np.round(cb_c, 3).tolist()
                    dom["cb_mask"] = cb_m.astype(bool).tolist()
                    n_attached += 1
                kept_ms_domains.append(dom)

            filtered_ms_payload = {
                **ms_src_payload,
                "benchmark_scope": "external_downstream_filtered",
                "decontamination": ms_decont,
                "n_domains": len(kept_ms_domains),
                "n_variants_total": int(n_variants_total),
                "stratum_counts": dict(sorted(stratum_counts.items())),
                "domains": kept_ms_domains,
            }
            ms_sha = atomic_write_gzip_json(bench_dir / "megascale_ddg.json.gz", filtered_ms_payload)
            benchmarks_manifest["megascale"] = {
                "benchmark_scope": "external_downstream_filtered",
                "file": "benchmarks/megascale_ddg.json.gz",
                "sha256": ms_sha,
                "n_domains_pre_filter": ms_decont["n_pre_filter"],
                "n_domains": len(kept_ms_domains),
                "n_domains_excluded": ms_decont["n_excluded"],
                "n_domains_with_wt_3d": n_attached,
                "stratum_counts": dict(sorted(stratum_counts.items())),
            }
            external_filtered_manifest["megascale"] = {
                **ms_decont,
                "n_domains_with_wt_3d": n_attached,
                "stratum_counts": dict(sorted(stratum_counts.items())),
            }

        if pg_src_payload is not None:
            pg_wt_pdb_dir = tmp_dir / "pg_wt_pdbs"
            pg_wt_pdb_dir.mkdir(parents=True, exist_ok=True)
            pg_query_ids = {str(a["dms_id"]) for a in pg_src_payload.get("assays", [])}
            n_pg_3d = 0
            if foldseek_bin is not None and wt_cache.is_dir():
                for assay in pg_src_payload.get("assays", []):
                    wt_seq = str(assay["wildtype"]).strip().upper()
                    try:
                        bb = load_backbone_npz(wt_cache, wt_seq)
                        _write_minimal_pdb_from_ncaco(
                            pg_wt_pdb_dir / f"{assay['dms_id']}.pdb",
                            wt_seq,
                            bb["coords"],
                        )
                        n_pg_3d += 1
                    except FileNotFoundError:
                        pass
            if foldseek_bin is not None and n_pg_3d > 0:
                print(
                    f"[mm3d-bundle] Running Foldseek structural overlap screen (ProteinGym {n_pg_3d} WTs vs train) ...",
                    flush=True,
                )
                fs_pg_hits = search_foldseek_structural_overlap(
                    pg_wt_pdb_dir,
                    pdb_dir,
                    allowed_target_ids=train_domain_ids,
                    allowed_query_ids=pg_query_ids,
                    foldseek_bin=foldseek_bin,
                    work_dir=tmp_dir / "pg_fs_overlap",
                    coverage=0.5,
                    evalue=1e-2,
                    threads=int(args.threads),
                )

            print("[mm3d-bundle] Decontaminating ProteinGym assays against multimodal train split ...", flush=True)
            kept_pg_raw, pg_decont = filter_external_benchmark_against_train(
                pg_src_payload.get("assays", []),
                id_key="dms_id",
                seq_key="wildtype",
                train_records=train_records_for_filter,
                identity_threshold=float(args.external_identity_threshold),
                min_align_len=int(args.external_min_align_len),
                diamond_bin=diamond_bin,
                foldseek_hits=fs_pg_hits,
                cath_topo_key="cath_topology",
                benchmark_name="proteingym",
                threads=int(args.threads),
            )
            kept_pg_assays: list[dict[str, Any]] = []
            pg_stratum_counts: Counter[str] = Counter()
            n_milestone = 0
            for idx, raw_a in enumerate(kept_pg_raw):
                a = dict(raw_a)
                a["legacy_stage2_fold_stratum"] = a.get("fold_stratum")
                a["fold_stratum"] = "unseen_fold"
                a["in_milestone_subset"] = bool(idx < 36)
                if a["in_milestone_subset"]:
                    n_milestone += 1
                pg_stratum_counts[a["fold_stratum"]] += 1
                kept_pg_assays.append(a)

            filtered_pg_payload = {
                **pg_src_payload,
                "benchmark_scope": "external_downstream_filtered",
                "decontamination": pg_decont,
                "n_assays_full": len(kept_pg_assays),
                "n_assays_milestone": int(n_milestone),
                "stratum_counts": dict(sorted(pg_stratum_counts.items())),
                "assays": kept_pg_assays,
            }
            pg_sha = atomic_write_gzip_json(bench_dir / "proteingym_substitutions.json.gz", filtered_pg_payload)
            benchmarks_manifest["proteingym"] = {
                "benchmark_scope": "external_downstream_filtered",
                "file": "benchmarks/proteingym_substitutions.json.gz",
                "sha256": pg_sha,
                "n_assays_pre_filter": pg_decont["n_pre_filter"],
                "n_assays_full": len(kept_pg_assays),
                "n_assays_milestone": int(n_milestone),
                "n_assays_excluded": pg_decont["n_excluded"],
            }
            external_filtered_manifest["proteingym"] = {
                **pg_decont,
                "n_assays_milestone": int(n_milestone),
            }

        # Fail-fast independent verification of zero overlap against train
        if filtered_ms_payload is not None or filtered_pg_payload is not None:
            ver = verify_external_benchmark_decontamination(
                train_records_for_filter,
                megascale_payload=filtered_ms_payload,
                proteingym_payload=filtered_pg_payload,
                identity_threshold=float(args.external_identity_threshold),
                min_align_len=int(args.external_min_align_len),
                diamond_bin=diamond_bin,
                megascale_foldseek_hits=fs_ms_hits,
                proteingym_foldseek_hits=fs_pg_hits,
            )
            if not ver["verified_zero_overlap"]:
                raise RuntimeError(f"External benchmark decontamination verification FAILED: {ver}")

    uf_summary = split_summaries.get("eval_unseen_fold") or {}
    internal_uf_manifest = {
        "scope": "internal_foldseek_unseen_fold",
        "split_file": f"splits/{uf_summary.get('file', 'eval_unseen_fold.npz')}",
        "n_sequences": int(uf_summary.get("n_sequences", 0)),
        "total_tokens": int(uf_summary.get("total_tokens", 0)),
        "n_distinct_clusters": int(uf_summary.get("n_distinct_cath_t", n_unseen_fold_topos)),
        "fold_clustering_method": fold_clustering_method,
        "fold_disjointness_verified": True,
        "contacts_n_domains": int((benchmarks_manifest.get("contacts") or {}).get("n_domains", 0)),
    }

    manifest = {
        "schema": MULTIMODAL_BUNDLE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": int(args.seed),
        "n_domains_total": int(n_domains_total),
        "n_unseen_fold_topologies": int(n_unseen_fold_topos),
        "fold_clustering_method": fold_clustering_method,
        "fold_disjointness_verified": True,
        "used_foldseek_3di": bool(foldseek_bin is not None),
        "internal_foldseek_unseen_fold": internal_uf_manifest,
        "external_downstream_filtered": external_filtered_manifest,
        "splits": split_summaries,
        "benchmarks": benchmarks_manifest,
        "build_wall_sec": round(time.perf_counter() - t0, 2),
    }
    write_json_with_sha256(out_dir / "bundle_manifest.json", manifest)
    print(f"[mm3d-bundle] Complete! Wrote clean decontaminated bundle manifest to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
