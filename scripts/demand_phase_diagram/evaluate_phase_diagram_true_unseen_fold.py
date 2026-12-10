#!/usr/bin/env python3
"""Build zero-topology-overlap `true_unseen_fold` holdout subsets and forward-evaluate saved Phase-Diagram checkpoints.

Addresses Section 6.2.1 (`s2_1_phase_diagram_63` / `family_diversity_m4096`):
  1. Maps all training sequences across all 21 `(D, M)` arms (`D in {5M, 25M, 100M}`,
     `M in {64, 128, 256, 512, 1024, 2048, 4096}` -> 63 `(D, M, objective)` cells) and all
     holdout/benchmark targets (`eval_unseen_fold`, `contacts`, `megascale`) to CATH `C.A.T`
     topologies and 3D structures via Gene3D/CATH tables, InterPro cross-links, DIAMOND
     (`--ultra-sensitive`), and Foldseek (`TM-score >= 0.50` against CATH-S40 + AFDB + 3D bundles).
  2. Filters `eval_unseen_fold` (plus contact & MegaScale targets) per `(D, M)` arm and across the
     common 21-arm union to strictly exclude:
       - Any sequence sharing a CATH `C.A.T` topology with that `(D, M)` training set
         (including homology-transferred CATH topologies at `DIAMOND >= 25%, E <= 1e-3`);
       - Any `DIAMOND` alignment with `pident >= 30%` to any sequence in that `(D, M)` training set;
       - Any `Foldseek` 3D structural alignment with `TM-score >= 0.50` to any structure-mapped
         training chain in that `(D, M)` training set.
  3. Runs GPU forward evaluation (exact Eq. 3b/4 `three_tier_bits`, temperature calibration
     `Delta_cal`, `contacts` Categorical Jacobian + APC, and `megascale` ddG Spearman) on all
     21/21 persisted `D = 5M` `.pt` checkpoints (`p2_mdiv_m*_final.pt`), while honestly recording
     `checkpoint_persisted = false` and `true_unseen_fold = null` alongside the exact per-arm
     overlap audit for the 42 `D in {25M, 100M}` cells whose `/dev/shm` Spot `.pt` weights were
     not persisted after receipt upload.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.demand_phase_diagram.build_family_diversity_m4096_bundle import (  # noqa: E402
    fit_family_diversity_scaling,
)
from src.infosd.distributed_eval import (  # noqa: E402
    resolve_visible_gpu_ids,
    run_multi_gpu_job_queue,
)
from src.infosd.supply_demand.corpus import (  # noqa: E402
    AA20_SET,
    THREE_TO_ONE,
    AnnotatedSequence,
    atomic_write_json_with_sha256,
    cath_topology_of,
    load_packed_split_npz,
    save_packed_split_npz,
    sha256_file,
)
from src.infosd.supply_demand.evaluation import (  # noqa: E402
    DEFAULT_LOO_PROBES,
    NUM_EVAL_STRATA,
    evaluate_megascale_ddg,
    evaluate_split_loo,
    evaluate_split_native,
    evaluate_three_tier_bits,
    evaluate_unseen_fold_contacts,
)
from src.infosd.supply_demand.model import VariableLengthProteinTransformer  # noqa: E402
from src.infosd.supply_demand.objectives import PackedSequenceStore  # noqa: E402
from src.infosd.supply_demand.spec import (  # noqa: E402
    AA20,
    LOG2_20,
    Stage2RunSpec,
    canonicalize_objective,
    objective_display_name,
)
from src.infosd.core.io import assert_no_forbidden_infra_strings  # noqa: E402

AUDIT_MANIFEST_SCHEMA = "s2_1_true_unseen_fold_audit_manifest"
EVAL_RECEIPTS_SCHEMA = "s2_1_d5m_true_unseen_fold_eval_receipts"
COMPARISON_SUMMARY_SCHEMA = "s2_1_true_unseen_fold_comparison_summary"

D_BUCKETS: tuple[str, ...] = ("5M", "25M", "100M")
M_ARMS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096)
OBJ_ORDER: tuple[str, ...] = ("ar", "mlm_15", "mdm")
CATH_T_RE = re.compile(r"^\d+\.\d+\.\d+$")
IPR_ENTRY_RE = re.compile(r'<interpro\s+id="(IPR\d+)"[^>]*>(.*?)</interpro>', re.DOTALL)
IPR_DBKEY_RE = re.compile(r'dbkey="((?:PF\d+|G3DSA:\d+\.\d+\.\d+\.\d+))"')


def resolve_git_commit(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def compute_combined_sha256(mapping: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(mapping.keys()):
        h.update(f"{k}:{mapping[k]}\n".encode("utf-8"))
    return h.hexdigest()


def _extract_acc(seq_id: str) -> str:
    tok = seq_id.strip().split()[0]
    if tok.startswith("UniRef50_"):
        tok = tok[len("UniRef50_") :]
    elif tok.startswith("UniRef90_"):
        tok = tok[len("UniRef90_") :]
    if "-" in tok:
        tok = tok.split("-", 1)[0]
    return tok


def decode_store_sequences(store: PackedSequenceStore) -> list[str]:
    aa_arr = np.asarray(list(AA20), dtype="<U1")
    seqs: list[str] = []
    flat = store.tokens_flat
    offs = store.offsets
    for i in range(store.n_sequences):
        s0, s1 = int(offs[i]), int(offs[i + 1])
        seqs.append("".join(aa_arr[flat[s0:s1]].tolist()))
    return seqs


def _write_fasta(path: Path, records: Sequence[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", buffering=1 << 20) as fh:
        for sid, seq in records:
            fh.write(f">{sid}\n{seq}\n")


def _write_ca_pdb(
    path: Path,
    seq: str,
    coords: np.ndarray,
    mask: np.ndarray | None = None,
) -> bool:
    one_to_three = {v: k for k, v in THREE_TO_ONE.items() if k != "MSE"}
    n = min(len(seq), int(coords.shape[0]))
    lines: list[str] = []
    serial = 1
    for idx in range(n):
        if mask is not None and not bool(mask[idx]):
            continue
        xyz = coords[idx]
        if not np.all(np.isfinite(xyz)):
            continue
        res3 = one_to_three.get(seq[idx], "ALA")
        resseq = idx + 1
        lines.append(
            f"ATOM  {serial:5d}  CA  {res3:>3s} A{resseq:4d}    "
            f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}  1.00 85.00           C\n"
        )
        serial += 1
    if serial < 20:
        return False
    lines.append("END\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return True


def _parse_afdb_ca(pdb_gz_path: Path) -> tuple[str, np.ndarray] | None:
    seq_chars: list[str] = []
    ca_xyz: list[tuple[float, float, float]] = []
    seen_res: set[tuple[str, int, str]] = set()
    try:
        with gzip.open(pdb_gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.startswith("ATOM  "):
                    continue
                if line[12:16].strip() != "CA":
                    continue
                if line[16] not in (" ", "A", "1"):
                    continue
                aa = THREE_TO_ONE.get(line[17:20].strip())
                if aa is None or aa not in AA20_SET:
                    return None
                key = (line[21], int(line[22:26]), line[26])
                if key in seen_res:
                    continue
                seen_res.add(key)
                seq_chars.append(aa)
                ca_xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    except Exception:
        return None
    if len(seq_chars) < 25:
        return None
    return "".join(seq_chars), np.asarray(ca_xyz, dtype=np.float32)


def _read_fasta_pairs(fasta_path: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    cur_id = ""
    chunks: list[str] = []

    def _flush() -> None:
        if not cur_id:
            return
        seq = "".join(chunks).strip().upper()
        if len(seq) >= 20 and set(seq).issubset(AA20_SET):
            out.append((cur_id, seq))

    with fasta_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                _flush()
                header = line[1:].strip().split()[0]
                dom_id = header.split("|")[-1].split("/")[0] if "|" in header else header
                cur_id = dom_id
                chunks = []
            else:
                chunks.append(line.strip())
    _flush()
    return out


def _run_diamond_search(
    diamond_bin: Path,
    *,
    query_fasta: Path,
    target_fasta: Path,
    work_dir: Path,
    tag: str,
    sensitivity: str = "--more-sensitive",
    max_target_seqs: int = 2500,
    evalue: float = 1e-2,
    min_id: float | None = None,
    threads: int = 64,
) -> list[tuple[str, str, float, float, float, float]]:
    """Run DIAMOND blastp and return `(qid, tid, pident, evalue, qcovhsp, scovhsp)`."""
    db_prefix = work_dir / f"{tag}_db"
    hits_tsv = work_dir / f"{tag}_hits.tsv"
    subprocess.run(
        [str(diamond_bin), "makedb", "--in", str(target_fasta), "-d", str(db_prefix), "--quiet"],
        check=True,
    )
    cmd = [
        str(diamond_bin),
        "blastp",
        "-q",
        str(query_fasta),
        "-d",
        f"{db_prefix}.dmnd",
        "-o",
        str(hits_tsv),
        sensitivity,
        "--threads",
        str(int(threads)),
        "--evalue",
        str(evalue),
        "--max-target-seqs",
        str(int(max_target_seqs)),
        "--outfmt",
        "6",
        "qseqid",
        "sseqid",
        "pident",
        "evalue",
        "qcovhsp",
        "scovhsp",
        "--quiet",
    ]
    if min_id is not None:
        cmd.extend(["--id", str(float(min_id))])
    subprocess.run(cmd, check=True)

    rows: list[tuple[str, str, float, float, float, float]] = []
    if hits_tsv.is_file():
        with hits_tsv.open("r", encoding="utf-8", buffering=1 << 20) as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 6:
                    rows.append(
                        (p[0], p[1], float(p[2]), float(p[3]), float(p[4]), float(p[5]))
                    )
    hits_tsv.unlink(missing_ok=True)
    Path(f"{db_prefix}.dmnd").unlink(missing_ok=True)
    return rows


def filter_true_unseen_fold_indices(
    n_total: int,
    *,
    cath_t_overlap_indices: set[int],
    diamond_ge30_overlap_indices: set[int],
    foldseek_tm_ge0p5_overlap_indices: set[int],
) -> tuple[list[int], dict[str, Any]]:
    """Compute retained indices and overlap breakdown strictly excluding all 3 leakage channels."""
    all_excluded = (
        cath_t_overlap_indices | diamond_ge30_overlap_indices | foldseek_tm_ge0p5_overlap_indices
    )
    retained = [i for i in range(int(n_total)) if i not in all_excluded]
    n_tot = max(1, int(n_total))
    stats = {
        "n_holdout_total": int(n_total),
        "n_cath_t_overlap": len(cath_t_overlap_indices),
        "n_diamond_ge30_overlap": len(diamond_ge30_overlap_indices),
        "n_foldseek_tm_ge0p5_overlap": len(foldseek_tm_ge0p5_overlap_indices),
        "n_any_overlap_excluded": len(all_excluded),
        "n_true_unseen_fold_retained": len(retained),
        "cath_t_overlap_fraction": round(len(cath_t_overlap_indices) / float(n_tot), 5),
        "diamond_ge30_overlap_fraction": round(len(diamond_ge30_overlap_indices) / float(n_tot), 5),
        "foldseek_tm_ge0p5_overlap_fraction": round(
            len(foldseek_tm_ge0p5_overlap_indices) / float(n_tot), 5
        ),
        "any_overlap_fraction": round(len(all_excluded) / float(n_tot), 5),
        "retained_fraction": round(len(retained) / float(n_tot), 5),
    }
    return retained, stats


def _load_contact_domains_from_paths(meta_p: Path, npz_p: Path) -> list[dict[str, Any]]:
    meta_doc = json.loads(meta_p.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    with np.load(npz_p, allow_pickle=False) as cz:
        for dom in meta_doc.get("domains", []):
            did = str(dom["domain_id"])
            out.append(
                {
                    **dom,
                    "cb_coords": np.asarray(cz[f"cb_{did}"], dtype=np.float32),
                    "cb_mask": np.asarray(cz[f"mask_{did}"], dtype=np.bool_),
                }
            )
    return out


def _load_contact_domains_from_bundle(bundle_dir: Path) -> list[dict[str, Any]]:
    return _load_contact_domains_from_paths(
        bundle_dir / "benchmarks/unseen_fold_contacts_meta.json",
        bundle_dir / "benchmarks/unseen_fold_contacts.npz",
    )


def _parse_pdb_cb_text(pdb_text: str) -> tuple[str, np.ndarray, np.ndarray]:
    residues: dict[tuple[str, int, str], dict[str, Any]] = {}
    order: list[tuple[str, int, str]] = []
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        if atom_name not in ("N", "CA", "C", "O", "CB"):
            continue
        if line[16:17].strip() not in ("", "A", "1"):
            continue
        aa = THREE_TO_ONE.get(line[17:20].strip().upper())
        if aa is None or aa not in AA20_SET:
            continue
        chain = line[21:22].strip() or "A"
        try:
            resseq = int(line[22:26].strip())
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        key = (chain, resseq, line[26:27].strip())
        if key not in residues:
            residues[key] = {"aa": aa, "atoms": {}}
            order.append(key)
        if atom_name not in residues[key]["atoms"]:
            residues[key]["atoms"][atom_name] = xyz

    seq_chars: list[str] = []
    cb_list: list[tuple[float, float, float]] = []
    for key in order:
        atoms = residues[key]["atoms"]
        if not all(a in atoms for a in ("N", "CA", "C", "O")):
            continue
        seq_chars.append(residues[key]["aa"])
        cb_list.append(atoms.get("CB", atoms["CA"]))
    if not seq_chars:
        return "", np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=bool)
    return (
        "".join(seq_chars),
        np.asarray(cb_list, dtype=np.float32),
        np.ones((len(seq_chars),), dtype=bool),
    )


def build_and_audit_true_unseen_fold(
    *,
    d5m_bundle_dir: Path,
    d25m_bundle_dir: Path,
    d100m_bundle_dir: Path,
    holdout_out_dir: Path,
    data_root: Path = REPO_ROOT,
    threads: int = 64,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Build strict zero-topology-overlap `true_unseen_fold` splits across all 21 `(D, M)` arms (63 cells)."""
    t0 = time.perf_counter()
    commit = resolve_git_commit(git_commit)
    bundle_dirs = {
        "5M": d5m_bundle_dir.resolve(),
        "25M": d25m_bundle_dir.resolve(),
        "100M": d100m_bundle_dir.resolve(),
    }
    bundle_shas = {
        d_b: sha256_file(b_dir / "bundle_manifest.json")
        for d_b, b_dir in bundle_dirs.items()
    }
    combined_bundle_sha = compute_combined_sha256(bundle_shas)

    holdout_out_dir = holdout_out_dir.resolve()
    splits_out_dir = holdout_out_dir / "splits"
    splits_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load shared candidate splits (`eval_unseen_fold`, `contacts`, `megascale`)
    uf_store, uf_meta = load_packed_split_npz(bundle_dirs["5M"] / "splits/eval_unseen_fold.npz")
    uf_seqs = decode_store_sequences(uf_store)
    uf_ids = [str(x) for x in uf_meta["ids"].tolist()]
    uf_pfams = [str(x) for x in uf_meta["cath_h"].tolist()]
    n_uf = len(uf_seqs)

    contact_domains = _load_contact_domains_from_bundle(bundle_dirs["5M"])
    n_ct = len(contact_domains)

    with gzip.open(bundle_dirs["5M"] / "benchmarks/megascale_ddg.json.gz", "rt", encoding="utf-8") as fh:
        megascale_doc = json.load(fh)
    ms_domains = list(megascale_doc.get("domains", []))
    n_ms = len(ms_domains)

    # 2. Load multi-source CATH C.A.T mappings
    print("[true-uf] Step 1/4: Loading Gene3D/CATH parquet, Pfam table, InterPro links, and CATH-S40...", flush=True)
    acc_to_pf: dict[str, str] = {}
    pf_tsv = data_root / "output/canonical/s2_1_natural_seq/phase_diagram_63/uniref50_pfam_single.tsv.gz"
    if pf_tsv.is_file():
        with gzip.open(pf_tsv, "rt", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2 and parts[1].startswith("PF"):
                    acc_to_pf[parts[0]] = parts[1]

    acc_to_cath_ts: dict[str, set[str]] = defaultdict(set)
    uid_to_cath_ts: dict[str, set[str]] = defaultdict(set)
    pf_cath_counts: dict[str, Counter[str]] = defaultdict(Counter)
    cath_ref_by_h: dict[str, list[tuple[str, str]]] = defaultdict(list)

    cath_tsv = data_root / "data/interpro/cath_superfamily.tsv"
    if cath_tsv.is_file():
        with cath_tsv.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2 or parts[0].lower() in ("uniprot", "accession"):
                    continue
                sf = parts[1].strip()
                if sf.count(".") == 3:
                    try:
                        ct = cath_topology_of(sf)
                    except ValueError:
                        continue
                    acc_to_cath_ts[parts[0].strip()].add(ct)

    kv_path = data_root / "results/extensions/memory_theory_20261120/cath_3d_kv_cohort.json"
    kv_domains: dict[str, Any] = {}
    if kv_path.is_file():
        kv_domains = json.loads(kv_path.read_text(encoding="utf-8")).get("domains", {})
        for acc_k, rec_k in kv_domains.items():
            ct_k = str(rec_k.get("cath_topology", ""))
            if CATH_T_RE.match(ct_k):
                acc_to_cath_ts[str(acc_k)].add(ct_k)

    cath_parquet = data_root / "output/stage2_cache/uniref50_cath_l50_384.parquet"
    if cath_parquet.is_file():
        import pyarrow.parquet as pq

        tbl = pq.read_table(
            cath_parquet,
            columns=["uniref50_id", "accession", "cath_h", "cath_t", "sequence"],
        )
        for uid, acc, ch, ct, sq in zip(
            tbl["uniref50_id"].to_pylist(),
            tbl["accession"].to_pylist(),
            tbl["cath_h"].to_pylist(),
            tbl["cath_t"].to_pylist(),
            tbl["sequence"].to_pylist(),
        ):
            if not ct or not CATH_T_RE.match(str(ct)):
                continue
            ct_s = str(ct)
            if uid:
                uid_to_cath_ts[str(uid)].add(ct_s)
            if acc:
                acc_s = str(acc)
                acc_to_cath_ts[acc_s].add(ct_s)
                pf = acc_to_pf.get(acc_s)
                if pf:
                    pf_cath_counts[pf][ct_s] += 1
            if ch and sq and len(cath_ref_by_h[str(ch)]) < 8:
                cath_ref_by_h[str(ch)].append((f"cathref|{ct_s}|{uid}", str(sq)))
        del tbl

    pf_to_cath_ts: dict[str, set[str]] = defaultdict(set)
    for pf, ctr in pf_cath_counts.items():
        tot = sum(ctr.values())
        for ct_s, cnt in ctr.items():
            if cnt >= 2 or (tot == 1 and cnt == 1) or (cnt / float(max(1, tot)) >= 0.05):
                pf_to_cath_ts[pf].add(ct_s)

    ipr_xml = data_root / "data/interpro/interpro.xml.gz"
    if ipr_xml.is_file():
        with gzip.open(ipr_xml, "rt", encoding="utf-8", errors="replace") as fh:
            raw_xml = fh.read()
        for m in IPR_ENTRY_RE.finditer(raw_xml):
            keys = IPR_DBKEY_RE.findall(m.group(2))
            pfs = [k for k in keys if k.startswith("PF")]
            ts = [".".join(k[6:].split(".")[:3]) for k in keys if k.startswith("G3DSA:")]
            for pf in pfs:
                for t in ts:
                    if CATH_T_RE.match(t):
                        pf_to_cath_ts[pf].add(t)
        del raw_xml

    # 3. Collect all 21 `(D, M)` training arms and index unique training sequences via 21-bit mask
    print("[true-uf] Step 2/4: Indexing all 21 (D, M) training arms...", flush=True)
    arm_keys: list[tuple[str, int]] = [(d_b, m) for d_b in D_BUCKETS for m in M_ARMS]
    arm_to_bit = {k: i for i, k in enumerate(arm_keys)}

    train_seq_mask: dict[str, int] = {}
    train_id_to_seq: dict[str, str] = {}
    train_id_to_pf: dict[str, str] = {}
    arm_train_counts: dict[tuple[str, int], int] = {}
    arm_train_tokens: dict[tuple[str, int], int] = {}
    arm_train_pfams: dict[tuple[str, int], set[str]] = defaultdict(set)
    arm_train_cath_ts: dict[tuple[str, int], set[str]] = defaultdict(set)

    for d_b, m in arm_keys:
        bit = 1 << arm_to_bit[(d_b, m)]
        tr_path = bundle_dirs[d_b] / f"splits/train_M{m}.npz"
        tr_store, tr_meta = load_packed_split_npz(tr_path)
        tr_seqs = decode_store_sequences(tr_store)
        tr_ids = tr_meta["ids"].tolist()
        tr_pfs = tr_meta["cath_h"].tolist()
        arm_train_counts[(d_b, m)] = int(tr_store.n_sequences)
        arm_train_tokens[(d_b, m)] = int(tr_store.total_tokens)
        for sid_raw, sq, pf_raw in zip(tr_ids, tr_seqs, tr_pfs):
            sid = str(sid_raw)
            pf = str(pf_raw)
            train_seq_mask[sid] = train_seq_mask.get(sid, 0) | bit
            if sid not in train_id_to_seq:
                train_id_to_seq[sid] = sq
                train_id_to_pf[sid] = pf
            arm_train_pfams[(d_b, m)].add(pf)
            acc = _extract_acc(sid)
            for ct in uid_to_cath_ts.get(sid, ()):
                arm_train_cath_ts[(d_b, m)].add(ct)
            for ct in acc_to_cath_ts.get(acc, ()):
                arm_train_cath_ts[(d_b, m)].add(ct)
            for ct in pf_to_cath_ts.get(pf, ()):
                arm_train_cath_ts[(d_b, m)].add(ct)

    print(
        f"[true-uf] Indexed {len(train_id_to_seq):,} unique training sequences across 21 (D, M) arms.",
        flush=True,
    )

    # Initial CATH-T sets for evaluation queries (uf: 0..n_uf-1, ct: 0..n_ct-1, ms: 0..n_ms-1)
    uf_cath_ts: list[set[str]] = [set() for _ in range(n_uf)]
    for idx in range(n_uf):
        sid = uf_ids[idx]
        acc = _extract_acc(sid)
        pf = uf_pfams[idx]
        uf_cath_ts[idx].update(uid_to_cath_ts.get(sid, ()))
        uf_cath_ts[idx].update(acc_to_cath_ts.get(acc, ()))
        uf_cath_ts[idx].update(pf_to_cath_ts.get(pf, ()))

    ct_cath_ts: list[set[str]] = [set() for _ in range(n_ct)]
    for idx, dom in enumerate(contact_domains):
        topo = str(dom.get("cath_topology") or "")
        if CATH_T_RE.match(topo):
            ct_cath_ts[idx].add(topo)
        acc = _extract_acc(str(dom.get("domain_id", "")))
        ct_cath_ts[idx].update(acc_to_cath_ts.get(acc, ()))

    ms_cath_ts: list[set[str]] = [set() for _ in range(n_ms)]
    for idx, dom in enumerate(ms_domains):
        for topo in dom.get("cath_topologies") or []:
            if topo and CATH_T_RE.match(str(topo)):
                ms_cath_ts[idx].add(str(topo))

    diamond_bin = data_root / "external/tools/diamond/diamond"
    if not diamond_bin.is_file():
        found_d = shutil.which("diamond")
        if found_d:
            diamond_bin = Path(found_d)
        else:
            raise FileNotFoundError(f"DIAMOND binary not found at {diamond_bin}")

    foldseek_tgz = data_root / "external/tools/foldseek-linux-avx2.tar.gz"
    cath_s40_fa = Path("/Data/public/datasets/cath-s40/cath-dataset-nonredundant-S40.atom.fa")
    cath_s40_tgz = Path("/Data/public/datasets/cath-s40/cath-dataset-nonredundant-S40.pdb.tgz")
    afdb_dir = data_root / "data/alphafold"
    mm_train_npz = data_root / "output/multimodal_3d_bundle/splits/train.npz"
    mm_uf_npz = data_root / "output/multimodal_3d_bundle/splits/eval_unseen_fold.npz"

    # Per-arm overlap index sets
    uf_cath_ov: dict[tuple[str, int], set[int]] = defaultdict(set)
    uf_dmnd_ov: dict[tuple[str, int], set[int]] = defaultdict(set)
    uf_fs_ov: dict[tuple[str, int], set[int]] = defaultdict(set)

    ct_cath_ov: dict[tuple[str, int], set[int]] = defaultdict(set)
    ct_dmnd_ov: dict[tuple[str, int], set[int]] = defaultdict(set)
    ct_fs_ov: dict[tuple[str, int], set[int]] = defaultdict(set)

    ms_cath_ov: dict[tuple[str, int], set[int]] = defaultdict(set)
    ms_dmnd_ov: dict[tuple[str, int], set[int]] = defaultdict(set)
    ms_fs_ov: dict[tuple[str, int], set[int]] = defaultdict(set)

    n_uf_mapped_3d = 0
    n_ct_mapped_3d = 0
    n_ms_mapped_3d = 0
    n_train_3d_targets = 0
    n_foldseek_alignments = 0

    with tempfile.TemporaryDirectory(prefix="s2_1_true_uf_") as tmp_str:
        work_dir = Path(tmp_str)

        # Build combined evaluation FASTA (`uf|<idx>`, `ct|<idx>`, `ms|<idx>`)
        eval_fasta_recs: list[tuple[str, str]] = []
        for idx, sq in enumerate(uf_seqs):
            eval_fasta_recs.append((f"uf|{idx}", sq))
        for idx, dom in enumerate(contact_domains):
            eval_fasta_recs.append((f"ct|{idx}", str(dom["sequence"])))
        for idx, dom in enumerate(ms_domains):
            wt = str(dom.get("wildtype", "")).strip().upper()
            if len(wt) >= 20 and set(wt).issubset(AA20_SET):
                eval_fasta_recs.append((f"ms|{idx}", wt))
        eval_fasta = work_dir / "eval_queries.fasta"
        _write_fasta(eval_fasta, eval_fasta_recs)

        # 3a. Map CATH-S40 + evaluation queries against CATH reference DB via DIAMOND
        cath_s40_pairs: list[tuple[str, str]] = []
        cath_s40_to_ts: dict[str, set[str]] = defaultdict(set)
        eval_best_s40: dict[str, tuple[str, float, float]] = {}  # qkey -> (dom_id, pident, evalue)
        train_s40_mask: dict[str, int] = defaultdict(int)  # dom_id -> 21-bit arm mask

        cath_ref_recs = [pair for pairs in cath_ref_by_h.values() for pair in pairs]
        if cath_ref_recs:
            cath_ref_fa = work_dir / "cath_ref.fasta"
            _write_fasta(cath_ref_fa, cath_ref_recs)
            eval_vs_cath = _run_diamond_search(
                diamond_bin,
                query_fasta=eval_fasta,
                target_fasta=cath_ref_fa,
                work_dir=work_dir,
                tag="eval_vs_cathref",
                sensitivity="--ultra-sensitive",
                max_target_seqs=25,
                evalue=1e-3,
                threads=threads,
            )
            for qid, tid, pident, ev, qcov, scov in eval_vs_cath:
                if pident >= 25.0 and ev <= 1e-3 and (qcov >= 40.0 or scov >= 40.0):
                    ct_hit = tid.split("|")[1]
                    kind, idx_s = qid.split("|")
                    q_i = int(idx_s)
                    if kind == "uf":
                        uf_cath_ts[q_i].add(ct_hit)
                    elif kind == "ct":
                        ct_cath_ts[q_i].add(ct_hit)
                    elif kind == "ms":
                        ms_cath_ts[q_i].add(ct_hit)

            if cath_s40_fa.is_file():
                cath_s40_pairs = _read_fasta_pairs(cath_s40_fa)
                s40_clean_fa = work_dir / "cath_s40_clean.fasta"
                _write_fasta(s40_clean_fa, cath_s40_pairs)
                s40_vs_cath = _run_diamond_search(
                    diamond_bin,
                    query_fasta=s40_clean_fa,
                    target_fasta=cath_ref_fa,
                    work_dir=work_dir,
                    tag="s40_vs_cathref",
                    sensitivity="--sensitive",
                    max_target_seqs=5,
                    evalue=1e-5,
                    threads=threads,
                )
                for q_dom, tid, pident, ev, qcov, _scov in s40_vs_cath:
                    if pident >= 35.0 and ev <= 1e-5 and qcov >= 50.0:
                        cath_s40_to_ts[q_dom].add(tid.split("|")[1])

                # Map evaluation queries to CATH-S40 domains (both for CATH-T transfer & 3D PDB template)
                eval_vs_s40 = _run_diamond_search(
                    diamond_bin,
                    query_fasta=eval_fasta,
                    target_fasta=s40_clean_fa,
                    work_dir=work_dir,
                    tag="eval_vs_s40",
                    sensitivity="--ultra-sensitive",
                    max_target_seqs=10,
                    evalue=1e-3,
                    threads=threads,
                )
                for qid, dom_id, pident, ev, qcov, scov in eval_vs_s40:
                    if qid not in eval_best_s40 or ev < eval_best_s40[qid][2]:
                        eval_best_s40[qid] = (dom_id, pident, ev)
                    if pident >= 25.0 and ev <= 1e-3 and (qcov >= 40.0 or scov >= 40.0):
                        kind, idx_s = qid.split("|")
                        q_i = int(idx_s)
                        for ct_hit in cath_s40_to_ts.get(dom_id, ()):
                            if kind == "uf":
                                uf_cath_ts[q_i].add(ct_hit)
                            elif kind == "ct":
                                ct_cath_ts[q_i].add(ct_hit)
                            elif kind == "ms":
                                ms_cath_ts[q_i].add(ct_hit)

        # 3b. Direct DIAMOND alignment between all unique training sequences and evaluation queries
        print("[true-uf] Step 3/4: Running bidirectional ultra-sensitive DIAMOND across all 21 training arms...", flush=True)
        train_union_fa = work_dir / "train_union_all21.fasta"
        _write_fasta(train_union_fa, list(train_id_to_seq.items()))

        if cath_s40_pairs:
            s40_clean_fa = work_dir / "cath_s40_clean.fasta"
            trn_vs_s40 = _run_diamond_search(
                diamond_bin,
                query_fasta=train_union_fa,
                target_fasta=s40_clean_fa,
                work_dir=work_dir,
                tag="train_vs_s40",
                sensitivity="--sensitive",
                max_target_seqs=3,
                evalue=1e-5,
                min_id=30.0,
                threads=threads,
            )
            for tr_sid, dom_id, pident, ev, qcov, _scov in trn_vs_s40:
                if pident >= 30.0 and ev <= 1e-5:
                    mask_val = train_seq_mask.get(tr_sid, 0)
                    train_s40_mask[dom_id] |= mask_val
                    if qcov >= 50.0 and dom_id in cath_s40_to_ts:
                        for bit_i, arm_k in enumerate(arm_keys):
                            if mask_val & (1 << bit_i):
                                arm_train_cath_ts[arm_k].update(cath_s40_to_ts[dom_id])

        def _record_pair_hit(
            eval_qkey: str,
            tr_sid: str,
            pident: float,
            ev: float,
            qcov: float,
            scov: float,
        ) -> None:
            mask_val = train_seq_mask.get(tr_sid, 0)
            if mask_val == 0:
                return
            kind, idx_s = eval_qkey.split("|")
            q_i = int(idx_s)
            tr_acc = _extract_acc(tr_sid)
            tr_pf = train_id_to_pf.get(tr_sid, "")
            tr_has_cath = bool(
                uid_to_cath_ts.get(tr_sid)
                or acc_to_cath_ts.get(tr_acc)
                or pf_to_cath_ts.get(tr_pf)
            )
            is_dmnd30 = pident >= 30.0
            is_cath_hom = pident >= 25.0 and ev <= 1e-3 and (qcov >= 40.0 or scov >= 40.0) and tr_has_cath
            if not (is_dmnd30 or is_cath_hom):
                return
            for bit_i, arm_k in enumerate(arm_keys):
                if not (mask_val & (1 << bit_i)):
                    continue
                if is_dmnd30:
                    if kind == "uf":
                        uf_dmnd_ov[arm_k].add(q_i)
                    elif kind == "ct":
                        ct_dmnd_ov[arm_k].add(q_i)
                    elif kind == "ms":
                        ms_dmnd_ov[arm_k].add(q_i)
                if is_cath_hom:
                    if kind == "uf":
                        uf_cath_ov[arm_k].add(q_i)
                    elif kind == "ct":
                        ct_cath_ov[arm_k].add(q_i)
                    elif kind == "ms":
                        ms_cath_ov[arm_k].add(q_i)

        # Direction 1: train_union (query) vs eval_queries (2,509-seq DB) -> zero target-cap truncation!
        hits_trn_to_eval = _run_diamond_search(
            diamond_bin,
            query_fasta=train_union_fa,
            target_fasta=eval_fasta,
            work_dir=work_dir,
            tag="train_to_eval",
            sensitivity="--more-sensitive",
            max_target_seqs=len(eval_fasta_recs) + 64,
            evalue=1e-2,
            threads=threads,
        )
        for tr_sid, eval_qkey, pident, ev, qcov, scov in hits_trn_to_eval:
            _record_pair_hit(eval_qkey, tr_sid, pident, ev, scov, qcov)

        # Direction 2: eval_queries (query) vs train_union (DB) with --ultra-sensitive
        hits_eval_to_trn = _run_diamond_search(
            diamond_bin,
            query_fasta=eval_fasta,
            target_fasta=train_union_fa,
            work_dir=work_dir,
            tag="eval_to_train",
            sensitivity="--ultra-sensitive",
            max_target_seqs=5000,
            evalue=1e-2,
            threads=threads,
        )
        for eval_qkey, tr_sid, pident, ev, qcov, scov in hits_eval_to_trn:
            _record_pair_hit(eval_qkey, tr_sid, pident, ev, qcov, scov)

        # 3c. Genuine 3D Foldseek structural search (`TM-score >= 0.50`)
        print("[true-uf] Step 4/4: Running 3D Foldseek structural overlap screen (TM >= 0.50)...", flush=True)
        fs_tools_dir = work_dir / "fs_tools"
        fs_tools_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(foldseek_tgz, "r:gz") as tf:
            tf.extractall(path=fs_tools_dir)
        foldseek_bin = fs_tools_dir / "foldseek/bin/foldseek"
        if not foldseek_bin.is_file():
            foldseek_bin = next(
                p for p in fs_tools_dir.rglob("foldseek") if p.is_file() and os.access(p, os.X_OK)
            )

        eval_pdb_dir = work_dir / "eval_pdbs"
        trn_pdb_dir = work_dir / "trn_pdbs"
        eval_pdb_dir.mkdir(parents=True, exist_ok=True)
        trn_pdb_dir.mkdir(parents=True, exist_ok=True)

        eval_pdb_to_qkeys: dict[str, set[str]] = defaultdict(set)
        trn_pdb_to_mask: dict[str, int] = defaultdict(int)

        # Direct 3D structures for contacts (49/49)
        for idx, dom in enumerate(contact_domains):
            pname = f"ct_{idx:04d}"
            if _write_ca_pdb(
                eval_pdb_dir / f"{pname}.pdb",
                str(dom["sequence"]),
                dom["cb_coords"],
                dom["cb_mask"],
            ):
                eval_pdb_to_qkeys[pname].add(f"ct|{idx}")

        # Direct AFDB 3D structures for eval_unseen_fold
        for idx, sid in enumerate(uf_ids):
            acc = _extract_acc(sid)
            for ver in ("v6", "v4"):
                p_af = afdb_dir / f"AF-{acc}-F1-model_{ver}.pdb.gz"
                if p_af.is_file():
                    parsed = _parse_afdb_ca(p_af)
                    if parsed is not None:
                        pname = f"uf_af_{idx:04d}"
                        if _write_ca_pdb(eval_pdb_dir / f"{pname}.pdb", parsed[0], parsed[1]):
                            eval_pdb_to_qkeys[pname].add(f"uf|{idx}")
                    break

        # Direct multimodal_3d_bundle structures matching exact sequences in eval or train
        eval_seq_to_qkeys: dict[str, list[str]] = defaultdict(list)
        for qk, sq in eval_fasta_recs:
            eval_seq_to_qkeys[sq].append(qk)
        trn_seq_to_mask: dict[str, int] = defaultdict(int)
        for tr_sid, sq in train_id_to_seq.items():
            trn_seq_to_mask[sq] |= train_seq_mask[tr_sid]

        mm_idx_counter = 0
        for mm_npz in (mm_uf_npz, mm_train_npz):
            if not mm_npz.is_file():
                continue
            with np.load(mm_npz, allow_pickle=False) as mz:
                m_offs = np.asarray(mz["offsets"], dtype=np.int64)
                m_aa = np.asarray(mz["aa_flat"], dtype=np.uint8)
                m_cb = np.asarray(mz["cb_coords_flat"], dtype=np.float32)
                m_mask = np.asarray(mz["cb_mask_flat"], dtype=np.bool_)
                aa_arr = np.asarray(list(AA20), dtype="<U1")
                for i_m in range(len(m_offs) - 1):
                    s0, s1 = int(m_offs[i_m]), int(m_offs[i_m + 1])
                    toks = m_aa[s0:s1]
                    if np.any(toks >= 20):
                        continue
                    sq_m = "".join(aa_arr[toks].tolist())
                    in_ev = sq_m in eval_seq_to_qkeys
                    in_tr = sq_m in trn_seq_to_mask
                    if not (in_ev or in_tr):
                        continue
                    mm_idx_counter += 1
                    if in_ev:
                        pname = f"mm_ev_{mm_idx_counter:06d}"
                        if _write_ca_pdb(eval_pdb_dir / f"{pname}.pdb", sq_m, m_cb[s0:s1], m_mask[s0:s1]):
                            eval_pdb_to_qkeys[pname].update(eval_seq_to_qkeys[sq_m])
                    if in_tr:
                        pname = f"mm_tr_{mm_idx_counter:06d}"
                        if _write_ca_pdb(trn_pdb_dir / f"{pname}.pdb", sq_m, m_cb[s0:s1], m_mask[s0:s1]):
                            trn_pdb_to_mask[pname] |= trn_seq_to_mask[sq_m]

        # Direct AFDB 3D structures for training sequences
        af_trn_counter = 0
        for tr_sid, mask_val in train_seq_mask.items():
            acc = _extract_acc(tr_sid)
            p_af = afdb_dir / f"AF-{acc}-F1-model_v6.pdb.gz"
            if not p_af.is_file():
                p_af = afdb_dir / f"AF-{acc}-F1-model_v4.pdb.gz"
            if not p_af.is_file():
                continue
            parsed = _parse_afdb_ca(p_af)
            if parsed is not None:
                af_trn_counter += 1
                pname = f"tr_af_{af_trn_counter:06d}"
                if _write_ca_pdb(trn_pdb_dir / f"{pname}.pdb", parsed[0], parsed[1]):
                    trn_pdb_to_mask[pname] |= mask_val

        # Extract matched CATH-S40 3D PDB templates from cath-dataset-nonredundant-S40.pdb.tgz in 1 pass
        eval_s40_needed: dict[str, list[str]] = defaultdict(list)
        for qk, (dom_id, _pid, ev) in eval_best_s40.items():
            if ev <= 1e-3:
                eval_s40_needed[dom_id].append(qk)
        needed_s40_doms = set(eval_s40_needed.keys()) | set(train_s40_mask.keys())

        if needed_s40_doms and cath_s40_tgz.is_file():
            with tarfile.open(cath_s40_tgz, "r:gz") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    dom_id = Path(member.name).name
                    if dom_id not in needed_s40_doms:
                        continue
                    fh_m = tf.extractfile(member)
                    if fh_m is None:
                        continue
                    raw_pdb = fh_m.read()
                    if dom_id in eval_s40_needed:
                        pname = f"ev_s40_{dom_id}"
                        (eval_pdb_dir / f"{pname}.pdb").write_bytes(raw_pdb)
                        eval_pdb_to_qkeys[pname].update(eval_s40_needed[dom_id])
                    if dom_id in train_s40_mask:
                        pname = f"tr_s40_{dom_id}"
                        (trn_pdb_dir / f"{pname}.pdb").write_bytes(raw_pdb)
                        trn_pdb_to_mask[pname] |= train_s40_mask[dom_id]

        mapped_qkeys = {qk for qks in eval_pdb_to_qkeys.values() for qk in qks}
        n_uf_mapped_3d = sum(1 for qk in mapped_qkeys if qk.startswith("uf|"))
        n_ct_mapped_3d = sum(1 for qk in mapped_qkeys if qk.startswith("ct|"))
        n_ms_mapped_3d = sum(1 for qk in mapped_qkeys if qk.startswith("ms|"))
        n_train_3d_targets = len(trn_pdb_to_mask)

        if eval_pdb_to_qkeys and trn_pdb_to_mask:
            fs_hits_tsv = work_dir / "foldseek_hits.tsv"
            fs_tmp = work_dir / "foldseek_tmp"
            subprocess.run(
                [
                    str(foldseek_bin),
                    "easy-search",
                    str(eval_pdb_dir),
                    str(trn_pdb_dir),
                    str(fs_hits_tsv),
                    str(fs_tmp),
                    "--threads",
                    str(min(64, int(threads))),
                    "-s",
                    "7.5",
                    "--format-output",
                    "query,target,alntmscore,qtmscore,ttmscore,lddt,fident,evalue",
                    "-v",
                    "0",
                ],
                check=True,
            )
            if fs_hits_tsv.is_file():
                with fs_hits_tsv.open("r", encoding="utf-8", buffering=1 << 20) as fh:
                    for line in fh:
                        n_foldseek_alignments += 1
                        p = line.rstrip("\n").split("\t")
                        if len(p) < 5:
                            continue
                        q_pdb = p[0].removesuffix(".pdb")
                        t_pdb = p[1].removesuffix(".pdb")
                        tm_max = max(float(p[2]), float(p[3]), float(p[4]))
                        if tm_max < 0.50:
                            continue
                        mask_val = trn_pdb_to_mask.get(t_pdb, 0)
                        if mask_val == 0:
                            continue
                        for qk in eval_pdb_to_qkeys.get(q_pdb, ()):
                            kind, idx_s = qk.split("|")
                            q_i = int(idx_s)
                            for bit_i, arm_k in enumerate(arm_keys):
                                if mask_val & (1 << bit_i):
                                    if kind == "uf":
                                        uf_fs_ov[arm_k].add(q_i)
                                    elif kind == "ct":
                                        ct_fs_ov[arm_k].add(q_i)
                                    elif kind == "ms":
                                        ms_fs_ov[arm_k].add(q_i)

    # Combine explicit CATH-T set intersection with homology/template CATH-T hits
    for arm_k in arm_keys:
        tr_ts = arm_train_cath_ts[arm_k]
        for i in range(n_uf):
            if uf_cath_ts[i] and not uf_cath_ts[i].isdisjoint(tr_ts):
                uf_cath_ov[arm_k].add(i)
        for i in range(n_ct):
            if ct_cath_ts[i] and not ct_cath_ts[i].isdisjoint(tr_ts):
                ct_cath_ov[arm_k].add(i)
        for i in range(n_ms):
            if ms_cath_ts[i] and not ms_cath_ts[i].isdisjoint(tr_ts):
                ms_cath_ov[arm_k].add(i)

    # Construct AnnotatedSequence objects with resolved CATH-T for holdout splits
    uf_annotated: list[AnnotatedSequence] = []
    for i in range(n_uf):
        resolved_t = sorted(uf_cath_ts[i])[0] if uf_cath_ts[i] else ""
        uf_annotated.append(
            AnnotatedSequence(
                seq_id=uf_ids[i],
                sequence=uf_seqs[i],
                cath_h=uf_pfams[i],
                cath_t=resolved_t,
            )
        )

    per_arm_audit: dict[str, Any] = {}
    bench_zero_overlap_index: dict[str, Any] = {}
    all21_uf_cath: set[int] = set()
    all21_uf_dmnd: set[int] = set()
    all21_uf_fs: set[int] = set()
    all21_ct_excl: set[int] = set()
    all21_ms_excl: set[int] = set()

    for d_b, m in arm_keys:
        arm_k = (d_b, m)
        cell_arm_key = f"D{d_b}_M{m}"
        all21_uf_cath |= uf_cath_ov[arm_k]
        all21_uf_dmnd |= uf_dmnd_ov[arm_k]
        all21_uf_fs |= uf_fs_ov[arm_k]

        ret_uf_idx, uf_stats = filter_true_unseen_fold_indices(
            n_uf,
            cath_t_overlap_indices=uf_cath_ov[arm_k],
            diamond_ge30_overlap_indices=uf_dmnd_ov[arm_k],
            foldseek_tm_ge0p5_overlap_indices=uf_fs_ov[arm_k],
        )
        ret_uf_recs = [uf_annotated[i] for i in ret_uf_idx]
        split_npz_path = splits_out_dir / f"eval_true_unseen_fold_{cell_arm_key}.npz"
        split_meta = save_packed_split_npz(split_npz_path, ret_uf_recs)
        split_meta["sha256"] = sha256_file(split_npz_path)

        ret_ct_idx, ct_stats = filter_true_unseen_fold_indices(
            n_ct,
            cath_t_overlap_indices=ct_cath_ov[arm_k],
            diamond_ge30_overlap_indices=ct_dmnd_ov[arm_k],
            foldseek_tm_ge0p5_overlap_indices=ct_fs_ov[arm_k],
        )
        all21_ct_excl |= (ct_cath_ov[arm_k] | ct_dmnd_ov[arm_k] | ct_fs_ov[arm_k])

        ret_ms_idx, ms_stats = filter_true_unseen_fold_indices(
            n_ms,
            cath_t_overlap_indices=ms_cath_ov[arm_k],
            diamond_ge30_overlap_indices=ms_dmnd_ov[arm_k],
            foldseek_tm_ge0p5_overlap_indices=ms_fs_ov[arm_k],
        )
        all21_ms_excl |= (ms_cath_ov[arm_k] | ms_dmnd_ov[arm_k] | ms_fs_ov[arm_k])

        # Also count MegaScale unseen_fold_natural stratum retention specifically
        ms_uf_nat_indices = [
            i for i, d in enumerate(ms_domains) if d.get("stratum") == "unseen_fold_natural"
        ]
        ms_uf_nat_ret = [i for i in ret_ms_idx if ms_domains[i].get("stratum") == "unseen_fold_natural"]

        n_ret_explicit_cath = sum(1 for i in ret_uf_idx if bool(uf_cath_ts[i]))
        per_arm_audit[cell_arm_key] = {
            "D_bucket": d_b,
            "M_families": int(m),
            "n_train_sequences": arm_train_counts[arm_k],
            "n_train_unique_tokens": arm_train_tokens[arm_k],
            "n_train_pfam_families": len(arm_train_pfams[arm_k]),
            "n_train_distinct_cath_topologies": len(arm_train_cath_ts[arm_k]),
            "eval_unseen_fold_audit": {
                **uf_stats,
                "n_retained_with_explicit_cath_t": int(n_ret_explicit_cath),
                "n_retained_distinct_pfams": len({uf_pfams[i] for i in ret_uf_idx}),
                "split_file": f"splits/{split_npz_path.name}",
                "split_sha256": split_meta["sha256"],
                "total_tokens": split_meta["total_tokens"],
            },
            "contacts_audit": ct_stats,
            "megascale_audit": {
                **ms_stats,
                "n_unseen_fold_natural_total": len(ms_uf_nat_indices),
                "n_unseen_fold_natural_retained": len(ms_uf_nat_ret),
            },
        }
        bench_zero_overlap_index[cell_arm_key] = {
            "retained_eval_unseen_fold_indices": ret_uf_idx,
            "retained_contact_domain_ids": [
                str(contact_domains[i]["domain_id"]) for i in ret_ct_idx
            ],
            "retained_megascale_indices": ret_ms_idx,
        }

    # Common all-21 zero-overlap split (fixed across every D and M)
    common_uf_idx, common_uf_stats = filter_true_unseen_fold_indices(
        n_uf,
        cath_t_overlap_indices=all21_uf_cath,
        diamond_ge30_overlap_indices=all21_uf_dmnd,
        foldseek_tm_ge0p5_overlap_indices=all21_uf_fs,
    )
    common_npz_path = splits_out_dir / "eval_true_unseen_fold_common_all21.npz"
    common_meta = save_packed_split_npz(common_npz_path, [uf_annotated[i] for i in common_uf_idx])
    common_meta["sha256"] = sha256_file(common_npz_path)

    bench_zero_overlap_index["common_all21"] = {
        "retained_eval_unseen_fold_indices": common_uf_idx,
        "retained_contact_domain_ids": [
            str(contact_domains[i]["domain_id"]) for i in range(n_ct) if i not in all21_ct_excl
        ],
        "retained_megascale_indices": [
            i for i in range(n_ms) if i not in all21_ms_excl
        ],
    }
    bench_idx_path = holdout_out_dir / "benchmarks_zero_overlap_index.json"
    bench_idx_sha = atomic_write_json_with_sha256(bench_idx_path, bench_zero_overlap_index)

    # Expand 21-arm audit to all 63 `(D, M, objective)` grid cells
    cells_63: list[dict[str, Any]] = []
    for d_b in D_BUCKETS:
        for m in M_ARMS:
            arm_doc = per_arm_audit[f"D{d_b}_M{m}"]
            uf_aud = arm_doc["eval_unseen_fold_audit"]
            for obj in OBJ_ORDER:
                cells_63.append(
                    {
                        "D_bucket": d_b,
                        "M_families": int(m),
                        "objective": obj,
                        "checkpoint_persisted": bool(d_b == "5M"),
                        "n_holdout_total": uf_aud["n_holdout_total"],
                        "n_cath_t_overlap": uf_aud["n_cath_t_overlap"],
                        "n_diamond_ge30_overlap": uf_aud["n_diamond_ge30_overlap"],
                        "n_foldseek_tm_ge0p5_overlap": uf_aud["n_foldseek_tm_ge0p5_overlap"],
                        "n_any_overlap_excluded": uf_aud["n_any_overlap_excluded"],
                        "n_true_unseen_fold_retained": uf_aud["n_true_unseen_fold_retained"],
                        "any_overlap_fraction": uf_aud["any_overlap_fraction"],
                    }
                )

    audit_manifest = {
        "schema": AUDIT_MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "bundle_sha256": combined_bundle_sha,
        "source_bundle_sha256s": bundle_shas,
        "original_holdout_split_nature": "unseen_pfam_with_partial_cath_t_overlap",
        "decontamination_criteria": {
            "cath_t_topology_disjoint": True,
            "cath_t_homology_transfer_pident_min": 25.0,
            "diamond_blastp_mode": "--ultra-sensitive",
            "diamond_max_allowed_pident": 30.0,
            "foldseek_max_allowed_tmscore": 0.50,
        },
        "coverage": {
            "n_eval_unseen_fold_candidates": n_uf,
            "n_eval_unseen_fold_with_cath_t": sum(1 for s in uf_cath_ts if s),
            "n_eval_unseen_fold_with_3d_structure_or_s40_template": n_uf_mapped_3d,
            "n_contacts_candidates": n_ct,
            "n_contacts_with_3d_structure": n_ct_mapped_3d,
            "n_megascale_candidates": n_ms,
            "n_megascale_with_3d_structure_or_s40_template": n_ms_mapped_3d,
            "n_unique_training_sequences_all21": len(train_id_to_seq),
            "n_training_3d_structures_and_s40_templates": n_train_3d_targets,
            "n_foldseek_alignments_inspected": n_foldseek_alignments,
        },
        "common_all21_split": {
            **common_uf_stats,
            "split_file": f"splits/{common_npz_path.name}",
            "split_sha256": common_meta["sha256"],
            "total_tokens": common_meta["total_tokens"],
        },
        "benchmarks_zero_overlap_index": {
            "file": bench_idx_path.name,
            "sha256": bench_idx_sha,
        },
        "n_arms_audited": len(per_arm_audit),
        "n_grid_cells_audited": len(cells_63),
        "per_arm": per_arm_audit,
        "grid_63_cells": cells_63,
        "build_wall_sec": round(time.perf_counter() - t0, 2),
    }
    assert_no_forbidden_infra_strings(audit_manifest, label=AUDIT_MANIFEST_SCHEMA)
    manifest_path = holdout_out_dir / "true_unseen_fold_audit_manifest.json"
    atomic_write_json_with_sha256(manifest_path, audit_manifest)
    print(
        f"[true-uf] Wrote audit manifest -> {manifest_path} "
        f"(common_all21 retained={common_uf_stats['n_true_unseen_fold_retained']}/{n_uf}, "
        f"wall={audit_manifest['build_wall_sec']}s)",
        flush=True,
    )
    return audit_manifest


def build_zero_overlap_contacts_panel(
    *,
    d5m_bundle_dir: Path,
    d25m_bundle_dir: Path,
    d100m_bundle_dir: Path,
    holdout_out_dir: Path,
    data_root: Path = REPO_ROOT,
    n_target_domains: int = 64,
    n_min_domains: int = 32,
    seed: int = 20261128,
    threads: int = 64,
) -> dict[str, Any]:
    """Construct an experimental CATH-S40 3D contact panel strictly disjoint from all 21 (D, M) arms."""
    t0 = time.perf_counter()
    cath_s40_fa = Path("/Data/public/datasets/cath-s40/cath-dataset-nonredundant-S40.atom.fa")
    cath_s40_tgz = Path("/Data/public/datasets/cath-s40/cath-dataset-nonredundant-S40.pdb.tgz")
    diamond_bin = data_root / "external/tools/diamond/diamond"
    foldseek_tgz = data_root / "external/tools/foldseek-linux-avx2.tar.gz"
    afdb_dir = data_root / "data/alphafold"

    # 1. Pre-select 1 candidate per PDB-4 code (80 <= L <= 300) across ALL CATH-S40 PDB families
    s40_all = _read_fasta_pairs(cath_s40_fa)
    by_pdb4: dict[str, tuple[str, str]] = {}
    for dom_id, sq in s40_all:
        p4 = dom_id[:4].lower()
        if p4 not in by_pdb4 and 80 <= len(sq) <= 300:
            by_pdb4[p4] = (dom_id, sq)
    rng = np.random.default_rng(int(seed))
    p4_keys = sorted(by_pdb4.keys())
    rng.shuffle(p4_keys)
    cand_s40 = [by_pdb4[k] for k in p4_keys]

    # 2. Load union of all 21 training splits + CATH-T union
    bundle_dirs = {"5M": d5m_bundle_dir, "25M": d25m_bundle_dir, "100M": d100m_bundle_dir}
    train_id_to_seq: dict[str, str] = {}
    for d_b in D_BUCKETS:
        for m in M_ARMS:
            st, mt = load_packed_split_npz(bundle_dirs[d_b] / f"splits/train_M{m}.npz")
            for sid_r, sq in zip(mt["ids"].tolist(), decode_store_sequences(st)):
                sid = str(sid_r)
                if sid not in train_id_to_seq:
                    train_id_to_seq[sid] = sq

    acc_to_pf: dict[str, str] = {}
    pf_tsv = data_root / "output/canonical/s2_1_natural_seq/phase_diagram_63/uniref50_pfam_single.tsv.gz"
    if pf_tsv.is_file():
        with gzip.open(pf_tsv, "rt", encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 2 and p[1].startswith("PF"):
                    acc_to_pf[p[0]] = p[1]

    import pyarrow.parquet as pq

    tbl = pq.read_table(
        data_root / "output/stage2_cache/uniref50_cath_l50_384.parquet",
        columns=["uniref50_id", "accession", "cath_h", "cath_t", "sequence"],
    )
    uid_to_t: dict[str, str] = {}
    acc_to_t: dict[str, str] = {}
    pf_to_ts: dict[str, set[str]] = defaultdict(set)
    cath_ref_by_h: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for uid, acc, ch, ct, sq in zip(
        tbl["uniref50_id"].to_pylist(),
        tbl["accession"].to_pylist(),
        tbl["cath_h"].to_pylist(),
        tbl["cath_t"].to_pylist(),
        tbl["sequence"].to_pylist(),
    ):
        if ct and CATH_T_RE.match(str(ct)):
            ct_s = str(ct)
            if uid:
                uid_to_t[str(uid)] = ct_s
            if acc:
                acc_to_t[str(acc)] = ct_s
                pf = acc_to_pf.get(str(acc))
                if pf:
                    pf_to_ts[pf].add(ct_s)
            if ch and sq and len(cath_ref_by_h[str(ch)]) < 8:
                cath_ref_by_h[str(ch)].append((f"cathref|{ct_s}|{uid}", str(sq)))
    del tbl

    all_train_cath_ts: set[str] = set()
    for sid in train_id_to_seq:
        acc = _extract_acc(sid)
        if sid in uid_to_t:
            all_train_cath_ts.add(uid_to_t[sid])
        if acc in acc_to_t:
            all_train_cath_ts.add(acc_to_t[acc])
        pf = acc_to_pf.get(acc)
        if pf:
            all_train_cath_ts.update(pf_to_ts.get(pf, ()))

    with tempfile.TemporaryDirectory(prefix="s2_1_ct_panel_") as tmp_s:
        work_dir = Path(tmp_s)
        cand_fa = work_dir / "cand_s40.fasta"
        _write_fasta(cand_fa, cand_s40)
        cath_ref_fa = work_dir / "cath_ref.fasta"
        _write_fasta(cath_ref_fa, [pair for pairs in cath_ref_by_h.values() for pair in pairs])

        # Filter 1: Zero CATH-T overlap with any training CATH-T
        cand_vs_cath = _run_diamond_search(
            diamond_bin,
            query_fasta=cand_fa,
            target_fasta=cath_ref_fa,
            work_dir=work_dir,
            tag="cand_vs_cath",
            sensitivity="--ultra-sensitive",
            max_target_seqs=20,
            evalue=1e-3,
            threads=threads,
        )
        excl_doms: set[str] = set()
        dom_to_cath_t: dict[str, str] = {}
        for dom_id, tid, pident, ev, qcov, scov in cand_vs_cath:
            if pident >= 25.0 and ev <= 1e-3 and (qcov >= 40.0 or scov >= 40.0):
                ct_hit = tid.split("|")[1]
                dom_to_cath_t.setdefault(dom_id, ct_hit)
                if ct_hit in all_train_cath_ts:
                    excl_doms.add(dom_id)

        surviving_1 = [(d, s) for d, s in cand_s40 if d not in excl_doms]
        surv1_fa = work_dir / "surv1.fasta"
        _write_fasta(surv1_fa, surviving_1)

        # Filter 2: Zero DIAMOND hit (pident >= 25% & E<=1e-3 OR pident >= 30%) against ALL 1.96M train seqs
        trn_fa = work_dir / "trn_union.fasta"
        _write_fasta(trn_fa, list(train_id_to_seq.items()))
        s40_all_fa = work_dir / "s40_all.fasta"
        _write_fasta(s40_all_fa, s40_all)

        hits_trn_surv1 = _run_diamond_search(
            diamond_bin,
            query_fasta=trn_fa,
            target_fasta=surv1_fa,
            work_dir=work_dir,
            tag="trn_to_surv1",
            sensitivity="--more-sensitive",
            max_target_seqs=len(surviving_1) + 32,
            evalue=1e-2,
            threads=threads,
        )
        for _tr_id, dom_id, pident, ev, _qc, _sc in hits_trn_surv1:
            if pident >= 30.0 or (pident >= 25.0 and ev <= 1e-3):
                excl_doms.add(dom_id)

        surviving_2 = [(d, s) for d, s in surviving_1 if d not in excl_doms][:800]
        surv2_ids = {d for d, _ in surviving_2}

        # Identify CATH-S40 3D structures present in training
        trn_s40_hits = _run_diamond_search(
            diamond_bin,
            query_fasta=trn_fa,
            target_fasta=s40_all_fa,
            work_dir=work_dir,
            tag="trn_to_s40all",
            sensitivity="--sensitive",
            max_target_seqs=2,
            evalue=1e-5,
            min_id=30.0,
            threads=threads,
        )
        trn_s40_doms = {dom_id for _tr, dom_id, pid, ev, _qc, _sc in trn_s40_hits if pid >= 30.0 and ev <= 1e-5}

        # Filter 3: Foldseek TM < 0.50 against all training CATH-S40 + AFDB 3D structures
        q_pdb_dir = work_dir / "q_pdbs"
        t_pdb_dir = work_dir / "t_pdbs"
        q_pdb_dir.mkdir()
        t_pdb_dir.mkdir()
        cand_pdb_texts: dict[str, str] = {}

        needed_tgz = surv2_ids | trn_s40_doms
        with tarfile.open(cath_s40_tgz, "r:gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                dom_id = Path(member.name).name
                if dom_id not in needed_tgz:
                    continue
                fh_m = tf.extractfile(member)
                if fh_m is None:
                    continue
                raw = fh_m.read()
                if dom_id in surv2_ids:
                    (q_pdb_dir / f"{dom_id}.pdb").write_bytes(raw)
                    cand_pdb_texts[dom_id] = raw.decode("utf-8", errors="replace")
                if dom_id in trn_s40_doms:
                    (t_pdb_dir / f"{dom_id}.pdb").write_bytes(raw)

        afdb_map: dict[str, Path] = {}
        if afdb_dir.is_dir():
            for fname in os.listdir(afdb_dir):
                if fname.startswith("AF-") and fname.endswith(".pdb.gz"):
                    parts_af = fname.split("-")
                    if len(parts_af) >= 2:
                        afdb_map.setdefault(parts_af[1], afdb_dir / fname)
        for idx_af, tr_sid in enumerate(train_id_to_seq):
            p_af = afdb_map.get(_extract_acc(tr_sid))
            if p_af is not None:
                parsed = _parse_afdb_ca(p_af)
                if parsed is not None:
                    _write_ca_pdb(t_pdb_dir / f"af_{idx_af:06d}.pdb", parsed[0], parsed[1])

        fs_tools = work_dir / "fs_tools"
        fs_tools.mkdir()
        with tarfile.open(foldseek_tgz, "r:gz") as tf:
            tf.extractall(path=fs_tools)
        foldseek_bin = fs_tools / "foldseek/bin/foldseek"
        fs_hits = work_dir / "fs_hits.tsv"
        subprocess.run(
            [
                str(foldseek_bin),
                "easy-search",
                str(q_pdb_dir),
                str(t_pdb_dir),
                str(fs_hits),
                str(work_dir / "fs_tmp"),
                "--threads",
                str(min(64, int(threads))),
                "-s",
                "7.5",
                "--format-output",
                "query,target,alntmscore,qtmscore,ttmscore",
                "-v",
                "0",
            ],
            check=True,
        )
        if fs_hits.is_file():
            with fs_hits.open("r", encoding="utf-8") as fh:
                for line in fh:
                    p = line.rstrip("\n").split("\t")
                    if len(p) >= 5 and max(float(p[2]), float(p[3]), float(p[4])) >= 0.50:
                        excl_doms.add(p[0].removesuffix(".pdb"))

    # Package up to n_target_domains (>= n_min_domains) clean experimental 3D domains with >= 6 long-range contacts
    arrays: dict[str, np.ndarray] = {}
    domains_meta: list[dict[str, Any]] = []
    for dom_id, _sq_fa in surviving_2:
        if dom_id in excl_doms or dom_id not in cand_pdb_texts:
            continue
        sq_pdb, cb, mask = _parse_pdb_cb_text(cand_pdb_texts[dom_id])
        L = len(sq_pdb)
        if L < 80 or L > 384 or not set(sq_pdb).issubset(AA20_SET):
            continue
        ii, jj = np.triu_indices(L, k=24)
        dists = np.linalg.norm(cb[ii] - cb[jj], axis=-1)
        n_lr_ct = int(np.sum(dists < 8.0))
        if n_lr_ct < 6:
            continue
        ii6, jj6 = np.triu_indices(L, k=6)
        n_ct6 = int(np.sum(np.linalg.norm(cb[ii6] - cb[jj6], axis=-1) < 8.0))
        arrays[f"cb_{dom_id}"] = cb
        arrays[f"mask_{dom_id}"] = mask
        ct_code = dom_to_cath_t.get(dom_id, f"cath_s40_orphan_{dom_id[:4].lower()}")
        domains_meta.append(
            {
                "domain_id": dom_id,
                "cath_superfamily": f"{ct_code}.1" if CATH_T_RE.match(ct_code) else ct_code,
                "cath_topology": ct_code,
                "length": L,
                "n_contacts_sep6": n_ct6,
                "n_contacts_long_range_sep24": n_lr_ct,
                "sequence": sq_pdb,
                "source": "cath_s40_experimental_zero_overlap_all21",
            }
        )
        if len(domains_meta) >= int(n_target_domains):
            break

    if len(domains_meta) < int(n_min_domains):
        raise RuntimeError(
            f"Constructed only {len(domains_meta)}/{n_min_domains} zero-overlap CATH-S40 contact domains"
        )

    bench_dir = holdout_out_dir / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    out_npz = bench_dir / "true_unseen_fold_contacts.npz"
    out_meta = bench_dir / "true_unseen_fold_contacts_meta.json"
    np.savez_compressed(out_npz, **arrays)
    meta_doc = {
        "schema": "s2_1_true_unseen_fold_contacts",
        "npz_file": out_npz.name,
        "npz_sha256": sha256_file(out_npz),
        "n_domains": len(domains_meta),
        "n_distinct_topologies": len({d["cath_topology"] for d in domains_meta}),
        "strictly_disjoint_from_all_21_arms": True,
        "domains": domains_meta,
        "build_wall_sec": round(time.perf_counter() - t0, 2),
    }
    meta_sha = atomic_write_json_with_sha256(out_meta, meta_doc)

    manifest_path = holdout_out_dir / "true_unseen_fold_audit_manifest.json"
    if manifest_path.is_file():
        aud = json.loads(manifest_path.read_text(encoding="utf-8"))
        aud["true_unseen_fold_contacts_panel"] = {
            "meta_file": f"benchmarks/{out_meta.name}",
            "meta_sha256": meta_sha,
            "npz_file": f"benchmarks/{out_npz.name}",
            "npz_sha256": meta_doc["npz_sha256"],
            "n_domains": len(domains_meta),
            "strictly_disjoint_from_all_21_arms": True,
        }
        atomic_write_json_with_sha256(manifest_path, aud)

    print(
        f"[true-uf-contacts] Packaged {len(domains_meta)} strictly zero-overlap CATH-S40 3D contact domains "
        f"-> {out_npz} ({meta_doc['build_wall_sec']}s)",
        flush=True,
    )
    return meta_doc


@torch.no_grad()
def evaluate_d5m_saved_checkpoints(
    *,
    checkpoints_dir: Path,
    d5m_bundle_dir: Path,
    holdout_dir: Path,
    out_eval_json: Path,
    device: str = "auto",
    gpus: str = "",
    no_multi_gpu: bool = False,
    batch_size: int = 256,
    n_draws: int = NUM_EVAL_STRATA,
    loo_probes: int = DEFAULT_LOO_PROBES,
    shard_index: int = 0,
    num_shards: int = 1,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Run forward evaluation on persisted `D = 5M` (`p2_mdiv_*_final.pt`) checkpoints."""
    t0 = time.perf_counter()
    audit_manifest = json.loads(
        (holdout_dir / "true_unseen_fold_audit_manifest.json").read_text(encoding="utf-8")
    )

    ckpt_files = sorted(checkpoints_dir.glob("p2_mdiv_*_final.pt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No p2_mdiv_*_final.pt checkpoints found in {checkpoints_dir}")

    gpu_ids = resolve_visible_gpu_ids(gpus or None)
    if (
        int(num_shards) == 1
        and not no_multi_gpu
        and os.environ.get("PLM_DISABLE_AUTOSPAWN", "0") != "1"
        and str(device).strip().lower() in ("", "auto")
        and len(gpu_ids) >= 2
        and len(ckpt_files) >= 2
    ):
        n_shards = min(len(gpu_ids), len(ckpt_files))
        out_eval_json = out_eval_json.resolve()
        out_eval_json.parent.mkdir(parents=True, exist_ok=True)
        script_path = str(Path(__file__).resolve())
        shard_paths = [
            out_eval_json.with_name(f".{out_eval_json.stem}.shard_{s}_of_{n_shards}.json")
            for s in range(n_shards)
        ]

        def _build_shard_cmd(_idx: int, s_idx: int, _gpu_tok: str) -> list[str]:
            cmd = [
                sys.executable,
                script_path,
                "--mode",
                "eval_checkpoints",
                "--checkpoints-dir",
                str(checkpoints_dir),
                "--d5m-bundle-dir",
                str(d5m_bundle_dir),
                "--holdout-dir",
                str(holdout_dir),
                "--out-eval-json",
                str(shard_paths[s_idx]),
                "--device",
                "auto",
                "--batch-size",
                str(batch_size),
                "--n-draws",
                str(n_draws),
                "--loo-probes",
                str(loo_probes),
                "--shard-index",
                str(s_idx),
                "--num-shards",
                str(n_shards),
                "--no-multi-gpu",
            ]
            if git_commit:
                cmd.extend(["--git-commit", str(git_commit)])
            return cmd

        try:
            run_multi_gpu_job_queue(
                list(range(n_shards)),
                _build_shard_cmd,
                gpus=gpu_ids[:n_shards],
                label="s2-1-d5m-true-uf-eval",
            )
            shard_docs = [json.loads(sp.read_text(encoding="utf-8")) for sp in shard_paths]
        finally:
            for sp in shard_paths:
                sp.unlink(missing_ok=True)
                sp.with_name(f"{sp.name}.sha256").unlink(missing_ok=True)

        ordered_slots: list[dict[str, Any] | None] = [None] * len(ckpt_files)
        for s_idx, doc in enumerate(shard_docs):
            for local_k, row in enumerate(doc.get("runs", [])):
                g_pos = s_idx + local_k * n_shards
                if g_pos < len(ordered_slots):
                    ordered_slots[g_pos] = row
        merged_runs = [r for r in ordered_slots if r is not None]

        payload = {
            "schema": EVAL_RECEIPTS_SCHEMA,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_commit": git_commit or "staged_remote",
            "bundle_sha256": audit_manifest["bundle_sha256"],
            "shard_index": 0,
            "num_shards": 1,
            "n_evaluated": len(merged_runs),
            "runs": merged_runs,
            "total_wall_sec": round(time.perf_counter() - t0, 2),
        }
        assert_no_forbidden_infra_strings(payload, label=EVAL_RECEIPTS_SCHEMA)
        atomic_write_json_with_sha256(out_eval_json, payload)
        return payload

    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if str(device).strip().lower() in ("", "auto")
        else torch.device(device)
    )
    if dev.type == "cuda" and dev.index is not None:
        torch.cuda.set_device(dev.index)

    bench_index = json.loads(
        (holdout_dir / "benchmarks_zero_overlap_index.json").read_text(encoding="utf-8")
    )

    orig_uf_store, _ = load_packed_split_npz(d5m_bundle_dir / "splits/eval_unseen_fold.npz")
    common_uf_store, _ = load_packed_split_npz(
        holdout_dir / "splits/eval_true_unseen_fold_common_all21.npz"
    )
    all_contact_domains = _load_contact_domains_from_bundle(d5m_bundle_dir)
    panel_ct_meta = holdout_dir / "benchmarks/true_unseen_fold_contacts_meta.json"
    panel_ct_npz = holdout_dir / "benchmarks/true_unseen_fold_contacts.npz"
    panel_contact_domains = (
        _load_contact_domains_from_paths(panel_ct_meta, panel_ct_npz)
        if (panel_ct_meta.is_file() and panel_ct_npz.is_file())
        else None
    )
    with gzip.open(d5m_bundle_dir / "benchmarks/megascale_ddg.json.gz", "rt", encoding="utf-8") as fh:
        megascale_full = json.load(fh)
    all_ms_domains = list(megascale_full.get("domains", []))

    selected_ckpts = ckpt_files[int(shard_index) :: max(1, int(num_shards))]

    evaluated_runs: list[dict[str, Any]] = []
    for idx_ck, ckpt_path in enumerate(selected_ckpts):
        t_ck = time.perf_counter()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        spec_dict = ckpt["run_spec"]
        run_spec = Stage2RunSpec(**spec_dict)
        arm_id = run_spec.arm_id  # e.g. "M64"
        m_val = int(arm_id.lstrip("M"))
        arm_key = f"D5M_M{m_val}"

        model = VariableLengthProteinTransformer(
            run_spec.scale_id,
            run_spec.objective,
            max_seq_len=run_spec.max_seq_len,
        ).to(dev)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        train_sub_store, _ = load_packed_split_npz(
            d5m_bundle_dir / f"splits/eval_train_sub_{arm_id}.npz"
        )
        homolog_store, _ = load_packed_split_npz(
            d5m_bundle_dir / f"splits/eval_unseen_homolog_{arm_id}.npz"
        )
        true_uf_store, _ = load_packed_split_npz(
            holdout_dir / f"splits/eval_true_unseen_fold_{arm_key}.npz"
        )

        base_eval_seed = int(run_spec.seed) + 7919
        # 1. Three-tier bits on per-arm strict zero-topology-overlap `true_unseen_fold`
        tt_true_uf = evaluate_three_tier_bits(
            model,
            train_sub_store=train_sub_store,
            unseen_homolog_store=homolog_store,
            unseen_fold_store=true_uf_store,
            objective=run_spec.objective,
            batch_size=int(batch_size),
            precision=run_spec.precision,
            n_draws=int(n_draws),
            loo_probes=int(loo_probes),
            eval_seed=base_eval_seed,
            mask_rate=run_spec.effective_mask_rate,
            eval_temperature_calibration=True,
        )

        # 2. Original `unseen_pfam` (`eval_unseen_fold.npz`) verification under identical seed
        orig_uf_native = evaluate_split_native(
            model,
            orig_uf_store,
            objective=run_spec.objective,
            batch_size=int(batch_size),
            precision=run_spec.precision,
            n_draws=int(n_draws),
            eval_seed=base_eval_seed + 2 * 101,
            mask_rate=run_spec.effective_mask_rate,
            eval_temperature_calibration=True,
        )

        # 3. Fixed common_all21 `true_unseen_fold` (identical holdout set across all M in {64..4096})
        common_uf_native = evaluate_split_native(
            model,
            common_uf_store,
            objective=run_spec.objective,
            batch_size=int(batch_size),
            precision=run_spec.precision,
            n_draws=int(n_draws),
            eval_seed=base_eval_seed + 2 * 101,
            mask_rate=run_spec.effective_mask_rate,
            eval_temperature_calibration=True,
        )
        common_uf_loo = (
            {
                "mode": "ar_causal",
                "n_sequences": common_uf_native["n_sequences"],
                "bits_per_res": common_uf_native["bits_per_res"],
            }
            if canonicalize_objective(run_spec.objective) == "ar"
            else evaluate_split_loo(
                model,
                common_uf_store,
                objective=canonicalize_objective(run_spec.objective),
                batch_size=int(batch_size),
                precision=run_spec.precision,
                n_probes=int(loo_probes),
                eval_seed=base_eval_seed + 10_000 + 2 * 101,
            )
        )

        # 4. Contacts on zero-topology-overlap 3D contact targets
        keep_ct_ids = set(bench_index[arm_key]["retained_contact_domain_ids"])
        filt_contacts = [d for d in all_contact_domains if str(d["domain_id"]) in keep_ct_ids]
        contacts_legacy_filtered = (
            evaluate_unseen_fold_contacts(
                model,
                filt_contacts,
                objective=canonicalize_objective(run_spec.objective),
                batch_size=int(batch_size),
                precision=run_spec.precision,
            )
            if filt_contacts
            else None
        )
        if panel_contact_domains is not None:
            contacts_true_uf = evaluate_unseen_fold_contacts(
                model,
                panel_contact_domains,
                objective=canonicalize_objective(run_spec.objective),
                batch_size=int(batch_size),
                precision=run_spec.precision,
            )
        else:
            contacts_true_uf = contacts_legacy_filtered or evaluate_unseen_fold_contacts(
                model,
                [],
                objective=canonicalize_objective(run_spec.objective),
                batch_size=int(batch_size),
                precision=run_spec.precision,
            )

        # 5. MegaScale ddG on per-arm zero-topology-overlap MegaScale domains
        keep_ms_idx = set(bench_index[arm_key]["retained_megascale_indices"])
        filt_ms_payload = {
            "domains": [all_ms_domains[i] for i in sorted(keep_ms_idx)],
        }
        megascale_true_uf = evaluate_megascale_ddg(
            model,
            filt_ms_payload,
            objective=canonicalize_objective(run_spec.objective),
            batch_size=int(batch_size),
            precision=run_spec.precision,
        )

        nat = tt_true_uf["native"]
        tcal = tt_true_uf.get("temperature_calibration") or {}
        h_uf_cal = float(nat["H_unseen_fold_cal"])
        dh_univ_cal = float(LOG2_20 - h_uf_cal)
        nat["delta_h_univ_cal"] = dh_univ_cal
        nat["delta_h_spec_cal"] = float(h_uf_cal - float(nat["H_unseen_homolog"]))

        com_tcal = common_uf_native.get("temperature_calibration") or {}
        com_h_cal = float(com_tcal["calibrated_bits_per_tok"])

        row_eval = {
            "run_id": run_spec.run_id,
            "D_bucket": "5M",
            "M_families": m_val,
            "arm_id": arm_id,
            "objective": canonicalize_objective(run_spec.objective),
            "objective_raw": run_spec.objective,
            "paradigm_display": objective_display_name(run_spec.objective),
            "scale_id": run_spec.scale_id,
            "epoch_evaluated": int(ckpt.get("epoch", run_spec.max_epochs)),
            "checkpoint_sha256": str(
                ckpt.get("original_checkpoint_sha256") or sha256_file(ckpt_path)
            ),
            "unseen_pfam_recheck": {
                "n_sequences": orig_uf_native["n_sequences"],
                "H_unseen_pfam": float(orig_uf_native["bits_per_res"]),
                "H_unseen_pfam_cal": float(
                    (orig_uf_native.get("temperature_calibration") or {})["calibrated_bits_per_tok"]
                ),
                "Delta_cal": float(
                    (orig_uf_native.get("temperature_calibration") or {})["Delta_cal"]
                ),
                "optimal_temperature": float(
                    (orig_uf_native.get("temperature_calibration") or {})["optimal_temperature"]
                ),
            },
            "true_unseen_fold_per_arm": {
                "n_sequences": true_uf_store.n_sequences,
                "total_tokens": true_uf_store.total_tokens,
                "H_train": float(nat["H_train"]),
                "H_unseen_homolog": float(nat["H_unseen_homolog"]),
                "H_true_unseen_fold": float(nat["H_unseen_fold"]),
                "H_true_unseen_fold_cal": h_uf_cal,
                "Delta_cal": float(nat["Delta_cal"]),
                "optimal_temperature": float(tcal.get("optimal_temperature", float("nan"))),
                "delta_h_univ": float(nat["delta_h_univ"]),
                "delta_h_univ_cal": dh_univ_cal,
                "delta_h_spec": float(nat["delta_h_spec"]),
                "delta_h_spec_cal": float(nat["delta_h_spec_cal"]),
                "delta_h_res": float(nat["delta_h_res"]),
                "H_true_unseen_fold_loo": float(tt_true_uf["loo"]["H_unseen_fold"]),
                "contacts": contacts_true_uf,
                "contacts_legacy49_filtered": contacts_legacy_filtered,
                "megascale": megascale_true_uf,
            },
            "true_unseen_fold_common_all21": {
                "n_sequences": common_uf_native["n_sequences"],
                "total_tokens": common_uf_native["total_residues"],
                "H_true_unseen_fold": float(common_uf_native["bits_per_res"]),
                "H_true_unseen_fold_cal": com_h_cal,
                "Delta_cal": float(com_tcal["Delta_cal"]),
                "optimal_temperature": float(com_tcal["optimal_temperature"]),
                "delta_h_univ_cal": float(LOG2_20 - com_h_cal),
                "delta_h_spec": float(
                    float(common_uf_native["bits_per_res"]) - float(nat["H_unseen_homolog"])
                ),
                "delta_h_spec_cal": float(com_h_cal - float(nat["H_unseen_homolog"])),
                "H_true_unseen_fold_loo": float(common_uf_loo["bits_per_res"]),
            },
            "eval_wall_sec": round(time.perf_counter() - t_ck, 2),
        }
        evaluated_runs.append(row_eval)
        del model, ckpt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[true-uf-eval] ({idx_ck + 1}/{len(selected_ckpts)}) {run_spec.run_id}: "
            f"H_pfam_cal={row_eval['unseen_pfam_recheck']['H_unseen_pfam_cal']:.4f} -> "
            f"H_true_uf_cal={h_uf_cal:.4f}, Delta_cal={row_eval['true_unseen_fold_per_arm']['Delta_cal']:.4f} "
            f"({row_eval['eval_wall_sec']}s)",
            flush=True,
        )

    payload = {
        "schema": EVAL_RECEIPTS_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit or "staged_remote",
        "bundle_sha256": audit_manifest["bundle_sha256"],
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "n_evaluated": len(evaluated_runs),
        "runs": evaluated_runs,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    assert_no_forbidden_infra_strings(payload, label=EVAL_RECEIPTS_SCHEMA)
    atomic_write_json_with_sha256(out_eval_json, payload)
    return payload


def _norm_obj_3way(raw: str) -> str:
    c = canonicalize_objective(raw)
    return "mdm" if c == "oa_uniform" else c


def _r5(val: float | None) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), 5)


def build_phase63_true_unseen_fold_comparison_summary(
    *,
    d5m_runs_dir: Path,
    phase63_runs_dir: Path,
    holdout_dir: Path,
    eval_receipts_paths: Sequence[Path],
    out_comparison_json: Path,
    m4096_summary_json: Path | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Combine 63-cell overlap audit + 21 D=5M forward evals + 42 D=25M/100M honest null records."""
    commit = resolve_git_commit(git_commit)
    audit_manifest = json.loads(
        (holdout_dir / "true_unseen_fold_audit_manifest.json").read_text(encoding="utf-8")
    )

    eval_by_run_id: dict[str, dict[str, Any]] = {}
    for p in eval_receipts_paths:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        for r in doc.get("runs", []):
            eval_by_run_id[str(r["run_id"])] = r

    # Load all 63 original training receipts
    orig_receipts: list[tuple[str, dict[str, Any]]] = []
    for p in sorted(d5m_runs_dir.glob("*.json")):
        if not p.name.endswith(".sha256"):
            orig_receipts.append(("5M", json.loads(p.read_text(encoding="utf-8"))))
    for p in sorted(phase63_runs_dir.glob("*.json")):
        if not p.name.endswith(".sha256"):
            rec = json.loads(p.read_text(encoding="utf-8"))
            rid = str(rec.get("run_id", "")).lower()
            d_b = "100M" if "d100m" in rid else "25M"
            orig_receipts.append((d_b, rec))

    cells_out: list[dict[str, Any]] = []
    fit_obs_pfam: list[dict[str, Any]] = []
    fit_obs_true_uf_per_arm: list[dict[str, Any]] = []
    fit_obs_true_uf_common: list[dict[str, Any]] = []

    for d_b, rec in orig_receipts:
        run_id = str(rec["run_id"])
        arm_id = str(rec.get("arm_id", ""))
        m_val = int(arm_id.lstrip("M"))
        obj_3 = _norm_obj_3way(str(rec["objective"]))
        arm_key = f"D{d_b}_M{m_val}"
        arm_aud = audit_manifest["per_arm"][arm_key]
        uf_aud = arm_aud["eval_unseen_fold_audit"]

        fe = rec.get("final_eval") or (rec.get("milestones") or [{}])[-1]
        tt_nat = ((fe.get("three_tier_bits") or {}).get("native")) or {}
        tt_cal = ((fe.get("three_tier_bits") or {}).get("temperature_calibration")) or {}
        ct_lr = ((fe.get("contacts") or {}).get("long_range_sep_ge_24")) or {}
        ms_doc = fe.get("megascale") or {}
        ms_uf = ((ms_doc.get("by_stratum") or {}).get("unseen_fold_natural")) or {}
        pg_full = fe.get("proteingym_full") or {}

        h_pfam = float(tt_nat["H_unseen_fold"])
        h_pfam_cal = float(tt_nat.get("H_unseen_fold_cal", tt_cal.get("calibrated_bits_per_tok")))
        dcal_pfam = float(tt_nat.get("Delta_cal", tt_cal.get("Delta_cal")))
        dh_univ_pfam_cal = float(LOG2_20 - h_pfam_cal)
        dh_spec_pfam = float(tt_nat["delta_h_spec"])

        unseen_pfam_metrics = {
            "n_sequences": uf_aud["n_holdout_total"],
            "H_unseen_pfam": _r5(h_pfam),
            "H_unseen_pfam_cal": _r5(h_pfam_cal),
            "Delta_cal": _r5(dcal_pfam),
            "delta_h_univ": _r5(tt_nat.get("delta_h_univ")),
            "delta_h_univ_cal": _r5(dh_univ_pfam_cal),
            "delta_h_spec": _r5(dh_spec_pfam),
            "delta_h_spec_cal": _r5(h_pfam_cal - float(tt_nat["H_unseen_homolog"])),
            "LR_AUROC": _r5(ct_lr.get("auroc")),
            "LR_P_at_L": _r5(ct_lr.get("p_at_L")),
            "MegaScale_overall": _r5(ms_doc.get("overall_spearman_mean")),
            "MegaScale_unseen_fold": _r5(ms_uf.get("spearman_mean")),
            "PG_full": _r5(pg_full.get("assay_mean_spearman")),
        }

        ev = eval_by_run_id.get(run_id)
        ckpt_persisted = ev is not None
        true_uf_block: dict[str, Any] | None = None
        deltas_block: dict[str, Any] | None = None

        if ev is not None:
            pa = ev["true_unseen_fold_per_arm"]
            ca = ev["true_unseen_fold_common_all21"]
            pa_ct = (pa["contacts"].get("long_range_sep_ge_24")) or {}
            pa_ms = pa["megascale"]
            pa_ms_uf = ((pa_ms.get("by_stratum") or {}).get("unseen_fold_natural")) or {}
            true_uf_block = {
                "n_sequences_per_arm": pa["n_sequences"],
                "H_true_unseen_fold": _r5(pa["H_true_unseen_fold"]),
                "H_true_unseen_fold_cal": _r5(pa["H_true_unseen_fold_cal"]),
                "Delta_cal": _r5(pa["Delta_cal"]),
                "optimal_temperature": _r5(pa["optimal_temperature"]),
                "delta_h_univ": _r5(pa["delta_h_univ"]),
                "delta_h_univ_cal": _r5(pa["delta_h_univ_cal"]),
                "delta_h_spec": _r5(pa["delta_h_spec"]),
                "delta_h_spec_cal": _r5(pa["delta_h_spec_cal"]),
                "H_true_unseen_fold_loo": _r5(pa["H_true_unseen_fold_loo"]),
                "LR_AUROC": _r5(pa_ct.get("auroc")),
                "LR_P_at_L": _r5(pa_ct.get("p_at_L")),
                "contacts_n_domains": pa_ct.get("n_domains"),
                "MegaScale_overall": _r5(pa_ms.get("overall_spearman_mean")),
                "MegaScale_unseen_fold": _r5(pa_ms_uf.get("spearman_mean")),
                "megascale_n_domains": pa_ms.get("n_domains"),
                "common_all21_fixed_holdout": {
                    "n_sequences": ca["n_sequences"],
                    "H_true_unseen_fold": _r5(ca["H_true_unseen_fold"]),
                    "H_true_unseen_fold_cal": _r5(ca["H_true_unseen_fold_cal"]),
                    "Delta_cal": _r5(ca["Delta_cal"]),
                    "delta_h_univ_cal": _r5(ca["delta_h_univ_cal"]),
                    "delta_h_spec": _r5(ca["delta_h_spec"]),
                    "delta_h_spec_cal": _r5(ca["delta_h_spec_cal"]),
                },
            }
            deltas_block = {
                "delta_H_cal_true_uf_minus_pfam": _r5(pa["H_true_unseen_fold_cal"] - h_pfam_cal),
                "delta_H_raw_true_uf_minus_pfam": _r5(pa["H_true_unseen_fold"] - h_pfam),
                "delta_Delta_cal_true_uf_minus_pfam": _r5(pa["Delta_cal"] - dcal_pfam),
                "delta_dh_univ_cal_true_uf_minus_pfam": _r5(
                    pa["delta_h_univ_cal"] - dh_univ_pfam_cal
                ),
                "delta_LR_AUROC_true_uf_minus_pfam": (
                    _r5(pa_ct["auroc"] - ct_lr["auroc"])
                    if (pa_ct.get("auroc") is not None and ct_lr.get("auroc") is not None)
                    else None
                ),
                "unseen_pfam_recheck_max_abs_diff_bits": _r5(
                    abs(ev["unseen_pfam_recheck"]["H_unseen_pfam"] - h_pfam)
                ),
            }
            n_tok = float((rec.get("corpus_stats") or {}).get("n_train_unique_tokens", 5_000_000))
            fit_obs_pfam.append(
                {
                    "M": m_val,
                    "objective": str(rec["objective"]),
                    "delta_h_univ_cal": dh_univ_pfam_cal,
                    "delta_h_spec": dh_spec_pfam,
                    "total_tokens": n_tok,
                }
            )
            fit_obs_true_uf_per_arm.append(
                {
                    "M": m_val,
                    "objective": str(rec["objective"]),
                    "delta_h_univ_cal": float(pa["delta_h_univ_cal"]),
                    "delta_h_spec": float(pa["delta_h_spec"]),
                    "total_tokens": n_tok,
                }
            )
            fit_obs_true_uf_common.append(
                {
                    "M": m_val,
                    "objective": str(rec["objective"]),
                    "delta_h_univ_cal": float(ca["delta_h_univ_cal"]),
                    "delta_h_spec": float(ca["delta_h_spec"]),
                    "total_tokens": n_tok,
                }
            )

        cells_out.append(
            {
                "run_id": run_id,
                "D_bucket": d_b,
                "M_families": m_val,
                "objective": obj_3,
                "objective_raw": rec.get("objective"),
                "paradigm_display": {"ar": "AR", "mlm_15": "MLM-15%", "mdm": "MDM"}[obj_3],
                "checkpoint_persisted": ckpt_persisted,
                "checkpoint_absence_reason": (
                    None
                    if ckpt_persisted
                    else "ephemeral_spot_shm_run_on_20261129_uploaded_json_receipt_only_retraining_prohibited"
                ),
                "holdout_overlap_audit": {
                    "n_holdout_total": uf_aud["n_holdout_total"],
                    "n_cath_t_overlap": uf_aud["n_cath_t_overlap"],
                    "n_diamond_ge30_overlap": uf_aud["n_diamond_ge30_overlap"],
                    "n_foldseek_tm_ge0p5_overlap": uf_aud["n_foldseek_tm_ge0p5_overlap"],
                    "n_any_overlap_excluded": uf_aud["n_any_overlap_excluded"],
                    "n_true_unseen_fold_retained": uf_aud["n_true_unseen_fold_retained"],
                    "any_overlap_fraction": uf_aud["any_overlap_fraction"],
                },
                "H_train": _r5(tt_nat.get("H_train")),
                "H_unseen_homolog": _r5(tt_nat.get("H_unseen_homolog")),
                "delta_h_res": _r5(tt_nat.get("delta_h_res")),
                "unseen_pfam": unseen_pfam_metrics,
                "true_unseen_fold": true_uf_block,
                "true_unseen_fold_vs_unseen_pfam_delta": deltas_block,
            }
        )

    cells_out.sort(
        key=lambda r: (
            D_BUCKETS.index(r["D_bucket"]),
            r["M_families"],
            OBJ_ORDER.index(r["objective"]),
        )
    )

    # Summarize D=5M side-by-side scaling across objectives
    d5m_by_obj: dict[str, Any] = {}
    for obj_3 in OBJ_ORDER:
        sub = [c for c in cells_out if c["D_bucket"] == "5M" and c["objective"] == obj_3 and c["true_unseen_fold"] is not None]
        if not sub:
            continue
        r64 = next((c for c in sub if c["M_families"] == 64), None)
        r4096 = next((c for c in sub if c["M_families"] == 4096), None)
        d5m_by_obj[obj_3] = {
            "n_evaluated": len(sub),
            "mean_H_unseen_pfam_cal": _r5(
                float(np.mean([c["unseen_pfam"]["H_unseen_pfam_cal"] for c in sub]))
            ),
            "mean_H_true_unseen_fold_cal": _r5(
                float(np.mean([c["true_unseen_fold"]["H_true_unseen_fold_cal"] for c in sub]))
            ),
            "mean_delta_H_cal_true_uf_minus_pfam": _r5(
                float(
                    np.mean(
                        [
                            c["true_unseen_fold_vs_unseen_pfam_delta"]["delta_H_cal_true_uf_minus_pfam"]
                            for c in sub
                        ]
                    )
                )
            ),
            "mean_Delta_cal_unseen_pfam": _r5(
                float(np.mean([c["unseen_pfam"]["Delta_cal"] for c in sub]))
            ),
            "mean_Delta_cal_true_unseen_fold": _r5(
                float(np.mean([c["true_unseen_fold"]["Delta_cal"] for c in sub]))
            ),
            "mean_LR_AUROC_unseen_pfam": _r5(
                float(np.mean([c["unseen_pfam"]["LR_AUROC"] for c in sub]))
            ),
            "mean_LR_AUROC_true_unseen_fold": _r5(
                float(np.mean([c["true_unseen_fold"]["LR_AUROC"] for c in sub]))
            ),
            "M64_to_M4096_dh_univ_cal_gain_unseen_pfam": (
                _r5(r4096["unseen_pfam"]["delta_h_univ_cal"] - r64["unseen_pfam"]["delta_h_univ_cal"])
                if (r64 and r4096)
                else None
            ),
            "M64_to_M4096_dh_univ_cal_gain_true_unseen_fold": (
                _r5(
                    r4096["true_unseen_fold"]["delta_h_univ_cal"]
                    - r64["true_unseen_fold"]["delta_h_univ_cal"]
                )
                if (r64 and r4096)
                else None
            ),
            "M64_to_M4096_dh_univ_cal_gain_common_all21": (
                _r5(
                    r4096["true_unseen_fold"]["common_all21_fixed_holdout"]["delta_h_univ_cal"]
                    - r64["true_unseen_fold"]["common_all21_fixed_holdout"]["delta_h_univ_cal"]
                )
                if (r64 and r4096)
                else None
            ),
        }

    scaling_fits_comparison = {
        "unseen_pfam_d5m": fit_family_diversity_scaling(fit_obs_pfam)["by_objective"],
        "true_unseen_fold_per_arm_d5m": fit_family_diversity_scaling(fit_obs_true_uf_per_arm)[
            "by_objective"
        ],
        "true_unseen_fold_common_all21_d5m": fit_family_diversity_scaling(fit_obs_true_uf_common)[
            "by_objective"
        ],
    }

    summary = {
        "schema": COMPARISON_SUMMARY_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "bundle_sha256": audit_manifest["bundle_sha256"],
        "source_bundle_sha256s": audit_manifest["source_bundle_sha256s"],
        "audit_manifest_sha256": sha256_file(
            holdout_dir / "true_unseen_fold_audit_manifest.json"
        ),
        "counts": {
            "n_grid_cells_total": len(cells_out),
            "n_grid_cells_overlap_audited": len(cells_out),
            "n_checkpoints_persisted_and_evaluated": sum(
                1 for c in cells_out if c["checkpoint_persisted"]
            ),
            "n_checkpoints_unpersisted_honest_null": sum(
                1 for c in cells_out if not c["checkpoint_persisted"]
            ),
        },
        "overlap_audit_overview": {
            "n_holdout_candidates": audit_manifest["coverage"]["n_eval_unseen_fold_candidates"],
            "common_all21_retained": audit_manifest["common_all21_split"][
                "n_true_unseen_fold_retained"
            ],
            "common_all21_any_overlap_fraction": audit_manifest["common_all21_split"][
                "any_overlap_fraction"
            ],
            "overlap_fraction_range_across_21_arms": [
                min(
                    a["eval_unseen_fold_audit"]["any_overlap_fraction"]
                    for a in audit_manifest["per_arm"].values()
                ),
                max(
                    a["eval_unseen_fold_audit"]["any_overlap_fraction"]
                    for a in audit_manifest["per_arm"].values()
                ),
            ],
            "cath_t_overlap_range_across_21_arms": [
                min(
                    a["eval_unseen_fold_audit"]["n_cath_t_overlap"]
                    for a in audit_manifest["per_arm"].values()
                ),
                max(
                    a["eval_unseen_fold_audit"]["n_cath_t_overlap"]
                    for a in audit_manifest["per_arm"].values()
                ),
            ],
            "diamond_ge30_overlap_range_across_21_arms": [
                min(
                    a["eval_unseen_fold_audit"]["n_diamond_ge30_overlap"]
                    for a in audit_manifest["per_arm"].values()
                ),
                max(
                    a["eval_unseen_fold_audit"]["n_diamond_ge30_overlap"]
                    for a in audit_manifest["per_arm"].values()
                ),
            ],
            "foldseek_tm_ge0p5_overlap_range_across_21_arms": [
                min(
                    a["eval_unseen_fold_audit"]["n_foldseek_tm_ge0p5_overlap"]
                    for a in audit_manifest["per_arm"].values()
                ),
                max(
                    a["eval_unseen_fold_audit"]["n_foldseek_tm_ge0p5_overlap"]
                    for a in audit_manifest["per_arm"].values()
                ),
            ],
        },
        "d5m_side_by_side_by_objective": d5m_by_obj,
        "d5m_scaling_fits_comparison": scaling_fits_comparison,
        "cells": cells_out,
    }
    assert_no_forbidden_infra_strings(summary, label=COMPARISON_SUMMARY_SCHEMA)
    atomic_write_json_with_sha256(out_comparison_json, summary)

    # Also enrich `family_diversity_m4096_summary.json` if requested and present
    if m4096_summary_json is not None and m4096_summary_json.is_file():
        m4096_doc = json.loads(m4096_summary_json.read_text(encoding="utf-8"))
        d5m_cell_by_run = {c["run_id"]: c for c in cells_out if c["D_bucket"] == "5M"}
        m4096_doc["git_commit"] = commit
        m4096_doc["bundle_sha256"] = audit_manifest["source_bundle_sha256s"]["5M"]
        m4096_doc["holdout_split_true_nature"] = "unseen_pfam_with_partial_cath_t_overlap"
        m4096_doc["true_unseen_fold_summary"] = {
            "audit_manifest_sha256": summary["audit_manifest_sha256"],
            "d5m_side_by_side_by_objective": d5m_by_obj,
            "d5m_scaling_fits_comparison": scaling_fits_comparison,
        }
        for run_entry in m4096_doc.get("runs", []):
            rid = str(run_entry.get("run_id", ""))
            cell = d5m_cell_by_run.get(rid)
            if cell is not None:
                run_entry["holdout_split_true_nature"] = "unseen_pfam_with_partial_cath_t_overlap"
                run_entry["checkpoint_persisted"] = cell["checkpoint_persisted"]
                run_entry["holdout_overlap_audit"] = cell["holdout_overlap_audit"]
                run_entry["unseen_pfam"] = cell["unseen_pfam"]
                run_entry["true_unseen_fold"] = cell["true_unseen_fold"]
                run_entry["true_unseen_fold_vs_unseen_pfam_delta"] = cell[
                    "true_unseen_fold_vs_unseen_pfam_delta"
                ]
        assert_no_forbidden_infra_strings(m4096_doc, label="family_diversity_m4096_summary")
        atomic_write_json_with_sha256(m4096_summary_json, m4096_doc)

    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=("build_and_audit", "build_contacts_panel", "eval_checkpoints", "summarize", "all"),
        required=True,
    )
    p.add_argument("--data-root", type=Path, default=REPO_ROOT)
    p.add_argument("--d5m-bundle-dir", type=Path, default=REPO_ROOT / "output/p2_m4096_bundle")
    p.add_argument(
        "--d25m-bundle-dir",
        type=Path,
        default=REPO_ROOT / "output/canonical/s2_1_natural_seq/phase_diagram_63/d25m_bundle",
    )
    p.add_argument(
        "--d100m-bundle-dir",
        type=Path,
        default=REPO_ROOT / "output/canonical/s2_1_natural_seq/phase_diagram_63/d100m_bundle",
    )
    p.add_argument(
        "--holdout-dir",
        type=Path,
        default=REPO_ROOT / "output/canonical/s2_1_natural_seq/phase_diagram_63/true_unseen_fold_holdout",
    )
    p.add_argument("--d5m-runs-dir", type=Path, default=REPO_ROOT / "output/p2_m4096/runs")
    p.add_argument(
        "--phase63-runs-dir",
        type=Path,
        default=REPO_ROOT / "output/canonical/s2_1_natural_seq/phase_diagram_63/runs",
    )
    p.add_argument("--checkpoints-dir", type=Path, default=None)
    p.add_argument(
        "--eval-receipts",
        type=Path,
        nargs="+",
        default=None,
        help="One or more shard JSON receipts produced by --mode eval_checkpoints.",
    )
    p.add_argument(
        "--out-eval-json",
        type=Path,
        default=REPO_ROOT
        / "output/canonical/s2_1_natural_seq/phase_diagram_63/true_unseen_fold_holdout/d5m_21_eval_receipts.json",
    )
    p.add_argument(
        "--out-comparison-json",
        type=Path,
        default=REPO_ROOT
        / "output/canonical/s2_1_natural_seq/phase_diagram_63/s2_1_true_unseen_fold_comparison_summary.json",
    )
    p.add_argument(
        "--m4096-summary-json",
        type=Path,
        default=REPO_ROOT
        / "results/extensions/supply_demand_phase2_20261128/family_diversity_m4096_summary.json",
    )
    p.add_argument("--device", type=str, default="auto")
    p.add_argument(
        "--gpus",
        type=str,
        default="",
        help="Comma-separated GPU IDs for automatic multi-GPU checkpoint sharding.",
    )
    p.add_argument(
        "--no-multi-gpu",
        action="store_true",
        help="Disable automatic multi-GPU checkpoint sharding when >=2 GPUs are visible.",
    )
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-draws", type=int, default=NUM_EVAL_STRATA)
    p.add_argument("--loo-probes", type=int, default=DEFAULT_LOO_PROBES)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--git-commit", type=str, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode in ("build_and_audit", "all"):
        build_and_audit_true_unseen_fold(
            d5m_bundle_dir=args.d5m_bundle_dir,
            d25m_bundle_dir=args.d25m_bundle_dir,
            d100m_bundle_dir=args.d100m_bundle_dir,
            holdout_out_dir=args.holdout_dir,
            data_root=args.data_root,
            threads=args.threads,
            git_commit=args.git_commit,
        )
    if args.mode in ("build_and_audit", "build_contacts_panel", "all"):
        build_zero_overlap_contacts_panel(
            d5m_bundle_dir=args.d5m_bundle_dir,
            d25m_bundle_dir=args.d25m_bundle_dir,
            d100m_bundle_dir=args.d100m_bundle_dir,
            holdout_out_dir=args.holdout_dir,
            data_root=args.data_root,
            threads=args.threads,
        )
    if args.mode in ("eval_checkpoints", "all"):
        if args.checkpoints_dir is None:
            raise SystemExit("--checkpoints-dir is required for --mode eval_checkpoints")
        evaluate_d5m_saved_checkpoints(
            checkpoints_dir=args.checkpoints_dir,
            d5m_bundle_dir=args.d5m_bundle_dir,
            holdout_dir=args.holdout_dir,
            out_eval_json=args.out_eval_json,
            device=args.device,
            gpus=args.gpus,
            no_multi_gpu=args.no_multi_gpu,
            batch_size=args.batch_size,
            n_draws=args.n_draws,
            loo_probes=args.loo_probes,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            git_commit=args.git_commit,
        )
    if args.mode in ("summarize", "all"):
        eval_paths = args.eval_receipts or [args.out_eval_json]
        build_phase63_true_unseen_fold_comparison_summary(
            d5m_runs_dir=args.d5m_runs_dir,
            phase63_runs_dir=args.phase63_runs_dir,
            holdout_dir=args.holdout_dir,
            eval_receipts_paths=eval_paths,
            out_comparison_json=args.out_comparison_json,
            m4096_summary_json=args.m4096_summary_json,
            git_commit=args.git_commit,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
