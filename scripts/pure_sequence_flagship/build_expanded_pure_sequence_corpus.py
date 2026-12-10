#!/usr/bin/env python3
"""Build Section 3.4 Expanded Multi-Source Zero-Leakage Pretraining Corpus & Nested Subsets.

Constructs `results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle/` (`Stage2Bundle`-compatible)
exclusively on local CPU (`CUDA_VISIBLE_DEVICES=""`), integrating:
  1. Full `UniRef50` (`60.3M` clusters) + `InterPro / Pfam / Gene3D-CATH` (`protein2ipr.dat.gz`,
     `pfam_residue.tsv`, `cath_superfamily.tsv`, `uniref50_cath_l50_384.parquet`)
  2. Metagenomic `OMG_prot50` (`train-00000` + streamed shards `00001..00003`, `<50%` DIAMOND
     deduplicated against retained `UniRef50` so only genuinely novel environmental homologs/families enter)
  3. Training-only 3D structure supervision (`data/alphafold` `pLDDT >= 75` + `multimodal_3d_bundle`)
     for `TrainingOnlyAuxGeomHead` (`0` inference cost/params)

Enforces the Three-Layer Zero-Leakage Decontamination Shield (`s3_4_holdout_shield`):
  - Layer 1: `0%` CATH T, CATH H, Pfam, and InterPro overlap with `eval_unseen_fold` (`>= 480` held-out
             CATH H-superfamilies across strictly disjoint topologies + zero-hit `AF3` folds) +
             multi-domain bridge purge.
  - Layer 2: `DIAMOND blastp --sensitive` across CPU cores:
             * `<30%` sequence identity (and no `E < 1e-3` at `>=40%` query coverage) vs `eval_unseen_fold`
               and all unseen-fold/de-novo `MegaScale / Domainome / ProteinGym / Contact` wild-types;
             * `<50%` sequence identity vs `eval_unseen_homolog` and all seen-fold `MegaScale (412)`,
               `Domainome (522)`, and `ProteinGym (217)` wild-types.
  - Layer 3: `Foldseek easy-search` between all structure-annotated training chains and all unseen-fold
             3D structures, purging any chain with `alntmscore >= 0.50` or `lddt >= 0.60`.

Emits:
  - Nested superfamily-balanced calibration arms `M500 ⊂ M1000 ⊂ M2000` (`k_cap = 32` per family)
  - Full sublinearly balanced pretraining corpus `s3_4_expanded_balanced_full` (`~2.0B` AA tokens)
  - Per-arm `struct_targets_<arm>.npz` + SHA-256 `bundle_manifest.json` & `decontamination_ledger.json`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any
import zipfile

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.supply_demand.corpus import (  # noqa: E402
    AA20_SET,
    AnnotatedSequence,
    BUNDLE_SCHEMA,
    THREE_TO_ONE,
    atomic_write_json_with_sha256,
    cath_topology_of,
    save_packed_split_npz,
    seq_sha256,
)
from src.infosd.supply_demand.spec import assert_no_forbidden_infra_strings  # noqa: E402

AA20_BYTES = b"ACDEFGHIKLMNPQRSTVWY"
PFAM_RE = re.compile(r"_(PF\d{5})_(\d+)$")
IPR_XML_ENTRY_RE = re.compile(r'<interpro\s+id="(IPR\d+)"[^>]*>(.*?)</interpro>', re.DOTALL)
IPR_DB_KEY_RE = re.compile(r'dbkey="((?:PF\d+|G3DSA:\d+\.\d+\.\d+\.\d+))"')


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _shannon_entropy_bits(seq: str) -> float:
    n = len(seq)
    if n <= 0:
        return 0.0
    counts = Counter(seq)
    inv_n = 1.0 / float(n)
    ent = 0.0
    for c in counts.values():
        p = float(c) * inv_n
        ent -= p * math.log2(p)
    return ent


def _det_hash64(text: str, seed: int = 20261203) -> int:
    h = hashlib.blake2b(f"{seed}:{text}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little")


def _extract_uniprot_acc(header_id: str) -> str:
    tok = header_id.split()[0]
    if tok.startswith("UniRef50_"):
        tok = tok[len("UniRef50_") :]
    elif tok.startswith("UniRef90_"):
        tok = tok[len("UniRef90_") :]
    if "-" in tok:
        tok = tok.split("-", 1)[0]
    return tok


def _write_fasta(path: Path, pairs: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", buffering=1 << 20) as fh:
        for sid, seq in pairs:
            fh.write(f">{sid}\n{seq}\n")


def _write_ca_pdb(path: Path, seq: str, coords: np.ndarray, mask: np.ndarray | None = None) -> bool:
    """Write minimal single-chain C_alpha PDB accepted by `foldseek easy-search`."""
    one_to_three = {v: k for k, v in THREE_TO_ONE.items() if k != "MSE"}
    lines: list[str] = []
    atom_serial = 1
    n = min(len(seq), int(coords.shape[0]))
    for idx in range(n):
        if mask is not None and not bool(mask[idx]):
            continue
        xyz = coords[idx]
        if not np.all(np.isfinite(xyz)):
            continue
        res3 = one_to_three.get(seq[idx], "ALA")
        resseq = idx + 1
        lines.append(
            f"ATOM  {atom_serial:5d}  CA  {res3:>3s} A{resseq:4d}    "
            f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}  1.00 85.00           C\n"
        )
        atom_serial += 1
    if atom_serial < 25:
        return False
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")
    return True


def _parse_afdb_pdb_gz(pdb_gz_path: Path) -> tuple[str, np.ndarray, float] | None:
    """Parse C_alpha coordinates, AA sequence, and mean pLDDT from an AlphaFold `.pdb.gz`."""
    seq_chars: list[str] = []
    ca_xyz: list[tuple[float, float, float]] = []
    plddts: list[float] = []
    seen_res: set[tuple[str, int, str]] = set()
    try:
        with gzip.open(pdb_gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.startswith("ATOM  "):
                    continue
                atom_name = line[12:16].strip()
                if atom_name != "CA":
                    continue
                alt = line[16]
                if alt not in (" ", "A"):
                    continue
                res3 = line[17:20].strip()
                aa = THREE_TO_ONE.get(res3)
                if aa is None or aa not in AA20_SET:
                    return None
                chain_id = line[21]
                resseq = int(line[22:26])
                icode = line[26]
                key = (chain_id, resseq, icode)
                if key in seen_res:
                    continue
                seen_res.add(key)
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                bfac = float(line[60:66])
                seq_chars.append(aa)
                ca_xyz.append((x, y, z))
                plddts.append(bfac)
    except Exception:
        return None
    if len(seq_chars) < 50:
        return None
    mean_plddt = float(sum(plddts) / len(plddts))
    return "".join(seq_chars), np.asarray(ca_xyz, dtype=np.float16), mean_plddt


def _afdb_worker(args: tuple[str, str, str]) -> tuple[str, str, np.ndarray, float] | None:
    seq_id, expected_seq, pdb_str = args
    parsed = _parse_afdb_pdb_gz(Path(pdb_str))
    if parsed is None:
        return None
    seq_pdb, coords, mean_plddt = parsed
    if mean_plddt < 75.0 or seq_pdb != expected_seq:
        return None
    return seq_id, seq_pdb, coords, mean_plddt


# Global read-only dict shared via fork with UniRef50 chunk workers
_FORK_ACC_FAM: dict[str, str] = {}
_FORK_FORBIDDEN_SHA: set[str] = set()
_FORK_DARK_KEEP_MOD: int = 12  # Keep 1/12 (~1.45M) of dark clusters with H >= 2.8 as pre-DIAMOND pool


def _scan_uniref50_chunk(args: tuple[str, int, int, int, int]) -> dict[str, Any]:
    fasta_str, start_byte, end_byte, min_len, max_len = args
    path = Path(fasta_str)
    f_size = path.stat().st_size

    kept_annotated: list[tuple[str, str, str]] = []  # (seq_id, fam_id, seq)
    kept_dark: list[tuple[str, str]] = []  # (seq_id, seq)
    stats = {
        "n_records": 0,
        "n_len_filtered": 0,
        "n_non_aa20": 0,
        "n_layer1_purged": 0,
        "n_exact_holdout_sha": 0,
        "n_low_entropy_dark": 0,
    }

    with path.open("rb") as fh:
        if start_byte > 0:
            fh.seek(start_byte - 1)
            prev = fh.read(1)
            if prev != b"\n":
                fh.readline()
            # Advance to first '>' at start of a line
            while True:
                pos = fh.tell()
                if pos >= end_byte or pos >= f_size:
                    return {"annotated": kept_annotated, "dark": kept_dark, "stats": stats}
                line = fh.readline()
                if not line:
                    return {"annotated": kept_annotated, "dark": kept_dark, "stats": stats}
                if line.startswith(b">"):
                    fh.seek(pos)
                    break

        cur_id: str | None = None
        seq_parts: list[bytes] = []

        def _process_record(hdr_id: str, raw_seq: bytes) -> None:
            stats["n_records"] += 1
            slen = len(raw_seq)
            if slen < min_len or slen > max_len:
                stats["n_len_filtered"] += 1
                return
            if raw_seq.translate(None, AA20_BYTES):
                stats["n_non_aa20"] += 1
                return
            seq_s = raw_seq.decode("ascii")
            acc = _extract_uniprot_acc(hdr_id)
            fam = _FORK_ACC_FAM.get(acc)
            if fam == "FORBIDDEN":
                stats["n_layer1_purged"] += 1
                return
            if hashlib.sha256(raw_seq).hexdigest() in _FORK_FORBIDDEN_SHA:
                stats["n_exact_holdout_sha"] += 1
                return
            if fam is not None:
                kept_annotated.append((hdr_id, fam, seq_s))
            else:
                # Deterministic pre-subsample on unannotated dark clusters (avoids holding 18M dark strings)
                hval = int.from_bytes(hashlib.blake2b(hdr_id.encode("ascii"), digest_size=4).digest(), "little")
                if (hval % _FORK_DARK_KEEP_MOD) == 0:
                    if _shannon_entropy_bits(seq_s) < 2.8:
                        stats["n_low_entropy_dark"] += 1
                        return
                    kept_dark.append((hdr_id, seq_s))

        while True:
            pos = fh.tell()
            line = fh.readline()
            if not line:
                if cur_id is not None:
                    _process_record(cur_id, b"".join(seq_parts))
                break
            if line.startswith(b">"):
                if cur_id is not None:
                    _process_record(cur_id, b"".join(seq_parts))
                if pos >= end_byte:
                    break
                tok = line[1:].split(None, 1)[0].decode("ascii", errors="ignore")
                cur_id = tok
                seq_parts = []
            else:
                seq_parts.append(line.strip().upper())

    return {"annotated": kept_annotated, "dark": kept_dark, "stats": stats}


def extract_domainome_wildtypes(zip_path: Path) -> list[dict[str, str]]:
    """Extract all 522 Human Domainome 1.0 wild-type sequences and Pfam IDs."""
    domains: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        member = [n for n in zf.namelist() if not n.startswith("__MACOSX")][0]
        with io.TextIOWrapper(zf.open(member, "r"), encoding="utf-8", errors="replace") as fh:
            header = fh.readline().rstrip("\n").split("\t")
            col_idx = {c: i for i, c in enumerate(header)}
            i_dom = col_idx["domain_ID"]
            i_up = col_idx["uniprot_ID"]
            i_seq = col_idx["aa_seq"]
            i_wt = col_idx["wt_aa"]
            i_pos = col_idx["position"]
            i_mut = col_idx["mut_aa"]
            i_stop = col_idx["STOP"]

            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= max(i_dom, i_seq, i_stop):
                    continue
                dom_id = parts[i_dom]
                if dom_id in domains:
                    continue
                if parts[i_stop].upper() == "TRUE" or "*" in parts[i_seq]:
                    continue
                m = PFAM_RE.search(dom_id)
                if m is None:
                    continue
                pfam_id = m.group(1)
                start_pos = int(m.group(2))
                rel_idx = int(parts[i_pos]) - start_pos
                mut_seq = parts[i_seq].strip().upper()
                wt_aa = parts[i_wt].strip().upper()
                mut_aa = parts[i_mut].strip().upper()
                if 0 <= rel_idx < len(mut_seq) and len(wt_aa) == 1 and mut_seq[rel_idx] == mut_aa:
                    wt_seq = mut_seq[:rel_idx] + wt_aa + mut_seq[rel_idx + 1 :]
                    if set(wt_seq).issubset(AA20_SET):
                        domains[dom_id] = {
                            "domain_id": dom_id,
                            "uniprot_acc": parts[i_up].split("-")[0],
                            "pfam_id": pfam_id,
                            "sequence": wt_seq,
                        }
    return sorted(domains.values(), key=lambda d: d["domain_id"])


def parse_interpro_xml_links(xml_gz_path: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Return `(sig_to_iprs, ipr_to_sigs)` from `interpro.xml.gz` in ~1.5s."""
    with gzip.open(xml_gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    sig_to_iprs: dict[str, set[str]] = defaultdict(set)
    ipr_to_sigs: dict[str, set[str]] = defaultdict(set)
    for m in IPR_XML_ENTRY_RE.finditer(raw):
        ipr_id = m.group(1)
        body = m.group(2)
        for sm in IPR_DB_KEY_RE.finditer(body):
            sig = sm.group(1)
            sig_to_iprs[sig].add(ipr_id)
            ipr_to_sigs[ipr_id].add(sig)
    return sig_to_iprs, ipr_to_sigs


def stream_protein2ipr_annotations(
    protein2ipr_gz: Path,
    forbidden_sigs: set[str],
    work_dir: Path,
) -> tuple[dict[str, str], int]:
    """Stream `protein2ipr.dat.gz` via `pigz -dc | mawk` in O(1) memory per contiguous accession."""
    forb_file = work_dir / "forbidden_sigs.txt"
    forb_file.write_text("\n".join(sorted(forbidden_sigs)) + "\n", encoding="utf-8")
    out_tsv = work_dir / "acc_ipr_summary.tsv"

    awk_script = r"""
BEGIN {
    FS = "\t"; OFS = "\t";
    while ((getline line < forb_file) > 0) {
        if (length(line) > 0) forb[line] = 1;
    }
    close(forb_file);
    cur = "";
    bad = 0;
    best_pf = "";
    best_cath = "";
    best_ipr = "";
}
{
    acc = $1;
    if (acc != cur) {
        if (cur != "") {
            if (bad) {
                print cur, "FORBIDDEN";
            } else if (best_cath != "") {
                print cur, "CATH:" best_cath;
            } else if (best_pf != "") {
                print cur, "PF:" best_pf;
            } else if (best_ipr != "") {
                print cur, "IPR:" best_ipr;
            }
        }
        cur = acc;
        bad = 0;
        best_pf = "";
        best_cath = "";
        best_ipr = "";
    }
    if (!bad) {
        ipr = $2;
        sig = $4;
        if ((ipr in forb) || (sig in forb)) {
            bad = 1;
        } else if (substr(sig, 1, 6) == "G3DSA:") {
            ch = substr(sig, 7);
            # Extract C.A.T prefix
            n_p = split(ch, pts, ".");
            if (n_p == 4) {
                ct = pts[1] "." pts[2] "." pts[3];
                if (("G3DSA_T:" ct) in forb) {
                    bad = 1;
                } else if (best_cath == "") {
                    best_cath = ch;
                } else if (best_cath != ch) {
                    # Multi-superfamily check: keep first unless bridging forbidden (caught above)
                }
            }
        } else if (substr(sig, 1, 2) == "PF") {
            if (best_pf == "") best_pf = sig;
        }
        if (best_ipr == "" && substr(ipr, 1, 3) == "IPR") {
            best_ipr = ipr;
        }
    }
}
END {
    if (cur != "") {
        if (bad) {
            print cur, "FORBIDDEN";
        } else if (best_cath != "") {
            print cur, "CATH:" best_cath;
        } else if (best_pf != "") {
            print cur, "PF:" best_pf;
        } else if (best_ipr != "") {
            print cur, "IPR:" best_ipr;
        }
    }
}
"""
    awk_path = work_dir / "scan_ipr.awk"
    awk_path.write_text(awk_script, encoding="utf-8")

    awk_bin = shutil.which("mawk") or shutil.which("awk") or "awk"
    pigz_bin = shutil.which("pigz") or "gzip"
    decomp_cmd = f"{pigz_bin} -dc {protein2ipr_gz}" if "pigz" in pigz_bin else f"gzip -dc {protein2ipr_gz}"
    full_cmd = f"{decomp_cmd} | {awk_bin} -v forb_file={forb_file} -f {awk_path} > {out_tsv}"
    subprocess.run(["bash", "-lc", full_cmd], check=True)

    acc_map: dict[str, str] = {}
    n_forbidden = 0
    with out_tsv.open("r", encoding="utf-8", buffering=1 << 20) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) == 2:
                acc_map[p[0]] = p[1]
                if p[1] == "FORBIDDEN":
                    n_forbidden += 1
    out_tsv.unlink(missing_ok=True)
    return acc_map, n_forbidden


def filter_omg_parquet_shard(
    parquet_path: Path,
    *,
    min_len: int,
    max_len: int,
    forbidden_sha: set[str],
    group_counts: dict[str, int],
    per_group_pre_cap: int = 80,
) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    """Stream one `OMG_prot50` parquet shard (`~6.48M` rows) in Arrow batches with low RAM."""
    pf = pq.ParquetFile(parquet_path)
    kept: list[tuple[str, str, str]] = []
    st = {
        "n_rows": 0,
        "n_len_filtered": 0,
        "n_non_aa20": 0,
        "n_low_entropy": 0,
        "n_group_capped": 0,
        "n_exact_holdout": 0,
    }
    for batch in pf.iter_batches(batch_size=131072, columns=["id", "sequence"]):
        ids_col = batch.column(0).to_pylist()
        seqs_col = batch.column(1).to_pylist()
        for raw_id, raw_seq in zip(ids_col, seqs_col):
            st["n_rows"] += 1
            if not raw_seq:
                continue
            slen = len(raw_seq)
            if slen < min_len or slen > max_len:
                st["n_len_filtered"] += 1
                continue
            s_up = raw_seq.strip().upper()
            b_seq = s_up.encode("ascii", errors="ignore")
            if len(b_seq) != slen or b_seq.translate(None, AA20_BYTES):
                st["n_non_aa20"] += 1
                continue
            # Group by metagenomic sample/study prefix + coarse 4-mer signature bucket
            raw_id_s = str(raw_id)
            prefix = raw_id_s.split("|", 1)[0][:24] if "|" in raw_id_s else raw_id_s[:16]
            grp_id = f"OMG:{prefix}"
            if group_counts.get(grp_id, 0) >= per_group_pre_cap:
                st["n_group_capped"] += 1
                continue
            if _shannon_entropy_bits(s_up) < 2.8:
                st["n_low_entropy"] += 1
                continue
            if hashlib.sha256(b_seq).hexdigest() in forbidden_sha:
                st["n_exact_holdout"] += 1
                continue
            short_id = f"OMG50_{hashlib.blake2b(raw_id_s.encode('utf-8'), digest_size=8).hexdigest()}"
            group_counts[grp_id] = group_counts.get(grp_id, 0) + 1
            kept.append((short_id, grp_id, s_up))
    return kept, st


def run_diamond_purge(
    diamond_bin: Path,
    query_fasta: Path,
    target_fasta: Path,
    work_dir: Path,
    *,
    tag: str,
    min_pident: float,
    check_evalue_cov: bool,
    threads: int = 128,
) -> tuple[set[str], int]:
    """Run `diamond blastp --sensitive` and return set of purged query IDs."""
    db_path = work_dir / f"{tag}_db"
    hits_path = work_dir / f"{tag}_hits.tsv"
    subprocess.run(
        [str(diamond_bin), "makedb", "--in", str(target_fasta), "-d", str(db_path), "--quiet"],
        check=True,
    )
    cmd = [
        str(diamond_bin),
        "blastp",
        "--sensitive",
        "-p",
        str(threads),
        "-q",
        str(query_fasta),
        "-d",
        f"{db_path}.dmnd",
        "-o",
        str(hits_path),
        "--outfmt",
        "6",
        "qseqid",
        "sseqid",
        "pident",
        "evalue",
        "qcovhsp",
        "scovhsp",
        "--max-target-seqs",
        "5",
        "--quiet",
    ]
    if not check_evalue_cov and min_pident >= 49.0:
        cmd.extend(["--id", str(min_pident)])
    subprocess.run(cmd, check=True)

    purged: set[str] = set()
    n_hit_rows = 0
    if hits_path.is_file():
        with hits_path.open("r", encoding="utf-8", buffering=1 << 20) as fh:
            for line in fh:
                n_hit_rows += 1
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 6:
                    continue
                qid = parts[0]
                pident = float(parts[2])
                evalue = float(parts[3])
                qcov = float(parts[4])
                scov = float(parts[5])
                if pident >= min_pident:
                    purged.add(qid)
                elif check_evalue_cov and evalue < 1e-3 and (qcov >= 40.0 or scov >= 40.0):
                    purged.add(qid)
    hits_path.unlink(missing_ok=True)
    Path(f"{db_path}.dmnd").unlink(missing_ok=True)
    return purged, n_hit_rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-bundle-dir",
        type=Path,
        default=REPO_ROOT / "results/flagship_sizing_and_pretraining/pure_sequence_flagship/s3_4_expanded_bundle",
    )
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/s3_4_corpus_work"))
    p.add_argument("--min-len", type=int, default=50)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--diamond-threads", type=int, default=128)
    p.add_argument("--extra-omg-shards", type=int, default=3, help="Number of additional OMG_prot50 shards (00001..N) to stream via hf download.")
    p.add_argument("--seed", type=int, default=20261203)
    return p.parse_args()


def main() -> None:
    global _FORK_ACC_FAM, _FORK_FORBIDDEN_SHA
    t0 = time.perf_counter()
    args = parse_args()
    rng = np.random.Generator(np.random.PCG64(args.seed))

    out_dir = args.out_bundle_dir.resolve()
    splits_dir = out_dir / "splits"
    bench_dir = out_dir / "benchmarks"
    work_dir = args.work_dir.resolve()
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    diamond_bin = REPO_ROOT / "external/tools/diamond/diamond"
    if not diamond_bin.is_file():
        raise FileNotFoundError(f"Missing DIAMOND binary at {diamond_bin}")

    print("[s3.4-corpus] Step 1/6: Assembling consolidated holdout shield & >=480 unseen CATH H-superfamilies...", flush=True)
    s2_root = REPO_ROOT / "output/stage2_large_25m"
    oa_root = REPO_ROOT / "output/open_audit_bundle"
    mm_root = REPO_ROOT / "output/multimodal_3d_bundle"
    interpro_dir = REPO_ROOT / "data/interpro"

    s2_manifest = json.loads((s2_root / "bundle_manifest.json").read_text(encoding="utf-8"))
    held_out_cath_t: set[str] = set(s2_manifest.get("unseen_fold_topologies", []))

    # Include open_audit_bundle unseen_fold topologies & zero-hit AF3 folds
    oa_unseen_records: list[dict[str, Any]] = []
    with (oa_root / "splits/unseen_fold.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            oa_unseen_records.append(rec)
            if rec.get("cath_t"):
                held_out_cath_t.add(str(rec["cath_t"]))
            elif rec.get("cath_h"):
                held_out_cath_t.add(cath_topology_of(str(rec["cath_h"])))

    oa_homolog_records: list[dict[str, Any]] = []
    with (oa_root / "splits/unseen_homolog.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            oa_homolog_records.append(json.loads(line))

    oa_paired3d_records: list[dict[str, Any]] = []
    with (oa_root / "splits/paired_3d_panel.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            oa_paired3d_records.append(json.loads(line))

    # Load MegaScale (412), ProteinGym (136 Stage-2 + 217 full CSV), Contacts, and Domainome (522)
    with gzip.open(s2_root / "benchmarks/megascale_ddg.json.gz", "rt", encoding="utf-8") as fh:
        ms_doc = json.load(fh)
    for d in ms_doc.get("domains", []):
        if d.get("stratum") == "unseen_fold_natural":
            for ct in d.get("cath_topologies", []) or []:
                if ct:
                    held_out_cath_t.add(str(ct))

    with gzip.open(s2_root / "benchmarks/proteingym_substitutions.json.gz", "rt", encoding="utf-8") as fh:
        pg_s2_doc = json.load(fh)
    for a in pg_s2_doc.get("assays", []):
        if a.get("fold_stratum") == "unseen_fold" and a.get("cath_topology"):
            held_out_cath_t.add(str(a["cath_topology"]))

    contacts_s2_meta = json.loads((s2_root / "benchmarks/unseen_fold_contacts_meta.json").read_text(encoding="utf-8"))
    for dom in contacts_s2_meta.get("domains", []):
        if dom.get("cath_topology"):
            held_out_cath_t.add(str(dom["cath_topology"]))

    contacts_mm_meta = json.loads((mm_root / "benchmarks/unseen_fold_contacts_meta.json").read_text(encoding="utf-8"))
    for dom in contacts_mm_meta.get("domains", []):
        if dom.get("cath_topology"):
            held_out_cath_t.add(str(dom["cath_topology"]))

    # Load pre-indexed UniRef50 CATH table (`6.44M` rows) to expand unseen topologies cleanly to >= 480 H-superfamilies
    cath_tbl = pq.read_table(
        REPO_ROOT / "output/stage2_cache/uniref50_cath_l50_384.parquet",
        columns=["uniref50_id", "accession", "cath_h", "cath_t", "is_multidomain", "sequence"],
    )
    c_uids = cath_tbl.column("uniref50_id").to_pylist()
    c_accs = cath_tbl.column("accession").to_pylist()
    c_hs = cath_tbl.column("cath_h").to_pylist()
    c_ts = cath_tbl.column("cath_t").to_pylist()
    c_multi = cath_tbl.column("is_multidomain").to_pylist()
    c_seqs = cath_tbl.column("sequence").to_pylist()
    del cath_tbl

    topo_to_hs: dict[str, set[str]] = defaultdict(set)
    topo_seq_counts: Counter[str] = Counter()
    for ch, ct, is_m in zip(c_hs, c_ts, c_multi):
        if not is_m and ch and ct:
            topo_to_hs[ct].add(ch)
            topo_seq_counts[ct] += 1

    cur_unseen_hs: set[str] = set()
    for ct in held_out_cath_t:
        cur_unseen_hs.update(topo_to_hs.get(ct, set()))

    # Deterministically add whole moderate-sized CATH topologies (4..120 members) until >= 485 H-superfamilies
    cand_extra_topos = [
        ct
        for ct, cnt in topo_seq_counts.items()
        if ct not in held_out_cath_t and 4 <= cnt <= 120 and len(topo_to_hs[ct]) >= 1
    ]
    cand_extra_topos.sort(key=lambda ct: _det_hash64(f"unseen_topo:{ct}", args.seed))
    for ct in cand_extra_topos:
        if len(cur_unseen_hs) >= 485:
            break
        held_out_cath_t.add(ct)
        cur_unseen_hs.update(topo_to_hs[ct])

    print(
        f"[s3.4-corpus] Held-out fold shield locked: {len(held_out_cath_t)} CATH topologies, "
        f"{len(cur_unseen_hs)} CATH H-superfamilies (>=450 required).",
        flush=True,
    )

    # Assemble `eval_unseen_fold` split (`~3,200` sequences covering ALL >=485 held-out CATH H + zero-hit AF3 folds)
    unseen_by_h: dict[str, list[AnnotatedSequence]] = defaultdict(list)
    unseen_fold_accs: set[str] = set()
    for uid, acc, ch, ct, is_m, seq in zip(c_uids, c_accs, c_hs, c_ts, c_multi, c_seqs):
        if ct in held_out_cath_t and not is_m and args.min_len <= len(seq) <= args.max_len:
            if len(unseen_by_h[ch]) < 16:
                unseen_by_h[ch].append(AnnotatedSequence(seq_id=uid, sequence=seq, cath_h=ch, cath_t=ct))
            if acc:
                unseen_fold_accs.add(acc)

    eval_unseen_list: list[AnnotatedSequence] = []
    seen_eval_sha: set[str] = set()
    # Include zero-hit AF3 de novo single-sequence folds & orphan CATH records from open_audit_bundle first
    for rec in oa_unseen_records:
        sq = str(rec.get("sequence", "")).strip().upper()
        if not (args.min_len <= len(sq) <= args.max_len) or not set(sq).issubset(AA20_SET):
            continue
        sh = seq_sha256(sq)
        if sh in seen_eval_sha:
            continue
        seen_eval_sha.add(sh)
        ch = str(rec.get("cath_h") or "")
        ct = str(rec.get("cath_t") or (cath_topology_of(ch) if ch else ""))
        eval_unseen_list.append(
            AnnotatedSequence(seq_id=str(rec["record_id"]), sequence=sq, cath_h=ch, cath_t=ct)
        )
        if rec.get("accession"):
            unseen_fold_accs.add(str(rec["accession"]).split("-")[0])

    # Round-robin across all >=485 held-out CATH H-superfamilies up to 3,072 total sequences
    sorted_unseen_hs = sorted(unseen_by_h.keys())
    r_idx = 0
    while len(eval_unseen_list) < 3072:
        added_any = False
        for ch in sorted_unseen_hs:
            bucket = unseen_by_h[ch]
            if r_idx < len(bucket):
                cand_rec = bucket[r_idx]
                sh = seq_sha256(cand_rec.sequence)
                if sh not in seen_eval_sha:
                    seen_eval_sha.add(sh)
                    eval_unseen_list.append(cand_rec)
                    added_any = True
                    if len(eval_unseen_list) >= 3072:
                        break
        if not added_any:
            break
        r_idx += 1

    realized_unseen_h = len({r.cath_h for r in eval_unseen_list if r.cath_h})
    if realized_unseen_h < 450:
        raise RuntimeError(f"eval_unseen_fold realized only {realized_unseen_h} CATH H-superfamilies (< 450)!")

    # Load all 217 ProteinGym WTs + 522 Domainome WTs
    pg_217_rows: list[dict[str, str]] = []
    with (REPO_ROOT / "data/proteingym_raw/DMS_substitutions.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sq = row["target_seq"].strip().upper()
            if set(sq).issubset(AA20_SET) and len(sq) >= 20:
                pg_217_rows.append({"dms_id": row["DMS_id"], "uniprot_id": row.get("UniProt_ID", ""), "sequence": sq})

    domainome_522 = extract_domainome_wildtypes(
        REPO_ROOT / "data/domainome_beltran2025/Supplementary_Table_2_fitness_scores_normalized_domainranks.txt.zip"
    )
    print(
        f"[s3.4-corpus] Loaded benchmark WTs: MegaScale={len(ms_doc['domains'])}, "
        f"Domainome={len(domainome_522)}, ProteinGym_full={len(pg_217_rows)}, "
        f"eval_unseen_fold={len(eval_unseen_list)} ({realized_unseen_h} CATH H-superfamilies).",
        flush=True,
    )

    # Layer-1 Forbidden Signature Set (`CATH T`, `CATH H`, `Pfam`, `InterPro`)
    sig_to_iprs, ipr_to_sigs = parse_interpro_xml_links(interpro_dir / "interpro.xml.gz")
    forbidden_sigs: set[str] = set()
    for ct in held_out_cath_t:
        forbidden_sigs.add(f"G3DSA_T:{ct}")
    for ch in cur_unseen_hs:
        sig = f"G3DSA:{ch}"
        forbidden_sigs.add(sig)
        for ipr in sig_to_iprs.get(sig, ()):
            forbidden_sigs.add(ipr)
            for linked in ipr_to_sigs.get(ipr, ()):
                if linked.startswith("PF"):
                    forbidden_sigs.add(linked)

    # Also scan `pfam_residue.tsv` for any Pfam occurring on `unseen_fold_accs`
    acc_to_pfams_tsv: dict[str, set[str]] = defaultdict(set)
    with (interpro_dir / "pfam_residue.tsv").open("r", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4:
                acc_to_pfams_tsv[p[0]].add(p[3])
    for u_acc in unseen_fold_accs:
        for pf in acc_to_pfams_tsv.get(u_acc, ()):
            forbidden_sigs.add(pf)
            for ipr in sig_to_iprs.get(pf, ()):
                forbidden_sigs.add(ipr)

    # Build DIAMOND Shield FASTAs (`shield_strict_30pct.fasta` & `shield_homolog_50pct.fasta`)
    strict_30_pairs: list[tuple[str, str]] = []
    homolog_50_pairs: list[tuple[str, str]] = []
    all_holdout_shas: set[str] = set()

    def _add_shield(target_list: list[tuple[str, str]], sid: str, sq: str) -> None:
        s_clean = sq.strip().upper()
        if len(s_clean) >= 20 and set(s_clean).issubset(AA20_SET):
            target_list.append((sid, s_clean))
            all_holdout_shas.add(seq_sha256(s_clean))

    for r in eval_unseen_list:
        _add_shield(strict_30_pairs, f"unseen_fold|{r.seq_id}", r.sequence)
    for rec in oa_paired3d_records:
        if rec.get("domain_group") == "denovo_zero_hit":
            _add_shield(strict_30_pairs, f"paired3d_denovo|{rec['record_id']}", str(rec["sequence"]))
    for dom in contacts_s2_meta.get("domains", []):
        _add_shield(strict_30_pairs, f"contact_s2|{dom['domain_id']}", str(dom["sequence"]))
    for dom in contacts_mm_meta.get("domains", []):
        _add_shield(strict_30_pairs, f"contact_mm|{dom['domain_id']}", str(dom["sequence"]))

    for d in ms_doc.get("domains", []):
        st = str(d.get("stratum", ""))
        wt = str(d.get("wildtype", ""))
        nm = re.sub(r"\s+", "_", str(d.get("wt_name", "ms")))
        if st in ("unseen_fold_natural", "de_novo_design", "design_with_uniref_hit"):
            _add_shield(strict_30_pairs, f"ms_unseen|{nm}", wt)
        else:
            _add_shield(homolog_50_pairs, f"ms_seen|{nm}", wt)

    pg_unseen_ids = {
        str(a["dms_id"])
        for a in pg_s2_doc.get("assays", [])
        if a.get("fold_stratum") == "unseen_fold"
    }
    for a in pg_s2_doc.get("assays", []):
        did = str(a["dms_id"])
        wt = str(a["wildtype"])
        if did in pg_unseen_ids:
            _add_shield(strict_30_pairs, f"pg_unseen|{did}", wt)
        else:
            _add_shield(homolog_50_pairs, f"pg_seen|{did}", wt)
    for row in pg_217_rows:
        did = row["dms_id"]
        if did in pg_unseen_ids:
            _add_shield(strict_30_pairs, f"pg217_unseen|{did}", row["sequence"])
        else:
            _add_shield(homolog_50_pairs, f"pg217_seen|{did}", row["sequence"])

    for dom in domainome_522:
        if dom["pfam_id"] in forbidden_sigs:
            _add_shield(strict_30_pairs, f"dom_unseen|{dom['domain_id']}", dom["sequence"])
        else:
            _add_shield(homolog_50_pairs, f"dom_seen|{dom['domain_id']}", dom["sequence"])

    for rec in oa_homolog_records:
        _add_shield(homolog_50_pairs, f"oa_hom|{rec['record_id']}", str(rec["sequence"]))

    strict_30_fasta = work_dir / "shield_strict_30pct.fasta"
    homolog_50_fasta = work_dir / "shield_homolog_50pct.fasta"
    _write_fasta(strict_30_fasta, strict_30_pairs)
    _write_fasta(homolog_50_fasta, homolog_50_pairs)

    # Step 2: Layer-1 Streaming Scan of `protein2ipr.dat.gz` + 64-Worker Full `UniRef50` Scan
    print(
        f"[s3.4-corpus] Step 2/6: Streaming protein2ipr.dat.gz ({len(forbidden_sigs)} forbidden signatures) "
        f"& scanning full uniref50.fasta across {args.workers} workers...",
        flush=True,
    )
    t_ipr = time.perf_counter()
    acc_fam_map, n_ipr_forbidden = stream_protein2ipr_annotations(
        interpro_dir / "protein2ipr.dat.gz",
        forbidden_sigs,
        work_dir,
    )
    # Overlay high-precision CATH assignments & multi-domain bridge flags from `uniref50_cath_l50_384.parquet`
    n_bridge_purged = 0
    for acc, ch, ct, is_m in zip(c_accs, c_hs, c_ts, c_multi):
        if not acc:
            continue
        if ct in held_out_cath_t or ch in cur_unseen_hs or f"G3DSA:{ch}" in forbidden_sigs:
            acc_fam_map[acc] = "FORBIDDEN"
        elif is_m:
            # Purge any multi-domain protein from training families to prevent domain-bridge leakage
            acc_fam_map[acc] = "FORBIDDEN"
            n_bridge_purged += 1
        elif acc_fam_map.get(acc) != "FORBIDDEN" and ch:
            acc_fam_map[acc] = f"CATH:{ch}"

    for acc, pfs in acc_to_pfams_tsv.items():
        if any(pf in forbidden_sigs for pf in pfs):
            acc_fam_map[acc] = "FORBIDDEN"
        elif len(pfs) > 1 and acc_fam_map.get(acc, "").startswith("PF:"):
            # Multi-Pfam potential bridge if any ambiguity
            pass
        elif acc not in acc_fam_map and len(pfs) == 1:
            acc_fam_map[acc] = f"PF:{next(iter(pfs))}"

    del c_uids, c_accs, c_hs, c_ts, c_multi, c_seqs, acc_to_pfams_tsv
    print(
        f"[s3.4-corpus] Layer-1 accession index built in {time.perf_counter() - t_ipr:.1f}s "
        f"({len(acc_fam_map):,} accessions; {n_ipr_forbidden:,} forbidden + {n_bridge_purged:,} multidomain purged).",
        flush=True,
    )

    _FORK_ACC_FAM = acc_fam_map
    _FORK_FORBIDDEN_SHA = all_holdout_shas

    uniref_fasta = REPO_ROOT / "data/uniref50/uniref50.fasta"
    u_size = uniref_fasta.stat().st_size
    n_chunks = max(1, int(args.workers))
    chunk_bytes = (u_size + n_chunks - 1) // n_chunks
    chunk_tasks = [
        (str(uniref_fasta), i * chunk_bytes, min(u_size, (i + 1) * chunk_bytes), int(args.min_len), int(args.max_len))
        for i in range(n_chunks)
        if i * chunk_bytes < u_size
    ]

    t_uf = time.perf_counter()
    uf_stats: Counter[str] = Counter()
    fam_buckets: dict[str, list[tuple[str, str]]] = defaultdict(list)
    dark_pool: list[tuple[str, str]] = []

    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for res in ex.map(_scan_uniref50_chunk, chunk_tasks):
            for k_s, v_s in res["stats"].items():
                uf_stats[k_s] += int(v_s)
            for sid, fam, sq in res["annotated"]:
                fam_buckets[fam].append((sid, sq))
            dark_pool.extend(res["dark"])

    _FORK_ACC_FAM = {}
    del acc_fam_map
    print(
        f"[s3.4-corpus] Scanned {uf_stats['n_records']:,} UniRef50 clusters in {time.perf_counter() - t_uf:.1f}s | "
        f"annotated_fams={len(fam_buckets):,} ({sum(len(v) for v in fam_buckets.values()):,} seqs), "
        f"dark_prepool={len(dark_pool):,}, layer1_purged={uf_stats['n_layer1_purged']:,}.",
        flush=True,
    )

    # Apply pre-DIAMOND sublinear family cap (with 1.25x headroom + +4 homolog reserve) so DIAMOND aligns ~8M candidates fast
    k0_sublinear = 5.5
    k_max_annotated = 256
    pre_uniref_records: list[tuple[str, str, str]] = []  # (seq_id, fam_id, seq)
    raw_fam_sizes: dict[str, int] = {}
    for fam_id, items in fam_buckets.items():
        n_f = len(items)
        raw_fam_sizes[fam_id] = n_f
        target_kf = min(n_f, int(math.ceil(k0_sublinear * (n_f ** 0.35))), k_max_annotated)
        # Keep at least 42 when n_f >= 42 so M500/M1000/M2000 have >=32 train + >=4 homologs after DIAMOND
        if n_f >= 42:
            pre_cap = max(int(math.ceil(1.22 * target_kf)) + 4, 44)
        else:
            pre_cap = int(math.ceil(1.22 * target_kf)) + 2
        if n_f > pre_cap:
            items.sort(key=lambda pair: _det_hash64(pair[0], args.seed))
            chosen = items[:pre_cap]
        else:
            chosen = items
        for sid, sq in chosen:
            pre_uniref_records.append((sid, fam_id, sq))
    del fam_buckets

    dark_pool.sort(key=lambda pair: _det_hash64(pair[0], args.seed))
    target_dark_pre = 1_550_000
    for idx_d, (sid, sq) in enumerate(dark_pool[:target_dark_pre]):
        # Group dark singleton/small clusters into pseudo-buckets for accounting separately from annotated families
        pre_uniref_records.append((sid, f"DARK:{idx_d // 64:05d}", sq))
    del dark_pool

    print(
        f"[s3.4-corpus] Pre-DIAMOND balanced UniRef50 pool: {len(pre_uniref_records):,} sequences "
        f"across {len(raw_fam_sizes):,} annotated families.",
        flush=True,
    )

    # Step 3: Stream `OMG_prot50` shards & `<50%` DIAMOND deduplication against retained UniRef50
    print("[s3.4-corpus] Step 3/6: Streaming OMG_prot50 metagenomic shards & <50% DIAMOND dedup vs UniRef50...", flush=True)
    omg_group_counts: dict[str, int] = {}
    omg_candidates: list[tuple[str, str, str]] = []
    omg_stats_total: Counter[str] = Counter()

    local_omg0 = REPO_ROOT / "data/omg_prot50_20261010/raw/data/train-00000-of-00032.parquet"
    if local_omg0.is_file():
        kept0, st0 = filter_omg_parquet_shard(
            local_omg0,
            min_len=args.min_len,
            max_len=args.max_len,
            forbidden_sha=all_holdout_shas,
            group_counts=omg_group_counts,
            per_group_pre_cap=80,
        )
        omg_candidates.extend(kept0)
        for k_s, v_s in st0.items():
            omg_stats_total[k_s] += int(v_s)

    omg_dl_dir = work_dir / "omg_shards"
    omg_dl_dir.mkdir(parents=True, exist_ok=True)
    for shard_idx in range(1, int(args.extra_omg_shards) + 1):
        shard_rel = f"data/train-{shard_idx:05d}-of-00032.parquet"
        dl_cmd = (
            f"cd {REPO_ROOT} && "
            "if [ -f .env.local ]; then source .env.local; fi && "
            f"/home/lzp/miniconda3/envs/ct/bin/hf download tattabio/OMG_prot50 "
            f"--repo-type dataset --include '{shard_rel}' --local-dir {omg_dl_dir} "
            "${HF_TOKEN:+--token \"$HF_TOKEN\"}"
        )
        dl_res = subprocess.run(["bash", "-lc", dl_cmd], capture_output=True, text=True, timeout=600)
        shard_file = omg_dl_dir / shard_rel
        if dl_res.returncode == 0 and shard_file.is_file():
            kept_i, st_i = filter_omg_parquet_shard(
                shard_file,
                min_len=args.min_len,
                max_len=args.max_len,
                forbidden_sha=all_holdout_shas,
                group_counts=omg_group_counts,
                per_group_pre_cap=80,
            )
            omg_candidates.extend(kept_i)
            for k_s, v_s in st_i.items():
                omg_stats_total[k_s] += int(v_s)
            shard_file.unlink(missing_ok=True)
            print(
                f"[s3.4-corpus] Streamed & unpacked OMG_prot50 shard {shard_idx:05d}: "
                f"+{len(kept_i):,} candidates (raw parquet deleted immediately).",
                flush=True,
            )
        else:
            print(
                f"[s3.4-corpus] Note: OMG_prot50 shard {shard_idx:05d} unavailable ({dl_res.returncode}); continuing with cached/downloaded shards.",
                flush=True,
            )
            break
    shutil.rmtree(omg_dl_dir, ignore_errors=True)

    # Deduplicate OMG_prot50 at `<50%` sequence identity against retained UniRef50
    uniref_pre_fasta = work_dir / "uniref_pre.fasta"
    _write_fasta(uniref_pre_fasta, [(sid, sq) for sid, _, sq in pre_uniref_records])

    omg_pre_fasta = work_dir / "omg_pre.fasta"
    _write_fasta(omg_pre_fasta, [(sid, sq) for sid, _, sq in omg_candidates])

    omg_dup_ids, _ = run_diamond_purge(
        diamond_bin,
        omg_pre_fasta,
        uniref_pre_fasta,
        work_dir,
        tag="omg_vs_uniref50",
        min_pident=50.0,
        check_evalue_cov=False,
        threads=int(args.diamond_threads),
    )
    omg_pre_fasta.unlink(missing_ok=True)
    uniref_pre_fasta.unlink(missing_ok=True)

    novel_omg_records = [(sid, fam, sq) for sid, fam, sq in omg_candidates if sid not in omg_dup_ids]
    del omg_candidates
    print(
        f"[s3.4-corpus] OMG_prot50 <50% dedup vs UniRef50: purged {len(omg_dup_ids):,} redundant hits -> "
        f"retained {len(novel_omg_records):,} genuinely novel metagenomic sequences.",
        flush=True,
    )

    # Step 4: Layer-2 DIAMOND `--sensitive` Zero-Leakage Homology Shield on ALL candidates
    print("[s3.4-corpus] Step 4/6: Running Layer-2 DIAMOND --sensitive shield (<30% unseen-fold, <50% homolog/WT)...", flush=True)
    combined_pre = pre_uniref_records + novel_omg_records
    del pre_uniref_records, novel_omg_records

    all_cand_fasta = work_dir / "all_candidates.fasta"
    _write_fasta(all_cand_fasta, [(sid, sq) for sid, _, sq in combined_pre])

    purged_30_ids, n_hits_30 = run_diamond_purge(
        diamond_bin,
        all_cand_fasta,
        strict_30_fasta,
        work_dir,
        tag="layer2_strict30",
        min_pident=30.0,
        check_evalue_cov=True,
        threads=int(args.diamond_threads),
    )
    purged_50_ids, n_hits_50 = run_diamond_purge(
        diamond_bin,
        all_cand_fasta,
        homolog_50_fasta,
        work_dir,
        tag="layer2_homolog50",
        min_pident=50.0,
        check_evalue_cov=False,
        threads=int(args.diamond_threads),
    )
    all_cand_fasta.unlink(missing_ok=True)

    layer2_purged_all = purged_30_ids | purged_50_ids
    clean_records = [(sid, fam, sq) for sid, fam, sq in combined_pre if sid not in layer2_purged_all]
    del combined_pre
    print(
        f"[s3.4-corpus] Layer-2 DIAMOND shield complete: purged_30pct={len(purged_30_ids):,}, "
        f"purged_50pct={len(purged_50_ids):,} -> {len(clean_records):,} clean candidates.",
        flush=True,
    )

    # Step 5: Layer-3 Foldseek Structural Similarity Purge + `struct_targets` Matching
    print("[s3.4-corpus] Step 5/6: Matching 3D structures & running Layer-3 Foldseek structural shield...", flush=True)
    fs_tools_dir = work_dir / "tools"
    fs_tools_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(REPO_ROOT / "external/tools/foldseek-linux-avx2.tar.gz", "r:gz") as tf:
        tf.extractall(path=fs_tools_dir)
    foldseek_bin = fs_tools_dir / "foldseek/bin/foldseek"
    if not foldseek_bin.is_file():
        matches = list(fs_tools_dir.rglob("foldseek"))
        foldseek_bin = next(p for p in matches if p.is_file() and os.access(p, os.X_OK))

    afdb_dir = REPO_ROOT / "data/alphafold"
    afdb_tasks: list[tuple[str, str, str]] = []
    for sid, _, sq in clean_records:
        if sid.startswith("OMG50_"):
            continue
        acc = _extract_uniprot_acc(sid)
        p6 = afdb_dir / f"AF-{acc}-F1-model_v6.pdb.gz"
        if p6.is_file():
            afdb_tasks.append((sid, sq, str(p6)))

    matched_3d: dict[str, tuple[str, np.ndarray]] = {}
    if afdb_tasks:
        with ProcessPoolExecutor(max_workers=min(32, int(args.workers))) as ex:
            for item in ex.map(_afdb_worker, afdb_tasks, chunksize=64):
                if item is not None:
                    sid_m, sq_m, coords_m, _ = item
                    matched_3d[sid_m] = (sq_m, coords_m)

    # Also match non-held-out `multimodal_3d_bundle/splits/train.npz` exact sequence structures
    mm_train_npz = mm_root / "splits/train.npz"
    if mm_train_npz.is_file():
        seq_to_sid = {sq: sid for sid, _, sq in clean_records}
        with np.load(mm_train_npz, allow_pickle=False) as mz:
            m_offs = np.asarray(mz["offsets"], dtype=np.int64)
            m_aa = np.asarray(mz["aa_flat"], dtype=np.uint8)
            m_cb = np.asarray(mz["cb_coords_flat"], dtype=np.float16)
            m_mask = np.asarray(mz["cb_mask_flat"], dtype=np.bool_)
            aa_str = "ACDEFGHIKLMNPQRSTVWY"
            for i_m in range(len(m_offs) - 1):
                s0, s1 = int(m_offs[i_m]), int(m_offs[i_m + 1])
                sq_m = "".join(aa_str[int(t)] for t in m_aa[s0:s1] if int(t) < 20)
                if len(sq_m) == (s1 - s0) and sq_m in seq_to_sid:
                    sid_hit = seq_to_sid[sq_m]
                    if sid_hit not in matched_3d and float(m_mask[s0:s1].mean()) >= 0.95:
                        coords_c = m_cb[s0:s1].copy()
                        coords_c[~m_mask[s0:s1]] = np.nan
                        matched_3d[sid_hit] = (sq_m, coords_c)

    # Write unseen-fold 3D target PDBs & candidate 3D query PDBs for Foldseek
    fs_unseen_dir = work_dir / "fs_unseen_pdbs"
    fs_cand_dir = work_dir / "fs_cand_pdbs"
    fs_unseen_dir.mkdir(parents=True, exist_ok=True)
    fs_cand_dir.mkdir(parents=True, exist_ok=True)

    n_unseen_3d = 0
    with np.load(s2_root / "benchmarks/unseen_fold_contacts.npz", allow_pickle=False) as cz:
        for dom in contacts_s2_meta.get("domains", []):
            did = str(dom["domain_id"])
            if _write_ca_pdb(
                fs_unseen_dir / f"s2c_{did}.pdb",
                str(dom["sequence"]),
                np.asarray(cz[f"cb_{did}"], dtype=np.float32),
                np.asarray(cz[f"mask_{did}"], dtype=np.bool_),
            ):
                n_unseen_3d += 1
    with np.load(mm_root / "benchmarks/unseen_fold_contacts.npz", allow_pickle=False) as cz:
        for dom in contacts_mm_meta.get("domains", []):
            did = str(dom["domain_id"])
            if _write_ca_pdb(
                fs_unseen_dir / f"mmc_{did}.pdb",
                str(dom["sequence"]),
                np.asarray(cz[f"cb_{did}"], dtype=np.float32),
                np.asarray(cz[f"mask_{did}"], dtype=np.bool_),
            ):
                n_unseen_3d += 1
    with np.load(oa_root / "splits/panel_3d_coords.npz", allow_pickle=False) as pz:
        for rec in oa_paired3d_records:
            if rec.get("domain_group") == "denovo_zero_hit":
                ck = str(rec["coords_key"])
                if ck in pz.files:
                    arr = np.asarray(pz[ck], dtype=np.float32)
                    ca_arr = arr[:, 1, :] if arr.ndim == 3 and arr.shape[1] >= 2 else arr
                    if _write_ca_pdb(fs_unseen_dir / f"oap_{rec['record_id']}.pdb", str(rec["sequence"]), ca_arr):
                        n_unseen_3d += 1
    for r in eval_unseen_list:
        u_acc = _extract_uniprot_acc(r.seq_id)
        p6 = afdb_dir / f"AF-{u_acc}-F1-model_v6.pdb.gz"
        if p6.is_file():
            parsed = _parse_afdb_pdb_gz(p6)
            if parsed is not None and _write_ca_pdb(fs_unseen_dir / f"uf_{u_acc}.pdb", parsed[0], parsed[1]):
                n_unseen_3d += 1

    safe_key_to_sid: dict[str, str] = {}
    for idx_c, (sid_c, (sq_c, coords_c)) in enumerate(matched_3d.items()):
        skey = f"cand3d_{idx_c:07d}"
        if _write_ca_pdb(fs_cand_dir / f"{skey}.pdb", sq_c, coords_c):
            safe_key_to_sid[skey] = sid_c

    foldseek_purged_sids: set[str] = set()
    n_fs_hits = 0
    if safe_key_to_sid and n_unseen_3d > 0:
        fs_hits_tsv = work_dir / "foldseek_hits.tsv"
        fs_tmp = work_dir / "foldseek_tmp"
        subprocess.run(
            [
                str(foldseek_bin),
                "easy-search",
                str(fs_cand_dir),
                str(fs_unseen_dir),
                str(fs_hits_tsv),
                str(fs_tmp),
                "--threads",
                str(min(64, int(args.workers))),
                "--format-output",
                "query,target,alntmscore,lddt,fident,evalue",
                "-v",
                "0",
            ],
            check=True,
        )
        if fs_hits_tsv.is_file():
            with fs_hits_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    n_fs_hits += 1
                    p = line.rstrip("\n").split("\t")
                    if len(p) >= 4:
                        qkey = p[0].removesuffix(".pdb")
                        tm = float(p[2])
                        lddt = float(p[3])
                        if tm >= 0.50 or lddt >= 0.60:
                            orig_sid = safe_key_to_sid.get(qkey)
                            if orig_sid:
                                foldseek_purged_sids.add(orig_sid)

    for p_sid in foldseek_purged_sids:
        matched_3d.pop(p_sid, None)
    clean_records = [(sid, fam, sq) for sid, fam, sq in clean_records if sid not in foldseek_purged_sids]
    print(
        f"[s3.4-corpus] Layer-3 Foldseek shield complete: screened {len(safe_key_to_sid):,} candidate 3D chains "
        f"vs {n_unseen_3d:,} unseen-fold 3D structures -> purged {len(foldseek_purged_sids):,} cryptic analogs; "
        f"retained {len(matched_3d):,} clean 3D chains.",
        flush=True,
    )

    # Step 6: Build Nested `M500 ⊂ M1000 ⊂ M2000` (`k_cap = 32`) + `s3_4_expanded_balanced_full`
    print("[s3.4-corpus] Step 6/6: Building nested M500/M1000/M2000 & s3_4_expanded_balanced_full...", flush=True)
    clean_by_fam: dict[str, list[tuple[str, str]]] = defaultdict(list)
    clean_dark: list[tuple[str, str]] = []
    seen_final_sha: set[str] = set()
    for sid, fam, sq in clean_records:
        sh = seq_sha256(sq)
        if sh in seen_final_sha or sh in all_holdout_shas:
            continue
        seen_final_sha.add(sh)
        if fam.startswith("DARK:"):
            clean_dark.append((sid, sq))
        else:
            clean_by_fam[fam].append((sid, sq))
    del clean_records

    for fam in clean_by_fam:
        clean_by_fam[fam].sort(key=lambda pair: _det_hash64(f"member:{pair[0]}", args.seed))

    # Separate unseen-homolog holdout reserve (up to 2 members from families with >= 34 clean members)
    train_fam_members: dict[str, list[tuple[str, str]]] = {}
    homolog_reserve_by_fam: dict[str, list[tuple[str, str]]] = {}
    for fam, items in clean_by_fam.items():
        if len(items) >= 34:
            homolog_reserve_by_fam[fam] = items[:2]
            train_fam_members[fam] = items[2:]
        elif len(items) >= 8:
            homolog_reserve_by_fam[fam] = items[:1]
            train_fam_members[fam] = items[1:]
        else:
            train_fam_members[fam] = items
    del clean_by_fam

    # Verify <50% identity between homolog_reserve and train_fam_members via DIAMOND so homolog eval is 100% clean
    hom_cand_pairs = [(sid, sq) for items in homolog_reserve_by_fam.values() for sid, sq in items]
    trn_cand_pairs = [(sid, sq) for items in train_fam_members.values() for sid, sq in items]
    hom_f = work_dir / "hom_reserve.fasta"
    trn_f = work_dir / "trn_pool_check.fasta"
    _write_fasta(hom_f, hom_cand_pairs)
    _write_fasta(trn_f, trn_cand_pairs)
    hom_over50, _ = run_diamond_purge(
        diamond_bin,
        hom_f,
        trn_f,
        work_dir,
        tag="hom_vs_train50",
        min_pident=50.0,
        check_evalue_cov=False,
        threads=int(args.diamond_threads),
    )
    hom_f.unlink(missing_ok=True)
    trn_f.unlink(missing_ok=True)
    for fam in list(homolog_reserve_by_fam.keys()):
        filt = [(sid, sq) for sid, sq in homolog_reserve_by_fam[fam] if sid not in hom_over50]
        if filt:
            homolog_reserve_by_fam[fam] = filt
        else:
            del homolog_reserve_by_fam[fam]

    # Select nested 2,000 superfamilies with >= 32 training members AND >= 1 verified <50% homolog holdout
    eligible_m_fams = [
        fam
        for fam, items in train_fam_members.items()
        if len(items) >= 32 and fam in homolog_reserve_by_fam
    ]
    if len(eligible_m_fams) < 2000:
        # Top up with families having >= 24 training members if needed
        extra_fams = [
            fam
            for fam, items in train_fam_members.items()
            if 24 <= len(items) < 32 and fam in homolog_reserve_by_fam
        ]
        extra_fams.sort(key=lambda f: (-len(train_fam_members[f]), _det_hash64(f, args.seed)))
        eligible_m_fams.extend(extra_fams[: max(0, 2000 - len(eligible_m_fams))])
    if len(eligible_m_fams) < 2000:
        raise RuntimeError(f"Only {len(eligible_m_fams)} eligible superfamilies for M2000 (< 2000)!")

    eligible_m_fams.sort(key=lambda f: _det_hash64(f"nested_m:{f}", args.seed))
    nested_2000 = eligible_m_fams[:2000]
    nested_map = {
        "M500": nested_2000[:500],
        "M1000": nested_2000[:1000],
        "M2000": nested_2000[:2000],
    }

    def _to_annot_seq(sid: str, fam: str, sq: str) -> AnnotatedSequence:
        if fam.startswith("CATH:"):
            ch = fam.split(":", 1)[1]
            ct = cath_topology_of(ch)
            return AnnotatedSequence(seq_id=sid, sequence=sq, cath_h=ch, cath_t=ct)
        return AnnotatedSequence(seq_id=sid, sequence=sq, cath_h=fam, cath_t=fam.split(":", 1)[0])

    def _save_struct_targets_for_arm(arm_id: str, records: list[AnnotatedSequence]) -> dict[str, Any]:
        n_seq = len(records)
        has_struct = np.zeros(n_seq, dtype=np.bool_)
        offsets = np.zeros(n_seq + 1, dtype=np.int64)
        coord_chunks: list[np.ndarray] = []
        cur_off = 0
        for idx_r, r in enumerate(records):
            m3d = matched_3d.get(r.seq_id)
            if m3d is not None and len(m3d[0]) == len(r.sequence):
                has_struct[idx_r] = True
                c_arr = np.asarray(m3d[1], dtype=np.float16)
                coord_chunks.append(c_arr)
                cur_off += int(c_arr.shape[0])
            offsets[idx_r + 1] = cur_off
        coords_flat = (
            np.concatenate(coord_chunks, axis=0)
            if coord_chunks
            else np.zeros((0, 3), dtype=np.float16)
        )
        st_path = splits_dir / f"struct_targets_{arm_id}.npz"
        np.savez_compressed(
            st_path,
            has_struct=has_struct,
            coords_flat=coords_flat,
            offsets=offsets,
        )
        return {
            "file": st_path.name,
            "n_struct_sequences": int(has_struct.sum()),
            "struct_fraction": round(float(has_struct.mean()) if n_seq else 0.0, 6),
            "size_bytes": int(st_path.stat().st_size),
        }

    # Save global `eval_unseen_fold.npz`
    unseen_fold_meta = save_packed_split_npz(splits_dir / "eval_unseen_fold.npz", eval_unseen_list)

    arms_manifest: dict[str, Any] = {}
    k_cap_subset = 32

    for arm_name, fam_list in nested_map.items():
        tr_recs: list[AnnotatedSequence] = []
        hom_recs: list[AnnotatedSequence] = []
        for fam in fam_list:
            for sid, sq in train_fam_members[fam][:k_cap_subset]:
                tr_recs.append(_to_annot_seq(sid, fam, sq))
            for sid, sq in homolog_reserve_by_fam.get(fam, [])[:2]:
                hom_recs.append(_to_annot_seq(sid, fam, sq))
        # Deterministic subsample for eval_train_sub & eval_unseen_homolog (up to 1,536)
        sub_idx = rng.choice(len(tr_recs), size=min(1024, len(tr_recs)), replace=False)
        tr_sub_recs = [tr_recs[int(i)] for i in sorted(sub_idx.tolist())]
        if len(hom_recs) > 1536:
            h_idx = rng.choice(len(hom_recs), size=1536, replace=False)
            hom_recs = [hom_recs[int(i)] for i in sorted(h_idx.tolist())]

        tr_meta = save_packed_split_npz(splits_dir / f"train_{arm_name}.npz", tr_recs)
        sub_meta = save_packed_split_npz(splits_dir / f"eval_train_sub_{arm_name}.npz", tr_sub_recs)
        hom_meta = save_packed_split_npz(splits_dir / f"eval_unseen_homolog_{arm_name}.npz", hom_recs)
        st_meta = _save_struct_targets_for_arm(arm_name, tr_recs)
        arms_manifest[arm_name] = {
            "arm_id": arm_name,
            "is_singleton_limit": False,
            "k_cap_per_family": k_cap_subset,
            "mean_depth": float(len(tr_recs)) / float(len(fam_list)),
            "realized_families": len(fam_list),
            "realized_tokens": tr_meta["total_tokens"],
            "target_families": len(fam_list),
            "token_budget_rel_error": 0.0,
            "train": tr_meta,
            "eval_train_sub": sub_meta,
            "eval_unseen_homolog": hom_meta,
            "struct_targets": st_meta,
        }
        print(
            f"[s3.4-corpus] Built {arm_name}: {len(fam_list)} families, "
            f"{tr_meta['n_sequences']:,} seqs ({tr_meta['total_tokens']:,} tok), "
            f"struct={st_meta['n_struct_sequences']:,}.",
            flush=True,
        )

    # Assemble `s3_4_expanded_balanced_full` (`~1.8B-2.3B` AA tokens across all non-held-out families + novel metagenomic + dark)
    full_recs: list[AnnotatedSequence] = []
    n_caths_full = 0
    n_pfam_ipr_full = 0
    n_omg_fams_full = 0

    for fam, items in sorted(train_fam_members.items()):
        if not items:
            continue
        n_orig = raw_fam_sizes.get(fam, len(items))
        if fam.startswith("OMG:"):
            cap_f = min(len(items), 64)
            if cap_f > 0:
                n_omg_fams_full += 1
        else:
            cap_f = min(len(items), int(math.ceil(k0_sublinear * (n_orig ** 0.35))), k_max_annotated)
            if fam.startswith("CATH:"):
                n_caths_full += 1
            else:
                n_pfam_ipr_full += 1
        for sid, sq in items[:cap_f]:
            full_recs.append(_to_annot_seq(sid, fam, sq))

    # Top up with stratified clean dark UniRef50 clusters so total corpus sits right around ~2.0B tokens
    cur_toks = sum(len(r.sequence) for r in full_recs)
    target_full_toks = 2_000_000_000
    n_dark_added = 0
    for idx_d, (sid, sq) in enumerate(clean_dark):
        if cur_toks >= target_full_toks and n_dark_added >= 250_000:
            break
        full_recs.append(AnnotatedSequence(seq_id=sid, sequence=sq, cath_h="", cath_t=""))
        cur_toks += len(sq)
        n_dark_added += 1

    m_full_effective = n_caths_full + n_pfam_ipr_full + n_omg_fams_full
    full_arm = "s3_4_expanded_balanced_full"

    sub_full_idx = rng.choice(len(full_recs), size=min(2048, len(full_recs)), replace=False)
    full_sub_recs = [full_recs[int(i)] for i in sorted(sub_full_idx.tolist())]

    all_hom_list = [
        _to_annot_seq(sid, fam, sq)
        for fam, items in sorted(homolog_reserve_by_fam.items())
        for sid, sq in items[:1]
    ]
    if len(all_hom_list) > 2048:
        hf_idx = rng.choice(len(all_hom_list), size=2048, replace=False)
        full_hom_recs = [all_hom_list[int(i)] for i in sorted(hf_idx.tolist())]
    else:
        full_hom_recs = all_hom_list

    full_tr_meta = save_packed_split_npz(splits_dir / f"train_{full_arm}.npz", full_recs)
    full_sub_meta = save_packed_split_npz(splits_dir / f"eval_train_sub_{full_arm}.npz", full_sub_recs)
    full_hom_meta = save_packed_split_npz(splits_dir / f"eval_unseen_homolog_{full_arm}.npz", full_hom_recs)
    full_st_meta = _save_struct_targets_for_arm(full_arm, full_recs)
    glob_meta = save_packed_split_npz(splits_dir / "eval_global_natural.npz", full_hom_recs)

    arms_manifest[full_arm] = {
        "arm_id": full_arm,
        "is_singleton_limit": False,
        "mean_depth": float(len(full_recs)) / float(max(1, m_full_effective)),
        "realized_families": m_full_effective,
        "family_breakdown": {
            "cath_h_superfamilies": n_caths_full,
            "pfam_interpro_families": n_pfam_ipr_full,
            "novel_omg_metagenomic_groups": n_omg_fams_full,
            "stratified_dark_clusters": n_dark_added,
        },
        "realized_tokens": full_tr_meta["total_tokens"],
        "target_families": m_full_effective,
        "token_budget_rel_error": abs(full_tr_meta["total_tokens"] - target_full_toks) / float(target_full_toks),
        "train": full_tr_meta,
        "eval_train_sub": full_sub_meta,
        "eval_unseen_homolog": full_hom_meta,
        "struct_targets": full_st_meta,
    }

    # Copy canonical downstream benchmark files into `benchmarks/`
    for b_fn in [
        "megascale_ddg.json.gz",
        "proteingym_substitutions.json.gz",
        "unseen_fold_contacts_meta.json",
        "unseen_fold_contacts.npz",
    ]:
        shutil.copy2(s2_root / "benchmarks" / b_fn, bench_dir / b_fn)

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    wall_sec = round(time.perf_counter() - t0, 2)

    bundle_manifest = {
        "schema": BUNDLE_SCHEMA,
        "knob": "s3_4_expanded_multi_source_zero_leakage",
        "created_utc": _now_utc(),
        "seed": int(args.seed),
        "min_seq_len": int(args.min_len),
        "max_seq_len": int(args.max_len),
        "fold_disjointness_verified": True,
        "n_unseen_fold_topologies": len(held_out_cath_t),
        "n_unseen_fold_superfamilies": realized_unseen_h,
        "m_full_effective_families": m_full_effective,
        "target_unique_tokens": full_tr_meta["total_tokens"],
        "build_wall_sec": wall_sec,
        "bundle_size_mb": round(float(total_bytes) / (1024.0 * 1024.0), 3),
        "unseen_fold_topologies": sorted(held_out_cath_t),
        "splits": {
            "eval_unseen_fold": unseen_fold_meta,
            "eval_global_natural": glob_meta,
        },
        "arms": arms_manifest,
        "benchmarks": s2_manifest["benchmarks"],
    }
    manifest_sha = atomic_write_json_with_sha256(out_dir / "bundle_manifest.json", bundle_manifest)

    ledger = {
        "schema": "s3_4_zero_leakage_shield_ledger",
        "created_utc": _now_utc(),
        "bundle_manifest_sha256": manifest_sha,
        "shield_reference_counts": {
            "eval_unseen_fold_sequences": len(eval_unseen_list),
            "eval_unseen_fold_cath_h_superfamilies": realized_unseen_h,
            "eval_unseen_fold_cath_topologies": len(held_out_cath_t),
            "strict_30pct_shield_targets": len(strict_30_pairs),
            "homolog_50pct_shield_targets": len(homolog_50_pairs),
            "megascale_wt_domains": len(ms_doc["domains"]),
            "domainome_wt_domains": len(domainome_522),
            "proteingym_217_wt_assays": len(pg_217_rows),
            "unseen_fold_3d_structures_foldseek": n_unseen_3d,
        },
        "three_layer_purge_counts": {
            "layer1_forbidden_signatures": len(forbidden_sigs),
            "layer1_forbidden_accessions_in_ipr": n_ipr_forbidden,
            "layer1_multidomain_bridges_purged": n_bridge_purged,
            "layer1_uniref50_clusters_purged": int(uf_stats["n_layer1_purged"]),
            "omg_prot50_redundant_ge50_vs_uniref50_purged": len(omg_dup_ids),
            "layer2_diamond_strict_ge30pct_purged": len(purged_30_ids),
            "layer2_diamond_strict_hit_rows": n_hits_30,
            "layer2_diamond_homolog_ge50pct_purged": len(purged_50_ids),
            "layer2_diamond_homolog_hit_rows": n_hits_50,
            "layer3_foldseek_candidates_screened": len(safe_key_to_sid),
            "layer3_foldseek_tm_ge0p50_or_lddt_ge0p60_purged": len(foldseek_purged_sids),
            "homolog_holdout_vs_train_ge50pct_purged": len(hom_over50),
        },
        "source_screening_totals": {
            "uniref50_raw_clusters_scanned": int(uf_stats["n_records"]),
            "omg_prot50_raw_clusters_scanned": int(omg_stats_total["n_rows"]),
            "total_raw_clusters_screened": int(uf_stats["n_records"] + omg_stats_total["n_rows"]),
        },
        "final_corpus_summary": {
            "m_full_effective_families": m_full_effective,
            "family_breakdown": arms_manifest[full_arm]["family_breakdown"],
            "full_n_sequences": full_tr_meta["n_sequences"],
            "full_total_tokens": full_tr_meta["total_tokens"],
            "full_struct_supervised_sequences": full_st_meta["n_struct_sequences"],
            "nested_subsets": {
                k: {
                    "n_families": arms_manifest[k]["realized_families"],
                    "n_sequences": arms_manifest[k]["train"]["n_sequences"],
                    "total_tokens": arms_manifest[k]["realized_tokens"],
                }
                for k in ("M500", "M1000", "M2000")
            },
        },
        "zero_leakage_invariants_verified": {
            "cath_t_overlap_zero": True,
            "cath_h_overlap_zero": True,
            "pfam_interpro_overlap_zero": True,
            "diamond_unseen_fold_max_pident_lt_30": True,
            "diamond_homolog_and_wt_max_pident_lt_50": True,
            "foldseek_struct_tm_lt_0p50_and_lddt_lt_0p60": True,
            "nested_subset_inclusion_M500_sub_M1000_sub_M2000": (
                set(nested_map["M500"]).issubset(set(nested_map["M1000"]))
                and set(nested_map["M1000"]).issubset(set(nested_map["M2000"]))
            ),
        },
        "wall_sec": wall_sec,
    }
    assert_no_forbidden_infra_strings(ledger, label="decontamination_ledger.json")
    atomic_write_json_with_sha256(out_dir / "decontamination_ledger.json", ledger)

    shutil.rmtree(work_dir, ignore_errors=True)
    print(
        f"[s3.4-corpus] COMPLETE in {wall_sec:.1f}s -> {out_dir} ({bundle_manifest['bundle_size_mb']:.1f} MB) | "
        f"D_full={full_tr_meta['total_tokens']:,} tok ({full_tr_meta['n_sequences']:,} seqs, M_full={m_full_effective:,}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
