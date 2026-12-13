"""Leak-free DIAMOND query-anchored MSA builder, GPU sequence reweighting, and 3D contact extraction."""
from __future__ import annotations

import gzip
import hashlib
import math
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..supply_demand.corpus import THREE_TO_ONE, load_packed_split_npz
from ..supply_demand.spec import AA20, VOCAB_AA

LZ_BL_7_CLASSES: tuple[str, ...] = ("IMVL", "FWY", "G", "P", "CAST", "NHQED", "RK")
AA20_INDEX: dict[str, int] = {aa: idx for idx, aa in enumerate(AA20)}

GAP_CODE: int = VOCAB_AA  # 20
_AA20_BYTES = np.frombuffer(AA20.encode("ascii"), dtype="S1")
_ASCII_TO_CODE = np.full(256, GAP_CODE, dtype=np.int8)
for _idx, _ch in enumerate(AA20):
    _ASCII_TO_CODE[ord(_ch)] = _idx
    _ASCII_TO_CODE[ord(_ch.lower())] = _idx


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("ascii")).hexdigest()


def encode_aa_int8(seq: str) -> np.ndarray:
    """Encode an AA (or gapped AA) string to int8 codes in ``0..19`` with ``20 = GAP``."""
    arr = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return _ASCII_TO_CODE[arr].copy()


def decode_packed_sequences(npz_path: Path) -> tuple[list[str], list[str], list[str], list[str]]:
    """Fast vectorized decode of ``(ids, sequences, cath_h, cath_t)`` from a Stage-2 split ``.npz``."""
    store, meta = load_packed_split_npz(npz_path)
    tf = store.tokens_flat
    offsets = store.offsets
    lengths = store.lengths
    ids = meta["ids"].tolist()
    cath_h = meta["cath_h"].tolist()
    cath_t = meta["cath_t"].tolist()
    seqs: list[str] = []
    for i in range(store.n_sequences):
        s = int(offsets[i])
        seq_len = int(lengths[i])
        seqs.append(_AA20_BYTES[tf[s : s + seq_len]].tobytes().decode("ascii"))
    return ids, seqs, cath_h, cath_t


@dataclass(frozen=True)
class AlignedFamilyMSA:
    """Strictly training-only homolog alignment in a query coordinate frame (query weight = 0)."""

    query_id: str
    query_seq: str
    cath_h: str
    cath_t: str
    msa_rows: np.ndarray  # (N_aligned, L) int8 in 0..20 (20 = GAP), STRICTLY excluding query
    subject_ids: tuple[str, ...]
    subject_pidents: np.ndarray  # (N_aligned,) float32 in [0, 100]
    subject_coverages: np.ndarray  # (N_aligned,) float32 in [0, 1]
    subject_bitscores: np.ndarray  # (N_aligned,) float32
    subject_col_maps: tuple[tuple[int, int, str, str], ...]  # (qstart0, sstart0, qseq, sseq)

    @property
    def length(self) -> int:
        return len(self.query_seq)

    @property
    def depth(self) -> int:
        return int(self.msa_rows.shape[0])


def _project_hsp_to_query_row(
    qlen: int,
    qstart_1based: int,
    qseq_gapped: str,
    sseq_gapped: str,
) -> np.ndarray:
    """Project one DIAMOND gapped HSP onto query columns ``0..qlen-1``."""
    row = np.full(qlen, GAP_CODE, dtype=np.int8)
    s_codes = encode_aa_int8(sseq_gapped)
    pos = int(qstart_1based) - 1
    for col_idx, qch in enumerate(qseq_gapped):
        if qch == "-":
            continue
        if 0 <= pos < qlen:
            row[pos] = s_codes[col_idx]
        pos += 1
    return row


def build_query_anchored_msas_diamond(
    queries: Sequence[tuple[str, str, str, str]],  # (query_id, query_seq, cath_h, cath_t)
    train_records: Sequence[tuple[str, str]],  # (train_id, train_seq)
    *,
    diamond_bin: Path,
    max_hits_per_query: int = 512,
    evalue: float = 1e-3,
    min_query_coverage: float = 0.50,
    sensitivity: str = "sensitive",
    threads: int = 16,
    exclude_exact_sequence_matches: bool = True,
    db_cache_path: Path | None = None,
) -> list[AlignedFamilyMSA]:
    """Build strictly leak-free query-anchored training MSAs using DIAMOND blastp.

    Every query ``y`` is searched strictly against ``train_records``. Any training subject
    with identical sequence SHA-256 to ``y`` is explicitly excluded when
    ``exclude_exact_sequence_matches=True``, and the query itself is NEVER added to
    ``msa_rows`` (query weight = 0.0 by construction).
    """
    if not diamond_bin.is_file():
        raise FileNotFoundError(f"DIAMOND binary not found: {diamond_bin}")

    query_hashes = {qid: seq_sha256(qseq) for qid, qseq, _, _ in queries}
    train_hashes: dict[str, str] = {}
    if exclude_exact_sequence_matches:
        for tid, tseq in train_records:
            train_hashes[tid] = seq_sha256(tseq)

    with tempfile.TemporaryDirectory(prefix="explicit_evolutionary_diamond_") as td_str:
        td = Path(td_str)
        q_fa = td / "queries.faa"
        with q_fa.open("w", encoding="utf-8") as fq:
            for idx, (qid, qseq, _, _) in enumerate(queries):
                fq.write(f">q{idx}\n{qseq}\n")

        if db_cache_path is not None and db_cache_path.with_suffix(".dmnd").is_file():
            db_prefix = db_cache_path
        else:
            tr_fa = td / "train.faa"
            with tr_fa.open("w", encoding="utf-8") as ft:
                for tid, tseq in train_records:
                    ft.write(f">{tid}\n{tseq}\n")
            db_prefix = db_cache_path if db_cache_path is not None else (td / "train_db")
            db_prefix.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [str(diamond_bin), "makedb", "--in", str(tr_fa), "-d", str(db_prefix), "--quiet"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        out_tsv = td / "hits.tsv"
        sens_flag = f"--{sensitivity.lstrip('-')}"
        cmd = [
            str(diamond_bin),
            "blastp",
            "-q",
            str(q_fa),
            "-d",
            str(db_prefix),
            "-o",
            str(out_tsv),
            sens_flag,
            "-e",
            str(evalue),
            "-k",
            str(int(max_hits_per_query) + 16),
            "--masking",
            "0",
            "--threads",
            str(int(threads)),
            "--quiet",
            "--outfmt",
            "6",
            "qseqid",
            "sseqid",
            "pident",
            "qstart",
            "qend",
            "qlen",
            "sstart",
            "send",
            "bitscore",
            "qseq",
            "sseq",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Keep best HSP per (query_idx, subject_id) meeting coverage floor
        best_hits: dict[int, dict[str, tuple[float, float, float, int, int, str, str]]] = defaultdict(dict)
        if out_tsv.is_file():
            with out_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 11:
                        continue
                    qidx = int(parts[0][1:])
                    sid = parts[1]
                    qid = queries[qidx][0]
                    if exclude_exact_sequence_matches and train_hashes.get(sid) == query_hashes[qid]:
                        continue
                    pident = float(parts[2])
                    qstart = int(parts[3])
                    qend = int(parts[4])
                    qlen = int(parts[5])
                    sstart = int(parts[6])
                    bitscore = float(parts[8])
                    qseq_g = parts[9]
                    sseq_g = parts[10]
                    if qlen <= 0 or len(qseq_g) != len(sseq_g):
                        continue
                    qcov = float(qend - qstart + 1) / float(qlen)
                    if qcov < float(min_query_coverage):
                        continue
                    prev = best_hits[qidx].get(sid)
                    if prev is None or bitscore > prev[0]:
                        best_hits[qidx][sid] = (bitscore, pident, qcov, qstart, sstart, qseq_g, sseq_g)

    results: list[AlignedFamilyMSA] = []
    for idx, (qid, qseq, ch, ct) in enumerate(queries):
        qlen = len(qseq)
        hits_map = best_hits.get(idx)
        if not hits_map:
            results.append(
                AlignedFamilyMSA(
                    query_id=qid,
                    query_seq=qseq,
                    cath_h=ch,
                    cath_t=ct,
                    msa_rows=np.zeros((0, qlen), dtype=np.int8),
                    subject_ids=(),
                    subject_pidents=np.zeros(0, dtype=np.float32),
                    subject_coverages=np.zeros(0, dtype=np.float32),
                    subject_bitscores=np.zeros(0, dtype=np.float32),
                    subject_col_maps=(),
                )
            )
            continue

        ordered = sorted(hits_map.items(), key=lambda kv: (-kv[1][0], kv[0]))[: int(max_hits_per_query)]
        rows = np.empty((len(ordered), qlen), dtype=np.int8)
        sids: list[str] = []
        pidents = np.empty(len(ordered), dtype=np.float32)
        covs = np.empty(len(ordered), dtype=np.float32)
        bscores = np.empty(len(ordered), dtype=np.float32)
        col_maps: list[tuple[int, int, str, str]] = []
        for r_i, (sid, (bscore, pident, qcov, qstart, sstart, qseq_g, sseq_g)) in enumerate(ordered):
            rows[r_i] = _project_hsp_to_query_row(qlen, qstart, qseq_g, sseq_g)
            sids.append(sid)
            pidents[r_i] = pident
            covs[r_i] = qcov
            bscores[r_i] = bscore
            col_maps.append((qstart - 1, sstart - 1, qseq_g, sseq_g))
        results.append(
            AlignedFamilyMSA(
                query_id=qid,
                query_seq=qseq,
                cath_h=ch,
                cath_t=ct,
                msa_rows=rows,
                subject_ids=tuple(sids),
                subject_pidents=pidents,
                subject_coverages=covs,
                subject_bitscores=bscores,
                subject_col_maps=tuple(col_maps),
            )
        )
    return results


@torch.no_grad()
def compute_sequence_weights_torch(
    msa_rows: np.ndarray,
    *,
    identity_threshold: float = 0.80,
    device: torch.device | str = "cpu",
    chunk_size: int = 512,
) -> tuple[np.ndarray, float]:
    """Compute exact DCA 80%-identity cluster weights ``w_k = 1 / m_k`` on CPU or GPU.

    Matches ``src/infosd/context/profiles.py:sequence_weights`` semantics: two rows
    are neighbours iff the fraction of columns where they carry identical residues
    (including non-gap comparisons normalized by sequence length ``L``) meets
    ``identity_threshold``.
    """
    n_seq = int(msa_rows.shape[0])
    if n_seq == 0:
        return np.zeros(0, dtype=np.float64), 0.0
    if n_seq == 1:
        return np.ones(1, dtype=np.float64), 1.0

    dev = torch.device(device)
    x = torch.from_numpy(np.ascontiguousarray(msa_rows)).to(device=dev, dtype=torch.int16)
    length = int(x.shape[1])
    # One-hot over 21 states (0..19 AA + 20 GAP) -> fast matmul counts exact column matches!
    # Exclude gap-gap matches from similarity numerator, divide by non-gap overlap or length.
    # Standard plmc/DCA convention: count identical AA positions (excluding gap-gap) / L >= theta
    # (or / non_gap_union; using exact match over all L columns matching profiles.py!).
    # profiles.py uses (rows[:, None, :] == rows[None, :, :]).mean(axis=-1) >= identity.
    oh = torch.zeros((n_seq, length, VOCAB_AA + 1), device=dev, dtype=torch.float32)
    oh.scatter_(2, x.long().unsqueeze(-1), 1.0)
    flat = oh.reshape(n_seq, -1)
    thresh_matches = float(identity_threshold) * float(length) - 1e-6

    counts = torch.zeros(n_seq, device=dev, dtype=torch.float32)
    step = max(1, int(chunk_size))
    for s in range(0, n_seq, step):
        e = min(n_seq, s + step)
        matches = flat[s:e] @ flat.T  # (chunk, N)
        counts[s:e] = (matches >= thresh_matches).to(torch.float32).sum(dim=1)

    weights = (1.0 / torch.clamp(counts, min=1.0)).to(dtype=torch.float64).cpu().numpy()
    return weights, float(weights.sum())


def parse_pdb_gz_sequence_and_cb(pdb_gz_path: Path) -> tuple[str, np.ndarray, np.ndarray]:
    """Parse 1-letter AA sequence and C-beta (C-alpha for GLY) coordinates from a ``.pdb.gz`` file.

    Returns ``(sequence, coords_xyz[L, 3], valid_mask[L])``.
    """
    res_order: list[tuple[str, int, str]] = []
    res_seen: set[tuple[str, int, str]] = set()
    res_aa: dict[tuple[str, int, str], str] = {}
    res_cb: dict[tuple[str, int, str], np.ndarray] = {}
    res_ca: dict[tuple[str, int, str], np.ndarray] = {}

    opener = gzip.open if pdb_gz_path.suffix == ".gz" else open
    with opener(pdb_gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        first_chain: str | None = None
        for line in fh:
            if not line.startswith("ATOM  "):
                continue
            atom = line[12:16].strip()
            if atom not in ("CA", "CB"):
                continue
            chain = line[21:22]
            if first_chain is None:
                first_chain = chain
            elif chain != first_chain:
                continue
            resname = line[17:20].strip().upper()
            aa = THREE_TO_ONE.get(resname)
            if aa is None:
                continue
            try:
                resseq = int(line[22:26].strip())
                icode = line[26:27]
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            key = (chain, resseq, icode)
            if key not in res_seen:
                res_seen.add(key)
                res_order.append(key)
                res_aa[key] = aa
            if atom == "CB":
                res_cb[key] = np.array([x, y, z], dtype=np.float64)
            elif atom == "CA":
                res_ca[key] = np.array([x, y, z], dtype=np.float64)

    seq_chars: list[str] = []
    coords = np.zeros((len(res_order), 3), dtype=np.float64)
    valid = np.zeros(len(res_order), dtype=bool)
    for idx, key in enumerate(res_order):
        aa = res_aa[key]
        seq_chars.append(aa)
        pt = res_ca.get(key) if aa == "G" else (res_cb.get(key) if key in res_cb else res_ca.get(key))
        if pt is not None:
            coords[idx] = pt
            valid[idx] = True
    return "".join(seq_chars), coords, valid


def extract_cb_contact_mask_from_pdb_gz(
    pdb_gz_path: Path,
    target_sequence: str,
    *,
    min_seq_sep: int = 6,
    dist_cutoff_angstrom: float = 8.0,
) -> tuple[np.ndarray, int, float] | None:
    """Compute ``(L, L)`` symmetric boolean 3D C-beta contact mask for an exact/substring PDB match.

    Returns ``(contact_mask, n_undirected_contacts, coverage_frac)`` or ``None`` if sequence does not match.
    """
    pdb_seq, coords, valid = parse_pdb_gz_sequence_and_cb(pdb_gz_path)
    if not pdb_seq:
        return None
    L = len(target_sequence)
    if pdb_seq == target_sequence:
        q_coords = coords
        q_valid = valid
    else:
        pos = pdb_seq.find(target_sequence)
        if pos >= 0:
            q_coords = coords[pos : pos + L]
            q_valid = valid[pos : pos + L]
        else:
            pos2 = target_sequence.find(pdb_seq)
            if pos2 >= 0 and len(pdb_seq) >= int(0.80 * L):
                q_coords = np.zeros((L, 3), dtype=np.float64)
                q_valid = np.zeros(L, dtype=bool)
                q_coords[pos2 : pos2 + len(pdb_seq)] = coords
                q_valid[pos2 : pos2 + len(pdb_seq)] = valid
            else:
                return None

    return _coords_to_contact_mask(q_coords, q_valid, min_seq_sep=min_seq_sep, dist_cutoff_angstrom=dist_cutoff_angstrom)


def map_pdb_contacts_to_query(
    pdb_gz_path: Path,
    query_len: int,
    qstart0: int,
    sstart0: int,
    qseq_gapped: str,
    sseq_gapped: str,
    *,
    min_seq_sep: int = 6,
    dist_cutoff_angstrom: float = 8.0,
    min_mapped_coverage: float = 0.70,
) -> tuple[np.ndarray, int, float] | None:
    """Transfer 3D C-beta contacts from an aligned homolog PDB onto query coordinates ``0..query_len-1``."""
    pdb_seq, coords, valid = parse_pdb_gz_sequence_and_cb(pdb_gz_path)
    if not pdb_seq:
        return None
    q_coords = np.zeros((query_len, 3), dtype=np.float64)
    q_valid = np.zeros(query_len, dtype=bool)
    qi = int(qstart0)
    si = int(sstart0)
    for qch, sch in zip(qseq_gapped, sseq_gapped):
        if qch != "-" and sch != "-":
            if 0 <= qi < query_len and 0 <= si < len(pdb_seq) and valid[si]:
                q_coords[qi] = coords[si]
                q_valid[qi] = True
            qi += 1
            si += 1
        elif qch != "-":
            qi += 1
        elif sch != "-":
            si += 1

    cov = float(q_valid.mean()) if query_len > 0 else 0.0
    if cov < float(min_mapped_coverage):
        return None
    return _coords_to_contact_mask(q_coords, q_valid, min_seq_sep=min_seq_sep, dist_cutoff_angstrom=dist_cutoff_angstrom)


def _coords_to_contact_mask(
    coords: np.ndarray,
    valid: np.ndarray,
    *,
    min_seq_sep: int = 6,
    dist_cutoff_angstrom: float = 8.0,
) -> tuple[np.ndarray, int, float]:
    L = int(coords.shape[0])
    diff = coords[:, None, :] - coords[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    idx = np.arange(L)
    sep_ok = np.abs(idx[:, None] - idx[None, :]) >= int(min_seq_sep)
    both_valid = valid[:, None] & valid[None, :]
    mask = both_valid & sep_ok & (dist2 < float(dist_cutoff_angstrom) ** 2)
    mask = mask | mask.T
    np.fill_diagonal(mask, False)
    n_edges = int(np.triu(mask, k=1).sum())
    cov = float(valid.mean()) if L > 0 else 0.0
    return mask, n_edges, cov


def build_afdb_accession_index(af_dir: Path) -> dict[str, Path]:
    """Index ``accession -> AF-<acc>-F1-model_v*.pdb.gz`` inside ``data/alphafold/``."""
    index: dict[str, Path] = {}
    if not af_dir.is_dir():
        return index
    for p in af_dir.iterdir():
        name = p.name
        if name.startswith("AF-") and name.endswith(".pdb.gz"):
            parts = name.split("-")
            if len(parts) >= 2:
                index[parts[1]] = p
    return index


def resolve_contact_mask_for_msa(
    msa: AlignedFamilyMSA,
    af_index: Mapping[str, Path],
    *,
    min_seq_sep: int = 6,
    dist_cutoff_angstrom: float = 8.0,
    min_mapped_coverage: float = 0.70,
) -> tuple[np.ndarray, int, float, str] | None:
    """Resolve 3D C-beta contact mask directly from query AFDB structure or top aligned homolog."""
    q_acc = msa.query_id[len("UniRef50_") :] if msa.query_id.startswith("UniRef50_") else msa.query_id
    if q_acc in af_index:
        res = extract_cb_contact_mask_from_pdb_gz(
            af_index[q_acc],
            msa.query_seq,
            min_seq_sep=min_seq_sep,
            dist_cutoff_angstrom=dist_cutoff_angstrom,
        )
        if res is not None and res[1] > 0:
            return res[0], res[1], res[2], f"direct:{q_acc}"

    for sid, cmap in zip(msa.subject_ids, msa.subject_col_maps):
        s_acc = sid[len("UniRef50_") :] if sid.startswith("UniRef50_") else sid
        if s_acc not in af_index:
            continue
        res = map_pdb_contacts_to_query(
            af_index[s_acc],
            msa.length,
            cmap[0],
            cmap[1],
            cmap[2],
            cmap[3],
            min_seq_sep=min_seq_sep,
            dist_cutoff_angstrom=dist_cutoff_angstrom,
            min_mapped_coverage=min_mapped_coverage,
        )
        if res is not None and res[1] > 0:
            return res[0], res[1], res[2], f"homolog_transfer:{s_acc}"
    return None


def _read_fasta_sequences(path: Path) -> list[str]:
    seqs: list[str] = []
    cur: list[str] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur).upper())
            cur = []
        else:
            cur.append("".join(line.split()).upper())
    if cur:
        seqs.append("".join(cur).upper())
    return seqs


def load_gemme_combined_matrix_from_work_dir(work_dir: Path) -> tuple[str, np.ndarray]:
    """Reconstruct exact ``(L, 20)`` official GEMME combined effect matrix from ``work/``."""
    work_dir = Path(work_dir)
    focus_fa = work_dir / "focus.fasta"
    if not focus_fa.is_file():
        raise FileNotFoundError(f"Missing GEMME focus.fasta in {work_dir}")
    wt_seqs = _read_fasta_sequences(focus_fa)
    if not wt_seqs or any(ch not in AA20_INDEX for ch in wt_seqs[0]):
        raise ValueError(f"Invalid WT sequence in {focus_fa}")
    wt = wt_seqs[0]
    length = len(wt)

    combi_candidates = sorted(work_dir.glob("*_normPred_evolCombi.txt"))
    if len(combi_candidates) == 1:
        lines = [ln.strip().split() for ln in combi_candidates[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) == 21 and len(lines[0]) == length:
            mat_direct = np.zeros((length, VOCAB_AA), dtype=np.float64)
            valid_direct = True
            for row in lines[1:]:
                aa_tok = row[0].strip('"').upper()
                if aa_tok not in AA20_INDEX or len(row) != length + 1:
                    valid_direct = False
                    break
                ri = AA20_INDEX[aa_tok]
                for col_j in range(length):
                    cell = row[col_j + 1].strip('"')
                    mat_direct[col_j, ri] = 0.0 if cell == "NA" else float(cell)
            if valid_direct:
                for col_j, wt_ch in enumerate(wt):
                    mat_direct[col_j, AA20_INDEX[wt_ch]] = 0.0
                return wt, mat_direct

    jet_path = work_dir / "focus_jet.res"
    ali_path = work_dir / "alignment.fasta"
    epi_path = work_dir / "focus_pred_evolEpi.txt"
    for req in (jet_path, ali_path, epi_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing GEMME artifact {req.name} in {work_dir}")

    jet_lines = [ln.split() for ln in jet_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hdr = jet_lines[0]
    trace_col = hdr.index("traceMax") if "traceMax" in hdr else hdr.index("trace")
    trace = np.asarray([float(r[trace_col]) for r in jet_lines[1:]], dtype=np.float64)
    if trace.shape != (length,):
        raise ValueError(f"{jet_path}: trace length {trace.shape} != WT length {length}")

    ali_seqs = _read_fasta_sequences(ali_path)
    if not ali_seqs or len(ali_seqs[0]) != length:
        raise ValueError(f"{ali_path}: query length mismatch vs focus.fasta ({length})")

    nb_seqs = np.zeros((VOCAB_AA, length), dtype=np.float64)
    for seq in ali_seqs:
        if len(seq) < length:
            continue
        for j in range(length):
            idx = AA20_INDEX.get(seq[j])
            if idx is not None:
                nb_seqs[idx, j] += 1.0

    nbseqs_alph: dict[str, np.ndarray] = {}
    aa_to_cls: dict[str, str] = {}
    for cls in LZ_BL_7_CLASSES:
        rows = [AA20_INDEX[ch] for ch in cls]
        nbseqs_alph[cls] = nb_seqs[rows, :].sum(axis=0)
        for ch in cls:
            aa_to_cls[ch] = cls
    max_ref_val = float(sum(nbseqs_alph.values()).max())
    if max_ref_val <= 1.0:
        raise ValueError(f"{ali_path}: degenerate alignment depth maxRefVal={max_ref_val}")

    epi_lines = [ln.strip().split() for ln in epi_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    evol_dist = np.zeros((VOCAB_AA, length), dtype=np.float64)
    for row in epi_lines[1:]:
        aa_ch = row[0].strip('"').upper()
        ri = AA20_INDEX[aa_ch]
        if len(row) != length + 1:
            raise ValueError(f"{epi_path}: row {aa_ch} has {len(row) - 1} cols, expected {length}")
        evol_dist[ri, :] = [float(x) for x in row[1:]]

    is_na = np.zeros((VOCAB_AA, length), dtype=bool)
    for j in range(length):
        wt_ch = wt[j]
        for ri, ch in enumerate(AA20):
            if ch != wt_ch and nb_seqs[ri, j] <= 1.0:
                is_na[ri, j] = True

    valid_ed = evol_dist[~is_na]
    max_ed = float(valid_ed.max()) if valid_ed.size > 0 and float(valid_ed.max()) > 0.0 else 1.0
    log_inv_ref = math.log(1.0 / max_ref_val)
    alpha = 0.6

    mat = np.zeros((length, VOCAB_AA), dtype=np.float64)
    for j in range(length):
        wt_ch = wt[j]
        cls_wt = aa_to_cls[wt_ch]
        for ri, ch in enumerate(AA20):
            if ch == wt_ch:
                mat[j, ri] = 0.0
                continue
            cls_mut = aa_to_cls[ch]
            ratio = math.log(max(1.0, float(nbseqs_alph[cls_mut][j])) / float(nbseqs_alph[cls_wt][j]))
            val = -log_inv_ref if is_na[ri, j] else (float(evol_dist[ri, j]) / max_ed) * log_inv_ref * (-1.0)
            mat[j, ri] = -(alpha * val - (1.0 - alpha) * ratio) * float(trace[j])
    return wt, mat


def load_domain_gemme_matrix(
    domain_dir: Path,
    *,
    expected_wt: str | None = None,
) -> tuple[str, np.ndarray, int]:
    """Load and average all official repeat GEMME ``(L, 20)`` matrices under ``<domain_dir>/``."""
    domain_dir = Path(domain_dir)
    if not domain_dir.is_dir():
        raise FileNotFoundError(f"GEMME domain directory not found: {domain_dir}")

    work_dirs = sorted(domain_dir.glob("**/repeat*/work"))
    if not work_dirs and (domain_dir / "work").is_dir():
        work_dirs = [domain_dir / "work"]
    if not work_dirs:
        raise FileNotFoundError(f"No GEMME repeat*/work directories found under {domain_dir}")

    matrices: list[np.ndarray] = []
    wt_ref: str | None = None
    for wd in work_dirs:
        wt, mat = load_gemme_combined_matrix_from_work_dir(wd)
        if wt_ref is None:
            wt_ref = wt
        elif wt != wt_ref:
            raise ValueError(f"WT mismatch across GEMME repeats in {domain_dir}: {wt!r} vs {wt_ref!r}")
        if expected_wt is not None and wt != expected_wt:
            raise ValueError(f"{domain_dir.name}: GEMME WT ({len(wt)} aa) != expected WT ({len(expected_wt)} aa)")
        matrices.append(mat)

    mean_mat = np.mean(np.stack(matrices, axis=0), axis=0)
    assert wt_ref is not None
    return wt_ref, mean_mat, len(matrices)
