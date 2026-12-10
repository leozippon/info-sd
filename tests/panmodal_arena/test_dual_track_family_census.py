"""The dual-track index builder stamps the exact number of distinct annotated families into each track's composition."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.build_dual_track_index import (  # noqa: E402
    main as build_dual_track_index_cli,
)
from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT,
    SEQ_BASE_DIRNAME,
    SEQ_COMPLEMENT_DIRNAME,
    STRUCT3D_BASE_DIRNAME,
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    DualTrackCorpusIndex,
    build_track_a_zero_leakage_index,
)
from src.infosd.panmodal_arena.megacorpus import (  # noqa: E402
    encode_aa20_bytes,
    family_str_to_uint32,
    parse_ncaco_pdb_bytes,
    seq_hash64,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.supply_demand.spec import AA20  # noqa: E402



def _make_valid_shields(*, include_l3: bool = True) -> dict[str, dict[str, Any]]:
    shields: dict[str, dict[str, Any]] = {
        "holdout_sha256.bin": {"size_bytes": 64, "sha256": "a" * 64},
        "strict_30.dmnd": {"size_bytes": 4096, "sha256": "b" * 64},
        "homolog_50.dmnd": {"size_bytes": 4096, "sha256": "c" * 64},
    }
    if include_l3:
        shields["foldseek_target_unseen_map.json"] = {"size_bytes": 128, "sha256": "d" * 64}
        shields["foldseek_target_db/shield_db"] = {"size_bytes": 8192, "sha256": "e" * 64}
        shields["foldseek_target_db/shield_db.index"] = {"size_bytes": 64, "sha256": "f" * 64}
    return shields


def _make_helical_pdb(seq: str, *, bfactor: float = 91.0) -> bytes:
    from src.infosd.supply_demand.corpus import THREE_TO_ONE

    one_to_three = {v: k for k, v in THREE_TO_ONE.items() if k != "MSE"}
    lines: list[str] = []
    serial = 1
    for i, aa in enumerate(seq):
        res3 = one_to_three[aa]
        theta = 1.745 * float(i)
        z0 = 1.5 * float(i)
        coords = (
            (2.1 * math.cos(theta - 0.4), 2.1 * math.sin(theta - 0.4), z0 - 0.5),
            (2.3 * math.cos(theta), 2.3 * math.sin(theta), z0),
            (2.1 * math.cos(theta + 0.4), 2.1 * math.sin(theta + 0.4), z0 + 0.5),
            (2.4 * math.cos(theta + 0.6), 2.4 * math.sin(theta + 0.6), z0 + 1.1),
        )
        for atom_name, elem, (x, y, z) in zip(("N ", "CA", "C ", "O "), ("N", "C", "C", "O"), coords):
            lines.append(
                f"ATOM  {serial:5d}  {atom_name:<3s} {res3:>3s} A{i + 1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfactor:6.2f}           {elem}\n"
            )
            serial += 1
    lines.append("END\n")
    return "".join(lines).encode("utf-8")


# --------------------------------------------------------------------------- #
# 1. Constant-Free Prequential / Online MDL Codelength & Direct M_full Tests
# --------------------------------------------------------------------------- #


def test_index_builder_stamps_the_distinct_annotated_family_count(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(20261209))
    aa_arr = np.array(list(AA20))
    mega_root = tmp_path / "megacorpus"

    # Track A base: 3 distinct non-zero families (CATH:1.10.10.10, CATH:2.40.50.140, PF:PF00001) + unannotated "" (0)
    # Plus 1 struct3d-only family (CATH:3.30.70.100) -> union = 4 distinct non-zero families!
    seq_fams = ["CATH:1.10.10.10", "CATH:2.40.50.140", "PF:PF00001", ""]
    seq_rows: list[tuple[np.ndarray, int, int]] = []
    kept_seq_0 = ""
    for i in range(8):
        sq = "".join(aa_arr[rng.integers(0, 20, size=56 + i)].tolist())
        if i == 0:
            kept_seq_0 = sq
        tok = encode_aa20_bytes(sq)
        assert tok is not None
        seq_rows.append((tok, family_str_to_uint32(seq_fams[i % len(seq_fams)]), seq_hash64(sq)))

    write_sequence_megacorpus_shard(
        mega_root / SEQ_BASE_DIRNAME / "seq_part00_shard0000",
        seq_rows,
        shard_id="seq_part00_shard0000",
        decontamination_shields=_make_valid_shields(include_l3=False),
        min_free_gib=0.01,
        forbid_root_overlay=False,
    )

    s3d_sq = "".join(aa_arr[rng.integers(0, 20, size=60)].tolist())
    cand_3d = parse_ncaco_pdb_bytes(
        _make_helical_pdb(s3d_sq),
        record_id="AFDB_S3D_0",
        min_plddt=75.0,
        family_str="CATH:3.30.70.100",
    )
    assert cand_3d is not None
    write_struct3d_megacorpus_shard(
        mega_root / STRUCT3D_BASE_DIRNAME / "struct3d_part00_shard0000",
        [(cand_3d, np.zeros(len(s3d_sq), dtype=np.uint8))],
        shard_id="struct3d_part00_shard0000",
        decontamination_shields=_make_valid_shields(include_l3=True),
        min_free_gib=0.01,
        forbid_root_overlay=False,
    )

    # Track B complement shard: 1 duplicate sequence (carrying CATH:8.88.88.88, MUST BE DROPPED by dedup!)
    # and 1 genuinely new sequence (carrying CATH:9.90.90.10) -> Track B union = 4 + 1 = 5!
    tok_dup = encode_aa20_bytes(kept_seq_0)
    sq_new = "".join(aa_arr[rng.integers(0, 20, size=64)].tolist())
    tok_new = encode_aa20_bytes(sq_new)
    assert tok_dup is not None and tok_new is not None
    comp_dir = mega_root / SEQ_COMPLEMENT_DIRNAME / "seq_open_comp_part00_shard0000"
    write_sequence_megacorpus_shard(
        comp_dir,
        [
            (tok_dup, family_str_to_uint32("CATH:8.88.88.88"), seq_hash64(kept_seq_0)),
            (tok_new, family_str_to_uint32("CATH:9.90.90.10"), seq_hash64(sq_new)),
        ],
        shard_id="seq_open_comp_part00_shard0000",
        decontamination_shields={"holdout_sha256.bin": {"size_bytes": 64, "sha256": "a" * 64}},
        min_free_gib=0.01,
        forbid_root_overlay=False,
    )
    cm_p = comp_dir / "shard_manifest.json"
    cm_doc = json.loads(cm_p.read_text(encoding="utf-8"))
    cm_doc["corpus_track"] = CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT
    write_json_with_sha256(cm_p, cm_doc)

    # The raw library index carries no family count
    raw_ta_doc = build_track_a_zero_leakage_index(mega_root, verify_binary_sha256=True)
    assert "n_distinct_annotated_families" not in raw_ta_doc["composition"]

    # The index builder CLI stamps the exact count into the composition and seals the digest
    rc = build_dual_track_index_cli(
        [
            "--megacorpus-root",
            str(mega_root),
            "--skip-bifurcation-plan",
            "--min-free-gib",
            "0.01",
            "--allow-root-overlay",
        ]
    )
    assert rc == 0
    ta_loaded = DualTrackCorpusIndex.load(mega_root / TRACK_A_DEFAULT_INDEX_FILENAME, megacorpus_root=mega_root)
    tb_loaded = DualTrackCorpusIndex.load(mega_root / TRACK_B_DEFAULT_INDEX_FILENAME, megacorpus_root=mega_root)
    assert ta_loaded.payload["composition"]["n_distinct_annotated_families"] == 4
    # Duplicate sequence carrying CATH:8.88.88.88 was dropped by dedup, so Track B has 5 (not 6!)
    assert tb_loaded.payload["composition"]["n_distinct_annotated_families"] == 5
