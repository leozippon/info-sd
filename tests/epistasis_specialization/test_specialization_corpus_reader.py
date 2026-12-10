"""CPU tests for the specialization corpus reader: one sealed index, one shard plan, one dataset class."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.build_panmodal_zero_leakage_corpus import (  # noqa: E402
    _make_synthetic_helical_pdb_text,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.epistasis_specialization import (  # noqa: E402
    EpistasisRunSpec,
    open_specialization_corpus,
    run_epistasis_training,
)
from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    DualTrackCorpusIndex,
    SEQ_BASE_DIRNAME,
    STRUCT3D_BASE_DIRNAME,
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    build_track_a_zero_leakage_index,
)
from src.infosd.panmodal_arena.epoch_shard_plan import SAMPLING_COMPONENTS, plan_epoch_shards  # noqa: E402
from src.infosd.panmodal_arena.megacorpus import (  # noqa: E402
    decode_tokens_u8,
    encode_aa20_bytes,
    parse_ncaco_pdb_bytes,
    seq_hash64,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
)
from src.infosd.panmodal_arena.spec import build_toy_arena_spec  # noqa: E402
from tests.panmodal_arena.test_dual_track_index import _make_valid_shields_dict, _rand_seq  # noqa: E402

RESIDENT_PLAN: dict[str, object] = {"staged_tokens": {name: None for name in SAMPLING_COMPONENTS}}
# Two cluster-less shards hold ~100 tokens each, so a 50-token budget stages exactly one of them.
ROTATING_PLAN: dict[str, object] = {
    "staged_tokens": {**{name: None for name in SAMPLING_COMPONENTS}, "cluster_less": 50}
}


def _tiny_megacorpus(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    """A three-shard sequence corpus plus two 3D shards, sealed into a Track A index with a `.sha256` sidecar."""
    rng = np.random.default_rng(20261210)
    root = tmp_path / "megacorpus"
    seqs = [_rand_seq(rng, 48 + 3 * i) for i in range(6)]

    def _rec(sq: str, fam: int) -> tuple:
        tok = encode_aa20_bytes(sq)
        assert tok is not None
        return (tok, fam, seq_hash64(sq))

    for name, rows, tag in (
        ("annotated", [_rec(seqs[0], 3), _rec(seqs[1], 4)], "uniref90"),
        ("dark_one", [_rec(seqs[2], 0), _rec(seqs[3], 0)], "jgi_gem"),
        ("dark_two", [_rec(seqs[4], 0), _rec(seqs[5], 0)], "jgi_gem"),
    ):
        write_sequence_megacorpus_shard(
            root / SEQ_BASE_DIRNAME / name,
            rows,
            shard_id=name,
            source_tag=tag,
            decontamination_shields=_make_valid_shields_dict(include_l3=False),
            min_free_gib=0.05,
            forbid_root_overlay=False,
        )
    for name in ("fold_a", "fold_b"):
        sq = _rand_seq(rng, 56)
        chain = parse_ncaco_pdb_bytes(
            _make_synthetic_helical_pdb_text(sq, bfactor=88.0).encode(), record_id=name, min_plddt=0.0
        )
        assert chain is not None
        write_struct3d_megacorpus_shard(
            root / STRUCT3D_BASE_DIRNAME / name,
            [(chain, np.zeros(len(sq), dtype=np.uint8))],
            shard_id=name,
            source_tag="afdb50",
            decontamination_shields=_make_valid_shields_dict(include_l3=True),
            min_free_gib=0.05,
            forbid_root_overlay=False,
        )

    doc = build_track_a_zero_leakage_index(root, verify_binary_sha256=True)
    index_path = root / TRACK_A_DEFAULT_INDEX_FILENAME
    write_json_with_sha256(index_path, doc)
    return root, index_path, seqs


def test_reader_returns_the_shards_the_shared_epoch_plan_names(tmp_path: Path) -> None:
    """The reader's view is exactly `plan_epoch_shards` over the sealed index, for resident and rotating plans."""
    root, index_path, seqs = _tiny_megacorpus(tmp_path)
    sealed = DualTrackCorpusIndex.load(index_path, megacorpus_root=root)

    corpus = open_specialization_corpus(
        index_path, megacorpus_root=root, seed=7, epoch=0, epoch_plan=RESIDENT_PLAN
    )
    assert corpus.dataset.track_id == TRACK_A_ID
    assert corpus.dataset.n_seq_items == 6 and corpus.dataset.n_3d_items == 2
    assert {decode_tokens_u8(corpus.dataset[i]["tokens"]) for i in range(corpus.dataset.n_seq_items)} == set(seqs)
    assert corpus.item_ids == [0, 1, 2, 3, 4, 5, -1, -2]
    prov = corpus.provenance()
    assert prov["index_sha256"] == sealed.index_sha256 and len(prov["index_sha256"]) == 64
    assert prov["n_seq_shards"] == 3 and prov["n_struct3d_shards"] == 2
    assert prov["seq_tokens"] == sum(len(s) for s in seqs)

    # A rotating component stages a strict subset: the reader must open that subset and nothing else.
    for epoch in (0, 1):
        expected = plan_epoch_shards(sealed.payload, sealed.index_sha256, 7, epoch, ROTATING_PLAN)
        view = open_specialization_corpus(
            index_path, megacorpus_root=root, seed=7, epoch=epoch, epoch_plan=ROTATING_PLAN
        )
        assert view.shard_plan["plan_sha256"] == expected["plan_sha256"]
        assert [str(e["rel_path"]) for e in view.dataset.index.seq_shards] == expected["seq_shards"]
        assert [str(e["rel_path"]) for e in view.dataset.index.struct3d_shards] == expected["struct3d_shards"]
        assert view.dataset.n_seq_items == 4  # the annotated shard plus one of the two cluster-less shards

    staged_names = {
        tuple(
            str(e["rel_path"])
            for e in open_specialization_corpus(
                index_path, megacorpus_root=root, seed=7, epoch=ep, epoch_plan=ROTATING_PLAN
            ).dataset.index.seq_shards
        )
        for ep in (0, 1)
    }
    assert len(staged_names) == 2  # the two epochs rotate over the cluster-less pool

    incomplete = {"staged_tokens": {"annotated_family": None}}
    with pytest.raises(ValueError, match="staged_tokens needs exactly the components"):
        open_specialization_corpus(index_path, megacorpus_root=root, seed=7, epoch=0, epoch_plan=incomplete)
    with pytest.raises(TypeError, match="epoch_plan"):
        open_specialization_corpus(index_path, megacorpus_root=root, seed=7, epoch=0, epoch_plan=None)  # type: ignore[arg-type]


def test_corpus_pool_trains_from_the_index_and_records_it_in_the_receipt(tmp_path: Path) -> None:
    """`pool_type='panmodal_corpus'` draws its batches from the reader's view and needs no other data path."""
    root, index_path, _ = _tiny_megacorpus(tmp_path)
    corpus = open_specialization_corpus(
        index_path, megacorpus_root=root, seed=11, epoch=0, epoch_plan=RESIDENT_PLAN
    )
    spec = EpistasisRunSpec(
        run_id="corpus_pool_reader_smoke",
        pool_type="panmodal_corpus",
        model_spec=build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128),
        epochs=1,
        milestone_epochs=(),
        global_batch_size=4,
        micro_batch_size=2,
        precision="fp32",
        seed=11,
    )
    assert spec.milestone_epochs == ()

    with pytest.raises(ValueError, match="requires `corpus`"):
        run_epistasis_training(spec, output_dir=tmp_path / "no_corpus")

    receipt = run_epistasis_training(spec, output_dir=tmp_path / "out", corpus=corpus, device="cpu")
    assert receipt["status"] == "complete" and receipt["global_step"] >= 1
    assert receipt["corpus_provenance"]["plan_sha256"] == corpus.shard_plan["plan_sha256"]
    assert receipt["corpus_provenance"]["index_name"] == TRACK_A_DEFAULT_INDEX_FILENAME
    assert receipt["n_train_sequences"] == 8  # six sequences and two 3D chains, in the dataset's own id space
