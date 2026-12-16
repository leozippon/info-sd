"""CPU unit & end-to-end integration tests for WSD 75% fork retention, Dual-Track Flagship trainer, and Eq. (4) sizing."""
from __future__ import annotations

from dataclasses import replace as dc_replace
import gzip
import json
import os
from pathlib import Path
import shutil
import signal
import sys
from typing import Any

# Strictly CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.panmodal_arena.build_panmodal_zero_leakage_corpus import (  # noqa: E402
    _make_synthetic_helical_pdb_text,
    save_fast_packed_split_npz,
)
from scripts.panmodal_arena.run_panmodal_flagship import (  # noqa: E402
    build_flagship_config_from_args,
    build_parser as build_flagship_parser,
    main as run_flagship_cli,
)
from scripts.panmodal_arena.run_panmodal_arena import (  # noqa: E402
    main as run_arena_cli,
    write_arena_queue_json,
)
from src.infosd.panmodal_arena.dual_track_index import (  # noqa: E402
    CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT,
    SEQ_BASE_DIRNAME,
    SEQ_COMPLEMENT_DIRNAME,
    STRUCT3D_BASE_DIRNAME,
    STRUCT3D_COMPLEMENT_DIRNAME,
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    TRACK_B_ID,
    DualTrackCorpusIndex,
    IndexedPanModalDataset,
    Stage3BifurcationSpec,
    build_stage3_dual_track_indices,
    build_wsd_bifurcation_plan,
    load_verified_wsd_bifurcation_fork_checkpoint,
    save_atomic_wsd_bifurcation_fork_checkpoint,
)
from src.infosd.panmodal_arena.megacorpus import (  # noqa: E402
    PanModalMegacorpusDataset,
    StratifiedPanModalMegacorpusSampler,
    encode_aa20_bytes,
    family_str_to_uint32,
    parse_ncaco_pdb_bytes,
    partition_items_into_packed_bins,
    seq_hash64,
    shannon_entropy_bits_fast,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
)
from src.infosd.panmodal_arena.models import PanModalArenaModel  # noqa: E402
from src.infosd.panmodal_arena.spec import (  # noqa: E402
    ARENA_CHECKPOINT_SCHEMA,
    MASK_AA_ID,
    ONLINE_DELTA_CAL_GUARDRAIL,
    PAD_AA_ID,
    ArenaRunSpec,
    build_toy_arena_spec,
)
from src.infosd.panmodal_arena.epoch_shard_plan import EPOCH_BOUNDARY_FILENAME, plan_epoch_shards  # noqa: E402
from src.infosd.panmodal_arena.flagship import (  # noqa: E402
    OPERATOR_STOP_FILENAME,
    FLAGSHIP_TRACK_A_SUMMARY_SCHEMA,
    FLAGSHIP_TRACK_B_SUMMARY_SCHEMA,
    WSD_OPERATOR_TRIGGER_FILENAME,
    FlagshipConfig,
    evaluate_flagship_realized_token_lr_multiplier,
    execute_flagship_run,
    least_squares_slope,
    open_ended_cooldown_tokens,
    read_checkpoint_epoch,
    resolve_flagship_paths,
)
from src.infosd.panmodal_arena.prequential_demand import read_step_log, step_log_segment_path  # noqa: E402
import src.infosd.panmodal_arena.dual_track_index as dual_track_index_mod  # noqa: E402
import src.infosd.panmodal_arena.flagship as flagship_mod  # noqa: E402
import src.infosd.panmodal_arena.training as panmodal_training_mod  # noqa: E402
from src.infosd.panmodal_arena.training import (  # noqa: E402
    _atomic_write_sha256_sidecar,
    _is_verified_file_with_sha256,
    _extract_packed_3d_document_tensors,
    atomic_torch_save_streaming_sha256,
    compute_arena_training_loss,
    execute_arena_run,
    is_arena_run_done,
)
from src.infosd.core.io import write_json_with_sha256  # noqa: E402
from src.infosd.provenance import canonical_config_snapshot_and_sha256  # noqa: E402
from src.infosd.supply_demand.corpus import (  # noqa: E402
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    sha256_file,
)
from src.infosd.supply_demand.spec import AA20  # noqa: E402
from src.infosd.supply_demand.training import DistributedContext, setup_distributed  # noqa: E402

torch.set_num_threads(2)


def _rand_seq(rng: np.random.Generator, length: int) -> str:
    aa_arr = np.array(list(AA20))
    while True:
        sq = "".join(aa_arr[rng.integers(0, 20, size=length)].tolist())
        if shannon_entropy_bits_fast(sq) >= 3.2:
            return sq


def _make_valid_shields_dict(*, include_l3: bool = True) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {
        "holdout_sha256.bin": {"size_bytes": 64, "sha256": "a" * 64},
        "strict_30.dmnd": {"size_bytes": 4096, "sha256": "b" * 64},
        "homolog_50.dmnd": {"size_bytes": 4096, "sha256": "c" * 64},
    }
    if include_l3:
        out["foldseek_target_unseen_map.json"] = {"size_bytes": 128, "sha256": "d" * 64}
        out["foldseek_target_db/shield_db"] = {"size_bytes": 8192, "sha256": "e" * 64}
        out["foldseek_target_db/shield_db.index"] = {"size_bytes": 64, "sha256": "f" * 64}
    return out


def _stamp_complement_track(shard_dir: Path) -> None:
    m_path = shard_dir / "shard_manifest.json"
    doc = json.loads(m_path.read_text(encoding="utf-8"))
    doc["corpus_track"] = CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT
    write_json_with_sha256(m_path, doc)


def _build_mini_pure_random_pool(pool_dir: Path, *, n_seqs: int = 32, seq_len: int = 256) -> Path:
    pr_dir = pool_dir / "pure_random_multitrack"
    pr_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(20261208))
    np.save(pr_dir / "sequences.npy", rng.integers(0, 20, size=(n_seqs, seq_len), dtype=np.uint8))
    np.save(pr_dir / "z1.npy", rng.integers(0, 20, size=(n_seqs, seq_len), dtype=np.uint8))
    np.save(pr_dir / "z2.npy", rng.integers(0, 20, size=(n_seqs, seq_len), dtype=np.uint8))
    np.save(pr_dir / "x_cont.npy", rng.normal(0.0, 1.0, size=(n_seqs, seq_len, 6)).astype(np.float16))
    (pr_dir / "manifest.json").write_text(
        json.dumps({"n_sequences": n_seqs, "seq_len": seq_len}),
        encoding="utf-8",
    )
    return pool_dir


def _build_mini_natural_bundle(bundle_dir: Path, *, arm_id: str = "M2000") -> Path:
    """Create a compact zero-leakage `NaturalBundle` with 3-tier splits, 4 3D domains, and MegaScale WTs."""
    rng = np.random.Generator(np.random.PCG64(990011))
    splits_dir = bundle_dir / "splits"
    bench_dir = bundle_dir / "benchmarks"
    splits_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    def _mk_recs(prefix: str, cath_hs: list[str], lengths: list[int]) -> list[AnnotatedSequence]:
        out: list[AnnotatedSequence] = []
        for idx, (ch, ln) in enumerate(zip(cath_hs, lengths)):
            ct = ".".join(ch.split(".")[:3])
            out.append(
                AnnotatedSequence(
                    seq_id=f"{prefix}_{idx:03d}",
                    sequence=_rand_seq(rng, ln),
                    cath_h=ch,
                    cath_t=ct,
                )
            )
        return out

    seen_fams = ["1.10.10.10", "1.10.10.10", "2.40.50.140", "2.40.50.140", "3.20.20.80", "3.20.20.80", "3.40.50.300", "3.40.50.300"]
    unseen_fams = ["1.20.120.10", "2.60.40.10", "3.30.70.100", "3.90.1150.10"]

    tr_recs = _mk_recs("tr", seen_fams, [56, 60, 58, 62, 54, 64, 56, 60])
    sub_recs = tr_recs[:4]
    hom_recs = _mk_recs("hom", seen_fams[:4], [58, 60, 56, 62])
    uf_recs = _mk_recs("uf", unseen_fams, [56, 60, 58, 62])

    save_fast_packed_split_npz(splits_dir / f"train_{arm_id}.npz", tr_recs)
    save_fast_packed_split_npz(splits_dir / f"eval_train_sub_{arm_id}.npz", sub_recs)
    save_fast_packed_split_npz(splits_dir / f"eval_unseen_homolog_{arm_id}.npz", hom_recs)
    save_fast_packed_split_npz(splits_dir / f"eval_unseen_fold_{arm_id}.npz", uf_recs)
    save_fast_packed_split_npz(splits_dir / "eval_unseen_fold.npz", uf_recs)

    # 4 held-out unseen-fold 3D domains for contact, burial R^2 (75/25 split), and b_ext_3d_cal
    dom_entries: list[dict[str, Any]] = []
    dom_npz: dict[str, np.ndarray] = {}
    for d_i in range(4):
        ln = 56
        sq = _rand_seq(rng, ln)
        t_grid = np.linspace(0.0, 6.0 * np.pi, ln, dtype=np.float32)
        # Compact folded hairpin/helix so |i-j| >= 24 contacts (< 8.0 A) exist
        z_fold = np.minimum(t_grid, 6.0 * np.pi - t_grid) * 0.45
        cb = np.stack(
            [
                3.2 * np.cos(t_grid) + rng.normal(0.0, 0.15, size=ln),
                3.2 * np.sin(t_grid) + rng.normal(0.0, 0.15, size=ln),
                z_fold,
            ],
            axis=-1,
        ).astype(np.float32)
        msk = np.ones(ln, dtype=np.bool_)
        dom_id = f"DOM{d_i:02d}"
        dom_npz[f"cb_{dom_id}"] = cb
        dom_npz[f"mask_{dom_id}"] = msk
        dom_entries.append(
            {
                "domain_id": dom_id,
                "sequence": sq,
                "length": ln,
                "cath_superfamily": unseen_fams[d_i],
                "cath_topology": ".".join(unseen_fams[d_i].split(".")[:3]),
                "mean_plddt": 91.0,
            }
        )
    np.savez_compressed(bench_dir / "unseen_fold_contacts.npz", **dom_npz)
    write_json_with_sha256(
        bench_dir / "unseen_fold_contacts_meta.json",
        {"schema": "stage2_unseen_fold_contacts", "n_domains": len(dom_entries), "domains": dom_entries},
    )

    # Compact MegaScale WT stability panel covering seen_pool_natural, unseen_fold_natural, de_novo_design
    ms_domains: list[dict[str, Any]] = []
    for w_i, stratum in enumerate(("seen_pool_natural", "unseen_fold_natural", "de_novo_design")):
        wt_sq = _rand_seq(rng, 52)
        vars_list = []
        for pos0 in (4, 12, 20, 28, 36):
            w_aa = wt_sq[pos0]
            m_aa = AA20[(AA20.index(w_aa) + 3) % 20]
            vars_list.append([pos0, w_aa, m_aa, float(rng.normal(0.0, 1.0))])
        ms_domains.append(
            {
                "wt_name": f"ms_wt_{w_i}",
                "wildtype": wt_sq,
                "stratum": stratum,
                "cath_h": unseen_fams[w_i],
                "variants": vars_list,
            }
        )
    with gzip.open(bench_dir / "megascale_ddg.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"domains": ms_domains}, fh)

    write_json_with_sha256(
        bundle_dir / "bundle_manifest.json",
        {
            "schema": BUNDLE_SCHEMA,
            "arms": {arm_id: {"target_families": 2000, "realized_families": 4}},
        },
    )
    return bundle_dir


def _build_toy_dual_track_megacorpus(root: Path) -> dict[str, dict[str, Any]]:
    """Build sealed Track A base shards + Track B complement shards and write both dual-track indices."""
    rng = np.random.Generator(np.random.PCG64(777123))
    fams = ["CATH:1.10.10.10", "CATH:2.40.50.140", "PF:PF00001", ""]

    base_seq_rows: list[tuple[np.ndarray, int, int]] = []
    for i in range(16):
        sq = _rand_seq(rng, 54 + (i % 4) * 4)
        tok = encode_aa20_bytes(sq)
        assert tok is not None
        base_seq_rows.append((tok, family_str_to_uint32(fams[i % len(fams)]), seq_hash64(sq)))

    write_sequence_megacorpus_shard(
        root / SEQ_BASE_DIRNAME / "seq_part00_shard0000",
        base_seq_rows,
        shard_id="seq_part00_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=False),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    base_3d_rows: list[tuple[Any, np.ndarray]] = []
    for i in range(8):
        sq = _rand_seq(rng, 56 + (i % 3) * 4)
        cand = parse_ncaco_pdb_bytes(
            _make_synthetic_helical_pdb_text(sq, bfactor=90.0).encode("utf-8"),
            record_id=f"AFDB_BASE_{i:02d}",
            min_plddt=75.0,
            family_str=fams[i % 3],
        )
        assert cand is not None
        base_3d_rows.append((cand, np.zeros(len(sq), dtype=np.uint8)))

    write_struct3d_megacorpus_shard(
        root / STRUCT3D_BASE_DIRNAME / "struct3d_part00_shard0000",
        base_3d_rows,
        shard_id="struct3d_part00_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=True),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    # Track B complement shards (L1-shielded homologous expansion)
    comp_seq_rows: list[tuple[np.ndarray, int, int]] = []
    for i in range(8):
        sq = _rand_seq(rng, 58 + (i % 3) * 4)
        tok = encode_aa20_bytes(sq)
        assert tok is not None
        comp_seq_rows.append((tok, family_str_to_uint32("CATH:9.90.90.10"), seq_hash64(sq)))

    comp_seq_dir = root / SEQ_COMPLEMENT_DIRNAME / "seq_open_comp_part00_shard0000"
    write_sequence_megacorpus_shard(
        comp_seq_dir,
        comp_seq_rows,
        shard_id="seq_open_comp_part00_shard0000",
        decontamination_shields={"holdout_sha256.bin": {"size_bytes": 64, "sha256": "a" * 64}},
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    _stamp_complement_track(comp_seq_dir)

    comp_3d_rows: list[tuple[Any, np.ndarray]] = []
    for i in range(4):
        sq = _rand_seq(rng, 60)
        cand = parse_ncaco_pdb_bytes(
            _make_synthetic_helical_pdb_text(sq, bfactor=89.0).encode("utf-8"),
            record_id=f"AFDB_COMP_{i:02d}",
            min_plddt=75.0,
            family_str="CATH:9.90.90.10",
        )
        assert cand is not None
        comp_3d_rows.append((cand, np.zeros(len(sq), dtype=np.uint8)))

    comp_3d_dir = root / STRUCT3D_COMPLEMENT_DIRNAME / "struct3d_open_comp_part00_shard0000"
    write_struct3d_megacorpus_shard(
        comp_3d_dir,
        comp_3d_rows,
        shard_id="struct3d_open_comp_part00_shard0000",
        decontamination_shields={"holdout_sha256.bin": {"size_bytes": 64, "sha256": "a" * 64}},
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )
    _stamp_complement_track(comp_3d_dir)

    return build_stage3_dual_track_indices(
        root,
        output_dir=root,
        verify_binary_sha256=True,
        require_nonempty_complement=True,
    )


# --------------------------------------------------------------------------- #
# 1. Arena WSD 75% Fork Checkpoint Retention, SHA-256 Invariance, & SIGTERM
# --------------------------------------------------------------------------- #


def test_execute_arena_run_wsd_fork_retention_sha256_invariance_and_sigterm(tmp_path: Path) -> None:
    pool_dir = _build_mini_pure_random_pool(tmp_path / "pools", n_seqs=16, seq_len=256)
    toy_model_spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=256)

    # 8 epochs * (16 / 4 = 4 steps/epoch) = 32 total_steps -> warmup=20, cooldown=6 (plateau [20..26]),
    # 75% fork step == 24 (epoch 6 boundary, strictly inside constant-peak-LR plateau: lr_scale == 1.0!)
    run_spec = ArenaRunSpec(
        run_id="toy_wsd_fork_check",
        pool_type="pure_random",
        model_spec=toy_model_spec,
        objective="mlm_15",
        epochs=8,
        milestone_epochs=(4, 8),
        global_batch_size=4,
        micro_batch_size=4,
        lr_schedule="wsd",
        cooldown_fraction=0.20,
        precision="fp32",
        pure_random_n_sequences=16,
        max_eval_sequences=16,
        seed=20261208,
    )
    expected_keys = {
        "run_id",
        "pool_type",
        "model_spec",
        "objective",
        "two_stage_mlm_fraction",
        "epochs",
        "milestone_epochs",
        "global_batch_size",
        "micro_batch_size",
        "optimizer",
        "muon_lr",
        "weight_decay",
        "engram_weight_decay",
        "lr_schedule",
        "cooldown_fraction",
        "precision",
        "seed",
        "capacity_ratio",
        "pure_random_mode",
        "pure_random_n_sequences",
        "d_tokens",
        "m_families",
        "max_eval_sequences",
        "natural_arm_id",
        "extra_tags",
    }
    assert set(run_spec.to_dict().keys()) == expected_keys
    _, expected_cfg_sha = canonical_config_snapshot_and_sha256(run_spec)

    ctx = setup_distributed(device="cpu")
    out_dir = tmp_path / "arena_out"

    # Reject out-of-window WSD plateau fraction
    with pytest.raises(ValueError, match="0.70, 0.80"):
        execute_arena_run(
            run_spec,
            output_dir=out_dir,
            pool_dir=pool_dir,
            ctx=ctx,
            save_wsd_plateau_checkpoint=True,
            wsd_plateau_fraction=0.65,
        )

    # First run with `save_wsd_plateau_checkpoint=False`
    rec_no_fork = execute_arena_run(
        run_spec,
        output_dir=out_dir,
        pool_dir=pool_dir,
        ctx=ctx,
        keep_checkpoint=False,
        save_wsd_plateau_checkpoint=False,
    )
    assert rec_no_fork["config_sha256"] == expected_cfg_sha
    wsd_fork_p = out_dir / "checkpoints" / f"{run_spec.run_id}.wsd_fork.pt"
    wsd_fork_sha_p = Path(f"{wsd_fork_p}.sha256")
    rolling_ckpt_p = out_dir / "checkpoints" / f"{run_spec.run_id}.ckpt.pt"
    assert not wsd_fork_p.exists()
    assert not rolling_ckpt_p.exists()

    # Re-invoking under the SAME `run_id` with `save_wsd_plateau_checkpoint=True` & `keep_checkpoint=False`
    # MUST re-materialize `.wsd_fork.pt` (+ `.sha256`), preserve identical `config_sha256`, and survive `keep_checkpoint=False`!
    rec_with_fork = execute_arena_run(
        run_spec,
        output_dir=out_dir,
        pool_dir=pool_dir,
        ctx=ctx,
        keep_checkpoint=False,
        save_wsd_plateau_checkpoint=True,
        wsd_plateau_fraction=0.75,
    )
    assert rec_with_fork["config_sha256"] == rec_no_fork["config_sha256"] == expected_cfg_sha
    assert not rolling_ckpt_p.exists()
    assert wsd_fork_p.is_file() and wsd_fork_sha_p.is_file()
    sha_tokens = wsd_fork_sha_p.read_text(encoding="utf-8").strip().split()
    assert sha_tokens[0] == sha256_file(wsd_fork_p)
    assert sha_tokens[1] == wsd_fork_p.name

    fork_ckpt = torch.load(wsd_fork_p, map_location="cpu", weights_only=False)
    assert fork_ckpt["schema"] == ARENA_CHECKPOINT_SCHEMA
    assert fork_ckpt["checkpoint_kind"] == "wsd_plateau_fork"
    assert fork_ckpt["wsd_plateau_fraction"] == pytest.approx(0.75)
    assert fork_ckpt["global_step"] == 24
    assert fork_ckpt["completed_epoch"] == 6
    assert fork_ckpt["lr_scale_at_fork"] == pytest.approx(1.0)
    assert fork_ckpt["config_sha256"] == expected_cfg_sha

    # Verify `init_from_checkpoint=wsd_fork_p` loads fork weights cleanly into a fresh downstream run
    downstream_spec = ArenaRunSpec(
        run_id="toy_init_from_wsd_fork",
        pool_type="pure_random",
        model_spec=toy_model_spec,
        objective="mlm_15",
        epochs=1,
        milestone_epochs=(1,),
        global_batch_size=4,
        micro_batch_size=4,
        precision="fp32",
        pure_random_n_sequences=16,
        max_eval_sequences=16,
        seed=20261208,
    )
    rec_init = execute_arena_run(
        downstream_spec,
        output_dir=out_dir,
        pool_dir=pool_dir,
        ctx=ctx,
        init_from_checkpoint=wsd_fork_p,
    )
    assert rec_init["status"] == "complete"

    # Verify CLI forwarding (`--save-wsd-plateau-checkpoint --wsd-plateau-fraction 0.75`) in `run_panmodal_arena.py`
    cli_out = tmp_path / "cli_arena_out"
    cli_queue = tmp_path / "cli_queue.json"
    cli_spec = ArenaRunSpec(
        run_id="cli_wsd_fork_run",
        pool_type="pure_random",
        model_spec=toy_model_spec,
        objective="mlm_15",
        epochs=4,
        milestone_epochs=(4,),
        global_batch_size=4,
        micro_batch_size=4,
        precision="fp32",
        pure_random_n_sequences=16,
        max_eval_sequences=16,
        seed=20261208,
    )
    write_arena_queue_json(cli_queue, [cli_spec], description="CLI WSD fork test queue")
    rc_cli = run_arena_cli(
        [
            "--queue-json",
            str(cli_queue),
            "--run-id",
            "cli_wsd_fork_run",
            "--output-dir",
            str(cli_out),
            "--pool-dir",
            str(pool_dir),
            "--device",
            "cpu",
            "--single-gpu",
            "--save-wsd-plateau-checkpoint",
            "--wsd-plateau-fraction",
            "0.75",
        ]
    )
    assert rc_cli == 0
    assert (cli_out / "checkpoints" / "cli_wsd_fork_run.wsd_fork.pt").is_file()
    assert (cli_out / "checkpoints" / "cli_wsd_fork_run.wsd_fork.pt.sha256").is_file()
    assert not (cli_out / "checkpoints" / "cli_wsd_fork_run.ckpt.pt").exists()

    # Verify POSIX `SIGTERM` saves atomic `.ckpt.pt` (+ `.sha256`), restores original handler, & raises SystemExit(143)
    sig_out = tmp_path / "sigterm_arena_out"
    sig_spec = ArenaRunSpec(
        run_id="sigterm_spot_test",
        pool_type="pure_random",
        model_spec=toy_model_spec,
        objective="mlm_15",
        epochs=4,
        milestone_epochs=(2, 4),
        global_batch_size=4,
        micro_batch_size=4,
        precision="fp32",
        pure_random_n_sequences=16,
        max_eval_sequences=16,
        seed=20261208,
    )
    orig_handler = signal.getsignal(signal.SIGTERM)
    step_counter = {"count": 0}
    orig_forward = PanModalArenaModel.forward

    def _forward_trigger_sigterm(self: PanModalArenaModel, *args: Any, **kwargs: Any) -> Any:
        res = orig_forward(self, *args, **kwargs)
        if self.training:
            step_counter["count"] += 1
            if step_counter["count"] == 6:
                signal.raise_signal(signal.SIGTERM)
        return res

    PanModalArenaModel.forward = _forward_trigger_sigterm  # type: ignore[method-assign]
    try:
        with pytest.raises(SystemExit) as exc_info:
            execute_arena_run(
                sig_spec,
                output_dir=sig_out,
                pool_dir=pool_dir,
                ctx=ctx,
                save_wsd_plateau_checkpoint=True,
                wsd_plateau_fraction=0.75,
            )
        assert exc_info.value.code == 143
    finally:
        PanModalArenaModel.forward = orig_forward  # type: ignore[method-assign]

    assert signal.getsignal(signal.SIGTERM) == orig_handler
    sig_ckpt_p = sig_out / "checkpoints" / "sigterm_spot_test.ckpt.pt"
    assert sig_ckpt_p.is_file() and Path(f"{sig_ckpt_p}.sha256").is_file()
    saved_sig = torch.load(sig_ckpt_p, map_location="cpu", weights_only=False)
    assert saved_sig["global_step"] == 5  # 5 completed optimizer steps before step 6 forward triggered SIGTERM

    # Resume cleanly after SIGTERM -> hits step 12 WSD fork & completes step 16!
    resumed_rec = execute_arena_run(
        sig_spec,
        output_dir=sig_out,
        pool_dir=pool_dir,
        ctx=ctx,
        keep_checkpoint=False,
        save_wsd_plateau_checkpoint=True,
        wsd_plateau_fraction=0.75,
    )
    assert resumed_rec["status"] == "complete"
    assert resumed_rec["training_geometry"]["total_steps"] == 16
    assert (sig_out / "checkpoints" / "sigterm_spot_test.wsd_fork.pt").is_file()


def test_kept_checkpoint_counts_as_done_only_at_final_step_and_partial_one_resumes(tmp_path: Path) -> None:
    """A sealed receipt plus a partial rolling `.ckpt.pt` must resume to `total_steps`, never count as done."""
    pool_dir = _build_mini_pure_random_pool(tmp_path / "pools", n_seqs=16, seq_len=256)
    run_spec = ArenaRunSpec(
        run_id="toy_kept_ckpt_completion",
        pool_type="pure_random",
        model_spec=build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=256),
        objective="mlm_15",
        epochs=2,
        milestone_epochs=(2,),
        global_batch_size=4,
        micro_batch_size=4,
        precision="fp32",
        pure_random_n_sequences=16,
        max_eval_sequences=16,
        seed=20261208,
    )
    _, cfg_sha = canonical_config_snapshot_and_sha256(run_spec)
    ctx = setup_distributed(device="cpu")
    out_dir = tmp_path / "arena_out"
    runs_dir = out_dir / "runs"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_p = ckpt_dir / f"{run_spec.run_id}.ckpt.pt"

    def _done(keep: bool) -> bool:
        return is_arena_run_done(
            runs_dir, ckpt_dir, run_spec.run_id, expected_config_sha256=cfg_sha, keep_checkpoint=keep
        )

    rec = execute_arena_run(run_spec, output_dir=out_dir, pool_dir=pool_dir, ctx=ctx, keep_checkpoint=True)
    total_steps = int(rec["training_geometry"]["total_steps"])
    assert total_steps == 8
    assert torch.load(ckpt_p, map_location="cpu", weights_only=False)["global_step"] == total_steps
    assert _done(keep=True)

    # Overwrite the kept checkpoint with a partial rolling one (as a same-path re-run would) after epoch 1.
    partial = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    partial.update(global_step=total_steps // 2, completed_epoch=1, completed_step_in_epoch=0)
    atomic_torch_save_streaming_sha256(ckpt_p, partial)
    receipt_p = runs_dir / f"{run_spec.run_id}.json"
    sealed_receipt_sha = sha256_file(receipt_p)
    assert _done(keep=False)
    assert not _done(keep=True)

    resumed = execute_arena_run(run_spec, output_dir=out_dir, pool_dir=pool_dir, ctx=ctx, keep_checkpoint=True)
    assert resumed["status"] == "complete"
    assert torch.load(ckpt_p, map_location="cpu", weights_only=False)["global_step"] == total_steps
    assert sha256_file(receipt_p) == sealed_receipt_sha
    assert _done(keep=True)


# --------------------------------------------------------------------------- #
# 2. End-to-End Dual-Track Flagship Lifecycle (Track A -> Preempt -> Resume -> 75% Fork -> Track B)
# --------------------------------------------------------------------------- #


def test_dual_track_flagship_lifecycle_preemption_resume_and_track_b_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mega_root = tmp_path / "megacorpus"
    idx_docs = _build_toy_dual_track_megacorpus(mega_root)
    assert idx_docs[TRACK_A_ID]["total_sequences"] == 16
    assert idx_docs[TRACK_A_ID]["total_structures_3d"] == 8
    assert idx_docs[TRACK_B_ID]["total_sequences"] == 24
    assert idx_docs[TRACK_B_ID]["total_structures_3d"] == 12

    bundle_dir = _build_mini_natural_bundle(tmp_path / "nat_bundle", arm_id="M2000")
    out_dir = tmp_path / "flagship_out"
    toy_champ = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128)

    # 20 total steps: warmup=1 (5%), bifurcation=15 (75%, lr_mult==1.0), cooldown=4 (20%, steps 17..20)
    bif_spec = Stage3BifurcationSpec(
        total_tokens=20_000,
        global_batch_tokens=1_000,
        warmup_fraction=0.05,
        bifurcation_fraction=0.75,
        cooldown_fraction=0.20,
        min_lr_ratio=0.05,
        track_b_mode="fork_from_track_a_wsd_plateau",
        global_batch_samples=4,
        seed=20261208,
    )
    cfg_a = FlagshipConfig(
        run_id="s3_5_toy_track_a_flagship",
        track=TRACK_A_ID,
        model_spec=toy_champ,
        bifurcation_spec=bif_spec,
        objective="mlm_15",
        struct_batch_ratio=0.50,
        micro_batch_size=2,
        optimizer="muon",
        precision="fp32",
        eval_every_steps=10,
        eval_arm_id="M2000",
        eval_batch_size=4,
        checkpoint_every_steps=4,
        checkpoint_interval_sec=180.0,
        seed=20261208,
    )
    ctx = setup_distributed(device="cpu")
    paths_a = resolve_flagship_paths(out_dir, track=TRACK_A_ID, run_id=cfg_a.run_id)

    # Every write of `ckpt_latest.pt` is recorded with its step: the save triggers are pinned below
    rolling_saves: list[int] = []
    save_checkpoint = flagship_mod.atomic_torch_save_streaming_sha256

    def _recording_save(path: Path, payload: Any, *args: Any, **kwargs: Any) -> str:
        if Path(path) == paths_a.latest_checkpoint_path:
            rolling_saves.append(int(payload["global_step"]))
        return save_checkpoint(path, payload, *args, **kwargs)

    monkeypatch.setattr(flagship_mod, "atomic_torch_save_streaming_sha256", _recording_save)

    # Step 1: Run first 7 steps and simulate Spot slice boundary (`stop_after_steps=7`). With the step trigger off and
    # an interval that has always elapsed, the time trigger alone saves after every step
    paused_a = execute_flagship_run(
        dc_replace(cfg_a, checkpoint_every_steps=0, checkpoint_interval_sec=1e-6),
        output_dir=out_dir,
        megacorpus_root=mega_root,
        natural_bundle_dir=bundle_dir,
        ctx=ctx,
        stop_after_steps=7,
    )
    assert paused_a["status"] == "paused"
    assert paused_a["global_step"] == 7
    assert paths_a.latest_checkpoint_path.is_file()
    assert Path(f"{paths_a.latest_checkpoint_path}.sha256").is_file()
    assert not paths_a.fork_checkpoint_path.exists()
    assert rolling_saves == [1, 2, 3, 4, 5, 6, 7]
    rolling_saves.clear()

    # Step 2: Resume from step 7 and trigger real POSIX `SIGTERM` during step 12 forward (after step 11 completes)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    fwd_seen = {"n": 0}
    orig_fwd = PanModalArenaModel.forward

    def _sigterm_mid_track_a(self: PanModalArenaModel, *args: Any, **kwargs: Any) -> Any:
        out = orig_fwd(self, *args, **kwargs)
        if self.training:
            fwd_seen["n"] += 1
            # Sequence packing packs ~1,016 real tokens/step into 1 row -> 4 forwards = 4 completed steps (7 -> 11), 5th is step 12
            if fwd_seen["n"] == 5:
                signal.raise_signal(signal.SIGTERM)
        return out

    PanModalArenaModel.forward = _sigterm_mid_track_a  # type: ignore[method-assign]
    try:
        with pytest.raises(SystemExit) as exc_sig:
            execute_flagship_run(
                cfg_a,
                output_dir=out_dir,
                megacorpus_root=mega_root,
                natural_bundle_dir=bundle_dir,
                ctx=ctx,
            )
        assert exc_sig.value.code == 143
    finally:
        PanModalArenaModel.forward = orig_fwd  # type: ignore[method-assign]

    assert signal.getsignal(signal.SIGTERM) == orig_sigterm
    ckpt_after_sig = torch.load(paths_a.latest_checkpoint_path, map_location="cpu", weights_only=False)
    assert ckpt_after_sig["global_step"] == 11
    assert len(ckpt_after_sig["milestones"]) == 1  # milestone at step 10 persisted!
    assert ckpt_after_sig["milestones"][0]["global_step"] == 10
    # Saved by the step trigger (every 4) and on SIGTERM; the evaluation at step 10 saved nothing by itself
    assert rolling_saves == [8, 11]

    # A resume that changes what the run computes is refused; one that only retunes how it is saved is the same run
    with pytest.raises(RuntimeError, match="config_sha256"):
        execute_flagship_run(
            dc_replace(cfg_a, weight_decay=cfg_a.weight_decay * 2.0),
            output_dir=out_dir,
            megacorpus_root=mega_root,
            natural_bundle_dir=bundle_dir,
            ctx=ctx,
        )
    cfg_a = dc_replace(cfg_a, checkpoint_every_steps=3, checkpoint_interval_sec=60.0, heartbeat_interval_sec=5.0)

    # Step 3: Resume Track A from step 11 -> seals `ckpt_wsd_bifurcation_fork.pt` at >=15k realized tokens -> completes >=20k realized tokens!
    summary_a = execute_flagship_run(
        cfg_a,
        output_dir=out_dir,
        megacorpus_root=mega_root,
        natural_bundle_dir=bundle_dir,
        ctx=ctx,
    )
    assert summary_a["schema"] == FLAGSHIP_TRACK_A_SUMMARY_SCHEMA
    assert summary_a["status"] == "complete"
    assert summary_a["realized_tokens_seen"] >= 20_000
    assert summary_a["training_geometry"]["realized_tokens_seen"] == summary_a["realized_tokens_seen"]
    assert summary_a["final_data_stream_cursor"]["consumed_tokens"] == summary_a["realized_tokens_seen"]
    assert summary_a["final_data_stream_cursor"]["realized_tokens_seen"] == summary_a["realized_tokens_seen"]
    final_step_a = int(summary_a["training_geometry"]["final_global_step"])
    assert summary_a["training_geometry"]["completed_branch_steps"] == final_step_a
    assert paths_a.summary_path.is_file() and Path(f"{paths_a.summary_path}.sha256").is_file()

    # One step-log segment per process; joined, they hold every step once with exact token accounting
    assert sorted(p.name for p in paths_a.step_log_dir.iterdir()) == [
        step_log_segment_path(paths_a.step_log_dir, cfg_a.run_id, s).name for s in (0, 7, 11)
    ]
    step_log = read_step_log(paths_a.step_log_dir, cfg_a.run_id)
    assert step_log.steps["global_step"].tolist() == list(range(1, final_step_a + 1))
    assert int(step_log.steps["realized_tokens_seen"][-1]) == summary_a["realized_tokens_seen"]
    assert step_log.headers[0]["parameter_counts"] == summary_a["parameter_counts"]
    coded_per_step = step_log.steps["seq_doc_coded_tokens"] + step_log.steps["struct_doc_coded_tokens"]
    assert (coded_per_step > 0).all() and (coded_per_step < step_log.steps["step_tokens"]).all()
    assert step_log.steps["seq_doc_coded_tokens"].sum() > 0 and step_log.steps["struct_doc_coded_tokens"].sum() > 0
    assert paths_a.fork_checkpoint_path.is_file() and Path(f"{paths_a.fork_checkpoint_path}.sha256").is_file()
    assert paths_a.fork_manifest_path.is_file() and Path(f"{paths_a.fork_manifest_path}.sha256").is_file()

    # Verify milestone evaluations recorded realized-epoch marginal slopes & online Delta_cal guardrail
    ms_a = summary_a["milestones"]
    assert ms_a[0]["global_step"] == 10
    assert ms_a[-1]["global_step"] == final_step_a
    # Two evaluations never fill the default 6-evaluation slope window; records carry canonical keys only
    assert ms_a[-1]["d_delta_h_global_cal_dE"] is None
    assert {"delta_h_global_cal", "delta_h_cluster", "L_T", "L_H", "L_F", "L_F_cal"} <= set(ms_a[-1])
    assert ms_a[-1]["consumed_tokens"] == ms_a[-1]["realized_tokens_seen"]
    assert summary_a["online_guardrail"]["threshold_bits"] == pytest.approx(ONLINE_DELTA_CAL_GUARDRAIL)

    # Verify immutable 75% WSD fork checkpoint payload & cursor state
    fork_payload, b_cursor = load_verified_wsd_bifurcation_fork_checkpoint(paths_a.fork_checkpoint_path)
    bif_step_actual = int(fork_payload["global_step"])
    assert fork_payload["wsd_bifurcation"]["bifurcation_realized_tokens"] >= 15_000
    assert fork_payload["lr_multiplier_at_fork"] == pytest.approx(1.0)
    assert b_cursor.active_track_id == TRACK_B_ID
    assert b_cursor.active_index_relpath == TRACK_B_DEFAULT_INDEX_FILENAME
    assert b_cursor.forked_from_track_a_step == bif_step_actual
    assert b_cursor.consumed_tokens == fork_payload["realized_tokens_seen"]

    # Compare resumed Track A step count & cursor against an uninterrupted reference run (zero duplicate steps!)
    ref_out_dir = tmp_path / "flagship_ref_uninterrupted"
    ref_summary = execute_flagship_run(
        cfg_a,
        output_dir=ref_out_dir,
        megacorpus_root=mega_root,
        natural_bundle_dir=bundle_dir,
        ctx=ctx,
    )
    assert summary_a["training_geometry"]["realized_tokens_seen"] == ref_summary["training_geometry"]["realized_tokens_seen"]
    assert summary_a["final_data_stream_cursor"] == ref_summary["final_data_stream_cursor"]

    # Step 4: Fork Track B from `ckpt_wsd_bifurcation_fork.pt` onto `track_b_open_comparable_index.json` via CLI!
    cfg_b_path = tmp_path / "track_b_cfg.json"
    cfg_b = FlagshipConfig(
        run_id="s3_5_toy_track_b_flagship",
        track=TRACK_B_ID,
        model_spec=toy_champ,
        bifurcation_spec=bif_spec,
        objective="mlm_15",
        struct_batch_ratio=0.50,
        micro_batch_size=2,
        optimizer="muon",
        precision="fp32",
        eval_every_steps=5,
        eval_arm_id="M2000",
        eval_batch_size=4,
        checkpoint_every_steps=2,
        checkpoint_interval_sec=180.0,
        seed=20261208,
    )
    write_json_with_sha256(cfg_b_path, cfg_b.to_dict())

    rc_b = run_flagship_cli(
        [
            "--config-json",
            str(cfg_b_path),
            "--megacorpus-root",
            str(mega_root),
            "--natural-bundle-dir",
            str(bundle_dir),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--single-gpu",
        ]
    )
    assert rc_b == 0

    paths_b = resolve_flagship_paths(out_dir, track=TRACK_B_ID, run_id=cfg_b.run_id)
    assert paths_b.summary_path.is_file() and Path(f"{paths_b.summary_path}.sha256").is_file()
    summary_b = json.loads(paths_b.summary_path.read_text(encoding="utf-8"))
    assert summary_b["schema"] == FLAGSHIP_TRACK_B_SUMMARY_SCHEMA
    assert summary_b["status"] == "complete"
    assert summary_b["corpus_index_summary"]["track_id"] == TRACK_B_ID
    assert summary_b["corpus_index_summary"]["total_sequences"] == 24
    assert summary_b["corpus_index_summary"]["total_structures_3d"] == 12
    assert summary_b["training_geometry"]["branch_start_step"] == bif_step_actual
    assert summary_b["training_geometry"]["branch_realized_tokens_seen"] >= 5_000
    assert (
        summary_b["training_geometry"]["final_global_step"]
        == bif_step_actual + summary_b["training_geometry"]["completed_branch_steps"]
    )
    assert summary_b["final_data_stream_cursor"]["forked_from_track_a_step"] == bif_step_actual
    assert summary_b["final_data_stream_cursor"]["consumed_tokens"] == summary_b["realized_tokens_seen"]
    assert summary_b["wsd_fork_artifact"]["bifurcation_step"] == bif_step_actual
    assert len(summary_b["milestones"]) >= 1
    assert summary_b["milestones"][-1]["global_step"] == summary_b["training_geometry"]["final_global_step"]
    assert summary_b["milestones"][-1]["lr_multiplier"] == pytest.approx(0.05)

    # Step 5: Verify sparse token-interval `ckpt_tok_*.pt` persistence, standalone `milestones/*.json` archival,
    # and `--init-from-steady-checkpoint` fast short-cooldown fork!
    ms_out_dir = tmp_path / "flagship_sparse_ms_out"
    cfg_ms = FlagshipConfig(
        run_id="s3_5_toy_track_a_sparse_ms",
        track=TRACK_A_ID,
        model_spec=toy_champ,
        bifurcation_spec=bif_spec,
        objective="mlm_15",
        struct_batch_ratio=0.25,
        micro_batch_size=2,
        optimizer="muon",
        precision="fp32",
        eval_every_steps=100,
        eval_arm_id="M2000",
        eval_batch_size=4,
        checkpoint_every_steps=10,
        milestone_checkpoint_every_tokens=1_000,
        max_sampler_steps_per_epoch=8,
        seed=20261209,
    )
    paths_ms = resolve_flagship_paths(ms_out_dir, track=TRACK_A_ID, run_id=cfg_ms.run_id)
    summary_ms = execute_flagship_run(
        cfg_ms,
        output_dir=ms_out_dir,
        megacorpus_root=mega_root,
        natural_bundle_dir=bundle_dir,
        ctx=ctx,
    )
    assert summary_ms["status"] == "complete"
    sparse_ckpts = sorted(paths_ms.track_checkpoint_dir.glob("ckpt_tok_*.pt"))
    assert len(sparse_ckpts) >= 2
    for sck in sparse_ckpts:
        assert Path(f"{sck}.sha256").is_file()
    archived_jsons = sorted(paths_ms.milestones_dir.glob("*.json"))
    assert len(archived_jsons) >= 3
    sample_arch = json.loads(archived_jsons[0].read_text(encoding="utf-8"))
    assert "delta_h_global_cal" in sample_arch["milestone"]
    assert "Delta_cal" in sample_arch["milestone"]


# --------------------------------------------------------------------------- #
# 4. Strict Packed vs Unpacked Equivalence (< 1e-5) & Finite Gradients on All Parameters
# --------------------------------------------------------------------------- #


def test_strict_packed_vs_unpacked_forward_equivalence_and_finite_backward(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(20261209))
    mega_root = tmp_path / "packed_equiv_megacorpus"

    # 4 variable-length proteins of lengths 73, 149, 211, 118 (total = 551 real tokens <= 1024 -> 1 packed row!)
    # Mixing 2 pure-sequence items (73, 211) and 2 4-atom 3D `coords_ncaco` items (149, 118).
    seq_73 = _rand_seq(rng, 73)
    seq_211 = _rand_seq(rng, 211)
    tok_73 = encode_aa20_bytes(seq_73)
    tok_211 = encode_aa20_bytes(seq_211)
    assert tok_73 is not None and tok_211 is not None

    write_sequence_megacorpus_shard(
        mega_root / SEQ_BASE_DIRNAME / "seq_part00_shard0000",
        [
            (tok_73, family_str_to_uint32("CATH:1.10.10.10"), seq_hash64(seq_73)),
            (tok_211, family_str_to_uint32("CATH:2.40.50.140"), seq_hash64(seq_211)),
        ],
        shard_id="seq_part00_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=False),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    s3d_149 = _rand_seq(rng, 149)
    s3d_118 = _rand_seq(rng, 118)
    cand_149 = parse_ncaco_pdb_bytes(
        _make_synthetic_helical_pdb_text(s3d_149, bfactor=92.0).encode("utf-8"),
        record_id="AFDB_PACK_149",
        min_plddt=75.0,
        family_str="CATH:1.10.10.10",
    )
    cand_118 = parse_ncaco_pdb_bytes(
        _make_synthetic_helical_pdb_text(s3d_118, bfactor=91.0).encode("utf-8"),
        record_id="AFDB_PACK_118",
        min_plddt=75.0,
        family_str="CATH:3.20.20.80",
    )
    assert cand_149 is not None and cand_118 is not None

    write_struct3d_megacorpus_shard(
        mega_root / STRUCT3D_BASE_DIRNAME / "struct3d_part00_shard0000",
        [
            (cand_149, np.zeros(len(s3d_149), dtype=np.uint8)),
            (cand_118, np.zeros(len(s3d_118), dtype=np.uint8)),
        ],
        shard_id="struct3d_part00_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=True),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    build_stage3_dual_track_indices(
        mega_root,
        output_dir=mega_root,
        verify_binary_sha256=True,
        require_nonempty_complement=False,
    )
    ta_idx = DualTrackCorpusIndex.load(mega_root / TRACK_A_DEFAULT_INDEX_FILENAME, megacorpus_root=mega_root)
    idx_ds = IndexedPanModalDataset(ta_idx)
    mega_ds = PanModalMegacorpusDataset(mega_root)

    raw_item_ids = [0, -1, 1, -2]  # lengths 73, 149, 211, 118
    packed = idx_ds.collate_packed_batch(
        raw_item_ids,
        pack_max_tokens=1024,
        max_seq_len=1024,
        align_multiple=128,
    )
    packed_mega = mega_ds.collate_packed_batch(
        raw_item_ids,
        pack_max_tokens=1024,
        max_seq_len=1024,
        align_multiple=128,
    )
    assert torch.equal(packed["targets_aa"], packed_mega["targets_aa"])
    assert torch.equal(packed["doc_ids"], packed_mega["doc_ids"])
    assert torch.equal(packed["pos_ids"], packed_mega["pos_ids"])
    assert packed["doc_spans"] == packed_mega["doc_spans"]
    assert packed["doc_item_ids"] == packed_mega["doc_item_ids"]

    # All 4 variable-length proteins (551 tokens) pack into 1 row of width 640 (551 rounded up to 128)
    assert packed["targets_aa"].shape == (1, 640)
    assert int(packed["valid_mask"].sum().item()) == 73 + 149 + 211 + 118 == 551
    assert sorted(packed["doc_lengths"]) == sorted([73, 149, 211, 118])
    assert bool((packed["doc_ids"][0, :551] >= 0).all().item())
    assert bool((packed["doc_ids"][0, 551:] == -1).all().item())
    assert bool((packed["pos_ids"][0, 551:] == 0).all().item())

    # Build deterministic masked tokens, explicit `struct_mask` (mixing full & partial 3D conditioning), & homologs
    inp_packed = packed["targets_aa"].clone()
    struct_mask_packed = torch.zeros_like(packed["valid_mask"])
    for doc_d, (b_r, s0, s1) in enumerate(packed["doc_spans"]):
        ln_d = s1 - s0
        assert torch.equal(packed["pos_ids"][b_r, s0:s1], torch.arange(ln_d, dtype=torch.long))
        mask_pos = [s0 + idx for idx in range(0, ln_d, 6)]
        inp_packed[b_r, mask_pos] = MASK_AA_ID
        if bool(packed["has_3d"][doc_d].item()):
            if ln_d == 149:
                # Partial residue 3D conditioning on the 149-aa 3D protein
                for idx in range(ln_d):
                    if (idx % 2) == 0:
                        struct_mask_packed[b_r, s0 + idx] = True
            else:
                # Full 3D conditioning on the 118-aa 3D protein
                struct_mask_packed[b_r, s0:s1] = True

    n_docs = len(packed["doc_spans"])
    k_hom = 3
    l_hom = 160
    hom_ids_4 = torch.full((n_docs, k_hom, l_hom), PAD_AA_ID, dtype=torch.long)
    hom_val_4 = torch.zeros((n_docs, k_hom), dtype=torch.bool)
    hom_counts = [2, 0, 3, 1]
    for d_i, n_k in enumerate(hom_counts):
        for slot_k in range(n_k):
            hlen = 64 + 17 * slot_k + 9 * d_i
            hseq = encode_aa20_bytes(_rand_seq(rng, hlen))
            assert hseq is not None
            hom_ids_4[d_i, slot_k, :hlen] = torch.from_numpy(hseq.astype(np.int64))
            hom_val_4[d_i, slot_k] = True

    for arch_fam in ("isd_champion_moe_attnres_se3",):
        torch.manual_seed(20261209)
        spec = build_toy_arena_spec(arch_fam, max_seq_len=256)
        model = PanModalArenaModel(spec)
        model.eval()

        with torch.no_grad():
            out_packed = model(
                inp_packed,
                packed["valid_mask"],
                coords_ncaco=packed["coords_ncaco"],
                coords_xyz=packed["coords_xyz"],
                struct_mask=struct_mask_packed,
                homolog_ids=hom_ids_4,
                homolog_valid=hom_val_4,
                doc_ids=packed["doc_ids"],
                pos_ids=packed["pos_ids"],
                doc_spans=packed["doc_spans"],
            )
            assert out_packed.h_mid is not None

            unpacked_3d_h_mid: list[torch.Tensor] = []
            unpacked_3d_h_fin: list[torch.Tensor] = []
            unpacked_3d_ca: list[torch.Tensor] = []
            unpacked_3d_gt: list[torch.Tensor] = []
            unpacked_3d_act: list[torch.Tensor] = []

            for doc_d, (b_r, s0, s1) in enumerate(packed["doc_spans"]):
                ln_d = s1 - s0
                pad_tail = 19  # pad each individual unpacked protein to verify unpacked pad invariance too
                tot_l = ln_d + pad_tail

                inp_u = torch.full((1, tot_l), PAD_AA_ID, dtype=torch.long)
                inp_u[0, :ln_d] = inp_packed[b_r, s0:s1]
                val_u = torch.zeros((1, tot_l), dtype=torch.bool)
                val_u[0, :ln_d] = True

                ncaco_u = torch.full((1, tot_l, 4, 3), float("nan"), dtype=torch.float32)
                ncaco_u[0, :ln_d] = packed["coords_ncaco"][b_r, s0:s1]
                xyz_u = ncaco_u[:, :, 1, :]
                sm_u = torch.zeros((1, tot_l), dtype=torch.bool)
                sm_u[0, :ln_d] = struct_mask_packed[b_r, s0:s1]

                out_single = model(
                    inp_u,
                    val_u,
                    coords_ncaco=ncaco_u,
                    coords_xyz=xyz_u,
                    struct_mask=sm_u,
                    homolog_ids=hom_ids_4[doc_d : doc_d + 1],
                    homolog_valid=hom_val_4[doc_d : doc_d + 1],
                )
                assert out_single.h_mid is not None

                diff_logits = float((out_packed.aa_logits[b_r, s0:s1] - out_single.aa_logits[0, :ln_d]).abs().max().item())
                diff_h_fin = float((out_packed.h_final[b_r, s0:s1] - out_single.h_final[0, :ln_d]).abs().max().item())
                diff_h_mid = float((out_packed.h_mid[b_r, s0:s1] - out_single.h_mid[0, :ln_d]).abs().max().item())
                assert diff_logits < 1e-5, f"{arch_fam} doc={doc_d} aa_logits max_abs_diff={diff_logits:.3e}"
                assert diff_h_fin < 1e-5, f"{arch_fam} doc={doc_d} h_final max_abs_diff={diff_h_fin:.3e}"
                assert diff_h_mid < 1e-5, f"{arch_fam} doc={doc_d} h_mid max_abs_diff={diff_h_mid:.3e}"

                if bool(packed["has_3d"][doc_d].item()):
                    assert out_single.has_gt_3d is not None and out_single.active_3d_input is not None
                    pad_3d = 149 - ln_d
                    unpacked_3d_h_mid.append(torch.nn.functional.pad(out_single.h_mid[0, :ln_d], (0, 0, 0, pad_3d)))
                    unpacked_3d_h_fin.append(torch.nn.functional.pad(out_single.h_final[0, :ln_d], (0, 0, 0, pad_3d)))
                    ca_pad = torch.full((pad_3d, 3), float("nan"), dtype=torch.float32)
                    unpacked_3d_ca.append(torch.cat([xyz_u[0, :ln_d], ca_pad], dim=0))
                    unpacked_3d_gt.append(torch.nn.functional.pad(out_single.has_gt_3d[0, :ln_d], (0, pad_3d), value=False))
                    unpacked_3d_act.append(
                        torch.nn.functional.pad(out_single.active_3d_input[0, :ln_d], (0, pad_3d), value=False)
                    )

            # Verify unpacked 3D-Doc AuxGeom loss matches individual 3D documents with zero cross-doc contacts
            assert model.aux_head is not None and model.final_burial_head is not None
            assert out_packed.has_gt_3d is not None and out_packed.active_3d_input is not None
            hm_sub, hf_sub, ca_sub, gt_sub, act_sub = _extract_packed_3d_document_tensors(
                packed["doc_spans"],
                h_final=out_packed.h_final,
                h_mid=out_packed.h_mid,
                ca_coords=packed["coords_xyz"],
                has_gt_3d=out_packed.has_gt_3d,
                active_3d_input=out_packed.active_3d_input,
            )
            assert hm_sub is not None and hf_sub is not None and ca_sub is not None and gt_sub is not None and act_sub is not None
            assert hm_sub.shape[:2] == (2, 149)
            c_p, b_p, bf_p, _ = model.aux_head.compute_bifurcated_loss(
                hm_sub,
                hf_sub,
                model.final_burial_head,
                ca_sub,
                gt_sub,
                supervise_res_mask=(~act_sub),
                long_range_emphasis=True,
            )
            c_u, b_u, bf_u, _ = model.aux_head.compute_bifurcated_loss(
                torch.stack(unpacked_3d_h_mid, dim=0),
                torch.stack(unpacked_3d_h_fin, dim=0),
                model.final_burial_head,
                torch.stack(unpacked_3d_ca, dim=0),
                torch.stack(unpacked_3d_gt, dim=0),
                supervise_res_mask=(~torch.stack(unpacked_3d_act, dim=0)),
                long_range_emphasis=True,
            )
            assert abs(float(c_p.item() - c_u.item())) < 1e-5
            assert abs(float(b_p.item() - b_u.item())) < 1e-5
            assert abs(float(bf_p.item() - bf_u.item())) < 1e-5

        # Verify `compute_arena_training_loss` backward in train() mode produces finite gradients on ALL parameters
        model.train()
        selected_seed: int | None = None
        for trial_seed in range(20261210, 20261235):
            torch.manual_seed(trial_seed)
            model.zero_grad(set_to_none=True)
            loss, metrics = compute_arena_training_loss(
                model,
                targets_aa=packed["targets_aa"],
                valid_mask=packed["valid_mask"],
                phase="hybrid_mdm",
                coords_xyz=packed["coords_xyz"],
                coords_ncaco=packed["coords_ncaco"],
                homolog_ids=hom_ids_4,
                homolog_valid=hom_val_4,
                doc_ids=packed["doc_ids"],
                pos_ids=packed["pos_ids"],
                doc_spans=packed["doc_spans"],
                precision="fp32",
            )
            assert bool(torch.isfinite(loss).item()), f"{arch_fam} non-finite loss={loss}"
            loss.backward()
            all_present_and_finite = True
            for p_name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if param.grad is not None:
                    assert bool(torch.isfinite(param.grad).all().item()), f"{arch_fam} non-finite grad on {p_name}"
                else:
                    all_present_and_finite = False
            if all_present_and_finite and metrics["loss_contact"] > 0.0:
                selected_seed = trial_seed
                break
        assert selected_seed is not None, f"{arch_fam} did not exercise every conditional parameter with finite grads"

        # The realized code length is the masked cross-entropy itself, split by document modality without loss
        code_m: list[dict[str, float]] = []
        for struct_mask in (packed["has_3d"][packed["doc_ids"].clamp(min=0)], None):
            torch.manual_seed(selected_seed)
            with torch.no_grad():
                _, m_code = compute_arena_training_loss(
                    model,
                    targets_aa=packed["targets_aa"],
                    valid_mask=packed["valid_mask"],
                    phase="mlm_15",
                    doc_ids=packed["doc_ids"],
                    pos_ids=packed["pos_ids"],
                    doc_spans=packed["doc_spans"],
                    structure_token_mask=struct_mask,
                    precision="fp32",
                )
            code_m.append(m_code)
        split, whole = code_m
        assert split["seq_doc_coded_tokens"] > 0 and split["struct_doc_coded_tokens"] > 0
        assert whole["struct_doc_coded_tokens"] == 0 and whole["struct_doc_code_bits"] == 0.0
        assert whole["seq_doc_coded_tokens"] == split["seq_doc_coded_tokens"] + split["struct_doc_coded_tokens"]
        assert whole["seq_doc_code_bits"] == pytest.approx(
            split["seq_doc_code_bits"] + split["struct_doc_code_bits"], rel=1e-9
        )
        assert whole["seq_doc_code_bits"] / whole["seq_doc_coded_tokens"] == pytest.approx(
            whole["loss_seq_ce"] / float(np.log(2.0)), rel=1e-5
        )


# --------------------------------------------------------------------------- #
# 5. 60-GPU Token-Aware Sampler (`1.0M-2.0M` real non-pad tokens/step) & `< 3%` Packing Waste
# --------------------------------------------------------------------------- #


def test_60gpu_token_aware_sampler_and_sub_3pct_packing_waste(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(60801200))
    mega_root = tmp_path / "megacorpus_60gpu"
    fams = [f"CATH:1.10.{10 + i}.10" for i in range(16)] + [""]

    seq_rows: list[tuple[np.ndarray, int, int]] = []
    for i in range(240):
        ln = int(rng.integers(90, 620))
        sq = _rand_seq(rng, ln)
        tok = encode_aa20_bytes(sq)
        assert tok is not None
        seq_rows.append((tok, family_str_to_uint32(fams[i % len(fams)]), seq_hash64(sq)))

    write_sequence_megacorpus_shard(
        mega_root / SEQ_BASE_DIRNAME / "seq_part00_shard0000",
        seq_rows,
        shard_id="seq_part00_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=False),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    s3d_rows: list[tuple[Any, np.ndarray]] = []
    for i in range(80):
        ln = int(rng.integers(100, 540))
        sq = _rand_seq(rng, ln)
        cand = parse_ncaco_pdb_bytes(
            _make_synthetic_helical_pdb_text(sq, bfactor=90.0).encode("utf-8"),
            record_id=f"AFDB_60G_{i:03d}",
            min_plddt=75.0,
            family_str=fams[i % (len(fams) - 1)],
        )
        assert cand is not None
        s3d_rows.append((cand, np.zeros(len(sq), dtype=np.uint8)))

    write_struct3d_megacorpus_shard(
        mega_root / STRUCT3D_BASE_DIRNAME / "struct3d_part00_shard0000",
        s3d_rows,
        shard_id="struct3d_part00_shard0000",
        decontamination_shields=_make_valid_shields_dict(include_l3=True),
        min_free_gib=0.05,
        forbid_root_overlay=False,
    )

    dataset = PanModalMegacorpusDataset(mega_root)

    world_size = 60
    target_real_tokens = 1_200_000
    rank0_sampler = StratifiedPanModalMegacorpusSampler(
        dataset,
        target_global_real_tokens=target_real_tokens,
        max_seq_len=1024,
        p_3d_batch_ratio=0.40,
        num_replicas=world_size,
        rank=0,
        steps_per_epoch=2,
        seed=20261209,
    )
    assert rank0_sampler.global_batch_size % world_size == 0

    global_real_tokens = 0
    global_padded_slots = 0
    for rank_r in range(world_size):
        s_r = StratifiedPanModalMegacorpusSampler(
            dataset,
            target_global_real_tokens=target_real_tokens,
            max_seq_len=1024,
            p_3d_batch_ratio=0.40,
            num_replicas=world_size,
            rank=rank_r,
            steps_per_epoch=2,
            seed=20261209,
        )
        rank_ids = next(iter(s_r))
        rank_lens = [dataset.get_item_length(iid) for iid in rank_ids]
        bins = partition_items_into_packed_bins(rank_ids, rank_lens, pack_max_tokens=4096, max_seq_len=1024)
        for bin_ids in bins:
            mb = dataset.collate_packed_batch(
                bin_ids,
                pack_max_tokens=4096,
                max_seq_len=1024,
                align_multiple=128,
            )
            assert mb["targets_aa"].shape[0] == 1
            assert mb["targets_aa"].shape[1] <= 4096
            global_real_tokens += int(mb["valid_mask"].sum().item())
            global_padded_slots += int(mb["targets_aa"].numel())

    pad_waste = 1.0 - (float(global_real_tokens) / float(max(1, global_padded_slots)))
    assert 1_000_000 <= global_real_tokens <= 2_000_000, f"Expected 1.0M-2.0M real tokens/step, got {global_real_tokens}"
    assert pad_waste < 0.03, f"Expected <3% padding waste across 60 GPUs, got {pad_waste * 100.0:.2f}%"


def test_explicit_batch_item_count_fixes_the_data_order_at_every_world_size(tmp_path: Path) -> None:
    mega_root = tmp_path / "megacorpus"
    _build_toy_dual_track_megacorpus(mega_root)
    base: dict[str, Any] = {
        "run_id": "toy_item_count",
        "track": TRACK_A_ID,
        "model_spec": build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128),
        "bifurcation_spec": Stage3BifurcationSpec(
            total_tokens=40_000, global_batch_tokens=500, open_ended_wsd_plateau=True, warmup_tokens_override=500,
            seed=20261209,
        ),
        "struct_batch_ratio": 0.50,
        "micro_batch_size": 2,
        "pack_max_tokens": 1024,
        "target_global_real_tokens": 500,
        "online_slope_threshold": -1.0,
        "precision": "fp32",
        "seed": 20261209,
    }
    cfg = FlagshipConfig(**base, global_batch_items=6)
    assert FlagshipConfig.from_dict(cfg.to_dict()).global_batch_items == 6
    assert "global_batch_items" not in FlagshipConfig(**base).to_dict()  # digests of runs without it are unchanged
    with pytest.raises(ValueError, match="packed training only"):
        FlagshipConfig(**base, global_batch_items=6, use_sequence_packing=False)

    # The token target would give 4 items here; the explicit count wins and reaches the sampler unchanged
    out_dir = tmp_path / "out"
    paused = execute_flagship_run(
        cfg, output_dir=out_dir, megacorpus_root=mega_root, ctx=setup_distributed(device="cpu"), stop_after_steps=2
    )
    assert paused["global_step"] == 2
    header = read_step_log(
        resolve_flagship_paths(out_dir, track=TRACK_A_ID, run_id=cfg.run_id).step_log_dir, cfg.run_id
    ).headers[0]
    assert (header["global_batch_items"], header["n_seq_per_global_batch"], header["n_3d_per_global_batch"]) == (6, 3, 3)

    four_ranks = DistributedContext(rank=0, local_rank=0, world_size=4, device=torch.device("cpu"), is_distributed=False)
    with pytest.raises(ValueError, match="does not divide evenly across expected_world_size=4 ranks"):
        execute_flagship_run(
            dc_replace(cfg, run_id="toy_item_count_uneven"), output_dir=tmp_path / "uneven", megacorpus_root=mega_root,
            ctx=four_ranks,
        )

    # The sampler stripes one global batch across the ranks, so its content is the same at every world size
    dataset = IndexedPanModalDataset(
        DualTrackCorpusIndex.load(mega_root / TRACK_A_DEFAULT_INDEX_FILENAME, megacorpus_root=mega_root)
    )

    def _global_batches(world_size: int) -> list[list[int]]:
        rank_iters = [
            iter(StratifiedPanModalMegacorpusSampler(
                dataset, global_batch_size=6, max_seq_len=128, p_3d_batch_ratio=0.50, num_replicas=world_size,
                rank=rank, seed=20261209,
            ))
            for rank in range(world_size)
        ]
        return [sorted(int(i) for it in rank_iters for i in next(it)) for _ in range(3)]

    assert _global_batches(1) == _global_batches(2) == _global_batches(3)


def _build_toy_epoch_plan_corpus(tmp_path: Path) -> tuple[Path, Path, DualTrackCorpusIndex]:
    """Build a corpus whose sequences carry all three epoch-plan components (families, source clusters, neither)."""
    rng = np.random.Generator(np.random.PCG64(20261210))
    corpus = tmp_path / "corpus"

    def _seq_shard(source_tag: str, k: int, rows: list[tuple]) -> None:
        clustered = len(rows[0]) > 3
        write_sequence_megacorpus_shard(
            corpus / SEQ_BASE_DIRNAME / f"seq_{source_tag}_shard{k:04d}", rows, shard_id=f"seq_{source_tag}_shard{k:04d}",
            source_tag=source_tag, decontamination_shields=_make_valid_shields_dict(include_l3=False),
            source_records="cluster_members" if clustered else None,
            source_cluster_kind="toy_cluster" if clustered else None, min_free_gib=0.05, forbid_root_overlay=False,
        )

    def _row(family: str, *cluster: int) -> tuple:
        sq = _rand_seq(rng, int(rng.integers(50, 70)))
        tok = encode_aa20_bytes(sq)
        assert tok is not None
        return (tok, family_str_to_uint32(family), seq_hash64(sq), *cluster)

    _seq_shard("annotated", 0, [_row(f"CATH:1.10.10.{i % 4}") for i in range(16)])
    for k in range(4):
        _seq_shard("clustered", k, [_row("", 100 * k + i // 3) for i in range(12)])  # four clusters of three
    for k in range(3):
        _seq_shard("plain", k, [_row("") for _ in range(12)])
    for k in range(3):
        chains = []
        for i in range(4):
            sq = _rand_seq(rng, 56 + 4 * i)
            cand = parse_ncaco_pdb_bytes(
                _make_synthetic_helical_pdb_text(sq, bfactor=90.0).encode("utf-8"), record_id=f"CHAIN_{k}_{i}",
                min_plddt=75.0, family_str="",
            )
            assert cand is not None
            chains.append((cand, np.zeros(len(sq), dtype=np.uint8)))
        write_struct3d_megacorpus_shard(
            corpus / STRUCT3D_BASE_DIRNAME / f"struct3d_shard{k:04d}", chains, shard_id=f"struct3d_shard{k:04d}",
            decontamination_shields=_make_valid_shields_dict(include_l3=True), min_free_gib=0.05, forbid_root_overlay=False,
        )
    index_dir = tmp_path / "index"
    build_stage3_dual_track_indices(corpus, output_dir=index_dir)
    index_path = index_dir / TRACK_A_DEFAULT_INDEX_FILENAME
    return corpus, index_dir, DualTrackCorpusIndex.load(index_path, megacorpus_root=corpus)


def _toy_epoch_plan() -> dict[str, Any]:
    """The epoch plan of the toy corpus: families stay in the pod, the other components rotate about half a pool."""
    return {
        "staged_tokens": {"annotated_family": None, "source_cluster": 1_300, "cluster_less": 900, "structure": 300},
        "sequence_token_budgets": {"annotated_family": None, "source_cluster": 400, "cluster_less": 600},
        "max_per_family": 3,
        "max_per_source_cluster": 1,
        "source_tag_components": {"annotated": "annotated_family", "clustered": "source_cluster", "plain": "cluster_less"},
    }


def test_epoch_plan_trains_on_staged_shards_and_leaves_at_each_epoch_boundary(tmp_path: Path) -> None:
    corpus, index_dir, full_index = _build_toy_epoch_plan_corpus(tmp_path)
    index_path = index_dir / TRACK_A_DEFAULT_INDEX_FILENAME

    seed = 20261211
    epoch_plan = _toy_epoch_plan()
    base: dict[str, Any] = {
        "track": TRACK_A_ID,
        "model_spec": build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128),
        "bifurcation_spec": Stage3BifurcationSpec(
            total_tokens=400_000, global_batch_tokens=500, open_ended_wsd_plateau=True, warmup_tokens_override=500, seed=seed,
        ),
        "struct_batch_ratio": 0.25,
        "micro_batch_size": 2,
        "pack_max_tokens": 1024,
        "target_global_real_tokens": 500,
        "global_batch_items": 8,
        "online_slope_threshold": -1.0,
        "precision": "fp32",
        "seed": seed,
    }
    cfg = FlagshipConfig(**base, run_id="toy_epoch_plan", epoch_plan=epoch_plan)
    assert FlagshipConfig.from_dict(cfg.to_dict()).epoch_plan == epoch_plan
    assert "epoch_plan" not in FlagshipConfig(**base, run_id="toy_epoch_plan").to_dict()
    with pytest.raises(ValueError, match="epoch_plan needs global_batch_items"):
        FlagshipConfig(**{**base, "global_batch_items": None}, run_id="toy_epoch_plan", epoch_plan=epoch_plan)
    with pytest.raises(ValueError, match="the epoch is the milestone"):
        FlagshipConfig(**base, run_id="toy_epoch_plan", epoch_plan=epoch_plan, milestone_checkpoint_every_tokens=1_000)
    with pytest.raises(ValueError, match="epoch_plan needs .* got"):
        FlagshipConfig(**base, run_id="toy_epoch_plan", epoch_plan={**epoch_plan, "seed": seed})

    bundle_dir = _build_mini_natural_bundle(tmp_path / "bundle", arm_id="M2000")
    ctx = setup_distributed(device="cpu")

    def _run_epoch(cfg_run: FlagshipConfig, out_dir: Path, epoch: int, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Stage exactly the epoch's shards, as the boot does, and train until the trainer leaves."""
        plan = plan_epoch_shards(full_index.payload, full_index.index_sha256, seed, epoch, epoch_plan)
        staged = tmp_path / "staged"
        shutil.rmtree(staged, ignore_errors=True)
        for rel_path in plan["manifest_sha256"]:
            shutil.copytree(corpus / rel_path, staged / rel_path)
        doc = execute_flagship_run(
            cfg_run, output_dir=out_dir, megacorpus_root=staged, index_dir=index_dir, natural_bundle_dir=bundle_dir,
            ctx=ctx, **kwargs,
        )
        return plan, doc

    out_dir = tmp_path / "out"
    paths = resolve_flagship_paths(out_dir, track=TRACK_A_ID, run_id=cfg.run_id)
    plan0, end0 = _run_epoch(cfg, out_dir, 0)
    assert len(plan0["seq_shards"]) < 8 and len(plan0["struct3d_shards"]) < 3  # part of the corpus is not in the pod
    assert (end0["status"], end0["pause_reason"]) == ("paused", "epoch_boundary")
    boundary = json.loads((out_dir / EPOCH_BOUNDARY_FILENAME).read_text(encoding="utf-8"))
    assert (boundary["completed_epoch"], boundary["next_epoch"]) == (0, 1)
    assert (boundary["global_step"], boundary["realized_tokens_seen"]) == (end0["global_step"], end0["realized_tokens_seen"])
    milestone = paths.track_checkpoint_dir / boundary["milestone_checkpoint"]
    assert milestone.is_file() and sha256_file(milestone) == boundary["milestone_checkpoint_sha256"]
    # The milestone and the rolling checkpoint are one file, already positioned at the next epoch's first step
    assert milestone.samefile(paths.latest_checkpoint_path) and read_checkpoint_epoch(milestone) == 1
    assert end0["realized_effective_epochs"] == 1.0

    # Epoch 1 on its own staged shards, interrupted after one step and resumed, equals the uninterrupted epoch
    plan1, paused = _run_epoch(cfg, out_dir, 1, stop_after_steps=1)
    assert plan1["plan_sha256"] != plan0["plan_sha256"] and set(plan1["seq_shards"]) != set(plan0["seq_shards"])
    assert (paused["pause_reason"], paused["global_step"]) == ("stop_after_steps", end0["global_step"] + 1)
    _, end1 = _run_epoch(cfg, out_dir, 1)
    assert end1["pause_reason"] == "epoch_boundary" and end1["realized_effective_epochs"] == 2.0
    assert json.loads((out_dir / EPOCH_BOUNDARY_FILENAME).read_text(encoding="utf-8"))["completed_epoch"] == 1
    log = read_step_log(paths.step_log_dir, cfg.run_id)
    assert [h["sampler_epoch"] for h in log.headers] == [0, 1, 1]
    assert [h["epoch_shard_plan_sha256"] for h in log.headers] == [plan0["plan_sha256"], plan1["plan_sha256"], plan1["plan_sha256"]]
    pool = log.headers[1]["epoch_pool"]
    assert 400 <= pool["source_cluster"]["tokens"] < 400 + 70 and 600 <= pool["cluster_less"]["tokens"] < 600 + 70
    assert pool["annotated_family"]["documents"] == 4 * 3  # every family at its cap, from the resident shard

    cfg_ref = dc_replace(cfg, run_id="toy_epoch_plan_uninterrupted")
    ref_dir = tmp_path / "ref"
    _run_epoch(cfg_ref, ref_dir, 0)
    _, ref1 = _run_epoch(cfg_ref, ref_dir, 1)
    ref_log = read_step_log(resolve_flagship_paths(ref_dir, track=TRACK_A_ID, run_id=cfg_ref.run_id).step_log_dir, cfg_ref.run_id)
    assert (ref1["global_step"], ref1["realized_tokens_seen"]) == (end1["global_step"], end1["realized_tokens_seen"])
    # Same documents at every step (the masks differ: a restarted process reseeds them)
    assert ref_log.steps["step_tokens"].tolist() == log.steps["step_tokens"].tolist()

    # An operator stop that lands on an epoch's last step ends the job: the milestone is sealed and the cursor is
    # at epoch 3, but the boundary file still names epoch 1, so the boot does not restage
    _run_epoch(cfg, out_dir, 2, stop_after_steps=1)
    steps_in_epoch = int(read_step_log(paths.step_log_dir, cfg.run_id).headers[-1]["steps_per_sampler_epoch"])
    assert steps_in_epoch > 2
    _run_epoch(cfg, out_dir, 2, stop_after_steps=steps_in_epoch - 2)
    (out_dir / OPERATOR_STOP_FILENAME).write_text(json.dumps({"reason": "operator pause"}), encoding="utf-8")
    _, stopped = _run_epoch(cfg, out_dir, 2)
    assert stopped["pause_reason"] == "operator_stop_file" and stopped["realized_effective_epochs"] == 3.0
    assert read_checkpoint_epoch(paths.latest_checkpoint_path) == 3
    assert json.loads((out_dir / EPOCH_BOUNDARY_FILENAME).read_text(encoding="utf-8"))["completed_epoch"] == 1
    assert len(list(paths.track_checkpoint_dir.glob("ckpt_tok_*.pt"))) == 3

    # A changed index under the same configuration is refused instead of continuing on other shards
    write_json_with_sha256(index_path, {**json.loads(index_path.read_text(encoding="utf-8")), "note": "resealed"})
    with pytest.raises(RuntimeError, match=r"continues \(epoch, seed, plan\)"):
        _run_epoch(cfg, out_dir, 3)


def test_public_sampler_builder_draws_the_run_s_own_item_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A continuation that rebuilds the sampler publicly draws the documents the run itself drew, step for step.

    `build_flagship_step_sampler` is the run's only sampler construction, so the mix ratio and the per-family and
    per-source-cluster caps of a step are reproducible outside the run from its recorded seed, plan and geometry.
    """
    corpus, index_dir, full_index = _build_toy_epoch_plan_corpus(tmp_path)
    seed, epoch_plan = 20261211, _toy_epoch_plan()
    cfg = FlagshipConfig(
        track=TRACK_A_ID,
        run_id="toy_sampler_exposure",
        model_spec=build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128),
        bifurcation_spec=Stage3BifurcationSpec(
            total_tokens=400_000, global_batch_tokens=500, open_ended_wsd_plateau=True, warmup_tokens_override=500,
            seed=seed,
        ),
        struct_batch_ratio=0.25,
        micro_batch_size=2,
        pack_max_tokens=1024,
        target_global_real_tokens=500,
        global_batch_items=8,
        online_slope_threshold=-1.0,
        precision="fp32",
        seed=seed,
        epoch_plan=epoch_plan,
    )

    drawn: list[list[int]] = []

    class _RecordingSampler:
        """Records what the run draws, delegating everything else to the sampler the builder returned."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __iter__(self) -> Any:
            for batch in self._inner:
                drawn.append(list(batch))
                yield batch

        def __len__(self) -> int:
            return len(self._inner)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    real_builder = flagship_mod.build_flagship_step_sampler
    build_calls: list[dict[str, Any]] = []

    def _recording_builder(*args: Any, **kwargs: Any) -> Any:
        build_calls.append(dict(kwargs))
        return _RecordingSampler(real_builder(*args, **kwargs))

    monkeypatch.setattr(flagship_mod, "build_flagship_step_sampler", _recording_builder)

    plan = plan_epoch_shards(full_index.payload, full_index.index_sha256, seed, 0, epoch_plan)
    staged = tmp_path / "staged"
    for rel_path in plan["manifest_sha256"]:
        shutil.copytree(corpus / rel_path, staged / rel_path)
    n_steps = 3
    doc = execute_flagship_run(
        cfg, output_dir=tmp_path / "out", megacorpus_root=staged, index_dir=index_dir,
        natural_bundle_dir=_build_mini_natural_bundle(tmp_path / "bundle", arm_id="M2000"),
        ctx=setup_distributed(device="cpu"), stop_after_steps=n_steps,
    )
    assert (doc["global_step"], len(build_calls), len(drawn)) == (n_steps, 1, n_steps)
    # The run asks for its own geometry and the seed it records, and leaves the epoch size to the plan's budgets
    assert build_calls[0] == {
        "global_batch_size": 8, "num_replicas": 1, "rank": 0, "seed": seed, "steps_per_epoch": None,
    }

    # Rebuilt from the run's recorded seed, plan and geometry alone, as a continuation would
    header = read_step_log(
        resolve_flagship_paths(tmp_path / "out", track=TRACK_A_ID, run_id=cfg.run_id).step_log_dir, cfg.run_id
    ).headers[-1]
    assert (header["sampler_seed"], header["epoch_shard_plan_sha256"]) == (seed, plan["plan_sha256"])
    rebuilt = real_builder(
        IndexedPanModalDataset(full_index.select_shards(plan["seq_shards"], plan["struct3d_shards"])),
        cfg,
        global_batch_size=int(header["global_batch_items"]),
        num_replicas=1,
        rank=0,
        seed=int(header["sampler_seed"]),
    )
    rebuilt.set_epoch(int(header["sampler_epoch"]))
    assert [list(b) for _, b in zip(range(n_steps), rebuilt)] == drawn
    assert (int(rebuilt.n_seq_per_batch), int(rebuilt.n_3d_per_batch)) == (
        int(header["n_seq_per_global_batch"]), int(header["n_3d_per_global_batch"])
    )
    # A caller that also asks for an epoch size under a plan is refused rather than silently given the plan's
    with pytest.raises(ValueError, match="steps_per_epoch does not apply"):
        real_builder(
            IndexedPanModalDataset(full_index.select_shards(plan["seq_shards"], plan["struct3d_shards"])), cfg,
            global_batch_size=8, num_replicas=1, rank=0, seed=seed, steps_per_epoch=4,
        )


def test_a_global_step_draws_the_same_documents_however_many_replicas_split_it(tmp_path: Path) -> None:
    """A step's documents are a property of the seed, plan and global batch size, not of the node count.

    The adjacent-capacity control runs on one node while the flagship runs on six, and reading them against each
    other at matched realized tokens assumes each global step draws the same documents in both. That holds only if
    the sampler assigns a step its items before sharding them across ranks, which is what this pins.
    """
    corpus, index_dir, full_index = _build_toy_epoch_plan_corpus(tmp_path)
    seed, epoch_plan = 20261211, _toy_epoch_plan()
    cfg = FlagshipConfig(
        track=TRACK_A_ID,
        run_id="toy_order_invariance",
        model_spec=build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128),
        bifurcation_spec=Stage3BifurcationSpec(
            total_tokens=400_000, global_batch_tokens=500, open_ended_wsd_plateau=True, warmup_tokens_override=500,
            seed=seed,
        ),
        struct_batch_ratio=0.25, micro_batch_size=2, pack_max_tokens=1024, target_global_real_tokens=500,
        global_batch_items=8, online_slope_threshold=-1.0, precision="fp32", seed=seed, epoch_plan=epoch_plan,
    )
    plan = plan_epoch_shards(full_index.payload, full_index.index_sha256, seed, 0, epoch_plan)

    def global_steps(num_replicas: int) -> list[list[int]]:
        """The item ids each global step draws, gathered over every rank that holds part of it."""
        per_rank = []
        for rank in range(num_replicas):
            sampler = flagship_mod.build_flagship_step_sampler(
                IndexedPanModalDataset(full_index.select_shards(plan["seq_shards"], plan["struct3d_shards"])),
                cfg, global_batch_size=8, num_replicas=num_replicas, rank=rank, seed=seed,
            )
            sampler.set_epoch(0)
            per_rank.append([list(b) for b in sampler])
        assert len({len(r) for r in per_rank}) == 1, "ranks disagree on the step count"
        return [sorted(i for r in per_rank for i in r[s]) for s in range(len(per_rank[0]))]

    one_node = global_steps(1)
    assert one_node and all(len(step) == 8 for step in one_node)
    for num_replicas in (2, 4, 8):
        assert global_steps(num_replicas) == one_node, f"data order changed at num_replicas={num_replicas}"


# --------------------------------------------------------------------------- #
# 6. Realized-Token WSD, Open-Ended Steady-State Plateau, Retention Cap, & Legacy Compat
# --------------------------------------------------------------------------- #


def test_realized_token_wsd_open_ended_plateau_retention_cap_and_legacy_compat(tmp_path: Path) -> None:
    mega_root = tmp_path / "megacorpus_open_wsd"
    _build_toy_dual_track_megacorpus(mega_root)
    bundle_dir = _build_mini_natural_bundle(tmp_path / "nat_bundle_open", arm_id="M2000")
    toy_champ = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128)
    ctx = setup_distributed(device="cpu")

    # Direct schedule curve check on `evaluate_flagship_realized_token_lr_multiplier`
    open_plan = build_wsd_bifurcation_plan(
        total_tokens=50_000,
        global_batch_tokens=500,
        open_ended_wsd_plateau=True,
        warmup_tokens_override=1_000,
        min_lr_ratio=0.05,
    )
    assert evaluate_flagship_realized_token_lr_multiplier(
        open_plan, track=TRACK_A_ID, realized_tokens_seen=0
    ) == (pytest.approx(0.0), False)
    assert evaluate_flagship_realized_token_lr_multiplier(
        open_plan, track=TRACK_A_ID, realized_tokens_seen=500
    ) == (pytest.approx(0.5), False)
    assert evaluate_flagship_realized_token_lr_multiplier(
        open_plan, track=TRACK_A_ID, realized_tokens_seen=1_000
    ) == (pytest.approx(1.0), False)
    assert evaluate_flagship_realized_token_lr_multiplier(
        open_plan, track=TRACK_A_ID, realized_tokens_seen=47_000
    ) == (pytest.approx(1.0), False)
    # The cooldown fixed at a trigger after T = 4,000 tokens lasts T * 0.2 / 0.8 = 1,000 tokens (20% of the run)
    assert open_ended_cooldown_tokens(4_000, 0.20) == 1_000
    lr_mid_cd, in_cd = evaluate_flagship_realized_token_lr_multiplier(
        open_plan,
        track=TRACK_A_ID,
        realized_tokens_seen=4_500,
        cooldown_start_realized_tokens=4_000,
    )
    assert in_cd is True and lr_mid_cd == pytest.approx(0.05 + 0.95 * 0.5)
    assert evaluate_flagship_realized_token_lr_multiplier(
        open_plan,
        track=TRACK_A_ID,
        realized_tokens_seen=5_000,
        cooldown_start_realized_tokens=4_000,
    ) == (pytest.approx(0.05), True)

    # Sub-test A: Open-ended WSD plateau triggered by online marginal slopes + milestone checkpoint retention cap
    slope_out_dir = tmp_path / "open_ended_slope_out"
    slope_bspec = Stage3BifurcationSpec(
        total_tokens=40_000,
        global_batch_tokens=500,
        min_lr_ratio=0.05,
        open_ended_wsd_plateau=True,
        warmup_tokens_override=500,
        seed=20261209,
    )
    cfg_slope = FlagshipConfig(
        run_id="s3_5_open_ended_slope_trigger",
        track=TRACK_A_ID,
        model_spec=toy_champ,
        bifurcation_spec=slope_bspec,
        objective="mlm_15",
        struct_batch_ratio=0.50,
        micro_batch_size=2,
        pack_max_tokens=1024,
        target_global_real_tokens=500,
        open_ended_wsd_plateau=True,
        optimizer="muon",
        precision="fp32",
        eval_every_steps=1,
        eval_arm_id="M2000",
        eval_batch_size=4,
        checkpoint_every_steps=2,
        milestone_checkpoint_every_tokens=500,
        max_retained_milestone_checkpoints=3,
        online_slope_min_tokens=1_500,
        online_slope_threshold=100.0,
        online_slope_patience=2,
        seed=20261209,
    )
    paths_slope = resolve_flagship_paths(slope_out_dir, track=TRACK_A_ID, run_id=cfg_slope.run_id)
    sum_slope = execute_flagship_run(
        cfg_slope,
        output_dir=slope_out_dir,
        megacorpus_root=mega_root,
        natural_bundle_dir=bundle_dir,
        ctx=ctx,
    )
    assert sum_slope["status"] == "complete"
    t_geom_s = sum_slope["training_geometry"]
    assert t_geom_s["open_ended_wsd_plateau"] is True
    assert t_geom_s["cooldown_trigger_reason"] == "online_marginal_slope_plateau"
    cd_start_s = int(t_geom_s["cooldown_start_realized_tokens"])
    assert 1_500 <= cd_start_s < 10_000  # Stopped automatically via online slope patience, well below the ceiling
    assert t_geom_s["cooldown_tokens"] == open_ended_cooldown_tokens(cd_start_s, 0.20)
    ms_s = sum_slope["milestones"]  # one evaluation per step: least-squares slopes start with the 6th
    assert ms_s[4]["d_delta_h_global_cal_dE"] is None
    assert ms_s[5]["d_delta_h_global_cal_dE"] is not None and ms_s[5]["d_delta_h_cluster_dE_se"] >= 0.0
    # Without an epoch plan an epoch is one pass over the corpus's tokens, and each slope says so
    assert ms_s[4]["slope_realized_tokens_per_epoch"] is None
    assert ms_s[5]["slope_realized_tokens_per_epoch"] == pytest.approx(
        ms_s[5]["realized_tokens_seen"] / ms_s[5]["realized_effective_epochs"]
    )
    assert sum_slope["realized_tokens_seen"] >= cd_start_s + t_geom_s["cooldown_tokens"]
    assert sum_slope["final_data_stream_cursor"]["consumed_tokens"] == sum_slope["realized_tokens_seen"]
    assert sum_slope["final_milestone"]["lr_multiplier"] == pytest.approx(0.05)
    assert t_geom_s["padding_waste_fraction"] < 0.25

    fork_s, _ = load_verified_wsd_bifurcation_fork_checkpoint(paths_slope.fork_checkpoint_path)
    assert fork_s["lr_multiplier_at_fork"] == pytest.approx(1.0)
    assert int(fork_s["wsd_bifurcation"]["bifurcation_realized_tokens"]) == cd_start_s

    # Retention cap: >= 6 sparse buckets crossed, at most 3 `ckpt_tok_*.pt` weight files kept, ALL milestone JSONs kept!
    retained_ckpts = sorted(paths_slope.track_checkpoint_dir.glob("ckpt_tok_*.pt"))
    assert len(retained_ckpts) == 3
    for r_ck in retained_ckpts:
        assert _is_verified_file_with_sha256(r_ck)  # hard link of the rolling checkpoint sealed at that milestone
    retained_tok_jsons = sorted(paths_slope.milestones_dir.glob(f"{TRACK_A_ID}_ckpt_tok_*.json"))
    assert len(retained_tok_jsons) >= 6

    # Sub-test B: Operator `trigger_wsd_bifurcation.json` + Legacy Checkpoint Compat + Mid-Cooldown Resume + Track B Fork
    trig_out_dir = tmp_path / "open_ended_operator_trig_out"
    trig_bspec = Stage3BifurcationSpec(
        total_tokens=50_000,
        global_batch_tokens=500,
        min_lr_ratio=0.05,
        track_b_mode="fork_from_track_a_wsd_plateau",
        track_b_branch_tokens_override=1_500,
        open_ended_wsd_plateau=True,
        warmup_tokens_override=500,
        seed=20261210,
    )
    cfg_trig_a = FlagshipConfig(
        run_id="s3_5_open_ended_operator_trig_a",
        track=TRACK_A_ID,
        model_spec=toy_champ,
        bifurcation_spec=trig_bspec,
        objective="mlm_15",
        struct_batch_ratio=0.50,
        micro_batch_size=2,
        pack_max_tokens=1024,
        target_global_real_tokens=500,
        open_ended_wsd_plateau=True,
        optimizer="muon",
        precision="fp32",
        eval_every_steps=2,
        eval_arm_id="M2000",
        eval_batch_size=4,
        checkpoint_every_steps=1,
        seed=20261210,
    )
    paths_trig_a = resolve_flagship_paths(trig_out_dir, track=TRACK_A_ID, run_id=cfg_trig_a.run_id)

    # 1) Run 3 plateau steps and pause
    p1 = execute_flagship_run(
        cfg_trig_a,
        output_dir=trig_out_dir,
        megacorpus_root=mega_root,
        natural_bundle_dir=bundle_dir,
        ctx=ctx,
        stop_after_steps=3,
    )
    assert p1["status"] == "paused"
    assert p1["pause_reason"] == "stop_after_steps"
    assert p1["cooldown_start_realized_tokens"] is None
    assert not paths_trig_a.fork_checkpoint_path.exists()

    # 1b) The operator stop file pauses after exactly one more step, seals `ckpt_latest.pt` and is consumed
    stop_p = trig_out_dir / OPERATOR_STOP_FILENAME
    stop_p.write_text(json.dumps({"reason": "operator pause"}), encoding="utf-8")
    p1b = execute_flagship_run(
        cfg_trig_a,
        output_dir=trig_out_dir,
        megacorpus_root=mega_root,
        natural_bundle_dir=bundle_dir,
        ctx=ctx,
    )
    assert p1b["status"] == "paused" and p1b["pause_reason"] == "operator_stop_file"
    assert p1b["global_step"] == p1["global_step"] + 1
    assert not stop_p.exists()
    resumed_ck = torch.load(paths_trig_a.latest_checkpoint_path, map_location="cpu", weights_only=False)
    assert int(resumed_ck["realized_tokens_seen"]) == p1b["realized_tokens_seen"]
    hb_p1b = json.loads(paths_trig_a.live_heartbeat_path.read_text(encoding="utf-8"))
    assert hb_p1b["realized_tokens_seen"] == p1b["realized_tokens_seen"]
    assert hb_p1b["realized_tokens_per_sec"] > 0.0 and hb_p1b["rank0_cuda_max_allocated_gib"] is None

    # 2) Strip all new checkpoint fields from `ckpt_latest.pt` to prove backward-compatible legacy checkpoint resume!
    legacy_ckpt = torch.load(paths_trig_a.latest_checkpoint_path, map_location="cpu", weights_only=False)
    for new_key in (
        "branch_start_realized_tokens",
        "branch_realized_tokens_seen",
        "realized_padded_slots_seen",
        "fork_sealed",
        "cooldown_start_realized_tokens",
        "cooldown_trigger_reason",
        "online_slope_consecutive_hits",
    ):
        legacy_ckpt.pop(new_key, None)
    legacy_ckpt["data_stream_cursor"].pop("realized_tokens_seen", None)
    torch.save(legacy_ckpt, paths_trig_a.latest_checkpoint_path)
    _atomic_write_sha256_sidecar(paths_trig_a.latest_checkpoint_path)

    # 3) Place `trigger_wsd_bifurcation.json` in `output_dir`, run 2 steps (step 4 seals fork & starts cooldown, step 5 is mid-cooldown!)
    (trig_out_dir / WSD_OPERATOR_TRIGGER_FILENAME).write_text(
        json.dumps({"operator_action": "seal_fork_and_start_cooldown"}),
        encoding="utf-8",
    )
    p2 = execute_flagship_run(
        cfg_trig_a,
        output_dir=trig_out_dir,
        megacorpus_root=mega_root,
        natural_bundle_dir=bundle_dir,
        ctx=ctx,
        stop_after_steps=2,
    )
    assert p2["status"] == "paused"
    assert paths_trig_a.fork_checkpoint_path.is_file()
    assert p2["cooldown_trigger_reason"] == "operator_trigger_file"
    cd_start_trig = int(p2["cooldown_start_realized_tokens"])
    assert cd_start_trig > 0
    hb_mid = json.loads(paths_trig_a.live_heartbeat_path.read_text(encoding="utf-8"))
    assert 0.05 < float(hb_mid["lr_multiplier"]) < 1.0
    assert hb_mid["consumed_tokens"] == hb_mid["realized_tokens_seen"]

    # 4) Resume mid-cooldown and finish Track A cleanly!
    sum_trig_a = execute_flagship_run(
        cfg_trig_a,
        output_dir=trig_out_dir,
        megacorpus_root=mega_root,
        natural_bundle_dir=bundle_dir,
        ctx=ctx,
    )
    assert sum_trig_a["status"] == "complete"
    assert sum_trig_a["training_geometry"]["cooldown_start_realized_tokens"] == cd_start_trig
    assert sum_trig_a["realized_tokens_seen"] >= cd_start_trig + open_ended_cooldown_tokens(cd_start_trig, 0.20)
    assert sum_trig_a["final_milestone"]["lr_multiplier"] == pytest.approx(0.05)
    assert sum_trig_a["final_data_stream_cursor"]["consumed_tokens"] == sum_trig_a["realized_tokens_seen"]

    # 5) Fork Track B from the dynamic open-ended plateau `ckpt_wsd_bifurcation_fork.pt` via CLI flags!
    rc_trig_b = run_flagship_cli(
        [
            "--track",
            TRACK_B_ID,
            "--track-b-mode",
            "fork_from_track_a_wsd_plateau",
            "--track-b-branch-tokens-override",
            "1500",
            "--run-id",
            "s3_5_open_ended_operator_trig_b",
            "--arch-family",
            "isd_champion_moe_attnres_se3",
            "--scale-tier",
            "toy_64d",
            "--max-seq-len",
            "128",
            "--open-ended-wsd-plateau",
            "--total-tokens",
            "50000",
            "--warmup-tokens",
            "500",
            "--cooldown-tokens",
            "1000",
            "--milestone-checkpoint-every-tokens",
            "0",
            "--use-sequence-packing",
            "--pack-max-tokens",
            "1024",
            "--target-global-real-tokens",
            "500",
            "--struct-batch-ratio",
            "0.50",
            "--micro-batch-size",
            "2",
            "--precision",
            "fp32",
            "--eval-every-steps",
            "2",
            "--eval-batch-size",
            "4",
            "--megacorpus-root",
            str(mega_root),
            "--natural-bundle-dir",
            str(bundle_dir),
            "--output-dir",
            str(trig_out_dir),
            "--device",
            "cpu",
            "--single-gpu",
        ]
    )
    assert rc_trig_b == 0
    paths_trig_b = resolve_flagship_paths(
        trig_out_dir,
        track=TRACK_B_ID,
        run_id="s3_5_open_ended_operator_trig_b",
    )
    sum_trig_b = json.loads(paths_trig_b.summary_path.read_text(encoding="utf-8"))
    assert sum_trig_b["status"] == "complete"
    assert sum_trig_b["training_geometry"]["branch_start_realized_tokens"] == cd_start_trig
    assert sum_trig_b["training_geometry"]["branch_realized_tokens_seen"] >= 1_500
    assert sum_trig_b["realized_tokens_seen"] == cd_start_trig + sum_trig_b["training_geometry"]["branch_realized_tokens_seen"]
    assert sum_trig_b["final_data_stream_cursor"]["consumed_tokens"] == sum_trig_b["realized_tokens_seen"]
    assert sum_trig_b["final_milestone"]["lr_multiplier"] == pytest.approx(0.05)


def test_flagship_launch_settings_fail_fast_and_slope_fit(tmp_path: Path) -> None:
    toy = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128)
    open_spec = Stage3BifurcationSpec(
        total_tokens=40_000, global_batch_tokens=500, open_ended_wsd_plateau=True, warmup_tokens_override=500
    )
    hook = "eval --ckpt {ckpt_path} --out {milestones_dir}/{milestone_stem}.json --tok {realized_tokens}"
    FlagshipConfig(run_id="hook_ok", track=TRACK_A_ID, model_spec=toy, bifurcation_spec=open_spec,
                         milestone_async_eval_cmd=hook)
    with pytest.raises(ValueError, match="unknown placeholders"):
        FlagshipConfig(run_id="hook_typo", track=TRACK_A_ID, model_spec=toy, bifurcation_spec=open_spec,
                             milestone_async_eval_cmd=hook.replace("{ckpt_path}", "{checkpoint}"))
    with pytest.raises(ValueError, match="derives its cooldown"):
        FlagshipConfig(run_id="fixed_cd", track=TRACK_A_ID, model_spec=toy,
                             bifurcation_spec=dc_replace(open_spec, cooldown_tokens_override=1_000))

    base_argv = ["--track", TRACK_A_ID, "--arch-family", "isd_champion_moe_attnres_se3", "--scale-tier", "toy_64d",
                 "--open-ended-wsd-plateau", "--total-tokens", "40000"]
    with pytest.raises(SystemExit, match="--milestone-checkpoint-every-tokens.*--online-slope-threshold.*--warmup-tokens"):
        build_flagship_config_from_args(build_flagship_parser().parse_args(base_argv))
    # The model size has no default: a launch that does not state it is refused
    with pytest.raises(SystemExit, match="Missing required launch settings: --arch-family, --scale-tier"):
        build_flagship_config_from_args(build_flagship_parser().parse_args(
            ["--track", TRACK_A_ID, "--total-tokens", "40000", "--milestone-checkpoint-every-tokens", "5000"]
        ))
    by_count = build_flagship_config_from_args(build_flagship_parser().parse_args(
        ["--arch-family", "isd_champion_moe_attnres_se3", "--scale-tier", "30000000", "--total-tokens", "40000",
         "--milestone-checkpoint-every-tokens", "5000", "--max-seq-len", "128"]
    ))
    assert by_count.model_spec.scale_tier == "p_30m"  # an integer is a total parameter count
    cfg = build_flagship_config_from_args(build_flagship_parser().parse_args(
        [*base_argv, "--milestone-checkpoint-every-tokens", "5000", "--online-slope-threshold", "0.01",
         "--warmup-tokens", "500"]
    ))
    assert cfg.run_id.startswith("flagship_") and cfg.online_slope_window == 6
    # With an epoch plan the epoch is the milestone: the interval is not asked for, and the batch must be explicit
    plan_file = tmp_path / "epoch_plan.json"
    plan_file.write_text(json.dumps({
        "staged_tokens": dict.fromkeys(("annotated_family", "source_cluster", "cluster_less", "structure")),
        "sequence_token_budgets": dict.fromkeys(("annotated_family", "source_cluster", "cluster_less")),
        "max_per_family": 64, "max_per_source_cluster": 1,
    }), encoding="utf-8")
    plan_argv = [*base_argv, "--online-slope-threshold", "0.01", "--warmup-tokens", "500", "--epoch-plan-json", str(plan_file)]
    with pytest.raises(ValueError, match="epoch_plan needs global_batch_items"):
        build_flagship_config_from_args(build_flagship_parser().parse_args(plan_argv))
    planned = build_flagship_config_from_args(build_flagship_parser().parse_args([*plan_argv, "--global-batch-items", "8"]))
    assert planned.epoch_plan["max_per_family"] == 64 and planned.milestone_checkpoint_every_tokens == 0

    xs = [0.5, 1.0, 1.5, 2.0]
    assert least_squares_slope(xs, [2.0 * x + 1.0 for x in xs]) == (pytest.approx(2.0), pytest.approx(0.0, abs=1e-12))
    slope, se = least_squares_slope(xs, [1.0, 1.2, 1.1, 1.3])
    assert slope == pytest.approx(0.16) and se > 0.0


# --------------------------------------------------------------------------- #
# 7. Streaming Write-Through SHA-256 Checkpointing (Zero Disk Re-Read) & 35-Min Rolling Cadence
# --------------------------------------------------------------------------- #


def test_streaming_write_through_sha256_zero_reread_and_35min_checkpoint_cadence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (b) Verify relaxed 35-minute (2100.0s, inside 30-45 min window) & 1000-step default rolling checkpoint cadence
    toy_ms = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128)
    bspec = Stage3BifurcationSpec(total_tokens=20_000, global_batch_tokens=1_000)
    default_cfg = FlagshipConfig(
        run_id="s3_5_default_cadence_check",
        track=TRACK_A_ID,
        model_spec=toy_ms,
        bifurcation_spec=bspec,
    )
    assert default_cfg.checkpoint_interval_sec == pytest.approx(2100.0)
    assert 1800.0 <= default_cfg.checkpoint_interval_sec <= 2700.0
    assert default_cfg.checkpoint_every_steps == 1000

    # Also verify `from_dict` fallback defaults and CLI parser defaults
    cfg_raw = default_cfg.to_dict()
    cfg_raw.pop("checkpoint_interval_sec")
    cfg_raw.pop("checkpoint_every_steps")
    restored_cfg = FlagshipConfig.from_dict(cfg_raw)
    assert restored_cfg.checkpoint_interval_sec == pytest.approx(2100.0)
    assert restored_cfg.checkpoint_every_steps == 1000

    cli_cfg = build_flagship_config_from_args(
        build_flagship_parser().parse_args(
            ["--arch-family", "isd_champion_moe_attnres_se3", "--scale-tier", "toy_64d", "--total-tokens", "40000",
             "--milestone-checkpoint-every-tokens", "0"]
        )
    )
    assert cli_cfg.checkpoint_interval_sec == pytest.approx(2100.0)
    assert cli_cfg.checkpoint_every_steps == 1000

    # (a) Verify `atomic_torch_save_streaming_sha256` writes a `torch.load`-able `.pt` + bit-exact `.sha256`
    # WITHOUT calling `sha256_file` on disk!
    model = PanModalArenaModel(toy_ms)
    ckpt_payload = {
        "schema": ARENA_CHECKPOINT_SCHEMA,
        "global_step": 42,
        "realized_tokens_seen": 50_400_000,
        "model_state_dict": model.state_dict(),
        "extra_tensor": torch.linspace(-3.0, 3.0, steps=4097, dtype=torch.float32),
    }
    ckpt_p = tmp_path / "checkpoints" / "streaming_test.pt"

    def _forbid_sha256_file(path: Path | str, *_args: Any, **_kwargs: Any) -> str:
        raise AssertionError(f"Forbidden secondary disk re-read via sha256_file({path!r}) during streaming save!")

    monkeypatch.setattr(panmodal_training_mod, "sha256_file", _forbid_sha256_file)
    streamed_digest = atomic_torch_save_streaming_sha256(ckpt_p, ckpt_payload)
    monkeypatch.undo()

    sidecar_p = Path(f"{ckpt_p}.sha256")
    assert ckpt_p.is_file() and sidecar_p.is_file()
    disk_digest = sha256_file(ckpt_p)
    assert streamed_digest == disk_digest
    assert sidecar_p.read_text(encoding="utf-8") == f"{disk_digest}  {ckpt_p.name}\n"

    loaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert loaded["global_step"] == 42
    assert loaded["realized_tokens_seen"] == 50_400_000
    assert torch.equal(loaded["extra_tensor"], ckpt_payload["extra_tensor"])
    for k_param, t_val in ckpt_payload["model_state_dict"].items():
        assert torch.equal(loaded["model_state_dict"][k_param], t_val)

    # Also verify `save_atomic_wsd_bifurcation_fork_checkpoint` never calls `sha256_file` on any `.pt` file!
    plan = build_wsd_bifurcation_plan(bspec)
    orig_sha256_file = sha256_file

    def _forbid_pt_sha256_reread(path: Path | str, *args: Any, **kwargs: Any) -> str:
        p_str = str(path)
        if ".pt" in p_str:
            raise AssertionError(f"Forbidden .pt disk re-read via sha256_file({p_str!r})!")
        return orig_sha256_file(Path(path), *args, **kwargs)

    monkeypatch.setattr(panmodal_training_mod, "sha256_file", _forbid_pt_sha256_reread)
    monkeypatch.setattr(dual_track_index_mod, "sha256_file", _forbid_pt_sha256_reread)
    fork_dir = tmp_path / "fork_ckpts"
    fork_manifest = save_atomic_wsd_bifurcation_fork_checkpoint(
        fork_dir,
        {
            "run_id": "s3_5_default_cadence_check",
            "lr_multiplier_at_fork": 1.0,
            "model_state_dict": model.state_dict(),
        },
        plan=plan,
    )
    monkeypatch.undo()

    fork_ckpt_p = fork_dir / plan.spec.fork_checkpoint_filename
    assert fork_manifest["checkpoint_sha256"] == sha256_file(fork_ckpt_p)
    loaded_fork, b_cur = load_verified_wsd_bifurcation_fork_checkpoint(fork_ckpt_p)
    assert loaded_fork["wsd_bifurcation"]["lr_multiplier_at_bifurcation"] == pytest.approx(1.0)
    assert b_cur.active_track_id == TRACK_B_ID
