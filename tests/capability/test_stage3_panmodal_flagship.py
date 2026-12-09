"""CPU unit & end-to-end integration tests for WSD 75% fork retention, Stage-3 Dual-Track Flagship trainer, and Eq. (4) sizing."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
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

from scripts.capability.panmodal_arena.build_panmodal_zero_leakage_corpus import (  # noqa: E402
    _make_synthetic_helical_pdb_text,
    save_fast_packed_split_npz,
)
from scripts.capability.panmodal_arena.compute_s3_5_flagship_sizing import (  # noqa: E402
    S3_5_SIZING_SCHEMA,
    main as compute_s3_5_sizing_cli,
)
from scripts.capability.panmodal_arena.run_stage3_panmodal_flagship import (  # noqa: E402
    main as run_stage3_flagship_cli,
)
from scripts.capability.panmodal_arena.run_step1_arena import (  # noqa: E402
    main as run_step1_arena_cli,
    write_arena_queue_json,
)
from src.capability.panmodal_arena.dual_track_index import (  # noqa: E402
    CORPUS_TRACK_OPEN_COMPARABLE_COMPLEMENT,
    SEQ_BASE_DIRNAME,
    SEQ_COMPLEMENT_DIRNAME,
    STRUCT3D_BASE_DIRNAME,
    STRUCT3D_COMPLEMENT_DIRNAME,
    TRACK_A_DEFAULT_INDEX_FILENAME,
    TRACK_A_ID,
    TRACK_B_DEFAULT_INDEX_FILENAME,
    TRACK_B_ID,
    Stage3BifurcationSpec,
    build_stage3_dual_track_indices,
    load_verified_wsd_bifurcation_fork_checkpoint,
)
from src.capability.panmodal_arena.megacorpus import (  # noqa: E402
    encode_aa20_bytes,
    family_str_to_uint32,
    parse_ncaco_pdb_bytes,
    seq_hash64,
    shannon_entropy_bits_fast,
    write_sequence_megacorpus_shard,
    write_struct3d_megacorpus_shard,
)
from src.capability.panmodal_arena.models import PanModalArenaModel  # noqa: E402
from src.capability.panmodal_arena.spec import (  # noqa: E402
    ARENA_CHECKPOINT_SCHEMA,
    ARENA_RUN_RECEIPT_SCHEMA,
    CHAMPION_ISD_CANDIDATE_FAMILIES,
    ONLINE_DELTA_CAL_GUARDRAIL,
    ArenaRunSpec,
    build_toy_arena_spec,
)
from src.capability.panmodal_arena.stage3_flagship import (  # noqa: E402
    STAGE3_TRACK_A_SUMMARY_SCHEMA,
    STAGE3_TRACK_B_SUMMARY_SCHEMA,
    Stage3FlagshipConfig,
    execute_stage3_flagship_run,
    resolve_stage3_flagship_paths,
)
from src.capability.panmodal_arena.training import execute_arena_run  # noqa: E402
from src.capability.provenance import canonical_config_snapshot_and_sha256  # noqa: E402
from src.capability.supply_demand.corpus import (  # noqa: E402
    BUNDLE_SCHEMA,
    AnnotatedSequence,
    atomic_write_json_with_sha256,
    sha256_file,
)
from src.capability.supply_demand.spec import AA20  # noqa: E402
from src.capability.supply_demand.training import setup_distributed  # noqa: E402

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
    atomic_write_json_with_sha256(m_path, doc)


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


def _build_mini_stage2_natural_bundle(bundle_dir: Path, *, arm_id: str = "M2000") -> Path:
    """Create a compact zero-leakage `Stage2Bundle` with 3-tier splits, 4 3D domains, and MegaScale WTs."""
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
    atomic_write_json_with_sha256(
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

    atomic_write_json_with_sha256(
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
# 1. Step-1 / Step-2 WSD 75% Fork Checkpoint Retention, SHA-256 Invariance, & SIGTERM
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

    # Verify CLI forwarding (`--save-wsd-plateau-checkpoint --wsd-plateau-fraction 0.75`) in `run_step1_arena.py`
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
    rc_cli = run_step1_arena_cli(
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


# --------------------------------------------------------------------------- #
# 2. End-to-End Stage-3 Dual-Track Flagship Lifecycle (Track A -> Preempt -> Resume -> 75% Fork -> Track B)
# --------------------------------------------------------------------------- #


def test_stage3_dual_track_flagship_lifecycle_preemption_resume_and_track_b_fork(tmp_path: Path) -> None:
    mega_root = tmp_path / "megacorpus"
    idx_docs = _build_toy_dual_track_megacorpus(mega_root)
    assert idx_docs[TRACK_A_ID]["total_sequences"] == 16
    assert idx_docs[TRACK_A_ID]["total_structures_3d"] == 8
    assert idx_docs[TRACK_B_ID]["total_sequences"] == 24
    assert idx_docs[TRACK_B_ID]["total_structures_3d"] == 12

    bundle_dir = _build_mini_stage2_natural_bundle(tmp_path / "nat_bundle", arm_id="M2000")
    out_dir = tmp_path / "stage3_flagship_out"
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
    cfg_a = Stage3FlagshipConfig(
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
    paths_a = resolve_stage3_flagship_paths(out_dir, track=TRACK_A_ID, run_id=cfg_a.run_id)

    # Step 1: Run first 7 steps and simulate Spot slice boundary (`stop_after_steps=7`)
    paused_a = execute_stage3_flagship_run(
        cfg_a,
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

    # Step 2: Resume from step 7 and trigger real POSIX `SIGTERM` during step 12 forward (after step 11 completes)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    fwd_seen = {"n": 0}
    orig_fwd = PanModalArenaModel.forward

    def _sigterm_mid_track_a(self: PanModalArenaModel, *args: Any, **kwargs: Any) -> Any:
        out = orig_fwd(self, *args, **kwargs)
        if self.training:
            fwd_seen["n"] += 1
            # grad_accum == 2 micro-batches per step -> 8 training forwards = 4 completed steps (7 -> 11), 9th is step 12
            if fwd_seen["n"] == 9:
                signal.raise_signal(signal.SIGTERM)
        return out

    PanModalArenaModel.forward = _sigterm_mid_track_a  # type: ignore[method-assign]
    try:
        with pytest.raises(SystemExit) as exc_sig:
            execute_stage3_flagship_run(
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

    # Step 3: Resume Track A from step 11 -> seals `ckpt_wsd_bifurcation_fork.pt` at step 15 (75%) -> completes step 20!
    summary_a = execute_stage3_flagship_run(
        cfg_a,
        output_dir=out_dir,
        megacorpus_root=mega_root,
        natural_bundle_dir=bundle_dir,
        ctx=ctx,
    )
    assert summary_a["schema"] == STAGE3_TRACK_A_SUMMARY_SCHEMA
    assert summary_a["status"] == "complete"
    assert summary_a["training_geometry"]["final_global_step"] == 20
    assert summary_a["training_geometry"]["completed_branch_steps"] == 20
    assert paths_a.summary_path.is_file() and Path(f"{paths_a.summary_path}.sha256").is_file()
    assert paths_a.fork_checkpoint_path.is_file() and Path(f"{paths_a.fork_checkpoint_path}.sha256").is_file()
    assert paths_a.fork_manifest_path.is_file() and Path(f"{paths_a.fork_manifest_path}.sha256").is_file()

    # Verify milestone evaluations at steps 10 and 20 recorded marginal slopes & online Delta_cal guardrail
    ms_a = summary_a["milestones"]
    assert [m["global_step"] for m in ms_a] == [10, 20]
    assert ms_a[0]["d_delta_h_univ_cal_dt"] is None
    assert ms_a[1]["d_delta_h_univ_cal_dt"] is not None
    assert ms_a[1]["d_delta_h_spec_cal_dt"] is not None
    assert summary_a["online_guardrail"]["threshold_bits"] == pytest.approx(ONLINE_DELTA_CAL_GUARDRAIL)

    # Verify immutable 75% WSD fork checkpoint payload & cursor state
    fork_payload, b_cursor = load_verified_wsd_bifurcation_fork_checkpoint(paths_a.fork_checkpoint_path)
    assert fork_payload["global_step"] == 15
    assert fork_payload["lr_multiplier_at_fork"] == pytest.approx(1.0)
    assert b_cursor.active_track_id == TRACK_B_ID
    assert b_cursor.active_index_relpath == TRACK_B_DEFAULT_INDEX_FILENAME
    assert b_cursor.forked_from_track_a_step == 15

    # Compare resumed Track A step count & cursor against an uninterrupted 20-step reference run (zero duplicate steps!)
    ref_out_dir = tmp_path / "stage3_ref_uninterrupted"
    ref_summary = execute_stage3_flagship_run(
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
    cfg_b = Stage3FlagshipConfig(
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
    atomic_write_json_with_sha256(cfg_b_path, cfg_b.to_dict())

    rc_b = run_stage3_flagship_cli(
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

    paths_b = resolve_stage3_flagship_paths(out_dir, track=TRACK_B_ID, run_id=cfg_b.run_id)
    assert paths_b.summary_path.is_file() and Path(f"{paths_b.summary_path}.sha256").is_file()
    summary_b = json.loads(paths_b.summary_path.read_text(encoding="utf-8"))
    assert summary_b["schema"] == STAGE3_TRACK_B_SUMMARY_SCHEMA
    assert summary_b["status"] == "complete"
    assert summary_b["corpus_index_summary"]["track_id"] == TRACK_B_ID
    assert summary_b["corpus_index_summary"]["total_sequences"] == 24
    assert summary_b["corpus_index_summary"]["total_structures_3d"] == 12
    assert summary_b["training_geometry"]["branch_start_step"] == 15
    assert summary_b["training_geometry"]["completed_branch_steps"] == 5
    assert summary_b["training_geometry"]["final_global_step"] == 20
    assert summary_b["final_data_stream_cursor"]["forked_from_track_a_step"] == 15
    assert summary_b["wsd_fork_artifact"]["bifurcation_step"] == 15
    assert len(summary_b["milestones"]) == 1
    assert summary_b["milestones"][0]["global_step"] == 20
    assert summary_b["milestones"][0]["lr_multiplier"] == pytest.approx(0.05)

    # Step 5: Verify sparse token-interval `ckpt_tok_*.pt` persistence, standalone `milestones/*.json` archival,
    # and `--init-from-steady-checkpoint` fast short-cooldown fork!
    ms_out_dir = tmp_path / "stage3_sparse_ms_out"
    cfg_ms = Stage3FlagshipConfig(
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
    paths_ms = resolve_stage3_flagship_paths(ms_out_dir, track=TRACK_A_ID, run_id=cfg_ms.run_id)
    summary_ms = execute_stage3_flagship_run(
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
    assert "delta_h_univ_cal" in sample_arch["milestone"]
    assert "Delta_cal" in sample_arch["milestone"]


# --------------------------------------------------------------------------- #
# 3. Data-Driven Eq. (4) Single-Shot Sizing CLI (`compute_s3_5_flagship_sizing.py`)
# --------------------------------------------------------------------------- #


def _write_fixture_receipt(runs_dir: Path, payload: dict[str, Any]) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json_with_sha256(runs_dir / f"{payload['run_id']}.json", payload)


def test_compute_s3_5_flagship_sizing_cli_synthetic_and_live_receipts(tmp_path: Path) -> None:
    mega_root = tmp_path / "megacorpus_sizing"
    _build_toy_dual_track_megacorpus(mega_root)

    step1_runs = tmp_path / "step1_runs"
    step2_runs = tmp_path / "step2_runs"
    hetero_runs = tmp_path / "hetero_runs"

    # Populate complete Step-1 `sat3600` pure-random, `synthetic_gt_100m`, `synthetic_gt_hetero`,
    # and Step-2 `M500 / M1000 / M2000` natural receipts for both Champion families!
    for fam in CHAMPION_ISD_CANDIDATE_FAMILIES:
        is_no_engram = fam == "isd_champion_moe_attnres_se3"
        c_asym = 0.69 if is_no_engram else 0.63

        _write_fixture_receipt(
            step1_runs,
            {
                "schema": ARENA_RUN_RECEIPT_SCHEMA,
                "status": "complete",
                "run_id": f"step1_purerand_2m_sat3600_{fam}_mlm_15",
                "pool_type": "pure_random",
                "parameter_counts": {"P_total": 2_000_000, "P_active": 850_000},
                "run_spec": {"epochs": 3600, "model_spec": {"arch_family": fam, "scale_tier": "2m"}},
                "milestones": [
                    {
                        "epoch": ep,
                        "c_total_bpp": float(c_asym * ((ep**1.6) / ((550.0**1.6) + (ep**1.6)))),
                    }
                    for ep in (50, 200, 400, 800, 1200, 1800, 2400, 3000, 3600)
                ],
            },
        )

        for bench_dir, tag, dh_u in (
            (step1_runs, "synthetic_gt_100m_arena", 1.38 if is_no_engram else 1.35),
            (hetero_runs, "synthetic_gt_hetero", 1.29 if is_no_engram else 1.26),
        ):
            fin_syn = {
                "epoch": 24,
                "delta_h_univ_cal": dh_u,
                "delta_h_spec_cal": 0.22,
                "Delta_cal": 0.0015,
                "lr_contact_p_at_l": 0.24,
                "lr_contact_auroc": 0.84,
                "final_burial_r2": 0.66,
                "peak_burial_r2": 0.66,
                "erasure_drop": 0.0,
                "ddg_unseen_spearman": 0.71,
                "b_ext_3d_cal": 0.25,
                "b_ext_homolog_cal": 0.08,
            }
            _write_fixture_receipt(
                bench_dir,
                {
                    "schema": ARENA_RUN_RECEIPT_SCHEMA,
                    "status": "complete",
                    "run_id": f"step1_{tag}_{fam}",
                    "pool_type": "synthetic",
                    "parameter_counts": {"P_total": 95_000_000, "P_active": 35_000_000},
                    "online_guardrail": {"max_delta_cal_observed": 0.0015, "guardrail_violated": False},
                    "run_spec": {
                        "epochs": 24,
                        "extra_tags": {"arena_track": tag},
                        "model_spec": {"arch_family": fam, "scale_tier": "35m_iso_active"},
                    },
                    "milestones": [{"epoch": 4, "delta_h_univ_cal": dh_u * 0.82, "Delta_cal": 0.001}, fin_syn],
                    "final_milestone": fin_syn,
                },
            )

        # Sublinear K_spec(M) ~ M^0.78 => delta_h_spec_cal(M) ~ M^(-0.22)
        for m_val in (500, 1000, 2000):
            dh_univ_nat = 0.328 if is_no_engram else 0.321
            dh_spec_nat = (0.072 if is_no_engram else 0.071) * ((float(m_val) / 500.0) ** (-0.22))
            fin_nat = {
                "epoch": 24,
                "arm_id": f"M{m_val}",
                "delta_h_univ_cal": dh_univ_nat,
                "delta_h_spec_cal": dh_spec_nat,
                "delta_h_res": 0.032,
                "Delta_cal": 0.0002,
                "b_ext_3d_cal": 0.268,
                "b_ext_homolog_cal": 0.022,
                "ddg_unseen_spearman": 0.155,
                "ddg_ood_unseen_and_de_novo_spearman": 0.078,
                "ddg_overall_spearman": 0.085,
                "lr_contact_p_at_l": 0.084,
                "lr_contact_auroc": 0.72,
                "final_burial_r2": 0.25,
                "peak_burial_r2": 0.25,
                "erasure_drop": 0.0,
            }
            _write_fixture_receipt(
                step2_runs,
                {
                    "schema": ARENA_RUN_RECEIPT_SCHEMA,
                    "status": "complete",
                    "run_id": f"step2_nat_m{m_val}_35m_iso_active_{fam}_mlm_15",
                    "pool_type": "natural",
                    "parameter_counts": {"P_total": 95_000_000, "P_active": 35_000_000},
                    "online_guardrail": {"max_delta_cal_observed": 0.0002, "guardrail_violated": False},
                    "run_spec": {
                        "epochs": 24,
                        "natural_arm_id": f"M{m_val}",
                        "model_spec": {"arch_family": fam, "scale_tier": "35m_iso_active"},
                    },
                    "milestones": [fin_nat],
                    "final_milestone": fin_nat,
                },
            )

    sizing_out = tmp_path / "s3_5_calibration_and_sizing.json"
    rc = compute_s3_5_sizing_cli(
        [
            "--step1-runs-dir",
            str(step1_runs),
            "--step2-runs-dir",
            str(step2_runs),
            "--hetero-runs-dir",
            str(hetero_runs),
            "--track-a-index",
            str(mega_root / TRACK_A_DEFAULT_INDEX_FILENAME),
            "--track-b-index",
            str(mega_root / TRACK_B_DEFAULT_INDEX_FILENAME),
            "--output-json",
            str(sizing_out),
            "--require-direct-champion-sat3600",
            "--require-all-champion-subsets",
            "--n-bootstrap",
            "200",
        ]
    )
    assert rc == 0
    assert sizing_out.is_file() and Path(f"{sizing_out}.sha256").is_file()
    doc = json.loads(sizing_out.read_text(encoding="utf-8"))
    assert doc["schema"] == S3_5_SIZING_SCHEMA
    assert doc["locked_champion_family"] == "isd_champion_moe_attnres_se3"
    assert doc["superfamily_demand_extrapolation"]["demand_fit_source"] == "locked_champion_subsets"
    assert doc["superfamily_demand_extrapolation"]["alpha_hat"] == pytest.approx(0.78, abs=0.02)

    eq4 = doc["eq4_single_shot_sizing"]
    p_pure = eq4["pure_sequence_b_ext_0_regime"]["P_total_star_realized"]
    p_cond = eq4["panmodal_conditioned_regime"]["P_total_star_realized"]
    assert p_pure > p_cond > 250_000
    assert 0.90 <= eq4["pure_sequence_b_ext_0_regime"]["eta_realized"] <= 1.10
    assert TRACK_A_ID in doc["stage3_megacorpus_tracks"]
    assert TRACK_B_ID in doc["stage3_megacorpus_tracks"]

    # Verify `run_stage3_panmodal_flagship.py --sizing-json` dry-run consumes `s3_5_calibration_and_sizing.json`!
    emitted_cfg = tmp_path / "emitted_flagship_cfg.json"
    rc_dry = run_stage3_flagship_cli(
        [
            "--sizing-json",
            str(sizing_out),
            "--track",
            "track_a_zero_leakage",
            "--write-config-json",
            str(emitted_cfg),
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    assert emitted_cfg.is_file()
    cfg_loaded = Stage3FlagshipConfig.from_dict(json.loads(emitted_cfg.read_text(encoding="utf-8")))
    assert cfg_loaded.model_spec.arch_family == "isd_champion_moe_attnres_se3"

    # Also verify live repository receipts (if present on disk) parse cleanly into tmp_path without touching output/!
    live_root = REPO_ROOT / "output" / "canonical" / "s3_5_panmodal_flagship"
    if (live_root / "step1_dual_pool" / "runs").is_dir() and (live_root / "step2_natural_subsets" / "runs").is_dir():
        live_out = tmp_path / "live_s3_5_sizing_check.json"
        rc_live = compute_s3_5_sizing_cli(
            [
                "--step1-runs-dir",
                str(live_root / "step1_dual_pool" / "runs"),
                "--step2-runs-dir",
                str(live_root / "step2_natural_subsets" / "runs"),
                "--megacorpus-index-dir",
                str(live_root / "megacorpus_indices"),
                "--output-json",
                str(live_out),
                "--n-bootstrap",
                "100",
            ]
        )
        assert rc_live == 0
        live_doc = json.loads(live_out.read_text(encoding="utf-8"))
        assert live_doc["locked_champion_family"] in CHAMPION_ISD_CANDIDATE_FAMILIES
        assert live_doc["eq4_single_shot_sizing"]["K_useful_full_bits"] > 0.0
