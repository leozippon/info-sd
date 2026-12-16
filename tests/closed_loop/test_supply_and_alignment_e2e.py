"""End-to-end CPU tests for supply calibration, alignment dynamics + probes, LR calibration, and plotting."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.closed_loop.analyze_closed_loop import summarize_and_plot
from scripts.closed_loop.calibrate_lr_grid import calibrate_lr_grid
from src.infosd.closed_loop.alignment import (
    AlignmentRunConfig,
    compute_theoretical_p_star,
    run_alignment_experiment,
)
from src.infosd.closed_loop.backbone import H_0, VOCAB_AA, resolve_calibrated_lrs
from src.infosd.closed_loop.data import AA20, ClosedLoopCorpus
from src.infosd.closed_loop.probes import evaluate_mutation_ranking_probes
from src.infosd.closed_loop.supply import (
    SupplyCalibrationConfig,
    default_max_epochs_for_objective,
    default_peak_lr_for_d_model,
    evaluate_supply_receipt,
    require_comparable_supply_ladder,
    run_supply_calibration,
)


def _make_toy_3d_corpus(n_clusters: int, n_per: int, seq_len: int = 36, seed: int = 11) -> ClosedLoopCorpus:
    rng = np.random.Generator(np.random.PCG64(seed))
    seqs, cids, fids, cas, s3dis = [], [], [], [], []
    for c in range(n_clusters):
        base_seq = rng.integers(0, VOCAB_AA, size=seq_len, dtype=np.uint8)
        base_3di = rng.integers(0, VOCAB_AA, size=seq_len, dtype=np.uint8)
        # Compact hairpin/toroid 3D chain so long-range |i-j| >= 24 contacts (< 8.5 A) exist
        t_ang = np.linspace(0.0, 2.0 * np.pi, seq_len, dtype=np.float32) + rng.uniform(0.0, 0.5)
        ca = np.stack([5.0 * np.cos(t_ang), 5.0 * np.sin(t_ang), 2.5 * np.sin(2.0 * t_ang)], axis=-1)
        for _ in range(n_per):
            s = base_seq.copy()
            fl = rng.random(seq_len) < 0.1
            s[fl] = rng.integers(0, VOCAB_AA, size=int(fl.sum()), dtype=np.uint8)
            seqs.append(s)
            cids.append(f"c_{c}")
            fids.append(f"f_{c}")
            cas.append(ca)
            s3dis.append(base_3di.copy())
    return ClosedLoopCorpus.from_sequences(
        seqs, cluster_ids=cids, fold_ids=fids, ca_coords_list=cas, struct_3di_list=s3dis
    )


@pytest.mark.parametrize("objective", ["ar", "mlm_15", "oa_uniform"])
def test_supply_calibration_mini_e2e(objective: str) -> None:
    """Verify unsaturated random pool construction (D*H0/P >= 7.0), 3-set eval, and plateau fields."""
    cfg = SupplyCalibrationConfig(
        n_layers=1,
        objective=objective,
        optimizer="muon",
        precision="fp32",
        target_bits_per_param=7.20,
        seq_len=32,
        steps_per_epoch=4,
        micro_batch_seqs=16,
        warmup_epochs=1,
        min_epochs_before_plateau=2,
        max_epochs=6,
        seed=123,
    )
    res = run_supply_calibration(cfg, device="cpu")
    assert res["D_H0_over_P"] >= 7.0
    assert res["c_inf"] >= 0.0
    assert len(res["c_inf_per_set"]) == 3
    assert "converged_plateau" in res and "late_loss_slope" in res
    assert len(res["trajectory"]) >= 2


def _converged_supply_status(c_inf: float = 1.0) -> dict:
    """Verified-supply stamp from a synthetic plateaued, high-headroom receipt (see test_supply_capacity_gates)."""
    doc = {
        "experiment": "supply_capacity_calibration",
        "objective": "mlm_15",
        "n_layers": 1,
        "P": 1000,
        "P_core": 1000,
        "D": 10_000,
        "H_0": 10.0 * c_inf,
        "c_inf": c_inf,
        "peak_lr": 3.0e-3,
        "lr_scaling_mode": "smooth_width",
        "trajectory": [{"epoch": 50, "c": c_inf}, {"epoch": 100, "c": c_inf}],
    }
    return require_comparable_supply_ladder(
        [evaluate_supply_receipt(doc, source="supply_synthetic.json")], ladder="supply_c_test"
    )


def test_alignment_dynamics_and_analysis_e2e(tmp_path: Path) -> None:
    """Verify P*, 3-set alignment, 3Di vs SE3 full-time modes, integer probes, and semantic figures."""
    p_star = compute_theoretical_p_star(
        k_reuse_bits=300_000.0,
        c_inf_bits_per_param=1.0,
        supply_status=_converged_supply_status(1.0),
        p_model=15_000.0,
    )
    assert p_star["P_star"] == pytest.approx(300_000.0)
    assert p_star["eta"] == pytest.approx(0.05)
    assert p_star["c_inf_provisional"] is False

    train_c = _make_toy_3d_corpus(8, 4, seq_len=36, seed=1)
    hom_sets = [_make_toy_3d_corpus(8, 2, seq_len=36, seed=10 + i) for i in range(3)]
    uf_sets = [_make_toy_3d_corpus(10, 2, seq_len=36, seed=20 + i) for i in range(3)]

    wt_seq = "".join(AA20[int(x)] for x in train_c.get_tokens(0))
    ms_payload = {
        "domains": [
            {
                "wildtype": wt_seq,
                "stratum": "natural",
                "variants": [[i, wt_seq[i], AA20[(AA20.index(wt_seq[i]) + 1) % 20], 0.1 * i] for i in range(10)],
            }
        ]
    }
    pg_payload = {
        "assays": [
            {
                "dms_id": "toy_dms",
                "cluster_id": "c_0",
                "wildtype": wt_seq,
                "variants": [[f"{wt_seq[i]}{i+1}{AA20[(AA20.index(wt_seq[i]) + 1) % 20]}", -0.2 * i] for i in range(10)],
            }
        ]
    }

    align_dir = tmp_path / "results" / "supply_demand_alignment"
    run_specs = [
        ("m64_ar", None, "m64_ar_L1"),
        ("m64_se3_mlm15", "se3_jitter", "m64_se3_L1"),
        ("m64_se3_mlm15", "discrete_3di", "m64_3di_L1"),
    ]
    for g_name, s_override, tag in run_specs:
        out_json = align_dir / f"{tag}.json"
        resume_pt = align_dir / f"ckpt_resume_{tag}.pt"
        cfg = AlignmentRunConfig(
            group_name=g_name,
            n_layers=1,
            precision="fp32",
            struct_mode_override=s_override,
            target_tokens_per_step=512,
            micro_batch_seqs=8,
            eval_batch_size=8,
            total_epochs=2,
            warmup_epochs=0.25,
            cooldown_start_epoch=1.5,
            train_eval_subsample=16,
            probe_max_geom_domains=10,
            gen_n_samples=4,
            checkpoint_epochs=(0.0, 0.5, 1.0, 2.0),
            probe_epochs=(0, 2),
        )
        res = run_alignment_experiment(
            cfg,
            train_corpus=train_c,
            h_corpus=hom_sets,
            f_corpus=uf_sets,
            p_star_info=p_star,
            megascale_payload=ms_payload,
            proteingym_payload=pg_payload,
            output_json=out_json,
            resume_ckpt_path=resume_pt,
            device="cpu",
        )
        assert out_json.is_file()
        assert Path(str(out_json) + ".sha256").is_file()
        assert not resume_pt.exists()
        assert res["se3_dropout_prob"] == 0.0
        assert res["weight_decay"] == 0.0
        assert res["n_holdout_sets_H"] == 3 and res["n_holdout_sets_F"] == 3
        assert "converged_plateau" in res and "late_loss_slope" in res
        assert len(res["checkpoints"]) == 4
        assert len(res["checkpoints"][-1]["L_H_per_set"]) == 3
        assert len(res["checkpoints"][-1]["L_F_per_set"]) == 3
        if s_override is not None:
            assert res["struct_mode"] == s_override
            assert "no_3d" in res["checkpoints"][-1]
        final_probes = res["checkpoints"][-1]["probes"]
        assert "megascale_spearman" in final_probes["mutation_ranking"]
        assert "burial_r2" in final_probes["geometric_linear_probes"]
        assert "mean_max_train_identity" in final_probes["generation"]

    dem_dir = tmp_path / "results" / "demand_measurement"
    sup_dir = tmp_path / "results" / "supply_measurement"
    dem_dir.mkdir(parents=True)
    sup_dir.mkdir(parents=True)
    for obj, c_inf, c_150 in (("mlm_15", 0.72, 0.40), ("ar", 1.0, 0.60)):
        (sup_dir / f"sup_{obj}.json").write_text(
            json.dumps(
                {
                    "experiment": "supply_capacity_calibration",
                    "objective": obj,
                    "n_layers": 1,
                    "P": 14816,
                    "c_inf": c_inf,
                    "steps_per_epoch": 25,
                    "trajectory": [
                        {"epoch": 0, "c": 0.0},
                        {"epoch": 150, "c": 0.05},
                        {"epoch": 1500, "c": c_150},
                        {"epoch": 5000, "c": c_inf},
                    ],
                }
            ),
            encoding="utf-8",
        )
    summary = summarize_and_plot(
        demand_dir=dem_dir,
        supply_dir=sup_dir,
        alignment_dir=align_dir,
        figures_dir=tmp_path / "figures",
        tables_dir=tmp_path / "tables",
    )
    assert all(
        r["eta_c_inf"] is not None
        and r["eta_c_150"] is not None
        and r["eta_c_150"] < r["eta_c_inf"]
        and r["P_star_c_150"] > r["P_star_c_inf"]
        for r in summary["alignment_rows"]
    )
    fig_names = {Path(p).name for p in summary["figures_written"]}
    for expected in (
        "supply-invariance.png",
        "supply-demand-collapse.png",
        "window-entropy-dynamics-empirical.png",
        "undercapacity-scaling-empirical.png",
        "overcapacity-scaling-empirical.png",
        "overtraining-degradation-collapse.png",
    ):
        assert expected in fig_names
    for fig_p in summary["figures_written"]:
        assert Path(fig_p).is_file()


def test_calibrate_lr_grid_and_consumption(tmp_path: Path) -> None:
    """Verify short-run LR grid calibration emits calibrated_lr_table.json consumed by runners."""
    tbl_path = tmp_path / "calibrated_lr_table.json"
    table = calibrate_lr_grid(
        layers=(1, 2),
        objectives=("mlm_15",),
        lr_mults=(0.5, 1.0),
        n_steps=4,
        batch_tokens=2048,
        micro_batch_seqs=16,
        precision="fp32",
        device="cpu",
        output_json=tbl_path,
        # A 4-step sweep picks a noise-dominated multiplier per depth; the monotonicity rule itself
        # is covered deterministically in test_supply_capacity_gates.
        allow_non_monotone_lr_mult=True,
    )
    assert tbl_path.is_file()
    assert Path(str(tbl_path) + ".sha256").is_file()
    picked = table["entries"]["mlm_15"]["1"]
    a_res, m_res = resolve_calibrated_lrs(1, "mlm_15", lr_table_path=tbl_path)
    assert a_res == pytest.approx(picked["adamw_lr"])
    assert m_res == pytest.approx(picked["muon_lr"])

    sup_res = run_supply_calibration(
        SupplyCalibrationConfig(
            n_layers=1,
            objective="mlm_15",
            precision="fp32",
            lr_table_path=tbl_path,
            lr_scaling_mode="table",
            seq_len=32,
            fixed_steps_per_epoch=2,
            steps_per_epoch=2,
            micro_batch_seqs=16,
            warmup_epochs=1,
            min_epochs_before_plateau=2,
            max_epochs=3,
        ),
        device="cpu",
    )
    assert sup_res["peak_lr"] == pytest.approx(picked["adamw_lr"])
    assert sup_res["muon_lr"] == pytest.approx(picked["muon_lr"])


def test_lr_calibration_refuses_grid_without_a_stable_trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "scripts.closed_loop.calibrate_lr_grid.evaluate_corpus_nll",
        lambda *args, **kwargs: {"loss_bits_per_res": H_0, "delta_cal": 0.06},
    )
    output = tmp_path / "calibrated_lr_table.json"
    corpus = _make_toy_3d_corpus(2, 2)
    with pytest.raises(RuntimeError, match="No stable LR trial"):
        calibrate_lr_grid(
            layers=(1,), objectives=("ar",), train_corpus=corpus, val_corpus=corpus,
            lr_mults=(1.0,), n_steps=1, precision="fp32", device="cpu", output_json=output,
        )
    assert not list(tmp_path.iterdir())


def test_supply_defaults_and_milestone_mutation_probes() -> None:
    """Verify supply defaults and milestone/variant-capped stratum mutation probes."""
    sc = SupplyCalibrationConfig()
    assert sc.weight_decay == 0.0
    assert default_max_epochs_for_objective("oa_uniform") == 40_000
    assert default_max_epochs_for_objective("mlm_15") == 25_000
    assert default_max_epochs_for_objective("ar") == 8_000
    assert 4e-4 <= default_peak_lr_for_d_model(640) <= 3.0e-3

    from src.infosd.closed_loop.backbone import ProportionalConfig, ProportionalTransformer

    m = ProportionalTransformer(ProportionalConfig(n_layers=1, objective="mlm_15")).eval()
    wt = "".join(AA20[i % 20] for i in range(24))
    ms = {
        "domains": [
            {
                "wildtype": wt,
                "stratum": "unseen_fold_natural",
                "variants": [[i % 24, wt[i % 24], AA20[(i + 1) % 20], 0.1 * i] for i in range(20)],
            }
        ]
    }
    pg = {
        "assays": [
            {
                "dms_id": "a_mil",
                "cluster_id": "c0",
                "fold_stratum": "unseen_fold",
                "in_milestone_subset": True,
                "milestone_variant_indices": list(range(8)),
                "wildtype": wt,
                "variants": [[f"{wt[i]}{i+1}{AA20[(i + 1) % 20]}", -0.1 * i] for i in range(15)],
            },
            {
                "dms_id": "a_non",
                "cluster_id": "c1",
                "fold_stratum": "seen_fold",
                "in_milestone_subset": False,
                "wildtype": wt,
                "variants": [[f"{wt[i]}{i+1}{AA20[(i + 1) % 20]}", 0.1 * i] for i in range(15)],
            },
        ]
    }
    res = evaluate_mutation_ranking_probes(
        m,
        objective="mlm_15",
        megascale_payload=ms,
        proteingym_payload=pg,
        max_variants_per_domain=6,
        milestone_only=True,
        precision="fp32",
    )
    assert res["proteingym_n_assays"] == 1
    assert "unseen_fold_natural" in res["megascale_by_stratum"]
    assert "unseen_fold" in res["proteingym_by_stratum"]


def _ddp_uneven_worker(rank: int, world: int, port: int) -> None:
    import datetime
    import os
    import torch.distributed as dist
    from src.infosd.closed_loop.backbone import ProportionalConfig, ProportionalTransformer
    from src.infosd.closed_loop.data import evaluate_holdout_sets_nll

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=10))
    try:
        sup = run_supply_calibration(
            SupplyCalibrationConfig(
                n_layers=1,
                objective="ar",
                precision="fp32",
                seq_len=32,
                steps_per_epoch=2,
                max_epochs=2,
                eval_max_seqs=10,
            ),
            device="cpu",
        )
        assert sup["c_inf"] >= 0.0
        rng = np.random.Generator(np.random.PCG64(7))
        seqs = rng.integers(0, 20, size=(14, 32), dtype=np.uint8)
        corp = ClosedLoopCorpus.from_sequences(list(seqs), cluster_ids=[f"c_{i % 3}" for i in range(14)])
        model = ProportionalTransformer(ProportionalConfig(n_layers=1, objective="mlm_15"))
        evaluation = evaluate_holdout_sets_nll(
            model, [corp], objective="mlm_15", eval_mode="7pass", batch_size=2,
            precision="fp32", eval_temperature_calibration=True,
        )
        assert math.isfinite(evaluation["L_cal"])
    finally:
        dist.destroy_process_group()


def test_ddp_uneven_eval_batches_no_deadlock() -> None:
    """Verify multi-rank DDP supply and 7-pass evaluation never deadlocks on uneven batch counts."""
    import socket
    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    mp.spawn(_ddp_uneven_worker, args=(2, port), nprocs=2, join=True)


def test_supply_calibration_spot_resume_checkpoint_and_cleanup(tmp_path: Path) -> None:
    """Verify atomic supply checkpoint resume reproduces uninterrupted trajectory and CLI cleans up .pt."""
    from scripts.closed_loop.run_supply_calibration import main as supply_cli_main

    ckpt = tmp_path / "supply_resume.pt"
    base_kwargs = dict(
        n_layers=1,
        objective="ar",
        optimizer="muon",
        precision="fp32",
        seq_len=32,
        fixed_steps_per_epoch=2,
        steps_per_epoch=2,
        eval_max_seqs=12,
        seed=20261213,
    )
    # Uninterrupted 8-epoch reference
    ref = run_supply_calibration(SupplyCalibrationConfig(**base_kwargs, max_epochs=8), device="cpu")

    # Interrupted at epoch 4 (writes atomic checkpoint), then resumed to epoch 8
    part1 = run_supply_calibration(
        SupplyCalibrationConfig(**base_kwargs, max_epochs=4, checkpoint_path=ckpt), device="cpu"
    )
    assert ckpt.is_file()
    assert part1["trajectory"][-1]["epoch"] == 4

    resumed = run_supply_calibration(
        SupplyCalibrationConfig(**base_kwargs, max_epochs=8, checkpoint_path=ckpt), device="cpu"
    )
    assert resumed["L_T"] == pytest.approx(ref["L_T"], abs=1e-5)
    assert resumed["c_inf"] == pytest.approx(ref["c_inf"], abs=1e-5)
    assert [r["epoch"] for r in resumed["trajectory"]] == [r["epoch"] for r in ref["trajectory"]]

    # CLI deletes checkpoint_path once final JSON receipt is written
    out_json = tmp_path / "supply_out.json"
    cli_ckpt = tmp_path / "cli_resume.pt"
    rc = supply_cli_main(
        [
            "--n-layers", "1",
            "--objective", "ar",
            "--precision", "fp32",
            "--fixed-steps-per-epoch", "2",
            "--steps-per-epoch", "2",
            "--max-global-batch-seqs", "512",
            "--max-epochs", "4",
            "--checkpoint-path", str(cli_ckpt),
            "--output-json", str(out_json),
        ]
    )
    assert rc == 0 and out_json.is_file()
    assert not cli_ckpt.exists()


def test_supply_fixed_steps_smooth_lr_plateau_and_heterogeneous_heads() -> None:
    """Verify fixed_steps_per_epoch=25, smooth_width LR, log-doubling plateau helper, and heterogeneous heads."""
    from src.infosd.closed_loop.supply import _lookup_c_at_half_epoch

    sc_def = SupplyCalibrationConfig()
    assert sc_def.fixed_steps_per_epoch == 25
    assert sc_def.lr_scaling_mode == "smooth_width"
    assert sc_def.min_c_for_plateau == pytest.approx(0.05)

    # Log-doubling c(E/2) lookup check
    traj_mock = [{"epoch": 0, "c": 0.0}, {"epoch": 16, "c": 0.40}, {"epoch": 32, "c": 0.60}, {"epoch": 64, "c": 0.62}]
    assert _lookup_c_at_half_epoch(traj_mock, 64) == pytest.approx(0.60)
    assert _lookup_c_at_half_epoch(traj_mock, 48) == pytest.approx(0.50)

    # Heterogeneous heads: vq_4096_trainable, vq_4096_frozen, cont_geom_eps (dim=3)
    res_vq_tr = run_supply_calibration(
        SupplyCalibrationConfig(
            n_layers=1,
            objective="mlm_15",
            precision="fp32",
            target_head="vq_4096_trainable",
            target_bits_per_param=2.0,
            seq_len=16,
            fixed_steps_per_epoch=2,
            micro_batch_seqs=16,
            max_epochs=2,
            eval_max_seqs=12,
            seed=17,
        ),
        device="cpu",
    )
    assert res_vq_tr["target_head"] == "vq_4096_trainable"
    assert res_vq_tr["H_0"] == pytest.approx(12.0)
    assert res_vq_tr["P_trainable"] == res_vq_tr["P"]
    assert res_vq_tr["steps_per_epoch"] == 2
    assert res_vq_tr["c_inf_backbone"] >= 0.0

    res_vq_fr = run_supply_calibration(
        SupplyCalibrationConfig(
            n_layers=1,
            objective="mlm_15",
            precision="fp32",
            target_head="vq_4096_frozen",
            target_bits_per_param=2.0,
            seq_len=16,
            fixed_steps_per_epoch=2,
            micro_batch_seqs=16,
            max_epochs=2,
            eval_max_seqs=12,
            seed=17,
        ),
        device="cpu",
    )
    assert res_vq_fr["target_head"] == "vq_4096_frozen"
    assert res_vq_fr["P_trainable"] < res_vq_fr["P"]
    assert res_vq_fr["c_inf_trainable"] >= res_vq_fr["c_inf"]

    res_cont = run_supply_calibration(
        SupplyCalibrationConfig(
            n_layers=1,
            objective="mlm_15",
            precision="fp32",
            target_head="cont_geom_eps",
            cont_dim=3,
            tolerance_eps=0.15,
            target_bits_per_param=2.0,
            seq_len=16,
            fixed_steps_per_epoch=2,
            micro_batch_seqs=16,
            max_epochs=2,
            eval_max_seqs=12,
            seed=19,
        ),
        device="cpu",
    )
    assert res_cont["target_head"] == "cont_geom_eps"
    assert res_cont["cont_dim"] == 3
    assert res_cont["H_0"] == pytest.approx(1.5 * math.log2(1.0 + 1.0 / (0.15 ** 2)))
    assert "mse_T" in res_cont["trajectory"][-1]
    assert res_cont["c_inf_backbone"] >= 0.0
    assert res_cont["early_plateau_triggered"] is False
    assert res_cont["converged_plateau"] is False
    assert res_cont["capacity_status"] == "budget_limited"


def test_broken_stick_e_gen_eta_star_and_calibrated_alignment_fields(tmp_path: Path) -> None:
    """Verify broken-stick linear-plateau regression for E_gen and eta* knees plus calibrated H fields in alignment."""
    from scripts.closed_loop.analyze_closed_loop import fit_broken_stick_linear_plateau

    # Exact synthetic broken-stick curve: y = 0.2 + 0.5 * min(x, 1.5)
    xs = np.linspace(-1.0, 4.0, 21)
    ys = 0.2 + 0.5 * np.minimum(xs, 1.5)
    fit = fit_broken_stick_linear_plateau(xs, ys)
    assert fit["x_star"] == pytest.approx(1.5, abs=0.05)
    assert fit["slope"] == pytest.approx(0.5, abs=0.02)
    assert fit["plateau"] == pytest.approx(0.95, abs=0.02)
    assert fit["r2"] > 0.999
    assert fit["at_bound"] is False
    for ys_at_bound in (xs, np.zeros_like(xs), -xs):
        refused = fit_broken_stick_linear_plateau(xs, ys_at_bound)
        assert refused["at_bound"] is True
        assert refused["x_star"] is None

    # Verify summarize_and_plot emits broken-stick E_gen and eta_star_fits per group
    align_dir = tmp_path / "align"
    align_dir.mkdir()
    eta_vals = [0.05, 0.15, 0.4, 1.0, 2.5, 6.0]
    for idx, eta_v in enumerate(eta_vals):
        peak_dh = 1.5 + 0.4 * min(math.log(eta_v), math.log(1.0))
        eps = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        ckpts = []
        for ep in eps:
            dh_g = 0.0 if ep == 0.0 else (0.1 + 0.15 * min(math.log(ep), math.log(4.0)))
            ckpts.append(
                {
                    "epoch": ep,
                    "delta_h_reuse": -1.0,
                    "delta_h_reuse_cal": peak_dh * (0.0 if ep == 0.0 else min(1.0, ep / 4.0)),
                    "L_H_cal": H_0 - peak_dh * (0.0 if ep == 0.0 else min(1.0, ep / 4.0)),
                    "delta_h_global_cal": dh_g,
                    "delta_h_cluster": 0.1,
                    "delta_h_instance": 0.0 if ep < 16.0 else 0.12,
                    "delta_cal": 0.01,
                    "L_H": 3.0,
                    "L_F": 3.2,
                    "L_T": 2.9,
                }
            )
        (align_dir / f"m64_mlm15_L{idx + 1}.json").write_text(
            json.dumps(
                {
                    "experiment": "supply_demand_alignment_dynamics",
                    "group_name": "m64_mlm15",
                    "objective": "mlm_15",
                    "struct_mode": "none",
                    "n_layers": idx + 1,
                    "P": int(100_000 * eta_v),
                    "K_reuse": 100_000.0,
                    "c_inf": 1.0,
                    "P_star": 100_000.0,
                    "P_star_c_inf": 100_000.0,
                    "eta": eta_v,
                    "eta_c_inf": eta_v,
                    "checkpoints": ckpts,
                }
            ),
            encoding="utf-8",
        )
    summary = summarize_and_plot(
        demand_dir=tmp_path / "dem",
        supply_dir=tmp_path / "sup",
        alignment_dir=align_dir,
        figures_dir=tmp_path / "figs",
        tables_dir=tmp_path / "tabs",
    )
    assert "eta_star_fits" in summary and "m64_mlm15" in summary["eta_star_fits"]
    assert summary["eta_star_fits"]["m64_mlm15"]["c_inf"]["eta_star"] == pytest.approx(1.0, rel=0.15)
    assert summary["alignment_rows"][0]["E_gen"] == pytest.approx(4.0, rel=0.20)
    assert summary["alignment_rows"][0]["E_gen_fit_r2"] > 0.99
    assert summary["alignment_rows"][0]["peak_delta_h_reuse"] > 0.0

    # Verify _evaluate_three_tier_metrics emits calibrated H fields
    train_c = _make_toy_3d_corpus(4, 3, seq_len=24, seed=7)
    res_al = run_alignment_experiment(
        AlignmentRunConfig(
            group_name="m64_ar",
            n_layers=1,
            precision="fp32",
            target_tokens_per_step=256,
            micro_batch_seqs=8,
            eval_batch_size=8,
            total_epochs=1,
            checkpoint_epochs=(0.0, 1.0),
            skip_probes=True,
        ),
        train_corpus=train_c,
        h_corpus=[train_c],
        f_corpus=[train_c],
        device="cpu",
    )
    ck0 = res_al["checkpoints"][0]
    for fld in ("delta_cal_H", "tau_star_H", "delta_h_reuse_cal", "delta_h_cluster_cal", "delta_h_instance_cal"):
        assert fld in ck0 and math.isfinite(float(ck0[fld]))
