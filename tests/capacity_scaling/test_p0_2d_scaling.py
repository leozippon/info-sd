"""CPU checks for the focused clustered dense MLM study."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.capacity_scaling import build_p0_manifest
from scripts.capacity_scaling import stage_p0_2d_datasets as stage
from scripts.capacity_scaling.analyze_p0_2d_scaling import analyze
from scripts.capacity_scaling.build_experiment_manifests import build_manifest as legacy_manifest
from scripts.capacity_scaling.build_p0_manifest import build_manifest, grid_cells, load_config, study_cells
from src.infosd.capacity_scaling import scaling_law as law
from src.infosd.capacity_scaling.data import H_0, load_archive
from src.infosd.capacity_scaling.trainer import valid_receipt


def ladder(scale=1e6):
    rows = []
    for i in range(11):
        p = scale * 2 ** (i - 6)
        loss = 3 + 0.06 * np.logaddexp(0, math.log(scale / p) / 0.5)
        rows.append(
            dict(
                P_total=p,
                n_layers=4,
                calibration_status="ok",
                L_H_cal=float(loss),
                L_F_cal=4,
                SE_3=0.0001,
                rung=f"r{i:02d}",
            )
        )
    return rows


def test_isotonic_crossings_and_bootstrap_gates(monkeypatch):
    rows = ladder()
    flat = law.estimate_saturation_scale([dict(r, L_H_cal=H_0 - 0.04) for r in rows])
    assert flat["status"] == "saturated_below_grid"
    assert flat["P_sat"] is None
    assert flat["P_sat_upper_bound"] == flat["P_iso_0.01"] == rows[0]["P_total"]
    assert flat["P_iso_0.02"] == pytest.approx(rows[0]["P_total"])
    weak = law.estimate_saturation_scale([dict(r, L_H_cal=H_0 - 0.02) for r in rows])
    assert weak["status"] == "refused_no_signal" and weak["P_iso_0.01"] is None
    for low, right, status in [
        (10, 10, "ok"),
        (10, 11, "refused_bootstrap_censored"),
        (21, 0, "refused_insufficient_bootstrap"),
    ]:
        gates = iter(
            [None]
            + ["refused_no_signal"] * low
            + ["refused_unsaturated"] * right
            + [None] * (40 - right - low)
        )
        monkeypatch.setattr(law, "_tail_gate", lambda *args: next(gates))
        fit = law.estimate_saturation_scale(rows, bootstrap_draws=40)
        assert fit["status"] == status
        assert fit["censored_fraction"] == right / 40
        assert fit["P_iso_0.02"] < fit["P_iso_0.01"]
        assert fit["delta_h_reuse_max"] == pytest.approx(H_0 - rows[-1]["L_H_cal"])
        assert fit["delta_h_cluster_at_max"] == pytest.approx(4 - rows[-1]["L_H_cal"])


def test_weighted_slices_and_joint_uncertainty():
    def point(m, n):
        s = (n - 1) ** 1.3 / ((n - 1) ** 1.3 + 15**1.3)
        return dict(M=m, n=n, P_sat=2e5 + 4e4 * (m * s) ** 1.11, se_ln_p_sat=0.01, cluster_counts=[n] * m)

    breadth = [point(m, 96) for m in (16, 32, 64, 128, 256, 512)]
    for fixed in (None, 2e5):
        fit = law.fit_inter_cluster_slice_power_law(breadth, p_global_fixed=fixed)
        assert fit["status"] == "ok" and fit["r2_log"] == pytest.approx(1)
        assert fit["alpha_hat"] == pytest.approx(1.11)
        assert fit["alpha_loglog_raw"] < fit["alpha_loglog"] == pytest.approx(1.11)
        assert fit["alpha_ci95"][0] < 1.11 < fit["alpha_ci95"][1]
        assert fit["predictions"] == pytest.approx([r["P_sat"] for r in breadth])
    depth = [point(64, n) for n in (1, 8, 16, 32, 64, 128, 256, 512)]
    joint = law.fit_clustered_scaling_law(breadth + depth)
    assert joint["alpha_hat"] == pytest.approx(1.11) and joint["alpha_se"] > 0
    for row in depth:
        t = (row["n"] - 1) ** 1.3
        row["P_sat"] = 2e5 + 4e6 * t / (t + 15**1.3)
    for rows in (depth, depth[1:]):
        fit = law.fit_intra_cluster_slice_hill(rows)
        assert fit["n_half"] == pytest.approx(16)
        assert fit["gamma"] == pytest.approx(1.3)
        assert fit["r2_log"] == pytest.approx(1)
    assert law.fit_inter_cluster_slice_power_law(breadth[:3])["status"] == "refused_insufficient_data"
    with pytest.raises(ValueError, match="fixed"):
        law.fit_intra_cluster_slice_hill(breadth)


def test_mdl_tracking_triplets():
    rows, truth = [], {}
    for m in (16, 32, 64, 128):
        for a in (0.5, 0.7, 1.0):
            k = 1e4 * m**a
            truth[a, m, 96] = dict(
                K_reuse_true_bits=k, K_cluster_true_bits=k - 100, delta_h_reuse_star=1.73
            )
            rows.append(
                dict(
                    alpha=a,
                    M=m,
                    n=96,
                    D=m * 96 * 256,
                    P_sat=k / 0.25,
                    se_ln_p_sat=0.02,
                    delta_h_reuse_max=1,
                )
            )
    result = law.evaluate_synthetic_mdl_tracking(rows, truth)
    stats = result["global_fit"]
    assert stats["beta_K"] == pytest.approx(1)
    assert stats["rho"] == pytest.approx(1)
    assert stats["c_eff_bits_per_param"]["cv"] == 0
    assert result["by_alpha"]["0.7"]["c_eff_bits_per_param"]["mean"] == 0.25
    assert result["monotonic_fraction"] == 1 and result["n_triplets"] == 4
    assert all(t["P_ratio"] == t["K_ratio"] for t in result["triplets"])
    rows[0]["P_sat"] = rows[1]["P_sat"]
    assert law.evaluate_synthetic_mdl_tracking(rows, truth)["monotonic_fraction"] == 0.75
    rows[0]["D"] += 1
    with pytest.raises(ValueError, match="unequal"):
        law.evaluate_synthetic_mdl_tracking(rows, truth)


def test_manifest_coverage_priorities_and_reuse(tmp_path):
    cfg = load_config()
    cfg["data_root"] = str(tmp_path)
    manifest = build_manifest(cfg)
    tasks = manifest["tasks"]
    assert len(grid_cells(cfg["synthetic"])) == 35
    assert len(grid_cells(cfg["natural"])) == 39
    assert len({t["output_path"] for t in tasks}) == len(tasks)
    tiers = [manifest["tiers"][t["dataset"]] for t in tasks]
    assert tiers == sorted(tiers) and set(tiers) == {1, 2, 3}
    synthetic = build_manifest(cfg, scope="synthetic")
    assert set(synthetic["tiers"].values()) == {1}
    assert synthetic["tasks"] == [t for t in tasks if t["dataset"].startswith("synthetic_")]
    for cell in study_cells(cfg):
        if cell["role"] == "synthetic":
            assert cell["H"] == cell["train"].parent / "holdout_H_set{split}.npz"
            assert cell["F"] == cell["train"].parent / "holdout_F_set{split}.npz"
    assert all(
        t["arch"] == "dense_transformer" and t["objective"] == "mlm_15" and t["compile"] and t["early_stop"]
        for t in tasks
    )
    old = {
        t["dataset"]: t
        for t in legacy_manifest(cfg, "primary_mlm")["tasks"]
        if t["arch"] == "dense_transformer"
    }
    for name, original in old.items():
        current = next(t for t in tasks if t["dataset"] == name)
        for field in ("train_path", "holdout_H_paths", "holdout_F_paths"):
            assert current[field] == original[field]
        for field in ("output_path", "checkpoint_path"):
            assert Path(current[field]).parent == Path(original[field]).parent

    def window(name):
        group = [t for t in tasks if t["dataset"] == name]
        return group[0]["rung"], group[-1]["rung"], group[-1]["gpus_per_task"]

    assert window("synthetic_alpha_0p5_M16_n512") == ("r00", "r08", 1)
    assert window("synthetic_alpha_1_M256_n128") == ("r00", "r10", 1)
    assert window("synthetic_alpha_0p7_M256_n256") == ("r01", "r11", 2)
    assert window("synthetic_alpha_1_M4096_n96") == ("r02", "r12", 2)
    assert window("n64_M512") == ("r02", "r12", 1)
    assert window("uniform_D2p0M") == ("r01", "r10", 1)
    assert window("pruned_ncap64") == ("r02", "r12", 1)
    assert window("m64_16m") == ("r02", "r12", 2)


def test_natural_manifest_priority(tmp_path, monkeypatch):
    output = tmp_path / "manifest.json"
    monkeypatch.setattr(
        "sys.argv",
        ["build_p0_manifest.py", "--scope", "natural", "--output", str(output), "--data-root", str(tmp_path)],
    )
    build_p0_manifest.main()
    manifest = json.loads(output.read_text())
    names = list(dict.fromkeys(t["dataset"] for t in manifest["tasks"]))
    depth = [n for n in names if n.startswith(("n", "intra_cluster_"))]
    pre = [n for n in names if n.startswith("inter_cluster_M")]
    blind = [n for n in names if n not in depth + pre]
    assert names == depth + blind + pre
    assert {"n1_M60", "n1_M150", "intra_cluster_n430", "intra_cluster_deep_n1024"} <= set(depth)
    assert set(blind) == set(load_config()["natural"]["blind"]) | {
        "pruned_ncap32", "unpruned_matched_ncap32", "uniform_D0p4M", "uniform_D2p0M"
    }
    assert pre and manifest["tiers"] == {name: 2 if name in pre else 1 for name in names}


def test_natural_cohort_nested_paired_and_idempotent(tmp_path):
    def split(name, seed, counts):
        labels = np.repeat(list("abcdef"), counts)
        lengths = np.full(len(labels), 16, dtype=np.int32)
        tokens = np.random.default_rng(seed).integers(0, 20, size=lengths.sum(), dtype=np.uint8)
        path = tmp_path / f"{name}.npz"
        stage._write_archive(path, tokens, lengths, labels)
        return load_archive(path)

    train = split("mother", 0, [10, 11, 10, 11, 10, 11])
    h = [split(f"held{i}", i + 1, [4, 2, 4, 2, 4, 2]) for i in range(3)]
    cells = [(4, 8), (5, 8), (5, 1)]
    stage.stage_cohort(tmp_path, train, h, set(), 8, cells)
    path = tmp_path / "train_n8_M4.npz"
    before = path.stat().st_mtime_ns
    assert valid_receipt(path)
    full = load_archive(tmp_path / "train_n8_M5.npz")
    assert load_archive(path).sequences() < full.sequences()
    assert load_archive(tmp_path / "train_n1_M5.npz").sequences() < full.sequences()
    for i in range(3):
        seen = load_archive(tmp_path / f"holdout_H_n8_M4_set{i}.npz")
        assert set(seen.cluster_ids) == set("aceb") == set(load_archive(path).cluster_ids)
        assert seen.sequences().isdisjoint(full.sequences())
    stage.stage_cohort(tmp_path, train, h, set(), 8, cells)
    assert path.stat().st_mtime_ns == before
    with pytest.raises(ValueError, match="overlap"):
        stage.stage_cohort(tmp_path, train, h, train.sequences(), 8, cells)


def test_family_order_and_disjoint_sampling(tmp_path):
    ids = np.tile(np.arange(3), 4)
    tokens = np.broadcast_to(np.arange(12, dtype=np.uint8)[:, None], (12, 256))
    np.save(tmp_path / "train_family_id.npy", ids)
    np.save(tmp_path / "train_sequences.npy", tokens)
    assert stage._family_matrix(tmp_path, 3, 4)[1, :, 0].tolist() == [1, 4, 7, 10]

    class Solver:
        def sample_equilibrium_sequences(self, ids, *, seed, batch_size):
            return np.full((len(ids), 256), seed, dtype=np.uint8)

    used = {bytes(256)}
    sampled = stage._fresh(Solver(), np.arange(2), used, 0)
    assert sampled[:, 0].tolist() == [1, 2]


def test_truth_uses_only_wide_pool_summary_and_hamiltonian(tmp_path, monkeypatch):
    config = {
        "alphas": [0.7],
        "synthetic": {"breadth": {"96": [64], "512": [64]}, "depth": {"64": [16]}},
    }
    tag = stage.alpha_tag(0.7)

    def cell(m, n):
        return dict(
            M=m,
            n=n,
            D_tokens=m * n * 256,
            K_global_true_bits=1,
            K_cluster_true_bits=2,
            K_reuse_true_bits=3,
            L_H_star_exact=3,
            eps_res_cutoff=0.001,
        )

    archived = {"n16": dict(cell(64, 16), K_reuse_true_bits=5), "n96": cell(64, 96)}
    deep = {"n16": dict(cell(64, 16), K_reuse_true_bits=50), "n512": cell(64, 512)}
    for source, points in (("synthetic_pools", archived), ("synthetic_pools_n512", deep)):
        pools = {tag: dict(true_demand=dict(grid={"M64": points}))}
        stage.write_json_with_sha256(tmp_path / f"{source}_ground_truth_summary.json", dict(pools=pools))
    partial = stage.build_truth(None, config, tmp_path, "cpu")
    assert partial["status"] == "partial"
    assert partial["missing_cells"] == [dict(alpha=0.7, M=64, n=512)]
    assert {r["n"]: r["K_reuse_true_bits"] for r in partial["cells"]} == {16: 5, 96: 3}
    ham = object()

    def from_npz(path):
        assert path == tmp_path / "synthetic_pools" / f"synthetic_gt_{tag}" / "hamiltonian_params.npz"
        return ham

    def demand(params, *, m_grid, n_grid, device):
        assert params is ham and device == "cpu"
        assert (m_grid, n_grid) == ([64], [512])
        return dict(grid={"M64": {"n512": dict(cell(64, 512), K_reuse_true_bits=7)}})

    monkeypatch.setattr(stage.SyntheticHamiltonian, "from_npz", from_npz)
    monkeypatch.setattr(stage, "compute_synthetic_true_demand", demand)
    complete = stage.build_truth(tmp_path, config, tmp_path, "cpu")
    assert complete["status"] == "complete" and complete["missing_cells"] == []
    assert {r["n"]: r["K_reuse_true_bits"] for r in complete["cells"]} == {16: 5, 96: 3, 512: 7}
    assert {r["source"] for r in complete["cells"]} == {"synthetic_pools"}


def test_analysis_keeps_blind_losses_out_of_fit():
    receipts = []
    for m, n in [(m, 256) for m in (8, 16, 32, 64, 128, 150)] + [(150, n) for n in (1, 8, 32, 64)]:
        t = (n - 1) ** 1.2
        for row in ladder(1e5 + 2e4 * (m * t / (t + 15**1.2)) ** 0.7):
            receipts.append(
                dict(
                    row,
                    dataset=f"n{n}_M{m}",
                    arch="dense_transformer",
                    objective="mlm_15",
                    D=m * n * 256,
                    cluster_counts=[n] * m,
                    config={},
                )
            )
    for row in ladder(3e5):
        receipts.append(
            dict(
                row,
                dataset="cath25m_full",
                arch="dense_transformer",
                objective="mlm_15",
                D=25000000,
                cluster_counts=[1024, 512, 128, 2],
                config={"role": "blind"},
            )
        )
    summary = analyze(receipts, {}, load_config(), bootstrap_draws=25)
    natural = summary["fits"]["natural"]
    assert natural["joint"]["alpha_hat"] == pytest.approx(0.7, abs=0.01)
    assert "cath25m_full" not in natural["joint"]["datasets"]
    target = natural["blind"][0]
    assert target["regret_bits_per_res"] >= 0
    assert target["log_error"] == pytest.approx(math.log(target["P_hat"] / target["P_sat"]))
    assert {"pruned_ncap32", "uniform_D2p0M"} <= {r["dataset"] for r in natural["blind"]}
    assert natural["blind"][1]["status"] == "missing_ladder"
    json.dumps(summary, allow_nan=False)


def test_stage_synthetic_nests_wide_prefixes_and_unifies_holdouts(tmp_path, monkeypatch):
    tag = stage.alpha_tag(0.7)
    wide_dir = tmp_path / "synthetic_pools" / f"synthetic_gt_{tag}"
    out = tmp_path / stage.GRID / "synthetic" / tag
    rng = np.random.default_rng(0)
    wide = rng.integers(0, 20, size=(513, 96, 256), dtype=np.uint8)
    wh = {}
    for i in range(3):
        wh["H", i] = rng.integers(0, 20, size=(513, 256), dtype=np.uint8), np.arange(513)
        wh["F", i] = rng.integers(0, 20, size=(2, 256), dtype=np.uint8), np.arange(513 + 2 * i, 515 + 2 * i)
    ham = SimpleNamespace(config=SimpleNamespace(motif_sharing_alpha=0.7))
    draw_counts = []

    def family_matrix(folder, m, n):
        assert (folder, m, n) == (wide_dir, 4096, 96)
        return wide

    def read_holdouts(folder, m):
        assert (folder, m) == (wide_dir, len(wide))
        return wh

    def from_npz(path):
        assert path == wide_dir / "hamiltonian_params.npz"
        return ham

    class Draws:
        def __init__(self, params, *, device):
            assert params is ham and device == "cpu"

        def sample_equilibrium_sequences(self, ids, *, seed, batch_size):
            draw_counts.append(np.bincount(ids, minlength=len(wide)))
            rows = np.random.default_rng(seed).integers(0, 20, size=(len(ids), 256), dtype=np.uint8)
            if len(ids) == 513 * 160:
                rows[:3] = [wide[512, 95], wh["H", 2][0][-1], wh["F", 2][0][-1]]
            return rows

    monkeypatch.setattr(stage, "_family_matrix", family_matrix)
    monkeypatch.setattr(stage, "_read_holdouts", read_holdouts)
    monkeypatch.setattr(stage.SyntheticHamiltonian, "from_npz", from_npz)
    monkeypatch.setattr(stage, "ExactBlockTreeSolver", Draws)
    cells = [(513, 96), (513, 256), (512, 256), (512, 512), (64, 1), (64, 96), (64, 128), (64, 512)]
    stage._write_fixed(out / "train_M512_n256.npz", wide[:1, :1], [0])
    stage._write_fixed(out / "holdout_H_deep_set0.npz", *wh["H", 0])
    stage.stage_synthetic(tmp_path, 0.7, cells, "cpu")

    def train(m, n):
        path = out / f"train_M{m}_n{n}.npz"
        assert valid_receipt(path)
        with np.load(path) as archive:
            assert np.array_equal(archive["cluster_names"][archive["cluster_ids"]].astype(int), np.repeat(np.arange(m), n))
            return archive["tokens_flat"].reshape(m, n, 256)

    breadth = train(513, 256)
    depth = train(512, 512)
    assert np.array_equal(train(513, 96), wide)
    assert np.array_equal(breadth[:, :96], wide)
    assert np.array_equal(train(512, 256), breadth[:512])
    assert np.array_equal(depth[:, :256], breadth[:512])
    for n in (1, 96, 128, 512):
        assert np.array_equal(train(64, n), depth[:64, :n])
    assert [counts.sum() for counts in draw_counts] == [768] * 3 + [513 * 160, 3, 512 * 256]
    assert np.all(draw_counts[-3] == 160) and np.all(draw_counts[-1][:512] == 256)
    assert draw_counts[-1][512] == 0

    train_rows = {row.tobytes() for matrix in (depth, breadth[512:]) for row in matrix.reshape(-1, 256)}
    assert len(train_rows) == 512 * 512 + 256
    assert len(list(out.glob("holdout_*.npz"))) == 6
    assert not list(out.glob("holdout_H_deep*"))
    for (tier, i), (original, _) in wh.items():
        path = out / f"holdout_{tier}_set{i}.npz"
        assert valid_receipt(path)
        held = load_archive(path)
        sequences = held.sequences()
        assert sequences.isdisjoint(train_rows)
        train_rows.update(sequences)
        if tier == "H":
            assert len(sequences) == 513 + 256 * 3
            assert np.all(np.bincount(np.asarray(held.cluster_ids, dtype=int))[:256] == 4)
        assert {row.tobytes() for row in original} <= sequences
    stage.stage_synthetic(tmp_path, 0.7, cells, "cpu")
    assert len(draw_counts) == 6


def test_staged_tokens_override_planning_size(tmp_path):
    cfg = load_config()
    cfg["data_root"] = str(tmp_path)
    path = tmp_path / "p0_2d_grid/natural/train_n512_M60.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, lengths=np.array([15_000_000]))
    manifest = build_manifest(cfg)
    assert "n512_M60" not in manifest["planned_tokens"]
    assert [t["gpus_per_task"] for t in manifest["tasks"] if t["dataset"] == "n512_M60"] == [1] * 9 + [2, 2]
