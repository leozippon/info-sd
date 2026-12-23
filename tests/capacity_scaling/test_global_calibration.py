"""Known-key protein recoding and the sealed global calibration gate."""

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.capacity_scaling.analyze_global_calibration_gate import analyze
from scripts.capacity_scaling.build_scaling_manifest import build_manifest, receipt_path, rung_counts
from scripts.capacity_scaling.stage_global_calibration_gate import stage
from src.infosd.capacity_scaling.cross_domain_k_global import singleton_split, write_archive
from src.infosd.capacity_scaling.data import H_0, load_archive
from src.infosd.capacity_scaling.global_calibration import (
    PRIVATE, PROTEIN, SYNTHETIC, apply_neighbor_keyed_permutation, invert_neighbor_keyed_permutation,
    neighbor_permutation_bits, recode_protein_training,
)
from src.infosd.capacity_scaling.scaling_law import saturation_curve
from src.infosd.capacity_scaling.study import GLOBAL_CALIBRATION_CONFIG, cell_directory, load_config, study_cells
from src.infosd.capacity_scaling.trainer import run_capacity_scaling, valid_receipt
from src.infosd.core.io import write_json_with_sha256
from src.infosd.synthetic_pool import compute_global_rulebook_true_demand


@pytest.mark.parametrize("G", [0, 400, 3200, 12800, PRIVATE])
def test_causal_neighbor_maps(G):
    split = singleton_split([bytes(range(19)), bytes(reversed(range(20)))], ["a", "b"], 20)
    result = apply_neighbor_keyed_permutation(split, G, seed=7)
    assert neighbor_permutation_bits(G) == pytest.approx(0 if G == PRIVATE else G * math.log2(math.factorial(20)))
    restored = invert_neighbor_keyed_permutation(result, G, seed=7)
    assert torch.equal(restored.tokens_flat, split.tokens_flat)
    assert torch.equal(split.lengths, result.lengths)
    for begin, end in [(0, 19), (19, 39)]:
        assert torch.equal(result.tokens_flat[begin+1:end:2], split.tokens_flat[begin+1:end:2])
    altered = replace(split, tokens_flat=split.tokens_flat.clone())
    altered.tokens_flat[0] = 15
    altered.tokens_flat[13:19] = 18
    other = apply_neighbor_keyed_permutation(altered, G, seed=7)
    assert torch.equal(other.tokens_flat[1:13], result.tokens_flat[1:13])
    assert torch.equal(other.tokens_flat[19:], result.tokens_flat[19:])
    renamed = apply_neighbor_keyed_permutation(replace(split, seq_ids=np.array(["c", "d"])), G, seed=7)
    assert torch.equal(renamed.tokens_flat, result.tokens_flat) == (G != PRIVATE)


def test_conditional_acquisition_and_bijection():
    # One known input-output pair leaves exactly 19! compatible permutations.
    tiny = singleton_split([bytes([0, 3])], ["a"], 20)
    _, info = recode_protein_training(tiny, 400, seed=3)
    assert info["K_global_acquired_given_source_bits"] == pytest.approx(math.log2(20))
    full = singleton_split([bytes([i, 3]) for i in range(20)], range(20), 20)
    recoded, info = recode_protein_training(full, 400, seed=3)
    assert sorted(recoded.tokens_flat[::2].tolist()) == list(range(20))
    assert info["K_global_acquired_given_source_bits"] == pytest.approx(neighbor_permutation_bits(1))
    with pytest.raises(ValueError):
        apply_neighbor_keyed_permutation(tiny, -1)


def test_staging_both_domains(tmp_path):
    config = dict(load_config(GLOBAL_CALIBRATION_CONFIG), data_root=str(tmp_path / "gate"),
                  seed_indices=[0], fold_size=3, output_root=str(tmp_path / "receipts"),
                  checkpoint_root=str(tmp_path / "checkpoints"), schedule=dict(s_max=4, n_milestones=3))
    config[SYNTHETIC].update(M=12, B_bits=[32000])
    config[PROTEIN].update(M=12, G=[400])
    source = tmp_path / "protein"
    with pytest.raises(ValueError, match="protein-root"):
        stage(config)
    stage(config, domains=[SYNTHETIC])
    folder = source / cell_directory("mmseqs_natural_M12_n1", 0)
    panels = []
    for i, n in enumerate([12, 3, 3, 3]):
        keys = [f"{i}_{j}" for j in range(n)]
        panel = singleton_split([bytes([i, j, *range(20)]) for j in range(n)], keys, 20)
        if not i:
            write_archive(folder / "train.npz", panel)
            continue
        panels.append(panel)
        for key in ("F_pairwise_isolated", "F_len_matched"):
            write_archive(source / "standalone_F" / f"holdout_{key}_set{i-1}.npz",
                          replace(panel, component_ids=np.array(keys)))
    inventory = stage(config, source)
    assert stage(config, source) == inventory
    tasks = build_manifest(config)["tasks"]
    assert len(tasks) == 2 * 2 * 12
    assert all(t["selection_tier"] == "F" and t["calibration_truth"] for t in tasks)
    protein = next(t for t in tasks if t["dataset"].startswith(PROTEIN))
    for paths in (protein["holdout_F_paths"], protein["extra_holdout_F_paths"]["F_len_matched"]):
        for panel, path in zip(panels, paths, strict=True):
            split = load_archive(path)
            assert valid_receipt(path) and split.component_ids.tolist() == panel.seq_ids.tolist()
            recovered = invert_neighbor_keyed_permutation(split, 400, seed=config["seed"])
            assert torch.equal(recovered.tokens_flat, panel.tokens_flat)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for domain, objective in ((PROTEIN, "ar"), (SYNTHETIC, "mlm_15")):
            task = next(t for t in tasks if t["dataset"].startswith(domain) and t["objective"] == objective)
            receipt = run_capacity_scaling(task)
            assert receipt["selection_tier"] == "F" and receipt["L_H_cal"] is None
            assert valid_receipt(task["output_path"])
    finally:
        torch.set_num_threads(threads)
    assert not analyze(config)["gate_passed"]
    Path(protein["train_path"]).unlink()
    with pytest.raises(ValueError, match="invalid published"):
        stage(config, source)


def write_gate_ladders(root, config, objective):
    control = None
    study = dict(config, objective=objective)
    counts = list(rung_counts(study).items())[:12]
    p = np.asarray([v for _, v in counts])
    for cell in study_cells(study):
        if cell["domain"] == SYNTHETIC:
            truth = compute_global_rulebook_true_demand(cell["B_bits"])
            b = truth["K_global_acquired_bits"]
        else:
            b = neighbor_permutation_bits(cell["G"])
            truth = dict(G=cell["G"], K_global_true_bits=b, K_global_acquired_given_source_bits=b)
        loss = saturation_curve(p, P_star=6e5 + b * 2, w=0.4, L_0=4.2, L_inf=3.5, P_min=p[0])
        if cell.get("B_bits") == 0:
            loss[:] = H_0
        for (rung, count), y in zip(counts, loss, strict=True):
            row = dict(dataset=cell["name"], objective=objective,
                       rung=rung, arch=study["arch"], P_total=count, D=cell["M"] * cell.get("seq_len", 315),
                       config=dict(benchmark=study["benchmark"], selection_tier="F", calibration_truth=truth),
                       cluster_counts={"1": cell["M"]}, calibration_status="ok", L_F_cal=y, L_F_cal_se=0.001)
            for i in config["seed_indices"]:
                path = receipt_path(root, study, cell["name"], i, rung)
                receipt = dict(row, seed=config["seed"] + i, seed_idx=i)
                write_json_with_sha256(path, receipt)
                if cell.get("B_bits") == 0:
                    control = path, receipt
    return control


def test_gate_requires_complete_positive_shifts_and_negative_controls(tmp_path):
    config = dict(load_config(GLOBAL_CALIBRATION_CONFIG), output_root=str(tmp_path), seed_indices=[0])
    assert not analyze(config)["gate_passed"]
    for objective in config["objectives"]:
        example = write_gate_ladders(tmp_path, config, objective)
        if objective == "ar":
            control_path, control = example
        report = analyze(config)
        assert report["gate_passed"] == (objective == "mlm_15")
    write_json_with_sha256(tmp_path / "summary.json", report)
    for domain, key in ((SYNTHETIC, "c_syn_global"), (PROTEIN, "c_nat_global")):
        track = report["objectives"]["ar"][domain]
        assert track[key] == pytest.approx(0.5, rel=0.01)
        assert track["delta_P_star_global"]["slope"] == pytest.approx(1.0, rel=0.01)
        assert track["iso_loss_shifts"]
    write_json_with_sha256(control_path, dict(control, L_F_cal=3.8))
    assert not analyze(config)["gate_passed"]
    write_json_with_sha256(control_path, dict(control, calibration_status="refused_miscalibrated"))
    assert not analyze(config)["gate_passed"]
    write_json_with_sha256(control_path, dict(control, seed=0))
    with pytest.raises(ValueError, match="does not match"):
        analyze(config)
