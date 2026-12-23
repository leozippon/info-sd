"""Known shifts and negative controls from sealed synthetic rulebook ladders."""

import math

import numpy as np
import pytest

from scripts.capacity_scaling.analyze_capacity_scaling import analyze, load_receipts
from scripts.capacity_scaling.build_scaling_manifest import receipt_path, rung_counts
from src.infosd.capacity_scaling.backbones import LADDER_RUNGS
from src.infosd.capacity_scaling.data import H_0
from src.infosd.capacity_scaling.scaling_law import saturation_curve
from src.infosd.capacity_scaling.study import load_config, study_cells
from src.infosd.capacity_scaling.trainer import valid_receipt
from src.infosd.core.io import write_json_with_sha256
from src.infosd.synthetic_pool import compute_global_rulebook_true_demand


def write_rulebook_ladders(root, config, objective):
    study = dict(config, objective=objective)
    all_counts = rung_counts(study)
    for cell in study_cells(study):
        if "dial_role" not in cell:
            continue
        maximum = cell["objective_max_rung"].get(objective, cell["max_rung"])
        rungs = LADDER_RUNGS[:LADDER_RUNGS.index(maximum) + 1]
        p = np.asarray([all_counts[rung] for rung in rungs])
        truth = compute_global_rulebook_true_demand(cell["B_bits"], cell["M"])
        b = truth["K_global_acquired_bits"]
        loss = saturation_curve(p, P_star=6e5 + b * 2, w=0.4, L_0=4.2, L_inf=3.5, P_min=p[0])
        if cell["B_bits"] == 0:
            loss[:] = H_0
        for rung, y in zip(rungs, loss, strict=True):
            row = dict(dataset=cell["name"], objective=objective, seed=cell["seed_base"], seed_idx=0,
                       rung=rung, arch=study["arch"], P_total=all_counts[rung], D=cell["M"] * cell["seq_len"],
                       config=dict(selection_tier="F", calibration_truth=truth),
                       cluster_counts={"1": cell["M"]}, calibration_status="ok", L_F_cal=y, L_F_cal_se=0.001)
            path = receipt_path(root, study, cell["name"], 0, rung)
            write_json_with_sha256(path, row)
            if cell["B_bits"] == 0:
                control = path, row
    return control


def test_rulebook_tracks_and_negative_controls(tmp_path):
    config = dict(load_config(), data_root=str(tmp_path))
    config["global_rulebook_dial"]["seed_indices"] = [0]
    for objective in config["global_rulebook_dial"]["objectives"]:
        example = write_rulebook_ladders(tmp_path, config, objective)
        if objective == "ar":
            control_path, control = example

    def summary():
        return analyze(load_receipts([tmp_path]), config=config, bootstrap_draws=0)

    report = summary()
    assert not report["saturation"] and "singleton_global_track" not in report
    write_json_with_sha256(tmp_path / "summary.json", report)
    for objective in ("ar", "mlm_15"):
        tracks = report["global_rulebook_dial"][objective]
        for key, width in (("primary", 16384), ("diagnostic_M4096", 4096)):
            track = tracks[key]
            assert track["checks"]["complete"] and track["checks"]["negative_control"]
            assert [r["M"] for r in track["cells"]] == [4096, 4096, width, width]
            assert track["c_syn_global"] == pytest.approx(0.5, rel=0.01)
            assert track["delta_P_star_global"]["slope"] == pytest.approx(1.0, rel=0.01)
            assert track["iso_loss_shifts"]
        assert tracks["primary"]["cells"][-1]["n_rungs"] == (13 if objective == "mlm_15" else 12)

    def primary():
        return summary()["global_rulebook_dial"]["ar"]["primary"]

    write_json_with_sha256(control_path, dict(control, L_F_cal=3.8))
    assert not primary()["checks"]["negative_control"]
    write_json_with_sha256(control_path, dict(control, calibration_status="refused_miscalibrated"))
    assert not primary()["checks"]["complete"]
    folds = [dict(L_F_pool=4.34, L_F_pool_cal=4.322, L_F_test=4.33, L_F_test_cal=4.322,
                  L_T_test=4.31, tau_F_at_bound=True, tau_F=math.exp(5)) for _ in range(3)]
    refused = dict(control, calibration_status="refused_miscalibrated", L_F_cal=None, L_F_cal_se=None,
                   trajectory=[dict(step=9, folds=folds)])
    write_json_with_sha256(control_path, refused)
    raw = control_path.read_bytes()
    assert primary()["passed"] and primary()["negative_control"]["gain_bits_per_res"] == pytest.approx(0)
    assert control_path.read_bytes() == raw and valid_receipt(control_path)
    write_json_with_sha256(control_path, dict(control, seed=0))
    with pytest.raises(ValueError, match="does not match"):
        summary()
