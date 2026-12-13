"""Unit tests for canonical InfoSD notation symbols and supply-demand identities."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.infosd.core.notation import (
    CANONICAL_AXIS_LABELS,
    CANONICAL_SYMBOLS,
    compute_supply_demand_ledger,
    load_infosd_json,
)


def test_compute_supply_demand_ledger_infosd_identities() -> None:
    ledger = compute_supply_demand_ledger(
        c=0.70,
        total_params=2.0e9,
        k_global_bits=1.2e8,
        k_cluster_bits=1.28e9,
        k_instance_bits=5.0e9,
        b_ext_bits=0.0,
    )
    assert abs(ledger["K_reuse"] - 1.40e9) < 1.0
    assert abs(ledger["K"] - 6.40e9) < 1.0
    assert abs(ledger["cP"] - 1.40e9) < 1.0
    assert abs(ledger["eta"] - 1.0) < 1e-9
    assert abs(ledger["P_star"] - 2.0e9) < 1.0

    for key in CANONICAL_SYMBOLS:
        assert key in CANONICAL_AXIS_LABELS

    with pytest.raises(ValueError, match="positive"):
        compute_supply_demand_ledger(c=0.0, total_params=1e6, k_global_bits=1.0, k_cluster_bits=1.0)


def test_load_infosd_json_reads_exact_canonical_payload(tmp_path: Path) -> None:
    payload = {
        "K_global": 1.1e8,
        "K_cluster": 7.9e8,
        "K_instance": 4.0e9,
        "K_reuse": 9.0e8,
        "H_0": 4.321928,
        "L_T": 3.51,
        "L_H": 3.64,
        "L_F": 3.88,
        "L_F_cal": 3.875,
        "delta_h_global_cal": 0.447,
        "delta_h_cluster": 0.240,
        "delta_h_instance": 0.130,
        "delta_cal": 0.005,
        "eta": 0.98,
        "P_star": 1.28e9,
    }
    target = tmp_path / "receipt.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    assert load_infosd_json(target) == payload
