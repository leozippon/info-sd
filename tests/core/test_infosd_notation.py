"""Unit tests for canonical InfoSD notation symbols and Eq. (1)-(15) supply-demand identities."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.infosd.core.notation import (
    CANONICAL_AXIS_LABELS,
    CANONICAL_SYMBOLS,
    compute_capacity_decomposition,
    compute_multitarget_p_star,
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
    )
    assert abs(ledger["K_reuse"] - 1.40e9) < 1.0
    assert abs(ledger["K_total"] - 6.40e9) < 1.0
    assert abs(ledger["cP"] - 1.40e9) < 1.0
    assert abs(ledger["eta"] - 1.0) < 1e-9
    assert abs(ledger["P_star"] - 2.0e9) < 1.0
    assert "B_ext" not in ledger

    for key in CANONICAL_SYMBOLS:
        assert key in CANONICAL_AXIS_LABELS
    assert "B_ext" not in CANONICAL_SYMBOLS

    # Eq. (10) multi-target P* = sum_q K_{reuse,q} / c_{inf,q}
    mt = compute_multitarget_p_star(
        {"seq": 4.0e6, "struct_3di": 1.0e6},
        {"seq": 0.8, "struct_3di": 0.5},
        total_params=7.0e6,
    )
    assert mt["P_star"] == pytest.approx(7.0e6)
    assert mt["eta"] == pytest.approx(1.0)

    # Eq. (12) & Eq. (15) capacity decomposition & normalized share
    cd = compute_capacity_decomposition(
        k_reuse_encoded_bits=2.0e6,
        d_tokens=16.0e6,
        delta_h_instance_bits_per_unit=0.1,
        total_params=4.0e6,
        c_inf=1.0,
    )
    assert cd["c_reuse"] == pytest.approx(0.5)
    assert cd["c_instance"] == pytest.approx(0.4)
    assert cd["c_used"] == pytest.approx(0.9)
    assert cd["c_used_share"] == pytest.approx(0.9)

    with pytest.raises(ValueError, match="positive"):
        compute_supply_demand_ledger(c=0.0, total_params=1e6, k_global_bits=1.0, k_cluster_bits=1.0)


def test_load_infosd_json_reads_exact_canonical_payload(tmp_path: Path) -> None:
    payload = {
        "K_global": 1.1e8,
        "K_cluster": 7.9e8,
        "K_instance": 4.0e9,
        "K_reuse": 9.0e8,
        "K_total": 4.9e9,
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
