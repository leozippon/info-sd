"""Unit tests for canonical InfoSD notation and frozen-receipt read-only compatibility."""
from __future__ import annotations

import hashlib
from pathlib import Path

from src.infosd.core.notation import (
    CANONICAL_AXIS_LABELS,
    compute_supply_demand_ledger,
    load_infosd_json,
    normalize_infosd_record,
    stamp_infosd_primary_keys,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_compute_supply_demand_ledger_infosd_identities() -> None:
    ledger = compute_supply_demand_ledger(
        c_t=0.70,
        total_params=2.0e9,
        k_shared_bits=1.2e8,
        k_family_bits=1.28e9,
        k_individual_bits=5.0e9,
        b_ext_bits=0.0,
    )
    assert abs(ledger["K_reuse"] - 1.40e9) < 1.0
    assert abs(ledger["K"] - 6.40e9) < 1.0
    assert abs(ledger["S_t"] - 1.40e9) < 1.0
    assert abs(ledger["eta_t"] - 1.0) < 1e-9
    assert abs(ledger["P_star_M_t"] - 2.0e9) < 1.0

    # Required Overleaf canonical axis labels are all registered
    for key in (
        "K", "K_reuse", "K_shared", "K_family", "K_individual",
        "c_t", "c_core_t", "c_tot_t", "c_infty", "S_t", "B_ext", "B_corpus",
        "L_T", "L_H", "L_F", "H_t", "H_h", "H_f",
        "delta_h_shared_cal", "delta_h_family", "delta_h_individual",
        "Delta_cal", "W", "eta_t", "P_star_M_t",
    ):
        assert key in CANONICAL_AXIS_LABELS


def test_normalize_legacy_receipt_and_preserve_frozen_sha256_on_disk(tmp_path: Path) -> None:
    legacy_payload = {
        "K_univ": 1.1e8,
        "K_spec": 7.9e8,
        "K_res": 4.0e9,
        "K_useful": 9.0e8,
        "corpus_saved_bits": 2.81e10,
        "H_train": 3.51,
        "H_unseen_homolog": 3.64,
        "H_unseen_fold": 3.88,
        "H_unseen_fold_cal": 3.875,
        "delta_h_univ_cal": 0.447,
        "delta_h_spec": 0.240,
        "delta_h_res": 0.130,
        "Delta_cal": 0.0001,
        "eta": 0.98,
        "P_star": 1.28e9,
        "config_snapshot": {"d_model": 1024, "eta": 1e-5},
    }
    norm = normalize_infosd_record(legacy_payload, include_legacy_aliases=True)
    assert norm["K_shared"] == 1.1e8
    assert norm["K_family"] == 7.9e8
    assert norm["K_individual"] == 4.0e9
    assert norm["K_reuse"] == 9.0e8
    assert abs(norm["K"] - 4.9e9) < 1.0
    assert norm["B_corpus"] == 2.81e10
    assert norm["H_t"] == 3.51 and norm["L_T"] == 3.51
    assert norm["H_h"] == 3.64 and norm["L_H"] == 3.64
    assert norm["H_f"] == 3.88 and norm["L_F"] == 3.88
    assert norm["H_f_cal"] == 3.875
    assert norm["delta_h_shared_cal"] == 0.447
    assert norm["delta_h_family"] == 0.240
    assert norm["delta_h_individual"] == 0.130
    assert norm["eta_t"] == 0.98
    assert norm["P_star_M_t"] == 1.28e9
    # Config snapshot subtree is untouched
    assert norm["config_snapshot"] == {"d_model": 1024, "eta": 1e-5}

    # Verify primary-key stamping puts canonical InfoSD keys ahead of legacy keys
    stamped = stamp_infosd_primary_keys({"delta_h_univ_cal": 0.35, "delta_h_spec": 0.12})
    keys_list = list(stamped.keys())
    assert keys_list.index("delta_h_shared_cal") < keys_list.index("delta_h_univ_cal")

    # If canonical frozen receipt exists on disk, verify load_infosd_json leaves disk SHA-256 intact
    frozen_cands = sorted((REPO_ROOT / "results").rglob("*.json"))
    checked = 0
    for jf in frozen_cands:
        sc = Path(f"{jf}.sha256")
        if not sc.is_file():
            continue
        expected_sha = sc.read_text(encoding="utf-8").strip().split()[0]
        before_bytes = jf.read_bytes()
        assert hashlib.sha256(before_bytes).hexdigest() == expected_sha
        doc = load_infosd_json(jf)
        assert doc is not None
        assert jf.read_bytes() == before_bytes
        checked += 1
        if checked >= 5:
            break
