"""Invariants of the one infrastructure-identifier guard."""
from __future__ import annotations

import pytest

from src.infosd.core.io import assert_no_forbidden_infra_strings


@pytest.mark.parametrize(
    "leak",
    [
        "po-dcj4oiargw57zy4s",
        "job-abcdefgh12",
        "pod-abcd1234",
        "node-3",
        "10.12.0.7",
        "xr-worker-17",
        "launcher-master-0",
        "h200-a01",
        "compute-tju-l20",
    ],
)
def test_guard_rejects_transient_infra_ids_in_values_keys_and_lists(leak: str) -> None:
    for payload in ({"host": f"ran on {leak}"}, {leak: 1}, {"runs": [{"ids": ("ok", leak)}]}):
        with pytest.raises(ValueError, match="forbidden cluster/pod identifier"):
            assert_no_forbidden_infra_strings(payload)


def test_guard_accepts_semantic_run_ids_and_numbers() -> None:
    assert_no_forbidden_infra_strings(
        {"run_id": "demand_cal_m2000_seed0", "n_nodes": 2, "tokens": 10036464, "notes": ["nodes", "repo-abcdefgh"]}
    )
