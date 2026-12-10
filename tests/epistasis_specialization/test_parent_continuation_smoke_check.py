"""CPU test of the continuation smoke-check CLI: one command, every stage, one verified receipt."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.epistasis_specialization.run_parent_continuation_smoke_check import (  # noqa: E402
    RECEIPT_SUFFIX,
    SMOKE_CHECK_SCHEMA,
    main as smoke_check_main,
    mutated_site_panel,
    resident_epoch_plan,
    synthetic_labels,
)
from src.infosd.epistasis_specialization import BRANCH_BUDGET_STOP_REASON  # noqa: E402
from src.infosd.panmodal_arena.epoch_shard_plan import SAMPLING_COMPONENTS  # noqa: E402
from src.infosd.panmodal_arena.spec import build_toy_arena_spec  # noqa: E402
from src.infosd.supply_demand.corpus import sha256_file  # noqa: E402
from tests.epistasis_specialization.parent_checkpoint_fixture import (  # noqa: E402
    write_flagship_parent_checkpoint,
)
from tests.epistasis_specialization.test_specialization_corpus_reader import (  # noqa: E402
    _tiny_megacorpus,
)

PARENT_TOKENS: int = 4_000_000


def test_resident_plan_and_label_helpers() -> None:
    """The default plan names every sampling component, and the synthetic labels are monotone and bounded."""
    assert set(resident_epoch_plan()["staged_tokens"]) == set(SAMPLING_COMPONENTS)

    sites, alleles = mutated_site_panel("ACDEFGHIKLMNPQRSTVWY", 5)
    assert sites == (0, 5, 10, 14, 19) and len(alleles) == 5
    assert all(alleles[p] != "ACDEFGHIKLMNPQRSTVWY"[p] for p in sites)
    with pytest.raises(ValueError, match="n_mutated_sites"):
        mutated_site_panel("ACDEF", 2)

    low = synthetic_labels([-4.0, 0.0], [0.0, 0.0])
    high = synthetic_labels([4.0, 0.0], [0.0, 4.0])
    assert all(-0.5 <= float(v) <= 2.5 for v in (*low, *high))
    assert float(low[0]) < float(high[0]) and float(low[1]) < float(high[1])


def test_cli_walks_the_whole_path_and_writes_a_verified_receipt(tmp_path: Path) -> None:
    """Parent, continuation, downstream fit and receipt, driven by a checkpoint path and a tiny token budget."""
    spec = build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128)
    ckpt = tmp_path / "ckpt_parent.pt"
    _, digest = write_flagship_parent_checkpoint(ckpt, spec, realized_tokens_seen=PARENT_TOKENS)
    root, index_path, _ = _tiny_megacorpus(tmp_path)
    out_dir = tmp_path / "smoke"

    argv = [
        "--parent-checkpoint", str(ckpt),
        "--branch-tokens", "250",
        "--corpus-index", str(index_path),
        "--megacorpus-root", str(root),
        "--output-dir", str(out_dir),
        "--global-batch-size", "4",
        "--micro-batch-size", "2",
        "--precision", "fp32",
        "--device", "cpu",
        "--n-mutated-sites", "4",
        "--seed", "11",
    ]
    assert smoke_check_main(argv) == 0

    receipt_path = out_dir / f"parent_continuation_smoke_check{RECEIPT_SUFFIX}"
    sidecar = receipt_path.with_name(f"{receipt_path.name}.sha256")
    assert sidecar.read_text(encoding="utf-8").split()[0] == sha256_file(receipt_path)

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["schema"] == SMOKE_CHECK_SCHEMA and receipt["status"] == "complete"
    assert receipt["parent"]["checkpoint_sha256"] == digest
    assert receipt["parent"]["realized_tokens_seen"] == PARENT_TOKENS
    assert receipt["requested_branch_tokens"] == 250
    assert receipt["branch_token_fraction"] == 250 / PARENT_TOKENS
    assert receipt["corpus_provenance"]["index_name"] == index_path.name
    assert receipt["continuation"]["stop_reason"] == BRANCH_BUDGET_STOP_REASON
    assert receipt["continuation"]["branch_token_budget"]["absolute_tokens"] == 250
    assert receipt["continuation"]["branch_token_budget"]["reached"] is True

    fit = receipt["downstream_fit"]
    assert fit["n_low_order_labels"] == 10 and fit["n_high_order_queries"] == 4
    assert fit["phi_dim"] == spec.d_model and fit["wt_length"] > 0
    assert all(isinstance(fit[k], float) for k in ("spearman_high_order", "rmse_high_order", "mean_predictive_std"))

    zero_budget = list(argv)
    zero_budget[argv.index("--branch-tokens") + 1] = "0"
    with pytest.raises(SystemExit, match="--branch-tokens must be in"):
        smoke_check_main(zero_budget)
