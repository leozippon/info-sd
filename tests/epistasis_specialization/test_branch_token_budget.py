"""CPU tests for the branch budget: a fraction of the parent's realized tokens, and nothing else, ends the run."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.epistasis_specialization import (  # noqa: E402
    BRANCH_BUDGET_STOP_REASON,
    BRANCH_TOKEN_ACCOUNTING_UNIT,
    EpistasisRunSpec,
    build_parent_continuation_run_spec,
    is_epistasis_run_completed,
    open_specialization_corpus,
    read_parent_checkpoint,
    resolve_branch_token_budget,
    run_epistasis_training,
)
from src.infosd.panmodal_arena.spec import build_toy_arena_spec  # noqa: E402
from tests.epistasis_specialization.parent_checkpoint_fixture import (  # noqa: E402
    write_flagship_parent_checkpoint,
)
from tests.epistasis_specialization.test_specialization_corpus_reader import (  # noqa: E402
    RESIDENT_PLAN,
    _tiny_megacorpus,
)

PARENT_TOKENS: int = 4_000_000
BRANCH_FRACTION: float = 250.0 / PARENT_TOKENS  # ~one step of the tiny corpus below


def _toy_spec():
    return build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=128)


def test_fraction_is_validated_and_converted_against_the_parent(tmp_path: Path) -> None:
    """The fraction is the only way to size a branch, and it is checked before any training starts."""
    spec = _toy_spec()
    ckpt = tmp_path / "ckpt_parent.pt"
    write_flagship_parent_checkpoint(ckpt, spec, realized_tokens_seen=PARENT_TOKENS)
    parent = read_parent_checkpoint(ckpt)

    assert resolve_branch_token_budget(None, parent) is None
    assert resolve_branch_token_budget(0.25, parent) == PARENT_TOKENS // 4
    assert resolve_branch_token_budget(1.0, parent) == PARENT_TOKENS
    with pytest.raises(ValueError, match="would train on nothing"):
        resolve_branch_token_budget(1.0e-9, parent)
    with pytest.raises(ValueError, match="realized_tokens_seen"):
        resolve_branch_token_budget(0.25, None)

    for bad in (0.0, -0.25, 1.5, float("nan")):
        with pytest.raises(ValueError, match="branch_token_fraction must be a fraction"):
            build_parent_continuation_run_spec(
                run_id="bad_fraction", parent_checkpoint=ckpt, branch_token_fraction=bad
            )

    with pytest.raises(ValueError, match="needs train_mode='continue_from_flagship'"):
        EpistasisRunSpec(
            run_id="wall_clock_is_not_a_budget",
            pool_type="panmodal_corpus",
            model_spec=spec,
            branch_token_fraction=0.1,
        )

    run_spec, _ = build_parent_continuation_run_spec(
        run_id="fraction_round_trip", parent_checkpoint=ckpt, branch_token_fraction=0.5
    )
    assert run_spec.branch_token_fraction == 0.5
    assert EpistasisRunSpec.from_dict(run_spec.to_dict()).branch_token_fraction == 0.5


def test_branch_stops_at_the_realized_token_budget_and_records_it(tmp_path: Path) -> None:
    """The run ends on realized tokens well before its epoch schedule, and the receipt carries the budget."""
    spec = _toy_spec()
    ckpt = tmp_path / "ckpt_parent.pt"
    write_flagship_parent_checkpoint(ckpt, spec, realized_tokens_seen=PARENT_TOKENS)
    root, index_path, _ = _tiny_megacorpus(tmp_path)
    corpus = open_specialization_corpus(
        index_path, megacorpus_root=root, seed=11, epoch=0, epoch_plan=RESIDENT_PLAN
    )

    run_spec, parent = build_parent_continuation_run_spec(
        run_id="branch_budget_stop",
        parent_checkpoint=ckpt,
        branch_token_fraction=BRANCH_FRACTION,
        epochs=5,
        global_batch_size=4,
        micro_batch_size=2,
        precision="fp32",
        seed=11,
    )
    out_dir = tmp_path / "out"
    receipt = run_epistasis_training(
        run_spec, output_dir=out_dir, corpus=corpus, fork_checkpoint=ckpt, device="cpu"
    )

    budget = receipt["branch_token_budget"]
    assert budget["absolute_tokens"] == int(BRANCH_FRACTION * PARENT_TOKENS) == 250
    assert budget["parent_realized_tokens_seen"] == parent.realized_tokens_seen == PARENT_TOKENS
    assert budget["fraction_of_parent_realized_tokens"] == BRANCH_FRACTION
    assert budget["accounting_unit"] == BRANCH_TOKEN_ACCOUNTING_UNIT
    assert budget["reached"] is True and budget["realized_tokens"] >= budget["absolute_tokens"]
    assert receipt["branch_realized_tokens"] == budget["realized_tokens"]
    assert receipt["stop_reason"] == BRANCH_BUDGET_STOP_REASON
    assert receipt["status"] == "complete"
    # The schedule would have run five epochs of two steps; the budget stopped it inside the first.
    assert receipt["total_steps"] == 10 and receipt["global_step"] <= 2

    saved = json.loads((out_dir / "runs" / f"{run_spec.run_id}.json").read_text(encoding="utf-8"))
    assert saved["branch_token_budget"] == budget
    assert is_epistasis_run_completed(out_dir / "runs", run_spec.run_id)

    # A rerun is a no-op: the budget-stopped receipt is the terminal state of the run.
    again = run_epistasis_training(
        run_spec, output_dir=out_dir, corpus=corpus, fork_checkpoint=ckpt, device="cpu"
    )
    assert again["global_step"] == receipt["global_step"]
    assert again["branch_realized_tokens"] == receipt["branch_realized_tokens"]


def test_unbudgeted_run_still_counts_realized_tokens(tmp_path: Path) -> None:
    """Without a fraction the epoch schedule ends the run, and the receipt still reports realized tokens."""
    root, index_path, _ = _tiny_megacorpus(tmp_path)
    corpus = open_specialization_corpus(
        index_path, megacorpus_root=root, seed=3, epoch=0, epoch_plan=RESIDENT_PLAN
    )
    run_spec = EpistasisRunSpec(
        run_id="no_branch_budget",
        pool_type="panmodal_corpus",
        model_spec=_toy_spec(),
        epochs=1,
        milestone_epochs=(),
        global_batch_size=4,
        micro_batch_size=2,
        precision="fp32",
        seed=3,
    )
    receipt = run_epistasis_training(run_spec, output_dir=tmp_path / "out", corpus=corpus, device="cpu")
    assert receipt["branch_token_budget"] is None
    assert receipt["stop_reason"] == "schedule_completed"
    assert receipt["completed_epoch"] == 1
    assert receipt["branch_realized_tokens"] > 0
