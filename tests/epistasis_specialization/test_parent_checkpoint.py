"""CPU tests for parent-model reconstruction: the checkpoint path is the only configuration."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.infosd.epistasis_specialization import (  # noqa: E402
    EpistasisRunSpec,
    build_parent_continuation_run_spec,
    load_parent_model,
    open_specialization_corpus,
    read_parent_checkpoint,
    run_epistasis_training,
    save_wsd_fork_checkpoint,
)
from src.infosd.panmodal_arena.models import PanModalArenaModel  # noqa: E402
from src.infosd.panmodal_arena.spec import build_toy_arena_spec  # noqa: E402
from tests.epistasis_specialization.parent_checkpoint_fixture import (  # noqa: E402
    write_flagship_parent_checkpoint,
)
from tests.epistasis_specialization.test_specialization_corpus_reader import (  # noqa: E402
    RESIDENT_PLAN,
    _tiny_megacorpus,
)

PARENT_TOKENS: int = 4_000_000


def _toy_spec(max_seq_len: int = 128):
    return build_toy_arena_spec("isd_champion_moe_attnres_se3", max_seq_len=max_seq_len)


def test_parent_model_is_rebuilt_from_the_checkpoint_path_alone(tmp_path: Path) -> None:
    """Spec, identity and weights all come out of the checkpoint; nothing is re-solved or defaulted."""
    spec = _toy_spec()
    ckpt = tmp_path / "ckpt_parent.pt"
    source, digest = write_flagship_parent_checkpoint(ckpt, spec, realized_tokens_seen=PARENT_TOKENS)

    meta = read_parent_checkpoint(ckpt)
    assert meta.model_spec.to_dict() == spec.to_dict()
    assert meta.sha256 == digest and meta.realized_tokens_seen == PARENT_TOKENS
    assert meta.kind == "flagship" and meta.run_id == "flagship_parent"

    model, loaded_meta = load_parent_model(ckpt, device="cpu")
    assert isinstance(model, PanModalArenaModel) and loaded_meta.sha256 == digest
    assert model.training and any(p.requires_grad for p in model.parameters())
    got = dict(model.named_parameters())
    for name, ref in source.named_parameters():
        assert torch.equal(got[name].detach(), ref.detach()), name


def test_an_unusable_parent_fails_explicitly(tmp_path: Path) -> None:
    """A non-flagship checkpoint, a missing token count and a broken digest are errors, not fallbacks."""
    spec = _toy_spec()

    legacy = tmp_path / "steady.wsd_fork.pt"
    save_wsd_fork_checkpoint(legacy, PanModalArenaModel(spec), source_run_id="steady_mlm15", global_step=4)
    with pytest.raises(ValueError, match="unsupported checkpoint schema"):
        read_parent_checkpoint(legacy)

    zero_tokens = tmp_path / "ckpt_zero.pt"
    write_flagship_parent_checkpoint(zero_tokens, spec, realized_tokens_seen=0)
    with pytest.raises(ValueError, match="realized_tokens_seen"):
        read_parent_checkpoint(zero_tokens)

    tampered = tmp_path / "ckpt_tampered.pt"
    write_flagship_parent_checkpoint(tampered, spec, realized_tokens_seen=PARENT_TOKENS)
    tampered.with_name(f"{tampered.name}.sha256").write_text("f" * 64, encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        read_parent_checkpoint(tampered)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_parent_model(tampered, device="cpu")

    with pytest.raises(FileNotFoundError, match="Parent checkpoint not found"):
        read_parent_checkpoint(tmp_path / "absent.pt")


def test_continuation_run_spec_and_training_take_the_parent_spec(tmp_path: Path) -> None:
    """The run contract is built from the checkpoint, and a run configured for another spec refuses to start."""
    spec = _toy_spec()
    ckpt = tmp_path / "ckpt_parent.pt"
    _, digest = write_flagship_parent_checkpoint(ckpt, spec, realized_tokens_seen=PARENT_TOKENS)

    run_spec, parent = build_parent_continuation_run_spec(
        run_id="parent_continuation_smoke",
        parent_checkpoint=ckpt,
        # A quarter of the parent's tokens is far beyond this corpus, so the epoch schedule ends the run.
        branch_token_fraction=0.25,
        epochs=1,
        global_batch_size=4,
        micro_batch_size=2,
        precision="fp32",
        seed=11,
    )
    assert run_spec.model_spec.to_dict() == spec.to_dict()
    assert run_spec.train_mode == "continue_from_flagship" and run_spec.pool_type == "panmodal_corpus"
    assert run_spec.fork_checkpoint_name == ckpt.name and run_spec.milestone_epochs == ()
    assert parent.sha256 == digest

    with pytest.raises(ValueError, match="requires `fork_checkpoint`"):
        run_epistasis_training(run_spec, output_dir=tmp_path / "no_parent", corpus=None)

    root, index_path, _ = _tiny_megacorpus(tmp_path)
    corpus = open_specialization_corpus(
        index_path, megacorpus_root=root, seed=11, epoch=0, epoch_plan=RESIDENT_PLAN
    )
    mismatched = EpistasisRunSpec(
        run_id="parent_continuation_mismatch",
        pool_type="panmodal_corpus",
        model_spec=_toy_spec(max_seq_len=256),
        train_mode="continue_from_flagship",
        epochs=1,
        milestone_epochs=(),
        global_batch_size=4,
        micro_batch_size=2,
        precision="fp32",
    )
    with pytest.raises(ValueError, match="different model spec"):
        run_epistasis_training(
            mismatched, output_dir=tmp_path / "mismatch", corpus=corpus, fork_checkpoint=ckpt, device="cpu"
        )

    receipt = run_epistasis_training(
        run_spec, output_dir=tmp_path / "out", corpus=corpus, fork_checkpoint=ckpt, device="cpu"
    )
    assert receipt["status"] == "complete"
    assert receipt["fork_provenance"]["parent_checkpoint_sha256"] == digest
    assert receipt["fork_provenance"]["parent_realized_tokens_seen"] == PARENT_TOKENS
    assert receipt["stop_reason"] == "schedule_completed" and receipt["completed_epoch"] == 1
