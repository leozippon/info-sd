"""Tests for P2 Item 7: 650M checkpoint probing & milestone snapshot compatibility."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.probing.extractor import (
    _infer_scale_id_from_state_dict,
    get_layer_names,
    load_stage2_checkpoint,
)
from src.capability.supply_demand.model import VariableLengthProteinTransformer
from src.capability.supply_demand.spec import SCALE_SPECS, Stage2RunSpec, vram_safe_micro_batch_cap


def test_650m_scale_inference_and_layer_names_meta() -> None:
    """Verify 650M checkpoints infer cleanly from state_dict and expose all 35 layerwise taps."""
    spec650 = SCALE_SPECS["650m"]
    with torch.device("meta"):
        m650 = VariableLengthProteinTransformer(spec650, "ar", max_seq_len=384)
        inferred = _infer_scale_id_from_state_dict(m650.state_dict())
    assert inferred == "650m"
    names = get_layer_names(spec650.n_layers)
    assert len(names) == 35
    assert names[0] == "emb" and names[1] == "block_1" and names[-2] == "block_33" and names[-1] == "norm_f"
    # Verify VRAM-safe probing batch cap shrinks cleanly on 80GB H100 and 46GB L20
    assert vram_safe_micro_batch_cap("650m", 80 * 1024**3, 128) <= 16
    assert vram_safe_micro_batch_cap("650m", 46 * 1024**3, 128) <= 8


def test_load_milestone_snapshot_checkpoint_filename_and_epoch(tmp_path: Path) -> None:
    """Verify load_stage2_checkpoint loads <run_id>_e0005.pt milestone snapshots with exact epoch."""
    spec = Stage2RunSpec(
        run_id="s2lg_m2372_all_cath_ar_0p5m_e20",
        arm_id="M2372_all_cath",
        objective="ar",
        scale_id="0.5m",
        max_epochs=20,
        save_milestone_epochs=(1, 5, 10, 20),
    )
    model = VariableLengthProteinTransformer("0.5m", "ar", max_seq_len=64)
    ckpt_path = tmp_path / f"{spec.run_id}_e0005.pt"
    torch.save(
        {
            "run_spec": spec.to_dict(),
            "epoch": 5,
            "global_step": 100,
            "tokens_seen": 12345,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    loaded = load_stage2_checkpoint(ckpt_path, device="cpu")
    assert loaded.epoch == 5
    assert loaded.scale_id == "0.5m"
    assert loaded.objective == "ar"
    assert loaded.paradigm_display == "AR"
    assert loaded.run_id == spec.run_id
