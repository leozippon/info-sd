"""Unit tests for multimodal conditional output-track bits Delta h(X | S) = H_0(X) - H_theta(X | S)."""
from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.multimodal import (
    DPLM2_STRUCT_CODEBOOK_SIZE,
    ESM3_STRUCT_CODEBOOK_SIZE,
    MULTIMODAL_TRACK_BITS_SCHEMA,
    MultiTrackProteinTransformer,
    MultimodalRunSpec,
    build_conditional_track_metrics,
    compute_empirical_codebook_entropy,
    compute_general_temperature_calibrated_bits,
    compute_joint_track_bits,
    evaluate_dplm2_structure_track,
    evaluate_esm3_structure_track,
    evaluate_joint_to_seq_structure_track,
    load_codebook_histogram,
    sample_cath_s40_reference_backbones,
    save_codebook_histogram,
)
from src.capability.open_model_audit.cohort import Paired3DRecord
from src.capability.unified.dplm2_adapter import (
    AA_CLS_ID,
    AA_EOS_ID,
    AA_MASK_ID,
    PAD_ID,
    STRUCT_CLS_ID,
    STRUCT_EOS_ID,
    STRUCT_MASK_ID,
    STRUCT_VOCAB_OFFSET,
)

from tests.multimodal.test_multimodal_suite import _make_tiny_multimodal_bundle


def test_empirical_codebook_entropy_never_substitutes_uniform_log2_v(tmp_path: Path) -> None:
    """Skewed codebook must produce H0_empirical_bits < H_uniform_codebook_bits and Delta h against H0_empirical."""
    # Strongly skewed distribution over V = 64: 75% code 0, 25% code 1 -> exact H_0 = 0.81127812... bits
    toks = np.array([0] * 750 + [1] * 250, dtype=np.int64)
    stats, counts = compute_empirical_codebook_entropy(
        toks, 64, reference_source="synthetic_skewed", n_ref_domains=10
    )
    expected_h0 = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    assert stats["H0_empirical_bits"] == pytest.approx(expected_h0, abs=1e-10)
    assert stats["H_uniform_codebook_bits"] == pytest.approx(6.0, abs=1e-12)
    assert stats["H0_empirical_bits"] < stats["H_uniform_codebook_bits"] - 5.0
    assert stats["n_active_codes"] == 2
    assert stats["codebook_nonuniformity_bits"] == pytest.approx(6.0 - expected_h0, abs=1e-10)

    # build_conditional_track_metrics MUST subtract from H0_empirical_bits, NEVER H_uniform_codebook_bits!
    m_uncal = build_conditional_track_metrics(h_theta_bits=0.5, h0_stats=stats, cal_res=None)
    assert m_uncal["delta_h_X_given_S_bits"] == pytest.approx(expected_h0 - 0.5, abs=1e-10)
    assert m_uncal["Delta_cal_X_given_S_bits"] is None
    assert m_uncal["H_theta_X_given_S_cal_bits"] is None
    assert m_uncal["delta_h_X_given_S_cal_bits"] is None

    # Save & reload histogram round-trip
    hp = save_codebook_histogram(tmp_path / "hist.json", stats, counts, tokenizer_id="toy_64")
    assert hp.with_name(hp.name + ".sha256").is_file()
    reloaded = load_codebook_histogram(hp, expected_codebook_size=64)
    assert reloaded["H0_empirical_bits"] == pytest.approx(expected_h0, abs=1e-10)

    # Fail-fast on out-of-range tokens or empty array
    with pytest.raises(ValueError):
        compute_empirical_codebook_entropy(np.array([0, 64]), 64, reference_source="bad")
    with pytest.raises(ValueError):
        compute_empirical_codebook_entropy(np.array([], dtype=np.int64), 64, reference_source="empty")


def test_general_temperature_calibration_categorical_and_factorized_equivalence() -> None:
    """Eq. (3b) scaling works for large V and factorized binary LFQ logits match exact 2^B joint expansion."""
    torch.manual_seed(7)
    # 1. Overconfident categorical logits (V = 256)
    n_pos, vocab = 400, 256
    targets = torch.randint(0, vocab, (n_pos,))
    logits = torch.randn(n_pos, vocab) * 4.5
    logits[torch.arange(n_pos), targets] += 3.0
    cal = compute_general_temperature_calibrated_bits(logits, targets, chunk_size=128)
    assert cal["Delta_cal_bits"] > 0.1
    assert cal["optimal_temperature"] > 1.2
    assert cal["raw_bits_per_res"] == pytest.approx(
        cal["calibrated_bits_per_res"] + cal["Delta_cal_bits"], abs=1e-9
    )

    # 2. Exact mathematical equivalence between factorized (N, B, 2) LFQ scaling and 2^B joint scaling!
    n_bits = 6
    n_codes = 1 << n_bits  # 64
    n_b = 150
    bit_logits = torch.randn(n_b, n_bits, 2) * 3.0
    code_targets = torch.randint(0, n_codes, (n_b,))
    weights = torch.rand(n_b, dtype=torch.float64) + 0.1

    # Expand factorized binary logits to exact 64-class joint logits: Z(c) = sum_j z_{j, bit_j(c)}
    all_codes = torch.arange(n_codes, dtype=torch.long)
    shifts = torch.arange(n_bits - 1, -1, -1, dtype=torch.long)
    code_bits = ((all_codes.unsqueeze(-1) >> shifts) & 1)  # (64, 6)
    joint_logits = torch.zeros((n_b, n_codes), dtype=torch.float32)
    for j in range(n_bits):
        joint_logits += bit_logits[:, j, code_bits[:, j]]

    cal_fact = compute_general_temperature_calibrated_bits(
        bit_logits, code_targets, weights=weights, factorized_bits=True, chunk_size=64
    )
    cal_joint = compute_general_temperature_calibrated_bits(
        joint_logits, code_targets, weights=weights, factorized_bits=False, chunk_size=64
    )
    assert cal_fact["raw_bits_per_res"] == pytest.approx(cal_joint["raw_bits_per_res"], abs=1e-5)
    assert cal_fact["calibrated_bits_per_res"] == pytest.approx(cal_joint["calibrated_bits_per_res"], abs=1e-5)
    assert cal_fact["Delta_cal_bits"] == pytest.approx(cal_joint["Delta_cal_bits"], abs=1e-5)
    assert cal_fact["optimal_temperature"] == pytest.approx(cal_joint["optimal_temperature"], rel=1e-3)

    # Chain-rule joint helper
    jb = compute_joint_track_bits(1.2, 0.8, delta_h_S_cal=1.3, delta_h_X_given_S_cal=None)
    assert jb["delta_h_S_X_joint_bits"] == pytest.approx(2.0, abs=1e-12)
    assert jb["delta_h_S_X_joint_cal_bits"] is None


@pytest.mark.parametrize("objective", ["ar", "mdm"])
def test_joint_to_seq_structure_track_and_cli_e2e(tmp_path: Path, objective: str) -> None:
    """Controlled joint_to_seq evaluates 3-tier Delta h(X | S) + Delta_cal(X | S) + joint Delta h(S, X)."""
    bundle_dir = tmp_path / f"bundle_{objective}"
    bundle = _make_tiny_multimodal_bundle(bundle_dir, seed=29)
    splits = bundle.load_splits()

    torch.manual_seed(13)
    model = MultiTrackProteinTransformer("0.5m", mode="joint_to_seq", objective=objective, max_seq_len=64).eval()

    res = evaluate_joint_to_seq_structure_track(
        model,
        unseen_fold_store=splits["eval_unseen_fold"],
        unseen_homolog_store=splits["eval_unseen_homolog"],
        train_store=splits["train"],
        max_train_domains=16,
        batch_size=8,
        precision="fp32_strict",
        eval_temperature_calibration=True,
        sequence_delta_h_by_split={
            "unseen_fold": {"delta_h_S_bits": 0.45, "delta_h_S_cal_bits": 0.50},
            "train": {"delta_h_S_bits": 0.90, "delta_h_S_cal_bits": None},
        },
    )
    assert res["schema"] == MULTIMODAL_TRACK_BITS_SCHEMA
    assert res["codebook_size"] == 20
    assert res["h0_codebook"]["H_uniform_codebook_bits"] == pytest.approx(math.log2(20.0), abs=1e-12)
    assert res["h0_codebook"]["H0_empirical_bits"] <= res["h0_codebook"]["H_uniform_codebook_bits"]

    dec = res["decomposition"]
    assert dec["tier_mode"] == "3_tier"
    assert dec["conservation_error"] < 1e-12
    assert dec["Delta_cal_unseen_fold_X_given_S"] is not None
    assert dec["Delta_cal_unseen_fold_X_given_S"] >= 0.0
    assert res["joint_bits"]["unseen_fold"]["delta_h_S_X_joint_bits"] == pytest.approx(
        0.45 + res["splits"]["unseen_fold"]["delta_h_X_given_S_bits"], abs=1e-12
    )
    assert res["joint_bits"]["train"]["delta_h_S_X_joint_cal_bits"] is None

    # Save a checkpoint and run the CLI end-to-end
    if objective == "mdm":
        ckpt_dir = tmp_path / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        spec = MultimodalRunSpec(
            run_id="mm_joint_to_seq_mdm_0p5m_e2",
            mode="joint_to_seq",
            objective="mdm",
            scale_id="0.5m",
            max_epochs=2,
            precision="fp32_strict",
        )
        ckpt_path = ckpt_dir / f"{spec.run_id}_final.pt"
        torch.save(
            {"run_spec": spec.to_dict(), "epoch": 2, "model_state_dict": model.state_dict()},
            ckpt_path,
        )
        out_dir = tmp_path / "track_out"
        cli = REPO_ROOT / "scripts/capability/multimodal/eval_multimodal_output_track_bits.py"
        subprocess.run(
            [
                sys.executable,
                str(cli),
                "--family",
                "joint_to_seq",
                "--multimodal-bundle",
                str(bundle_dir),
                "--checkpoints-dir",
                str(ckpt_dir),
                "--out-dir",
                str(out_dir),
                "--device",
                "cpu",
                "--precision",
                "fp32_strict",
                "--batch-size",
                "8",
                "--max-train-domains",
                "16",
            ],
            cwd=str(REPO_ROOT),
            check=True,
        )
        out_json = out_dir / f"track_bits_{spec.run_id}.json"
        assert out_json.is_file() and out_json.with_name(out_json.name + ".sha256").is_file()
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        assert doc["decomposition"]["conservation_error"] < 1e-12


class _MockDPLM2Adapter:
    """Minimal pure-PyTorch mock of DPLM2Adapter supporting standard & bit heads."""

    def __init__(self, *, is_bit: bool) -> None:
        self.arm = "dplm2-bit-650m" if is_bit else "dplm2-150m"
        self.spec = SimpleNamespace(is_bit=is_bit)
        self.device = "cpu"
        self.dtype = "float32"
        self.model = SimpleNamespace(codebook_embed_dim=13)
        self.seen_single_modality: list[bool] = []
        self.seen_aa_mask_counts: list[int] = []
        self.seen_struct_mask_counts: list[int] = []

    def _precision_ctx(self):
        import contextlib

        return contextlib.nullcontext()

    def encode_backbone(self, coords: np.ndarray) -> np.ndarray:
        L = int(coords.shape[0])
        codes = (np.arange(L, dtype=np.int64) * 37 + int(abs(coords[0, 0, 0]) * 10)) % DPLM2_STRUCT_CODEBOOK_SIZE
        return codes + STRUCT_VOCAB_OFFSET

    def _build_paired_ids(self, aa_ids_list, struct_ids_list):
        max_len = max(len(a) for a in aa_ids_list)
        half = max_len + 2
        out = torch.full((len(aa_ids_list), 2 * half), PAD_ID, dtype=torch.long)
        for i, (a_ids, s_ids) in enumerate(zip(aa_ids_list, struct_ids_list)):
            L = len(a_ids)
            out[i, 0] = STRUCT_CLS_ID
            out[i, 1 : 1 + L] = torch.as_tensor(s_ids, dtype=torch.long)
            out[i, 1 + L] = STRUCT_EOS_ID
            out[i, half] = AA_CLS_ID
            out[i, half + 1 : half + 1 + L] = torch.as_tensor(a_ids, dtype=torch.long)
            out[i, half + 1 + L] = AA_EOS_ID
        return out, half

    def _forward_paired(self, input_ids: torch.Tensor, *, single_modality: bool = False):
        self.seen_single_modality.append(bool(single_modality))
        half = input_ids.shape[1] // 2
        aa_half = input_ids[:, half:]
        st_half = input_ids[:, :half]
        self.seen_aa_mask_counts.append(int((aa_half == AA_MASK_ID).sum().item()))
        self.seen_struct_mask_counts.append(int((st_half == STRUCT_MASK_ID).sum().item()))
        bsz, total = input_ids.shape
        gen = torch.Generator().manual_seed(int(input_ids.sum().item()) % 100000 + 1)
        if self.spec.is_bit:
            st_logits = torch.randn((bsz, half, 26), generator=gen) * 2.0
            return {"struct_logits": st_logits}
        vocab = STRUCT_VOCAB_OFFSET + DPLM2_STRUCT_CODEBOOK_SIZE + 5
        logits = torch.randn((bsz, total, vocab), generator=gen) * 1.5
        return {"logits": logits}


@pytest.mark.parametrize("is_bit", [False, True])
def test_dplm2_structure_track_both_standard_and_bit_heads(is_bit: bool) -> None:
    """DPLM-2 structure track masks ONLY structure half, keeps AA unmasked, handles standard & bit heads."""
    rng = np.random.default_rng(17)
    recs = [
        Paired3DRecord(
            record_id=f"rec_{i}",
            sequence="ACDEFGHIKLMNPQRSTVWY",
            seq_len=20,
            seq_sha256=f"sha_dplm2_{i}",
            domain_group="natural_cath_s40" if i < 2 else "de_novo_zero_hit",
            source_kind="test",
            coords_key=f"k_{i}",
            three_di_seq="D" * 20,
        )
        for i in range(4)
    ]
    coords_by_key = {f"k_{i}": rng.normal(size=(20, 4, 3)).astype(np.float32) for i in range(4)}
    ad = _MockDPLM2Adapter(is_bit=is_bit)

    res = evaluate_dplm2_structure_track(
        ad,
        recs,
        coords_by_key,
        n_mdm_strata=4,
        n_mlm15_draws=2,
        eval_temperature_calibration=True,
        max_calibration_positions=512,
    )
    assert res["codebook_size"] == DPLM2_STRUCT_CODEBOOK_SIZE
    assert res["is_factorized_bit_head"] is is_bit
    # Crucial conditioning invariants: single_modality=False, AA never masked, struct always masked!
    assert all(sm is False for sm in ad.seen_single_modality)
    assert all(c == 0 for c in ad.seen_aa_mask_counts)
    assert all(c > 0 for c in ad.seen_struct_mask_counts)
    assert "natural_cath_s40" in res["by_domain_group"]
    assert "de_novo_zero_hit" in res["by_domain_group"]
    for mode in ("mdm_16", "mlm_15", "all_mask"):
        blk = res["overall"][mode]
        assert blk["H0_empirical_bits"] < blk["H_uniform_codebook_bits"]
        assert blk["Delta_cal_X_given_S_bits"] is not None and blk["Delta_cal_X_given_S_bits"] >= 0.0
        assert blk["H_theta_X_given_S_bits"] == pytest.approx(
            blk["H_theta_X_given_S_cal_bits"] + blk["Delta_cal_X_given_S_bits"], abs=1e-6
        )


class _MockESM3Model(torch.nn.Module):
    """Lightweight mock ESM-3 model verifying 4,096 VQ codebook slicing & unmasked AA conditioning."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.tokenizers = SimpleNamespace(
            structure=SimpleNamespace(mask_token_id=4096, bos_token_id=4098, eos_token_id=4097)
        )
        self.seq_seen: list[torch.Tensor] = []
        self.struct_mask_counts: list[int] = []

    def encode(self, item):
        seq, _coords = item
        L = len(seq)
        seq_t = torch.arange(1, L + 3, dtype=torch.long)
        # Put 1 invalid structure token (4096) at residue index 0 to test invalid-position skipping!
        st_body = torch.arange(L, dtype=torch.long) % 32
        st_body[0] = 4096
        struct_t = torch.cat(
            [torch.tensor([4098], dtype=torch.long), st_body, torch.tensor([4097], dtype=torch.long)]
        )
        return SimpleNamespace(sequence=seq_t, structure=struct_t)

    def forward(self, *, sequence_tokens: torch.Tensor, structure_tokens: torch.Tensor):
        self.seq_seen.append(sequence_tokens.detach().clone())
        self.struct_mask_counts.append(int((structure_tokens == 4096).sum().item()))
        bsz, slen = structure_tokens.shape
        # Include 5 extra special-token logits (4101 total) with giant values to verify strict :4096 slicing!
        gen = torch.Generator().manual_seed(int(structure_tokens.sum().item()) % 100000 + 3)
        st_logits = torch.randn((bsz, slen, 4101), generator=gen)
        st_logits[..., 4096:] = 1000.0
        return SimpleNamespace(structure_logits=st_logits)


def test_esm3_structure_track_mdm_mlm_loo_and_codebook_slicing() -> None:
    """ESM-3 track evaluates MDM-16, MLM-15, LOO, all_mask with strict :4096 slicing & unmasked AA."""
    rng = np.random.default_rng(23)
    recs = [
        Paired3DRecord(
            record_id=f"e_{i}",
            sequence="ACDEFGHIKLMNPQRSTVWY",
            seq_len=20,
            seq_sha256=f"sha_esm3_{i}",
            domain_group="natural_cath_s40" if i == 0 else "de_novo_zero_hit",
            source_kind="test",
            coords_key=f"ek_{i}",
            three_di_seq="D" * 20,
        )
        for i in range(2)
    ]
    coords_by_key = {f"ek_{i}": rng.normal(size=(20, 4, 3)).astype(np.float32) for i in range(2)}
    mock_esm3 = _MockESM3Model().eval()

    res = evaluate_esm3_structure_track(
        mock_esm3,
        recs,
        coords_by_key,
        device="cpu",
        n_mdm_strata=4,
        n_mlm15_draws=2,
        n_loo_probes=4,
        loo_batch_size=2,
        eval_temperature_calibration=True,
        max_calibration_positions=512,
    )
    assert res["codebook_size"] == ESM3_STRUCT_CODEBOOK_SIZE
    assert res["n_skipped_invalid_struct_tokens"] == 2  # 1 per protein
    # Sequence tokens must remain unmasked (identical to encoded seq_t) on every single call
    expected_seq = torch.arange(1, 23, dtype=torch.long)
    for seen in mock_esm3.seq_seen:
        assert torch.equal(seen[0], expected_seq)
    for mode in ("mdm_16", "mlm_15", "loo", "all_mask"):
        blk = res["overall"][mode]
        # If :4096 slicing failed, giant logits (1000.0) on special tokens would push CE > 1000 bits!
        assert blk["H_theta_X_given_S_bits"] < 20.0
        assert blk["Delta_cal_X_given_S_bits"] is not None
        assert blk["Delta_cal_X_given_S_bits"] >= 0.0


def _make_synthetic_pdb_text(n_residues: int) -> str:
    lines: list[str] = []
    atom_serial = 1
    for res_idx in range(1, n_residues + 1):
        z = float(res_idx) * 1.5
        for aname, dx, dy, dz in (
            ("N", -1.2, 0.0, 0.0),
            ("CA", 0.0, 0.0, 0.0),
            ("C", 1.2, 0.4, 0.0),
            ("O", 1.8, 1.3, 0.2),
        ):
            lines.append(
                f"ATOM  {atom_serial:5d} {aname:^4s} ALA A{res_idx:4d}    "
                f"{dx:8.3f}{dy:8.3f}{z + dz:8.3f}  1.00 92.50           {aname[0]:>2s}"
            )
            atom_serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def test_sample_cath_s40_reference_backbones_unpacks_three_tuple_from_tgz(tmp_path: Path) -> None:
    """Regression: parse_pdb_backbone_lines returns (seq, coords, plddt); tgz sampler must unpack cleanly."""
    tgz_path = tmp_path / "synthetic_cath.pdb.tgz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        for name, n_res in (("1abcA00.pdb", 55), ("2xyzB01.pdb", 10), ("empty00.pdb", 0)):
            payload = _make_synthetic_pdb_text(n_res).encode("utf-8") if n_res > 0 else b"REMARK empty\n"
            info = tarfile.TarInfo(name=f"dompdb/{name}")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    sampled = sample_cath_s40_reference_backbones(
        tgz_path, max_domains=5, min_len=50, max_len=128, seed=20261128
    )
    assert len(sampled) == 1
    dom_id, seq, coords = sampled[0]
    assert dom_id == "1abcA00"
    assert seq == "A" * 55
    assert coords.shape == (55, 4, 3)
    assert coords.dtype == np.float32
    assert bool(np.isfinite(coords).all())


def test_sample_cath_s40_reference_backbones_forward_offset_order_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """extractfile() must seek monotonically forward in archive offset order while preserving rng order."""
    tgz_path = tmp_path / "multi_cath.pdb.tgz"
    # Create 24 entries in reverse alphabetical order so name-sort != archive offset order;
    # 18 are too short (L=10) so the first 2*max_domains batch (size 6) requires fallback.
    entries = []
    for i in range(24):
        name = f"dom{23 - i:02d}A00.pdb"
        n_res = 60 if (i % 4 == 0) else 10
        entries.append((name, n_res))

    with tarfile.open(tgz_path, "w:gz") as tf:
        for name, n_res in entries:
            payload = _make_synthetic_pdb_text(n_res).encode("utf-8")
            info = tarfile.TarInfo(name=f"dompdb/{name}")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    seen_offsets: list[tuple[int, int]] = []
    orig_extractfile = tarfile.TarFile.extractfile

    def _spy_extractfile(self: tarfile.TarFile, member):
        if isinstance(member, tarfile.TarInfo):
            seen_offsets.append((member.offset_data, member.offset))
        return orig_extractfile(self, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", _spy_extractfile)

    sampled = sample_cath_s40_reference_backbones(
        tgz_path, max_domains=3, min_len=50, max_len=128, seed=12345
    )

    # Expected exact rng.permutation order over name-sorted members
    rng = np.random.default_rng(12345)
    valid_by_name = {Path(name).stem for name, n_res in entries if 50 <= n_res <= 128}
    sorted_names = sorted(Path(name).stem for name, _ in entries)
    perm = rng.permutation(len(sorted_names))
    expected_ids = [sorted_names[int(i)] for i in perm if sorted_names[int(i)] in valid_by_name][:3]

    assert [dom_id for dom_id, _seq, _coords in sampled] == expected_ids

    # Within each batch pass (first batch size 2*3=6, then next batch size 12, ...), offsets are strictly non-decreasing.
    assert len(seen_offsets) >= 6
    assert seen_offsets[:6] == sorted(seen_offsets[:6])
    if len(seen_offsets) > 6:
        rem = seen_offsets[6:]
        assert rem[:12] == sorted(rem[:12])
