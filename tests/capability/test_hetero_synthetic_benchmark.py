"""Unit tests for the Heterogeneous Multi-Hamiltonian Protein Benchmark (``synthetic_gt_hetero``)."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capability.core.amino_acids import AA20  # noqa: E402
from src.capability.panmodal_arena.evaluation import (  # noqa: E402
    evaluate_natural_panmodal_milestone,
)
from src.capability.panmodal_arena.models import PanModalArenaModel  # noqa: E402
from src.capability.panmodal_arena.spec import (  # noqa: E402
    MASK_AA_ID,
    VOCAB_AA,
    build_toy_arena_spec,
)
from src.capability.supply_demand.corpus import Stage2Bundle, sha256_file  # noqa: E402
from src.capability.supply_demand.spec import assert_no_forbidden_infra_strings  # noqa: E402
from src.capability.synthetic_pool.hetero_benchmark import (  # noqa: E402
    BIOPHYSICAL_REGIMES,
    HETERO_BENCHMARK_SCHEMA,
    HETERO_MEGASCALE_TARGET_SIGN_CONVENTION,
    MAX_CHAIN_LEN,
    MIN_CHAIN_LEN,
    HeteroBenchmarkConfig,
    HeteroFamilyHamiltonian,
    HeteroSyntheticBenchmarkStore,
    HeteroSyntheticEvalSuite,
    build_hetero_benchmark_ensemble,
    build_hetero_synthetic_bundle,
    build_single_family_hamiltonian,
    build_tiny_test_morph_hamiltonian,
    collate_hetero_padded_batch,
)

CLI_SCRIPT = REPO_ROOT / "scripts" / "capability" / "panmodal_arena" / "build_hetero_synthetic_benchmark.py"
_AA_IDX = {ch: i for i, ch in enumerate(AA20)}


def _aa_fraction(tokens_list: list[np.ndarray], chars: str) -> float:
    target_ids = np.array([_AA_IDX[c] for c in chars], dtype=np.uint8)
    cat = np.concatenate(tokens_list, axis=0)
    return float(np.mean(np.isin(cat, target_ids)))


def test_exact_partition_function_normalization_brute_force() -> None:
    """Verify sum_S P_GT(S | F) == 1.0 +/- 1e-6 and exact analytical E[E] and H_GT by brute-force enumeration."""
    # 1. Multi-feature miniature chain (V=3, L=9 -> 19,683 states) with hubs, long-range edge, & 3-body triad
    m_v3_a = build_tiny_test_morph_hamiltonian(
        length=9, vocab_size=3, n_hubs=2, include_triad=True, seed=101
    )
    m_v3_b = build_tiny_test_morph_hamiltonian(
        length=10, vocab_size=3, n_hubs=2, include_triad=True, seed=202
    )
    bf_a = m_v3_a.enumerate_exact_distribution()
    bf_b = m_v3_b.enumerate_exact_distribution()

    assert abs(bf_a["prob_sum"] - 1.0) < 1e-10
    assert abs(bf_b["prob_sum"] - 1.0) < 1e-10
    assert abs(bf_a["brute_expected_energy"] - bf_a["analytic_expected_energy"]) < 1e-10
    assert abs(bf_a["brute_h_gt_bits_per_res"] - bf_a["analytic_h_gt_bits_per_res"]) < 1e-10

    # Verify full variable-length multi-morph superfamily mixture sums strictly to 1.0
    fam_mix = HeteroFamilyHamiltonian(
        family_id=0,
        family_code="HET_FOLD_0000_alpha_bundle:FAM_0000",
        fold_id=0,
        fold_code="HET_FOLD_0000_alpha_bundle",
        split_role="seen",
        primary_regime="alpha_bundle",
        segment_regimes=("alpha_bundle",),
        morph_probs=np.array([0.35, 0.65], dtype=np.float64),
        morphs=(m_v3_a, m_v3_b),
    )
    p_mix_a = 0.35 * bf_a["probs"]
    p_mix_b = 0.65 * bf_b["probs"]
    assert abs(float(np.sum(p_mix_a) + np.sum(p_mix_b)) - 1.0) < 1e-10
    brute_mix_bits = float(
        -np.sum(p_mix_a * np.log2(p_mix_a)) - np.sum(p_mix_b * np.log2(p_mix_b))
    )
    assert abs(brute_mix_bits / fam_mix.mean_length - fam_mix.h_gt_bits_per_res) < 1e-10
    ev_s0 = fam_mix.evaluate_sequence(bf_a["all_sequences"][0])
    assert abs(np.exp(ev_s0["log_p_gt"]) - float(p_mix_a[0])) < 1e-12

    # 2. Full 20-AA vocabulary brute-force check (V=20, L=4 -> 160,000 states)
    m_v20 = build_tiny_test_morph_hamiltonian(
        length=4, vocab_size=20, n_hubs=2, include_triad=False, seed=303
    )
    bf_20 = m_v20.enumerate_exact_distribution()
    assert abs(bf_20["prob_sum"] - 1.0) < 1e-10
    assert abs(bf_20["brute_expected_energy"] - bf_20["analytic_expected_energy"]) < 1e-10
    assert abs(bf_20["brute_h_gt_bits_per_res"] - bf_20["analytic_h_gt_bits_per_res"]) < 1e-10


def test_ancestor_sampling_converges_to_analytical_energy_and_entropy() -> None:
    """Verify exact IID ancestor samples converge to analytical E[E_tot] and H_GT(bits/res)."""
    cfg = HeteroBenchmarkConfig(seed=20261210)
    fam = build_single_family_hamiltonian(
        family_id=0,
        fold_id=0,
        split_role="seen",
        primary_regime="alpha_beta_rossmann",
        n_domains=1,
        cfg=cfg,
        seed=777,
    )
    morph = fam.morphs[0]
    rng = np.random.Generator(np.random.PCG64(888))
    samples = morph.sample_sequences(6000, rng)
    assert samples.shape == (6000, morph.length)

    ev = morph.evaluate_energies(samples)
    emp_mean_e = float(np.mean(ev["e_total"]))
    emp_std_err = float(np.std(ev["e_total"])) / np.sqrt(6000.0)
    assert abs(emp_mean_e - morph.expected_energy) < max(0.35, 4.0 * emp_std_err)

    emp_h_bpr = float(np.mean(ev["nll_bits_per_res"]))
    assert abs(emp_h_bpr - morph.h_gt_bits_per_res) < 0.03


def test_five_regimes_variable_lengths_composition_and_3d_contact_alignment() -> None:
    """Verify L in [96, 512], all 5 biophysical profiles, 4-atom 3D geometry, and >0.85 contact AUROC."""
    ens = build_hetero_benchmark_ensemble(n_families=25, config=HeteroBenchmarkConfig(seed=20261211))
    assert len(ens.families) == 25

    all_morph_lengths = [L for f in ens.families for L in f.morph_lengths]
    assert min(all_morph_lengths) >= MIN_CHAIN_LEN
    assert max(all_morph_lengths) <= MAX_CHAIN_LEN
    # Spans 1-, 2-, and 3-domain architectures across wide length range
    assert max(all_morph_lengths) - min(all_morph_lengths) >= 180
    assert any(len(f.segment_regimes) >= 2 and len(set(f.segment_regimes)) >= 2 for f in ens.families)

    rng = np.random.Generator(np.random.PCG64(999))
    single_dom_tokens: dict[str, list[np.ndarray]] = {}
    contact_densities: dict[str, list[float]] = {r: [] for r in BIOPHYSICAL_REGIMES}

    for reg in BIOPHYSICAL_REGIMES:
        # Build a clean single-domain representative per regime to test pure regime AA & contact signatures
        pure_fam = build_single_family_hamiltonian(
            family_id=900 + len(single_dom_tokens),
            fold_id=900 + len(single_dom_tokens),
            split_role="seen",
            primary_regime=reg,
            n_domains=1,
            cfg=ens.config,
            seed=5000 + len(single_dom_tokens),
        )
        draws = pure_fam.sample_sequences(120, rng)
        single_dom_tokens[reg] = [seq_u8 for seq_u8, _ in draws]

        m0 = pure_fam.morphs[0]
        # Verify 4-atom (N, CA, C, O) + C_beta crystallographic geometry
        assert m0.coords_ncaco.shape == (m0.length, 4, 3)
        assert m0.cb_coords.shape == (m0.length, 3)
        assert np.isfinite(m0.coords_ncaco).all()
        assert np.isfinite(m0.cb_coords).all()

        ca = m0.coords_ncaco[:, 1, :]
        ca_steps = np.linalg.norm(ca[1:] - ca[:-1], axis=-1)
        assert float(np.median(ca_steps)) == pytest.approx(3.80, abs=0.12)

        n_ca = np.linalg.norm(m0.coords_ncaco[:, 1, :] - m0.coords_ncaco[:, 0, :], axis=-1)
        ca_c = np.linalg.norm(m0.coords_ncaco[:, 2, :] - m0.coords_ncaco[:, 1, :], axis=-1)
        c_o = np.linalg.norm(m0.coords_ncaco[:, 3, :] - m0.coords_ncaco[:, 2, :], axis=-1)
        assert float(np.median(n_ca)) == pytest.approx(1.44, abs=0.08)
        assert float(np.median(ca_c)) == pytest.approx(1.52, abs=0.08)
        assert float(np.median(c_o)) == pytest.approx(1.23, abs=0.08)

        max_pairs = max(1, (m0.length * (m0.length - 1)) // 2)
        contact_densities[reg].append(float(m0.contact_edges_sep24.shape[0]) / float(max_pairs))

        if reg != "disordered_idr":
            assert m0.contact_edges_sep24.shape[0] >= 12
            assert np.all(np.abs(m0.contact_edges_sep24[:, 1] - m0.contact_edges_sep24[:, 0]) >= 24)
            assert m0.contact_coupling_auroc > 0.85

    # Verify ensemble folded families also achieve > 0.85 mean contact-coupling AUROC
    folded_aurocs = [
        f.mean_contact_coupling_auroc for f in ens.families if f.primary_regime != "disordered_idr"
    ]
    assert float(np.mean(folded_aurocs)) > 0.85
    assert min(folded_aurocs) > 0.80

    # Verify distinct biophysical AA composition & contact density profiles across the 5 classes
    tm_apolar = _aa_fraction(single_dom_tokens["transmembrane_helix"], "LIVFAMWY")
    idr_apolar = _aa_fraction(single_dom_tokens["disordered_idr"], "LIVFAMWY")
    alpha_apolar = _aa_fraction(single_dom_tokens["alpha_bundle"], "LIVFAMWY")
    assert tm_apolar > alpha_apolar + 0.12
    assert tm_apolar > idr_apolar + 0.35

    idr_polar_pro = _aa_fraction(single_dom_tokens["disordered_idr"], "EKRSPQD")
    tm_polar_pro = _aa_fraction(single_dom_tokens["transmembrane_helix"], "EKRSPQD")
    assert idr_polar_pro > tm_polar_pro + 0.35

    beta_arom_branched = _aa_fraction(single_dom_tokens["beta_barrel"], "VIFYWTG")
    alpha_arom_branched = _aa_fraction(single_dom_tokens["alpha_bundle"], "VIFYWTG")
    assert beta_arom_branched > alpha_arom_branched + 0.06

    # Folded regimes have substantially higher |i-j| >= 24 contact density than disordered_idr
    for folded_reg in ("alpha_bundle", "beta_barrel", "alpha_beta_rossmann", "transmembrane_helix"):
        assert contact_densities[folded_reg][0] > contact_densities["disordered_idr"][0] + 0.0015


def test_exact_epistatic_ddg_and_functional_hotspot_triads() -> None:
    """Verify exact single/double-mutant ddG_fold, delta_E_hotspot, and non-additive triad epistasis."""
    cfg = HeteroBenchmarkConfig(seed=20261212)
    fam = build_single_family_hamiltonian(
        family_id=0,
        fold_id=0,
        split_role="seen",
        primary_regime="beta_barrel",
        n_domains=1,
        cfg=cfg,
        seed=4242,
    )
    rng = np.random.Generator(np.random.PCG64(4243))
    wt_u8 = fam.morphs[0].sample_sequences(1, rng)[0]
    morph = fam.morphs[0]
    assert morph.triad_nodes.shape[0] >= 1
    assert 3 <= morph.hotspot_positions.shape[0] <= 6

    # Set WT at triad 0 to its minimum-energy triad configuration to test strong cooperative epistasis
    a_t, b_t, c_t = (int(x) for x in morph.triad_nodes[0])
    w_ten = morph.triad_potentials[0]
    best_flat = int(np.argmin(w_ten))
    w1 = best_flat // (20 * 20)
    w2 = (best_flat // 20) % 20
    w3 = best_flat % 20
    wt_opt = wt_u8.copy()
    wt_opt[a_t], wt_opt[b_t], wt_opt[c_t] = np.uint8(w1), np.uint8(w2), np.uint8(w3)

    # Single mutation at hotspot a_t: verify exact log-probability identity
    mut_single = wt_opt.copy()
    alt_a = (w1 + 5) % 20
    mut_single[a_t] = np.uint8(alt_a)
    eff = fam.evaluate_mutation(wt_opt, mut_single)
    ev_wt = fam.evaluate_sequence(wt_opt)
    ev_mut = fam.evaluate_sequence(mut_single)

    assert eff["delta_e_total"] == pytest.approx(eff["ddg_fold"] + eff["delta_e_hotspot"], abs=1e-9)
    assert eff["delta_log_p_gt"] == pytest.approx(ev_mut["log_p_gt"] - ev_wt["log_p_gt"], abs=1e-9)
    assert -eff["delta_log_p_gt"] == pytest.approx(eff["delta_e_total"], abs=1e-9)
    assert abs(eff["delta_e_hotspot"]) > 1.0

    # Double mutation on hotspot pair (a_t, b_t) breaks cooperative triad -> non-zero epistasis_hotspot
    epi_hot = fam.evaluate_double_mutant_epistasis(wt_opt, a_t, alt_a, b_t, (w2 + 5) % 20)
    assert abs(epi_hot["epistasis_hotspot"]) > 1.0

    # Uncoupled pair of non-hub, non-hotspot, non-edge residues must have zero epistasis
    coup_mat = morph.coupling_strength_matrix()
    hub_set = {int(x) for x in morph.hub_positions.tolist()}
    hot_set = {int(x) for x in morph.hotspot_positions.tolist()}
    uncoupled_pair: tuple[int, int] | None = None
    for i in range(morph.length):
        if i in hub_set or i in hot_set:
            continue
        for j in range(i + 5, morph.length):
            if j in hub_set or j in hot_set:
                continue
            if coup_mat[i, j] == 0.0:
                uncoupled_pair = (i, j)
                break
        if uncoupled_pair is not None:
            break
    assert uncoupled_pair is not None
    u_i, u_j = uncoupled_pair
    epi_zero = fam.evaluate_double_mutant_epistasis(
        wt_opt, u_i, (int(wt_opt[u_i]) + 1) % 20, u_j, (int(wt_opt[u_j]) + 1) % 20
    )
    assert abs(epi_zero["epistasis_total"]) < 1e-5


def test_end_to_end_cli_bundle_generation_zero_leakage_and_reload(tmp_path: Path) -> None:
    """Test end-to-end CLI build into tmp_path, SHA-256 manifests, zero leakage, and store/eval reload."""
    out_dir = tmp_path / "synthetic_gt_hetero"
    receipt_path = tmp_path / "build_receipt.json"

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--output-dir",
            str(out_dir),
            "--n-families",
            "15",
            "--target-tokens",
            "18000",
            "--n-eval-train-sub",
            "24",
            "--n-eval-unseen-homolog",
            "24",
            "--n-eval-unseen-fold",
            "25",
            "--n-morphs-per-family",
            "3",
            "--seed",
            "20261215",
            "--receipt-json",
            str(receipt_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert "[synthetic_gt_hetero]" in proc.stdout

    # Verify JSON manifests & .sha256 sidecars + infra-string guardrails
    for json_file in (
        out_dir / "manifest.json",
        out_dir / "bundle_manifest.json",
        out_dir / "benchmarks" / "mutational_assay_summary.json",
        out_dir / "benchmarks" / "unseen_fold_contacts_meta.json",
        receipt_path,
    ):
        assert json_file.is_file()
        sidecar = json_file.with_name(f"{json_file.name}.sha256")
        assert sidecar.is_file()
        recorded_sha = sidecar.read_text(encoding="utf-8").strip().split()[0]
        assert recorded_sha == sha256_file(json_file)
        doc = json.loads(json_file.read_text(encoding="utf-8"))
        assert_no_forbidden_infra_strings(doc, label=json_file.name)

    store = HeteroSyntheticBenchmarkStore(out_dir)
    assert store.manifest["schema"] == HETERO_BENCHMARK_SCHEMA
    assert store.manifest["zero_leakage_audit"]["zero_fold_overlap_train_vs_unseen_fold"] is True

    ds_train = store.get_split("train")
    ds_sub = store.get_split("eval_train_sub")
    ds_hom = store.get_split("eval_unseen_homolog")
    ds_uf = store.get_split("eval_unseen_fold")

    assert ds_train.total_tokens >= 18_000
    assert ds_sub.n_sequences == 24
    assert set(ds_sub.ids.tolist()).issubset(set(ds_train.ids.tolist()))
    assert set(ds_uf.fold_ids.tolist()).isdisjoint(set(ds_train.fold_ids.tolist()))
    assert set(ds_uf.family_ids.tolist()).isdisjoint(set(ds_train.family_ids.tolist()))
    assert set(ds_hom.family_ids.tolist()).issubset(set(ds_train.family_ids.tolist()))
    assert set(ds_uf.primary_regime_ids.tolist()) == {0, 1, 2, 3, 4}

    # Verify padded PyTorch batch collation & reloaded exact log P_GT round-trip fidelity
    batch = collate_hetero_padded_batch([ds_uf[0], ds_uf[1], ds_uf[2]])
    assert batch["seq"].shape == batch["valid_mask"].shape
    assert batch["coords_ncaco"].shape[:2] == batch["seq"].shape
    assert batch["coords_ncaco"].shape[2:] == (4, 3)

    ens_reloaded = store.load_ensemble()
    sample0 = ds_uf.get_item_numpy(0)
    fam0 = ens_reloaded.get_family(sample0["family_id"])
    ev0 = fam0.evaluate_sequence(sample0["tokens"])
    assert ev0["log_p_gt"] == pytest.approx(sample0["exact_log_p_gt"], abs=1e-5)

    # Verify HeteroSyntheticEvalSuite oracle scoring & Stage2Bundle compatibility
    suite = HeteroSyntheticEvalSuite(out_dir)
    for stratum in ("seen_family", "unseen_fold"):
        panel = suite.get_mutational_panel(stratum)
        scores = suite.evaluate_mutational_predictions(panel["delta_e_total"], stratum=stratum)
        assert scores["global_total_spearman_rho"] == pytest.approx(1.0, abs=1e-6)
        assert scores["double_mutant_spearman_rho"] == pytest.approx(1.0, abs=1e-6)

    excess = suite.evaluate_bayes_excess_bits(ds_uf.exact_nll_bits_per_res, split="eval_unseen_fold")
    assert excess["token_weighted_kl_excess_bits_per_res"] == pytest.approx(0.0, abs=1e-6)
    assert set(excess["excess_bits_per_res_by_regime"].keys()) == set(BIOPHYSICAL_REGIMES)

    s2 = Stage2Bundle(out_dir)
    s2_splits = s2.load_arm_splits("hetero_full")
    assert s2_splits["train"].n_sequences == ds_train.n_sequences
    assert len(s2.load_contacts()) >= 4


class _SignedHamiltonianOracleArenaModel(PanModalArenaModel):
    """Toy `PanModalArenaModel` overriding single-mask site logits with `sign * (-E_total)`."""

    def __init__(
        self,
        spec,
        *,
        site_neg_energy_table: dict[tuple[bytes, int], np.ndarray],
        sign: float = 1.0,
    ) -> None:
        super().__init__(spec)
        self._site_neg_energy_table = site_neg_energy_table
        self._sign = float(sign)

    def forward(self, input_ids: torch.Tensor, valid_mask: torch.Tensor | None = None, **kwargs):
        out = super().forward(input_ids, valid_mask, **kwargs)
        inp_np = input_ids.detach().cpu().numpy()
        logits_clone = out.aa_logits.clone()
        for b_i in range(inp_np.shape[0]):
            row = inp_np[b_i]
            mask_pos = np.flatnonzero(row == MASK_AA_ID)
            if mask_pos.size == 1:
                p0 = int(mask_pos[0])
                valid_row = row[(row >= 0) & (row <= MASK_AA_ID)].astype(np.uint8)
                key = (valid_row.tobytes(), p0)
                vec = self._site_neg_energy_table.get(key)
                if vec is not None:
                    logits_clone[b_i, p0, :VOCAB_AA] = torch.from_numpy(
                        (self._sign * vec).astype(np.float32)
                    ).to(device=logits_clone.device)
        out.aa_logits = logits_clone
        return out


def test_megascale_ddg_physical_sign_alignment_new_and_legacy_without_abs(tmp_path: Path) -> None:
    """Verify signed `evaluate_natural_panmodal_milestone` Spearman > +0.99 for `-Delta E_total` and < -0.99 for `+Delta E_total`."""
    bundle_dir = tmp_path / "hetero_sign_bundle"
    cfg = HeteroBenchmarkConfig(
        seed=20261219,
        n_morphs_per_family=2,
        families_per_fold=1,
        unseen_fold_fraction=0.20,
        max_hubs_per_morph=2,
    )
    build_hetero_synthetic_bundle(
        bundle_dir,
        n_families=10,
        target_tokens=3_200,
        n_eval_train_sub=10,
        n_eval_unseen_homolog=10,
        n_eval_unseen_fold=10,
        seed=20261219,
        config=cfg,
    )

    ms_gz_path = bundle_dir / "benchmarks" / "megascale_ddg.json.gz"
    with gzip.open(ms_gz_path, "rt", encoding="utf-8") as fh:
        new_ms_doc = json.load(fh)
    assert new_ms_doc.get("target_sign_convention") == HETERO_MEGASCALE_TARGET_SIGN_CONVENTION
    assert all(
        d.get("target_sign_convention") == HETERO_MEGASCALE_TARGET_SIGN_CONVENTION
        for d in new_ms_doc["domains"]
    )

    # Precompute exact 20-AA `-E_total` single-site table keyed by masked WT token row + site index
    store = HeteroSyntheticBenchmarkStore(bundle_dir)
    ensemble = store.load_ensemble()
    suite = HeteroSyntheticEvalSuite(bundle_dir)
    site_table: dict[tuple[bytes, int], np.ndarray] = {}
    for stratum in ("seen_family", "unseen_fold"):
        panel = suite.get_mutational_panel(stratum)
        wt_seqs = panel["wt_sequences"]
        wt_fids = panel["wt_family_ids"]
        m_w = panel["mut_wt_index"]
        m_dbl = panel["mut_is_double"]
        m_pi = panel["mut_pos_i"]
        for w_i in range(int(wt_seqs.shape[0])):
            wt_str = str(wt_seqs[w_i])
            wt_u8 = np.array([_AA_IDX[c] for c in wt_str], dtype=np.uint8)
            fam = ensemble.get_family(int(wt_fids[w_i]))
            _, morph = fam.morph_for_length(len(wt_str))
            sites = sorted({int(m_pi[k]) for k in np.flatnonzero((m_w == w_i) & (m_dbl == 0)).tolist()})
            for p0 in sites:
                all_20 = np.repeat(wt_u8[None, :], VOCAB_AA, axis=0)
                all_20[:, p0] = np.arange(VOCAB_AA, dtype=np.uint8)
                e_20 = morph.evaluate_energies(all_20)["e_total"]
                masked_row = wt_u8.copy()
                masked_row[p0] = np.uint8(MASK_AA_ID)
                site_table[(masked_row.tobytes(), p0)] = -np.asarray(e_20, dtype=np.float64)

    spec = build_toy_arena_spec(
        "isd_champion_moe_attnres_se3",
        d_model=32,
        n_heads=2,
        n_layers=2,
        d_ff=64,
        max_seq_len=512,
    )
    phys_model = _SignedHamiltonianOracleArenaModel(spec, site_neg_energy_table=site_table, sign=+1.0).eval()
    wrong_sign_model = _SignedHamiltonianOracleArenaModel(spec, site_neg_energy_table=site_table, sign=-1.0).eval()

    # 1. Newly exported `megascale_ddg.json.gz` (`stability_positive_neg_delta_e`)
    s2_new = Stage2Bundle(bundle_dir)
    res_new_pos = evaluate_natural_panmodal_milestone(
        phys_model,
        s2_new,
        arm_id="hetero_full",
        epoch=1,
        batch_size=16,
        precision="fp32",
        mlm_num_draws=1,
    )
    assert res_new_pos["ddg_seen_spearman"] is not None and res_new_pos["ddg_seen_spearman"] > 0.99
    assert res_new_pos["ddg_unseen_spearman"] is not None and res_new_pos["ddg_unseen_spearman"] > 0.99
    assert res_new_pos["ddg_overall_spearman"] is not None and res_new_pos["ddg_overall_spearman"] > 0.99

    res_new_neg = evaluate_natural_panmodal_milestone(
        wrong_sign_model,
        s2_new,
        arm_id="hetero_full",
        epoch=1,
        batch_size=16,
        precision="fp32",
        mlm_num_draws=1,
    )
    assert res_new_neg["ddg_seen_spearman"] is not None and res_new_neg["ddg_seen_spearman"] < -0.99
    assert res_new_neg["ddg_unseen_spearman"] is not None and res_new_neg["ddg_unseen_spearman"] < -0.99
    assert res_new_neg["ddg_overall_spearman"] is not None and res_new_neg["ddg_overall_spearman"] < -0.99

    # 2. Legacy `synthetic_gt_hetero` `megascale_ddg.json.gz` (no `target_sign_convention`, `+Delta E_total`)
    legacy_doc = dict(new_ms_doc)
    legacy_doc.pop("target_sign_convention", None)
    legacy_domains = []
    for dom in new_ms_doc["domains"]:
        d_copy = dict(dom)
        d_copy.pop("target_sign_convention", None)
        d_copy["variants"] = [[v[0], v[1], v[2], round(-float(v[3]), 5)] for v in dom["variants"]]
        legacy_domains.append(d_copy)
    legacy_doc["domains"] = legacy_domains
    with gzip.open(ms_gz_path, "wt", encoding="utf-8", compresslevel=6) as fh:
        json.dump(legacy_doc, fh, separators=(",", ":"), sort_keys=True)

    s2_legacy = Stage2Bundle(bundle_dir)
    res_leg_pos = evaluate_natural_panmodal_milestone(
        phys_model,
        s2_legacy,
        arm_id="hetero_full",
        epoch=1,
        batch_size=16,
        precision="fp32",
        mlm_num_draws=1,
    )
    assert res_leg_pos["ddg_seen_spearman"] is not None and res_leg_pos["ddg_seen_spearman"] > 0.99
    assert res_leg_pos["ddg_unseen_spearman"] is not None and res_leg_pos["ddg_unseen_spearman"] > 0.99
    assert res_leg_pos["ddg_overall_spearman"] is not None and res_leg_pos["ddg_overall_spearman"] > 0.99

    res_leg_neg = evaluate_natural_panmodal_milestone(
        wrong_sign_model,
        s2_legacy,
        arm_id="hetero_full",
        epoch=1,
        batch_size=16,
        precision="fp32",
        mlm_num_draws=1,
    )
    assert res_leg_neg["ddg_seen_spearman"] is not None and res_leg_neg["ddg_seen_spearman"] < -0.99
    assert res_leg_neg["ddg_unseen_spearman"] is not None and res_leg_neg["ddg_unseen_spearman"] < -0.99
    assert res_leg_neg["ddg_overall_spearman"] is not None and res_leg_neg["ddg_overall_spearman"] < -0.99
